use std::fmt::{Display, Formatter, Write};
use std::future::Future;
use std::sync::{Arc, Mutex};

use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::optimizer::{ConfigOnlyContext, PhysicalOptimizerContext};
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::metrics::MetricType;
use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::{DisplayFormatType, ExecutionPlan, displayable, execute_stream};
use datafusion::prelude::SessionContext;
use datafusion_common::config::ConfigOptions;
use datafusion_common::display::{PlanType, StringifiedPlan, ToStringifiedPlan};
use datafusion_common::{DataFusionError, Result};
use datafusion_expr::{LogicalPlan, display_schema};
use futures::TryStreamExt;
use lakeserve_common::spec;
use lakeserve_common_datafusion::extension::SessionExtensionAccessor;
use lakeserve_common_datafusion::fingerprint::plan_fingerprints;
use lakeserve_common_datafusion::logical_rewriter::LogicalRewriteTrace;
use lakeserve_common_datafusion::options::reuses;
use lakeserve_common_datafusion::rename::physical_plan::rename_physical_plan;
use lakeserve_common_datafusion::session::job::{Analyzed, JobAnalysis, JobService};
use lakeserve_common_datafusion::session::parallelism::planning_state;
use lakeserve_common_datafusion::statistics::planning_statistics_registry;

use crate::config::PlanConfig;
use crate::error::{PlanError, PlanResult};
use crate::resolver::PlanResolver;
use crate::resolver::plan::NamedPlan;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplainKind {
    Simple,
    Extended,
    Codegen,
    Cost,
    Formatted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainOptions {
    pub kind: ExplainKind,
    pub verbose: bool,
    pub analyze: bool,
}

impl ExplainOptions {
    pub fn from_mode(mode: spec::ExplainMode) -> Self {
        match mode {
            spec::ExplainMode::Unspecified | spec::ExplainMode::Simple => Self {
                kind: ExplainKind::Simple,
                verbose: false,
                analyze: false,
            },
            spec::ExplainMode::Extended => Self {
                kind: ExplainKind::Extended,
                verbose: false,
                analyze: false,
            },
            spec::ExplainMode::Codegen => Self {
                kind: ExplainKind::Codegen,
                verbose: false,
                analyze: false,
            },
            spec::ExplainMode::Cost => Self {
                kind: ExplainKind::Cost,
                verbose: false,
                analyze: false,
            },
            spec::ExplainMode::Formatted => Self {
                kind: ExplainKind::Formatted,
                verbose: true,
                analyze: false,
            },
            spec::ExplainMode::Analyze => Self {
                kind: ExplainKind::Simple,
                verbose: true,
                analyze: true,
            },
            spec::ExplainMode::Verbose => Self {
                kind: ExplainKind::Simple,
                verbose: true,
                analyze: false,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExplainString {
    pub output: String,
    pub stringified_plans: Vec<StringifiedPlan>,
}

struct CollectedPlan {
    initial_logical: LogicalPlan,
    analyzed_logical: LogicalPlan,
    /// The plan the physical planner received: the optimized plan after the query planner's
    /// logical rewriters.
    optimized_logical: LogicalPlan,
    physical_plan: Option<Arc<dyn ExecutionPlan>>,
    physical_error: Option<String>,
    stringified: Vec<StringifiedPlan>,
    /// How the job runner ran the physical plan, for EXPLAIN ANALYZE in a session that reuses
    /// what queries compute.
    analysis: Option<Arc<JobAnalysis>>,
}

impl CollectedPlan {
    fn logical_string(&self, plan: &LogicalPlan, plan_type: PlanType) -> String {
        plan.to_stringified(plan_type).plan.to_string()
    }

    fn logical_string_with_schema(&self, plan: &LogicalPlan, plan_type: PlanType) -> String {
        let stringified_logical = self.logical_string(plan, plan_type);
        let stringified_schema = plan
            .schema()
            .inner()
            .fields()
            .iter()
            .map(|f| format!("{}: {}", f.name(), f.data_type()))
            .collect::<Vec<String>>()
            .join(", ");
        format!("{}\n{}", stringified_schema, stringified_logical)
    }

    fn physical_string(
        &self,
        verbose: bool,
        with_stats: bool,
        with_schema: bool,
        with_metrics: bool,
        registry: Option<&StatisticsRegistry>,
    ) -> String {
        if let Some(plan) = &self.physical_plan {
            if with_metrics && let Some(analysis) = &self.analysis {
                return analyzed_string(analysis, plan, with_stats, with_schema);
            }
            let displayable = if with_metrics {
                DisplayableExecutionPlan::with_metrics(plan.as_ref())
            } else {
                DisplayableExecutionPlan::new(plan.as_ref())
            };
            displayable
                .set_show_statistics(with_stats)
                .set_statistics_registry(registry.cloned().unwrap_or_default())
                .set_show_schema(with_schema)
                .indent(verbose)
                .to_string()
        } else if let Some(err) = &self.physical_error {
            format!("Physical plan error: {err}")
        } else {
            "Physical plan unavailable".to_string()
        }
    }
}

/// The physical plan's strings, each rendered once, with the statistics of `registry`, the one
/// the session plans with, if any.
#[derive(Default)]
struct PhysicalStrings<'a> {
    registry: Option<&'a StatisticsRegistry>,
    plain: Option<String>,
    with_stats: Option<String>,
    with_schema: Option<String>,
    full: Option<String>,
    full_with_metrics: Option<String>,
}

impl<'a> PhysicalStrings<'a> {
    fn new(registry: Option<&'a StatisticsRegistry>) -> Self {
        Self {
            registry,
            ..Default::default()
        }
    }

    fn plain<'b>(&'b mut self, collected: &CollectedPlan, verbose: bool) -> &'b str {
        let registry = self.registry;
        self.plain
            .get_or_insert_with(|| {
                collected.physical_string(verbose, false, false, false, registry)
            })
            .as_str()
    }

    fn with_stats<'b>(&'b mut self, collected: &CollectedPlan) -> &'b str {
        let registry = self.registry;
        self.with_stats
            .get_or_insert_with(|| collected.physical_string(true, true, false, false, registry))
            .as_str()
    }

    fn with_schema<'b>(&'b mut self, collected: &CollectedPlan) -> &'b str {
        let registry = self.registry;
        self.with_schema
            .get_or_insert_with(|| collected.physical_string(true, false, true, false, registry))
            .as_str()
    }

    fn full<'b>(&'b mut self, collected: &CollectedPlan) -> &'b str {
        let registry = self.registry;
        self.full
            .get_or_insert_with(|| collected.physical_string(true, true, true, false, registry))
            .as_str()
    }

    fn full_with_metrics<'b>(&'b mut self, collected: &CollectedPlan) -> &'b str {
        let registry = self.registry;
        self.full_with_metrics
            .get_or_insert_with(|| collected.physical_string(true, true, true, true, registry))
            .as_str()
    }
}

#[derive(Debug, Default)]
struct PhysicalPlanRecords {
    plans: Vec<StringifiedPlan>,
}

#[derive(Debug)]
struct PhysicalPlanObserver {
    optimizer: Option<Arc<dyn PhysicalOptimizerRule + Send + Sync>>,
    records: Arc<Mutex<PhysicalPlanRecords>>,
}

impl PhysicalOptimizerRule for PhysicalPlanObserver {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.optimize_with_context(plan, &ConfigOnlyContext::new(config))
    }

    fn optimize_with_context(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        context: &dyn PhysicalOptimizerContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let config = &context.config_options().explain;
        let registry = planning_statistics_registry(context);
        let display = |plan: &dyn ExecutionPlan, show_statistics, show_schema| {
            displayable(plan)
                .set_show_statistics(show_statistics)
                .set_statistics_registry(registry.cloned().unwrap_or_default())
                .set_show_schema(show_schema)
                .indent(true)
                .to_string()
        };
        let Some(optimizer) = &self.optimizer else {
            let mut records = self.records.lock().map_err(|_| {
                DataFusionError::Internal("EXPLAIN physical plan recorder is poisoned".into())
            })?;
            records.plans.push(StringifiedPlan::new(
                PlanType::InitialPhysicalPlan,
                display(plan.as_ref(), config.show_statistics, config.show_schema),
            ));
            if !config.show_statistics {
                records.plans.push(StringifiedPlan::new(
                    PlanType::InitialPhysicalPlanWithStats,
                    display(plan.as_ref(), true, config.show_schema),
                ));
            }
            if !config.show_schema {
                records.plans.push(StringifiedPlan::new(
                    PlanType::InitialPhysicalPlanWithSchema,
                    display(plan.as_ref(), config.show_statistics, true),
                ));
            }
            return Ok(plan);
        };

        let result = optimizer.optimize_with_context(plan, context);
        let mut records = self.records.lock().map_err(|_| {
            DataFusionError::Internal("EXPLAIN physical plan recorder is poisoned".into())
        })?;
        let plan_type = PlanType::OptimizedPhysicalPlan {
            optimizer_name: optimizer.name().to_string(),
        };
        match result {
            Ok(plan) => {
                records.plans.push(StringifiedPlan::new(
                    plan_type,
                    display(plan.as_ref(), config.show_statistics, config.show_schema),
                ));
                Ok(plan)
            }
            Err(error) => {
                let diagnostic = match &error {
                    DataFusionError::Context(_, error) => error.to_string(),
                    error => error.to_string(),
                };
                records
                    .plans
                    .push(StringifiedPlan::new(plan_type, diagnostic));
                Err(error)
            }
        }
    }

    fn name(&self) -> &str {
        self.optimizer
            .as_ref()
            .map_or("ExplainInitialPhysicalPlan", |optimizer| optimizer.name())
    }

    fn schema_check(&self) -> bool {
        self.optimizer
            .as_ref()
            .is_none_or(|optimizer| optimizer.schema_check())
    }
}

async fn collect_plan_with(
    ctx: &SessionContext,
    plan_future: impl Future<Output = PlanResult<(LogicalPlan, Option<Vec<String>>)>>,
) -> PlanResult<CollectedPlan> {
    let (plan, fields) = plan_future.await?;
    let initial_logical = plan.clone();
    let mut stringified = vec![initial_logical.to_stringified(PlanType::InitialLogicalPlan)];

    // Planned as the query would be: in the partitions of the processes that run it.
    let session_state = planning_state(ctx.state());
    let config_options = session_state.config_options();

    let analyzed_logical = session_state.analyzer().execute_and_check(
        plan,
        config_options.as_ref(),
        |analyzed_plan, analyzer| {
            let plan_type = PlanType::AnalyzedLogicalPlan {
                analyzer_name: analyzer.name().to_string(),
            };
            stringified.push(analyzed_plan.to_stringified(plan_type));
        },
    )?;
    stringified.push(analyzed_logical.to_stringified(PlanType::FinalAnalyzedLogicalPlan));

    let optimized_logical = session_state.optimizer().optimize(
        analyzed_logical.clone(),
        &session_state,
        |optimized_plan, optimizer| {
            let plan_type = PlanType::OptimizedLogicalPlan {
                optimizer_name: optimizer.name().to_string(),
            };
            stringified.push(optimized_plan.to_stringified(plan_type));
        },
    )?;

    let records = Arc::new(Mutex::new(PhysicalPlanRecords::default()));
    let optimizers = std::iter::once(None)
        .chain(
            session_state
                .physical_optimizers()
                .iter()
                .cloned()
                .map(Some),
        )
        .map(|optimizer| {
            Arc::new(PhysicalPlanObserver {
                optimizer,
                records: Arc::clone(&records),
            }) as Arc<dyn PhysicalOptimizerRule + Send + Sync>
        })
        .collect();
    // Capture within the real optimizer lifecycle: initial plans need not yet
    // satisfy the executable invariants enforced after the last rule.
    let mut explain_state = SessionStateBuilder::new_from_existing(session_state.clone())
        .with_physical_optimizer_rules(optimizers)
        .build();
    // The query planner applies logical rewriters before physical planning; they record here.
    let rewrites = Arc::new(LogicalRewriteTrace::default());
    explain_state
        .config_mut()
        .set_extension(Arc::clone(&rewrites));

    // As the query's next run plans.
    let mode = crate::plan_mode(&session_state, &optimized_logical);
    let result = crate::sized_plan(&explain_state, &optimized_logical, mode, || {
        records
            .lock()
            .map_err(|_| {
                DataFusionError::Internal("EXPLAIN physical plan recorder is poisoned".into())
            })?
            .plans
            .clear();
        rewrites.clear();
        Ok(())
    })
    .await;
    let records = std::mem::take(&mut *records.lock().map_err(|_| {
        DataFusionError::Internal("EXPLAIN physical plan recorder is poisoned".into())
    })?);
    // The final logical plan is the one the physical planner received: the optimized plan as
    // the last rewriter that changed it left it.
    let mut optimized_logical = optimized_logical;
    for (rewriter, plan) in rewrites.take() {
        let plan_type = PlanType::OptimizedLogicalPlan {
            optimizer_name: rewriter,
        };
        stringified.push(plan.to_stringified(plan_type));
        optimized_logical = plan;
    }
    stringified.push(optimized_logical.to_stringified(PlanType::FinalLogicalPlan));
    stringified.extend(records.plans);
    let mut physical_error = None;
    let mut physical_plan = match result {
        Ok(plan) => Some(plan),
        Err(err) => {
            let err = PlanError::from(err);
            let msg = err.to_string();
            stringified.push(StringifiedPlan::new(
                PlanType::PhysicalPlanError,
                msg.clone(),
            ));
            physical_error = Some(msg);
            None
        }
    };

    if let Some(optimized_physical_plan) = physical_plan.take() {
        let plan = match fields {
            Some(fields) => {
                match rename_physical_plan(Arc::clone(&optimized_physical_plan), &fields) {
                    Ok(plan) => Some(plan),
                    Err(err) => {
                        let msg = err.to_string();
                        stringified.push(StringifiedPlan::new(
                            PlanType::PhysicalPlanError,
                            msg.clone(),
                        ));
                        physical_error = Some(msg);
                        None
                    }
                }
            }
            None => Some(optimized_physical_plan),
        };

        if let Some(plan) = plan {
            stringified.push(StringifiedPlan::new(
                PlanType::FinalPhysicalPlan,
                displayable(plan.as_ref()).indent(true).to_string(),
            ));
            physical_plan = Some(plan);
        } else {
            physical_plan = None;
        }
    }

    Ok(CollectedPlan {
        initial_logical,
        analyzed_logical,
        optimized_logical,
        physical_plan,
        physical_error,
        stringified,
        analysis: None,
    })
}

fn render_section(title: &str, body: &str) -> String {
    format!("== {title} ==\n{body}")
}

fn render_stringified_plans(plans: &[StringifiedPlan]) -> String {
    let mut rendered = Vec::with_capacity(plans.len());
    let mut prev: Option<&StringifiedPlan> = None;

    for plan in plans {
        let body = match prev {
            Some(previous) if !should_show(previous, plan) => "SAME TEXT AS ABOVE",
            _ => plan.plan.as_ref(),
        };
        rendered.push(format!("{}:\n{}", plan.plan_type, body));
        prev = Some(plan);
    }

    rendered.join("\n\n")
}

/// Whether to render the full text of `this_plan`, which is left out when it repeats the plan
/// rendered before it.
fn should_show(previous_plan: &StringifiedPlan, this_plan: &StringifiedPlan) -> bool {
    (previous_plan.plan != this_plan.plan) || this_plan.should_display(false)
}

/// The plan as the job runner ran it, each node with the metrics of the run, as DataFusion
/// shows a plan with metrics, with two differences: a node that only stands for its input (such
/// as one that traces it) is left out, and nodes that were told not to run say
/// `metrics=[not run]`. A query whose rows were those that an earlier query kept ran no plan:
/// it says so, and `planned`, its plan, is shown with none of its nodes run.
fn analyzed_string(
    analysis: &JobAnalysis,
    planned: &Arc<dyn ExecutionPlan>,
    with_stats: bool,
    with_schema: bool,
) -> String {
    let metrics = analysis.metrics().clone_inner();
    let mut out = String::new();
    let taken = metrics.sum_by_name("rows_reused");
    if let Some(rows) = &taken {
        let _ = writeln!(
            out,
            "Rows of the query taken from what an earlier query kept, metrics=[rows_reused={rows}]"
        );
    }
    if let Some(rows) = metrics.sum_by_name("rows_kept") {
        let _ = writeln!(
            out,
            "Rows of the query kept for later queries, metrics=[rows_kept={rows}]"
        );
    }
    let node = AnalyzedNode {
        not_run: &|node: &Arc<dyn ExecutionPlan>| {
            taken.is_some() || analysis.not_run().contains(node)
        },
        with_stats,
        with_schema,
    };
    match analysis.plan().filter(|_| taken.is_none()) {
        Some(plan) => node.write(&mut out, &plan, 0),
        None => node.write(&mut out, planned, 0),
    }
    out
}

/// How [`analyzed_string`] shows the nodes of a plan.
struct AnalyzedNode<'a> {
    not_run: &'a dyn Fn(&Arc<dyn ExecutionPlan>) -> bool,
    with_stats: bool,
    with_schema: bool,
}

impl AnalyzedNode<'_> {
    /// Writes `node` at `indent` and its inputs below it, a line each.
    fn write(&self, out: &mut String, node: &Arc<dyn ExecutionPlan>, indent: usize) {
        // A node whose input it delegates to is that input for all that it shows.
        if let [input] = node.children().as_slice()
            && node
                .downcast_delegate()
                .is_some_and(|delegate| std::ptr::addr_eq(delegate, input.as_ref()))
        {
            return self.write(out, input, indent);
        }
        let _ = write!(
            out,
            "{:indent$}{}",
            "",
            Verbose(node.as_ref()),
            indent = indent * 2
        );
        if (self.not_run)(node) {
            out.push_str(", metrics=[not run]");
        } else if let Some(metrics) = node.metrics() {
            let metrics = metrics
                .filter_by_metric_types(&[MetricType::Summary, MetricType::Dev])
                .aggregate_by_name()
                .sorted_for_display()
                .timestamps_removed();
            let _ = write!(out, ", metrics=[{metrics}]");
        } else {
            out.push_str(", metrics=[]");
        }
        if self.with_stats
            && let Ok(stats) =
                StatisticsContext::new().compute(node.as_ref(), &StatisticsArgs::new())
        {
            let _ = write!(out, ", statistics=[{stats}]");
        }
        if self.with_schema {
            let _ = write!(out, ", schema={}", display_schema(node.schema().as_ref()));
        }
        out.push('\n');
        for input in node.children() {
            self.write(out, input, indent + 1);
        }
    }
}

/// A node as plans show it in full.
struct Verbose<'a>(&'a dyn ExecutionPlan);

impl Display for Verbose<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt_as(DisplayFormatType::Verbose, f)
    }
}

/// The physical plan, each node with its fingerprint or with why it has none, for a session
/// that reuses what its plans compute: the fingerprints tell no other session anything.
fn fingerprints_string(ctx: &SessionContext, physical: &Arc<dyn ExecutionPlan>) -> Option<String> {
    let options = Arc::clone(ctx.state_ref().read().config().options());
    if !reuses(&options) {
        return None;
    }
    let fingerprints = plan_fingerprints(physical.as_ref(), &options);
    Some(fingerprints.display(physical.as_ref()).to_string())
}

/// Runs `plan` for EXPLAIN ANALYZE as the session runs the query itself: by its job runner,
/// which may place its stages on workers. Measuring a run of its own in this process instead
/// would describe work that the query does not do, where it does not do it.
async fn analyze(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> Result<Analyzed> {
    match ctx.extension::<JobService>() {
        Ok(service) => service.runner().analyze(ctx, plan).await,
        // A session without a job runner runs its queries in this process.
        Err(_) => {
            execute_stream(Arc::clone(&plan), ctx.task_ctx())?
                .try_for_each(|_| futures::future::ready(Ok(())))
                .await?;
            Ok(Analyzed {
                plan,
                elsewhere: None,
            })
        }
    }
}

fn distributed_plan_string(
    ctx: &SessionContext,
    physical: &Option<Arc<dyn ExecutionPlan>>,
) -> Option<String> {
    let plan = physical.as_ref()?;
    let service = ctx.extension::<JobService>().ok()?;
    match service.runner().explain(ctx, Arc::clone(plan)) {
        Ok(plan) => plan,
        Err(err) => Some(format!("Distributed plan error: {err}")),
    }
}

pub async fn explain_string(
    ctx: &SessionContext,
    config: Arc<PlanConfig>,
    plan: spec::Plan,
    options: ExplainOptions,
) -> PlanResult<ExplainString> {
    let collected = collect_plan_with(ctx, async {
        let resolver = PlanResolver::new(ctx, Arc::clone(&config));
        let NamedPlan { plan, fields } = resolver.resolve_named_plan(plan).await?;
        Ok((plan, fields))
    })
    .await?;
    explain_from_collected(ctx, collected, options).await
}

pub async fn explain_string_from_logical_plan(
    ctx: &SessionContext,
    plan: LogicalPlan,
    fields: Option<Vec<String>>,
    options: ExplainOptions,
) -> PlanResult<ExplainString> {
    let collected = collect_plan_with(ctx, async move { Ok((plan, fields)) }).await?;
    explain_from_collected(ctx, collected, options).await
}

async fn explain_from_collected(
    ctx: &SessionContext,
    mut collected: CollectedPlan,
    options: ExplainOptions,
) -> PlanResult<ExplainString> {
    let mut analyzed_elsewhere = None;
    if options.analyze
        && let Some(plan) = collected.physical_plan.take()
    {
        let reusing = reuses(ctx.state_ref().read().config().options());
        let analyzed = if reusing && let Ok(service) = ctx.extension::<JobService>() {
            let analysis = Arc::new(JobAnalysis::default());
            let analyzed = service
                .runner()
                .analyze_reusing(ctx, plan, Arc::clone(&analysis))
                .await;
            collected.analysis = Some(analysis);
            analyzed
        } else {
            analyze(ctx, plan).await
        }
        .map_err(PlanError::from)?;
        collected.physical_plan = Some(analyzed.plan);
        analyzed_elsewhere = analyzed.elsewhere;
    }

    let logical_simple =
        collected.logical_string(&collected.initial_logical, PlanType::InitialLogicalPlan);
    let logical_analyzed_schema = collected.logical_string_with_schema(
        &collected.analyzed_logical,
        PlanType::FinalAnalyzedLogicalPlan,
    );
    let logical_optimized =
        collected.logical_string(&collected.optimized_logical, PlanType::FinalLogicalPlan);

    let state = ctx.state();
    let mut physical = PhysicalStrings::new(planning_statistics_registry(&state));

    let mut sections = match options.kind {
        ExplainKind::Simple => {
            let physical_for_mode = if options.analyze {
                physical.full_with_metrics(&collected)
            } else {
                physical.plain(&collected, options.verbose)
            };
            let mut sections = vec![render_section("Physical Plan", physical_for_mode)];
            if options.verbose && !options.analyze {
                sections.push(render_section(
                    "Physical Plan (with statistics)",
                    physical.with_stats(&collected),
                ));
                sections.push(render_section(
                    "Physical Plan (with schema)",
                    physical.with_schema(&collected),
                ));
            }
            sections
        }
        ExplainKind::Extended => {
            vec![
                render_section("Parsed Logical Plan", &logical_simple),
                // prepend schema to make analyzed plan distinct from optimized plan
                render_section("Analyzed Logical Plan", &logical_analyzed_schema),
                render_section("Optimized Logical Plan", &logical_optimized),
                render_section(
                    "Physical Plan",
                    if options.analyze {
                        physical.full_with_metrics(&collected)
                    } else {
                        physical.plain(&collected, options.verbose)
                    },
                ),
            ]
        }
        ExplainKind::Codegen => {
            vec![
                render_section(
                    "Codegen",
                    "Whole-stage codegen is not supported; showing physical plan instead.",
                ),
                render_section(
                    "Plan Steps",
                    &render_stringified_plans(&collected.stringified),
                ),
                render_section(
                    "Physical Plan",
                    if options.analyze {
                        physical.full_with_metrics(&collected)
                    } else {
                        physical.plain(&collected, options.verbose)
                    },
                ),
            ]
        }
        ExplainKind::Cost => {
            vec![
                render_section("Optimized Logical Plan", &logical_optimized),
                // TODO: Spark COST mode shows logical plan + stats; we currently return physical +
                // stats
                render_section(
                    "Physical Plan",
                    if options.verbose || options.analyze {
                        physical.full(&collected)
                    } else {
                        physical.with_stats(&collected)
                    },
                ),
            ]
        }
        // TODO: Spark FORMATTED mode emits outline + node details
        ExplainKind::Formatted => {
            vec![render_section("Physical Plan", physical.full(&collected))]
        }
    };
    if options.verbose
        && !options.analyze
        && let Some(plan) = &collected.physical_plan
        && let Some(fingerprints) = fingerprints_string(ctx, plan)
    {
        sections.push(render_section(
            "Physical Plan (with fingerprints)",
            fingerprints.trim_end(),
        ));
    }
    let distributed = if options.analyze {
        // What ran on workers, not what the scheduler would place if asked again.
        analyzed_elsewhere
    } else if options.kind != ExplainKind::Cost {
        distributed_plan_string(ctx, &collected.physical_plan)
    } else {
        None
    };
    if let Some(plan) = distributed {
        sections.push(render_section("Distributed Plan", &plan));
    }
    let output = sections.join("\n\n");

    Ok(ExplainString {
        output,
        stringified_plans: collected.stringified,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::catalog::Session;
    use datafusion::datasource::{MemTable, provider_as_source};
    use datafusion::execution::context::QueryPlanner;
    use datafusion::physical_plan::execution_plan::InvariantLevel;
    use datafusion::physical_plan::joins::SortMergeJoinExec;
    use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
    use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};
    use datafusion::prelude::SessionConfig;
    use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
    use datafusion_expr::{JoinType, LogicalPlanBuilder, col, lit};
    use lakeserve_common_datafusion::logical_rewriter::{LogicalRewriter, rewrite_plan};
    use lakeserve_common_datafusion::session::job::JobRunner;
    use lakeserve_common_datafusion::session::topology::{
        Classification, ProcessResources, Topology,
    };

    use super::*;

    #[derive(Debug)]
    struct ContextRule {
        name: &'static str,
        calls: Arc<AtomicUsize>,
        fail: bool,
        skip_failed_rules: bool,
    }

    impl PhysicalOptimizerRule for ContextRule {
        fn optimize(
            &self,
            _plan: Arc<dyn ExecutionPlan>,
            _config: &ConfigOptions,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Err(DataFusionError::Internal(
                "EXPLAIN lost the physical optimizer context".into(),
            ))
        }

        fn optimize_with_context(
            &self,
            plan: Arc<dyn ExecutionPlan>,
            context: &dyn PhysicalOptimizerContext,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            assert!(context.statistics_registry().is_some());
            assert_eq!(
                context.config_options().optimizer.skip_failed_rules,
                self.skip_failed_rules
            );
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(DataFusionError::Context(
                    "delegate context".into(),
                    Box::new(DataFusionError::Plan("physical rule failure".into())),
                ))
            } else {
                Ok(plan)
            }
        }

        fn name(&self) -> &str {
            self.name
        }

        fn schema_check(&self) -> bool {
            true
        }
    }

    /// Runs each job in this process, as if it placed it elsewhere, and counts what it is asked.
    #[derive(Default)]
    struct PlacingRunner {
        executed: AtomicUsize,
        explained: AtomicUsize,
        analyzed: AtomicUsize,
    }

    #[tonic::async_trait]
    impl JobRunner for PlacingRunner {
        async fn execute(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<datafusion::execution::SendableRecordBatchStream> {
            self.executed.fetch_add(1, Ordering::SeqCst);
            execute_stream(plan, ctx.task_ctx())
        }

        async fn analyze(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<Analyzed> {
            self.analyzed.fetch_add(1, Ordering::SeqCst);
            execute_stream(Arc::clone(&plan), ctx.task_ctx())?
                .try_for_each(|_| futures::future::ready(Ok(())))
                .await?;
            Ok(Analyzed {
                plan,
                elsewhere: Some("the stages as the workers ran them".to_string()),
            })
        }

        fn explain(
            &self,
            _ctx: &SessionContext,
            _plan: Arc<dyn ExecutionPlan>,
        ) -> Result<Option<String>> {
            self.explained.fetch_add(1, Ordering::SeqCst);
            Ok(Some(
                "the stages as the scheduler would place them".to_string(),
            ))
        }

        fn topology(&self) -> Arc<Topology> {
            Arc::new(Topology::local(ProcessResources::with_cores(4), 0))
        }

        fn classify(
            &self,

            _: &Arc<dyn ExecutionPlan>,

            _: &SessionConfig,
        ) -> Result<Classification> {
            Ok(Classification::local())
        }

        async fn stop(&self) {}
    }

    struct SharedRunner(Arc<PlacingRunner>);

    #[tonic::async_trait]
    impl JobRunner for SharedRunner {
        async fn execute(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<datafusion::execution::SendableRecordBatchStream> {
            self.0.execute(ctx, plan).await
        }

        async fn analyze(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<Analyzed> {
            self.0.analyze(ctx, plan).await
        }

        fn explain(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<Option<String>> {
            self.0.explain(ctx, plan)
        }

        fn topology(&self) -> Arc<Topology> {
            Arc::new(Topology::local(ProcessResources::with_cores(4), 0))
        }

        fn classify(
            &self,

            _: &Arc<dyn ExecutionPlan>,

            _: &SessionConfig,
        ) -> Result<Classification> {
            Ok(Classification::local())
        }

        async fn stop(&self) {}
    }

    #[tokio::test]
    async fn explain_analyze_measures_the_run_of_the_job_runner() -> PlanResult<()> {
        let runner = Arc::new(PlacingRunner::default());
        let context = SessionContext::new_with_config(SessionConfig::new().with_extension(
            Arc::new(JobService::new(Box::new(SharedRunner(Arc::clone(&runner))))),
        ));
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
        )?;
        let source = provider_as_source(Arc::new(MemTable::try_new(schema, vec![vec![batch]])?));
        let logical = LogicalPlanBuilder::scan("t", source, None)?
            .filter(col("k").gt(lit(1_i64)))?
            .build()?;

        let options = ExplainOptions::from_mode(spec::ExplainMode::Analyze);
        let explain =
            explain_string_from_logical_plan(&context, logical.clone(), None, options).await?;
        assert_eq!(runner.analyzed.load(Ordering::SeqCst), 1);
        assert_eq!(runner.explained.load(Ordering::SeqCst), 0);
        assert!(
            explain.output.contains("output_rows=2"),
            "{}",
            explain.output
        );
        assert!(
            explain
                .output
                .contains("== Distributed Plan ==\nthe stages as the workers ran them"),
            "{}",
            explain.output
        );

        let options = ExplainOptions::from_mode(spec::ExplainMode::Simple);
        let explain = explain_string_from_logical_plan(&context, logical, None, options).await?;
        assert_eq!(runner.analyzed.load(Ordering::SeqCst), 1);
        assert_eq!(runner.explained.load(Ordering::SeqCst), 1);
        assert_eq!(runner.executed.load(Ordering::SeqCst), 0);
        assert!(
            explain
                .output
                .contains("the stages as the scheduler would place them"),
            "{}",
            explain.output
        );
        Ok(())
    }

    #[tokio::test]
    async fn explain_repairs_join_distribution_before_executable_validation() -> PlanResult<()> {
        let config = SessionConfig::new()
            .with_target_partitions(4)
            .set_bool("datafusion.optimizer.prefer_hash_join", false);
        let context = SessionContext::new_with_state(
            SessionStateBuilder::new()
                .with_default_features()
                .with_config(config)
                .build(),
        );
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let partitions = [vec![1, 3], vec![2, 4]]
            .into_iter()
            .map(|values| {
                Ok(vec![RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int64Array::from(values))],
                )?])
            })
            .collect::<Result<Vec<_>>>()?;
        let source = provider_as_source(Arc::new(MemTable::try_new(schema, partitions)?));
        let logical = LogicalPlanBuilder::scan("l", Arc::clone(&source), None)?
            .join(
                LogicalPlanBuilder::scan("r", source, None)?.build()?,
                JoinType::Left,
                (vec!["k"], vec!["k"]),
                None,
            )?
            .project(vec![col("l.k").alias("lk"), col("r.k").alias("rk")])?
            .build()?;
        let collected = collect_plan_with(&context, async {
            Ok((logical, Some(vec!["left_key".into(), "right_key".into()])))
        })
        .await?;
        assert!(collected.physical_error.is_none());
        let plan = collected
            .physical_plan
            .as_ref()
            .ok_or_else(|| PlanError::internal("EXPLAIN did not produce a physical plan"))?;
        assert_eq!(plan.schema().field(0).name(), "left_key");
        assert_eq!(plan.schema().field(1).name(), "right_key");
        let mut joins = 0;
        plan.apply(|node| {
            node.check_invariants(InvariantLevel::Executable)?;
            joins += usize::from(node.is::<SortMergeJoinExec>());
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(joins, 1);
        let observed = collected
            .stringified
            .iter()
            .filter_map(|plan| match &plan.plan_type {
                PlanType::OptimizedPhysicalPlan { optimizer_name } => Some(optimizer_name.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let state = context.state();
        assert_eq!(
            observed,
            state
                .physical_optimizers()
                .iter()
                .map(|rule| rule.name())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            collected
                .stringified
                .iter()
                .filter(|plan| matches!(plan.plan_type, PlanType::FinalPhysicalPlan))
                .count(),
            1,
        );
        Ok(())
    }

    #[tokio::test]
    async fn explain_preserves_initial_variants_and_runs_context_rules_once() -> PlanResult<()> {
        for show_statistics in [false, true] {
            for show_schema in [false, true] {
                for enable_rule in [false, true] {
                    let calls = Arc::new(AtomicUsize::new(0));
                    let rules: Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>> = if enable_rule {
                        vec![Arc::new(ContextRule {
                            name: "context_rule",
                            calls: Arc::clone(&calls),
                            fail: false,
                            skip_failed_rules: false,
                        })]
                    } else {
                        vec![]
                    };
                    let config = SessionConfig::new()
                        .set_bool("datafusion.explain.show_statistics", show_statistics)
                        .set_bool("datafusion.explain.show_schema", show_schema)
                        .set_bool("datafusion.optimizer.skip_failed_rules", false);
                    let context = SessionContext::new_with_state(
                        SessionStateBuilder::new()
                            .with_default_features()
                            .with_config(config)
                            .with_statistics_registry(StatisticsRegistry::new())
                            .with_physical_optimizer_rules(rules)
                            .build(),
                    );
                    let logical = LogicalPlanBuilder::empty(false).build()?;
                    let collected =
                        collect_plan_with(&context, async { Ok((logical, None)) }).await?;
                    assert!(collected.physical_error.is_none());
                    assert!(collected.physical_plan.is_some());
                    assert_eq!(calls.load(Ordering::SeqCst), usize::from(enable_rule));
                    let physical = collected
                        .stringified
                        .iter()
                        .filter_map(|plan| match plan.plan_type {
                            PlanType::InitialPhysicalPlan => Some("initial"),
                            PlanType::InitialPhysicalPlanWithStats => Some("stats"),
                            PlanType::InitialPhysicalPlanWithSchema => Some("schema"),
                            PlanType::OptimizedPhysicalPlan { .. } => Some("rule"),
                            PlanType::FinalPhysicalPlan => Some("final"),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let mut expected = vec!["initial"];
                    if !show_statistics {
                        expected.push("stats");
                    }
                    if !show_schema {
                        expected.push("schema");
                    }
                    if enable_rule {
                        expected.push("rule");
                    }
                    expected.push("final");
                    assert_eq!(physical, expected);
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn explain_stops_after_contextual_physical_errors_without_replay() -> PlanResult<()> {
        for skip_failed_rules in [false, true] {
            let failure_calls = Arc::new(AtomicUsize::new(0));
            let later_calls = Arc::new(AtomicUsize::new(0));
            let context = SessionContext::new_with_state(
                SessionStateBuilder::new()
                    .with_default_features()
                    .with_config(
                        SessionConfig::new()
                            .set_bool("datafusion.optimizer.skip_failed_rules", skip_failed_rules),
                    )
                    .with_statistics_registry(StatisticsRegistry::new())
                    .with_physical_optimizer_rules(vec![
                        Arc::new(ContextRule {
                            name: "failing_rule",
                            calls: Arc::clone(&failure_calls),
                            fail: true,
                            skip_failed_rules,
                        }),
                        Arc::new(ContextRule {
                            name: "later_rule",
                            calls: Arc::clone(&later_calls),
                            fail: false,
                            skip_failed_rules,
                        }),
                    ])
                    .build(),
            );
            let logical = LogicalPlanBuilder::empty(false).build()?;
            let collected = collect_plan_with(&context, async { Ok((logical, None)) }).await?;
            assert_eq!(failure_calls.load(Ordering::SeqCst), 1);
            assert_eq!(later_calls.load(Ordering::SeqCst), 0);
            assert!(collected.physical_plan.is_none());
            let expected = PlanError::from(DataFusionError::Context(
                "failing_rule".into(),
                Box::new(DataFusionError::Context(
                    "delegate context".into(),
                    Box::new(DataFusionError::Plan("physical rule failure".into())),
                )),
            ))
            .to_string();
            assert_eq!(collected.physical_error.as_deref(), Some(expected.as_str()));
            let stages = collected
                .stringified
                .iter()
                .filter_map(|plan| match &plan.plan_type {
                    PlanType::OptimizedPhysicalPlan { optimizer_name } => {
                        Some((optimizer_name.as_str(), plan.plan.as_str()))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(
                stages,
                vec![(
                    "failing_rule",
                    "Error during planning: physical rule failure"
                )]
            );
            assert!(
                !collected
                    .stringified
                    .iter()
                    .any(|plan| matches!(plan.plan_type, PlanType::FinalPhysicalPlan))
            );
        }
        Ok(())
    }

    /// Wraps the plan in an alias, as a logical rewriter of the query planner changes a plan.
    struct AliasRewriter;

    #[tonic::async_trait]
    impl LogicalRewriter for AliasRewriter {
        fn name(&self) -> &str {
            "alias_rewriter"
        }

        async fn rewrite(
            &self,
            plan: LogicalPlan,
            _: &dyn Session,
        ) -> Result<Transformed<LogicalPlan>> {
            Ok(Transformed::yes(
                LogicalPlanBuilder::from(plan).alias("rewritten")?.build()?,
            ))
        }
    }

    /// Plans as the session's query planner does: its logical rewriters, then the default
    /// physical planner.
    #[derive(Debug)]
    struct RewritingPlanner;

    #[tonic::async_trait]
    impl QueryPlanner for RewritingPlanner {
        async fn create_physical_plan(
            &self,
            plan: &LogicalPlan,
            session: &dyn Session,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let rewriters: Vec<Box<dyn LogicalRewriter>> = vec![Box::new(AliasRewriter)];
            let plan = rewrite_plan(&rewriters, plan.clone(), session).await?;
            DefaultPhysicalPlanner::default()
                .create_physical_plan(&plan, session)
                .await
        }
    }

    #[tokio::test]
    async fn explain_shows_what_the_query_planners_rewriters_did() -> PlanResult<()> {
        let context = SessionContext::new_with_state(
            SessionStateBuilder::new()
                .with_default_features()
                .with_query_planner(Arc::new(RewritingPlanner))
                .build(),
        );
        let logical = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?.build()?;
        let collected = collect_plan_with(&context, async { Ok((logical, None)) }).await?;
        assert!(collected.physical_error.is_none());
        let steps = collected
            .stringified
            .iter()
            .map(|plan| plan.plan_type.to_string())
            .collect::<Vec<_>>();
        let position = |name: &str| steps.iter().position(|step| step == name);
        let rewritten = position("logical_plan after alias_rewriter");
        let final_logical = position("logical_plan");
        let initial_physical = position("initial_physical_plan");
        assert!(
            rewritten.is_some() && rewritten < final_logical && final_logical < initial_physical,
            "{steps:?}"
        );
        let final_text = collected
            .stringified
            .iter()
            .find(|plan| matches!(plan.plan_type, PlanType::FinalLogicalPlan))
            .map(|plan| plan.plan.to_string())
            .unwrap_or_default();
        assert!(
            final_text.starts_with("SubqueryAlias: rewritten"),
            "{final_text}"
        );
        let explain = explain_from_collected(
            &context,
            collected,
            ExplainOptions::from_mode(spec::ExplainMode::Extended),
        )
        .await?;
        assert!(
            explain
                .output
                .contains("== Optimized Logical Plan ==\nSubqueryAlias: rewritten"),
            "{}",
            explain.output
        );
        Ok(())
    }
}
