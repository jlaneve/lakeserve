use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, Statistics, internal_err, plan_err};
use datafusion::config::ConfigOptions;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{
    Distribution, OrderingRequirements, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{
    CardinalityEffect, InvariantLevel, check_default_invariants,
};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase, FilterPushdownPropagation,
};
use datafusion::physical_plan::fingerprint::{Fingerprinter, NoFingerprint, NodeFingerprint};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sort_pushdown::SortOrderPushdownResult;
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, InputDistributionRequirements, LimitBehavior,
    PlanProperties,
};
use datafusion_proto::protobuf::PhysicalPlanNode;
use fastrace::Span;
use fastrace_futures::StreamExt;
use lakeserve_common::telemetry::SpanAttribute;
use lakeserve_common_datafusion::utils::items::ItemTaker;

#[derive(Debug, Clone, Default)]
pub struct TracingExecOptions {
    pub session_id: Option<String>,
    /// Counts the batches that the plan's operators return, for watching a query's progress.
    pub progress: Option<Arc<AtomicU64>>,
}

/// `plan` with each node wrapped in a [`TracingExec`].
pub fn trace_execution_plan(
    plan: Arc<dyn ExecutionPlan>,
    options: TracingExecOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform(|inner| {
        let traced = TracingExec::new(inner, options.clone());
        Ok(Transformed::yes(Arc::new(traced) as Arc<dyn ExecutionPlan>))
    })
    .data()
}

/// A physical execution plan wrapper that emits a trace span for each operation during query
/// execution.
///
/// This wrapper should only be injected to optimized physical plans right before query
/// execution. Many of its [`ExecutionPlan`] methods only have placeholder implementations, so
/// physical optimizers may break or become ineffective if it ever participates in physical
/// optimization.
#[derive(Debug)]
pub struct TracingExec {
    inner: Arc<dyn ExecutionPlan>,
    options: TracingExecOptions,
}

impl TracingExec {
    pub fn new(inner: Arc<dyn ExecutionPlan>, options: TracingExecOptions) -> Self {
        Self { inner, options }
    }

    /// A wrapper with the same options around `inner`.
    fn with_inner(&self, inner: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        Arc::new(Self::new(inner, self.options.clone()))
    }
}

impl DisplayAs for TracingExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        self.inner.fmt_as(t, f)
    }
}

#[warn(clippy::missing_trait_methods)]
impl ExecutionPlan for TracingExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
        Some(self.inner.as_ref())
    }

    fn hash_data(&self, state: &mut dyn std::hash::Hasher) {
        self.inner.hash_data(state)
    }

    fn fingerprint(&self, _state: &mut Fingerprinter) -> Result<NodeFingerprint, NoFingerprint> {
        // Passes on the rows of the node it traces, which is its input.
        let Self {
            inner: _,
            options: _,
        } = self;
        Ok(NodeFingerprint::Transparent)
    }

    fn output_reused(&self, _rows: &[RecordBatch], _context: &Arc<TaskContext>) -> Result<()> {
        // The node it traces is told of the rows after it, and does not run either.
        Ok(())
    }

    fn not_run(&self, _context: &Arc<TaskContext>) -> Result<()> {
        // The node it traces is told after it.
        Ok(())
    }

    fn partitions_by_fingerprint(&self) -> bool {
        self.inner.partitions_by_fingerprint()
    }

    fn static_name() -> &'static str
    where
        Self: Sized,
    {
        "TracingExec"
    }

    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.inner.properties()
    }

    fn check_invariants(&self, check: InvariantLevel) -> Result<()> {
        check_default_invariants(self, check)
    }

    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        Vec::new()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::UnspecifiedDistribution]
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![Distribution::UnspecifiedDistribution])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![None]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.inner]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self.with_inner(children.one()?))
    }

    fn with_new_children_and_same_properties(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self.with_inner(children.one()?))
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self.with_inner(Arc::clone(&self.inner)))
    }

    fn repartitioned(
        &self,
        _target_partitions: usize,
        _config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        Ok(None)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let span = Span::enter_with_local_parent(self.inner.name().to_string())
            .with_property(|| (SpanAttribute::EXECUTION_PARTITION, partition.to_string()));
        let span = if let Some(session_id) = self.options.session_id.clone() {
            span.with_property(|| (SpanAttribute::SESSION_ID, session_id))
        } else {
            span
        };
        let stream = {
            let _guard = span.set_local_parent();
            self.inner.execute(partition, context)?
        };
        let schema = stream.schema();
        let stream = stream.in_span(span);
        Ok(match &self.options.progress {
            Some(progress) => {
                let progress = Arc::clone(progress);
                Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    futures::StreamExt::inspect(stream, move |_| {
                        progress.fetch_add(1, Ordering::Relaxed);
                    }),
                ))
            }
            None => Box::pin(RecordBatchStreamAdapter::new(schema, stream)),
        })
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.inner.metrics()
    }

    #[expect(
        deprecated,
        reason = "TracingExec transparently exposes legacy child statistics"
    )]
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        self.inner.partition_statistics(partition)
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        match input_stats {
            [inner] => Ok(Arc::clone(inner)),
            _ => plan_err!(
                "TracingExec expected statistics for one input, but got {}",
                input_stats.len()
            ),
        }
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }

    fn limit_behavior(&self) -> LimitBehavior {
        LimitBehavior::Stops
    }

    fn with_fetch(&self, _limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        None
    }

    fn fetch(&self) -> Option<usize> {
        None
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn try_swapping_with_projection(
        &self,
        _projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        Ok(None)
    }

    fn with_preserve_order(&self, _preserve_order: bool) -> Option<Arc<dyn ExecutionPlan>> {
        None
    }

    fn try_to_proto(
        &self,
        _ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<PhysicalPlanNode>> {
        Ok(None)
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        Ok(FilterDescription::all_unsupported(
            &parent_filters,
            &[&self.inner],
        ))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        Ok(FilterPushdownPropagation::if_all(child_pushdown_result))
    }

    fn with_new_state(&self, _state: Arc<dyn Any + Send + Sync>) -> Option<Arc<dyn ExecutionPlan>> {
        None
    }

    fn try_pushdown_sort(
        &self,
        _order: &[PhysicalSortExpr],
    ) -> Result<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        Ok(SortOrderPushdownResult::Unsupported)
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::expressions::lit;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::fingerprint::{Fingerprint, fingerprint_plan, no_rule};

    use super::*;

    #[test]
    fn a_traced_plan_has_the_fingerprints_of_the_plan() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(
            lit(true),
            Arc::new(EmptyExec::new(schema)),
        )?);
        let traced = trace_execution_plan(Arc::clone(&plan), TracingExecOptions::default())?;
        let salt = Fingerprint::from_bytes([0; 16]);
        let expected = fingerprint_plan(plan.as_ref(), &salt, &no_rule);
        let traced = fingerprint_plan(traced.as_ref(), &salt, &no_rule);
        assert!(expected.fingerprint.is_ok());
        assert_eq!(traced.fingerprint, expected.fingerprint);
        Ok(())
    }
}

/// The plan that [`trace_execution_plan`] traced as it ran, for display: without its tracing
/// wrappers, each node showing the metrics of the operator that ran. Displaying the traced plan
/// itself would show each operator twice, and stripping the wrappers by rewriting the plan
/// would make new operators, without the metrics of those that ran.
pub fn traced_plan_as_run(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let mut node = plan;
    while let Some(traced) = (node.as_ref() as &dyn Any).downcast_ref::<TracingExec>() {
        node = &traced.inner;
    }
    let children = node
        .children()
        .into_iter()
        .map(traced_plan_as_run)
        .collect();
    Arc::new(PlanAsRun {
        node: Arc::clone(node),
        children,
    })
}

/// A node of a plan that ran, as [`traced_plan_as_run`] shows it; it displays, and does not run.
#[derive(Debug)]
struct PlanAsRun {
    node: Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
}

impl DisplayAs for PlanAsRun {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        self.node.fmt_as(t, f)
    }
}

impl ExecutionPlan for PlanAsRun {
    fn name(&self) -> &str {
        self.node.name()
    }

    fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
        Some(self.node.as_ref())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.node.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.children.iter().collect()
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.node.apply_expressions(f)
    }

    fn replace_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        internal_err!("a plan that ran is only displayed")
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        internal_err!("a plan that ran is only displayed")
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.node.metrics()
    }

    #[expect(
        deprecated,
        reason = "the node that ran exposes its legacy statistics as it is"
    )]
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        self.node.partition_statistics(partition)
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        self.node.statistics_from_inputs(input_stats, args)
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        self.node.child_stats_requests(partition)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        internal_err!("a plan that ran is only displayed")
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{Int32Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::display::DisplayableExecutionPlan;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::SessionContext;

    use super::*;

    #[tokio::test]
    async fn a_traced_plan_shows_each_operator_once_with_what_it_measured() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let partitions = [vec![batch.clone()], vec![batch]];
        let scan = MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(scan));
        let traced = trace_execution_plan(plan, TracingExecOptions::default()).unwrap();
        let rows = collect(Arc::clone(&traced), SessionContext::new().task_ctx())
            .await
            .unwrap();
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);

        let ran = traced_plan_as_run(&traced);
        assert!(ran.is::<CoalescePartitionsExec>());
        let shown = DisplayableExecutionPlan::with_metrics(ran.as_ref())
            .indent(true)
            .to_string();
        let lines = shown.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 2, "{shown}");
        assert!(lines[0].starts_with("CoalescePartitionsExec"), "{shown}");
        assert!(lines[0].contains("output_rows=6"), "{shown}");
        assert!(
            lines[1].trim_start().starts_with("DataSourceExec"),
            "{shown}"
        );
        // As EXPLAIN ANALYZE shows it, with statistics and schema too.
        let full = DisplayableExecutionPlan::with_metrics(ran.as_ref())
            .set_show_statistics(true)
            .set_show_schema(true)
            .indent(true)
            .to_string();
        assert!(full.contains("statistics=[Rows=Exact(6)"), "{full}");
        assert!(full.contains("schema=[a:Int32]"), "{full}");
        // The traced plan itself shows each operator twice.
        let traced_lines = displayable(traced.as_ref()).indent(true).to_string();
        assert_eq!(traced_lines.lines().count(), 4);
    }
}
