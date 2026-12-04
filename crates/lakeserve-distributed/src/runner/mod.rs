//! The job runner that places each query's stages on the cluster's workers.

#[cfg(test)]
mod analyze_tests;
mod background;
mod group_limits;
mod join_pruning;
mod local;
pub(crate) mod ranked_distinct;
mod rerun;
#[cfg(test)]
mod reuse_tests;
#[cfg(test)]
mod write_tests;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, ScalarValue, exec_err};
use datafusion::execution::memory_pool::MemoryLimit;
use datafusion::execution::{SendableRecordBatchStream, SessionStateBuilder};
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::scalar_subquery::ScalarSubqueryExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::future::BoxFuture;
use futures::{StreamExt, TryStreamExt};
use lakeserve_common_datafusion::session::job::{
    Analyzed, JobAnalysis, JobRunner, Replan, WrittenFile,
};
use lakeserve_common_datafusion::session::parallelism::{planning_state, sizing_topology};
use lakeserve_common_datafusion::session::policy::QueryPolicy;
use lakeserve_common_datafusion::session::topology::{
    Classification, ProcessResources, Role, Topology,
};
use lakeserve_common_datafusion::statistics::planning_statistics_registry;
use lakeserve_execution::job_runner::LocalJobRunner;
use lakeserve_execution::kept_rows::reusing_rows;
use lakeserve_execution::memory_pool::{execute_query, query_task_context};
use lakeserve_execution::options::LakeserveOptions;
use lakeserve_execution::pagination::paginate;
use lakeserve_execution::reuse::query_context;
use lakeserve_execution::reuse_rows::{keep_as_result, reuse_subplans};
use lakeserve_execution::shared_subplans::share_subplans;
use lakeserve_iceberg::physical_plan::commit::commit_exec::CommitPermit;
use lakeserve_iceberg::physical_plan::{IcebergCommitExec, IcebergWriterExec};
use lakeserve_physical_plan::barrier::BarrierExec;
use lakeserve_session::error::SessionResult;
use lakeserve_session::session_factory::SessionJobRunnerFactory;
use tokio::sync::OwnedRwLockWriteGuard;

pub use self::background::BackgroundOptions;
use self::background::{Background, RERUN_MEMORY_WAIT, polled_on};
use self::group_limits::explained_group_limits;
pub use self::join_pruning::{JOIN_PRUNING, JoinPruningCounters};
use self::local::{LocalQueries, LocalQuery, prepare_here};
use self::rerun::{
    RERUN_MEMBERSHIP_WAIT, Rerun, fail_when_stalled, final_error, held_while, rerun_once,
    reset_for_rerun,
};
use crate::analyze::{placed_queries, placed_stages};
use crate::cluster::Cluster;
use crate::gather::GatherExec;
use crate::history::observed;
use crate::planner::{
    Distributed, Effects, Reason, distribute, effects, touched_by_join_pruning,
    without_key_summary_scans,
};
use crate::priority::QueryPriority;
use crate::query::QueryEnd;
use crate::resize::sized_for;
use crate::warm::warm_written;

/// Places the stages of each plan on the workers and runs the rest in this process; without a
/// cluster, runs whole plans in this process.
#[derive(Clone)]
struct DistributedJobRunner {
    local: Arc<LocalJobRunner>,
    cluster: Option<Cluster>,
    background: Arc<Background>,
    local_queries: Arc<LocalQueries>,
    /// What this process has, as planning sees it.
    here: ProcessResources,
    warm_written: bool,
    /// The plans that a job run for EXPLAIN ANALYZE ran, if it runs for one.
    analysis: Option<Arc<Analysis>>,
}

/// The plans that a job run for EXPLAIN ANALYZE ran in this process, in the order they started:
/// its scalar subqueries, its runs that failed and were run again, and its last run.
#[derive(Default)]
struct Analysis {
    reuse: Option<Arc<JobAnalysis>>,
    collect_reports: bool,
    runs: Mutex<Vec<Arc<dyn ExecutionPlan>>>,
    /// What join pruning did to the job's plans, a line each.
    join_pruning: Mutex<Vec<String>>,
}

impl Analysis {
    fn runs(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        self.runs
            .lock()
            .map(|runs| runs.clone())
            .unwrap_or_default()
    }
}

/// Drops what the stages of an analysis's runs reported but were not shown, as once its job
/// failed or was cancelled.
struct Unshown<'a> {
    cluster: Option<&'a Cluster>,
    analysis: &'a Analysis,
}

impl Drop for Unshown<'_> {
    fn drop(&mut self) {
        let Some(cluster) = self.cluster else {
            return;
        };
        for run in self.analysis.runs() {
            for (query, _) in placed_queries(&run) {
                cluster.stage_metrics().forget(&query);
            }
        }
    }
}

impl DistributedJobRunner {
    /// Runs `plan` at `priority`, on the workers if it can.
    async fn execute_placed(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        priority: QueryPriority,
        progress: Option<Arc<AtomicU64>>,
        keeps: bool,
    ) -> Result<(SendableRecordBatchStream, bool)> {
        let plan = paging(ctx, plan)?;
        let Some(cluster) = &self.cluster else {
            let (query, running) = self.local_queries.start();
            let plan = prepare_here(ctx, plan, Role::Local, running).await?;
            let (plan, kept) = reusing_subplans(ctx, &plan, Arc::clone(&plan), keeps)?;
            return Ok((
                held_while(self.run_local(ctx, plan, progress).await?, query),
                kept,
            ));
        };
        let version = cluster.membership_version();
        // How this attempt runs, on the workers as here: a rerun after running out of memory set
        // its retry in the session.
        let policy = QueryPolicy {
            background: priority == QueryPriority::Background,
            analyze: self.analysis.as_ref().is_some_and(|a| a.collect_reports),
            ..QueryPolicy::of(ctx.state_ref().read().config())
        };
        let (placed, here) =
            place(cluster, &self.local_queries, ctx, Arc::clone(&plan), policy).await?;
        // The query ends on the workers, and what their stages observed is kept, once its
        // stream is dropped.
        let (placed, kept) = reusing_subplans(ctx, &plan, placed, keeps)?;
        let end = (
            QueryEnd::of(cluster, &placed)?,
            cluster.reports().map(|reports| reports.expect(&placed)),
            here,
        );
        if effects(&plan)? == Effects::Immediate {
            let stream = self
                .run_local(ctx, placed, progress)
                .await
                .map_err(final_error)?;
            let schema = stream.schema();
            let stream = stream.map(|batch| batch.map_err(final_error));
            let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
            return Ok((held_while(stream, end), kept));
        }
        let stream = held_while(self.run_local(ctx, placed, progress.clone()).await?, end);
        let (runner, cluster, ctx) = (self.clone(), cluster.clone(), ctx.clone());
        let rerun = move |_| -> BoxFuture<'static, Result<SendableRecordBatchStream>> {
            Box::pin(async move {
                // The first run consumed the plan's state (join builds, dynamic filters,
                // limits), and the plan holds what it built until reset.
                let plan = reset_for_rerun(plan)?;
                cluster
                    .wait_for_membership_change(version, RERUN_MEMBERSHIP_WAIT)
                    .await;
                let (placed, here) = place(
                    &cluster,
                    &runner.local_queries,
                    &ctx,
                    Arc::clone(&plan),
                    policy,
                )
                .await?;
                let (placed, _) = reusing_subplans(&ctx, &plan, placed, keeps)?;
                let end = (
                    QueryEnd::of(&cluster, &placed)?,
                    cluster.reports().map(|reports| reports.expect(&placed)),
                    here,
                );
                Ok(held_while(
                    runner.run_local(&ctx, placed, progress).await?,
                    end,
                ))
            })
        };
        Ok((rerun_once(stream, Rerun::WorkerLost, rerun), kept))
    }

    /// Runs a query at its priority: a background query starts on the background runtime, under
    /// a shared hold on the gate or `exclusive`, and a task there polls its stream so that what
    /// its operators spawn runs there too. Takes `keeps` and returns what
    /// [`Self::execute_placed`] does.
    async fn execute_at_priority(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        exclusive: Option<OwnedRwLockWriteGuard<()>>,
        keeps: bool,
    ) -> Result<(SendableRecordBatchStream, bool)> {
        // A query that runs alone ran out of memory before; it fails rather than hold the run
        // once it stops making progress.
        let progress = exclusive.is_some().then(Arc::<AtomicU64>::default);
        let stall_timeout = Duration::from_secs(
            LakeserveOptions::of(ctx.state_ref().read().config().options())?
                .distributed
                .rerun_stall_timeout_secs,
        );
        let priority = QueryPriority::of(&plan, self.background.scan_bytes_threshold);
        if priority == QueryPriority::Interactive {
            let (stream, kept) = self
                .execute_placed(ctx, plan, priority, progress.clone(), keeps)
                .await?;
            let stream = held_while(stream, exclusive);
            return Ok((fail_when_stalled(stream, progress, stall_timeout), kept));
        }
        let hold: Box<dyn Send> = match exclusive {
            Some(exclusive) => Box::new(exclusive),
            None => Box::new(self.background.gate.shared().await?),
        };
        let (runner, ctx, counted) = (self.clone(), ctx.clone(), progress.clone());
        let runtime = &self.background.runtime;
        let (stream, kept) = runtime
            .spawn(async move {
                runner
                    .execute_placed(&ctx, plan, priority, counted, keeps)
                    .await
            })
            .await
            .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;
        let stream = polled_on(runtime, stream, hold);
        Ok((fail_when_stalled(stream, progress, stall_timeout), kept))
    }

    /// Evaluates the plan's uncorrelated scalar subqueries first, each as a query of its own, and
    /// returns the plan without the `ScalarSubqueryExec`s that would have evaluated them, so that
    /// their values travel to workers as literals.
    fn evaluate_scalar_subqueries<'a>(
        &'a self,
        ctx: &'a SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> BoxFuture<'a, Result<Arc<dyn ExecutionPlan>>> {
        Box::pin(async move {
            let mut pending = vec![];
            plan.apply(|node| {
                if let Some(exec) = node.downcast_ref::<ScalarSubqueryExec>() {
                    pending.push((exec.subqueries().to_vec(), exec.results().clone()));
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            if pending.is_empty() {
                return Ok(plan);
            }
            // EXPLAIN ANALYZE shows how the query ran, and not its subqueries.
            let unrecorded = &Self {
                analysis: self.analysis.clone().filter(|a| a.reuse.is_none()),
                ..self.clone()
            };
            for (subqueries, results) in pending {
                for subquery in subqueries {
                    let run = |plan: Arc<dyn ExecutionPlan>, keeps| async move {
                        // A subquery may use scalar subqueries of its own.
                        let inner = unrecorded.evaluate_scalar_subqueries(ctx, plan).await?;
                        let inner = unrecorded.admit_group_limits(ctx, inner).await?;
                        unrecorded
                            .execute_at_priority(ctx, inner, None, keeps)
                            .await
                    };
                    let plan = Arc::clone(&subquery.plan);
                    let rows = reusing_rows(ctx, plan, run, None).await?;
                    results.set(subquery.index, scalar_value(rows).await?)?;
                }
            }
            plan.transform_up(|node| {
                Ok(match node.downcast_ref::<ScalarSubqueryExec>() {
                    Some(exec) => Transformed::yes(Arc::clone(exec.input())),
                    None => Transformed::no(node),
                })
            })
            .map(|transformed| transformed.data)
        })
    }
}

impl DistributedJobRunner {
    /// `plan` run in this process, with its operators' batches counted in `progress` if given;
    /// kept, as it runs, if the job runs for EXPLAIN ANALYZE, and what the stages it placed on
    /// workers measure is kept until it is shown.
    async fn run_local(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        progress: Option<Arc<AtomicU64>>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(analysis) = &self.analysis else {
            return match progress {
                Some(progress) => self.local.execute_counting(ctx, plan, progress).await,
                None => self.local.execute(ctx, plan).await,
            };
        };
        if !analysis.collect_reports
            && let Some(reuse) = &analysis.reuse
        {
            return self
                .local
                .execute_with(ctx, plan, progress, Some(reuse))
                .await;
        }
        if let Some(cluster) = &self.cluster {
            for (query, _) in placed_queries(&plan) {
                cluster.stage_metrics().expect(&query);
            }
        }
        let (ran, stream) =
            self.local
                .execute_as_run(ctx, plan, progress, analysis.reuse.as_deref())?;
        if let Ok(mut runs) = analysis.runs.lock() {
            runs.push(ran);
        }
        Ok(stream)
    }
}

impl DistributedJobRunner {
    async fn analyze_job(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        reuse: Option<Arc<JobAnalysis>>,
    ) -> Result<Analyzed> {
        let analysis = Arc::new(Analysis {
            reuse,
            collect_reports: true,
            ..Default::default()
        });
        let runner = Self {
            analysis: Some(Arc::clone(&analysis)),
            ..self.clone()
        };
        let _unshown = Unshown {
            cluster: self.cluster.as_ref(),
            analysis: &analysis,
        };
        // The job runs as it would for its rows, which are dropped; its end ends it on the
        // workers, as any query's does, and stops what still runs for it there.
        runner
            .execute_job(ctx, Arc::clone(&plan), None)
            .await?
            .try_for_each(|_| futures::future::ready(Ok(())))
            .await?;
        let runs = analysis.runs();
        let plan = runs.last().cloned().unwrap_or(plan);
        let mut sections = vec![];
        let pruning = analysis
            .join_pruning
            .lock()
            .map(|lines| lines.clone())
            .unwrap_or_default();
        if !pruning.is_empty() {
            sections.push(format!("Join pruning:\n{}", pruning.join("\n")));
        }
        for (index, run) in runs.iter().enumerate() {
            if index + 1 < runs.len() {
                sections.push(format!(
                    "Job {} of {}, before the last (a scalar subquery, a join build evaluated first, \
                     the keys of the groups a group limit admits, or a run that failed and \
                     ran again):\n{}",
                    index + 1,
                    runs.len(),
                    DisplayableExecutionPlan::with_metrics(run.as_ref()).indent(true),
                ));
            }
            if let Some(cluster) = &self.cluster
                && let Some(stages) = placed_stages(cluster.stage_metrics(), run).await?
            {
                sections.push(stages);
            }
        }
        Ok(Analyzed {
            plan,
            elsewhere: (!sections.is_empty()).then(|| sections.join("\n")),
        })
    }

    /// Runs `plan`, and once more alone if it runs out of memory: the plan `replan` makes then if
    /// given, which plans with what the failed run observed, else `plan` again.
    async fn execute_job(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        replan: Option<Replan>,
    ) -> Result<SendableRecordBatchStream> {
        if effects(&plan)? != Effects::None {
            return self
                .run_job(ctx, plan, replan, false)
                .await
                .map(|(stream, _)| stream);
        }
        let query = query_context(ctx);
        let ctx = query.as_ref().unwrap_or(ctx);
        let metrics = self
            .analysis
            .as_ref()
            .and_then(|a| a.reuse.as_ref())
            .map(|a| a.metrics());
        reusing_rows(
            ctx,
            plan,
            |plan, keeps| self.run_job(ctx, plan, replan, keeps),
            metrics,
        )
        .await
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "scope: without a cluster, this process runs the writes"
    )]
    async fn run_job(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        replan: Option<Replan>,
        keeps: bool,
    ) -> Result<(SendableRecordBatchStream, bool)> {
        let (plan, first_plan, permit, memory) = if effects(&plan)? == Effects::Immediate {
            let barrier = plan.downcast_ref::<BarrierExec>();
            let write = barrier.map_or(&plan, BarrierExec::plan);
            let Some(commit) = write.downcast_ref::<IcebergCommitExec>() else {
                return self.execute_at_priority(ctx, plan, None, false).await;
            };
            if effects(commit.input())? != Effects::Staged {
                return self.execute_at_priority(ctx, plan, None, false).await;
            }
            let permit = Arc::new(CommitPermit::default());
            let first: Arc<dyn ExecutionPlan> =
                Arc::new(commit.clone().with_commit_permit(Some(Arc::clone(&permit))));
            let first = match barrier {
                Some(barrier) => {
                    Arc::new(BarrierExec::new(barrier.preconditions().to_vec(), first))
                        as Arc<dyn ExecutionPlan>
                }
                None => first,
            };
            (Arc::clone(write), first, Some(permit), None)
        } else {
            let plan = if self.cluster.is_some() {
                let plan = self.evaluate_scalar_subqueries(ctx, plan).await?;
                self.admit_group_limits(ctx, plan).await?
            } else {
                plan
            };
            // Keep the small join builds that pruned the scans reserved until the query ends.
            let pruned = self.prune_joins_reporting(ctx, plan).await?;
            if let (Some(analysis), Some(report)) = (&self.analysis, &pruned.report)
                && let Ok(mut lines) = analysis.join_pruning.lock()
            {
                lines.extend(report.lines());
            }
            (Arc::clone(&pruned.plan), pruned.plan, None, pruned.memory)
        };
        // Fanout keeps encoders for many files live together. Two large local writes can
        // exhaust the pool before either finishes a file. Queue only those writers together
        // and retain the slot across a pre-commit retry.
        let fanout = match ctx.runtime_env().memory_pool.memory_limit() {
            MemoryLimit::Finite(pool) if self.cluster.is_none() && permit.is_some() => {
                let threshold = self.background.scan_bytes_threshold.max(pool as u64 / 2);
                if QueryPriority::of(&plan, threshold) == QueryPriority::Background
                    && plan.exists(|node| {
                        Ok(node
                            .downcast_ref::<IcebergWriterExec>()
                            .is_some_and(|writer| {
                                writer.options().requirements.fanout
                                    && writer
                                        .write_context()
                                        .writer_partition_spec
                                        .as_ref()
                                        .is_some_and(|spec| !spec.is_unpartitioned())
                            }))
                    })?
                {
                    Some(self.background.fanout_writes.shared().await?)
                } else {
                    None
                }
            }
            _ => None,
        };
        let (first, kept) = self
            .execute_at_priority(ctx, first_plan, None, keeps)
            .await?;
        let (runner, ctx) = (self.clone(), ctx.clone());
        let rerun = move |error| -> BoxFuture<'static, Result<SendableRecordBatchStream>> {
            Box::pin(async move {
                // A retry revokes the first attempt's permission to publish its files.
                // Keep the planned input snapshots and the statement's snapshot id.
                let replan = if let Some(permit) = permit {
                    if !permit.claim() {
                        return Err(error);
                    }
                    None
                } else {
                    replan
                };
                let plan = match replan {
                    Some(replan) => {
                        let plan = replan().await?;
                        if runner.cluster.is_some() {
                            let plan = runner.evaluate_scalar_subqueries(&ctx, plan).await?;
                            runner.admit_group_limits(&ctx, plan).await?
                        } else {
                            plan
                        }
                    }
                    // The plan's operators hold what the first run built, such as join tables
                    // and their memory, until reset.
                    None => reset_for_rerun(plan)?,
                };
                let Some(exclusive) = runner.background.gate.exclusive(RERUN_MEMORY_WAIT).await
                else {
                    return Err(error);
                };
                let mut state = ctx.state();
                QueryPolicy {
                    memory_retry: true,
                    ..QueryPolicy::of(state.config())
                }
                .install(state.config_mut());
                let ctx = SessionContext::new_with_state(state);
                runner
                    .execute_at_priority(&ctx, plan, Some(exclusive), keeps)
                    .await
                    .map(|(rows, _)| rows)
            })
        };
        let stream = rerun_once(first, Rerun::OutOfMemory, rerun);
        Ok((
            match (memory, fanout) {
                (None, None) => stream,
                holds => held_until_done(stream, holds),
            },
            kept,
        ))
    }
}

/// `stream`, holding `hold` until it is dropped.
fn held_until_done<T: Send + 'static>(
    stream: SendableRecordBatchStream,
    hold: T,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream.map(move |batch| {
            let _ = &hold;
            batch
        }),
    ))
}

#[async_trait::async_trait]
impl JobRunner for DistributedJobRunner {
    async fn execute(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<SendableRecordBatchStream> {
        self.execute_job(ctx, plan, None).await
    }

    async fn execute_analyzed(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        analysis: Arc<JobAnalysis>,
    ) -> Result<SendableRecordBatchStream> {
        let runner = Self {
            analysis: Some(Arc::new(Analysis {
                reuse: Some(analysis),
                ..Default::default()
            })),
            ..self.clone()
        };
        runner.execute_job(ctx, plan, None).await
    }

    async fn execute_replannable(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        replan: Replan,
    ) -> Result<SendableRecordBatchStream> {
        self.execute_job(ctx, plan, Some(replan)).await
    }

    async fn analyze(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Analyzed> {
        self.analyze_job(ctx, plan, None).await
    }

    async fn analyze_reusing(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
        analysis: Arc<JobAnalysis>,
    ) -> Result<Analyzed> {
        self.analyze_job(ctx, plan, Some(analysis)).await
    }

    fn explain(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Option<String>> {
        let Some(cluster) = &self.cluster else {
            return Ok(None);
        };
        let state = planning_state(ctx.state());
        let plan = explained_group_limits(cluster, plan, &state)?;
        // Where the query would run, and why, leads: a query the coordinator keeps whole shows
        // only that, its plan being the one above.
        let (plan, summary) = match distribute(cluster, plan, state.config())? {
            Distributed::Placed { plan, summary } => (plan, summary),
            // A query runs its uncorrelated scalar subqueries first and is placed with their
            // values (`evaluate_scalar_subqueries`), which explaining does not run: where it then
            // goes is not known yet.
            Distributed::Unplaced(_, Some(detail)) if detail.reason == Reason::ScalarSubquery => {
                return Ok(Some(
                    "Placement: decided once its scalar subqueries are evaluated".to_string(),
                ));
            }
            Distributed::Unplaced(why, detail) => {
                return Ok(Some(match detail {
                    Some(detail) => format!("Placement: coordinator ({}: {detail})", why.label()),
                    None => format!("Placement: coordinator ({})", why.label()),
                }));
            }
        };
        let show_statistics = state.config_options().explain.show_statistics;
        let registry = planning_statistics_registry(&state);
        let render = |plan: &dyn ExecutionPlan, one_line: bool| {
            let display = displayable(plan)
                .set_show_statistics(show_statistics)
                .set_statistics_registry(registry.cloned().unwrap_or_default());
            if one_line {
                display.one_line().to_string()
            } else {
                display.indent(true).to_string()
            }
        };
        let mut text = format!("Placement: {summary}\n");
        text.push_str(&render(plan.as_ref(), false));
        plan.apply(|node| {
            if let Some(gather) = node.downcast_ref::<GatherExec>() {
                text.push_str("\nStage of ");
                text.push_str(&render(gather, true));
                text.push_str(&render(gather.stage().as_ref(), false));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Some(text))
    }

    fn topology(&self) -> Arc<Topology> {
        crate::topology::snapshot(
            self.cluster.as_ref(),
            self.here,
            self.local_queries.running(),
        )
    }

    fn classify(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        config: &SessionConfig,
    ) -> Result<Classification> {
        match &self.cluster {
            Some(cluster) => crate::planner::classify(
                cluster,
                plan,
                &LakeserveOptions::of(config.options())?.distributed,
            ),
            None => Ok(Classification::local()),
        }
    }

    async fn stop(&self) {
        self.local.stop().await
    }

    fn written(&self, files: Vec<WrittenFile>) {
        if let Some(cluster) = self.cluster.as_ref().filter(|_| self.warm_written) {
            warm_written(cluster, &files);
        }
    }
}

/// Creates each session's job runner, all sharing the cluster and how background queries run.
pub struct DistributedJobRunnerFactory {
    cluster: Option<Cluster>,
    background: Arc<Background>,
    local_queries: Arc<LocalQueries>,
    here: ProcessResources,
    warm_written: bool,
}

impl DistributedJobRunnerFactory {
    /// Runners that place stages on `cluster`, or without one, run every query in this process.
    pub fn new(cluster: Option<Cluster>, background: BackgroundOptions) -> Self {
        Self::new_with_background_limit(cluster, background, 0)
    }

    /// Caps concurrent background queries. Zero leaves their concurrency to overall admission.
    #[expect(
        clippy::disallowed_methods,
        reason = "scope: until the node says what it has, this process's cores"
    )]
    pub fn new_with_background_limit(
        cluster: Option<Cluster>,
        background: BackgroundOptions,
        max_running: u16,
    ) -> Self {
        Self {
            cluster,
            background: Arc::new(Background::new(background, max_running)),
            local_queries: Arc::default(),
            // scope: until the node says what it has, this process's cores and nothing else.
            here: ProcessResources::with_cores(
                std::thread::available_parallelism().map_or(1, |n| n.get()),
            ),
            warm_written: true,
        }
    }

    /// What this process has: the resources its node runs queries with.
    pub fn with_resources(mut self, here: ProcessResources) -> Self {
        self.here = here;
        self
    }

    /// Whether the workers that own the ranges of the data files that a commit added read them
    /// into their block caches; they do by default.
    pub fn with_written_files_warmed(mut self, warm: bool) -> Self {
        self.warm_written = warm;
        self
    }
}

impl SessionJobRunnerFactory for DistributedJobRunnerFactory {
    fn create(&self, session_id: String) -> SessionResult<Box<dyn JobRunner>> {
        Ok(Box::new(DistributedJobRunner {
            // Each query runs in a memory pool of its own within the server's, and what it
            // allocates counts toward it. Once it has run to its end, what its scans and joins
            // output is kept for planning later queries.
            local: Arc::new(LocalJobRunner::with_prepared_execution(
                session_id,
                |ctx, plan| {
                    let state = SessionStateBuilder::new_from_existing(ctx.state());
                    let task = query_task_context(state)?;
                    let (plan, ranges) = crate::repeated_reads::share(&task, plan)?;
                    Ok(((task, ranges), plan))
                },
                |ctx, plan, (task, ranges)| {
                    let stream = execute_query(Arc::clone(&plan), task)?;
                    let stream = match ranges {
                        Some(ranges) => held_while(stream, ranges),
                        None => stream,
                    };
                    Ok(observed(ctx, plan, stream))
                },
            )),
            cluster: self.cluster.clone(),
            background: Arc::clone(&self.background),
            local_queries: Arc::clone(&self.local_queries),
            here: self.here,
            warm_written: self.warm_written,
            analysis: None,
        }))
    }
}

/// The plan with its stages placed on the cluster, or if none can be, the plan as this process
/// runs it whole, with the query counted among those running here until the count is dropped.
///
/// The plan was planned in the partitions of the workers, as [`planning_state`] sets the session's
/// options; one that runs here instead runs in this process's, as a coordinator without workers
/// would have planned it, and reads its scans as such a coordinator does.
async fn place(
    cluster: &Cluster,
    local_queries: &Arc<LocalQueries>,
    ctx: &SessionContext,
    plan: Arc<dyn ExecutionPlan>,
    policy: QueryPolicy,
) -> Result<(Arc<dyn ExecutionPlan>, Option<LocalQuery>)> {
    let state = ctx.state();
    let partitions = state.config().target_partitions();
    let planned = sizing_topology(state.config()).map_or(partitions, |topology| {
        topology.plan_partitions(topology.default_class())
    });
    let mut session = state.config().clone();
    policy.install(&mut session);
    let options = session.options_mut();
    options.execution.target_partitions = planned;
    let (follows, rows_inline_max) = {
        let distributed = &LakeserveOptions::of(options)?.distributed;
        (
            distributed.key_summary_follows_pruning,
            distributed.replicated_rows_inline_max_size,
        )
    };
    // On workers the summaries of join keys prune only where join pruning put a join beside the
    // scan its filter reaches, or prunes a scan itself: elsewhere the join and the scan are in
    // different stages, and the summaries and the bounds they need cost without pruning.
    let worker_plan = if follows
        && options.optimizer.hash_join_key_summary_pushdown
        && !touched_by_join_pruning(&plan, rows_inline_max)?
    {
        options.optimizer.hash_join_key_summary_pushdown = false;
        without_key_summary_scans(Arc::clone(&plan))?
    } else {
        Arc::clone(&plan)
    };
    let why = match distribute(cluster, worker_plan, &session)? {
        Distributed::Unplaced(why, detail) => {
            if let Some(detail) = detail {
                log::debug!("no part of a query runs on the workers: {detail}");
            }
            why
        }
        Distributed::Placed {
            plan: placed,
            summary,
        } => {
            log::debug!("a query runs on the workers: {summary}");
            cluster.placements().placed(&summary);
            // What stays here above the gathers is prepared as any piece of a plan is; the walk
            // stops at the gathers, whose stages the workers prepare. The rewrites run after the
            // physical optimizer, as the cut did: the plan is checked again, and runs as cut if it
            // fails.
            let prepared = prepare_here(
                ctx,
                Arc::clone(&placed),
                Role::CoordinatorRemainder,
                local_queries.running(),
            )
            .await?;
            let placed = match check_plan_tree_sanity(&prepared, &state.config_options().optimizer)
            {
                Ok(_) => prepared,
                Err(e) => {
                    log::warn!("running the coordinator's part of a plan unprepared: {e}");
                    placed
                }
            };
            return Ok((placed, None));
        }
    };
    log::debug!("a query runs whole on the coordinator: {}", why.label());
    cluster.placements().unplaced(why);
    let plan = sized_for(plan, planned, partitions, state.config_options())?;
    let (query, running) = local_queries.start();
    let plan = prepare_here(ctx, plan, Role::Local, running).await?;
    Ok((plan, Some(query)))
}

/// `plan` with the page of rows that it returns cut from a window of them, which the queries of
/// the other pages of the window take, if the session of `ctx` pages so and `plan` writes
/// nothing: see [`paginate`]. Before the plan is placed, so that the stages under the window
/// compute all of its rows, and the coordinator keeps them.
fn paging(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if effects(&plan)? != Effects::None {
        return Ok(plan);
    }
    let state = ctx.state_ref();
    let state = state.read();
    paginate(plan, state.config().options())
}

/// Whether `node` gathers the rows of a stage, which the workers computed.
fn gathers(node: &Arc<dyn ExecutionPlan>) -> bool {
    node.is::<GatherExec>()
}

/// `placed`, the plan of `statement` as this process is about to run it, with the parts whose
/// rows the session of `ctx` keeps and takes marked as such. No part of a statement that writes
/// is: it computes the rows it reads, though its hash joins still take the tables that earlier
/// queries built.
///
/// With `keeps`, the session keeps the rows that the plan returns as those of a query, and
/// this returns whether one of the parts keeps them as such (see [`keep_as_result`]): then no
/// one else need keep them.
fn reusing_subplans(
    ctx: &SessionContext,
    statement: &Arc<dyn ExecutionPlan>,
    placed: Arc<dyn ExecutionPlan>,
    keeps: bool,
) -> Result<(Arc<dyn ExecutionPlan>, bool)> {
    let state = ctx.state_ref();
    let state = state.read();
    let options = state.config().options();
    let reuse = &LakeserveOptions::of(options)?.reuse;
    let read_only = effects(statement)? == Effects::None;
    // A part that the plan computes more than once is computed once, whatever is kept beyond the
    // query.
    let placed = match read_only {
        true => share_subplans(placed, options, &gathers)?,
        false => placed,
    };
    if !reuse.enabled || !reuse.subplans || !read_only {
        return Ok((placed, false));
    }
    let placed = reuse_subplans(placed, options, &gathers)?;
    let kept = keeps && keep_as_result(&placed);
    Ok((placed, kept))
}

/// The value of a scalar subquery: NULL for no row, an error for more than one.
async fn scalar_value(mut stream: SendableRecordBatchStream) -> Result<ScalarValue> {
    let data_type = stream.schema().field(0).data_type().clone();
    let mut value = None;
    while let Some(batch) = stream.next().await.transpose()? {
        if batch.num_rows() == 0 {
            continue;
        }
        if value.is_some() || batch.num_rows() > 1 {
            return exec_err!(
                "SCALAR_SUBQUERY_TOO_MANY_ROWS: scalar subquery returned more than one row"
            );
        }
        value = Some(ScalarValue::try_from_array(batch.column(0), 0)?);
    }
    match value {
        Some(value) => Ok(value),
        None => ScalarValue::try_from(&data_type),
    }
}
