//! Group limits on a cluster.
//!
//! A group limit admits the first groups that the partitions of one process see (see
//! [`GroupLimitExec`]), which a query that runs whole on one worker, or here, keeps as planned,
//! unless the statistics of its input estimate so few groups that aggregating all of them costs
//! about what filtering the rows of some would.
//! The partial aggregations of a query that fans out run on several workers, which would each
//! admit other groups and drop the rows of the groups that others admitted. Such a query runs a
//! query of the keys of `n` groups first, which stops once its partitions have seen that many,
//! and the limit then admits the groups of those keys on every worker, with the scans below it
//! filtered by the values they take. A `GROUP BY ... LIMIT n` without an ordering may return any
//! `n` groups, each with its aggregates over all of its rows, and the admitted groups keep all
//! their rows wherever they are.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::concat_batches;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{JoinType, Result, Statistics, internal_datafusion_err};
use datafusion::datasource::physical_plan::{FileScanConfig, FileScanConfigBuilder, FileSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::SessionState;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{DynamicFilterPhysicalExpr, Literal, lit};
use datafusion::physical_expr::utils::{collect_columns, conjunction, split_conjunction};
use datafusion::physical_expr_common::physical_expr::snapshot_physical_expr;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, LimitOptions, PhysicalGroupBy,
};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, displayable,
};
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use lakeserve_common_datafusion::scan::parquet_scan;
use lakeserve_common_datafusion::session::parallelism::planning_state;
use lakeserve_common_datafusion::session::topology::PlacementClass;
use lakeserve_common_datafusion::statistics::planning_statistics_registry;
use lakeserve_common_datafusion::utils::plan::node_id;
use lakeserve_execution::group_limit::GroupLimitExec;
use lakeserve_execution::options::{DistributedOptions, LakeserveOptions};
use tokio::time::timeout;

use super::DistributedJobRunner;
use crate::analyze::placed_queries;
use crate::cluster::Cluster;
use crate::key_outcomes::KeyOutcome;
use crate::planner::classify;

type Plan = Arc<dyn ExecutionPlan>;

/// The groups that the query of keys must find for each group that a limit admits (see
/// [`wanted_keys`]). Admitting some groups adds a filter of every row, which the aggregation of
/// the rows of the others must outweigh: with fewer groups, which hold more of the rows each,
/// aggregating all of them costs about what the filter would, and the limit is taken out.
const GROUPS_PER_ADMITTED: usize = 4;

/// The groups that the query of keys must find at least: the hash table of fewer stays in a
/// core's caches, and aggregating all of them costs about what filtering their rows would.
const MIN_GROUPS: usize = 1024;

/// The rows that the query of keys reads, over all the partitions, for each key it looks for, and
/// the rows it reads of each partition at least (see [`key_rows`]).
const KEY_ROWS_PER_WANTED: usize = 8;
const MIN_KEY_ROWS: usize = 256;

/// The rows that the planner estimates a join's collected side has at most for the query of keys
/// to read through the join: it builds the side whole before it reads its first row, and builds
/// it again for the plan.
const MAX_KEY_QUERY_BUILD_ROWS: usize = 1 << 20;

impl DistributedJobRunner {
    /// `plan` with each of its group limits whose input a query of keys reads cheaply (see
    /// [`streams`]) admitting the groups of the first keys that such a query, run first, returns,
    /// if the plan fans out to several workers: see the module's documentation. A limit whose
    /// query returns fewer keys than it looks for ([`wanted_keys`]) is taken out, as the groups
    /// are then too few, or too sparse in the rows the query read, for it to spare much; so is
    /// one whose input the statistics say has fewer groups than that (see [`estimated_groups`]),
    /// wherever the plan runs. One whose query fails stays as planned, and so builds every group
    /// on several workers, as do the others.
    pub(super) async fn admit_group_limits(
        &self,
        ctx: &SessionContext,
        plan: Plan,
    ) -> Result<Plan> {
        let Some(cluster) = &self.cluster else {
            return Ok(plan);
        };
        if !plan.exists(|node| Ok(admits_as_seen(node)))? {
            return Ok(plan);
        }
        let options = {
            let state = ctx.state_ref();
            let state = state.read();
            LakeserveOptions::of(state.config().options())?
                .distributed
                .clone()
        };
        let state = planning_state(ctx.state());
        let plan = without_limits_of_few_groups(plan, &state, true)?;
        if !options.group_limit_key_query || !has_limit_by_key_query(&plan, &state)? {
            return Ok(plan);
        }
        let Some(workers) = fanned_out_workers(cluster, &plan, &options)? else {
            return Ok(plan);
        };
        let max_rows = options.group_limit_key_rows.max(1);
        let budget = Duration::from_millis(options.group_limit_key_query_ms.max(1));
        let memory = Duration::from_secs(options.group_limit_key_memory_secs);
        let remembered = !memory.is_zero();
        let mut plan = plan;
        let mut failed = HashSet::new();
        // The limits under others first: the query of the keys of one above reads their rows.
        while let Some(node) = next_limit_by_key_query(&plan, &failed, &state) {
            let limit = node
                .downcast_ref::<GroupLimitExec>()
                .ok_or_else(|| internal_datafusion_err!("a group limit is not one"))?;
            // A query of the same keys that took its limit out before takes this one out too.
            let key = remembered.then(|| outcome_key(limit));
            if let Some(key) = key
                && let Some(outcome) = cluster.key_outcomes().recent(key, memory)
                && outcome.takes_out(wanted_keys(limit))
            {
                log::debug!(
                    "a group limit of {} is taken out: a query of the same keys found {outcome:?}",
                    limit.limit()
                );
                limit.keep_all();
                plan = substitute(plan, &node, limit.input())?;
                plan = settle_scan_filters(plan, &produced_filters(&node))?;
                continue;
            }
            let started = Instant::now();
            let rows = key_rows(limit, workers, max_rows);
            let recorded = self.recorded_runs();
            let keys = match timeout(budget, self.query_keys(ctx, limit, rows)).await {
                Ok(Ok(keys)) => keys,
                Ok(Err(e)) => {
                    self.forget_runs_since(recorded);
                    log::warn!(
                        "the query of the keys of a group limit failed, and the aggregation \
                         builds every group: {e}"
                    );
                    failed.insert(node_id(&node));
                    continue;
                }
                Err(_) => {
                    self.forget_runs_since(recorded);
                    if let Some(key) = key {
                        cluster.key_outcomes().record(key, KeyOutcome::NoAnswer);
                    }
                    log::debug!(
                        "the query of the keys of a group limit of {} ran past {budget:?}, and \
                         the aggregation builds every group",
                        limit.limit()
                    );
                    failed.insert(node_id(&node));
                    continue;
                }
            };
            log::debug!(
                "the query of keys of a group limit of {} found {} of the {} it looks for in {:?}",
                limit.limit(),
                keys.num_rows(),
                wanted_keys(limit),
                started.elapsed()
            );
            let replacement: Plan = if keys.num_rows() < wanted_keys(limit) {
                if let Some(key) = key {
                    let found = keys.num_rows();
                    cluster
                        .key_outcomes()
                        .record(key, KeyOutcome::TooFew { found });
                }
                limit.keep_all();
                Arc::clone(limit.input())
            } else {
                if let Some(key) = key {
                    cluster.key_outcomes().forget(key);
                }
                match limit.admit(keys.slice(0, limit.limit())) {
                    Ok(admitted) => Arc::new(admitted),
                    Err(e) => {
                        log::warn!(
                            "the keys of a group limit could not be admitted, and the \
                             aggregation builds every group: {e}"
                        );
                        failed.insert(node_id(&node));
                        continue;
                    }
                }
            };
            plan = substitute(plan, &node, &replacement)?;
            plan = settle_scan_filters(plan, &produced_filters(&node))?;
        }
        Ok(plan)
    }

    /// The runs that an analysis of the job holds so far.
    fn recorded_runs(&self) -> usize {
        self.analysis
            .as_ref()
            .map_or(0, |analysis| analysis.runs().len())
    }

    /// Leaves the runs that the analysis of the job recorded after the first `kept` out of it,
    /// with what their stages would report: a query of keys that was stopped, by its time running
    /// out or by an error, ran them, and its stages report nothing more. EXPLAIN ANALYZE would
    /// otherwise wait for their metrics.
    fn forget_runs_since(&self, kept: usize) {
        let (Some(analysis), Some(cluster)) = (&self.analysis, &self.cluster) else {
            return;
        };
        let Ok(mut runs) = analysis.runs.lock() else {
            return;
        };
        let kept = kept.min(runs.len());
        for run in runs.drain(kept..) {
            for (query, _) in placed_queries(&run) {
                cluster.stage_metrics().forget(&query);
            }
        }
    }

    /// The keys of at most [`wanted_keys`] groups of the input of `limit`, which a query that
    /// reads at most `rows` rows of each partition of it returns.
    async fn query_keys(
        &self,
        ctx: &SessionContext,
        limit: &GroupLimitExec,
        rows: usize,
    ) -> Result<RecordBatch> {
        let query = key_query(limit, rows)?;
        let schema = query.schema();
        // Batches of at most the rows it reads of a partition: a scan that filters fills each of
        // its batches whole, and would read many more rows for one under a selective filter.
        let mut state = ctx.state();
        let batch_size = state.config().batch_size().min(rows).max(1);
        state
            .config_mut()
            .options_mut()
            .set("datafusion.execution.batch_size", &batch_size.to_string())?;
        let ctx = SessionContext::new_with_state(state);
        let (stream, _) = self.execute_at_priority(&ctx, query, None, false).await?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        Ok(concat_batches(&schema, &batches)?)
    }
}

/// The keys that the query of keys of `limit` looks for: [`GROUPS_PER_ADMITTED`] for each group it
/// admits, and [`MIN_GROUPS`] at least.
fn wanted_keys(limit: &GroupLimitExec) -> usize {
    limit
        .limit()
        .saturating_mul(GROUPS_PER_ADMITTED)
        .max(MIN_GROUPS)
}

/// The query of the keys of at most [`wanted_keys`] groups of the input of `limit`, which reads
/// at most `rows` rows of each of its partitions: a grouping without aggregates under a limit,
/// whose partial aggregation of each partition stops once it has seen that many groups.
// DataFusion keeps the soft limit of a grouping without aggregates internal to its optimizer
// (`try_optimize_distinct_soft_limit`); `with_limit_options` sets it on plans built by hand.
#[expect(deprecated)]
fn key_query(limit: &GroupLimitExec, rows: usize) -> Result<Plan> {
    let wanted = wanted_keys(limit);
    // A copy of the input that runs apart from the plan: the plan runs it again, as it was.
    let input = reset_plan_states(Arc::clone(limit.input()))?;
    let schema = input.schema();
    let capped: Plan = Arc::new(LocalLimitExec::new(input, rows));
    let groups = PhysicalGroupBy::new_single(
        limit
            .groups()
            .iter()
            .enumerate()
            .map(|(index, group)| (Arc::clone(group), format!("key_{index}")))
            .collect(),
    );
    let first = Some(LimitOptions::new(wanted));
    let partial = AggregateExec::try_new(
        AggregateMode::Partial,
        groups.clone(),
        vec![],
        vec![],
        capped,
        Arc::clone(&schema),
    )?
    .with_limit_options(first);
    let gathered = Arc::new(CoalescePartitionsExec::new(Arc::new(partial)));
    let keys = AggregateExec::try_new(
        AggregateMode::Final,
        groups.as_final(),
        vec![],
        vec![],
        gathered,
        schema,
    )?
    .with_limit_options(first);
    Ok(Arc::new(GlobalLimitExec::new(
        Arc::new(keys),
        0,
        Some(wanted),
    )))
}

/// Whether `limit` admits the groups that a query of their keys returns on a cluster: it admits
/// those its partitions see, and its input reads what it reads as it yields rows, so that the
/// query reads little of it.
fn by_key_query(limit: &GroupLimitExec, state: &SessionState) -> bool {
    limit.admits_as_seen() && limit.limit() > 0 && streams(limit.input(), state)
}

/// Whether `plan` yields rows from its scans of files as it reads them, so that a query that
/// stops after a number of its rows reads few more: it filters, projects or combines rows one by
/// one, or probes a join whose build side does so itself, as a join that builds a small side
/// on every worker does. An exchange, an aggregation or a sort would read all of its input
/// first, as would a join that exchanges both sides.
fn streams(plan: &Plan, state: &SessionState) -> bool {
    // A node that keeps some rows only stops the query of keys early anyway.
    if plan.fetch().is_some() {
        return false;
    }
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        return scan
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .is_some();
    }
    // A join whose rows each come of a row of its probe side as it reads it, over a build side
    // small enough to build again; one that returns rows of its build side would return them
    // once it has read all of its probe side.
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return *join.partition_mode() == PartitionMode::CollectLeft
            && matches!(
                join.join_type(),
                JoinType::Inner | JoinType::Right | JoinType::RightSemi | JoinType::RightAnti
            )
            && statistics_of(join.left(), state)
                .and_then(|statistics| statistics.num_rows.get_value().copied())
                .is_some_and(|rows| rows <= MAX_KEY_QUERY_BUILD_ROWS)
            && streams(join.left(), state)
            && streams(join.right(), state);
    }
    let passes = plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan
            .downcast_ref::<CoalescePartitionsExec>()
            .is_some_and(|coalesce| coalesce.fetch().is_none())
        || plan.is::<CooperativeExec>()
        || plan.is::<UnionExec>()
        || plan
            .downcast_ref::<GroupLimitExec>()
            .is_some_and(|limit| !limit.admits_as_seen())
        || plan.downcast_ref::<RepartitionExec>().is_some_and(|r| {
            matches!(r.partitioning(), Partitioning::RoundRobinBatch(_)) && !r.preserve_order()
        });
    passes
        && plan
            .children()
            .into_iter()
            .all(|child| streams(child, state))
}

/// The groups of the input of `limit` as its statistics estimate them, at most: the distinct
/// values of each column that the grouped expressions read, and a group of nulls unless it has
/// about none, together, if every such column's distinct values are estimated. A grouped
/// expression takes one value for each combination of the columns it reads (the rule groups by
/// no volatile expression), so `lower(c)` has no more groups than `c`, and a column that several
/// groups read counts once. With fewer than the query of their keys looks for ([`wanted_keys`]),
/// it would find them only after reading as many rows as it may, to no use.
fn estimated_groups(limit: &GroupLimitExec, state: &SessionState) -> Option<usize> {
    let statistics = statistics_of(limit.input(), state)?;
    let columns = limit
        .groups()
        .iter()
        .flat_map(collect_columns)
        .map(|column| column.index())
        .collect::<BTreeSet<_>>();
    let mut groups = 1_usize;
    for index in columns {
        let column = statistics.column_statistics.get(index)?;
        let distinct = *column.distinct_count.get_value()?;
        let nulls = usize::from(column.null_count.get_value().is_none_or(|&nulls| nulls > 0));
        groups = groups.saturating_mul(distinct.saturating_add(nulls).max(1));
    }
    Some(groups)
}

/// Whether `plan` is a group limit that admits the groups its partitions see.
fn admits_as_seen(plan: &Plan) -> bool {
    plan.downcast_ref::<GroupLimitExec>()
        .is_some_and(GroupLimitExec::admits_as_seen)
}

/// `plan` without the group limits that admit the groups their partitions see over inputs whose
/// statistics estimate fewer groups than the query of their keys would look for: aggregating
/// all of them costs about what filtering the rows of some would. With `settle`, the filters
/// they handed the scans keep every row and are left out of them; a plan only shown keeps them.
fn without_limits_of_few_groups(plan: Plan, state: &SessionState, settle: bool) -> Result<Plan> {
    let mut filters = HashSet::new();
    let plan = plan
        .transform_up(|node| {
            let Some(limit) = node
                .downcast_ref::<GroupLimitExec>()
                .filter(|limit| limit.admits_as_seen())
            else {
                return Ok(Transformed::no(node));
            };
            match estimated_groups(limit, state) {
                Some(groups) if groups < wanted_keys(limit) => {
                    log::debug!(
                        "a group limit of {} is taken out: its input has about {groups} groups",
                        limit.limit()
                    );
                    if settle {
                        limit.keep_all();
                        filters.extend(produced_filters(&node));
                    }
                    Ok(Transformed::yes(Arc::clone(limit.input())))
                }
                _ => Ok(Transformed::no(node)),
            }
        })?
        .data;
    settle_scan_filters(plan, &filters)
}

/// The expression IDs of the dynamic filters that `plan` produces.
fn produced_filters(plan: &Plan) -> HashSet<u64> {
    plan.dynamic_expressions_produced()
        .iter()
        .filter_map(|expr| expr.expression_id())
        .collect()
}

/// The statistics of `plan` as planning estimates them, if it does.
fn statistics_of(plan: &Plan, state: &SessionState) -> Option<Arc<Statistics>> {
    let statistics = match planning_statistics_registry(state) {
        Some(registry) => StatisticsContext::new_with_registry(registry.clone())
            .compute(plan.as_ref(), &StatisticsArgs::new()),
        None => StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new()),
    };
    statistics
        .inspect_err(|e| log::debug!("no statistics under a group limit: {e}"))
        .ok()
}

/// Whether `plan` has a group limit that admits the groups of a query of keys.
fn has_limit_by_key_query(plan: &Plan, state: &SessionState) -> Result<bool> {
    plan.exists(|node| {
        Ok(node
            .downcast_ref::<GroupLimitExec>()
            .is_some_and(|limit| by_key_query(limit, state)))
    })
}

/// The first group limit of `plan` that admits the groups of a query of keys, under the others,
/// other than those that stay as `planned`.
fn next_limit_by_key_query(
    plan: &Plan,
    planned: &HashSet<usize>,
    state: &SessionState,
) -> Option<Plan> {
    for child in plan.children() {
        if let Some(limit) = next_limit_by_key_query(child, planned, state) {
            return Some(limit);
        }
    }
    plan.downcast_ref::<GroupLimitExec>()
        .is_some_and(|limit| by_key_query(limit, state) && !planned.contains(&node_id(plan)))
        .then(|| Arc::clone(plan))
}

/// Whether `plan` would fan out to several workers of `cluster`.
fn fans_out(cluster: &Cluster, plan: &Plan, options: &DistributedOptions) -> Result<bool> {
    Ok(fanned_out_workers(cluster, plan, options)?.is_some())
}

/// The workers that `plan` would fan out to, if it fans out.
fn fanned_out_workers(
    cluster: &Cluster,
    plan: &Plan,
    options: &DistributedOptions,
) -> Result<Option<usize>> {
    Ok(match classify(cluster, plan, options)?.class {
        PlacementClass::FanOut { workers } => Some(workers),
        PlacementClass::Local | PlacementClass::SingleWorker => None,
    })
}

/// The rows of each partition of its input that the query of the keys of `limit` reads at most,
/// on `workers` workers: [`KEY_ROWS_PER_WANTED`] for each key it looks for, spread over all the
/// partitions, [`MIN_KEY_ROWS`] at least and `max_rows` at most. Groups that are many come by the
/// first rows of every partition; a filter that keeps few rows makes each row cost the read of
/// many, of which the query reads few, however many partitions there are.
fn key_rows(limit: &GroupLimitExec, workers: usize, max_rows: usize) -> usize {
    let partitions = limit
        .input()
        .output_partitioning()
        .partition_count()
        .saturating_mul(workers)
        .max(1);
    wanted_keys(limit)
        .saturating_mul(KEY_ROWS_PER_WANTED)
        .div_ceil(partitions)
        .max(MIN_KEY_ROWS)
        .min(max_rows)
}

/// `plan` with its group limits as the runner would run them on `cluster`, as EXPLAIN shows a
/// plan that has not run: without those over few groups by the statistics, and with those that
/// a query of keys would admit the groups of, if it fans out, shown as such.
pub(super) fn explained_group_limits(
    cluster: &Cluster,
    plan: Plan,
    state: &SessionState,
) -> Result<Plan> {
    if !plan.exists(|node| Ok(admits_as_seen(node)))? {
        return Ok(plan);
    }
    let plan = without_limits_of_few_groups(plan, state, false)?;
    let options = &LakeserveOptions::of(state.config_options())?.distributed;
    if !options.group_limit_key_query || !fans_out(cluster, &plan, options)? {
        return Ok(plan);
    }
    let memory = Duration::from_secs(options.group_limit_key_memory_secs);
    plan.transform_up(|node| {
        Ok(match node.downcast_ref::<GroupLimitExec>() {
            Some(limit) if by_key_query(limit, state) => {
                let taken_out = !memory.is_zero()
                    && cluster
                        .key_outcomes()
                        .recent(outcome_key(limit), memory)
                        .is_some_and(|outcome| outcome.takes_out(wanted_keys(limit)));
                Transformed::yes(match taken_out {
                    true => Arc::clone(limit.input()),
                    false => Arc::new(limit.admitted_later()) as Plan,
                })
            }
            _ => Transformed::no(node),
        })
    })
    .map(|transformed| transformed.data)
}

/// What tells the groups that a query of the keys of `limit` would find apart from those of
/// another, for [`KeyOutcomes`](crate::key_outcomes::KeyOutcomes): its input as text, with each
/// scan of files by the directory that holds them, its schema and its filter, and the grouped
/// expressions; without the files a scan reads (a table's next snapshot groups its rows as the
/// last one did, more or less), the filters that operators hand scans as they run, or the numbers
/// that planning draws for column names, which differ from one query to the next.
fn outcome_key(limit: &GroupLimitExec) -> u64 {
    let mut text = String::new();
    write_input(limit.input(), 0, &mut text);
    for group in limit.groups() {
        text.push_str("group ");
        text.push_str(&group.to_string());
        text.push('\n');
    }
    let mut hasher = DefaultHasher::new();
    renumbered(&text).hash(&mut hasher);
    hasher.finish()
}

/// Writes `plan` and the nodes under it to `text`, a line each (see [`outcome_key`]).
fn write_input(plan: &Plan, depth: usize, text: &mut String) {
    text.push_str(&" ".repeat(depth));
    match plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
    {
        Some(config) => {
            let paths = config
                .file_groups
                .iter()
                .flat_map(|group| group.iter())
                .map(|file| file.object_meta.location.as_ref());
            let directory = common_directory(paths);
            let filter = config
                .file_source()
                .filter()
                .map(|predicate| {
                    split_conjunction(&predicate)
                        .into_iter()
                        .filter(|expr| !expr.is::<DynamicFilterPhysicalExpr>())
                        .map(|expr| expr.to_string())
                        .collect::<Vec<_>>()
                        .join(" AND ")
                })
                .unwrap_or_default();
            let _ = write!(
                text,
                "scan {} {directory} {} limit={:?} filter={filter}",
                config.object_store_url.as_str(),
                plan.schema(),
                config.limit
            );
        }
        None => text.push_str(&displayable(plan.as_ref()).one_line().to_string()),
    }
    text.push('\n');
    for child in plan.children() {
        write_input(child, depth + 1, text);
    }
}

/// The directory that holds all of `paths`, up to its last `/`.
fn common_directory<'a>(paths: impl Iterator<Item = &'a str>) -> String {
    let mut common: Option<&str> = None;
    for path in paths {
        common = Some(match common {
            None => path,
            Some(common) => {
                let shared = common
                    .char_indices()
                    .zip(path.chars())
                    .take_while(|((_, a), b)| a == b)
                    .last()
                    .map_or(0, |((index, c), _)| index + c.len_utf8());
                &common[..shared]
            }
        });
    }
    let common = common.unwrap_or_default();
    common[..common.rfind('/').map_or(0, |end| end + 1)].to_string()
}

/// `text` with each column name that planning numbered (`#12`) numbered instead by the order
/// in which it first appears.
fn renumbered(text: &str) -> String {
    let mut numbers = HashMap::new();
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    while let Some((_, c)) = chars.next() {
        out.push(c);
        if c != '#' {
            continue;
        }
        let mut digits = String::new();
        while let Some(&(_, d)) = chars.peek()
            && d.is_ascii_digit()
        {
            digits.push(d);
            chars.next();
        }
        if !digits.is_empty() {
            let next = numbers.len();
            let number = *numbers.entry(digits).or_insert(next);
            let _ = write!(out, "{number}");
        }
    }
    out
}

fn substitute(root: Plan, from: &Plan, to: &Plan) -> Result<Plan> {
    root.transform_up(|node| {
        Ok(if Arc::ptr_eq(&node, from) {
            Transformed::yes(Arc::clone(to))
        } else {
            Transformed::no(node)
        })
    })
    .map(|transformed| transformed.data)
}

/// `plan` with the dynamic filters of `filters`, which no longer change, in its scans as the
/// expressions they are now, which workers take as such: a filter that keeps every row is left
/// out.
fn settle_scan_filters(plan: Plan, filters: &HashSet<u64>) -> Result<Plan> {
    if filters.is_empty() {
        return Ok(plan);
    }
    let settles = |expr: &Arc<dyn PhysicalExpr>| {
        expr.is::<DynamicFilterPhysicalExpr>()
            && expr.expression_id().is_some_and(|id| filters.contains(&id))
    };
    plan.transform_up(|node| {
        let Some((config, source)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        let Some(predicate) = source.filter() else {
            return Ok(Transformed::no(node));
        };
        let conjuncts = split_conjunction(&predicate);
        if !conjuncts.iter().any(|expr| settles(expr)) {
            return Ok(Transformed::no(node));
        }
        let mut kept = vec![];
        for expr in conjuncts {
            let expr = if settles(expr) {
                snapshot_physical_expr(Arc::clone(expr))?
            } else {
                Arc::clone(expr)
            };
            let keeps_all = expr
                .downcast_ref::<Literal>()
                .is_some_and(|literal| literal.value() == &true.into());
            if !keeps_all {
                kept.push(expr);
            }
        }
        let predicate = if kept.is_empty() {
            lit(true)
        } else {
            conjunction(kept)
        };
        let config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.with_predicate(predicate)))
            .build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Plan
        ))
    })
    .map(|transformed| transformed.data)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::ColumnStatistics;
    use datafusion::common::stats::Precision;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_expr::expressions::Column;

    use super::*;
    use crate::test::{files, parquet_scan_of};

    /// A scan of `a` whose statistics estimate `distinct` values of it and `nulls` nulls, and
    /// hold `filter` if given.
    fn scan(distinct: Option<usize>, nulls: usize, filter: Option<Arc<dyn PhysicalExpr>>) -> Plan {
        let scan = parquet_scan_of(files(&["t.parquet"]), filter);
        let (config, _) = parquet_scan(&scan).unwrap();
        let statistics = Statistics {
            num_rows: Precision::Inexact(1_000_000),
            total_byte_size: Precision::Absent,
            column_statistics: vec![ColumnStatistics {
                distinct_count: distinct.map_or(Precision::Absent, Precision::Inexact),
                null_count: Precision::Exact(nulls),
                ..ColumnStatistics::new_unknown()
            }],
        };
        DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_statistics(statistics)
                .build(),
        )
    }

    fn groups() -> Vec<Arc<dyn PhysicalExpr>> {
        vec![Arc::new(Column::new("a", 0))]
    }

    #[test]
    fn limits_over_few_groups_by_the_statistics_are_taken_out() {
        let state = SessionStateBuilder::new().build();
        for (distinct, nulls, limit, kept) in [
            // Fewer than 1,024 groups, a null group included.
            (Some(7), 0, 3, false),
            (Some(1023), 0, 10, false),
            (Some(1023), 5, 10, true),
            // Fewer than four groups for each admitted one.
            (Some(3000), 0, 1000, false),
            (Some(5000), 0, 1000, true),
            // No estimate.
            (None, 0, 3, true),
        ] {
            let filtered =
                GroupLimitExec::new(scan(distinct, nulls, None), groups(), limit).unwrap();
            let filter = filtered.scan_filters().remove(0);
            let input = scan(distinct, nulls, Some(Arc::clone(&filter)));
            let limited = GroupLimitExec::with_scan_filters(input, groups(), limit, vec![filter]);
            let plan =
                without_limits_of_few_groups(Arc::new(limited.unwrap()), &state, true).unwrap();
            assert_eq!(
                plan.is::<GroupLimitExec>(),
                kept,
                "{distinct:?} distinct, {nulls} nulls, limit {limit}"
            );
            // The scan of a limit taken out keeps every row, without waiting for a filter.
            let (_, source) = parquet_scan(if kept { plan.children()[0] } else { &plan }).unwrap();
            let predicate = source.filter().unwrap().to_string();
            assert_eq!(predicate.contains("DynamicFilter"), kept, "{predicate}");
        }
    }

    #[test]
    fn expressions_have_no_more_groups_than_the_columns_they_read() {
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::BinaryExpr;

        let state = SessionStateBuilder::new().build();
        let a = || Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let modulo = || {
            Arc::new(BinaryExpr::new(a(), Operator::Modulo, lit(3_i64))) as Arc<dyn PhysicalExpr>
        };
        let estimate =
            |distinct: Option<usize>, nulls: usize, groups: Vec<Arc<dyn PhysicalExpr>>| {
                let limit = GroupLimitExec::new(scan(distinct, nulls, None), groups, 10).unwrap();
                estimated_groups(&limit, &state)
            };
        // A function of a column of 7 values has 7 groups at most, and a null group if the
        // column has nulls.
        assert_eq!(estimate(Some(7), 0, vec![modulo()]), Some(7));
        assert_eq!(estimate(Some(7), 3, vec![modulo()]), Some(8));
        // Several groups of one column: the column's values, once.
        assert_eq!(estimate(Some(7), 0, vec![a(), modulo()]), Some(7));
        // A constant is one group.
        assert_eq!(estimate(Some(7), 0, vec![lit(1_i64)]), Some(1));
        // Without the column's distinct values, no estimate.
        assert_eq!(estimate(None, 0, vec![modulo()]), None);
        // So a limit of a few groups of an expression is taken out.
        let limited = GroupLimitExec::new(scan(Some(4), 0, None), vec![modulo()], 10).unwrap();
        let plan = without_limits_of_few_groups(Arc::new(limited), &state, true).unwrap();
        assert!(!plan.is::<GroupLimitExec>());
    }

    #[test]
    fn outcome_keys_leave_out_files_dynamic_filters_and_column_numbers() {
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::BinaryExpr;

        let a = || Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let key = |paths: &[&str], filter: Option<Arc<dyn PhysicalExpr>>, groups| {
            let input = parquet_scan_of(files(paths), filter);
            outcome_key(&GroupLimitExec::new(input, groups, 10).unwrap())
        };
        let one = key(&["t/data/a.parquet", "t/data/b.parquet"], None, vec![a()]);
        // Another snapshot of the table, with other files: the same rows, more or less.
        assert_eq!(one, key(&["t/data/c.parquet"], None, vec![a()]));
        // A filter that an operator hands the scan as it runs.
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(vec![a()], lit(true)));
        assert_eq!(one, key(&["t/data/a.parquet"], Some(dynamic), vec![a()]));
        // Another table, a filter, another grouping.
        assert_ne!(one, key(&["u/data/a.parquet"], None, vec![a()]));
        let above = Arc::new(BinaryExpr::new(a(), Operator::Gt, lit(5_i64)));
        assert_ne!(one, key(&["t/data/a.parquet"], Some(above), vec![a()]));
        let modulo = Arc::new(BinaryExpr::new(a(), Operator::Modulo, lit(3_i64)));
        assert_ne!(one, key(&["t/data/a.parquet"], None, vec![modulo]));
    }

    #[test]
    fn numbered_column_names_are_numbered_by_their_first_appearance() {
        assert_eq!(renumbered("#12@0 as #12, #7@1"), "#0@0 as #0, #1@1");
        assert_eq!(renumbered("#a # #3"), "#a # #0");
    }

    #[test]
    fn the_scans_of_admitted_groups_filter_by_their_values() {
        let unfiltered = GroupLimitExec::new(scan(None, 0, None), groups(), 2).unwrap();
        let filter = unfiltered.scan_filters().remove(0);
        let input = scan(None, 0, Some(Arc::clone(&filter)));
        let limit: Plan =
            Arc::new(GroupLimitExec::with_scan_filters(input, groups(), 2, vec![filter]).unwrap());
        let keys = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)])),
            vec![Arc::new(Int64Array::from(vec![Some(7), None, Some(9)]))],
        )
        .unwrap();
        let as_seen = limit.downcast_ref::<GroupLimitExec>().unwrap();
        let admitted: Plan = Arc::new(as_seen.admit(keys.slice(0, 2)).unwrap());
        let plan = substitute(Arc::clone(&limit), &limit, &admitted).unwrap();
        let plan = settle_scan_filters(plan, &produced_filters(&limit)).unwrap();
        let admitted = plan.downcast_ref::<GroupLimitExec>().unwrap();
        assert_eq!(admitted.keys().map(RecordBatch::num_rows), Some(2));
        let (_, source) = parquet_scan(admitted.input()).unwrap();
        let predicate = source.filter().unwrap().to_string();
        assert!(!predicate.contains("DynamicFilter"), "{predicate}");
        assert!(
            predicate.contains('7') && !predicate.contains('9'),
            "{predicate}"
        );
        assert!(predicate.contains("IS NULL"), "{predicate}");
    }

    #[test]
    fn inputs_that_yield_rows_as_they_read_them_stream() {
        let state = SessionStateBuilder::new().build();
        let input = scan(None, 0, None);
        assert!(streams(&input, &state));
        let filtered: Plan = Arc::new(
            FilterExec::try_new(
                datafusion::physical_expr::expressions::lit(true),
                Arc::clone(&input),
            )
            .unwrap(),
        );
        assert!(streams(&filtered, &state));
        let hashed: Plan = Arc::new(
            RepartitionExec::try_new(Arc::clone(&input), Partitioning::Hash(groups(), 4)).unwrap(),
        );
        assert!(!streams(&hashed, &state));
        let gathered: Plan = Arc::new(CoalescePartitionsExec::new(Arc::clone(&input)));
        assert!(streams(&gathered, &state));
        let first: Plan = Arc::new(CoalescePartitionsExec::new(input).with_fetch(Some(1)));
        assert!(!streams(&first, &state));
    }
}
