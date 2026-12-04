//! Build-first join pruning (`lakeserve.distributed.join_pruning`).
//!
//! A collected hash join whose build side is small is evaluated before the rest of its query is
//! placed, as a query of its own. Its keys become one sorted set of distinct values per key, and
//! each unit (a file, or a row group of one) of the probe-side scans that the join's dynamic filter
//! reaches is kept only if its key bounds hold a key of every set and its bucket holds one. The
//! rows just read replace the build side in the plan, so nothing is computed twice. Placement, the
//! single-worker shortcut and the query's priority then see only the units that are left.
//!
//! A unit is dropped only when no row of it can pass the join's own filter, which already reaches
//! the scan and drops the same rows once the build is done: the pass makes that decision earlier,
//! on whole units. Anything unknown keeps the unit.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, RecordBatch, Scalar, UInt32Array, new_empty_array,
};
use datafusion::arrow::compute::kernels::cmp::eq;
use datafusion::arrow::compute::take_record_batch;
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::key_summary::KeySummary;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{JoinType, NullEquality, Result, ScalarValue, Statistics};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::parquet::metadata::CachedParquetMetaData;
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfig, FileScanConfigBuilder, FileSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::cache::cache_manager::FileMetadataCache;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::logical_expr::Operator;
use datafusion::parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use datafusion::parquet::arrow::{PARQUET_FIELD_ID_META_KEY, parquet_to_arrow_schema};
use datafusion::physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, KeySetExpr, lit,
};
use datafusion::physical_expr::utils::{conjunction, split_conjunction};
use datafusion::physical_expr::{AcrossPartitions, LexOrdering, PhysicalExprRef};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::fingerprint::{Fingerprint, Fingerprinter};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::reuse::{PlanArtifacts, PlanReuse};
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_datasource::ScanCost;
use futures::StreamExt;
use lakeserve_common_datafusion::fingerprint::fingerprint_in;
use lakeserve_common_datafusion::scan::{
    FileBounds, FileBucket, FileBuckets, ParquetScanMetadata, parquet_scan,
};
use lakeserve_common_datafusion::session::topology::PlacementClass;
use lakeserve_common_datafusion::utils::plan::node_id;
use lakeserve_execution::options::{DistributedOptions, JoinBuildReuse, LakeserveOptions};
use lakeserve_execution::pruning_keys::{KeySet, PruningBuild};

use super::DistributedJobRunner;
use crate::planner::{
    Effects, JoinPruned, classify, effects, mark_evaluated_build, replicated_build_bytes,
    replicated_scans, scan_bytes_of, strip_orphaned_dynamic_filters, uses_scalar_subquery,
};
use crate::shared_build::{SharedRows, share_build};

/// The most joins of a query whose builds are evaluated first.
const MAX_JOINS: usize = 8;

/// A scan reached by a join is worth pruning with at least this many bytes to read, or any in
/// tests, whose files are small.
fn min_scan_bytes() -> u64 {
    if cfg!(test) { 0 } else { 8 << 20 }
}

/// A build without a row estimate is evaluated first if its scans read at most this many bytes.
const MAX_UNESTIMATED_BUILD_BYTES: u64 = 64 << 20;

/// Process counters of the pass, reported at `/metrics`.
pub struct JoinPruningCounters {
    /// Queries with at least one join selected.
    pub queries: AtomicU64,
    pub joins_selected: AtomicU64,
    /// Builds read to the end and put in the plan.
    pub joins_evaluated: AtomicU64,
    /// Builds supplied by an earlier query in place of a coordinator evaluation.
    pub builds_reused: AtomicU64,
    /// Builds past a cap or failed: their joins ran as planned.
    pub joins_abandoned: AtomicU64,
    pub build_rows: AtomicU64,
    pub build_micros: AtomicU64,
    /// Units of the scans the selected joins reached, and their bytes.
    pub units_considered: AtomicU64,
    pub bytes_considered: AtomicU64,
    /// Units dropped because their bounds hold no key (or the build was empty).
    pub units_pruned_bounds: AtomicU64,
    /// Units dropped because their bucket holds no key.
    pub units_pruned_buckets: AtomicU64,
    /// Units dropped because the bounds of their row groups hold no key.
    pub units_pruned_row_groups: AtomicU64,
    pub bytes_pruned: AtomicU64,
    /// Rewritten plans that failed the sanity check, whose queries ran as planned.
    pub plans_rejected: AtomicU64,
    /// Evaluated builds whose keys' summaries pruned while their joins built as planned.
    pub joins_summary_only: AtomicU64,
    /// Bytes of evaluated build rows put in plans in place of their builds.
    pub shipped_bytes: AtomicU64,
    /// Scans a join's filter reaches whose units' key bounds each span their whole range.
    pub scans_unprunable: AtomicU64,
    /// Pruned queries placed on a single worker, and fanned out.
    pub single_worker: AtomicU64,
    pub fanned_out: AtomicU64,
    /// Evaluated builds whose rows go to each worker of their query once, beside its tasks.
    pub shared_builds: AtomicU64,
    /// Shared builds sent to a worker, and their bytes.
    pub shared_builds_sent: AtomicU64,
    pub shared_bytes_sent: AtomicU64,
    /// Joins selected for the work that building them once saves.
    pub build_once_selected: AtomicU64,
    /// Of those, builds whose rows were not kept, whose joins built as planned.
    pub build_once_not_kept: AtomicU64,
    /// Builds that passed their query's `join_pruning_max_shared_bytes`.
    pub shared_over_budget: AtomicU64,
    /// Builds let go early because the keys read so far ruled out no unit.
    pub builds_exited: AtomicU64,
}

impl JoinPruningCounters {
    const fn new() -> Self {
        Self {
            queries: AtomicU64::new(0),
            joins_selected: AtomicU64::new(0),
            joins_evaluated: AtomicU64::new(0),
            builds_reused: AtomicU64::new(0),
            joins_abandoned: AtomicU64::new(0),
            build_rows: AtomicU64::new(0),
            build_micros: AtomicU64::new(0),
            units_considered: AtomicU64::new(0),
            bytes_considered: AtomicU64::new(0),
            units_pruned_bounds: AtomicU64::new(0),
            units_pruned_buckets: AtomicU64::new(0),
            units_pruned_row_groups: AtomicU64::new(0),
            bytes_pruned: AtomicU64::new(0),
            plans_rejected: AtomicU64::new(0),
            joins_summary_only: AtomicU64::new(0),
            shipped_bytes: AtomicU64::new(0),
            scans_unprunable: AtomicU64::new(0),
            single_worker: AtomicU64::new(0),
            fanned_out: AtomicU64::new(0),
            shared_builds: AtomicU64::new(0),
            shared_builds_sent: AtomicU64::new(0),
            shared_bytes_sent: AtomicU64::new(0),
            build_once_selected: AtomicU64::new(0),
            build_once_not_kept: AtomicU64::new(0),
            shared_over_budget: AtomicU64::new(0),
            builds_exited: AtomicU64::new(0),
        }
    }

    pub(crate) fn add(counter: &AtomicU64, value: usize) {
        counter.fetch_add(value as u64, Ordering::Relaxed);
    }
}

/// The pass's counters of this process.
pub static JOIN_PRUNING: JoinPruningCounters = JoinPruningCounters::new();

/// A probe-side scan that a join's dynamic filter reaches, with the scan's table column of each
/// join key that the filter tests as a plain column.
#[derive(Debug)]
struct ReachedScan {
    node: usize,
    /// (key index, table column index, column name).
    keys: Vec<(usize, usize, String)>,
}

/// A join the pass selected.
struct Candidate {
    join: usize,
    /// Whether the join is partitioned, and collects its build once it is evaluated.
    partitioned: bool,
    /// The id of the join's dynamic filter.
    filter: u64,
    /// The dynamic filters of other selected joins that the build's scans read: their builds are
    /// evaluated first, and their keys stand in for those filters in this one's.
    needs: HashSet<u64>,
    build: Arc<dyn ExecutionPlan>,
    build_keys: Vec<PhysicalExprRef>,
    scans: Vec<ReachedScan>,
    /// The estimated rows of the build, `usize::MAX` if unknown.
    estimate: usize,
    /// Whether the join is selected for the work that building it once saves.
    build_once: bool,
    /// The work that building it once saves, in decoded bytes; 0 if not selected for it.
    saved: u64,
    /// Whether the build joins, aggregates, sorts or windows ([`build_work`]).
    computes: bool,
    /// Whether the join prunes: its rows' estimate is within `join_pruning_max_build_rows` and it
    /// reaches a scan worth pruning.
    prunes: bool,
    /// For a partitioned join selected to decide its distribution on its build's rows
    /// (`adaptive_join_distribution`), the most rows and bytes of the build it collects.
    adaptive: Option<(usize, usize)>,
}

impl Candidate {
    /// Why the join is selected, for the report.
    fn reason(&self) -> &'static str {
        if self.adaptive.is_some() {
            return if self.prunes { "prune, adapt" } else { "adapt" };
        }
        match (self.prunes, self.build_once) {
            (true, true) => "prune, build once",
            (true, false) => "prune",
            (false, true) => "build once",
            (false, false) => "chain",
        }
    }
}

/// Whether a join of `join_type` drops the probe rows that match no build row, so that a probe
/// unit holding none of the build's keys contributes nothing.
fn drops_unmatched_probe_rows(join_type: JoinType) -> bool {
    matches!(
        join_type,
        JoinType::Inner
            | JoinType::Left
            | JoinType::LeftSemi
            | JoinType::LeftAnti
            | JoinType::LeftMark
            | JoinType::RightSemi
    )
}

/// The bytes a unit reads.
fn unit_bytes(unit: &PartitionedFile) -> u64 {
    match &unit.range {
        Some(range) => (range.end - range.start).max(0) as u64,
        None => unit.object_meta.size,
    }
}

/// What a unit costs to read, for spreading units over file groups.
fn unit_cost(unit: &PartitionedFile) -> u64 {
    unit.extensions
        .get::<ScanCost>()
        .map_or_else(|| unit_bytes(unit), |cost| cost.0)
}

/// Bounds of every value of `column` in `unit`: Iceberg's file bounds, or exact statistics.
fn unit_bounds(unit: &PartitionedFile, column: usize) -> Option<(&ScalarValue, &ScalarValue)> {
    if let Some(FileBounds(statistics)) = unit.extensions.get::<FileBounds>() {
        let column = statistics.column_statistics.get(column)?;
        return Some((column.min_value.get_value()?, column.max_value.get_value()?));
    }
    let column = unit.statistics.as_deref()?.column_statistics.get(column)?;
    match (&column.min_value, &column.max_value) {
        (Precision::Exact(min), Precision::Exact(max)) => Some((min, max)),
        _ => None,
    }
}

/// The bucket of `unit`'s rows by the column `name`.
fn unit_bucket<'a>(unit: &'a PartitionedFile, name: &str) -> Option<&'a FileBucket> {
    unit.extensions
        .get::<FileBuckets>()?
        .0
        .iter()
        .find(|bucket| bucket.column == name)
}

/// The scans of `probe` that the dynamic filter `id` reaches as a conjunct of their predicate,
/// read once in the plan, and worth pruning: at least two units, [`min_scan_bytes`] to read, and
/// bounds or buckets for a key column.
fn reached_scans(
    probe: &Arc<dyn ExecutionPlan>,
    id: u64,
    keys: usize,
    uses: &HashMap<usize, usize>,
    skip_unprunable: bool,
) -> Result<Vec<ReachedScan>> {
    let mut scans = vec![];
    probe.apply(|node| {
        let Some((config, source)) = parquet_scan(node) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        // A scan used elsewhere too may feed rows that the filter does not drop there.
        if uses.get(&node_id(node)).copied().unwrap_or(0) != 1 {
            return Ok(TreeNodeRecursion::Continue);
        }
        let Some(predicate) = source.filter() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let schema = config.file_source.table_schema().table_schema();
        for conjunct in split_conjunction(&predicate) {
            if !conjunct.is::<DynamicFilterPhysicalExpr>() || conjunct.expression_id() != Some(id) {
                continue;
            }
            let children = conjunct.children();
            if children.len() != keys {
                continue;
            }
            let columns: Vec<(usize, usize, String)> = children
                .iter()
                .enumerate()
                .filter_map(|(key, child)| {
                    let column = child.downcast_ref::<Column>()?;
                    let field = schema.fields().get(column.index())?;
                    (field.name() == column.name())
                        .then(|| (key, column.index(), column.name().to_string()))
                })
                .collect();
            if !columns.is_empty() && worth_pruning(config, &columns, skip_unprunable) {
                scans.push(ReachedScan {
                    node: node_id(node),
                    keys: columns,
                });
            }
            break;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(scans)
}

fn worth_pruning(
    config: &FileScanConfig,
    columns: &[(usize, usize, String)],
    skip_unprunable: bool,
) -> bool {
    let units: Vec<&PartitionedFile> = config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .collect();
    if units.len() < 2 || units.iter().map(|unit| unit_bytes(unit)).sum::<u64>() < min_scan_bytes()
    {
        return false;
    }
    let prunable = columns.iter().any(|(_, column, name)| {
        units.iter().any(|unit| unit_bucket(unit, name).is_some())
            || bounds_tell_units_apart(&units, *column)
            || (!skip_unprunable
                && units
                    .iter()
                    .any(|unit| unit_bounds(unit, *column).is_some()))
    });
    if !prunable
        && columns.iter().any(|(_, column, _)| {
            units
                .iter()
                .any(|unit| unit_bounds(unit, *column).is_some())
        })
    {
        JoinPruningCounters::add(&JOIN_PRUNING.scans_unprunable, 1);
        log::debug!("join pruning: every unit of a scan spans its keys' whole range");
    }
    prunable
}

/// Whether the bounds of `column` of `units` can tell some units from others: some unit's range
/// is narrower than nine tenths of the range of all of them (or, for values without a distance,
/// narrower at all). Units that each span the whole range hold any key a build within the range
/// may have: a key set rules none out, and evaluating the build first would be work for nothing.
fn bounds_tell_units_apart(units: &[&PartitionedFile], column: usize) -> bool {
    let bounds: Vec<(&ScalarValue, &ScalarValue)> = units
        .iter()
        .filter_map(|unit| unit_bounds(unit, column))
        .filter(|(lo, hi)| !lo.is_null() && !hi.is_null())
        .collect();
    let mut lowest: Option<&ScalarValue> = None;
    let mut highest: Option<&ScalarValue> = None;
    for (lo, hi) in &bounds {
        if lowest.is_none_or(|l| (*lo).partial_cmp(l).is_some_and(|o| o.is_lt())) {
            lowest = Some(lo);
        }
        if highest.is_none_or(|h| (*hi).partial_cmp(h).is_some_and(|o| o.is_gt())) {
            highest = Some(hi);
        }
    }
    let (Some(lowest), Some(highest)) = (lowest, highest) else {
        return false;
    };
    let whole = highest.distance(lowest);
    bounds
        .iter()
        .any(|(lo, hi)| match (whole, hi.distance(lo)) {
            (Some(whole), Some(width)) => (width as u128) * 10 < (whole as u128) * 9,
            _ => {
                lo.partial_cmp(&lowest).is_some_and(|o| o.is_gt())
                    || hi.partial_cmp(&highest).is_some_and(|o| o.is_lt())
            }
        })
}

/// The bytes the Parquet scans of `plan` read.
fn scan_bytes(plan: &Arc<dyn ExecutionPlan>) -> Result<u64> {
    let mut bytes = 0;
    plan.apply(|node| {
        if let Some((config, _)) = parquet_scan(node) {
            bytes += config
                .file_groups
                .iter()
                .flat_map(FileGroup::iter)
                .map(unit_bytes)
                .sum::<u64>();
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(bytes)
}

/// How many times each node appears in `plan`.
fn node_uses(plan: &Arc<dyn ExecutionPlan>) -> Result<HashMap<usize, usize>> {
    let mut uses = HashMap::new();
    plan.apply(|node| {
        *uses.entry(node_id(node)).or_default() += 1;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(uses)
}

/// The dynamic filters that scans of `build` read and no node of `build` produces, such as the
/// filter of a join beside it that prunes a decorrelated subquery's scan, or that of a join above
/// it whose key a scan of the build holds; `None` if one has no id. Evaluated alone, the build
/// would read without them, and could cost far more than the whole query does.
fn outside_filters(build: &Arc<dyn ExecutionPlan>) -> Result<Option<HashSet<u64>>> {
    let mut produced = HashSet::new();
    build.apply(|node| {
        produced.extend(
            node.dynamic_expressions_produced()
                .iter()
                .filter_map(|expr| expr.expression_id()),
        );
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut outside = Some(HashSet::new());
    build.apply(|node| {
        if let Some((_, source)) = parquet_scan(node)
            && let Some(predicate) = source.filter()
        {
            for conjunct in split_conjunction(&predicate) {
                if !conjunct.is::<DynamicFilterPhysicalExpr>() {
                    continue;
                }
                match (conjunct.expression_id(), outside.as_mut()) {
                    (Some(id), Some(ids)) if !produced.contains(&id) => {
                        ids.insert(id);
                    }
                    (None, _) => outside = None,
                    _ => {}
                }
            }
        }
        Ok(if outside.is_none() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(outside)
}

/// `plan` with each dynamic filter of `substitutes` that its scans read replaced by the
/// summaries of the keys of the join that produces it, evaluated first: they drop the rows that
/// the filter would drop once that join's build is done, and prune by statistics as it would.
fn with_substitutes(
    plan: Arc<dyn ExecutionPlan>,
    substitutes: &HashMap<u64, Vec<Option<Arc<KeySummary>>>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if substitutes.is_empty() {
        return Ok(plan);
    }
    plan.transform_up(|node| {
        let Some((config, source)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        let Some(predicate) = source.filter() else {
            return Ok(Transformed::no(node));
        };
        let replaced = predicate.transform_up(|expr| {
            let Some(summaries) = expr
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .and(expr.expression_id())
                .and_then(|id| substitutes.get(&id))
            else {
                return Ok(Transformed::no(expr));
            };
            // The filter's children are the scan's expressions of the join's keys, in order.
            let keys: Vec<PhysicalExprRef> = expr.children().into_iter().cloned().collect();
            if keys.len() != summaries.len() {
                return Ok(Transformed::no(expr));
            }
            Ok(Transformed::yes(
                Arc::new(KeySetExpr::try_new(keys, summaries.clone(), None)?) as PhysicalExprRef,
            ))
        })?;
        if !replaced.transformed {
            return Ok(Transformed::no(node));
        }
        let config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.with_predicate(replaced.data)))
            .build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
        ))
    })
    .map(|transformed| transformed.data)
}

/// `plan` with state of its own, as a rerun resets it, but whose hash joins keep their dynamic
/// filters, so that the copy's scans are pruned as the plan's would be. A copy that runs to the
/// end publishes the same filters as the plan's own joins would, from the same rows.
// DataFusion deprecates `with_dynamic_filter_expr` without a replacement: it sets a join's filter
// only when it decodes a plan. The rebuilt joins keep theirs with it.
#[expect(deprecated)]
fn fresh_copy(plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(plan)
        .transform_up(|node| {
            let filter = node.downcast_ref::<HashJoinExec>().and_then(|join| {
                #[expect(deprecated)]
                let filter = join.dynamic_filter_expr().cloned();
                filter
            });
            let reset = node.reset_state()?;
            let Some(filter) = filter else {
                return Ok(Transformed::yes(reset));
            };
            let Some(join) = reset.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::yes(reset));
            };
            let join = join.builder().build()?.with_dynamic_filter_expr(filter)?;
            Ok(Transformed::yes(Arc::new(join) as Arc<dyn ExecutionPlan>))
        })
        .map(|transformed| transformed.data)
}

/// The join `node` as a pruning join, if it is one.
/// Which joins the pass selects.
#[derive(Debug, Clone, Copy)]
struct Selection {
    /// Whether joins are selected for what their builds' keys prune; without it, only for the
    /// work that building them once saves.
    prune: bool,
    /// The most estimated rows of a build.
    max_rows: usize,
    /// Builds that read other selected joins' filters, after their builds.
    chains: bool,
    /// Partitioned inner and right-semi joins, which then collect their build.
    partitioned: bool,
    /// Scans whose units each span the whole range of the key are not worth pruning.
    skip_unprunable: bool,
    /// On a cluster, the selection of joins for the work that building them once saves.
    build_once: Option<BuildOnce>,
    /// On a cluster, the selection of partitioned joins whose distribution is decided on their
    /// build's rows.
    adaptive: Option<Adaptive>,
}
/// When a partitioned join decides its distribution on its build's rows: its probe side is
/// exchanged for enough bytes that evaluating its build first, and collecting it if it is small,
/// may save that exchange.
#[derive(Debug, Clone, Copy)]
struct Adaptive {
    /// The workers the query is expected to run on, each of which receives the build's rows.
    workers: usize,
    /// The least estimated bytes of the probe side.
    min_probe_bytes: u64,
    /// The session's collected-join thresholds of rows and bytes.
    rows: usize,
    bytes: usize,
}

impl Adaptive {
    /// The caps of rows and bytes of the build of a join whose probe side is estimated at
    /// `probe_bytes`, if it is selected: sending the build to every worker moves at most half
    /// of what exchanging the probe side would.
    fn caps(&self, probe_bytes: u64) -> Option<(usize, usize)> {
        if self.workers < 2 || probe_bytes < self.min_probe_bytes {
            return None;
        }
        let sent = probe_bytes / 2 / self.workers as u64;
        Some((
            self.rows,
            self.bytes.min(usize::try_from(sent).unwrap_or(usize::MAX)),
        ))
    }
}

impl Selection {
    /// The selection `options` ask for. Without `join_pruning`, joins are selected only to be
    /// built once: none prunes, none reads another's keys, and no partitioned join is collected.
    fn of(options: &DistributedOptions) -> Self {
        let prune = options.join_pruning;
        Self {
            prune,
            max_rows: options.join_pruning_max_build_rows,
            chains: prune && options.join_pruning_chains,
            partitioned: prune && options.join_pruning_partitioned,
            skip_unprunable: options.join_pruning_skip_unprunable,
            build_once: None,
            adaptive: None,
        }
    }
}

/// When a collected join is worth selecting for the work that building it once saves: on a
/// cluster, each worker's task of the join runs its build side whole; evaluated first, it runs
/// once and its rows go to each worker.
#[derive(Debug, Clone, Copy)]
struct BuildOnce {
    /// The workers the query is expected to run on.
    workers: usize,
    /// The least work saved, in decoded bytes ([`build_work`]) times the workers beyond the
    /// first.
    min_bytes: u64,
    /// The most bytes that every worker of a stage may decode in scans it reads whole: a larger
    /// build is partitioned rather than collected.
    max_replicated_bytes: u64,
    /// The most bytes of rows held in memory that a stage's plan carries.
    rows_inline_max: usize,
}

impl BuildOnce {
    /// Whether the build side `build` of a collected join is worth evaluating once; facts the plan
    /// holds, not row estimates: whether every worker's task of the join reads its scans whole
    /// (the `replicated` scans of the plan's stages), the bytes they decode, and whether it
    /// computes.
    fn worth(
        &self,
        build: &Arc<dyn ExecutionPlan>,
        replicated: &HashSet<usize>,
    ) -> Result<Option<u64>> {
        if self.workers < 2 {
            return Ok(None);
        }
        let mut scans = 0;
        let mut everywhere = true;
        let mut aggregates = false;
        build.apply(|node| {
            if parquet_scan(node).is_some() {
                scans += 1;
                everywhere &= replicated.contains(&node_id(node));
            }
            aggregates |= node.is::<datafusion::physical_plan::aggregates::AggregateExec>();
            Ok(TreeNodeRecursion::Continue)
        })?;
        // A build that runs in a stage of its own, or on the coordinator, runs once already.
        if scans == 0 || !everywhere {
            return Ok(None);
        }
        // An aggregate turns the many rows it reads into few, which cost little to send once
        // computed. A build that only joins, filters or scans returns about as many rows as it
        // reads: every worker computing it beside its probe takes less time than holding the probe
        // back until it is computed once and sent.
        if !aggregates {
            return Ok(None);
        }
        // A build that reads rows held in memory is left to its join.
        let Some(bytes) = replicated_build_bytes(build, 0) else {
            return Ok(None);
        };
        if bytes > self.max_replicated_bytes {
            return Ok(None);
        }
        let work = build_work(build, bytes)?;
        let saved = work.saturating_mul(self.workers as u64 - 1);
        log::debug!(
            "join pruning: a build decoding {bytes} bytes, work {work}, saves {saved} on {} workers",
            self.workers
        );
        Ok((saved >= self.min_bytes).then_some(saved))
    }
}

/// The work of running `build` once, in the `bytes` its scans decode: a build that joins,
/// aggregates, sorts or windows counts them all, one that only scans, filters and projects a
/// quarter of them, as its rows cost little more than reading them, which the evaluation does too.
fn build_work(build: &Arc<dyn ExecutionPlan>, bytes: u64) -> Result<u64> {
    let mut computes = false;
    build.apply(|node| {
        computes |= crate::planner::portability::entry(node.as_ref()).computes;
        Ok(if computes {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(if computes { bytes } else { bytes / 4 })
}

/// A plan the pass rewrote, and what pruning did to each scan it pruned.
type Rewritten = (Arc<dyn ExecutionPlan>, Vec<(String, ScanPruning)>);

/// Whether `plan` is a hash exchange.
fn is_hash_exchange(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<RepartitionExec>()
        .is_some_and(|exchange| matches!(exchange.partitioning(), Partitioning::Hash(_, _)))
}

/// `plan` without the hash exchange that partitions it, if it is one.
fn unpartitioned(plan: &Arc<dyn ExecutionPlan>) -> &Arc<dyn ExecutionPlan> {
    match plan.downcast_ref::<RepartitionExec>() {
        Some(exchange) if matches!(exchange.partitioning(), Partitioning::Hash(_, _)) => {
            exchange.input()
        }
        _ => plan,
    }
}

/// A summary can outlive the evaluated rows only if executing the build again
/// produces the same keys. Limits, sampling, and order-sensitive aggregates
/// cannot establish that property.
fn can_reuse_summary(build: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    let mut repeatable = true;
    build.apply(|node| {
        let scan = parquet_scan(node).is_some()
            || node.downcast_ref::<DataSourceExec>().is_some_and(|scan| {
                scan.data_source()
                    .downcast_ref::<MemorySourceConfig>()
                    .is_some()
            });
        repeatable = node.fetch().is_none()
            && (scan
                || node.is::<FilterExec>()
                || node.is::<RepartitionExec>()
                || node.is::<datafusion::physical_plan::projection::ProjectionExec>()
                || node
                    .is::<datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec>(
                    ));
        if repeatable {
            node.apply_expressions(&mut |expr| {
                repeatable &= !is_volatile(expr);
                Ok(if repeatable {
                    TreeNodeRecursion::Continue
                } else {
                    TreeNodeRecursion::Stop
                })
            })?;
        }
        Ok(if repeatable {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    Ok(repeatable)
}

fn candidate(
    node: &Arc<dyn ExecutionPlan>,
    join: &HashJoinExec,
    selection: Selection,
    uses: &HashMap<usize, usize>,
    replicated: &HashSet<usize>,
    statistics: &StatisticsContext,
) -> Result<Option<Candidate>> {
    // DataFusion decided where the join's filter may drop probe rows when it pushed it; the
    // pass also keeps to joins that drop unmatched probe rows and match no NULLs. A partitioned
    // join becomes a collected one, whose output is partitioned as its probe side: only joins
    // whose rows are probe rows, or pairs of both, keep their output's partitioning so.
    let adaptive = match (join.partition_mode(), selection.adaptive) {
        (PartitionMode::Partitioned, Some(adaptive))
            if matches!(join.join_type(), JoinType::Inner | JoinType::RightSemi)
                && is_hash_exchange(join.left())
                && is_hash_exchange(join.right()) =>
        {
            let probe = statistics
                .compute(unpartitioned(join.right()).as_ref(), &StatisticsArgs::new())
                .ok()
                .and_then(|statistics| statistics.total_byte_size.get_value().copied());
            probe.and_then(|bytes| adaptive.caps(bytes as u64))
        }
        _ => None,
    };
    let partitioned = match join.partition_mode() {
        PartitionMode::CollectLeft => false,
        PartitionMode::Partitioned
            if (selection.partitioned || adaptive.is_some())
                && matches!(join.join_type(), JoinType::Inner | JoinType::RightSemi) =>
        {
            true
        }
        _ => return Ok(None),
    };
    if join.null_equality() != NullEquality::NullEqualsNothing
        || join.null_aware
        || join.on().iter().any(|(key, _)| is_volatile(key))
        || !drops_unmatched_probe_rows(*join.join_type())
    {
        return Ok(None);
    }
    let (max_rows, chains) = (selection.max_rows, selection.chains);
    // A hash join produces at most its own dynamic filter.
    let Some(id) = join
        .dynamic_expressions_produced()
        .iter()
        .find(|filter| filter.is::<DynamicFilterPhysicalExpr>())
        .and_then(|filter| filter.expression_id())
    else {
        return Ok(None);
    };
    // A partitioned join's build is evaluated without the exchange that partitions it.
    let build = if partitioned {
        unpartitioned(join.left())
    } else {
        join.left()
    };
    if uses.get(&node_id(build)).copied().unwrap_or(0) != 1 {
        return Ok(None);
    }
    // A join that reaches no scan worth pruning is still selected if another build reads its
    // filter (see `select`): its keys stand in for it there.
    let scans = match selection.prune {
        true => reached_scans(
            join.right(),
            id,
            join.on().len(),
            uses,
            selection.skip_unprunable,
        )?,
        false => vec![],
    };
    if effects(build)? != Effects::None || uses_scalar_subquery(build)? {
        return Ok(None);
    }
    // A collected inner or right-semi join replicates its build side on the workers of a cluster.
    let saved = match selection.build_once {
        Some(build_once)
            if !partitioned
                && matches!(join.join_type(), JoinType::Inner | JoinType::RightSemi) =>
        {
            build_once.worth(build, replicated)?
        }
        _ => None,
    };
    let build_once = saved.is_some();
    if scans.is_empty() && !chains && !build_once && adaptive.is_none() {
        return Ok(None);
    }
    // A build that reads other joins' filters is evaluated after their builds, with their keys
    // standing in for them; that waits for selection to find those joins.
    let Some(needs) = outside_filters(build)? else {
        return Ok(None);
    };
    if !chains && !needs.is_empty() {
        return Ok(None);
    }
    let rows = statistics
        .compute(build.as_ref(), &StatisticsArgs::new())
        .map_or(Precision::Absent, |statistics| statistics.num_rows);
    // A build selected to be built once is not held to the row estimate: the planner collected
    // its join on its own estimate, and the evaluation lets the build go once it passes the caps.
    let (estimate, within) = match rows.get_value() {
        Some(&rows) => (rows, rows <= max_rows),
        None => (
            usize::MAX,
            scan_bytes(build)? <= MAX_UNESTIMATED_BUILD_BYTES,
        ),
    };
    // A build that adapts its join's distribution is evaluated whatever its estimate, which is
    // what it corrects, unless it computes: its rows then come only once it has read all of its
    // input, too late to let it go.
    let computes = build_work(build, 1)? == 1;
    let adaptive = adaptive.filter(|(rows, _)| !computes || estimate <= *rows);
    if !within && !build_once && adaptive.is_none() {
        return Ok(None);
    }
    // A partitioned join is collected only by join pruning or to adapt its distribution.
    if partitioned && !selection.partitioned && adaptive.is_none() {
        return Ok(None);
    }
    Ok(Some(Candidate {
        join: node_id(node),
        partitioned,
        filter: id,
        needs,
        build: Arc::clone(build),
        build_keys: join.on().iter().map(|(left, _)| Arc::clone(left)).collect(),
        prunes: within && !scans.is_empty(),
        computes,
        adaptive,
        scans,
        estimate,
        build_once,
        saved: saved.unwrap_or(0),
    }))
}

/// The pruning joins of `plan`: not inside another's build side, smallest build first, at most
/// [`MAX_JOINS`].
fn select(plan: &Arc<dyn ExecutionPlan>, selection: Selection) -> Result<Vec<Candidate>> {
    let uses = node_uses(plan)?;
    let replicated = match selection.build_once {
        Some(build_once) => replicated_scans(plan, build_once.rows_inline_max),
        None => HashSet::new(),
    };
    let mut candidates = vec![];
    // One context for every join's estimates: each subtree's statistics are computed once.
    let statistics = StatisticsContext::new();
    plan.apply(|node| {
        if let Some(join) = node.downcast_ref::<HashJoinExec>()
            && let Some(candidate) =
                candidate(node, join, selection, &uses, &replicated, &statistics)?
        {
            candidates.push(candidate);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // Joins that prune no scan of their own are kept only for the builds that read their keys.
    loop {
        let needed: HashSet<u64> = candidates
            .iter()
            .flat_map(|c| c.needs.iter().copied())
            .collect();
        let before = candidates.len();
        candidates.retain(|candidate| {
            candidate.prunes
                || candidate.build_once
                || candidate.adaptive.is_some()
                || needed.contains(&candidate.filter)
        });
        if candidates.len() == before {
            break;
        }
    }
    if candidates.len() > 1 {
        // The evaluation of an outer join's build runs the joins inside it.
        let mut inside = HashSet::new();
        for candidate in &candidates {
            candidate.build.apply(|node| {
                inside.insert(node_id(node));
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        candidates.retain(|candidate| !inside.contains(&candidate.join));
    }
    candidates.sort_by_key(|candidate| candidate.estimate);
    candidates.truncate(MAX_JOINS);
    // A build is evaluated only after the builds of the joins whose filters it reads: those
    // must be selected too, and in no cycle.
    loop {
        let produced: HashSet<u64> = candidates.iter().map(|c| c.filter).collect();
        let before = candidates.len();
        candidates.retain(|candidate| candidate.needs.is_subset(&produced));
        if candidates.len() == before {
            break;
        }
    }
    let mut ordered: HashSet<u64> = HashSet::new();
    loop {
        let ready: Vec<u64> = candidates
            .iter()
            .filter(|c| !ordered.contains(&c.filter) && c.needs.is_subset(&ordered))
            .map(|c| c.filter)
            .collect();
        if ready.is_empty() {
            break;
        }
        ordered.extend(ready);
    }
    candidates.retain(|candidate| ordered.contains(&candidate.filter));
    // Joins kept for builds that are no longer selected are not either.
    loop {
        let needed: HashSet<u64> = candidates
            .iter()
            .flat_map(|c| c.needs.iter().copied())
            .collect();
        let before = candidates.len();
        candidates.retain(|candidate| {
            candidate.prunes
                || candidate.build_once
                || candidate.adaptive.is_some()
                || needed.contains(&candidate.filter)
        });
        if candidates.len() == before {
            break;
        }
    }
    Ok(candidates)
}

/// One key's test of a scan's units.
#[derive(Clone)]
struct KeyTest {
    column: usize,
    name: String,
    set: Arc<KeySet>,
}

/// What pruning did to one scan.
#[derive(Debug, Default, Clone, Copy)]
struct ScanPruning {
    units: usize,
    bytes: u64,
    kept_units: usize,
    kept_bytes: u64,
    by_bounds: usize,
    by_buckets: usize,
    by_row_groups: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Keep,
    Bounds,
    Buckets,
    RowGroups,
}

/// The lower and upper bound of each row group of one column of a file.
type FileRowGroupBounds = Arc<Vec<(ScalarValue, ScalarValue)>>;

/// The bounds of the row groups of the files of one scan that the session's footer cache holds,
/// for level 2: a unit whose every row group's bounds hold no key is dropped. No IO is done.
struct RowGroupBounds<'a> {
    cache: &'a FileMetadataCache,
    /// The bounds of each row group of a file's column, by file and table column; `None` where
    /// the footer is not cached or the column's type in the file differs.
    files: HashMap<(String, usize), Option<FileRowGroupBounds>>,
}

impl<'a> RowGroupBounds<'a> {
    fn new(cache: &'a FileMetadataCache) -> Self {
        Self {
            cache,
            files: HashMap::new(),
        }
    }

    /// Whether every row group `unit` reads has bounds of `test`'s column that hold no key.
    fn rules_out(
        &mut self,
        config: &FileScanConfig,
        unit: &PartitionedFile,
        test: &KeyTest,
    ) -> bool {
        // Integer-like keys only: their Parquet statistics are exact, unlike truncated strings.
        if !test.set.integer_like() {
            return false;
        }
        let Some(metadata) = unit.extensions.get::<ParquetScanMetadata>() else {
            return false;
        };
        let key = (unit.object_meta.location.to_string(), test.column);
        let bounds = match self.files.get(&key) {
            Some(bounds) => bounds.clone(),
            None => {
                let bounds = self.file_bounds(config, unit, test.column, metadata.row_groups.len());
                self.files.insert(key, bounds.clone());
                bounds
            }
        };
        let Some(bounds) = bounds else {
            return false;
        };
        let mut read = metadata
            .row_groups
            .iter()
            .zip(bounds.iter())
            .filter(|(group, _)| {
                unit.range
                    .as_ref()
                    .is_none_or(|range| range.contains(group.offset))
            })
            .peekable();
        read.peek().is_some() && read.all(|(_, (lo, hi))| !test.set.may_contain(lo, hi))
    }

    fn file_bounds(
        &self,
        config: &FileScanConfig,
        unit: &PartitionedFile,
        column: usize,
        row_groups: usize,
    ) -> Option<FileRowGroupBounds> {
        let entry = self.cache.get(&unit.object_meta.location)?;
        if !entry.is_valid_for(&unit.object_meta) {
            return None;
        }
        let footer = entry
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParquetMetaData>()?
            .parquet_metadata();
        if footer.num_row_groups() != row_groups {
            return None;
        }
        let metadata = footer.file_metadata();
        let file_schema =
            parquet_to_arrow_schema(metadata.schema_descr(), metadata.key_value_metadata()).ok()?;
        let table_schema = config.file_source.table_schema().table_schema();
        let field = table_schema.fields().get(column)?;
        // The file's column of the same field ID, or of the same name without IDs.
        let id = field.metadata().get(PARQUET_FIELD_ID_META_KEY);
        let read = file_schema.fields().iter().find(|read| match id {
            Some(id) => read.metadata().get(PARQUET_FIELD_ID_META_KEY) == Some(id),
            None => read.name() == field.name(),
        })?;
        if read.data_type() != field.data_type() {
            return None;
        }
        let converter =
            StatisticsConverter::try_new(read.name(), &file_schema, metadata.schema_descr())
                .ok()?;
        let mins = converter.row_group_mins(footer.row_groups().iter()).ok()?;
        let maxes = converter.row_group_maxes(footer.row_groups().iter()).ok()?;
        let bounds = (0..footer.num_row_groups())
            .map(|index| {
                Some((
                    ScalarValue::try_from_array(&mins, index).ok()?,
                    ScalarValue::try_from_array(&maxes, index).ok()?,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Arc::new(bounds))
    }
}

/// `config` with only the units that may hold a key of every test, or `None` if all may; all
/// are dropped if a join reaching the scan has an empty build.
fn prune_scan(
    config: &FileScanConfig,
    tests: &[KeyTest],
    empty: bool,
    mut row_groups: Option<&mut RowGroupBounds<'_>>,
) -> (Option<FileScanConfig>, ScanPruning) {
    let mut counts = ScanPruning::default();
    let bytes_before = scan_bytes_of(config);
    let mut buckets: HashMap<(usize, String, u32), Option<Vec<bool>>> = HashMap::new();
    let mut verdict = |unit: &PartitionedFile| -> Verdict {
        if empty {
            return Verdict::Bounds;
        }
        for test in tests {
            if let Some((lo, hi)) = unit_bounds(unit, test.column)
                && !test.set.may_contain(lo, hi)
            {
                return Verdict::Bounds;
            }
        }
        for (index, test) in tests.iter().enumerate() {
            let Some(bucket) = unit_bucket(unit, &test.name) else {
                continue;
            };
            // A unit whose values of the column are all NULL matches no key.
            let Some(number) = bucket.bucket else {
                return Verdict::Buckets;
            };
            let bits = buckets
                .entry((index, bucket.function.clone(), bucket.count))
                .or_insert_with(|| test.set.buckets(&bucket.function, bucket.count));
            if let Some(bits) = bits
                && !bits.get(number as usize).copied().unwrap_or(true)
            {
                return Verdict::Buckets;
            }
        }
        if let Some(row_groups) = row_groups.as_deref_mut()
            && tests
                .iter()
                .any(|test| row_groups.rules_out(config, unit, test))
        {
            return Verdict::RowGroups;
        }
        Verdict::Keep
    };
    let mut groups: Vec<Vec<PartitionedFile>> = Vec::with_capacity(config.file_groups.len());
    let (mut kept_cost, mut cost) = (0u64, 0u64);
    for group in &config.file_groups {
        let mut kept = vec![];
        for unit in group.iter() {
            let bytes = unit_bytes(unit);
            counts.units += 1;
            counts.bytes += bytes;
            cost += unit_cost(unit);
            match verdict(unit) {
                Verdict::Keep => {
                    counts.kept_units += 1;
                    counts.kept_bytes += bytes;
                    kept_cost += unit_cost(unit);
                    let mut unit = unit.clone();
                    unit.extensions.insert(JoinPruned {
                        bytes_before,
                        replicate_by_before: true,
                    });
                    kept.push(unit);
                }
                Verdict::Bounds => counts.by_bounds += 1,
                Verdict::Buckets => counts.by_buckets += 1,
                Verdict::RowGroups => counts.by_row_groups += 1,
            }
        }
        groups.push(kept);
    }
    if counts.kept_units == counts.units {
        return (None, counts);
    }
    let groups = if config.output_partitioning.is_some()
        || config.preserve_order
        || !config.output_ordering.is_empty()
        || config.limit.is_some()
    {
        // Groups that are buckets, or read in order or under a limit, keep their units.
        groups
    } else {
        spread(
            groups.into_iter().flatten().collect(),
            config.file_groups.len(),
        )
    };
    let statistics = scaled_statistics(config.statistics(), kept_cost, cost);
    let pruned = FileScanConfigBuilder::from(config.clone())
        .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
        .with_statistics(statistics)
        .build();
    (Some(pruned), counts)
}

/// `units` over `count` groups, costliest first to the cheapest group.
fn spread(mut units: Vec<PartitionedFile>, count: usize) -> Vec<Vec<PartitionedFile>> {
    let count = count.max(1);
    units.sort_by_key(|unit| Reverse(unit_cost(unit)));
    let mut groups = vec![vec![]; count];
    let mut costs: BinaryHeap<Reverse<(u64, usize)>> =
        (0..count).map(|index| Reverse((0, index))).collect();
    for unit in units {
        let Some(Reverse((used, index))) = costs.pop() else {
            break;
        };
        let cost = unit_cost(&unit);
        groups[index].push(unit);
        costs.push(Reverse((used.saturating_add(cost), index)));
    }
    groups
}

/// `statistics` of a scan that reads `kept` of `all` of its cost, as estimates.
fn scaled_statistics(statistics: Statistics, kept: u64, all: u64) -> Statistics {
    let fraction = if all == 0 {
        1.0
    } else {
        kept as f64 / all as f64
    };
    let scale = |value: Precision<usize>| match value.get_value() {
        Some(&value) => Precision::Inexact((value as f64 * fraction).round() as usize),
        None => Precision::Absent,
    };
    Statistics {
        num_rows: scale(statistics.num_rows),
        total_byte_size: scale(statistics.total_byte_size),
        column_statistics: statistics
            .column_statistics
            .into_iter()
            .map(|column| {
                let mut column = column.to_inexact();
                column.null_count = scale(column.null_count);
                column.byte_size = scale(column.byte_size);
                column
            })
            .collect(),
    }
}

/// A build side read whole.
struct EvaluatedBuild {
    /// The build's rows, which stand in for the build in the plan: `None` past the caps or, on a
    /// cluster, past what is shipped in every task's plan, when the join builds as planned.
    batches: Option<Vec<RecordBatch>>,
    /// The set of each key.
    sets: Vec<Option<Arc<KeySet>>>,
    rows: usize,
    bytes: usize,
    millis: u128,
    /// Why the rows were not kept, if they were not.
    summary_only: Option<SummaryOnly>,
    reused: bool,
    /// Whether the rows go to each worker once rather than in every task's plan.
    shared: bool,
}

/// Cache only independent, repeatable builds. A downstream build in a pruning chain
/// reads substitutions from this query, which the build plan alone does not identify.
struct PruningReuse {
    artifacts: Arc<dyn PlanArtifacts>,
    key: Fingerprint,
    max_bytes: usize,
}

impl PruningReuse {
    fn for_build(config: &SessionConfig, candidate: &Candidate) -> Option<Self> {
        let reuse = &LakeserveOptions::of(config.options()).ok()?.reuse;
        if !reuse.enabled
            || reuse.join_builds != JoinBuildReuse::Eager
            || !reuse.pruning_keys
            || reuse.join_builds_max_size == 0
            || reuse.verify
            || !candidate.prunes
            || !candidate.needs.is_empty()
        {
            return None;
        }
        let artifacts = config.get_extension::<PlanReuse>()?;
        let plan = fingerprint_in(&candidate.build, config);
        if plan.any_valid || plan.partial {
            return None;
        }
        let mut key = Fingerprinter::part();
        key.write_str("coordinator pruning keys");
        key.write_fingerprint(&plan.fingerprint.ok()?);
        key.write_schema(&candidate.build.schema());
        key.write_usize(candidate.build_keys.len());
        for expr in &candidate.build_keys {
            key.write_expr(expr).ok()?;
        }
        Some(Self {
            artifacts: Arc::clone(&artifacts.0),
            key: key.finish(),
            max_bytes: usize::try_from(reuse.join_builds_max_size).unwrap_or(usize::MAX),
        })
    }

    fn take(&self, memory: &BuildMemory, keep: &Keep) -> Option<Evaluation> {
        let cached = self
            .artifacts
            .get(&self.key)?
            .downcast::<PruningBuild>()
            .ok()?;
        // Sharing is a decision of this query. Reserve its shipping budget afresh;
        // if another build used it, only the keys prune and the join runs as planned.
        let mut shared = false;
        let mut why = cached.batches.is_none().then_some(SummaryOnly::Cached);
        if cached.batches.is_some() && cached.batch_bytes > keep.shipped {
            match &keep.shared {
                Some(budget) if budget.take(cached.batch_bytes as u64) => shared = true,
                Some(budget) => {
                    budget.passed.fetch_add(1, Ordering::Relaxed);
                    why = Some(SummaryOnly::Budget);
                }
                None => why = Some(SummaryOnly::Shipping),
            }
        }
        let build = EvaluatedBuild {
            sets: cached.sets.clone(),
            batches: if why.is_none() {
                cached.batches.clone()
            } else {
                None
            },
            rows: cached.rows,
            bytes: cached.batch_bytes,
            millis: 0,
            shared,
            reused: true,
            summary_only: why,
        };
        memory
            .pruning_builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(cached);
        Some(Evaluation {
            build: Some(build),
            short_of_memory: false,
        })
    }

    fn store(&self, build: &EvaluatedBuild, cost: std::time::Duration) {
        // A temporary budget or memory refusal should not set policy for later queries.
        if matches!(
            build.summary_only,
            Some(SummaryOnly::Budget | SummaryOnly::Memory | SummaryOnly::NotWorthSending)
        ) {
            return;
        }
        let cached = PruningBuild {
            sets: build.sets.clone(),
            batches: build.batches.clone(),
            rows: build.rows,
            batch_bytes: build.bytes,
        };
        let bytes = cached.retained_bytes();
        if bytes <= self.max_bytes.min(self.artifacts.room()) {
            self.artifacts
                .insert(self.key, Arc::new(cached), bytes, cost);
        }
    }
}

/// Whether the keys of a build rule out any unit of the scans its join reaches.
type RulesOut<'a> = &'a (dyn Fn(&[Option<Arc<KeySet>>]) -> bool + Sync);

/// When a build's evaluation stops early because its keys can no longer prune: a key set only
/// grows as rows are read, so once the keys so far rule out no unit of the scans its join
/// reaches, the rest of the build cannot either.
struct EarlyExit<'a> {
    rules_out: RulesOut<'a>,
    /// Whether the build stops while its rows are kept, which nothing but pruning would use (it
    /// is not selected to be built once); else only once its rows are let go past the caps.
    within_caps: bool,
}

/// The rows of a build at which its keys are tested while it is within its caps, then every
/// [`FOLD_ROWS`].
const FIRST_EXIT_ROWS: usize = 1 << 16;

/// The outcome of evaluating one build.
struct Evaluation {
    /// `None` if it failed or was let go.
    build: Option<EvaluatedBuild>,
    /// Whether it failed for want of memory.
    short_of_memory: bool,
}

/// Whether `error` is a want of memory, on this server or a worker.
fn short_of_memory(error: &datafusion::common::DataFusionError) -> bool {
    matches!(
        error.find_root(),
        datafusion::common::DataFusionError::ResourcesExhausted(_)
    ) || {
        let message = error.to_string();
        message.contains("Resources exhausted") || message.contains("short of memory")
    }
}

/// Why a build's rows do not stand in for it: the pass prunes with the summary of its keys only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryOnly {
    /// A complete summary from an earlier query.
    Cached,
    /// The pool declined the reservation for the build rows.
    Memory,
    /// The build passed `join_pruning_max_build_rows` or `join_pruning_max_build_bytes`.
    Caps,
    /// On a cluster, its rows are more than `replicated_rows_inline_max_size`, which every task of
    /// the join would carry in its plan.
    Shipping,
    /// On a cluster, its rows would take the query's shared builds past
    /// `join_pruning_max_shared_bytes`.
    Budget,
    /// On a cluster, sending its rows to each worker would move more bytes than building it
    /// once saves work.
    NotWorthSending,
}

/// Which rows of evaluated builds a query keeps.
struct Keep {
    /// The most rows and Arrow bytes of a build that keeps its rows.
    rows: usize,
    bytes: usize,
    /// The most bytes of a build whose rows ride in its tasks' plans; larger ones are shared.
    shipped: usize,
    /// On a cluster with `join_pruning_share_builds`, what is left of the bytes of shared rows
    /// that each worker of the query may receive.
    shared: Option<SharedBudget>,
    /// The workers the query is expected to run on, each of which receives a shared build.
    workers: usize,
}

/// The bytes of shared builds' rows that each worker of a query may still receive: the query's
/// `join_pruning_max_shared_bytes` over the workers it is expected to run on, taken by its builds
/// as they read their rows, which the pass evaluates side by side.
struct SharedBudget {
    left: AtomicU64,
    /// Builds that passed it.
    passed: AtomicU64,
}

impl SharedBudget {
    fn new(bytes: u64) -> Self {
        Self {
            left: AtomicU64::new(bytes),
            passed: AtomicU64::new(0),
        }
    }

    /// Takes `bytes`, if they are left.
    fn take(&self, bytes: u64) -> bool {
        self.left
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(bytes)
            })
            .is_ok()
    }

    fn give_back(&self, bytes: u64) {
        self.left.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// The reservations, in the server's memory pool, of the builds that a query evaluated first:
/// the rows its plan carries in place of those builds, held until the query ends. (Its joins
/// reserve the same rows again when they collect them as their build sides.)
pub(crate) struct BuildMemory {
    shared_rows: Vec<Arc<SharedRows>>,
    pool: Arc<dyn MemoryPool>,
    reservations: Mutex<Vec<MemoryReservation>>,
    // A hit stays charged to the elastic cache while the plan uses its buffers.
    pruning_builds: Mutex<Vec<Arc<PruningBuild>>>,
}

impl BuildMemory {
    fn new(pool: Arc<dyn MemoryPool>) -> Self {
        Self {
            pool,
            reservations: Mutex::new(vec![]),
            pruning_builds: Mutex::default(),
            shared_rows: Vec::new(),
        }
    }

    /// The bytes reserved.
    pub(crate) fn size(&self) -> usize {
        self.reservations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(MemoryReservation::size)
            .sum()
    }
}

/// What the pass did with one selected join's build.
#[derive(Debug, Clone)]
struct BuildReport {
    /// The order of evaluation: builds of a wave read the keys of builds of earlier waves.
    wave: usize,
    outcome: BuildOutcome,
    rows: usize,
    bytes: usize,
    millis: u128,
    /// The distinct keys of each key column (or intervals, beyond the exact set).
    keys: Vec<usize>,
    /// The filters of other joins that the build read their keys for.
    substituted: usize,
    /// Why the join was selected.
    reason: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildOutcome {
    Reused,
    /// Its rows stand in for the build.
    Evaluated,
    /// Its keys' summary prunes; the join builds as planned.
    SummaryOnly(SummaryOnly),
    /// Past a cap, out of memory, or failed: the join runs as planned.
    Abandoned,
    /// Not run: a build whose keys it reads was abandoned.
    Skipped,
}

/// What the pass did to one query, for its log line and EXPLAIN ANALYZE.
#[derive(Default)]
pub(crate) struct Report {
    selected: usize,
    evaluated: usize,
    reused: usize,
    abandoned: usize,
    build_rows: usize,
    build_millis: u128,
    keys: Vec<usize>,
    builds: Vec<BuildReport>,
    /// Each pruned scan's table and what pruning did to it.
    scans: Vec<(String, ScanPruning)>,
    millis: u128,
    /// The bytes of evaluated builds reserved in the server's memory pool for the query.
    reserved: usize,
    /// Builds whose keys' summaries prune but whose joins build as planned.
    summary_only: usize,
    /// The bytes of the builds whose rows stand in for them, which tasks carry in their plans.
    shipped_bytes: usize,
    /// Builds whose rows go to each worker once, beside the query's tasks, and their bytes.
    shared: usize,
    shared_bytes: usize,
    /// Joins selected for the work that building them once saves.
    build_once: usize,
    /// Of those, builds whose rows were not kept: past the caps, out of memory, past the shared
    /// bytes, or failed. Their joins build as planned.
    not_kept: usize,
    /// Builds that passed the query's `join_pruning_max_shared_bytes`.
    over_budget: usize,
    /// Builds evaluated again alone after running short of memory beside others.
    retried: usize,
    /// Partitioned joins collected on their evaluated builds (`adaptive_join_distribution`).
    adapted: usize,
    /// Whether an adapted join's output was exchanged as the join's was, for an operator above.
    rehashed: bool,
}

impl Report {
    /// The report as lines of text.
    pub(crate) fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "{} joins selected, {} evaluated, {} abandoned; builds {} rows in {} ms, keys {:?}; \
             pass {} ms; reserved {} bytes; summary only {}; rows in plan {} bytes; \
             shared {} ({} bytes); build once {}, not kept {}, over budget {}, retried {}, reused {}; \
             adapted {}{}",
            self.selected,
            self.evaluated,
            self.abandoned,
            self.build_rows,
            self.build_millis,
            self.keys,
            self.millis,
            self.reserved,
            self.summary_only,
            self.shipped_bytes,
            self.shared,
            self.shared_bytes,
            self.build_once,
            self.not_kept,
            self.over_budget,
            self.retried,
            self.reused,
            self.adapted,
            if self.rehashed {
                " (output exchanged)"
            } else {
                ""
            }
        )];
        for (index, build) in self.builds.iter().enumerate() {
            lines.push(format!(
                "build {index} (wave {}, {}): {:?}, {} rows, {} bytes, {} ms, keys {:?}, \
                 filters substituted {}",
                build.wave,
                build.reason,
                build.outcome,
                build.rows,
                build.bytes,
                build.millis,
                build.keys,
                build.substituted
            ));
        }
        for (table, scan) in &self.scans {
            lines.push(format!(
                "scan {table}: units {}->{} (bounds -{}, buckets -{}, row groups -{}), \
                 bytes {}->{}",
                scan.units,
                scan.kept_units,
                scan.by_bounds,
                scan.by_buckets,
                scan.by_row_groups,
                scan.bytes,
                scan.kept_bytes
            ));
        }
        lines
    }
}

/// The plan after the pass, what the pass did, and the memory of the builds it holds.
pub(crate) struct Pruned {
    pub(crate) plan: Arc<dyn ExecutionPlan>,
    pub(crate) report: Option<Report>,
    pub(crate) memory: Option<BuildMemory>,
}

/// The table a scan reads, by the directory of its first file: `table` of
/// `.../table/data/file.parquet`.
fn scan_table(config: &FileScanConfig) -> String {
    config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .next()
        .and_then(|unit| {
            let parts: Vec<_> = unit.object_meta.location.parts().collect();
            let data = parts.iter().rposition(|part| part.as_ref() == "data")?;
            Some(parts.get(data.checked_sub(1)?)?.as_ref().to_string())
        })
        .unwrap_or_else(|| "scan".to_string())
}

impl DistributedJobRunner {
    /// The plan with the builds of its pruning joins evaluated and put in it, and the units of the
    /// scans their filters reach that hold none of their keys dropped; as it is with the option
    /// off or nothing to prune.
    #[cfg(test)]
    pub(super) async fn prune_joins(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self.prune_joins_reporting(ctx, plan).await?.plan)
    }

    /// [`Self::prune_joins`], with what the pass did and the memory it holds for the query.
    ///
    /// Builds are evaluated in waves: a build whose scans read the dynamic filter of another
    /// selected join runs after that join's build, with the summaries of its keys in place of the
    /// filter (`join_pruning_chains`), so that a chain of joins prunes the fact table by the
    /// reduced parent.
    pub(crate) async fn prune_joins_reporting(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Pruned> {
        let unchanged = |plan| Pruned {
            plan,
            report: None,
            memory: None,
        };
        let options = LakeserveOptions::of(ctx.state_ref().read().config().options())?
            .distributed
            .clone();
        // Plans that write rows only read what they write: with `join_pruning_writes`, their
        // reads are pruned as a query's are.
        let allowed = if options.join_pruning_writes {
            Effects::Staged
        } else {
            Effects::None
        };
        // Without join pruning, only a partitioned join that exchanges both its sides may adapt
        // its distribution: a plan without one is left as it is before anything is estimated.
        let adapts = options.adaptive_join_distribution
            && self.cluster.is_some()
            && (options.join_pruning
                || plan.exists(|node| {
                    Ok(node.downcast_ref::<HashJoinExec>().is_some_and(|join| {
                        *join.partition_mode() == PartitionMode::Partitioned
                            && is_hash_exchange(join.left())
                            && is_hash_exchange(join.right())
                    }))
                })?);
        if !(options.join_pruning || options.build_once || adapts) || effects(&plan)? > allowed {
            return Ok(unchanged(plan));
        }
        let mut selection = Selection::of(&options);
        // In one process, predicate transfer passes filters between the inputs of a tree of
        // joins when it is on: the pass does not do it twice.
        let transfer = LakeserveOptions::of(ctx.state_ref().read().config().options())?
            .optimizer
            .predicate_transfer;
        selection.chains &= self.cluster.is_some() || !transfer;
        // On a cluster, builds kept to share follow the collected-join thresholds, and the bytes
        // the query sends its workers are bounded.
        let collected = {
            let state = ctx.state_ref();
            let state = state.read();
            let optimizer = &state.config().options().optimizer;
            (
                optimizer.hash_join_single_partition_threshold_rows,
                optimizer.hash_join_single_partition_threshold,
            )
        };
        let workers = match &self.cluster {
            Some(cluster) => match classify(cluster, &plan, &options)?.class {
                PlacementClass::Local => 0,
                class => class.processes(),
            },
            None => 1,
        };
        let keep = Keep::of(self.cluster.is_some(), workers, &options, collected);
        if adapts {
            selection.adaptive = Some(Adaptive {
                workers,
                min_probe_bytes: options.adaptive_join_min_probe_bytes,
                rows: collected.0,
                bytes: collected.1,
            });
        }
        if keep.shared.is_some() && options.build_once {
            selection.build_once = Some(BuildOnce {
                workers,
                min_bytes: options.build_once_min_bytes,
                max_replicated_bytes: options.replicated_scan_max_size,
                rows_inline_max: options.replicated_rows_inline_max_size,
            });
        }
        // Without pruning, a join is selected only to be built once, which takes a cluster of
        // several workers: anywhere else the pass has nothing to select.
        if !selection.prune
            && selection.build_once.is_none_or(|once| once.workers < 2)
            && selection
                .adaptive
                .is_none_or(|adaptive| adaptive.workers < 2)
        {
            return Ok(unchanged(plan));
        }
        let candidates = select(&plan, selection)?;
        if candidates.is_empty() {
            return Ok(unchanged(plan));
        }
        let config = ctx.state_ref().read().config().clone();
        let started = Instant::now();
        let mut report = Report {
            selected: candidates.len(),
            build_once: candidates.iter().filter(|c| c.build_once).count(),
            ..Report::default()
        };
        // Whether the summary of a build's keys does anything without its rows: it prunes, or a
        // later build reads it in place of the join's filter.
        let needed: HashSet<u64> = candidates
            .iter()
            .flat_map(|c| c.needs.iter().copied())
            .collect();
        // A partitioned join's build is large, and kept to its summary past the caps it would run
        // twice, in the pass and in the plan, reading its scans twice: it is let go instead.
        let summaries_used: Vec<bool> = candidates
            .iter()
            .map(|c| {
                Ok((!c.scans.is_empty() || needed.contains(&c.filter))
                    && !c.partitioned
                    && can_reuse_summary(&c.build)?)
            })
            .collect::<Result<_>>()?;
        // Whether a later build reads a build's keys in place of its join's filter.
        let chained: Vec<bool> = candidates
            .iter()
            .map(|c| needed.contains(&c.filter))
            .collect();
        // The scans the selected joins reach, for testing the keys of a build as it is read.
        let reached: HashSet<usize> = candidates
            .iter()
            .flat_map(|c| c.scans.iter().map(|scan| scan.node))
            .collect();
        let mut scan_configs: HashMap<usize, FileScanConfig> = HashMap::new();
        plan.apply(|node| {
            if reached.contains(&node_id(node))
                && let Some((config, _)) = parquet_scan(node)
            {
                scan_configs.insert(node_id(node), config.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let metadata = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        let row_group_tests = options.join_pruning_row_groups;
        let rules_out = |candidate: &Candidate, sets: &[Option<Arc<KeySet>>]| -> bool {
            candidate.scans.iter().any(|scan| {
                let Some(config) = scan_configs.get(&scan.node) else {
                    return true;
                };
                let tests: Vec<KeyTest> = scan
                    .keys
                    .iter()
                    .filter_map(|(key, column, name)| {
                        Some(KeyTest {
                            column: *column,
                            name: name.clone(),
                            set: Arc::clone(sets.get(*key)?.as_ref()?),
                        })
                    })
                    .collect();
                if tests.is_empty() {
                    return false;
                }
                let mut row_groups = RowGroupBounds::new(metadata.as_ref());
                let levels = row_group_tests.then_some(&mut row_groups);
                let (_, counts) = prune_scan(config, &tests, false, levels);
                counts.kept_units < counts.units
            })
        };
        JOIN_PRUNING.queries.fetch_add(1, Ordering::Relaxed);
        JoinPruningCounters::add(&JOIN_PRUNING.joins_selected, candidates.len());
        let mut memory = BuildMemory::new(Arc::clone(&ctx.runtime_env().memory_pool));
        let count = candidates.len();
        // A build that adapts its join's distribution keeps its rows within its own caps and goes
        // to each worker once, outside the budget of builds kept for pruning.
        let adaptive_keeps: Vec<Option<Keep>> = candidates
            .iter()
            .map(|candidate| {
                candidate.adaptive.map(|(rows, bytes)| Keep {
                    rows,
                    bytes,
                    shipped: keep.shipped,
                    shared: Some(SharedBudget::new(u64::MAX)),
                    workers: keep.workers,
                })
            })
            .collect();

        let mut builds: Vec<Option<EvaluatedBuild>> = (0..count).map(|_| None).collect();
        let mut sets: Vec<Vec<Option<Arc<KeySet>>>> = vec![vec![]; count];
        let mut reports: Vec<Option<BuildReport>> = vec![None; count];
        // The summaries of the keys of each evaluated join, by its filter's id.
        let mut substitutes: HashMap<u64, Vec<Option<Arc<KeySummary>>>> = HashMap::new();
        let mut failed: HashSet<u64> = HashSet::new();
        let mut pending: Vec<usize> = (0..count).collect();
        let mut wave = 0;
        while !pending.is_empty() {
            let (blocked, rest): (Vec<usize>, Vec<usize>) = pending
                .into_iter()
                .partition(|&index| !candidates[index].needs.is_disjoint(&failed));
            for index in blocked {
                failed.insert(candidates[index].filter);
                reports[index] = Some(BuildReport {
                    wave,
                    outcome: BuildOutcome::Skipped,
                    rows: 0,
                    bytes: 0,
                    millis: 0,
                    keys: vec![],
                    substituted: 0,
                    reason: candidates[index].reason(),
                });
            }
            let (ready, waiting): (Vec<usize>, Vec<usize>) = rest.into_iter().partition(|&index| {
                candidates[index]
                    .needs
                    .iter()
                    .all(|filter| substitutes.contains_key(filter))
            });
            if ready.is_empty() {
                // Selection ordered them; nothing left can run.
                for index in waiting {
                    reports[index] = Some(BuildReport {
                        wave,
                        outcome: BuildOutcome::Skipped,
                        rows: 0,
                        bytes: 0,
                        millis: 0,
                        keys: vec![],
                        substituted: 0,
                        reason: candidates[index].reason(),
                    });
                }
                break;
            }
            // Builds that compute run a few at a time: each is a query of its own on every worker,
            // and side by side they divide the workers' memory between them.
            let computing =
                tokio::sync::Semaphore::new(match options.join_pruning_computing_builds_at_once {
                    0 => tokio::sync::Semaphore::MAX_PERMITS,
                    n => n,
                });
            let evaluate = |index: usize, alone: bool| {
                let needed: HashMap<u64, Vec<Option<Arc<KeySummary>>>> = candidates[index]
                    .needs
                    .iter()
                    .filter_map(|filter| Some((*filter, substitutes.get(filter)?.clone())))
                    .collect();
                let candidate = &candidates[index];
                let keep = adaptive_keeps[index].as_ref().unwrap_or(&keep);
                let (memory, options) = (&memory, &options);
                let summary_used = summaries_used[index];
                let config = &config;
                let computing = &computing;
                let rules_out = |sets: &[Option<Arc<KeySet>>]| rules_out(candidate, sets);
                // A build whose keys only prune stops once they rule out nothing; a chain's
                // later builds read them whatever they prune here.
                let early = options.join_pruning_early_exit
                    && !chained[index]
                    && candidate.adaptive.is_none();
                let within_caps = !candidate.build_once;
                async move {
                    let reuse = summary_used
                        .then(|| PruningReuse::for_build(config, candidate))
                        .flatten();
                    if let Some(hit) = reuse.as_ref().and_then(|reuse| reuse.take(memory, keep)) {
                        return hit;
                    }
                    let _permit = match candidate.computes && !alone {
                        true => computing.acquire().await.ok(),
                        false => None,
                    };
                    let start = Instant::now();
                    let result = self
                        .evaluate_build(
                            ctx,
                            &candidate.build,
                            &candidate.build_keys,
                            options,
                            &needed,
                            memory,
                            keep,
                            summary_used,
                            early.then_some(EarlyExit {
                                rules_out: &rules_out,
                                within_caps,
                            }),
                            match candidate.prunes || !options.build_once_weigh_sending {
                                // A build that prunes is worth its rows for that already.
                                true => 0,
                                false => candidate.saved,
                            },
                        )
                        .await;
                    if let (Some(reuse), Some(build)) = (reuse, &result.build) {
                        reuse.store(build, start.elapsed());
                    }
                    result
                }
            };
            let mut results: Vec<Evaluation> =
                futures::future::join_all(ready.iter().map(|&index| evaluate(index, false))).await;
            // A build that ran short of memory beside others runs again alone, rather than leave
            // its join to build it as planned in every worker's task.
            if options.join_pruning_retry_builds_alone && ready.len() > 1 {
                for (&index, result) in ready.iter().zip(results.iter_mut()) {
                    if result.build.is_none() && result.short_of_memory {
                        log::debug!("join pruning: evaluating a build again alone");
                        report.retried += 1;
                        *result = evaluate(index, true).await;
                    }
                }
            }
            let results = results.into_iter().map(|result| result.build);
            for (&index, build) in ready.iter().zip(results) {
                let candidate = &candidates[index];
                let kept = build.as_ref().is_some_and(|build| build.batches.is_some());
                if candidate.build_once && !kept {
                    report.not_kept += 1;
                }
                let Some(build) = build else {
                    failed.insert(candidate.filter);
                    reports[index] = Some(BuildReport {
                        wave,
                        outcome: BuildOutcome::Abandoned,
                        rows: 0,
                        bytes: 0,
                        millis: 0,
                        keys: vec![],
                        substituted: candidate.needs.len(),
                        reason: candidate.reason(),
                    });
                    continue;
                };
                let key_sets = build.sets.clone();
                substitutes.insert(
                    candidate.filter,
                    key_sets
                        .iter()
                        .map(|set| set.as_ref().map(|set| Arc::clone(set.summary())))
                        .collect(),
                );
                reports[index] = Some(BuildReport {
                    wave,
                    outcome: match build.summary_only {
                        _ if build.reused => BuildOutcome::Reused,
                        None => BuildOutcome::Evaluated,
                        Some(why) => BuildOutcome::SummaryOnly(why),
                    },
                    rows: build.rows,
                    bytes: build.bytes,
                    millis: build.millis,
                    keys: key_sets
                        .iter()
                        .map(|set| set.as_ref().map_or(0, |set| set.key_count()))
                        .collect(),
                    substituted: candidate.needs.len(),
                    reason: candidate.reason(),
                });
                sets[index] = key_sets;
                builds[index] = Some(build);
            }
            pending = waiting;
            wave += 1;
        }
        report.builds = reports.into_iter().flatten().collect();
        report.over_budget = keep
            .shared
            .as_ref()
            .map_or(0, |budget| budget.passed.load(Ordering::Relaxed) as usize);
        report.build_millis = started.elapsed().as_millis();
        JoinPruningCounters::add(
            &JOIN_PRUNING.build_micros,
            started.elapsed().as_micros() as usize,
        );
        // The tests of each reached scan, and whether a join reaching it built nothing.
        let mut tests: HashMap<usize, (Vec<KeyTest>, bool)> = HashMap::new();
        // The evaluated build of each join, and whether the join was partitioned.
        let mut joins: HashMap<usize, (Arc<dyn ExecutionPlan>, bool, bool)> = HashMap::new();
        for ((candidate, build), sets) in candidates.iter().zip(builds).zip(sets) {
            let Some(build) = build else {
                report.abandoned += 1;
                continue;
            };
            if build.reused {
                report.reused += 1;
            } else {
                report.evaluated += 1;
                report.build_rows += build.rows;
            }
            report
                .keys
                .extend(sets.iter().flatten().map(|set| set.key_count()));
            for scan in &candidate.scans {
                let entry = tests.entry(scan.node).or_default();
                entry.1 |= build.rows == 0;
                for (key, column, name) in &scan.keys {
                    if let Some(Some(set)) = sets.get(*key) {
                        entry.0.push(KeyTest {
                            column: *column,
                            name: name.clone(),
                            set: Arc::clone(set),
                        });
                    }
                }
            }
            let Some(batches) = build.batches else {
                report.summary_only += 1;
                continue;
            };
            let schema = Arc::new(candidate.build.schema().as_ref().clone());
            let batches = batches
                .into_iter()
                .map(|batch| batch.with_schema(Arc::clone(&schema)))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let (scan, shared) = build_scan(&candidate.build, schema, batches, build.shared)?;
            match shared {
                // The rows as they are sent count too, until the query ends.
                Some(rows) => {
                    let reservation =
                        MemoryConsumer::new("JoinPruningSharedRows").register(&memory.pool);
                    if let Err(e) = reservation.try_grow(rows.ipc.len()) {
                        log::debug!("join pruning: no memory to send a build's rows: {e}");
                        // Dependent builds may already have used these exact rows' keys.
                        return Ok(unchanged(plan));
                    }
                    memory
                        .reservations
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(reservation);
                    memory.shared_rows.push(rows);
                    report.shared += 1;
                    report.shared_bytes += build.bytes;
                }
                None => report.shipped_bytes += build.bytes,
            }
            joins.insert(
                candidate.join,
                (scan, candidate.partitioned, candidate.adaptive.is_some()),
            );
            if candidate.adaptive.is_some() {
                report.adapted += 1;
            }
        }
        JoinPruningCounters::add(&JOIN_PRUNING.joins_evaluated, report.evaluated);
        JoinPruningCounters::add(&JOIN_PRUNING.builds_reused, report.reused);
        JoinPruningCounters::add(&JOIN_PRUNING.joins_abandoned, report.abandoned);
        JoinPruningCounters::add(&JOIN_PRUNING.build_rows, report.build_rows);
        JoinPruningCounters::add(&JOIN_PRUNING.joins_summary_only, report.summary_only);
        JoinPruningCounters::add(&JOIN_PRUNING.shipped_bytes, report.shipped_bytes);
        JoinPruningCounters::add(&JOIN_PRUNING.shared_builds, report.shared);
        JoinPruningCounters::add(&JOIN_PRUNING.build_once_selected, report.build_once);
        JoinPruningCounters::add(&JOIN_PRUNING.build_once_not_kept, report.not_kept);
        JoinPruningCounters::add(&JOIN_PRUNING.shared_over_budget, report.over_budget);
        if joins.is_empty() && tests.is_empty() {
            report.millis = started.elapsed().as_millis();
            log_report(&report);
            return Ok(Pruned {
                plan,
                report: Some(report),
                memory: None,
            });
        }
        let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        // The plan with the evaluated builds in it and the reached scans pruned. A join that
        // adapted its distribution reads its probe side where it is, rather than exchanged; with
        // `rehash`, its output is exchanged as the join's was, for an operator above that needs it
        // partitioned so.
        let rewrite = |rehash: bool| -> Result<Rewritten> {
            let mut joins = joins.clone();
            let mut tests = tests.clone();
            let mut scan_report = vec![];
            let rewritten = Arc::clone(&plan)
                .transform_down(|node| {
                    let id = node_id(&node);
                    if let Some((build, partitioned, adaptive)) = joins.remove(&id)
                        && let Some(join) = node.downcast_ref::<HashJoinExec>()
                    {
                        return Ok(Transformed::yes(match adaptive {
                            true => with_adapted_build(join, build, rehash)?,
                            false => with_build(join, build, partitioned)?,
                        }));
                    }
                    if let Some((scan_tests, empty)) = tests.remove(&id)
                        && let Some((config, _)) = parquet_scan(&node)
                    {
                        // Column positions and file paths are relative to this scan.
                        let mut row_groups = RowGroupBounds::new(cache.as_ref());
                        let levels = options.join_pruning_row_groups.then_some(&mut row_groups);
                        let (pruned, counts) = prune_scan(config, &scan_tests, empty, levels);
                        scan_report.push((scan_table(config), counts));
                        if let Some(mut pruned) = pruned {
                            if !options.join_pruning_replicate_by_bytes_before {
                                for group in &mut pruned.file_groups {
                                    for index in 0..group.len() {
                                        let unit = &mut group[index];
                                        if let Some(marked) = unit.extensions.get::<JoinPruned>() {
                                            let marked = JoinPruned {
                                                replicate_by_before: false,
                                                ..*marked
                                            };
                                            unit.extensions.insert(marked);
                                        }
                                    }
                                }
                            }
                            return Ok(Transformed::yes(
                                DataSourceExec::from_data_source(pruned) as Arc<dyn ExecutionPlan>
                            ));
                        }
                    }
                    Ok(Transformed::no(node))
                })?
                .data;
            Ok((rewritten, scan_report))
        };
        let state = ctx.state();
        let sane = |plan: &Arc<dyn ExecutionPlan>| {
            check_plan_tree_sanity(plan, &state.config_options().optimizer)
        };
        let adapts_here = joins.values().any(|(_, _, adaptive)| *adaptive);
        let (mut rewritten, mut scan_report) = rewrite(false)?;
        if adapts_here && sane(&rewritten).is_err() {
            (rewritten, scan_report) = rewrite(true)?;
            report.rehashed = true;
        }
        for (_, counts) in &scan_report {
            record(counts);
        }
        report.scans.extend(scan_report);
        report.millis = started.elapsed().as_millis();
        if let Err(e) = sane(&rewritten) {
            log::warn!(
                "join pruning: the rewritten plan fails the sanity check; running it as planned: {e}"
            );
            JOIN_PRUNING.plans_rejected.fetch_add(1, Ordering::Relaxed);
            return Ok(Pruned {
                plan,
                report: Some(report),
                memory: None,
            });
        }
        report.reserved = memory.size();
        log_report(&report);
        Ok(Pruned {
            plan: rewritten,
            report: Some(report),
            memory: Some(memory),
        })
    }

    /// The rows and key sets of `build`, read on a fresh copy of it as a query of its own, with
    /// the keys of `substitutes` standing in for the filters it reads of joins evaluated before it.
    /// The rows are kept within `keep`'s caps and, for rows to share, its budget. Past them, if
    /// `summary_used`, the rows are let go and the keys summarized, to the end of the build but no
    /// more than `join_pruning_max_summary_rows`; else, or past that limit or on failure, `None`
    /// as soon as it is known, after which the join runs as planned. The plan's own subtree is not
    /// run. The rows kept are reserved in `memory`.
    #[expect(clippy::too_many_arguments)]
    async fn evaluate_build(
        &self,
        ctx: &SessionContext,
        build: &Arc<dyn ExecutionPlan>,
        build_keys: &[PhysicalExprRef],
        options: &DistributedOptions,
        substitutes: &HashMap<u64, Vec<Option<Arc<KeySummary>>>>,
        memory: &BuildMemory,
        keep: &Keep,
        summary_used: bool,
        exit: Option<EarlyExit<'_>>,
        saved: u64,
    ) -> Evaluation {
        let started = Instant::now();
        let reservation = MemoryConsumer::new("JoinPruningBuild").register(&memory.pool);
        // The bytes of the shared budget this build took.
        let mut taken = 0u64;
        let result = async {
            // A copy with its own state whose joins keep their dynamic filters, and whose scans
            // read the keys of the joins evaluated before it in place of their filters; selection
            // left out builds that read the filters of other joins, which the copy would not see
            // updated.
            let copy = with_substitutes(fresh_copy(build)?, substitutes)?;
            let copy = strip_orphaned_dynamic_filters(copy)?;
            let mut keys = KeyCollector::try_new(build_keys, &build.schema())?;
            let (mut stream, _) = self.execute_at_priority(ctx, copy, None, false).await?;
            let (mut rows, mut bytes) = (0usize, 0usize);
            let mut batches = Some(vec![]);
            let mut summary_only = None;
            let mut next_check = FIRST_EXIT_ROWS;
            while let Some(batch) = stream.next().await.transpose()? {
                // A scan's or filter's batch of few rows may hold the buffers of all the rows it
                // was cut from: the build keeps, counts and ships its own rows only.
                let batch = compact(&batch)?;
                rows += batch.num_rows();
                bytes += batch.get_array_memory_size();
                if rows > options.join_pruning_max_summary_rows {
                    log::debug!("join pruning: abandoned a build past {rows} rows");
                    return Ok(None);
                }
                keys.add(&batch)?;
                if let Some(exit) = &exit
                    && rows >= next_check
                    && (exit.within_caps || batches.is_none())
                {
                    next_check = rows + FOLD_ROWS;
                    if !(exit.rules_out)(&keys.current()?) {
                        log::debug!(
                            "join pruning: let go of a build whose keys after {rows} rows rule \
                             out no unit"
                        );
                        JoinPruningCounters::add(&JOIN_PRUNING.builds_exited, 1);
                        return Ok(None);
                    }
                }
                if let Some(kept) = &mut batches {
                    let mut why =
                        (rows > keep.rows || bytes > keep.bytes).then_some(SummaryOnly::Caps);
                    // Rows sent to each worker cost their bytes there: worth it only within the
                    // work that building them once saves.
                    if why.is_none()
                        && saved > 0
                        && bytes > keep.shipped
                        && (bytes as u64).saturating_mul(keep.workers as u64) > saved
                    {
                        why = Some(SummaryOnly::NotWorthSending);
                    }
                    // Rows past the shipped cap are shared: they take their bytes of the budget.
                    if why.is_none()
                        && bytes > keep.shipped
                        && let Some(budget) = &keep.shared
                    {
                        let more = bytes as u64 - taken;
                        if budget.take(more) {
                            taken += more;
                        } else {
                            budget.passed.fetch_add(1, Ordering::Relaxed);
                            why = Some(SummaryOnly::Budget);
                        }
                    }
                    if why.is_none() && reservation.try_grow(batch.get_array_memory_size()).is_err()
                    {
                        why = Some(SummaryOnly::Memory);
                    }
                    match why {
                        None => {
                            if batch.num_rows() > 0 {
                                kept.push(batch);
                            }
                        }
                        Some(why) if summary_used && options.join_pruning_summarize_past_caps => {
                            // Past its caps, the build keeps only its keys' summaries, which
                            // prune, and its join builds as planned.
                            batches = None;
                            reservation.free();
                            keys.summarize_only()?;
                            summary_only = Some(why);
                            // Test the keys at once: a summary that prunes nothing is not read on.
                            next_check = rows;
                        }
                        Some(why) => {
                            // Nothing would use its keys alone: the build stops here.
                            log::debug!(
                                "join pruning: let go of a build past {rows} rows and {bytes} \
                                 bytes ({why:?})"
                            );
                            return Ok(None);
                        }
                    }
                }
            }
            let mut shared = false;
            if batches.is_some() && bytes > keep.shipped {
                if keep.shared.is_some() {
                    // Rows each worker of the query receives once, which its tasks read.
                    shared = true;
                } else {
                    // Rows every task of the join would carry: its workers build it as planned.
                    if !summary_used {
                        return Ok(None);
                    }
                    batches = None;
                    reservation.free();
                    summary_only = Some(SummaryOnly::Shipping);
                }
            }
            Ok::<_, datafusion::common::DataFusionError>(Some(EvaluatedBuild {
                batches,
                sets: keys.finish()?,
                rows,
                bytes,
                millis: started.elapsed().as_millis(),
                summary_only,
                reused: false,
                shared,
            }))
        }
        .await;
        let give_back = |kept: bool| {
            if let Some(budget) = &keep.shared
                && !kept
            {
                budget.give_back(taken);
            }
        };
        match result {
            Ok(Some(build)) => {
                give_back(build.shared);
                memory
                    .reservations
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(reservation);
                Evaluation {
                    build: Some(build),
                    short_of_memory: false,
                }
            }
            Ok(None) => {
                give_back(false);
                Evaluation {
                    build: None,
                    short_of_memory: false,
                }
            }
            Err(e) => {
                give_back(false);
                log::debug!("join pruning: abandoned a build that failed: {e}");
                Evaluation {
                    build: None,
                    short_of_memory: short_of_memory(&e),
                }
            }
        }
    }
}

impl Keep {
    /// The rows a query keeps: in one process, where nothing is shipped, any within
    /// `join_pruning_max_build_rows` and `_bytes`; on a cluster, those within
    /// `replicated_rows_inline_max_size` in its tasks' plans, as every task of the join carries
    /// them, and with `join_pruning_share_builds` larger ones up to `collected`, the session's
    /// collected-join thresholds of rows and bytes, sent to each of the query's expected
    /// `workers` once, within `join_pruning_max_shared_bytes` all told.
    fn of(
        cluster: bool,
        workers: usize,
        options: &DistributedOptions,
        collected: (usize, usize),
    ) -> Self {
        let mut keep = Keep {
            rows: options.join_pruning_max_build_rows,
            bytes: options.join_pruning_max_build_bytes,
            shipped: usize::MAX,
            shared: None,
            workers: workers.max(1),
        };
        if cluster {
            keep.shipped = options.replicated_rows_inline_max_size;
            if options.join_pruning_share_builds {
                if options.join_pruning_share_up_to_collected {
                    keep.rows = keep.rows.max(collected.0);
                    keep.bytes = keep.bytes.max(collected.1);
                }
                keep.shared = Some(SharedBudget::new(
                    options.join_pruning_max_shared_bytes / workers.max(1) as u64,
                ));
            }
        }
        keep
    }
}

/// `join`, partitioned, collecting `build`, the rows its build side was evaluated to, and reading
/// its probe side where it is rather than exchanged; with `rehash`, its output exchanged as the
/// partitioned join's was, for an operator above that needs it partitioned so.
// DataFusion deprecates `with_dynamic_filter_expr` without a replacement: it sets a join's filter
// only when it decodes a plan. The rebuilt joins keep theirs with it.
#[expect(deprecated)]
fn with_adapted_build(
    join: &HashJoinExec,
    build: Arc<dyn ExecutionPlan>,
    rehash: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    #[expect(deprecated)]
    let filter = join.dynamic_filter_expr().cloned();
    let mut rebuilt = join
        .builder()
        .reset_state()
        .recompute_properties()
        .with_partition_mode(PartitionMode::CollectLeft)
        .with_new_children(vec![build, Arc::clone(unpartitioned(join.right()))])?
        .build()?;
    if let Some(filter) = filter {
        rebuilt = rebuilt.with_dynamic_filter_expr(filter)?;
    }
    let rebuilt: Arc<dyn ExecutionPlan> = Arc::new(rebuilt);
    match &join.properties().partitioning {
        partitioning @ Partitioning::Hash(_, _) if rehash => Ok(Arc::new(
            RepartitionExec::try_new(rebuilt, partitioning.clone())?,
        )),
        _ => Ok(rebuilt),
    }
}

/// `join` reading `build` as its build side, with state of its own (a rebuilt join otherwise
/// shares its build table with the join it was rebuilt from) and its dynamic filter, which its
/// probe side's scans keep.
// DataFusion deprecates `with_dynamic_filter_expr` without a replacement: it sets a join's filter
// only when it decodes a plan. The rebuilt joins keep theirs with it.
#[expect(deprecated)]
fn with_build(
    join: &HashJoinExec,
    build: Arc<dyn ExecutionPlan>,
    partitioned: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    #[expect(deprecated)]
    let filter = join.dynamic_filter_expr().cloned();
    let mut builder = join.builder().reset_state().recompute_properties();
    if partitioned {
        // The build is one partition now: the join collects it, and its probe side stays
        // partitioned as it was, which its output is partitioned as.
        builder = builder.with_partition_mode(PartitionMode::CollectLeft);
    }
    let mut rebuilt = builder
        .with_new_children(vec![build, Arc::clone(join.right())])?
        .build()?;
    if let Some(filter) = filter {
        rebuilt = rebuilt.with_dynamic_filter_expr(filter)?;
    }
    Ok(Arc::new(rebuilt))
}

/// A build's scan of its evaluated rows, and those rows as they are sent if they are shared.
type BuildScan = (Arc<dyn ExecutionPlan>, Option<Arc<SharedRows>>);

/// The scan of the rows of `build` that the query evaluated first, which stands in for it: one
/// partition, ordered as `build` is, and with the constant columns `build` declares, which
/// operators above may rely on for their orderings, restated by a filter that every row passes.
fn build_scan(
    build: &Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    shared: bool,
) -> Result<BuildScan> {
    let mut source =
        MemorySourceConfig::try_new(std::slice::from_ref(&batches), Arc::clone(&schema), None)?;
    if let Some(ordering) = build.output_ordering()
        && sorted(&batches, &schema, ordering)?
    {
        source = source.try_with_sort_information(vec![ordering.clone()])?;
    }
    mark_evaluated_build(&source);
    let shared = match shared {
        true => Some(share_build(&source)?),
        false => None,
    };
    let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(source);
    let mut constants: Vec<PhysicalExprRef> = vec![];
    let mut seen = HashSet::new();
    for constant in build.equivalence_properties().constants() {
        let Some(column) = constant.expr.downcast_ref::<Column>() else {
            continue;
        };
        if !seen.insert(column.index())
            || schema
                .fields()
                .get(column.index())
                .is_none_or(|field| field.name() != column.name())
        {
            continue;
        }
        let value = match (batches.first(), &constant.across_partitions) {
            (Some(first), _) => ScalarValue::try_from_array(first.column(column.index()), 0)?,
            (None, AcrossPartitions::Uniform(Some(value))) => value.clone(),
            (None, _) => continue,
        };
        if value.is_null() || !holds_everywhere(&batches, column.index(), &value) {
            continue;
        }
        constants.push(Arc::new(BinaryExpr::new(
            Arc::new(column.clone()),
            Operator::Eq,
            lit(value),
        )));
    }
    if constants.is_empty() {
        return Ok((scan, shared));
    }
    Ok((
        Arc::new(FilterExec::try_new(conjunction(constants), scan)?),
        shared,
    ))
}

/// Whether every row of `batches` holds `value`, not NULL, in column `index`.
fn holds_everywhere(batches: &[RecordBatch], index: usize, value: &ScalarValue) -> bool {
    let Ok(scalar) = value.to_array() else {
        return false;
    };
    let scalar = Scalar::new(scalar);
    batches.iter().all(|batch| {
        let column = batch.column(index);
        column.null_count() == 0
            && eq(column, &scalar)
                .is_ok_and(|equal| equal.null_count() == 0 && equal.true_count() == equal.len())
    })
}

/// Whether the rows of `batches`, in order, are sorted by `ordering`.
fn sorted(batches: &[RecordBatch], schema: &SchemaRef, ordering: &LexOrdering) -> Result<bool> {
    let fields = ordering
        .iter()
        .map(|sort| {
            Ok(SortField::new_with_options(
                sort.expr.data_type(schema)?,
                sort.options,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let converter = RowConverter::new(fields)?;
    let mut last: Option<OwnedRow> = None;
    for batch in batches {
        let columns = ordering
            .iter()
            .map(|sort| sort.expr.evaluate(batch)?.into_array(batch.num_rows()))
            .collect::<Result<Vec<_>>>()?;
        let rows = converter.convert_columns(&columns)?;
        for index in 0..rows.num_rows() {
            let row = rows.row(index);
            if last.as_ref().is_some_and(|last| last.row() > row) {
                return Ok(false);
            }
            last = Some(row.owned());
        }
    }
    Ok(true)
}

/// `batch` in buffers of its own rows. Taking rows copies the views of string and binary view
/// columns but keeps the data buffers they point into, which may hold the strings of every row
/// they were cut from: those columns are gathered into buffers of their own too.
fn compact(batch: &RecordBatch) -> Result<RecordBatch> {
    let rows = u32::try_from(batch.num_rows()).map_err(|_| {
        datafusion::common::DataFusionError::Execution("a build batch is too large".to_string())
    })?;
    let taken = take_record_batch(batch, &UInt32Array::from_iter_values(0..rows))?;
    if !taken.columns().iter().any(|column| {
        matches!(
            column.data_type(),
            DataType::Utf8View | DataType::BinaryView
        )
    }) {
        return Ok(taken);
    }
    let columns = taken
        .columns()
        .iter()
        .map(|column| match column.data_type() {
            DataType::Utf8View => Arc::new(column.as_string_view().gc()) as ArrayRef,
            DataType::BinaryView => Arc::new(column.as_binary_view().gc()) as ArrayRef,
            _ => Arc::clone(column),
        })
        .collect();
    Ok(RecordBatch::try_new(taken.schema(), columns)?)
}

/// Keys of a build that is past its caps are folded into their summaries this many at a time.
const FOLD_ROWS: usize = 1 << 20;

/// The keys of a build as it is read: each key's values while the build is within its caps,
/// which bucket pruning needs, and past them only each key's summary, folded from the values
/// [`FOLD_ROWS`] keys at a time, so that a build of any size is summarized in bounded memory.
struct KeyCollector {
    keys: Vec<PhysicalExprRef>,
    data_types: Vec<DataType>,
    pending: Vec<Vec<ArrayRef>>,
    pending_rows: usize,
    /// Each key's summary of the values folded so far; `None` once a key has none.
    folded: Vec<Option<KeySummary>>,
    folding: bool,
}

impl KeyCollector {
    fn try_new(keys: &[PhysicalExprRef], schema: &SchemaRef) -> Result<Self> {
        let data_types = keys
            .iter()
            .map(|key| key.data_type(schema))
            .collect::<Result<Vec<_>>>()?;
        let folded = data_types
            .iter()
            .map(|data_type| {
                KeySummary::try_new(&[new_empty_array(data_type)], KeySet::MAX_INTERVALS)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            keys: keys.to_vec(),
            pending: vec![vec![]; keys.len()],
            data_types,
            pending_rows: 0,
            folded,
            folding: false,
        })
    }

    fn add(&mut self, batch: &RecordBatch) -> Result<()> {
        for (key, pending) in self.keys.iter().zip(&mut self.pending) {
            pending.push(key.evaluate(batch)?.into_array(batch.num_rows())?);
        }
        self.pending_rows += batch.num_rows();
        if self.folding && self.pending_rows >= FOLD_ROWS {
            self.fold()?;
        }
        Ok(())
    }

    /// From now on, keep only the summaries of the keys.
    fn summarize_only(&mut self) -> Result<()> {
        self.folding = true;
        self.fold()
    }

    fn fold(&mut self) -> Result<()> {
        for (pending, folded) in self.pending.iter_mut().zip(&mut self.folded) {
            let arrays = std::mem::take(pending);
            let Some(current) = folded.take() else {
                continue;
            };
            if arrays.is_empty() {
                *folded = Some(current);
                continue;
            }
            *folded = KeySummary::try_new(&arrays, KeySet::MAX_INTERVALS)?.and_then(|summary| {
                KeySummary::union(&[&current, &summary], KeySet::MAX_INTERVALS)
            });
        }
        self.pending_rows = 0;
        Ok(())
    }

    /// The set of each key of the rows so far, as [`Self::finish`] would give it now.
    fn current(&mut self) -> Result<Vec<Option<Arc<KeySet>>>> {
        if !self.folding {
            return self
                .pending
                .iter()
                .zip(&self.data_types)
                .map(|(arrays, data_type)| {
                    let arrays = if arrays.is_empty() {
                        vec![new_empty_array(data_type)]
                    } else {
                        arrays.clone()
                    };
                    Ok(KeySet::try_new(data_type, &arrays)?.map(Arc::new))
                })
                .collect();
        }
        self.fold()?;
        Ok(self
            .folded
            .iter()
            .zip(&self.data_types)
            .map(|(summary, data_type)| {
                summary
                    .clone()
                    .map(|summary| Arc::new(KeySet::of_summary(data_type, summary)))
            })
            .collect())
    }

    /// The set of each key: with its values if the build stayed within its caps.
    fn finish(mut self) -> Result<Vec<Option<Arc<KeySet>>>> {
        if !self.folding {
            return self
                .pending
                .iter()
                .zip(&self.data_types)
                .map(|(arrays, data_type)| {
                    let arrays = if arrays.is_empty() {
                        vec![new_empty_array(data_type)]
                    } else {
                        arrays.clone()
                    };
                    Ok(KeySet::try_new(data_type, &arrays)?.map(Arc::new))
                })
                .collect();
        }
        self.fold()?;
        Ok(self
            .folded
            .into_iter()
            .zip(&self.data_types)
            .map(|(summary, data_type)| {
                summary.map(|summary| Arc::new(KeySet::of_summary(data_type, summary)))
            })
            .collect())
    }
}

fn record(counts: &ScanPruning) {
    JoinPruningCounters::add(&JOIN_PRUNING.units_considered, counts.units);
    JoinPruningCounters::add(&JOIN_PRUNING.bytes_considered, counts.bytes as usize);
    JoinPruningCounters::add(&JOIN_PRUNING.units_pruned_bounds, counts.by_bounds);
    JoinPruningCounters::add(&JOIN_PRUNING.units_pruned_buckets, counts.by_buckets);
    JoinPruningCounters::add(&JOIN_PRUNING.units_pruned_row_groups, counts.by_row_groups);
    JoinPruningCounters::add(
        &JOIN_PRUNING.bytes_pruned,
        (counts.bytes - counts.kept_bytes) as usize,
    );
}

fn log_report(report: &Report) {
    log::info!("join pruning: {}", report.lines().join("; "));
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests;
