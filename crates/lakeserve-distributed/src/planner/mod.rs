//! Cutting a physical plan into stages that run on the workers.
//!
//! A cut goes below a node that gathers partitions: `CoalescePartitionsExec`,
//! `SortPreservingMergeExec` or a hash repartition. The subtree below it runs as a stage on the
//! workers and the coordinator runs the rest over a [`GatherExec`] of the stage's tasks. The
//! highest qualifying cut wins.

mod exchange_unions;
pub(crate) mod join_distribution;
#[cfg(test)]
mod join_pruning_worker_tests;
mod manifest;
mod partition_collected_joins;
mod placement;
pub(crate) mod portability;
mod qualify;
mod runtime_filters;
mod split;
mod stages;
mod write;
#[cfg(test)]
mod write_tests;
#[cfg(test)]
mod write_worker_tests;

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileScanConfig, FileScanConfigBuilder, FileSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::expressions::{DynamicFilterPhysicalExpr, KeySetExpr};
use datafusion::physical_expr::utils::split_conjunction;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::fingerprint::PlanFingerprints;
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::{ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions};
use datafusion::prelude::SessionConfig;
use lakeserve_common::storage_credentials::is_scoped_scheme;
use lakeserve_common_datafusion::fingerprint::query_fingerprints;
use lakeserve_common_datafusion::scan::{StatisticsForBounds, parquet_scan};
use lakeserve_common_datafusion::session::policy::QueryPolicy;
use lakeserve_common_datafusion::session::topology::{Classification, PlacementClass, Role};
use lakeserve_common_datafusion::utils::plan::node_id;
use lakeserve_execution::group_limit::GroupLimitExec;
use lakeserve_execution::options::{DistributedOptions, JoinBuildReuse, LakeserveOptions};
use lakeserve_iceberg::physical_plan::{IcebergCommitExec, IcebergScanByDataFilesExec};
use lakeserve_mesh::WorkerInfo;
use lakeserve_mesh::proto::FileTable;

use self::exchange_unions::ExchangeUnionBranches;
use self::join_distribution::exchange_bytes;
use self::partition_collected_joins::PartitionCollectedJoins;
use self::placement::planned_files;
pub(crate) use self::qualify::{
    Effects, JoinPruned, Reason, WhyNot, effects, mark_evaluated_build, replicated_build_bytes,
    scan_bytes_of, uses_scalar_subquery,
};
use self::qualify::{
    PartitionedScan, StageInputs, bytes_before_pruning, co_partitioned, evaluated_build_bytes,
    fetched_top_n, in_memory_rows_bytes, intermediate_qualifies, is_shippable_leaf, key_groups,
    leaf_qualifies, replicated_scan_bytes, scan_files,
};
pub(crate) use self::split::{RANGE_BYTES, placement_ranges, ranked_workers, run_bounds};
use self::split::{Split, split_files};
pub(crate) use self::stages::strip_orphaned_dynamic_filters;
use self::stages::{PlannedExchange, StagePlan, encode_stage};
pub(crate) use self::write::small_write;
use self::write::writer_partitions;
use crate::cluster::Cluster;
use crate::fingerprint::build_fingerprint;
use crate::gather::{GatherExec, GatherMode, Placement, StageTask};
use crate::partitioned_union::PartitionedUnionExec;
use crate::placements::Unplaced;
use crate::query::Query;
use crate::runner::{JOIN_PRUNING, JoinPruningCounters};

/// A query with no more ranges than a worker has cores runs on a single worker up to this many
/// times `single_worker_threshold`, as one worker reading each range on several cores is about as
/// fast.
const FEW_RANGES_FACTOR: u64 = 4;

/// Whether `plan` scans a store that was registered for a read with storage credentials of its
/// own, which only the session that registered it can read: a file scan of such a store, or an
/// Iceberg plan that reads a table through one.
pub(crate) fn reads_scoped_store(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    let mut scoped = false;
    plan.apply(|node| {
        // Iceberg's own scans, such as those of metadata as data, read the table's store too.
        if lakeserve_iceberg::scoped::exec_reads_scoped_store(node) {
            scoped = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        let url = node
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
            .map(|config| config.object_store_url.as_str());
        if url.is_some_and(|url| {
            url.split_once(':')
                .is_some_and(|(scheme, _)| is_scoped_scheme(scheme))
        }) {
            scoped = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(scoped)
}

/// Where [`distribute`] put a plan.
#[derive(Debug)]
pub(crate) enum Distributed {
    /// Its stages run on the workers; the coordinator runs what is left above their gathers.
    Placed {
        plan: Arc<dyn ExecutionPlan>,
        summary: PlacementSummary,
    },
    /// It runs whole on the coordinator, for this reason; for a plan none of whose parts
    /// qualified, with why the last part tried did not.
    Unplaced(Unplaced, Option<WhyNot>),
}

impl Distributed {
    /// The placed plan, if the plan was placed.
    #[cfg(test)]
    pub(crate) fn into_plan(self) -> Option<Arc<dyn ExecutionPlan>> {
        match self {
            Self::Placed { plan, .. } => Some(plan),
            Self::Unplaced(..) => None,
        }
    }

    /// `placed`, which the cut of `planned` made, with what it says of the placement.
    fn placed(
        planned: &Arc<dyn ExecutionPlan>,
        placed: Arc<dyn ExecutionPlan>,
        class: PlacementClass,
    ) -> Result<Self> {
        let summary = PlacementSummary {
            class,
            residue: coordinator_residue(&placed)?,
            stripped_filters: stripped_dynamic_filters(planned, &placed)?,
        };
        Ok(Self::Placed {
            plan: placed,
            summary,
        })
    }
}

/// What a placement left on the coordinator and what it cost the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlacementSummary {
    /// On how many workers the plan runs.
    pub(crate) class: PlacementClass,
    /// The operators left on the coordinator above the gathers beyond those that only gather,
    /// merge, order, limit or finish an aggregate (see [`coordinator_residue`]): none when the
    /// workers compute everything.
    pub(crate) residue: Vec<String>,
    /// The dynamic filters that the scans of the plan lost, as their producer ended up in a
    /// different piece of the plan than they did.
    pub(crate) stripped_filters: usize,
}

impl PlacementSummary {
    /// Whether the workers compute everything but the gathering and finishing of the rows.
    pub(crate) fn full(&self) -> bool {
        self.residue.is_empty()
    }
}

impl std::fmt::Display for PlacementSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.class {
            PlacementClass::FanOut { workers } => write!(f, "fan_out({workers})")?,
            PlacementClass::SingleWorker => write!(f, "single_worker")?,
            PlacementClass::Local => write!(f, "coordinator")?,
        }
        if self.full() {
            write!(f, ", full")?;
        } else {
            write!(f, ", partial ({})", self.residue.join(", "))?;
        }
        match self.stripped_filters {
            0 => Ok(()),
            1 => write!(f, "; 1 dynamic filter stripped"),
            n => write!(f, "; {n} dynamic filters stripped"),
        }
    }
}

/// The operators of `placed` that the coordinator runs above the gathers, by name, other than
/// those that only move, order, limit or project the rows of the stages, or finish an aggregate
/// whose partial runs on the workers. A `Single` aggregate is residue: it aggregates gathered
/// rows whole.
pub(crate) fn coordinator_residue(placed: &Arc<dyn ExecutionPlan>) -> Result<Vec<String>> {
    let mut residue = vec![];
    placed.apply(|node| {
        if node.is::<GatherExec>() {
            return Ok(TreeNodeRecursion::Jump);
        }
        if !moves_or_finishes(node) {
            residue.push(node.name().to_string());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(residue)
}

/// Whether `node` only moves, orders, limits or projects rows, or finishes an aggregate whose
/// partial runs elsewhere.
fn moves_or_finishes(node: &Arc<dyn ExecutionPlan>) -> bool {
    let finishes = node
        .downcast_ref::<AggregateExec>()
        .is_some_and(|aggregate| {
            matches!(
                aggregate.mode(),
                AggregateMode::Final | AggregateMode::FinalPartitioned
            )
        });
    finishes
        || node.is::<CoalescePartitionsExec>()
        || node.is::<SortPreservingMergeExec>()
        || node.is::<SortExec>()
        || node.is::<GlobalLimitExec>()
        || node.is::<LocalLimitExec>()
        || node.is::<ProjectionExec>()
        || node.is::<CooperativeExec>()
        || node.is::<IcebergCommitExec>()
}

/// The estimated bytes of the stages' rows that the coordinator computes over in `placed`: of
/// the stages it gathers under an operator other than those that only move or finish rows
/// ([`moves_or_finishes`]). A stage's rows are its statistics' bytes, else the bytes its tasks read
/// of files; `u64::MAX` for a stage with neither.
fn coordinator_input_bytes(placed: &Arc<dyn ExecutionPlan>) -> u64 {
    fn add(node: &Arc<dyn ExecutionPlan>, computed: bool, bytes: &mut u64) {
        if let Some(gather) = node.downcast_ref::<GatherExec>() {
            if computed {
                let read: u64 = gather.tasks().iter().map(|task| task.bytes).sum();
                let estimate = StatisticsContext::new()
                    .compute(gather.stage().as_ref(), &StatisticsArgs::new())
                    .ok()
                    .and_then(|statistics| statistics.total_byte_size.get_value().copied())
                    .map(|bytes| bytes as u64)
                    .or((read > 0).then_some(read));
                *bytes = bytes.saturating_add(estimate.unwrap_or(u64::MAX));
            }
            return;
        }
        let computed = computed || !moves_or_finishes(node);
        for child in node.children() {
            add(child, computed, bytes);
        }
    }
    let mut bytes = 0;
    add(placed, false, &mut bytes);
    bytes
}

/// The dynamic filters that the scans of `planned` read and that the scans of `placed`, the plan
/// as the cut placed it, no longer do: in a stage, a filter survives when a node of the stage
/// produces it or a runtime filter fills it in the producers' scans; above the gathers, when the
/// scan still reads it.
fn stripped_dynamic_filters(
    planned: &Arc<dyn ExecutionPlan>,
    placed: &Arc<dyn ExecutionPlan>,
) -> Result<usize> {
    let read = scan_dynamic_filters(planned)?;
    if read.is_empty() {
        return Ok(0);
    }
    let mut kept = HashSet::new();
    let mut stages = vec![];
    placed.apply(|node| {
        if let Some(gather) = node.downcast_ref::<GatherExec>() {
            stages.push(Arc::clone(gather.stage()));
            let uses = gather.tasks().iter().flat_map(|task| &task.filter_uses);
            kept.extend(uses.filter_map(|used| used.scan_filter));
            return Ok(TreeNodeRecursion::Jump);
        }
        kept.extend(node_scan_dynamic_filters(node));
        Ok(TreeNodeRecursion::Continue)
    })?;
    for stage in stages {
        let mut produced = HashSet::new();
        stage.apply(|node| {
            produced.extend(
                node.dynamic_expressions_produced()
                    .iter()
                    .filter_map(|expr| expr.expression_id()),
            );
            Ok(TreeNodeRecursion::Continue)
        })?;
        kept.extend(
            scan_dynamic_filters(&stage)?
                .into_iter()
                .filter(|id| produced.contains(id)),
        );
    }
    Ok(read.difference(&kept).count())
}

/// The ids of the dynamic filters that the scans of `plan` read.
fn scan_dynamic_filters(plan: &Arc<dyn ExecutionPlan>) -> Result<HashSet<u64>> {
    let mut ids = HashSet::new();
    plan.apply(|node| {
        ids.extend(node_scan_dynamic_filters(node));
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(ids)
}

/// The ids of the dynamic filters in the predicate of `node`, if it is a Parquet scan.
pub(super) fn node_scan_dynamic_filters(node: &Arc<dyn ExecutionPlan>) -> Vec<u64> {
    let Some(predicate) = parquet_scan(node).and_then(|(_, source)| source.filter()) else {
        return vec![];
    };
    split_conjunction(&predicate)
        .into_iter()
        .filter(|expr| expr.is::<DynamicFilterPhysicalExpr>())
        .filter_map(|expr| expr.expression_id())
        .collect()
}

/// The plan of a query with its stages placed on the live workers, or why it runs whole on the
/// coordinator. The session's [`QueryPolicy`] goes with the query to its workers.
pub(crate) fn distribute(
    cluster: &Cluster,
    plan: Arc<dyn ExecutionPlan>,
    session: &SessionConfig,
) -> Result<Distributed> {
    let config = session.options().as_ref();
    let workers = compatible_workers(cluster);
    if workers.is_empty() {
        return Ok(Distributed::Unplaced(Unplaced::NoWorkers, None));
    }
    let lakeserve = LakeserveOptions::of(config)?;
    let options = &lakeserve.distributed;
    if let Some(why) = kept_here(&workers, &plan, options)? {
        return Ok(Distributed::Unplaced(why, None));
    }
    let query = Arc::new(Query {
        id: cluster.next_query_id(),
        cluster: cluster.clone(),
        policy: QueryPolicy::of(session),
        options: cluster.changed_options(config),
        shared_sent: Default::default(),
    });
    // The joins that keep the tables they build tell them by the rows of the exchanges and
    // stages that they read, as the parts of plans that keep their rows do: by the fingerprints
    // of the query, if it carries them.
    let reuse = &lakeserve.reuse;
    let fingerprints = (reuse.enabled
        && (reuse.subplans || reuse.join_builds != JoinBuildReuse::Off))
        .then(|| {
            session
                .get_extension::<PlanFingerprints>()
                .unwrap_or_else(|| Arc::new(query_fingerprints(config)))
        });
    let mut planner = StagePlanner::new(query, &workers, options);
    planner.reuse = fingerprints.as_deref();
    planner.build_session =
        (reuse.enabled && reuse.join_builds != JoinBuildReuse::Off && !reuse.verify)
            .then_some(session);
    if let Some(single) = planner.single_worker_plan(&plan)? {
        return Distributed::placed(&plan, single, PlacementClass::SingleWorker);
    }
    // A group limit that admits the groups its partitions see does so in one process: the
    // partial aggregations of several workers would each admit others. The filters it handed the
    // scans below are left out where their stages are encoded.
    let plan = without_group_limits_as_seen(plan)?;
    let fan_out = PlacementClass::FanOut {
        workers: workers.len(),
    };
    // The client reads one stream: gathering it explicitly lets a plan that ends in a scan be cut.
    let root = if plan.properties().partitioning.partition_count() > 1 {
        Arc::new(CoalescePartitionsExec::new(plan)) as Arc<dyn ExecutionPlan>
    } else {
        plan
    };
    // Partitioned joins are an improvement the plan can do without, should they not be placed.
    let mut placed = None;
    if planner.shuffle_partitions.is_some() {
        let rewritten = PartitionCollectedJoins::new(
            options.replicated_scan_max_size,
            options.replicated_rows_inline_max_size,
        )
        .optimize(Arc::clone(&root), config)?;
        if !Arc::ptr_eq(&rewritten, &root)
            && let Some(cut) = planner.cut_checked(Arc::clone(&rewritten), config)?
        {
            placed = Some((rewritten, cut));
        }
    }
    let placed = match placed {
        Some(placed) => Some(placed),
        None => planner
            .cut_checked(Arc::clone(&root), config)?
            .map(|cut| (Arc::clone(&root), cut)),
    };
    if planner.shuffle_partitions.is_some() {
        let (planned, cut) = match &placed {
            Some((planned, cut)) => (planned, Some(cut)),
            None => (&root, None),
        };
        if let Some((rewritten, cut)) = planner.exchanged_unions(planned, cut, config)? {
            return Distributed::placed(&rewritten, cut, fan_out);
        }
    }
    match placed {
        Some((planned, cut)) => Distributed::placed(&planned, cut, fan_out),
        None => Ok(Distributed::Unplaced(
            Unplaced::NotStaged,
            planner.refusal.into_inner(),
        )),
    }
}

/// The workers of another build that the warning about them names; it counts the rest.
const OTHER_BUILDS_NAMED: usize = 10;

/// The live workers that hash rows and talk to one another as this binary does, so that a
/// rolling upgrade runs queries on the workers already upgraded.
pub(crate) fn compatible_workers(cluster: &Cluster) -> Vec<WorkerInfo> {
    let fingerprint = build_fingerprint();
    let membership = cluster.membership();
    let (workers, others): (Vec<WorkerInfo>, Vec<WorkerInfo>) = membership
        .workers
        .iter()
        .cloned()
        .partition(|w| w.build_fingerprint == fingerprint);
    if !others.is_empty() && cluster.report_other_builds(membership.version) {
        let mut names: Vec<String> = others
            .iter()
            .take(OTHER_BUILDS_NAMED)
            .map(|w| format!("{} at {}", w.id, w.address))
            .collect();
        if others.len() > OTHER_BUILDS_NAMED {
            names.push(format!("{} more", others.len() - OTHER_BUILDS_NAMED));
        }
        log::warn!(
            "{} of {} workers run a build different from the coordinator's and take no queries \
             ({}); all nodes of a cluster must run the same Lakeserve build",
            others.len(),
            membership.workers.len(),
            names.join(", ")
        );
    }
    workers
}

/// Whether a join may sit beside the scan its filter reaches in a stage of `plan`: join pruning
/// put a build's rows in it, cut a scan, or put keys in a scan's predicate in place of a join's
/// filter; or `plan` holds rows in memory that a stage carries (`rows_inline_max`), which build a
/// join beside its probe as an evaluated build does.
pub(crate) fn touched_by_join_pruning(
    plan: &Arc<dyn ExecutionPlan>,
    rows_inline_max: usize,
) -> Result<bool> {
    let mut touched = false;
    plan.apply(|node| {
        touched |= evaluated_build_bytes(node).is_some()
            || in_memory_rows_bytes(node)
                .is_some_and(|bytes| rows_inline_max > 0 && bytes <= rows_inline_max as u64)
            || shared_build_reference(node)
            || parquet_scan(node).is_some_and(|(config, source)| {
                bytes_before_pruning(config).is_some()
                    || source.filter().is_some_and(|predicate| {
                        predicate
                            .exists(|expr| Ok(expr.is::<KeySetExpr>()))
                            .unwrap_or(false)
                    })
            });
        Ok(if touched {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(touched)
}

/// Whether `plan` is a reference to a shared build's rows.
fn shared_build_reference(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<crate::shared_build::SharedBuildExec>()
}

/// `plan` without what the summaries of join keys need of its scans: they no longer prune files
/// by bounds as they open, and their units cut from files carry no statistics for it, as with
/// `datafusion.optimizer.hash_join_key_summary_pushdown` off.
pub(crate) fn without_key_summary_scans(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some((config, source)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        if !source.statistics_bounds() {
            return Ok(Transformed::no(node));
        }
        let groups = config
            .file_groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|unit| {
                        let mut unit = unit.clone();
                        if unit.extensions.get::<StatisticsForBounds>().is_some() {
                            unit.statistics = None;
                        }
                        unit
                    })
                    .collect()
            })
            .collect();
        let config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.clone().with_statistics_bounds(false)))
            .with_file_groups(groups)
            .build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
        ))
    })
    .map(|transformed| transformed.data)
}

/// Why `plan` runs whole on the coordinator by design, before any part of it is tried as a stage:
/// there are no `workers`, it reads with storage credentials of its own, it is a small write, or
/// it reads no table files (a query of values, metadata or catalogs, which the coordinator
/// answers faster than it would send it). [`distribute`] and [`classify`] both start here, so a
/// query planned for the coordinator is placed there.
pub(crate) fn kept_here(
    workers: &[WorkerInfo],
    plan: &Arc<dyn ExecutionPlan>,
    options: &DistributedOptions,
) -> Result<Option<Unplaced>> {
    if workers.is_empty() {
        return Ok(Some(Unplaced::NoWorkers));
    }
    // Storage credentials that a read gave stay in this process: workers would neither have
    // them nor read the table with others.
    if reads_scoped_store(plan)? {
        return Ok(Some(Unplaced::ScopedStore));
    }
    if small_write(plan, options.single_worker_threshold)? {
        return Ok(Some(Unplaced::SmallWrite));
    }
    if !reads_table_files(plan)? {
        return Ok(Some(Unplaced::NoFiles));
    }
    Ok(None)
}

/// Whether `plan` reads table files that a stage could split between workers: a Parquet scan
/// with files, or a streaming Iceberg scan, which finds its files as it runs.
fn reads_table_files(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|node| {
        Ok(node.is::<IcebergScanByDataFilesExec>()
            || parquet_scan(node).is_some_and(|(config, _)| {
                config.file_groups.iter().any(|group| !group.is_empty())
            }))
    })
}

/// Where `plan` would run, before join pruning: on the coordinator if it stays there by design
/// ([`kept_here`]), on a single worker if it would (as [`StagePlanner::single_worker_plan`]
/// decides with what join pruning leaves of its scans), else fanned out over every compatible
/// worker.
pub(crate) fn classify(
    cluster: &Cluster,
    plan: &Arc<dyn ExecutionPlan>,
    options: &DistributedOptions,
) -> Result<Classification> {
    if kept_here(&compatible_workers(cluster), plan, options)?.is_some() {
        return Ok(Classification::local());
    }
    let workers = expected_workers(cluster, plan, options)?;
    Ok(Classification {
        class: match workers {
            0 => PlacementClass::Local,
            1 => PlacementClass::SingleWorker,
            workers => PlacementClass::FanOut { workers },
        },
    })
}

/// The workers that would run `plan`, before join pruning: one if it would run on a single worker,
/// else every compatible worker.
fn expected_workers(
    cluster: &Cluster,
    plan: &Arc<dyn ExecutionPlan>,
    options: &DistributedOptions,
) -> Result<usize> {
    let workers = compatible_workers(cluster);
    if workers.len() <= 1 || effects(plan)? != Effects::None {
        return Ok(workers.len());
    }
    let Some(scans) = SingleWorkerScans::of(plan, options.replicated_rows_inline_max_size)? else {
        return Ok(workers.len());
    };
    // After pruning, placement weighs what the scans were before it and no longer takes the
    // few ranges left for few.
    let ranges = match options.join_pruning_placement {
        true => usize::MAX,
        false => scans.splits.len(),
    };
    let single = runs_on_single_worker(
        scans.bytes,
        ranges,
        &workers,
        options.single_worker_threshold,
    );
    Ok(if single { 1 } else { workers.len() })
}

/// The scans of `plan` that every worker of a stage reads whole, as the build sides of collected
/// joins, in the stages it would be cut into on more than one worker: what [`StagePlanner::cut`]
/// would find, without placing anything. A collected join outside any stage builds on the
/// coordinator, once, over the stages its build side is cut into.
pub(crate) fn replicated_scans(
    plan: &Arc<dyn ExecutionPlan>,
    rows_inline_max: usize,
) -> HashSet<usize> {
    fn walk(plan: &Arc<dyn ExecutionPlan>, found: &mut HashSet<usize>, rows_inline_max: usize) {
        if GatherMode::of(plan).is_some() && stage(plan.children()[0], found, rows_inline_max) {
            return;
        }
        for child in plan.children() {
            walk(child, found, rows_inline_max);
        }
    }
    fn stage(
        plan: &Arc<dyn ExecutionPlan>,
        found: &mut HashSet<usize>,
        rows_inline_max: usize,
    ) -> bool {
        let mut leaf = StageInputs::carrying(rows_inline_max);
        if leaf_qualifies(plan, &mut leaf) && leaf.has_files() && leaf.disjoint() {
            found.extend(leaf.replicated);
            return true;
        }
        let mut intermediate = StageInputs::carrying(rows_inline_max);
        if !intermediate_qualifies(plan, &mut intermediate) || intermediate.exchanges.is_empty() {
            return false;
        }
        let mut inner = HashSet::new();
        for exchange in &intermediate.exchanges {
            if !stage(exchange.input, &mut inner, rows_inline_max) {
                return false;
            }
        }
        found.extend(inner);
        found.extend(intermediate.replicated);
        true
    }
    let mut found = HashSet::new();
    // The client reads one stream, which gathers a plan of several partitions.
    if plan.properties().partitioning.partition_count() > 1
        && stage(plan, &mut found, rows_inline_max)
    {
        return found;
    }
    walk(plan, &mut found, rows_inline_max);
    found
}

/// Whether a query whose scans read `bytes` in `splits` ranges runs on a single worker: with one
/// worker, a cut would leave its joins and aggregations to the coordinator.
fn runs_on_single_worker(
    bytes: u64,
    splits: usize,
    workers: &[WorkerInfo],
    threshold: u64,
) -> bool {
    let fewest_cores = workers.iter().map(|w| w.cores as usize).min();
    workers.len() == 1
        || bytes <= threshold
        || (fewest_cores.is_some_and(|cores| splits <= cores)
            && bytes <= FEW_RANGES_FACTOR * threshold)
}

/// `plan` without the group limits that admit the groups their partitions see, in one process.
fn without_group_limits_as_seen(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        Ok(match node.downcast_ref::<GroupLimitExec>() {
            Some(limit) if limit.admits_as_seen() => Transformed::yes(Arc::clone(limit.input())),
            _ => Transformed::no(node),
        })
    })
    .map(|transformed| transformed.data)
}

fn replace_children(
    plan: Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}

/// Cuts one query's plan into stages for the current workers.
struct StagePlanner<'a> {
    query: Arc<Query>,
    workers: &'a [WorkerInfo],
    options: &'a DistributedOptions,
    /// The partition count of exchanges; `None` with one worker or one that peers cannot reach.
    shuffle_partitions: Option<usize>,
    next_exchange: u32,
    /// The fingerprints of the query of a session that reuses what the parts of its plans
    /// compute: its stages and exchanges are planned with the fingerprints of their rows.
    reuse: Option<&'a PlanFingerprints>,
    build_session: Option<&'a SessionConfig>,
    /// Why the last part of the plan tried as a stage did not qualify.
    refusal: RefCell<Option<WhyNot>>,
}

/// A plan with its unions' branches exchanged, and that plan as cut.
type Exchanged = (Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>);

impl<'a> StagePlanner<'a> {
    /// The table versions of the files `stage` scans, for what the worker that runs it observes;
    /// none if the coordinator keeps no history.
    fn file_tables(&self, stage: &Arc<dyn ExecutionPlan>) -> Vec<FileTable> {
        if self.reuse.is_some() || self.query.cluster.reports().is_some() {
            crate::reports::file_tables(stage, self.reuse.is_some())
        } else {
            vec![]
        }
    }

    fn new(query: Arc<Query>, workers: &'a [WorkerInfo], options: &'a DistributedOptions) -> Self {
        // Exchanges hash rows over one partition per worker core.
        let shuffle_partitions = (workers.len() > 1
            && workers.iter().all(|w| !w.address.is_empty()))
        .then(|| workers.iter().map(|w| w.cores as usize).sum());
        Self {
            query,
            workers,
            options,
            shuffle_partitions,
            next_exchange: 1,
            reuse: None,
            build_session: None,
            refusal: RefCell::new(None),
        }
    }

    /// The plan with its stages cut out, or `None` if nothing qualifies or the cut plan no
    /// longer gives an operator the distribution or ordering it was planned for.
    fn cut_checked(
        &mut self,
        root: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let placed = self.cut(root)?;
        if !placed.transformed {
            return Ok(None);
        }
        // Scans left here lose the dynamic filters no node produces, as a partitioned join's.
        let placed = strip_orphaned_dynamic_filters(placed.data)?;
        // The cut runs after the physical optimizer: check the plan again.
        match check_plan_tree_sanity(&placed, &config.optimizer) {
            Ok(_) => Ok(Some(placed)),
            Err(e) => {
                log::warn!("not distributing a plan that fails the sanity check once cut: {e}");
                self.refuse(WhyNot::of(Reason::SanityCheck));
                Ok(None)
            }
        }
    }

    /// Replaces the highest qualifying subtrees below gathering nodes with gathers of stages, in
    /// every input of what stays here: a join collected here builds over the stages of its build
    /// side, as it probes those of its probe side.
    fn cut(&mut self, plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        // A union of exchanges partition by partition runs only in the stage that reads them.
        if plan.is::<PartitionedUnionExec>() {
            return Ok(Transformed::no(plan));
        }
        if let Some(gather) = self.manifest_gather(&plan)? {
            return Ok(Transformed::yes(gather));
        }
        if plan.is::<IcebergCommitExec>() {
            let input = plan.children()[0];
            let writer = qualify::without_coalesce(input);
            if let Some(stage) = self.gather_stage(writer, GatherMode::Union { fetch: None })? {
                let input = GatherMode::Union { fetch: None }.on_worker(stage);
                return Ok(Transformed::yes(replace_children(plan, vec![input])?));
            }
        }
        if let Some(gather) = GatherMode::of(&plan) {
            let child = Arc::clone(plan.children()[0]);
            if let Some(stage) = self.gather_stage(&child, gather)? {
                return Ok(Transformed::yes(replace_children(plan, vec![stage])?));
            }
        }
        let mut changed = false;
        let mut children = vec![];
        for child in plan.children() {
            let child = self.cut(Arc::clone(child))?;
            changed |= child.transformed;
            children.push(child.data);
        }
        if changed {
            Ok(Transformed::yes(replace_children(plan, children)?))
        } else {
            Ok(Transformed::no(plan))
        }
    }

    /// The gather of `plan` run as a stage, if it qualifies and can be encoded.
    fn gather_stage(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        gather: GatherMode,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let top = match &gather {
            GatherMode::Merge {
                ordering,
                fetch: Some(fetch),
            } => fetched_top_n(plan, ordering, *fetch),
            _ => None,
        };
        let stage = match top {
            Some(top) if !uses_scalar_subquery(plan)? => self
                .leaf_scans(top)
                .map(|partitioned| StagePlan::Leaf { plan, partitioned }),
            _ => self.stage_plan(plan)?,
        };
        match stage {
            Some(StagePlan::Leaf { plan, partitioned }) => {
                self.leaf_gather(plan, &partitioned, gather)
            }
            Some(StagePlan::Intermediate {
                plan,
                inputs,
                partitions,
            }) => self.intermediate_gather(plan, &inputs, partitions, gather),
            None => Ok(None),
        }
    }

    /// `planned` with an exchange for each branch of its unions that no stage holds
    /// ([`ExchangeUnionBranches`]), and that plan as cut, when it moves work off the coordinator
    /// that is worth an exchange.
    ///
    /// The gate is the coordinator's input: the estimated bytes of gathered rows that it computes
    /// over in `cut` ([`coordinator_input_bytes`]). The rewrite is taken only when that is more
    /// than one exchange's price ([`exchange_bytes`], 128 MiB unless `costed_join_exchange_bytes`
    /// sets it), and the rewritten plan, as cut, leaves the coordinator less and runs every
    /// [`PartitionedUnionExec`] in a stage. The price is the join-distribution cost model's: what
    /// a stage boundary, its start on every worker and the pipeline it breaks cost. Below it the
    /// coordinator finishes the gathered rows sooner than another stage boundary lets the
    /// workers. A stage without an estimate counts as unbounded: an exchange added to small rows
    /// costs one stage boundary, a gather kept over large rows serializes the union on the
    /// coordinator. With no `cut`, nothing places the plan, and any placement of the rewritten
    /// one is taken.
    fn exchanged_unions(
        &mut self,
        planned: &Arc<dyn ExecutionPlan>,
        cut: Option<&Arc<dyn ExecutionPlan>>,
        config: &ConfigOptions,
    ) -> Result<Option<Exchanged>> {
        let here = match cut {
            Some(cut) if coordinator_residue(cut)?.is_empty() => return Ok(None),
            Some(cut) => coordinator_input_bytes(cut),
            None => u64::MAX,
        };
        log::debug!(
            "query {}: the coordinator computes over {here} bytes of gathered rows; an exchange \
             costs {}",
            self.query.id,
            exchange_bytes(self.options)
        );
        if here <= exchange_bytes(self.options) {
            return Ok(None);
        }
        let rewritten = ExchangeUnionBranches::new(
            self.options.replicated_scan_max_size,
            self.options.replicated_rows_inline_max_size,
        )
        .rewrite(Arc::clone(planned))?;
        if Arc::ptr_eq(&rewritten, planned) {
            return Ok(None);
        }
        let Some(exchanged) = self.cut_checked(Arc::clone(&rewritten), config)? else {
            return Ok(None);
        };
        let residue = coordinator_residue(&exchanged)?;
        let there = coordinator_input_bytes(&exchanged);
        if residue.iter().any(|name| name == "PartitionedUnionExec")
            || (cut.is_some() && there >= here)
        {
            return Ok(None);
        }
        log::debug!(
            "query {}: unions exchanged by branch; the coordinator computes over {there} bytes of \
             gathered rows, not {here}",
            self.query.id
        );
        Ok(Some((rewritten, exchanged)))
    }

    /// Records why a part of the plan does not run as a stage.
    fn refuse(&self, why: WhyNot) {
        *self.refusal.borrow_mut() = Some(why);
    }

    /// The scans whose files a leaf stage of `plan` splits between workers, if it qualifies.
    fn leaf_scans<'p>(&self, plan: &'p Arc<dyn ExecutionPlan>) -> Option<Vec<PartitionedScan<'p>>> {
        let mut leaf = StageInputs::carrying(self.options.replicated_rows_inline_max_size);
        let why = if !leaf_qualifies(plan, &mut leaf) {
            leaf.refused
                .take()
                .unwrap_or_else(|| WhyNot::of(Reason::Operator))
        } else if !leaf.has_files() {
            WhyNot::of(Reason::NoFiles)
        } else if !leaf.disjoint() {
            WhyNot::of(Reason::OverlappingScans)
        } else if key_groups(&leaf.partitioned).is_none() {
            WhyNot::of(Reason::KeyGroups)
        } else if leaf.replicated_bytes > self.options.replicated_scan_max_size {
            WhyNot::of(Reason::ReplicatedBytes)
        } else {
            return Some(leaf.partitioned);
        };
        self.refuse(why);
        None
    }

    /// How `plan` runs as a stage on the workers, if it can.
    fn stage_plan<'p>(
        &mut self,
        plan: &'p Arc<dyn ExecutionPlan>,
    ) -> Result<Option<StagePlan<'p>>> {
        let effect = effects(plan)?;
        if effect == Effects::Immediate {
            self.refuse(WhyNot::of(Reason::Effect));
            return Ok(None);
        }
        if uses_scalar_subquery(plan)? {
            self.refuse(WhyNot::of(Reason::ScalarSubquery));
            return Ok(None);
        }
        let writers = writer_partitions(plan)?;
        if effect == Effects::Staged && writers.is_none() {
            self.refuse(WhyNot::of(Reason::Effect));
            return Ok(None);
        }
        if let Some(partitioned) = self.leaf_scans(plan) {
            return Ok(Some(StagePlan::Leaf { plan, partitioned }));
        }
        // Why the plan is no leaf stage stands unless it is an intermediate stage's.
        let Some(mut partitions) = self.shuffle_partitions else {
            return Ok(None);
        };
        let mut intermediate = StageInputs::carrying(self.options.replicated_rows_inline_max_size);
        let qualifies = intermediate_qualifies(plan, &mut intermediate);
        if intermediate.exchanges.is_empty() {
            return Ok(None);
        }
        let why = if !qualifies {
            intermediate.refused.take()
        } else if intermediate.replicated_bytes > self.options.replicated_scan_max_size {
            Some(WhyNot::of(Reason::ReplicatedBytes))
        } else if !co_partitioned(&intermediate.exchanges)? {
            Some(WhyNot::of(Reason::NotCoPartitioned))
        } else {
            None
        };
        if let Some(why) = why {
            self.refuse(why);
            return Ok(None);
        }
        if !qualifies {
            return Ok(None);
        }
        if let Some(writers) = writers {
            if writers < self.workers.len() {
                self.refuse(WhyNot::of(Reason::FewWriters));
                return Ok(None);
            }
            partitions = writers;
        }
        let mut inputs = vec![];
        for exchange in intermediate.exchanges {
            let Some(input) = self.stage_plan(exchange.input)? else {
                return Ok(None);
            };
            let id = self.next_exchange;
            self.next_exchange += 1;
            let rows = StatisticsContext::new()
                .compute(exchange.input.as_ref(), &StatisticsArgs::new())
                .ok()
                .and_then(|statistics| statistics.num_rows.get_value().copied());
            inputs.push(PlannedExchange {
                id,
                rows,
                node: exchange.node,
                hash_exprs: exchange.hash_exprs,
                schema: exchange.input.schema(),
                input,
            });
        }
        Ok(Some(StagePlan::Intermediate {
            plan,
            inputs,
            partitions,
        }))
    }

    /// The whole query as one task on a single worker, when its scans are small or one worker is
    /// live: nothing but the result on the coordinator. `None` for queries that scan nothing, have
    /// effects or need the coordinator.
    fn single_worker_plan(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if effects(plan)? != Effects::None {
            return Ok(None);
        }
        let Some(scans) =
            SingleWorkerScans::of(plan, self.options.replicated_rows_inline_max_size)?
        else {
            return Ok(None);
        };
        if scans.splits.is_empty() {
            return Ok(None);
        }
        let ranges = scans.splits.len();
        // A query whose scans join pruning cut is weighed by what its joins see, the scans as
        // their own filters would have cut them, and the build rows it carries; and the few
        // ranges left after pruning do not make it few-ranged.
        let (bytes, few_ranges) = match scans.pruned && self.options.join_pruning_placement {
            true => (scans.bytes_before + scans.build_bytes, usize::MAX),
            false => (scans.bytes, ranges),
        };
        let single = runs_on_single_worker(
            bytes,
            few_ranges,
            self.workers,
            self.options.single_worker_threshold,
        );
        if scans.pruned {
            let counter = match single {
                true => &JOIN_PRUNING.single_worker,
                false => &JOIN_PRUNING.fanned_out,
            };
            JoinPruningCounters::add(counter, 1);
            log::info!(
                "join pruning: query {}: {}; scans read {} bytes in {ranges} ranges after \
                 pruning, {} before, builds in the plan {} bytes",
                self.query.id,
                if single {
                    "single worker"
                } else {
                    "fanned out"
                },
                scans.bytes,
                scans.bytes_before,
                scans.build_bytes
            );
        }
        if !single {
            log::debug!(
                "query {}: scans read about {} bytes in {ranges} ranges; fanning out",
                self.query.id,
                scans.bytes
            );
            return Ok(None);
        }
        let ranking = split::by_owned_bytes(self.workers, scans.splits.iter())
            .into_iter()
            .map(|(w, bytes)| (self.workers[w].id.clone(), bytes))
            .collect();
        let root = GatherMode::Union { fetch: None }.on_worker(Arc::clone(plan));
        let file_tables = self.file_tables(&root);
        let Some(encoded) = encode_stage(Arc::clone(&root), self.build_session)? else {
            return Ok(None);
        };
        let placement = Placement::Balanced { ranking };
        let task = StageTask {
            splits: ranges,
            bytes: scans.bytes,
            planned_files: planned_files(scans.files),
            file_tables,
            shared_builds: encoded.builds,
            routing_builds: encoded.routing_builds,
            ..StageTask::new(Role::WorkerWhole, placement, encoded.plan)
        };
        let gather = GatherExec::try_new(
            Arc::clone(&self.query),
            root,
            GatherMode::Union { fetch: None },
            vec![task],
        )?
        .with_fingerprint(self.fingerprint_of(plan)?);
        Ok(Some(Arc::new(gather)))
    }

    fn worker_ids(&self, workers: &[usize]) -> Vec<String> {
        workers
            .iter()
            .map(|&w| self.workers[w].id.clone())
            .collect()
    }
}

/// Hash joins in stage traversal order, as used for runtime-filter placement. Empty slots
/// preserve the ordinal of later joins when a build cannot be fingerprinted.
pub(crate) fn join_build_keys(
    plan: &Arc<dyn ExecutionPlan>,
    config: &SessionConfig,
) -> Result<Vec<Option<datafusion::physical_plan::fingerprint::Fingerprint>>> {
    let mut keys = Vec::new();
    plan.apply(|node| {
        if let Some(join) = node.downcast_ref::<datafusion::physical_plan::joins::HashJoinExec>() {
            keys.push(join.build_artifact_key(config));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if keys.iter().all(Option::is_none) {
        keys.clear();
    }
    Ok(keys)
}

/// What a query on a single worker reads.
struct SingleWorkerScans<'a> {
    /// The decoded bytes of the columns the scans read.
    bytes: u64,
    /// Whether join pruning cut a scan or put a build's rows in the plan.
    pruned: bool,
    /// The decoded bytes the scans read before join pruning cut them.
    bytes_before: u64,
    /// The bytes of the evaluated builds' rows the plan carries.
    build_bytes: u64,
    splits: Vec<Split>,
    /// The scans' files, each with the URL of the object store it is read through.
    files: Vec<(&'a str, &'a PartitionedFile)>,
}

impl<'a> SingleWorkerScans<'a> {
    /// The scans of `plan`, or `None` if one of its leaves needs the coordinator. Rows held in
    /// memory ride in the plan up to `rows_inline_max` bytes, counted as a build's rows.
    fn of(plan: &'a Arc<dyn ExecutionPlan>, rows_inline_max: usize) -> Result<Option<Self>> {
        let mut scans = Self {
            bytes: 0,
            pruned: false,
            bytes_before: 0,
            build_bytes: 0,
            splits: vec![],
            files: vec![],
        };
        let mut seen = HashSet::new();
        let mut shippable = true;
        // The bytes of rows held in memory the plan carries, all told.
        let mut carried = 0u64;
        plan.apply(|node| {
            if !node.children().is_empty() {
                return Ok(TreeNodeRecursion::Continue);
            }
            if let Some(bytes) = in_memory_rows_bytes(node) {
                carried = carried.saturating_add(bytes);
                if rows_inline_max == 0 || carried > rows_inline_max as u64 {
                    shippable = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
                scans.build_bytes += bytes;
                return Ok(TreeNodeRecursion::Continue);
            }
            if !is_shippable_leaf(node) {
                shippable = false;
                return Ok(TreeNodeRecursion::Stop);
            }
            if let Some(bytes) = evaluated_build_bytes(node) {
                scans.pruned = true;
                scans.build_bytes += bytes;
            }
            if let Some((config, _)) = parquet_scan(node)
                && seen.insert(node_id(node))
            {
                let files = scan_files(config);
                let bytes = replicated_scan_bytes(config, &files);
                scans.bytes += bytes;
                match bytes_before_pruning(config) {
                    Some(before) => {
                        scans.pruned = true;
                        scans.bytes_before += before;
                    }
                    None => scans.bytes_before += bytes,
                }
                let url = config.object_store_url.as_str();
                scans.files.extend(files.iter().map(|file| (url, *file)));
                scans.splits.extend(split_files(files));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(shippable.then_some(scans))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::panic)]
mod tests;
