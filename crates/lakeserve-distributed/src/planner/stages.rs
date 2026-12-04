//! Turning stage plans into the tasks of their gathers: what each worker runs, encoded.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::datasource::physical_plan::{FileScanConfigBuilder, FileSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr, lit};
use datafusion::physical_expr::utils::{conjunction, split_conjunction};
use datafusion::physical_expr::{Partitioning, PhysicalExpr, PhysicalExprRef};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::fingerprint::{
    Fingerprint, Fingerprinter, PlanFingerprint, PlanFingerprints,
};
use datafusion::physical_plan::{ExecutionPlan, PlanProperties};
use lakeserve_common_datafusion::scan::parquet_scan;
use lakeserve_common_datafusion::session::topology::Role;
use lakeserve_common_datafusion::utils::plan::node_id;
use lakeserve_mesh::proto::{
    Peer, RuntimeFilterBuild, RuntimeFilterUse, ShuffleInput, ShuffleStage,
};

use super::placement::planned_files;
use super::qualify::PartitionedScan;
use super::runtime_filters::{
    PlannedFilter, ScanFilters, keyed_scans, runtime_filters, size_filters,
};
use super::write::{resize_leaf_writer, size_writer_assignments, writer_partitions};
use super::{Reason, StagePlanner, WhyNot};
use crate::codec::StageCodec;
use crate::gather::{GatherExec, GatherMode, Placement, StageTask};
use crate::proto::{
    RemoteExecutionCodec, encode_remote_physical_expr, encode_remote_physical_plan,
};
use crate::shared_build::{SharedRows, with_shared_references};
use crate::stage_input::{StageInputExec, exchanged};

/// How a subtree runs on the workers, so that the union of their outputs is its output.
pub(super) enum StagePlan<'a> {
    /// Where its partitioned scans' splits are.
    Leaf {
        plan: &'a Arc<dyn ExecutionPlan>,
        partitioned: Vec<PartitionedScan<'a>>,
    },
    /// On every worker, over the partitions of its exchanges that the worker owns.
    Intermediate {
        plan: &'a Arc<dyn ExecutionPlan>,
        inputs: Vec<PlannedExchange<'a>>,
        partitions: usize,
    },
}

/// A hash repartition of an intermediate stage, run as an exchange between workers.
pub(super) struct PlannedExchange<'a> {
    pub(super) id: u32,
    /// The estimated rows of the exchange's input.
    pub(super) rows: Option<usize>,
    /// The repartition node in the stage's plan.
    pub(super) node: usize,
    pub(super) hash_exprs: &'a [PhysicalExprRef],
    pub(super) schema: SchemaRef,
    pub(super) input: StagePlan<'a>,
}

/// The stages that feed a query's exchanges.
struct Producers {
    /// The stages each worker runs.
    by_worker: Vec<Vec<ShuffleStage>>,
    /// The shared builds those stages read.
    builds_by_worker: Vec<Vec<Arc<SharedRows>>>,
    /// The workers that produce each exchange.
    by_exchange: BTreeMap<u32, Vec<usize>>,
    partition_counts: BTreeMap<u32, usize>,
}

impl StagePlanner<'_> {
    /// The gather of a leaf stage placed where its scans' splits are; `None` if it cannot be
    /// encoded.
    pub(super) fn leaf_gather(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        partitioned: &[PartitionedScan<'_>],
        gather: GatherMode,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let urls: BTreeMap<usize, &str> = partitioned
            .iter()
            .map(|scan| (scan.node, scan.config.object_store_url.as_str()))
            .collect();
        let mut tasks = vec![];
        let assignments = self.place_leaf(partitioned);
        let assignments = match writer_partitions(plan)? {
            Some(writers) => size_writer_assignments(assignments, writers)
                .into_iter()
                .map(|(assignment, count)| (assignment, Some(count)))
                .collect(),
            None => assignments
                .into_iter()
                .map(|assignment| (assignment, None))
                .collect::<Vec<_>>(),
        };
        for (assignment, writers) in assignments {
            let planned_files = planned_files(assignment.files(&urls));
            let (splits, bytes) = (assignment.split_count(), assignment.bytes());
            let placement = Placement::Fixed {
                worker: self.workers[assignment.worker].id.clone(),
                fallbacks: self.worker_ids(&assignment.fallbacks),
            };
            let stage = self.with_splits(plan, partitioned, assignment)?;
            let stage = match writers {
                Some(writers) => resize_leaf_writer(stage, writers)?,
                None => stage,
            };
            let stage = gather.on_worker(stage);
            let file_tables = self.file_tables(&stage);
            let Some(encoded) = encode_stage(stage, self.build_session)? else {
                self.refuse(WhyNot::of(Reason::Unencodable));
                return Ok(None);
            };
            tasks.push(StageTask {
                splits,
                bytes,
                planned_files,
                file_tables,
                shared_builds: encoded.builds,
                routing_builds: encoded.routing_builds,
                ..StageTask::new(Role::WorkerStage, placement, encoded.plan)
            });
        }
        log::debug!(
            "query {}: a leaf stage's bytes by worker: {:?}",
            self.query.id,
            tasks
                .iter()
                .map(|task| match &task.placement {
                    Placement::Fixed { worker, .. } => (worker.as_str(), task.bytes),
                    Placement::Balanced { .. } => ("any", task.bytes),
                })
                .collect::<Vec<_>>()
        );
        let gather = GatherExec::try_new(Arc::clone(&self.query), Arc::clone(plan), gather, tasks)?
            .with_fingerprint(self.fingerprint_of(plan)?.map(of_node));
        Ok(Some(Arc::new(gather)))
    }

    /// The [`stage_fingerprint`] of `plan` with those of the nodes under it, for a session that
    /// reuses what the parts of its plans compute.
    pub(super) fn fingerprint_of(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<Option<PlanFingerprint>> {
        self.reuse
            .map(|fingerprints| stage_fingerprint(plan, fingerprints))
            .transpose()
    }

    /// The gather of an intermediate stage on every worker, each of which runs the stages that
    /// feed its exchanges and the stage over the exchange partitions it owns; `None` if a stage
    /// cannot be encoded.
    pub(super) fn intermediate_gather(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        inputs: &[PlannedExchange<'_>],
        partitions: usize,
        gather: GatherMode,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let owners = self.workers.len();
        let mut producers = Producers {
            by_worker: vec![vec![]; owners],
            builds_by_worker: vec![vec![]; owners],
            by_exchange: BTreeMap::new(),
            partition_counts: BTreeMap::new(),
        };
        let mut filters = runtime_filters(plan, inputs, 0, self.scan_filters())?;
        if !self.collect_producers(inputs, partitions, &mut producers, &mut filters)? {
            return Ok(None);
        }
        if !self.options.enable_runtime_filters {
            filters.clear();
        }
        let Producers {
            by_worker,
            builds_by_worker,
            by_exchange,
            partition_counts,
        } = producers;
        let max_bytes = self.options.runtime_filter_max_size;
        size_filters(
            &mut filters,
            &by_exchange,
            owners,
            max_bytes,
            &self.query.id,
        );
        let producer_ids: BTreeMap<u32, Vec<String>> = by_exchange
            .iter()
            .map(|(&exchange, workers)| (exchange, self.worker_ids(workers)))
            .collect();
        // One walk of the stage tells its rows apart, and those of the exchanges under it.
        let of_stage = self.fingerprint_of(plan)?;
        let mut fingerprints = BTreeMap::new();
        if let (Some(of_query), Some(of_stage)) = (self.reuse, &of_stage) {
            exchange_fingerprints(plan, of_stage, inputs, of_query, &mut fingerprints)?;
        }
        let read = Read {
            producers: &producer_ids,
            partition_counts: &partition_counts,
            fingerprints: &fingerprints,
            filters: if self.reuse.is_some() { &filters } else { &[] },
        };
        let mut tasks = vec![];
        for (index, (stages, mut builds)) in by_worker.into_iter().zip(builds_by_worker).enumerate()
        {
            let stage = gather.on_worker(self.bind_stage_inputs(plan, inputs, index, partitions)?);
            let Some(encoded) = encode_stage(stage, self.build_session)? else {
                self.refuse(WhyNot::of(Reason::Unencodable));
                return Ok(None);
            };
            for build in encoded.builds {
                if !builds.iter().any(|known| known.id == build.id) {
                    builds.push(build);
                }
            }
            let (filter_builds, filter_uses) = task_filters(
                &filters,
                index,
                owners,
                &by_exchange,
                &producer_ids,
                &partition_counts,
            );
            // Rows streamed through an exchange cannot be read again: no task of a query with
            // exchanges reruns on its own.
            let placement = Placement::Fixed {
                worker: self.workers[index].id.clone(),
                fallbacks: vec![],
            };
            tasks.push(StageTask {
                producers: stages,
                shared_builds: builds,
                inputs: read.inputs(index, owners),
                filter_builds,
                filter_uses,
                routing_builds: encoded.routing_builds,
                ..StageTask::new(Role::WorkerStage, placement, encoded.plan)
            });
        }
        let gather = GatherExec::try_new(Arc::clone(&self.query), Arc::clone(plan), gather, tasks)?
            .with_peers(self.peers())
            .with_fingerprint(of_stage.map(of_node));
        Ok(Some(Arc::new(gather)))
    }

    /// Which runtime filters the producers of this query's stages apply in their scans.
    fn scan_filters(&self) -> ScanFilters {
        ScanFilters {
            wait_ms: self.options.runtime_filter_scan_wait_ms,
            max_rows: self.options.runtime_filter_scan_max_rows,
            partitioned_wait_ms: self.options.runtime_filter_scan_partitioned_wait_ms,
            partitioned_max_rows: self.options.runtime_filter_scan_partitioned_max_rows,
            inject: self.options.runtime_filter_scan_inject,
        }
    }

    fn peers(&self) -> Vec<Peer> {
        self.workers
            .iter()
            .map(|w| Peer {
                worker_id: w.id.clone(),
                address: w.address.clone(),
            })
            .collect()
    }

    /// Adds the stages that feed `inputs` to the workers that run them, recursively, with their
    /// runtime filters; `false` if one cannot be encoded.
    fn collect_producers(
        &self,
        inputs: &[PlannedExchange<'_>],
        partitions: usize,
        producers: &mut Producers,
        filters: &mut Vec<PlannedFilter>,
    ) -> Result<bool> {
        for exchange in inputs {
            producers.partition_counts.insert(exchange.id, partitions);
            let Some(hash_exprs) = exchange
                .hash_exprs
                .iter()
                .map(|e| encode_remote_physical_expr(&RemoteExecutionCodec, e).ok())
                .collect::<Option<Vec<_>>>()
            else {
                self.refuse(WhyNot::of(Reason::Unencodable));
                return Ok(false);
            };
            // The dynamic filters of the joins whose runtime filters the producers apply in their
            // scans stay there, for the producers to fill; the others go, as nothing fills them.
            // A filter traced to an exchange whose scans do not read its join's dynamic filter
            // is applied by the writer alone.
            let scans = stage_scans(&exchange.input)?;
            let mut filled = HashSet::new();
            let mut waits = false;
            let mut injected = vec![];
            let enabled = self.options.enable_runtime_filters;
            for filter in filters
                .iter_mut()
                .filter(|filter| filter.probe == exchange.id)
            {
                // A partitioned join's filter needs a part from every worker, which only a worker
                // that owns a partition of the exchange builds; a stage that its own joins gate
                // waits for none.
                if !filter.local && (partitions < self.workers.len() || scans.gated) {
                    filter.not_in_scans();
                    continue;
                }
                match filter.scan_filter {
                    Some(id) if scans.read.contains(&id) && enabled => {
                        filled.insert(id);
                        waits |= filter.waited_for();
                    }
                    // No dynamic filter of the join reached the scans: the coordinator places one
                    // in the scans that the filter's keys come from, unless the stage's own joins
                    // gate them.
                    _ if filter.inject && enabled && !scans.gated => {
                        match Injection::of(filter, exchange)? {
                            Some(injection) => {
                                let id = injection.id();
                                filter.scan_filter = Some(id);
                                filled.insert(id);
                                waits |= filter.waited_for();
                                injected.push(injection);
                            }
                            None => filter.not_in_scans(),
                        }
                    }
                    _ => filter.not_in_scans(),
                }
            }
            for (worker, plan) in self.producer_plans(&exchange.input)? {
                let plan = inject_scan_filters(plan, &injected)?;
                let file_tables = self.file_tables(&plan);
                let Some(encoded) = encode_stage_keeping(plan, self.build_session, &filled)? else {
                    self.refuse(WhyNot::of(Reason::Unencodable));
                    return Ok(false);
                };
                let builds = &mut producers.builds_by_worker[worker];
                for build in encoded.builds {
                    if !builds.iter().any(|known| known.id == build.id) {
                        builds.push(build);
                    }
                }
                producers.by_worker[worker].push(ShuffleStage {
                    exchange: exchange.id,
                    plan: encoded.plan,
                    routing_builds: encoded.routing_builds,
                    hash_exprs: hash_exprs.clone(),
                    partition_count: partitions as u32,
                    file_tables,
                });
                producers
                    .by_exchange
                    .entry(exchange.id)
                    .or_default()
                    .push(worker);
            }
            if let StagePlan::Intermediate {
                plan,
                inputs,
                partitions: input_partitions,
            } = &exchange.input
            {
                // A stage whose scans wait for filters runs its joins after the wait: the
                // producers of its inputs do not wait for theirs.
                let scans = match waits {
                    false => self.scan_filters(),
                    true => self.scan_filters().not_waited_for(),
                };
                filters.extend(runtime_filters(plan, inputs, exchange.id, scans)?);
                if !self.collect_producers(inputs, *input_partitions, producers, filters)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// The plan each worker runs of a stage that feeds an exchange.
    fn producer_plans(
        &self,
        stage: &StagePlan<'_>,
    ) -> Result<Vec<(usize, Arc<dyn ExecutionPlan>)>> {
        match stage {
            StagePlan::Leaf { plan, partitioned } => self
                .place_leaf(partitioned)
                .into_iter()
                .map(|a| Ok((a.worker, self.with_splits(plan, partitioned, a)?)))
                .collect(),
            StagePlan::Intermediate {
                plan,
                inputs,
                partitions,
            } => (0..self.workers.len())
                .map(|w| Ok((w, self.bind_stage_inputs(plan, inputs, w, *partitions)?)))
                .collect(),
        }
    }

    /// An intermediate stage as worker `index` runs it: each exchange's repartition replaced by a
    /// stage input that the worker binds to its readers of the exchange.
    fn bind_stage_inputs(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        inputs: &[PlannedExchange<'_>],
        index: usize,
        partitions: usize,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let owned = owned_partitions(index, partitions, self.workers.len()).len();
        Arc::clone(plan)
            .transform_up(|node| {
                let Some(exchange) = inputs.iter().find(|x| x.node == node_id(&node)) else {
                    return Ok(Transformed::no(node));
                };
                let properties = PlanProperties::new(
                    exchanged(node.properties().equivalence_properties()),
                    Partitioning::UnknownPartitioning(owned),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                );
                let input = StageInputExec::new(exchange.id as usize, Arc::new(properties));
                Ok(Transformed::yes(Arc::new(input) as Arc<dyn ExecutionPlan>))
            })
            .map(|t| t.data)
    }
}

/// The fingerprint of the rows that `plan`, a stage of the query of `fingerprints`, returns
/// over all of its files, as the workers run it: without the dynamic filters that nodes above it
/// fill. With it are those of the nodes under the plan, each in the place of its node.
fn stage_fingerprint(
    plan: &Arc<dyn ExecutionPlan>,
    fingerprints: &PlanFingerprints,
) -> Result<PlanFingerprint> {
    let plan = strip_orphaned_dynamic_filters(Arc::clone(plan))?;
    Ok(fingerprints.plan(&plan))
}

/// `fingerprint` without those of the nodes under its node.
fn of_node(mut fingerprint: PlanFingerprint) -> PlanFingerprint {
    fingerprint.inputs.clear();
    fingerprint
}

/// The fingerprint of `node` among `of_plan`, the fingerprints of `plan` and of the nodes under
/// it.
fn fingerprint_of_node<'a>(
    plan: &Arc<dyn ExecutionPlan>,
    of_plan: &'a PlanFingerprint,
    node: usize,
) -> Option<&'a PlanFingerprint> {
    if node_id(plan) == node {
        return Some(of_plan);
    }
    let mut inputs = plan.children().into_iter().zip(&of_plan.inputs);
    inputs.find_map(|(input, of_input)| fingerprint_of_node(input, of_input, node))
}

/// Adds to `fingerprints` that of the rows of each exchange among `inputs` and under them,
/// with whether they are the states of an aggregation: of the exchanges whose rows follow from
/// the plan that feeds them and the keys they are hashed by. A worker may compute what it read
/// of another run of such an exchange only if no other worker could have read other rows of it.
/// The reader of an exchange adds the partitions it reads, and of how many.
///
/// `of_stage` is the [`stage_fingerprint`] of `stage`, the plan that reads `inputs`, which
/// holds that of the plan that feeds each exchange: the files of a scan are hashed once, however
/// many exchanges are above it. A plan that reads a filter that the stage fills above its
/// exchange has no fingerprint there, and is walked again as the workers run it, without the
/// filter.
fn exchange_fingerprints(
    stage: &Arc<dyn ExecutionPlan>,
    of_stage: &PlanFingerprint,
    inputs: &[PlannedExchange<'_>],
    of_query: &PlanFingerprints,
    fingerprints: &mut BTreeMap<u32, (Fingerprint, bool)>,
) -> Result<()> {
    for exchange in inputs {
        let (StagePlan::Leaf { plan, .. } | StagePlan::Intermediate { plan, .. }) = &exchange.input;
        let alone;
        let of_plan = match fingerprint_of_node(stage, of_stage, node_id(plan)) {
            Some(of_plan) if of_plan.fingerprint.is_ok() => of_plan,
            _ => {
                alone = stage_fingerprint(plan, of_query)?;
                &alone
            }
        };
        if let (Ok(fingerprint), false) = (&of_plan.fingerprint, of_plan.any_valid) {
            let mut state = Fingerprinter::part();
            state.write_str("exchange");
            state.write_fingerprint(fingerprint);
            state.write_usize(exchange.hash_exprs.len());
            let keys = exchange.hash_exprs.iter();
            if keys.map(|key| state.write_expr(key)).all(|key| key.is_ok()) {
                fingerprints.insert(exchange.id, (state.finish(), of_plan.partial));
            }
        }
        if let StagePlan::Intermediate { inputs, .. } = &exchange.input {
            exchange_fingerprints(plan, of_plan, inputs, of_query, fingerprints)?;
        }
    }
    Ok(())
}

/// The runtime filters worker `index` of `owners` builds, and those its producers apply;
/// `producers` and `producer_ids` are the workers that produce each exchange, `partition_counts`
/// the partitions of each.
fn task_filters(
    filters: &[PlannedFilter],
    index: usize,
    owners: usize,
    producers: &BTreeMap<u32, Vec<usize>>,
    producer_ids: &BTreeMap<u32, Vec<String>>,
    partition_counts: &BTreeMap<u32, usize>,
) -> (Vec<RuntimeFilterBuild>, Vec<RuntimeFilterUse>) {
    let builds = filters
        .iter()
        .map(|filter| filter.build_message(index, owners, producer_ids))
        .collect();
    let uses = filters
        .iter()
        .filter(|filter| {
            producers
                .get(&filter.probe)
                .is_some_and(|w| w.contains(&index))
        })
        .map(|filter| {
            let mut used = filter.use_message(owners);
            // The join's stage reads the probe exchange's partitions: a worker that owns none
            // runs no partition of the join, which builds no part of its filter. A collected
            // join's filter is this worker's own; a partitioned join's needs every worker's part.
            let partitions = partition_counts.get(&filter.probe).copied().unwrap_or(0);
            let builds_here = match filter.local {
                true => index < partitions,
                false => partitions >= owners,
            };
            if !builds_here {
                used.scan_filter = None;
                used.scan_wait_ms = 0;
            }
            used
        })
        .collect();
    (builds, uses)
}

/// What the workers of a stage read of its exchanges.
struct Read<'a> {
    /// The workers that produce each exchange.
    producers: &'a BTreeMap<u32, Vec<String>>,
    partition_counts: &'a BTreeMap<u32, usize>,
    /// The fingerprint of the rows of each exchange that has one, and whether they are the
    /// states of an aggregation.
    fingerprints: &'a BTreeMap<u32, (Fingerprint, bool)>,
    /// The runtime filters of a session that reuses what the parts of its plans compute, whose
    /// ids tell the rows read through them from the rows of the exchange.
    filters: &'a [PlannedFilter],
}

impl Read<'_> {
    /// What `worker` of `workers` reads of each exchange: the partitions it owns, from every
    /// producer.
    fn inputs(&self, worker: usize, workers: usize) -> Vec<ShuffleInput> {
        let input = |(&exchange, producers): (&u32, &Vec<String>)| {
            let fingerprint = self.fingerprints.get(&exchange);
            let filters = self
                .filters
                .iter()
                .filter(|filter| filter.probe == exchange);
            ShuffleInput {
                exchange,
                partitions: owned_partitions(worker, self.partition_counts[&exchange], workers),
                producers: producers.clone(),
                partition_count: self.partition_counts[&exchange] as u32,
                fingerprint: fingerprint.map_or(vec![], |(rows, _)| rows.as_bytes().to_vec()),
                partial: fingerprint.is_some_and(|(_, partial)| *partial),
                filters: filters.map(PlannedFilter::id).collect(),
            }
        };
        self.producers.iter().map(input).collect()
    }
}

/// A runtime filter that the coordinator places in the scans of the stage that produces its
/// exchange: a dynamic filter of its keys as the exchange's rows hold them, and the scans those
/// keys come from, by their place among the stage's Parquet scans, each with the table columns
/// that the keys are in it.
struct Injection {
    filter: Arc<DynamicFilterPhysicalExpr>,
    scans: Vec<(usize, Vec<Arc<dyn PhysicalExpr>>)>,
}

impl Injection {
    /// The filter's injection into the scans of `exchange`'s stage, if its keys come from any.
    fn of(filter: &PlannedFilter, exchange: &PlannedExchange<'_>) -> Result<Option<Self>> {
        // A collected join's filter checks its key columns, a partitioned join's the hash keys.
        let columns: Option<Vec<usize>> = match filter.local {
            true => Some(filter.key_columns.iter().map(|&c| c as usize).collect()),
            false => exchange
                .hash_exprs
                .iter()
                .map(|expr| expr.downcast_ref::<Column>().map(Column::index))
                .collect::<Option<Vec<_>>>(),
        };
        Ok(Self::of_columns(columns, exchange))
    }

    /// The injection into the scans of `exchange`'s stage of a filter of `columns` of its rows.
    fn of_columns(columns: Option<Vec<usize>>, exchange: &PlannedExchange<'_>) -> Option<Self> {
        let (plan, inputs) = match &exchange.input {
            StagePlan::Leaf { plan, .. } => (*plan, &[][..]),
            StagePlan::Intermediate { plan, inputs, .. } => (*plan, inputs.as_slice()),
        };
        let schema = plan.schema();
        let keys: Option<Vec<Arc<dyn PhysicalExpr>>> = columns.and_then(|columns| {
            columns
                .iter()
                .map(|&c| {
                    let field = schema.fields().get(c)?;
                    Some(Arc::new(Column::new(field.name(), c)) as Arc<dyn PhysicalExpr>)
                })
                .collect()
        });
        let keys = keys?;
        let stops: HashSet<usize> = inputs.iter().map(|input| input.node).collect();
        let mut found = vec![];
        keyed_scans(plan, &keys, &stops, &mut found);
        let order = scan_order(plan, &stops);
        let scans: Vec<_> = found
            .into_iter()
            .filter_map(|(node, columns)| {
                // A scan that the stage reads twice, through one node, takes no filter: one
                // place could not tell which of its reads the filter is for.
                let mut places = order.iter().enumerate().filter(|(_, (id, _))| *id == node);
                let (place, (_, scan)) = places.next()?;
                if places.next().is_some() {
                    return None;
                }
                Some((place, table_columns(scan, &columns)?))
            })
            .collect();
        if scans.is_empty() {
            return None;
        }
        Some(Self {
            filter: Arc::new(DynamicFilterPhysicalExpr::new(keys, lit(true))),
            scans,
        })
    }

    fn id(&self) -> u64 {
        PhysicalExpr::expression_id(self.filter.as_ref()).unwrap_or_default()
    }
}

/// The table columns that `columns` of the output of `scan`, a Parquet scan, are, which its
/// predicate reads: those its projection outputs as they are.
fn table_columns(
    scan: &Arc<dyn ExecutionPlan>,
    columns: &[usize],
) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    let (_, source) = parquet_scan(scan)?;
    let projection = source.projection()?;
    columns
        .iter()
        .map(|&c| {
            let expr = &projection.iter().nth(c)?.expr;
            expr.is::<Column>().then(|| Arc::clone(expr))
        })
        .collect()
}

/// The Parquet scans of `plan` in the order a walk of its leaves meets them, by node, without
/// those under `stops`.
fn scan_order(
    plan: &Arc<dyn ExecutionPlan>,
    stops: &HashSet<usize>,
) -> Vec<(usize, Arc<dyn ExecutionPlan>)> {
    let mut order = vec![];
    let _ = plan.apply(|node| {
        if stops.contains(&node_id(node)) {
            return Ok(TreeNodeRecursion::Jump);
        }
        if parquet_scan(node).is_some() {
            order.push((node_id(node), Arc::clone(node)));
        }
        Ok(TreeNodeRecursion::Continue)
    });
    order
}

/// `plan`, a producer's copy of a stage, with the dynamic filters of `injected` in the scans
/// they are for: each scan reads the filter with its own columns of the keys.
fn inject_scan_filters(
    plan: Arc<dyn ExecutionPlan>,
    injected: &[Injection],
) -> Result<Arc<dyn ExecutionPlan>> {
    if injected.is_empty() {
        return Ok(plan);
    }
    let mut place = 0;
    plan.transform_up(|node| {
        let Some((config, source)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        let here = place;
        place += 1;
        let mut conjuncts = source.filter().into_iter().collect::<Vec<_>>();
        let before = conjuncts.len();
        for injection in injected {
            for (_, children) in injection.scans.iter().filter(|(scan, _)| *scan == here) {
                let filter = Arc::clone(&injection.filter) as Arc<dyn PhysicalExpr>;
                conjuncts.push(filter.with_new_children(children.clone())?);
            }
        }
        if conjuncts.len() == before {
            return Ok(Transformed::no(node));
        }
        let config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.with_predicate(conjunction(conjuncts))))
            .build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
        ))
    })
    .map(|t| t.data)
}

/// The ids of the dynamic filters that the scans of a stage read, not those of the stages under it.
fn stage_scans(stage: &StagePlan<'_>) -> Result<StageScans> {
    let (plan, inputs) = match stage {
        StagePlan::Leaf { plan, .. } => (*plan, &[][..]),
        StagePlan::Intermediate { plan, inputs, .. } => (*plan, inputs.as_slice()),
    };
    let mut read = HashSet::new();
    let mut produced = HashSet::new();
    plan.apply(|node| {
        if inputs.iter().any(|input| input.node == node_id(node)) {
            return Ok(TreeNodeRecursion::Jump);
        }
        produced.extend(
            node.dynamic_expressions_produced()
                .iter()
                .filter_map(|expr| expr.expression_id()),
        );
        read.extend(super::node_scan_dynamic_filters(node));
        Ok(TreeNodeRecursion::Continue)
    })?;
    let gated = read.iter().any(|id| produced.contains(id));
    Ok(StageScans { read, gated })
}

/// The dynamic filters that the scans of a stage read.
struct StageScans {
    /// The ids of the dynamic filters the scans read.
    read: HashSet<u64>,
    /// Whether a scan reads a dynamic filter that a node of the stage fills, such as a join's.
    /// Such a scan reads once that join has built its side, with its filter; a stage that also
    /// waits for another stage's filter holds it back, and has it test every row against the
    /// stage's own filters from the start, which costs more than the wait saves.
    gated: bool,
}

/// The partitions of each exchange that worker `index` of `workers` reads.
fn owned_partitions(index: usize, partitions: usize, workers: usize) -> Vec<u32> {
    (index..partitions)
        .step_by(workers)
        .map(|p| p as u32)
        .collect()
}

/// A stage's plan encoded for a worker, or `None` if the remote codec cannot encode one of its
/// nodes. Its scans lose the dynamic filters that no node of the stage produces.
///
/// The scans of the evaluated builds that join pruning shares with the workers become references
/// to them, which the returned stage lists: its tasks' requests carry their rows to each worker
/// once.
pub(super) fn encode_stage(
    plan: Arc<dyn ExecutionPlan>,
    session: Option<&datafusion::prelude::SessionConfig>,
) -> Result<Option<EncodedStage>> {
    encode_stage_keeping(plan, session, &HashSet::new())
}

/// [`encode_stage`], but the dynamic filters of `filled` stay in the stage's scans: a runtime
/// filter fills them on the worker before the scans read (see `RuntimeFilterUse.scan_filter`).
pub(super) fn encode_stage_keeping(
    plan: Arc<dyn ExecutionPlan>,
    session: Option<&datafusion::prelude::SessionConfig>,
    filled: &HashSet<u64>,
) -> Result<Option<EncodedStage>> {
    let plan = strip_dynamic_filters_but(plan, filled)?;
    let (plan, builds) = with_shared_references(plan)?;
    let routing_builds = match session {
        Some(session) => super::join_build_keys(&plan, session)?
            .into_iter()
            .map(|key| key.map_or_else(Vec::new, |key| key.as_bytes().to_vec()))
            .collect(),
        None => vec![],
    };
    Ok(encode_remote_physical_plan(&StageCodec, plan)
        .inspect_err(|e| log::debug!("a stage stays on the coordinator: {e}"))
        .ok()
        .map(|plan| EncodedStage {
            plan,
            builds,
            routing_builds,
        }))
}

/// A stage encoded for a worker, and the shared builds it reads.
pub(super) struct EncodedStage {
    pub(super) plan: Vec<u8>,
    pub(super) builds: Vec<Arc<SharedRows>>,
    pub(super) routing_builds: Vec<Vec<u8>>,
}

/// `plan` with its scans' predicates rid of the dynamic filters that no node of `plan` produces:
/// those never update, and a filter still waiting costs a scan its early fetch and a check of
/// every row group.
pub(crate) fn strip_orphaned_dynamic_filters(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    strip_dynamic_filters_but(plan, &HashSet::new())
}

/// [`strip_orphaned_dynamic_filters`], but for those of `kept`.
fn strip_dynamic_filters_but(
    plan: Arc<dyn ExecutionPlan>,
    kept: &HashSet<u64>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut produced = kept.clone();
    plan.apply(|node| {
        produced.extend(
            node.dynamic_expressions_produced()
                .iter()
                .filter_map(|expr| expr.expression_id()),
        );
        Ok(TreeNodeRecursion::Continue)
    })?;
    let orphaned = |expr: &Arc<dyn PhysicalExpr>| {
        expr.is::<DynamicFilterPhysicalExpr>()
            && !expr
                .expression_id()
                .is_some_and(|id| produced.contains(&id))
    };
    plan.transform_up(|node| {
        let Some((config, source)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        let Some(predicate) = source.filter() else {
            return Ok(Transformed::no(node));
        };
        let conjuncts = split_conjunction(&predicate);
        if !conjuncts.iter().any(|expr| orphaned(expr)) {
            return Ok(Transformed::no(node));
        }
        let kept = conjuncts
            .into_iter()
            .filter(|expr| !orphaned(expr))
            .cloned()
            .collect::<Vec<_>>();
        let predicate = if kept.is_empty() {
            lit(true)
        } else {
            conjunction(kept)
        };
        let config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.with_predicate(predicate)))
            .build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
        ))
    })
    .map(|t| t.data)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::common::JoinType;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column};
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::joins::{HashJoinExec, HashJoinExecBuilder, PartitionMode};
    use datafusion::physical_plan::limit::LocalLimitExec;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::sorts::sort::SortExec;
    use lakeserve_common_datafusion::fingerprint::query_fingerprints;
    use lakeserve_execution::options::{DistributedOptions, default_session_options};
    use lakeserve_mesh::{Coordinator, Secret, WorkerInfo};
    use tokio::runtime::Handle;

    use super::*;
    use crate::cluster::Cluster;
    use crate::options::OptionChanges;
    use crate::planner::replace_children;
    use crate::query::Query;
    use crate::test::{batch, files, parquet_scan_of, worker};

    fn parquet_scan_with(predicate: Arc<dyn PhysicalExpr>) -> Arc<dyn ExecutionPlan> {
        parquet_scan_of(vec![], Some(predicate))
    }

    fn scan_predicate(plan: &Arc<dyn ExecutionPlan>) -> Option<String> {
        let mut found = None;
        plan.apply(|node| {
            if let Some((_, source)) = parquet_scan(node) {
                found = source.filter().map(|p| p.to_string());
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        found
    }

    /// A Parquet scan of the Int64 `columns` of a file.
    fn scan_of_columns(columns: &[&str]) -> Arc<dyn ExecutionPlan> {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::datasource::physical_plan::ParquetSource;
        use datafusion::execution::object_store::ObjectStoreUrl;
        let fields = columns
            .iter()
            .map(|c| Field::new(*c, DataType::Int64, true));
        let source = ParquetSource::new(Arc::new(Schema::new(fields.collect::<Vec<_>>())));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .build();
        DataSourceExec::from_data_source(config)
    }

    /// `input`'s `column` as `k`.
    fn keyed(input: &Arc<dyn ExecutionPlan>, column: &str) -> Arc<dyn ExecutionPlan> {
        use datafusion::physical_plan::projection::ProjectionExec;
        let index = input.schema().index_of(column).unwrap();
        let k: Arc<dyn PhysicalExpr> = Arc::new(Column::new(column, index));
        Arc::new(ProjectionExec::try_new(vec![(k, "k".to_string())], Arc::clone(input)).unwrap())
    }

    /// The dynamic filters that the scans of `plan` read, in order: their ids and children.
    fn scan_dynamic_filters(plan: &Arc<dyn ExecutionPlan>) -> Vec<(u64, Vec<String>)> {
        let mut found = vec![];
        plan.apply(|node| {
            if let Some((_, source)) = parquet_scan(node)
                && let Some(predicate) = source.filter()
            {
                for conjunct in split_conjunction(&predicate) {
                    if conjunct.is::<DynamicFilterPhysicalExpr>() {
                        let children = conjunct.children().iter().map(|c| c.to_string()).collect();
                        found.push((conjunct.expression_id().unwrap(), children));
                    }
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        found
    }

    /// The column `k` of a stage's rows, by which its exchange hashes them.
    fn k() -> [Arc<dyn PhysicalExpr>; 1] {
        [Arc::new(Column::new("k", 0))]
    }

    /// The exchange that hashes the rows of `stage` by `keys`, produced by `stage`.
    fn exchange_of<'a>(
        stage: &'a Arc<dyn ExecutionPlan>,
        keys: &'a [Arc<dyn PhysicalExpr>],
    ) -> PlannedExchange<'a> {
        PlannedExchange {
            id: 1,
            rows: None,
            node: usize::MAX,
            hash_exprs: keys,
            schema: stage.schema(),
            input: StagePlan::Leaf {
                plan: stage,
                partitioned: vec![],
            },
        }
    }

    #[test]
    fn runtime_filters_go_into_the_scans_their_keys_come_from() {
        use datafusion::physical_plan::union::UnionExec;
        // SELECT b AS k FROM s UNION ALL SELECT c AS k FROM t: each scan takes the filter, of its
        // own column, the one filter of both.
        let union = UnionExec::try_new(vec![
            keyed(&scan_of_columns(&["a", "b"]), "b"),
            keyed(&scan_of_columns(&["c"]), "c"),
        ])
        .unwrap();
        let keys = k();
        let exchange = exchange_of(&union, &keys);
        let injection = Injection::of_columns(Some(vec![0]), &exchange).unwrap();
        let id = injection.id();
        let injected = inject_scan_filters(Arc::clone(&union), &[injection]).unwrap();
        assert_eq!(
            scan_dynamic_filters(&injected),
            vec![(id, vec!["b@1".to_string()]), (id, vec!["c@0".to_string()])]
        );
        // Each worker's copy of the stage is the same: a second copy takes the same filter.
        let again = Injection::of_columns(Some(vec![0]), &exchange).unwrap();
        assert_ne!(again.id(), id, "every planning makes its own filter");
    }

    #[test]
    fn a_scan_the_stage_reads_twice_takes_no_filter() {
        use datafusion::physical_plan::union::UnionExec;
        // SELECT a AS k FROM s UNION ALL SELECT b AS k FROM s, through one node of the scan: a
        // filter of `a` for one read and of `b` for the other cannot both go in it.
        let scan = scan_of_columns(&["a", "b"]);
        let union = UnionExec::try_new(vec![keyed(&scan, "a"), keyed(&scan, "b")]).unwrap();
        let keys = k();
        assert!(Injection::of_columns(Some(vec![0]), &exchange_of(&union, &keys)).is_none());
        // Two scans of the same table, each its own node, take one each.
        let union = UnionExec::try_new(vec![
            keyed(&scan_of_columns(&["a", "b"]), "a"),
            keyed(&scan_of_columns(&["a", "b"]), "b"),
        ])
        .unwrap();
        let injection = Injection::of_columns(Some(vec![0]), &exchange_of(&union, &keys)).unwrap();
        assert_eq!(injection.scans.len(), 2);
    }

    #[test]
    fn dynamic_filters_produced_in_another_stage_are_stripped() {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let orphan: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&a)],
            lit(true),
        ));
        let positive: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(Arc::clone(&a), Operator::Gt, lit(1i64)));
        let scan = parquet_scan_with(conjunction([Arc::clone(&positive), Arc::clone(&orphan)]));
        let stripped = strip_orphaned_dynamic_filters(scan).unwrap();
        assert_eq!(scan_predicate(&stripped), Some(positive.to_string()));
        let stripped = strip_orphaned_dynamic_filters(parquet_scan_with(orphan)).unwrap();
        assert_eq!(scan_predicate(&stripped), Some("true".to_string()));
    }

    #[test]
    fn dynamic_filters_produced_in_the_stage_are_kept() {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new_default(a)]).unwrap();
        let sort = SortExec::new(ordering, parquet_scan_with(lit(true))).with_fetch(Some(10));
        let filter = sort.dynamic_expressions_produced().pop().unwrap();
        let plan =
            replace_children(Arc::new(sort), vec![parquet_scan_with(Arc::clone(&filter))]).unwrap();
        let kept = strip_orphaned_dynamic_filters(plan).unwrap();
        assert_eq!(scan_predicate(&kept), Some(filter.to_string()));
    }

    #[test]
    fn an_exchange_has_the_fingerprint_of_the_plan_that_feeds_it_and_of_its_keys() {
        let config = query_fingerprints(&default_session_options());
        let scan = |path: &str| parquet_scan_of(files(&[path]), None);
        let a: PhysicalExprRef = Arc::new(Column::new("a", 0));
        fn exchange<'a>(
            id: u32,
            plan: &'a Arc<dyn ExecutionPlan>,
            keys: &'a [PhysicalExprRef],
            input: StagePlan<'a>,
        ) -> PlannedExchange<'a> {
            PlannedExchange {
                id,
                rows: None,
                node: 0,
                hash_exprs: keys,
                schema: plan.schema(),
                input,
            }
        }
        // The fingerprint of an exchange of the rows of `plan` hashed by `keys`, which a stage
        // that sorts them reads, and whether they are the states of an aggregation.
        let a_sort = LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::clone(&a))]).unwrap();
        let sorted = |plan: &Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
            Arc::new(SortExec::new(a_sort.clone(), Arc::clone(plan)))
        };
        let of = |plan: &Arc<dyn ExecutionPlan>, keys: &[PhysicalExprRef]| {
            let input = StagePlan::Leaf {
                plan,
                partitioned: vec![],
            };
            let stage = sorted(plan);
            let of_stage = stage_fingerprint(&stage, &config).unwrap();
            // The walk of the stage holds what a walk of the plan alone returns.
            let of_plan = fingerprint_of_node(&stage, &of_stage, node_id(plan));
            assert_eq!(of_plan, Some(&stage_fingerprint(plan, &config).unwrap()));
            let inputs = [exchange(1, plan, keys, input)];
            let mut fingerprints = BTreeMap::new();
            exchange_fingerprints(&stage, &of_stage, &inputs, &config, &mut fingerprints).unwrap();
            fingerprints.remove(&1)
        };
        let table = scan("t.parquet");
        let (rows, partial) = of(&table, &[Arc::clone(&a)]).unwrap();
        assert!(!partial);
        assert_eq!(
            of(&scan("t.parquet"), &[Arc::clone(&a)]),
            Some((rows, false))
        );
        // Other rows, and the same rows hashed by another key, by more keys and by none.
        let next: PhysicalExprRef =
            Arc::new(BinaryExpr::new(Arc::clone(&a), Operator::Plus, lit(1i64)));
        let others = [
            (scan("u.parquet"), vec![Arc::clone(&a)]),
            (Arc::clone(&table), vec![next]),
            (Arc::clone(&table), vec![Arc::clone(&a), Arc::clone(&a)]),
            (Arc::clone(&table), vec![]),
        ];
        for (plan, keys) in others {
            assert_ne!(of(&plan, &keys).unwrap().0, rows);
        }
        // Of one of several valid results, each worker could read other rows in another run.
        let first: Arc<dyn ExecutionPlan> = Arc::new(LocalLimitExec::new(Arc::clone(&table), 5));
        assert_eq!(of(&first, &[Arc::clone(&a)]), None);
        // The states of an aggregation are told as such to the readers of the exchange.
        let groups = PhysicalGroupBy::new_single(vec![(Arc::clone(&a), "a".to_string())]);
        let states: Arc<dyn ExecutionPlan> = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Partial,
                groups,
                vec![],
                vec![],
                Arc::clone(&table),
                table.schema(),
            )
            .unwrap(),
        );
        let (of_states, partial) = of(&states, &[Arc::clone(&a)]).unwrap();
        assert!(partial);
        assert_ne!(of_states, rows);
        // An exchange that feeds the stage of another has a fingerprint of its own.
        let keys = [a];
        let fed = StagePlan::Intermediate {
            plan: &states,
            inputs: vec![exchange(
                2,
                &table,
                &keys,
                StagePlan::Leaf {
                    plan: &table,
                    partitioned: vec![],
                },
            )],
            partitions: 4,
        };
        let stage = sorted(&states);
        let of_stage = stage_fingerprint(&stage, &config).unwrap();
        let inputs = [exchange(1, &states, &keys, fed)];
        let mut fingerprints = BTreeMap::new();
        exchange_fingerprints(&stage, &of_stage, &inputs, &config, &mut fingerprints).unwrap();
        assert_eq!(fingerprints.get(&1), Some(&(of_states, true)));
        assert_eq!(fingerprints.get(&2), Some(&(rows, false)));
        // A scan that reads the filter of the sort above its exchange has no fingerprint in the
        // walk of the sort, and has that of the scan without the filter, as its worker runs it.
        let unfiltered = parquet_scan_of(files(&["t.parquet"]), Some(lit(true)));
        let top = SortExec::new(a_sort.clone(), Arc::clone(&unfiltered)).with_fetch(Some(10));
        let filter = top.dynamic_expressions_produced().pop().unwrap();
        let filtered = parquet_scan_of(files(&["t.parquet"]), Some(filter));
        let stage = replace_children(Arc::new(top), vec![filtered]).unwrap();
        let of_stage = stage_fingerprint(&stage, &config).unwrap();
        let filtered = stage.children()[0];
        let of_filtered = fingerprint_of_node(&stage, &of_stage, node_id(filtered)).unwrap();
        assert!(of_filtered.fingerprint.is_err());
        let input = StagePlan::Leaf {
            plan: filtered,
            partitioned: vec![],
        };
        let inputs = [exchange(1, filtered, &keys, input)];
        let mut fingerprints = BTreeMap::new();
        exchange_fingerprints(&stage, &of_stage, &inputs, &config, &mut fingerprints).unwrap();
        assert_eq!(fingerprints.remove(&1), of(&unfiltered, &keys));
    }

    /// A planner of a query on `workers`, with `options`.
    async fn planner<'a>(
        workers: &'a [WorkerInfo],
        options: &'a DistributedOptions,
    ) -> StagePlanner<'a> {
        let (coordinator, _) =
            Coordinator::bind("127.0.0.1:0", Secret::new(b"test"), Handle::current())
                .await
                .unwrap();
        let query = Arc::new(Query {
            id: Arc::from("q"),
            cluster: Cluster::new(coordinator),
            policy: Default::default(),
            options: OptionChanges::default(),
            shared_sent: Default::default(),
        });
        StagePlanner::new(query, workers, options)
    }

    /// The column `a` of the rows of a probe stage, by which its exchange hashes them.
    fn a() -> [PhysicalExprRef; 1] {
        [Arc::new(Column::new("a", 0))]
    }

    /// `plan` hashed by its first column into four partitions.
    fn hashed_by_first(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let key: PhysicalExprRef = Arc::new(Column::new(plan.schema().field(0).name(), 0));
        let partitioning = Partitioning::Hash(vec![key], 4);
        Arc::new(RepartitionExec::try_new(Arc::clone(plan), partitioning).unwrap())
    }

    /// A dynamic filter of `a`, as a join creates it, still `true`.
    fn filter_of_a() -> Arc<DynamicFilterPhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(
            a().into_iter().collect(),
            lit(true),
        ))
    }

    /// A hash join of `build` and `probe` on their first columns, in `mode`, that fills `filter`.
    #[expect(deprecated)]
    fn join_filling(
        build: &Arc<dyn ExecutionPlan>,
        probe: &Arc<dyn ExecutionPlan>,
        mode: PartitionMode,
        filter: &Arc<DynamicFilterPhysicalExpr>,
    ) -> HashJoinExec {
        let first = |plan: &Arc<dyn ExecutionPlan>| -> PhysicalExprRef {
            Arc::new(Column::new(plan.schema().field(0).name(), 0))
        };
        let on = vec![(first(build), first(probe))];
        HashJoinExecBuilder::new(Arc::clone(build), Arc::clone(probe), on, JoinType::Inner)
            .with_partition_mode(mode)
            .build()
            .unwrap()
            .with_dynamic_filter_expr(Arc::clone(filter))
            .unwrap()
    }

    /// Ten rows of `k` in memory, whose statistics count them exactly.
    fn ten_rows() -> Arc<dyn ExecutionPlan> {
        let rows = batch((0..10).collect());
        let schema = rows.schema();
        MemorySourceConfig::try_new_exec(&[vec![rows]], schema, None).unwrap()
    }

    /// The dynamic filters that a stage's scans read, and whether a join of the stage fills one.
    fn scans_of(plan: &Arc<dyn ExecutionPlan>) -> (HashSet<u64>, bool) {
        let stage = StagePlan::Leaf {
            plan,
            partitioned: vec![],
        };
        let scans = stage_scans(&stage).unwrap();
        (scans.read, scans.gated)
    }

    #[test]
    fn a_stage_whose_own_join_fills_a_filter_its_scans_read_is_gated() {
        // A scan that reads the filter of a join in another stage.
        let other = filter_of_a();
        let id = other.expression_id().unwrap();
        let scan = parquet_scan_with(Arc::clone(&other) as Arc<dyn PhysicalExpr>);
        assert_eq!(scans_of(&scan), (HashSet::from([id]), false));
        // The same scan under a join of the stage that fills its own filter, which the scan
        // reads too: the scan reads once that join has built its side.
        let own = filter_of_a();
        let own_id = own.expression_id().unwrap();
        let both = conjunction([
            Arc::clone(&other) as Arc<dyn PhysicalExpr>,
            Arc::clone(&own) as Arc<dyn PhysicalExpr>,
        ]);
        let scan = parquet_scan_with(both);
        let join: Arc<dyn ExecutionPlan> = Arc::new(join_filling(
            &ten_rows(),
            &scan,
            PartitionMode::CollectLeft,
            &own,
        ));
        assert_eq!(scans_of(&join), (HashSet::from([id, own_id]), true));
        // A join of the stage whose filter its scans do not read gates nothing.
        let unread = filter_of_a();
        let join: Arc<dyn ExecutionPlan> = Arc::new(join_filling(
            &ten_rows(),
            &parquet_scan_with(Arc::clone(&other) as Arc<dyn PhysicalExpr>),
            PartitionMode::CollectLeft,
            &unread,
        ));
        assert_eq!(scans_of(&join), (HashSet::from([id]), false));
    }

    /// The runtime filters of a partitioned join of ten rows in memory, exchanged as exchange 1,
    /// with the rows of `probe_stage` exchanged by `a` as exchange 2, the join filling `filter`:
    /// the filter of exchange 2 only, as planned, or after the producers of both exchanges are
    /// collected for `partitions` partitions on the two workers of `planner`.
    fn partitioned_join_filters(
        planner: &StagePlanner<'_>,
        probe_stage: &Arc<dyn ExecutionPlan>,
        filter: &Arc<DynamicFilterPhysicalExpr>,
        partitions: Option<usize>,
    ) -> Vec<PlannedFilter> {
        let build_stage = ten_rows();
        let (build, probe) = (hashed_by_first(&build_stage), hashed_by_first(probe_stage));
        let join: Arc<dyn ExecutionPlan> = Arc::new(join_filling(
            &build,
            &probe,
            PartitionMode::Partitioned,
            filter,
        ));
        let (keys, build_keys) = (a(), [Arc::new(Column::new("k", 0)) as PhysicalExprRef]);
        // The probe exchange first: its filters are decided before the build's producers are
        // encoded.
        let inputs = [
            PlannedExchange {
                id: 2,
                rows: None,
                node: node_id(&probe),
                hash_exprs: &keys,
                schema: probe_stage.schema(),
                input: StagePlan::Leaf {
                    plan: probe_stage,
                    partitioned: vec![],
                },
            },
            PlannedExchange {
                id: 1,
                rows: None,
                node: node_id(&build),
                hash_exprs: &build_keys,
                schema: build_stage.schema(),
                input: StagePlan::Leaf {
                    plan: &build_stage,
                    partitioned: vec![],
                },
            },
        ];
        let mut filters = runtime_filters(&join, &inputs, 0, planner.scan_filters()).unwrap();
        assert_eq!(filters.len(), 1);
        assert_eq!(filters[0].probe, 2);
        if let Some(partitions) = partitions {
            let workers = planner.workers.len();
            let mut producers = Producers {
                by_worker: vec![vec![]; workers],
                builds_by_worker: vec![vec![]; workers],
                by_exchange: BTreeMap::new(),
                partition_counts: BTreeMap::new(),
            };
            // Whether the stages could be encoded decides nothing of the filters.
            let _ = planner
                .collect_producers(&inputs, partitions, &mut producers, &mut filters)
                .unwrap();
        }
        filters
    }

    #[tokio::test]
    #[expect(deprecated)]
    async fn producers_wait_for_a_partitioned_joins_filter_only_where_every_worker_builds_a_part() {
        let workers = [worker("a", 4), worker("b", 4)];
        let options = DistributedOptions::default();
        let planner = planner(&workers, &options).await;
        let filter = filter_of_a();
        let id = filter.expression_id().unwrap();
        let scan = parquet_scan_with(Arc::clone(&filter) as Arc<dyn PhysicalExpr>);
        // Four partitions on two workers: each builds a part, and the producers' scans, which
        // read the join's filter, wait for it.
        let filters = partitioned_join_filters(&planner, &scan, &filter, Some(4));
        assert_eq!(filters[0].scan_filter, Some(id));
        assert!(filters[0].waited_for());
        // One partition on two workers: one of them builds no part, and the filter would never
        // be whole; the writers apply what arrives, and the scans read every row.
        let filters = partitioned_join_filters(&planner, &scan, &filter, Some(1));
        assert_eq!(filters[0].scan_filter, None);
        assert!(!filters[0].waited_for());
        assert!(!filters[0].inject);
        // A probe stage whose own join gates its scans waits for no filter of another stage.
        let own = filter_of_a();
        let both = conjunction([
            Arc::clone(&filter) as Arc<dyn PhysicalExpr>,
            Arc::clone(&own) as Arc<dyn PhysicalExpr>,
        ]);
        let gated = HashJoinExecBuilder::new(
            ten_rows(),
            parquet_scan_with(both),
            vec![(
                Arc::new(Column::new("k", 0)) as PhysicalExprRef,
                Arc::new(Column::new("a", 0)) as PhysicalExprRef,
            )],
            JoinType::Inner,
        )
        .with_partition_mode(PartitionMode::CollectLeft)
        .with_projection(Some(vec![1]))
        .build()
        .unwrap()
        .with_dynamic_filter_expr(own)
        .unwrap();
        let gated: Arc<dyn ExecutionPlan> = Arc::new(gated);
        assert_eq!(gated.schema().field(0).name(), "a");
        assert!(scans_of(&gated).1);
        let filters = partitioned_join_filters(&planner, &gated, &filter, Some(4));
        assert_eq!(filters[0].scan_filter, None);
        assert!(!filters[0].waited_for());
    }

    #[tokio::test]
    async fn producers_apply_a_partitioned_joins_filter_in_scans_only_with_a_part_of_every_owner() {
        let workers = [worker("a", 4), worker("b", 4)];
        let options = DistributedOptions::default();
        let planner = planner(&workers, &options).await;
        let filter = filter_of_a();
        let id = filter.expression_id().unwrap();
        let scan = parquet_scan_with(Arc::clone(&filter) as Arc<dyn PhysicalExpr>);
        let filters = partitioned_join_filters(&planner, &scan, &filter, None);
        assert_eq!(filters[0].scan_filter, Some(id));
        // What each of the two workers' producers of exchange 2 receive of the filter, by the
        // exchange's partitions.
        let producers = BTreeMap::from([(2, vec![0, 1])]);
        let producer_ids = BTreeMap::from([(2, vec!["a".to_string(), "b".to_string()])]);
        let uses = |partitions: usize| {
            let counts = BTreeMap::from([(2, partitions)]);
            (0..workers.len())
                .map(|index| {
                    let (_, uses) = task_filters(
                        &filters,
                        index,
                        workers.len(),
                        &producers,
                        &producer_ids,
                        &counts,
                    );
                    assert_eq!(uses.len(), 1);
                    (uses[0].owners, uses[0].scan_filter, uses[0].scan_wait_ms)
                })
                .collect::<Vec<_>>()
        };
        let wait = options.runtime_filter_scan_partitioned_wait_ms;
        assert!(wait > 0);
        assert_eq!(uses(4), [(2, Some(id), wait), (2, Some(id), wait)]);
        assert_eq!(uses(2), [(2, Some(id), wait), (2, Some(id), wait)]);
        // With fewer partitions than workers, the writers alone apply the filter.
        assert_eq!(uses(1), [(2, None, 0), (2, None, 0)]);
    }

    #[test]
    fn workers_own_every_partition_once() {
        let owned: Vec<Vec<u32>> = (0..3).map(|w| owned_partitions(w, 8, 3)).collect();
        assert_eq!(owned, [vec![0, 3, 6], vec![1, 4, 7], vec![2, 5]]);
    }
}
