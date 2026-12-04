//! Planning the runtime filters that keep probe rows without a match off the network.
//!
//! A filter carries a hash join's build-side keys to the producers of an exchange under its probe
//! side. A partitioned join's filter is in parts, one per owner of the exchange's partitions; a
//! collected join's is whole on every worker, and only that worker's producers apply it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{JoinType, NullEquality, Result};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{PhysicalExpr, PhysicalExprRef};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::union::UnionExec;
use lakeserve_common_datafusion::scan::parquet_scan;
use lakeserve_common_datafusion::utils::plan::node_id;
use lakeserve_mesh::proto::{RuntimeFilterBuild, RuntimeFilterUse};

use super::stages::PlannedExchange;
use crate::partitioned_union::PartitionedUnionExec;
use crate::runtime_filter::{BITS_PER_KEY, drops_unmatched_probe_rows, filter_id, max_filter_keys};

/// A runtime filter: rows of exchange `probe` reach a hash join's probe side only with its keys.
pub(super) struct PlannedFilter {
    /// The exchange whose producing stage holds the join, 0 for the gathered stage.
    stage: u32,
    /// The join's place among the hash joins of its stage in pre-order, not counting the stages
    /// of the exchanges it reads.
    join: u32,
    pub(super) probe: u32,
    /// The filter's number among those of `probe`.
    filter: u32,
    /// Whether the join is collected, so that its filter is whole on every worker.
    pub(super) local: bool,
    /// The columns of the probe rows that hold the keys; a partitioned join's filter uses the
    /// exchange's hash keys.
    pub(super) key_columns: Vec<u32>,
    /// The estimated rows of the build side.
    rows: Precision<usize>,
    /// The estimated rows of the probe exchange.
    probe_rows: Option<usize>,
    /// The fewest bytes a row of the probe exchange takes on the network.
    probe_row_bytes: usize,
    /// The most keys one owner's filter may hold.
    max_keys: usize,
    /// The id of the join's dynamic filter that the filter fills in the producers' scans before
    /// they read, and how long they wait for it; 0 for none (see [`ScanFilters`]).
    pub(super) scan_filter: Option<u64>,
    scan_wait_ms: u64,
    /// Whether the build summarizes its keys for the scans.
    summarize: bool,
    /// Whether the coordinator may place the filter in the producers' scans itself.
    pub(super) inject: bool,
}

/// Which runtime filters producers apply in their scans, as a join's dynamic filter does in one
/// process: those of collected joins whose build sides read no exchange and few rows, which every
/// worker builds at once, beside the producers, so that waiting for them costs little.
///
/// The producers wait for such a filter for at most `wait_ms` before their scans read. A build
/// side that reads more than `max_rows` rows (its leaves', by their statistics) is not waited for:
/// building it takes about as long as the producers' scans, which then apply its filter after
/// they decode.
#[derive(Debug, Clone, Copy)]
pub(super) struct ScanFilters {
    pub(super) wait_ms: u64,
    pub(super) max_rows: usize,
    /// How long producers wait for a partitioned join's filter applied in their scans.
    pub(super) partitioned_wait_ms: u64,
    /// The most estimated build rows of a partitioned join whose filter producers wait for.
    pub(super) partitioned_max_rows: usize,
    /// Whether the coordinator places a filter in the scans its keys come from when no dynamic
    /// filter of its join reached them.
    pub(super) inject: bool,
}

impl ScanFilters {
    /// The same, but for a join that starts late: producers wait for none of its filters.
    pub(super) fn not_waited_for(self) -> Self {
        Self {
            wait_ms: 0,
            partitioned_wait_ms: 0,
            ..self
        }
    }
}

impl PlannedFilter {
    /// Leaves the producers' scans without the filter: they do not read the join's dynamic
    /// filter.
    pub(super) fn not_in_scans(&mut self) {
        self.inject = false;
        self.scan_filter = None;
        self.scan_wait_ms = 0;
        self.summarize = false;
    }

    /// Whether the producers wait for the filter before their scans read.
    pub(super) fn waited_for(&self) -> bool {
        self.scan_filter.is_some() && self.scan_wait_ms > 0
    }

    /// The id of the filter in the fingerprints of the plans that read and fill it.
    pub(super) fn id(&self) -> u64 {
        filter_id(self.probe, self.filter)
    }

    /// The filter as worker `owner` of `owners` builds it, sending a partitioned join's parts to
    /// the producers of the probe exchange.
    pub(super) fn build_message(
        &self,
        owner: usize,
        owners: usize,
        producers: &BTreeMap<u32, Vec<String>>,
    ) -> RuntimeFilterBuild {
        let producers = match producers.get(&self.probe) {
            Some(producers) if !self.local => producers.clone(),
            _ => vec![],
        };
        RuntimeFilterBuild {
            exchange: self.probe,
            producers,
            owner: owner as u32,
            owners: owners as u32,
            stage: self.stage,
            join: self.join,
            max_keys: self.max_keys as u64,
            filter: self.filter,
            local: self.local,
            summarize: self.summarize,
        }
    }

    /// The filter as a producer of the probe exchange applies it.
    pub(super) fn use_message(&self, owners: usize) -> RuntimeFilterUse {
        RuntimeFilterUse {
            exchange: self.probe,
            owners: if self.local { 1 } else { owners as u32 },
            filter: self.filter,
            key_columns: self.key_columns.clone(),
            scan_filter: self.scan_filter,
            scan_wait_ms: self.scan_wait_ms,
        }
    }
}

/// The runtime filters of the stage producing exchange `stage`, ordered by probe exchange.
///
/// Each exchange takes at most one filter per set of key columns, that of the smallest build side.
pub(super) fn runtime_filters(
    plan: &Arc<dyn ExecutionPlan>,
    inputs: &[PlannedExchange<'_>],
    stage: u32,
    scans: ScanFilters,
) -> Result<Vec<PlannedFilter>> {
    let mut chosen: BTreeMap<(u32, bool, Vec<u32>), PlannedFilter> = BTreeMap::new();
    let size = |p: &Precision<usize>| p.get_value().copied().unwrap_or(usize::MAX);
    let mut joins = 0;
    let mut late = HashSet::new();
    started_late(plan, false, inputs, scans.max_rows, &mut late);
    plan.apply(|node| {
        // An exchange's input is another stage, numbered on its own.
        if inputs.iter().any(|x| x.node == node_id(node)) {
            return Ok(TreeNodeRecursion::Jump);
        }
        let Some(join) = node.downcast_ref::<HashJoinExec>() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let index = joins;
        joins += 1;
        // A join that starts late builds its filter after the producers that would wait for it
        // started: they scan without it.
        let scans = match late.contains(&node_id(node)) {
            true => scans.not_waited_for(),
            false => scans,
        };
        for filter in join_filters(join, stage, index, inputs, scans)? {
            let slot = (filter.probe, filter.local, filter.key_columns.clone());
            if chosen
                .get(&slot)
                .is_none_or(|other| size(&filter.rows) < size(&other.rows))
            {
                chosen.insert(slot, filter);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(chosen.into_values().collect())
}

/// The filters a hash join can apply to the exchanges under its probe side: those whose rows
/// reach it only with keys equal to its probe keys, its hash keys for a partitioned join.
fn join_filters(
    join: &HashJoinExec,
    stage: u32,
    index: u32,
    inputs: &[PlannedExchange<'_>],
    scans: ScanFilters,
) -> Result<Vec<PlannedFilter>> {
    let local = match join.partition_mode() {
        PartitionMode::Partitioned => false,
        PartitionMode::CollectLeft => true,
        PartitionMode::Auto => return Ok(vec![]),
    };
    if join.null_aware
        || join.null_equality() != NullEquality::NullEqualsNothing
        || !drops_unmatched_probe_rows(join.join_type())
    {
        return Ok(vec![]);
    }
    let build_types = join
        .on()
        .iter()
        .map(|(left, _)| left.data_type(&join.left().schema()))
        .collect::<Result<Vec<_>>>()?;
    let rows = StatisticsContext::new()
        .compute(join.left().as_ref(), &StatisticsArgs::new())
        .map_or(Precision::Absent, |statistics| statistics.num_rows);
    let keys: Vec<PhysicalExprRef> = join.on().iter().map(|(_, r)| Arc::clone(r)).collect();
    // The scans hash the join's probe keys as the producers hash the exchange's columns.
    let probe_types = keys
        .iter()
        .map(|key| key.data_type(&join.right().schema()))
        .collect::<Result<Vec<_>>>()?;
    let mut probes = vec![];
    keyed_exchanges(join.right(), &keys, inputs, &mut probes);
    // A subplan used on both sides feeds the build side too, which needs all of its rows.
    let under_build = nodes_under(join.left())?;
    // A small build side that reads no exchange is built at once on every worker, so the
    // producers on the same worker can wait for its filter before their scans read.
    #[expect(deprecated)]
    let dynamic_filter = join
        .dynamic_filter_expr()
        .and_then(|filter| PhysicalExpr::expression_id(filter.as_ref()));
    log::debug!(
        "join {stage}/{index}: dynamic filter {dynamic_filter:?}, build rows {rows:?}, rows read {:?}, \
         build reads an exchange: {}",
        rows_read(join.left()),
        inputs.iter().any(|input| under_build.contains(&input.node))
    );
    // Producers wait for the filter of a small collected join that starts at once.
    let quick = local
        && scans.wait_ms > 0
        && !inputs.iter().any(|input| under_build.contains(&input.node))
        && read_by_leaves(join.left())
            .is_some_and(|read| read.0 <= scans.max_rows && selective(&rows, read));
    // A partitioned join's filter needs the parts of every worker; producers wait for it when
    // its build side is small, so that the workers build it soon.
    let small_partitioned = !local
        && scans.partitioned_wait_ms > 0
        && rows
            .get_value()
            .is_some_and(|&rows| rows <= scans.partitioned_max_rows);
    let wanted = probe_types == build_types && (quick || small_partitioned);
    let scan_filter = dynamic_filter.filter(|_| wanted);
    let inject = wanted && scans.inject;
    let scan_wait_ms = match (wanted, local) {
        (false, _) => 0,
        (true, true) => scans.wait_ms,
        (true, false) => scans.partitioned_wait_ms,
    };
    let summarize = wanted && local;
    let mut filters = vec![];
    for (probe, columns) in probes {
        // The filter hashes build keys and probe columns alike only if their types are equal.
        if under_build.contains(&probe.node)
            || probe_key_types(probe, &columns).as_ref() != Some(&build_types)
            || (!local && !is_hash_keyed(probe, &columns))
        {
            continue;
        }
        filters.push(PlannedFilter {
            stage,
            join: index,
            probe: probe.id,
            filter: 0,
            local,
            key_columns: if local {
                columns.iter().map(|&c| c as u32).collect()
            } else {
                vec![]
            },
            rows,
            probe_rows: probe.rows,
            probe_row_bytes: min_row_bytes(&probe.schema),
            max_keys: 0,
            scan_filter,
            scan_wait_ms,
            summarize,
            inject,
        });
    }
    Ok(filters)
}

/// The fewest bytes a row of `schema` takes: those of its fixed-width columns, and an offset of
/// each other.
fn min_row_bytes(schema: &SchemaRef) -> usize {
    schema
        .fields()
        .iter()
        .map(|field| field.data_type().primitive_width().unwrap_or(4))
        .sum()
}

/// Collects the nodes of `plan` that run only once a join above them has built a side that reads
/// an exchange or more than `max_rows` rows, or all of them if `late`: a join reads its probe side
/// once it has built the other.
fn started_late(
    plan: &Arc<dyn ExecutionPlan>,
    late: bool,
    inputs: &[PlannedExchange<'_>],
    max_rows: usize,
    found: &mut HashSet<usize>,
) {
    if inputs.iter().any(|input| input.node == node_id(plan)) {
        return;
    }
    if late {
        found.insert(node_id(plan));
    }
    let children = plan.children();
    let built_first =
        plan.is::<HashJoinExec>() || plan.is::<CrossJoinExec>() || plan.is::<NestedLoopJoinExec>();
    match (built_first, children.as_slice()) {
        (true, [build, probe]) => {
            let slow = rows_read(build).is_none_or(|rows| rows > max_rows)
                || nodes_under(build)
                    .is_ok_and(|under| inputs.iter().any(|input| under.contains(&input.node)));
            started_late(build, late, inputs, max_rows, found);
            started_late(probe, late || slow, inputs, max_rows, found);
        }
        _ => {
            for child in children {
                started_late(child, late, inputs, max_rows, found);
            }
        }
    }
}

/// The rows that the leaves of `plan` read, by their statistics, if they all have estimates: all
/// rows of a Parquet scan's files, whatever its predicate keeps.
fn rows_read(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    read_by_leaves(plan).map(|(rows, _)| rows)
}

/// [`rows_read`], and of them those of files.
fn read_by_leaves(plan: &Arc<dyn ExecutionPlan>) -> Option<(usize, usize)> {
    let mut read = Some((0usize, 0usize));
    let _ = plan.apply(|node| {
        if node.children().is_empty() {
            let files = node
                .downcast_ref::<DataSourceExec>()
                .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>());
            let leaf = match files {
                Some(config) => config
                    .statistics()
                    .num_rows
                    .get_value()
                    .map(|&rows| (rows, rows)),
                None => StatisticsContext::new()
                    .compute(node.as_ref(), &StatisticsArgs::new())
                    .ok()
                    .and_then(|statistics| statistics.num_rows.get_value().map(|&rows| (rows, 0))),
            };
            read = read.zip(leaf).map(|((rows, files), (leaf, of_files))| {
                (rows.saturating_add(leaf), files.saturating_add(of_files))
            });
        }
        Ok(TreeNodeRecursion::Continue)
    });
    read
}

/// Whether a build side of about `rows` rows that reads `read` by [`read_by_leaves`] rules out
/// enough rows of the scans under its join to be worth waiting for: it keeps at most half of the
/// rows it reads from files, or reads no file (`VALUES` and other rows in memory). The keys of a
/// whole table rule out no row of a table that refers to it.
fn selective(rows: &Precision<usize>, (_, from_files): (usize, usize)) -> bool {
    from_files == 0
        || rows
            .get_value()
            .is_some_and(|&rows| rows.saturating_mul(2) <= from_files)
}

/// The nodes of `plan`, by identity.
fn nodes_under(plan: &Arc<dyn ExecutionPlan>) -> Result<HashSet<usize>> {
    let mut nodes = HashSet::new();
    plan.apply(|node| {
        nodes.insert(node_id(node));
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(nodes)
}

/// Whether `columns` of the probe exchange's rows are its hash keys, in order.
fn is_hash_keyed(probe: &PlannedExchange<'_>, columns: &[usize]) -> bool {
    probe.hash_exprs.len() == columns.len()
        && probe.hash_exprs.iter().zip(columns).all(|(expr, &column)| {
            expr.downcast_ref::<Column>()
                .is_some_and(|c| c.index() == column)
        })
}

/// The types of `columns` of the probe exchange's rows.
fn probe_key_types(probe: &PlannedExchange<'_>, columns: &[usize]) -> Option<Vec<DataType>> {
    columns
        .iter()
        .map(|&c| probe.schema.fields().get(c).map(|f| f.data_type().clone()))
        .collect()
}

/// Collects the exchanges under `plan` whose rows reach its output only with some of their
/// columns equal to `keys`, columns of that output, each with those columns.
///
/// The keys are traced through projections, filters, sorts and nodes that move rows without a
/// limit, unions, hash joins of every type (into the side a key column comes from, and through the
/// join's keys into the other side) and aggregates grouped by them; a join on the keys above drops
/// such a row, or such a group whole, when no build row has its keys.
fn keyed_exchanges<'a, 'p>(
    plan: &Arc<dyn ExecutionPlan>,
    keys: &[PhysicalExprRef],
    inputs: &'a [PlannedExchange<'p>],
    found: &mut Vec<(&'a PlannedExchange<'p>, Vec<usize>)>,
) {
    let Some(columns) = keys
        .iter()
        .map(|key| key.downcast_ref::<Column>().map(Column::index))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    // A node that stops after some rows would keep others if the filter dropped some.
    if plan.fetch().is_some() {
        return;
    }
    if let Some(exchange) = inputs.iter().find(|x| x.node == node_id(plan)) {
        found.push((exchange, columns));
        return;
    }
    for (child, keys) in traced_keys(plan, keys, &columns) {
        keyed_exchanges(child, &keys, inputs, found);
    }
}

/// Collects the Parquet scans under `plan` whose rows reach its output only with some of their
/// columns equal to `keys`, columns of that output, by node, with those columns: the scans in
/// which a filter of a join on the keys above may drop rows before they are decoded, as
/// [`keyed_exchanges`] finds exchanges. `stops` are the nodes of other stages.
pub(super) fn keyed_scans(
    plan: &Arc<dyn ExecutionPlan>,
    keys: &[PhysicalExprRef],
    stops: &HashSet<usize>,
    found: &mut Vec<(usize, Vec<usize>)>,
) {
    let Some(columns) = keys
        .iter()
        .map(|key| key.downcast_ref::<Column>().map(Column::index))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    if plan.fetch().is_some() || stops.contains(&node_id(plan)) {
        return;
    }
    if parquet_scan(plan).is_some() {
        found.push((node_id(plan), columns));
        return;
    }
    for (child, keys) in traced_keys(plan, keys, &columns) {
        keyed_scans(child, &keys, stops, found);
    }
}

/// The children of `plan` whose rows reach its output with the `keys`, its `columns`, unchanged,
/// each with the expressions of its own that the keys are.
fn traced_keys<'a>(
    plan: &'a Arc<dyn ExecutionPlan>,
    keys: &[PhysicalExprRef],
    columns: &[usize],
) -> Vec<(&'a Arc<dyn ExecutionPlan>, Vec<PhysicalExprRef>)> {
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return traced_through_join(join, columns);
    }
    // Rows pass unchanged: a union's every input has its columns.
    if plan.is::<UnionExec>()
        || plan.is::<PartitionedUnionExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<RepartitionExec>()
    {
        return plan
            .children()
            .into_iter()
            .map(|child| (child, column_exprs(child, columns)))
            .collect();
    }
    let traced = if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let exprs = projection.expr();
        columns
            .iter()
            .map(|&c| exprs.get(c).map(|e| Arc::clone(&e.expr)))
            .collect::<Option<Vec<_>>>()
            .map(|keys| (projection.input(), keys))
    } else if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        projected(filter.projection().as_deref(), columns)
            .map(|traced| (filter.input(), column_exprs(filter.input(), &traced)))
    } else if let Some(cooperative) = plan.downcast_ref::<CooperativeExec>() {
        Some((cooperative.input(), keys.to_vec()))
    } else if let Some(sort) = plan.downcast_ref::<SortExec>() {
        Some((sort.input(), keys.to_vec()))
    } else if let Some(aggregate) = plan.downcast_ref::<AggregateExec>()
        && aggregate.group_expr().is_single()
    {
        // The output starts with the group keys.
        let groups = aggregate.group_expr().expr();
        columns
            .iter()
            .map(|&c| groups.get(c).map(|(expr, _)| Arc::clone(expr)))
            .collect::<Option<Vec<_>>>()
            .map(|keys| (aggregate.input(), keys))
    } else {
        None
    };
    traced.into_iter().collect()
}

/// The sides of a hash join through which the key `columns` of its output are traced: the side
/// each key column comes from, and the other side through the join's keys.
///
/// A join above on the keys drops every row whose keys no build row has. Rows that an input left
/// out could only reach it with such keys: a row of the side a key comes from carries its key, and
/// one of the other side matches only rows with equal keys. An outer join's row without a match
/// has NULLs for the other side's columns, which match nothing above, and a non-equi filter of the
/// join only sees pairs with equal keys. So the join above returns the same rows however much of
/// either input the filter drops, whatever the join's type, but for a null-aware join (`NOT IN`):
/// what it returns depends on whether a side holds a NULL key, which the filter would drop, so the
/// keys are not traced through it.
fn traced_through_join<'a>(
    join: &'a HashJoinExec,
    columns: &[usize],
) -> Vec<(&'a Arc<dyn ExecutionPlan>, Vec<PhysicalExprRef>)> {
    // The output is the left columns, then the right ones, of the sides the join returns, then a
    // mark column for a mark join; then its projection.
    if join.null_aware {
        return vec![];
    }
    let (left_out, right_out) = match join.join_type() {
        JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => (true, true),
        JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => (true, false),
        JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => (false, true),
    };
    let Some(combined) = projected(join.projection.as_deref(), columns) else {
        return vec![];
    };
    let left_len = join.left().schema().fields().len();
    let right_len = join.right().schema().fields().len();
    // The side, and the column of that side, each key column comes from; a mark column comes from
    // neither.
    let Some(owned) = combined
        .iter()
        .map(|&c| match (left_out, right_out) {
            (true, true) if c < left_len => Some((0, c)),
            (true, true) => (c - left_len < right_len).then(|| (1, c - left_len)),
            (true, false) => (c < left_len).then_some((0, c)),
            (false, true) => (c < right_len).then_some((1, c)),
            (false, false) => None,
        })
        .collect::<Option<Vec<_>>>()
    else {
        return vec![];
    };
    let mut traced = vec![];
    for (side, child) in [(0, join.left()), (1, join.right())] {
        let keys = owned
            .iter()
            .map(|&(own, index)| {
                if own == side {
                    return Some(column_exprs(child, &[index]).remove(0));
                }
                join.on().iter().find_map(|(left, right)| {
                    let (mine, other) = if own == 0 {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    mine.downcast_ref::<Column>()
                        .filter(|column| column.index() == index)
                        .map(|_| Arc::clone(other))
                })
            })
            .collect::<Option<Vec<_>>>();
        if let Some(keys) = keys {
            traced.push((child, keys));
        }
    }
    traced
}

/// The input columns of output `columns` under an optional projection.
fn projected(projection: Option<&[usize]>, columns: &[usize]) -> Option<Vec<usize>> {
    match projection {
        Some(projection) => columns
            .iter()
            .map(|&c| projection.get(c).copied())
            .collect(),
        None => Some(columns.to_vec()),
    }
}

/// Columns of `plan`'s output, by index.
fn column_exprs(plan: &Arc<dyn ExecutionPlan>, indices: &[usize]) -> Vec<PhysicalExprRef> {
    let schema = plan.schema();
    indices
        .iter()
        .map(|&i| Arc::new(Column::new(schema.field(i).name(), i)) as PhysicalExprRef)
        .collect()
}

/// Bounds the keys of each filter, drops those not worth building and numbers the rest per probe
/// exchange; `producers` are the workers that produce each exchange, and a producer holds all
/// parts of a filter in `max_bytes`.
pub(super) fn size_filters(
    filters: &mut Vec<PlannedFilter>,
    producers: &BTreeMap<u32, Vec<usize>>,
    owners: usize,
    max_bytes: usize,
    query_id: &str,
) {
    filters.retain_mut(|filter| {
        // An owner's part holds its share of the build keys, at most its share of what a producer
        // holds of all parts. All parts sent to all producers take at most an eighth of the probe
        // side's bytes, and a byte per probe row: producers stop applying a filter that drops less
        // than a quarter of the rows, whose traffic then stays within half of what it saves. A
        // local filter goes nowhere.
        let producers = producers.get(&filter.probe).map_or(0, Vec::len).max(1);
        let (parts, senders) = if filter.local {
            (1, 0)
        } else {
            (owners, owners)
        };
        let traffic_keys = filter.probe_rows.filter(|_| senders > 0).map(|rows| {
            let bits = rows.saturating_mul(filter.probe_row_bytes.max(8));
            bits / (BITS_PER_KEY * senders * producers)
        });
        let max_keys = max_filter_keys(parts, max_bytes);
        filter.max_keys = traffic_keys.map_or(max_keys, |keys| keys.min(max_keys));
        // Estimates above a filter or an aggregate are guesses: unless the build side's is
        // exact, the workers decide by the keys they read.
        let planned = filter.max_keys > 0
            && match filter.rows {
                Precision::Exact(rows) => rows.div_ceil(parts) <= filter.max_keys,
                _ => true,
            };
        log::debug!(
            "query {query_id}: {} the runtime filter of join {}/{} on exchange {} {:?}: rows {:?}, \
             probe rows {:?}, at most {} keys per owner",
            if planned { "planning" } else { "skipping" },
            filter.stage,
            filter.join,
            filter.probe,
            filter.key_columns,
            filter.rows,
            filter.probe_rows,
            filter.max_keys
        );
        planned
    });
    let mut numbered: HashMap<u32, u32> = HashMap::new();
    for filter in filters {
        let next = numbered.entry(filter.probe).or_default();
        filter.filter = *next;
        *next += 1;
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::Partitioning;
    use datafusion::physical_expr::expressions::{DynamicFilterPhysicalExpr, lit};
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::joins::HashJoinExecBuilder;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use lakeserve_execution::options::DistributedOptions;

    use super::*;
    use crate::planner::stages::StagePlan;
    use crate::test::hash_join;

    fn exchange(id: u32, plan: &Arc<dyn ExecutionPlan>) -> PlannedExchange<'_> {
        let repartition = plan.downcast_ref::<RepartitionExec>().unwrap();
        let Partitioning::Hash(hash_exprs, _) = repartition.partitioning() else {
            unreachable!()
        };
        PlannedExchange {
            id,
            rows: None,
            node: node_id(plan),
            hash_exprs,
            schema: repartition.input().schema(),
            input: StagePlan::Leaf {
                plan: repartition.input(),
                partitioned: vec![],
            },
        }
    }

    fn hashed(input: Arc<dyn ExecutionPlan>, column: usize) -> Arc<dyn ExecutionPlan> {
        let key = column_exprs(&input, &[column]);
        Arc::new(RepartitionExec::try_new(input, Partitioning::Hash(key, 4)).unwrap())
    }

    fn two_columns(a: &str, b: &str) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(a, DataType::Int64, true),
            Field::new(b, DataType::Int64, true),
        ]));
        Arc::new(EmptyExec::new(schema).with_partitions(4))
    }

    #[test]
    fn a_join_under_the_probe_side_of_a_join_that_builds_from_an_exchange_starts_late() {
        let (exchanged, probed) = (
            hashed(two_columns("a", "x"), 0),
            hashed(two_columns("b", "y"), 0),
        );
        let exchanges = [exchange(1, &exchanged), exchange(2, &probed)];
        let join = |build: &Arc<dyn ExecutionPlan>, probe: &Arc<dyn ExecutionPlan>| {
            let (build, probe) = (Arc::clone(build), Arc::clone(probe));
            hash_join(build, probe, JoinType::Inner, PartitionMode::CollectLeft)
                .build_exec()
                .unwrap()
        };
        let late = |plan: &Arc<dyn ExecutionPlan>| {
            let mut late = HashSet::new();
            started_late(plan, false, &exchanges, 1 << 20, &mut late);
            late
        };
        // A small dimension joined with the probed exchange.
        let dimension = join(&two_columns("d", "z"), &probed);
        // Under the probe side of a join that builds from an exchange, it starts once that
        // exchange's rows are in.
        let above = join(&exchanged, &dimension);
        assert!(late(&above).contains(&node_id(&dimension)));
        assert!(!late(&above).contains(&node_id(&exchanged)));
        // On the build side, or under a join that builds from a small table, it starts at once.
        assert!(!late(&join(&dimension, &exchanged)).contains(&node_id(&dimension)));
        assert!(!late(&join(&two_columns("e", "w"), &dimension)).contains(&node_id(&dimension)));
    }

    #[test]
    fn filter_keys_are_traced_through_joins_and_projections() {
        let (left, right) = (
            hashed(two_columns("a", "x"), 0),
            hashed(two_columns("b", "y"), 0),
        );
        let exchanges = [exchange(1, &left), exchange(2, &right)];
        let join = |join_type| -> Arc<dyn ExecutionPlan> {
            let left = Arc::clone(&left);
            hash_join(
                left,
                Arc::clone(&right),
                join_type,
                PartitionMode::Partitioned,
            )
            .with_projection(Some(vec![3, 0]))
            .build_exec()
            .unwrap()
        };
        let found = |plan: &Arc<dyn ExecutionPlan>, column: usize| {
            let mut found = vec![];
            keyed_exchanges(plan, &column_exprs(plan, &[column]), &exchanges, &mut found);
            found
                .iter()
                .map(|(x, columns)| (x.id, columns.clone()))
                .collect::<Vec<_>>()
        };
        // The inner join's output is (y, a): `a` is the left exchange's first column and, through
        // the join, the right one's; `y` is the right one's second.
        let inner = join(JoinType::Inner);
        assert_eq!(found(&inner, 1), vec![(1, vec![0]), (2, vec![0])]);
        assert_eq!(found(&inner, 0), vec![(2, vec![1])]);
        // An outer join's rows without a match carry their own side's keys, or NULLs, which the
        // join above drops too: its keys are traced into both sides as an inner join's are.
        assert_eq!(
            found(&join(JoinType::Left), 1),
            vec![(1, vec![0]), (2, vec![0])]
        );
        assert_eq!(found(&join(JoinType::Full), 0), vec![(2, vec![1])]);
        // A semi join returns its left columns: a key of them leads into the left side, and
        // through the join's keys into the right one, whose rows only match equal keys.
        let semi = |null_aware| -> Arc<dyn ExecutionPlan> {
            hash_join(
                Arc::clone(&left),
                Arc::clone(&right),
                if null_aware {
                    JoinType::LeftAnti
                } else {
                    JoinType::LeftSemi
                },
                // DataFusion builds null-aware joins with their build side collected only.
                if null_aware {
                    PartitionMode::CollectLeft
                } else {
                    PartitionMode::Partitioned
                },
            )
            .with_null_aware(null_aware)
            .build_exec()
            .unwrap()
        };
        assert_eq!(found(&semi(false), 0), vec![(1, vec![0]), (2, vec![0])]);
        assert_eq!(found(&semi(false), 1), vec![(1, vec![1])]);
        // What a null-aware join (`NOT IN`) returns depends on NULL keys the filter would drop.
        assert!(found(&semi(true), 0).is_empty());
        // Rows pass a union or a repartition unchanged.
        let union: Arc<dyn ExecutionPlan> =
            UnionExec::try_new(vec![Arc::clone(&left), Arc::clone(&left)]).unwrap();
        assert_eq!(found(&union, 0), vec![(1, vec![0]), (1, vec![0])]);
        // An aggregate grouped by the key: its groups come from rows with that key.
        let group =
            PhysicalGroupBy::new_single(vec![(column_exprs(&right, &[0]).remove(0), "b".into())]);
        let aggregate: Arc<dyn ExecutionPlan> = Arc::new(
            AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                group,
                vec![],
                vec![],
                Arc::clone(&right),
                right.schema(),
            )
            .unwrap(),
        );
        assert_eq!(found(&aggregate, 0), vec![(2, vec![0])]);
    }

    /// `input` hashed by `columns` into four partitions.
    fn hashed_by(input: Arc<dyn ExecutionPlan>, columns: &[usize]) -> Arc<dyn ExecutionPlan> {
        let keys = column_exprs(&input, columns);
        Arc::new(RepartitionExec::try_new(input, Partitioning::Hash(keys, 4)).unwrap())
    }

    /// Rows in memory of the Int64 columns `a` and `x`, each 0 to `rows - 1`, whose statistics
    /// count them exactly.
    fn rows_of(a: &str, x: &str, rows: i64) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(a, DataType::Int64, true),
            Field::new(x, DataType::Int64, true),
        ]));
        let values = || Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![values(), values()]).unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// A partitioned inner join of `build` and `probe` on the pairs of their columns `on`, with
    /// the dynamic filter of its probe keys that DataFusion gives such a join, and that filter's
    /// id.
    #[expect(deprecated)]
    fn partitioned_join(
        build: &Arc<dyn ExecutionPlan>,
        probe: &Arc<dyn ExecutionPlan>,
        on: &[(usize, usize)],
    ) -> (Arc<dyn ExecutionPlan>, u64) {
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = on
            .iter()
            .map(|&(b, p)| {
                (
                    column_exprs(build, &[b]).remove(0),
                    column_exprs(probe, &[p]).remove(0),
                )
            })
            .collect();
        let probe_keys = on.iter().map(|(_, key)| Arc::clone(key)).collect();
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(probe_keys, lit(true)));
        let id = PhysicalExpr::expression_id(dynamic.as_ref()).unwrap();
        let join =
            HashJoinExecBuilder::new(Arc::clone(build), Arc::clone(probe), on, JoinType::Inner)
                .with_partition_mode(PartitionMode::Partitioned)
                .build()
                .unwrap()
                .with_dynamic_filter_expr(dynamic)
                .unwrap();
        (Arc::new(join), id)
    }

    /// Producers wait `partitioned_wait_ms` for the filter of a partitioned join of at most
    /// `partitioned_max_rows` build rows; a collected join's settings are the defaults.
    fn partitioned_scans(partitioned_wait_ms: u64, partitioned_max_rows: usize) -> ScanFilters {
        ScanFilters {
            wait_ms: 500,
            max_rows: 1 << 20,
            partitioned_wait_ms,
            partitioned_max_rows,
            inject: true,
        }
    }

    #[test]
    fn producers_wait_for_a_partitioned_joins_filter_only_while_its_build_side_is_small() {
        let build = hashed(rows_of("a", "x", 10), 0);
        let probe = hashed(two_columns("b", "y"), 0);
        let exchanges = [exchange(1, &build), exchange(2, &probe)];
        let (join, dynamic) = partitioned_join(&build, &probe, &[(0, 0)]);
        let planned = |scans| runtime_filters(&join, &exchanges, 0, scans).unwrap();
        // Ten build rows, within the bound: the producers of the probe exchange fill the join's
        // dynamic filter in their scans, by the exchange's hash keys, in parts of every owner.
        let filters = planned(partitioned_scans(100, 10));
        assert_eq!(filters.len(), 1);
        let filter = &filters[0];
        assert_eq!((filter.probe, filter.local), (2, false));
        assert!(filter.key_columns.is_empty());
        assert_eq!(filter.scan_filter, Some(dynamic));
        assert_eq!(filter.scan_wait_ms, 100);
        assert!(filter.waited_for());
        assert!(filter.inject);
        assert!(!filter.summarize);
        // A build side past the bound, or no wait: the writers still apply the filter, and the
        // scans read every row.
        for scans in [partitioned_scans(100, 9), partitioned_scans(0, 10)] {
            let filters = planned(scans);
            assert_eq!(filters.len(), 1, "{scans:?}");
            let filter = &filters[0];
            assert_eq!(filter.scan_filter, None, "{scans:?}");
            assert_eq!(filter.scan_wait_ms, 0, "{scans:?}");
            assert!(!filter.waited_for(), "{scans:?}");
            assert!(!filter.inject, "{scans:?}");
        }
        // The collected join's settings decide nothing for a partitioned join.
        let scans = ScanFilters {
            wait_ms: 0,
            max_rows: 0,
            ..partitioned_scans(100, 10)
        };
        assert_eq!(planned(scans)[0].scan_filter, Some(dynamic));
    }

    #[test]
    fn a_partitioned_joins_filter_needs_the_probe_exchange_hashed_by_its_keys_in_order() {
        // The scans find a row's owner by hashing the join's probe keys as the writer hashes the
        // exchange's: only an exchange hashed by exactly those keys, in that order, takes the
        // filter.
        let build = hashed_by(rows_of("a", "x", 10), &[0, 1]);
        let probes = |probe: &Arc<dyn ExecutionPlan>, on: &[(usize, usize)]| {
            let exchanges = [exchange(1, &build), exchange(2, probe)];
            let (join, _) = partitioned_join(&build, probe, on);
            runtime_filters(&join, &exchanges, 0, partitioned_scans(100, 10))
                .unwrap()
                .iter()
                .map(|filter| filter.probe)
                .collect::<Vec<_>>()
        };
        let by_b_y = hashed_by(two_columns("b", "y"), &[0, 1]);
        // Joined on (a, x) = (b, y), hashed by (b, y).
        assert_eq!(probes(&by_b_y, &[(0, 0), (1, 1)]), [2]);
        // Joined on (x, a) = (y, b): the keys in another order than the exchange hashes them.
        assert!(probes(&by_b_y, &[(1, 1), (0, 0)]).is_empty());
        // Joined on a = b, hashed by y alone, or by (b, y).
        let by_y = hashed_by(two_columns("b", "y"), &[1]);
        assert!(probes(&by_y, &[(0, 0)]).is_empty());
        assert!(probes(&by_b_y, &[(0, 0)]).is_empty());
    }

    /// The filter of a partitioned join with `rows` build rows, on exchange 1 of `probe_rows`
    /// rows of at least `row_bytes` each, as four workers that each produce the exchange size it
    /// within `max_bytes`.
    fn sized(
        rows: Precision<usize>,
        (probe_rows, row_bytes): (usize, usize),
        max_bytes: usize,
    ) -> Option<usize> {
        let mut filters = vec![PlannedFilter {
            stage: 0,
            join: 0,
            probe: 1,
            filter: 0,
            local: false,
            key_columns: vec![],
            rows,
            probe_rows: Some(probe_rows),
            probe_row_bytes: row_bytes,
            max_keys: 0,
            scan_filter: None,
            scan_wait_ms: 0,
            summarize: false,
            inject: false,
        }];
        let producers = BTreeMap::from([(1, vec![0, 1, 2, 3])]);
        size_filters(&mut filters, &producers, 4, max_bytes, "q");
        filters.first().map(|filter| filter.max_keys)
    }

    #[test]
    fn a_large_build_side_has_a_filter_that_its_producers_hold() {
        let max_bytes = DistributedOptions::default().runtime_filter_max_size;
        // A build side of 205M rows on four workers, about 51M keys per owner, beside a probe side
        // estimated at 824M rows of a date, two 64-bit integers and a string.
        let probe_schema = Schema::new(vec![
            Field::new("day", DataType::Date32, true),
            Field::new("left_id", DataType::Int64, true),
            Field::new("right_id", DataType::Int64, true),
            Field::new("label", DataType::Utf8, true),
        ]);
        let probe = (824_000_000, min_row_bytes(&Arc::new(probe_schema)));
        assert_eq!(probe.1, 24);
        let rows = 205_000_000;
        let max_keys = sized(Precision::Inexact(rows), probe, max_bytes).unwrap();
        assert!(max_keys >= rows.div_ceil(4), "{max_keys} keys per owner");
        // A producer holds the parts of all four owners within the budget.
        assert!(4 * max_keys * BITS_PER_KEY <= max_bytes * 8);
        // Bounded by a byte per probe row, or by 64 MiB a producer, a part holds fewer keys than
        // its owner reads, and the owners give the filter up.
        let by_rows = sized(Precision::Inexact(rows), (probe.0, 1), max_bytes).unwrap();
        assert_eq!(by_rows, 41_200_000);
        let max_keys = sized(Precision::Inexact(rows), probe, 64 << 20).unwrap();
        assert_eq!(max_keys, 13_421_772);
        // A build side known to hold more keys than the parts can is planned without a filter.
        let past = 4 * max_filter_keys(4, max_bytes) + 4;
        assert_eq!(sized(Precision::Exact(past), probe, max_bytes), None);
        // Nor is one whose parts would cost more traffic than the probe rows they drop.
        assert_eq!(sized(Precision::Exact(1_000), (1_000, 8), max_bytes), None);
        assert_eq!(
            sized(Precision::Exact(1_000), (1_000_000, 8), max_bytes),
            Some(50_000)
        );
        assert_eq!(
            sized(Precision::Exact(1_000), (1_000_000, 80), max_bytes),
            Some(500_000)
        );
    }
}
