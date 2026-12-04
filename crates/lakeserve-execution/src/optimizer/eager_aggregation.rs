//! Pushes a partial aggregation below an inner join (eager aggregation, Yan and Larson 1995).
//!
//! ```text
//! Aggregate(G, [sum(f.x)])                      Projection(G, cast(sum(p)))
//!   Join(f.k = d.k)                       =>      Aggregate(G, [sum(p)])
//!     f                                             Join(f.k = d.k)
//!     d                                               Aggregate([f.k, G ∩ f], [sum(f.x) AS p])
//!                                                       f
//!                                                     d
//! ```
//!
//! Exact for SUM, COUNT, MIN and MAX over columns of one join side; expression arguments stay
//! above the join, where they see only joined rows. Under an inner join, applied only when
//! statistics show each partition shrinking at least [`MIN_REDUCTION`]-fold, into fewer groups
//! than make DataFusion's partial aggregation give up: the aggregate above still sees every
//! joined row of a group the join does not drop.
//!
//! Under an outer join, the aggregated side must be the one the join pads with nulls, as orders
//! in `customer LEFT JOIN orders` counting each customer's orders. Where the preserved side
//! holds as many rows as there are groups, most rows of the padded side find a match and reach
//! the aggregate above, so the pre-aggregation moves its work below the join rather than adding
//! to it, and the join matches groups instead of rows: it applies when the side shrinks
//! [`MIN_REDUCTION`]-fold, however many groups remain. A padded row's partial aggregates are
//! null, as the aggregates of its columns are, and a count of none is restored as 0; a count of
//! a literal, which counts padded rows, is not pushed.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result, Statistics};
use datafusion::config::ConfigOptions;
use datafusion::datasource::source_as_provider;
use datafusion::functions::expr_fn::coalesce;
use datafusion::functions_aggregate::count::Count;
use datafusion::functions_aggregate::min_max::{Max, Min};
use datafusion::functions_aggregate::sum::Sum;
use datafusion::logical_expr::expr::{AggregateFunction, AggregateFunctionParams};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    Aggregate, Expr, Join, JoinType, LogicalPlan, Operator, Projection, TableSource, cast, lit,
};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};
use lakeserve_iceberg::IcebergTableSource;

use crate::options::LakeserveOptions;

mod fact_joins;
mod join_extrema;

/// The pre-aggregation must reduce each partition of its input at least this many times.
const MIN_REDUCTION: u64 = 10;
/// The share of the groups at which DataFusion's partial aggregation gives up that the
/// pre-aggregation may make, a margin for estimated distinct counts.
const GROUPS_MARGIN: f64 = 0.625;
/// Inputs smaller than this are not worth rewriting.
const MIN_ROWS: u64 = 1_000_000;
/// The share of a table's rows taken to pass its filters, which statistics do not tell.
const FILTERED_SHARE: u64 = 10;

/// Pre-aggregates the fact side of an inner join under an aggregate where statistics show it pays.
#[derive(Debug, Default)]
pub struct EagerAggregation;

impl OptimizerRule for EagerAggregation {
    fn name(&self) -> &str {
        "eager_aggregation"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            return Ok(Transformed::no(plan));
        };
        let options = config.options();
        if !LakeserveOptions::of(&options)?
            .optimizer
            .enable_eager_aggregation
        {
            return Ok(Transformed::no(plan));
        }
        let bounds = Bounds::new(&options);
        let rewritten = match rewrite_aggregate(aggregate, &bounds)? {
            Some(rewritten) => Some(rewritten),
            None => match join_extrema::rewrite(aggregate, &bounds)? {
                Some(rewritten) => Some(rewritten),
                None => fact_joins::rewrite(aggregate)?,
            },
        };
        match rewritten {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// How each aggregate is split into a partial and a final step.
#[derive(Clone, Copy)]
enum Split {
    /// SUM(x) then SUM; MIN then MIN; MAX then MAX.
    Same,
    /// COUNT(x) then SUM, with 0 for no input.
    CountThenSum,
}

/// What a pre-aggregation must achieve to pay.
struct Bounds {
    partitions: u64,
    max_groups: u64,
}

impl Bounds {
    fn new(options: &ConfigOptions) -> Self {
        let execution = &options.execution;
        // A partition's partial aggregation passes rows on unaggregated once more than this
        // share of its first rows start groups.
        let gives_up = execution.skip_partial_aggregation_probe_rows_threshold as f64
            * execution.skip_partial_aggregation_probe_ratio_threshold;
        Self {
            partitions: (execution.target_partitions as u64).max(1),
            max_groups: (gives_up * GROUPS_MARGIN) as u64,
        }
    }
}

/// An aggregate that splits into a partial and a final step, with its output field.
struct Pushable<'a> {
    func: &'a AggregateFunction,
    split: Split,
    output_name: String,
    output_type: DataType,
}

/// `aggregate` with its aggregates computed in part below its join, if that is exact and pays.
fn rewrite_aggregate(aggregate: &Aggregate, bounds: &Bounds) -> Result<Option<LogicalPlan>> {
    let Some(join) = join_input(aggregate) else {
        return Ok(None);
    };
    let outer = match join.join_type {
        JoinType::Inner => false,
        JoinType::Left | JoinType::Right => true,
        _ => return Ok(None),
    };
    if join.filter.is_some() || join.null_aware {
        return Ok(None);
    }
    let Some(groups) = column_groups(aggregate) else {
        return Ok(None);
    };
    let Some(pushable) = pushable_aggregates(aggregate, &|arg| {
        matches!(arg, Expr::Column(_) | Expr::Literal(..))
    }) else {
        return Ok(None);
    };
    let Some(side) = aggregated_side(join, &pushable) else {
        return Ok(None);
    };
    if outer && !(side.padded_by(join.join_type) && only_columns_aggregated(&pushable)) {
        return Ok(None);
    }
    let Some(fact_groups) = pre_aggregation_groups(join, side, &groups) else {
        return Ok(None);
    };
    // Without keys the pre-aggregation would be global, a row even for no input.
    if fact_groups.is_empty() {
        return Ok(None);
    }
    let preserved = outer.then(|| side.other().input(join).as_ref());
    if !reduces_enough(side.input(join), &fact_groups, bounds, preserved) {
        return Ok(None);
    }
    let partial_names = (0..pushable.len())
        .map(|i| format!("__eager_partial_{i}"))
        .collect::<Vec<_>>();
    let joined = pre_aggregated_join(join, side, fact_groups, &pushable, &partial_names)?;
    let final_names = (0..pushable.len())
        .map(|i| format!("__eager_final_{i}"))
        .collect::<Vec<_>>();
    let aggregated = final_aggregate(joined, &groups, &pushable, &partial_names, &final_names)?;
    let projection = restore_output(aggregated, groups, &pushable, &final_names)?;
    // Keep the rewrite only if it reproduces the original schema exactly.
    if !projection
        .schema()
        .has_equivalent_names_and_types(&aggregate.schema)
        .is_ok()
    {
        return Ok(None);
    }
    Ok(Some(projection))
}

/// The join under `aggregate`, possibly under a projection that only selects columns.
fn join_input(aggregate: &Aggregate) -> Option<&Join> {
    match aggregate.input.as_ref() {
        LogicalPlan::Join(join) => Some(join),
        LogicalPlan::Projection(Projection { expr, input, .. })
            if expr.iter().all(|e| matches!(e, Expr::Column(_))) =>
        {
            match input.as_ref() {
                LogicalPlan::Join(join) => Some(join),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The group columns of `aggregate`, if it groups by columns only.
fn column_groups(aggregate: &Aggregate) -> Option<Vec<Column>> {
    aggregate
        .group_expr
        .iter()
        .map(|e| match e {
            Expr::Column(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

/// The side of `join` that every argument of the aggregates comes from, if they have one.
fn aggregated_side(join: &Join, pushable: &[Pushable<'_>]) -> Option<Side> {
    let left_schema = join.left.schema();
    let right_schema = join.right.schema();
    let mut side = None;
    for p in pushable {
        for arg in &p.func.params.args {
            for column in arg.column_refs() {
                let this = if left_schema.has_column(column) {
                    Side::Left
                } else if right_schema.has_column(column) {
                    Side::Right
                } else {
                    return None;
                };
                if side.replace(this).is_some_and(|previous| previous != this) {
                    return None;
                }
            }
        }
    }
    side
}

/// The columns the pre-aggregation of `side` groups by: its join keys, then the group columns
/// it holds.
fn pre_aggregation_groups(join: &Join, side: Side, groups: &[Column]) -> Option<Vec<Column>> {
    let schema = side.input(join).schema();
    let mut fact_groups = Vec::new();
    for (left, right) in &join.on {
        let key = match side {
            Side::Left => left,
            Side::Right => right,
        };
        let Expr::Column(key) = key else {
            return None;
        };
        if !fact_groups.contains(key) {
            fact_groups.push(key.clone());
        }
    }
    for group in groups {
        if schema.has_column(group) && !fact_groups.contains(group) {
            fact_groups.push(group.clone());
        }
    }
    Some(fact_groups)
}

/// `join` with its `side` input aggregated by `groups` into the partial aggregates, named
/// `partial_names`.
fn pre_aggregated_join(
    join: &Join,
    side: Side,
    groups: Vec<Column>,
    pushable: &[Pushable<'_>],
    partial_names: &[String],
) -> Result<LogicalPlan> {
    let partial_aggregates = pushable
        .iter()
        .zip(partial_names)
        .map(|(p, name)| Expr::AggregateFunction(p.func.clone()).alias(name))
        .collect();
    let pre_aggregated = LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::clone(side.input(join)),
        groups.into_iter().map(Expr::Column).collect(),
        partial_aggregates,
    )?);
    let (left, right) = match side {
        Side::Left => (Arc::new(pre_aggregated), Arc::clone(&join.right)),
        Side::Right => (Arc::clone(&join.left), Arc::new(pre_aggregated)),
    };
    Ok(LogicalPlan::Join(Join::try_new(
        left,
        right,
        join.on.clone(),
        None,
        join.join_type,
        join.join_constraint,
        join.null_equality,
        false,
    )?))
}

/// Whether every aggregate argument is a column, so that a row an outer join pads with nulls
/// adds nothing to the aggregates.
fn only_columns_aggregated(pushable: &[Pushable<'_>]) -> bool {
    pushable.iter().all(|p| {
        p.func
            .params
            .args
            .iter()
            .all(|arg| matches!(arg, Expr::Column(_)))
    })
}

/// The aggregation of the partial aggregates of `joined`, named `partial_names`, by `groups` into
/// the final ones, named `final_names`.
fn final_aggregate(
    joined: LogicalPlan,
    groups: &[Column],
    pushable: &[Pushable<'_>],
    partial_names: &[String],
    final_names: &[String],
) -> Result<LogicalPlan> {
    let mut final_aggregates = Vec::with_capacity(pushable.len());
    for ((p, partial), name) in pushable.iter().zip(partial_names).zip(final_names) {
        let func = match p.split {
            Split::Same => Arc::clone(&p.func.func),
            Split::CountThenSum => datafusion::functions_aggregate::sum::sum_udaf(),
        };
        let partial = Expr::Column(Column::from_name(partial.clone()));
        final_aggregates.push(
            Expr::AggregateFunction(AggregateFunction::new_udf(
                func,
                vec![partial],
                false,
                None,
                vec![],
                None,
            ))
            .alias(name),
        );
    }
    Ok(LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::new(joined),
        groups.iter().cloned().map(Expr::Column).collect(),
        final_aggregates,
    )?))
}

/// The original output over `aggregated`: the group columns, then each aggregate, named
/// `final_names` there, with its type and name.
fn restore_output(
    aggregated: LogicalPlan,
    groups: Vec<Column>,
    pushable: &[Pushable<'_>],
    final_names: &[String],
) -> Result<LogicalPlan> {
    let mut output = groups.into_iter().map(Expr::Column).collect::<Vec<_>>();
    for (p, name) in pushable.iter().zip(final_names) {
        let value = Expr::Column(Column::from_name(name.clone()));
        let value = match p.split {
            Split::Same => value,
            Split::CountThenSum => coalesce(vec![value, lit(0i64)]),
        };
        output.push(cast(value, p.output_type.clone()).alias(p.output_name.clone()));
    }
    Ok(LogicalPlan::Projection(Projection::try_new(
        output,
        Arc::new(aggregated),
    )?))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

impl Side {
    /// The input of `join` on this side.
    fn input(self, join: &Join) -> &Arc<LogicalPlan> {
        match self {
            Side::Left => &join.left,
            Side::Right => &join.right,
        }
    }

    fn other(self) -> Self {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }

    /// Whether a join of `join_type` pads this side with nulls where the other has no match.
    fn padded_by(self, join_type: JoinType) -> bool {
        matches!(
            (self, join_type),
            (Side::Right, JoinType::Left) | (Side::Left, JoinType::Right)
        )
    }
}

/// The aggregates of `aggregate`, if every one can be split into a partial and a final step and
/// `pushable_arg` accepts each of its arguments.
fn pushable_aggregates<'a>(
    aggregate: &'a Aggregate,
    pushable_arg: &dyn Fn(&Expr) -> bool,
) -> Option<Vec<Pushable<'a>>> {
    let fields = aggregate.schema.fields();
    let offset = aggregate.group_expr.len();
    let mut pushable = Vec::with_capacity(aggregate.aggr_expr.len());
    for (i, expr) in aggregate.aggr_expr.iter().enumerate() {
        let func = match expr {
            Expr::AggregateFunction(f) => f,
            Expr::Alias(alias) => match alias.expr.as_ref() {
                Expr::AggregateFunction(f) => f,
                _ => return None,
            },
            _ => return None,
        };
        let AggregateFunctionParams {
            distinct,
            filter,
            order_by,
            ..
        } = &func.params;
        if *distinct || filter.is_some() || !order_by.is_empty() {
            return None;
        }
        if !func.params.args.iter().all(pushable_arg) {
            return None;
        }
        let udaf = func.func.inner();
        let split = if udaf.is::<Sum>() || udaf.is::<Min>() || udaf.is::<Max>() {
            Split::Same
        } else if udaf.is::<Count>() {
            Split::CountThenSum
        } else {
            return None;
        };
        let field = fields.get(offset + i)?;
        pushable.push(Pushable {
            func,
            split,
            output_name: field.name().clone(),
            output_type: field.data_type().clone(),
        });
    }
    Some(pushable)
}

/// Whether grouping `plan` by `columns` shrinks it enough, by the statistics of the table it
/// reads: see [`pays`] and, for the padded side of an outer join whose other input is
/// `preserved`, [`pays_padded`].
fn reduces_enough(
    plan: &LogicalPlan,
    columns: &[Column],
    bounds: &Bounds,
    preserved: Option<&LogicalPlan>,
) -> bool {
    let Some(Scan {
        statistics,
        columns: table_columns,
        filters,
    }) = table_scan(plan)
    else {
        log::trace!("eager aggregation: the input is not a scan of a table with statistics");
        return false;
    };
    let Some(&rows) = statistics.num_rows.get_value() else {
        log::trace!("eager aggregation: no row count");
        return false;
    };
    let mut groups: u64 = 1;
    for column in columns {
        let Some(&index) = table_columns.get(&column.name) else {
            log::trace!("eager aggregation: {column} does not come from a table column");
            return false;
        };
        let Some(&ndv) = statistics.column_statistics[index]
            .distinct_count
            .get_value()
        else {
            log::trace!("eager aggregation: no distinct count for {column}");
            return false;
        };
        groups = groups.saturating_mul((ndv as u64).max(1));
    }
    log::trace!(
        "eager aggregation: {groups} groups from {rows} rows ({} filters)",
        filters.len()
    );
    let Some(preserved) = preserved else {
        return pays(rows as u64, !filters.is_empty(), groups, bounds);
    };
    let Some(preserved_rows) = table_scan(preserved).and_then(|scan| scan.rows()) else {
        log::trace!("eager aggregation: the preserved side is not a scan with a row count");
        return false;
    };
    pays_padded(kept_rows(rows as u64, &filters), groups, preserved_rows)
}

/// Whether pre-aggregating the `rows` rows of an outer join's padded side into `groups` groups
/// pays, when the side the join preserves has `preserved_rows` rows: the input is large, shrinks
/// at least [`MIN_REDUCTION`]-fold, and has a row to meet on the preserved side for most groups.
fn pays_padded(rows: u64, groups: u64, preserved_rows: u64) -> bool {
    rows >= MIN_ROWS && groups.saturating_mul(MIN_REDUCTION) <= rows && preserved_rows >= groups
}

/// The rows of `rows` that `filters` are taken to keep: a tenth for each condition, but all
/// except a tenth for one that rejects what a condition matches, as `NOT LIKE` and `<>` do.
fn kept_rows(rows: u64, filters: &[Expr]) -> u64 {
    let matched = 1.0 / FILTERED_SHARE as f64;
    // A condition a scan holds and a filter above it repeats counts once.
    let mut conditions = Vec::new();
    for condition in filters.iter().flat_map(|filter| split_conjunction(filter)) {
        if !conditions.contains(&condition) {
            conditions.push(condition);
        }
    }
    let share = conditions
        .iter()
        .map(|condition| match condition {
            Expr::Not(_) | Expr::IsNotNull(_) => 1.0 - matched,
            Expr::Like(like) | Expr::SimilarTo(like) if like.negated => 1.0 - matched,
            Expr::BinaryExpr(binary) if binary.op == Operator::NotEq => 1.0 - matched,
            _ => matched,
        })
        .product::<f64>();
    (rows as f64 * share) as u64
}

/// Whether pre-aggregating `rows` rows, a share of them if `filtered`, into `groups` groups pays:
/// the input is large, the groups few, and each partition shrinks at least
/// [`MIN_REDUCTION`]-fold.
fn pays(rows: u64, filtered: bool, groups: u64, bounds: &Bounds) -> bool {
    let rows = if filtered {
        rows / FILTERED_SHARE
    } else {
        rows
    };
    rows >= MIN_ROWS
        && groups <= bounds.max_groups
        && groups.saturating_mul(MIN_REDUCTION) <= rows / bounds.partitions
}

/// The statistics of a table, under a chain of aliases, projections of columns and filters.
struct Scan {
    statistics: Statistics,
    /// The index in `statistics` of the table column each output column comes from, by name.
    columns: HashMap<String, usize>,
    /// The conditions that filter rows on the way.
    filters: Vec<Expr>,
}

impl Scan {
    /// The rows its filters are taken to keep of the table's: see [`kept_rows`].
    fn rows(&self) -> Option<u64> {
        let rows = *self.statistics.num_rows.get_value()? as u64;
        Some(kept_rows(rows, &self.filters))
    }
}

/// The statistics of the table that `source` reads, by the columns of its schema.
fn source_statistics(source: &Arc<dyn TableSource>) -> Option<Statistics> {
    if let Some(iceberg) = source.downcast_ref::<IcebergTableSource>() {
        return Some(iceberg.statistics());
    }
    source_as_provider(source).ok()?.statistics()
}

fn table_scan(plan: &LogicalPlan) -> Option<Scan> {
    match plan {
        LogicalPlan::SubqueryAlias(alias) => table_scan(&alias.input),
        LogicalPlan::Filter(filter) => {
            let mut scan = table_scan(&filter.input)?;
            scan.filters.push(filter.predicate.clone());
            Some(scan)
        }
        LogicalPlan::Projection(projection) => {
            let Scan {
                statistics,
                columns: inner,
                filters,
            } = table_scan(&projection.input)?;
            let mut columns = HashMap::new();
            for (expr, field) in projection.expr.iter().zip(projection.schema.fields()) {
                let source_column = match expr {
                    Expr::Column(c) => c,
                    Expr::Alias(alias) => match alias.expr.as_ref() {
                        Expr::Column(c) => c,
                        _ => continue,
                    },
                    _ => continue,
                };
                if let Some(&index) = inner.get(&source_column.name) {
                    columns.insert(field.name().clone(), index);
                }
            }
            Some(Scan {
                statistics,
                columns,
                filters,
            })
        }
        LogicalPlan::TableScan(scan) => {
            let statistics = source_statistics(&scan.source)?;
            let schema = scan.source.schema();
            let columns = scan
                .projected_schema
                .fields()
                .iter()
                .filter_map(|f| Some((f.name().clone(), schema.index_of(f.name()).ok()?)))
                .filter(|(_, index)| *index < statistics.column_statistics.len())
                .collect();
            Some(Scan {
                statistics,
                columns,
                filters: scan.filters.clone(),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::functions_aggregate::expr_fn::{count, sum};
    use datafusion::logical_expr::col;

    use super::*;

    fn aggregate(aggregates: Vec<Expr>) -> Aggregate {
        let schema = Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]);
        let plan =
            datafusion::logical_expr::logical_plan::builder::table_scan(Some("t"), &schema, None)
                .unwrap()
                .aggregate(vec![col("k")], aggregates)
                .unwrap()
                .build()
                .unwrap();
        match plan {
            LogicalPlan::Aggregate(aggregate) => aggregate,
            _ => unreachable!(),
        }
    }

    #[test]
    fn only_aggregates_of_columns_are_pushed() {
        let columns = |arg: &Expr| matches!(arg, Expr::Column(_) | Expr::Literal(..));
        assert!(
            pushable_aggregates(&aggregate(vec![sum(col("a")), count(lit(1))]), &columns).is_some()
        );
        // Below the join, `a / b` would be evaluated on rows the join drops.
        assert!(
            pushable_aggregates(&aggregate(vec![sum(col("a") / col("b"))]), &columns).is_none()
        );
    }

    #[test]
    fn pre_aggregation_pays_for_few_groups_per_partition() {
        let bounds = |partitions| Bounds {
            partitions,
            max_groups: Bounds::new(&ConfigOptions::default()).max_groups,
        };
        // 50 billion rows into 100 customers, in 32 partitions.
        assert!(pays(50_000_000_000, false, 100, &bounds(32)));
        // Too small an input.
        assert!(!pays(500_000, false, 10, &bounds(1)));
        // 1 billion rows into 10 million customers: within 10-fold over the table, but each
        // of 16 partitions keeps most of its rows, and the partial aggregation would give up.
        assert!(!pays(1_000_000_000, false, 10_000_000, &bounds(16)));
        // 1 billion rows into 40,000 groups, in 16 partitions: 62.5 million rows each.
        assert!(pays(1_000_000_000, false, 40_000, &bounds(16)));
        // A filter is taken to keep a tenth of the rows.
        assert!(pays(30_000_000, false, 50_000, &bounds(16)));
        assert!(!pays(30_000_000, true, 50_000, &bounds(16)));
        // Past the groups that make the partial aggregation give up, less a margin.
        assert!(!pays(50_000_000_000, false, 50_001, &bounds(16)));
    }

    #[test]
    fn the_padded_side_of_an_outer_join_pre_aggregates_into_many_groups() {
        // 150 million orders of 10 million of 15 million customers.
        assert!(pays_padded(150_000_000, 10_000_000, 15_000_000));
        assert!(!pays_padded(150_000_000, 20_000_000, 30_000_000));
        assert!(!pays_padded(500_000, 10, 10));
        // Few customers kept: the join would drop most orders before aggregating them.
        assert!(!pays_padded(150_000_000, 10_000_000, 1_500_000));
        // A condition is taken to keep a tenth of the rows, its negation all but a tenth.
        let comment = col("comment");
        assert_eq!(
            kept_rows(1000, &[comment.clone().like(lit("%special%"))]),
            100
        );
        assert_eq!(
            kept_rows(1000, &[comment.clone().not_like(lit("%special%"))]),
            900
        );
        let both = comment
            .clone()
            .not_like(lit("%a%"))
            .and(col("k").gt(lit(1)));
        assert_eq!(kept_rows(1000, std::slice::from_ref(&both)), 90);
        assert_eq!(kept_rows(1000, &[both.clone(), both]), 90);
        assert!(Side::Right.padded_by(JoinType::Left));
        assert!(Side::Left.padded_by(JoinType::Right));
        assert!(!Side::Left.padded_by(JoinType::Left));
        assert!(!Side::Right.padded_by(JoinType::Inner));
        // A count of a literal counts the rows the join pads.
        let literal = aggregate(vec![count(lit(1))]);
        assert!(!only_columns_aggregated(
            &pushable_aggregates(&literal, &|_| true).unwrap()
        ));
        let columns = aggregate(vec![count(col("a")), sum(col("b"))]);
        assert!(only_columns_aggregated(
            &pushable_aggregates(&columns, &|_| true).unwrap()
        ));
    }
}
