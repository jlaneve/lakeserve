//! The plan shape that ranked-distinct pruning matches, and its cost gates.
//!
//! The shape is `ROW_NUMBER() OVER (PARTITION BY p ORDER BY n DESC [, rows DESC], i) <= K`, as
//! planned with window group limits below and above its exchange, over a two-phase aggregate
//! `GROUP BY p, i` of `COUNT(DISTINCT u) AS n` and optionally `COUNT(*) AS rows`. The input is
//! a Parquet scan, or a semi join of one on `p` alone, with text `p` and `i` and an integer `u`.
//! The ordering ends at the complete grouping key, so the top K of each `p` is deterministic.
//!
//! The passes read the scan without the semi join, which keeps or drops whole values of `p`
//! and is applied to the exact pass's result instead. The scan must have no limit and only fixed
//! predicates besides that join's own dynamic filter. The pruning reads the scan before the
//! aggregate would, so it is tried only on a large table with few values of `p`, many values
//! of `i` and a small K; see the constants below.

use std::sync::Arc;

use datafusion::common::tree_node::TreeNode;
use datafusion::common::utils::expr::COUNT_STAR_EXPANSION;
use datafusion::common::{JoinType, ScalarValue};
use datafusion::datasource::physical_plan::FileSource;
use datafusion::datasource::source::DataSourceExec;
use datafusion::functions_aggregate::count::Count;
use datafusion::functions_window::row_number::RowNumber;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, Literal,
};
use datafusion::physical_expr::window::StandardWindowExpr;
use datafusion::physical_expr::{PhysicalExpr, split_conjunction};
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowUDFExpr};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};
use lakeserve_common_datafusion::scan::{parquet_scan, scan_table};
use lakeserve_execution::window_group_limit::{Placement, Ranked, WindowGroupLimitExec};

use crate::planner::{scan_bytes_of, strip_orphaned_dynamic_filters};

type Plan = Arc<dyn ExecutionPlan>;
type Expr = Arc<dyn PhysicalExpr>;

/// The largest K for which the pruning is tried. A cost threshold.
const MAX_RANK: usize = 16;
/// The fewest table rows, as the snapshot summary counts them, for which the pruning is tried.
/// A cost threshold.
const MIN_TABLE_ROWS: u64 = 100_000_000;
/// The fewest bytes the scan reads for which the pruning is tried. A cost threshold.
const MIN_SCAN_BYTES: u64 = 256 << 20;
/// The most values of `p`, as the table's statistics count them: the first pass keeps one
/// sketch per value, and falls back past this many.
const MAX_PARTITIONS: usize = super::sketch::MAX_GROUPS;
/// The fewest values of `i`, as the table's statistics count them, for which the pruning is
/// tried. A cost threshold.
const MIN_ITEMS: usize = 4096;

pub(super) struct RankedDistinct {
    pub(super) probe: Plan,
    pub(super) final_aggregate: Plan,
    pub(super) partial_input: Plan,
    pub(super) partition_col: usize,
    pub(super) item_col: usize,
    pub(super) final_partition: usize,
    pub(super) final_distinct: usize,
    pub(super) final_row_count: Option<usize>,
    pub(super) limit: usize,
}

fn column(expr: &Expr) -> Option<usize> {
    Some(expr.downcast_ref::<Column>()?.index())
}

fn lower_cut(plan: &Plan) -> Option<&Plan> {
    let filter = plan.downcast_ref::<FilterExec>()?;
    let window = filter.input().downcast_ref::<BoundedWindowAggExec>()?;
    let [expr] = window.window_expr() else {
        return None;
    };
    let standard = expr.as_any().downcast_ref::<StandardWindowExpr>()?;
    let function = standard.get_standard_func_expr();
    let udf = function.as_any().downcast_ref::<WindowUDFExpr>()?;
    if !udf.fun().inner().is::<RowNumber>() {
        return None;
    }
    let sort = window.input().downcast_ref::<SortExec>()?;
    let upper = sort.input().downcast_ref::<WindowGroupLimitExec>()?;
    let exchange = upper.input().downcast_ref::<RepartitionExec>()?;
    let partial = exchange.input().downcast_ref::<WindowGroupLimitExec>()?;
    let predicate = filter.predicate().downcast_ref::<BinaryExpr>()?;
    let literal = predicate.right().downcast_ref::<Literal>()?.value();
    let k = match literal {
        ScalarValue::UInt64(Some(k)) => usize::try_from(*k).ok()?,
        ScalarValue::Int64(Some(k)) => usize::try_from(*k).ok()?,
        ScalarValue::Int32(Some(k)) => usize::try_from(*k).ok()?,
        _ => return None,
    };
    let Partitioning::Hash(exchange_keys, _) = exchange.partitioning() else {
        return None;
    };
    (*predicate.op() == Operator::LtEq
        && column(predicate.left())? == window.input().schema().fields().len()
        && (1..=MAX_RANK).contains(&k)
        && sort.fetch().is_none()
        && upper.placement() == Placement::BelowSort
        && partial.placement() == Placement::BelowExchange
        && upper.ranked() == Ranked::Rows
        && partial.ranked() == Ranked::Rows
        && upper.limit() == k
        && partial.limit() == k
        && upper.partition_by() == partial.partition_by()
        && upper.order_by() == partial.order_by()
        && expr.partition_by() == partial.partition_by()
        && expr.order_by() == partial.order_by().as_ref()
        && exchange_keys.as_slice() == partial.partition_by())
    .then_some(exchange.input())
}

fn distinct_arg(
    aggregate: &AggregateExec,
    mode: AggregateMode,
    distinct_field: usize,
    row_count_field: Option<usize>,
) -> Option<usize> {
    let functions = aggregate.aggr_expr();
    if functions.len() != 1 + usize::from(row_count_field.is_some())
        || aggregate.mode() != &mode
        || aggregate.limit_options().is_some()
        || !aggregate.group_expr().is_single()
        || aggregate.group_expr().expr().len() != 2
        || aggregate.filter_expr().iter().any(Option::is_some)
        || !functions
            .iter()
            .all(|f| f.fun().inner().is::<Count>() && f.order_bys().is_empty())
    {
        return None;
    }
    if let Some(field) = row_count_field {
        let rows = functions.get(field.checked_sub(2)?)?;
        let args = rows.expressions();
        let [arg] = args.as_slice() else { return None };
        if rows.is_distinct() || arg.downcast_ref::<Literal>()?.value() != &COUNT_STAR_EXPANSION {
            return None;
        }
    }
    let distinct = functions.get(distinct_field.checked_sub(2)?)?;
    let args = distinct.expressions();
    let [arg] = args.as_slice() else { return None };
    distinct.is_distinct().then(|| column(arg))?
}

/// Only remove an accelerator owned by this semijoin. Removing a filter supplied by a
/// different ancestor could raise a group's candidate counts above their true values.
fn probe_for_passes(
    original: &Plan,
    join: Option<&HashJoinExec>,
    partition: usize,
    item: usize,
) -> Option<Plan> {
    let (scan, source) = parquet_scan(original)?;
    let table = scan_table(scan)?;
    if scan.limit.is_some() || table.rows? < MIN_TABLE_ROWS || scan_bytes_of(scan) < MIN_SCAN_BYTES
    {
        return None;
    }
    let projection = scan.file_source.projection()?;
    let columns = projection
        .expr_iter()
        .map(|expr| column(&expr))
        .collect::<Option<Vec<_>>>()?;
    let stats = scan.statistics();
    let distinct = |i: usize| {
        stats
            .column_statistics
            .get(*columns.get(i)?)?
            .distinct_count
            .get_value()
            .copied()
    };
    if distinct(partition).is_some_and(|n| n > MAX_PARTITIONS)
        || distinct(item).is_some_and(|n| n < MIN_ITEMS)
    {
        return None;
    }
    let ids = join
        .map(ExecutionPlan::dynamic_expressions_produced)
        .unwrap_or_default();
    if let Some(predicate) = source.filter() {
        for conjunct in split_conjunction(&predicate) {
            if conjunct.is::<DynamicFilterPhysicalExpr>()
                && matches!(conjunct.children().as_slice(), [key] if column(key) == columns.get(partition).copied())
                && conjunct
                    .expression_id()
                    .is_some_and(|id| ids.iter().any(|f| f.expression_id() == Some(id)))
            {
                continue;
            }
            if !fixed_predicate(conjunct) {
                return None;
            }
        }
    }
    // Each preparatory pass needs a new file queue, even when instrumentation
    // wraps the reader. Rebuild the reader from the same pinned configuration.
    strip_orphaned_dynamic_filters(DataSourceExec::from_data_source(scan.clone())).ok()
}

fn fixed_predicate(expr: &Expr) -> bool {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        matches!(
            binary.op(),
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
                | Operator::And
                | Operator::Or
        ) && fixed_predicate(binary.left())
            && fixed_predicate(binary.right())
    } else {
        expr.is::<Column>() || expr.is::<Literal>()
    }
}

pub(super) fn match_shape(plan: &Plan) -> Option<RankedDistinct> {
    let partial_limit = lower_cut(plan)?;
    let cut = partial_limit.downcast_ref::<WindowGroupLimitExec>()?;
    let [partition] = cut.partition_by() else {
        return None;
    };
    let (count, rows, item) = match cut.order_by().as_ref() {
        [count, item] => (count, None, item),
        [count, rows, item] if rows.options.descending => (count, Some(rows), item),
        _ => return None,
    };
    if !count.options.descending || item.options.descending {
        return None;
    }
    let mut output: Vec<usize> = (0..3 + usize::from(rows.is_some())).collect();
    let mut final_aggregate = cut.input();
    while let Some(projection) = final_aggregate.downcast_ref::<ProjectionExec>() {
        if projection.expr().len() != output.len() {
            return None;
        }
        for index in &mut output {
            *index = column(&projection.expr().get(*index)?.expr)?;
        }
        final_aggregate = projection.input();
    }
    let final_field = |expr: &Expr| output.get(column(expr)?).copied();
    let final_partition = final_field(partition)?;
    let final_item = final_field(&item.expr)?;
    if !matches!((final_partition, final_item), (0, 1) | (1, 0)) {
        return None;
    }
    let final_distinct = final_field(&count.expr)?;
    let row_count = match rows {
        Some(rows) => Some(final_field(&rows.expr)?),
        None => None,
    };
    match_aggregate(
        final_aggregate,
        final_partition,
        final_distinct,
        row_count,
        cut.limit(),
    )
}

pub(super) fn match_aggregate(
    final_aggregate: &Plan,
    final_partition: usize,
    final_distinct: usize,
    row_count: Option<usize>,
    limit: usize,
) -> Option<RankedDistinct> {
    if final_aggregate.output_ordering().is_some() {
        return None;
    }
    let final_group = final_aggregate.downcast_ref::<AggregateExec>()?;
    let final_arg = distinct_arg(
        final_group,
        AggregateMode::FinalPartitioned,
        final_distinct,
        row_count,
    )?;
    let exchange = final_group.input().downcast_ref::<RepartitionExec>()?;
    let Partitioning::Hash(keys, _) = exchange.partitioning() else {
        return None;
    };
    let [a, b] = keys.as_slice() else { return None };
    if [column(a)?, column(b)?] != [0, 1] {
        return None;
    }
    let partial = exchange.input().downcast_ref::<AggregateExec>()?;
    let distinct_col = distinct_arg(partial, AggregateMode::Partial, final_distinct, row_count)?;
    if distinct_col != final_arg {
        return None;
    }
    let group = final_group.group_expr().expr();
    if column(&group[0].0)? != 0 || column(&group[1].0)? != 1 {
        return None;
    }
    let group = partial.group_expr().expr();
    let partition_col = column(&group[final_partition].0)?;
    let item_col = column(&group[1 - final_partition].0)?;
    if partition_col == item_col || [partition_col, item_col].contains(&distinct_col) {
        return None;
    }
    let partial_input = partial.input();
    let join = partial_input.downcast_ref::<HashJoinExec>();
    let original_probe = if let Some(join) = join {
        let [(_, right)] = join.on() else { return None };
        if join.join_type() != &JoinType::RightSemi
            || join.partition_mode() != &PartitionMode::CollectLeft
            || join.filter().is_some()
            || join.null_aware
            || join.fetch().is_some()
            || join.contains_projection()
            || join.right().schema() != join.schema()
            || column(right)? != partition_col
            || join
                .left()
                .exists(|plan| Ok(Arc::ptr_eq(plan, join.right())))
                .ok()?
        {
            return None;
        }
        join.right()
    } else {
        partial_input
    };
    let schema = original_probe.schema();
    let ty = |index: usize| schema.fields().get(index).map(|f| f.data_type());
    if !ty(partition_col)?.is_string()
        || !ty(item_col)?.is_string()
        || !ty(distinct_col)?.is_integer()
    {
        return None;
    }
    let probe = probe_for_passes(original_probe, join, partition_col, item_col)?;
    Some(RankedDistinct {
        probe,
        final_aggregate: Arc::clone(final_aggregate),
        partial_input: Arc::clone(partial_input),
        partition_col,
        item_col,
        final_partition,
        final_distinct,
        final_row_count: row_count,
        limit,
    })
}

#[cfg(test)]
#[expect(clippy::expect_used)]
pub(super) mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_window::row_number::row_number_udwf;
    use datafusion::logical_expr::{WindowFrame, WindowFunctionDefinition};
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::lit;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::InputOrderMode;
    use datafusion::physical_plan::aggregates::PhysicalGroupBy;
    use datafusion::physical_plan::windows::create_window_expr;
    use lakeserve_common_datafusion::scan::ScanTable;

    use super::*;

    fn col(name: &str, index: usize) -> Expr {
        Arc::new(Column::new(name, index))
    }

    fn scan(snapshot: bool) -> Plan {
        let schema = Schema::new(vec![
            Field::new("item", DataType::Utf8, true),
            Field::new("id", DataType::Int64, true),
            Field::new("part", DataType::Utf8, true),
        ]);
        let mut file = PartitionedFile::new("data/part.parquet", 1 << 30);
        if snapshot {
            file.extensions.insert(ScanTable {
                table: "table-id".into(),
                snapshot: 123,
                rows: Some(200_000_000),
            });
        }
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(Arc::new(schema))),
        )
        .with_file_group(vec![file].into())
        .build();
        DataSourceExec::from_data_source(config)
    }

    fn exchange(input: Plan, keys: Vec<Expr>) -> datafusion::common::Result<Plan> {
        Ok(Arc::new(RepartitionExec::try_new(
            input,
            Partitioning::Hash(keys, 4),
        )?))
    }

    pub(in super::super) fn plan(
        input: Plan,
        distinct: bool,
        bound: u64,
    ) -> datafusion::common::Result<Plan> {
        plan_with_tiebreak(input, distinct, bound, None)
    }

    pub(in super::super) fn plan_with_tiebreak(
        input: Plan,
        distinct: bool,
        bound: u64,
        row_arg: Option<Expr>,
    ) -> datafusion::common::Result<Plan> {
        let has_rows = row_arg.is_some();
        let schema = input.schema();
        let by = PhysicalGroupBy::new_single(vec![
            (col("item", 0), "item".into()),
            (col("part", 2), "part".into()),
        ]);
        let agg = AggregateExprBuilder::new(count_udaf(), vec![col("id", 1)])
            .with_distinct(distinct)
            .schema(Arc::clone(&schema))
            .alias("n")
            .build()?;
        let mut aggs = Vec::new();
        if let Some(arg) = row_arg {
            aggs.push(Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![arg])
                    .schema(Arc::clone(&schema))
                    .alias("hits")
                    .build()?,
            ));
        }
        let distinct_field = 2 + aggs.len();
        aggs.push(Arc::new(agg));
        let filters = vec![None; aggs.len()];
        let partial: Plan = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            by.clone(),
            aggs.clone(),
            filters.clone(),
            input,
            Arc::clone(&schema),
        )?);
        let repartition = exchange(partial, vec![col("item", 0), col("part", 1)])?;
        let grouped: Plan = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            by.as_final(),
            aggs,
            filters,
            repartition,
            schema,
        )?);
        let mut projection = vec![
            (col("part", 1), "p".to_owned()),
            (col("item", 0), "i".to_owned()),
            (col("n", distinct_field), "n".to_owned()),
        ];
        let mut ordering = vec![PhysicalSortExpr::new_default(col("n", 2)).desc()];
        if has_rows {
            projection.push((col("hits", 2), "hits".to_owned()));
            ordering.push(PhysicalSortExpr::new_default(col("hits", 3)).desc());
        }
        ordering.push(PhysicalSortExpr::new_default(col("i", 1)));
        let projected: Plan = Arc::new(ProjectionExec::try_new(projection, grouped)?);
        let order = LexOrdering::new(ordering).expect("at least two ranking fields");
        let cut = |input, placement| -> datafusion::common::Result<Plan> {
            Ok(Arc::new(WindowGroupLimitExec::try_new(
                input,
                vec![col("p", 0)],
                order.clone(),
                3,
                Ranked::Rows,
                placement,
                1024,
            )?))
        };
        let partial = cut(projected, Placement::BelowExchange)?;
        let final_cut = cut(exchange(partial, vec![col("p", 0)])?, Placement::BelowSort)?;
        let sort: Plan = Arc::new(
            SortExec::new(
                LexOrdering::new(
                    std::iter::once(PhysicalSortExpr::new_default(col("p", 0)))
                        .chain(order.iter().cloned()),
                )
                .expect("partition and ranking fields"),
                final_cut,
            )
            .with_preserve_partitioning(true),
        );
        let window_expr = create_window_expr(
            &WindowFunctionDefinition::WindowUDF(row_number_udwf()),
            "rn".into(),
            &[],
            &[col("p", 0)],
            &order,
            Arc::new(WindowFrame::new(Some(true))),
            sort.schema(),
            false,
            false,
            None,
        )?;
        let window: Plan = Arc::new(BoundedWindowAggExec::try_new(
            vec![window_expr],
            sort,
            InputOrderMode::Sorted,
            false,
        )?);
        Ok(Arc::new(FilterExec::try_new(
            Arc::new(BinaryExpr::new(
                col("rn", 3 + usize::from(has_rows)),
                Operator::LtEq,
                lit(bound),
            )),
            window,
        )?))
    }

    #[test]
    fn follows_rank_and_aliases_to_the_snapshot_columns() -> datafusion::common::Result<()> {
        let plan = plan(scan(true), true, 3)?;
        let shape = match_shape(&plan).expect("expected a ranked distinct shape");
        assert_eq!(
            (shape.partition_col, shape.item_col, shape.final_partition),
            (2, 0, 1)
        );
        assert_eq!(shape.limit, 3);
        assert!(match_shape(lower_cut(&plan).expect("lower cut")).is_none());
        Ok(())
    }

    #[test]
    fn requires_the_snapshot_exact_distinct_and_matching_rank_bound()
    -> datafusion::common::Result<()> {
        for (snapshot, distinct, bound) in [(false, true, 3), (true, false, 3), (true, true, 4)] {
            assert!(match_shape(&plan(scan(snapshot), distinct, bound)?).is_none());
        }
        Ok(())
    }
    #[test]
    fn only_the_row_count_breaks_ties_after_distinct() -> datafusion::common::Result<()> {
        let allowed = plan_with_tiebreak(scan(true), true, 3, Some(lit(COUNT_STAR_EXPANSION)))?;
        let shape = match_shape(&allowed).expect("row count");
        assert_eq!(shape.final_distinct, 3);
        let aggregate = shape
            .final_aggregate
            .downcast_ref::<AggregateExec>()
            .expect("final aggregate");
        assert!(distinct_arg(aggregate, AggregateMode::FinalPartitioned, 2, Some(3)).is_none());
        for arg in [col("id", 1), lit(ScalarValue::Int64(None))] {
            let other = plan_with_tiebreak(scan(true), true, 3, Some(arg))?;
            assert!(match_shape(&other).is_none());
        }
        Ok(())
    }

    #[test]
    fn only_a_semijoin_on_the_entire_partition_can_be_ignored_by_the_prepasses()
    -> datafusion::common::Result<()> {
        use datafusion::common::NullEquality;
        use datafusion::physical_plan::empty::EmptyExec;

        for (key, expect) in [(col("part", 2), true), (col("item", 0), false)] {
            let right = scan(true);
            let left: Plan = Arc::new(EmptyExec::new(right.schema()));
            let semi: Plan = Arc::new(HashJoinExec::try_new(
                left,
                right,
                vec![(col("part", 2), key)],
                None,
                &JoinType::RightSemi,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )?);
            assert_eq!(match_shape(&plan(semi, true, 3)?).is_some(), expect);
        }
        Ok(())
    }
    #[test]
    #[expect(deprecated)]
    fn prepasses_remove_only_the_joins_own_partition_filter() -> datafusion::common::Result<()> {
        use datafusion::common::NullEquality;
        use datafusion::physical_expr::utils::conjunction;
        use datafusion::physical_plan::empty::EmptyExec;

        let fixed: Expr = Arc::new(BinaryExpr::new(col("item", 0), Operator::NotEq, lit("")));
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("part", 2)],
            lit(true),
        ));
        let base = scan(true);
        let (config, source) = parquet_scan(&base).expect("test Parquet source");
        let predicate = conjunction([Arc::clone(&fixed), Arc::clone(&dynamic) as Expr]);
        let probe: Plan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_source(Arc::new(source.with_predicate(predicate)))
                .build(),
        );
        assert!(probe_for_passes(&probe, None, 2, 0).is_none());
        let left: Plan = Arc::new(EmptyExec::new(probe.schema()));
        let join = HashJoinExec::try_new(
            left,
            Arc::clone(&probe),
            vec![(col("part", 2), col("part", 2))],
            None,
            &JoinType::RightSemi,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?
        .with_dynamic_filter_expr(dynamic)?;
        let cleaned = probe_for_passes(&probe, Some(&join), 2, 0).expect("owned partition filter");
        let (_, cleaned_source) = parquet_scan(&cleaned).expect("test Parquet source");
        assert_eq!(
            cleaned_source.filter().map(|p| p.to_string()),
            Some(fixed.to_string())
        );
        Ok(())
    }
}
