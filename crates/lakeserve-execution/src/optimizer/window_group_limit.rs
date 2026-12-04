//! Dropping, before the sort of a window, the rows that a bound on its ranking removes.
//!
//! A filter `rn <= K` (or `rn < K`, `rn = 1`, alone or among ANDed conditions) over a window
//! whose `rn` is `ROW_NUMBER`, `RANK` or `DENSE_RANK` keeps the first rows of each window
//! partition. This rule puts a [`WindowGroupLimitExec`] directly below the sort of the window,
//! and another below the exchange that feeds the sort, which drop the rows that have K rows (or K
//! distinct values) of their key strictly before them in the ordering. The sort, the window and
//! the filter stay as they were, and keep the rows they kept: every rewritten plan returns what
//! the original may return.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Result, ScalarValue};
use datafusion::config::ConfigOptions;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_expr::projection::update_expr;
use datafusion::physical_expr::window::StandardWindowExpr;
use datafusion::physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr, split_conjunction};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateOutputMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::windows::{
    BoundedWindowAggExec, WindowAggExec, WindowExpr, WindowUDFExpr,
};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
};

use crate::options::LakeserveOptions;
use crate::window_group_limit::{
    MAX_LIMIT, Placement, Ranked, WindowGroupLimitExec, probe_rows, supports,
};

/// Drops, below the sort of a window and the exchange that feeds it, the rows that a bound on
/// the window's ranking removes.
#[derive(Debug, Default)]
pub struct WindowGroupLimit;

impl PhysicalOptimizerRule for WindowGroupLimit {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !LakeserveOptions::of(config)?.optimizer.window_group_limit {
            return Ok(plan);
        }
        // A cut that cannot be planned leaves its window as it was.
        plan.transform_down(|node| {
            Ok(match limited(&node).ok().flatten() {
                Some(limited) => Transformed::yes(limited),
                None => Transformed::no(node),
            })
        })
        .data()
    }

    fn name(&self) -> &str {
        "WindowGroupLimit"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The bound of a cut: its window's PARTITION BY and ORDER BY, the limit and what it counts.
struct Bound {
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: LexOrdering,
    limit: usize,
    ranked: Ranked,
}

impl Bound {
    /// The bound over the input of `projection`, if its expressions are columns and expressions
    /// of that input that the cut may evaluate.
    fn below(&self, projection: &ProjectionExec) -> Option<Self> {
        let exprs = projection.expr();
        let unproject = |expr: &Arc<dyn PhysicalExpr>| update_expr(expr, exprs, true).ok()?;
        let partition_by = self
            .partition_by
            .iter()
            .map(unproject)
            .collect::<Option<Vec<_>>>()?;
        let order_by = self
            .order_by
            .iter()
            .map(|sort| Some(PhysicalSortExpr::new(unproject(&sort.expr)?, sort.options)))
            .collect::<Option<Vec<_>>>()?;
        let order_by = LexOrdering::new(order_by)?;
        evaluable(&projection.input().schema(), &partition_by, &order_by).then(|| Self {
            partition_by,
            order_by,
            limit: self.limit,
            ranked: self.ranked,
        })
    }
}

/// Whether a cut over `schema` may evaluate the PARTITION BY and ORDER BY: none is volatile (the
/// cut evaluates them again, and would take other values), and the row format covers them.
fn evaluable(
    schema: &datafusion::arrow::datatypes::SchemaRef,
    partition_by: &[Arc<dyn PhysicalExpr>],
    order_by: &LexOrdering,
) -> bool {
    let volatile = partition_by
        .iter()
        .chain(order_by.iter().map(|sort| &sort.expr))
        .any(is_volatile);
    !volatile && supports(schema, partition_by, order_by)
}

/// `plan` with the cuts below the window it filters, if it is a filter that bounds the ranking
/// of the window below it.
fn limited(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(filter) = plan.downcast_ref::<FilterExec>() else {
        return Ok(None);
    };
    // Projections between the filter and the window rename, drop and compute columns;
    // repartitions pass every column and row on.
    let mut projections = vec![];
    let mut window = filter.input();
    loop {
        if let Some(projection) = window.downcast_ref::<ProjectionExec>() {
            projections.push(projection);
            window = projection.input();
        } else if let Some(repartition) = window.downcast_ref::<RepartitionExec>() {
            window = repartition.input();
        } else {
            break;
        }
    }
    let Some((exprs, input)) = window_parts(window) else {
        return Ok(None);
    };
    let Some(bound) = bound_of(filter, &projections, exprs, input) else {
        return Ok(None);
    };
    let Some(input) = cut_below(input, &bound)? else {
        return Ok(None);
    };
    // Rebuild from the window up: the cuts keep each partition's order and partitioning, so the
    // operators above keep their properties.
    let mut rebuilt = replace_children(Arc::clone(window), vec![input])?;
    let mut nodes = vec![Arc::clone(plan)];
    let mut node = filter.input();
    while !Arc::ptr_eq(node, window) {
        nodes.push(Arc::clone(node));
        node = node.children()[0];
    }
    for node in nodes.into_iter().rev() {
        rebuilt = replace_children(node, vec![rebuilt])?;
    }
    Ok(Some(rebuilt))
}

/// The window expressions of a window operator, and its input.
type WindowParts<'a> = (&'a [Arc<dyn WindowExpr>], &'a Arc<dyn ExecutionPlan>);

/// The window expressions and the input of a window operator.
fn window_parts(plan: &Arc<dyn ExecutionPlan>) -> Option<WindowParts<'_>> {
    if let Some(window) = plan.downcast_ref::<BoundedWindowAggExec>() {
        return Some((window.window_expr(), window.input()));
    }
    plan.downcast_ref::<WindowAggExec>()
        .map(|window| (window.window_expr(), window.input()))
}

/// The tightest bound that a conjunct of the filter's predicate puts on a ranking expression of
/// the window, if every expression of the window keeps its value at the rows the bound keeps
/// when rows it removes are dropped below.
fn bound_of(
    filter: &FilterExec,
    projections: &[&ProjectionExec],
    exprs: &[Arc<dyn WindowExpr>],
    input: &Arc<dyn ExecutionPlan>,
) -> Option<Bound> {
    let input_fields = input.schema().fields().len();
    let (limit, ranked, index) = split_conjunction(filter.predicate())
        .into_iter()
        .filter_map(|conjunct| {
            let (column, limit) = limit_of(conjunct)?;
            let index = column_below(column, projections)?.checked_sub(input_fields)?;
            let ranked = ranking(exprs.get(index)?)?;
            Some((limit, ranked, index))
        })
        // The fewest rows, and of two equal limits, the one that counts rows.
        .min_by_key(|&(limit, ranked, _)| (limit, ranked == Ranked::Values))?;
    // `rn < 1` keeps nothing, which the filter does alone; a large K holds too much per key.
    if limit == 0 || limit > MAX_LIMIT {
        return None;
    }
    let matched = exprs.get(index)?;
    // Each expression of the window is evaluated over the rows that the cut lets through: a
    // ranking over the same partitions and ordering depends only on the rows at or before a row
    // in its ordering, which are all kept for every row the bound keeps. Others, such as `LEAD`
    // or an aggregate over the partition, read rows that the cut drops.
    let siblings_kept = exprs.iter().all(|expr| {
        ranking(expr).is_some()
            && expr.partition_by() == matched.partition_by()
            && expr.order_by() == matched.order_by()
    });
    // Without an ordering every row of a key ties.
    if !siblings_kept || matched.order_by().is_empty() {
        return None;
    }
    let partition_by = matched.partition_by().to_vec();
    let order_by = LexOrdering::new(matched.order_by().iter().cloned())?;
    if !evaluable(&input.schema(), &partition_by, &order_by) {
        return None;
    }
    Some(Bound {
        partition_by,
        order_by,
        limit,
        ranked,
    })
}

/// What a ranking window expression counts before a row: `ROW_NUMBER` and `RANK` count rows,
/// `DENSE_RANK` distinct values.
fn ranking(expr: &Arc<dyn WindowExpr>) -> Option<Ranked> {
    let standard = expr.as_any().downcast_ref::<StandardWindowExpr>()?;
    let function = standard.get_standard_func_expr();
    let udf = function.as_any().downcast_ref::<WindowUDFExpr>()?;
    match udf.fun().name() {
        "row_number" | "rank" => Some(Ranked::Rows),
        "dense_rank" => Some(Ranked::Values),
        _ => None,
    }
}

/// The column a predicate bounds and the most rows it keeps by a ranking at least 1, if it is
/// `c <= K`, `c < K`, `K >= c`, `K > c`, `c = 1` or `1 = c` with an integer literal.
fn limit_of(predicate: &Arc<dyn PhysicalExpr>) -> Option<(usize, usize)> {
    let binary = predicate.downcast_ref::<BinaryExpr>()?;
    let (left, right) = (binary.left(), binary.right());
    let (column, literal, op) = if let (Some(column), Some(literal)) = (
        left.downcast_ref::<Column>(),
        right.downcast_ref::<Literal>(),
    ) {
        (column, literal, *binary.op())
    } else if let (Some(literal), Some(column)) = (
        left.downcast_ref::<Literal>(),
        right.downcast_ref::<Column>(),
    ) {
        (column, literal, binary.op().swap()?)
    } else {
        return None;
    };
    let value = positive_integer(literal.value())?;
    let limit = match op {
        Operator::LtEq => value,
        Operator::Lt => value - 1,
        // A ranking is at least 1, so `rn = 1` is `rn <= 1`.
        Operator::Eq if value == 1 => 1,
        _ => return None,
    };
    Some((column.index(), limit))
}

/// The value of an integer literal, if it is positive.
fn positive_integer(value: &ScalarValue) -> Option<usize> {
    if !value.data_type().is_integer() {
        return None;
    }
    match value
        .cast_to(&datafusion::arrow::datatypes::DataType::UInt64)
        .ok()?
    {
        ScalarValue::UInt64(Some(value)) if value > 0 => usize::try_from(value).ok(),
        _ => None,
    }
}

/// The index below `projections` of the filter's input column `index`, if they pass it on as a
/// column.
fn column_below(index: usize, projections: &[&ProjectionExec]) -> Option<usize> {
    projections.iter().try_fold(index, |index, projection| {
        let expr = &projection.expr().get(index)?.expr;
        Some(expr.downcast_ref::<Column>()?.index())
    })
}

/// The window's input with the cuts: below its sort, through merges of sorted partitions and
/// projections, and below the exchange that feeds the sort; `None` if there is no sort to spare,
/// or it has its cut already.
fn cut_below(
    plan: &Arc<dyn ExecutionPlan>,
    bound: &Bound,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>()
        && merge.fetch().is_none()
    {
        return cut_below(merge.input(), bound)?
            .map(|input| replace_children(Arc::clone(plan), vec![input]))
            .transpose();
    }
    // A projection between the window and its sort: the cut evaluates the window's expressions
    // over the projection's input.
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let Some(below) = bound.below(projection) else {
            return Ok(None);
        };
        return cut_below(projection.input(), &below)?
            .map(|input| replace_children(Arc::clone(plan), vec![input]))
            .transpose();
    }
    let Some(sort) = plan.downcast_ref::<SortExec>() else {
        return Ok(None);
    };
    let input = sort.input();
    if sort.fetch().is_some() || input.is::<WindowGroupLimitExec>() {
        return Ok(None);
    }
    if unique_aggregate_groups(input, &bound.partition_by) {
        return Ok(None);
    }
    let input = match exchange_input(input) {
        Some(exchanged) if !exchanged.is::<WindowGroupLimitExec>() => {
            let partial = cut(Arc::clone(exchanged), bound, Placement::BelowExchange)?;
            replace_children(Arc::clone(input), vec![partial])?
        }
        _ => Arc::clone(input),
    };
    let input = cut(input, bound, Placement::BelowSort)?;
    replace_children(Arc::clone(plan), vec![input]).map(Some)
}

/// A completed ordinary aggregation emits one row per group. If the window partitions
/// contain every group column, even a limit of one passes every row.
fn unique_aggregate_groups(
    mut input: &Arc<dyn ExecutionPlan>,
    partition_by: &[Arc<dyn PhysicalExpr>],
) -> bool {
    let mut projections = Vec::new();
    loop {
        if let Some(projection) = input.downcast_ref::<ProjectionExec>() {
            projections.push(projection);
            input = projection.input();
        } else if let Some(exchanged) = exchange_input(input) {
            input = exchanged;
        } else {
            break;
        }
    }
    let Some(aggregate) = input.downcast_ref::<AggregateExec>() else {
        return false;
    };
    let group = aggregate.group_expr();
    aggregate.mode().output_mode() == AggregateOutputMode::Final
        && group.is_single()
        && (0..group.expr().len()).all(|index| {
            partition_by.iter().any(|expr| {
                expr.downcast_ref::<Column>()
                    .and_then(|column| column_below(column.index(), &projections))
                    == Some(index)
            })
        })
}

/// The input of an exchange that passes every row on: a repartition, or a coalesce without a
/// limit.
fn exchange_input(plan: &Arc<dyn ExecutionPlan>) -> Option<&Arc<dyn ExecutionPlan>> {
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        return Some(repartition.input());
    }
    plan.downcast_ref::<CoalescePartitionsExec>()
        .filter(|coalesce| coalesce.fetch().is_none())
        .map(CoalescePartitionsExec::input)
}

fn cut(
    input: Arc<dyn ExecutionPlan>,
    bound: &Bound,
    placement: Placement,
) -> Result<Arc<dyn ExecutionPlan>> {
    // The rows each stream is expected to see, if the input's statistics tell.
    let rows = StatisticsContext::new()
        .compute(input.as_ref(), &StatisticsArgs::new())
        .ok()
        .and_then(|statistics| statistics.num_rows.get_value().copied())
        .map(|rows| rows / input.output_partitioning().partition_count().max(1));
    Ok(Arc::new(WindowGroupLimitExec::try_new(
        input,
        bound.partition_by.clone(),
        bound.order_by.clone(),
        bound.limit,
        bound.ranked,
        placement,
        probe_rows(rows),
    )?))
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

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{
        ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::functions_aggregate::expr_fn::sum;
    use datafusion::functions_window::expr_fn::{
        cume_dist, dense_rank, lag, lead, ntile, percent_rank, rank, row_number,
    };
    use datafusion::logical_expr::expr::WindowFunction;
    use datafusion::logical_expr::{
        Expr, ExprFunctionExt, SortExpr, WindowFunctionDefinition, col, lit,
    };
    use datafusion::physical_optimizer::optimizer::PhysicalOptimizer;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::{DataFrame, SessionConfig, SessionContext};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::options::default_session_options;

    const PARTITIONS: usize = 4;

    /// A table of `id`, keys `k1` (`keys` values) and `k2`, ordering columns `o1` and `o2` with
    /// ties, NULLs, NaN and both zeros, and a payload `p`, in four partitions of 97-row batches.
    fn table(random: &mut StdRng, rows: usize, keys: i32) -> Arc<MemTable> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("k1", DataType::Int32, true),
            Field::new("k2", DataType::Utf8, true),
            Field::new("o1", DataType::Int64, true),
            Field::new("o2", DataType::Float64, true),
            Field::new("p", DataType::Utf8, false),
        ]));
        let floats = [0.0, -0.0, f64::NAN, 1.5, -2.0];
        let per = rows / PARTITIONS;
        let partitions = (0..PARTITIONS)
            .map(|partition| {
                let ids = (partition * per..(partition + 1) * per).map(|id| id as i64);
                let k1: Int32Array = (0..per)
                    .map(|_| {
                        random
                            .random_bool(0.95)
                            .then(|| random.random_range(0..keys))
                    })
                    .collect();
                let k2: StringArray = (0..per)
                    .map(|_| {
                        random
                            .random_bool(0.9)
                            .then(|| format!("k{}", random.random_range(0..2)))
                    })
                    .collect();
                let o1: Int64Array = (0..per)
                    .map(|_| random.random_bool(0.9).then(|| random.random_range(0..30)))
                    .collect();
                let o2: Float64Array = (0..per)
                    .map(|_| {
                        random
                            .random_bool(0.9)
                            .then(|| floats[random.random_range(0..floats.len())])
                    })
                    .collect();
                let p =
                    StringArray::from_iter_values(ids.clone().map(|id| format!("payload {id}")));
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(Int64Array::from_iter_values(ids)),
                    Arc::new(k1),
                    Arc::new(k2),
                    Arc::new(o1),
                    Arc::new(o2),
                    Arc::new(p),
                ];
                let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
                (0..per)
                    .step_by(97)
                    .map(|start| batch.slice(start, 97.min(per - start)))
                    .collect()
            })
            .collect();
        Arc::new(MemTable::try_new(schema, partitions).unwrap())
    }

    /// A session with the rule where a server runs it, and `settings`, over `table`.
    fn session(
        table: &Arc<MemTable>,
        settings: &[(&str, &str)],
        pool: Option<usize>,
    ) -> (SessionContext, DataFrame) {
        let mut options = default_session_options();
        for (key, value) in settings {
            options.set(key, value).unwrap();
        }
        let mut rules = PhysicalOptimizer::new().rules;
        let post = rules
            .iter()
            .position(|rule| rule.name() == "FilterPushdown(Post)")
            .unwrap();
        rules.insert(post, Arc::new(WindowGroupLimit));
        let mut builder = SessionStateBuilder::new()
            .with_config(SessionConfig::from(options).with_target_partitions(PARTITIONS))
            .with_default_features()
            .with_physical_optimizer_rules(rules);
        if let Some(bytes) = pool {
            builder = builder.with_runtime_env(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(Arc::new(GreedyMemoryPool::new(bytes)))
                    .build_arc()
                    .unwrap(),
            );
        }
        let session = SessionContext::new_with_state(builder.build());
        let frame = session.read_table(Arc::clone(table) as _).unwrap();
        (session, frame)
    }

    /// The plan of a query and its rows, each as text, sorted.
    async fn run(session: &SessionContext, frame: DataFrame) -> (String, Vec<String>) {
        let plan = frame.create_physical_plan().await.unwrap();
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        let batches = collect(plan, session.task_ctx()).await.unwrap();
        let options = FormatOptions::default().with_null("NULL");
        let mut rows = vec![];
        for batch in batches {
            let formatters: Vec<_> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                let values: Vec<_> = formatters
                    .iter()
                    .map(|f| f.value(row).to_string())
                    .collect();
                rows.push(values.join("|"));
            }
        }
        rows.sort();
        (shown, rows)
    }

    const OFF: [(&str, &str); 1] = [("lakeserve.optimizer.window_group_limit", "false")];

    /// Sessions with the rule and without it.
    struct Sessions {
        on: (SessionContext, DataFrame),
        off: (SessionContext, DataFrame),
    }

    impl Sessions {
        fn new(table: &Arc<MemTable>, settings: &[(&str, &str)], pool: Option<usize>) -> Self {
            Self {
                on: session(table, settings, pool),
                off: session(table, &[settings, &OFF].concat(), pool),
            }
        }

        /// Asserts that `query` of the table returns the same rows with the rule as without,
        /// and whether its plan has cuts; returns the plan.
        async fn check(&self, query: impl Fn(DataFrame) -> DataFrame, cut: bool) -> String {
            let (unchanged, expected) = run(&self.off.0, query(self.off.1.clone())).await;
            let (plan, rows) = run(&self.on.0, query(self.on.1.clone())).await;
            assert!(!unchanged.contains("WindowGroupLimitExec"), "{unchanged}");
            assert_eq!(rows, expected, "{plan}");
            assert_eq!(plan.contains("WindowGroupLimitExec"), cut, "{plan}");
            plan
        }
    }

    fn over(function: Expr, partition_by: &[&str], order_by: Vec<SortExpr>) -> Expr {
        // An aggregate is a window function over the partition.
        let function = match function {
            Expr::AggregateFunction(aggregate) => {
                Expr::WindowFunction(Box::new(WindowFunction::new(
                    WindowFunctionDefinition::AggregateUDF(aggregate.func),
                    aggregate.params.args,
                )))
            }
            function => function,
        };
        function
            .partition_by(partition_by.iter().map(|c| col(*c)).collect())
            .order_by(order_by)
            .build()
            .unwrap()
    }

    /// `frame` with `function` as `r`, filtered by `predicate`, and `columns`.
    fn ranked(frame: DataFrame, function: Expr, predicate: Expr, columns: &[&str]) -> DataFrame {
        let frame = frame
            .window(vec![function.alias("r")])
            .unwrap()
            .filter(predicate)
            .unwrap();
        if columns.is_empty() {
            frame
        } else {
            frame.select_columns(columns).unwrap()
        }
    }

    fn r() -> Expr {
        col("r")
    }

    fn order() -> Vec<SortExpr> {
        vec![col("o1").sort(false, false), col("o2").sort(true, true)]
    }

    #[tokio::test]
    async fn a_completed_aggregate_needs_no_cut_on_its_full_key() {
        let table = table(&mut StdRng::seed_from_u64(42), 2000, 10);
        let sessions = Sessions::new(&table, &[], None);
        for (keys, cut) in [
            (vec!["b", "a"], false),
            (vec!["a"], true),
            (vec!["b", "parity"], true),
        ] {
            sessions
                .check(
                    |t| {
                        let grouped = t
                            .aggregate(vec![col("k1"), col("k2")], vec![sum(col("id")).alias("m")])
                            .unwrap()
                            .select(vec![
                                col("k2").alias("b"),
                                col("m"),
                                col("k1").alias("a"),
                                (col("k1") % lit(2)).alias("parity"),
                            ])
                            .unwrap();
                        let function = over(rank(), &keys, vec![col("m").sort(false, false)]);
                        ranked(grouped, function, r().lt_eq(lit(2u64)), &[])
                    },
                    cut,
                )
                .await;
        }
    }

    #[tokio::test]
    async fn partial_aggregation_cannot_prove_its_groups_unique() {
        let table = table(&mut StdRng::seed_from_u64(12), 2000, 10);
        let (_, frame) = session(&table, &[], None);
        let plan = frame
            .aggregate(vec![col("k1")], vec![sum(col("id"))])
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let mut nodes = vec![&plan];
        let mut partials = 0;
        while let Some(node) = nodes.pop() {
            if let Some(aggregate) = node.downcast_ref::<AggregateExec>()
                && aggregate.mode().output_mode() == AggregateOutputMode::Partial
            {
                partials += 1;
                assert!(!unique_aggregate_groups(
                    node,
                    &aggregate.output_group_expr()
                ));
            }
            nodes.extend(node.children());
        }
        assert!(partials > 0);
    }

    #[tokio::test]
    async fn bounds_on_rankings_cut_below_the_sort_and_the_exchange() {
        let table = table(&mut StdRng::seed_from_u64(1), 8000, 40);
        let sessions = Sessions::new(&table, &[], None);
        let rn = || over(row_number(), &["k1", "k2"], order());
        let deterministic = ["k1", "k2", "o1", "o2", "r"];
        let predicates = [
            r().lt_eq(lit(3u64)),
            r().lt(lit(4u64)),
            lit(3u64).gt_eq(r()),
            lit(4u64).gt(r()),
            r().eq(lit(1u64)),
            lit(1u64).eq(r()),
            r().lt_eq(lit(3u64)).and(col("o1").gt(lit(5i64))),
        ];
        for predicate in predicates {
            let plan = sessions
                .check(|t| ranked(t, rn(), predicate.clone(), &deterministic), true)
                .await;
            assert!(plan.contains("WindowGroupLimitExec: partial"), "{plan}");
            assert!(plan.contains("WindowGroupLimitExec: final"), "{plan}");
            assert!(plan.contains("ranked=rows"), "{plan}");
        }
        for (function, ranked_as) in [(rank(), "rows"), (dense_rank(), "values")] {
            let function = over(function, &["k1", "k2"], order());
            let plan = sessions
                .check(
                    |t| ranked(t, function.clone(), r().lt_eq(lit(2u64)), &[]),
                    true,
                )
                .await;
            assert!(plan.contains(&format!("ranked={ranked_as}")), "{plan}");
        }
        // The tightest of several bounds, through a projection that renames and reorders.
        let plan = sessions
            .check(
                |t| {
                    let o = vec![col("o1").sort(true, true)];
                    t.window(vec![
                        over(rank(), &["k1"], o.clone()).alias("r"),
                        over(dense_rank(), &["k1"], o).alias("d"),
                    ])
                    .unwrap()
                    .select(vec![col("d").alias("b"), col("r").alias("a"), col("id")])
                    .unwrap()
                    .filter(
                        col("a")
                            .lt_eq(lit(5u64))
                            .and(col("b").lt_eq(lit(2u64)))
                            .and(col("id").gt(lit(100i64))),
                    )
                    .unwrap()
                },
                true,
            )
            .await;
        assert!(plan.contains("limit=2, ranked=values"), "{plan}");
        // No PARTITION BY: one key, the best rows of all.
        let function = over(rank(), &[], order());
        sessions
            .check(
                |t| ranked(t, function.clone(), r().lt_eq(lit(5u64)), &[]),
                true,
            )
            .await;
        // Over an aggregation, as a query that ranks averages, through the projection that names
        // the aggregate between the window and its sort.
        let plan = sessions
            .check(
                |t| {
                    let ranked = over(rank(), &[], vec![col("a").sort(true, true)]);
                    t.aggregate(vec![col("k1")], vec![sum(col("o1")).alias("a")])
                        .unwrap()
                        .window(vec![ranked.alias("r")])
                        .unwrap()
                        .filter(r().lt(lit(11u64)))
                        .unwrap()
                },
                true,
            )
            .await;
        assert!(plan.contains("limit=10"), "{plan}");
    }

    #[test]
    fn bounds_go_below_projections_that_compute_their_columns() {
        use datafusion::physical_expr::expressions::{BinaryExpr, Column};
        use datafusion::physical_plan::empty::EmptyExec;
        use datafusion::physical_plan::projection::ProjectionExpr;

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let b: Arc<dyn PhysicalExpr> = Arc::new(Column::new("b", 1));
        let sum = Arc::new(BinaryExpr::new(
            Arc::clone(&a),
            Operator::Plus,
            Arc::clone(&b),
        ));
        // `b AS k, a + b AS o`: the window's `k@0` and `o@1` are `b@1` and `a@0 + b@1` below.
        let projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::clone(&b), "k".to_string()),
                ProjectionExpr::new(sum, "o".to_string()),
            ],
            input,
        )
        .unwrap();
        let order = |expr| LexOrdering::new([PhysicalSortExpr::new_default(expr)]).unwrap();
        let bound = Bound {
            partition_by: vec![Arc::new(Column::new("k", 0))],
            order_by: order(Arc::new(Column::new("o", 1))),
            limit: 3,
            ranked: Ranked::Rows,
        };
        let below = bound.below(&projection).unwrap();
        assert_eq!(below.partition_by, [b]);
        assert_eq!(below.order_by.to_string(), "a@0 + b@1 ASC");
        assert_eq!((below.limit, below.ranked), (3, Ranked::Rows));
        // A column the projection does not have is not below it.
        let missing = Bound {
            partition_by: vec![Arc::new(Column::new("x", 2))],
            ..bound
        };
        assert!(missing.below(&projection).is_none());
    }

    #[tokio::test]
    async fn other_filters_and_windows_are_left_alone() {
        let table = table(&mut StdRng::seed_from_u64(2), 4000, 30);
        let sessions = Sessions::new(&table, &[], None);
        let o = || vec![col("o1").sort(true, true), col("id").sort(true, true)];
        let rn = || over(row_number(), &["k1"], o());
        let left = [
            // Not a top K: a rank of 2, above 3, below 1, too many rows, or not ANDed.
            (rn(), r().eq(lit(2u64))),
            (rn(), r().gt(lit(3u64))),
            (rn(), r().lt(lit(1u64))),
            (rn(), r().lt_eq(lit(1001u64))),
            (rn(), r().lt_eq(lit(3u64)).or(col("o1").eq(lit(1i64)))),
            (rn(), (r() + lit(1u64)).lt_eq(lit(3u64))),
            // Other rankings, and a bound on an input column.
            (over(percent_rank(), &["k1"], o()), r().lt_eq(lit(0.5))),
            (over(ntile(lit(4u64)), &["k1"], o()), r().lt_eq(lit(1u64))),
            (over(cume_dist(), &["k1"], o()), r().lt_eq(lit(0.5))),
            (rn(), col("o1").lt_eq(lit(3i64))),
        ];
        for (function, predicate) in left {
            sessions
                .check(
                    |t| ranked(t, function.clone(), predicate.clone(), &[]),
                    false,
                )
                .await;
        }
        // A sibling that reads rows the cut would drop.
        let siblings = [
            over(lead(col("o1"), None, None), &["k1"], o()),
            over(sum(col("o1")), &["k1"], o()),
            over(lag(col("o1"), None, None), &["k1"], o()),
        ];
        for sibling in siblings {
            sessions
                .check(
                    |t| {
                        t.window(vec![rn().alias("r"), sibling.clone().alias("s")])
                            .unwrap()
                            .filter(r().lt_eq(lit(2u64)))
                            .unwrap()
                    },
                    false,
                )
                .await;
        }
        // Rankings over other keys or another ordering are windows of their own, over the
        // window the filter bounds.
        let others = [
            over(row_number(), &["k2"], o()),
            over(row_number(), &["k1"], vec![col("o2").sort(true, true)]),
        ];
        for other in others {
            sessions
                .check(
                    |t| {
                        t.window(vec![rn().alias("r")])
                            .unwrap()
                            .window(vec![other.clone().alias("s")])
                            .unwrap()
                            .filter(r().lt_eq(lit(2u64)))
                            .unwrap()
                    },
                    false,
                )
                .await;
        }
        // A second window over the first: the bound is on a column below the window it filters.
        sessions
            .check(
                |t| {
                    t.window(vec![rn().alias("r")])
                        .unwrap()
                        .window(vec![
                            over(sum(col("o1")), &["k2"], vec![col("id").sort(true, true)])
                                .alias("s"),
                        ])
                        .unwrap()
                        .filter(r().lt_eq(lit(2u64)))
                        .unwrap()
                },
                false,
            )
            .await;
        // ...though a bound on the upper window's ranking cuts below that window only.
        let plan = sessions
            .check(
                |t| {
                    t.window(vec![
                        over(sum(col("o1")), &["k1"], vec![col("p").sort(true, true)]).alias("s"),
                    ])
                    .unwrap()
                    .window(vec![
                        over(row_number(), &["k2"], vec![col("id").sort(true, true)]).alias("r"),
                    ])
                    .unwrap()
                    .filter(r().lt_eq(lit(2u64)))
                    .unwrap()
                },
                true,
            )
            .await;
        let lower = plan.rfind("WindowAggExec:").unwrap();
        assert!(!plan[lower..].contains("WindowGroupLimitExec"), "{plan}");
        assert_eq!(
            plan[..lower].matches("WindowGroupLimitExec").count(),
            2,
            "{plan}"
        );
        // Siblings that rank alike are kept: their values at the kept rows do not change.
        sessions
            .check(
                |t| {
                    t.window(vec![
                        rn().alias("r"),
                        over(rank(), &["k1"], o()).alias("k"),
                        over(dense_rank(), &["k1"], o()).alias("d"),
                    ])
                    .unwrap()
                    .filter(r().lt_eq(lit(2u64)))
                    .unwrap()
                },
                true,
            )
            .await;
    }

    #[tokio::test]
    async fn the_older_top_k_rule_takes_the_bounds_it_rewrites() {
        let table = table(&mut StdRng::seed_from_u64(3), 4000, 30);
        let both = [("datafusion.optimizer.enable_window_topn", "true")];
        let sessions = Sessions::new(&table, &both, None);
        let o = vec![col("o1").sort(true, true), col("id").sort(true, true)];
        let rn = over(row_number(), &["k1"], o.clone());
        let plan = sessions
            .check(|t| ranked(t, rn.clone(), r().lt_eq(lit(2u64)), &[]), false)
            .await;
        assert!(plan.contains("PartitionedTopKExec"), "{plan}");
        // Since DataFusion 56 it takes DENSE_RANK too.
        let dense = over(dense_rank(), &["k1"], o);
        let plan = sessions
            .check(
                |t| ranked(t, dense.clone(), r().lt_eq(lit(2u64)), &[]),
                false,
            )
            .await;
        assert!(plan.contains("PartitionedTopKExec"), "{plan}");
    }

    #[tokio::test]
    async fn random_bounds_return_what_they_return_without_the_rule() {
        let mut random = StdRng::seed_from_u64(4);
        for (rows, keys) in [(6000, 3), (6000, 200), (6000, 3000)] {
            let table = table(&mut random, rows, keys);
            let sessions = Sessions::new(&table, &[], None);
            for _ in 0..25 {
                let which = random.random_range(0..3);
                let function = [row_number(), rank(), dense_rank()][which].clone();
                let partition: &[&str] =
                    [&["k1"][..], &["k1", "k2"], &["k2"], &[]][random.random_range(0..4)];
                let columns = [&["o1"][..], &["o2"], &["o1", "o2"]][random.random_range(0..3)];
                let order = columns
                    .iter()
                    .map(|column| {
                        col(*column).sort(random.random_bool(0.5), random.random_bool(0.5))
                    })
                    .collect();
                let k: u64 = [1, 2, 3, 10, 100][random.random_range(0..5)];
                let bound = match random.random_range(0..4) {
                    0 => r().lt_eq(lit(k)),
                    1 => r().lt(lit(k + 1)),
                    2 => lit(k).gt_eq(r()),
                    _ => r().eq(lit(1u64)),
                };
                // ROW_NUMBER picks any of tied rows: its answer is deterministic in the key and
                // ordering columns only, which are all that it returns and other conditions read.
                let mut columns: Vec<&str> = partition.iter().chain(columns).copied().collect();
                columns.push("r");
                let extra = [
                    col("o1").gt(lit(10i64)),
                    col("k1").is_not_null(),
                    col("o2").gt_eq(lit(0.0)),
                ]
                .into_iter()
                .filter(|extra| {
                    which != 0
                        || extra
                            .column_refs()
                            .iter()
                            .all(|c| columns.contains(&c.name.as_str()))
                })
                .collect::<Vec<_>>();
                let predicate = match random.random_range(0..=extra.len()) {
                    0 => bound,
                    i => bound.and(extra[i - 1].clone()),
                };
                if which != 0 {
                    columns.clear();
                }
                let columns = columns.as_slice();
                let function = over(function, partition, order);
                sessions
                    .check(
                        |t| ranked(t, function.clone(), predicate.clone(), columns),
                        true,
                    )
                    .await;
            }
        }
    }

    #[tokio::test]
    async fn queries_under_a_small_memory_limit_return_what_they_return_without_the_rule() {
        let table = table(&mut StdRng::seed_from_u64(5), 20_000, 5000);
        let small = [("datafusion.execution.sort_spill_reservation_bytes", "65536")];
        let o = vec![col("o1").sort(true, true), col("id").sort(true, true)];
        let rn = over(row_number(), &["k1", "k2"], o);
        let query = |t: DataFrame| ranked(t, rn.clone(), r().lt_eq(lit(3u64)), &[]);
        // In each pool where the query succeeds without the rule, it succeeds with it.
        let mut succeeded = 0;
        for megabytes in [1, 2, 3, 4, 6, 8, 16] {
            let pool = Some(megabytes << 20);
            let (on, off) = (
                session(&table, &small, pool),
                session(&table, &[&small[..], &OFF].concat(), pool),
            );
            let Ok(plan) = query(off.1).create_physical_plan().await else {
                continue;
            };
            let Ok(expected) = collect(plan, off.0.task_ctx()).await else {
                continue;
            };
            succeeded += 1;
            let (plan, rows) = run(&on.0, query(on.1)).await;
            assert!(plan.contains("WindowGroupLimitExec"), "{plan}");
            let expected = expected.iter().map(RecordBatch::num_rows).sum::<usize>();
            assert_eq!(rows.len(), expected, "{megabytes} MiB");
        }
        assert!(succeeded > 0);
        let sessions = Sessions::new(&table, &small, Some(16 << 20));
        sessions.check(query, true).await;
    }
}
