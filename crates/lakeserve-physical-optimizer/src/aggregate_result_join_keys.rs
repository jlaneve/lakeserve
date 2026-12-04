//! Join keys that a probe-side aggregate computes, compared in the join's filter instead.
//!
//! A correlated `x = (SELECT agg(...) FROM ... WHERE k = outer.k)` decorrelates into a join on
//! both the correlation key and the aggregate's result: `outer.k = k AND x = agg(...)`, whose
//! probe side aggregates by `k`. The dynamic filter that a hash join hands its probe side reads
//! all of its keys, and it cannot pass that aggregate, whose result it reads. So the aggregate
//! computes every group, though the join keeps the few whose `k` the build side has: TPC-H Q2
//! aggregates 16 million `partsupp` rows at SF=100 for 64 thousand build rows.
//!
//! When the probe side is unique on the keys that its aggregate groups by, the join's other keys
//! can be compared in its filter: every probe row then matches the build rows of its own group
//! only, and each build row is compared once, so the join does as much work as before. The
//! dynamic filter, now of the grouping keys alone, passes the aggregate down to the scans below
//! it, which then read the build side's groups only, as DuckDB's dependent-join unnesting does.
//! The ON condition is the same, so the rule holds for every join type.

use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{JoinSide, NullEquality, internal_err};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExprRef;
use datafusion::physical_expr::expressions::{BinaryExpr, Column};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::joins::utils::{ColumnIndex, JoinFilter};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;

/// Moves the join keys that a probe-side aggregate computes into the join filter, when the probe
/// side is unique on its other keys. Runs once joins have their build sides and before the
/// distribution enforcement that partitions their inputs by their keys, and before the filter
/// pushdown that creates their dynamic filters.
#[derive(Debug, Default)]
pub struct AggregateResultJoinKeys;

impl PhysicalOptimizerRule for AggregateResultJoinKeys {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // The dynamic filter is what the rule is for.
        if !config.optimizer.enable_join_dynamic_filter_pushdown {
            return Ok(plan);
        }
        plan.transform_up(|node| {
            let Some(join) = node.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            match rewrite(join)? {
                Some(rewritten) => Ok(Transformed::yes(rewritten)),
                None => Ok(Transformed::no(node)),
            }
        })
        .map(|result| result.data)
    }

    fn name(&self) -> &str {
        "AggregateResultJoinKeys"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn rewrite(join: &HashJoinExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // A null-aware anti join's keys mean more than equality.
    if join.null_aware || join.on().len() < 2 {
        return Ok(None);
    }
    let Some(keys) = join
        .on()
        .iter()
        .map(|(left, right)| Some((column(left)?, column(right)?)))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let right_keys = keys
        .iter()
        .map(|(_, right)| right.index())
        .collect::<Vec<_>>();
    let Some(grouping) = probe_grouping(join.right(), &right_keys) else {
        return Ok(None);
    };
    // Kept: the keys the aggregate groups by. Every grouping column must be one of them, so the
    // probe side is unique on them.
    let (kept, moved): (Vec<_>, Vec<_>) =
        (0..keys.len()).partition(|&i| grouping.keys[i].is_some());
    if moved.is_empty()
        || !(0..grouping.width).all(|g| kept.iter().any(|&i| grouping.keys[i] == Some(g)))
    {
        return Ok(None);
    }

    let on = kept
        .iter()
        .map(|&i| join.on()[i].clone())
        .collect::<Vec<_>>();
    let filter = with_equalities(
        join,
        moved.iter().map(|&i| keys[i].clone()).collect::<Vec<_>>(),
    )?;
    Ok(Some(
        join.builder()
            .with_on(on)
            .with_filter(Some(filter))
            .build_exec()?,
    ))
}

fn column(expr: &PhysicalExprRef) -> Option<Column> {
    expr.downcast_ref::<Column>().cloned()
}

/// The aggregate under a probe side: how many grouping columns it has, and for each key, the
/// grouping column it is, if it is one.
struct ProbeGrouping {
    width: usize,
    keys: Vec<Option<usize>>,
}

/// Follows the keys' column lineage, through nodes that keep the rows of their input, to a
/// completed aggregate of a single grouping set. A key that a node computes is no grouping column.
fn probe_grouping(plan: &Arc<dyn ExecutionPlan>, keys: &[usize]) -> Option<ProbeGrouping> {
    probe_lineage(plan, &keys.iter().map(|&key| Some(key)).collect::<Vec<_>>())
}

fn probe_lineage(plan: &Arc<dyn ExecutionPlan>, keys: &[Option<usize>]) -> Option<ProbeGrouping> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let grouping = aggregate.group_expr();
        let completed = matches!(
            aggregate.mode(),
            AggregateMode::Final
                | AggregateMode::FinalPartitioned
                | AggregateMode::Single
                | AggregateMode::SinglePartitioned
        );
        if !completed || !grouping.is_single() || grouping.expr().is_empty() {
            return None;
        }
        let width = grouping.expr().len();
        return Some(ProbeGrouping {
            width,
            keys: keys
                .iter()
                .map(|key| key.filter(|&key| key < width))
                .collect(),
        });
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let mapped = keys
            .iter()
            .map(|key| {
                key.and_then(|key| {
                    projection
                        .expr()
                        .get(key)?
                        .expr
                        .downcast_ref::<Column>()
                        .map(Column::index)
                })
            })
            .collect::<Vec<_>>();
        return probe_lineage(projection.input(), &mapped);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let mapped = match filter.projection() {
            Some(projection) => keys
                .iter()
                .map(|key| key.and_then(|key| projection.get(key).copied()))
                .collect(),
            None => keys.to_vec(),
        };
        return probe_lineage(filter.input(), &mapped);
    }
    // Nodes that keep their input's rows, or the first of them: either keeps it unique.
    let input = plan
        .downcast_ref::<RepartitionExec>()
        .map(RepartitionExec::input)
        .or_else(|| {
            plan.downcast_ref::<CoalescePartitionsExec>()
                .map(CoalescePartitionsExec::input)
        })
        .or_else(|| plan.downcast_ref::<SortExec>().map(SortExec::input))
        .or_else(|| {
            plan.downcast_ref::<SortPreservingMergeExec>()
                .map(SortPreservingMergeExec::input)
        })?;
    probe_lineage(input, keys)
}

/// The join's filter, with an equality of each of `pairs` (left key, right key) added to it.
fn with_equalities(join: &HashJoinExec, pairs: Vec<(Column, Column)>) -> Result<JoinFilter> {
    let (mut expression, mut indices, mut fields) = match join.filter() {
        Some(filter) => (
            Some(Arc::clone(filter.expression())),
            filter.column_indices().to_vec(),
            filter
                .schema()
                .fields()
                .iter()
                .map(|field| field.as_ref().clone())
                .collect::<Vec<_>>(),
        ),
        None => (None, vec![], vec![]),
    };
    let operator = match join.null_equality() {
        NullEquality::NullEqualsNothing => Operator::Eq,
        NullEquality::NullEqualsNull => Operator::IsNotDistinctFrom,
    };
    let left_schema = join.left().schema();
    let right_schema = join.right().schema();
    for (left, right) in pairs {
        let mut side_column = |column: &Column, side: JoinSide, field: &Field| -> PhysicalExprRef {
            let position = indices.len();
            indices.push(ColumnIndex {
                index: column.index(),
                side,
            });
            fields.push(field.clone());
            Arc::new(Column::new(field.name(), position))
        };
        let left_column = side_column(&left, JoinSide::Left, left_schema.field(left.index()));
        let right_column = side_column(&right, JoinSide::Right, right_schema.field(right.index()));
        let equality: PhysicalExprRef =
            Arc::new(BinaryExpr::new(left_column, operator, right_column));
        expression = Some(match expression {
            Some(expression) => Arc::new(BinaryExpr::new(expression, Operator::And, equality)),
            None => equality,
        });
    }
    let Some(expression) = expression else {
        return internal_err!("no join key to move into the filter");
    };
    Ok(JoinFilter::new(
        expression,
        indices,
        Arc::new(Schema::new(fields)),
    ))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::JoinType;
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_plan::aggregates::PhysicalGroupBy;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::joins::PartitionMode;

    use super::*;

    fn table(columns: &[&str]) -> Arc<dyn ExecutionPlan> {
        let fields = columns
            .iter()
            .map(|name| Field::new(*name, DataType::Int64, true))
            .collect::<Vec<_>>();
        Arc::new(EmptyExec::new(Arc::new(Schema::new(fields))))
    }

    fn col(plan: &Arc<dyn ExecutionPlan>, index: usize) -> PhysicalExprRef {
        Arc::new(Column::new(plan.schema().field(index).name(), index))
    }

    /// `SELECT k, ..., min(v) FROM input GROUP BY k, ...`: the grouping columns first, then min.
    fn grouped(
        input: Arc<dyn ExecutionPlan>,
        by: &[usize],
        of: usize,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let group_by = PhysicalGroupBy::new_single(
            by.iter()
                .map(|&i| (col(&input, i), input.schema().field(i).name().clone()))
                .collect(),
        );
        let min = AggregateExprBuilder::new(
            datafusion::functions_aggregate::min_max::min_udaf(),
            vec![col(&input, of)],
        )
        .schema(input.schema())
        .alias("min")
        .build()?;
        Ok(Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            group_by,
            vec![Arc::new(min)],
            vec![None],
            Arc::clone(&input),
            input.schema(),
        )?))
    }

    fn join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        keys: &[(usize, usize)],
        join_type: JoinType,
        null_aware: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let on = keys
            .iter()
            .map(|&(l, r)| (col(&left, l), col(&right, r)))
            .collect();
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            null_aware,
        )?))
    }

    fn optimized(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        AggregateResultJoinKeys.optimize(plan, &ConfigOptions::default())
    }

    fn hash_join(plan: &Arc<dyn ExecutionPlan>) -> Result<&HashJoinExec> {
        plan.downcast_ref::<HashJoinExec>().ok_or_else(|| {
            datafusion::common::internal_datafusion_err!("not a hash join: {}", plan.name())
        })
    }

    #[test]
    fn the_aggregate_result_key_moves_into_the_filter() -> Result<()> {
        // TPC-H Q2: outer (p_partkey, ps_supplycost) semi join (ps_partkey, min(ps_supplycost)).
        let outer = table(&["p_partkey", "ps_supplycost"]);
        let inner = grouped(table(&["ps_partkey", "ps_supplycost"]), &[0], 1)?;
        let plan = optimized(join(
            outer,
            inner,
            &[(0, 0), (1, 1)],
            JoinType::LeftSemi,
            false,
        )?)?;
        let join = hash_join(&plan)?;
        assert_eq!(join.on().len(), 1);
        assert_eq!(column(&join.on()[0].1).map(|c| c.index()), Some(0));
        let filter = join
            .filter()
            .ok_or_else(|| datafusion::common::internal_datafusion_err!("no join filter"))?;
        assert_eq!(filter.column_indices().len(), 2);
        assert_eq!(filter.column_indices()[1].side, JoinSide::Right);
        assert_eq!(filter.column_indices()[1].index, 1);
        Ok(())
    }

    #[test]
    fn keys_through_a_projection_and_repartition_are_followed() -> Result<()> {
        let outer = table(&["p_partkey", "ps_supplycost"]);
        let aggregate = grouped(table(&["ps_partkey", "ps_supplycost"]), &[0], 1)?;
        // Project (min, ps_partkey), as planning does, then repartition.
        let projection: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                (col(&aggregate, 1), "min".to_string()),
                (col(&aggregate, 0), "k".to_string()),
            ],
            Arc::clone(&aggregate),
        )?);
        let inner: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            projection,
            datafusion::physical_plan::Partitioning::RoundRobinBatch(4),
        )?);
        let plan = optimized(join(
            outer,
            inner,
            &[(0, 1), (1, 0)],
            JoinType::Inner,
            false,
        )?)?;
        let join = hash_join(&plan)?;
        assert_eq!(join.on().len(), 1);
        assert_eq!(column(&join.on()[0].1).map(|c| c.index()), Some(1));
        Ok(())
    }

    #[test]
    fn an_aggregate_not_unique_on_the_kept_keys_is_left_alone() -> Result<()> {
        // Grouped by (a, b), joined on (a, min): b is no key, so the probe side is not unique on a.
        let outer = table(&["a", "v"]);
        let inner = grouped(table(&["a", "b", "v"]), &[0, 1], 2)?;
        let plan = optimized(join(
            outer,
            inner,
            &[(0, 0), (1, 2)],
            JoinType::Inner,
            false,
        )?)?;
        assert_eq!(hash_join(&plan)?.on().len(), 2);
        assert!(hash_join(&plan)?.filter().is_none());
        Ok(())
    }

    #[test]
    fn an_aggregate_on_the_build_side_is_left_alone() -> Result<()> {
        let outer = table(&["p_partkey", "ps_supplycost"]);
        let inner = grouped(table(&["ps_partkey", "ps_supplycost"]), &[0], 1)?;
        let plan = optimized(join(
            inner,
            outer,
            &[(0, 0), (1, 1)],
            JoinType::RightSemi,
            false,
        )?)?;
        assert_eq!(hash_join(&plan)?.on().len(), 2);
        Ok(())
    }

    #[test]
    fn joins_on_grouping_keys_only_are_left_alone() -> Result<()> {
        let outer = table(&["a", "b"]);
        let inner = grouped(table(&["a", "b", "v"]), &[0, 1], 2)?;
        let plan = optimized(join(
            outer,
            inner,
            &[(0, 0), (1, 1)],
            JoinType::Inner,
            false,
        )?)?;
        assert_eq!(hash_join(&plan)?.on().len(), 2);
        assert!(hash_join(&plan)?.filter().is_none());
        Ok(())
    }

    #[test]
    fn joins_on_one_key_are_left_alone() -> Result<()> {
        // The aggregate's own result as the only key: there is no grouping key to keep.
        let outer = table(&["v"]);
        let inner = grouped(table(&["k", "v"]), &[0], 1)?;
        let plan = optimized(join(outer, inner, &[(0, 1)], JoinType::LeftSemi, false)?)?;
        assert_eq!(hash_join(&plan)?.on().len(), 1);
        assert!(hash_join(&plan)?.filter().is_none());
        Ok(())
    }
}
