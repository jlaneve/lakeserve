//! Semi-join reduction (Bernstein and Chiu, "Using Semi-Joins to Solve Relational Queries",
//! JACM 1981) of the input of a `DISTINCT` by the keys of a filtered table it is joined to:
//!
//! ```sql
//! SELECT * FROM (SELECT DISTINCT item, tag FROM f WHERE status = 'open') d
//! JOIN a ON d.item = a.item WHERE a.level >= 4
//! -- the input of the DISTINCT becomes
//! SELECT item, tag FROM f WHERE status = 'open'
//!   AND item IN (SELECT item FROM a WHERE level >= 4)
//! ```
//!
//! The inner join drops every group whose key no row of the other side has, so removing those
//! rows before grouping keeps the same groups. This holds for an aggregate without aggregate
//! expressions, a key that is one of its group columns, and an inner join that never matches
//! nulls. The aggregate then deduplicates only the rows that can match, and the semi join's
//! runtime filter drops the others before they are shuffled, which a filter from the join
//! above cannot do through the aggregate's exchange. A filtered table joined further up narrows
//! the semi join's keys the same way (`d JOIN a .. JOIN c ON c.k = a.k WHERE c.x = ..`).
//!
//! The cost gate: the other side is read twice, so it must be one table scan that a filter
//! makes smaller, without a limit.

use std::sync::Arc;

use datafusion::optimizer::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{NullEquality, Result};
use datafusion_expr::{Aggregate, Expr, Join, JoinType, LogicalPlan, LogicalPlanBuilder};

/// The rewrite described in the module documentation.
#[derive(Debug)]
pub struct DistinctSemiJoin;

impl OptimizerRule for DistinctSemiJoin {
    fn name(&self) -> &str {
        "distinct_semi_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = &plan else {
            return Ok(Transformed::no(plan));
        };
        if join.join_type != JoinType::Inner
            || join.null_aware
            || join.null_equality != NullEquality::NullEqualsNothing
        {
            return Ok(Transformed::no(plan));
        }
        let mut left = Arc::clone(&join.left);
        let mut right = Arc::clone(&join.right);
        let mut changed = false;
        for (left_key, right_key) in &join.on {
            if let Some(rewritten) = with_semi_join(&left, left_key, &right, right_key)? {
                left = Arc::new(rewritten);
                changed = true;
            }
            if let Some(rewritten) = with_semi_join(&right, right_key, &left, left_key)? {
                right = Arc::new(rewritten);
                changed = true;
            }
            if let Some(rewritten) = with_narrowed_keys(&left, left_key, &right, right_key)? {
                left = Arc::new(rewritten);
                changed = true;
            }
            if let Some(rewritten) = with_narrowed_keys(&right, right_key, &left, left_key)? {
                right = Arc::new(rewritten);
                changed = true;
            }
        }
        if !changed {
            return Ok(Transformed::no(plan));
        }
        Ok(Transformed::yes(LogicalPlan::Join(Join {
            left,
            right,
            ..join.clone()
        })))
    }
}

/// `side` with a semi-join on the keys of `other` below the `DISTINCT` that `key` is a group
/// column of, if `other` is one filtered table.
fn with_semi_join(
    side: &LogicalPlan,
    key: &Expr,
    other: &LogicalPlan,
    other_key: &Expr,
) -> Result<Option<LogicalPlan>> {
    let (Expr::Column(key), Expr::Column(other_key)) = (key, other_key) else {
        return Ok(None);
    };
    if !is_filtered_table(other) {
        return Ok(None);
    }
    let Ok(index) = side.schema().index_of_column(key) else {
        return Ok(None);
    };
    let alias = format!("__distinct_semi_{}", other_key.name);
    let keys = LogicalPlanBuilder::from(other.clone())
        .project([Expr::Column(other_key.clone())])?
        .alias(alias)?
        .build()?;
    traced(side, index, &keys)
}

/// `side` with the keys of `other`, one filtered table, semi-joined to the keys that a semi-join
/// below a `DISTINCT` takes from the table that `key` is a column of: the semi-join that an inner
/// join of that table to the rest of `side` put in place.
fn with_narrowed_keys(
    side: &LogicalPlan,
    key: &Expr,
    other: &LogicalPlan,
    other_key: &Expr,
) -> Result<Option<LogicalPlan>> {
    let (Expr::Column(key), Expr::Column(other_key)) = (key, other_key) else {
        return Ok(None);
    };
    if !is_filtered_table(other) {
        return Ok(None);
    }
    let Ok(index) = side.schema().index_of_column(key) else {
        return Ok(None);
    };
    let keys = LogicalPlanBuilder::from(other.clone())
        .project([Expr::Column(other_key.clone())])?
        .alias(format!("__distinct_semi_{}", other_key.name))?
        .build()?;
    narrowed(side, index, &keys)
}

/// `plan` with `keys` narrowing the semi-join that the inner join of the filtered table holding
/// column `index` of `plan` put below a `DISTINCT` on its other side; that table is reached
/// through projections of columns, filters, aliases and inner joins.
fn narrowed(plan: &LogicalPlan, index: usize, keys: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let child = match plan {
        LogicalPlan::Projection(projection) => {
            let column = match projection.expr.get(index) {
                Some(Expr::Column(column)) => column,
                Some(Expr::Alias(alias)) => match alias.expr.as_ref() {
                    Expr::Column(column) => column,
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            };
            let Ok(index) = projection.input.schema().index_of_column(column) else {
                return Ok(None);
            };
            narrowed(&projection.input, index, keys)?.map(|input| (0, input))
        }
        LogicalPlan::Filter(filter) => {
            narrowed(&filter.input, index, keys)?.map(|input| (0, input))
        }
        LogicalPlan::SubqueryAlias(alias) => {
            narrowed(&alias.input, index, keys)?.map(|input| (0, input))
        }
        LogicalPlan::Join(join) if join.join_type == JoinType::Inner => {
            let left_len = join.left.schema().fields().len();
            let (position, table, index) = if index < left_len {
                (0, &join.left, index)
            } else {
                (1, &join.right, index - left_len)
            };
            if is_filtered_table(table) {
                let sibling = if position == 0 {
                    &join.right
                } else {
                    &join.left
                };
                narrowed_build(sibling, table, index, keys)?.map(|input| (1 - position, input))
            } else {
                narrowed(table, index, keys)?.map(|input| (position, input))
            }
        }
        _ => None,
    };
    let Some((position, input)) = child else {
        return Ok(None);
    };
    let mut inputs = plan.inputs().into_iter().cloned().collect::<Vec<_>>();
    inputs[position] = input;
    Ok(Some(plan.with_new_exprs(plan.expressions(), inputs)?))
}

/// `plan` with the semi-join keys it takes from `table` narrowed to those whose column `index` is
/// one of `keys`.
fn narrowed_build(
    plan: &LogicalPlan,
    table: &LogicalPlan,
    index: usize,
    keys: &LogicalPlan,
) -> Result<Option<LogicalPlan>> {
    let column = datafusion_common::Column::from(table.schema().qualified_field(index));
    let key = keys.schema().columns().remove(0);
    let narrowed = plan.clone().transform_down(|node| {
        let LogicalPlan::SubqueryAlias(semi) = &node else {
            return Ok(Transformed::no(node));
        };
        let LogicalPlan::Projection(projection) = semi.input.as_ref() else {
            return Ok(Transformed::no(node));
        };
        if !semi.alias.table().starts_with("__distinct_semi_") || projection.input.as_ref() != table
        {
            return Ok(Transformed::no(node));
        }
        let build = LogicalPlanBuilder::from(table.clone())
            .join(
                keys.clone(),
                JoinType::LeftSemi,
                (vec![column.clone()], vec![key.clone()]),
                None,
            )?
            .project(projection.expr.clone())?
            .alias(semi.alias.clone())?
            .build()?;
        Ok(Transformed::new(build, true, TreeNodeRecursion::Jump))
    })?;
    Ok(narrowed.transformed.then_some(narrowed.data))
}

/// Whether `plan` reads one table, which a filter makes smaller. The rewrite reads the table a
/// second time, so both reads must keep the same rows: no expression on the way may be volatile.
fn is_filtered_table(plan: &LogicalPlan) -> bool {
    let mut filtered = false;
    let mut node = plan;
    loop {
        match node {
            LogicalPlan::Projection(projection) => {
                if projection.expr.iter().any(Expr::is_volatile) {
                    return false;
                }
                node = &projection.input;
            }
            LogicalPlan::SubqueryAlias(alias) => node = &alias.input,
            LogicalPlan::Filter(filter) => {
                if filter.predicate.is_volatile() {
                    return false;
                }
                filtered = true;
                node = &filter.input;
            }
            LogicalPlan::TableScan(scan) => {
                return (filtered || !scan.filters.is_empty())
                    && scan.fetch.is_none()
                    && !scan.filters.iter().any(Expr::is_volatile);
            }
            _ => return false,
        }
    }
}

/// `plan` with `keys`, a plan of one column, semi-joined below the aggregate that column `index`
/// of `plan` is a group column of: an aggregate without aggregate expressions, reached through
/// projections of columns, filters, aliases and inner joins.
fn traced(plan: &LogicalPlan, index: usize, keys: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let child = match plan {
        LogicalPlan::Aggregate(aggregate) => return semi_joined(aggregate, index, keys),
        LogicalPlan::Projection(projection) => {
            let column = match projection.expr.get(index) {
                Some(Expr::Column(column)) => column,
                Some(Expr::Alias(alias)) => match alias.expr.as_ref() {
                    Expr::Column(column) => column,
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            };
            let Ok(index) = projection.input.schema().index_of_column(column) else {
                return Ok(None);
            };
            traced(&projection.input, index, keys)?.map(|input| (0, input))
        }
        LogicalPlan::Filter(filter) => traced(&filter.input, index, keys)?.map(|input| (0, input)),
        LogicalPlan::SubqueryAlias(alias) => {
            traced(&alias.input, index, keys)?.map(|input| (0, input))
        }
        LogicalPlan::Join(join) if join.join_type == JoinType::Inner => {
            let left_len = join.left.schema().fields().len();
            if index < left_len {
                traced(&join.left, index, keys)?.map(|input| (0, input))
            } else {
                traced(&join.right, index - left_len, keys)?.map(|input| (1, input))
            }
        }
        _ => None,
    };
    let Some((position, input)) = child else {
        return Ok(None);
    };
    let mut inputs = plan.inputs().into_iter().cloned().collect::<Vec<_>>();
    inputs[position] = input;
    Ok(Some(plan.with_new_exprs(plan.expressions(), inputs)?))
}

fn semi_joined(
    aggregate: &Aggregate,
    index: usize,
    keys: &LogicalPlan,
) -> Result<Option<LogicalPlan>> {
    if !aggregate.aggr_expr.is_empty() {
        return Ok(None);
    }
    let Some(Expr::Column(column)) = aggregate.group_expr.get(index) else {
        return Ok(None);
    };
    // Later passes reshape both sides, so an earlier semi-join is known by its alias alone.
    let LogicalPlan::SubqueryAlias(alias) = keys else {
        return Ok(None);
    };
    let joined = aggregate.input.exists(|node| {
        Ok(matches!(node, LogicalPlan::SubqueryAlias(earlier) if earlier.alias == alias.alias))
    })?;
    if joined {
        return Ok(None);
    }
    let key = keys.schema().columns().remove(0);
    let input = LogicalPlanBuilder::from(aggregate.input.as_ref().clone())
        .join(
            keys.clone(),
            JoinType::LeftSemi,
            (vec![column.clone()], vec![key]),
            None,
        )?
        .build()?;
    Ok(Some(LogicalPlan::Aggregate(
        Aggregate::try_new_with_schema(
            Arc::new(input),
            aggregate.group_expr.clone(),
            vec![],
            Arc::clone(&aggregate.schema),
        )?,
    )))
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion_expr::{col, lit, table_scan};

    use super::*;

    fn optimized(plan: LogicalPlan) -> Result<String> {
        let optimizer = Optimizer::with_rules(vec![Arc::new(DistinctSemiJoin)]);
        let plan = optimizer.optimize(plan, &OptimizerContext::new(), |_, _| {})?;
        Ok(plan.display_indent().to_string())
    }

    fn findings() -> Result<LogicalPlanBuilder> {
        let schema = Schema::new(vec![
            Field::new("item_id", DataType::Int64, false),
            Field::new("tag_id", DataType::Int32, false),
            Field::new("status", DataType::Utf8, false),
        ]);
        table_scan(Some("f"), &schema, None)
    }

    fn assets() -> Result<LogicalPlanBuilder> {
        let schema = Schema::new(vec![
            Field::new("item_id", DataType::Int64, false),
            Field::new("criticality", DataType::Int32, false),
            Field::new("account_id", DataType::Int64, false),
        ]);
        table_scan(Some("a"), &schema, None)
    }

    fn accounts() -> Result<LogicalPlanBuilder> {
        let schema = Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new("scope", DataType::Utf8, false),
        ]);
        table_scan(Some("c"), &schema, None)
    }

    fn deduplicated() -> Result<LogicalPlan> {
        findings()?
            .filter(col("status").eq(lit("open")))?
            .aggregate([col("item_id"), col("tag_id")], Vec::<Expr>::new())?
            .alias("d")?
            .build()
    }

    #[test]
    fn a_filtered_table_joins_the_input_of_a_distinct_once() -> Result<()> {
        let plan = LogicalPlanBuilder::from(deduplicated()?)
            .join(
                assets()?
                    .filter(col("criticality").gt_eq(lit(4)))?
                    .build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .build()?;
        insta::assert_snapshot!(optimized(plan)?, @r#"
        Inner Join: d.item_id = a.item_id
          SubqueryAlias: d
            Aggregate: groupBy=[[f.item_id, f.tag_id]], aggr=[[]]
              LeftSemi Join: f.item_id = __distinct_semi_item_id.item_id
                Filter: f.status = Utf8("open")
                  TableScan: f
                SubqueryAlias: __distinct_semi_item_id
                  Projection: a.item_id
                    Filter: a.criticality >= Int32(4)
                      TableScan: a
          Filter: a.criticality >= Int32(4)
            TableScan: a
        "#);
        Ok(())
    }

    #[test]
    fn a_filtered_table_joined_above_narrows_the_keys_of_the_semi_join() -> Result<()> {
        let plan = LogicalPlanBuilder::from(deduplicated()?)
            .join(
                assets()?
                    .filter(col("criticality").gt_eq(lit(4)))?
                    .build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .join(
                accounts()?
                    .filter(col("scope").eq(lit("fedramp")))?
                    .build()?,
                JoinType::Inner,
                (vec!["a.account_id"], vec!["c.account_id"]),
                None,
            )?
            .build()?;
        insta::assert_snapshot!(optimized(plan.clone())?, @r#"
        Inner Join: a.account_id = c.account_id
          Inner Join: d.item_id = a.item_id
            SubqueryAlias: d
              Aggregate: groupBy=[[f.item_id, f.tag_id]], aggr=[[]]
                LeftSemi Join: f.item_id = __distinct_semi_item_id.item_id
                  Filter: f.status = Utf8("open")
                    TableScan: f
                  SubqueryAlias: __distinct_semi_item_id
                    Projection: a.item_id
                      LeftSemi Join: a.account_id = __distinct_semi_account_id.account_id
                        Filter: a.criticality >= Int32(4)
                          TableScan: a
                        SubqueryAlias: __distinct_semi_account_id
                          Projection: c.account_id
                            Filter: c.scope = Utf8("fedramp")
                              TableScan: c
            Filter: a.criticality >= Int32(4)
              TableScan: a
          Filter: c.scope = Utf8("fedramp")
            TableScan: c
        "#);
        let optimizer = Optimizer::with_rules(vec![Arc::new(DistinctSemiJoin)]);
        let config = OptimizerContext::new().with_max_passes(3);
        let twice = optimizer.optimize(plan, &config, |_, _| {})?;
        assert_eq!(
            twice
                .display_indent()
                .to_string()
                .matches("LeftSemi")
                .count(),
            2
        );
        Ok(())
    }

    #[test]
    fn passes_that_reshape_the_filtered_table_add_no_second_semi_join() -> Result<()> {
        let plan = LogicalPlanBuilder::from(deduplicated()?)
            .join(
                assets()?
                    .filter(col("criticality").gt_eq(lit(4)))?
                    .build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .project([col("d.tag_id")])?
            .build()?;
        let optimizer = Optimizer::with_rules(vec![
            Arc::new(DistinctSemiJoin),
            Arc::new(datafusion::optimizer::optimize_projections::OptimizeProjections::new()),
        ]);
        let plan = optimizer.optimize(plan, &OptimizerContext::new(), |_, _| {})?;
        let plan = plan.display_indent().to_string();
        assert_eq!(plan.matches("LeftSemi").count(), 1, "{plan}");
        Ok(())
    }

    #[test]
    fn an_unfiltered_table_or_an_aggregated_side_is_left_alone() -> Result<()> {
        let plan = LogicalPlanBuilder::from(deduplicated()?)
            .join(
                assets()?.build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .build()?;
        assert!(!optimized(plan)?.contains("LeftSemi"));
        let counted = findings()?
            .aggregate(
                [col("item_id")],
                [datafusion::functions_aggregate::count::count(col("tag_id"))],
            )?
            .alias("d")?
            .build()?;
        let plan = LogicalPlanBuilder::from(counted)
            .join(
                assets()?
                    .filter(col("criticality").gt_eq(lit(4)))?
                    .build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .build()?;
        assert!(!optimized(plan)?.contains("LeftSemi"));
        Ok(())
    }

    #[test]
    fn a_table_with_a_volatile_filter_is_left_alone() -> Result<()> {
        let plan = LogicalPlanBuilder::from(deduplicated()?)
            .join(
                assets()?
                    .filter(datafusion::functions::math::expr_fn::random().lt(lit(0.5)))?
                    .build()?,
                JoinType::Inner,
                (vec!["d.item_id"], vec!["a.item_id"]),
                None,
            )?
            .build()?;
        assert!(!optimized(plan)?.contains("LeftSemi"));
        Ok(())
    }
}
