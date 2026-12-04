//! Estimates of the values of uncorrelated scalar subqueries from the statistics of their plans,
//! for the estimates of the filters that compare with them. A subquery runs before the plan that
//! uses it, but after the plan is chosen, so planning would otherwise take its value as unknown, as
//! PostgreSQL takes an init plan's. A subquery that aggregates its input into one row has about the
//! value its aggregates give the input's statistics: the input's rows for a count, the middle of a
//! column's range for an average, its ends for a minimum or a maximum.

use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, ScalarValue, Statistics};
use datafusion::config::ConfigOptions;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::scalar_subquery::ScalarSubqueryExpr;
use datafusion::physical_optimizer::{ConfigOnlyContext, PhysicalOptimizerContext};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::scalar_subquery::ScalarSubqueryExec;

use super::aggregate::{aggregated_input, is_complete};
use super::comparison::to_f64;
use super::{SessionStatistics, session_statistics};
use crate::PhysicalOptimizerRule;

/// Records an estimate of the value of each uncorrelated scalar subquery of a plan, for the
/// estimates of the filters that compare with it ([`with_subquery_estimates`]).
#[derive(Debug, Default)]
pub struct EstimateScalarSubqueries;

impl PhysicalOptimizerRule for EstimateScalarSubqueries {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.optimize_with_context(plan, &ConfigOnlyContext::new(config))
    }

    fn optimize_with_context(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        context: &dyn PhysicalOptimizerContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let statistics = session_statistics(context);
        if statistics.registry().is_none() {
            return Ok(plan);
        }
        plan.apply(|node| {
            if let Some(exec) = node.downcast_ref::<ScalarSubqueryExec>() {
                for subquery in exec.subqueries() {
                    if let Some(value) = estimated_row(&subquery.plan, &statistics)?
                        .and_then(|row| row.into_iter().next())
                        .filter(|value| !value.is_null())
                    {
                        exec.results().set_estimate(subquery.index, value)?;
                    }
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        "EstimateScalarSubqueries"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// `expr` with the value or estimate of each scalar subquery it uses as a literal, if it uses one
/// and every one it uses has a value or an estimate.
pub(super) fn with_subquery_estimates(
    expr: &Arc<dyn PhysicalExpr>,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut missing = false;
    let rewritten = Arc::clone(expr).transform_up(|node| {
        let Some(subquery) = node.downcast_ref::<ScalarSubqueryExpr>() else {
            return Ok(Transformed::no(node));
        };
        match subquery.value_or_estimate() {
            Some(value) => Ok(Transformed::yes(
                Arc::new(Literal::new(value)) as Arc<dyn PhysicalExpr>
            )),
            None => {
                missing = true;
                Ok(Transformed::no(node))
            }
        }
    })?;
    Ok((rewritten.transformed && !missing).then_some(rewritten.data))
}

/// The estimated values of the one row that `plan` returns, if it aggregates its input into one
/// row, possibly computing on the aggregates.
fn estimated_row(
    plan: &Arc<dyn ExecutionPlan>,
    statistics: &SessionStatistics,
) -> Result<Option<Vec<ScalarValue>>> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        if !aggregate.group_expr().expr().is_empty() || !is_complete(aggregate) {
            return Ok(None);
        }
        let Some(input) = aggregated_input(aggregate) else {
            return Ok(None);
        };
        let input_statistics = statistics.compute(input.as_ref())?;
        let schema = plan.schema();
        return Ok(aggregate
            .aggr_expr()
            .iter()
            .enumerate()
            .map(|(index, function)| {
                let name = function.fun().name();
                let arguments = function.expressions();
                let value = estimated_aggregate(name, &arguments, &input_statistics)?;
                value.cast_to(schema.field(index).data_type()).ok()
            })
            .collect());
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let Some(row) = estimated_row(projection.input(), statistics)? else {
            return Ok(None);
        };
        let columns = row
            .iter()
            .map(|value| value.to_array())
            .collect::<Result<Vec<_>>>()?;
        let Ok(batch) = RecordBatch::try_new(projection.input().schema(), columns) else {
            return Ok(None);
        };
        return projection
            .expr()
            .iter()
            .map(|expr| match expr.expr.evaluate(&batch) {
                Ok(value) => Ok(value
                    .into_array(1)
                    .ok()
                    .and_then(|array| ScalarValue::try_from_array(&array, 0).ok())),
                Err(_) => Ok(None),
            })
            .collect::<Result<Option<Vec<_>>>>();
    }
    // Exchanges and the like return their input's row.
    match plan.children().as_slice() {
        [input] if input.schema().fields() == plan.schema().fields() => {
            estimated_row(input, statistics)
        }
        _ => Ok(None),
    }
}

/// The value that aggregate function `name` of `arguments` gives rows of `input` statistics:
/// their count, the middle of a column's range times their count for a sum, as the column's
/// values were spread evenly over it, the middle for an average, the ends for a minimum or a
/// maximum.
fn estimated_aggregate(
    name: &str,
    arguments: &[Arc<dyn PhysicalExpr>],
    input: &Statistics,
) -> Option<ScalarValue> {
    let rows = *input.num_rows.get_value()?;
    let column = match arguments {
        [argument] => argument
            .downcast_ref::<Column>()
            .and_then(|column| input.column_statistics.get(column.index())),
        _ => None,
    };
    let non_null = |rows: usize| {
        column
            .and_then(|column| column.null_count.get_value())
            .map_or(rows, |nulls| rows.saturating_sub(*nulls))
    };
    let middle = || {
        let column = column?;
        let low = to_f64(column.min_value.get_value()?)?;
        let high = to_f64(column.max_value.get_value()?)?;
        Some((low + high) / 2.0)
    };
    match name {
        "count" => Some(ScalarValue::Int64(Some(
            i64::try_from(match column {
                Some(_) => non_null(rows),
                None if arguments.iter().all(|argument| argument.is::<Literal>()) => rows,
                None => return None,
            })
            .ok()?,
        ))),
        "sum" => Some(ScalarValue::Float64(Some(
            middle()? * non_null(rows) as f64,
        ))),
        "avg" => Some(ScalarValue::Float64(Some(middle()?))),
        "min" => column?.min_value.get_value().cloned(),
        "max" => column?.max_value.get_value().cloned(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::functions_aggregate::average::avg_udaf;
    use datafusion::logical_expr::Operator;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::{BinaryExpr, CastExpr, col};
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::scalar_subquery::ScalarSubqueryLink;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

    use super::*;
    use crate::statistics::statistics_registry;
    use crate::statistics::tests::table;

    #[test]
    fn filters_compare_with_the_estimated_values_of_subqueries() -> Result<()> {
        // t0 holds 1 to 100; the subquery averages it, about 50.5.
        let input = table("t", 1000, &[100]);
        let schema = input.schema();
        let average = AggregateExprBuilder::new(avg_udaf(), vec![col("t0", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("average")
            .build()?;
        let subquery: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(average)],
            vec![None],
            Arc::clone(&input),
            Arc::clone(&schema),
        )?);
        let results = ScalarSubqueryResults::new(1);
        let value = Arc::new(ScalarSubqueryExpr::new(
            subquery.schema().field(0).data_type().clone(),
            true,
            SubqueryIndex::new(0),
            results.clone(),
        ));
        // As planning coerces the column to the average's type.
        let t0 = Arc::new(CastExpr::new(col("t0", &schema)?, DataType::Float64, None));
        let above = Arc::new(BinaryExpr::new(t0, Operator::Gt, value));
        let filter: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(above, input)?);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ScalarSubqueryExec::new(
            Arc::clone(&filter),
            vec![ScalarSubqueryLink {
                plan: subquery,
                index: SubqueryIndex::new(0),
            }],
            results.clone(),
        ));
        let mut config = ConfigOptions::default();
        config.optimizer.use_statistics_registry = true;
        EstimateScalarSubqueries.optimize(plan, &config)?;
        assert_eq!(
            results.estimate(SubqueryIndex::new(0)),
            Some(ScalarValue::Float64(Some(50.5)))
        );
        // Half of 1 to 100 lies above it.
        let rows = StatisticsContext::new_with_registry(statistics_registry())
            .compute(filter.as_ref(), &StatisticsArgs::new())?
            .num_rows;
        assert!(
            rows.get_value()
                .is_some_and(|rows| (490..=510).contains(rows)),
            "{rows:?}"
        );
        Ok(())
    }
}
