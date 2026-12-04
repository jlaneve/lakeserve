use std::sync::Arc;

use datafusion::common::{Result, Statistics};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

use super::comparison::to_f64;
use super::domain::source_column;

/// The fraction of the groups of `plan`, of which `groups` estimates the rows, that `conjunct`
/// keeps if it compares an aggregate with a literal (`HAVING sum(x) > 300`), from the range of
/// the aggregated column, taking its values as uniform over it, and groups of the mean size:
/// sums and averages are about normal (the central limit theorem), counts Poisson, and minimums
/// and maximums follow the order statistics of the group's values.
pub(super) fn aggregate_selectivity(
    conjunct: &Arc<dyn PhysicalExpr>,
    plan: &Arc<dyn ExecutionPlan>,
    groups: &Statistics,
) -> Result<Option<f64>> {
    let Some((column, op, threshold)) = compared_with_literal(conjunct) else {
        return Ok(None);
    };
    let Some((aggregate, index)) = aggregate_output(plan, column.index()) else {
        return Ok(None);
    };
    let Some(input) = aggregated_input(aggregate) else {
        return Ok(None);
    };
    let function = &aggregate.aggr_expr()[index];
    if function.is_distinct() {
        return Ok(None);
    }
    let statistics = StatisticsContext::new().compute(input.as_ref(), &StatisticsArgs::new())?;
    let (Some(&rows), Some(&groups)) =
        (statistics.num_rows.get_value(), groups.num_rows.get_value())
    else {
        return Ok(None);
    };
    let size = rows as f64 / groups.max(1) as f64;
    let name = function.fun().name();
    let distribution = if name == "count" {
        Distribution::Normal {
            mean: size,
            variance: size,
        }
    } else {
        let arguments = function.expressions();
        let [argument] = arguments.as_slice() else {
            return Ok(None);
        };
        let Some(range) = argument
            .downcast_ref::<Column>()
            .and_then(|column| statistics.column_statistics.get(column.index()))
            .and_then(|column| {
                Some((
                    to_f64(column.min_value.get_value()?)?,
                    to_f64(column.max_value.get_value()?)?,
                ))
            })
            .filter(|(low, high)| low <= high)
        else {
            return Ok(None);
        };
        let (low, high) = range;
        let (mean, variance) = ((low + high) / 2.0, (high - low).powi(2) / 12.0);
        match name {
            "sum" => Distribution::Normal {
                mean: size * mean,
                variance: size * variance,
            },
            "avg" => Distribution::Normal {
                mean,
                variance: variance / size,
            },
            "min" => Distribution::Minimum { low, high, size },
            "max" => Distribution::Maximum { low, high, size },
            _ => return Ok(None),
        }
    };
    let above = distribution.above(threshold);
    let selectivity = match op {
        Operator::Gt | Operator::GtEq => above,
        _ => 1.0 - above,
    };
    // As PostgreSQL does, believe neither that no group matches nor that every group does.
    Ok(Some(selectivity.clamp(0.0001, 0.9999)))
}

/// The distribution of an aggregate of a group's values.
enum Distribution {
    Normal { mean: f64, variance: f64 },
    Minimum { low: f64, high: f64, size: f64 },
    Maximum { low: f64, high: f64, size: f64 },
}

impl Distribution {
    /// The probability that the aggregate is above `value`.
    fn above(&self, value: f64) -> f64 {
        match *self {
            Self::Normal { mean, variance } if variance > 0.0 => {
                0.5 * libm::erfc((value - mean) / (2.0 * variance).sqrt())
            }
            Self::Normal { mean, .. } => f64::from(u8::from(mean > value)),
            Self::Minimum { low, high, size } => {
                // Every value of the group is above `value`.
                uniform_above(low, high, value).powf(size)
            }
            Self::Maximum { low, high, size } => {
                // Not every value of the group is at most `value`.
                1.0 - (1.0 - uniform_above(low, high, value)).powf(size)
            }
        }
    }
}

/// The probability that a value uniform over `low..=high` is above `value`.
fn uniform_above(low: f64, high: f64, value: f64) -> f64 {
    if high > low {
        ((high - value) / (high - low)).clamp(0.0, 1.0)
    } else {
        f64::from(u8::from(low > value))
    }
}

/// The column, comparison and literal of `conjunct` if it compares a column with a numeric
/// literal by order, with the column on the left.
fn compared_with_literal(conjunct: &Arc<dyn PhysicalExpr>) -> Option<(&Column, Operator, f64)> {
    let binary = conjunct.downcast_ref::<BinaryExpr>()?;
    let literal = |expr: &Arc<dyn PhysicalExpr>| to_f64(expr.downcast_ref::<Literal>()?.value());
    let (column, op, value) = match (binary.left().downcast_ref::<Column>(), binary.right()) {
        (Some(column), right) => (column, *binary.op(), literal(right)?),
        (None, right) => (
            right.downcast_ref::<Column>()?,
            binary.op().swap()?,
            literal(binary.left())?,
        ),
    };
    matches!(
        op,
        Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
    )
    .then_some((column, op, value))
}

/// The aggregation and the index of its aggregate that output column `index` of `plan` is,
/// through the operators that pass columns on unchanged.
fn aggregate_output(
    plan: &Arc<dyn ExecutionPlan>,
    index: usize,
) -> Option<(&AggregateExec, usize)> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let groups = aggregate.group_expr();
        let complete = is_complete(aggregate);
        let grouped = groups.expr().len();
        return (complete && groups.is_single() && index >= grouped)
            .then(|| (aggregate, index - grouped))
            .filter(|(aggregate, index)| *index < aggregate.aggr_expr().len());
    }
    let (input, index) = source_column(plan.as_ref(), index)?;
    aggregate_output(input, index)
}

/// Whether `aggregate` returns its aggregates' final values.
pub(super) fn is_complete(aggregate: &AggregateExec) -> bool {
    matches!(
        aggregate.mode(),
        AggregateMode::Final
            | AggregateMode::FinalPartitioned
            | AggregateMode::Single
            | AggregateMode::SinglePartitioned
    )
}

/// The input whose rows `aggregate` aggregates: its own, or that of the partial aggregation
/// below it.
pub(super) fn aggregated_input(aggregate: &AggregateExec) -> Option<&Arc<dyn ExecutionPlan>> {
    if matches!(
        aggregate.mode(),
        AggregateMode::Single | AggregateMode::SinglePartitioned
    ) {
        return Some(aggregate.input());
    }
    let mut plan = aggregate.input();
    loop {
        if let Some(partial) = plan.downcast_ref::<AggregateExec>() {
            return matches!(partial.mode(), AggregateMode::Partial).then(|| partial.input());
        }
        let children = plan.children();
        let [input] = children.as_slice() else {
            return None;
        };
        plan = *input;
    }
}

#[cfg(test)]
mod tests {
    use super::Distribution;

    #[test]
    fn sums_of_many_values_rarely_reach_far_above_their_mean() {
        // Four values uniform over 1..=50: a sum of mean 102.
        let variance = 4.0 * 49.0 * 49.0 / 12.0;
        let sum = Distribution::Normal {
            mean: 4.0 * 25.5,
            variance,
        };
        assert!((sum.above(102.0) - 0.5).abs() < 1e-9);
        assert!(sum.above(300.0) < 1e-9);
        // One standard deviation above the mean.
        let sigma = f64::sqrt(variance);
        assert!((sum.above(102.0 + sigma) - 0.1587).abs() < 1e-3);
    }

    #[test]
    fn maximums_of_groups_are_above_most_values() {
        let max = Distribution::Maximum {
            low: 0.0,
            high: 100.0,
            size: 4.0,
        };
        // Not all four values at most 50: 1 - 0.5^4.
        assert!((max.above(50.0) - 0.9375).abs() < 1e-9);
        let min = Distribution::Minimum {
            low: 0.0,
            high: 100.0,
            size: 4.0,
        };
        assert!((min.above(50.0) - 0.0625).abs() < 1e-9);
    }
}

#[cfg(test)]
mod plan_tests {
    use std::sync::Arc;

    use datafusion::common::Result;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, col, lit};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

    use crate::statistics::statistics_registry;
    use crate::statistics::tests::table;

    /// The rows of `SELECT l0 FROM l GROUP BY l0 HAVING sum(l1) > threshold` over 4000 line
    /// items of 1000 orders with quantities of 1 to 50.
    fn groups_above(threshold: i64) -> Result<usize> {
        let input = table("l", 4000, &[1000, 50]);
        let schema = input.schema();
        let sum = AggregateExprBuilder::new(sum_udaf(), vec![col("l1", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("total")
            .build()?;
        let group = PhysicalGroupBy::new_single(vec![(col("l0", &schema)?, "l0".to_string())]);
        let aggregate: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            group,
            vec![Arc::new(sum)],
            vec![None],
            input,
            schema,
        )?);
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("total", 1)),
            Operator::Gt,
            lit(threshold),
        ));
        let filter: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(predicate, aggregate)?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(filter.as_ref(), &StatisticsArgs::new())?;
        Ok(*statistics.num_rows.get_value().unwrap_or(&usize::MAX))
    }

    #[test]
    fn having_on_sums_follows_their_distribution() -> Result<()> {
        // Groups of four quantities sum to 102 on average, 28.3 the standard deviation.
        assert_eq!(groups_above(102)?, 500);
        let tail = groups_above(150)?;
        assert!((40..=50).contains(&tail), "{tail}");
        assert_eq!(groups_above(300)?, 0);
        Ok(())
    }
}
