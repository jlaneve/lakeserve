//! Distinct counts of expressions of one column, as `substring(c, 1, 2)` or
//! `date_trunc('month', d)`, which DataFusion leaves unknown: of the columns that projections
//! compute, and of the groups of aggregations grouped by them, which DataFusion estimates only for
//! keys that are columns. The expression is evaluated on values of its column, and its distinct
//! results estimate its distinct values as PostgreSQL's `ANALYZE` estimates a column's from a
//! sample, with Haas and Stokes' Duj1 estimator. The values are the column's samples if planning
//! sampled it, and otherwise evenly spaced values of its range, as range estimates take a column's
//! values as spread evenly over its range.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, RecordBatch, new_null_array};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::common::stats::Precision;
use datafusion::common::{Result, ScalarValue, Statistics};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::operator_statistics::{
    ExtendedStatistics, StatisticsProvider, StatisticsResult,
};
use datafusion::physical_plan::projection::ProjectionExec;

use super::InputStatisticsProvider;
use super::column_groups::grouped_columns_estimate;
use super::comparison::to_f64;
use super::pattern::lineage_samples;

/// How many evenly spaced values of a column's range an expression is evaluated on.
const RANGE_VALUES: usize = 1024;

/// Estimates the distinct values of the expressions of one column that projections compute, and
/// the rest of a projection's statistics as its own estimate does.
#[derive(Debug, Default)]
pub struct ExpressionStatisticsProvider;

impl StatisticsProvider for ExpressionStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let (Some(projection), [input]) = (plan.downcast_ref::<ProjectionExec>(), child_stats)
        else {
            return Ok(StatisticsResult::Delegate);
        };
        let StatisticsResult::Computed(statistics) =
            InputStatisticsProvider.compute_statistics(plan, child_stats)?
        else {
            return Ok(StatisticsResult::Delegate);
        };
        let mut statistics = Statistics::from(statistics);
        for (index, expr) in projection.expr().iter().enumerate() {
            let Some(column) = statistics.column_statistics.get(index) else {
                continue;
            };
            if expr.expr.is::<Column>() || column.distinct_count.get_value().is_some() {
                continue;
            }
            if let Some(distinct) =
                expression_distinct(&expr.expr, projection.input(), input.base())?
            {
                statistics.column_statistics[index].distinct_count = Precision::Inexact(distinct);
            }
        }
        Ok(StatisticsResult::Computed(ExtendedStatistics::new(
            statistics,
        )))
    }
}

/// Estimates the groups of aggregations grouped by expressions, which DataFusion leaves at the
/// input's rows: at most the product of the keys' distinct values, as DataFusion takes it for keys
/// that are columns, and the rest of the statistics as the aggregation's own estimate does. Keys
/// that are columns of one table whose statistics count groups of its columns take the estimate of
/// their combinations instead of the product of their distinct values
/// ([`grouped_columns_estimate`]), in the aggregations that group their input's rows.
#[derive(Debug, Default)]
pub struct GroupStatisticsProvider;

/// Lowers the rows of `statistics` to `groups`, its bytes in proportion, if fewer.
fn with_groups(statistics: &mut Statistics, groups: usize) {
    if let Some(&rows) = statistics.num_rows.get_value()
        && groups < rows
    {
        statistics.num_rows = Precision::Inexact(groups);
        statistics.total_byte_size = statistics
            .total_byte_size
            .get_value()
            .map_or(Precision::Absent, |&bytes| {
                Precision::Inexact((bytes as f64 * groups as f64 / rows as f64) as usize)
            });
    }
}

impl StatisticsProvider for GroupStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let (Some(aggregate), [input]) = (plan.downcast_ref::<AggregateExec>(), child_stats) else {
            return Ok(StatisticsResult::Delegate);
        };
        let groups = aggregate.group_expr();
        if !groups.is_single() {
            return Ok(StatisticsResult::Delegate);
        }
        // A final aggregation's input is the partial one's groups, estimated already.
        let groups_rows = matches!(
            aggregate.mode(),
            AggregateMode::Partial | AggregateMode::Single | AggregateMode::SinglePartitioned
        );
        let columns = groups
            .expr()
            .iter()
            .filter_map(|(expr, _)| expr.downcast_ref::<Column>().map(Column::index))
            .collect::<Vec<_>>();
        if columns.len() == groups.expr().len() {
            let estimate = if groups_rows && columns.len() > 1 {
                grouped_columns_estimate(aggregate.input(), input.base(), &columns, true)?
            } else {
                None
            };
            let Some(estimate) = estimate else {
                return Ok(StatisticsResult::Delegate);
            };
            let StatisticsResult::Computed(statistics) =
                InputStatisticsProvider.compute_statistics(plan, child_stats)?
            else {
                return Ok(StatisticsResult::Delegate);
            };
            let mut statistics = Statistics::from(statistics);
            with_groups(&mut statistics, estimate);
            return Ok(StatisticsResult::Computed(ExtendedStatistics::new(
                statistics,
            )));
        }
        let StatisticsResult::Computed(statistics) =
            InputStatisticsProvider.compute_statistics(plan, child_stats)?
        else {
            return Ok(StatisticsResult::Delegate);
        };
        let mut statistics = Statistics::from(statistics);
        let mut product = 1usize;
        // The product of the distinct values of the keys that are not columns.
        let mut expressions = 1usize;
        for (index, (expr, _)) in groups.expr().iter().enumerate() {
            let distinct = match expr.downcast_ref::<Column>() {
                Some(column) => input
                    .base()
                    .column_statistics
                    .get(column.index())
                    .and_then(|column| column.distinct_count.get_value().copied()),
                None => expression_distinct(expr, aggregate.input(), input.base())?,
            };
            let Some(distinct) = distinct else {
                return Ok(StatisticsResult::Computed(ExtendedStatistics::new(
                    statistics,
                )));
            };
            if let Some(column) = statistics.column_statistics.get_mut(index) {
                column.distinct_count = Precision::Inexact(distinct);
            }
            product = product.saturating_mul(distinct.max(1));
            if !expr.is::<Column>() {
                expressions = expressions.saturating_mul(distinct.max(1));
            }
        }
        if groups_rows
            && columns.len() > 1
            && let Some(estimate) =
                grouped_columns_estimate(aggregate.input(), input.base(), &columns, false)?
        {
            product = product.min(expressions.saturating_mul(estimate));
        }
        with_groups(&mut statistics, product);
        Ok(StatisticsResult::Computed(ExtendedStatistics::new(
            statistics,
        )))
    }
}

/// The distinct values of `expr`, if it reads one column of `input`, whose rows have `statistics`:
/// from its results on the column's samples or evenly spaced values of its range, at most the
/// column's own distinct values and the rows.
pub(super) fn expression_distinct(
    expr: &Arc<dyn PhysicalExpr>,
    input: &Arc<dyn ExecutionPlan>,
    statistics: &Statistics,
) -> Result<Option<usize>> {
    let columns = collect_columns(expr);
    let [column] = columns.iter().collect::<Vec<_>>()[..] else {
        return Ok(None);
    };
    let Some(&rows) = statistics.num_rows.get_value() else {
        return Ok(None);
    };
    let schema = input.schema();
    let data_type = schema.field(column.index()).data_type();
    let values = match lineage_samples(input, column.index())? {
        Some(samples) => cast(&samples, data_type).ok(),
        None => statistics
            .column_statistics
            .get(column.index())
            .and_then(|column| {
                range_values(
                    column.min_value.get_value()?,
                    column.max_value.get_value()?,
                    data_type,
                )
            }),
    };
    let Some(values) = values.filter(|values| !values.is_empty()) else {
        return Ok(None);
    };
    let Some(results) = evaluate(expr, column, values, &schema) else {
        return Ok(None);
    };
    let mut counts: HashMap<ScalarValue, usize> = HashMap::new();
    for row in 0..results.len() {
        if results.is_null(row) {
            continue;
        }
        let Ok(value) = ScalarValue::try_from_array(&results, row) else {
            return Ok(None);
        };
        *counts.entry(value).or_default() += 1;
    }
    let sampled = counts.values().sum::<usize>();
    if sampled == 0 {
        return Ok(None);
    }
    let once = counts.values().filter(|&&count| count == 1).count();
    let distinct = duj1(sampled, counts.len(), once, rows);
    let column_distinct = statistics
        .column_statistics
        .get(column.index())
        .and_then(|column| column.distinct_count.get_value().copied())
        .unwrap_or(rows);
    Ok(Some(
        (distinct.round() as usize).clamp(1, column_distinct.min(rows).max(1)),
    ))
}

/// The results of `expr` on `values` of `column`: a batch of the values, with nulls for the other
/// columns of `schema`, which the expression does not read.
fn evaluate(
    expr: &Arc<dyn PhysicalExpr>,
    column: &Column,
    values: ArrayRef,
    schema: &Schema,
) -> Option<ArrayRef> {
    let length = values.len();
    let nullable = Schema::new(
        schema
            .fields()
            .iter()
            .map(|field| Field::clone(field).with_nullable(true))
            .collect::<Vec<_>>(),
    );
    let columns = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if index == column.index() {
                Arc::clone(&values)
            } else {
                new_null_array(field.data_type(), length)
            }
        })
        .collect();
    let batch = RecordBatch::try_new(Arc::new(nullable), columns).ok()?;
    expr.evaluate(&batch).ok()?.into_array(length).ok()
}

/// [`RANGE_VALUES`] values spread evenly from `min` to `max`, of `data_type`: the types whose
/// order a number keeps.
fn range_values(min: &ScalarValue, max: &ScalarValue, data_type: &DataType) -> Option<ArrayRef> {
    let (low, high) = (to_f64(min)?, to_f64(max)?);
    if low > high {
        return None;
    }
    let step = (high - low) / (RANGE_VALUES - 1) as f64;
    let values = (0..RANGE_VALUES)
        .map(|i| {
            let value = low + step * i as f64;
            let whole = value.round() as i64;
            match data_type {
                DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                    ScalarValue::Int64(Some(whole)).cast_to(data_type).ok()
                }
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                    ScalarValue::UInt64(u64::try_from(whole).ok())
                        .cast_to(data_type)
                        .ok()
                }
                DataType::Float32 | DataType::Float64 => {
                    ScalarValue::Float64(Some(value)).cast_to(data_type).ok()
                }
                DataType::Date32 => Some(ScalarValue::Date32(i32::try_from(whole).ok())),
                DataType::Date64 => Some(ScalarValue::Date64(Some(whole))),
                DataType::Timestamp(unit, zone) => Some(match unit {
                    TimeUnit::Second => ScalarValue::TimestampSecond(Some(whole), zone.clone()),
                    TimeUnit::Millisecond => {
                        ScalarValue::TimestampMillisecond(Some(whole), zone.clone())
                    }
                    TimeUnit::Microsecond => {
                        ScalarValue::TimestampMicrosecond(Some(whole), zone.clone())
                    }
                    TimeUnit::Nanosecond => {
                        ScalarValue::TimestampNanosecond(Some(whole), zone.clone())
                    }
                }),
                DataType::Decimal128(precision, scale) => Some(ScalarValue::Decimal128(
                    Some((value * 10f64.powi(i32::from(*scale))).round() as i128),
                    *precision,
                    *scale,
                )),
                _ => None,
            }
        })
        .collect::<Option<Vec<_>>>()?;
    ScalarValue::iter_to_array(values).ok()
}

/// The distinct values of `rows` rows of which a sample of `sampled` values holds `distinct`, of
/// which `once` only once: Haas and Stokes' Duj1 estimator, `n d / (n - f1 + f1 n / N)`, as
/// PostgreSQL's `ANALYZE` estimates a column's distinct values.
fn duj1(sampled: usize, distinct: usize, once: usize, rows: usize) -> f64 {
    let (n, d, f1, total) = (
        sampled as f64,
        distinct as f64,
        once as f64,
        rows.max(sampled) as f64,
    );
    n * d / (n - f1 + f1 * n / total)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::StringArray;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::internal_datafusion_err;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, FileSource, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::functions::unicode::expr_fn::substring;
    use datafusion::logical_expr::lit;
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::physical_expr::create_physical_expr;
    use datafusion::physical_expr::execution_props::ExecutionProps;
    use datafusion::physical_expr::projection::ProjectionExprs;
    use datafusion::physical_plan::projection::ProjectionExpr;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion::prelude::col;
    use lakeserve_common_datafusion::scan::ColumnSamples;

    use super::*;
    use crate::statistics::statistics_registry;

    #[test]
    fn projected_expressions_take_the_distinct_values_of_their_sampled_results() -> Result<()> {
        // 1000 phone numbers with one of 25 country codes, of which 200 are sampled.
        let schema = Arc::new(Schema::new(vec![Field::new(
            "phone",
            DataType::Utf8,
            false,
        )]));
        let phones = (0..200)
            .map(|i| format!("{}-{i:03}", 10 + i % 25))
            .collect::<Vec<_>>();
        let sampled = ColumnSamples(vec![(
            "phone".to_string(),
            Arc::new(StringArray::from(phones)) as ArrayRef,
        )]);
        let mut column = datafusion::common::ColumnStatistics::new_unknown();
        column.distinct_count = Precision::Inexact(1000);
        // The scan names its column as Spark's plans do.
        let source = ParquetSource::new(Arc::clone(&schema))
            .try_pushdown_projection(&ProjectionExprs::new([ProjectionExpr::new(
                Arc::new(Column::new("phone", 0)),
                "#4",
            )]))?
            .ok_or_else(|| internal_datafusion_err!("Parquet scans project columns"))?;
        let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
            .with_file_groups(vec![FileGroup::new(vec![
                PartitionedFile::new("a.parquet", 100).with_extension(sampled),
            ])])
            .with_statistics(Statistics {
                num_rows: Precision::Exact(1000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![column],
            })
            .build();
        let scanned = Schema::new(vec![Field::new("#4", DataType::Utf8, false)]);
        let df_schema = datafusion::common::DFSchema::try_from(scanned)?;
        let code = create_physical_expr(
            &substring(col("#4"), lit(1i64), lit(2i64)),
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )?;
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr::new(code, "code")],
            DataSourceExec::from_data_source(config),
        )?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(
            statistics.column_statistics[0].distinct_count,
            Precision::Inexact(25)
        );
        Ok(())
    }

    #[test]
    fn groups_of_expressions_of_unsampled_columns_spread_the_column_over_its_range() -> Result<()> {
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::{BinaryExpr, lit};
        use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};

        // t0 holds 1 to 1000 in 100,000 rows; its values modulo 10 are 10 groups.
        let input = crate::statistics::tests::table("t", 100_000, &[1000]);
        let key: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("t0", 0)),
            Operator::Modulo,
            lit(10i64),
        ));
        let schema = input.schema();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(vec![(key, "key".to_string())]),
            vec![],
            vec![],
            input,
            schema,
        )?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(statistics.num_rows, Precision::Inexact(10));
        Ok(())
    }

    #[test]
    fn values_seen_more_than_once_are_all_the_values() {
        // 25 country codes in 2000 sampled phone numbers.
        assert_eq!(duj1(2000, 25, 0, 1_000_000), 25.0);
        // Values each seen once in the sample are as many as the rows.
        assert_eq!(duj1(2000, 2000, 2000, 1_000_000), 1_000_000.0);
    }
}
