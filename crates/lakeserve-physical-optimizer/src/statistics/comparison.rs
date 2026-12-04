use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{ColumnStatistics, ScalarValue, Statistics};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, CastExpr, Column, Literal, TryCastExpr};
use datafusion::physical_expr::intervals::utils::is_datatype_supported;
use datafusion::physical_expr::utils::collect_columns;

/// The fraction of the value pairs within the overlap of two columns' ranges that an inequality
/// between them keeps, as in Trino's `ComparisonStatsCalculator`.
const OVERLAPPING_RANGE_INEQUALITY_SELECTIVITY: f64 = 0.5;

/// Below this many distinct values per unit of its range, a range is too sparse for the length
/// of an overlap to tell how many of its values fall into it, as in Trino's `StatisticRange`.
const DENSITY_THRESHOLD: f64 = 1e-3;

/// The fraction of rows `expr` keeps if it compares two columns of `input` (`a < b`, `a = b`),
/// from the columns' ranges and distinct counts as Trino's `ComparisonStatsCalculator` estimates
/// it. DataFusion's interval analysis keeps almost every row when the two ranges overlap.
pub(super) fn comparison_selectivity(expr: &dyn PhysicalExpr, input: &Statistics) -> Option<f64> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let column = |expr: &Arc<dyn PhysicalExpr>| {
        let column = expr.downcast_ref::<Column>()?;
        Some(ColumnEstimate::new(
            input.column_statistics.get(column.index())?,
            *input.num_rows.get_value()?,
        ))
    };
    let (left, right) = (column(binary.left())?, column(binary.right())?);
    match binary.op() {
        Operator::Eq => equality_selectivity(&left, &right),
        Operator::NotEq => {
            let non_null = (1.0 - left.null_fraction?) * (1.0 - right.null_fraction?);
            Some(non_null * (1.0 - equality_selectivity(&left.non_null(), &right.non_null())?))
        }
        Operator::Lt | Operator::LtEq => less_than_selectivity(&left, &right),
        Operator::Gt | Operator::GtEq => less_than_selectivity(&right, &left),
        _ => None,
    }
}

/// The fraction of rows that an inequality keeps against a value unknown when the plan is made,
/// PostgreSQL's `DEFAULT_INEQ_SEL`.
const UNKNOWN_VALUE_INEQUALITY_SELECTIVITY: f64 = 1.0 / 3.0;

/// The fraction of rows `expr` keeps if it compares a column of `input` with a value unknown
/// when the plan is made, such as a scalar subquery's: an equality keeps one of the column's
/// distinct values, as in PostgreSQL's `var_eq_non_const`, and an inequality
/// [`UNKNOWN_VALUE_INEQUALITY_SELECTIVITY`], as in its `scalarineqsel`.
pub(super) fn unknown_value_selectivity(
    expr: &dyn PhysicalExpr,
    input: &Statistics,
) -> Option<f64> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let column = match (column_of(binary.left()), column_of(binary.right())) {
        (Some(column), None) if is_unknown_value(binary.right()) => column,
        (None, Some(column)) if is_unknown_value(binary.left()) => column,
        _ => return None,
    };
    let rows = *input.num_rows.get_value()?;
    let column = ColumnEstimate::new(input.column_statistics.get(column.index())?, rows);
    let equal = || {
        let non_null = 1.0 - column.null_fraction.unwrap_or(0.0);
        Some(non_null / column.distinct?.max(1.0))
    };
    match binary.op() {
        Operator::Eq => equal(),
        Operator::NotEq => Some(1.0 - column.null_fraction.unwrap_or(0.0) - equal()?),
        Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => {
            Some(UNKNOWN_VALUE_INEQUALITY_SELECTIVITY)
        }
        _ => None,
    }
}

/// The column `expr` reads, if it is a column or a cast of one.
pub(super) fn column_of(expr: &Arc<dyn PhysicalExpr>) -> Option<&Column> {
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        return column_of(cast.expr());
    }
    if let Some(cast) = expr.downcast_ref::<TryCastExpr>() {
        return column_of(cast.expr());
    }
    expr.downcast_ref::<Column>()
}

/// Whether `expr` reads no column and is not a literal: its value is only known when the plan
/// runs, as a scalar subquery's is.
fn is_unknown_value(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>().is_none() && collect_columns(expr).is_empty()
}

/// What the comparisons of columns with literals among a filter's conjuncts keep.
pub(super) struct LiteralRanges {
    pub selectivity: f64,
    /// Each column's range that the comparisons bound, by its low and high ends.
    pub bounds: Vec<(usize, Option<ScalarValue>, Option<ScalarValue>)>,
}

/// What the comparisons among `conjuncts` of a column with literals keep, for the columns of types
/// that DataFusion's interval analysis does not cover, as decimals, and for columns compared
/// through a cast, and the other conjuncts. The
/// comparisons of a column bound one range of it, as PostgreSQL's `clauselist_selectivity` pairs a
/// column's lower and upper bounds, which keeps the part of the column's range it overlaps, as
/// Trino's `ComparisonStatsCalculator` estimates it.
pub(super) fn literal_ranges(
    conjuncts: Vec<Arc<dyn PhysicalExpr>>,
    input: &Statistics,
    schema: &Schema,
) -> (Option<LiteralRanges>, Vec<Arc<dyn PhysicalExpr>>) {
    type Bound = Option<(f64, ScalarValue)>;
    let tighter = |a: Bound, b: Bound, low: bool| match (a, b) {
        (Some(a), Some(b)) => Some(if (a.0 < b.0) == low { b } else { a }),
        (a, b) => a.or(b),
    };
    let mut bounds: Vec<(usize, Bound, Bound)> = vec![];
    let mut others = vec![];
    for conjunct in conjuncts {
        match literal_bound(conjunct.as_ref(), input, schema) {
            Some((index, low, high)) => match bounds.iter_mut().find(|(i, _, _)| *i == index) {
                Some((_, l, h)) => {
                    *l = tighter(l.take(), low, true);
                    *h = tighter(h.take(), high, false);
                }
                None => bounds.push((index, low, high)),
            },
            None => others.push(conjunct),
        }
    }
    if bounds.is_empty() {
        return (None, others);
    }
    let mut selectivity = 1.0;
    for (index, low, high) in &bounds {
        let Some(rows) = input.num_rows.get_value() else {
            continue;
        };
        let column = ColumnEstimate::new(&input.column_statistics[*index], *rows);
        let Some(range) = column.range else {
            continue;
        };
        let filter = Range::new(
            low.as_ref()
                .map_or(range.low, |(low, _)| *low)
                .max(range.low),
            high.as_ref()
                .map_or(range.high, |(high, _)| *high)
                .min(range.high),
        );
        selectivity *= if filter.low > filter.high {
            0.0
        } else {
            (1.0 - column.null_fraction.unwrap_or(0.0)) * range.overlap(&filter)
        };
    }
    let bounds = bounds
        .into_iter()
        .map(|(index, low, high)| (index, low.map(|(_, v)| v), high.map(|(_, v)| v)))
        .collect();
    (
        Some(LiteralRanges {
            selectivity,
            bounds,
        }),
        others,
    )
}

/// The column that `expr` compares with a literal for a range, and the range's low and high
/// ends, if the column's type is one that interval analysis does not cover and its range is known.
#[expect(clippy::type_complexity)]
fn literal_bound(
    expr: &dyn PhysicalExpr,
    input: &Statistics,
    schema: &Schema,
) -> Option<(
    usize,
    Option<(f64, ScalarValue)>,
    Option<(f64, ScalarValue)>,
)> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    // A cast of the column, as a comparison with a value of a wider type has, keeps its order.
    let (compared, value, op) = match binary.right().downcast_ref::<Literal>() {
        Some(value) if column_of(binary.left()).is_some() => (binary.left(), value, *binary.op()),
        _ => (
            binary.right(),
            binary.left().downcast_ref::<Literal>()?,
            binary.op().swap()?,
        ),
    };
    let column = column_of(compared)?;
    // DataFusion's interval analysis estimates the comparisons of a column of a type that it
    // covers, but not through a cast that may lose values (apache/datafusion#25531), such as the
    // cast of an integer to a double that a comparison with a double gives it.
    if compared.is::<Column>() && is_datatype_supported(schema.field(column.index()).data_type()) {
        return None;
    }
    let statistics = input.column_statistics.get(column.index())?;
    statistics.min_value.get_value().and_then(to_f64)?;
    statistics.max_value.get_value().and_then(to_f64)?;
    let bound = Some((to_f64(value.value())?, value.value().clone()));
    match op {
        Operator::Lt | Operator::LtEq => Some((column.index(), None, bound)),
        Operator::Gt | Operator::GtEq => Some((column.index(), bound, None)),
        _ => None,
    }
}

/// What a filter estimate needs to know about a column.
struct ColumnEstimate {
    range: Option<Range>,
    distinct: Option<f64>,
    null_fraction: Option<f64>,
}

impl ColumnEstimate {
    fn new(statistics: &ColumnStatistics, rows: usize) -> Self {
        let distinct = statistics.distinct_count.get_value().map(|&d| d as f64);
        let range = match (
            statistics.min_value.get_value().and_then(to_f64),
            statistics.max_value.get_value().and_then(to_f64),
        ) {
            (Some(low), Some(high)) if low <= high => Some(Range {
                low,
                high,
                distinct,
            }),
            _ => None,
        };
        let null_fraction = match statistics.null_count.get_value() {
            Some(_) if rows == 0 => Some(0.0),
            Some(&nulls) => Some((nulls as f64 / rows as f64).min(1.0)),
            None => None,
        };
        Self {
            range,
            distinct,
            null_fraction,
        }
    }

    fn non_null(&self) -> Self {
        Self {
            range: self.range,
            distinct: self.distinct,
            null_fraction: Some(0.0),
        }
    }
}

/// `a = b` keeps one pair in the larger distinct count of the two.
fn equality_selectivity(left: &ColumnEstimate, right: &ColumnEstimate) -> Option<f64> {
    let non_null = (1.0 - left.null_fraction?) * (1.0 - right.null_fraction?);
    Some(non_null / left.distinct?.max(right.distinct?).max(1.0))
}

/// `a < b` keeps the values of `a` below the range of `b`, the values of `a` in the overlap with
/// the values of `b` above the range of `a`, and half of the pairs within the overlap.
fn less_than_selectivity(left: &ColumnEstimate, right: &ColumnEstimate) -> Option<f64> {
    // The nulls of the two columns may be the same rows: count the larger fraction.
    let non_null = 1.0 - left.null_fraction?.max(right.null_fraction?);
    let (left, right) = (left.range?, right.range?);
    if left.low > right.high {
        return Some(0.0);
    }
    if left.high < right.low {
        return Some(non_null);
    }
    let left_overlap = left.overlap(&right);
    let left_below = if left.low < right.low {
        left.overlap(&Range::new(left.low, right.low))
            .min(1.0 - left_overlap)
    } else {
        0.0
    };
    let right_overlap = right.overlap(&left);
    let right_above = if left.high < right.high {
        right
            .overlap(&Range::new(left.high, right.high))
            .min(1.0 - right_overlap)
    } else {
        0.0
    };
    Some(
        non_null
            * (left_below
                + left_overlap * right_overlap * OVERLAPPING_RANGE_INEQUALITY_SELECTIVITY
                + left_overlap * right_above),
    )
}

/// The range of a column's values, as a number.
#[derive(Debug, Clone, Copy)]
struct Range {
    low: f64,
    high: f64,
    distinct: Option<f64>,
}

impl Range {
    fn new(low: f64, high: f64) -> Self {
        Self {
            low,
            high,
            distinct: None,
        }
    }

    /// The fraction of this range's values that fall into `other`.
    fn overlap(&self, other: &Range) -> f64 {
        if self.distinct == Some(0.0) || other.distinct == Some(0.0) {
            return 0.0;
        }
        if self.low == other.low && self.high == other.high {
            return 1.0;
        }
        let intersection = self.high.min(other.high) - self.low.max(other.low);
        if intersection < 0.0 {
            return 0.0;
        }
        if intersection == 0.0 {
            return 1.0 / self.distinct.unwrap_or(1.0).max(1.0);
        }
        let length = self.high - self.low;
        if let (Some(distinct), Some(other_distinct)) = (self.distinct, other.distinct)
            && intersection != length
            && distinct / length < DENSITY_THRESHOLD
        {
            return (other_distinct / distinct).min(1.0);
        }
        intersection / length
    }
}

/// A value as a number on the scale of its type, for the types whose order a number keeps.
pub(super) fn to_f64(value: &ScalarValue) -> Option<f64> {
    let value = match value {
        ScalarValue::Int8(v) => v.map(f64::from),
        ScalarValue::Int16(v) => v.map(f64::from),
        ScalarValue::Int32(v) | ScalarValue::Date32(v) => v.map(f64::from),
        ScalarValue::Int64(v) | ScalarValue::Date64(v) => v.map(|v| v as f64),
        ScalarValue::UInt8(v) => v.map(f64::from),
        ScalarValue::UInt16(v) => v.map(f64::from),
        ScalarValue::UInt32(v) => v.map(f64::from),
        ScalarValue::UInt64(v) => v.map(|v| v as f64),
        ScalarValue::Float32(v) => v.map(f64::from),
        ScalarValue::Float64(v) => *v,
        ScalarValue::Decimal128(v, _, scale) => v.map(|v| v as f64 / 10f64.powi(i32::from(*scale))),
        ScalarValue::TimestampSecond(v, _)
        | ScalarValue::TimestampMillisecond(v, _)
        | ScalarValue::TimestampMicrosecond(v, _)
        | ScalarValue::TimestampNanosecond(v, _) => v.map(|v| v as f64),
        _ => None,
    };
    value.filter(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{ColumnStatistics, Result, ScalarValue, Statistics};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion::physical_plan::test::exec::StatisticsExec;

    use crate::statistics::statistics_registry;
    use crate::statistics::tests::table;

    /// 1000 rows of dates `a` and `b` with the given ranges, one value per day.
    fn dates(a: (i32, i32), b: (i32, i32)) -> Arc<dyn ExecutionPlan> {
        let column = |(low, high): (i32, i32)| ColumnStatistics {
            min_value: Precision::Exact(ScalarValue::Date32(Some(low))),
            max_value: Precision::Exact(ScalarValue::Date32(Some(high))),
            distinct_count: Precision::Inexact((high - low + 1) as usize),
            null_count: Precision::Exact(0),
            ..ColumnStatistics::new_unknown()
        };
        let schema = Schema::new(vec![
            Field::new("a", DataType::Date32, false),
            Field::new("b", DataType::Date32, false),
        ]);
        let statistics = Statistics {
            num_rows: Precision::Exact(1000),
            total_byte_size: Precision::Absent,
            column_statistics: vec![column(a), column(b)],
        };
        Arc::new(StatisticsExec::new(statistics, schema))
    }

    fn compare(
        plan: &Arc<dyn ExecutionPlan>,
        left: usize,
        op: Operator,
        right: usize,
    ) -> Arc<dyn PhysicalExpr> {
        let column = |index: usize| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(plan.schema().field(index).name(), index))
        };
        Arc::new(BinaryExpr::new(column(left), op, column(right)))
    }

    fn filtered_rows(
        plan: Arc<dyn ExecutionPlan>,
        predicate: Arc<dyn PhysicalExpr>,
    ) -> Result<usize> {
        let filter: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(predicate, plan)?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(filter.as_ref(), &StatisticsArgs::new())?;
        Ok(*statistics.num_rows.get_value().unwrap_or(&usize::MAX))
    }

    #[test]
    fn inequalities_keep_half_the_pairs_of_equal_ranges() -> Result<()> {
        let plan = dates((0, 99), (0, 99));
        assert_eq!(
            filtered_rows(Arc::clone(&plan), compare(&plan, 0, Operator::Lt, 1))?,
            500
        );
        assert_eq!(
            filtered_rows(Arc::clone(&plan), compare(&plan, 0, Operator::Eq, 1))?,
            10
        );
        assert_eq!(
            filtered_rows(Arc::clone(&plan), compare(&plan, 0, Operator::NotEq, 1))?,
            990
        );
        Ok(())
    }

    #[test]
    fn inequalities_of_disjoint_ranges_keep_all_or_nothing() -> Result<()> {
        let plan = dates((0, 9), (20, 29));
        assert_eq!(
            filtered_rows(Arc::clone(&plan), compare(&plan, 0, Operator::Lt, 1))?,
            1000
        );
        assert_eq!(
            filtered_rows(Arc::clone(&plan), compare(&plan, 0, Operator::GtEq, 1))?,
            0
        );
        Ok(())
    }

    #[test]
    fn inequalities_count_the_values_beyond_the_overlap() -> Result<()> {
        // Receipt dates run from 2 days after the first commit date to 61 after the last.
        let plan = dates((28, 2490), (0, 2551));
        let rows = filtered_rows(Arc::clone(&plan), compare(&plan, 1, Operator::Gt, 0))?;
        assert!((500..=510).contains(&rows), "{rows}");
        Ok(())
    }

    #[test]
    fn other_conjuncts_keep_their_own_estimates() -> Result<()> {
        let plan = table("t", 1000, &[100, 100, 4]);
        let predicate = Arc::new(BinaryExpr::new(
            compare(&plan, 0, Operator::Lt, 1),
            Operator::And,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("t2", 2)),
                Operator::Eq,
                lit(1i64),
            )),
        ));
        assert_eq!(filtered_rows(plan, predicate)?, 125);
        Ok(())
    }
}
