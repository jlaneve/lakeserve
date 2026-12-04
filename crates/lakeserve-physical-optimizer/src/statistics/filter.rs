use std::sync::Arc;

use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::stats::Precision;
use datafusion::common::{ColumnStatistics, Result, ScalarValue, Statistics};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr, Literal};
use datafusion::physical_expr::utils::split_disjunction;
use datafusion::physical_expr::{PhysicalExpr, conjunction, split_conjunction};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::filter::{FilterExec, FilterExecBuilder, filter_statistics};
use datafusion::physical_plan::operator_statistics::{
    ExtendedStatistics, StatisticsProvider, StatisticsResult, ndv_after_selectivity,
};
use datafusion::physical_plan::statistics::StatisticsArgs;

use super::aggregate::aggregate_selectivity;
use super::comparison::{comparison_selectivity, literal_ranges, unknown_value_selectivity};
use super::pattern::{lineage_samples, pattern_selectivity, scan_samples};
use super::subquery::with_subquery_estimates;
use super::values::{ScanFiles, boolean_selectivity, compared_distinct, value_selectivity};

/// The selectivity, in percent, that DataFusion's filter estimate gives a predicate it cannot
/// analyze, as it estimates the filters of scans (`filter_statistics`).
const DEFAULT_SELECTIVITY: u8 = 20;

/// DataFusion's estimate of a filter (`FilterExec`'s own), with the distinct count of each column
/// thinned to the rows that pass the predicate before a fetch (see [`ndv_after_selectivity`]), as
/// DataFusion's former `FilterStatisticsProvider` estimated filters.
#[derive(Debug, Default)]
pub struct FilterStatisticsProvider;

impl StatisticsProvider for FilterStatisticsProvider {
    fn matches(&self, plan: &dyn ExecutionPlan) -> bool {
        plan.downcast_ref::<FilterExec>().is_some()
    }

    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let (Some(filter), [input, ..]) = (plan.downcast_ref::<FilterExec>(), child_stats) else {
            return Ok(StatisticsResult::Delegate);
        };
        let inputs = [Arc::clone(input.base_arc())];
        let args = StatisticsArgs::new();
        // The rows that pass the predicate, before the filter's fetch stops it.
        let unfetched = match filter.fetch() {
            Some(_) => {
                let unfetched = FilterExecBuilder::from(filter).with_fetch(None).build()?;
                unfetched.statistics_from_inputs(&inputs, &args)?
            }
            None => filter.statistics_from_inputs(&inputs, &args)?,
        };
        let mut statistics = match filter.fetch() {
            Some(_) => Arc::unwrap_or_clone(filter.statistics_from_inputs(&inputs, &args)?),
            None => Arc::unwrap_or_clone(Arc::clone(&unfetched)),
        };
        if let (Some(&input_rows), Some(&passed)) = (
            input.base().num_rows.get_value(),
            unfetched.num_rows.get_value(),
        ) && input_rows > 0
            && passed < input_rows
        {
            let selectivity = passed as f64 / input_rows as f64;
            let rows = statistics.num_rows.get_value().copied();
            for (column, thinned) in statistics
                .column_statistics
                .iter_mut()
                .zip(&unfetched.column_statistics)
            {
                if let Some(&distinct) = thinned.distinct_count.get_value() {
                    let distinct = ndv_after_selectivity(distinct, input_rows, selectivity);
                    // A fetch leaves no more distinct values than rows.
                    column.distinct_count =
                        Precision::Inexact(rows.map_or(distinct, |rows| distinct.min(rows)));
                }
            }
        }
        Ok(StatisticsResult::Computed(ExtendedStatistics::new(
            statistics,
        )))
    }
}

/// Estimates the conjuncts of filters that DataFusion's filter estimate cannot: comparisons of
/// two columns, patterns and functions of a string column, comparisons of aggregates, and
/// disjunctions. The other conjuncts are left to [`FilterStatisticsProvider`].
#[derive(Debug, Default)]
pub struct ConjunctStatisticsProvider;

impl StatisticsProvider for ConjunctStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let (Some(filter), [input]) = (plan.downcast_ref::<FilterExec>(), child_stats) else {
            return Ok(StatisticsResult::Delegate);
        };
        let schema = filter.input().schema();
        let samples = |column: &Column| lineage_samples(filter.input(), column.index());
        let files = filter
            .input()
            .downcast_ref::<DataSourceExec>()
            .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
            .map(|config| ScanFiles {
                config,
                output: true,
            });
        let conjuncts = Conjuncts {
            input: input.base(),
            schema: &schema,
            samples: &samples,
            aggregated: Some(filter.input()),
            files,
            default_selectivity: f64::from(filter.default_selectivity()) / 100.0,
        };
        let statistics = conjuncts.estimate(filter.predicate(), |rest| match rest {
            None => Ok(input.base().clone()),
            Some(rest) => {
                let rest = FilterExecBuilder::from(filter)
                    .with_predicate(rest)
                    .apply_projection(None)?
                    .build()?;
                match FilterStatisticsProvider.compute_statistics(&rest, child_stats)? {
                    StatisticsResult::Computed(statistics) => Ok(statistics.into()),
                    StatisticsResult::Delegate => Ok(input.base().clone()),
                }
            }
        })?;
        Ok(match statistics {
            Some(statistics) => StatisticsResult::Computed(ExtendedStatistics::new(
                statistics.project(filter.projection().as_ref()),
            )),
            None => StatisticsResult::Delegate,
        })
    }
}

/// Estimates the filters that Parquet scans apply as [`ConjunctStatisticsProvider`] estimates
/// filters, so that a filter pushed into a scan keeps its estimate. A scan's own estimate takes
/// DataFusion's filter estimate for its static conjuncts.
#[derive(Debug, Default)]
pub struct ScanStatisticsProvider;

impl StatisticsProvider for ScanStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        _child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let Some(scan) = plan.downcast_ref::<DataSourceExec>() else {
            return Ok(StatisticsResult::Delegate);
        };
        let Some(config) = scan.data_source().downcast_ref::<FileScanConfig>() else {
            return Ok(StatisticsResult::Delegate);
        };
        let source = &config.file_source;
        let Some(filter) = source.filter().filter(|_| source.applies_filter()) else {
            return Ok(StatisticsResult::Delegate);
        };
        let conjuncts = split_conjunction(&filter)
            .into_iter()
            .filter(|conjunct| is_static(conjunct))
            .cloned()
            .collect::<Vec<_>>();
        let Some(predicate) = conjunction_of(conjuncts) else {
            return Ok(StatisticsResult::Delegate);
        };
        let input = config.statistics();
        let schema = Arc::clone(source.table_schema().table_schema());
        let samples = |column: &Column| scan_samples(config, column.name());
        let files = Some(ScanFiles {
            config,
            output: false,
        });
        let conjuncts = Conjuncts {
            input: &input,
            schema: &schema,
            samples: &samples,
            aggregated: None,
            files,
            default_selectivity: f64::from(DEFAULT_SELECTIVITY) / 100.0,
        };
        let statistics = conjuncts.estimate(&predicate, |rest| match rest {
            None => Ok(input.clone()),
            Some(rest) => filter_statistics(&schema, input.clone(), &rest),
        })?;
        let Some(statistics) = statistics else {
            return Ok(StatisticsResult::Delegate);
        };
        let statistics = match source.projection() {
            Some(projection) => {
                projection.project_statistics(statistics, config.projected_schema()?.as_ref())?
            }
            None => statistics,
        };
        Ok(StatisticsResult::Computed(ExtendedStatistics::new(
            statistics,
        )))
    }
}

/// What estimating the conjuncts of a filter takes: the statistics and schema of its input, the
/// samples of its columns, the plan whose aggregates it may compare, if any, and the statistics
/// of the files a scan reads, if it is a scan.
struct Conjuncts<'a> {
    input: &'a Statistics,
    schema: &'a SchemaRef,
    samples: &'a dyn Fn(&Column) -> Result<Option<ArrayRef>>,
    aggregated: Option<&'a Arc<dyn ExecutionPlan>>,
    files: Option<ScanFiles<'a>>,
    default_selectivity: f64,
}

impl Conjuncts<'_> {
    /// The statistics of the rows that `predicate` keeps, if it has conjuncts that DataFusion's
    /// filter estimate cannot estimate: those estimated by their own selectivity, and the
    /// others by `rest`, given their conjunction.
    fn estimate(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        rest: impl FnOnce(Option<Arc<dyn PhysicalExpr>>) -> Result<Statistics>,
    ) -> Result<Option<Statistics>> {
        let mut selectivity = 1.0;
        let mut estimated = false;
        let mut others = vec![];
        for conjunct in split_conjunction(predicate) {
            match self.conjunct(conjunct)? {
                Some(value) => {
                    selectivity *= value;
                    estimated = true;
                }
                None => others.push(Arc::clone(conjunct)),
            }
        }
        let (ranges, others) = literal_ranges(others, self.input, self.schema);
        if let Some(ranges) = &ranges {
            selectivity *= ranges.selectivity;
            estimated = true;
        }
        if !estimated {
            return Ok(None);
        }
        let statistics = rest(conjunction_of(others))?;
        let mut statistics = with_selectivity(statistics, selectivity);
        for (index, values) in compared_distinct(split_conjunction(predicate)) {
            if let Some(column) = statistics.column_statistics.get_mut(index)
                && column
                    .distinct_count
                    .get_value()
                    .is_none_or(|&distinct| distinct > values)
            {
                column.distinct_count = Precision::Inexact(values);
            }
        }
        for (index, low, high) in ranges.into_iter().flat_map(|ranges| ranges.bounds) {
            let Some(column) = statistics.column_statistics.get_mut(index) else {
                continue;
            };
            // The rows kept lie within the bounds, as interval analysis narrows a column's range.
            if let Some(low) = low
                && column
                    .min_value
                    .get_value()
                    .is_none_or(|min| min.partial_cmp(&low).is_some_and(|o| o.is_lt()))
            {
                column.min_value = Precision::Inexact(low);
            }
            if let Some(high) = high
                && column
                    .max_value
                    .get_value()
                    .is_none_or(|max| max.partial_cmp(&high).is_some_and(|o| o.is_gt()))
            {
                column.max_value = Precision::Inexact(high);
            }
        }
        Ok(Some(statistics))
    }

    /// The fraction of rows `conjunct` keeps, if DataFusion's filter estimate cannot estimate
    /// it: a comparison with literals that value frequencies or files of a single value answer, a
    /// comparison of two columns, a pattern of a sampled column, a comparison of an aggregate, a
    /// comparison with a scalar subquery as with the estimate of its value, or else as with a
    /// value unknown when planning, a test of a boolean column as one of its two values, or a
    /// disjunction.
    fn conjunct(&self, conjunct: &Arc<dyn PhysicalExpr>) -> Result<Option<f64>> {
        // An estimate that can't stand in for its subquery leaves the comparison unknown.
        if let Some(conjunct) = with_subquery_estimates(conjunct)?
            && let Ok(value) = self.predicate(&conjunct)
        {
            return Ok(Some(value));
        }
        if let Some(files) = &self.files
            && let Some(value) = value_selectivity(conjunct.as_ref(), self.input, files)
        {
            return Ok(Some(value));
        }
        if let Some(value) = comparison_selectivity(conjunct.as_ref(), self.input) {
            return Ok(Some(value));
        }
        if let Some(value) = pattern_selectivity(
            conjunct,
            self.schema,
            self.samples,
            self.default_selectivity,
        )? {
            return Ok(Some(value));
        }
        if let Some(plan) = self.aggregated
            && let Some(value) = aggregate_selectivity(conjunct, plan, self.input)?
        {
            return Ok(Some(value));
        }
        if let Some(value) = unknown_value_selectivity(conjunct.as_ref(), self.input) {
            return Ok(Some(value));
        }
        if let Some(value) = boolean_selectivity(conjunct.as_ref(), self.input) {
            return Ok(Some(value));
        }
        let terms = split_disjunction(conjunct);
        if terms.len() > 1 {
            return Ok(Some(self.disjunction(&terms)?));
        }
        Ok(None)
    }

    /// The fraction of rows that some of `terms` keeps, taking them as independent, as
    /// PostgreSQL and Spark estimate disjunctions: each term is estimated as a predicate of
    /// its own, where DataFusion's interval analysis would give up on the whole disjunction.
    fn disjunction(&self, terms: &[&Arc<dyn PhysicalExpr>]) -> Result<f64> {
        let mut none = 1.0;
        for term in terms {
            none *= 1.0 - self.predicate(term)?;
        }
        Ok(1.0 - none)
    }

    /// The fraction of rows `predicate` keeps: its conjuncts that DataFusion's filter estimate
    /// cannot estimate by their own selectivity, and the others by that estimate.
    fn predicate(&self, predicate: &Arc<dyn PhysicalExpr>) -> Result<f64> {
        let mut selectivity = 1.0;
        let mut others = vec![];
        for conjunct in split_conjunction(predicate) {
            match self.conjunct(conjunct)? {
                Some(value) => selectivity *= value,
                None => others.push(Arc::clone(conjunct)),
            }
        }
        let (ranges, others) = literal_ranges(others, self.input, self.schema);
        selectivity *= ranges.map_or(1.0, |ranges| ranges.selectivity);
        if let Some(others) = conjunction_of(others) {
            selectivity *= self.filtered_fraction(&others)?;
        }
        Ok(selectivity)
    }

    /// The fraction of rows that DataFusion's filter estimate keeps of `predicate`.
    fn filtered_fraction(&self, predicate: &Arc<dyn PhysicalExpr>) -> Result<f64> {
        let filtered = filter_statistics(self.schema, self.input.clone(), predicate)?;
        Ok(
            match (
                self.input.num_rows.get_value(),
                filtered.num_rows.get_value(),
            ) {
                (Some(&rows), Some(&kept)) if rows > 0 => (kept as f64 / rows as f64).min(1.0),
                _ => self.default_selectivity,
            },
        )
    }
}

/// The conjunction of `conjuncts`, if there are any.
fn conjunction_of(conjuncts: Vec<Arc<dyn PhysicalExpr>>) -> Option<Arc<dyn PhysicalExpr>> {
    (!conjuncts.is_empty()).then(|| conjunction(conjuncts))
}

/// Whether a conjunct of a scan's filter holds when the scan is planned, unlike the dynamic
/// filters that joins fill while they run.
fn is_static(conjunct: &Arc<dyn PhysicalExpr>) -> bool {
    conjunct
        .downcast_ref::<DynamicFilterPhysicalExpr>()
        .is_none()
        && !conjunct
            .downcast_ref::<Literal>()
            .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
}

/// `statistics` of the rows a further filter of `selectivity` keeps, its distinct counts thinned
/// as DataFusion's [`FilterStatisticsProvider`] thins them.
fn with_selectivity(statistics: Statistics, selectivity: f64) -> Statistics {
    let selectivity = selectivity.clamp(0.0, 1.0);
    let rows = statistics.num_rows.get_value().copied();
    let scaled = |count: Precision<usize>| {
        count.get_value().map_or(Precision::Absent, |&count| {
            Precision::Inexact((count as f64 * selectivity).round() as usize)
        })
    };
    let column_statistics = statistics
        .column_statistics
        .into_iter()
        .map(|column| ColumnStatistics {
            null_count: scaled(column.null_count),
            distinct_count: match (column.distinct_count.get_value(), rows) {
                (Some(&distinct), Some(rows)) => {
                    Precision::Inexact(ndv_after_selectivity(distinct, rows, selectivity))
                }
                _ => column.distinct_count.to_inexact(),
            },
            byte_size: scaled(column.byte_size),
            sum_value: Precision::Absent,
            min_value: column.min_value.to_inexact(),
            max_value: column.max_value.to_inexact(),
        })
        .collect();
    Statistics {
        num_rows: scaled(statistics.num_rows),
        total_byte_size: scaled(statistics.total_byte_size),
        column_statistics,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{
        ColumnStatistics, Result, ScalarValue, Statistics, internal_datafusion_err,
    };
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, FileSource, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::logical_expr::Operator;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, CastExpr, Column, NotExpr, lit};
    use datafusion::physical_expr::projection::{ProjectionExpr, ProjectionExprs};
    use datafusion::physical_expr::scalar_subquery::ScalarSubqueryExpr;
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion::physical_plan::test::exec::StatisticsExec;

    use crate::statistics::statistics_registry;
    use crate::statistics::tests::table;

    fn binary(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, op, right))
    }

    fn equals(name: &str, index: usize, value: i64) -> Arc<dyn PhysicalExpr> {
        binary(Arc::new(Column::new(name, index)), Operator::Eq, lit(value))
    }

    fn filtered_rows(predicate: Arc<dyn PhysicalExpr>) -> Result<usize> {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(
            predicate,
            table("t", 100_000, &[100, 4]),
        )?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        Ok(*statistics.num_rows.get_value().unwrap_or(&usize::MAX))
    }

    #[test]
    fn comparisons_with_unknown_values_take_postgres_defaults() -> Result<()> {
        let unknown = || -> Arc<dyn PhysicalExpr> {
            Arc::new(ScalarSubqueryExpr::new(
                DataType::Int64,
                true,
                SubqueryIndex::new(0),
                ScalarSubqueryResults::new(1),
            ))
        };
        let t0 = || -> Arc<dyn PhysicalExpr> { Arc::new(Column::new("t0", 0)) };
        // A third of the rows, and one of the 100 values.
        assert_eq!(
            filtered_rows(binary(t0(), Operator::Gt, unknown()))?,
            33_333
        );
        assert_eq!(filtered_rows(binary(unknown(), Operator::Eq, t0()))?, 1000);
        Ok(())
    }

    #[test]
    fn tests_of_a_boolean_column_without_counts_keep_one_of_its_values() -> Result<()> {
        let input: Arc<dyn ExecutionPlan> = Arc::new(StatisticsExec::new(
            Statistics {
                num_rows: Precision::Exact(100_000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    null_count: Precision::Exact(10_000),
                    ..ColumnStatistics::new_unknown()
                }],
            },
            Schema::new(vec![Field::new("b", DataType::Boolean, true)]),
        ));
        let rows = |predicate: Arc<dyn PhysicalExpr>| -> Result<Option<usize>> {
            let plan: Arc<dyn ExecutionPlan> =
                Arc::new(FilterExec::try_new(predicate, Arc::clone(&input))?);
            let statistics = StatisticsContext::new_with_registry(statistics_registry())
                .compute(plan.as_ref(), &StatisticsArgs::new())?;
            Ok(statistics.num_rows.get_value().copied())
        };
        let b = || -> Arc<dyn PhysicalExpr> { Arc::new(Column::new("b", 0)) };
        // Half of the rows that are not null, where DataFusion takes a fifth of all of them.
        assert_eq!(rows(b())?, Some(45_000));
        assert_eq!(rows(Arc::new(NotExpr::new(b())))?, Some(45_000));
        Ok(())
    }

    #[test]
    fn scans_keep_the_files_holding_only_the_value() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "status",
            DataType::Utf8,
            false,
        )]));
        let file = |name: &str, min: &str, max: &str| {
            let statistics = Statistics {
                num_rows: Precision::Exact(1000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    min_value: Precision::Exact(ScalarValue::from(min)),
                    max_value: Precision::Exact(ScalarValue::from(max)),
                    ..ColumnStatistics::new_unknown()
                }],
            };
            PartitionedFile::new(name, 100).with_statistics(Arc::new(statistics))
        };
        let predicate = binary(Arc::new(Column::new("status", 0)), Operator::Eq, lit("F"));
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_pushdown_filters(true)
            .with_predicate(predicate);
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(file("finished", "F", "F"))
                .with_file(file("mixed", "F", "P"))
                .with_file(file("open", "O", "O"))
                .with_statistics(Statistics {
                    num_rows: Precision::Exact(3000),
                    total_byte_size: Precision::Absent,
                    column_statistics: vec![ColumnStatistics {
                        distinct_count: Precision::Inexact(3),
                        ..ColumnStatistics::new_unknown()
                    }],
                })
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config.clone());
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        // The first file's rows and a third of the second's.
        assert_eq!(statistics.num_rows, Precision::Inexact(1333));
        // The same filter above a scan that casts the column.
        let cast = Arc::new(CastExpr::new(
            Arc::new(Column::new("status", 0)),
            DataType::LargeUtf8,
            None,
        ));
        let source = ParquetSource::new(Arc::clone(&schema))
            .try_pushdown_projection(&ProjectionExprs::new([ProjectionExpr::new(cast, "s")]))?
            .ok_or_else(|| internal_datafusion_err!("Parquet scans project expressions"))?;
        let scan = FileScanConfigBuilder::from(config)
            .with_source(source)
            .build();
        let predicate = binary(
            Arc::new(Column::new("s", 0)),
            Operator::Eq,
            lit(ScalarValue::LargeUtf8(Some("F".to_string()))),
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(
            predicate,
            DataSourceExec::from_data_source(scan),
        )?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(statistics.num_rows, Precision::Inexact(1333));
        Ok(())
    }

    #[test]
    fn decimal_ranges_keep_their_overlap_with_the_column() -> Result<()> {
        let schema = Schema::new(vec![Field::new("d", DataType::Decimal128(10, 2), false)]);
        let decimal = |cents: i128| ScalarValue::Decimal128(Some(cents), 10, 2);
        let input: Arc<dyn ExecutionPlan> = Arc::new(StatisticsExec::new(
            Statistics {
                num_rows: Precision::Exact(1000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    min_value: Precision::Exact(decimal(0)),
                    max_value: Precision::Exact(decimal(10)),
                    null_count: Precision::Exact(0),
                    distinct_count: Precision::Inexact(11),
                    ..ColumnStatistics::new_unknown()
                }],
            },
            schema,
        ));
        let rows = |predicate| -> Result<Option<usize>> {
            let plan: Arc<dyn ExecutionPlan> =
                Arc::new(FilterExec::try_new(predicate, Arc::clone(&input))?);
            let statistics = StatisticsContext::new_with_registry(statistics_registry())
                .compute(plan.as_ref(), &StatisticsArgs::new())?;
            Ok(statistics.num_rows.get_value().copied())
        };
        let d = || -> Arc<dyn PhysicalExpr> { Arc::new(Column::new("d", 0)) };
        // Above 0.05 of 0.00 to 0.10, compared as a wider decimal.
        let wider = Arc::new(CastExpr::new(d(), DataType::Decimal128(19, 6), None));
        let above = binary(
            wider,
            Operator::Gt,
            lit(ScalarValue::Decimal128(Some(50_000), 19, 6)),
        );
        assert_eq!(rows(above)?, Some(500));
        // Between 0.05 and 0.07 of 0.00 to 0.10, one range of the column.
        let between = binary(
            binary(d(), Operator::GtEq, lit(decimal(5))),
            Operator::And,
            binary(lit(decimal(7)), Operator::GtEq, d()),
        );
        assert_eq!(rows(between)?, Some(200));
        assert_eq!(rows(binary(d(), Operator::Lt, lit(decimal(-1))))?, Some(0));
        Ok(())
    }

    #[test]
    fn disjunctions_add_their_terms() -> Result<()> {
        // Each term keeps 1/100 * 1/4 of the rows: 1 - (1 - 1/400)^2 of 100,000.
        let first = binary(equals("t0", 0, 1), Operator::And, equals("t1", 1, 1));
        let second = binary(equals("t0", 0, 2), Operator::And, equals("t1", 1, 2));
        assert_eq!(filtered_rows(binary(first, Operator::Or, second))?, 499);
        // Ranges of one column: 9 and 10 of its 100 values.
        let low = binary(Arc::new(Column::new("t0", 0)), Operator::Lt, lit(10i64));
        let high = binary(Arc::new(Column::new("t0", 0)), Operator::Gt, lit(90i64));
        let rows = filtered_rows(binary(low, Operator::Or, high))?;
        assert!((16_000..=20_000).contains(&rows), "{rows}");
        Ok(())
    }
}
