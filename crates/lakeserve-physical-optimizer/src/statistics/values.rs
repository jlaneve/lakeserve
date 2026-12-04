//! Estimates of a scan's comparisons of a column with literals (`c = v`, `c IN (v, ...)`,
//! `c <> v`) from how often the table holds each value and how its files hold them.
//!
//! A table's statistics may count its columns' frequent values ([`ValueFrequencies`]), as
//! PostgreSQL's `ANALYZE` keeps a column's most common values: a value's rows are then its count,
//! and the others share what the frequent ones leave, as in PostgreSQL's `var_eq_const`. Those rows
//! lie in the files whose bounds may hold the value: a scan keeps those of the files it reads, all
//! the rows of files that hold no other value, and its share of the rest. The share keeps a scan
//! that pruned files by the value itself from diluting the value over the files that cannot hold
//! it, as a scan pruned by an unrelated column keeps the table's frequency.

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{ScalarValue, Statistics};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, InListExpr, Literal, NotExpr};
use lakeserve_common_datafusion::scan::{ColumnFrequencies, RowGroupStatistics, ValueFrequencies};

use super::comparison::column_of;

/// The files a scan reads, for a filter of the table's columns or of the scan's output.
#[derive(Clone, Copy)]
pub(super) struct ScanFiles<'a> {
    pub config: &'a FileScanConfig,
    pub output: bool,
}

impl ScanFiles<'_> {
    /// The table column that the filter's column `index` reads, possibly cast.
    fn column(&self, index: usize) -> Option<usize> {
        match self.config.file_source.projection() {
            Some(projection) if self.output => {
                column_of(&projection.iter().nth(index)?.expr).map(Column::index)
            }
            _ => Some(index),
        }
    }

    /// The statistics of each file, or row group read as a file, if it has them.
    fn statistics(&self) -> impl Iterator<Item = Option<&Statistics>> {
        self.config
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .map(|file| match &file.statistics {
                Some(statistics) => Some(statistics.as_ref()),
                None => file
                    .extensions
                    .get::<RowGroupStatistics>()
                    .map(|row_group| row_group.0.as_ref()),
            })
    }

    /// The frequencies of the table column `index`'s values, if the table's statistics count them.
    fn frequencies(&self, index: usize) -> Option<&ColumnFrequencies> {
        let name = self
            .config
            .file_source
            .table_schema()
            .table_schema()
            .field(index)
            .name();
        self.config
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .next()?
            .extensions
            .get::<ValueFrequencies>()?
            .get(name)
    }
}

/// The fraction of rows that `conjunct` keeps if it compares a column of `files` with literals:
/// from the column's value frequencies if the table's statistics count them, and otherwise for an
/// equality that some files answer by holding only its value, from those files and one of the
/// column's distinct values of the others.
pub(super) fn value_selectivity(
    conjunct: &dyn PhysicalExpr,
    input: &Statistics,
    files: &ScanFiles,
) -> Option<f64> {
    let (column, values, negated) = compared_literals(conjunct)?;
    let file_column = files.column(column.index())?;
    let statistics = input.column_statistics.get(column.index())?;
    let distinct = statistics.distinct_count.get_value().copied();
    let frequencies = files.frequencies(file_column);
    if frequencies.is_none() && (negated || values.len() != 1) {
        return None;
    }
    let mut rows = 0.0;
    let mut kept = 0.0;
    let mut single_value_files = false;
    let mut layouts = values
        .iter()
        .map(|value| {
            // Bounds and counts have the table column's type, which a scan may cast.
            let value = match frequencies.and_then(|f| f.frequent.first()) {
                Some((counted, _)) => value.cast_to(&counted.data_type()).ok()?,
                None => match bound_type(files, file_column) {
                    Some(data_type) => value.cast_to(&data_type).ok()?,
                    None => value.clone(),
                },
            };
            Some((value, FileLayout::default()))
        })
        .collect::<Option<Vec<_>>>()?;
    for file in files.statistics() {
        let file = file?;
        let file_rows = *file.num_rows.get_value()? as f64;
        rows += file_rows;
        let bounds = file.column_statistics.get(file_column)?;
        for (value, layout) in &mut layouts {
            match (bounds.min_value.get_value(), bounds.max_value.get_value()) {
                (Some(min), Some(max)) if min == value && max == value => {
                    layout.single += file_rows;
                    single_value_files = true;
                }
                (Some(min), Some(max))
                    if min.partial_cmp(value)?.is_gt() || max.partial_cmp(value)?.is_lt() => {}
                _ => layout.other += file_rows,
            }
        }
    }
    if rows == 0.0 {
        return None;
    }
    for (value, layout) in &layouts {
        kept += match frequencies {
            Some(frequencies) => layout.rows_holding(frequencies, value, distinct, rows)?,
            None if single_value_files => layout.single + layout.other / distinct?.max(1) as f64,
            None => return None,
        };
    }
    let kept = kept.min(rows);
    let kept = if negated {
        let nulls = statistics
            .null_count
            .get_value()
            .zip(input.num_rows.get_value())
            .map_or(0.0, |(&nulls, &total)| {
                rows * nulls as f64 / (total.max(1)) as f64
            });
        (rows - kept - nulls).max(0.0)
    } else {
        // As PostgreSQL keeps at least one row of an estimate.
        kept.max(1.0)
    };
    Some((kept / rows).min(1.0))
}

/// The rows of a scan's files that hold no other value than one in a column, and that may hold
/// it among others.
#[derive(Debug, Default, Clone, Copy)]
struct FileLayout {
    single: f64,
    other: f64,
}

impl FileLayout {
    /// The rows of these files holding `value`, of the `rows` of all the scan's files.
    fn rows_holding(
        &self,
        frequencies: &ColumnFrequencies,
        value: &ScalarValue,
        distinct: Option<usize>,
        rows: f64,
    ) -> Option<f64> {
        let held = table_rows_holding(frequencies, value, distinct)?;
        let table = frequencies
            .files
            .iter()
            .find_map(|(compared, rows)| (compared == value).then_some(*rows));
        Some(match table {
            // The value's rows outside the table's files of only it lie in the other files that
            // may hold it; the scan reads its share of those.
            Some(table) => {
                let (only, may_hold) = (table.hold_only as f64, table.may_hold as f64);
                let share = if may_hold > only {
                    ((held - only) / (may_hold - only)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.single + self.other * share
            }
            None => held * rows / (frequencies.table_rows.max(1)) as f64,
        })
    }
}

/// The rows of the table now that hold `value`, from the counts of its statistics, scaled to the
/// rows it has now: a frequent value's count, and otherwise an even share of what the frequent
/// values leave among the column's other distinct values, none if every value was counted.
fn table_rows_holding(
    frequencies: &ColumnFrequencies,
    value: &ScalarValue,
    distinct: Option<usize>,
) -> Option<f64> {
    if frequencies.rows == 0 {
        return None;
    }
    // Each value counted stands for `stride` values of the rows then.
    let scale =
        frequencies.stride.max(1) as f64 * frequencies.table_rows as f64 / frequencies.rows as f64;
    let error = frequencies.max_error as f64;
    if let Some((_, count)) = frequencies.frequent.iter().find(|(v, _)| v == value) {
        return Some((*count as f64 + error / 2.0) * scale);
    }
    if frequencies.max_error == 0 && frequencies.stride <= 1 {
        return Some(0.0);
    }
    let frequent = frequencies
        .frequent
        .iter()
        .map(|(_, count)| *count)
        .sum::<u64>();
    let rest = frequencies.counted.saturating_sub(frequent) as f64;
    let others = distinct?.saturating_sub(frequencies.frequent.len()).max(1) as f64;
    // A value that the sketch, counting exactly, never met in its sample is rarer than one
    // value of the sample.
    let bound = if frequencies.max_error == 0 {
        1.0
    } else {
        error
    };
    Some((rest / others).min(bound) * scale)
}

/// The type of the bounds that `files` keep of table column `column`.
fn bound_type(files: &ScanFiles, column: usize) -> Option<DataType> {
    files.statistics().find_map(|file| {
        Some(
            file?
                .column_statistics
                .get(column)?
                .min_value
                .get_value()?
                .data_type(),
        )
    })
}

/// The distinct values that the comparisons of columns with literals among `conjuncts` leave each
/// column, as many as the literals an equality or a list compares the column with, as
/// PostgreSQL's estimates of the groups of filtered rows take them.
pub(super) fn compared_distinct<'a>(
    conjuncts: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
) -> Vec<(usize, usize)> {
    conjuncts
        .into_iter()
        .filter_map(|conjunct| {
            let (column, values, negated) = compared_literals(conjunct.as_ref())?;
            (!negated).then(|| (column.index(), values.len()))
        })
        .collect()
}

/// The column and literals that `conjunct` compares, and whether it keeps the rows that hold none
/// of them: `c = v`, `v = c`, `c IN (v, ...)`, `c <> v`, and of a boolean column `c`, which
/// is `c = true`, and `NOT c`, which is `c = false`.
fn compared_literals(conjunct: &dyn PhysicalExpr) -> Option<(&Column, Vec<ScalarValue>, bool)> {
    if let Some(column) = boolean_column(conjunct) {
        let value = conjunct.downcast_ref::<NotExpr>().is_none();
        return Some((column, vec![ScalarValue::Boolean(Some(value))], false));
    }
    let literal = |expr: &dyn PhysicalExpr| {
        expr.downcast_ref::<Literal>()
            .map(|literal| literal.value().clone())
            .filter(|value| !value.is_null())
    };
    if let Some(binary) = conjunct.downcast_ref::<BinaryExpr>() {
        let negated = match binary.op() {
            Operator::Eq => false,
            Operator::NotEq => true,
            _ => return None,
        };
        let (column, value) = match (column_of(binary.left()), literal(binary.right().as_ref())) {
            (Some(column), Some(value)) => (column, value),
            _ => (column_of(binary.right())?, literal(binary.left().as_ref())?),
        };
        return Some((column, vec![value], negated));
    }
    let list = conjunct.downcast_ref::<InListExpr>()?;
    if list.negated() {
        return None;
    }
    let values = list
        .list()
        .iter()
        .map(|value| literal(value.as_ref()))
        .collect::<Option<Vec<_>>>()?;
    Some((column_of(list.expr())?, values, false))
}

/// The boolean column that `conjunct` tests, `c` or `NOT c`, as a filter's conjunct.
fn boolean_column(conjunct: &dyn PhysicalExpr) -> Option<&Column> {
    match conjunct.downcast_ref::<NotExpr>() {
        Some(not) => not.arg().downcast_ref::<Column>(),
        None => conjunct.downcast_ref::<Column>(),
    }
}

/// The fraction of rows that `c` or `NOT c` keeps of a boolean column `c` whose values neither
/// frequencies nor files tell: one of its two values, of the rows that are not null, where
/// DataFusion's filter estimate takes it for a predicate it cannot analyze.
pub(super) fn boolean_selectivity(conjunct: &dyn PhysicalExpr, input: &Statistics) -> Option<f64> {
    let column = boolean_column(conjunct)?;
    let nulls = input
        .column_statistics
        .get(column.index())?
        .null_count
        .get_value()
        .zip(input.num_rows.get_value())
        .map_or(0.0, |(&nulls, &rows)| nulls as f64 / rows.max(1) as f64);
    Some((1.0 - nulls).clamp(0.0, 1.0) / 2.0)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{ColumnStatistics, Result};
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::physical_expr::expressions::{in_list, lit};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use lakeserve_common_datafusion::scan::FileRows;

    use super::*;
    use crate::statistics::statistics_registry;

    /// Line items' return flags: 4000 rows, of which 900 are returned (`R`), 900 accepted (`A`)
    /// and 2200 not yet (`N`); half the rows are in files of only `N`.
    fn frequencies(may_hold: u64) -> ValueFrequencies {
        let flag = ScalarValue::from;
        ValueFrequencies(vec![(
            "flag".to_string(),
            ColumnFrequencies {
                rows: 4000,
                counted: 4000,
                frequent: vec![(flag("N"), 2200), (flag("R"), 900), (flag("A"), 900)],
                max_error: 0,
                stride: 1,
                table_rows: 4000,
                files: [("R", may_hold), ("A", may_hold), ("N", 4000)]
                    .into_iter()
                    .map(|(value, may_hold)| {
                        let hold_only = if value == "N" { 2000 } else { 0 };
                        (
                            flag(value),
                            FileRows {
                                may_hold,
                                hold_only,
                            },
                        )
                    })
                    .collect(),
            },
        )])
    }

    /// The rows that a scan of `files` mixed files of 1000 rows each keeps of `predicate`.
    fn scanned_rows(
        files: usize,
        frequencies: ValueFrequencies,
        predicate: Arc<dyn PhysicalExpr>,
    ) -> Result<Precision<usize>> {
        let schema = Arc::new(Schema::new(vec![Field::new("flag", DataType::Utf8, false)]));
        let frequencies = Arc::new(frequencies);
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_pushdown_filters(true)
            .with_predicate(predicate);
        let mut builder =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_statistics(Statistics {
                    num_rows: Precision::Exact(1000 * files),
                    total_byte_size: Precision::Absent,
                    column_statistics: vec![ColumnStatistics {
                        distinct_count: Precision::Inexact(3),
                        null_count: Precision::Exact(0),
                        ..ColumnStatistics::new_unknown()
                    }],
                });
        for index in 0..files {
            let statistics = Statistics {
                num_rows: Precision::Exact(1000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    min_value: Precision::Exact(ScalarValue::from("A")),
                    max_value: Precision::Exact(ScalarValue::from("R")),
                    ..ColumnStatistics::new_unknown()
                }],
            };
            let mut file = PartitionedFile::new(format!("f{index}"), 100)
                .with_statistics(Arc::new(statistics));
            file.extensions.insert_arc(Arc::clone(&frequencies));
            builder = builder.with_file(file);
        }
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(builder.build());
        Ok(StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?
            .num_rows)
    }

    fn flag() -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new("flag", 0))
    }

    fn equals(value: &str) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(flag(), Operator::Eq, lit(value)))
    }

    #[test]
    fn scans_of_the_files_that_may_hold_a_value_keep_all_its_rows() -> Result<()> {
        // The scan reads the two files that may hold `R`: all 900 returned items.
        assert_eq!(
            scanned_rows(2, frequencies(2000), equals("R"))?,
            Precision::Inexact(900)
        );
        let schema = Schema::new(vec![Field::new("flag", DataType::Utf8, false)]);
        let either = in_list(flag(), vec![lit("R"), lit("A")], &false, &schema)?;
        assert_eq!(
            scanned_rows(2, frequencies(2000), either)?,
            Precision::Inexact(1800)
        );
        let not_accepted = Arc::new(BinaryExpr::new(flag(), Operator::NotEq, lit("A")));
        assert_eq!(
            scanned_rows(2, frequencies(2000), not_accepted)?,
            Precision::Inexact(1100)
        );
        Ok(())
    }

    #[test]
    fn scans_pruned_by_other_columns_keep_their_share_of_a_value() -> Result<()> {
        // Every file of the table may hold `R`: the scan's one file holds a quarter of its rows.
        assert_eq!(
            scanned_rows(1, frequencies(4000), equals("R"))?,
            Precision::Inexact(225)
        );
        Ok(())
    }

    /// The rows that a scan of four mixed files of 1000 rows each keeps of `predicate` of a
    /// boolean column `exposed`, true in 3200 of them.
    fn scanned_booleans(predicate: Arc<dyn PhysicalExpr>) -> Result<Precision<usize>> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "exposed",
            DataType::Boolean,
            false,
        )]));
        let frequencies = Arc::new(ValueFrequencies(vec![(
            "exposed".to_string(),
            ColumnFrequencies {
                rows: 4000,
                counted: 4000,
                frequent: vec![
                    (ScalarValue::from(true), 3200),
                    (ScalarValue::from(false), 800),
                ],
                max_error: 0,
                stride: 1,
                table_rows: 4000,
                files: [true, false]
                    .into_iter()
                    .map(|value| {
                        let rows = FileRows {
                            may_hold: 4000,
                            hold_only: 0,
                        };
                        (ScalarValue::from(value), rows)
                    })
                    .collect(),
            },
        )]));
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_pushdown_filters(true)
            .with_predicate(predicate);
        let mut builder =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_statistics(Statistics {
                    num_rows: Precision::Exact(4000),
                    total_byte_size: Precision::Absent,
                    column_statistics: vec![ColumnStatistics {
                        distinct_count: Precision::Inexact(2),
                        null_count: Precision::Exact(0),
                        ..ColumnStatistics::new_unknown()
                    }],
                });
        for index in 0..4 {
            let statistics = Statistics {
                num_rows: Precision::Exact(1000),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    min_value: Precision::Exact(ScalarValue::from(false)),
                    max_value: Precision::Exact(ScalarValue::from(true)),
                    ..ColumnStatistics::new_unknown()
                }],
            };
            let mut file = PartitionedFile::new(format!("f{index}"), 100)
                .with_statistics(Arc::new(statistics));
            file.extensions.insert_arc(Arc::clone(&frequencies));
            builder = builder.with_file(file);
        }
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(builder.build());
        Ok(StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?
            .num_rows)
    }

    #[test]
    fn tests_of_a_boolean_column_keep_the_rows_of_its_value() -> Result<()> {
        let exposed = || -> Arc<dyn PhysicalExpr> { Arc::new(Column::new("exposed", 0)) };
        assert_eq!(scanned_booleans(exposed())?, Precision::Inexact(3200));
        assert_eq!(
            scanned_booleans(Arc::new(NotExpr::new(exposed())))?,
            Precision::Inexact(800)
        );
        Ok(())
    }

    #[test]
    fn values_not_counted_are_held_by_no_row_if_every_value_was_counted() -> Result<()> {
        // As PostgreSQL, at least one row.
        assert_eq!(
            scanned_rows(2, frequencies(2000), equals("X"))?,
            Precision::Inexact(1)
        );
        Ok(())
    }
}
