use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, RecordBatch};
use datafusion::arrow::compute::{cast, concat};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::ExecutionPlan;
use lakeserve_common_datafusion::scan::{ColumnSamples, parquet_scan, sampled_column};

use super::comparison::column_of;
use super::domain::base_column;

/// Samples of fewer values than this leave a conjunct to the default selectivity, and samples of
/// up to [`TRUSTED_SAMPLE_VALUES`] values are blended with it, as PostgreSQL's `patternsel`
/// treats histograms.
const MIN_SAMPLE_VALUES: usize = 10;

/// Samples of at least this many values estimate a conjunct by themselves.
const TRUSTED_SAMPLE_VALUES: usize = 100;

/// The fraction of rows `conjunct` keeps if it tests a string column of `input` by a pattern
/// or a function: the fraction of the column's sampled values it keeps, as PostgreSQL's
/// `patternsel` evaluates a pattern on the histogram of a column. The samples are rows of a few
/// files, which planning reads for such conjuncts ([`ColumnSamples`]).
pub(super) fn pattern_selectivity(
    conjunct: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
    samples: &dyn Fn(&Column) -> Result<Option<ArrayRef>>,
    default_selectivity: f64,
) -> Result<Option<f64>> {
    let Some(column) = sampled_column(conjunct, schema) else {
        return Ok(None);
    };
    let Some(values) = samples(&column)? else {
        return Ok(None);
    };
    if values.len() < MIN_SAMPLE_VALUES {
        return Ok(None);
    }
    // An estimate that cannot evaluate the conjunct on the sample falls back to the default.
    let Some(kept) = evaluate(conjunct, schema.field(column.index()), &values) else {
        return Ok(None);
    };
    let sampled = kept.true_count() as f64 / values.len() as f64;
    let weight = (values.len() as f64 / TRUSTED_SAMPLE_VALUES as f64).min(1.0);
    let selectivity = default_selectivity * (1.0 - weight) + sampled * weight;
    // As PostgreSQL does, believe neither that no row matches nor that every row does.
    Ok(Some(selectivity.clamp(0.0001, 0.9999)))
}

/// Which of `values` of the column `field` that `conjunct` tests it keeps.
fn evaluate(
    conjunct: &Arc<dyn PhysicalExpr>,
    field: &Field,
    values: &ArrayRef,
) -> Option<BooleanArray> {
    let values = cast(values, field.data_type()).ok()?;
    let schema = Schema::new(vec![Field::new(
        field.name(),
        field.data_type().clone(),
        true,
    )]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![values]).ok()?;
    let conjunct = Arc::clone(conjunct)
        .transform(|expr| {
            Ok(match expr.downcast_ref::<Column>() {
                Some(column) => Transformed::yes(
                    Arc::new(Column::new(column.name(), 0)) as Arc<dyn PhysicalExpr>
                ),
                None => Transformed::no(expr),
            })
        })
        .ok()?
        .data;
    let kept = conjunct
        .evaluate(&batch)
        .and_then(|kept| kept.into_array(batch.num_rows()))
        .ok()?;
    kept.as_any().downcast_ref::<BooleanArray>().cloned()
}

/// The sampled values of output column `index` of `plan`, from the files of the scan it was
/// read from.
pub(super) fn lineage_samples(
    plan: &Arc<dyn ExecutionPlan>,
    index: usize,
) -> Result<Option<ArrayRef>> {
    let Some((leaf, index)) = base_column(plan, index) else {
        return Ok(None);
    };
    let Some((config, _)) = parquet_scan(leaf) else {
        return Ok(None);
    };
    // Samples are of the table's columns, which a scan's output may name otherwise.
    let name = match config.file_source.projection() {
        Some(projection) => {
            let Some(column) = projection
                .iter()
                .nth(index)
                .and_then(|expr| column_of(&expr.expr))
            else {
                return Ok(None);
            };
            column.name().to_string()
        }
        None => leaf.schema().field(index).name().to_string(),
    };
    scan_samples(config, &name)
}

/// The sampled values of the column `name` of the files of a scan.
pub(super) fn scan_samples(config: &FileScanConfig, name: &str) -> Result<Option<ArrayRef>> {
    let samples = config
        .file_groups
        .iter()
        .flat_map(|group| group.iter())
        .filter_map(|file| file.extensions.get::<ColumnSamples>()?.get(name).cloned())
        .collect::<Vec<_>>();
    if samples.is_empty() {
        return Ok(None);
    }
    let samples = samples.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    Ok(Some(concat(&samples)?))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::StringArray;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{Result, ScalarValue, Statistics};
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{Column, LikeExpr, lit};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion_datasource::source::DataSourceExec;
    use lakeserve_common_datafusion::scan::ColumnSamples;

    use crate::statistics::statistics_registry;

    /// A scan of 1000 rows of `name` whose first file has `samples` sampled.
    fn scan(samples: Vec<&str>) -> Arc<dyn ExecutionPlan> {
        scan_with(samples, None)
    }

    /// A scan of 1000 rows of `name` whose first file has `samples` sampled, which applies
    /// `predicate` if given.
    fn scan_with(
        samples: Vec<&str>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
    ) -> Arc<dyn ExecutionPlan> {
        let schema = Schema::new(vec![Field::new("name", DataType::Utf8View, false)]);
        let sampled = ColumnSamples(vec![(
            "name".to_string(),
            Arc::new(StringArray::from(samples)),
        )]);
        let files = vec![
            PartitionedFile::new("a.parquet", 100).with_extension(sampled),
            PartitionedFile::new("b.parquet", 100),
        ];
        let statistics = Statistics {
            num_rows: Precision::Exact(1000),
            ..Statistics::new_unknown(&schema)
        };
        let mut source = ParquetSource::new(Arc::new(schema));
        if let Some(predicate) = predicate {
            source = source.with_predicate(predicate).with_pushdown_filters(true);
        }
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file_groups(vec![FileGroup::new(files)])
                .with_statistics(statistics)
                .build();
        DataSourceExec::from_data_source(config)
    }

    fn like(pattern: &str) -> Arc<dyn PhysicalExpr> {
        Arc::new(LikeExpr::new(
            false,
            false,
            Arc::new(Column::new("name", 0)),
            lit(ScalarValue::Utf8View(Some(pattern.to_string()))),
        ))
    }

    fn filtered_rows(plan: Arc<dyn ExecutionPlan>, pattern: &str) -> Result<usize> {
        let filter: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(like(pattern), plan)?);
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(filter.as_ref(), &StatisticsArgs::new())?;
        Ok(*statistics.num_rows.get_value().unwrap_or(&usize::MAX))
    }

    fn names(count: usize, green: usize) -> Vec<&'static str> {
        (0..count)
            .map(|i| {
                if i < green {
                    "forest green lace"
                } else {
                    "khaki navy rose"
                }
            })
            .collect()
    }

    #[test]
    fn patterns_keep_the_fraction_of_sampled_values_they_match() -> Result<()> {
        assert_eq!(filtered_rows(scan(names(200, 10)), "%green%")?, 50);
        Ok(())
    }

    #[test]
    fn scans_estimate_the_patterns_they_apply_from_their_samples() -> Result<()> {
        let plan = scan_with(names(200, 10), Some(like("%green%")));
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(statistics.num_rows, Precision::Inexact(50));
        Ok(())
    }

    #[test]
    fn small_samples_are_blended_with_the_default_selectivity() -> Result<()> {
        // Half of 50 values match: 0.5 * 50% + 0.5 * 20%.
        assert_eq!(filtered_rows(scan(names(50, 25)), "%green%")?, 350);
        // Too few values to tell: the default selectivity.
        assert_eq!(filtered_rows(scan(names(5, 5)), "%green%")?, 200);
        Ok(())
    }
}
