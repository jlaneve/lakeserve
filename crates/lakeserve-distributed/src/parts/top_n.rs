//! Reading the scan below a top-N in parts with bounds of their own.
//!
//! The filter a top-N hands its scan keeps the rows that sort before the k-th row it holds. A
//! range read whole is opened while that filter is loose and decodes much of what the final
//! filter rules out. In parts, each part is opened later and under a tighter filter, and with
//! the bounds of the ordered columns over the pages it reads, the scan takes first the parts that
//! may hold the first rows and rules out the others as it opens them, before reading a page.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, UInt64Array};
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{ColumnStatistics, Result, ScalarValue, Statistics};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::{
    DeferredParquetRowSelection, ParquetAccessPlan, ParquetRowSelection, RowGroupAccess,
};
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, FileSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use datafusion::parquet::arrow::{PARQUET_FIELD_ID_META_KEY, parquet_to_arrow_schema};
use datafusion::parquet::file::metadata::ParquetMetaData;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use lakeserve_common_datafusion::scan::{FileBounds, ScanPart, parquet_scan, read_columns};

use super::{
    PageLayout, chosen, footers, page_filter, page_layouts, part_plans, plan_each,
    reads_in_any_order,
};

/// A Parquet scan that a top-N reads directly.
pub(super) struct TopNScan {
    pub(super) merge: Arc<dyn ExecutionPlan>,
    scan: Arc<dyn ExecutionPlan>,
    /// The columns of the scan's files that the top-N orders by, by their indexes in the files'
    /// schema, the leading one first.
    ordered_by: Vec<usize>,
    /// Whether the leading column sorts descending.
    descending: bool,
    /// Whether nulls of the leading column sort before its values.
    nulls_first: bool,
    /// The rows the top-N keeps.
    fetch: usize,
    /// The columns of the scan's files that it reads or filters on, by their indexes in the
    /// files' schema.
    read: Vec<usize>,
}

/// A partition-local top-N may read more partitions when its parent still merges them
/// in the same order and enforces the final limit.
pub(super) fn top_n_scans(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<TopNScan>> {
    let mut scans = vec![];
    plan.apply(|node| {
        if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>()
            && let Some(limit) = merge.fetch()
            && let Some(sort) = merge.input().downcast_ref::<SortExec>()
            && sort.fetch() == Some(limit)
            && sort.preserve_partitioning()
            && sort.expr() == merge.expr()
            && let Some(scan) = TopNScan::of(node, sort, limit)
        {
            scans.push(scan);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(scans)
}

impl TopNScan {
    /// The Parquet scan whose file columns supply the sort keys.
    fn of(merge: &Arc<dyn ExecutionPlan>, sort: &SortExec, fetch: usize) -> Option<Self> {
        let scan = sort.input();
        let (config, source) = parquet_scan(scan)?;
        let projection = source.projection()?;
        let file_columns = config.file_schema().fields().len();
        // The file column that the scan outputs at `index`.
        let file_column = |index: usize| {
            let projected = projection.as_ref().get(index)?;
            let column = projected.expr.downcast_ref::<Column>()?;
            (column.index() < file_columns).then_some(column.index())
        };
        let mut ordered_by = vec![];
        for sort_expr in sort.expr().iter() {
            let column = sort_expr.expr.downcast_ref::<Column>()?;
            ordered_by.push(file_column(column.index())?);
        }
        // Only fixed-width keys can supply exact per-part bounds for early file pruning.
        config
            .file_schema()
            .field(*ordered_by.first()?)
            .data_type()
            .primitive_width()?;
        let mut read: Vec<usize> = (0..projection.as_ref().len())
            .filter_map(file_column)
            .chain(
                source
                    .filter()
                    .iter()
                    .flat_map(collect_columns)
                    .map(|column| column.index())
                    .filter(|&index| index < file_columns),
            )
            .collect();
        read.sort_unstable();
        read.dedup();
        Some(Self {
            merge: Arc::clone(merge),
            scan: Arc::clone(scan),
            read,
            descending: sort.expr().first().options.descending,
            nulls_first: sort.expr().first().options.nulls_first,
            fetch,
            ordered_by,
        })
    }

    /// The top-N with its scan reading only the files that may hold its first rows, by the
    /// bounds that the table's metadata gives every file, with those whose first rows may come
    /// first leading each partition; `None` if every file may hold them.
    ///
    /// Taking files by their best bound of the leading column, until those taken hold at least
    /// `fetch` rows that are neither null nor filtered out, the first `fetch` rows sort no later
    /// than the worst value of the taken files: a file whose best value sorts after it holds none
    /// of them, even on a tie of later keys. This is the top-N of the table's files relation
    /// before the top-N of its rows, as reading a footer of every file would otherwise find out.
    pub(super) fn select_files(&self) -> Option<Self> {
        let (config, source) = parquet_scan(&self.scan)?;
        if !reads_in_any_order(config) || config.file_groups.iter().any(chosen) {
            return None;
        }
        // Rows that a filter drops are not among the first rows, whatever the bounds say. The
        // top-N's own filter only drops rows that sort after its k-th row.
        if source
            .filter()
            .is_some_and(|filter| !only_dynamic_filters(&filter))
        {
            return None;
        }
        let column = self.ordered_by[0];
        let file_schema = config.file_schema();
        let mut by_path: HashMap<&str, FileFacts> = HashMap::new();
        for file in config.file_groups.iter().flat_map(FileGroup::iter) {
            by_path
                .entry(file.object_meta.location.as_ref())
                .or_insert_with(|| FileFacts::of(file, file_schema, column, self.descending));
        }
        if by_path.len() < 2 {
            return None;
        }
        let order = |a: &ScalarValue, b: &ScalarValue| {
            let order = a.partial_cmp(b)?;
            Some(if self.descending {
                order.reverse()
            } else {
                order
            })
        };
        let mut known: Vec<&FileFacts> = by_path
            .values()
            .filter(|facts| facts.best.is_some())
            .collect();
        known.sort_by(|a, b| match (&a.best, &b.best) {
            (Some(a), Some(b)) => order(a, b).unwrap_or(Ordering::Equal),
            _ => Ordering::Equal,
        });
        // The worst value of the files taken, once they hold `fetch` rows.
        let mut rows = 0u64;
        let mut worst: Option<&ScalarValue> = None;
        for facts in &known {
            let (Some(value), Some(counted)) = (facts.worst.as_ref(), facts.rows) else {
                continue;
            };
            if counted == 0 {
                continue;
            }
            worst = Some(match worst {
                None => value,
                Some(current) => match order(current, value) {
                    Some(Ordering::Less) => value,
                    Some(_) => current,
                    // Values that do not compare bound nothing.
                    None => return None,
                },
            });
            rows = rows.saturating_add(counted);
            if rows >= self.fetch as u64 {
                break;
            }
        }
        if rows < self.fetch as u64 {
            return None;
        }
        let worst = worst?.clone();
        // A file may hold some of the first rows unless its best value sorts after the worst
        // value of the taken files, or it may hold nulls that sort first.
        let keeps = |facts: &FileFacts| {
            (self.nulls_first && facts.may_hold_nulls)
                || facts
                    .best
                    .as_ref()
                    .is_none_or(|best| order(best, &worst) != Some(Ordering::Greater))
        };
        let kept: HashSet<&str> = by_path
            .iter()
            .filter(|(_, facts)| keeps(facts))
            .map(|(path, _)| *path)
            .collect();
        if kept.len() == by_path.len() {
            return None;
        }
        let mut files: Vec<PartitionedFile> = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .filter(|file| kept.contains(file.object_meta.location.as_ref()))
            .cloned()
            .collect();
        // Partitions take first the files that may hold the first rows; those without bounds
        // lead, as they may hold anything.
        files.sort_by(|a, b| {
            let best =
                |file: &PartitionedFile| by_path[file.object_meta.location.as_ref()].best.clone();
            match (best(a), best(b)) {
                (Some(a), Some(b)) => order(&a, &b).unwrap_or(Ordering::Equal),
                (a, b) => a.is_some().cmp(&b.is_some()),
            }
        });
        let partitions = config.file_groups.len().max(1);
        let mut groups = vec![vec![]; partitions];
        for (index, file) in files.into_iter().enumerate() {
            groups[index % partitions].push(file);
        }
        let config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
            .build();
        Some(Self {
            merge: Arc::clone(&self.merge),
            scan: DataSourceExec::from_data_source(config),
            ordered_by: self.ordered_by.clone(),
            descending: self.descending,
            nulls_first: self.nulls_first,
            fetch: self.fetch,
            read: self.read.clone(),
        })
    }

    /// The scan, for the plan that replaces the top-N's.
    pub(super) fn scan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.scan
    }

    /// The scan with each of its ranges in `parts` parts, which carry the bounds of the ordered
    /// columns over the pages they read, dealt to partitions for `cores` cores in the order the
    /// scan takes them. `None` if parts would spare no decoding, that is if the scan reads no
    /// other columns and the parts' bounds are no narrower than their ranges', or if the scan
    /// reads its ranges as planned or a footer cannot be read.
    pub(super) async fn in_parts(
        &self,
        runtime: &RuntimeEnv,
        cores: usize,
        parts: usize,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        let (config, source) = parquet_scan(&self.scan)?;
        if !reads_in_any_order(config) || config.file_groups.iter().any(chosen) {
            return None;
        }
        let files: Vec<&PartitionedFile> = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .collect();
        let file_schema = config.file_schema();
        if !files
            .iter()
            .any(|file| pages_bound(file, file_schema, self.ordered_by[0]))
        {
            return None;
        }
        let (footers, of_file) = match footers(runtime, config, &files).await {
            Ok(footers) => footers,
            Err(e) => {
                log::debug!("cannot read a top-N's scan in parts: {e}");
                return None;
            }
        };
        let pages = page_filter(config, source);
        let schema = Arc::clone(file_schema);
        let layouts: Vec<Arc<PageLayout>> = page_layouts(
            pages,
            Arc::clone(&schema),
            read_columns(config),
            &footers,
            cores,
        )
        .await
        .ok()?
        .into_iter()
        .map(Arc::new)
        .collect();
        let planner = FileParts {
            schema,
            ordered_by: self.ordered_by.clone(),
            read: self.read.clone(),
            descending: self.descending,
            parts,
        };
        let ranges = files
            .iter()
            .zip(of_file)
            .map(|(&file, object)| {
                let (footer, layout) = (&footers[object], &layouts[object]);
                (file.clone(), Arc::clone(footer), Arc::clone(layout))
            })
            .collect();
        let planned = plan_each(ranges, cores, move |(file, footer, layout)| {
            planner.parts_of(file, footer, layout)
        })
        .await
        .ok()?;
        let narrower: usize = planned.iter().map(|(_, narrower)| narrower).sum();
        let mut in_parts: Vec<PartitionedFile> =
            planned.into_iter().flat_map(|(parts, _)| parts).collect();
        let reads_others = self
            .read
            .iter()
            .any(|column| !self.ordered_by.contains(column));
        if !reads_others && 2 * narrower < in_parts.len() {
            return None;
        }
        // The scan's partitions take first the parts that may hold the first rows.
        in_parts.sort_by(|a, b| match (self.bound(a), self.bound(b)) {
            (Some(a), Some(b)) => {
                let order = a.partial_cmp(b).unwrap_or(Ordering::Equal);
                if self.descending {
                    order.reverse()
                } else {
                    order
                }
            }
            (a, b) => a.is_none().cmp(&b.is_none()),
        });
        let partitions = config.file_groups.len().max(cores).max(1);
        let mut groups = vec![vec![]; partitions];
        for (index, part) in in_parts.into_iter().enumerate() {
            groups[index % partitions].push(part);
        }
        let config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
            .build();
        Some(DataSourceExec::from_data_source(config))
    }

    /// The bound of the leading column of `part` that its first row in the top-N's order may
    /// have: its least value, or its greatest if the column sorts descending.
    fn bound<'a>(&self, part: &'a PartitionedFile) -> Option<&'a ScalarValue> {
        bound(part, self.ordered_by[0], self.descending)
    }
}

/// What the table's metadata says of a file's values of the leading column of a top-N.
struct FileFacts {
    /// The value of the file's first row in the top-N's order, at best, and of its last, at
    /// worst, by the file's bounds.
    best: Option<ScalarValue>,
    worst: Option<ScalarValue>,
    /// The file's rows that hold a value, if the metadata counts them exactly and the scan reads
    /// them all.
    rows: Option<u64>,
    may_hold_nulls: bool,
}

impl FileFacts {
    fn of(file: &PartitionedFile, schema: &Schema, column: usize, descending: bool) -> Self {
        let file_bounds = file
            .extensions
            .get::<FileBounds>()
            .map(|FileBounds(statistics)| statistics);
        let bounds = file_bounds
            .and_then(|statistics| statistics.column_statistics.get(column))
            // A floating-point column's bounds are its extrema only without NaNs.
            .filter(|_| pages_bound(file, schema, column));
        let (min, max) = bounds
            .map(|statistics| {
                let value = |value: &Precision<ScalarValue>| {
                    value.get_value().filter(|v| !v.is_null()).cloned()
                };
                (value(&statistics.min_value), value(&statistics.max_value))
            })
            .unwrap_or_default();
        let nulls = bounds.and_then(|statistics| statistics.null_count.get_value().copied());
        // The metadata counts the whole file's rows, which the scan reads in any units of it.
        // Deletes, which choose the rows a scan reads of the file, make the count high.
        let selects_rows = file
            .extensions
            .get::<DeferredParquetRowSelection>()
            .is_some()
            || file.extensions.get::<ParquetRowSelection>().is_some()
            || file.extensions.get::<ParquetAccessPlan>().is_some();
        let rows = file_bounds
            .and_then(|statistics| match statistics.num_rows {
                Precision::Exact(rows) => Some(rows),
                _ => None,
            })
            .filter(|_| !selects_rows)
            .zip(nulls)
            .map(|(rows, nulls)| rows.saturating_sub(nulls) as u64);
        let (best, worst) = if descending { (max, min) } else { (min, max) };
        Self {
            best,
            worst,
            rows,
            may_hold_nulls: nulls != Some(0),
        }
    }
}

/// Whether `filter` is a conjunction of filters that a top-N or join updates as it runs.
fn only_dynamic_filters(filter: &Arc<dyn datafusion::physical_expr::PhysicalExpr>) -> bool {
    datafusion::physical_expr::split_conjunction(filter)
        .into_iter()
        .all(|conjunct| {
            conjunct
                .downcast_ref::<datafusion::physical_expr::expressions::DynamicFilterPhysicalExpr>()
                .is_some()
                || conjunct
                    .downcast_ref::<datafusion::physical_expr::expressions::Literal>()
                    .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
        })
}

/// The bound of `column` of `part` that its first row in an order by it, `descending` or not,
/// may have.
fn bound(part: &PartitionedFile, column: usize, descending: bool) -> Option<&ScalarValue> {
    let statistics = part.statistics.as_ref()?.column_statistics.get(column)?;
    match descending {
        false => statistics.min_value.get_value(),
        true => statistics.max_value.get_value(),
    }
}

/// What planning the parts of a file of a top-N's scan takes from the scan, for any file.
struct FileParts {
    /// The files' schema.
    schema: SchemaRef,
    ordered_by: Vec<usize>,
    read: Vec<usize>,
    descending: bool,
    parts: usize,
}

impl FileParts {
    /// The parts of `file`, whose footer is `footer` and the scan's layout of whose pages is
    /// `layout`, and how many of them a filter that rules out what sorts after the file's first
    /// value could rule out by their bounds: those whose bound of the leading column is worse
    /// than the best of the parts'.
    fn parts_of(
        &self,
        file: &PartitionedFile,
        footer: &ParquetMetaData,
        layout: &PageLayout,
    ) -> (Vec<PartitionedFile>, usize) {
        let plans: Vec<ParquetAccessPlan> = part_plans(
            footer.row_groups(),
            file.range.as_ref(),
            self.parts,
            &layout.kept,
            &layout.starts,
            false,
        )
        .into_iter()
        .filter(|plan| plan.row_group_index_iter().next().is_some())
        .collect();
        let leading = self.ordered_by[0];
        // A file without statistics gives its parts some only where their bounds are exact,
        // which the scan's pruning before it opens a part takes.
        let bounded = file.statistics.is_some()
            || self
                .schema
                .field(leading)
                .data_type()
                .primitive_width()
                .is_some();
        if !bounded {
            let parts = self.place(file, plans, |_| None);
            return (parts, 0);
        }
        let row_groups: HashSet<usize> = plans
            .iter()
            .flat_map(|plan| plan.row_group_index_iter())
            .collect();
        let columns: Vec<usize> = self
            .ordered_by
            .iter()
            .copied()
            .filter(|&column| pages_bound(file, &self.schema, column))
            .collect();
        let pages = ColumnPages::of_file(footer, &self.schema, &columns, &row_groups);
        let base = self.part_base(file.statistics.as_deref());
        let parts = self.place(file, plans, |plan| {
            Some(part_statistics(&base, footer, plan, &pages))
        });
        let bounds: Vec<Option<&ScalarValue>> = parts
            .iter()
            .map(|part| bound(part, leading, self.descending))
            .collect();
        let best = bounds.iter().flatten().copied().reduce(|best, bound| {
            let better = match self.descending {
                false => bound < best,
                true => bound > best,
            };
            if better { bound } else { best }
        });
        let narrower = bounds
            .iter()
            .filter(|bound| match (bound, best) {
                (Some(bound), Some(best)) => bound != &best,
                _ => false,
            })
            .count();
        (parts, narrower)
    }

    /// `file` in a part for each of `plans`, each with the statistics of `statistics`. Each part
    /// says which it is of those of its range: a scan with all of them reads the range, as one
    /// that reads it whole does, and has its fingerprint.
    fn place(
        &self,
        file: &PartitionedFile,
        plans: Vec<ParquetAccessPlan>,
        statistics: impl Fn(&ParquetAccessPlan) -> Option<Statistics>,
    ) -> Vec<PartitionedFile> {
        let of = plans.len();
        plans
            .into_iter()
            .enumerate()
            .map(|(index, plan)| {
                let statistics = statistics(&plan);
                let mut part = file
                    .clone()
                    .with_extension(plan)
                    .with_extension(ScanPart { index, of });
                part.statistics = statistics.map(Arc::new);
                part
            })
            .collect()
    }

    /// The statistics that the parts of a file with `statistics` start from: the file's, inexact,
    /// of the columns the scan reads, and none known of the others, which no part's pruning or
    /// output takes.
    fn part_base(&self, statistics: Option<&Statistics>) -> Statistics {
        let mut base = Statistics::new_unknown(&self.schema);
        if let Some(statistics) = statistics {
            for &column in &self.read {
                if let Some(file) = statistics.column_statistics.get(column) {
                    base.column_statistics[column] = file.clone().to_inexact();
                }
            }
        }
        base
    }
}

/// Whether the pages of `column` of `schema` bound every value of it in `file`. Parquet bounds
/// omit NaNs, which sort before or after every number, so those of a floating-point column do
/// only in a file whose metrics record no NaN in it: Iceberg's file bounds have that column's
/// extrema only then.
fn pages_bound(file: &PartitionedFile, schema: &Schema, column: usize) -> bool {
    if !schema.field(column).data_type().is_floating() {
        return true;
    }
    file.extensions
        .get::<FileBounds>()
        .and_then(|FileBounds(statistics)| statistics.column_statistics.get(column))
        .is_some_and(|statistics| {
            statistics.min_value.get_value().is_some() && statistics.max_value.get_value().is_some()
        })
}

/// The statistics of the part of a file with footer `footer` that `plan` reads: `base` (see
/// [`FileParts::part_base`]), with the bounds of the columns of `pages` over the pages the part
/// reads.
///
/// As a byte range of a file keeps the file's exact statistics, which bound its values, a part
/// has exact bounds where its pages' are: of fixed-width columns, which are not truncated. The
/// scan's pruning before it opens a file takes only exact statistics.
fn part_statistics(
    base: &Statistics,
    footer: &ParquetMetaData,
    plan: &ParquetAccessPlan,
    pages: &[ColumnPages],
) -> Statistics {
    let mut statistics = base.clone();
    let rows = selected_rows(plan, footer);
    let count: usize = rows
        .iter()
        .flat_map(|(_, ranges)| ranges)
        .map(Range::len)
        .sum();
    statistics.num_rows = Precision::Inexact(count);
    statistics.total_byte_size = Precision::Absent;
    for pages in pages {
        if let (Some(bounds), Some(statistics)) = (
            pages.bounds(&rows),
            statistics.column_statistics.get_mut(pages.column),
        ) {
            *statistics = bounds;
        }
    }
    statistics
}

/// The rows that `plan` reads of each row group of a file with footer `footer`.
fn selected_rows(
    plan: &ParquetAccessPlan,
    footer: &ParquetMetaData,
) -> Vec<(usize, Vec<Range<usize>>)> {
    plan.inner()
        .iter()
        .enumerate()
        .filter_map(|(row_group, access)| {
            let rows = usize::try_from(footer.row_group(row_group).num_rows()).unwrap_or(0);
            let ranges = match access {
                RowGroupAccess::Skip => return None,
                RowGroupAccess::Scan => std::iter::once(0..rows).collect(),
                RowGroupAccess::Selection(selection) => {
                    let mut start = 0;
                    let mut ranges = vec![];
                    for selector in selection.iter() {
                        if !selector.skip {
                            ranges.push(start..start + selector.row_count);
                        }
                        start += selector.row_count;
                    }
                    ranges
                }
            };
            Some((row_group, ranges))
        })
        .collect()
}

/// The pages of a table column in a file, read once for all the file's parts.
struct ColumnPages {
    /// The column's index in the table schema.
    column: usize,
    /// Whether the column is fixed-width, whose page bounds are not truncated.
    exact: bool,
    /// The pages of each row group that a part reads; `None` for one whose page statistics
    /// the file lacks.
    row_groups: HashMap<usize, Option<Vec<Page>>>,
}

/// A page of a row group: the rows it holds, its null count, and its bounds unless it holds
/// nulls only.
struct Page {
    rows: Range<usize>,
    nulls: u64,
    bounds: Option<(ScalarValue, ScalarValue)>,
}

impl ColumnPages {
    /// The pages of the `row_groups` of a file with footer `footer` of each of the table
    /// `columns` of `table_schema` that the file has page statistics of. A file column of
    /// another field id than the table column's is not the same column.
    fn of_file(
        footer: &ParquetMetaData,
        table_schema: &Schema,
        columns: &[usize],
        row_groups: &HashSet<usize>,
    ) -> Vec<Self> {
        let parquet_schema = footer.file_metadata().schema_descr();
        let Ok(file_schema) =
            parquet_to_arrow_schema(parquet_schema, footer.file_metadata().key_value_metadata())
        else {
            return vec![];
        };
        columns
            .iter()
            .filter_map(|&column| {
                Self::try_new(
                    footer,
                    &file_schema,
                    &table_schema.fields()[column],
                    row_groups,
                )
                .map(|row_groups| Self {
                    column,
                    exact: table_schema.fields()[column]
                        .data_type()
                        .primitive_width()
                        .is_some(),
                    row_groups,
                })
            })
            .collect()
    }

    fn try_new(
        footer: &ParquetMetaData,
        file_schema: &Schema,
        field: &Field,
        row_groups: &HashSet<usize>,
    ) -> Option<HashMap<usize, Option<Vec<Page>>>> {
        let page_index = footer.page_index().filter(|page_index| {
            page_index.has_column_indexes() && page_index.has_offset_indexes()
        })?;
        let page_index = page_index.as_ref();
        let parquet_schema = footer.file_metadata().schema_descr();
        let file_field = file_schema.field_with_name(field.name()).ok()?;
        let field_id = |field: &Field| field.metadata().get(PARQUET_FIELD_ID_META_KEY).cloned();
        // Casting page endpoints need not preserve their order (for example, strings to
        // numbers). Use the file statistics only when they describe the ordered type.
        if file_field.data_type() != field.data_type()
            || (field_id(field).is_some() && field_id(field) != field_id(file_field))
        {
            return None;
        }
        let converter = StatisticsConverter::try_new(field.name(), file_schema, parquet_schema)
            .ok()?
            .with_missing_null_counts_as_zero(false);
        let leaf = converter.parquet_column_index()?;
        let pages = |row_group: usize| -> Option<Vec<Page>> {
            let row_count = usize::try_from(footer.row_group(row_group).num_rows()).ok()?;
            let locations = page_index.offset_index(row_group, leaf)?.page_locations();
            let row_groups = [&row_group];
            let mins = converter.data_page_mins(page_index, row_groups).ok()?;
            let maxes = converter.data_page_maxes(page_index, row_groups).ok()?;
            let null_counts = converter
                .data_page_null_counts(page_index, row_groups)
                .ok()?;
            let mut pages = Vec::with_capacity(locations.len());
            for (page, location) in locations.iter().enumerate() {
                let first = usize::try_from(location.first_row_index).ok()?;
                let end = match locations.get(page + 1) {
                    Some(next) => usize::try_from(next.first_row_index).ok()?,
                    None => row_count,
                };
                let nulls = page_null_count(&null_counts, page)?;
                let bounds = if usize::try_from(nulls).ok()? == end - first {
                    None
                } else {
                    Some(signed_zeros(
                        page_value(&mins, page, field)?,
                        page_value(&maxes, page, field)?,
                    ))
                };
                pages.push(Page {
                    rows: first..end,
                    nulls,
                    bounds,
                });
            }
            Some(pages)
        };
        Some(
            row_groups
                .iter()
                .map(|&row_group| (row_group, pages(row_group)))
                .collect(),
        )
    }

    /// The bounds and null count of the column over the pages of the `rows` of the file, or
    /// `None` if the file has no page statistics of one of them.
    fn bounds(&self, rows: &[(usize, Vec<Range<usize>>)]) -> Option<ColumnStatistics> {
        let mut bounds: Option<(&ScalarValue, &ScalarValue)> = None;
        let mut nulls = 0;
        for (row_group, ranges) in rows {
            for page in self.row_groups.get(row_group)?.as_ref()? {
                if !ranges
                    .iter()
                    .any(|range| range.start < page.rows.end && page.rows.start < range.end)
                {
                    continue;
                }
                nulls += page.nulls;
                let Some((min, max)) = &page.bounds else {
                    continue;
                };
                bounds = Some(match bounds {
                    None => (min, max),
                    Some((least, greatest)) => (
                        if min < least { min } else { least },
                        if max > greatest { max } else { greatest },
                    ),
                });
            }
        }
        let precision = |value: &ScalarValue| {
            if self.exact {
                Precision::Exact(value.clone())
            } else {
                Precision::Inexact(value.clone())
            }
        };
        let (min_value, max_value) = match bounds {
            Some((min, max)) => (precision(min), precision(max)),
            None => (Precision::Absent, Precision::Absent),
        };
        // The pages' null counts add up to at least the part's, and to it if there are none.
        let null_count = match usize::try_from(nulls).ok()? {
            0 => Precision::Exact(0),
            nulls => Precision::Inexact(nulls),
        };
        Some(ColumnStatistics {
            null_count,
            min_value,
            max_value,
            ..ColumnStatistics::new_unknown()
        })
    }
}

/// The null count of `page`, if the file records it.
fn page_null_count(null_counts: &UInt64Array, page: usize) -> Option<u64> {
    null_counts.is_valid(page).then(|| null_counts.value(page))
}

/// Floating-point bounds that hold both zeros: Parquet lets a minimum of +0 stand for pages that
/// hold -0 and a maximum of -0 for pages that hold +0.
fn signed_zeros(min: ScalarValue, max: ScalarValue) -> (ScalarValue, ScalarValue) {
    let zero_as = |value: ScalarValue, zero: f64| match value {
        ScalarValue::Float32(Some(v)) => {
            ScalarValue::Float32(Some(if v == 0.0 { zero as f32 } else { v }))
        }
        ScalarValue::Float64(Some(v)) => {
            ScalarValue::Float64(Some(if v == 0.0 { zero } else { v }))
        }
        value => value,
    };
    (zero_as(min, -0.0), zero_as(max, 0.0))
}

/// The bound of `page` among `values`, as a value of `field`'s type; `None` if the page has none
/// or it does not convert.
fn page_value(values: &ArrayRef, page: usize, field: &Field) -> Option<ScalarValue> {
    let value = ScalarValue::try_from_array(values, page).ok()?;
    if value.is_null() {
        return None;
    }
    if &value.data_type() == field.data_type() {
        Some(value)
    } else {
        value.cast_to(field.data_type()).ok()
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests;
