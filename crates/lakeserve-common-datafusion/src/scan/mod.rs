//! Planning of Parquet scans: the row groups of each file, for splitting it, and for lookups the
//! files that their Bloom filters rule out; and the reader factory of a session's scans.

mod bloom;
mod buckets;
mod column_groups;
mod frequencies;
mod groups_memo;
mod metadata_reads;
mod planned_reads;
mod reader;
mod samples;
mod table;

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bloom::Probing;
pub use bloom::{BloomPruning, ProbeRead};
pub use buckets::{FileBucket, FileBuckets, ScanBucketing, gcd, group_by_bucket, scan_bucketings};
use bytes::Bytes;
pub use column_groups::{ColumnGroupCount, ColumnGroupStatistics, wanted_column_groups};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::runtime::JoinSet;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfig, ParquetSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::cache::cache_manager::FileMetadataCache;
use datafusion::object_store::ObjectStore;
use datafusion::parquet::arrow::parquet_to_arrow_schema;
use datafusion::parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_common::config::ConfigNonZeroUsize;
use datafusion_common::{DataFusionError, Result, Statistics};
pub use frequencies::{ColumnFrequencies, FileRows, ValueFrequencies};
use futures::StreamExt;
pub(crate) use groups_memo::GroupsMemo;
use metadata_reads::FooterHint;
pub use metadata_reads::{MetadataReads, page_index_range};
pub(crate) use metadata_reads::{footer_suffix, metadata_suffix};
pub use planned_reads::PlannedReads;
pub use reader::{
    CachedBytes, CreateParquetReaderFactory, ParquetReaderFactoryProvider, ScanBytes,
    file_metadata_cache_for, is_scoped_store_url, large_scan_reader_factory,
    parquet_reader_factory, planning_files_ahead, uncached_parquet_reader_factory,
};
pub use samples::{ColumnSamples, Sampling, sampled_column, sampled_columns};
pub use table::{ScanTable, scan_table};

use crate::schema_evolution::{StructFieldMatching, create_column_mapping};

/// The place of a part among the parts that a scan reads one range of a file in, each by a plan
/// of the rows it reads: between them, the parts of a range read each row that the scan keeps of
/// the range once, so that a scan with all of them reads the range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanPart {
    pub index: usize,
    /// The number of parts of the range.
    pub of: usize,
}

/// Marks the units that join pruning kept of a scan it pruned, with what the scan decoded before:
/// placement then decides how widely to place the query on the work the joins above the scan
/// see, which the join's own filter would have cut to the same rows, rather than on the
/// survivors alone. The units are read whole, as without the mark.
#[derive(Debug, Clone, Copy)]
pub struct JoinPruned {
    /// The bytes a worker would decode to scan the whole scan before pruning.
    pub bytes_before: u64,
    /// Whether stages weigh the scan by those bytes when deciding whether every worker of one
    /// reads it whole (`join_pruning_replicate_by_bytes_before`).
    pub replicate_by_before: bool,
}

/// The table columns `scan` reads, for its output or its predicate; `None` if it outputs them all.
pub fn read_columns(scan: &FileScanConfig) -> Option<Vec<String>> {
    let projection = scan.file_source.projection()?;
    let predicate = scan.file_source.filter();
    let mut columns: Vec<String> = projection
        .expr_iter()
        .chain(predicate)
        .flat_map(|expr| collect_columns(&expr))
        .map(|column| column.name().to_string())
        .collect();
    columns.sort_unstable();
    columns.dedup();
    Some(columns)
}

/// The file scan configuration and Parquet source of `plan`, if it is a Parquet scan.
pub fn parquet_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<(&FileScanConfig, &ParquetSource)> {
    plan.downcast_ref::<DataSourceExec>()?
        .downcast_to_file_source::<ParquetSource>()
}

/// Bounds of every value of a data file's columns, in the columns of the scan's table schema:
/// each column's minimum and maximum hold for every row of the file, whatever precision the
/// statistics claim, as Iceberg's metrics do (truncated string bounds are still lower and upper
/// bounds, and deletes only remove rows). Planning attaches them so that a join's keys can rule
/// a file, or any unit of it, out before it is read; units cut from the file keep them.
#[derive(Debug, Clone)]
pub struct FileBounds(pub Arc<Statistics>);

/// The statistics of a row group that a scan reads as a file range of its own, for estimates:
/// its rows, and the bounds of the file it is part of. The range has no file statistics, with
/// which the Parquet reader would prune it again by the bounds planning pruned the file by.
#[derive(Debug)]
pub struct RowGroupStatistics(pub Arc<Statistics>);

/// The field IDs of the top-level columns a data file's footer holds, attached by planning: a
/// value that a file lacks the column of, such as an identity partition value, need not be
/// supplied to a file that has it.
#[derive(Debug, Clone)]
pub struct FileFieldIds(Arc<[i32]>);

impl FileFieldIds {
    pub fn new(ids: impl IntoIterator<Item = i32>) -> Self {
        let mut ids: Vec<i32> = ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        Self(ids.into())
    }

    fn of(metadata: &ParquetMetaData) -> Self {
        let schema = metadata.file_metadata().schema_descr();
        Self::new(
            schema
                .root_schema()
                .get_fields()
                .iter()
                .map(|field| field.get_basic_info())
                .filter(|info| info.has_id())
                .map(|info| info.id()),
        )
    }

    /// Whether the file holds a top-level column of field ID `id`.
    pub fn contains(&self, id: i32) -> bool {
        self.0.binary_search(&id).is_ok()
    }
}

/// Marks a unit cut from a file whose statistics carry the file's bounds only because its scan
/// prunes by bounds as files open (`ParquetSource::with_statistics_bounds`); a scan that does not
/// gives such a unit no statistics.
#[derive(Debug, Clone, Copy)]
pub struct StatisticsForBounds;

/// The row groups of a file, attached by planning so that splits follow row-group boundaries.
#[derive(Debug)]
pub struct ParquetScanMetadata {
    pub row_groups: Vec<ParquetRowGroup>,
    /// The scan's top-level column names, in the order of [`ParquetRowGroup::column_sizes`],
    /// which the files of a scan share.
    pub columns: Arc<[String]>,
}

impl ParquetScanMetadata {
    /// The compressed bytes of row group `index` that reading the top-level columns `read`
    /// decodes; all of them if `read` is `None`.
    pub fn read_bytes(&self, index: usize, read: Option<&[&str]>) -> u64 {
        let group = &self.row_groups[index];
        let Some(read) = read else {
            return group.compressed_size;
        };
        self.columns
            .iter()
            .zip(&group.column_sizes)
            .filter(|(column, _)| read.contains(&column.as_str()))
            .map(|(_, size)| size)
            .sum()
    }
}

#[derive(Debug)]
pub struct ParquetRowGroup {
    /// The first column's dictionary/data page offset, as used by Parquet range pruning.
    pub offset: i64,
    pub compressed_size: u64,
    pub num_rows: u64,
    /// The compressed bytes of each top-level column.
    pub column_sizes: Vec<u64>,
}

/// A lookup that probing narrowed to at most this many files keeps what planning read of them, for
/// its scans to start from: see [`PlannedReads`].
pub const MAX_PLANNED_FILES: usize = 64;

/// Optional work and schema information for planning a set of Parquet files.
#[derive(Default)]
pub struct ParquetPlanning<'a> {
    pub bloom_pruning: Option<&'a BloomPruning>,
    pub sampling: Option<Sampling>,
    pub field_id_schema: Option<SchemaRef>,
    pub index_hints: IndexHints,
    /// Whether the scan answers a filtered limit, whose streams stop once they find its rows:
    /// planning reads the footers of a first wave of files only, and of the rest only if Bloom
    /// probing rules out enough of the wave to pay for reading them all.
    pub limited: bool,
}

/// What per-file size hints cover, and when planning reads the page indexes they cover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexHints {
    /// The hints cover the footer alone.
    #[default]
    Absent,
    /// The hints cover the footer and page index, which planning reads together.
    Read,
    /// The hints cover the footer and page index, but planning reads the footer alone: the
    /// file may be ruled out before its page index is needed.
    Defer,
}

/// Files a planning task takes at least: a table with fewer is planned on one task, as spawning
/// more would cost more than it saves.
const MIN_FILES_PER_TASK: usize = 128;

/// Plans the files of a Parquet scan: drops the files whose Bloom filters rule out
/// `bloom_pruning`, and attaches to each kept file its row groups ([`ParquetScanMetadata`]),
/// for a lookup probing narrowed what planning read of it ([`PlannedReads`]), and to a few files
/// the samples of `sampling` ([`ColumnSamples`]). When a reader matches by field ID,
/// `field_id_schema` is its logical file schema for projected byte estimates.
///
/// Footers come from the metadata cache the scan readers use. Planning thousands of files is CPU
/// work once their footers are cached, so large tables are planned on several tasks, which take
/// files from one queue with `concurrency` files in flight in all.
pub async fn plan_parquet_files(
    file_groups: Vec<FileGroup>,
    store: &Arc<dyn ObjectStore>,
    metadata_cache: &Arc<FileMetadataCache>,
    metadata_size_hint: Option<usize>,
    concurrency: ConfigNonZeroUsize,
    options: ParquetPlanning<'_>,
) -> Result<Vec<FileGroup>> {
    let ParquetPlanning {
        bloom_pruning,
        sampling,
        field_id_schema,
        index_hints,
        limited,
    } = options;
    let (files, statistics): (Vec<_>, Vec<_>) = file_groups
        .into_iter()
        .map(|group| {
            let statistics = group.file_statistics(None).cloned().map(Arc::new);
            (group.into_inner(), statistics)
        })
        .unzip();
    let sizes = files.iter().map(Vec::len).collect::<Vec<_>>();
    let files = Arc::new(files.into_iter().flatten().collect::<Vec<_>>());
    let concurrency = concurrency.get().min(files.len()).max(1);

    let planner = Arc::new(FilePlanner {
        store: Arc::clone(store),
        metadata_store: Arc::new(MetadataReads::new(Arc::clone(store))),
        metadata_cache: Arc::clone(metadata_cache),
        metadata_size_hint,
        footer_hint: FooterHint::new(metadata_size_hint),
        bloom_pruning: bloom_pruning.cloned(),
        probing: Probing::default(),
        sampling,
        schema_columns: field_id_schema.as_ref().map_or_else(
            || Arc::from(Vec::new()),
            |schema| schema.fields().iter().map(|f| f.name().clone()).collect(),
        ),
        field_id_schema,
        index_hints,
    });
    let mut plans = match limited {
        true => planner.plan_limited(&files, concurrency).await?,
        false => planner.plan_files(&files, concurrency).await?,
    };
    if planner.bloom_pruning.is_some() {
        log::debug!(
            "planning ruled out {} of {} files by their Bloom filters",
            planner.probing.ruled_out(),
            files.len()
        );
    }
    let files = Arc::unwrap_or_clone(files);
    let planned = planner.planned_reads(&files, &mut plans, concurrency).await;
    let samples = planner.samples(&files, &plans).await;
    Ok(regroup(files, &sizes, statistics, plans, planned, samples))
}

/// Plans the files of a Parquet scan one at a time, as they become known, as
/// [`plan_parquet_files`] plans a list of them: a scan whose files arrive while it runs plans each
/// as it arrives, with the footer reads of many in flight, so the reads its streams make next find
/// the footers cached.
pub struct ArrivingFilePlanner {
    planner: FilePlanner,
}

impl ArrivingFilePlanner {
    /// A planner of files of `store` that keeps their footers in `metadata_cache`, where the
    /// scan's readers find them; with `field_id_schema`, the scan's file schema, it attaches the
    /// row groups of each file.
    pub fn new(
        store: Arc<dyn ObjectStore>,
        metadata_cache: Arc<FileMetadataCache>,
        metadata_size_hint: Option<usize>,
        field_id_schema: Option<SchemaRef>,
    ) -> Self {
        Self {
            planner: FilePlanner {
                metadata_store: Arc::new(MetadataReads::new(Arc::clone(&store))),
                store,
                metadata_cache,
                metadata_size_hint,
                footer_hint: FooterHint::new(metadata_size_hint),
                bloom_pruning: None,
                probing: Probing::default(),
                sampling: None,
                schema_columns: field_id_schema.as_ref().map_or_else(
                    || Arc::from(Vec::new()),
                    |schema| schema.fields().iter().map(|f| f.name().clone()).collect(),
                ),
                field_id_schema,
                index_hints: IndexHints::Absent,
            },
        }
    }

    /// Whether the footer of `file` is in the cache that the scan's readers read it from, which
    /// leaves nothing for planning to fetch ahead of them.
    pub fn footer_cached(&self, file: &PartitionedFile) -> bool {
        self.planner
            .metadata_cache
            .get(&file.object_meta.location)
            .is_some_and(|entry| entry.is_valid_for(&file.object_meta))
    }

    /// `file` with what planning attaches to it.
    pub async fn plan(&self, file: PartitionedFile) -> Result<Option<PartitionedFile>> {
        let plan = self.planner.plan_file(&file).await?;
        Ok(planned_file(file, plan, None, None))
    }
}

/// `file` with what planning learned of it, `None` if planning ruled it out.
fn planned_file(
    mut file: PartitionedFile,
    plan: FilePlan,
    planned: Option<PlannedReads>,
    samples: Option<ColumnSamples>,
) -> Option<PartitionedFile> {
    // A file left to its scan keeps nothing of planning.
    if matches!(plan, FilePlan::Unplanned) {
        return Some(file);
    }
    let FilePlan::Kept {
        metadata,
        field_ids,
        suffix,
        ..
    } = plan
    else {
        return None;
    };
    // Its scan reads its footer and page index in one request.
    if let Some(suffix) = suffix {
        file.metadata_size_hint = Some(suffix);
    }
    if let Some(metadata) = metadata {
        file.extensions.insert(metadata);
    }
    file.extensions.insert(field_ids);
    if let Some(planned) = planned {
        file.extensions.insert(planned);
    }
    if let Some(samples) = samples {
        file.extensions.insert(samples);
    }
    Some(file)
}

/// The planned `files` in their groups of `sizes` files, without those ruled out, each file with
/// what planning attaches to it.
fn regroup(
    files: Vec<PartitionedFile>,
    sizes: &[usize],
    statistics: Vec<Option<Arc<Statistics>>>,
    plans: Vec<FilePlan>,
    planned: Vec<Option<PlannedReads>>,
    samples: Vec<Option<ColumnSamples>>,
) -> Vec<FileGroup> {
    let mut files = files.into_iter().zip(plans).zip(planned).zip(samples);
    sizes
        .iter()
        .zip(statistics)
        .map(|(&size, statistics)| {
            let files = files
                .by_ref()
                .take(size)
                // A group whose files were all ruled out stays, as a partition without rows.
                .filter_map(|(((file, plan), planned), samples)| {
                    planned_file(file, plan, planned, samples)
                })
                .collect::<Vec<_>>();
            let mut group = FileGroup::new(files);
            // A group's statistics count the files planning dropped.
            if let Some(statistics) = statistics.filter(|_| group.len() == size) {
                group = group.with_statistics(statistics);
            }
            group
        })
        .collect()
}

/// What planning learned of a file.
enum FilePlan {
    /// Its Bloom filters rule out the predicate.
    RuledOut,
    /// Planning left it to its scan, which reads its footer if a stream gets to it.
    Unplanned,
    Kept {
        metadata: Option<ParquetScanMetadata>,
        field_ids: FileFieldIds,
        /// The bytes at the end of the file that hold its footer and page index.
        suffix: Option<usize>,
        /// What probing its Bloom filters read, if they were probed.
        probed: Option<Vec<(Range<u64>, Bytes)>>,
    },
}

/// The physical root index read for each logical Iceberg field.
pub fn physical_columns(
    metadata: &ParquetMetaData,
    logical: &Schema,
) -> Result<Vec<Option<usize>>> {
    let file = metadata.file_metadata();
    let physical = parquet_to_arrow_schema(file.schema_descr(), file.key_value_metadata())?;
    create_column_mapping(logical, &physical, StructFieldMatching::FieldId)
        .map(|(columns, _)| columns)
}

/// The row groups of a file's footer `metadata`, with the sizes of its top-level columns.
fn scan_metadata(
    metadata: &ParquetMetaData,
    field_id_schema: Option<(&Schema, &Arc<[String]>)>,
) -> Option<ParquetScanMetadata> {
    let schema = metadata.file_metadata().schema_descr();
    let file_columns: Vec<String> = schema
        .root_schema()
        .get_fields()
        .iter()
        .map(|field| field.name().to_string())
        .collect();
    // Use the reader's own ID and historical alias matching. A missing logical field
    // reads its default without opening any column chunk.
    let mapping = field_id_schema
        .map(|(logical, _)| physical_columns(metadata, logical))
        .transpose()
        .ok()?;
    let n_file_columns = file_columns.len();
    let columns = match field_id_schema {
        Some((_, columns)) => Arc::clone(columns),
        None => file_columns.into(),
    };
    let row_groups = metadata
        .row_groups()
        .iter()
        .map(|group| {
            let column = group.columns().first()?;
            let mut column_sizes = vec![0; n_file_columns];
            for (leaf, chunk) in group.columns().iter().enumerate() {
                column_sizes[schema.get_column_root_idx(leaf)] +=
                    u64::try_from(chunk.compressed_size()).ok()?;
            }
            let column_sizes = match &mapping {
                Some(indices) => indices
                    .iter()
                    .map(|i| i.map_or(0, |i| column_sizes[i]))
                    .collect(),
                None => column_sizes,
            };
            Some(ParquetRowGroup {
                offset: column
                    .dictionary_page_offset()
                    .unwrap_or_else(|| column.data_page_offset()),
                compressed_size: u64::try_from(group.compressed_size()).ok()?,
                num_rows: u64::try_from(group.num_rows()).ok()?,
                column_sizes,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(ParquetScanMetadata {
        row_groups,
        columns,
    })
}

/// What planning a table's files shares: where they are read from, and the Bloom filter probing.
struct FilePlanner {
    store: Arc<dyn ObjectStore>,
    /// The store, whose reads of metadata are probes.
    metadata_store: Arc<dyn ObjectStore>,
    metadata_cache: Arc<FileMetadataCache>,
    metadata_size_hint: Option<usize>,
    /// The hint of the footers that planning reads, which learns from them.
    footer_hint: FooterHint,
    bloom_pruning: Option<BloomPruning>,
    probing: Probing,
    sampling: Option<Sampling>,
    field_id_schema: Option<SchemaRef>,
    /// The top-level column names of `field_id_schema`, which the files' row groups share.
    schema_columns: Arc<[String]>,
    index_hints: IndexHints,
}

impl FilePlanner {
    /// Plans `files`, in their order, on as many tasks as the table and the runtime allow.
    /// Plans the files of a filtered limit: a first wave, of the files that Bloom probing
    /// samples if it probes, else of those that planning samples; the rest only if the wave's
    /// files have Bloom filters that the predicate tests. A limit that its streams meet in a few
    /// files then reads few footers, as Spark's take scans one partition before more and Trino
    /// enumerates splits as its scans ask for them. A lookup that Bloom filters rule files out
    /// of is planned whole: its footers, and with them the filters of small files that probing
    /// leaves to the scans, are read at once rather than as its streams reach each file.
    async fn plan_limited(
        self: &Arc<Self>,
        files: &Arc<Vec<PartitionedFile>>,
        concurrency: usize,
    ) -> Result<Vec<FilePlan>> {
        let wave = match self.bloom_pruning {
            Some(_) => bloom::PROBE_SAMPLE_FILES,
            None => samples::SAMPLED_FILES,
        }
        .min(files.len());
        if wave == files.len() {
            return self.plan_files(files, concurrency).await;
        }
        let first = Arc::new(files[..wave].to_vec());
        let mut plans = self.plan_files(&first, concurrency).await?;
        let rest = Arc::new(files[wave..].to_vec());
        if self.bloom_pruning.is_some() && (self.probing.any_filtered() || self.probing.pays()) {
            plans.extend(self.plan_files(&rest, concurrency).await?);
        } else {
            plans.extend(rest.iter().map(|_| FilePlan::Unplanned));
        }
        Ok(plans)
    }

    async fn plan_files(
        self: &Arc<Self>,
        files: &Arc<Vec<PartitionedFile>>,
        concurrency: usize,
    ) -> Result<Vec<FilePlan>> {
        let tasks = tokio::runtime::Handle::try_current()
            .map_or(1, |runtime| runtime.metrics().num_workers())
            .min(files.len() / MIN_FILES_PER_TASK)
            .min(concurrency)
            .max(1);
        let next = Arc::new(AtomicUsize::new(0));
        let mut plans = if tasks == 1 {
            Self::plan_queued(Arc::clone(self), Arc::clone(files), next, concurrency).await?
        } else {
            let mut set = JoinSet::new();
            for task in 0..tasks {
                let slots = concurrency / tasks + usize::from(task < concurrency % tasks);
                set.spawn(Self::plan_queued(
                    Arc::clone(self),
                    Arc::clone(files),
                    Arc::clone(&next),
                    slots,
                ));
            }
            let mut plans = Vec::with_capacity(files.len());
            while let Some(planned) = set.join_next().await {
                plans.extend(planned.map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??);
            }
            plans
        };
        // The queue hands out each index once.
        plans.sort_unstable_by_key(|(index, _)| *index);
        Ok(plans.into_iter().map(|(_, plan)| plan).collect())
    }

    /// Plans files from the queue that `next` indexes, `slots` at a time, with their indexes.
    async fn plan_queued(
        self: Arc<Self>,
        files: Arc<Vec<PartitionedFile>>,
        next: Arc<AtomicUsize>,
        slots: usize,
    ) -> Result<Vec<(usize, FilePlan)>> {
        let loops = (0..slots).map(|_| async {
            let mut planned = vec![];
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(file) = files.get(index) else {
                    return Ok::<_, DataFusionError>(planned);
                };
                planned.push((index, self.plan_file(file).await?));
                // With footers cached, planning a file need not wait for anything.
                tokio::task::coop::consume_budget().await;
            }
        });
        Ok(futures::future::try_join_all(loops)
            .await?
            .into_iter()
            .flatten()
            .collect())
    }

    async fn plan_file(&self, file: &PartitionedFile) -> Result<FilePlan> {
        // Failure to read an optional index still permits planning.
        let indexed = self.index_hints == IndexHints::Read && file.metadata_size_hint.is_some();
        let metadata = if indexed {
            match self.metadata(file, PageIndexPolicy::Optional).await {
                Ok(metadata) => metadata,
                Err(_) => self.metadata(file, PageIndexPolicy::Skip).await?,
            }
        } else {
            self.metadata(file, PageIndexPolicy::Skip).await?
        };
        let mut probed = None;
        if let Some(pruning) = &self.bloom_pruning
            && pruning.has_filters(&metadata)
        {
            self.probing.filtered();
        }
        if let Some(pruning) = &self.bloom_pruning
            && self.probing.take()
        {
            let Some(reads) = pruning.probe(&self.store, file, &metadata).await else {
                self.probing.rule_out();
                return Ok(FilePlan::RuledOut);
            };
            self.probing.keep();
            probed = Some(reads);
        }
        let size = file.object_meta.size;
        Ok(FilePlan::Kept {
            metadata: scan_metadata(
                &metadata,
                self.field_id_schema
                    .as_deref()
                    .map(|schema| (schema, &self.schema_columns)),
            ),
            field_ids: FileFieldIds::of(&metadata),
            suffix: metadata_suffix(&metadata, size)
                .and_then(|suffix| usize::try_from(suffix).ok()),
            probed,
        })
    }

    /// What planning read of each file, for a lookup that probing narrowed to at most
    /// [`MAX_PLANNED_FILES`] files: every file probed, few kept. Their footers are read again
    /// with the page index, which their scans read next; a file whose page index cannot be read
    /// is left to its scan.
    async fn planned_reads(
        &self,
        files: &[PartitionedFile],
        plans: &mut [FilePlan],
        concurrency: usize,
    ) -> Vec<Option<PlannedReads>> {
        let mut planned = (0..files.len()).map(|_| None).collect::<Vec<_>>();
        let probed = plans
            .iter_mut()
            .enumerate()
            .filter_map(|(index, plan)| match plan {
                FilePlan::Kept { probed, .. } => probed.take().map(|reads| (index, reads)),
                FilePlan::RuledOut | FilePlan::Unplanned => None,
            });
        let probed = probed.collect::<Vec<_>>();
        if self.probing.probed() < files.len() || probed.len() > MAX_PLANNED_FILES {
            return planned;
        }
        let read = futures::stream::iter(probed)
            .map(|(index, reads)| async move {
                let metadata = self
                    .metadata(&files[index], PageIndexPolicy::Optional)
                    .await
                    .ok()?;
                Some((index, PlannedReads { metadata, reads }))
            })
            .buffer_unordered(concurrency)
            .collect::<Vec<_>>()
            .await;
        for (index, reads) in read.into_iter().flatten() {
            planned[index] = Some(reads);
        }
        planned
    }

    /// Samples of the sampled columns of a few kept files: their dictionaries, or else runs of
    /// their rows. A file whose sample cannot be read has none: estimates fall back to their
    /// defaults.
    async fn samples(
        &self,
        files: &[PartitionedFile],
        plans: &[FilePlan],
    ) -> Vec<Option<ColumnSamples>> {
        let mut samples = (0..files.len()).map(|_| None).collect::<Vec<_>>();
        let Some(sampling) = &self.sampling else {
            return samples;
        };
        let kept = plans
            .iter()
            .enumerate()
            .filter(|(_, plan)| matches!(plan, FilePlan::Kept { .. }))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let read = samples::sampled_files(kept.len()).map(|i| {
            let index = kept[i];
            let file = &files[index];
            async move {
                let metrics = ExecutionPlanMetricsSet::new();
                let mut reader = sampling
                    .readers
                    .create_reader(0, file.clone(), self.metadata_size_hint, &metrics)
                    .ok()?;
                let metadata = self.metadata(file, PageIndexPolicy::Skip).await.ok()?;
                // Samples keep the logical name for the statistics provider, while both
                // dictionary and row reads must address the column present in this file.
                let columns = if let Some(logical) = &self.field_id_schema {
                    let mapping = physical_columns(&metadata, logical).ok()?;
                    let roots = metadata
                        .file_metadata()
                        .schema_descr()
                        .root_schema()
                        .get_fields();
                    sampling
                        .columns
                        .iter()
                        .filter_map(|name| {
                            let index = mapping[logical.index_of(name).ok()?]?;
                            Some((name.clone(), roots[index].name().to_owned()))
                        })
                        .collect::<Vec<_>>()
                } else {
                    sampling
                        .columns
                        .iter()
                        .map(|name| (name.clone(), name.clone()))
                        .collect()
                };
                let (mut sample, without) =
                    samples::sample_dictionaries(reader.as_mut(), file, &metadata, &columns)
                        .await
                        .ok()?;
                // Columns without a dictionary are sampled by rows, which takes the page index.
                if !without.is_empty() {
                    let metadata = self.metadata(file, PageIndexPolicy::Optional).await.ok()?;
                    let rows = samples::sample_rows(reader, file, metadata, &without)
                        .await
                        .ok()?;
                    sample.0.extend(rows);
                }
                Some((index, sample))
            }
        });
        for (index, sample) in futures::future::join_all(read).await.into_iter().flatten() {
            samples[index] = Some(sample);
        }
        samples
    }

    async fn metadata(
        &self,
        file: &PartitionedFile,
        page_index: PageIndexPolicy,
    ) -> Result<Arc<ParquetMetaData>> {
        let file_hint = match self.index_hints {
            IndexHints::Defer => None,
            IndexHints::Absent | IndexHints::Read => file.metadata_size_hint,
        };
        let metadata = DFParquetMetadata::new(self.metadata_store.as_ref(), &file.object_meta)
            .with_metadata_size_hint(file_hint.or_else(|| self.footer_hint.get()))
            .with_file_metadata_cache(Some(Arc::clone(&self.metadata_cache)))
            .with_page_index_policy(Some(page_index))
            .fetch_metadata()
            .await?;
        if let Some(footer) = footer_suffix(&metadata, file.object_meta.size) {
            self.footer_hint.saw(footer);
        }
        Ok(metadata)
    }
}

#[cfg(test)]
mod tests;
