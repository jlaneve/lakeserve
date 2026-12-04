//! Reader factories of Lakeserve's Parquet scans.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
use datafusion::datasource::physical_plan::parquet::{
    CachedParquetFileReaderFactory, ParquetFileMetrics, ParquetFilePrefetch, ParquetFileReader,
    ParquetFileReaderFactory, PrefetchReach,
};
use datafusion::execution::cache::cache_manager::FileMetadataCache;
use datafusion::execution::cache::condition_cache::ConditionCache;
use datafusion::parquet;
use datafusion::parquet::arrow::arrow_reader::ArrowReaderOptions;
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::file::metadata::ParquetMetaData;
use datafusion::parquet::file::page_cache::PageCache;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::FutureExt;
use futures::future::BoxFuture;
use lakeserve_common_datafusion::scan::{MetadataReads, ProbeRead};
use lakeserve_memory::ScanGate;
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore};

use crate::block_cache::{BlockCache, BlockCacheObjectStore, PrefetchScope};
use crate::decompressed_pages::DecompressedPages;

/// The Parquet reader factory for scans over `store`, whose readers take file metadata from
/// `metadata_cache`, and whose scans skip and record the granules their filters match no row of
/// in `condition_cache`. If `cache` serves the store's reads, scans prefetch through it the data
/// they read next, take decompressed pages from `pages`, and, unless `fill`, read through both
/// without filling them; they wait at the cache's scan gate, if it has one, before they read.
pub fn parquet_reader_factory(
    cache: &BlockCache,
    store: Arc<dyn ObjectStore>,
    metadata_cache: Arc<FileMetadataCache>,
    condition_cache: Option<Arc<ConditionCache>>,
    pages: Option<Arc<DecompressedPages>>,
    fill: bool,
) -> Arc<dyn ParquetFileReaderFactory> {
    let served = cache.served(&store).map(|served| match fill {
        true => served,
        false => Arc::new(served.without_fill()),
    });
    match served {
        Some(store) => Arc::new(PrefetchingReaderFactory {
            store,
            reach: cache.can_prefetch().then_some(PrefetchReach {
                speculative_chunk_bytes: cache.prefetch_config().speculative_chunk_bytes,
                read_ahead_bytes: cache.prefetch_config().read_ahead_bytes,
            }),
            files_ahead: cache.prefetch_config().files_ahead,
            gate: cache.scan_gate().cloned(),
            metadata_cache,
            condition_cache,
            pages,
            fill,
        }),
        None => Arc::new(
            CachedParquetFileReaderFactory::new(store, metadata_cache)
                .with_condition_cache(condition_cache),
        ),
    }
}

/// Creates readers with another factory, which read the files' Bloom filters as probes,
/// prefetches through the block cache's `store`, and keeps the decompressed pages of the files
/// it reads in `pages`, filling it if `fill`. Its readers wait at `gate` before they read.
#[derive(Debug)]
struct PrefetchingReaderFactory {
    store: Arc<BlockCacheObjectStore>,
    /// How far its scans prefetch beyond what their decoders ask for.
    reach: Option<PrefetchReach>,
    /// How many files with data its scans plan ahead of the one they read.
    files_ahead: usize,
    gate: Option<Arc<ScanGate>>,
    metadata_cache: Arc<FileMetadataCache>,
    condition_cache: Option<Arc<ConditionCache>>,
    pages: Option<Arc<DecompressedPages>>,
    fill: bool,
}

impl ParquetFileReaderFactory for PrefetchingReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion::common::Result<Box<dyn AsyncFileReader + Send>> {
        let location = partitioned_file.object_meta.location.clone();
        let file_metrics = ParquetFileMetrics::new(partition_index, location.as_ref(), metrics);
        let object_meta = partitioned_file.object_meta.clone();
        let inner = ParquetFileReader::new(file_metrics, self.store.clone(), partitioned_file)
            .with_metadata_cache(Some(Arc::clone(&self.metadata_cache)))
            .with_metadata_hint(metadata_size_hint);
        Ok(Box::new(ProbingReader {
            inner,
            store: Arc::clone(&self.store),
            gate: self.gate.clone(),
            location,
            object_meta,
            metadata_cache: Arc::clone(&self.metadata_cache),
            metadata_size_hint,
        }))
    }

    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        self.condition_cache.clone()
    }

    fn page_cache(&self, partitioned_file: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
        let pages = self.pages.as_ref()?;
        Some(pages.file(
            Arc::clone(&self.store),
            partitioned_file.object_meta.location.clone(),
            self.fill,
        ))
    }

    fn files_ahead(&self) -> usize {
        self.files_ahead
    }

    fn cached_bytes(
        &self,
        partitioned_file: &PartitionedFile,
        ranges: &[Range<u64>],
    ) -> Option<Vec<u64>> {
        Some(
            self.store
                .cached_bytes_of_each(&partitioned_file.object_meta.location, ranges),
        )
    }

    fn create_prefetch(
        &self,
        _partition_index: usize,
        partitioned_file: &PartitionedFile,
    ) -> Option<Box<dyn ParquetFilePrefetch>> {
        Some(Box::new(FilePrefetch {
            store: Arc::clone(&self.store),
            reach: self.reach?,
            gate: self.gate.clone(),
            location: partitioned_file.object_meta.location.clone(),
            scope: Arc::default(),
        }))
    }
}

/// A reader of a file that reads its metadata, page index and Bloom filters as probes, through
/// the block cache's `store`, so that they are kept in slices with the metadata planning probed
/// rather than fetch the blocks of data around them, and the rest through `inner`. The Parquet
/// readers read the page index and Bloom filters through
/// [`AsyncFileReader::get_metadata_ranges`], so it keeps no index of where they are: such an
/// index takes a look at every column chunk of the file, at every opening of it. Its reads for
/// a query wait at `gate` while the server is short of memory.
struct ProbingReader {
    inner: ParquetFileReader,
    store: Arc<BlockCacheObjectStore>,
    gate: Option<Arc<ScanGate>>,
    location: Path,
    object_meta: ObjectMeta,
    metadata_cache: Arc<FileMetadataCache>,
    metadata_size_hint: Option<usize>,
}

impl ProbingReader {
    /// `range` of the file, read as a probe.
    fn probe(&self, range: Range<u64>) -> BoxFuture<'static, parquet::errors::Result<Bytes>> {
        self.inner
            .file_metrics()
            .bytes_scanned
            .add((range.end - range.start) as usize);
        let (store, location) = (Arc::clone(&self.store), self.location.clone());
        async move {
            let mut options = GetOptions {
                range: Some(GetRange::Bounded(range.clone())),
                ..Default::default()
            };
            options.extensions.insert(ProbeRead { within: range });
            let read = async { store.get_opts(&location, options).await?.bytes().await };
            read.await
                .map_err(|e| parquet::errors::ParquetError::External(Box::new(e)))
        }
        .boxed()
    }
}

impl AsyncFileReader for ProbingReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let gate = self.gate.clone();
        let bytes = range_bytes(&range);
        let read = self.inner.get_bytes(range);
        gated(gate.as_ref(), bytes, read)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        let gate = self.gate.clone();
        let bytes = ranges.iter().map(range_bytes).sum();
        let read = self.inner.get_byte_ranges(ranges);
        gated(gate.as_ref(), bytes, read)
    }

    fn get_metadata_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        let gate = self.gate.clone();
        let bytes = ranges.iter().map(range_bytes).sum();
        let probes = ranges.into_iter().map(|range| self.probe(range));
        gated(
            gate.as_ref(),
            bytes,
            futures::future::try_join_all(probes).boxed(),
        )
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        async move {
            // As `ParquetFileReader` reads it, but with the reads of a footer and page index
            // that the cache does not hold made as probes.
            let store: Arc<dyn ObjectStore> = Arc::clone(&self.store) as _;
            let store = MetadataReads::new(store);
            let metadata = DFParquetMetadata::new(&store, &self.object_meta)
                .with_file_metadata_cache(Some(Arc::clone(&self.metadata_cache)))
                .with_metadata_size_hint(self.metadata_size_hint)
                .with_page_index_policy(options.map(|o| o.column_index_policy()))
                .fetch_metadata()
                .await
                .map_err(|e| {
                    parquet::errors::ParquetError::General(format!(
                        "Failed to fetch metadata for file {}: {e}",
                        self.object_meta.location,
                    ))
                })?;
            Ok(metadata)
        }
        .boxed()
    }
}

/// `read` once `gate` lets the query this thread works for read `bytes`; at once if there is no
/// gate or no query.
fn gated<'a, T: Send + 'a>(
    gate: Option<&Arc<ScanGate>>,
    bytes: usize,
    read: BoxFuture<'a, parquet::errors::Result<T>>,
) -> BoxFuture<'a, parquet::errors::Result<T>> {
    let (Some(gate), Some(query)) = (gate, lakeserve_memory::current()) else {
        return read;
    };
    let admit = gate.admit(query, bytes);
    async move {
        let _permit = admit
            .await
            .map_err(|e| parquet::errors::ParquetError::External(Box::new(e)))?;
        read.await
    }
    .boxed()
}

fn range_bytes(range: &Range<u64>) -> usize {
    usize::try_from(range.end.saturating_sub(range.start)).unwrap_or(usize::MAX)
}

/// Prefetches ranges of a file through the block cache for one scan of it, which keeps what it
/// fetched for its reads until it ends; not while `gate` holds reads back.
struct FilePrefetch {
    store: Arc<BlockCacheObjectStore>,
    reach: PrefetchReach,
    gate: Option<Arc<ScanGate>>,
    location: Path,
    scope: Arc<PrefetchScope>,
}

impl FilePrefetch {
    fn start(&mut self, ranges: &[Range<u64>], advise_files: bool) -> bool {
        let bytes = ranges.iter().map(range_bytes).sum();
        if self.gate.as_ref().is_some_and(|gate| !gate.is_open(bytes)) {
            return false;
        }
        self.store
            .prefetch_ranges(&self.location, ranges, &self.scope, advise_files)
    }
}

impl ParquetFilePrefetch for FilePrefetch {
    fn prefetch(&mut self, ranges: &[Range<u64>]) -> bool {
        self.start(ranges, true)
    }

    fn prefetch_ahead(&mut self, ranges: &[Range<u64>]) -> bool {
        self.start(ranges, false)
    }

    fn reach(&self) -> PrefetchReach {
        self.reach
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeSet;

    use bytes::Bytes;
    use datafusion::arrow::array::{BinaryArray, Int64Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::logical_expr::Operator;
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
    use datafusion::parquet::file::properties::{BloomFilterPosition, WriterProperties};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, col, lit};
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use lakeserve_common_datafusion::scan::page_index_range;
    use object_store::memory::InMemory;
    use object_store::{ObjectMeta, ObjectStoreExt, PutPayload};
    use tokio::runtime::Handle;

    use super::*;
    use crate::block_cache::{BLOCK_SIZE, BlockCacheConfig, BlockCacheDiskConfig};
    use crate::counting::{CountingObjectStore, ObjectStoreCounters};

    /// A file of six row groups of 1000 rows, each about 2.5 MB: column `a` counts the rows, and
    /// column `b` holds 2500 bytes of each row.
    fn parquet_file() -> (SchemaRef, Bytes) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
        ]));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1000))
            .set_column_dictionary_enabled("b".into(), false)
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties)).unwrap();
        let row = |i: i64| format!("{i:0>2500}");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..6000)),
                Arc::new(StringArray::from_iter_values((0..6000).map(row))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        (schema, Bytes::from(buffer))
    }

    /// A block cache in `dir`.
    fn block_cache(dir: &tempfile::TempDir) -> Arc<BlockCache> {
        let config = BlockCacheConfig {
            disk: BlockCacheDiskConfig {
                path: Some(dir.path().display().to_string()),
                size: 1 << 30,
                ..Default::default()
            },
            ..Default::default()
        };
        Arc::new(BlockCache::try_new(&config, None, Handle::current()).unwrap())
    }

    /// The blocks that `range` of a file covers.
    fn blocks(range: Range<u64>) -> impl Iterator<Item = u64> {
        range.start / BLOCK_SIZE..range.end.div_ceil(BLOCK_SIZE)
    }

    fn row_group_bytes(metadata: &ParquetMetaData, row_group: usize) -> Range<u64> {
        let columns = metadata.row_group(row_group).columns();
        let start = columns[0].byte_range().0;
        let (last, length) = columns[columns.len() - 1].byte_range();
        start..last + length
    }

    #[tokio::test]
    async fn probe_reads_keep_the_parquet_reader_byte_count() {
        let objects = Arc::new(InMemory::new());
        let path = Path::from("t.parquet");
        objects
            .put(&path, PutPayload::from(vec![7; 100]))
            .await
            .unwrap();
        let meta = objects.head(&path).await.unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(BlockCacheObjectStore::new(
            objects,
            block_cache(&dir),
            "memory://test".to_string(),
        ));
        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetFileMetrics::new(0, path.as_ref(), &metrics);
        let scanned = file_metrics.bytes_scanned.clone();
        let inner = ParquetFileReader::new(
            file_metrics,
            store.clone(),
            PartitionedFile::new_from_meta(meta.clone()),
        );
        let metadata_cache = SessionContext::new()
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let mut reader = ProbingReader {
            inner,
            store,
            gate: None,
            location: path,
            object_meta: meta,
            metadata_cache,
            metadata_size_hint: None,
        };
        reader
            .get_metadata_ranges(std::iter::once(10..20).collect())
            .await
            .unwrap();
        reader
            .get_metadata_ranges(vec![10..20, 30..40])
            .await
            .unwrap();
        reader.get_byte_ranges(vec![10..20, 50..60]).await.unwrap();
        assert_eq!(scanned.value(), 50);
    }

    #[tokio::test]
    async fn test_readers_read_bloom_filters_as_probes_in_slices() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100_000))
            .set_bloom_filter_enabled(true)
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties)).unwrap();
        let column = Arc::new(Int64Array::from_iter_values(0..300_000));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(buffer);
        let objects = Arc::new(InMemory::new());
        let path = Path::from("t.parquet");
        objects
            .put(&path, PutPayload::from(file.clone()))
            .await
            .unwrap();
        let counters = Arc::new(ObjectStoreCounters::default());
        let counted = Arc::new(CountingObjectStore::new(objects, Arc::clone(&counters)));
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let store: Arc<dyn ObjectStore> =
            cache.serve(counted, &url::Url::parse("s3://bucket").unwrap());
        let metadata_cache = SessionContext::new()
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let factory = parquet_reader_factory(&cache, store, metadata_cache, None, None, true);
        let meta = ObjectMeta {
            location: path.clone(),
            last_modified: chrono::Utc::now(),
            size: file.len() as u64,
            e_tag: None,
            version: None,
        };
        let partitioned = PartitionedFile::new_from_meta(meta);
        let metrics = ExecutionPlanMetricsSet::new();
        let mut reader = factory
            .create_reader(0, partitioned, None, &metrics)
            .unwrap();
        let metadata = reader.get_metadata(None).await.unwrap();
        let column = metadata.row_group(1).column(0);
        let offset = column.bloom_filter_offset().unwrap() as u64;
        let filter = offset..offset + column.bloom_filter_length().unwrap() as u64;
        assert!(filter.end - filter.start < BLOCK_SIZE / 4);
        let fetched = counters.snapshot().get_bytes;
        // As the Parquet readers read a Bloom filter whole.
        let bytes = reader
            .get_metadata_ranges(vec![filter.clone()])
            .await
            .unwrap();
        assert_eq!(
            &bytes[0][..],
            &file[filter.start as usize..filter.end as usize]
        );
        // The filter's slices, not its block.
        let slices = filter.start / (64 << 10)..filter.end.div_ceil(64 << 10);
        let slice_bytes = (slices.end - slices.start) * (64 << 10);
        assert!(counters.snapshot().get_bytes - fetched <= slice_bytes);
    }

    #[tokio::test]
    async fn test_readers_read_footers_and_page_indexes_of_unread_files_as_slices() {
        let (_, file) = parquet_file();
        let objects = Arc::new(InMemory::new());
        let path = Path::from("t.parquet");
        objects
            .put(&path, PutPayload::from(file.clone()))
            .await
            .unwrap();
        let counters = Arc::new(ObjectStoreCounters::default());
        let counted = Arc::new(CountingObjectStore::new(objects, Arc::clone(&counters)));
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let store: Arc<dyn ObjectStore> =
            cache.serve(counted, &url::Url::parse("s3://bucket").unwrap());
        let metadata_cache = SessionContext::new()
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let factory = parquet_reader_factory(&cache, store, metadata_cache, None, None, true);
        let meta = ObjectMeta {
            location: path.clone(),
            last_modified: chrono::Utc::now(),
            size: file.len() as u64,
            e_tag: None,
            version: None,
        };
        let metrics = ExecutionPlanMetricsSet::new();
        // A hint smaller than the footer and page index: the reads that follow it are of
        // metadata too.
        let mut reader = factory
            .create_reader(
                0,
                PartitionedFile::new_from_meta(meta),
                Some(1024),
                &metrics,
            )
            .unwrap();
        let options = ArrowReaderOptions::new()
            .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::Required);
        let metadata = reader.get_metadata(Some(&options)).await.unwrap();
        assert!(metadata.offset_index().is_some());
        let index = page_index_range(&metadata).unwrap();
        // The slices of the footer and page index, not the blocks of data before them.
        let slices = index.start / (64 << 10)..(file.len() as u64).div_ceil(64 << 10);
        let fetched = counters.snapshot().get_bytes;
        assert!(
            fetched <= (slices.end - slices.start + 1) * (64 << 10),
            "{fetched}"
        );
        assert!(fetched < BLOCK_SIZE / 2, "{fetched}");
    }

    #[tokio::test]
    async fn test_scans_prefetch_only_through_a_cache_that_serves_their_store() {
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let url = url::Url::parse("s3://bucket").unwrap();
        let plain: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let served: Arc<dyn ObjectStore> = cache.serve(Arc::clone(&plain), &url);
        let metadata_cache = SessionContext::new()
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let file = PartitionedFile::new("t.parquet", 10);
        let factory = parquet_reader_factory(
            &cache,
            served,
            Arc::clone(&metadata_cache),
            None,
            None,
            true,
        );
        assert!(factory.create_prefetch(0, &file).is_some());
        let memory_only = Arc::new(
            BlockCache::try_new(&BlockCacheConfig::default(), None, Handle::current()).unwrap(),
        );
        let served = memory_only.serve(Arc::clone(&plain), &url);
        let factory = parquet_reader_factory(
            &memory_only,
            served,
            Arc::clone(&metadata_cache),
            None,
            None,
            true,
        );
        assert!(factory.create_prefetch(0, &file).is_none());
        assert_eq!(
            factory.files_ahead(),
            memory_only.prefetch_config().files_ahead
        );
        let factory = parquet_reader_factory(&cache, plain, metadata_cache, None, None, true);
        assert!(factory.create_prefetch(0, &file).is_none());
    }

    #[tokio::test]
    async fn test_a_scan_prefetches_the_row_groups_it_reads_and_no_others() {
        let (schema, file) = parquet_file();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .unwrap();
        let objects = Arc::new(InMemory::new());
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let counters = Arc::new(ObjectStoreCounters::default());
        let counted = Arc::new(CountingObjectStore::new(objects, Arc::clone(&counters)));
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let url = url::Url::parse("s3://bucket").unwrap();
        let store: Arc<dyn ObjectStore> = cache.serve(counted, &url);
        let ctx = SessionContext::new();
        ctx.register_object_store(&url, Arc::clone(&store));
        let metadata_cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        let scan = || {
            // Statistics rule out row groups 2 to 5.
            let predicate = Arc::new(BinaryExpr::new(
                col("a", &schema).unwrap(),
                Operator::Lt,
                lit(2000_i64),
            ));
            let factory = parquet_reader_factory(
                &cache,
                Arc::clone(&store),
                Arc::clone(&metadata_cache),
                None,
                None,
                true,
            );
            let source = ParquetSource::new(Arc::clone(&schema))
                .with_predicate(predicate)
                .with_parquet_file_reader_factory(factory);
            let config = FileScanConfigBuilder::new(
                ObjectStoreUrl::parse("s3://bucket").unwrap(),
                Arc::new(source),
            )
            .with_file(PartitionedFile::new("t.parquet", file.len() as u64))
            .build();
            collect(DataSourceExec::from_data_source(config), ctx.task_ctx())
        };
        let rows: usize = scan()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 2000);
        // Row group 1 was fetched ahead while row group 0 decoded.
        assert!(cache.prefetch_fetched_bytes() > 0);
        // No block that only pruned row groups take was fetched.
        let read = blocks(0..row_group_bytes(&metadata, 1).end)
            .chain(blocks(row_group_bytes(&metadata, 5).end..file.len() as u64))
            .collect::<BTreeSet<_>>();
        let gets = counters.snapshot().get_requests;
        assert!(gets <= read.len() as u64, "{gets} requests for {read:?}");
        // A second scan finds every block it reads cached.
        scan().await.unwrap();
        assert_eq!(counters.snapshot().get_requests, gets);
    }

    /// A scan of `parquet_file()` that filters on `a` while decoding, with `b` projected, through
    /// a cache configured by `prefetch`: the bytes it prefetched, its rows, the sizes of the
    /// chunks of `b` and how many files it plans ahead.
    async fn filtered_scan(
        prefetch: crate::BlockCachePrefetchConfig,
    ) -> (u64, usize, Vec<u64>, usize) {
        let (schema, file) = parquet_file();
        let objects = Arc::new(InMemory::new());
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let config = BlockCacheConfig {
            disk: BlockCacheDiskConfig {
                path: Some(dir.path().display().to_string()),
                size: 1 << 30,
                ..Default::default()
            },
            prefetch,
            ..Default::default()
        };
        let cache = Arc::new(BlockCache::try_new(&config, None, Handle::current()).unwrap());
        let url = url::Url::parse("s3://bucket").unwrap();
        let store: Arc<dyn ObjectStore> = cache.serve(objects, &url);
        let ctx = SessionContext::new();
        ctx.register_object_store(&url, Arc::clone(&store));
        let metadata_cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        // Every row group holds rows with `a % 7 = 0`.
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col("a", &schema).unwrap(),
                Operator::Modulo,
                lit(7_i64),
            )),
            Operator::Eq,
            lit(0_i64),
        ));
        let factory =
            parquet_reader_factory(&cache, Arc::clone(&store), metadata_cache, None, None, true);
        let files_ahead = factory.files_ahead();
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_predicate(predicate)
            .with_parquet_file_reader_factory(factory)
            .with_pushdown_filters(true);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("s3://bucket").unwrap(),
            Arc::new(source),
        )
        .with_file(PartitionedFile::new("t.parquet", file.len() as u64))
        .build();
        let batches = collect(DataSourceExec::from_data_source(config), ctx.task_ctx())
            .await
            .unwrap();
        let rows = batches.iter().map(RecordBatch::num_rows).sum();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .unwrap();
        let b_chunks = (0..metadata.num_row_groups())
            .map(|rg| metadata.row_group(rg).column(1).byte_range().1)
            .collect();
        (cache.prefetch_fetched_bytes(), rows, b_chunks, files_ahead)
    }

    #[tokio::test]
    async fn test_a_filtered_scan_prefetches_the_columns_it_reads_after_its_filter() {
        let off = crate::BlockCachePrefetchConfig {
            speculative_chunk_bytes: 0,
            read_ahead_bytes: 0,
            files_ahead: 1,
            complete_blocks: false,
        };
        let (without, rows, b_chunks, ahead) = filtered_scan(off).await;
        // Completions of the blocks read in part would fetch `b` too: the prefetches alone.
        let on = crate::BlockCachePrefetchConfig {
            complete_blocks: false,
            ..Default::default()
        };
        let (with, rows_with, _, ahead_with) = filtered_scan(on).await;
        assert_eq!((rows, rows_with), (858, 858));
        assert_eq!((ahead, ahead_with), (1, 2));
        // The late column `b`, about 2.5 MB of each row group, is fetched ahead rather than once
        // the filter has run.
        let late: u64 = b_chunks.iter().sum();
        assert!(
            with >= without + late / 2,
            "prefetched {with} with, {without} without, b {late}"
        );
    }

    /// Scans `file`, stored as `t.parquet`, through `cache` and the decompressed pages `pages`;
    /// returns its rows.
    async fn scan_with_pages(
        schema: &SchemaRef,
        file: &Bytes,
        cache: &Arc<BlockCache>,
        pages: &Arc<DecompressedPages>,
        fill: bool,
    ) -> Vec<RecordBatch> {
        let objects = Arc::new(InMemory::new());
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let url = url::Url::parse("s3://bucket").unwrap();
        let store: Arc<dyn ObjectStore> = cache.serve(objects, &url);
        let ctx = SessionContext::new();
        ctx.register_object_store(&url, Arc::clone(&store));
        let factory = parquet_reader_factory(
            cache,
            store,
            ctx.runtime_env().cache_manager.get_file_metadata_cache(),
            None,
            Some(Arc::clone(pages)),
            fill,
        );
        let source =
            ParquetSource::new(Arc::clone(schema)).with_parquet_file_reader_factory(factory);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("s3://bucket").unwrap(),
            Arc::new(source),
        )
        .with_file(PartitionedFile::new("t.parquet", file.len() as u64))
        .build();
        collect(DataSourceExec::from_data_source(config), ctx.task_ctx())
            .await
            .unwrap()
    }

    /// A file of 6000 rows in zstd: column `a` counts them, column `b` holds random-looking
    /// bytes that zstd does not shrink, column `c` a string that it shrinks a lot.
    fn zstd_file() -> (SchemaRef, Bytes) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Binary, false),
            Field::new("c", DataType::Utf8, false),
        ]));
        let properties = WriterProperties::builder()
            .set_compression(datafusion::parquet::basic::Compression::ZSTD(
                Default::default(),
            ))
            .set_dictionary_enabled(false)
            .set_max_row_group_row_count(Some(2000))
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties)).unwrap();
        // splitmix64
        let noise = |i: u64| {
            (0..4u64)
                .flat_map(|k| {
                    let mut z = (i * 4 + k)
                        .wrapping_add(1)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    (z ^ (z >> 31)).to_le_bytes()
                })
                .collect::<Vec<u8>>()
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..6000)),
                Arc::new(BinaryArray::from_iter_values((0..6000).map(noise))),
                Arc::new(StringArray::from_iter_values(
                    (0..6000).map(|_| "x".repeat(200)),
                )),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        (schema, Bytes::from(buffer))
    }

    #[tokio::test]
    async fn test_pages_read_twice_are_kept_and_read_again_decompressed() {
        let (schema, file) = zstd_file();
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let pages = DecompressedPages::new(64 << 20).unwrap();
        let first = scan_with_pages(&schema, &file, &cache, &pages, true).await;
        let read = pages.stats().misses;
        assert!(read > 0);
        assert_eq!(pages.stats().admitted, 0);
        assert_eq!(pages.memory_used(), 0);
        let second = scan_with_pages(&schema, &file, &cache, &pages, true).await;
        assert_eq!(pages.stats().admitted, read);
        let third = scan_with_pages(&schema, &file, &cache, &pages, true).await;
        let stats = pages.stats();
        assert_eq!((stats.hits, stats.misses), (read, 2 * read));
        assert!(stats.decompress_nanos > 0);
        assert_eq!(first, second);
        assert_eq!(first, third);
    }

    #[tokio::test]
    async fn test_scans_that_do_not_fill_read_pages_without_keeping_them() {
        let (schema, file) = zstd_file();
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let pages = DecompressedPages::new(64 << 20).unwrap();
        for _ in 0..3 {
            scan_with_pages(&schema, &file, &cache, &pages, false).await;
        }
        assert_eq!(pages.stats().admitted, 0);
        assert_eq!(pages.memory_used(), 0);
    }

    #[tokio::test]
    async fn test_pages_give_memory_back_and_take_it_again() {
        let (schema, file) = zstd_file();
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let pages = DecompressedPages::new(64 << 20).unwrap();
        for _ in 0..2 {
            scan_with_pages(&schema, &file, &cache, &pages, true).await;
        }
        let held = pages.memory_used();
        assert!(held > 0);
        assert_eq!(pages.resize(held / 2), held - pages.memory_used());
        // Each shard rounds its share of the capacity up.
        assert!(pages.memory_used() <= held / 2 + 8);
        assert_eq!(pages.capacity(), held / 2);
        pages.resize(u64::MAX);
        assert_eq!(pages.capacity(), 64 << 20);
        scan_with_pages(&schema, &file, &cache, &pages, true).await;
        assert_eq!(pages.memory_used(), held);
    }

    /// A file of six row groups of 100,000 values of `a`, counting up, each with a Bloom filter
    /// of 32 KiB, which the file holds together after its row groups, and of `b`, about 2.5 MB a
    /// row group without a filter: the filters lie apart from the blocks of the chunks of `a`.
    fn bloom_filtered_file() -> (SchemaRef, Bytes) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
        ]));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100_000))
            .set_dictionary_enabled(false)
            .set_bloom_filter_enabled(false)
            .set_column_bloom_filter_enabled("a".into(), true)
            .set_column_bloom_filter_max_ndv("a".into(), 30_000)
            .set_bloom_filter_position(BloomFilterPosition::End)
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties)).unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..600_000)),
                Arc::new(StringArray::from_iter_values(
                    (0..600_000).map(|i| format!("{i:0>25}")),
                )),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        (schema, Bytes::from(buffer))
    }

    /// The filter `a = 204321`: a dynamic filter, as a join or a limit pushes into a scan, if
    /// `dynamic`.
    fn point_lookup(schema: &SchemaRef, dynamic: bool) -> Arc<dyn PhysicalExpr> {
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("a", schema).unwrap(),
            Operator::Eq,
            lit(204_321_i64),
        ));
        if !dynamic {
            return predicate;
        }
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", schema).unwrap()],
            lit(true),
        ));
        filter.update(predicate).unwrap();
        filter
    }

    /// Scans `a` of `t.parquet` through `factory`, filtered by `predicate` if any; returns its
    /// rows.
    async fn scan_a(
        ctx: &SessionContext,
        schema: &SchemaRef,
        size: u64,
        factory: Arc<dyn ParquetFileReaderFactory>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
    ) -> usize {
        let mut source =
            ParquetSource::new(Arc::clone(schema)).with_parquet_file_reader_factory(factory);
        if let Some(predicate) = predicate {
            source = source.with_predicate(predicate).with_pushdown_filters(true);
        }
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("s3://bucket").unwrap(),
            Arc::new(source),
        )
        .with_projection_indices(Some(vec![0]))
        .unwrap()
        .with_file(PartitionedFile::new("t.parquet", size))
        .build();
        let batches = collect(DataSourceExec::from_data_source(config), ctx.task_ctx())
            .await
            .unwrap();
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// A dynamic filter reads the Bloom filter of a row group from the store while the cache does
    /// not hold the row group's column chunks, and leaves it unread once it does; a static filter
    /// reads it either way.
    #[tokio::test]
    async fn test_a_dynamic_filter_reads_no_bloom_filter_of_column_chunks_the_cache_holds() {
        let (schema, file) = bloom_filtered_file();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .unwrap();
        // Statistics keep the third row group only: its filter is the one a scan reads, which
        // lies apart from the data before the filters and the footer after them.
        let chunk = metadata.row_group(2).column(0);
        let offset = chunk.bloom_filter_offset().unwrap() as u64;
        let filter = offset..offset + chunk.bloom_filter_length().unwrap() as u64;
        let (start, length) = metadata.row_group(5).column(0).byte_range();
        assert!(
            filter.start / BLOCK_SIZE > (start + length) / BLOCK_SIZE,
            "{filter:?}"
        );
        let url = url::Url::parse("s3://bucket").unwrap();
        let scan_through = |cache: Arc<BlockCache>| {
            let objects = Arc::new(RecordingStore {
                inner: InMemory::new(),
                reads: Default::default(),
            });
            let store: Arc<dyn ObjectStore> =
                cache.serve(Arc::clone(&objects) as Arc<dyn ObjectStore>, &url);
            let ctx = SessionContext::new();
            ctx.register_object_store(&url, Arc::clone(&store));
            let metadata_cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
            let served = cache.served(&store).unwrap();
            let factory = parquet_reader_factory(&cache, store, metadata_cache, None, None, true);
            (objects, ctx, factory, served)
        };
        let reads_filter = |objects: &RecordingStore| {
            (objects.reads.lock().unwrap().iter())
                .any(|read| read.start < filter.end && filter.start < read.end)
        };

        // Before the cache holds the chunks of `a`, the filter is read from the store.
        let dir = tempfile::tempdir().unwrap();
        let (objects, ctx, factory, _) = scan_through(block_cache(&dir));
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let size = file.len() as u64;
        let lookup = point_lookup(&schema, true);
        assert_eq!(scan_a(&ctx, &schema, size, factory, Some(lookup)).await, 1);
        assert!(reads_filter(&objects));

        // Once a scan read them, the filter is not, though the cache does not hold it: a cache
        // that fetches no more than reads ask for, so that it holds no part of the filter.
        let dir = tempfile::tempdir().unwrap();
        let config = BlockCacheConfig {
            disk: BlockCacheDiskConfig {
                path: Some(dir.path().display().to_string()),
                size: 1 << 30,
                ..Default::default()
            },
            prefetch: crate::BlockCachePrefetchConfig {
                speculative_chunk_bytes: 0,
                read_ahead_bytes: 0,
                files_ahead: 1,
                complete_blocks: false,
            },
            ..Default::default()
        };
        let cache = Arc::new(BlockCache::try_new(&config, None, Handle::current()).unwrap());
        let (objects, ctx, factory, served) = scan_through(cache);
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let unfiltered = scan_a(&ctx, &schema, size, Arc::clone(&factory), None).await;
        assert_eq!(unfiltered, 600_000);
        let location = Path::from("t.parquet");
        let (start, length) = chunk.byte_range();
        let held = served.cached_bytes_of_each(&location, &[start..start + length, filter.clone()]);
        assert_eq!(held[0], length);
        assert!(held[1] < filter.end - filter.start, "{held:?}");
        let reads = objects.reads.lock().unwrap().len();
        let lookup = point_lookup(&schema, true);
        let rows = scan_a(&ctx, &schema, size, Arc::clone(&factory), Some(lookup)).await;
        assert_eq!(rows, 1);
        assert_eq!(objects.reads.lock().unwrap().len(), reads);
        assert!(!reads_filter(&objects));
        // A static filter, as a point lookup's, reads it.
        let lookup = point_lookup(&schema, false);
        assert_eq!(scan_a(&ctx, &schema, size, factory, Some(lookup)).await, 1);
        assert!(reads_filter(&objects));
    }

    /// A store that records the ranges of the reads that reach it.
    #[derive(Debug)]
    struct RecordingStore {
        inner: InMemory,
        reads: std::sync::Mutex<Vec<Range<u64>>>,
    }

    impl std::fmt::Display for RecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RecordingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RecordingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let result = self.inner.get_opts(location, options).await?;
            self.reads.lock().unwrap().push(result.range.clone());
            Ok(result)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// A file of 300 Int64 columns in 8 row groups of 256 rows, in pages of 16 rows, with a page
    /// index: column `c{i}` of row `r` holds `r * (i + 1)`.
    fn wide_file() -> (SchemaRef, Bytes) {
        let schema = Arc::new(Schema::new(
            (0..300)
                .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
                .collect::<Vec<_>>(),
        ));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(256))
            .set_data_page_row_count_limit(16)
            .set_write_batch_size(16)
            .set_dictionary_enabled(false)
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties)).unwrap();
        let columns = (0..300)
            .map(|i| {
                Arc::new(Int64Array::from_iter_values((0..2048).map(|r| r * (i + 1))))
                    as datafusion::arrow::array::ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        (schema, Bytes::from(buffer))
    }

    /// A scan of two columns of a wide file, filtered within a row group, reads the page index
    /// of the columns it reads, of that row group, with what lies between them, rather than all
    /// of the file's page index.
    #[tokio::test]
    async fn test_a_filtered_scan_reads_the_page_index_of_its_columns() {
        let (schema, file) = wide_file();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .unwrap();
        let index = page_index_range(&metadata).unwrap();
        assert!(index.end - index.start > 1 << 20, "{index:?}");
        let objects = Arc::new(RecordingStore {
            inner: InMemory::new(),
            reads: Default::default(),
        });
        objects
            .put(&Path::from("t.parquet"), PutPayload::from(file.clone()))
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let cache = block_cache(&dir);
        let url = url::Url::parse("s3://bucket").unwrap();
        let store: Arc<dyn ObjectStore> =
            cache.serve(Arc::clone(&objects) as Arc<dyn ObjectStore>, &url);
        let ctx = SessionContext::new();
        ctx.register_object_store(&url, Arc::clone(&store));
        let metadata_cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        let factory = parquet_reader_factory(&cache, store, metadata_cache, None, None, true);
        // Rows 600 to 615, in the 3rd row group.
        let c0 = || col("c0", &schema).unwrap();
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(c0(), Operator::GtEq, lit(600_i64))),
            Operator::And,
            Arc::new(BinaryExpr::new(c0(), Operator::Lt, lit(616_i64))),
        ));
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_predicate(predicate)
            .with_parquet_file_reader_factory(factory);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("s3://bucket").unwrap(),
            Arc::new(source),
        )
        .with_file(PartitionedFile::new("t.parquet", file.len() as u64))
        .with_projection_indices(Some(vec![0, 1]))
        .unwrap()
        .build();
        let batches = collect(DataSourceExec::from_data_source(config), ctx.task_ctx())
            .await
            .unwrap();
        // The two pages of 16 rows that hold the range: a filter after the scan drops the rest.
        let c1: Vec<i64> = (batches.iter())
            .flat_map(|batch| {
                let column = batch.column(1).as_any().downcast_ref::<Int64Array>();
                column.unwrap().values().to_vec()
            })
            .collect();
        assert_eq!(c1, (592..624).map(|r| r * 2).collect::<Vec<_>>());
        let read: u64 = (objects.reads.lock().unwrap().iter())
            .map(|read| {
                read.end
                    .min(index.end)
                    .saturating_sub(read.start.max(index.start))
            })
            .sum();
        // The indexes of `c0` and `c1` in the 3rd row group, read as one with the bytes between
        // them, which are under the coalescing gap apart, in slices: not the rest of the file's
        // page index.
        let chunks = &metadata.row_group(2).columns()[..2];
        let selected = (chunks.iter())
            .flat_map(|chunk| {
                [
                    (chunk.column_index_offset(), chunk.column_index_length()),
                    (chunk.offset_index_offset(), chunk.offset_index_length()),
                ]
            })
            .filter_map(|(offset, length)| {
                let offset = u64::try_from(offset?).unwrap();
                Some(offset..offset + u64::try_from(length?).unwrap())
            })
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap();
        let slices = selected.start / (64 << 10)..selected.end.div_ceil(64 << 10);
        // The footer's read, after the page index, may take a slice of its end too.
        assert!(
            read <= (slices.end - slices.start + 1) * (64 << 10),
            "{read} of {}, {selected:?} selected",
            index.end - index.start
        );
        assert!(read < (index.end - index.start) * 3 / 4, "{read}");
    }
}
