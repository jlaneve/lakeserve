//! The reader factory of a session's Parquet scans.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::{
    CachedParquetFileReaderFactory, DefaultParquetFileReaderFactory, ParquetFilePrefetch,
    ParquetFileReaderFactory,
};
use datafusion::execution::cache::cache_manager::{
    CacheManager, CachedFileMetadataEntry, FileMetadataCache,
};
use datafusion::execution::cache::condition_cache::ConditionCache;
use datafusion::execution::cache::default_cache::DefaultCache;
use datafusion::execution::cache::{Cache, CacheEntryInfo};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::object_store::ObjectStore;
use datafusion::object_store::path::{Path, PathPart};
use datafusion::parquet;
use datafusion::parquet::arrow::arrow_reader::ArrowReaderOptions;
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::file::metadata::ParquetMetaData;
use datafusion::parquet::file::page_cache::PageCache;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::prelude::SessionConfig;
use futures::future::BoxFuture;
use lakeserve_common::storage_credentials::is_scoped_scheme;

use crate::extension::SessionExtension;

/// Creates the reader factory of a Parquet scan over a store, whose readers take file metadata
/// from the cache, and whose scans skip and record the granules their filters match no row of in
/// the condition cache.
pub type CreateParquetReaderFactory = dyn Fn(
        Arc<dyn ObjectStore>,
        Arc<FileMetadataCache>,
        Option<Arc<ConditionCache>>,
    ) -> Arc<dyn ParquetFileReaderFactory>
    + Send
    + Sync;

/// What creates the reader factories of a session's Parquet scans: a session configuration
/// extension.
#[derive(Clone)]
pub struct ParquetReaderFactoryProvider {
    pub create: Arc<CreateParquetReaderFactory>,
    /// What creates those of the scans that read more than these bytes, if it differs.
    pub large_scans: Option<(u64, Arc<CreateParquetReaderFactory>)>,
    /// The bytes that scans reading through these factories keep in flight between them, as the
    /// cache that serves them measures its store, if one does.
    pub bytes_in_flight: Option<Arc<dyn Fn() -> u64 + Send + Sync>>,
    /// The bytes that ranged reads through these factories may hold at once before a read waits
    /// for others to let theirs go, as the cache that serves them bounds them, if one does.
    pub read_room: Option<Arc<dyn Fn() -> u64 + Send + Sync>>,
    /// The bytes of ranges of an object of a store that the cache serving these factories holds,
    /// if one does: what a scan reads from local disk rather than from the store.
    pub cached_bytes: Option<Arc<CachedBytes>>,
}

/// The bytes of `ranges` of the object at a path of a store that a cache holds.
pub type CachedBytes = dyn Fn(&Arc<dyn ObjectStore>, &Path, &[Range<u64>]) -> u64 + Send + Sync;

impl fmt::Debug for ParquetReaderFactoryProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetReaderFactoryProvider")
            .finish_non_exhaustive()
    }
}

/// Whether `url` names a store that a read registered with storage credentials of its own, whose
/// files must stay out of the caches that other scans share.
pub fn is_scoped_store_url(url: &ObjectStoreUrl) -> bool {
    url.as_str()
        .split_once(':')
        .is_some_and(|(scheme, _)| is_scoped_scheme(scheme))
}

/// The file metadata (footer) cache for the files of the store at `url`: the shared cache, with
/// its entries keyed by the store's URL as well as the file's path, so that files of the same path
/// in two stores never share an entry; or one that keeps nothing, for a store that a read
/// registered with storage credentials of its own.
pub fn file_metadata_cache_for(
    cache_manager: &CacheManager,
    url: &ObjectStoreUrl,
) -> Arc<FileMetadataCache> {
    if is_scoped_store_url(url) {
        return uncached_file_metadata_cache();
    }
    Arc::new(StoreKeyedCache {
        inner: cache_manager.get_file_metadata_cache(),
        store: PathPart::from(url.as_str().to_string()),
    })
}

/// A view of a shared file metadata cache whose keys are a store's URL and the file's path.
struct StoreKeyedCache {
    inner: Arc<FileMetadataCache>,
    /// The store's URL as one path part, which no file path of another store begins with.
    store: PathPart<'static>,
}

impl StoreKeyedCache {
    fn key(&self, path: &Path) -> Path {
        std::iter::once(self.store.clone())
            .chain(path.parts())
            .collect()
    }
}

impl Cache<Path, CachedFileMetadataEntry> for StoreKeyedCache {
    fn get(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        self.inner.get(&self.key(key))
    }

    fn put(&self, key: &Path, value: CachedFileMetadataEntry) -> Option<CachedFileMetadataEntry> {
        self.inner.put(&self.key(key), value)
    }

    fn remove(&self, key: &Path) -> Option<CachedFileMetadataEntry> {
        self.inner.remove(&self.key(key))
    }

    fn contains_key(&self, key: &Path) -> bool {
        self.inner.contains_key(&self.key(key))
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn clear(&self) {
        self.inner.clear()
    }

    fn name(&self) -> String {
        self.inner.name()
    }

    fn cache_limit(&self) -> usize {
        self.inner.cache_limit()
    }

    fn update_cache_limit(&self, limit: usize) {
        self.inner.update_cache_limit(limit)
    }

    fn cache_ttl(&self) -> Option<std::time::Duration> {
        self.inner.cache_ttl()
    }

    fn update_cache_ttl(&self, ttl: Option<std::time::Duration>) {
        self.inner.update_cache_ttl(ttl)
    }

    fn drop_table_entries(
        &self,
        table_ref: &datafusion::common::TableReference,
    ) -> datafusion::common::Result<()> {
        self.inner.drop_table_entries(table_ref)
    }

    fn list_entries(
        &self,
    ) -> datafusion::common::HashMap<Path, CacheEntryInfo<CachedFileMetadataEntry>> {
        self.inner.list_entries()
    }
}

/// The reader factory of a Parquet scan over `store`, the store at `url`, in a session configured
/// by `config`, with the caches of `cache_manager`: the one its [`ParquetReaderFactoryProvider`]
/// creates, else DataFusion's cached reader factory. A store that a read registered with storage
/// credentials of its own reads without the shared caches.
pub fn parquet_reader_factory(
    config: &SessionConfig,
    url: &ObjectStoreUrl,
    store: Arc<dyn ObjectStore>,
    cache_manager: &CacheManager,
) -> Arc<dyn ParquetFileReaderFactory> {
    if is_scoped_store_url(url) {
        return uncached_parquet_reader_factory(config, store);
    }
    let metadata_cache = file_metadata_cache_for(cache_manager, url);
    let condition_cache = cache_manager.get_condition_cache();
    let factory = match config.get_extension::<ParquetReaderFactoryProvider>() {
        Some(provider) => (provider.create)(store, metadata_cache, condition_cache),
        None => Arc::new(
            CachedParquetFileReaderFactory::new(store, metadata_cache)
                .with_condition_cache(condition_cache),
        ),
    };
    counted(config, factory)
}

/// The reader factory of a Parquet scan over `store` that reads `bytes`, in a session
/// configured by `config`, if its [`ParquetReaderFactoryProvider`] creates the factories of
/// scans that large apart.
/// A store that a read registered with storage credentials of its own has none: its scans keep
/// the uncached factory they have.
pub fn large_scan_reader_factory(
    config: &SessionConfig,
    url: &ObjectStoreUrl,
    store: Arc<dyn ObjectStore>,
    cache_manager: &CacheManager,
    bytes: u64,
) -> Option<Arc<dyn ParquetFileReaderFactory>> {
    if is_scoped_store_url(url) {
        return None;
    }
    let provider = config.get_extension::<ParquetReaderFactoryProvider>()?;
    let (large, create) = provider.large_scans.as_ref()?;
    (bytes > *large).then(|| {
        counted(
            config,
            create(
                store,
                file_metadata_cache_for(cache_manager, url),
                cache_manager.get_condition_cache(),
            ),
        )
    })
}

/// The bytes that a session's Parquet scans request from the column chunks and Bloom filters of
/// their files, after pruning, whether or not a cache serves them. File footers, page indexes and
/// table metadata are not counted. A session configuration extension, which a session has when its
/// queries run in this process, so that it sees all their reads.
#[derive(Debug, Default)]
pub struct ScanBytes(AtomicU64);

impl ScanBytes {
    /// The bytes the session's scans have requested since it started.
    pub fn total(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    /// Counts column bytes served by a reader, including hits that bypass its inner reader.
    pub fn add(&self, bytes: u64) {
        self.0.fetch_add(bytes, Ordering::Relaxed);
    }
}

impl SessionExtension for ScanBytes {
    fn name() -> &'static str {
        "ScanBytes"
    }
}

/// `factory`, counting its readers' requests in the session's [`ScanBytes`] if it has them.
/// The reader factory of a Parquet scan over `store` that keeps nothing it reads, neither file
/// metadata nor pages nor pruning results, in the caches that other scans share: for a store
/// that reads with credentials of one read alone.
pub fn uncached_parquet_reader_factory(
    config: &SessionConfig,
    store: Arc<dyn ObjectStore>,
) -> Arc<dyn ParquetFileReaderFactory> {
    counted(
        config,
        Arc::new(DefaultParquetFileReaderFactory::new(store)),
    )
}

/// A file metadata cache that keeps nothing, for the planning reads of a store whose files must
/// stay out of the caches that other scans share.
pub(crate) fn uncached_file_metadata_cache() -> Arc<FileMetadataCache> {
    Arc::new(DefaultCache::new(0))
}

fn counted(
    config: &SessionConfig,
    factory: Arc<dyn ParquetFileReaderFactory>,
) -> Arc<dyn ParquetFileReaderFactory> {
    match config.get_extension::<ScanBytes>() {
        Some(bytes) => Arc::new(CountingReaderFactory {
            inner: factory,
            bytes,
        }),
        None => factory,
    }
}

#[derive(Debug)]
struct CountingReaderFactory {
    inner: Arc<dyn ParquetFileReaderFactory>,
    bytes: Arc<ScanBytes>,
}

impl ParquetFileReaderFactory for CountingReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion::common::Result<Box<dyn AsyncFileReader + Send>> {
        let inner = self.inner.create_reader(
            partition_index,
            partitioned_file,
            metadata_size_hint,
            metrics,
        )?;
        Ok(Box::new(CountingReader {
            inner,
            bytes: Arc::clone(&self.bytes),
        }))
    }

    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        self.inner.condition_cache()
    }

    fn page_cache(&self, partitioned_file: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
        self.inner.page_cache(partitioned_file)
    }

    fn files_ahead(&self) -> usize {
        self.inner.files_ahead()
    }

    fn create_prefetch(
        &self,
        partition_index: usize,
        partitioned_file: &PartitionedFile,
    ) -> Option<Box<dyn ParquetFilePrefetch>> {
        self.inner
            .create_prefetch(partition_index, partitioned_file)
    }

    fn cached_bytes(
        &self,
        partitioned_file: &PartitionedFile,
        ranges: &[Range<u64>],
    ) -> Option<Vec<u64>> {
        self.inner.cached_bytes(partitioned_file, ranges)
    }
}

/// `factory` planning `files` files with data ahead of the one its scan reads, as it does all else.
pub fn planning_files_ahead(
    factory: Arc<dyn ParquetFileReaderFactory>,
    files: usize,
) -> Arc<dyn ParquetFileReaderFactory> {
    Arc::new(FilesAhead {
        inner: factory,
        files,
    })
}

#[derive(Debug)]
struct FilesAhead {
    inner: Arc<dyn ParquetFileReaderFactory>,
    files: usize,
}

impl ParquetFileReaderFactory for FilesAhead {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion::common::Result<Box<dyn AsyncFileReader + Send>> {
        self.inner.create_reader(
            partition_index,
            partitioned_file,
            metadata_size_hint,
            metrics,
        )
    }

    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        self.inner.condition_cache()
    }

    fn page_cache(&self, partitioned_file: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
        self.inner.page_cache(partitioned_file)
    }

    fn files_ahead(&self) -> usize {
        self.files
    }

    fn create_prefetch(
        &self,
        partition_index: usize,
        partitioned_file: &PartitionedFile,
    ) -> Option<Box<dyn ParquetFilePrefetch>> {
        self.inner
            .create_prefetch(partition_index, partitioned_file)
    }

    fn cached_bytes(
        &self,
        partitioned_file: &PartitionedFile,
        ranges: &[Range<u64>],
    ) -> Option<Vec<u64>> {
        self.inner.cached_bytes(partitioned_file, ranges)
    }
}

/// A reader that counts the bytes its scan requests, before any cache serves them.
struct CountingReader {
    inner: Box<dyn AsyncFileReader + Send>,
    bytes: Arc<ScanBytes>,
}

impl AsyncFileReader for CountingReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        self.bytes.add(range.end.saturating_sub(range.start));
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        self.bytes.add(
            ranges
                .iter()
                .map(|range| range.end.saturating_sub(range.start))
                .sum(),
        );
        self.inner.get_byte_ranges(ranges)
    }

    fn get_metadata_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        self.bytes.add(
            ranges
                .iter()
                .map(|range| range.end.saturating_sub(range.start))
                .sum(),
        );
        self.inner.get_metadata_ranges(ranges)
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        self.inner.get_metadata(options)
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::cache::cache_manager::CacheManagerConfig;
    use datafusion::object_store::memory::InMemory;
    use datafusion::object_store::path::Path;
    use datafusion::object_store::{ObjectStoreExt, PutPayload};
    use datafusion_common::Result;
    use futures::FutureExt;

    use super::*;
    use crate::scan::tests::file_with_bloom_filter;

    /// A factory that plans files ahead, as the block cache's does.
    #[derive(Debug)]
    struct Ahead(usize);

    impl ParquetFileReaderFactory for Ahead {
        fn create_reader(
            &self,
            _partition_index: usize,
            _partitioned_file: PartitionedFile,
            _metadata_size_hint: Option<usize>,
            _metrics: &ExecutionPlanMetricsSet,
        ) -> datafusion::common::Result<Box<dyn AsyncFileReader + Send>> {
            datafusion::common::not_impl_err!("no reader")
        }

        fn files_ahead(&self) -> usize {
            self.0
        }
    }

    /// Counting a session's bytes keeps how far its scans plan ahead, which the files ahead of
    /// a factory then set.
    #[test]
    fn counted_and_planned_factories_plan_as_many_files_ahead() {
        let config = SessionConfig::new().with_extension(Arc::new(ScanBytes::default()));
        let counted = counted(&config, Arc::new(Ahead(2)));
        assert_eq!(counted.files_ahead(), 2);
        assert_eq!(planning_files_ahead(counted, 12).files_ahead(), 12);
    }

    #[tokio::test]
    async fn readers_count_the_bytes_their_scans_request_in_the_session() -> Result<()> {
        let store = Arc::new(InMemory::new());
        let path = Path::from("t.parquet");
        store
            .put(&path, PutPayload::from(file_with_bloom_filter(0..200_000)?))
            .await?;
        let file = PartitionedFile::from(store.head(&path).await?);
        let cache = CacheManager::try_new(&CacheManagerConfig::default())?;
        let bytes = Arc::new(ScanBytes::default());
        let config = SessionConfig::new().with_extension(Arc::clone(&bytes));
        let metrics = ExecutionPlanMetricsSet::new();
        let url = ObjectStoreUrl::parse("memory://")?;
        let factory = parquet_reader_factory(&config, &url, Arc::clone(&store) as _, &cache);
        let mut reader = factory.create_reader(0, file.clone(), None, &metrics)?;
        reader.get_metadata(None).await?;
        assert_eq!(bytes.total(), 0);
        reader.get_bytes(4..104).await?;
        reader.get_byte_ranges(vec![0..10, 200..250]).await?;
        assert_eq!(bytes.total(), 160);
        // A session without them counts nothing.
        let factory = parquet_reader_factory(&SessionConfig::new(), &url, store as _, &cache);
        let mut reader = factory.create_reader(0, file, None, &metrics)?;
        reader.get_bytes(4..104).await?;
        assert_eq!(bytes.total(), 160);
        Ok(())
    }

    /// A reader that records its reads of metadata apart from the others.
    #[derive(Default, Clone)]
    struct MetadataOrData {
        metadata: Arc<std::sync::Mutex<Vec<Range<u64>>>>,
        data: Arc<std::sync::Mutex<Vec<Range<u64>>>>,
    }

    impl AsyncFileReader for MetadataOrData {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            self.data.lock().map(|mut data| data.push(range)).ok();
            async { Ok(Bytes::new()) }.boxed()
        }

        fn get_metadata_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            let bytes = vec![Bytes::new(); ranges.len()];
            self.metadata
                .lock()
                .map(|mut reads| reads.extend(ranges))
                .ok();
            async { Ok(bytes) }.boxed()
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            async { Err(parquet::errors::ParquetError::General("no metadata".into())) }.boxed()
        }
    }

    /// The counting reader counts the reads of metadata and leaves them to its reader, which
    /// may read them otherwise than data.
    #[tokio::test]
    async fn readers_count_reads_of_metadata_as_their_reader_reads_them() -> Result<()> {
        let bytes = Arc::new(ScanBytes::default());
        let inner = MetadataOrData::default();
        let mut reader = CountingReader {
            inner: Box::new(inner.clone()),
            bytes: Arc::clone(&bytes),
        };
        reader.get_metadata_ranges(vec![10..20, 30..35]).await?;
        reader.get_bytes(0..5).await?;
        assert_eq!(bytes.total(), 20);
        let reads =
            |reads: &std::sync::Mutex<Vec<Range<u64>>>| reads.lock().map(|r| r.clone()).ok();
        assert_eq!(reads(&inner.metadata), Some(vec![10..20, 30..35]));
        assert_eq!(reads(&inner.data), Some(std::iter::once(0..5).collect()));
        Ok(())
    }

    /// Files of the same path in two stores never share an entry of the footer cache, and a store
    /// of a read with storage credentials of its own keeps none there.
    #[tokio::test]
    async fn footer_cache_entries_are_keyed_by_store() -> Result<()> {
        let cache = CacheManager::try_new(&CacheManagerConfig::default())?;
        let one = ObjectStoreUrl::parse("s3://one")?;
        let two = ObjectStoreUrl::parse("s3://two")?;
        let scoped = ObjectStoreUrl::parse("s3+scoped-0000000000000001://one")?;
        let store = Arc::new(InMemory::new());
        let path = Path::from("t.parquet");
        store
            .put(&path, PutPayload::from(file_with_bloom_filter(0..1_000)?))
            .await?;
        let meta = store.head(&path).await?;
        let metadata =
            datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata::new(
                store.as_ref(),
                &meta,
            )
            .fetch_metadata()
            .await?;
        let entry = CachedFileMetadataEntry::new(
            meta.clone(),
            Arc::new(
                datafusion::datasource::physical_plan::parquet::metadata::CachedParquetMetaData::new(
                    metadata,
                ),
            ),
        );
        file_metadata_cache_for(&cache, &one).put(&path, entry.clone());
        assert!(file_metadata_cache_for(&cache, &one).get(&path).is_some());
        assert!(file_metadata_cache_for(&cache, &two).get(&path).is_none());
        assert!(cache.get_file_metadata_cache().get(&path).is_none());
        file_metadata_cache_for(&cache, &scoped).put(&path, entry);
        assert!(
            file_metadata_cache_for(&cache, &scoped)
                .get(&path)
                .is_none()
        );
        assert_eq!(cache.get_file_metadata_cache().len(), 1);
        // Their scans read without the shared caches.
        assert!(is_scoped_store_url(&scoped) && !is_scoped_store_url(&one));
        Ok(())
    }

    #[derive(Debug)]
    struct NoPages;

    impl PageCache for NoPages {
        fn get(&self, _offset: u64) -> Option<Bytes> {
            None
        }

        fn offer(&self, _offset: u64, _page: &Bytes) {}
    }

    /// A factory whose scans keep pages in `0`, and which creates no readers.
    #[derive(Debug)]
    struct PagesOnly(Arc<dyn PageCache>);

    impl ParquetFileReaderFactory for PagesOnly {
        fn create_reader(
            &self,
            _partition_index: usize,
            _partitioned_file: PartitionedFile,
            _metadata_size_hint: Option<usize>,
            _metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            datafusion_common::not_impl_err!("no readers")
        }

        fn page_cache(&self, _partitioned_file: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
            Some(Arc::clone(&self.0))
        }
    }

    #[test]
    fn counted_scans_keep_the_page_cache() {
        let pages: Arc<dyn PageCache> = Arc::new(NoPages);
        let config = SessionConfig::new().with_extension(Arc::new(ScanBytes::default()));
        let factory = counted(&config, Arc::new(PagesOnly(Arc::clone(&pages))));
        let file = PartitionedFile::new("t.parquet", 0);
        assert!(
            factory
                .page_cache(&file)
                .is_some_and(|cache| Arc::ptr_eq(&cache, &pages))
        );
    }
}
