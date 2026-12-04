//! Exact compressed ranges common to scans of one immutable snapshot in a statement.
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use bytes::Bytes;
use chrono::{DateTime, Utc};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::{
    ParquetFilePrefetch, ParquetFileReaderFactory,
};
use datafusion::datasource::physical_plan::{FileScanConfig, FileScanConfigBuilder};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::TaskContext;
use datafusion::execution::cache::condition_cache::ConditionCache;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReclaimer, MemoryReservation,
};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::object_store::path::Path;
use datafusion::parquet::arrow::arrow_reader::ArrowReaderOptions;
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::errors::Result as ParquetResult;
use datafusion::parquet::file::metadata::ParquetMetaData;
use datafusion::parquet::file::page_cache::PageCache;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder};
use futures::FutureExt;
use futures::future::BoxFuture;
use lakeserve_common_datafusion::scan::{
    ParquetReaderFactoryProvider, ScanBytes, ScanTable, is_scoped_store_url, parquet_scan,
    physical_columns, read_columns, scan_table,
};
use lakeserve_execution::memory_pool::optional_query_pool;

fn first_table(scan: &FileScanConfig) -> Option<(ObjectStoreUrl, ScanTable)> {
    if is_scoped_store_url(&scan.object_store_url)
        || scan.object_store_url.as_str().starts_with("file:")
    {
        return None;
    }
    let first = scan
        .file_groups
        .iter()
        .flat_map(|group| group.iter())
        .next()?;
    Some((
        scan.object_store_url.clone(),
        first.extensions.get::<ScanTable>()?.clone(),
    ))
}

/// The stream that executes this plan owns its optional ranges. A plan retained by EXPLAIN
/// can still expose its metrics after the last reader releases the query's memory.
type SharedPlan = (Arc<dyn ExecutionPlan>, Option<Arc<Ranges>>);

#[expect(
    clippy::disallowed_methods,
    reason = "a stage shares its reads within the process that runs it"
)]
pub(super) fn share(ctx: &TaskContext, plan: Arc<dyn ExecutionPlan>) -> Result<SharedPlan> {
    // A configured disk reader already shares these reads. Preserve its admission policy.
    if ctx
        .session_config()
        .get_extension::<ParquetReaderFactoryProvider>()
        .is_some()
    {
        return Ok((plan, None));
    }
    let runtime = ctx.runtime_env();
    let pool = &runtime.memory_pool;
    let MemoryLimit::Finite(limit) = pool.memory_limit() else {
        return Ok((plan, None));
    };
    let budget = limit.saturating_sub(pool.reserved()) / 8;
    if budget == 0 {
        return Ok((plan, None));
    }
    let mut scans = HashMap::<_, Vec<_>>::new();
    plan.apply(|node| {
        if let Some((scan, source)) = parquet_scan(node)
            && source.parquet_file_reader_factory().is_some()
            && let Some(key) = first_table(scan)
        {
            scans.entry(key).or_default().push(Arc::clone(node));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut groups = HashMap::new();
    for (key, mut scans) in scans {
        if scans.len() < 2 {
            continue;
        }
        // Verify every file only for tables mentioned more than once.
        scans.retain(|node| {
            parquet_scan(node).is_some_and(|(scan, _)| scan_table(scan) == Some(&key.1))
        });
        if !(2..=u64::BITS as usize).contains(&scans.len()) {
            continue;
        }
        let mut group = Group::default();
        for (index, node) in scans.iter().enumerate() {
            let Some((scan, _)) = parquet_scan(node) else {
                continue;
            };
            let bit = 1u64 << index;
            for f in scan.file_groups.iter().flat_map(|g| g.iter()) {
                *group
                    .files
                    .entry(f.object_meta.location.clone())
                    .or_default() |= bit;
            }
            if let Some(columns) = read_columns(scan) {
                for column in columns {
                    *group.columns.entry(column).or_default() |= bit;
                }
            } else {
                group.all_columns |= bit;
            }
        }
        group.files.retain(|_, mask| mask.count_ones() > 1);
        if !group.files.is_empty()
            && (group.all_columns.count_ones() > 1
                || group
                    .columns
                    .values()
                    .any(|mask| (mask | group.all_columns).count_ones() > 1))
        {
            groups.insert(key, (groups.len(), Arc::new(group), 0u32));
        }
    }
    if groups.is_empty() {
        return Ok((plan, None));
    }
    let cache = Arc::new(Ranges::new(budget, &optional_query_pool(pool)));
    let plan = plan
        .transform_up(|node| {
            let Some((scan, source)) = parquet_scan(&node) else {
                return Ok(Transformed::no(node));
            };
            let Some(inner) = source.parquet_file_reader_factory() else {
                return Ok(Transformed::no(node));
            };
            let Some((id, group, next)) = first_table(scan).and_then(|key| {
                if !groups.contains_key(&key) || scan_table(scan) != Some(&key.1) {
                    return None;
                }
                groups.get_mut(&key)
            }) else {
                return Ok(Transformed::no(node));
            };
            let factory = Factory {
                inner: Arc::clone(inner),
                cache: Arc::downgrade(&cache),
                table: *id,
                logical: Arc::clone(scan.file_schema()),
                reader: 1u64 << *next,
                group: Arc::clone(group),
                scan_bytes: ctx.session_config().get_extension::<ScanBytes>(),
            };
            *next += 1;
            let source = source
                .clone()
                .with_parquet_file_reader_factory(Arc::new(factory));
            let config = FileScanConfigBuilder::from(scan.clone())
                .with_source(Arc::new(source))
                .build();
            Ok(Transformed::yes(
                DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
            ))
        })
        .map(|t| t.data)?;
    Ok((plan, Some(cache)))
}

#[derive(Hash, PartialEq, Eq, Debug)]
struct File {
    table: usize,
    path: String,
    size: u64,
    modified: DateTime<Utc>,
    tag: Option<String>,
    version: Option<String>,
}
#[derive(Hash, PartialEq, Eq, Debug)]
struct Key(Arc<File>, Range<u64>);

/// Masks identify the independent scans that could read this file and top-level column.
#[derive(Debug, Default)]
struct Group {
    files: HashMap<Path, u64>,
    columns: HashMap<String, u64>,
    all_columns: u64,
}

type Entries = Mutex<HashMap<Key, (u64, Arc<Held>)>>;

#[derive(Debug)]
pub(super) struct Ranges {
    budget: usize,
    held: Arc<AtomicUsize>,
    memory: MemoryReservation,
    entries: Arc<Entries>,
}

#[derive(Debug)]
struct Held {
    bytes: Bytes,
    memory: MemoryReservation,
    held: Arc<AtomicUsize>,
}
impl Drop for Held {
    fn drop(&mut self) {
        self.held.fetch_sub(self.memory.size(), Ordering::Relaxed);
    }
}
struct Lease(Arc<Held>);
impl AsRef<[u8]> for Lease {
    fn as_ref(&self) -> &[u8] {
        &self.0.bytes
    }
}

#[derive(Debug)]
struct Reclaim(Weak<Entries>);
impl MemoryReclaimer for Reclaim {
    fn reclaimable(&self) -> usize {
        self.0.upgrade().map_or(0, |entries| {
            entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .filter(|(_, data)| Arc::strong_count(data) == 1)
                .map(|(_, data)| data.memory.size())
                .sum()
        })
    }
    fn reclaim(&self, bytes: usize) -> usize {
        let Some(entries) = self.0.upgrade() else {
            return 0;
        };
        let mut freed = 0;
        entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, (_, data)| {
                if freed < bytes && Arc::strong_count(data) == 1 {
                    freed += data.memory.size();
                    false
                } else {
                    true
                }
            });
        freed
    }
}

impl Ranges {
    fn new(budget: usize, pool: &Arc<dyn MemoryPool>) -> Self {
        let entries = Arc::new(Entries::default());
        let memory = MemoryConsumer::new("Repeated Parquet reads")
            .with_reclaimer(Arc::new(Reclaim(Arc::downgrade(&entries))))
            .register(pool);
        Self {
            entries,
            memory,
            held: Arc::default(),
            budget,
        }
    }

    fn get(&self, key: &Key, reader: u64) -> Option<Bytes> {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let (remaining, data) = entries.get_mut(key)?;
        *remaining &= !reader;
        let out = Bytes::from_owner(Lease(Arc::clone(data)));
        if *remaining == 0 {
            entries.remove(key);
        }
        Some(out)
    }

    fn put(&self, key: Key, remaining: u64, bytes: &Bytes) {
        if remaining == 0 || bytes.is_empty() {
            return;
        }
        // Charge for the entry and key as well as its detached payload. Reader leases keep
        // the charge until the decoder releases the last copy, including after eviction.
        let overhead = size_of::<(Key, (u64, Arc<Held>))>() * 2
            + size_of::<File>()
            + size_of::<Held>()
            + key.0.path.capacity()
            + key.0.tag.as_ref().map_or(0, String::capacity)
            + key.0.version.as_ref().map_or(0, String::capacity);
        let charge = bytes.len().saturating_add(overhead);
        if self
            .held
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                held.checked_add(charge).filter(|next| *next <= self.budget)
            })
            .is_err()
        {
            return;
        }
        let memory = self.memory.new_empty();
        if memory.try_grow_ahead(charge).is_err() {
            self.held.fetch_sub(charge, Ordering::Relaxed);
            return;
        }
        // Never retain the object store's read-room lease or copy a chunk under the map lock.
        let bytes = Bytes::copy_from_slice(bytes);
        memory.backed(charge);
        let data = Arc::new(Held {
            bytes,
            memory,
            held: Arc::clone(&self.held),
        });
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match entries.entry(key) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert((remaining, data));
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry.get_mut().0 &= remaining;
                if entry.get().0 == 0 {
                    entry.remove();
                }
            }
        }
    }
}
#[derive(Debug)]
struct Factory {
    inner: Arc<dyn ParquetFileReaderFactory>,
    cache: Weak<Ranges>,
    table: usize,
    reader: u64,
    group: Arc<Group>,
    logical: SchemaRef,
    scan_bytes: Option<Arc<ScanBytes>>,
}
impl ParquetFileReaderFactory for Factory {
    fn create_reader(
        &self,
        partition: usize,
        file: PartitionedFile,
        hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Box<dyn AsyncFileReader + Send>> {
        let m = &file.object_meta;
        let (Some(&file_readers), Some(cache)) =
            (self.group.files.get(&m.location), self.cache.upgrade())
        else {
            return self.inner.create_reader(partition, file, hint, metrics);
        };
        let key = Arc::new(File {
            table: self.table,
            path: m.location.to_string(),
            size: m.size,
            modified: m.last_modified,
            tag: m.e_tag.clone(),
            version: m.version.clone(),
        });
        Ok(Box::new(Reader {
            inner: self.inner.create_reader(partition, file, hint, metrics)?,
            cache,
            file: key,
            reader: self.reader,
            group: Arc::clone(&self.group),
            logical: Arc::clone(&self.logical),
            file_readers,
            scan_bytes: self.scan_bytes.clone(),
            chunks: Vec::new(),
            reused_bytes: MetricBuilder::new(metrics).counter("reused_range_bytes", partition),
        }))
    }
    fn files_ahead(&self) -> usize {
        self.inner.files_ahead()
    }
    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        self.inner.condition_cache()
    }
    fn page_cache(&self, file: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
        self.inner.page_cache(file)
    }
    fn create_prefetch(
        &self,
        index: usize,
        file: &PartitionedFile,
    ) -> Option<Box<dyn ParquetFilePrefetch>> {
        self.inner.create_prefetch(index, file)
    }
    fn cached_bytes(&self, file: &PartitionedFile, ranges: &[Range<u64>]) -> Option<Vec<u64>> {
        self.inner.cached_bytes(file, ranges)
    }
}
struct Reader {
    inner: Box<dyn AsyncFileReader + Send>,
    cache: Arc<Ranges>,
    file: Arc<File>,
    reader: u64,
    group: Arc<Group>,
    logical: SchemaRef,
    scan_bytes: Option<Arc<ScanBytes>>,
    file_readers: u64,
    chunks: Vec<(Range<u64>, u64)>,
    reused_bytes: Count,
}
impl Reader {
    fn other_readers(&self, range: &Range<u64>) -> u64 {
        let index = self
            .chunks
            .partition_point(|(chunk, _)| chunk.end <= range.start);
        self.chunks
            .get(index)
            .filter(|(chunk, _)| chunk.start <= range.start && range.end <= chunk.end)
            .map_or(0, |(_, mask)| *mask & !self.reader)
    }
}
impl AsyncFileReader for Reader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        self.inner.get_bytes(range)
    }
    /// The file's page index and Bloom filters, which the readers do not share: as the inner
    /// reader reads them.
    fn get_metadata_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        self.inner.get_metadata_ranges(ranges)
    }
    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        async move {
            let meta = self.inner.get_metadata(options).await?;
            self.chunks.clear();
            let schema = meta.file_metadata().schema_descr();
            // Iceberg columns can be renamed or use opaque physical names. Apply the same
            // field-ID and historical alias mapping as the scan itself.
            let mut roots = vec![self.group.all_columns; schema.root_schema().get_fields().len()];
            if let Ok(mapping) = physical_columns(&meta, &self.logical) {
                for (field, root) in self.logical.fields().iter().zip(mapping) {
                    if let Some(root) = root
                        && let Some(mask) = self.group.columns.get(field.name())
                    {
                        roots[root] |= mask;
                    }
                }
            }
            for group in meta.row_groups() {
                for (leaf, col) in group.columns().iter().enumerate() {
                    let readers = roots[schema.get_column_root_idx(leaf)] & self.file_readers;
                    if readers & self.reader != 0 && readers.count_ones() > 1 {
                        let (start, len) = col.byte_range();
                        self.chunks
                            .push((start..start.saturating_add(len), readers));
                    }
                }
            }
            self.chunks.sort_unstable_by_key(|(range, _)| range.start);
            Ok(meta)
        }
        .boxed()
    }
    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        async move {
            let mut missing = Vec::new();
            let mut results = Vec::with_capacity(ranges.len());
            for range in &ranges {
                let hit = self
                    .cache
                    .get(&Key(self.file.clone(), range.clone()), self.reader);
                if let Some(bytes) = &hit {
                    self.reused_bytes.add(bytes.len());
                    if let Some(counter) = &self.scan_bytes {
                        counter.add(bytes.len() as u64);
                    }
                } else {
                    missing.push(range.clone())
                }
                results.push(hit);
            }
            if !missing.is_empty() {
                let mut read = self.inner.get_byte_ranges(missing).await?.into_iter();
                for (result, range) in results.iter_mut().zip(ranges) {
                    if result.is_none() {
                        let bytes = read.next().ok_or_else(|| {
                            datafusion::parquet::errors::ParquetError::General(
                                "incomplete ranged read".to_owned(),
                            )
                        })?;
                        self.cache.put(
                            Key(self.file.clone(), range.clone()),
                            self.other_readers(&range),
                            &bytes,
                        );
                        *result = Some(bytes);
                    }
                }
            }
            Ok(results.into_iter().flatten().collect())
        }
        .boxed()
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    use super::*;

    fn file(version: &str) -> Arc<File> {
        Arc::new(File {
            table: 0,
            path: "same.parquet".into(),
            size: 8192,
            modified: DateTime::<Utc>::UNIX_EPOCH,
            tag: None,
            version: Some(version.into()),
        })
    }

    #[tokio::test]
    async fn renamed_fields_share_only_their_requested_compressed_ranges() -> Result<()> {
        use datafusion::arrow::array::{Int32Array, RecordBatch};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::datasource::physical_plan::parquet::DefaultParquetFileReaderFactory;
        use datafusion::object_store::memory::InMemory;
        use datafusion::object_store::{ObjectStore, ObjectStoreExt};
        use datafusion::parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};

        let field = |name: &str, id: i32| {
            Field::new(name, DataType::Int32, false)
                .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string())].into())
        };
        let physical = Arc::new(Schema::new(vec![field("old", 7), field("unshared", 9)]));
        let values = Arc::new(Int32Array::from_iter_values(0..1000));
        let batch = RecordBatch::try_new(physical.clone(), vec![values.clone(), values])?;
        let mut writer = ArrowWriter::try_new(Vec::new(), physical, None)?;
        writer.write(&batch)?;
        let store = Arc::new(InMemory::new());
        let path = Path::from("one.parquet");
        store.put(&path, writer.into_inner()?.into()).await?;
        let file = PartitionedFile::from(store.head(&path).await?);
        let pool = Arc::new(GreedyMemoryPool::new(1 << 20)) as Arc<dyn MemoryPool>;
        let cache = Arc::new(Ranges::new(1 << 19, &pool));
        let group = Arc::new(Group {
            files: [(path, 3)].into(),
            columns: [("renamed".to_owned(), 3), ("other".to_owned(), 1)].into(),
            all_columns: 0,
        });
        let counts = Arc::new(ScanBytes::default());
        let factory = |reader| Factory {
            inner: Arc::new(DefaultParquetFileReaderFactory::new(
                store.clone() as Arc<dyn ObjectStore>
            )),
            logical: Arc::new(Schema::new(vec![field("other", 9), field("renamed", 7)])),
            cache: Arc::downgrade(&cache),
            group: group.clone(),
            table: 0,
            reader,
            scan_bytes: Some(counts.clone()),
        };
        let metrics = ExecutionPlanMetricsSet::new();
        let mut first = factory(1).create_reader(0, file.clone(), None, &metrics)?;
        let metadata = first.get_metadata(None).await?;
        let ranges: Vec<_> = metadata
            .row_group(0)
            .columns()
            .iter()
            .map(|column| {
                let (offset, len) = column.byte_range();
                offset..offset + len
            })
            .collect();
        let expected = first.get_byte_ranges(ranges.clone()).await?;
        assert_eq!(cache.entries.lock().unwrap().len(), 1);
        let mut next = factory(2).create_reader(1, file, None, &metrics)?;
        next.get_metadata(None).await?;
        let actual = next
            .get_byte_ranges(vec![ranges[1].clone(), ranges[0].clone()])
            .await?;
        assert_eq!(actual, [expected[1].clone(), expected[0].clone()]);
        assert_eq!(counts.total(), ranges[0].end - ranges[0].start);
        assert!(cache.entries.lock().unwrap().is_empty());
        drop(actual);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn matching_ranges_release_after_the_last_reader_and_lease() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8192));
        let cache = Ranges::new(4096, &pool);
        let version = file("one");
        let range = || Key(version.clone(), 0..768);
        let data = Bytes::from(vec![7; 768]);
        cache.put(range(), 0b110, &data);
        let charged = pool.reserved();
        assert!(charged > data.len());
        assert!(cache.get(&Key(file("two"), 0..768), 0b10).is_none());
        assert!(cache.get(&Key(version.clone(), 0..256), 0b10).is_none());
        let second = cache.get(&range(), 0b10).unwrap();
        let reclaim = cache.memory.consumer().reclaimer().unwrap();
        assert_eq!(reclaim.reclaimable(), 0);
        assert_eq!(reclaim.reclaim(usize::MAX), 0);
        let last = cache.get(&range(), 0b100).unwrap();
        assert_eq!(last, data);
        assert!(cache.get(&range(), 0b100).is_none());
        assert_eq!(pool.reserved(), charged);
        drop(last);
        drop(second);
        assert_eq!(pool.reserved(), 0);
        cache.put(range(), 0b10, &data);
        assert_eq!(reclaim.reclaimable(), charged);
        assert_eq!(reclaim.reclaim(1), charged);
        assert_eq!(pool.reserved(), 0);
        assert!(cache.get(&range(), 0b10).is_none());
    }

    #[test]
    fn optional_reads_decline_when_the_pool_or_statement_is_full() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8192));
        let data = Bytes::from(vec![1; 1024]);
        let cache = Ranges::new(512, &pool);
        cache.put(Key(file("one"), 0..1024), 2, &data);
        assert_eq!(pool.reserved(), 0);
        let cache = Ranges::new(8192, &pool);
        let used = MemoryConsumer::new("hash table").register(&pool);
        used.try_grow(8192).unwrap();
        cache.put(Key(file("one"), 0..1024), 2, &data);
        assert!(cache.get(&Key(file("one"), 0..1024), 2).is_none());
        assert_eq!(cache.held.load(Ordering::Relaxed), 0);
        drop(used);
        cache.put(Key(file("one"), 0..1024), 2, &data);
        drop(cache);
        assert_eq!(pool.reserved(), 0);
    }
}
