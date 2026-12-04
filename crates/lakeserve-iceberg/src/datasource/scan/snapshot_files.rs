//! A snapshot's data and delete files, decoded once and cached across queries by manifest-list
//! and manifest path. By default, planning loads only data manifests whose partition summaries
//! may match, and only delete manifests that may hold deletes for the data files it selects.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use datafusion::common::runtime::SpawnedTask;
use datafusion::common::{DataFusionError, Result, ScalarValue};
use futures::{TryFutureExt, TryStreamExt};
use lakeserve_common_datafusion::scan::FileRows;
use moka::future::Cache;
use tokio::sync::OnceCell;
use url::Url;

use super::delete_manifests::{SelectedPartitions, has_live_files};
use super::files_relation::{MANIFEST_FETCH_CONCURRENCY, read_manifests};
use super::listing::SnapshotListing;
use super::planning::TopNFiles;
use super::value_index::BoundsIndex;
use crate::cache::IcebergMetadataCache;
use crate::io::{
    StoreContext, absolute_location, load_manifest_list_with_version, read_scan_manifest,
};
use crate::shared_load::SharedLoadCache;
use crate::spec::delete_index::{DeleteFileIndex, DeleteFileRef, MatchedDeletes};
use crate::spec::manifest_list::ManifestFile;
use crate::spec::{
    DataFile, FormatVersion, ManifestContentType, ManifestList, ManifestStatus, PartitionSpec,
    Schema,
};

/// A live data file with the values it inherits from its manifest filled in.
#[derive(Debug)]
pub(crate) struct ResolvedDataFile {
    pub data_file: Arc<DataFile>,
    pub sequence_number: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ManifestKey {
    /// The absolute location of the manifest.
    location: String,
    partition_spec_id: i32,
    sequence_number: i64,
    first_row_id: Option<i64>,
}

impl ManifestKey {
    fn new(table_url: &Url, manifest: &ManifestFile) -> Self {
        Self::of_location(
            table_url,
            &manifest.manifest_path,
            manifest.partition_spec_id,
            manifest.sequence_number,
            manifest.first_row_id,
        )
    }

    /// The key of the manifest at `path` with the values its manifest list assigns it.
    pub(crate) fn of_location(
        table_url: &Url,
        path: &str,
        partition_spec_id: i32,
        sequence_number: i64,
        first_row_id: Option<i64>,
    ) -> Self {
        Self {
            location: absolute_location(table_url, path),
            partition_spec_id,
            sequence_number,
            first_row_id,
        }
    }
}

pub(crate) type ResolvedManifest = Arc<[ResolvedDataFile]>;

/// Snapshots' files, by the absolute location of their manifest lists.
pub(crate) type SnapshotCache = SharedLoadCache<String, Arc<SnapshotFiles>>;

/// Resolved manifests, by their absolute locations and the values their manifest lists assign.
pub(crate) type ManifestCache = SharedLoadCache<ManifestKey, ResolvedManifest>;

/// A cache of resolved manifests of about `size_limit` bytes in all.
pub(crate) fn manifest_cache(size_limit: u64) -> ManifestCache {
    Cache::builder()
        .name("iceberg-resolved-manifests")
        .weigher(|key: &ManifestKey, files: &ResolvedManifest| {
            u32::try_from(estimated_bytes(key, files)).unwrap_or(u32::MAX)
        })
        .max_capacity(size_limit)
        .build()
        .into()
}

/// A rough size of a resolved manifest in memory, for cache weights.
fn estimated_bytes(key: &ManifestKey, files: &[ResolvedDataFile]) -> usize {
    const PER_FILE: usize = 512;
    const PER_COLUMN_STAT: usize = 48;
    key.location.len()
        + files
            .iter()
            .map(|f| {
                let d = &f.data_file;
                PER_FILE
                    + d.file_path.len()
                    + PER_COLUMN_STAT
                        * (d.column_sizes.len()
                            + d.value_counts.len()
                            + d.null_value_counts.len()
                            + d.nan_value_counts.len()
                            + d.lower_bounds.len()
                            + d.upper_bounds.len())
            })
            .sum::<usize>()
}

/// One manifest of a snapshot: its manifest-list entry, and the key of its live files in the
/// manifest cache.
///
/// The snapshot holds a weak reference to the files the cache last gave for the manifest, so a
/// scan of a snapshot whose manifests the cache holds finds them without asking the cache for
/// each: the snapshot's files relation stays resident while the cache keeps it, and the cache
/// alone decides what it keeps. Asking the cache records the use its eviction weighs, so a
/// manifest found by its reference still asks the cache once in a while.
pub(crate) struct CachedManifest {
    pub entry: ManifestFile,
    key: ManifestKey,
    resident: Mutex<Weak<[ResolvedDataFile]>>,
    /// When the cache was last asked for the manifest, in milliseconds since `EPOCH`.
    asked: AtomicU64,
}

/// How often a manifest found by its reference asks the cache, which counts the use.
const ASK_CACHE_EVERY: Duration = Duration::from_secs(5);

/// The start of the times that manifests record.
static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_millis() -> u64 {
    u64::try_from(EPOCH.elapsed().as_millis()).unwrap_or(u64::MAX)
}

impl CachedManifest {
    fn new(entry: ManifestFile, key: ManifestKey) -> Self {
        Self {
            entry,
            key,
            resident: Mutex::new(Weak::<[ResolvedDataFile; 0]>::new()),
            asked: AtomicU64::new(0),
        }
    }

    /// The files the manifest's reference holds, if the cache still holds them and it need not
    /// be asked for them now.
    fn resident(&self) -> Option<ResolvedManifest> {
        let files = self
            .resident
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade()?;
        let asked = self.asked.load(Ordering::Relaxed);
        let due = now_millis().saturating_sub(asked) >= ASK_CACHE_EVERY.as_millis() as u64;
        (!due).then_some(files)
    }

    fn keep(&self, files: &ResolvedManifest) {
        *self.resident.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(files);
        self.asked.store(now_millis(), Ordering::Relaxed);
    }

    /// The live files of the manifest, if the cache holds them.
    pub(crate) async fn cached_files(&self, cache: &ManifestCache) -> Option<ResolvedManifest> {
        if let Some(files) = self.resident() {
            return Some(files);
        }
        let files = cache.get(&self.key).await?;
        self.keep(&files);
        Some(files)
    }

    pub(super) async fn files(
        &self,
        cache: &ManifestCache,
        store_ctx: &StoreContext,
        inline_small: bool,
    ) -> Result<ResolvedManifest> {
        if let Some(files) = self.resident() {
            return Ok(files);
        }
        let files = resolved_manifest(
            cache,
            store_ctx,
            &self.key,
            &self.entry.manifest_path,
            inline_small,
        )
        .await?;
        self.keep(&files);
        Ok(files)
    }
}

/// The live files of the data manifest `entry` of the table at `table_url`, from the cache that
/// data scans share, decoding them into it on a miss.
pub(crate) async fn live_data_files(
    cache: &ManifestCache,
    table_url: &Url,
    store_ctx: &StoreContext,
    entry: &ManifestFile,
) -> Result<ResolvedManifest> {
    let key = ManifestKey::new(table_url, entry);
    resolved_manifest(cache, store_ctx, &key, &entry.manifest_path, true).await
}

/// The live files of the manifest at `path`, whose manifest list assigns it the values of `key`:
/// from `cache`, or else read once for every caller that awaits them and kept there.
pub(crate) async fn resolved_manifest(
    cache: &ManifestCache,
    store_ctx: &StoreContext,
    key: &ManifestKey,
    path: &str,
    inline_small: bool,
) -> Result<ResolvedManifest> {
    cache
        .get_or_load(key, || {
            resolve_manifest(
                store_ctx.clone(),
                path.to_owned(),
                key.clone(),
                inline_small,
            )
        })
        .await
        .map_err(DataFusionError::Shared)
}

async fn resolve_manifest(
    store_ctx: StoreContext,
    path: String,
    key: ManifestKey,
    inline_small: bool,
) -> Result<ResolvedManifest> {
    let ManifestKey {
        partition_spec_id,
        sequence_number,
        first_row_id,
        ..
    } = key;
    read_scan_manifest(&store_ctx, &path, inline_small, move |bytes, schemas| {
        let mut files = Vec::new();
        crate::spec::Manifest::visit_avro_with_schemas(bytes, schemas, |manifest_entry| {
            if !matches!(
                manifest_entry.status,
                ManifestStatus::Added | ManifestStatus::Existing
            ) {
                return;
            }
            let mut data_file = manifest_entry.data_file;
            data_file.partition_spec_id = partition_spec_id;
            files.push(ResolvedDataFile {
                data_file: Arc::new(data_file),
                sequence_number: manifest_entry.sequence_number.unwrap_or(sequence_number),
            });
        })
        .map_err(DataFusionError::Execution)?;
        if let Some(mut next) = first_row_id {
            for file in &mut files {
                let data_file = Arc::make_mut(&mut file.data_file);
                if data_file.first_row_id.is_none() {
                    data_file.first_row_id = Some(next);
                    let count = i64::try_from(data_file.record_count).map_err(|e| {
                        datafusion::common::plan_datafusion_err!("Iceberg row count overflow: {e}")
                    })?;
                    next = next.checked_add(count).ok_or_else(|| {
                        datafusion::common::plan_datafusion_err!("Iceberg row ID overflow")
                    })?;
                }
            }
        }
        Ok(files.into())
    })
    .await
}

/// Loads the files of the snapshot whose manifest list is at `manifest_list_path` into `cache` in
/// the background, optionally including its data manifests. Concurrent scans share these loads.
pub(crate) fn load_snapshot_files_in_background(
    cache: Arc<IcebergMetadataCache>,
    table_url: Url,
    store_ctx: StoreContext,
    manifest_list_path: String,
    format_version: FormatVersion,
    prefetch_manifests: bool,
) {
    tokio::spawn(async move {
        match SnapshotFiles::load(
            &cache,
            &table_url,
            &store_ctx,
            &manifest_list_path,
            format_version,
        )
        .await
        {
            Ok(files) if prefetch_manifests => files.prefetch(&cache.manifests, &store_ctx),
            Ok(_) => {}
            Err(e) => log::warn!("failed to load the files of an Iceberg snapshot: {e}"),
        }
    });
}

/// Loads the files of the snapshot whose manifest list is at `manifest_list_path` into `cache` in
/// the background, and its data manifests too if it has at most `small` of them. A query starts
/// this as it resolves a table: planning the table's scan reads them only once the rest of the
/// query has resolved, and then finds them read or joins the reads in flight.
pub(crate) fn load_scan_snapshot_in_background(
    cache: Arc<IcebergMetadataCache>,
    table_url: Url,
    store_ctx: StoreContext,
    manifest_list_path: String,
    format_version: FormatVersion,
    small: usize,
) {
    tokio::spawn(async move {
        match SnapshotFiles::load(
            &cache,
            &table_url,
            &store_ctx,
            &manifest_list_path,
            format_version,
        )
        .await
        {
            Ok(files) if files.data_manifests().len() <= small => {
                files.prefetch(&cache.manifests, &store_ctx)
            }
            Ok(_) => {}
            Err(e) => log::debug!("failed to load the files of an Iceberg snapshot early: {e}"),
        }
    });
}

/// The manifest list at `manifest_list_path`, if `cache` holds the files of its snapshot.
pub(crate) async fn cached_manifest_list(
    cache: &IcebergMetadataCache,
    table_url: &Url,
    manifest_list_path: &str,
) -> Option<Arc<ManifestList>> {
    cache
        .snapshots
        .get(&absolute_location(table_url, manifest_list_path))
        .await
        .map(|files| Arc::clone(&files.manifest_list))
}

/// The files of one snapshot.
pub(crate) struct SnapshotFiles {
    manifest_list: Arc<ManifestList>,
    table_url: Url,
    data: OnceLock<Arc<[CachedManifest]>>,
    deletes: OnceLock<Arc<[DeleteManifest]>>,
    /// The index of every delete file of the snapshot, once a scan has needed all of them.
    all_deletes: OnceCell<Arc<DeleteFileIndex>>,
    /// The background load of every manifest; dropping the snapshot cancels it.
    prefetch: Mutex<Option<SpawnedTask<()>>>,
    prefetch_failed: Arc<AtomicBool>,
    /// What the snapshot's files hold of values compared in filters, by the field ID of their
    /// column and the value: a query over the snapshot's files relation that does not depend on
    /// the filters it serves, kept once all the manifests it reads were decoded.
    value_rows: Mutex<HashMap<(i32, ScalarValue), FileRows>>,
    /// What the snapshot's files hold of each value of a column, by its field ID, once a filter
    /// estimate asked of the column with every manifest decoded; `None` for a column that a
    /// partition of the snapshot is derived from, whose manifests answer by their partitions.
    bounds_indexes: Mutex<HashMap<i32, Option<Arc<BoundsIndex>>>>,
    /// The files that the top-N of an unfiltered scan of the snapshot reads, by its order.
    top_n_files: Mutex<HashMap<TopNFiles, TopNSelection>>,
    /// The snapshot's live data files as columns, once every data manifest was cached.
    listing: OnceLock<Arc<SnapshotListing>>,
}

/// The files a top-N selects, with their data sequence numbers.
pub(crate) type TopNSelection = Arc<[(Arc<DataFile>, i64)]>;

/// The most top-N selections a snapshot keeps; past that it forgets them all.
const MAX_TOP_N_FILES: usize = 64;

/// The most files of a top-N selection a snapshot keeps. A selection holds its files beyond the
/// manifest cache's budget, so only small ones are kept: at most 64 × 1,024 files a snapshot.
const MAX_TOP_N_SELECTION: usize = 1024;

/// The most values whose file rows a snapshot keeps; past that it forgets them all.
const MAX_VALUE_ROWS: usize = 1024;

/// The most columns whose bounds a snapshot keeps an index of; past that it forgets them all.
const MAX_BOUNDS_INDEXES: usize = 8;

impl SnapshotFiles {
    /// The files of the snapshot whose manifest list is at `manifest_list_path`.
    pub async fn load(
        cache: &IcebergMetadataCache,
        table_url: &Url,
        store_ctx: &StoreContext,
        manifest_list_path: &str,
        format_version: FormatVersion,
    ) -> Result<Arc<Self>> {
        cache.check_serves(table_url.as_str())?;
        let location = absolute_location(table_url, manifest_list_path);
        let load = || {
            let (table_url, store_ctx) = (table_url.clone(), store_ctx.clone());
            let manifest_list_path = manifest_list_path.to_owned();
            async move {
                let manifest_list = load_manifest_list_with_version(
                    &store_ctx,
                    &manifest_list_path,
                    format_version,
                )
                .await?;
                Ok::<_, DataFusionError>(Arc::new(Self {
                    manifest_list: Arc::new(manifest_list),
                    table_url,
                    data: OnceLock::new(),
                    deletes: OnceLock::new(),
                    all_deletes: OnceCell::new(),
                    prefetch: Mutex::new(None),
                    prefetch_failed: Arc::new(AtomicBool::new(false)),
                    value_rows: Mutex::default(),
                    bounds_indexes: Mutex::default(),
                    top_n_files: Mutex::default(),
                    listing: OnceLock::new(),
                }))
            }
        };
        (cache.snapshots.get_or_load(&location, load).await).map_err(DataFusionError::Shared)
    }

    /// The rows the snapshot's files hold of the value `value` of the column with field ID
    /// `field_id`, if a scan counted them.
    pub(super) fn value_rows(&self, field_id: i32, value: &ScalarValue) -> Option<FileRows> {
        let rows = self
            .value_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        rows.get(&(field_id, value.clone())).copied()
    }

    /// Keeps the rows that the snapshot's files hold of `value` of the column with field ID
    /// `field_id`, counted from every manifest that may hold it.
    pub(super) fn keep_value_rows(&self, field_id: i32, value: ScalarValue, rows: FileRows) {
        let mut kept = self
            .value_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if kept.len() >= MAX_VALUE_ROWS {
            kept.clear();
        }
        kept.insert((field_id, value), rows);
    }

    /// The index of the bounds of the column with field ID `field_id` if kept: `Some(None)` if the
    /// column is not indexed, as a partition of the snapshot is derived from it.
    pub(super) fn bounds_index(&self, field_id: i32) -> Option<Option<Arc<BoundsIndex>>> {
        let kept = self
            .bounds_indexes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        kept.get(&field_id).cloned()
    }

    /// Keeps `index`, of the bounds of the column with field ID `field_id`, or that the column is
    /// not indexed.
    pub(super) fn keep_bounds_index(&self, field_id: i32, index: Option<Arc<BoundsIndex>>) {
        let mut kept = self
            .bounds_indexes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if kept.len() >= MAX_BOUNDS_INDEXES {
            kept.clear();
        }
        kept.insert(field_id, index);
    }

    /// The files that the top-N `top_n` of an unfiltered scan of the snapshot reads, if a scan
    /// selected them.
    pub(super) fn top_n_files(&self, top_n: &TopNFiles) -> Option<TopNSelection> {
        let kept = self
            .top_n_files
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        kept.get(top_n).cloned()
    }

    /// Keeps the files that the top-N `top_n` selected of the snapshot's `of` files, if few enough:
    /// at most half of them and [`MAX_TOP_N_SELECTION`].
    pub(super) fn keep_top_n_files(
        &self,
        top_n: TopNFiles,
        files: &[(Arc<DataFile>, i64)],
        of: usize,
    ) {
        if files.len() > MAX_TOP_N_SELECTION || files.len().saturating_mul(2) > of {
            return;
        }
        let mut kept = self
            .top_n_files
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if kept.len() >= MAX_TOP_N_FILES {
            kept.clear();
        }
        kept.insert(top_n, files.into());
    }

    pub fn manifest_list(&self) -> &Arc<ManifestList> {
        &self.manifest_list
    }

    /// Metadata relations need only the list. Build data-planning descriptors on the first
    /// data scan or prefetch, and share them across subsequent scans of this snapshot.
    pub fn data_manifests(&self) -> &Arc<[CachedManifest]> {
        self.data
            .get_or_init(|| self.manifests(ManifestContentType::Data))
    }

    /// The snapshot's live data files as columns, if every data manifest is in `cache`: kept
    /// with the snapshot from then on.
    pub(crate) async fn listing(&self, cache: &ManifestCache) -> Option<Arc<SnapshotListing>> {
        if let Some(listing) = self.listing.get() {
            return Some(Arc::clone(listing));
        }
        let mut manifests = Vec::with_capacity(self.data_manifests().len());
        for manifest in self.data_manifests().iter() {
            manifests.push(manifest.cached_files(cache).await?);
        }
        let listing = Arc::new(SnapshotListing::new(manifests));
        Some(Arc::clone(self.listing.get_or_init(|| listing)))
    }

    /// The delete manifests of the snapshot, built as the data manifests are.
    fn delete_manifests(&self) -> &Arc<[DeleteManifest]> {
        self.deletes.get_or_init(|| {
            (self.manifests(ManifestContentType::Deletes).iter())
                .map(|manifest| DeleteManifest {
                    manifest: CachedManifest::new(manifest.entry.clone(), manifest.key.clone()),
                    index: OnceCell::new(),
                })
                .collect()
        })
    }

    fn manifests(&self, content: ManifestContentType) -> Arc<[CachedManifest]> {
        (self.manifest_list.entries().iter())
            .filter(|entry| entry.content == content)
            .map(|entry| {
                let mut entry = entry.clone();
                // Only data files take row IDs.
                if content == ManifestContentType::Deletes {
                    entry.first_row_id = None;
                }
                let key = ManifestKey::new(&self.table_url, &entry);
                CachedManifest::new(entry, key)
            })
            .collect()
    }

    pub fn has_delete_manifests(&self) -> bool {
        self.manifest_list
            .entries()
            .iter()
            .any(|entry| entry.content == ManifestContentType::Deletes)
    }

    /// Loads every data and delete manifest into `cache` in the background, once per snapshot
    /// unless it fails.
    pub fn prefetch(&self, cache: &ManifestCache, store_ctx: &StoreContext) {
        let mut task = self.prefetch.lock().unwrap_or_else(PoisonError::into_inner);
        if task.is_some() && !self.prefetch_failed.swap(false, Ordering::Relaxed) {
            return;
        }
        let data = Arc::clone(self.data_manifests());
        let deletes = Arc::clone(self.delete_manifests());
        let failed = Arc::clone(&self.prefetch_failed);
        let (cache, store_ctx) = (cache.clone(), store_ctx.clone());
        *task = Some(SpawnedTask::spawn(async move {
            let live_deletes = (deletes.iter())
                .map(|m| &m.manifest)
                .filter(|m| has_live_files(&m.entry));
            let manifests = data.iter().chain(live_deletes).collect::<Vec<_>>();
            let result = read_manifests(manifests.len(), MANIFEST_FETCH_CONCURRENCY, false, |i| {
                manifests[i].files(&cache, &store_ctx, false).map_ok(drop)
            })
            .try_collect::<Vec<_>>()
            .await;
            if let Err(e) = result {
                log::warn!("failed to prefetch Iceberg manifests: {e}");
                failed.store(true, Ordering::Relaxed);
            }
        }));
    }

    /// Waits for the background load that [`Self::prefetch`] started, if any. The load waits
    /// for the decoding of manifests in other scans of the process, which time paused in a test
    /// does not wait for.
    #[cfg(test)]
    pub async fn prefetched(&self) -> Result<()> {
        let task = (self.prefetch.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match task {
            Some(task) => task
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e))),
            None => Ok(()),
        }
    }

    /// The index of every delete file of the snapshot, or `None` when it has no delete
    /// manifests.
    pub async fn delete_index(
        &self,
        partition_specs: &[PartitionSpec],
        format_version: FormatVersion,
        cache: &ManifestCache,
        store_ctx: &StoreContext,
    ) -> Result<Option<Arc<DeleteFileIndex>>> {
        if !self.has_delete_manifests() {
            return Ok(None);
        }
        let index = self
            .all_deletes
            .get_or_try_init(|| async {
                let live = (self.delete_manifests().iter())
                    .filter(|manifest| has_live_files(&manifest.manifest.entry))
                    .collect::<Vec<_>>();
                let indexes =
                    manifest_indexes(&live, partition_specs, format_version, cache, store_ctx)
                        .await?;
                let index =
                    DeleteFileIndex::merged(indexes.iter().map(AsRef::as_ref)).map_err(|e| {
                        DataFusionError::Plan(format!("failed to index Iceberg delete file: {e}"))
                    })?;
                Ok::<_, DataFusionError>(Arc::new(index))
            })
            .await?;
        Ok(Some(Arc::clone(index)))
    }

    /// The delete files that may apply to `files`, the data files a scan selected with their
    /// data sequence numbers: for each of them, the same deletes as [`Self::delete_index`]
    /// finds. Only the delete manifests whose partition summaries and sequence numbers allow a
    /// delete for one of the files are read; the snapshot keeps an index of each, which later
    /// scans share. It is the snapshot's index of every delete file when that is built or all
    /// of them may apply, and `None` when no delete may apply.
    pub async fn delete_index_for(
        &self,
        files: &[(Arc<DataFile>, i64)],
        schema: &Schema,
        schema_history: &[Schema],
        partition_specs: &[PartitionSpec],
        format_version: FormatVersion,
        cache: &ManifestCache,
        store_ctx: &StoreContext,
    ) -> Result<Option<ScanDeletes>> {
        if !self.has_delete_manifests() || files.is_empty() {
            return Ok(None);
        }
        if let Some(index) = self.all_deletes.get() {
            return Ok(Some(ScanDeletes::All(Arc::clone(index))));
        }
        let deletes = self.delete_manifests();
        let entries = deletes
            .iter()
            .map(|m| &m.manifest.entry)
            .collect::<Vec<_>>();
        let may_apply = SelectedPartitions::new(files, partition_specs, schema, schema_history)
            .may_apply(&entries);
        let mut all_live = true;
        let mut selected = Vec::new();
        for (manifest, may_apply) in deletes.iter().zip(may_apply) {
            if may_apply {
                selected.push(manifest);
            } else if has_live_files(&manifest.manifest.entry) {
                all_live = false;
            }
        }
        if all_live {
            let index = self
                .delete_index(partition_specs, format_version, cache, store_ctx)
                .await?;
            return Ok(index.map(ScanDeletes::All));
        }
        if selected.is_empty() {
            return Ok(None);
        }
        let indexes =
            manifest_indexes(&selected, partition_specs, format_version, cache, store_ctx).await?;
        Ok(Some(ScanDeletes::Manifests(indexes)))
    }
}

/// One delete manifest of a snapshot, and the index of its live delete files once a scan has
/// read it, which the snapshot keeps as it keeps the index of every delete file.
struct DeleteManifest {
    manifest: CachedManifest,
    index: OnceCell<Arc<DeleteFileIndex>>,
}

/// The delete files that the data files of a scan may have.
pub(crate) enum ScanDeletes {
    /// The snapshot's index of every delete file.
    All(Arc<DeleteFileIndex>),
    /// The indexes of the delete manifests that may apply, in list order.
    Manifests(Vec<Arc<DeleteFileIndex>>),
}

impl ScanDeletes {
    /// The delete files that apply to `data_file` at `data_sequence_number`.
    pub fn for_data_file(
        &self,
        data_file: &DataFile,
        data_sequence_number: i64,
    ) -> Result<MatchedDeletes> {
        match self {
            Self::All(index) => Ok(index.for_data_file(data_file, data_sequence_number)),
            Self::Manifests(indexes) => {
                DeleteFileIndex::for_data_file_in(indexes, data_file, data_sequence_number).map_err(
                    |e| DataFusionError::Plan(format!("failed to index Iceberg delete file: {e}")),
                )
            }
        }
    }
}

/// The indexes of the live delete files of `manifests`, in their order, which the snapshot keeps.
/// Those it does not hold yet are read concurrently through the manifest cache.
async fn manifest_indexes(
    manifests: &[&DeleteManifest],
    partition_specs: &[PartitionSpec],
    format_version: FormatVersion,
    cache: &ManifestCache,
    store_ctx: &StoreContext,
) -> Result<Vec<Arc<DeleteFileIndex>>> {
    let single = manifests.iter().filter(|m| m.index.get().is_none()).count() == 1;
    let mut indexes = vec![None; manifests.len()];
    let mut loads = std::pin::pin!(read_manifests(
        manifests.len(),
        MANIFEST_FETCH_CONCURRENCY,
        false,
        |position| {
            let manifest = manifests[position];
            async move {
                let index = manifest
                    .index
                    .get_or_try_init(|| async {
                        let files = manifest.manifest.files(cache, store_ctx, single).await?;
                        index_delete_files(
                            &manifest.manifest.entry,
                            &files,
                            partition_specs,
                            format_version,
                        )
                        .map(Arc::new)
                    })
                    .await?;
                Ok::<_, DataFusionError>(Arc::clone(index))
            }
        },
    ));
    while let Some((position, index)) = loads.try_next().await? {
        indexes[position] = Some(index);
    }
    Ok(indexes.into_iter().flatten().collect())
}

/// An index of the live delete files of the delete manifest `entry`.
fn index_delete_files(
    entry: &ManifestFile,
    files: &[ResolvedDataFile],
    partition_specs: &[PartitionSpec],
    format_version: FormatVersion,
) -> Result<DeleteFileIndex> {
    let partition_spec_id = entry.partition_spec_id;
    let is_unpartitioned_spec = partition_specs
        .iter()
        .find(|spec| spec.spec_id() == partition_spec_id)
        .is_some_and(PartitionSpec::is_unpartitioned);
    let mut index = DeleteFileIndex::new();
    for file in files {
        let file_ref = DeleteFileRef {
            data_file: DataFile::clone(&file.data_file),
            data_sequence_number: file.sequence_number,
            partition_spec_id,
            is_unpartitioned_spec,
        };
        if file_ref.is_deletion_vector() && format_version != FormatVersion::V3 {
            return datafusion::common::plan_err!(
                "Iceberg deletion vectors require format-version 3"
            );
        }
        index.insert(file_ref).map_err(|e| {
            DataFusionError::Plan(format!("failed to index Iceberg delete file: {e}"))
        })?;
    }
    Ok(index)
}
