//! Iceberg metadata decoded once and shared by the sessions of a server: metadata files,
//! snapshots' file lists, resolved manifests and position deletes, each keyed by its absolute
//! location. Sessions reach it as an extension of their configuration.

use std::sync::Arc;
use std::time::Duration;

use datafusion::common::{Result, internal_datafusion_err};
use datafusion::prelude::SessionConfig;
use lakeserve_common::storage_credentials::is_scoped_scheme;
use moka::sync::Cache;
use url::Url;

use crate::datasource::position_deletes::{PositionDeleteCache, position_delete_cache};
use crate::datasource::scan::FrequentItems;
use crate::datasource::scan::snapshot_files::{ManifestCache, SnapshotCache, manifest_cache};
use crate::operations::statistics_file::SnapshotSketches;
use crate::spec::TableMetadata;

/// How long the files a commit wrote are kept for the reads after it.
const WRITTEN_TTL: Duration = Duration::from_secs(300);

/// How much Iceberg metadata a server keeps.
#[derive(Debug, Clone)]
pub struct IcebergMetadataCacheOptions {
    pub metadata_max_entries: u64,
    pub metadata_max_idle: Duration,
    pub snapshot_max_entries: u64,
    pub snapshot_max_idle: Duration,
    /// The bytes of resolved manifests, as estimated.
    pub manifest_size_limit: u64,
    /// Whether scans and local commits warm all data manifests in the background.
    pub manifest_prefetch: bool,
    /// Whether a scan whose snapshot's files are not cached reads them as its plan lists them.
    pub stream_files: bool,
    /// The bytes of decoded position deletes, as estimated.
    pub position_delete_size_limit: u64,
    /// The bytes of the manifests and manifest lists that this process wrote, kept for the reads
    /// right after their commits.
    pub written_size_limit: u64,
    /// The bytes of the frequent items sketches read from statistics files, as estimated.
    pub statistics_size_limit: u64,
    /// Whether writes keep the statistics of the snapshots they commit.
    pub statistics_on_write: bool,
    /// The most groups of columns whose combinations `compute_table_stats` counts per table when
    /// it adopts the groups that planning wanted; 0 adopts none.
    pub statistics_max_column_groups: usize,
}

impl Default for IcebergMetadataCacheOptions {
    fn default() -> Self {
        Self {
            metadata_max_entries: 4096,
            metadata_max_idle: Duration::from_secs(3600),
            snapshot_max_entries: 256,
            snapshot_max_idle: Duration::from_secs(3600),
            manifest_size_limit: 4 << 30,
            manifest_prefetch: false,
            stream_files: true,
            position_delete_size_limit: 256 << 20,
            written_size_limit: 64 << 20,
            statistics_size_limit: 64 << 20,
            statistics_on_write: true,
            statistics_max_column_groups: 8,
        }
    }
}

/// The Iceberg metadata a server holds in memory.
pub struct IcebergMetadataCache {
    metadata: Cache<String, Arc<TableMetadata>>,
    pub(crate) snapshots: SnapshotCache,
    pub(crate) manifests: ManifestCache,
    pub(crate) manifest_prefetch: bool,
    pub(crate) stream_files: bool,
    pub(crate) position_deletes: PositionDeleteCache,
    /// The manifests and manifest lists that this process wrote, by their path in the store:
    /// the reads that follow a commit, such as loading the committed snapshot's files, find them
    /// without a request. Iceberg never writes a file of either kind twice under one name.
    written: Cache<String, bytes::Bytes>,
    /// The frequent items sketches of statistics files, by the file's location; Iceberg never
    /// writes a statistics file twice under one name.
    statistics: Cache<String, Arc<FrequentItems>>,
    /// The sketches of statistics files, by the file's location, which commits of appends merge
    /// their rows' sketches into.
    snapshot_sketches: Cache<String, Arc<SnapshotSketches>>,
    statistics_on_write: bool,
    statistics_max_column_groups: usize,
    /// Whether the cache is of one read with storage credentials of its own, rather than the
    /// server's, shared by its sessions.
    private: bool,
}

impl std::fmt::Debug for IcebergMetadataCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcebergMetadataCache")
            .field("metadata", &self.metadata.entry_count())
            .field("snapshots", &self.snapshots.entry_count())
            .field("manifest_bytes", &self.manifests_memory_used())
            .field(
                "position_delete_bytes",
                &self.position_deletes_memory_used(),
            )
            .finish()
    }
}

impl IcebergMetadataCache {
    /// Warm a refreshed catalog head through the same snapshot and manifest caches as scans.
    pub fn prefetch_refreshed_snapshot(
        self: &Arc<Self>,
        table_url: Url,
        store: Arc<dyn object_store::ObjectStore>,
        manifest_list: &str,
        format_version: crate::spec::FormatVersion,
        schemas: Arc<[crate::spec::Schema]>,
    ) -> Result<()> {
        let context = crate::io::StoreContext::new(store, &table_url)?
            .with_metadata_cache(Some(Arc::clone(self)))
            .with_manifest_schemas(schemas);
        crate::datasource::scan::snapshot_files::load_snapshot_files_in_background(
            Arc::clone(self),
            table_url,
            context,
            manifest_list.to_owned(),
            format_version,
            true,
        );
        Ok(())
    }

    pub fn new(options: &IcebergMetadataCacheOptions) -> Self {
        Self {
            metadata: Cache::builder()
                .name("iceberg-table-metadata")
                .max_capacity(options.metadata_max_entries)
                .time_to_idle(options.metadata_max_idle)
                .build(),
            snapshots: moka::future::Cache::builder()
                .name("iceberg-snapshot-files")
                .max_capacity(options.snapshot_max_entries)
                .time_to_idle(options.snapshot_max_idle)
                .build()
                .into(),
            manifests: manifest_cache(options.manifest_size_limit),
            manifest_prefetch: options.manifest_prefetch,
            stream_files: options.stream_files,
            position_deletes: position_delete_cache(options.position_delete_size_limit),
            written: Cache::builder()
                .name("iceberg-written-metadata")
                .max_capacity(options.written_size_limit)
                .weigher(|key: &String, bytes: &bytes::Bytes| {
                    u32::try_from(key.len() + bytes.len()).unwrap_or(u32::MAX)
                })
                .time_to_live(WRITTEN_TTL)
                .build(),
            statistics_on_write: options.statistics_on_write,
            statistics_max_column_groups: options.statistics_max_column_groups,
            private: false,
            snapshot_sketches: Cache::builder()
                .name("iceberg-snapshot-sketches")
                .max_capacity(options.statistics_size_limit)
                .weigher(|key: &String, sketches: &Arc<SnapshotSketches>| {
                    u32::try_from(key.len() + sketches.size()).unwrap_or(u32::MAX)
                })
                .build(),
            statistics: Cache::builder()
                .name("iceberg-frequent-items")
                .max_capacity(options.statistics_size_limit)
                .weigher(|key: &String, sketches: &Arc<FrequentItems>| {
                    let bytes = sketches
                        .values()
                        .map(|column| column.sketch.estimated_size())
                        .sum::<usize>();
                    u32::try_from(key.len() + bytes).unwrap_or(u32::MAX)
                })
                .build(),
        }
    }

    /// The cache of the session `config`, which every session of a server has.
    pub fn of(config: &SessionConfig) -> Result<Arc<Self>> {
        config
            .get_extension::<Self>()
            .ok_or_else(|| internal_datafusion_err!("the session has no Iceberg metadata cache"))
    }

    /// The cache for reads of the table at `table_url`: the server's, or, for a table read with
    /// storage credentials of its own, an empty one of the caller's alone, so that nothing read
    /// with those credentials is shared with reads under others.
    pub fn for_table(config: &SessionConfig, table_url: &Url) -> Result<Arc<Self>> {
        Self::for_table_uri(config, table_url.as_str())
    }

    /// [`Self::for_table`] for the table at `table_uri`.
    pub fn for_table_uri(config: &SessionConfig, table_uri: &str) -> Result<Arc<Self>> {
        let scheme = table_uri.split_once(':').map(|(scheme, _)| scheme);
        if scheme.is_some_and(is_scoped_scheme) {
            Ok(Arc::new(Self::private()))
        } else {
            Self::of(config)
        }
    }

    /// A small cache for the reads of one table with storage credentials of its own, which
    /// prefetches nothing and keeps no statistics of writes.
    pub(crate) fn private() -> Self {
        // A session holds a bounded number of such reads; each keeps at most about 13 MiB.
        let mut cache = Self::new(&IcebergMetadataCacheOptions {
            metadata_max_entries: 4,
            snapshot_max_entries: 2,
            manifest_size_limit: 8 << 20,
            manifest_prefetch: false,
            position_delete_size_limit: 4 << 20,
            written_size_limit: 0,
            statistics_size_limit: 1 << 20,
            statistics_on_write: false,
            ..Default::default()
        });
        cache.private = true;
        cache
    }

    /// Whether the cache is of one read with storage credentials of its own.
    pub fn is_private(&self) -> bool {
        self.private
    }

    /// Fails if the cache is the server's and the table at `table_url` is read with storage
    /// credentials of its own: what such a read reads must never reach the shared cache.
    pub(crate) fn check_serves(&self, table_url: &str) -> Result<()> {
        let scoped = table_url
            .split_once(':')
            .is_some_and(|(scheme, _)| is_scoped_scheme(scheme));
        if scoped && !self.private {
            return Err(internal_datafusion_err!(
                "the server's Iceberg metadata cache cannot serve a read with storage credentials of its own"
            ));
        }
        Ok(())
    }

    /// Records the metadata file at the absolute `location`.
    pub fn insert_table_metadata(&self, location: String, metadata: Arc<TableMetadata>) {
        self.metadata.insert(location, metadata);
    }

    /// Holds the metadata file this process just wrote at the absolute `location`, as a read
    /// of `json`, its contents, gives it: the commit that publishes it and the reads that follow
    /// find it without reading the file back.
    pub(crate) fn insert_written_metadata(&self, location: &str, json: &[u8]) {
        match TableMetadata::from_json(json) {
            Ok(metadata) => self.insert_table_metadata(location.to_string(), Arc::new(metadata)),
            Err(error) => {
                log::warn!("cannot hold the Iceberg metadata written at {location}: {error}")
            }
        }
    }

    /// Keeps the bytes of a manifest or manifest list that this process wrote at `path`.
    pub(crate) fn insert_written_object(&self, path: String, bytes: bytes::Bytes) {
        self.written.insert(path, bytes);
    }

    /// The bytes of the manifest or manifest list that this process wrote at `path`, if kept.
    pub(crate) fn written_object(&self, path: &str) -> Option<bytes::Bytes> {
        self.written.get(path)
    }

    /// The sketches of the statistics file at `location`, if held.
    pub(crate) fn snapshot_sketches(&self, location: &str) -> Option<Arc<SnapshotSketches>> {
        self.snapshot_sketches.get(location)
    }

    /// Holds the sketches of the statistics file at `location`.
    pub(crate) fn insert_snapshot_sketches(
        &self,
        location: String,
        sketches: Arc<SnapshotSketches>,
    ) {
        self.snapshot_sketches.insert(location, sketches);
    }

    /// Whether writes keep the statistics of the snapshots they commit.
    pub fn statistics_on_write(&self) -> bool {
        self.statistics_on_write
    }

    /// The most groups of columns that statistics count per table when they adopt the groups
    /// that planning wanted.
    pub fn statistics_max_column_groups(&self) -> usize {
        self.statistics_max_column_groups
    }

    /// The frequent items sketches of the statistics file at `location`, if held.
    pub(crate) fn frequent_items(&self, location: &str) -> Option<Arc<FrequentItems>> {
        self.statistics.get(location)
    }

    /// Holds the frequent items sketches of the statistics file at `location`.
    pub(crate) fn insert_frequent_items(&self, location: String, sketches: Arc<FrequentItems>) {
        self.statistics.insert(location, sketches);
    }

    pub(crate) fn table_metadata(&self, location: &str) -> Option<Arc<TableMetadata>> {
        self.metadata.get(location)
    }

    /// The bytes of resolved manifests held, as estimated.
    pub fn manifests_memory_used(&self) -> u64 {
        self.manifests.weighted_size()
    }

    /// The most bytes of resolved manifests the cache holds.
    pub fn manifests_memory_limit(&self) -> u64 {
        self.manifests.policy().max_capacity().unwrap_or(u64::MAX)
    }

    /// The bytes of decoded position deletes held, as estimated.
    pub fn position_deletes_memory_used(&self) -> u64 {
        self.position_deletes.weighted_size()
    }

    /// The most bytes of decoded position deletes the cache holds.
    pub fn position_deletes_memory_limit(&self) -> u64 {
        self.position_deletes
            .policy()
            .max_capacity()
            .unwrap_or(u64::MAX)
    }
}

/// `config` with a cache of its own, as every session of a server has.
#[cfg(test)]
pub(crate) fn with_metadata_cache(config: SessionConfig) -> SessionConfig {
    config.with_extension(Arc::new(IcebergMetadataCache::new(
        &IcebergMetadataCacheOptions::default(),
    )))
}

/// `config` with a metadata cache whose scans choose their files at planning, which tests of
/// what planning does with them read.
#[cfg(test)]
pub(crate) fn with_planned_files(config: SessionConfig) -> SessionConfig {
    config.with_extension(Arc::new(IcebergMetadataCache::new(
        &IcebergMetadataCacheOptions {
            stream_files: false,
            ..Default::default()
        },
    )))
}
