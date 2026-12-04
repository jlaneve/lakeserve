// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::sync::Arc;

use datafusion::common::DataFusionError;
use lakeserve_common::storage_credentials::store_scope;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use url::Url;

use crate::spec::{FormatVersion, Manifest, ManifestList};
use crate::utils::external_error;

pub(crate) mod deletion_vector;

#[derive(Clone)]
pub struct StoreContext {
    pub base: Arc<dyn object_store::ObjectStore>,
    pub prefixed: Arc<dyn object_store::ObjectStore>,
    pub prefix_path: ObjectPath,
    /// Where the manifests and manifest lists written through this context are kept, and read
    /// back from.
    metadata_cache: Option<Arc<crate::cache::IcebergMetadataCache>>,
    manifest_schemas: Arc<[crate::spec::Schema]>,
    /// For a table read with storage credentials of its own, the scheme and authority of its
    /// store, outside which the context resolves no location.
    scope: Option<Arc<str>>,
}

impl StoreContext {
    pub fn new(
        base: Arc<dyn object_store::ObjectStore>,
        table_url: &Url,
    ) -> Result<Self, DataFusionError> {
        let base_path = crate::utils::url_to_object_path(table_url)?;
        let prefixed: Arc<dyn object_store::ObjectStore> = Arc::new(
            object_store::prefix::PrefixStore::new(base.clone(), base_path.clone()),
        );
        let scope = lakeserve_common::storage_credentials::is_scoped_scheme(table_url.scheme())
            .then(|| Arc::from(store_scope(table_url.scheme(), table_url.authority())));
        Ok(Self {
            base,
            prefixed,
            prefix_path: base_path,
            metadata_cache: None,
            manifest_schemas: Arc::default(),
            scope,
        })
    }

    /// Fails for a location that is not in the store of a table read with storage credentials
    /// of its own: it would read another store's object of the same path.
    fn check_scope(&self, url: &Url) -> Result<(), DataFusionError> {
        match &self.scope {
            Some(scope) if store_scope(url.scheme(), url.authority()) != **scope => {
                Err(DataFusionError::Execution(format!(
                    "the Iceberg file {url} is not in {scope}, the store that the read's storage credentials are for"
                )))
            }
            _ => Ok(()),
        }
    }

    /// This context, keeping the manifests and manifest lists it writes in `cache` and reading
    /// them back from it.
    pub(crate) fn with_metadata_cache(
        mut self,
        cache: Option<Arc<crate::cache::IcebergMetadataCache>>,
    ) -> Self {
        // The server's cache never holds what a read with storage credentials of its own reads.
        self.metadata_cache = cache.filter(|cache| self.scope.is_none() || cache.is_private());
        self
    }

    pub(crate) fn with_manifest_schemas(mut self, schemas: Arc<[crate::spec::Schema]>) -> Self {
        self.manifest_schemas = schemas;
        self
    }

    pub fn resolve<'a>(
        &'a self,
        raw: &str,
    ) -> Result<(&'a Arc<dyn object_store::ObjectStore>, ObjectPath), DataFusionError> {
        if let Some(url) = crate::utils::parse_absolute_url(raw) {
            self.check_scope(&url)?;
            return Ok((&self.base, crate::utils::url_to_object_path(&url)?));
        }
        if raw.starts_with(object_store::path::DELIMITER) {
            let no_leading = raw.strip_prefix('/').unwrap_or(raw);
            return Ok((&self.base, ObjectPath::from(no_leading)));
        }
        Ok((
            &self.prefixed,
            ObjectPath::parse(raw).map_err(external_error)?,
        ))
    }

    pub fn resolve_to_absolute_path(&self, raw_path: &str) -> Result<ObjectPath, DataFusionError> {
        if let Some(url) = crate::utils::parse_absolute_url(raw_path) {
            self.check_scope(&url)?;
            return crate::utils::url_to_object_path(&url);
        }

        if raw_path.starts_with(object_store::path::DELIMITER) {
            let no_leading = raw_path.strip_prefix('/').unwrap_or(raw_path);
            return Ok(ObjectPath::from(no_leading));
        }

        let mut full = self.prefix_path.clone();
        for comp in raw_path.split('/').filter(|s| !s.is_empty()) {
            full = full.join(comp);
        }
        Ok(full)
    }
}

/// The absolute location of `raw`, a path of the table at `table_url`, as
/// [`StoreContext::resolve`] reads it: a path with a leading `/` is in the table's store.
pub(crate) fn absolute_location(table_url: &Url, raw: &str) -> String {
    if crate::utils::parse_absolute_url(raw).is_some() {
        raw.to_string()
    } else if raw.starts_with(object_store::path::DELIMITER) {
        format!("{}{raw}", &table_url[..url::Position::BeforePath])
    } else {
        format!("{}/{raw}", table_url.as_str().trim_end_matches('/'))
    }
}

/// Keeps the bytes written at `path` of `store`'s table for the reads that follow, if the
/// context keeps them.
pub(crate) fn remember_written(store: &StoreContext, path: &ObjectPath, bytes: &bytes::Bytes) {
    if let Some(cache) = &store.metadata_cache {
        cache.insert_written_object(format!("{}/{path}", store.prefix_path), bytes.clone());
    }
}

/// The bytes at `raw`, a location of the table or in its store.
async fn read_metadata_object(
    store_ctx: &StoreContext,
    raw: &str,
) -> Result<bytes::Bytes, DataFusionError> {
    let (store_ref, path) = store_ctx.resolve(raw)?;
    let key = if Arc::ptr_eq(store_ref, &store_ctx.prefixed) {
        format!("{}/{path}", store_ctx.prefix_path)
    } else {
        path.to_string()
    };
    if let Some(bytes) = (store_ctx.metadata_cache.as_ref()).and_then(|c| c.written_object(&key)) {
        return Ok(bytes);
    }
    store_ref
        .get(&path)
        .await
        .map_err(external_error)?
        .bytes()
        .await
        .map_err(external_error)
}

pub async fn load_manifest_list(
    store_ctx: &StoreContext,
    manifest_list_str: &str,
) -> Result<ManifestList, DataFusionError> {
    load_manifest_list_with_version(store_ctx, manifest_list_str, FormatVersion::V3).await
}

pub async fn load_manifest_list_with_version(
    store_ctx: &StoreContext,
    manifest_list_str: &str,
    format_version: FormatVersion,
) -> Result<ManifestList, DataFusionError> {
    let bytes = read_metadata_object(store_ctx, manifest_list_str).await?;
    ManifestList::parse_with_version(&bytes, format_version).map_err(DataFusionError::Execution)
}

pub async fn load_manifest(
    store_ctx: &StoreContext,
    manifest_path_str: &str,
) -> Result<Manifest, DataFusionError> {
    let bytes = read_metadata_object(store_ctx, manifest_path_str).await?;
    Manifest::parse_avro_with_schemas(&bytes, &store_ctx.manifest_schemas)
        .map_err(DataFusionError::Execution)
}

/// Fetch asynchronously, then decode and consume the manifest together on a CPU worker.
/// The manifests that the process reads at once, whatever the scans that read them: a scan keeps
/// up to [`MAX_SELECTION_CONCURRENCY`] of them in flight, and scans that run together share this
/// many between them, as an object store answers so many requests of one host at once.
///
/// [`MAX_SELECTION_CONCURRENCY`]: crate::datasource::scan::files_relation::MAX_SELECTION_CONCURRENCY
const MANIFEST_READS_IN_FLIGHT: usize = 1024;

static MANIFEST_READS: std::sync::LazyLock<tokio::sync::Semaphore> =
    std::sync::LazyLock::new(|| tokio::sync::Semaphore::new(MANIFEST_READS_IN_FLIGHT));

pub(crate) async fn read_scan_manifest<T: Send + 'static>(
    store: &StoreContext,
    path: &str,
    inline_small: bool,
    process: impl FnOnce(&[u8], &[crate::spec::Schema]) -> datafusion_common::Result<T> + Send + 'static,
) -> datafusion_common::Result<T> {
    let bytes = {
        let _permit = MANIFEST_READS.acquire().await.map_err(external_error)?;
        read_metadata_object(store, path).await?
    };
    let schemas = Arc::clone(&store.manifest_schemas);
    // A single small decode can finish on its execution task before a CPU handoff pays off.
    // Check the actual byte count, since manifest-list sizes can be absent or inaccurate.
    let inline = inline_small && bytes.len() <= 64 * 1024;
    let decode = move || process(&bytes, &schemas);
    if inline {
        decode()
    } else {
        manifest_cpu(decode).await
    }
}

/// Bound CPU work across concurrent scans. A cancelled scan releases a running worker's
/// permit when the current manifest finishes, and drops work that is still waiting.
#[expect(
    clippy::disallowed_methods,
    reason = "manifests are decoded on the cores of this process"
)]
pub(crate) async fn manifest_cpu<T: Send + 'static>(
    work: impl FnOnce() -> datafusion_common::Result<T> + Send + 'static,
) -> datafusion_common::Result<T> {
    use std::sync::LazyLock;

    use datafusion::common::runtime::SpawnedTask;
    use tokio::sync::Semaphore;

    static WORKERS: LazyLock<Semaphore> = LazyLock::new(|| {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // Keep capacity for the task that opens Parquet as soon as a manifest emits a file.
        let workers = if cores > 2 { cores - 1 } else { cores };
        Semaphore::new(workers)
    });
    let permit = WORKERS.acquire().await.map_err(external_error)?;
    SpawnedTask::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
    .await
    .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use object_store::path::Path as ObjectPath;
    use url::Url;

    use super::{StoreContext, absolute_location, read_metadata_object, remember_written};

    #[tokio::test]
    async fn a_written_manifest_is_read_back_without_the_store() {
        let store = Arc::new(object_store::memory::InMemory::new());
        let table = url::Url::parse("memory:///warehouse/db.db/written_t").unwrap();
        let bytes = bytes::Bytes::from_static(b"manifest list");
        // A context without the cache keeps nothing.
        let uncached = StoreContext::new(Arc::clone(&store) as _, &table).unwrap();
        remember_written(&uncached, &ObjectPath::from("metadata/snap-1.avro"), &bytes);
        assert!(
            read_metadata_object(&uncached, "metadata/snap-1.avro")
                .await
                .is_err()
        );
        let cache = Arc::new(crate::cache::IcebergMetadataCache::new(&Default::default()));
        let ctx = StoreContext::new(store, &table)
            .unwrap()
            .with_metadata_cache(Some(cache));
        remember_written(&ctx, &ObjectPath::from("metadata/snap-1.avro"), &bytes);
        let absolute = "memory:///warehouse/db.db/written_t/metadata/snap-1.avro";
        assert_eq!(read_metadata_object(&ctx, absolute).await.unwrap(), bytes);
        assert_eq!(
            read_metadata_object(&ctx, "metadata/snap-1.avro")
                .await
                .unwrap(),
            bytes
        );
        assert!(
            read_metadata_object(&ctx, "metadata/snap-2.avro")
                .await
                .is_err()
        );
    }

    #[test]
    fn relative_paths_resolve_against_the_table_and_rooted_paths_against_its_store() {
        for location in ["s3://bucket/db/table", "s3://bucket/db/table/"] {
            let table = Url::parse(location).unwrap();
            assert_eq!(
                absolute_location(&table, "data/a.parquet"),
                "s3://bucket/db/table/data/a.parquet"
            );
            assert_eq!(
                absolute_location(&table, "/shared/a.parquet"),
                "s3://bucket/shared/a.parquet"
            );
            assert_eq!(
                absolute_location(&table, "s3://other/data/a.parquet"),
                "s3://other/data/a.parquet"
            );
        }
        let table = Url::parse("file:///warehouse/table").unwrap();
        assert_eq!(
            absolute_location(&table, "/shared/a.parquet"),
            "file:///shared/a.parquet"
        );
    }
}
