//! Reads of Iceberg tables with storage credentials that the read gives in its options, under
//! Iceberg's FileIO property names (see [`lakeserve_common::storage_credentials`]).
//!
//! Such a read registers a store of its own in the session (see
//! [`lakeserve_object_store::scoped`]) and names its table by the URL that store is registered
//! under, so that every object it reads, at planning and at execution, goes through that store or
//! fails.
//! It keeps what it reads in a metadata cache of its own, reads Parquet files without the shared
//! footer and page caches, and reads nothing outside the scheme and authority of its table.

use std::sync::Arc;

use datafusion::catalog::Session;
use datafusion::common::{DataFusionError, Result, plan_err};
use lakeserve_common::storage_credentials::{StorageCredentials, store_scope};
use lakeserve_object_store::scoped::{ScopedStoreRegistration, register_scoped_store};
use lakeserve_source::datasource::OptionLayer;
use url::Url;

use crate::cache::IcebergMetadataCache;

/// What a read with storage credentials of its own holds while its table may be read: the store
/// registered for it and the cache of what it read.
#[derive(Clone, Debug)]
pub(crate) struct ScopedRead {
    /// Keeps the store registered; dropping the last reference removes it.
    _registration: Arc<ScopedStoreRegistration>,
    cache: Arc<IcebergMetadataCache>,
}

impl ScopedRead {
    pub(crate) fn cache(&self) -> &Arc<IcebergMetadataCache> {
        &self.cache
    }
}

/// Removes the storage options from the options a read gave and returns the credentials they
/// give. Table properties of catalog tables are not options of the read and are left alone.
pub(crate) fn extract_storage_credentials(
    layers: &mut [OptionLayer],
) -> Result<Option<StorageCredentials>> {
    let mut items = Vec::new();
    for layer in layers.iter_mut() {
        if let OptionLayer::OptionList { items: options } = layer {
            options.retain(|(key, value)| {
                if lakeserve_common::storage_credentials::is_storage_option_key(key) {
                    items.push((key.clone(), value.clone()));
                    false
                } else {
                    true
                }
            });
        }
    }
    StorageCredentials::extract(&mut items).map_err(|e| DataFusionError::Plan(e.to_string()))
}

/// Fails if the options a read or write gave hold storage options, which only data reads use.
pub(crate) fn reject_storage_options<'a>(
    options: impl IntoIterator<Item = &'a (String, String)>,
    operation: &str,
) -> Result<()> {
    match options
        .into_iter()
        .find(|(key, _)| lakeserve_common::storage_credentials::is_storage_option_key(key))
    {
        Some((key, _)) => plan_err!(
            "storage option '{key}' is not supported for {operation}: storage credentials apply only to reads of Iceberg tables"
        ),
        None => Ok(()),
    }
}

/// [`reject_storage_options`] for the option lists of `layers`.
pub(crate) fn reject_storage_option_layers(layers: &[OptionLayer], operation: &str) -> Result<()> {
    for layer in layers {
        if let OptionLayer::OptionList { items } = layer {
            reject_storage_options(items, operation)?;
        }
    }
    Ok(())
}

/// Whether `url`, a table or object store URL, names a store registered for a read with storage
/// credentials of its own.
pub(crate) fn is_scoped_url(url: &str) -> bool {
    url.split_once(':')
        .is_some_and(|(scheme, _)| lakeserve_common::storage_credentials::is_scoped_scheme(scheme))
}

/// The table URL that `node`, an Iceberg execution plan that reads a table's objects itself,
/// names its store by, if it is one.
pub fn exec_table_url(node: &Arc<dyn datafusion::physical_plan::ExecutionPlan>) -> Option<&str> {
    use crate::physical_plan::{
        IcebergDeleteApplyExec, IcebergListFilesExec, IcebergMetadataRelationExec,
        IcebergReadFilesExec,
    };
    if let Some(exec) = node.downcast_ref::<IcebergListFilesExec>() {
        return Some(exec.table_url());
    }
    if let Some(exec) = node.downcast_ref::<IcebergReadFilesExec>() {
        return Some(exec.table_url());
    }
    if let Some(exec) = node.downcast_ref::<IcebergDeleteApplyExec>() {
        return Some(exec.table_url());
    }
    if let Some(exec) = node.downcast_ref::<IcebergMetadataRelationExec>() {
        return Some(exec.table_url());
    }
    None
}

/// Whether `node` reads a store that a read with storage credentials of its own registered in its
/// session: an Iceberg execution plan whose table is named by a scoped URL.
pub fn exec_reads_scoped_store(node: &Arc<dyn datafusion::physical_plan::ExecutionPlan>) -> bool {
    exec_table_url(node).is_some_and(is_scoped_url)
}

/// Registers the store of a read of the table at `table_url` with `credentials`, whose metadata
/// file, if given as a URL, must be in the same store, and returns the table URL that names the
/// table through that store.
pub(crate) async fn scope_read(
    ctx: &dyn Session,
    table_url: &Url,
    metadata_location: Option<&str>,
    credentials: &StorageCredentials,
) -> Result<(Url, ScopedRead)> {
    let scope = store_scope(table_url.scheme(), table_url.authority());
    if let Some(location) = metadata_location
        && let Some(url) = crate::utils::parse_absolute_url(location)
        && store_scope(url.scheme(), url.authority()) != scope
    {
        return plan_err!(
            "the Iceberg metadata location {location} is not in {scope}, the store that the read's storage credentials are for"
        );
    }
    let registry = Arc::clone(&ctx.runtime_env().object_store_registry);
    let (scoped_url, registration) = register_scoped_store(&registry, table_url, credentials)
        .await
        .map_err(|e| DataFusionError::Plan(e.to_string()))?;
    Ok((
        scoped_url,
        ScopedRead {
            _registration: registration,
            cache: Arc::new(IcebergMetadataCache::private()),
        },
    ))
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn storage_options_are_taken_from_the_read_options_only() {
        let mut layers = vec![
            OptionLayer::TablePropertyList {
                items: vec![("s3.endpoint".to_string(), "https://x".to_string())],
            },
            OptionLayer::OptionList {
                items: vec![
                    ("path".to_string(), "s3://b/t".to_string()),
                    ("s3.access-key-id".to_string(), "a".to_string()),
                    ("s3.secret-access-key".to_string(), "SECRET".to_string()),
                ],
            },
        ];
        let credentials = extract_storage_credentials(&mut layers).unwrap().unwrap();
        assert!(credentials.supports_scheme("s3"));
        let OptionLayer::OptionList { items } = &layers[1] else {
            unreachable!()
        };
        assert_eq!(items, &vec![("path".to_string(), "s3://b/t".to_string())]);
        let OptionLayer::TablePropertyList { items } = &layers[0] else {
            unreachable!()
        };
        assert_eq!(items.len(), 1);
    }

    #[test]
    fn unknown_storage_options_fail_naming_the_key() {
        let mut layers = vec![OptionLayer::OptionList {
            items: vec![("s3.secret".to_string(), "SECRET".to_string())],
        }];
        let error = extract_storage_credentials(&mut layers)
            .unwrap_err()
            .to_string();
        assert!(error.contains("'s3.secret'"), "{error}");
        assert!(!error.contains("SECRET"), "{error}");
    }

    #[test]
    fn writes_reject_storage_options() {
        let options = vec![("gcs.oauth2.token".to_string(), "SECRET".to_string())];
        let error = reject_storage_options(&options, "Iceberg writes")
            .unwrap_err()
            .to_string();
        assert!(error.contains("'gcs.oauth2.token'"), "{error}");
        assert!(!error.contains("SECRET"), "{error}");
    }

    /// Iceberg's listings of a snapshot's files name the table by its URL, which tells whether
    /// they read a store of a read with storage credentials of its own.
    #[test]
    fn listings_of_scoped_tables_are_detected() {
        use crate::datasource::scan::list_files::ListFiles;
        use crate::physical_plan::IcebergListFilesExec;
        use crate::spec::{FormatVersion, Operation, Schema, Snapshot, Summary};

        let snapshot = Snapshot::builder()
            .with_snapshot_id(1)
            .with_sequence_number(1)
            .with_timestamp_ms(1)
            .with_manifest_list("s3://bucket/t/metadata/snap-1.avro".to_string())
            .with_summary(Summary::new(Operation::Append))
            .build()
            .unwrap();
        let scan = |url: &str| -> Arc<dyn datafusion::physical_plan::ExecutionPlan> {
            let schema = Schema::builder().build().unwrap();
            Arc::new(
                IcebergListFilesExec::try_new(ListFiles {
                    table_url: url.to_string(),
                    snapshot: snapshot.clone(),
                    format_version: FormatVersion::V2,
                    schema: schema.clone(),
                    schemas: Arc::from(vec![schema]),
                    specs: vec![],
                    predicate: None,
                    filter: None,
                    read_schema: Arc::new(datafusion::arrow::datatypes::Schema::empty()),
                    limit: None,
                    top_n: None,
                    statistics: vec![],
                    identities: vec![],
                    answers: None,
                })
                .unwrap(),
            )
        };
        assert!(exec_reads_scoped_store(&scan(
            "s3+scoped-0000000000000001://bucket/t/"
        )));
        assert!(!exec_reads_scoped_store(&scan("s3://bucket/t/")));
    }

    #[test]
    fn the_shared_cache_never_serves_scoped_tables() {
        let shared = IcebergMetadataCache::new(&Default::default());
        let private = IcebergMetadataCache::private();
        let scoped = "s3+scoped-0000000000000001://bucket/t/";
        assert!(shared.check_serves(scoped).is_err());
        assert!(shared.check_serves("s3://bucket/t/").is_ok());
        assert!(private.check_serves(scoped).is_ok());
        let config = crate::cache::with_metadata_cache(datafusion::prelude::SessionConfig::new());
        let cache = IcebergMetadataCache::for_table_uri(&config, scoped).unwrap();
        assert!(cache.is_private());
        let cache = IcebergMetadataCache::for_table_uri(&config, "s3://bucket/t/").unwrap();
        assert!(!cache.is_private());
    }
}
