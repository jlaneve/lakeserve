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

pub(crate) mod files;
pub mod metadata_loader;

use std::sync::Arc;

use chrono::{DateTime, NaiveDateTime, SecondsFormat, TimeZone, Utc};
use datafusion::catalog::Session;
use datafusion::common::{DataFusionError, Result};
pub use metadata_loader::find_latest_metadata_file;
use url::Url;

use crate::cache::IcebergMetadataCache;
use crate::datasource::scan::IcebergScan;
use crate::io::StoreContext;
use crate::options::r#gen::IcebergReadOptions;
use crate::spec::snapshots::MAIN_BRANCH;
use crate::spec::{PartitionSpec, Schema, Snapshot, TableMetadata};
use crate::utils::external_error;

/// High-level representation of an Iceberg table backed by ObjectStore + metadata.
/// The metadata file at the absolute `location`, whose object is `metadata_file` in `store`,
/// read once and held in `cache`.
pub async fn load_table_metadata(
    store: &Arc<dyn object_store::ObjectStore>,
    cache: &IcebergMetadataCache,
    location: &str,
    metadata_file: &str,
) -> Result<Arc<TableMetadata>> {
    if let Some(metadata) = cache.table_metadata(location) {
        return Ok(metadata);
    }
    let bytes = metadata_loader::load_metadata_file_bytes(store, metadata_file).await?;
    let metadata = Arc::new(TableMetadata::from_json(&bytes).map_err(external_error)?);
    cache.insert_table_metadata(location.to_string(), Arc::clone(&metadata));
    Ok(metadata)
}

pub struct Table {
    table_url: Url,
    store_ctx: StoreContext,
    metadata_location: String,
    metadata: Arc<TableMetadata>,
}

impl Table {
    /// Load table metadata and IO context using the provided execution session.
    pub async fn load(ctx: &dyn Session, table_url: Url) -> Result<Self> {
        let cache = IcebergMetadataCache::of(ctx.config())?;
        Self::load_with_metadata_location(ctx.runtime_env().as_ref(), &cache, table_url, None).await
    }

    /// Load table metadata from an explicit metadata location when one is provided, through
    /// `cache`.
    pub async fn load_with_metadata_location(
        runtime: &datafusion::execution::runtime_env::RuntimeEnv,
        cache: &IcebergMetadataCache,
        table_url: Url,
        metadata_location: Option<String>,
    ) -> Result<Self> {
        log::trace!(
            "Loading Iceberg table: table_url={}, metadata_location={:?}",
            table_url,
            metadata_location,
        );
        cache.check_serves(table_url.as_str())?;
        let object_store = runtime
            .object_store_registry
            .get_store(&table_url)
            .map_err(external_error)?;
        let store_ctx = StoreContext::new(object_store.clone(), &table_url)?;
        let (metadata_file, metadata_location) = match metadata_location {
            Some(location) => {
                let metadata_file =
                    metadata_loader::metadata_location_to_object_path_string(&location)?;
                let metadata_location = if crate::utils::parse_absolute_url(&location).is_some() {
                    location
                } else {
                    metadata_loader::table_metadata_location(&table_url, &metadata_file)?
                };
                (metadata_file, metadata_location)
            }
            None => {
                let metadata_file =
                    metadata_loader::find_latest_metadata_file(&object_store, &table_url).await?;
                let metadata_location =
                    metadata_loader::table_metadata_location(&table_url, &metadata_file)?;
                (metadata_file, metadata_location)
            }
        };
        log::trace!("Found Iceberg metadata file at {}", metadata_location);
        let metadata =
            load_table_metadata(&object_store, cache, &metadata_location, &metadata_file).await?;

        Ok(Self {
            table_url,
            store_ctx,
            metadata_location,
            metadata,
        })
    }

    /// Return the canonical table URL.
    pub fn table_url(&self) -> &Url {
        &self.table_url
    }

    /// Access the object-store context for this table.
    pub fn store_context(&self) -> &StoreContext {
        &self.store_ctx
    }

    /// Access the loaded table metadata.
    pub fn metadata(&self) -> &TableMetadata {
        &self.metadata
    }

    /// Return the metadata file used to load this table.
    pub fn metadata_location(&self) -> &str {
        &self.metadata_location
    }

    /// Prepare scan components (schema, snapshot, partition specs) for the given options.
    pub fn scan_state(
        &self,
        options: &IcebergReadOptions,
    ) -> Result<(Schema, Snapshot, Vec<PartitionSpec>)> {
        let (schema, snapshot) = self.select_snapshot(options)?.ok_or_else(|| {
            DataFusionError::Plan("No current snapshot found in table metadata".to_string())
        })?;
        Ok((schema, snapshot, self.metadata.partition_specs.clone()))
    }

    /// Build an Iceberg table scan that reflects the requested snapshot options.
    pub fn new_scan(&self, options: &IcebergReadOptions) -> Result<IcebergScan> {
        let specs = self.metadata.partition_specs.clone();
        let mut read_scan = match self.select_snapshot(options)? {
            Some((schema, snapshot)) => IcebergScan::new(
                self.table_url.to_string(),
                schema,
                snapshot,
                specs,
                self.metadata.default_spec_id,
            )?,
            None => {
                let schema = self.metadata.current_schema().cloned().ok_or_else(|| {
                    DataFusionError::Plan("No current schema found in table metadata".to_string())
                })?;
                IcebergScan::new_empty(
                    self.table_url.to_string(),
                    schema,
                    specs,
                    self.metadata.default_spec_id,
                )?
            }
        };
        read_scan.set_table_metadata(&self.metadata)?;
        Ok(read_scan)
    }

    fn select_snapshot(&self, options: &IcebergReadOptions) -> Result<Option<(Schema, Snapshot)>> {
        let (chosen_snapshot, use_snapshot_schema) = if let Some(id) = options.snapshot_id {
            (
                self.metadata
                    .snapshots
                    .iter()
                    .find(|s| s.snapshot_id() == id)
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Plan(format!("Snapshot with id {} not found", id))
                    })?,
                true,
            )
        } else if let Some(ref_name) = options.use_ref.as_deref() {
            let (sid, use_snapshot_schema) = if ref_name == MAIN_BRANCH {
                (
                    self.metadata.current_snapshot_id.ok_or_else(|| {
                        DataFusionError::Plan(
                            "Iceberg table metadata is missing current snapshot id".to_string(),
                        )
                    })?,
                    false,
                )
            } else {
                let reference = self.metadata.refs.get(ref_name).ok_or_else(|| {
                    DataFusionError::Plan(format!("Unknown Iceberg ref: {}", ref_name))
                })?;
                (reference.snapshot_id, !reference.is_branch())
            };
            (
                self.metadata
                    .snapshots
                    .iter()
                    .find(|s| s.snapshot_id() == sid)
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "Snapshot for ref {} (id={}) not found",
                            ref_name, sid
                        ))
                    })?,
                use_snapshot_schema,
            )
        } else if let Some(ts_str) = options.timestamp_as_of.as_deref() {
            let ts_ms =
                parse_timestamp_to_ms(ts_str).map_err(|e| DataFusionError::Plan(e.to_string()))?;
            (
                find_snapshot_by_ts(&self.metadata, ts_ms)
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "Cannot find a snapshot older than {}",
                            format_timestamp_ms(ts_ms)
                        ))
                    })?,
                true,
            )
        } else if let Some(ts_ms) = options.as_of_timestamp {
            (
                find_snapshot_by_ts(&self.metadata, ts_ms)
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "Cannot find a snapshot older than {}",
                            format_timestamp_ms(ts_ms)
                        ))
                    })?,
                true,
            )
        } else {
            let Some(snapshot) = self.metadata.current_snapshot() else {
                return Ok(None);
            };
            (snapshot.clone(), false)
        };

        let schema = if use_snapshot_schema {
            if let Some(schema_id) = chosen_snapshot.schema_id() {
                self.metadata
                    .schemas
                    .iter()
                    .find(|s| s.schema_id() == schema_id)
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "Schema with id {} not found for chosen snapshot",
                            schema_id
                        ))
                    })?
            } else {
                self.metadata.current_schema().cloned().ok_or_else(|| {
                    DataFusionError::Plan("No current schema found in table metadata".to_string())
                })?
            }
        } else {
            self.metadata.current_schema().cloned().ok_or_else(|| {
                DataFusionError::Plan("No current schema found in table metadata".to_string())
            })?
        };

        Ok(Some((schema, chosen_snapshot)))
    }
}

fn parse_timestamp_to_ms(s: &str) -> std::result::Result<i64, String> {
    let rfc3339_result = DateTime::parse_from_rfc3339(s);
    if let Ok(dt) = rfc3339_result {
        return Ok(dt.with_timezone(&Utc).timestamp_millis());
    }

    let mut last_error = rfc3339_result
        .err()
        .map(|e| format!("RFC3339 parsing error: {e}"));

    for format in [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ] {
        match NaiveDateTime::parse_from_str(s, format) {
            Ok(naive) => return Ok(Utc.from_utc_datetime(&naive).timestamp_millis()),
            Err(e) => {
                last_error = Some(format!("Failed to parse with format '{format}': {e}"));
            }
        }
    }

    let detail = last_error
        .map(|e| format!(" Details: {e}"))
        .unwrap_or_default();
    Err(format!(
        "Invalid timestamp '{s}'. Supported formats are: RFC3339 (e.g. '2024-01-02T03:04:05Z'), '%Y-%m-%d %H:%M:%S%.f', '%Y-%m-%dT%H:%M:%S%.f', '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S'.{detail}"
    ))
}

/// Renders milliseconds since the epoch as Iceberg Java's `DateTimeUtil.formatTimestampMillis`
/// does, as an ISO instant with the offset `+00:00`, or as the number when out of range.
fn format_timestamp_ms(ts_ms: i64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ts_ms)
        .map(|time| time.to_rfc3339_opts(SecondsFormat::AutoSi, false))
        .unwrap_or_else(|| ts_ms.to_string())
}

/// The snapshot current at `ts_ms`, as Iceberg Java's `SnapshotUtil.snapshotIdAsOfTime` finds
/// it: that of the last entry of the snapshot log, in log order, at or before the time. A table
/// without a snapshot log reads the latest snapshot committed at or before the time.
fn find_snapshot_by_ts(meta: &TableMetadata, ts_ms: i64) -> Option<&Snapshot> {
    if meta.snapshot_log.is_empty() {
        return meta
            .snapshots
            .iter()
            .filter(|s| s.timestamp_ms() <= ts_ms)
            .max_by(|a, b| {
                a.timestamp_ms()
                    .cmp(&b.timestamp_ms())
                    .then_with(|| a.snapshot_id().cmp(&b.snapshot_id()))
            });
    }
    let entry = meta
        .snapshot_log
        .iter()
        .rev()
        .find(|entry| entry.timestamp_ms <= ts_ms)?;
    meta.snapshots
        .iter()
        .find(|s| s.snapshot_id() == entry.snapshot_id)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::spec::metadata::table_metadata::SnapshotLog;
    use crate::spec::{FormatVersion, Operation, Summary};

    fn table(snapshot_log: &[(i64, i64)]) -> Result<TableMetadata, String> {
        let snapshots = [1, 2, 3]
            .into_iter()
            .map(|id| {
                Snapshot::builder()
                    .with_snapshot_id(id)
                    .with_sequence_number(id)
                    .with_timestamp_ms(id * 100)
                    .with_manifest_list(format!("file:///t/metadata/snap-{id}.avro"))
                    .with_summary(Summary::new(Operation::Append))
                    .build()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(TableMetadata {
            format_version: FormatVersion::V2,
            table_uuid: None,
            location: "file:///t".to_string(),
            last_sequence_number: 3,
            last_updated_ms: 1_000,
            last_column_id: 0,
            schemas: vec![],
            current_schema_id: 0,
            partition_specs: vec![],
            default_spec_id: 0,
            last_partition_id: 0,
            properties: HashMap::new(),
            current_snapshot_id: snapshot_log.last().map(|(_, id)| *id),
            next_row_id: None,
            encryption_keys: vec![],
            snapshots,
            snapshot_log: snapshot_log
                .iter()
                .map(|&(timestamp_ms, snapshot_id)| SnapshotLog {
                    timestamp_ms,
                    snapshot_id,
                })
                .collect(),
            metadata_log: vec![],
            sort_orders: vec![],
            default_sort_order_id: None,
            refs: HashMap::new(),
            statistics: vec![],
            partition_statistics: vec![],
        })
    }

    fn snapshot_at(meta: &TableMetadata, ts_ms: i64) -> Option<i64> {
        find_snapshot_by_ts(meta, ts_ms).map(Snapshot::snapshot_id)
    }

    #[test]
    fn time_travel_reads_the_last_log_entry_at_or_before_the_time_in_log_order()
    -> Result<(), String> {
        // A log out of time order, as a clock that went back leaves it: the later entry wins.
        let out_of_order = table(&[(100, 1), (300, 3), (250, 2)])?;
        assert_eq!(snapshot_at(&out_of_order, 99), None);
        assert_eq!(snapshot_at(&out_of_order, 100), Some(1));
        assert_eq!(snapshot_at(&out_of_order, 260), Some(2));
        assert_eq!(snapshot_at(&out_of_order, 300), Some(2));
        // Two entries at one time: the later in the log wins, whatever the snapshot ids.
        let same_time = table(&[(100, 1), (200, 3), (200, 2)])?;
        assert_eq!(snapshot_at(&same_time, 199), Some(1));
        assert_eq!(snapshot_at(&same_time, 200), Some(2));
        // A time before the first entry finds nothing, though a snapshot was committed by then.
        let made_current_late = table(&[(150, 1)])?;
        assert_eq!(snapshot_at(&made_current_late, 120), None);
        // Without a log, the latest snapshot committed by the time.
        let without_log = table(&[])?;
        assert_eq!(snapshot_at(&without_log, 250), Some(2));
        assert_eq!(snapshot_at(&without_log, 99), None);
        Ok(())
    }

    #[test]
    fn a_time_is_rendered_as_iceberg_renders_it() {
        assert_eq!(format_timestamp_ms(0), "1970-01-01T00:00:00+00:00");
        assert_eq!(
            format_timestamp_ms(1_510_871_468_123),
            "2017-11-16T22:31:08.123+00:00"
        );
    }
}
