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

use std::borrow::Borrow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

use datafusion::arrow::array::{Array, BooleanArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::catalog::Session;
use datafusion::common::scalar::ScalarValue;
use datafusion::common::stats::{ColumnStatistics, Precision, Statistics};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Result, ToDFSchema, plan_err};
use datafusion::datasource::file_format::parquet::transform_schema_to_view;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::parquet::ParquetFileReaderFactory;
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::utils::conjunction;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};
use datafusion_datasource::file_scan_config::output_range_partitioning_from_split_points;
use lakeserve_common_datafusion::scan::{
    ColumnGroupStatistics, FileBounds, FileBucket, FileBuckets, ScanTable, parquet_reader_factory,
    sampled_columns, uncached_parquet_reader_factory,
};
use lakeserve_common_datafusion::schema_evolution::{
    SchemaEvolutionCastColumnExpr, SchemaEvolutionPhysicalExprAdapterFactoryWithMatching,
    StructFieldMatching,
};
use lakeserve_source::datasource::FileSample;

use crate::cache::IcebergMetadataCache;
use crate::datasource::expressions::simplify_expr;
use crate::datasource::partition_defaults::{
    IdentityPartitionDefaults, create_data_scan, observe_lookup,
};
use crate::datasource::position_deletes::{PositionDeleteReader, PositionDeletes};
use crate::datasource::predicate::Predicate;
use crate::datasource::type_converter::{iceberg_field_id, iceberg_schema_to_spark_arrow};
use crate::io::StoreContext;
use crate::physical_plan::delete_apply_exec::IcebergDeleteApplyExec;
use crate::physical_plan::discovery_exec::IcebergDiscoveryExec;
use crate::physical_plan::manifest_scan_exec::{IcebergManifestScanExec, ManifestPruning};
use crate::physical_plan::merge_metadata_exec::IcebergMergeMetadataExec;
use crate::physical_plan::metadata_scan_exec::IcebergMetadataScanExec;
use crate::row_level_metadata::{
    MERGE_FILE_METADATA_COLUMN, MERGE_PARTITION_SPEC_ID_COLUMN, RowLevelFileMetadata,
    RowLevelMetadataColumns, parquet_row_position_field,
};
use crate::spec::delete_index::{DeleteFileRef, PositionDeleteFile};
use crate::spec::transform::Transform;
use crate::spec::types::values::{Datum, Literal, PrimitiveLiteral};
use crate::spec::types::{PrimitiveType, Type};
use crate::spec::{DataFile, PartitionSpec, Schema, Snapshot};
use crate::utils::conversions::{primitive_to_scalar_default, to_scalar};
use crate::utils::{external_error, get_object_store_from_session, parse_table_uri};

mod column_groups;
mod delete_manifests;
pub(crate) mod files_relation;
mod frequencies;
mod planned_files;
mod planning;
pub(crate) mod snapshot_files;
mod statistics;
mod value_index;

use column_groups::snapshot_column_groups;
use frequencies::FrequencyStatistics;
pub(crate) use frequencies::FrequentItems;
use lakeserve_common_datafusion::statistics::decoded_size_estimate;
pub use planned_files::PlannedFiles;
use planned_files::{FileDeletes, FilesReuse, ScannedFiles};
use planning::IcebergFileScanTask;
pub(crate) use planning::{IcebergScanPlan, TopNFiles};
use statistics::{StatisticsColumns, snapshot_column_ndv};

/// The most rows that a scan answered from its files' metadata materializes: the rows of the
/// files beyond them are generated as they are read.
const CONSTANT_ROWS_IN_MEMORY: usize = 1 << 20;

/// What opening a data file costs a scan, in bytes, when it balances its files over its streams:
/// a request's latency, which remote stores spend on each file however small. Spark's
/// `spark.sql.files.openCostInBytes` and Iceberg's `read.split.open-file-cost` are 4 MiB too.
const FILE_OPEN_COST: u64 = 4 << 20;

/// The first `limit` rows of `plan`: its partitions merged, each stopping at the limit, so that
/// the plan runs as planned as well as after the optimizer, which merges them alike.
fn global_limit(plan: Arc<dyn ExecutionPlan>, limit: usize) -> Arc<dyn ExecutionPlan> {
    let plan: Arc<dyn ExecutionPlan> = if plan.output_partitioning().partition_count() > 1 {
        Arc::new(CoalescePartitionsExec::new(plan).with_fetch(Some(limit)))
    } else {
        plan
    };
    Arc::new(GlobalLimitExec::new(plan, 0, Some(limit)))
}

fn iceberg_schema_evolution_adapter() -> Arc<dyn PhysicalExprAdapterFactory> {
    Arc::new(SchemaEvolutionPhysicalExprAdapterFactoryWithMatching::new(
        StructFieldMatching::FieldId,
    ))
}

/// A fixed Iceberg read snapshot and its scan refinements.
#[derive(Debug, Clone)]
pub struct IcebergScan {
    pub(crate) row_level_options: crate::logical::row_level::IcebergRowLevelOptions,
    /// The table location (URI)
    table_uri: String,
    /// The current schema of the table
    schema: Schema,
    schema_history: Arc<[Schema]>,
    name_mapping: Option<crate::spec::name_mapping::NameMapping>,
    format_version: crate::spec::FormatVersion,
    /// The current snapshot of the table
    snapshot: Option<Snapshot>,
    /// All partition specs referenced by the table
    partition_specs: Vec<PartitionSpec>,
    /// The partition spec of new data files
    default_spec_id: i32,
    /// Arrow schema for DataFusion
    arrow_schema: Arc<ArrowSchema>,
    /// Output schema exposed to DataFusion; may include MERGE metadata columns.
    output_schema: Arc<ArrowSchema>,
    /// Optional file-path metadata column for row-level write planning.
    file_column_name: Option<String>,
    /// Optional file-local row-index metadata column for row-level write planning.
    row_index_column_name: Option<String>,
    /// Candidate-file selection only; never a row filter on the rewrite input.
    copy_on_write_predicate: Option<Expr>,
    /// Whether to use the metadata-as-data read path (lazy manifest scanning)
    metadata_as_data_read: bool,
    /// Preserve physical file reads when expressions require input-file provenance.
    input_file_metadata_required: bool,
    /// Distinct counts of the snapshot's columns by field ID, from its Puffin statistics.
    column_ndv: Arc<HashMap<i32, u64>>,
    /// The groups of columns, by their field IDs, whose combinations the snapshot's Puffin
    /// statistics count, with their counts.
    column_groups: Arc<Vec<(Vec<i32>, u64)>>,
    /// Where the snapshot's Puffin statistics count the frequent values of its columns.
    frequency_statistics: Option<Arc<FrequencyStatistics>>,
    /// The table's UUID, once its metadata is set, which names the table in what the optimizer
    /// learns of its scans; its location until then.
    table_id: Arc<str>,
    bloom_workload_table: Option<uuid::Uuid>,
    /// `TABLESAMPLE SYSTEM`: the data files the scan reads, with their deletes.
    file_sample: Option<FileSample>,
    /// The first rows in an order that a top-N above the scan keeps, which only some files may
    /// hold.
    top_n: Option<TopNFiles>,
    /// The store and metadata cache of a read with storage credentials of its own, whose
    /// `table_uri` names the table through that store.
    scoped: Option<crate::scoped::ScopedRead>,
}

impl IcebergScan {
    pub(crate) fn with_input_file_metadata_required(mut self) -> Self {
        self.input_file_metadata_required = true;
        self
    }

    pub(crate) fn input_file_metadata_required(&self) -> bool {
        self.input_file_metadata_required
    }

    /// The scan reading only the data files that `sample` keeps. Its rows are not the
    /// snapshot's, so it answers no count from the snapshot's summary and its files name no table
    /// version for the optimizer's history.
    pub(crate) fn with_file_sample(mut self, sample: FileSample) -> Self {
        self.file_sample = Some(sample);
        self
    }

    /// The scan reading only the files that may hold the first rows of `top_n`, which a top-N
    /// above an unfiltered scan keeps.
    pub(crate) fn with_top_n(mut self, top_n: TopNFiles) -> Self {
        self.top_n = Some(top_n);
        self
    }

    #[cfg(test)]
    pub(crate) fn top_n(&self) -> Option<&TopNFiles> {
        self.top_n.as_ref()
    }

    /// The field ID of the column of the scan's table named `name`, if a top-N by it may select
    /// the scan's files: one whose values Iceberg's metrics bound in the order a sort takes.
    pub(crate) fn top_n_field(&self, name: &str) -> Option<i32> {
        let field = self.schema.field_by_name(name)?;
        match field.field_type.as_ref() {
            Type::Primitive(
                PrimitiveType::Int
                | PrimitiveType::Long
                | PrimitiveType::Date
                | PrimitiveType::Time
                | PrimitiveType::Timestamp
                | PrimitiveType::Timestamptz
                | PrimitiveType::TimestampNs
                | PrimitiveType::TimestamptzNs
                | PrimitiveType::Decimal { .. }
                | PrimitiveType::Float
                | PrimitiveType::Double
                | PrimitiveType::String,
            ) => Some(field.id),
            _ => None,
        }
    }

    /// The rows of the snapshot as its summary counts them, when no delete file can remove any:
    /// what an unfiltered `COUNT(*)` returns, without reading the manifests.
    pub(crate) fn summary_row_count(&self) -> Option<usize> {
        if self.file_sample.is_some() {
            return None;
        }
        let summary = &self.snapshot.as_ref()?.summary.additional_properties;
        if summary.get("total-delete-files").map(String::as_str) != Some("0") {
            return None;
        }
        summary.get("total-records")?.parse().ok()
    }

    /// The table version the scan reads, which its files carry for the optimizer's history.
    fn scan_table(&self) -> Option<ScanTable> {
        // A sample, and a read with storage credentials of its own, neither record nor read the
        // history that reads of other sessions share.
        if self.file_sample.is_some() || self.is_scoped() {
            return None;
        }
        let snapshot = self.snapshot.as_ref()?;
        Some(ScanTable {
            table: Arc::clone(&self.table_id),
            snapshot: snapshot.snapshot_id(),
            rows: snapshot
                .summary
                .additional_properties
                .get("total-records")
                .and_then(|rows| rows.parse().ok()),
        })
    }

    pub(crate) fn metadata_aggregate_enabled(&self) -> bool {
        !self.metadata_as_data_read
            && self.file_column_name.is_none()
            && self.row_index_column_name.is_none()
            && self.copy_on_write_predicate.is_none()
    }

    fn statistic_scalar(
        &self,
        data_file: &DataFile,
        field_id: i32,
        datum: &Datum,
        data_type: &DataType,
    ) -> Option<ScalarValue> {
        let field = self.schema.field_by_id(field_id)?;
        // Iceberg bounds exclude NaNs. They cannot prove a floating column is
        // constant unless the file explicitly records that there are no NaNs.
        if matches!(
            field.field_type.as_ref(),
            crate::spec::types::Type::Primitive(
                crate::spec::types::PrimitiveType::Float
                    | crate::spec::types::PrimitiveType::Double
            )
        ) && data_file.nan_value_counts().get(&field_id) != Some(&0)
        {
            return None;
        }
        // The scan may read a column as another Arrow type than Iceberg's own, as strings as
        // views; the statistic takes the column's type.
        to_scalar(
            &Literal::Primitive(datum.literal.clone()),
            field.field_type.as_ref(),
        )
        .and_then(|scalar| {
            if scalar.data_type() == *data_type {
                Ok(scalar)
            } else {
                scalar.cast_to(data_type)
            }
        })
        .inspect_err(|error| {
            log::debug!(
                "Ignoring Iceberg statistic for field ID {field_id} because it cannot be converted: {error}"
            );
        })
        .ok()
    }

    pub fn new(
        table_uri: impl ToString,
        schema: Schema,
        snapshot: Snapshot,
        partition_specs: Vec<PartitionSpec>,
        default_spec_id: i32,
    ) -> Result<Self> {
        let table_uri_str = table_uri.to_string();
        log::trace!("Creating table scan for: {}", table_uri_str);

        let arrow_schema = Arc::new(iceberg_schema_to_spark_arrow(&schema).map_err(|e| {
            log::trace!("Failed to convert schema to Arrow: {:?}", e);
            e
        })?);

        log::trace!(
            "Converted schema to Arrow with {} fields",
            arrow_schema.fields().len()
        );

        let table_id = Arc::from(table_uri_str.as_str());
        Ok(Self {
            row_level_options: Default::default(),
            table_uri: table_uri_str,
            schema_history: Arc::from([schema.clone()]),
            name_mapping: None,
            format_version: crate::spec::FormatVersion::V2,
            schema,
            snapshot: Some(snapshot),
            input_file_metadata_required: false,
            column_ndv: Arc::default(),
            column_groups: Arc::default(),
            frequency_statistics: None,
            table_id,
            bloom_workload_table: None,
            file_sample: None,
            top_n: None,
            scoped: None,
            partition_specs,
            default_spec_id,
            output_schema: arrow_schema.clone(),
            arrow_schema,
            file_column_name: None,
            row_index_column_name: None,
            copy_on_write_predicate: None,
            metadata_as_data_read: false,
        })
    }

    /// Reads string and binary columns as views (`Utf8View`, `BinaryView`), as
    /// `parquet.schema_force_view_types` does for Parquet tables: decoding keeps
    /// references into the pages instead of copying every value.
    pub fn with_string_views(mut self, enabled: bool) -> Self {
        if enabled {
            self.arrow_schema = Arc::new(transform_schema_to_view(&self.arrow_schema));
            self.output_schema = Arc::new(transform_schema_to_view(&self.output_schema));
        }
        self
    }

    /// Create a scan for an Iceberg table that has metadata but no current
    /// snapshot yet, such as a table created by plain `CREATE TABLE`.
    pub fn new_empty(
        table_uri: impl ToString,
        schema: Schema,
        partition_specs: Vec<PartitionSpec>,
        default_spec_id: i32,
    ) -> Result<Self> {
        let table_uri_str = table_uri.to_string();
        log::trace!("Creating empty table scan for: {}", table_uri_str);

        let arrow_schema = Arc::new(iceberg_schema_to_spark_arrow(&schema).map_err(|e| {
            log::trace!("Failed to convert schema to Arrow: {:?}", e);
            e
        })?);

        let table_id = Arc::from(table_uri_str.as_str());
        Ok(Self {
            row_level_options: Default::default(),
            table_uri: table_uri_str,
            schema_history: Arc::from([schema.clone()]),
            name_mapping: None,
            format_version: crate::spec::FormatVersion::V2,
            schema,
            snapshot: None,
            input_file_metadata_required: false,
            column_ndv: Arc::default(),
            column_groups: Arc::default(),
            frequency_statistics: None,
            table_id,
            bloom_workload_table: None,
            file_sample: None,
            top_n: None,
            scoped: None,
            partition_specs,
            default_spec_id,
            output_schema: arrow_schema.clone(),
            arrow_schema,
            file_column_name: None,
            row_index_column_name: None,
            copy_on_write_predicate: None,
            metadata_as_data_read: false,
        })
    }

    pub fn with_metadata_as_data_read(mut self, enabled: bool) -> Self {
        self.metadata_as_data_read = enabled;
        self
    }

    pub(crate) fn set_table_metadata(
        &mut self,
        metadata: &crate::spec::TableMetadata,
    ) -> Result<()> {
        self.bloom_workload_table = crate::bloom_workload::table(metadata);
        self.schema_history = metadata.schemas.clone().into();
        self.format_version = metadata.format_version;
        if let Some(uuid) = metadata.table_uuid
            && !self.is_scoped()
        {
            self.table_id = Arc::from(uuid.to_string().as_str());
        }
        self.row_level_options = metadata.into();
        self.name_mapping = metadata
            .properties
            .get(crate::spec::name_mapping::DEFAULT_SCHEMA_NAME_MAPPING)
            .map(|value| serde_json::from_str(value))
            .transpose()
            .map_err(|error| {
                datafusion::common::DataFusionError::Plan(format!(
                    "Invalid Iceberg name mapping: {error}"
                ))
            })?;
        if let Some(mapping) = &self.name_mapping {
            self.arrow_schema = Arc::new(crate::datasource::type_converter::apply_name_mapping(
                &self.arrow_schema,
                mapping,
            )?);
            self.output_schema = self.arrow_schema.clone();
        }
        if let Some(snapshot) = &self.snapshot {
            self.column_ndv = Arc::new(snapshot_column_ndv(metadata, snapshot.snapshot_id));
            self.column_groups = Arc::new(snapshot_column_groups(metadata, snapshot.snapshot_id));
            self.frequency_statistics =
                FrequencyStatistics::of(metadata, snapshot.snapshot_id).map(Arc::new);
        }
        Ok(())
    }

    pub fn file_column_name(&self) -> Option<&str> {
        self.file_column_name.as_deref()
    }

    pub fn row_index_column_name(&self) -> Option<&str> {
        self.row_index_column_name.as_deref()
    }

    pub fn with_file_column(mut self, name: &str) -> Result<Self> {
        self.file_column_name = Some(name.to_string());
        self.rebuild_output_schema()?;
        Ok(self)
    }

    pub fn with_row_index_column(mut self, name: &str) -> Result<Self> {
        self.row_index_column_name = Some(name.to_string());
        self.rebuild_output_schema()?;
        Ok(self)
    }

    pub(crate) fn has_row_lineage(&self) -> bool {
        self.format_version == crate::spec::FormatVersion::V3
    }

    fn rebuild_output_schema(&mut self) -> Result<()> {
        let metadata_columns = RowLevelMetadataColumns::new(
            self.file_column_name.as_deref(),
            self.row_index_column_name.as_deref(),
        );
        let metadata_columns = if self.file_column_name.is_some() {
            metadata_columns.with_delete_file_metadata()
        } else {
            metadata_columns
        };
        let data_schema = if self.has_row_lineage() && self.file_column_name.is_some() {
            crate::row_lineage::append_lineage_fields(self.arrow_schema.as_ref())?
        } else {
            self.arrow_schema.as_ref().clone()
        };
        self.output_schema = Arc::new(metadata_columns.append_to_schema(&data_schema)?);
        Ok(())
    }

    pub fn table_uri(&self) -> &str {
        &self.table_uri
    }

    /// This scan of a table read with storage credentials of its own, through `scoped`.
    pub(crate) fn with_scoped_read(mut self, scoped: Option<crate::scoped::ScopedRead>) -> Self {
        if scoped.is_some() {
            // The table's UUID is whatever its metadata says, which the reader chose: what the
            // optimizer learns of this scan is of the read alone, named by its scoped URL.
            self.table_id = Arc::from(self.table_uri.as_str());
        }
        self.scoped = scoped;
        self
    }

    /// Whether the table is read with storage credentials of its own.
    pub fn is_scoped(&self) -> bool {
        self.scoped.is_some()
    }

    /// The cache that this scan keeps the table's metadata in: its own, for a table read with
    /// storage credentials of its own, or the server's.
    fn metadata_cache(&self, session: &dyn Session) -> Result<Arc<IcebergMetadataCache>> {
        let cache = match &self.scoped {
            Some(scoped) => Arc::clone(scoped.cache()),
            None => IcebergMetadataCache::for_table_uri(session.config(), &self.table_uri)?,
        };
        cache.check_serves(&self.table_uri)?;
        Ok(cache)
    }

    pub fn iceberg_schema(&self) -> &Schema {
        &self.schema
    }

    /// The snapshot the scan reads, or `None` for a table that has none yet.
    pub fn current_snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }

    /// The predicate that selects the candidate files of a row-level write.
    pub(crate) fn copy_on_write_predicate(&self) -> Option<&Expr> {
        self.copy_on_write_predicate.as_ref()
    }

    pub(crate) fn select_copy_on_write_candidates(mut self, predicate: Expr) -> Self {
        self.copy_on_write_predicate = Some(predicate);
        self
    }

    pub(crate) async fn metadata_delete_paths(
        &self,
        session: &dyn Session,
        predicate: &Expr,
    ) -> Result<Option<Vec<String>>> {
        if self.snapshot.is_none() {
            return Ok(Some(Vec::new()));
        }
        let table_url = parse_table_uri(&self.table_uri)?;
        let object_store = get_object_store_from_session(session, &table_url)?;
        let store_ctx = StoreContext::new(object_store, &table_url)?;
        let cache = self.metadata_cache(session)?;
        let snapshot_files = self.load_snapshot_files(&cache, &store_ctx).await?;
        let files = self
            .select_data_files(&[], &cache, &store_ctx, &snapshot_files, None)
            .await?;
        let selected = crate::datasource::copy_on_write::select_copy_on_write_files(
            predicate,
            &self.schema,
            &self.partition_specs,
            files,
        );
        Ok(selected.all_rows_match.then(|| {
            selected
                .candidates
                .into_iter()
                .map(|(file, _)| file.file_path.clone())
                .collect()
        }))
    }

    pub(crate) async fn predicate_overwrite_paths(
        &self,
        session: &dyn Session,
        condition: &Expr,
    ) -> Result<Vec<String>> {
        if self.snapshot.is_none() {
            return Ok(Vec::new());
        }
        let default_spec = self
            .partition_specs
            .iter()
            .find(|spec| spec.spec_id() == self.default_spec_id)
            .ok_or_else(|| {
                datafusion::common::DataFusionError::Plan(
                    "Iceberg table metadata has no default partition spec".to_string(),
                )
            })?;
        let identity_fields = default_spec
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(index, field)| {
                matches!(field.transform, Transform::Identity).then_some((field.source_id, index))
            })
            .collect::<HashMap<_, _>>();
        for column in condition.column_refs() {
            let field = self.schema.field_by_name(&column.name).ok_or_else(|| {
                datafusion::common::DataFusionError::Plan(format!(
                    "predicate overwrite column '{}' is not present in the Iceberg schema",
                    column.name
                ))
            })?;
            if !identity_fields.contains_key(&field.id) {
                return Err(datafusion::common::DataFusionError::NotImplemented(
                    format!(
                        "Iceberg predicate overwrite supports only identity-partition columns; use DELETE ... WHERE followed by INSERT for '{}'",
                        column.name
                    ),
                ));
            }
        }

        let table_url = parse_table_uri(&self.table_uri)?;
        let object_store = get_object_store_from_session(session, &table_url)?;
        let store_ctx = StoreContext::new(object_store, &table_url)?;
        let cache = self.metadata_cache(session)?;
        let snapshot_files = self.load_snapshot_files(&cache, &store_ctx).await?;
        if snapshot_files
            .delete_index(
                &self.partition_specs,
                self.format_version,
                &cache.manifests,
                &store_ctx,
            )
            .await?
            .is_some_and(|index| !index.is_empty())
        {
            return plan_err!(
                "copy-on-write predicate overwrite is not supported for Iceberg tables with active delete files"
            );
        }
        let files = self
            .select_data_files(&[], &cache, &store_ctx, &snapshot_files, None)
            .await?
            .into_iter()
            .map(|(file, _)| file)
            .collect::<Vec<_>>();
        // Each file is probed with a single planning-only row that carries the file's
        // identity-partition values and NULL for every other column. The probe schema
        // keeps the table's names and types but lets every column hold that NULL, since
        // a required column would otherwise reject the probe row.
        let probe_schema = Arc::new(ArrowSchema::new_with_metadata(
            self.arrow_schema
                .fields()
                .iter()
                .map(|field| field.as_ref().clone().with_nullable(true))
                .collect::<Vec<_>>(),
            self.arrow_schema.metadata().clone(),
        ));
        let df_schema = probe_schema.clone().to_dfschema()?;
        let predicate = session.create_physical_expr(condition.clone(), &df_schema)?;
        let mut paths = Vec::new();
        for file in files {
            if file.partition_spec_id != default_spec.spec_id()
                || file.partition.len() != default_spec.fields().len()
            {
                return Err(datafusion::common::DataFusionError::NotImplemented(
                    "predicate overwrite is not supported for Iceberg tables with incomparable live partition specs"
                        .to_string(),
                ));
            }
            let columns = probe_schema
                .fields()
                .iter()
                .map(|arrow_field| {
                    let scalar = self
                        .schema
                        .field_by_name(arrow_field.name())
                        .and_then(|field| {
                            identity_fields
                                .get(&field.id)
                                .copied()
                                .and_then(|index| file.partition.get(index))
                                .and_then(Option::as_ref)
                                .map(|literal| to_scalar(literal, &field.field_type))
                        })
                        .unwrap_or_else(|| ScalarValue::try_from(arrow_field.data_type()));
                    lakeserve_common_datafusion::schema_evolution::cast_array_with_schema_evolution(
                        &scalar?.to_array_of_size(1)?,
                        arrow_field,
                        &Default::default(),
                        StructFieldMatching::Name,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let batch = RecordBatch::try_new(probe_schema.clone(), columns)?;
            let result = predicate.evaluate(&batch)?.into_array(1)?;
            let result = result
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    datafusion::common::DataFusionError::Plan(
                        "Iceberg overwrite predicate did not evaluate to boolean".to_string(),
                    )
                })?;
            if !result.is_null(0) && result.value(0) {
                paths.push(file.file_path.clone());
            }
        }
        paths.sort();
        paths.dedup();
        Ok(paths)
    }

    fn projected_arrow_schema(&self, projection: Option<&Vec<usize>>) -> Result<Arc<ArrowSchema>> {
        match projection {
            Some(projection) => {
                let fields = projection
                    .iter()
                    .map(|idx| self.output_schema.field(*idx).clone())
                    .collect::<Vec<_>>();
                Ok(Arc::new(ArrowSchema::new(fields)))
            }
            None => Ok(self.output_schema.clone()),
        }
    }

    fn create_partitioned_files(
        &self,
        store_ctx: &StoreContext,
        data_files: impl IntoIterator<Item = impl Borrow<DataFile>>,
        columns: &StatisticsColumns,
    ) -> Result<Vec<PartitionedFile>> {
        self.partitioned_files(
            store_ctx,
            data_files.into_iter().map(|file| {
                let statistics = self.create_file_statistics(file.borrow(), columns);
                (file, statistics)
            }),
        )
    }

    /// The files to scan of `data_files`, each with its statistics.
    fn partitioned_files(
        &self,
        store_ctx: &StoreContext,
        data_files: impl IntoIterator<Item = (impl Borrow<DataFile>, Statistics)>,
    ) -> Result<Vec<PartitionedFile>> {
        let data_files = data_files.into_iter();
        let mut partitioned_files = Vec::with_capacity(data_files.size_hint().0);
        let scan_table = self.scan_table();
        // Files of one partition share its defaults, which take a fair time to encode.
        let mut defaults = PartitionDefaultsMemo::default();

        for (data_file, statistics) in data_files {
            let data_file = data_file.borrow();
            let raw_path = data_file.file_path();
            let file_path = store_ctx.resolve_to_absolute_path(raw_path)?;
            log::trace!("Processing data file: {}", file_path);

            log::trace!("Final ObjectPath: {}", file_path);

            let object_meta =
                crate::utils::immutable_object_meta(file_path, data_file.file_size_in_bytes());

            let partition_values = data_file
                .partition()
                .iter()
                .map(|literal_opt| match literal_opt {
                    Some(Literal::Primitive(prim)) => primitive_to_scalar_default(prim),
                    Some(other) => {
                        log::warn!(
                            "Unexpected non-primitive partition literal {:?}, treating as NULL",
                            other
                        );
                        ScalarValue::Null
                    }
                    None => ScalarValue::Null,
                })
                .collect();

            let statistics = Arc::new({
                let mut statistics = statistics;
                // Physical expression propagation cannot prove that casts preserve
                // extrema or null counts. Exact aggregation uses the source facts.
                statistics.column_statistics = statistics
                    .column_statistics
                    .into_iter()
                    .map(ColumnStatistics::to_inexact)
                    .collect();
                statistics
            });
            let mut partitioned_file = PartitionedFile {
                object_meta,
                partition_values,
                range: None,
                statistics: Some(Arc::clone(&statistics)),
                ordering: None,
                extensions: Default::default(),
                metadata_size_hint: None,
                table_reference: None,
                arrow_schema: None,
            };
            // Iceberg's bounds hold for every row of the file, though the statistics above are
            // inexact: a join's keys may rule the file out by them.
            partitioned_file.extensions.insert(FileBounds(statistics));
            partitioned_file.extensions.insert(defaults.of(
                data_file,
                &self.partition_specs,
                &self.schema,
            )?);
            if let Some(table) = &scan_table {
                partitioned_file.extensions.insert(table.clone());
            }

            partitioned_files.push(partitioned_file);
        }

        Ok(partitioned_files)
    }

    /// The snapshot whose deletes of a data file a row-level write replaces: deletion vectors
    /// in v3, file-scoped delete files in v2.
    fn replaced_deletes_snapshot(&self) -> Option<i64> {
        (self.format_version != crate::spec::FormatVersion::V1)
            .then(|| {
                self.snapshot
                    .as_ref()
                    .map(|snapshot| snapshot.snapshot_id())
            })
            .flatten()
    }

    /// The deletes of `file` that a delete file written for it replaces: every one in v3, which
    /// gives the file one deletion vector, and in v2 the delete files of this file alone.
    fn replaced_deletes(
        &self,
        file: &DataFile,
        positional_deletes: &[DeleteFileRef],
    ) -> Vec<DeleteFileRef> {
        positional_deletes
            .iter()
            .filter(|delete| {
                self.format_version == crate::spec::FormatVersion::V3
                    || crate::spec::delete_index::referenced_path(&delete.data_file).as_deref()
                        == Some(file.file_path.as_str())
            })
            .cloned()
            .collect()
    }

    fn create_merge_partitioned_files(
        &self,
        store_ctx: &StoreContext,
        data_files: Vec<Arc<DataFile>>,
    ) -> Result<Vec<PartitionedFile>> {
        let file_metadata = data_files
            .iter()
            .map(|file| {
                Ok((
                    file.file_path.clone(),
                    file.partition_spec_id,
                    RowLevelFileMetadata::encode(file, self.replaced_deletes_snapshot(), &[])?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut partitioned_files =
            self.create_partitioned_files(store_ctx, data_files, &StatisticsColumns::All)?;
        for (partitioned_file, (file_path, partition_spec_id, partition_json)) in
            partitioned_files.iter_mut().zip(file_metadata)
        {
            partitioned_file.partition_values = vec![
                ScalarValue::Utf8(Some(file_path)),
                ScalarValue::Int32(Some(partition_spec_id)),
                ScalarValue::Utf8(Some(partition_json)),
            ];
        }
        Ok(partitioned_files)
    }

    /// The buckets of `file`'s rows by each top-level column that its partition spec buckets,
    /// for scans to be read one bucket per file group. A column that the spec buckets twice, or
    /// whose bucket the file records out of range, is left out.
    fn file_buckets(&self, file: &DataFile) -> FileBuckets {
        let Some(spec) = self
            .partition_specs
            .iter()
            .find(|spec| spec.spec_id() == file.partition_spec_id)
        else {
            return FileBuckets(vec![]);
        };
        let mut buckets: Vec<FileBucket> = vec![];
        let mut repeated = vec![];
        for (index, partition_field) in spec.fields().iter().enumerate() {
            let Transform::Bucket(count) = partition_field.transform else {
                continue;
            };
            let Some(field) = self
                .schema
                .fields()
                .iter()
                .find(|field| field.id == partition_field.source_id)
            else {
                continue;
            };
            let bucket = match file.partition.get(index) {
                Some(None) => None,
                Some(Some(Literal::Primitive(PrimitiveLiteral::Int(bucket))))
                    if u32::try_from(*bucket).is_ok_and(|bucket| bucket < count) =>
                {
                    Some(*bucket as u32)
                }
                _ => continue,
            };
            if buckets.iter().any(|bucket| bucket.column == field.name) {
                repeated.push(field.name.clone());
            }
            buckets.push(FileBucket {
                column: field.name.clone(),
                function: format!("iceberg.bucket({})", field.field_type),
                count,
                bucket,
            });
        }
        buckets.retain(|bucket| !repeated.contains(&bucket.column));
        FileBuckets(buckets)
    }

    /// The scan's `files` in at most `target` groups, a stream each, of similar weight: a file
    /// weighs its bytes and [`FILE_OPEN_COST`], and each in turn, the heaviest first, joins the
    /// lightest group. The files of a group keep their order, which is the scan's.
    ///
    /// Nothing relies on the groups beyond the streams they make: the scan declares no
    /// partitioning or order, and later planning regroups its files by their row groups, its
    /// buckets or its splits on workers, unless its streams balance it by taking its many files
    /// as they run (see `FileScanConfig::balanced_as_it_runs`): then these groups are read as
    /// they are, sharing their files with the layout a cache keeps of them. A scan under a limit
    /// is read as grouped here, its streams each stopping at the limit, so that the files that
    /// an unfiltered limit keeps, which it needs all of, are read at once rather than one after
    /// another.
    fn create_file_groups(files: Vec<PartitionedFile>, target: usize) -> Vec<FileGroup> {
        let count = target.clamp(1, files.len().max(1));
        let weight = |file: &PartitionedFile| {
            let bytes = match &file.range {
                Some(range) => u64::try_from(range.end.saturating_sub(range.start)).unwrap_or(0),
                None => file.object_meta.size,
            };
            bytes.saturating_add(FILE_OPEN_COST)
        };
        let mut order: Vec<usize> = (0..files.len()).collect();
        order.sort_by_key(|&index| Reverse(weight(&files[index])));
        let mut lightest: BinaryHeap<Reverse<(u64, usize)>> =
            (0..count).map(|group| Reverse((0, group))).collect();
        let mut group_of = vec![0; files.len()];
        for index in order {
            let Some(Reverse((used, group))) = lightest.pop() else {
                break;
            };
            group_of[index] = group;
            lightest.push(Reverse((used.saturating_add(weight(&files[index])), group)));
        }
        let mut groups = vec![vec![]; count];
        for (file, group) in files.into_iter().zip(group_of) {
            groups[group].push(file);
        }
        groups
            .into_iter()
            .filter(|group| !group.is_empty())
            .map(FileGroup::from)
            .collect()
    }

    /// Compute the object-store URL for this table, to be passed to
    /// `FileScanConfigBuilder`.
    fn object_store_url(&self) -> Result<ObjectStoreUrl> {
        let table_url = parse_table_uri(&self.table_uri)?;
        ObjectStoreUrl::parse(&table_url[..url::Position::BeforePath]).map_err(external_error)
    }

    fn equality_scan(&self, deletes: &[DeleteFileRef]) -> Result<Self> {
        let mut read_scan = self.clone();
        read_scan.schema = crate::equality_schema::equality_read_schema(
            &self.schema,
            &self.schema_history,
            deletes
                .iter()
                .flat_map(|delete| delete.data_file.equality_ids.iter().copied()),
        )?;
        let schema = iceberg_schema_to_spark_arrow(&read_scan.schema)?;
        read_scan.arrow_schema = Arc::new(match &self.name_mapping {
            Some(mapping) => {
                crate::datasource::type_converter::apply_name_mapping(&schema, mapping)?
            }
            None => schema,
        });
        read_scan.rebuild_output_schema()?;
        Ok(read_scan)
    }

    fn project_scan_schema(
        &self,
        input: Arc<dyn ExecutionPlan>,
        target: &Arc<ArrowSchema>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = input.schema();
        if &schema == target {
            return Ok(input);
        }
        let expressions = target
            .fields()
            .iter()
            .map(|field| {
                let index = schema.index_of(field.name())?;
                let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), index));
                let column = if schema.field(index).data_type() == field.data_type() {
                    column
                } else {
                    Arc::new(SchemaEvolutionCastColumnExpr::new_with_matching(
                        column,
                        schema.fields()[index].clone(),
                        field.clone(),
                        None,
                        StructFieldMatching::FieldId,
                    ))
                };
                Ok((column, field.name().clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(ProjectionExec::try_new(expressions, input)?))
    }

    fn nan_free(&self, files: &[Arc<DataFile>]) -> bool {
        self.arrow_schema
            .flattened_fields()
            .iter()
            .filter(|field| field.data_type().is_floating())
            .all(|field| {
                iceberg_field_id(field).ok().flatten().is_some_and(|id| {
                    files
                        .iter()
                        .all(|file| file.nan_value_counts.get(&id) == Some(&0))
                })
            })
    }

    fn build_parquet_source(
        &self,
        session: &dyn Session,
        nan_free: bool,
        reader_factory: Arc<dyn ParquetFileReaderFactory>,
    ) -> Arc<dyn datafusion::datasource::physical_plan::FileSource> {
        let options = session.config().options().execution.parquet.clone();
        let parquet_options =
            crate::datasource::parquet::parquet_options(&self.arrow_schema, nan_free, options);
        let schema = TableSchema::builder(self.arrow_schema.clone());
        let schema = if self.file_column_name.is_some() {
            schema.with_virtual_columns(vec![parquet_row_position_field(&self.arrow_schema)])
        } else {
            schema
        };
        // Iceberg's file metrics bound every value of their files, though they are inexact
        // statistics (truncated strings, rows removed by deletes): files are pruned by them when
        // they are opened, by the dynamic filters of joins among other predicates. This goes with
        // the summaries of join keys in those filters, under the same option.
        Arc::new(
            ParquetSource::new(schema.build())
                .with_table_parquet_options(parquet_options)
                .with_parquet_file_reader_factory(reader_factory)
                .with_statistics_bounds(statistics_bounds(session)),
        )
    }

    fn build_merge_parquet_source(
        &self,
        session: &dyn Session,
        file_column_name: &str,
        reader_factory: Arc<dyn ParquetFileReaderFactory>,
    ) -> Arc<dyn datafusion::datasource::physical_plan::FileSource> {
        let parquet_options = crate::datasource::parquet::parquet_options(
            &self.arrow_schema,
            false,
            session.config().options().execution.parquet.clone(),
        );
        let table_schema = TableSchema::builder(self.arrow_schema.clone())
            .with_table_partition_cols(vec![
                Arc::new(Field::new(file_column_name, DataType::Utf8, false)),
                Arc::new(Field::new(
                    MERGE_PARTITION_SPEC_ID_COLUMN,
                    DataType::Int32,
                    false,
                )),
                Arc::new(Field::new(
                    MERGE_FILE_METADATA_COLUMN,
                    DataType::Utf8,
                    false,
                )),
            ])
            .with_virtual_columns(vec![parquet_row_position_field(&self.output_schema)])
            .build();
        Arc::new(
            ParquetSource::new(table_schema)
                .with_table_parquet_options(parquet_options)
                .with_parquet_file_reader_factory(reader_factory)
                .with_statistics_bounds(statistics_bounds(session)),
        )
    }

    fn expanded_projection(
        &self,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
    ) -> Option<Vec<usize>> {
        if let Some(used) = projection {
            let mut cols: Vec<usize> = used.clone();
            if let Some(expr) = conjunction(filters.iter().cloned()) {
                for c in expr.column_refs() {
                    if let Ok(idx) = self.arrow_schema.index_of(c.name.as_str())
                        && !cols.contains(&idx)
                    {
                        cols.push(idx);
                    }
                }
            }
            Some(cols)
        } else {
            None
        }
    }

    /// Aggregate table-level statistics from a list of Iceberg data files, for `columns`
    fn aggregate_statistics<'a>(
        &self,
        data_files: impl IntoIterator<Item = &'a DataFile>,
        columns: &StatisticsColumns,
    ) -> Statistics {
        let statistics = data_files
            .into_iter()
            .map(|file| self.create_file_statistics(file, columns))
            .collect::<Vec<_>>();
        lakeserve_common_datafusion::statistics::aggregate_statistics(
            &self.arrow_schema,
            &statistics,
        )
    }

    /// Create file statistics from Iceberg data file metadata, for `columns` of the table's
    /// schema; the others are unknown.
    fn create_file_statistics(
        &self,
        data_file: &DataFile,
        columns: &StatisticsColumns,
    ) -> Statistics {
        let num_rows = Precision::Exact(data_file.record_count() as usize);
        let total_byte_size = Precision::Exact(data_file.file_size_in_bytes() as usize);

        let column_statistics = self
            .arrow_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if !columns.contains(index) {
                    return ColumnStatistics::new_unknown();
                }
                if lakeserve_common_datafusion::uuid::is_uuid_field(field) {
                    return ColumnStatistics::new_unknown();
                }
                let Some(field_id) = iceberg_field_id(field).unwrap_or_default() else {
                    return ColumnStatistics::new_unknown();
                };

                if let Some(spec) = self
                    .partition_specs
                    .iter()
                    .find(|spec| spec.spec_id() == data_file.partition_spec_id)
                    && let Some(index) = spec.fields().iter().position(|partition| {
                        partition.source_id == field_id
                            && partition.transform == Transform::Identity
                    })
                    && let Some(value) = data_file.partition.get(index)
                    && let Some(source) = self.schema.field_by_id(field_id)
                {
                    let scalar = match value {
                        Some(value) => to_scalar(value, &source.field_type).ok(),
                        None => ScalarValue::try_new_null(field.data_type()).ok(),
                    };
                    if let Some(scalar) = scalar {
                        return ColumnStatistics {
                            null_count: Precision::Exact(if scalar.is_null() {
                                data_file.record_count() as usize
                            } else {
                                0
                            }),
                            min_value: if matches!(scalar, ScalarValue::Float32(Some(value)) if value.is_nan()) || matches!(scalar, ScalarValue::Float64(Some(value)) if value.is_nan()) { Precision::Absent } else { Precision::Exact(scalar.clone()) },
                            max_value: if matches!(scalar, ScalarValue::Float32(Some(value)) if value.is_nan()) || matches!(scalar, ScalarValue::Float64(Some(value)) if value.is_nan()) { Precision::Absent } else { Precision::Exact(scalar) },
                            ..ColumnStatistics::new_unknown()
                        };
                    }
                }

                let null_count = data_file
                    .null_value_counts()
                    .get(&field_id)
                    .map(|&count| Precision::Exact(count as usize))
                    .unwrap_or(Precision::Absent);

                let distinct_count = Precision::Absent;

                let min_value = data_file
                    .lower_bounds()
                    .get(&field_id)
                    .and_then(|datum| {
                        self.statistic_scalar(data_file, field_id, datum, field.data_type())
                    })
                    .map(Self::bound_precision)
                    .unwrap_or(Precision::Absent);

                let max_value = data_file
                    .upper_bounds()
                    .get(&field_id)
                    .and_then(|datum| {
                        self.statistic_scalar(data_file, field_id, datum, field.data_type())
                    })
                    .map(Self::bound_precision)
                    .unwrap_or(Precision::Absent);

                let byte_size = decoded_size_estimate(
                    field.data_type(),
                    data_file.record_count(),
                    data_file.column_sizes().get(&field_id).copied(),
                );

                ColumnStatistics {
                    null_count,
                    max_value,
                    min_value,
                    distinct_count,
                    sum_value: Precision::Absent,
                    byte_size,
                }
            })
            .collect();

        Statistics {
            num_rows,
            total_byte_size,
            column_statistics,
        }
    }

    /// The scan of `files` from their metadata alone, if every projected column of each holds
    /// one value or only nulls: the rows of files with few enough rows are materialized in one
    /// in-memory scan, and those of the others are generated as they are read.
    fn constant_projection_scan(
        &self,
        files: &[Arc<DataFile>],
        projection: Option<&Vec<usize>>,
        limit: Option<usize>,
        batch_size: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let projection = projection
            .cloned()
            .unwrap_or_else(|| (0..self.arrow_schema.fields().len()).collect());
        let mut constants = Vec::with_capacity(files.len());
        let columns = StatisticsColumns::of(self.arrow_schema.fields().len(), &projection);
        for file in files {
            let statistics = self.create_file_statistics(file, &columns);
            let Some(values) = projection
                .iter()
                .map(|index| {
                    let column = &statistics.column_statistics[*index];
                    if column.null_count == Precision::Exact(file.record_count as usize) {
                        return ScalarValue::try_new_null(
                            self.arrow_schema.field(*index).data_type(),
                        )
                        .ok();
                    }
                    if column.null_count == Precision::Exact(0)
                        && let (Precision::Exact(lower), Precision::Exact(upper)) =
                            (&column.min_value, &column.max_value)
                        && lower == upper
                    {
                        return Some(lower.clone());
                    }
                    None
                })
                .collect::<Option<Vec<_>>>()
            else {
                return Ok(None);
            };
            let Ok(rows) = usize::try_from(file.record_count) else {
                return Ok(None);
            };
            constants.push((values, rows));
        }
        constants.sort_by(|(left, _), (right, _)| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut budget = CONSTANT_ROWS_IN_MEMORY;
        let (materialized, generated): (Vec<_>, Vec<_>) =
            constants.into_iter().partition(|(_, rows)| {
                let fits = *rows <= budget;
                if fits {
                    budget -= rows;
                }
                fits
            });
        let mut scans = Vec::with_capacity(generated.len() + 1);
        let mut distinct = Vec::with_capacity(generated.len() + 1);
        if !materialized.is_empty() {
            scans.push(self.materialized_constant_scan(&projection, &materialized, batch_size)?);
            let mut once = materialized
                .iter()
                .map(|(values, _)| (values.clone(), 1))
                .collect::<Vec<_>>();
            once.dedup_by(|(right, _), (left, _)| right == left);
            distinct.push(self.materialized_constant_scan(&projection, &once, batch_size)?);
        }
        for (values, rows) in generated {
            distinct.push(self.constant_rows(
                &projection,
                values.clone(),
                Arc::new(PlaceholderRowExec::new(Arc::new(ArrowSchema::empty()))),
            )?);
            scans.push(self.generated_constant_scan(&projection, values, rows)?);
        }
        let union = |mut scans: Vec<Arc<dyn ExecutionPlan>>| match scans.len() {
            1 => Ok(scans.remove(0)),
            _ => UnionExec::try_new(scans),
        };
        if scans.is_empty() {
            return Ok(None);
        }
        let scan = union(scans)?;
        Ok(Some(Arc::new(match limit {
            Some(limit) => {
                IcebergMetadataScanExec::new(Arc::new(GlobalLimitExec::new(scan, 0, Some(limit))))
            }
            None => IcebergMetadataScanExec::new(scan).with_distinct(union(distinct)?),
        })))
    }

    /// `rows` rows of `values`, the constants of `projection`, generated as they are read.
    fn generated_constant_scan(
        &self,
        projection: &[usize],
        values: Vec<ScalarValue>,
        rows: usize,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok(end) = i64::try_from(rows) else {
            return plan_err!("{rows} constant rows are too many to generate");
        };
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(lakeserve_physical_plan::range::RangeExec::try_new(
                lakeserve_logical_plan::range::Range {
                    start: 0,
                    end,
                    step: 1,
                },
                1,
                Arc::new(ArrowSchema::empty()),
                vec![],
            )?);
        self.constant_rows(projection, values, source)
    }

    /// The constants `values` of `projection` in each row of `source`, which has no columns.
    fn constant_rows(
        &self,
        projection: &[usize],
        values: Vec<ScalarValue>,
        source: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let expressions = projection
            .iter()
            .zip(values)
            .map(|(index, value)| {
                (
                    datafusion::physical_expr::expressions::lit(value),
                    self.arrow_schema.field(*index).name().clone(),
                )
            })
            .collect::<Vec<_>>();
        Ok(Arc::new(ProjectionExec::try_new(expressions, source)?))
    }

    /// The rows of `constants`, each the constants of `projection` and how many rows hold them,
    /// in one in-memory partition of batches of at most `batch_size` rows.
    fn materialized_constant_scan(
        &self,
        projection: &[usize],
        constants: &[(Vec<ScalarValue>, usize)],
        batch_size: usize,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let rows = constants.iter().map(|(_, rows)| rows).sum::<usize>();
        let arrays =
            (0..projection.len())
                .map(|column| {
                    ScalarValue::iter_to_array(constants.iter().flat_map(|(values, rows)| {
                        std::iter::repeat_n(values[column].clone(), *rows)
                    }))
                })
                .collect::<Result<Vec<_>>>()?;
        let schema = Arc::new(ArrowSchema::new(
            projection
                .iter()
                .zip(&arrays)
                .map(|(index, array)| {
                    Field::new(
                        self.arrow_schema.field(*index).name(),
                        array.data_type().clone(),
                        array.null_count() > 0,
                    )
                })
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&schema),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )?;
        let batch_size = batch_size.max(1);
        let batches = (0..rows)
            .step_by(batch_size)
            .map(|offset| batch.slice(offset, batch_size.min(rows - offset)))
            .collect::<Vec<_>>();
        Ok(MemorySourceConfig::try_new_exec(&[batches], schema, None)?)
    }

    fn bound_precision(value: ScalarValue) -> Precision<ScalarValue> {
        // Bounds from older files may be truncated regardless of the current metrics mode.
        if matches!(
            value.data_type(),
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
        ) {
            Precision::Inexact(value)
        } else {
            Precision::Exact(value)
        }
    }
}

/// Whether scans of the session prune the files they open by Iceberg's file metrics as bounds:
/// with `datafusion.optimizer.hash_join_key_summary_pushdown`, whose summaries of join keys
/// those bounds are tested against.
fn statistics_bounds(session: &dyn Session) -> bool {
    session
        .config()
        .options()
        .optimizer
        .hash_join_key_summary_pushdown
}

impl IcebergScan {
    pub fn schema(&self) -> Arc<ArrowSchema> {
        self.output_schema.clone()
    }

    pub(crate) async fn create_physical_plan(
        &self,
        session: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
        prepared: Option<Arc<IcebergScanPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("Starting scan for table: {}", self.table_uri);

        let Some(_snapshot) = self.snapshot.as_ref() else {
            return Ok(Arc::new(EmptyExec::new(
                self.projected_arrow_schema(projection)?,
            )));
        };

        if self.file_column_name.is_some() || self.row_index_column_name.is_some() {
            return self
                .scan_with_merge_metadata(session, projection, filters, limit)
                .await;
        }

        if self.scans_metadata_as_data() {
            return self
                .scan_metadata_as_data(session, projection, filters, limit)
                .await;
        }

        let table_url = parse_table_uri(&self.table_uri)?;
        let store_ctx = StoreContext::new(
            get_object_store_from_session(session, &table_url)?,
            &table_url,
        )?;
        let filtered_limit = limit.is_some() && !filters.is_empty();
        // A query whose scan asks what another's asked of the snapshot takes the files it
        // planned.
        let reuse = FilesReuse::of(self, session, projection, filters, limit);
        if let Some(planned) = reuse.as_ref().and_then(|reuse| reuse.take(filters)) {
            return self
                .scan_planned_files(
                    session,
                    &store_ctx,
                    &planned,
                    projection,
                    limit,
                    filtered_limit,
                )
                .await;
        }
        let start = std::time::Instant::now();
        // Planning the files costs what follows, and the selection that a rewrite made earlier.
        let (planned, selected_earlier) = match prepared {
            Some(planned) if planned.matches(filters, limit) => {
                let cost = planned.cost;
                (planned, cost)
            }
            _ => (
                Arc::new(self.plan_files(session, filters, limit).await?),
                std::time::Duration::ZERO,
            ),
        };
        if planned.tasks.is_empty() {
            return Ok(Arc::new(EmptyExec::new(
                self.projected_arrow_schema(projection)?,
            )));
        }
        let residual_filters = planned.residual_filters();
        let (_, pushdown_filters) = self.separate_filters(&residual_filters);
        // Position deletes are row selections of the scan that reads the files without deletes;
        // equality deletes need the rows of their files, which scans of their own read.
        let (scanned, equality): (Vec<_>, Vec<_>) = planned
            .tasks
            .iter()
            .partition(|task| task.deletes.equality.is_empty());
        if equality.is_empty() {
            // The planned files of the scan of all of the snapshot's files, of which this scan
            // reads those it selects as that scan reads them.
            let derived = reuse
                .as_ref()
                .filter(|_| residual_filters.is_empty() && limit.is_none())
                .and_then(FilesReuse::all)
                .and_then(|all| {
                    let partitions = session.config().target_partitions();
                    self.derive_planned_files(
                        &all, &store_ctx, &scanned, projection, filters, partitions,
                    )
                });
            let verifies = reuse.as_ref().is_some_and(FilesReuse::verifies);
            let planned = match derived.as_ref().filter(|_| !verifies) {
                Some(derived) => {
                    // A scan of constants reads none of the files, as planning them finds.
                    let data_files: Vec<Arc<DataFile>> = scanned
                        .iter()
                        .map(|task| Arc::clone(&task.data_file))
                        .collect();
                    if !self.input_file_metadata_required
                        && let Some(scan) = self.constant_projection_scan(
                            &data_files,
                            projection,
                            limit,
                            session.config().batch_size(),
                        )?
                    {
                        return Ok(scan);
                    }
                    Arc::clone(derived)
                }
                None => match self.plan_scanned_files(
                    session,
                    &store_ctx,
                    &scanned,
                    projection,
                    filters,
                    &residual_filters,
                    &pushdown_filters,
                    limit,
                )? {
                    ScannedFiles::Constant(scan) => return Ok(scan),
                    ScannedFiles::Planned(planned) => planned,
                },
            };
            let mut planned = planned;
            let scan = self
                .scan_planned_files(
                    session,
                    &store_ctx,
                    &planned,
                    projection,
                    limit,
                    filtered_limit,
                )
                .await?;
            // A session that verifies plans the files that it derives again, and fails if they
            // differ.
            if verifies
                && let Some(derived) = &derived
                && !(derived.plans_as(&planned) && derived.statistics == planned.statistics)
            {
                return plan_err!(
                    "the files taken of a scan of all of the snapshot's files differ from those \
                     planned again; set lakeserve.reuse.enabled = false to plan every scan's files"
                );
            }
            // Kept once planned whole: as one scan reads the files, if planning found it, in
            // place of the files it planned them from.
            if let Some(reuse) = &reuse {
                if let Some(planned) = Arc::get_mut(&mut planned) {
                    planned.keep_layout_only();
                }
                reuse.keep(&planned, selected_earlier + start.elapsed())?;
            }
            return Ok(scan);
        }
        let target = self.projected_arrow_schema(projection)?;
        let mut branches = Vec::with_capacity(2);
        if !scanned.is_empty() {
            let plan = self
                .scan_data_files(
                    session,
                    &store_ctx,
                    &scanned,
                    projection,
                    &residual_filters,
                    &pushdown_filters,
                    limit,
                    filtered_limit,
                )
                .await?;
            branches.push(self.project_scan_schema(plan, &target)?);
        }
        let plan = self
            .scan_with_equality_deletes(session, &store_ctx, &equality)
            .await?;
        let plan =
            self.filter_project_limit(session, plan, projection, &pushdown_filters, limit)?;
        branches.push(self.project_scan_schema(plan, &target)?);
        let plan = UnionExec::try_new(branches)?;
        Ok(match limit {
            Some(limit) => global_limit(plan, limit),
            None => plan,
        })
    }

    /// The planned files of `tasks`, which select some of `all`'s files with `filters` that
    /// their selection answers whole, without a limit: of the files that `all`, the planned files
    /// of the scan of all of the snapshot's files with the same projection, keeps as one scan
    /// reads them, those of `tasks`, in `partitions` groups as planning groups them. A file is
    /// planned alike whichever of the snapshot's files a scan selects, as planning from footers
    /// alone is repeatable: the scan's statistics columns are those of `all`, it probes no Bloom
    /// filter, samples no column and reads no page index. `None` if a file of `tasks` has deletes
    /// or is not one of `all`'s files once.
    fn derive_planned_files(
        &self,
        all: &PlannedFiles,
        store_ctx: &StoreContext,
        tasks: &[&IcebergFileScanTask],
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        partitions: usize,
    ) -> Option<Arc<PlannedFiles>> {
        let mut files = Vec::with_capacity(tasks.len());
        for task in tasks {
            if !task.deletes.is_empty() {
                return None;
            }
            let file = all.file_named(task.data_file.file_path(), |raw| {
                store_ctx.resolve_to_absolute_path(raw).ok()
            })?;
            files.push(file.clone());
        }
        let data_files: Vec<Arc<DataFile>> = tasks
            .iter()
            .map(|task| Arc::clone(&task.data_file))
            .collect();
        // The scan's statistics, aggregated as planning aggregates them: of the files' own, whose
        // columns the planned files hold inexact.
        let statistics_columns = match self.expanded_projection(projection, &[]) {
            Some(columns) => StatisticsColumns::of(self.arrow_schema.fields().len(), &columns),
            None => StatisticsColumns::All,
        };
        let file_statistics = data_files
            .iter()
            .map(|file| self.create_file_statistics(file, &statistics_columns))
            .collect::<Vec<_>>();
        let mut statistics = lakeserve_common_datafusion::statistics::aggregate_statistics(
            &self.arrow_schema,
            &file_statistics,
        );
        statistics.column_statistics = statistics
            .column_statistics
            .into_iter()
            .map(ColumnStatistics::to_inexact)
            .collect();
        let planned = PlannedFiles {
            filters: filters.to_vec(),
            residual_filters: vec![],
            pushdown_filters: vec![],
            nan_free: self.nan_free(&data_files),
            files: vec![],
            deletes: vec![],
            statistics,
            layout: std::sync::OnceLock::new(),
            by_path: std::sync::OnceLock::new(),
        };
        planned.keep_layout(partitions, Self::create_file_groups(files, partitions));
        Some(Arc::new(planned))
    }

    /// The scan of the files of `tasks`, which have no equality deletes: one Parquet scan with
    /// the filters, the projection and the limit above it, which leaves out the rows that the
    /// files' position deletes delete.
    #[expect(clippy::too_many_arguments)]
    async fn scan_data_files(
        &self,
        session: &dyn Session,
        store_ctx: &StoreContext,
        tasks: &[&IcebergFileScanTask],
        projection: Option<&Vec<usize>>,
        residual_filters: &[Expr],
        pushdown_filters: &[Expr],
        limit: Option<usize>,
        filtered_limit: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match self.plan_scanned_files(
            session,
            store_ctx,
            tasks,
            projection,
            &[],
            residual_filters,
            pushdown_filters,
            limit,
        )? {
            ScannedFiles::Constant(scan) => Ok(scan),
            ScannedFiles::Planned(planned) => {
                self.scan_planned_files(
                    session,
                    store_ctx,
                    &planned,
                    projection,
                    limit,
                    filtered_limit,
                )
                .await
            }
        }
    }

    /// Plans the files of `tasks`, which have no equality deletes, from their manifest entries:
    /// the scan's statistics, and each file with its statistics, bounds, partition defaults and
    /// buckets. Unless every projected column of every file holds one value, which the scan
    /// then reads from metadata alone.
    #[expect(clippy::too_many_arguments)]
    fn plan_scanned_files(
        &self,
        session: &dyn Session,
        store_ctx: &StoreContext,
        tasks: &[&IcebergFileScanTask],
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        residual_filters: &[Expr],
        pushdown_filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<ScannedFiles> {
        let data_files: Vec<Arc<DataFile>> = tasks
            .iter()
            .map(|task| Arc::clone(&task.data_file))
            .collect();
        let has_deletes = tasks.iter().any(|task| !task.deletes.is_empty());
        if !self.input_file_metadata_required
            && pushdown_filters.is_empty()
            && !has_deletes
            && let Some(scan) = self.constant_projection_scan(
                &data_files,
                projection,
                limit,
                session.config().batch_size(),
            )?
        {
            return Ok(ScannedFiles::Constant(scan));
        }
        // Statistics of the columns the scan reads or filters on: building them for every
        // column of a wide table costs more than the rest of planning.
        let statistics_columns = match self.expanded_projection(projection, residual_filters) {
            Some(columns) => StatisticsColumns::of(self.arrow_schema.fields().len(), &columns),
            None => StatisticsColumns::All,
        };
        let file_statistics = data_files
            .iter()
            .map(|file| self.create_file_statistics(file, &statistics_columns))
            .collect::<Vec<_>>();
        let mut statistics = lakeserve_common_datafusion::statistics::aggregate_statistics(
            &self.arrow_schema,
            &file_statistics,
        );
        statistics.column_statistics = statistics
            .column_statistics
            .into_iter()
            .map(ColumnStatistics::to_inexact)
            .collect();
        if has_deletes {
            statistics.num_rows = statistics.num_rows.to_inexact();
        }
        let parquet = &session.config_options().execution.parquet;
        let index_hint = !pushdown_filters.is_empty()
            && parquet.enable_page_index
            && parquet.metadata_size_hint.is_some();
        let mut files = self.partitioned_files(
            store_ctx,
            data_files.iter().map(Arc::as_ref).zip(file_statistics),
        )?;
        for (file, data) in files.iter_mut().zip(&data_files) {
            file.extensions.insert(self.file_buckets(data));
            if index_hint {
                file.metadata_size_hint = data.parquet_index_hint();
            }
        }
        let deletes = tasks
            .iter()
            .enumerate()
            .filter(|(_, task)| !task.deletes.positional.is_empty())
            .map(|(index, task)| {
                let delete_files = task
                    .deletes
                    .positional
                    .iter()
                    .map(|delete| PositionDeleteFile::try_from(&delete.data_file))
                    .collect::<Result<Vec<_>>>()?;
                Ok(FileDeletes {
                    index,
                    data_file_path: task.data_file.file_path().to_string(),
                    delete_files,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ScannedFiles::Planned(Arc::new(PlannedFiles {
            filters: filters.to_vec(),
            residual_filters: residual_filters.to_vec(),
            pushdown_filters: pushdown_filters.to_vec(),
            nan_free: self.nan_free(&data_files),
            files,
            deletes,
            statistics,
            layout: std::sync::OnceLock::new(),
            by_path: std::sync::OnceLock::new(),
        })))
    }

    /// The scan of the files `planned`: one Parquet scan with the filters, the projection and
    /// the limit above it. Planning attaches to the files what this query reads of the
    /// session (the deletes' reader, the frequent values, the counts of column groups), reads
    /// their footers, probes their Bloom filters and samples columns.
    async fn scan_planned_files(
        &self,
        session: &dyn Session,
        store_ctx: &StoreContext,
        planned: &PlannedFiles,
        projection: Option<&Vec<usize>>,
        limit: Option<usize>,
        filtered_limit: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let residual_filters = planned.residual_filters.as_slice();
        let pushdown_filters = planned.pushdown_filters.as_slice();
        let object_store_url = self.object_store_url()?;
        let reader_factory = self.reader_factory(session, &object_store_url)?;
        let partitions = session.config().target_partitions();
        // The files as one scan read them for an earlier query of this session's partitions,
        // planned from their footers alone: planned again, they would be planned alike.
        let layout = planned.layout();
        // The frequent values of the filtered columns come from the table's statistics files, which
        // are read beside the footers that planning the scan reads: filter estimates take them
        // from the planned scan's files.
        let frequencies = async {
            let cache = self.metadata_cache(session).ok()?;
            self.value_frequencies(residual_filters, &cache, store_ctx)
                .await
        };
        let file_groups = match layout {
            Some(kept) => {
                // Grouped for another session's partitions, the files are grouped again: planning
                // a file does not depend on its group.
                let groups = if kept.partitions == partitions {
                    kept.groups.clone()
                } else {
                    let files = kept.groups.iter().flat_map(FileGroup::iter).cloned();
                    Self::create_file_groups(files.collect(), partitions)
                };
                // The counts of groups of columns, which the files share with those of earlier
                // queries, note what this query's estimates want.
                if let Some(column_groups) = groups
                    .iter()
                    .flat_map(FileGroup::iter)
                    .next()
                    .and_then(|file| file.extensions.get::<ColumnGroupStatistics>())
                {
                    column_groups.begin_scan();
                }
                groups
            }
            None => {
                let mut partitioned_files = planned.files.clone();
                if let Some(groups) = self.column_group_statistics(session.config().options()) {
                    for file in &mut partitioned_files {
                        file.extensions.insert_arc(Arc::clone(&groups));
                    }
                }
                if !planned.deletes.is_empty() {
                    self.select_live_rows(session, &planned.deletes, &mut partitioned_files)?;
                }
                Self::create_file_groups(partitioned_files, partitions)
            }
        };
        // The table's statistics files count distinct values of its snapshots, and may be
        // listed after the files were planned.
        let mut statistics = planned.statistics.clone();
        self.apply_distinct_counts(&mut statistics);
        let parquet_source = self.build_parquet_source(session, planned.nan_free, reader_factory);
        let file_scan_config = FileScanConfigBuilder::new(object_store_url, parquet_source)
            .with_file_groups(file_groups)
            .with_statistics(statistics)
            .with_projection_indices(self.expanded_projection(projection, pushdown_filters))?
            .with_limit(if pushdown_filters.is_empty() {
                limit
            } else {
                None
            })
            .with_expr_adapter(Some(iceberg_schema_evolution_adapter()))
            .build();
        // The filters reach the scan's source later, through filter pushdown; planning
        // takes them now to rule files out by their Bloom filters. Best effort.
        let planning_predicate = conjunction(pushdown_filters.to_vec()).and_then(|predicate| {
            let schema = file_scan_config
                .file_schema()
                .as_ref()
                .clone()
                .to_dfschema()
                .ok()?;
            simplify_expr(session, &schema, predicate).ok()
        });
        // Planning samples the columns that conjuncts of any filter test by patterns or
        // functions, for their estimates.
        let sampled = conjunction(residual_filters.to_vec())
            .and_then(|predicate| {
                let schema = file_scan_config.file_schema();
                let predicate = simplify_expr(
                    session,
                    &schema.as_ref().clone().to_dfschema().ok()?,
                    predicate,
                )
                .ok()?;
                Some(sampled_columns(&predicate, schema))
            })
            .unwrap_or_default();
        let workload = self
            .bloom_workload_table
            .filter(|_| !self.is_scoped())
            .map(|id| (id, &self.schema));
        let plan = async {
            if layout.is_some() {
                // Kept only of planning that probed no Bloom filter, which the same filters and
                // options never do: the lookup is noted, as planning would note it.
                let probes = file_scan_config
                    .file_source
                    .downcast_ref::<ParquetSource>()
                    .is_some_and(|parquet| {
                        observe_lookup(
                            planning_predicate.clone(),
                            parquet,
                            file_scan_config.file_schema(),
                            workload,
                        )
                    });
                debug_assert!(!probes, "a kept layout of a scan that probes Bloom filters");
                let scan: Arc<dyn ExecutionPlan> =
                    datafusion::datasource::source::DataSourceExec::from_data_source(
                        file_scan_config,
                    );
                return Ok(scan);
            }
            let (plan, repeatable) = create_data_scan(
                session,
                file_scan_config,
                planning_predicate,
                sampled,
                workload,
                // A file planning leaves to its scan keeps its identity partitions' defaults, which
                // would read each partition's files in a scan of their own.
                filtered_limit && !self.has_identity_partitions(),
            )
            .await?;
            // One scan of files planned from their footers alone reads them alike every time.
            if repeatable
                && layout.is_none()
                && let Some((config, _)) = lakeserve_common_datafusion::scan::parquet_scan(&plan)
            {
                planned.keep_layout(partitions, config.file_groups.clone());
            }
            Ok::<_, datafusion::common::DataFusionError>(plan)
        };
        let (frequencies, plan) = futures::join!(frequencies, plan);
        let mut plan = plan?;
        if let Some(frequencies) = frequencies {
            plan = with_file_extension(plan, &frequencies)?;
        }
        if let Some(predicate) = conjunction(pushdown_filters.to_vec()) {
            let schema = plan.schema().to_dfschema()?;
            let predicate = simplify_expr(session, &schema, predicate)?;
            plan = Arc::new(FilterExec::try_new(predicate, plan)?);
        }
        if let Some(projection) = projection {
            let target = self.projected_arrow_schema(Some(projection))?;
            plan = self.project_scan_schema(plan, &target)?;
        }
        if let Some(limit) = limit {
            plan = global_limit(plan, limit);
        }
        Ok(plan)
    }

    /// Attaches to the files of `deletes` their position deletes: they choose the file's rows
    /// when a scan opens it, so the file's statistics no longer count its rows exactly.
    fn select_live_rows(
        &self,
        session: &dyn Session,
        deletes: &[FileDeletes],
        files: &mut [PartitionedFile],
    ) -> Result<()> {
        let reader = PositionDeleteReader::try_new(
            session.runtime_env().as_ref(),
            session.config(),
            &self.table_uri,
        )?;
        for deletes in deletes {
            let file = &mut files[deletes.index];
            if let Some(statistics) = file.statistics.take() {
                let mut statistics = Arc::unwrap_or_clone(statistics);
                statistics.num_rows = statistics.num_rows.to_inexact();
                file.statistics = Some(Arc::new(statistics));
            }
            file.extensions.insert(
                PositionDeletes::new(
                    reader.clone(),
                    deletes.data_file_path.clone(),
                    deletes.delete_files.clone(),
                )
                .into_extension(),
            );
        }
        Ok(())
    }

    /// The scan of the files of `tasks`, which have equality deletes: each file as a scan of its
    /// own that applies its deletes.
    async fn scan_with_equality_deletes(
        &self,
        session: &dyn Session,
        store_ctx: &StoreContext,
        tasks: &[&IcebergFileScanTask],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let object_store_url = self.object_store_url()?;
        let reader_factory = self.reader_factory(session, &object_store_url)?;
        let mut branches: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(tasks.len());
        for task in tasks {
            let delete_scan = self.equality_scan(&task.deletes.equality)?;
            let partitioned = delete_scan.create_partitioned_files(
                store_ctx,
                vec![task.data_file.clone()],
                &StatisticsColumns::All,
            )?;
            let parquet_source =
                delete_scan.build_parquet_source(session, false, Arc::clone(&reader_factory));
            let file_scan_config =
                FileScanConfigBuilder::new(object_store_url.clone(), parquet_source)
                    .with_file_groups(vec![FileGroup::from(partitioned)])
                    // Position deletes require the original file order and absolute offsets.
                    .with_output_partitioning(Some(Partitioning::UnknownPartitioning(1)))
                    .with_preserve_order(true)
                    .with_expr_adapter(Some(iceberg_schema_evolution_adapter()))
                    .build();
            let data_scan = create_data_scan(session, file_scan_config, None, vec![], None, false)
                .await?
                .0;
            let apply: Arc<dyn ExecutionPlan> = Arc::new(IcebergDeleteApplyExec::new(
                data_scan,
                task.data_file.file_path().to_string(),
                task.deletes.positional.clone(),
                task.deletes.equality.clone(),
                self.table_uri.clone(),
                delete_scan.schema.clone(),
            ));
            branches.push(self.project_scan_schema(apply, &self.arrow_schema)?);
        }
        UnionExec::try_new(branches)
    }

    /// `plan`, which reads every column of the table, with `filters`, the projection and the
    /// limit above it: below them, equality deletes apply to whole files read in order.
    fn filter_project_limit(
        &self,
        session: &dyn Session,
        mut plan: Arc<dyn ExecutionPlan>,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if let Some(predicate) = conjunction(filters.to_vec()) {
            let schema = Arc::clone(&self.arrow_schema).to_dfschema()?;
            let predicate = simplify_expr(session, &schema, predicate)?;
            plan = Arc::new(FilterExec::try_new(predicate, plan)?);
        }
        if let Some(projection) = projection {
            let exprs = projection
                .iter()
                .map(|&index| {
                    let field = self.arrow_schema.field(index);
                    let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), index));
                    (column, field.name().to_string())
                })
                .collect::<Vec<_>>();
            plan = Arc::new(ProjectionExec::try_new(exprs, plan)?);
        }
        if let Some(limit) = limit {
            plan = global_limit(plan, limit);
        }
        Ok(plan)
    }

    /// Whether the scan reads metadata as data from the manifests as they stream. The stream
    /// carries no partition tuples, so a table with identity partitions, whose missing columns
    /// may need their constants, takes the manifest-aware scan.
    fn scans_metadata_as_data(&self) -> bool {
        // A sampled scan plans its files up front, where the sample chooses them.
        self.metadata_as_data_read && self.file_sample.is_none() && !self.has_identity_partitions()
    }

    /// Whether a partition spec of the table has an identity field.
    fn has_identity_partitions(&self) -> bool {
        self.partition_specs.iter().any(|spec| {
            spec.fields()
                .iter()
                .any(|field| field.transform == Transform::Identity)
        })
    }

    /// The reader factory of the table's Parquet files in the store at `url`.
    fn reader_factory(
        &self,
        session: &dyn Session,
        url: &ObjectStoreUrl,
    ) -> Result<Arc<dyn ParquetFileReaderFactory>> {
        if self.is_scoped() || crate::scoped::is_scoped_url(url.as_str()) {
            // What a read with credentials of its own reads stays out of the shared caches.
            return Ok(uncached_parquet_reader_factory(
                session.config(),
                session.runtime_env().object_store(url)?,
            ));
        }
        Ok(parquet_reader_factory(
            session.config(),
            url,
            session.runtime_env().object_store(url)?,
            &session.runtime_env().cache_manager,
        ))
    }

    pub fn supports_filters_pushdown(
        &self,
        filter: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        if self.file_column_name.is_some() || self.row_index_column_name.is_some() {
            return Ok(vec![TableProviderFilterPushDown::Unsupported; filter.len()]);
        }
        if self.scans_metadata_as_data() {
            return Ok(vec![TableProviderFilterPushDown::Inexact; filter.len()]);
        }
        Ok(filter
            .iter()
            .map(|e| self.classify_pushdown_for_expr(e))
            .collect())
    }
}

impl IcebergScan {
    async fn scan_with_merge_metadata(
        &self,
        session: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("Starting merge-metadata scan for table: {}", self.table_uri);

        let Some(_snapshot) = self.snapshot.as_ref() else {
            return Ok(Arc::new(EmptyExec::new(
                self.projected_arrow_schema(projection)?,
            )));
        };

        let table_url = parse_table_uri(&self.table_uri)?;
        let base_store = get_object_store_from_session(session, &table_url)?;
        let store_ctx = StoreContext::new(base_store.clone(), &table_url)?;

        let planned = self.plan_files(session, filters, limit).await?;
        let (_, parquet_pushdown_filters) = self.separate_filters(filters);
        if planned.tasks.is_empty() {
            return Ok(Arc::new(EmptyExec::new(
                self.projected_arrow_schema(projection)?,
            )));
        }
        let object_store_url = self.object_store_url()?;
        let file_column_name = self.file_column_name.as_ref().ok_or_else(|| {
            datafusion::common::DataFusionError::Internal(
                "Iceberg merge metadata scan requires a file column".to_string(),
            )
        })?;
        let mut clean_files = Vec::new();
        let mut file_lineage = HashMap::new();
        let mut dirty_units = Vec::new();

        for task in planned.tasks {
            let data_file = task.data_file;
            let sequence_number = task.data_sequence_number;
            let matched = task.deletes;
            if matched.is_empty() {
                if self.has_row_lineage() {
                    file_lineage.insert(
                        data_file.file_path.clone(),
                        crate::row_lineage::RowLineage {
                            first_row_id: data_file.first_row_id,
                            data_sequence_number: sequence_number,
                        },
                    );
                }
                clean_files.push(data_file);
            } else {
                dirty_units.push((
                    data_file,
                    sequence_number,
                    matched.positional,
                    matched.equality,
                ));
            }
        }

        let reader_factory = self.reader_factory(session, &object_store_url)?;
        let mut branches: Vec<Arc<dyn ExecutionPlan>> =
            Vec::with_capacity(dirty_units.len() + usize::from(!clean_files.is_empty()));

        if !clean_files.is_empty() {
            let partitioned_files = self.create_merge_partitioned_files(&store_ctx, clean_files)?;
            // A group for each file (its path is the first partition value), in the order of the
            // partition values, so that the groups are ranges of them.
            let file_count = partitioned_files.len();
            let (file_groups, split_points) = FileGroup::new(partitioned_files)
                .group_by_partition_values_with_split_points(file_count);
            let mut delete_scan = self.clone();
            if self.has_row_lineage() {
                delete_scan.arrow_schema = Arc::new(crate::row_lineage::append_lineage_fields(
                    &self.arrow_schema,
                )?);
            }
            let parquet_source = delete_scan.build_merge_parquet_source(
                session,
                file_column_name.as_str(),
                Arc::clone(&reader_factory),
            );
            let output_partitioning = output_range_partitioning_from_split_points(
                parquet_source.table_schema().table_schema(),
                parquet_source.table_schema().table_partition_cols(),
                split_points,
            )?
            .unwrap_or_else(|| Partitioning::UnknownPartitioning(file_groups.len()));
            let file_scan_config =
                FileScanConfigBuilder::new(object_store_url.clone(), parquet_source)
                    .with_file_groups(file_groups)
                    // Keep whole files together for delete routing and per-file metadata.
                    // These flags also make create_data_scan skip eager footer reads, which
                    // fail on missing or inaccessible files before the planner can discard this
                    // scan for a metadata-only delete. Keep them: a metadata-only delete must
                    // succeed when data files are unavailable.
                    .with_output_partitioning(Some(output_partitioning))
                    .with_preserve_order(true)
                    .with_expr_adapter(Some(iceberg_schema_evolution_adapter()))
                    .build();
            let data_scan = create_data_scan(session, file_scan_config, None, vec![], None, false)
                .await?
                .0;
            branches.push(Arc::new(
                IcebergMergeMetadataExec::try_new_partitioned_files(
                    data_scan,
                    file_column_name.clone(),
                    self.row_index_column_name.clone(),
                    file_lineage,
                )?,
            ));
        }

        for (df, sequence_number, positional_deletes, equality_deletes) in dirty_units {
            let mut delete_scan = self.equality_scan(&equality_deletes)?;
            let row_lineage = self
                .has_row_lineage()
                .then_some(crate::row_lineage::RowLineage {
                    first_row_id: df.first_row_id,
                    data_sequence_number: sequence_number,
                });
            if row_lineage.is_some() {
                delete_scan.arrow_schema = Arc::new(crate::row_lineage::append_lineage_fields(
                    &delete_scan.arrow_schema,
                )?);
            }
            let partitioned = delete_scan.create_partitioned_files(
                &store_ctx,
                vec![df.clone()],
                &StatisticsColumns::All,
            )?;
            let parquet_source =
                delete_scan.build_parquet_source(session, false, Arc::clone(&reader_factory));
            let file_scan_config =
                FileScanConfigBuilder::new(object_store_url.clone(), parquet_source)
                    .with_file_groups(vec![FileGroup::from(partitioned)])
                    // Preserve file order and absolute row positions for existing deletes and
                    // MERGE.
                    // These flags also make create_data_scan skip eager footer reads, which
                    // fail on missing or inaccessible files before the planner can discard this
                    // scan for a metadata-only delete. Keep them: a metadata-only delete must
                    // succeed when data files are unavailable.
                    .with_output_partitioning(Some(Partitioning::UnknownPartitioning(1)))
                    .with_preserve_order(true)
                    .with_expr_adapter(Some(iceberg_schema_evolution_adapter()))
                    .build();
            let data_scan: Arc<dyn ExecutionPlan> =
                create_data_scan(session, file_scan_config, None, vec![], None, false)
                    .await?
                    .0;
            let with_metadata: Arc<dyn ExecutionPlan> =
                Arc::new(IcebergMergeMetadataExec::try_new(
                    data_scan,
                    df.file_path.clone(),
                    df.partition_spec_id,
                    RowLevelFileMetadata::encode(
                        &df,
                        self.replaced_deletes_snapshot(),
                        &self.replaced_deletes(&df, &positional_deletes),
                    )?,
                    self.file_column_name.clone(),
                    self.row_index_column_name.clone(),
                    row_lineage,
                )?);

            let apply: Arc<dyn ExecutionPlan> = Arc::new(IcebergDeleteApplyExec::new(
                with_metadata,
                df.file_path.clone(),
                positional_deletes,
                equality_deletes,
                self.table_uri.clone(),
                delete_scan.schema.clone(),
            ));
            branches.push(self.project_scan_schema(apply, &self.output_schema)?);
        }

        let unioned: Arc<dyn ExecutionPlan> = if branches.len() == 1 {
            branches.into_iter().next().ok_or_else(|| {
                datafusion::common::DataFusionError::Internal(
                    "unreachable: branches.len() == 1 but next() returned None".to_string(),
                )
            })?
        } else {
            UnionExec::try_new(branches)?
        };

        let after_filter: Arc<dyn ExecutionPlan> = if !parquet_pushdown_filters.is_empty() {
            let df_schema = self.output_schema.clone().to_dfschema()?;
            let pushdown_expr = conjunction(parquet_pushdown_filters.clone()).ok_or_else(|| {
                datafusion::common::DataFusionError::Internal(
                    "conjunction over non-empty filters returned None".to_string(),
                )
            })?;
            let simplified = simplify_expr(session, &df_schema, pushdown_expr)?;
            Arc::new(FilterExec::try_new(simplified, unioned)?)
        } else {
            unioned
        };

        let after_projection: Arc<dyn ExecutionPlan> = if let Some(proj) = projection {
            let projected_schema = self.output_schema.clone();
            let proj_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = proj
                .iter()
                .map(|&idx| {
                    let field = projected_schema.field(idx);
                    let col: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), idx));
                    (col, field.name().to_string())
                })
                .collect();
            Arc::new(ProjectionExec::try_new(proj_exprs, after_filter)?)
        } else {
            after_filter
        };

        let final_plan: Arc<dyn ExecutionPlan> = if let Some(lim) = limit {
            Arc::new(GlobalLimitExec::new(after_projection, 0, Some(lim)))
        } else {
            after_projection
        };

        log::trace!(
            "Built merge-metadata scan for snapshot {}",
            _snapshot.snapshot_id()
        );
        Ok(final_plan)
    }

    fn classify_pushdown_for_expr(&self, expr: &Expr) -> TableProviderFilterPushDown {
        // A higher-order function, such as `exists(arr, x -> ...)`, prunes nothing; above the
        // scan it reads its column from the scan's output.
        let higher_order = expr
            .exists(|e| Ok(matches!(e, Expr::HigherOrderFunction(_) | Expr::Lambda(_))))
            .unwrap_or(true);
        if higher_order {
            return TableProviderFilterPushDown::Unsupported;
        }
        if Predicate::new(&self.schema, expr).supported() {
            TableProviderFilterPushDown::Exact
        } else {
            TableProviderFilterPushDown::Inexact
        }
    }

    fn separate_filters(&self, filters: &[Expr]) -> (Vec<Expr>, Vec<Expr>) {
        (
            filters.to_vec(),
            filters
                .iter()
                .filter(|filter| {
                    self.classify_pushdown_for_expr(filter) == TableProviderFilterPushDown::Exact
                })
                .cloned()
                .collect(),
        )
    }

    /// The metadata-as-data scan, which defers reading the manifests to the physical plan.
    /// Rather than load file metadata on the coordinator, an `IcebergManifestScanExec` streams
    /// it through `IcebergDiscoveryExec`, which tags it, into `IcebergScanByDataFilesExec`,
    /// which opens each Parquet file as its metadata arrives:
    ///
    /// ```text
    /// IcebergScanByDataFilesExec   reads the rows of each file it is given
    ///   IcebergDiscoveryExec       adds the `partition_scan` flag
    ///     IcebergManifestScanExec  reads the manifests into a stream of file metadata
    /// ```
    async fn scan_metadata_as_data(
        &self,
        session: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!(
            "Using metadata-as-data scan path for table: {}",
            self.table_uri
        );

        let table_url = parse_table_uri(&self.table_uri)?;
        let base_store = get_object_store_from_session(session, &table_url)?;
        let store_ctx = StoreContext::new(base_store, &table_url)?;
        let cache = self.metadata_cache(session)?;
        let snapshot_files = self.load_snapshot_files(&cache, &store_ctx).await?;
        if snapshot_files.has_delete_manifests() {
            let mut read_scan = self.clone();
            read_scan.metadata_as_data_read = false;
            return Box::pin(
                read_scan.create_physical_plan(session, projection, filters, limit, None),
            )
            .await;
        }

        let snapshot = self.snapshot.as_ref().ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(
                "Iceberg table has no current snapshot".to_string(),
            )
        })?;
        let manifest_scan: Arc<dyn ExecutionPlan> = Arc::new(IcebergManifestScanExec::new(
            self.table_uri.clone(),
            snapshot.clone(),
            ManifestPruning {
                groups: vec![],
                schemas: Arc::clone(&self.schema_history),
                predicate: Predicate::conjunction(&self.schema, filters),
                limit: limit.filter(|_| filters.is_empty()),
                floating_field_ids: self
                    .arrow_schema
                    .flattened_fields()
                    .iter()
                    .filter(|field| field.data_type().is_floating())
                    .map(|field| iceberg_field_id(field).ok().flatten())
                    .collect(),
                specs: self.partition_specs.clone(),
            }
            .assign_manifests(
                snapshot_files.manifest_list().entries(),
                session.config().target_partitions(),
            ),
        ));

        let discovery: Arc<dyn ExecutionPlan> = Arc::new(IcebergDiscoveryExec::new(
            manifest_scan,
            self.table_uri.clone(),
            snapshot.snapshot_id(),
            false, // full data file scan, not partition-only
        )?);

        let predicate = conjunction(filters.iter().cloned())
            .map(|predicate| {
                simplify_expr(
                    session,
                    &self.arrow_schema.clone().to_dfschema()?,
                    predicate,
                )
            })
            .transpose()?;
        let scan_exec: Arc<dyn ExecutionPlan> = Arc::new(
            crate::physical_plan::scan_by_data_files_exec::IcebergScanByDataFilesExec::new(
                discovery,
                self.table_uri.clone(),
                self.arrow_schema.clone(),
                projection.cloned(),
                predicate,
                if filters.is_empty() { limit } else { None },
            )?,
        );

        Ok(scan_exec)
    }
}

/// `plan` with `extension` attached to every file of its Parquet scans.
fn with_file_extension<T: Send + Sync + 'static>(
    plan: Arc<dyn ExecutionPlan>,
    extension: &Arc<T>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some((config, _)) = lakeserve_common_datafusion::scan::parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        let groups = config
            .file_groups
            .iter()
            .map(|group| {
                let files = group
                    .iter()
                    .map(|file| {
                        let mut file = file.clone();
                        file.extensions.insert_arc(Arc::clone(extension));
                        file
                    })
                    .collect();
                match group.file_statistics(None) {
                    Some(statistics) => {
                        FileGroup::new(files).with_statistics(Arc::new(statistics.clone()))
                    }
                    None => FileGroup::new(files),
                }
            })
            .collect::<Vec<_>>();
        let config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(groups)
            .build();
        Ok(Transformed::yes(
            datafusion::datasource::source::DataSourceExec::from_data_source(config),
        ))
    })
    .map(|transformed| transformed.data)
}

/// The identity partition defaults of the files of a scan, encoded once for each partition.
#[derive(Default)]
struct PartitionDefaultsMemo {
    hashes: std::hash::RandomState,
    /// The defaults of each partition seen, by its spec and values, under their hash.
    seen: HashMap<u64, Vec<SeenPartition>>,
}

/// A partition's spec ID and values, with its defaults.
type SeenPartition = (i32, Vec<Option<Literal>>, IdentityPartitionDefaults);

impl PartitionDefaultsMemo {
    fn of(
        &mut self,
        file: &DataFile,
        specs: &[PartitionSpec],
        schema: &Schema,
    ) -> Result<IdentityPartitionDefaults> {
        use std::hash::BuildHasher;
        // Float values that compare equal may differ (-0.0 and 0.0): each file encodes its own.
        if file.partition.iter().any(|value| {
            matches!(
                value,
                Some(Literal::Primitive(
                    PrimitiveLiteral::Float(_) | PrimitiveLiteral::Double(_)
                ))
            )
        }) {
            return IdentityPartitionDefaults::from_file(file, specs, schema);
        }
        let hash = self
            .hashes
            .hash_one((file.partition_spec_id, &file.partition));
        let bucket = self.seen.entry(hash).or_default();
        if let Some((_, _, defaults)) = bucket.iter().find(|(spec_id, partition, _)| {
            *spec_id == file.partition_spec_id && *partition == file.partition
        }) {
            return Ok(defaults.clone());
        }
        let defaults = IdentityPartitionDefaults::from_file(file, specs, schema)?;
        bucket.push((
            file.partition_spec_id,
            file.partition.clone(),
            defaults.clone(),
        ));
        Ok(defaults)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod delete_manifest_bench;
#[cfg(test)]
mod delete_manifest_tests;
#[cfg(test)]
mod manifest_scan_tests;
