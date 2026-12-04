//! The files relation of an Iceberg snapshot as a plan's input: [`IcebergListFilesExec`] lists
//! the live data files that a scan's filters may match, one row each, as their manifests arrive.
//! A scan reads them by [`super::read_files::IcebergReadFilesExec`], which starts on the first
//! files while later manifests are still being read.
//!
//! The rows carry what opening a file takes (its location, size and rows), the values of the
//! table's identity partitions, which the read takes from them rather than from the file, and the
//! bounds and null counts of the columns that the read prunes files by, typed as the read's
//! columns.
//!
//! Decoded manifests stay in the manifest cache that every reader of the snapshot shares, so a
//! later listing of the snapshot prunes them where they are.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Int32Builder, Int64Builder, RecordBatch, StringBuilder, UInt64Builder,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result, ScalarValue, exec_err, plan_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use futures::{StreamExt, TryStreamExt};
use url::Url;

use super::files_relation::{read_manifests, select_arriving_files, selection_concurrency};
use super::listing::{FilePruning, SnapshotListing, column_bounds};
use super::planning::TopNFiles;
use super::snapshot_files::{CachedManifest, SnapshotFiles};
use crate::cache::IcebergMetadataCache;
use crate::datasource::predicate::Predicate;
use crate::io::StoreContext;
use crate::spec::types::{PrimitiveType, Type};
use crate::spec::{DataFile, FormatVersion, PartitionSpec, Schema, Snapshot, Transform};
use crate::utils::conversions::to_scalar;
use crate::utils::parse_table_uri;

/// The columns of a listed file that every listing lists: its location, as its manifest names
/// it, its size in bytes, its rows, its data sequence number and its partition spec.
pub(crate) const FILE_PATH: &str = "file_path";
pub(crate) const FILE_SIZE: &str = "file_size_in_bytes";
pub(crate) const RECORD_COUNT: &str = "record_count";
const SEQUENCE_NUMBER: &str = "data_sequence_number";
const SPEC_ID: &str = "spec_id";

/// A column of the table whose values the listed rows carry for each file: the bounds and null
/// count of a column the read prunes files by, or the value of an identity partition.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FileColumn {
    pub field_id: i32,
    /// The type the read gives the column.
    pub data_type: DataType,
}

impl FileColumn {
    pub(crate) fn min(&self) -> String {
        format!("min:{}", self.field_id)
    }

    pub(crate) fn max(&self) -> String {
        format!("max:{}", self.field_id)
    }

    pub(crate) fn nulls(&self) -> String {
        format!("nulls:{}", self.field_id)
    }

    pub(crate) fn identity(&self) -> String {
        format!("identity:{}", self.field_id)
    }
}

/// Which files an aggregate over a scan answers from their metadata alone: those whose metrics
/// show every row to pass each of the scan's filters, and give exactly what the aggregate takes
/// of them, their rows, the bounds of some columns and the nulls of others.
#[derive(Debug, Clone)]
pub(crate) struct Answers {
    /// Each of the scan's filters.
    pub filters: Vec<Predicate>,
    /// The field IDs of the columns whose least and greatest values the aggregate takes.
    pub bounded: Vec<i32>,
    /// The field IDs of the columns whose values the aggregate counts.
    pub counted: Vec<i32>,
}

impl Answers {
    /// Whether the aggregate takes what it asks of `file` from the file's metadata.
    pub(crate) fn answers(
        &self,
        file: &DataFile,
        spec: Option<&PartitionSpec>,
        schema: &Schema,
    ) -> bool {
        if file.record_count() == 0 {
            return true;
        }
        let nulls = |id: &i32| file.null_value_counts().get(id).copied();
        self.filters
            .iter()
            .all(|filter| filter.file(file, spec).all_match())
            && self.counted.iter().all(|id| nulls(id).is_some())
            && self.bounded.iter().all(|id| {
                let Some(nulls) = nulls(id) else {
                    return false;
                };
                if nulls == file.record_count() {
                    return true;
                }
                let exact = schema
                    .field_by_id(*id)
                    .is_some_and(|field| bounds_are_exact(&field.field_type, file, *id));
                exact
                    && file.lower_bounds().contains_key(id)
                    && file.upper_bounds().contains_key(id)
            })
    }
}

/// Whether the bounds that `file`'s metrics give of the column with field ID `id`, of
/// `field_type`, are its least and greatest values.
fn bounds_are_exact(field_type: &Type, file: &DataFile, id: i32) -> bool {
    match field_type {
        // Iceberg's metrics may truncate the bounds of strings and binary values.
        Type::Primitive(
            PrimitiveType::String
            | PrimitiveType::Binary
            | PrimitiveType::Fixed(_)
            | PrimitiveType::Uuid,
        ) => false,
        // They exclude NaNs, which the file must record none of.
        Type::Primitive(PrimitiveType::Float | PrimitiveType::Double) => {
            file.nan_value_counts().get(&id) == Some(&0)
        }
        Type::Primitive(_) => true,
        _ => false,
    }
}

/// Which of a snapshot's files a listing selects, and what of them it lists.
#[derive(Debug, Clone)]
pub(crate) struct ListFiles {
    pub table_url: String,
    pub snapshot: Snapshot,
    pub format_version: FormatVersion,
    /// The table's current schema, which the predicate and the columns are of.
    pub schema: Schema,
    /// The schemas the snapshot's manifests may be written with.
    pub schemas: Arc<[Schema]>,
    pub specs: Vec<PartitionSpec>,
    /// What the files must possibly match.
    pub predicate: Option<Predicate>,
    /// The filters as a predicate over the read's columns of `read_schema`, which prunes a kept
    /// listing by its columns' bounds at once.
    pub filter: Option<Arc<dyn PhysicalExpr>>,
    pub read_schema: SchemaRef,
    /// The rows an unfiltered read wants: manifests are listed in order until their files hold
    /// that many.
    pub limit: Option<usize>,
    /// The first rows in an order that only some files may hold, of an unfiltered read.
    pub top_n: Option<TopNFiles>,
    /// The columns whose bounds and null counts each row carries.
    pub statistics: Vec<FileColumn>,
    /// The identity partitions whose values each row carries: every spec of the table partitions
    /// by them.
    pub identities: Vec<FileColumn>,
    /// The files an aggregate answers from their metadata: those it answers (`true`), or the
    /// others (`false`), which it reads.
    pub answers: Option<(Arc<Answers>, bool)>,
}

impl ListFiles {
    /// The schema of the rows listed.
    pub(crate) fn schema(&self) -> SchemaRef {
        let mut fields = vec![
            Field::new(FILE_PATH, DataType::Utf8, false),
            Field::new(FILE_SIZE, DataType::UInt64, false),
            Field::new(RECORD_COUNT, DataType::UInt64, false),
            Field::new(SEQUENCE_NUMBER, DataType::Int64, false),
            Field::new(SPEC_ID, DataType::Int32, false),
        ];
        for column in &self.statistics {
            fields.push(Field::new(column.min(), column.data_type.clone(), true));
            fields.push(Field::new(column.max(), column.data_type.clone(), true));
            fields.push(Field::new(column.nulls(), DataType::UInt64, true));
        }
        for column in &self.identities {
            fields.push(Field::new(
                column.identity(),
                column.data_type.clone(),
                true,
            ));
        }
        Arc::new(ArrowSchema::new(fields))
    }

    /// The rows of `files`, with their data sequence numbers.
    fn batch(&self, schema: &SchemaRef, files: &[(Arc<DataFile>, i64)]) -> Result<RecordBatch> {
        let mut columns = self.core_columns(files);
        for column in &self.statistics {
            let bounds = column_bounds(self, files, column)?;
            columns.extend([
                Arc::clone(&bounds.min),
                Arc::clone(&bounds.max),
                Arc::clone(&bounds.nulls),
            ]);
        }
        for column in &self.identities {
            columns.push(self.identity_column(files, column)?);
        }
        Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
    }

    /// The columns of `files` that every listing lists: their locations, sizes, rows, data
    /// sequence numbers and partition specs.
    pub(crate) fn core_columns(&self, files: &[(Arc<DataFile>, i64)]) -> Vec<ArrayRef> {
        let mut paths = StringBuilder::with_capacity(files.len(), files.len() * 96);
        let mut sizes = UInt64Builder::with_capacity(files.len());
        let mut rows = UInt64Builder::with_capacity(files.len());
        let mut sequences = Int64Builder::with_capacity(files.len());
        let mut specs = Int32Builder::with_capacity(files.len());
        for (file, sequence) in files {
            paths.append_value(file.file_path());
            sizes.append_value(file.file_size_in_bytes());
            rows.append_value(file.record_count());
            sequences.append_value(*sequence);
            specs.append_value(file.partition_spec_id);
        }
        vec![
            Arc::new(paths.finish()),
            Arc::new(sizes.finish()),
            Arc::new(rows.finish()),
            Arc::new(sequences.finish()),
            Arc::new(specs.finish()),
        ]
    }

    /// The values of the identity partition of `column` in each of `files`.
    pub(crate) fn identity_column(
        &self,
        files: &[(Arc<DataFile>, i64)],
        column: &FileColumn,
    ) -> Result<ArrayRef> {
        let specs: HashMap<i32, &PartitionSpec> = self
            .specs
            .iter()
            .map(|spec| (spec.spec_id(), spec))
            .collect();
        let null = ScalarValue::try_new_null(&column.data_type)?;
        let values = files
            .iter()
            .map(|(file, _)| {
                Ok(self
                    .identity_value(file, column, &specs)?
                    .unwrap_or_else(|| null.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        ScalarValue::iter_to_array(values)
    }

    /// The value of `file`'s identity partition of `column`, as the read types it: `None` for a
    /// null partition value, and an error if the file's spec has no such partition or its value
    /// is not one of the column.
    fn identity_value(
        &self,
        file: &DataFile,
        column: &FileColumn,
        specs: &HashMap<i32, &PartitionSpec>,
    ) -> Result<Option<ScalarValue>> {
        let no_value = || {
            datafusion::common::internal_datafusion_err!(
                "the file {} has no identity partition value of field {}",
                file.file_path(),
                column.field_id
            )
        };
        let spec = specs.get(&file.partition_spec_id).ok_or_else(no_value)?;
        let index = spec
            .fields()
            .iter()
            .position(|field| {
                field.source_id == column.field_id && field.transform == Transform::Identity
            })
            .ok_or_else(no_value)?;
        let source = self
            .schema
            .field_by_id(column.field_id)
            .ok_or_else(no_value)?;
        let Some(value) = file.partition.get(index).ok_or_else(no_value)? else {
            return Ok(None);
        };
        let value = to_scalar(value, &source.field_type)?;
        if value.data_type() == column.data_type {
            return Ok(Some(value));
        }
        Ok(Some(value.cast_to(&column.data_type)?))
    }

    /// The bounds and null count of `column` in `file`. An identity partition's value bounds
    /// its column exactly. Iceberg's bounds of a floating column exclude NaNs, so they bound it
    /// only in a file that records none.
    pub(crate) fn bounds(
        &self,
        file: &DataFile,
        column: &FileColumn,
        specs: &HashMap<i32, &PartitionSpec>,
    ) -> (Option<ScalarValue>, Option<ScalarValue>, Option<u64>) {
        if self.is_identity(file, column.field_id, specs) {
            return match self.identity_value(file, column, specs) {
                Ok(Some(value)) if !is_nan(&value) => (Some(value.clone()), Some(value), Some(0)),
                Ok(Some(_)) => (None, None, Some(0)),
                Ok(None) => (None, None, Some(file.record_count())),
                // Not known: no bound at all.
                Err(_) => (None, None, None),
            };
        }
        let nulls = file.null_value_counts().get(&column.field_id).copied();
        let Some(field) = self.schema.field_by_id(column.field_id) else {
            return (None, None, nulls);
        };
        if matches!(
            field.field_type.as_ref(),
            Type::Primitive(PrimitiveType::Float | PrimitiveType::Double)
        ) && file.nan_value_counts().get(&column.field_id) != Some(&0)
        {
            return (None, None, nulls);
        }
        let bound = |bounds: &HashMap<i32, crate::spec::Datum>| {
            let datum = bounds.get(&column.field_id)?;
            let literal = crate::spec::types::values::Literal::Primitive(datum.literal.clone());
            typed(
                to_scalar(&literal, &field.field_type).ok()?,
                &column.data_type,
            )
        };
        (
            bound(file.lower_bounds()),
            bound(file.upper_bounds()),
            nulls,
        )
    }

    fn is_identity(
        &self,
        file: &DataFile,
        field_id: i32,
        specs: &HashMap<i32, &PartitionSpec>,
    ) -> bool {
        specs.get(&file.partition_spec_id).is_some_and(|spec| {
            spec.fields()
                .iter()
                .any(|field| field.source_id == field_id && field.transform == Transform::Identity)
        })
    }

    /// Whether the listing keeps `file` by what an aggregate answers of it.
    fn keeps_answered(&self, file: &DataFile, specs: &HashMap<i32, &PartitionSpec>) -> bool {
        self.answers.as_ref().is_none_or(|(answers, answered)| {
            let spec = specs.get(&file.partition_spec_id).copied();
            answers.answers(file, spec, &self.schema) == *answered
        })
    }

    /// `files`, without those that `pruning` rules out by their bounds.
    fn retain_pruned(
        &self,
        files: &mut Vec<(Arc<DataFile>, i64)>,
        pruning: Option<&FilePruning>,
    ) -> Result<()> {
        let Some(pruning) = pruning.filter(|_| !files.is_empty()) else {
            return Ok(());
        };
        let records: ArrayRef = Arc::new(datafusion::arrow::array::UInt64Array::from_iter_values(
            files.iter().map(|(file, _)| file.record_count()),
        ));
        let mask = pruning.prune(files.len(), &records, |column| {
            column_bounds(self, files, column)
        })?;
        let mut index = 0;
        files.retain(|_| {
            let keep = mask.value(index);
            index += 1;
            keep
        });
        Ok(())
    }

    /// `files`, without those the listing does not keep by what an aggregate answers of them.
    fn retain_answered(&self, files: &mut Vec<(Arc<DataFile>, i64)>) {
        if self.answers.is_some() {
            let specs: HashMap<i32, &PartitionSpec> = self
                .specs
                .iter()
                .map(|spec| (spec.spec_id(), spec))
                .collect();
            files.retain(|(file, _)| self.keeps_answered(file, &specs));
        }
    }

    /// The files of `listing`, every live data file of the snapshot, that the listing selects.
    fn select_listed(
        &self,
        listing: &SnapshotListing,
        pruning: Option<&FilePruning>,
    ) -> Result<Vec<u32>> {
        let mask = pruning
            .map(|pruning| listing.prune(self, pruning))
            .transpose()?;
        let specs: HashMap<i32, &PartitionSpec> = self
            .specs
            .iter()
            .map(|spec| (spec.spec_id(), spec))
            .collect();
        let mut selected = Vec::new();
        let mut rows = 0u64;
        for (index, (file, _)) in listing.files().iter().enumerate() {
            if let Some(limit) = self.limit
                && rows >= limit as u64
            {
                break;
            }
            if mask.as_ref().is_some_and(|mask| !mask.value(index)) {
                continue;
            }
            if !self.keeps_answered(file, &specs) {
                continue;
            }
            if let Some(predicate) = &self.predicate {
                let spec = specs.get(&file.partition_spec_id).copied();
                let partition =
                    spec.is_none_or(|spec| predicate.partition(spec, &file.partition).may_match());
                if !partition || !predicate.file(file, None).may_match() {
                    continue;
                }
            }
            rows = rows.saturating_add(file.record_count());
            selected.push(index as u32);
        }
        let Some(top_n) = &self.top_n else {
            return Ok(selected);
        };
        // The top-N takes files; each is one of the listing's, found again by its index.
        let files = listing.files();
        let index_of: HashMap<*const DataFile, u32> = selected
            .iter()
            .map(|&index| (Arc::as_ptr(&files[index as usize].0), index))
            .collect();
        let taken = top_n.select(
            selected
                .iter()
                .map(|&index| files[index as usize].clone())
                .collect(),
            &self.schema,
            |_, _| Ok(true),
        )?;
        Ok(taken
            .iter()
            .filter_map(|(file, _)| index_of.get(&Arc::as_ptr(file)).copied())
            .collect())
    }

    /// The data manifests of `files` whose partition summaries the predicate may match.
    fn candidates<'a>(&self, files: &'a SnapshotFiles) -> Vec<&'a CachedManifest> {
        let specs: HashMap<i32, &PartitionSpec> = self
            .specs
            .iter()
            .map(|spec| (spec.spec_id(), spec))
            .collect();
        files
            .data_manifests()
            .iter()
            .filter(|manifest| {
                let (Some(predicate), Some(spec)) = (
                    self.predicate.as_ref(),
                    specs.get(&manifest.entry.partition_spec_id),
                ) else {
                    return true;
                };
                manifest
                    .entry
                    .partitions
                    .as_ref()
                    .is_none_or(|summaries| predicate.manifest(spec, summaries).may_match())
            })
            .collect()
    }
}

fn is_nan(value: &ScalarValue) -> bool {
    matches!(value, ScalarValue::Float32(Some(value)) if value.is_nan())
        || matches!(value, ScalarValue::Float64(Some(value)) if value.is_nan())
}

/// `value` as `data_type`, which the read may give a column in place of Iceberg's own type
/// (strings as views).
fn typed(value: ScalarValue, data_type: &DataType) -> Option<ScalarValue> {
    if value.data_type() == *data_type {
        Some(value)
    } else {
        value.cast_to(data_type).ok()
    }
}

/// Lists the live data files of an Iceberg snapshot that a read's filters may match.
#[derive(Debug)]
pub struct IcebergListFilesExec {
    list: Arc<ListFiles>,
    table_url: Url,
    properties: Arc<PlanProperties>,
}

impl IcebergListFilesExec {
    pub(crate) fn try_new(list: ListFiles) -> Result<Self> {
        let table_url = parse_table_uri(&list.table_url)?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(list.schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            list: Arc::new(list),
            table_url,
            properties,
        })
    }

    /// The URL of the table whose files the plan lists.
    pub fn table_url(&self) -> &str {
        &self.list.table_url
    }
}

impl DisplayAs for IcebergListFilesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "IcebergListFilesExec: snapshot={}",
            self.list.snapshot.snapshot_id()
        )?;
        if let Some(predicate) = &self.list.predicate {
            write!(f, ", predicate={predicate:?}")?;
        }
        if let Some(limit) = self.list.limit {
            write!(f, ", rows={limit}")?;
        }
        if let Some(top_n) = &self.list.top_n {
            write!(
                f,
                ", top_n=(field {}, {}, fetch {})",
                top_n.field_id,
                if top_n.descending { "desc" } else { "asc" },
                top_n.fetch
            )?;
        }
        Ok(())
    }
}

impl ExecutionPlan for IcebergListFilesExec {
    fn name(&self) -> &'static str {
        "IcebergListFilesExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return plan_err!("IcebergListFilesExec has no children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return exec_err!("IcebergListFilesExec has one partition, not {partition}");
        }
        let list = Arc::clone(&self.list);
        let table_url = self.table_url.clone();
        let schema = self.schema();
        let batch_size = context.session_config().batch_size().max(1);
        let stream = async_stream::try_stream! {
            let cache = IcebergMetadataCache::for_table(context.session_config(), &table_url)?;
            let store = context.runtime_env().object_store_registry.get_store(&table_url)?;
            let store_ctx = StoreContext::new(store, &table_url)?
                .with_metadata_cache(Some(Arc::clone(&cache)))
                .with_manifest_schemas(Arc::clone(&list.schemas));
            let files = SnapshotFiles::load(
                &cache,
                &table_url,
                &store_ctx,
                list.snapshot.manifest_list(),
                list.format_version,
            )
            .await?;
            // The pruning of files by the bounds of the columns the filters test, which the
            // listing applies whichever way it comes by them.
            let pruning = list
                .filter
                .as_ref()
                .and_then(|filter| FilePruning::try_new(filter, &list.read_schema));
            let pruning = pruning.as_ref();
            if let Some(listing) = files.listing(&cache.manifests).await {
                // Every file is at hand, as columns: pruned at once, and listed by taking the rows
                // of those kept.
                let selected = list.select_listed(&listing, pruning)?;
                for chunk in selected.chunks(batch_size) {
                    let indices = datafusion::arrow::array::UInt32Array::from(chunk.to_vec());
                    yield listing.batch(&list, &schema, &indices)?;
                }
                return;
            }
            let candidates = list.candidates(&files);
            let specs: HashMap<i32, Arc<PartitionSpec>> = list
                .specs
                .iter()
                .map(|spec| (spec.spec_id(), Arc::new(spec.clone())))
                .collect();
            let predicate = list.predicate.clone().map(Arc::new);
            let read = |index: usize| {
                let manifest = candidates[index];
                let predicate = predicate.clone();
                let spec = specs.get(&manifest.entry.partition_spec_id).cloned();
                let (cache, store_ctx) = (&cache, &store_ctx);
                let list = &list;
                async move {
                    let files = manifest.files(&cache.manifests, store_ctx, false).await?;
                    let mut files = select_arriving_files(files, predicate, spec).await?;
                    list.retain_answered(&mut files);
                    list.retain_pruned(&mut files, pruning)?;
                    Ok(files)
                }
            };
            if let Some(top_n) = &list.top_n {
                // The top-N's files are known once every file's bounds are: each may hold the
                // first rows.
                let concurrency = selection_concurrency(
                    candidates.iter().map(|manifest| manifest.entry.manifest_length),
                );
                let mut selected = vec![];
                let mut reads = std::pin::pin!(read_manifests(candidates.len(), concurrency, false, read));
                while let Some((_, files)) = reads.try_next().await? {
                    selected.extend(files);
                }
                let selected = top_n.select(selected, &list.schema, |_, _| Ok(true))?;
                for chunk in selected.chunks(batch_size) {
                    yield list.batch(&schema, chunk)?;
                }
            } else if let Some(limit) = list.limit {
                // In list order, a manifest at a time, until the files hold the rows wanted.
                let mut rows = 0u64;
                let mut reads = std::pin::pin!(read_manifests(candidates.len(), 1, true, read));
                while rows < limit as u64 {
                    let Some((_, files)) = reads.try_next().await? else {
                        break;
                    };
                    let mut taken = 0;
                    for (file, _) in &files {
                        if rows >= limit as u64 {
                            break;
                        }
                        rows = rows.saturating_add(file.record_count());
                        taken += 1;
                    }
                    if taken > 0 {
                        yield list.batch(&schema, &files[..taken])?;
                    }
                }
            } else {
                // As the manifests arrive, the files of those at hand together.
                let concurrency = selection_concurrency(
                    candidates.iter().map(|manifest| manifest.entry.manifest_length),
                );
                let mut reads = std::pin::pin!(
                    read_manifests(candidates.len(), concurrency, false, read)
                        .ready_chunks(64)
                );
                let mut pending: Vec<(Arc<DataFile>, i64)> = vec![];
                while let Some(arrived) = reads.next().await {
                    for result in arrived {
                        let (_, files) = result?;
                        pending.extend(files);
                    }
                    for chunk in pending.chunks(batch_size) {
                        yield list.batch(&schema, chunk)?;
                    }
                    pending.clear();
                }
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}
