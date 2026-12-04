//! The files relation of a snapshot kept as columns, as Firebolt keeps the output of
//! `list_iceberg_files` under its `MaybeCache`: once every data manifest of a snapshot is in the
//! manifest cache, the snapshot keeps its live data files in list order, with the bounds and
//! null counts of each column a listing has asked for as arrays. A listing then prunes the files
//! by its filters' pruning predicate over those arrays at once, and refines the few files left
//! by Iceberg's own evaluation of the filters, which knows partition transforms.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, UInt32Array, UInt64Array};
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::pruning::PruningStatistics;
use datafusion::common::{Column, Result, ScalarValue};
use datafusion::physical_expr::PhysicalExpr;
use datafusion_pruning::PruningPredicateBuilder;

use super::list_files::{FileColumn, ListFiles};
use super::snapshot_files::ResolvedManifest;
use crate::spec::{DataFile, PartitionSpec};

/// The bounds and null counts of one column of every file of a [`SnapshotListing`].
#[derive(Debug)]
pub(crate) struct ColumnBounds {
    pub min: ArrayRef,
    pub max: ArrayRef,
    pub nulls: ArrayRef,
}

/// The live data files of a snapshot, in list order, as columns.
#[derive(Debug)]
pub(crate) struct SnapshotListing {
    /// The decoded manifests the files are of, which the listing holds while the snapshot does.
    _manifests: Vec<ResolvedManifest>,
    files: Vec<(Arc<DataFile>, i64)>,
    records: ArrayRef,
    /// The files' columns that every listing lists, once one asks for them.
    core: OnceLock<Vec<ArrayRef>>,
    /// By field ID and the type a read gives the column.
    columns: Mutex<HashMap<(i32, DataType), Arc<ColumnBounds>>>,
    /// The values of identity partitions, by field ID and the type a read gives the column.
    identities: Mutex<HashMap<(i32, DataType), ArrayRef>>,
}

impl SnapshotListing {
    /// The listing of the live data files of `manifests`, every data manifest of a snapshot in
    /// list order.
    pub(crate) fn new(manifests: Vec<ResolvedManifest>) -> Self {
        let files: Vec<(Arc<DataFile>, i64)> = manifests
            .iter()
            .flat_map(|manifest| manifest.iter())
            .map(|file| (Arc::clone(&file.data_file), file.sequence_number))
            .collect();
        let records = Arc::new(UInt64Array::from_iter_values(
            files.iter().map(|(file, _)| file.record_count()),
        ));
        Self {
            _manifests: manifests,
            files,
            records,
            core: OnceLock::new(),
            columns: Mutex::default(),
            identities: Mutex::default(),
        }
    }

    pub(crate) fn files(&self) -> &[(Arc<DataFile>, i64)] {
        &self.files
    }

    /// The bounds of `column` in every file, computed once for the snapshot.
    fn bounds(&self, list: &ListFiles, column: &FileColumn) -> Result<Arc<ColumnBounds>> {
        let key = (column.field_id, column.data_type.clone());
        if let Some(bounds) = self
            .columns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(bounds));
        }
        let bounds = column_bounds(list, &self.files, column)?;
        self.columns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Arc::clone(&bounds));
        Ok(bounds)
    }

    /// The rows of the files at `indices`, as a listing of `list` lists them, in `schema`.
    pub(crate) fn batch(
        &self,
        list: &ListFiles,
        schema: &SchemaRef,
        indices: &UInt32Array,
    ) -> Result<RecordBatch> {
        let core = self.core.get_or_init(|| list.core_columns(&self.files));
        let mut columns = core
            .iter()
            .map(|column| take(column, indices, None))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for column in &list.statistics {
            let bounds = self.bounds(list, column)?;
            for array in [&bounds.min, &bounds.max, &bounds.nulls] {
                columns.push(take(array, indices, None)?);
            }
        }
        for column in &list.identities {
            columns.push(take(&self.identity(list, column)?, indices, None)?);
        }
        Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
    }

    /// The values of the identity partition of `column` in every file, computed once.
    fn identity(&self, list: &ListFiles, column: &FileColumn) -> Result<ArrayRef> {
        let key = (column.field_id, column.data_type.clone());
        if let Some(values) = self
            .identities
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(values));
        }
        let values = list.identity_column(&self.files, column)?;
        self.identities
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Arc::clone(&values));
        Ok(values)
    }

    /// Which of the files `pruning` keeps by their bounds.
    pub(crate) fn prune(&self, list: &ListFiles, pruning: &FilePruning) -> Result<BooleanArray> {
        pruning.prune(self.files.len(), &self.records, |column| {
            self.bounds(list, column)
        })
    }
}

/// The bounds of `column` in each of `files`.
pub(crate) fn column_bounds(
    list: &ListFiles,
    files: &[(Arc<DataFile>, i64)],
    column: &FileColumn,
) -> Result<Arc<ColumnBounds>> {
    let specs: HashMap<i32, &PartitionSpec> = list
        .specs
        .iter()
        .map(|spec| (spec.spec_id(), spec))
        .collect();
    let bounds: Vec<_> = files
        .iter()
        .map(|(file, _)| list.bounds(file, column, &specs))
        .collect();
    let null = ScalarValue::try_new_null(&column.data_type)?;
    Ok(Arc::new(ColumnBounds {
        min: ScalarValue::iter_to_array(
            bounds
                .iter()
                .map(|(min, _, _)| min.clone().unwrap_or(null.clone())),
        )?,
        max: ScalarValue::iter_to_array(
            bounds
                .iter()
                .map(|(_, max, _)| max.clone().unwrap_or(null.clone())),
        )?,
        nulls: Arc::new(UInt64Array::from_iter(
            bounds.iter().map(|(_, _, nulls)| *nulls),
        )),
    }))
}

/// The pruning of a listing's files by the bounds of the columns its filters test, as
/// DataFusion's pruning predicate prunes containers: whichever way a listing comes by its files,
/// from manifests as they arrive or from a snapshot's kept listing, it keeps the same ones.
#[derive(Debug)]
pub(crate) struct FilePruning {
    predicate: datafusion_pruning::PruningPredicate,
    /// The columns the filters test, by name, with the bounds the listing takes of them.
    columns: Vec<(String, FileColumn)>,
}

impl FilePruning {
    /// The pruning by `filter`, a predicate over the read's columns of `schema`; `None` if it
    /// rules out no file by bounds.
    pub(crate) fn try_new(filter: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> Option<Self> {
        let predicate = PruningPredicateBuilder::new()
            .with_file_schema(Arc::clone(schema))
            .try_build(Arc::clone(filter))
            .ok()
            .filter(|predicate| !predicate.always_true())?;
        let mut columns: Vec<(String, FileColumn)> = vec![];
        for column in datafusion::physical_expr::utils::collect_columns(filter) {
            let name = column.name().to_string();
            let Ok(field) = schema.field_with_name(&name) else {
                continue;
            };
            // A UUID's metrics bound its bytes, not the strings it reads as.
            if lakeserve_common_datafusion::uuid::is_uuid_field(field) {
                continue;
            }
            let Ok(Some(field_id)) = crate::datasource::type_converter::iceberg_field_id(field)
            else {
                continue;
            };
            if !columns.iter().any(|(known, _)| *known == name) {
                let data_type = field.data_type().clone();
                columns.push((
                    name,
                    FileColumn {
                        field_id,
                        data_type,
                    },
                ));
            }
        }
        Some(Self { predicate, columns })
    }

    /// Which of `files` files, of `records` rows each, the pruning keeps, with `bounds` the
    /// bounds of a column in each.
    pub(crate) fn prune(
        &self,
        files: usize,
        records: &ArrayRef,
        mut bounds: impl FnMut(&FileColumn) -> Result<Arc<ColumnBounds>>,
    ) -> Result<BooleanArray> {
        let columns = self
            .columns
            .iter()
            .map(|(name, column)| Ok((name.clone(), bounds(column)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let statistics = ListingStatistics {
            files,
            records,
            columns,
        };
        Ok(BooleanArray::from(self.predicate.prune(&statistics)?))
    }
}

/// The statistics of a listing's files that a pruning predicate asks for.
struct ListingStatistics<'a> {
    files: usize,
    records: &'a ArrayRef,
    columns: HashMap<String, Arc<ColumnBounds>>,
}

impl PruningStatistics for ListingStatistics<'_> {
    fn min_values(&self, column: &Column) -> Option<ArrayRef> {
        Some(Arc::clone(&self.columns.get(column.name())?.min))
    }

    fn max_values(&self, column: &Column) -> Option<ArrayRef> {
        Some(Arc::clone(&self.columns.get(column.name())?.max))
    }

    fn num_containers(&self) -> usize {
        self.files
    }

    fn null_counts(&self, column: &Column) -> Option<ArrayRef> {
        Some(Arc::clone(&self.columns.get(column.name())?.nulls))
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        Some(Arc::clone(self.records))
    }

    fn contained(
        &self,
        _column: &Column,
        _values: &std::collections::HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}
