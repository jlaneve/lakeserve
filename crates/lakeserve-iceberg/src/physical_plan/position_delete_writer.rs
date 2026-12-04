use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use datafusion::arrow::array::{Array, Int32Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch as ArrowRecordBatch;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion_common::{DataFusionError, Result};
use object_store::path::Path as ObjectPath;
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use parquet::file::properties::WriterProperties;
use roaring::RoaringTreemap;
use url::Url;

use crate::io::StoreContext;
use crate::operations::write::arrow_parquet::{ArrowParquetWriter, ParquetObjectSink};
use crate::operations::write::base_writer::DataFileWriter;
use crate::operations::write::memory::{SpillablePages, WriterMemory};
use crate::operations::write::uncommitted::UncommittedFiles;
use crate::physical_plan::write_context::IcebergBaseWriteContext;
use crate::physical_plan::write_location;
use crate::row_level_metadata::{
    MERGE_FILE_METADATA_COLUMN, MERGE_PARTITION_SPEC_ID_COLUMN, ReplacedDeletes,
    RowLevelFileMetadata,
};
use crate::spec::delete_index::PositionDeleteFile;
use crate::spec::types::values::Literal;
use crate::spec::{DataContentType, DataFile, FormatVersion};

#[derive(Debug, Clone, PartialEq)]
struct PositionDeleteTarget {
    partition_spec_id: i32,
    metadata_json: String,
    partition: Vec<Option<Literal>>,
    replaced_deletes: Option<ReplacedDeletes>,
}

#[derive(Debug)]
struct PositionDeleteRows {
    target: PositionDeleteTarget,
    positions_by_file: BTreeMap<String, RoaringTreemap>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PositionDeleteGroupKey {
    File(String),
    Partition {
        partition_spec_id: i32,
        metadata_json: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionDeleteGranularity {
    File,
    Partition,
}

impl PositionDeleteGranularity {
    fn from_base_context(base_table_context: &IcebergBaseWriteContext) -> Result<Self> {
        const PROPERTY: &str = "write.delete.granularity";
        match base_table_context
            .properties
            .get(PROPERTY)
            .map(String::as_str)
        {
            // Spark's writes default to one delete file per data file.
            None => Ok(Self::File),
            Some(value) if value.eq_ignore_ascii_case("file") => Ok(Self::File),
            Some(value) if value.eq_ignore_ascii_case("partition") => Ok(Self::Partition),
            Some(value) => Err(DataFusionError::Plan(format!(
                "Unknown delete granularity: {value}"
            ))),
        }
    }
}

#[derive(Debug)]
pub(crate) struct PositionDeleteAccumulator {
    granularity: PositionDeleteGranularity,
    rows_by_group: BTreeMap<PositionDeleteGroupKey, PositionDeleteRows>,
    /// The data files whose earlier file-scoped deletes a written delete file carries.
    carried: HashSet<String>,
    /// The delete files whose deletes the written delete files carry, which the commit removes.
    replaced: BTreeSet<String>,
}

impl PositionDeleteAccumulator {
    pub(crate) fn try_new(base_table_context: &IcebergBaseWriteContext) -> Result<Self> {
        Ok(Self {
            granularity: if base_table_context.format_version == FormatVersion::V3 {
                PositionDeleteGranularity::File
            } else {
                PositionDeleteGranularity::from_base_context(base_table_context)?
            },
            rows_by_group: BTreeMap::new(),
            carried: HashSet::new(),
            replaced: BTreeSet::new(),
        })
    }

    pub(crate) fn add_batch(
        &mut self,
        base_table_context: &IcebergBaseWriteContext,
        batch: &ArrowRecordBatch,
        file_column_name: &str,
        row_index_column_name: &str,
    ) -> Result<()> {
        let file_paths = batch
            .column_by_name(file_column_name)
            .ok_or_else(|| DataFusionError::Internal(format!("missing column {file_column_name}")))?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!("{file_column_name} must be a Utf8 column"))
            })?;
        let row_indices = batch
            .column_by_name(row_index_column_name)
            .ok_or_else(|| {
                DataFusionError::Internal(format!("missing column {row_index_column_name}"))
            })?
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "{row_index_column_name} must be an Int64 column"
                ))
            })?;
        let partition_spec_ids = batch
            .column_by_name(MERGE_PARTITION_SPEC_ID_COLUMN)
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "missing column {MERGE_PARTITION_SPEC_ID_COLUMN}"
                ))
            })?
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "{MERGE_PARTITION_SPEC_ID_COLUMN} must be an Int32 column"
                ))
            })?;
        let partitions = batch
            .column_by_name(MERGE_FILE_METADATA_COLUMN)
            .ok_or_else(|| {
                DataFusionError::Internal(format!("missing column {MERGE_FILE_METADATA_COLUMN}"))
            })?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "{MERGE_FILE_METADATA_COLUMN} must be a Utf8 column"
                ))
            })?;

        for row in 0..batch.num_rows() {
            if file_paths.is_null(row) || row_indices.is_null(row) {
                continue;
            }
            if partition_spec_ids.is_null(row) || partitions.is_null(row) {
                return Err(DataFusionError::Plan(
                    "MERGE position delete rows require Iceberg partition metadata".to_string(),
                ));
            }

            let file_path = file_paths.value(row);
            let partition_spec_id = partition_spec_ids.value(row);
            let metadata_json = partitions.value(row);
            let group_key = match self.granularity {
                PositionDeleteGranularity::File => {
                    PositionDeleteGroupKey::File(file_path.to_string())
                }
                PositionDeleteGranularity::Partition => PositionDeleteGroupKey::Partition {
                    partition_spec_id,
                    metadata_json: metadata_json.to_string(),
                },
            };
            let rows = match self.rows_by_group.entry(group_key) {
                Entry::Occupied(entry) => {
                    let rows = entry.into_mut();
                    if rows.target.partition_spec_id != partition_spec_id
                        || rows.target.metadata_json != metadata_json
                    {
                        return Err(DataFusionError::Plan(format!(
                            "inconsistent Iceberg partition metadata for MERGE target file {file_path}"
                        )));
                    }
                    rows
                }
                Entry::Vacant(entry) => entry.insert(PositionDeleteRows {
                    target: position_delete_target(
                        base_table_context,
                        file_path,
                        partition_spec_id,
                        metadata_json,
                    )?,
                    positions_by_file: BTreeMap::new(),
                }),
            };

            let row_index = row_indices.value(row);
            if row_index < 0 {
                return Err(DataFusionError::Plan(format!(
                    "MERGE position delete row index must be non-negative, got {row_index}"
                )));
            }
            rows.positions_by_file
                .entry(file_path.to_string())
                .or_default()
                .insert(row_index as u64);
        }
        Ok(())
    }

    pub(crate) async fn finish_deletion_vectors(
        self,
        table_store: &StoreContext,
        data_store: &StoreContext,
        data_url: &Url,
        memory: &MemoryReservation,
    ) -> Result<Vec<DataFile>> {
        if self.rows_by_group.is_empty() {
            return Ok(vec![]);
        }
        let mut reserved = self.memory_size();
        memory.try_resize(reserved)?;
        let mut vectors = Vec::new();
        for rows in self.rows_by_group.into_values() {
            for (path, positions) in rows.positions_by_file {
                let target = rows.target.replaced_deletes.as_ref().ok_or_else(|| {
                    datafusion_common::exec_datafusion_err!(
                        "Iceberg deletion vector requires pinned target metadata: {path}"
                    )
                })?;
                let mut combined = positions;
                let previous = super::delete_apply_exec::load_deleted_positions(
                    table_store,
                    &target.positional_deletes,
                    &path,
                )
                .await?;
                memory.try_resize(
                    reserved.saturating_add(previous.serialized_size().saturating_mul(4)),
                )?;
                combined |= previous;
                reserved = reserved.saturating_add(combined.serialized_size().saturating_mul(8));
                memory.try_resize(reserved)?;
                if combined
                    .max()
                    .is_some_and(|position| position >= target.record_count)
                {
                    return datafusion_common::exec_err!(
                        "Iceberg deletion vector position exceeds the data file row count: {path}"
                    );
                }
                vectors.push(crate::io::deletion_vector::DeletionVector {
                    referenced_data_file: path,
                    partition_spec_id: rows.target.partition_spec_id,
                    partition: rows.target.partition.clone(),
                    positions: combined,
                });
            }
        }
        crate::io::deletion_vector::write_deletion_vectors(
            data_store,
            data_url,
            vectors,
            crate::io::deletion_vector::TARGET_PUFFIN_SIZE,
        )
        .await
    }

    /// The memory the positions take.
    pub(crate) fn memory_size(&self) -> usize {
        self.rows_by_group
            .iter()
            .map(|(key, rows)| {
                let key_size = match key {
                    PositionDeleteGroupKey::File(path) => path.capacity(),
                    PositionDeleteGroupKey::Partition { metadata_json, .. } => {
                        metadata_json.capacity()
                    }
                };
                key_size
                    + std::mem::size_of::<(PositionDeleteGroupKey, PositionDeleteRows)>() * 2
                    + rows.target.metadata_json.capacity() * 2
                    + rows
                        .positions_by_file
                        .iter()
                        .map(|(path, positions)| {
                            path.capacity()
                                + std::mem::size_of::<(String, RoaringTreemap)>() * 2
                                + positions.serialized_size() * 4
                        })
                        .sum::<usize>()
            })
            .sum()
    }

    /// Writes the positions so far into v2 delete files with `properties`, a file rolling once
    /// it reaches `target_file_size` bytes, and forgets them.
    ///
    /// A delete file of one data file also carries the data file's earlier file-scoped deletes,
    /// read from `table_store` with memory from `reservation`, and replaces them, as Spark
    /// does.
    pub(crate) async fn flush(
        &mut self,
        table_store: &StoreContext,
        data_store_ctx: &StoreContext,
        data_url: &Url,
        properties: &WriterProperties,
        target_file_size: u64,
        memory: &mut WriterMemory,
        reservation: &MemoryReservation,
    ) -> Result<Vec<DataFile>> {
        let mut delete_files = Vec::with_capacity(self.rows_by_group.len());
        // The delete files written here, until they are returned.
        let mut uncommitted = UncommittedFiles::default();
        for mut rows in std::mem::take(&mut self.rows_by_group).into_values() {
            let referenced_data_file = match self.granularity {
                PositionDeleteGranularity::File => rows.positions_by_file.keys().next().cloned(),
                PositionDeleteGranularity::Partition => None,
            };
            if let (Some(path), Some(replaced)) =
                (&referenced_data_file, &rows.target.replaced_deletes)
                && !replaced.positional_deletes.is_empty()
                && self.carried.insert(path.clone())
            {
                let earlier = super::delete_apply_exec::load_deleted_positions(
                    table_store,
                    &replaced.positional_deletes,
                    path,
                )
                .await?;
                reservation.try_grow(earlier.serialized_size().saturating_mul(4))?;
                *rows.positions_by_file.entry(path.clone()).or_default() |= earlier;
                self.replaced
                    .extend(
                        replaced
                            .positional_deletes
                            .iter()
                            .filter_map(|delete| match delete {
                                PositionDeleteFile::Parquet { path, .. } => Some(path.clone()),
                                PositionDeleteFile::DeletionVector { .. } => None,
                            }),
                    );
            }
            let mut files = PositionDeleteFiles {
                data_store_ctx,
                data_url,
                target: &rows.target,
                referenced_data_file: referenced_data_file.as_deref(),
                properties,
                target_file_size,
                writer: None,
                memory,
                written: &mut delete_files,
                uncommitted: &mut uncommitted,
            };
            for (file_path, positions) in &rows.positions_by_file {
                let mut positions = positions.iter().peekable();
                while positions.peek().is_some() {
                    let chunk = positions
                        .by_ref()
                        .take(DELETE_BATCH_ROWS)
                        .map(|position| position as i64)
                        .collect::<Vec<_>>();
                    files.write(file_path, chunk).await?;
                }
            }
            files.close().await?;
        }
        uncommitted.hand_on();
        Ok(delete_files)
    }

    /// The delete files whose deletes the written delete files carry.
    pub(crate) fn take_replaced(&mut self) -> Vec<String> {
        std::mem::take(&mut self.replaced).into_iter().collect()
    }
}

fn position_delete_target(
    base_table_context: &IcebergBaseWriteContext,
    file_path: &str,
    partition_spec_id: i32,
    metadata_json: &str,
) -> Result<PositionDeleteTarget> {
    if !base_table_context
        .partition_specs
        .iter()
        .any(|spec| spec.spec_id() == partition_spec_id)
    {
        return Err(DataFusionError::Plan(format!(
            "MERGE target file uses unknown Iceberg partition spec {partition_spec_id}: {file_path}"
        )));
    }
    let metadata: RowLevelFileMetadata = serde_json::from_str(metadata_json).map_err(|error| {
        DataFusionError::Plan(format!(
            "failed to decode Iceberg file metadata for {file_path}: {error}"
        ))
    })?;
    let snapshot_id = metadata
        .replaced_deletes
        .as_ref()
        .map(|replaced| replaced.snapshot_id);
    if (base_table_context.format_version == FormatVersion::V3 || snapshot_id.is_some())
        && snapshot_id != base_table_context.current_snapshot_id
    {
        return datafusion_common::exec_err!(
            "Iceberg delete target snapshot does not match the write snapshot: {file_path}"
        );
    }

    Ok(PositionDeleteTarget {
        partition_spec_id,
        metadata_json: metadata_json.to_string(),
        partition: metadata.partition,
        replaced_deletes: metadata.replaced_deletes,
    })
}

const POSITION_DELETE_FILE_PATH_COL: &str = "file_path";
const POSITION_DELETE_POS_COL: &str = "pos";
const POSITION_DELETE_FILE_PATH_ID: &str = "2147483546";
const POSITION_DELETE_POS_ID: &str = "2147483545";

/// The rows of one position delete batch.
const DELETE_BATCH_ROWS: usize = 8192;

/// The rolling delete files of one group of positions.
struct PositionDeleteFiles<'a> {
    data_store_ctx: &'a StoreContext,
    data_url: &'a Url,
    target: &'a PositionDeleteTarget,
    referenced_data_file: Option<&'a str>,
    properties: &'a WriterProperties,
    target_file_size: u64,
    writer: Option<(
        ArrowParquetWriter<ParquetObjectSink>,
        String,
        SpillablePages,
    )>,
    memory: &'a mut WriterMemory,
    written: &'a mut Vec<DataFile>,
    uncommitted: &'a mut UncommittedFiles,
}

impl PositionDeleteFiles<'_> {
    /// Writes deletes of `positions` in `file_path`, rolling to a new file at the target size.
    async fn write(&mut self, file_path: &str, positions: Vec<i64>) -> Result<()> {
        let schema = position_delete_arrow_schema();
        let headroom = file_path
            .len()
            .saturating_mul(positions.len())
            .saturating_add(
                positions
                    .capacity()
                    .saturating_mul(std::mem::size_of::<i64>()),
            )
            .saturating_add(
                positions
                    .len()
                    .saturating_add(1)
                    .saturating_mul(std::mem::size_of::<i32>()),
            )
            .saturating_add(512);
        let (encoder, flush) = self.writer.as_ref().map_or((0, 0), |(writer, _, pages)| {
            (
                writer.memory_size().saturating_sub(pages.resident()) + pages.metadata_size(),
                writer.in_progress_size(),
            )
        });
        if let Err(error) = self
            .memory
            .reserve_writer_floor(encoder.saturating_add(headroom), flush)
        {
            if self.writer.is_none() {
                return Err(error);
            }
            self.close().await?;
            self.memory.reserve_writer_floor(headroom, 0)?;
        }
        let output_memory = if self.writer.is_none() {
            Some(self.memory.output())
        } else {
            None
        };
        let batch = ArrowRecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(StringArray::from(vec![file_path; positions.len()])),
                Arc::new(Int64Array::from(positions)),
            ],
        )?;
        if let Some(output_memory) = output_memory {
            let relative = write_location::parquet_file_name("delete");
            let path = write_location::manifest_file_path(self.data_url, &relative);
            let object = ObjectPath::from(relative);
            self.uncommitted
                .push(&self.data_store_ctx.prefixed, object.clone());
            let output = ParquetObjectSink::new(
                Arc::clone(&self.data_store_ctx.prefixed),
                object,
                output_memory,
            );
            let pages = self.memory.new_pages();
            let writer = ArrowParquetWriter::try_new_with_pages(
                &schema,
                self.properties.clone(),
                output,
                Some(Arc::new(pages.clone())),
                Some(&batch),
                false,
            )
            .map_err(DataFusionError::Execution)?;
            self.writer = Some((writer, path, pages));
        }
        let (writer, _, pages) = self.writer.as_mut().ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("missing position delete writer")
        })?;
        writer
            .write_batch(&batch)
            .await
            .map_err(DataFusionError::Execution)?;
        self.memory.resize_pages(pages.resident(), || {
            pages.spill()?;
            Ok(Some(pages.resident()))
        })?;
        let floor = writer.memory_size().saturating_sub(pages.resident()) + pages.metadata_size();
        if writer.estimated_size() >= self.target_file_size
            || self
                .memory
                .reserve_writer_floor(floor, writer.in_progress_size())
                .is_err()
        {
            self.close().await?;
        }
        Ok(())
    }

    /// Finishes the open file, if any.
    async fn close(&mut self) -> Result<()> {
        let Some((writer, path, _pages)) = self.writer.take() else {
            return Ok(());
        };
        let (_, meta) = writer.close().await.map_err(DataFusionError::Execution)?;
        let mut delete_file = DataFileWriter::new(
            self.target.partition_spec_id,
            path,
            self.target.partition.clone(),
        )
        .finish_without_bounds(meta)
        .map_err(DataFusionError::Execution)?
        .data_file;
        self.memory.reserve_writer_floor(0, 0)?;
        self.memory.resize_pages(0, || Ok(None))?;
        delete_file.content = DataContentType::PositionDeletes;
        delete_file.referenced_data_file = self.referenced_data_file.map(str::to_string);
        delete_file.sort_order_id = None;
        delete_file.equality_ids.clear();
        self.written.push(delete_file);
        Ok(())
    }
}

fn position_delete_arrow_schema() -> Schema {
    Schema::new(vec![
        Arc::new(
            Field::new(POSITION_DELETE_FILE_PATH_COL, DataType::Utf8, false).with_metadata([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                POSITION_DELETE_FILE_PATH_ID.to_string(),
            )]),
        ),
        Arc::new(
            Field::new(POSITION_DELETE_POS_COL, DataType::Int64, false).with_metadata([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                POSITION_DELETE_POS_ID.to_string(),
            )]),
        ),
    ])
}

#[cfg(test)]
#[expect(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::spec::{PartitionSpec, PrimitiveLiteral, Transform};

    #[test]
    fn dv_writer_needs_only_pinned_file_metadata_and_existing_delete_blobs() {
        futures::executor::block_on(async {
            let url = Url::parse("file:///table/data/").expect("URL");
            let store = StoreContext::new(Arc::new(object_store::memory::InMemory::new()), &url)
                .expect("store");
            let partition = vec![Some(Literal::Primitive(PrimitiveLiteral::Double(
                0.1.into(),
            )))];
            let path = "file:///table/data/source.parquet";
            let previous = crate::io::deletion_vector::write_deletion_vectors(
                &store,
                &url,
                vec![crate::io::deletion_vector::DeletionVector {
                    referenced_data_file: path.to_string(),
                    partition_spec_id: 0,
                    partition: partition.clone(),
                    positions: RoaringTreemap::from_iter([0]),
                }],
                crate::io::deletion_vector::TARGET_PUFFIN_SIZE,
            )
            .await
            .expect("previous DV")
            .remove(0);
            let base = IcebergBaseWriteContext {
                format_version: FormatVersion::V3,
                partition_specs: vec![
                    PartitionSpec::builder()
                        .add_field(1, "p", Transform::Identity)
                        .build(),
                ],
                default_spec_id: 0,
                properties: Default::default(),
                last_column_id: 1,
                current_schema_id: 0,
                last_partition_id: 1000,
                current_snapshot_id: Some(42),
            };
            let metadata = RowLevelFileMetadata {
                partition: partition.clone(),
                replaced_deletes: Some(ReplacedDeletes {
                    snapshot_id: 42,
                    record_count: 4,
                    positional_deletes: vec![
                        PositionDeleteFile::try_from(&previous).expect("delete descriptor"),
                    ],
                }),
            };
            let encoded = serde_json::to_string(&metadata).expect("metadata");
            let schema = Arc::new(Schema::new(vec![
                Field::new("file", DataType::Utf8, false),
                Field::new("pos", DataType::Int64, false),
                Field::new(MERGE_PARTITION_SPEC_ID_COLUMN, DataType::Int32, false),
                Field::new(MERGE_FILE_METADATA_COLUMN, DataType::Utf8, false),
            ]));
            let batch = ArrowRecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(vec![path, path])),
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Int32Array::from(vec![0, 0])),
                    Arc::new(StringArray::from(vec![encoded.as_str(), encoded.as_str()])),
                ],
            )
            .expect("batch");
            let mut accumulator = PositionDeleteAccumulator::try_new(&base).expect("accumulator");
            accumulator
                .add_batch(&base, &batch, "file", "pos")
                .expect("positions");
            let pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> =
                Arc::new(datafusion::execution::memory_pool::UnboundedMemoryPool::default());
            let memory =
                datafusion::execution::memory_pool::MemoryConsumer::new("deletes").register(&pool);
            let files = accumulator
                .finish_deletion_vectors(&store, &store, &url, &memory)
                .await
                .expect("DV without manifests");
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].partition, partition);
            let positions = super::super::delete_apply_exec::load_deleted_positions(
                &store,
                &[PositionDeleteFile::try_from(&files[0]).expect("descriptor")],
                path,
            )
            .await
            .expect("read DV");
            assert_eq!(positions, RoaringTreemap::from_iter([0, 1, 2]));

            let mut changed_base = base;
            changed_base.current_snapshot_id = Some(43);
            let mut accumulator =
                PositionDeleteAccumulator::try_new(&changed_base).expect("accumulator");
            assert!(
                accumulator
                    .add_batch(&changed_base, &batch, "file", "pos")
                    .is_err()
            );
        });
    }
    #[tokio::test]
    async fn position_delete_files_hold_more_path_bytes_than_a_string_array_addresses() {
        use datafusion::execution::disk_manager::DiskManagerBuilder;
        use datafusion::execution::memory_pool::{MemoryPool, UnboundedMemoryPool};
        let url = Url::parse("file:///table/data/").expect("URL");
        let store = StoreContext::new(Arc::new(object_store::memory::InMemory::new()), &url)
            .expect("store");
        let target = PositionDeleteTarget {
            partition_spec_id: 0,
            metadata_json: String::new(),
            partition: vec![],
            replaced_deletes: None,
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut memory = WriterMemory::new(
            "deletes",
            &pool,
            Arc::new(DiskManagerBuilder::default().build().expect("disk")),
            None,
        );
        let reservation =
            datafusion::execution::memory_pool::MemoryConsumer::new("positions").register(&pool);
        let long_path = format!("file:///table/data/{}.parquet", "x".repeat(1000));
        let positions = BTreeMap::from([(long_path, RoaringTreemap::from_iter(0..2_200_000))]);
        let mut accumulator = PositionDeleteAccumulator {
            granularity: PositionDeleteGranularity::Partition,
            rows_by_group: BTreeMap::from([(
                PositionDeleteGroupKey::Partition {
                    partition_spec_id: 0,
                    metadata_json: String::new(),
                },
                PositionDeleteRows {
                    target: target.clone(),
                    positions_by_file: positions,
                },
            )]),
            carried: HashSet::new(),
            replaced: BTreeSet::new(),
        };
        let files = accumulator
            .flush(
                &store,
                &store,
                &url,
                &WriterProperties::default(),
                u64::MAX,
                &mut memory,
                &reservation,
            )
            .await
            .expect("delete files");
        assert_eq!(
            files.iter().map(|file| file.record_count).sum::<u64>(),
            2_200_000
        );
        assert_eq!(pool.reserved(), 0);
        let (a, b) = (
            "file:///table/data/a.parquet",
            "file:///table/data/b.parquet",
        );
        let positions = BTreeMap::from([
            (a.to_string(), RoaringTreemap::from_iter(0..10_000)),
            (b.to_string(), RoaringTreemap::from_iter([3, 7])),
        ]);
        accumulator.rows_by_group.insert(
            PositionDeleteGroupKey::Partition {
                partition_spec_id: 0,
                metadata_json: String::new(),
            },
            PositionDeleteRows {
                target,
                positions_by_file: positions.clone(),
            },
        );
        let files = accumulator
            .flush(
                &store,
                &store,
                &url,
                &WriterProperties::default(),
                u64::MAX,
                &mut memory,
                &reservation,
            )
            .await
            .expect("delete files");
        let files = files
            .iter()
            .map(|file| PositionDeleteFile::try_from(file).expect("descriptor"))
            .collect::<Vec<_>>();
        for (path, expected) in &positions {
            let read =
                super::super::delete_apply_exec::load_deleted_positions(&store, &files, path)
                    .await
                    .expect("read deletes");
            assert_eq!(&read, expected);
        }
    }

    /// A v2 delete file of one data file carries the data file's earlier file-scoped deletes and
    /// names them for the commit to remove, once however often the positions are flushed.
    #[tokio::test]
    async fn file_scoped_deletes_carry_and_replace_earlier_ones() {
        use datafusion::execution::disk_manager::DiskManagerBuilder;
        use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, UnboundedMemoryPool};
        let url = Url::parse("file:///table/data/").expect("URL");
        let store = StoreContext::new(Arc::new(object_store::memory::InMemory::new()), &url)
            .expect("store");
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut memory = WriterMemory::new(
            "deletes",
            &pool,
            Arc::new(DiskManagerBuilder::default().build().expect("disk")),
            None,
        );
        let reservation = MemoryConsumer::new("positions").register(&pool);
        let path = "file:///table/data/a.parquet";
        let rows = |positions: &[u64], replaced_deletes: Option<ReplacedDeletes>| {
            (
                PositionDeleteGroupKey::File(path.to_string()),
                PositionDeleteRows {
                    target: PositionDeleteTarget {
                        partition_spec_id: 0,
                        metadata_json: String::new(),
                        partition: vec![],
                        replaced_deletes,
                    },
                    positions_by_file: BTreeMap::from([(
                        path.to_string(),
                        RoaringTreemap::from_iter(positions.iter().copied()),
                    )]),
                },
            )
        };
        let descriptors = |files: &[DataFile]| {
            files
                .iter()
                .map(|file| PositionDeleteFile::try_from(file).expect("descriptor"))
                .collect::<Vec<_>>()
        };
        let mut accumulator = PositionDeleteAccumulator {
            granularity: PositionDeleteGranularity::File,
            rows_by_group: BTreeMap::from([rows(&[1, 2], None)]),
            carried: HashSet::new(),
            replaced: BTreeSet::new(),
        };
        let earlier = accumulator
            .flush(
                &store,
                &store,
                &url,
                &WriterProperties::default(),
                u64::MAX,
                &mut memory,
                &reservation,
            )
            .await
            .expect("earlier deletes");
        assert!(accumulator.take_replaced().is_empty());
        let replaced = ReplacedDeletes {
            snapshot_id: 1,
            record_count: 10,
            positional_deletes: descriptors(&earlier),
        };
        let mut written = vec![];
        for positions in [[5, 6], [8, 9]] {
            let (key, rows) = rows(&positions, Some(replaced.clone()));
            accumulator.rows_by_group.insert(key, rows);
            written.extend(
                accumulator
                    .flush(
                        &store,
                        &store,
                        &url,
                        &WriterProperties::default(),
                        u64::MAX,
                        &mut memory,
                        &reservation,
                    )
                    .await
                    .expect("deletes"),
            );
        }
        assert_eq!(
            accumulator.take_replaced(),
            earlier
                .iter()
                .map(|file| file.file_path.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            written
                .iter()
                .all(|file| file.referenced_data_file.as_deref() == Some(path))
        );
        let read = super::super::delete_apply_exec::load_deleted_positions(
            &store,
            &descriptors(&written),
            path,
        )
        .await
        .expect("read deletes");
        assert_eq!(read, RoaringTreemap::from_iter([1, 2, 5, 6, 8, 9]));
    }
}
