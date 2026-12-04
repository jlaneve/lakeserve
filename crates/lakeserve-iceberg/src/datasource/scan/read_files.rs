//! Reads the data files that its input lists, as they are listed: [`IcebergReadFilesExec`] turns
//! the rows of a [`super::list_files::IcebergListFilesExec`] into the files of one Parquet scan,
//! whose partitions take them from a queue that they share, so the first files are read while
//! later manifests are still being listed.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use datafusion::arrow::array::{Array, AsArray, RecordBatch};
use datafusion::arrow::datatypes::UInt64Type;
use datafusion::common::config::ConfigOptions;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    ColumnStatistics, DataFusionError, Result, ScalarValue, Statistics, internal_err,
};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileScanConfig, ParquetSource};
use datafusion::datasource::source::{DataSource, OpenArgs};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase, FilterPushdownPropagation,
};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties,
};
use datafusion_datasource::file_stream::{FileFeed, SharedWorkSource};
use futures::stream::{self, select_all};
use futures::{StreamExt, TryStreamExt};
use lakeserve_common_datafusion::scan::{
    ArrivingFilePlanner, FileBounds, ScanTable, file_metadata_cache_for,
};

use super::list_files::{FILE_PATH, FILE_SIZE, FileColumn, RECORD_COUNT};
use crate::io::StoreContext;

/// The footers that a read plans at once as its files arrive. A footer is a small read, which
/// waits for its request more than for its bytes, as a small manifest does: as many are in flight
/// as the manifests of a listing of small ones.
const FOOTERS_IN_FLIGHT: usize = 512;

/// The footers that a read under a limit plans at once: its streams stop once they find its rows,
/// so few files are planned ahead of them, as planning a limited scan plans a first wave.
const LIMITED_FOOTERS_IN_FLIGHT: usize = 16;

/// How the rows of a listing become the files of the read.
pub(crate) struct FileRows {
    /// The URL of the table whose files these are.
    pub table_url: String,
    pub store_ctx: StoreContext,
    /// For each column of the read's file schema, the listed column whose bounds it takes, if
    /// any.
    pub statistics: Vec<Option<FileColumn>>,
    /// The identity partitions, the read's partition columns, in order.
    pub identities: Vec<FileColumn>,
    pub scan_table: Option<ScanTable>,
    /// Whether the read answers a limit, whose streams stop once they find its rows.
    pub limited: bool,
}

impl fmt::Debug for FileRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileRows")
            .field("statistics", &self.statistics)
            .field("identities", &self.identities)
            .finish_non_exhaustive()
    }
}

impl FileRows {
    /// The files of `batch`, rows of a listing.
    fn files(&self, batch: &RecordBatch) -> Result<Vec<PartitionedFile>> {
        let paths = batch_column(batch, FILE_PATH)?;
        let paths = paths.as_string::<i32>();
        let sizes = batch_column(batch, FILE_SIZE)?;
        let sizes = sizes.as_primitive::<UInt64Type>();
        let rows = batch_column(batch, RECORD_COUNT)?;
        let rows = rows.as_primitive::<UInt64Type>();
        let statistics = self
            .statistics
            .iter()
            .map(|column| {
                column
                    .as_ref()
                    .map(|column| {
                        Ok::<_, DataFusionError>((
                            batch_column(batch, &column.min())?,
                            batch_column(batch, &column.max())?,
                            batch_column(batch, &column.nulls())?,
                        ))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let identities = self
            .identities
            .iter()
            .map(|column| batch_column(batch, &column.identity()))
            .collect::<Result<Vec<_>>>()?;
        (0..batch.num_rows())
            .map(|row| {
                let location = self.store_ctx.resolve_to_absolute_path(paths.value(row))?;
                let object_meta = crate::utils::immutable_object_meta(location, sizes.value(row));
                let records = rows.value(row) as usize;
                let column_statistics = statistics
                    .iter()
                    .map(|columns| {
                        let Some((min, max, nulls)) = columns else {
                            return Ok(ColumnStatistics::new_unknown());
                        };
                        let bound = |array: &Arc<dyn Array>| -> Result<Precision<ScalarValue>> {
                            Ok(if array.is_null(row) {
                                Precision::Absent
                            } else {
                                Precision::Inexact(ScalarValue::try_from_array(array, row)?)
                            })
                        };
                        let nulls = nulls.as_primitive::<UInt64Type>();
                        Ok(ColumnStatistics {
                            null_count: if nulls.is_null(row) {
                                Precision::Absent
                            } else {
                                Precision::Inexact(nulls.value(row) as usize)
                            },
                            min_value: bound(min)?,
                            max_value: bound(max)?,
                            ..ColumnStatistics::new_unknown()
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let statistics = Arc::new(Statistics {
                    num_rows: Precision::Exact(records),
                    total_byte_size: Precision::Exact(sizes.value(row) as usize),
                    column_statistics,
                });
                let partition_values = identities
                    .iter()
                    .map(|values| ScalarValue::try_from_array(values, row))
                    .collect::<Result<Vec<_>>>()?;
                let mut file = PartitionedFile {
                    object_meta,
                    partition_values,
                    range: None,
                    statistics: None,
                    ordering: None,
                    extensions: Default::default(),
                    metadata_size_hint: None,
                    table_reference: None,
                    arrow_schema: None,
                }
                .with_statistics(Arc::clone(&statistics));
                // Iceberg's bounds hold for every row of the file, though the statistics are
                // inexact: a join's keys may rule the file out by them.
                file.extensions.insert(FileBounds(statistics));
                if let Some(table) = &self.scan_table {
                    file.extensions.insert(table.clone());
                }
                Ok(file)
            })
            .collect()
    }
}

fn batch_column(batch: &RecordBatch, name: &str) -> Result<Arc<dyn Array>> {
    batch
        .column_by_name(name)
        .cloned()
        .ok_or_else(|| datafusion::common::internal_datafusion_err!("a listing without {name}"))
}

/// What one execution of the read shares among its partitions: the queue of files they take
/// from, and the task that fills it from the listing.
#[derive(Debug)]
struct Execution {
    source: SharedWorkSource,
    /// The task, which every partition's stream holds: it runs while any of them does, though
    /// the plan may be dropped once they are created.
    feeding: Arc<SpawnedTask<()>>,
}

/// Reads the Parquet data files that its input lists.
#[derive(Debug, Clone)]
pub struct IcebergReadFilesExec {
    input: Arc<dyn ExecutionPlan>,
    /// The scan of the files, with as many empty file groups as it has partitions.
    config: FileScanConfig,
    rows: Arc<FileRows>,
    /// The rows the table holds, by its snapshot's summary.
    table_rows: Option<usize>,
    /// The execution under way, which the first partition to run starts.
    execution: Arc<Mutex<Option<Execution>>>,
    properties: Arc<PlanProperties>,
}

impl IcebergReadFilesExec {
    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        config: FileScanConfig,
        rows: FileRows,
        table_rows: Option<usize>,
    ) -> Self {
        let properties = Self::properties_of(&config);
        Self {
            input,
            config,
            rows: Arc::new(rows),
            table_rows,
            execution: Arc::default(),
            properties,
        }
    }

    /// The URL of the table whose files the plan reads.
    pub fn table_url(&self) -> &str {
        &self.rows.table_url
    }

    fn properties_of(config: &FileScanConfig) -> Arc<PlanProperties> {
        Arc::new(
            PlanProperties::new(
                config.eq_properties(),
                Partitioning::UnknownPartitioning(config.file_groups.len()),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )
            .with_scheduling_type(config.scheduling_type()),
        )
    }

    fn with_config(&self, config: FileScanConfig) -> Self {
        Self {
            properties: Self::properties_of(&config),
            config,
            execution: Arc::default(),
            ..self.clone()
        }
    }

    /// The queue that the read's partitions share in this execution, which a task fills with
    /// the files of every partition of the listing.
    fn source(
        &self,
        context: &Arc<TaskContext>,
    ) -> Result<(SharedWorkSource, Arc<SpawnedTask<()>>)> {
        let mut execution = self
            .execution
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(execution) = execution.as_ref() {
            return Ok((execution.source.clone(), Arc::clone(&execution.feeding)));
        }
        let (source, feed) = SharedWorkSource::fed(self.config.file_groups.len());
        let inputs = (0..self.input.output_partitioning().partition_count())
            .map(|partition| self.input.execute(partition, Arc::clone(context)))
            .collect::<Result<Vec<_>>>()?;
        let rows = Arc::clone(&self.rows);
        let url = &self.config.object_store_url;
        let store = context.runtime_env().object_store(url)?;
        let metadata_size_hint = self
            .config
            .file_source
            .downcast_ref::<ParquetSource>()
            .and_then(|parquet| parquet.table_parquet_options().global.metadata_size_hint);
        let planner = Arc::new(ArrivingFilePlanner::new(
            store,
            file_metadata_cache_for(&context.runtime_env().cache_manager, url),
            metadata_size_hint,
            Some(Arc::clone(self.config.file_schema())),
        ));
        let concurrency = if self.rows.limited {
            LIMITED_FOOTERS_IN_FLIGHT
        } else {
            FOOTERS_IN_FLIGHT
        };
        let feeding = SpawnedTask::spawn(feed_files(
            select_all(inputs),
            rows,
            planner,
            concurrency,
            feed,
        ));
        let feeding = Arc::new(feeding);
        *execution = Some(Execution {
            source: source.clone(),
            feeding: Arc::clone(&feeding),
        });
        Ok((source, feeding))
    }
}

/// Gives `feed` the files of the rows of `listing`, each planned from its footer as it arrives,
/// `concurrency` of them at a time.
async fn feed_files(
    listing: futures::stream::SelectAll<SendableRecordBatchStream>,
    rows: Arc<FileRows>,
    planner: Arc<ArrivingFilePlanner>,
    concurrency: usize,
    feed: FileFeed,
) {
    let files = listing
        .map(|batch| batch.and_then(|batch| rows.files(&batch)))
        .map_ok(|files| stream::iter(files.into_iter().map(Ok::<_, DataFusionError>)))
        .try_flatten();
    let mut planned = std::pin::pin!(
        files
            .map(|file| {
                // A file whose footer is cached goes to the streams as it is; the others are
                // planned on a task of their own each, as decoding footers is CPU work for
                // every worker.
                let planner = Arc::clone(&planner);
                async move {
                    let file = file?;
                    if planner.footer_cached(&file) {
                        return Ok(Some(file));
                    }
                    SpawnedTask::spawn(async move { planner.plan(file).await })
                        .join_unwind()
                        .await
                        .map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))?
                }
            })
            .buffer_unordered(concurrency.max(1))
            .ready_chunks(64)
    );
    while let Some(chunk) = planned.next().await {
        let mut files = Vec::with_capacity(chunk.len());
        for file in chunk {
            match file {
                Ok(Some(file)) => files.push(file),
                Ok(None) => {}
                Err(error) => {
                    feed.fail(error);
                    return;
                }
            }
        }
        feed.push(files);
    }
    feed.finish();
}

impl DisplayAs for IcebergReadFilesExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "IcebergReadFilesExec: partitions={}, ",
            self.config.file_groups.len()
        )?;
        // The scan's projection, predicate and limit, as a Parquet scan shows them.
        let mut scan = String::new();
        let _ =
            std::fmt::Write::write_fmt(&mut scan, format_args!("{}", DisplayScan(&self.config, t)));
        let scan = scan
            .split_once(", projection=")
            .map_or(scan.as_str(), |(_, rest)| rest);
        write!(f, "projection={scan}")
    }
}

struct DisplayScan<'a>(&'a FileScanConfig, DisplayFormatType);

impl fmt::Display for DisplayScan<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        DataSource::fmt_as(self.0, self.1, f)
    }
}

impl ExecutionPlan for IcebergReadFilesExec {
    fn name(&self) -> &'static str {
        "IcebergReadFilesExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // The read takes its files from every partition of the listing as they come: spreading
        // the listing over more partitions only delays its rows.
        vec![false]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.config.apply_expressions(f)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("IcebergReadFilesExec has one child");
        }
        Ok(Arc::new(Self {
            input: children.swap_remove(0),
            execution: Arc::default(),
            ..self.as_ref().clone()
        }))
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            execution: Arc::default(),
            ..self.as_ref().clone()
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let (source, feeding) = self.source(&context)?;
        let stream = self.config.open_with_args(
            OpenArgs::new(partition, context)
                .with_shared_state(Some(Arc::new(source) as Arc<dyn Any + Send + Sync>)),
        )?;
        let schema = stream.schema();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream.inspect(move |_| {
                let _ = &feeding;
            }),
        )))
    }

    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        let schema = self.schema();
        let mut statistics = Statistics::new_unknown(&schema);
        if partition.is_none()
            && let Some(rows) = self.table_rows
        {
            statistics.num_rows = Precision::Inexact(rows);
        }
        Ok(Arc::new(statistics))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.config.metrics().clone_inner())
    }

    fn fetch(&self) -> Option<usize> {
        self.config.limit
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let config = self.config.with_fetch(limit)?;
        let config = config.downcast_ref::<FileScanConfig>()?.clone();
        Some(Arc::new(self.with_config(config)))
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        // The listing's rows are files, not the read's rows: no filter of these goes to it.
        Ok(FilterDescription::all_unsupported(
            &parent_filters,
            &self.children(),
        ))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let parent_filters = child_pushdown_result
            .parent_filters
            .into_iter()
            .map(|filter| filter.filter)
            .collect();
        let pushed = self.config.try_pushdown_filters(parent_filters, config)?;
        let updated_node = pushed.updated_node.and_then(|source| {
            source
                .downcast_ref::<FileScanConfig>()
                .map(|config| Arc::new(self.with_config(config.clone())) as Arc<dyn ExecutionPlan>)
        });
        Ok(FilterPushdownPropagation {
            filters: pushed.filters,
            updated_node,
        })
    }
}
