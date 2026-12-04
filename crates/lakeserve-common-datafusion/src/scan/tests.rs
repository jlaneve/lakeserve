#![expect(clippy::expect_used)]

use std::collections::HashMap;
use std::task::Poll;

use datafusion::arrow::array::{Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::physical_plan::parquet::DefaultParquetFileReaderFactory;
use datafusion::datasource::physical_plan::parquet::metadata::CachedParquetMetaData;
use datafusion::execution::cache::cache_manager::{CacheManager, CacheManagerConfig};
use datafusion::logical_expr::Operator;
use datafusion::object_store::memory::InMemory;
use datafusion::object_store::path::Path;
use datafusion::object_store::{
    self, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::bloom_filter::Sbbf;
use datafusion::parquet::data_type::Int64Type;
use datafusion::parquet::file::metadata::ParquetMetaDataReader;
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::parquet::file::writer::SerializedFileWriter;
use datafusion::parquet::schema::parser::parse_message_type;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, LikeExpr, Literal};
use datafusion_common::stats::Precision;
use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
use datafusion_pruning::PruningPredicateBuilder;
use futures::stream::BoxStream;
use tokio::sync::Notify;

use super::bloom::PROBE_SAMPLE_FILES;
use super::*;

#[derive(Debug)]
struct ControlledStore {
    inner: InMemory,
    gates: HashMap<Path, Notify>,
    requests: AtomicUsize,
    active: AtomicUsize,
    peak: AtomicUsize,
}

impl ControlledStore {
    /// A store holding `payload` at each of `paths`, whose reads each wait for their path's gate.
    async fn with_files(paths: &[Path], payload: PutPayload) -> Result<Self> {
        let inner = InMemory::new();
        for path in paths {
            inner.put(path, payload.clone()).await?;
        }
        Ok(Self {
            inner,
            gates: paths
                .iter()
                .map(|path| (path.clone(), Notify::new()))
                .collect(),
            requests: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        })
    }
}

impl std::fmt::Display for ControlledStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ControlledStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for ControlledStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(active, Ordering::SeqCst);
        self.gates[location].notified().await;
        let result = self.inner.get_opts(location, options).await;
        self.active.fetch_sub(1, Ordering::SeqCst);
        result
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// A Parquet file of one Int64 column `id` holding `values`, with a Bloom filter large enough
/// to be probed.
pub(super) fn file_with_bloom_filter(values: Range<i64>) -> Result<Bytes> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(values))],
    )?;
    let properties = WriterProperties::builder()
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_max_ndv(200_000)
        .set_bloom_filter_fpp(0.01)
        .build();
    let mut out = vec![];
    let mut writer = ArrowWriter::try_new(&mut out, schema, Some(properties))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(Bytes::from(out))
}

/// Bloom filter pruning by the predicate `id = value` over files of one column `id`.
fn id_equals(value: i64) -> Result<BloomPruning> {
    let file_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let predicate = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Int64(Some(value)))),
    ));
    Ok(BloomPruning {
        predicate: Arc::new(
            PruningPredicateBuilder::new()
                .with_file_schema(Arc::clone(&file_schema))
                .try_build(predicate)?,
        ),
        file_schema,
    })
}

#[tokio::test]
async fn planning_drops_files_whose_bloom_filters_rule_out_the_predicate() -> Result<()> {
    let holding = file_with_bloom_filter(0..200_000)?;
    let other = file_with_bloom_filter(1_000_000..1_200_000)?;
    // A value of the first file that the second file's filter rules out.
    let metadata = ParquetMetaDataReader::new().parse_and_finish(&other)?;
    let filter = Sbbf::read_from_column_chunk(metadata.row_group(0).column(0), &other)?
        .expect("a Bloom filter");
    let wanted = (77_777..)
        .find(|v| !filter.check(v))
        .expect("a ruled-out value");

    let store = Arc::new(InMemory::new());
    let mut files = vec![];
    for (path, data) in [("holding.parquet", holding), ("other.parquet", other)] {
        let path = Path::from(path);
        store.put(&path, PutPayload::from(data)).await?;
        files.push(PartitionedFile::from(store.head(&path).await?));
    }
    let statistics = Arc::new(Statistics {
        num_rows: Precision::Exact(400_000),
        total_byte_size: Precision::Absent,
        column_statistics: vec![ColumnStatistics::new_unknown()],
    });
    let groups = vec![FileGroup::new(files).with_statistics(statistics)];
    let pruning = id_equals(wanted)?;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let groups = plan_parquet_files(
        groups,
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(4)?,
        ParquetPlanning {
            bloom_pruning: Some(&pruning),
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(groups.len(), 1);
    let kept: Vec<_> = groups[0]
        .iter()
        .map(|file| file.path().to_string())
        .collect();
    assert_eq!(kept, ["holding.parquet"]);
    // The group's statistics counted the dropped file.
    assert_eq!(groups[0].file_statistics(None), None);
    // The kept file carries its footer, read again with the page index though planning had
    // cached it without, and the filter blocks the probe read.
    let planned = groups[0]
        .iter()
        .find_map(|file| file.extensions.get::<PlannedReads>())
        .expect("planned reads");
    let index = planned.metadata.page_index().expect("page index");
    assert!(index.has_offset_indexes());
    assert!(index.has_column_indexes());
    assert!(!planned.reads.is_empty());
    Ok(())
}

#[tokio::test]
async fn planning_keeps_no_reads_when_probing_does_not_narrow_the_scan() -> Result<()> {
    // Every file holds the value: probing keeps them all, and stops after its sample.
    let data = file_with_bloom_filter(0..200_000)?;
    let store = Arc::new(InMemory::new());
    let mut files = vec![];
    for index in 0..PROBE_SAMPLE_FILES + 6 {
        let path = Path::from(format!("{index}.parquet"));
        store.put(&path, PutPayload::from(data.clone())).await?;
        files.push(PartitionedFile::from(store.head(&path).await?));
    }
    let pruning = id_equals(77_777)?;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let groups = plan_parquet_files(
        vec![FileGroup::new(files)],
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(8)?,
        ParquetPlanning {
            bloom_pruning: Some(&pruning),
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(groups[0].len(), PROBE_SAMPLE_FILES + 6);
    assert!(
        groups[0]
            .iter()
            .all(|file| file.extensions.get::<PlannedReads>().is_none())
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_tables_are_planned_on_several_tasks_and_keep_their_groups() -> Result<()> {
    let data = file_with_bloom_filter(0..1_000)?;
    let store = Arc::new(InMemory::new());
    let path = Path::from("shared.parquet");
    store.put(&path, PutPayload::from(data)).await?;
    let meta = store.head(&path).await?;
    let sizes = [5 * MIN_FILES_PER_TASK + 3, 0, 2 * MIN_FILES_PER_TASK + 1];
    let mut index = 0_usize;
    let groups = sizes
        .iter()
        .map(|&size| {
            FileGroup::new(
                (0..size)
                    .map(|_| {
                        index += 1;
                        PartitionedFile::from(meta.clone()).with_extension(index)
                    })
                    .collect(),
            )
        })
        .collect();
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let groups = plan_parquet_files(
        groups,
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(32)?,
        ParquetPlanning::default(),
    )
    .await?;
    assert_eq!(groups.iter().map(FileGroup::len).collect::<Vec<_>>(), sizes);
    for (expected, file) in groups.iter().flat_map(FileGroup::iter).enumerate() {
        assert_eq!(file.extensions.get::<usize>(), Some(&(expected + 1)));
        assert!(file.extensions.get::<ParquetScanMetadata>().is_some());
    }
    Ok(())
}

/// A Parquet file of one row group of three values of one Int64 column `id`.
fn one_row_group_file() -> Result<Vec<u8>> {
    let schema = Arc::new(parse_message_type("message test { REQUIRED INT64 id; }")?);
    let mut writer = SerializedFileWriter::new(Vec::new(), schema, Default::default())?;
    let mut row_group = writer.next_row_group()?;
    let mut column = row_group.next_column()?.expect("id column");
    column
        .typed::<Int64Type>()
        .write_batch(&[1, 2, 3], None, None)?;
    column.close()?;
    row_group.close()?;
    Ok(writer.into_inner()?)
}

#[tokio::test]
async fn metadata_loads_are_concurrent_and_preserve_groups() -> Result<()> {
    let data = one_row_group_file()?;
    let metadata_size_hint = data.len();
    // Planning records how many bytes at the end of each file its footer and page index take.
    let suffix = {
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&Bytes::from(data.clone()))?;
        metadata_suffix(&metadata, data.len() as u64).map(|suffix| suffix as usize)
    };
    assert!(suffix.is_some_and(|suffix| suffix < metadata_size_hint));
    let paths = [
        "a.parquet",
        "b.parquet",
        "c.parquet",
        "d.parquet",
        "e.parquet",
    ]
    .map(Path::from);
    let controlled = Arc::new(ControlledStore::with_files(&paths, PutPayload::from(data)).await?);
    let mut files = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let mut file = PartitionedFile::from(controlled.inner.head(path).await?);
        file.metadata_size_hint = Some(metadata_size_hint);
        file.extensions.insert(index);
        files.push(file);
    }
    let statistics = [9, 0, 6].map(|num_rows| {
        Arc::new(Statistics {
            num_rows: Precision::Exact(num_rows),
            total_byte_size: Precision::Exact(num_rows * 8),
            column_statistics: vec![ColumnStatistics::new_unknown()],
        })
    });
    let remaining = files.split_off(3);
    let groups = vec![
        FileGroup::new(files).with_statistics(Arc::clone(&statistics[0])),
        FileGroup::default().with_statistics(Arc::clone(&statistics[1])),
        FileGroup::new(remaining).with_statistics(Arc::clone(&statistics[2])),
    ];
    let store = Arc::clone(&controlled) as Arc<dyn ObjectStore>;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    assert!(paths.iter().all(|path| cache.get(path).is_none()));

    let load = plan_parquet_files(
        groups,
        &store,
        &cache,
        Some(8),
        ConfigNonZeroUsize::try_new(2)?,
        ParquetPlanning {
            index_hints: IndexHints::Read,
            ..Default::default()
        },
    );
    futures::pin_mut!(load);
    assert!(futures::poll!(&mut load).is_pending());
    assert_eq!(controlled.active.load(Ordering::SeqCst), 2);
    assert_eq!(controlled.requests.load(Ordering::SeqCst), 2);

    // Hold the first file until last so completion order differs from file order.
    for (index, path) in paths.iter().enumerate().skip(1) {
        controlled.gates[path].notify_one();
        assert!(futures::poll!(&mut load).is_pending());
        assert_eq!(controlled.peak.load(Ordering::SeqCst), 2);
        assert_eq!(
            controlled.requests.load(Ordering::SeqCst),
            (index + 2).min(paths.len()),
        );
    }
    controlled.gates[&paths[0]].notify_one();
    let Poll::Ready(result) = futures::poll!(&mut load) else {
        return datafusion_common::internal_err!("all released footer loads must complete");
    };
    let groups = result?;
    assert_eq!(controlled.active.load(Ordering::SeqCst), 0);
    assert_eq!(controlled.peak.load(Ordering::SeqCst), 2);
    assert_eq!(controlled.requests.load(Ordering::SeqCst), paths.len());
    assert_eq!(
        groups.iter().map(FileGroup::len).collect::<Vec<_>>(),
        [3, 0, 2]
    );
    for (group, statistics) in groups.iter().zip(&statistics) {
        assert_eq!(group.file_statistics(None), Some(statistics.as_ref()));
    }
    for (index, file) in groups.iter().flat_map(FileGroup::iter).enumerate() {
        assert_eq!(file.path(), &paths[index]);
        assert_eq!(file.metadata_size_hint, suffix);
        assert_eq!(file.extensions.get::<usize>(), Some(&index));
        let metadata = file
            .extensions
            .get::<ParquetScanMetadata>()
            .expect("row groups");
        assert_eq!(metadata.row_groups.len(), 1);
        assert_eq!(metadata.row_groups[0].num_rows, 3);
        let cached = cache.get(file.path()).expect("cached footer");
        let cached = cached
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParquetMetaData>()
            .expect("Parquet metadata");
        assert!(
            cached
                .parquet_metadata()
                .page_index()
                .is_some_and(|index| index.has_offset_indexes())
        );
    }
    Ok(())
}

#[tokio::test]
async fn planning_reads_hinted_page_indexes_unless_deferred() -> Result<()> {
    let data = one_row_group_file()?;
    let suffix = {
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&Bytes::from(data.clone()))?;
        metadata_suffix(&metadata, data.len() as u64).map(|suffix| suffix as usize)
    };
    let store = Arc::new(InMemory::new());
    let path = Path::from("a.parquet");
    store.put(&path, PutPayload::from(data.clone())).await?;
    let mut file = PartitionedFile::from(store.head(&path).await?);
    file.metadata_size_hint = Some(data.len());
    let store = store as Arc<dyn ObjectStore>;
    for (index_hints, indexed) in [(IndexHints::Read, true), (IndexHints::Defer, false)] {
        let cache =
            CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
        let groups = plan_parquet_files(
            vec![FileGroup::new(vec![file.clone()])],
            &store,
            &cache,
            None,
            ConfigNonZeroUsize::try_new(1)?,
            ParquetPlanning {
                index_hints,
                ..Default::default()
            },
        )
        .await?;
        let cached = cache.get(&path).expect("cached footer");
        let cached = cached
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParquetMetaData>()
            .expect("Parquet metadata");
        assert_eq!(
            cached
                .parquet_metadata()
                .page_index()
                .is_some_and(|index| index.has_offset_indexes()),
            indexed
        );
        // Either way the scan reads the footer and page index in one request.
        assert_eq!(groups[0].files()[0].metadata_size_hint, suffix);
    }
    Ok(())
}

/// The values of the column `name` that planning samples from a file of 3000 rows of 2000
/// distinct names, written with or without dictionaries.
async fn sampled_names(dictionary: bool, renamed: bool, indexed: bool) -> Result<usize> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let field = |name: &str| {
        Field::new(name, DataType::Utf8, !indexed).with_metadata(HashMap::from([(
            datafusion::parquet::arrow::PARQUET_FIELD_ID_META_KEY.to_owned(),
            "2".to_owned(),
        )]))
    };
    let logical_schema = Arc::new(Schema::new(vec![schema.field(0).clone(), field("name")]));
    let schema = Arc::new(Schema::new(vec![
        schema.field(0).clone(),
        field(if renamed { "old_name" } else { "name" }),
    ]));
    let names = (0..3000).map(|i| (indexed || i % 4 != 0).then(|| format!("name {}", i % 2000)));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..3000)),
            Arc::new(StringArray::from_iter(names)),
        ],
    )?;
    let properties = WriterProperties::builder()
        .set_statistics_enabled(datafusion::parquet::file::properties::EnabledStatistics::Chunk)
        .set_offset_index_disabled(!indexed)
        .set_dictionary_enabled(dictionary)
        .build();
    let mut out = vec![];
    let mut writer = ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(properties))?;
    writer.write(&batch)?;
    writer.close()?;
    let store = Arc::new(InMemory::new());
    let path = Path::from("names.parquet");
    store.put(&path, PutPayload::from(out)).await?;
    let files = vec![PartitionedFile::from(store.head(&path).await?)];

    let predicate: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
        false,
        false,
        Arc::new(Column::new("name", 1)),
        Arc::new(Literal::new(ScalarValue::Utf8(Some("%7%".to_string())))),
    ));
    let columns = sampled_columns(&predicate, &logical_schema);
    assert_eq!(columns, vec!["name".to_string()]);
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let sampling = Sampling {
        columns,
        readers: Arc::new(DefaultParquetFileReaderFactory::new(Arc::clone(&store))),
    };
    let groups = plan_parquet_files(
        vec![FileGroup::new(files)],
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(4)?,
        ParquetPlanning {
            sampling: Some(sampling),
            field_id_schema: renamed.then_some(logical_schema),
            ..Default::default()
        },
    )
    .await?;
    let samples = groups[0].files()[0]
        .extensions
        .get::<ColumnSamples>()
        .expect("samples");
    assert!(samples.get("id").is_none());
    assert!(samples.get("old_name").is_none());
    let values = samples.get("name").expect("a sample of name");
    if !indexed && !dictionary {
        assert_eq!(values.null_count(), values.len().div_ceil(4));
    }
    Ok(values.len())
}

#[tokio::test]
async fn planning_samples_string_columns_from_their_dictionaries() -> Result<()> {
    assert_eq!(sampled_names(true, false, true).await?, 2000);
    Ok(())
}

#[tokio::test]
async fn planning_samples_rows_of_string_columns_without_dictionaries() -> Result<()> {
    // Four runs of 256 of the 3000 rows.
    assert_eq!(sampled_names(false, false, true).await?, 1024);
    Ok(())
}

#[test]
fn only_patterns_and_functions_of_one_string_column_are_sampled() {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Utf8View, false),
        Field::new("b", DataType::Utf8View, false),
        Field::new("n", DataType::Int64, false),
    ]);
    let column =
        |name: &str, index: usize| Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>;
    let text = |value: &str| {
        Arc::new(Literal::new(ScalarValue::Utf8View(Some(value.to_string()))))
            as Arc<dyn PhysicalExpr>
    };
    let like = |expr: Arc<dyn PhysicalExpr>, negated: bool| {
        Arc::new(LikeExpr::new(negated, false, expr, text("%x%"))) as Arc<dyn PhysicalExpr>
    };
    assert!(sampled_column(&like(column("a", 0), false), &schema).is_some());
    assert!(sampled_column(&like(column("a", 0), true), &schema).is_some());
    let equals: Arc<dyn PhysicalExpr> =
        Arc::new(BinaryExpr::new(column("a", 0), Operator::Eq, text("x")));
    assert!(sampled_column(&equals, &schema).is_none());
    let two_columns: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        column("a", 0),
        Operator::LikeMatch,
        column("b", 1),
    ));
    assert!(sampled_column(&two_columns, &schema).is_none());
    let number: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        column("n", 2),
        Operator::RegexMatch,
        text("1"),
    ));
    assert!(sampled_column(&number, &schema).is_none());
}

#[test]
fn projected_bytes_follow_iceberg_field_ids_across_renames() -> Result<()> {
    let field = |name: &str, id: i32| {
        Field::new(name, DataType::Int64, false).with_metadata(HashMap::from([(
            datafusion::parquet::arrow::PARQUET_FIELD_ID_META_KEY.to_owned(),
            id.to_string(),
        )]))
    };
    let physical = Arc::new(Schema::new(vec![field("old", 1), field("renamed", 2)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&physical),
        vec![
            Arc::new(Int64Array::from_iter_values(0..8192)),
            Arc::new(Int64Array::from(vec![42; 8192])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), physical, None)?;
    writer.write(&batch)?;
    let footer = writer.close()?;
    let physical = scan_metadata(&footer, None).expect("physical metadata");
    let logical = Schema::new(vec![field("renamed", 1), field("old", 3)]);
    let columns: Arc<[String]> = logical.fields().iter().map(|f| f.name().clone()).collect();
    let mapped = scan_metadata(&footer, Some((&logical, &columns))).expect("mapped metadata");
    let bytes = |m: &ParquetScanMetadata, name| m.read_bytes(0, Some(&[name]));
    assert_ne!(bytes(&physical, "old"), bytes(&physical, "renamed"));
    assert_eq!(bytes(&mapped, "renamed"), bytes(&physical, "old"));
    assert_eq!(bytes(&mapped, "old"), 0);
    assert_eq!(mapped.read_bytes(0, None), physical.read_bytes(0, None));
    Ok(())
}

#[tokio::test]
async fn planning_samples_renamed_fields_under_their_logical_name() -> Result<()> {
    assert_eq!(sampled_names(true, true, true).await?, 2000);
    assert_eq!(sampled_names(false, true, true).await?, 1024);
    Ok(())
}

#[tokio::test]
async fn planning_samples_an_unindexed_plain_string_page() -> Result<()> {
    assert_eq!(sampled_names(false, true, false).await?, 256);
    Ok(())
}

/// `count` files of the same data in `store`, as a scan's files.
async fn same_files(store: &InMemory, data: &Bytes, count: usize) -> Result<Vec<PartitionedFile>> {
    let mut files = vec![];
    for index in 0..count {
        let path = Path::from(format!("{index}.parquet"));
        store.put(&path, PutPayload::from(data.clone())).await?;
        files.push(PartitionedFile::from(store.head(&path).await?));
    }
    Ok(files)
}

/// The files of `groups` that planning read the footer of.
fn planned(groups: &[FileGroup]) -> usize {
    groups
        .iter()
        .flat_map(FileGroup::iter)
        .filter(|file| file.extensions.get::<ParquetScanMetadata>().is_some())
        .count()
}

#[tokio::test]
async fn a_filtered_limit_reads_the_footers_of_a_first_wave() -> Result<()> {
    let data = file_with_bloom_filter(0..1_000)?;
    let store = Arc::new(InMemory::new());
    let files = same_files(&store, &data, 20).await?;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let plan = |limited| {
        let (files, store, cache) = (files.clone(), Arc::clone(&store), Arc::clone(&cache));
        async move {
            plan_parquet_files(
                vec![FileGroup::new(files)],
                &store,
                &cache,
                None,
                ConfigNonZeroUsize::try_new(8)?,
                ParquetPlanning {
                    limited,
                    ..Default::default()
                },
            )
            .await
        }
    };
    // A scan without a limit reads every footer.
    assert_eq!(planned(&plan(false).await?), 20);
    cache.clear();
    // A filtered limit reads those of the files it samples, and keeps every file for its scan.
    let groups = plan(true).await?;
    assert_eq!(groups.iter().map(FileGroup::len).sum::<usize>(), 20);
    assert_eq!(planned(&groups), samples::SAMPLED_FILES);
    assert_eq!(cache.len(), samples::SAMPLED_FILES);
    Ok(())
}

#[tokio::test]
async fn a_filtered_limit_reads_every_footer_when_bloom_filters_narrow_the_scan() -> Result<()> {
    // The value is in none of the files: probing rules each out, and planning probes them all.
    let data = file_with_bloom_filter(1_000_000..1_200_000)?;
    let metadata = ParquetMetaDataReader::new().parse_and_finish(&data)?;
    let filter = Sbbf::read_from_column_chunk(metadata.row_group(0).column(0), &data)?
        .expect("a Bloom filter");
    let wanted = (77_777..)
        .find(|v| !filter.check(v))
        .expect("a ruled-out value");
    let store = Arc::new(InMemory::new());
    let files = same_files(&store, &data, PROBE_SAMPLE_FILES + 6).await?;
    let pruning = id_equals(wanted)?;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let groups = plan_parquet_files(
        vec![FileGroup::new(files)],
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(8)?,
        ParquetPlanning {
            bloom_pruning: Some(&pruning),
            limited: true,
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(groups.iter().map(FileGroup::len).sum::<usize>(), 0);
    assert_eq!(cache.len(), PROBE_SAMPLE_FILES + 6);
    Ok(())
}

/// A file of `values` of an `id` column without a Bloom filter.
fn file_without_bloom_filter(values: Range<i64>) -> Result<Bytes> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(values))],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), schema, None)?;
    writer.write(&batch)?;
    Ok(Bytes::from(writer.into_inner()?))
}

/// Plans `data` in `count` files under a filtered limit whose predicate Bloom filters test, and
/// returns the files and the footers planning read.
async fn plan_lookup_limit(data: Bytes, count: usize) -> Result<(usize, usize)> {
    let store = Arc::new(InMemory::new());
    let files = same_files(&store, &data, count).await?;
    let pruning = id_equals(77_777)?;
    let cache = CacheManager::try_new(&CacheManagerConfig::default())?.get_file_metadata_cache();
    let store = store as Arc<dyn ObjectStore>;
    let groups = plan_parquet_files(
        vec![FileGroup::new(files)],
        &store,
        &cache,
        None,
        ConfigNonZeroUsize::try_new(8)?,
        ParquetPlanning {
            bloom_pruning: Some(&pruning),
            limited: true,
            ..Default::default()
        },
    )
    .await?;
    let files = groups.iter().map(FileGroup::len).sum::<usize>();
    Ok((files, cache.len()))
}

#[tokio::test]
async fn a_filtered_limit_reads_every_footer_where_files_have_bloom_filters_on_its_columns()
-> Result<()> {
    // Every file holds the value, which probing cannot rule out; but the files have filters
    // that their scans test, which planning reads with their footers at once.
    let data = file_with_bloom_filter(0..200_000)?;
    let count = PROBE_SAMPLE_FILES + 6;
    assert_eq!(plan_lookup_limit(data, count).await?, (count, count));
    Ok(())
}

#[tokio::test]
async fn a_filtered_limit_stops_reading_footers_where_files_have_no_bloom_filters() -> Result<()> {
    let data = file_without_bloom_filter(0..200_000)?;
    let count = PROBE_SAMPLE_FILES + 6;
    assert_eq!(
        plan_lookup_limit(data, count).await?,
        (count, PROBE_SAMPLE_FILES)
    );
    Ok(())
}
