use url::Url;

use super::*;
use crate::cache::{IcebergMetadataCacheOptions, with_metadata_cache};
use crate::spec::types::{NestedField, PrimitiveLiteral, PrimitiveType, Type};

/// A scan of a table at `file:///tmp/{table}/`: tests that cache its metadata use their own.
pub(super) fn statistics_fixture(table: &str) -> Result<(IcebergScan, DataFile)> {
    let schema = Schema::builder()
        .with_schema_id(0)
        .with_fields([
            Arc::new(NestedField::optional(
                1,
                "id",
                Type::Primitive(PrimitiveType::Int),
            )),
            Arc::new(NestedField::optional(
                2,
                "score",
                Type::Primitive(PrimitiveType::Double),
            )),
        ])
        .build()
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    let read_scan = IcebergScan::new_empty(
        format!("file:///tmp/{table}/"),
        schema,
        vec![PartitionSpec::unpartitioned_spec()],
        0,
    )?;
    let mut file: DataFile = serde_json::from_value(serde_json::json!({
        "content": "DATA", "file_path": "data.parquet", "file_format": "PARQUET",
        "partition": [], "record_count": 2, "file_size_in_bytes": 100, "partition_spec_id": 0
    }))
    .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    file.lower_bounds = HashMap::from([
        (1, Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(2))),
        (
            2,
            Datum::new(PrimitiveType::Double, PrimitiveLiteral::Double(2.5.into())),
        ),
    ]);
    file.upper_bounds = file.lower_bounds.clone();
    file.null_value_counts = HashMap::from([(1, 0), (2, 0)]);
    Ok((read_scan, file))
}

#[test]
fn partitions_of_equal_floats_keep_their_own_defaults() -> Result<()> {
    let (scan, file) = statistics_fixture("float_partitions")?;
    let spec = PartitionSpec::builder()
        .with_spec_id(1)
        .add_field_with_id(2, 1000, "score", Transform::Identity)
        .build();
    let specs = [PartitionSpec::unpartitioned_spec(), spec];
    let in_partition = |value: f64| DataFile {
        partition: vec![Some(Literal::Primitive(PrimitiveLiteral::Double(
            value.into(),
        )))],
        partition_spec_id: 1,
        ..file.clone()
    };
    let mut memo = PartitionDefaultsMemo::default();
    let negative = memo.of(&in_partition(-0.0), &specs, &scan.schema)?;
    let positive = memo.of(&in_partition(0.0), &specs, &scan.schema)?;
    assert_ne!(negative, positive);
    assert_eq!(
        positive,
        IdentityPartitionDefaults::from_file(&in_partition(0.0), &specs, &scan.schema)?
    );
    Ok(())
}

#[test]
fn files_record_their_buckets_by_each_column_their_spec_buckets() -> Result<()> {
    let schema = Schema::builder()
        .with_schema_id(0)
        .with_fields([
            Arc::new(NestedField::optional(
                1,
                "id",
                Type::Primitive(PrimitiveType::Long),
            )),
            Arc::new(NestedField::optional(
                2,
                "name",
                Type::Primitive(PrimitiveType::String),
            )),
        ])
        .build()
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    let spec = |id: i32, fields: &[(i32, Transform)]| {
        fields
            .iter()
            .enumerate()
            .fold(
                PartitionSpec::builder().with_spec_id(id),
                |spec, (index, (source, transform))| {
                    spec.add_field_with_id(
                        *source,
                        1000 + index as i32,
                        format!("p{index}"),
                        *transform,
                    )
                },
            )
            .build()
    };
    let specs = vec![
        PartitionSpec::unpartitioned_spec(),
        spec(1, &[(1, Transform::Bucket(16)), (2, Transform::Identity)]),
        spec(2, &[(1, Transform::Bucket(8)), (2, Transform::Bucket(4))]),
        // A column bucketed twice holds no single bucket of either.
        spec(3, &[(1, Transform::Bucket(16)), (1, Transform::Bucket(8))]),
    ];
    let scan = IcebergScan::new_empty("file:///tmp/buckets/", schema, specs, 2)?;
    let buckets = |spec_id: i32, partition: Vec<Option<PrimitiveLiteral>>| -> Result<_> {
        let mut file: DataFile = serde_json::from_value(serde_json::json!({
            "content": "DATA", "file_path": "data.parquet", "file_format": "PARQUET",
            "partition": [], "record_count": 2, "file_size_in_bytes": 100,
            "partition_spec_id": spec_id
        }))
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
        file.partition = partition
            .into_iter()
            .map(|value| value.map(Literal::Primitive))
            .collect();
        Ok(scan
            .file_buckets(&file)
            .0
            .into_iter()
            .map(|b| (b.column, b.function, b.count, b.bucket))
            .collect::<Vec<_>>())
    };
    let bucket = |column: &str, function: &str, count, bucket| {
        (column.to_string(), function.to_string(), count, bucket)
    };
    let int = |value| Some(PrimitiveLiteral::Int(value));
    assert_eq!(buckets(0, vec![])?, []);
    assert_eq!(
        buckets(1, vec![int(5), Some(PrimitiveLiteral::String("x".into()))])?,
        [bucket("id", "iceberg.bucket(long)", 16, Some(5))]
    );
    // NULLs fall in no bucket.
    assert_eq!(
        buckets(1, vec![None, None])?,
        [bucket("id", "iceberg.bucket(long)", 16, None)]
    );
    // A bucket out of range is not trusted.
    assert_eq!(buckets(1, vec![int(16), None])?, []);
    assert_eq!(
        buckets(2, vec![int(3), int(1)])?,
        [
            bucket("id", "iceberg.bucket(long)", 8, Some(3)),
            bucket("name", "iceberg.bucket(string)", 4, Some(1)),
        ]
    );
    assert_eq!(buckets(3, vec![int(3), int(3)])?, []);
    // A spec the scan does not know.
    assert_eq!(buckets(9, vec![int(3)])?, []);
    Ok(())
}

/// Serves the scan's table from an in-memory store whose single snapshot holds `files`,
/// and returns the store so that a test can remove the metadata again.
async fn commit_data_files(
    scan: &mut IcebergScan,
    context: &datafusion::prelude::SessionContext,
    spec: PartitionSpec,
    files: Vec<DataFile>,
) -> Result<StoreContext> {
    commit_files(scan, context, spec, files, vec![]).await
}

/// Serves the scan's table from an in-memory store whose single snapshot holds `files` and
/// the later `delete_files`, and returns the store.
#[expect(clippy::expect_used)]
async fn commit_files(
    scan: &mut IcebergScan,
    context: &datafusion::prelude::SessionContext,
    spec: PartitionSpec,
    files: Vec<DataFile>,
    delete_files: Vec<DataFile>,
) -> Result<StoreContext> {
    use object_store::ObjectStoreExt;
    use object_store::path::Path;

    use crate::spec::manifest::{ManifestMetadata, ManifestWriterBuilder};
    use crate::spec::manifest_list::ManifestListWriter;
    use crate::spec::snapshots::{Operation, SnapshotBuilder, Summary};
    use crate::spec::{FormatVersion, ManifestContentType};

    let table_url = Url::parse(scan.table_uri()).expect("table URL");
    let store = Arc::new(object_store::memory::InMemory::new());
    context.register_object_store(&table_url, store.clone());
    let store_context = StoreContext::new(store, &table_url)?;
    let mut list = ManifestListWriter::new();
    let manifests = [
        ("manifest.avro", ManifestContentType::Data, files, 1),
        (
            "delete-manifest.avro",
            ManifestContentType::Deletes,
            delete_files,
            2,
        ),
    ];
    for (path, content, files, sequence_number) in manifests {
        if files.is_empty() {
            continue;
        }
        let mut writer = ManifestWriterBuilder::new(
            Some(1),
            None,
            ManifestMetadata::new(
                Arc::new(scan.schema.clone()),
                0,
                spec.clone(),
                FormatVersion::V2,
                content,
            ),
        )
        .build();
        for file in files {
            writer.add(file);
        }
        let bytes = writer.to_avro_bytes_v2().expect("manifest bytes");
        store_context
            .prefixed
            .put(&Path::from(path), bytes.into())
            .await?;
        list.append(
            writer
                .into_manifest_file(path.into(), sequence_number, 1)
                .expect("manifest file"),
        );
    }
    let bytes = list.to_bytes(FormatVersion::V2).expect("manifest list");
    store_context
        .prefixed
        .put(&Path::from("list.avro"), bytes.into())
        .await?;
    scan.snapshot = Some(
        SnapshotBuilder::new()
            .with_snapshot_id(1)
            .with_sequence_number(2)
            .with_manifest_list("list.avro")
            .with_summary(Summary::new(Operation::Append))
            .build()
            .expect("snapshot"),
    );
    Ok(store_context)
}

/// A store that counts the GETs of each path and holds those of paths ending in `held`
/// until released, as a slow object server would before it sends headers.
#[derive(Debug)]
struct HeldGetStore {
    inner: Arc<dyn object_store::ObjectStore>,
    held: &'static str,
    release: tokio::sync::Semaphore,
    gets: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}

impl HeldGetStore {
    fn gets(&self, suffix: &str) -> usize {
        let gets = self
            .gets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (gets.iter())
            .filter(|(path, _)| path.ends_with(suffix))
            .map(|(_, n)| n)
            .sum()
    }
}

impl std::fmt::Display for HeldGetStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldGetStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for HeldGetStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        {
            let mut gets = self
                .gets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *gets.entry(location.to_string()).or_default() += 1;
        }
        if location.as_ref().ends_with(self.held) {
            let _released = self.release.acquire().await;
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Two scans of one snapshot wait on the same manifest GET; cancelling the scan that started
/// it leaves the GET to the other rather than sending a second one.
#[tokio::test]
async fn cancelling_one_scan_keeps_the_manifest_read_another_awaits() -> Result<()> {
    use datafusion::prelude::{SessionConfig, SessionContext};

    let cache = Arc::new(IcebergMetadataCache::new(&Default::default()));
    let context =
        SessionContext::new_with_config(SessionConfig::new().with_extension(Arc::clone(&cache)));
    let (mut scan, file) = statistics_fixture("shared-manifest-read")?;
    let written = commit_data_files(
        &mut scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        vec![file],
    )
    .await?;
    let store = Arc::new(HeldGetStore {
        inner: Arc::clone(&written.base),
        held: "manifest.avro",
        release: tokio::sync::Semaphore::new(0),
        gets: Default::default(),
    });
    let table_url = Url::parse(scan.table_uri()).map_err(external_error)?;
    context.register_object_store(&table_url, Arc::clone(&store) as _);

    let plan = |scan: IcebergScan| {
        let state = context.state();
        tokio::spawn(async move {
            scan.plan_files(&state, &[], None)
                .await
                .map(|p| p.tasks.len())
        })
    };
    let wait = |n: usize| {
        let store = Arc::clone(&store);
        async move {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                while store.gets("manifest.avro") < n {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
            })
            .await
            .map_err(external_error)
        }
    };
    let first = plan(scan.clone());
    wait(1).await?;
    let second = plan(scan.clone());
    // Both scans hold the manifest's read before the first goes away.
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while cache.manifests.callers_in_flight() < 2 {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await
    .map_err(external_error)?;
    first.abort();
    assert!(first.await.is_err_and(|e| e.is_cancelled()));
    // A restarted read would start at once, so a short wait shows whether one did.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(store.gets("manifest.avro"), 1);

    store.release.add_permits(16);
    let tasks = second.await.map_err(external_error)??;
    assert_eq!(tasks, 1);
    assert_eq!(store.gets("manifest.avro"), 1);
    assert_eq!(store.gets("list.avro"), 1);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn foreground_scan_reuses_manifests_prefetched_by_catalog_refresh() -> Result<()> {
    use datafusion::prelude::{SessionConfig, SessionContext};
    use object_store::ObjectStoreExt;
    use object_store::path::Path;

    let cache = Arc::new(IcebergMetadataCache::new(&Default::default()));
    let context =
        SessionContext::new_with_config(SessionConfig::new().with_extension(Arc::clone(&cache)));
    let (mut scan, file) = statistics_fixture("catalog-refresh")?;
    let store = commit_data_files(
        &mut scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        vec![file],
    )
    .await?;
    // Catalogs name the table by its recorded location, without the scan's trailing slash.
    cache.prefetch_refreshed_snapshot(
        Url::parse(scan.table_uri().trim_end_matches('/')).map_err(external_error)?,
        Arc::clone(&store.base),
        "list.avro",
        scan.format_version,
        Arc::clone(&scan.schema_history),
    )?;
    // Let both in-memory prefetch tasks finish, then require planning to use their entries.
    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    for path in ["list.avro", "manifest.avro"] {
        store.prefixed.delete(&Path::from(path)).await?;
    }
    assert_eq!(
        scan.plan_files(&context.state(), &[], None)
            .await?
            .tasks
            .len(),
        1
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn pruned_manifests_stay_cold_until_requested_unless_prefetch_is_enabled() -> Result<()> {
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};

    for (options, warmed) in [
        (IcebergMetadataCacheOptions::default(), false),
        (
            IcebergMetadataCacheOptions {
                manifest_prefetch: true,
                ..Default::default()
            },
            true,
        ),
    ] {
        let (mut scan, mut file) = statistics_fixture("manifest-demand")?;
        let spec = PartitionSpec::builder()
            .with_spec_id(0)
            .add_field_with_id(1, 1000, "id", Transform::Identity)
            .build();
        scan.partition_specs = vec![spec.clone()];
        file.partition = vec![Some(Literal::Primitive(PrimitiveLiteral::Int(2)))];
        let cache = Arc::new(IcebergMetadataCache::new(&options));
        let context = SessionContext::new_with_config(
            SessionConfig::new().with_extension(Arc::clone(&cache)),
        );
        let store = commit_data_files(&mut scan, &context, spec, vec![file]).await?;
        let state = context.state();
        let files = scan.load_snapshot_files(&cache, &store).await?;
        let manifest = &files.data_manifests()[0];

        let miss = scan
            .plan_files(&state, &[col("id").eq(lit(3))], None)
            .await?;
        assert!(miss.tasks.is_empty());
        // The prefetch, if any, waits for the manifest decoding of other tests, which a
        // sleep in paused time would not.
        files.prefetched().await?;
        assert_eq!(
            manifest.cached_files(&cache.manifests).await.is_some(),
            warmed
        );

        let hit = scan
            .plan_files(&state, &[col("id").eq(lit(2))], None)
            .await?;
        assert_eq!(hit.tasks.len(), 1);
        assert!(manifest.cached_files(&cache.manifests).await.is_some());
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn merge_on_read_update_prunes_files_without_renumbering_rows() -> Result<()> {
    use datafusion::arrow::array::{Float64Array, Int32Array, Int64Array};
    use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};
    use datafusion::physical_plan::collect;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use lakeserve_common_datafusion::logical_expr::ExprWithSource;
    use lakeserve_source::datasource::{RowLevelTarget, UpdateAssignment, UpdateInfo};
    use object_store::ObjectStoreExt;
    use object_store::path::Path;
    use parquet::arrow::ArrowWriter;

    use crate::logical::IcebergTableSource;
    use crate::logical::row_level::target_scan;
    use crate::logical::update::expand_update_node;

    let (mut scan, file) = statistics_fixture("mor-update-pruning")?;
    let metadata: crate::spec::TableMetadata = serde_json::from_value(serde_json::json!({
        "format-version": 2, "location": scan.table_uri(), "last-updated-ms": 0,
        "last-column-id": 2, "schemas": [scan.schema], "current-schema-id": 0,
        "properties": {"write.update.mode": "merge-on-read"}
    }))
    .expect("metadata");
    scan.row_level_options = (&metadata).into();
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    let mut files = Vec::new();
    let mut objects = Vec::new();
    for (name, ids) in [("a.parquet", vec![1, 2, 3, 4]), ("b.parquet", vec![10, 11])] {
        let mut file = file.clone();
        file.file_path = name.into();
        file.record_count = ids.len() as u64;
        file.lower_bounds.insert(
            1,
            Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(ids[0])),
        );
        file.upper_bounds.insert(
            1,
            Datum::new(
                PrimitiveType::Int,
                PrimitiveLiteral::Int(*ids.last().expect("ids")),
            ),
        );
        let batch = RecordBatch::try_new(
            Arc::clone(&scan.arrow_schema),
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(Float64Array::from(vec![2.5; ids.len()])),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
        writer.write(&batch)?;
        let bytes = writer.into_inner()?;
        file.file_size_in_bytes = bytes.len() as u64;
        files.push(file);
        objects.push((name, bytes));
    }
    let store = commit_data_files(
        &mut scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        files,
    )
    .await?;
    for (name, bytes) in objects {
        store.prefixed.put(&Path::from(name), bytes.into()).await?;
    }
    let target =
        LogicalPlanBuilder::scan("t", Arc::new(IcebergTableSource::new(Arc::new(scan))), None)?
            .build()?;
    for (predicate, count) in [
        (Some(col("id").eq(lit(2))), 1),
        (Some(col("id").eq(lit(99))), 0),
        (None, 2),
    ] {
        let expanded = expand_update_node(UpdateInfo {
            target_plan: Arc::new(target.clone()),
            target: RowLevelTarget {
                table_name: vec!["t".into()],
                format: "iceberg".into(),
                location: metadata.location.clone(),
                partition_by: vec![],
                options: vec![],
                lakehouse_table: None,
            },
            condition: predicate.map(|expr| ExprWithSource::new(expr, None)),
            assignments: vec![UpdateAssignment {
                column: "score".into(),
                value: lit(9.0),
            }],
            input_schema: Arc::clone(target.schema()),
            resolved_target_field_names: vec!["id".into(), "score".into()],
            case_sensitive: true,
            generated_column_exprs: vec![],
        })?;
        let selected = target_scan(&expanded)?;
        let state = context.state();
        let planned = Arc::new(selected.plan_files(&state, &[], None).await?);
        assert_eq!(planned.tasks.len(), count);
        assert!(planned.tasks.iter().all(|task| task.residual.is_empty()));
        if count == 1 {
            assert_eq!(planned.tasks[0].data_file.file_path, "a.parquet");
            let plan = selected
                .create_physical_plan(&state, None, &[], None, Some(planned))
                .await?;
            let batches = collect(plan, context.task_ctx()).await?;
            let batch = datafusion::arrow::compute::concat_batches(&selected.schema(), &batches)?;
            let ids = batch
                .column_by_name("id")
                .expect("ids")
                .as_any()
                .downcast_ref::<Int32Array>()
                .expect("int ids");
            let positions = batch
                .column_by_name(lakeserve_source::datasource::MERGE_ROW_INDEX_COLUMN)
                .expect("positions")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("long positions");
            assert_eq!(ids.values().as_ref(), &[1, 2, 3, 4]);
            assert_eq!(positions.values().as_ref(), &[0, 1, 2, 3]);
        }
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn required_input_file_metadata_preserves_scans_and_source_refinements() -> Result<()> {
    use datafusion::arrow::array::{Float64Array, Int32Array};
    use datafusion::prelude::{SessionConfig, SessionContext};
    use lakeserve_source::datasource::MergeCapableSource;
    use object_store::ObjectStoreExt;
    use object_store::path::Path;
    use parquet::arrow::ArrowWriter;

    use crate::logical::IcebergTableSource;

    let (mut read_scan, mut file) = statistics_fixture("required-input-file-metadata")?;
    assert!(!read_scan.input_file_metadata_required());
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    let batch = RecordBatch::try_new(
        Arc::clone(&read_scan.arrow_schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 2])),
            Arc::new(Float64Array::from(vec![2.5, 2.5])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
    writer.write(&batch)?;
    let bytes = writer.into_inner()?;
    file.file_size_in_bytes = bytes.len() as u64;
    let path = Path::from(file.file_path.as_str());
    let store = commit_data_files(
        &mut read_scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        vec![file],
    )
    .await?;
    store.prefixed.put(&path, bytes.into()).await?;
    let state = context.state();
    let planned = Arc::new(read_scan.plan_files(&state, &[], None).await?);
    let source = IcebergTableSource::new(Arc::new(read_scan)).prepare(Arc::clone(&planned));
    let marked = source.with_input_file_metadata_required();
    assert!(!source.scan().input_file_metadata_required());
    assert!(marked.scan().input_file_metadata_required());
    assert!(Arc::ptr_eq(
        &planned,
        &marked.prepared(&[], None).expect("prepared scan")
    ));
    assert!(Arc::ptr_eq(
        marked.scan(),
        marked.with_input_file_metadata_required().scan()
    ));
    assert_eq!(
        source.scan().metadata_aggregate_enabled(),
        marked.scan().metadata_aggregate_enabled()
    );
    let prepared_again = marked.prepare(Arc::clone(&planned));
    assert!(prepared_again.scan().input_file_metadata_required());
    for refined in [
        marked.with_file_column("_file")?,
        marked.with_row_index_column("_row")?,
    ] {
        assert!(
            refined
                .downcast_ref::<IcebergTableSource>()
                .expect("Iceberg source")
                .scan()
                .input_file_metadata_required()
        );
    }
    for projection in [vec![], vec![0]] {
        let ordinary = source
            .scan()
            .create_physical_plan(
                &state,
                Some(&projection),
                &[],
                None,
                Some(Arc::clone(&planned)),
            )
            .await?;
        assert!(ordinary.is::<IcebergMetadataScanExec>());
        let required = marked
            .scan()
            .create_physical_plan(
                &state,
                Some(&projection),
                &[],
                None,
                Some(Arc::clone(&planned)),
            )
            .await?;
        assert!(required.is::<datafusion::datasource::source::DataSourceExec>());
        assert_eq!(
            required.schema().as_ref(),
            &source.scan().schema().project(&projection)?
        );
        // Synthetic constants have non-nullable literal fields rather than file field IDs.
        let constant_schema = ArrowSchema::new(
            projection
                .iter()
                .map(|&index| {
                    let schema = source.scan().schema();
                    let field = schema.field(index);
                    datafusion::arrow::datatypes::Field::new(
                        field.name(),
                        field.data_type().clone(),
                        false,
                    )
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(ordinary.schema().as_ref(), &constant_schema);
    }
    Ok(())
}

/// The scan of `id` in the files of `files` under `table`, each a file of the fixture with
/// its value of `id` and its number of rows, as the table's source plans it.
async fn constant_files_scan(
    table: &str,
    files: &[(i32, u64)],
) -> Result<(Arc<dyn ExecutionPlan>, datafusion::prelude::SessionContext)> {
    use datafusion::prelude::{SessionConfig, SessionContext};

    use crate::logical::IcebergTableSource;

    let (mut read_scan, file) = statistics_fixture(table)?;
    let files = files
        .iter()
        .enumerate()
        .map(|(index, (id, rows))| {
            let mut file = file.clone();
            file.file_path = format!("data-{index}.parquet");
            file.record_count = *rows;
            file.lower_bounds.insert(
                1,
                Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(*id)),
            );
            file.upper_bounds = file.lower_bounds.clone();
            file
        })
        .collect();
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    commit_data_files(
        &mut read_scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        files,
    )
    .await?;
    let state = context.state();
    let planned = Arc::new(read_scan.plan_files(&state, &[], None).await?);
    let source = IcebergTableSource::new(Arc::new(read_scan)).prepare(Arc::clone(&planned));
    let plan = source
        .scan()
        .create_physical_plan(&state, Some(&vec![0]), &[], None, Some(planned))
        .await?;
    Ok((plan, context))
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn files_of_constants_are_read_from_one_in_memory_scan() -> Result<()> {
    use datafusion::arrow::array::Int32Array;
    use datafusion::physical_plan::collect;

    let (plan, context) = constant_files_scan("constant-files", &[(3, 1), (1, 2), (2, 1)]).await?;
    let scan = plan
        .downcast_ref::<IcebergMetadataScanExec>()
        .expect("metadata scan");
    assert!(
        scan.input()
            .is::<datafusion::datasource::source::DataSourceExec>()
    );
    let batches = collect(plan, context.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.column(0).as_ref(),
        &Int32Array::from(vec![1, 1, 2, 3]) as &dyn Array
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn rows_of_constants_beyond_the_memory_budget_are_generated() -> Result<()> {
    use datafusion::physical_plan::collect;

    let large = CONSTANT_ROWS_IN_MEMORY as u64 + 1;
    let (plan, context) =
        constant_files_scan("constant-files-large", &[(1, 2), (2, large)]).await?;
    let scan = plan
        .downcast_ref::<IcebergMetadataScanExec>()
        .expect("metadata scan");
    assert!(scan.input().is::<UnionExec>());
    assert_eq!(scan.input().children().len(), 2);
    let rows = collect(plan, context.task_ctx())
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    assert_eq!(rows as u64, large + 2);
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn an_aggregate_that_only_groups_reads_each_constant_once() -> Result<()> {
    use datafusion::arrow::array::Int32Array;
    use datafusion::config::ConfigOptions;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::collect;

    use crate::physical_plan::metadata_scan_exec::DistinctMetadataRows;

    let large = CONSTANT_ROWS_IN_MEMORY as u64 + 1;
    let (plan, context) = constant_files_scan(
        "constant-files-distinct",
        &[(1, 2), (2, 3), (1, 1), (3, large)],
    )
    .await?;
    let schema = plan.schema();
    let group = PhysicalGroupBy::new_single(vec![(
        col(schema.field(0).name(), &schema)?,
        schema.field(0).name().clone(),
    )]);
    let aggregate: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
        AggregateMode::Single,
        group,
        vec![],
        vec![],
        Arc::clone(&plan),
        Arc::clone(&schema),
    )?);
    let optimized = DistinctMetadataRows.optimize(aggregate, &ConfigOptions::default())?;
    let scan = optimized.children()[0]
        .downcast_ref::<IcebergMetadataScanExec>()
        .expect("metadata scan");
    assert_eq!(
        optimized.children()[0]
            .output_partitioning()
            .partition_count(),
        plan.output_partitioning().partition_count()
    );
    let generated = &scan.input().children()[1];
    assert!(generated.children()[0].is::<PlaceholderRowExec>());
    let read = collect(Arc::clone(scan.input()), context.task_ctx())
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    assert_eq!(read, 3);
    let batches = collect(optimized, context.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    let mut values = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .expect("int column")
        .values()
        .to_vec();
    values.sort_unstable();
    assert_eq!(values, vec![1, 2, 3]);
    Ok(())
}

#[test]
fn statistics_are_built_only_for_the_columns_asked_for() -> Result<()> {
    let (read_scan, file) = statistics_fixture("statistics")?;
    let stats = read_scan.create_file_statistics(&file, &StatisticsColumns::of(2, &[0]));
    assert_eq!(
        stats.column_statistics[0].min_value,
        Precision::Exact(ScalarValue::Int32(Some(2)))
    );
    assert_eq!(stats.column_statistics[1], ColumnStatistics::new_unknown());
    assert_eq!(stats.num_rows, Precision::Exact(2));
    Ok(())
}

#[test]
fn a_column_read_as_views_has_bounds_of_its_type() -> Result<()> {
    let schema = Schema::builder()
        .with_schema_id(0)
        .with_fields([Arc::new(NestedField::optional(
            1,
            "name",
            Type::Primitive(PrimitiveType::String),
        ))])
        .build()
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    let read_scan = IcebergScan::new_empty(
        "file:///tmp/statistics/",
        schema,
        vec![PartitionSpec::unpartitioned_spec()],
        0,
    )?
    .with_string_views(true);
    assert_eq!(read_scan.schema().field(0).data_type(), &DataType::Utf8View);
    let mut file: DataFile = serde_json::from_value(serde_json::json!({
        "content": "DATA", "file_path": "data.parquet", "file_format": "PARQUET",
        "partition": [], "record_count": 2, "file_size_in_bytes": 100, "partition_spec_id": 0
    }))
    .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    file.lower_bounds = HashMap::from([(
        1,
        Datum::new(
            PrimitiveType::String,
            PrimitiveLiteral::String("a".to_string()),
        ),
    )]);
    file.upper_bounds = file.lower_bounds.clone();
    let stats = read_scan.create_file_statistics(&file, &StatisticsColumns::All);
    assert_eq!(
        stats.column_statistics[0].min_value,
        // String bounds may be truncated: inexact, but of the column's type.
        Precision::Inexact(ScalarValue::Utf8View(Some("a".to_string())))
    );
    Ok(())
}

#[test]
fn floating_bounds_require_a_known_zero_nan_count() -> Result<()> {
    let (read_scan, mut file) = statistics_fixture("statistics")?;
    for nan_count in [None, Some(1), Some(0)] {
        file.nan_value_counts = nan_count.map(|count| (2, count)).into_iter().collect();
        let expected = if nan_count == Some(0) {
            Precision::Exact(ScalarValue::Float64(Some(2.5)))
        } else {
            Precision::Absent
        };
        for stats in [
            read_scan.create_file_statistics(&file, &StatisticsColumns::All),
            read_scan.aggregate_statistics(&[file.clone()], &StatisticsColumns::All),
        ] {
            assert_eq!(stats.column_statistics[1].min_value, expected);
            assert_eq!(stats.column_statistics[1].max_value, expected);
        }
    }
    Ok(())
}

#[test]
fn aggregate_statistics_require_complete_optional_metrics() -> Result<()> {
    let (read_scan, file) = statistics_fixture("statistics")?;
    let mut missing = file.clone();
    missing.lower_bounds.clear();
    missing.upper_bounds.clear();
    missing.null_value_counts.clear();
    for files in [[file.clone(), missing.clone()], [missing, file]] {
        let stats = read_scan.aggregate_statistics(&files, &StatisticsColumns::All);
        assert_eq!(stats.num_rows, Precision::Exact(4));
        for column in stats.column_statistics {
            assert_eq!(column.null_count, Precision::Absent);
            assert_eq!(column.min_value, Precision::Absent);
            assert_eq!(column.max_value, Precision::Absent);
        }
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn ineligible_metadata_aggregates_do_not_read_manifests() -> Result<()> {
    use datafusion::functions_aggregate::expr_fn::{count, min, sum};
    use datafusion::logical_expr::expr::NullTreatment;
    use datafusion::logical_expr::{ExprFunctionExt, LogicalPlan, LogicalPlanBuilder};
    use datafusion::prelude::{SessionContext, col, lit};
    use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;

    use crate::logical::{IcebergMetadataAggregateRewriter, IcebergTableSource};
    use crate::spec::snapshots::{Operation, SnapshotBuilder, Summary};

    let (mut read_scan, _) = statistics_fixture("statistics")?;
    read_scan.snapshot = Some(
        SnapshotBuilder::new()
            .with_snapshot_id(1)
            .with_sequence_number(1)
            .with_manifest_list("missing-list.avro")
            .with_summary(Summary::new(Operation::Append))
            .build()
            .expect("snapshot"),
    );
    let context = SessionContext::new();
    context.register_object_store(
        &Url::parse(read_scan.table_uri()).expect("table URL"),
        Arc::new(object_store::memory::InMemory::new()),
    );
    let state = context.state();
    assert!(read_scan.plan_files(&state, &[], None).await.is_err());
    let source = Arc::new(IcebergTableSource::new(Arc::new(read_scan.clone())));
    let input = LogicalPlanBuilder::scan("t", source, None)?.build()?;
    let mut plans = vec![];
    for (name, groups, expressions) in [
        ("grouping", vec![col("id")], vec![count(lit(1))]),
        ("unsupported function", vec![], vec![sum(col("id"))]),
        (
            "filtered aggregate",
            vec![],
            vec![count(lit(1)).filter(col("id").gt(lit(1))).build()?],
        ),
        (
            "ordered aggregate",
            vec![],
            vec![
                min(col("id"))
                    .order_by(vec![col("id").sort(true, true)])
                    .build()?,
            ],
        ),
        (
            "null treatment",
            vec![],
            vec![
                min(col("id"))
                    .null_treatment(NullTreatment::IgnoreNulls)
                    .build()?,
            ],
        ),
    ] {
        plans.push((
            name,
            LogicalPlanBuilder::from(input.clone())
                .aggregate(groups, expressions)?
                .build()?,
        ));
    }
    let mut limited = input.clone();
    let LogicalPlan::TableScan(scan) = &mut limited else {
        unreachable!("scan fixture");
    };
    scan.fetch = Some(1);
    let filtered = LogicalPlanBuilder::from(input)
        .filter(col("id").gt(lit(1)))?
        .build()?;
    for (name, input) in [("fetch", limited), ("logical filter", filtered)] {
        plans.push((
            name,
            LogicalPlanBuilder::from(input)
                .aggregate(Vec::<Expr>::new(), vec![count(lit(1))])?
                .build()?,
        ));
    }
    for (name, scan) in [
        (
            "file metadata",
            read_scan.clone().with_file_column("_file")?,
        ),
        (
            "row metadata",
            read_scan.clone().with_row_index_column("_row")?,
        ),
        (
            "copy-on-write candidates",
            read_scan.select_copy_on_write_candidates(col("id").gt(lit(1))),
        ),
    ] {
        let source = Arc::new(IcebergTableSource::new(Arc::new(scan)));
        plans.push((
            name,
            LogicalPlanBuilder::scan("t", source, None)?
                .aggregate(Vec::<Expr>::new(), vec![count(lit(1))])?
                .build()?,
        ));
    }
    for (name, plan) in plans {
        IcebergMetadataAggregateRewriter
            .rewrite(plan, &state)
            .await
            .map_err(|error| error.context(name))?;
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn filtered_counts_prune_only_files_outside_every_filter() -> Result<()> {
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::functions_aggregate::expr_fn::count_distinct;
    use datafusion::logical_expr::{ExprFunctionExt, LogicalPlan, LogicalPlanBuilder};
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};
    use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;

    use crate::logical::{IcebergMetadataAggregateRewriter, IcebergTableSource};

    let (mut scan, file) = statistics_fixture("filtered-count-files")?;
    let context =
        SessionContext::new_with_config(crate::cache::with_planned_files(SessionConfig::new()));
    let mut other = file.clone();
    other.file_path = "other.parquet".to_owned();
    other
        .lower_bounds
        .insert(1, Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(5)));
    other.upper_bounds = other.lower_bounds.clone();
    commit_data_files(
        &mut scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        vec![file, other],
    )
    .await?;
    let input =
        LogicalPlanBuilder::scan("t", Arc::new(IcebergTableSource::new(Arc::new(scan))), None)?
            .project([col("id").alias("k"), col("score")])?
            .build()?;
    for (keys, files, restricted) in [([2, 9], 1, true), ([2, 5], 2, false), ([7, 9], 0, true)] {
        let expressions = keys
            .into_iter()
            .map(|k| {
                count_distinct(col("score"))
                    .filter(col("k").eq(lit(k)))
                    .build()
            })
            .collect::<Result<Vec<_>>>()?;
        let plan = LogicalPlanBuilder::from(input.clone())
            .aggregate(Vec::<Expr>::new(), expressions)?
            .build()?;
        let rewritten = IcebergMetadataAggregateRewriter
            .rewrite(plan, &context.state())
            .await?;
        let mut counts = vec![];
        rewritten.data.apply(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                assert_eq!(!scan.filters.is_empty(), restricted);
                let source = scan
                    .source
                    .downcast_ref::<IcebergTableSource>()
                    .expect("Iceberg");
                let planned = source.prepared(&scan.filters, None).expect("prepared scan");
                counts.push(planned.tasks.len());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(counts, [files]);
    }
    Ok(())
}

#[tokio::test]
async fn grouped_distinct_requires_the_same_value_and_nullness_in_every_file() -> Result<()> {
    use datafusion::functions_aggregate::expr_fn::count_distinct;
    use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder};
    use datafusion::prelude::{SessionConfig, SessionContext, col};
    use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;

    use crate::logical::{IcebergMetadataAggregateRewriter, IcebergTableSource};

    for (label, nulls, second_id, expected) in [
        ("uniform", [0, 0], 2, Some(1)),
        ("null", [2, 2], 2, Some(0)),
        ("mixed_null", [1, 0], 2, None),
        ("two", [0, 0], 3, None),
    ] {
        let (mut scan, file) = statistics_fixture(&format!("grouped-distinct-{label}"))?;
        let mut files = [file.clone(), file];
        for (i, file) in files.iter_mut().enumerate() {
            file.file_path = format!("part-{i}.parquet");
            file.null_value_counts.insert(1, nulls[i]);
        }
        let bound = Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(second_id));
        files[1].lower_bounds.insert(1, bound.clone());
        files[1].upper_bounds.insert(1, bound);
        let context =
            SessionContext::new_with_config(crate::cache::with_planned_files(SessionConfig::new()));
        commit_data_files(
            &mut scan,
            &context,
            PartitionSpec::unpartitioned_spec(),
            files.to_vec(),
        )
        .await?;
        let plan =
            LogicalPlanBuilder::scan("t", Arc::new(IcebergTableSource::new(Arc::new(scan))), None)?
                .aggregate([col("score")], [count_distinct(col("id"))])?
                .build()?;
        let schema = Arc::clone(plan.schema());
        let rewritten = IcebergMetadataAggregateRewriter
            .rewrite(plan, &context.state())
            .await?
            .data;
        assert_eq!(rewritten.schema(), &schema);
        if let Some(value) = expected {
            let LogicalPlan::Projection(p) = rewritten else {
                return datafusion_common::internal_err!("expected a projection for {label}");
            };
            let Expr::Alias(alias) = &p.expr[1] else {
                return datafusion_common::internal_err!("missing output alias");
            };
            assert_eq!(
                alias.expr.as_ref(),
                &Expr::Literal(ScalarValue::Int64(Some(value)), None)
            );
            let LogicalPlan::Aggregate(grouping) = p.input.as_ref() else {
                return datafusion_common::internal_err!("missing grouping");
            };
            assert!(grouping.aggr_expr.is_empty());
        } else {
            assert!(matches!(rewritten, LogicalPlan::Aggregate(_)));
        }
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::expect_used)]
async fn metadata_aggregate_reuses_file_plan_for_partial_and_fallback() -> Result<()> {
    use datafusion::arrow::array::{Float64Array, Int32Array};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::functions_aggregate::expr_fn::{count, min, sum};
    use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder};
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};
    use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;
    use lakeserve_source::datasource::MergeCapableSource;
    use object_store::ObjectStoreExt;
    use object_store::path::Path;
    use parquet::arrow::ArrowWriter;

    use crate::logical::{IcebergMetadataAggregateRewriter, IcebergTableSource};

    let (mut read_scan, mut file) = statistics_fixture("metadata-aggregate-file-plan")?;
    let cache = Arc::new(IcebergMetadataCache::new(&IcebergMetadataCacheOptions {
        stream_files: false,
        ..Default::default()
    }));
    let context = SessionContext::new_with_config(SessionConfig::new().with_extension(cache));
    let batch = RecordBatch::try_new(
        Arc::clone(&read_scan.arrow_schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 2])),
            Arc::new(Float64Array::from(vec![2.5, 2.5])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
    writer.write(&batch)?;
    let bytes = writer.into_inner()?;
    file.file_size_in_bytes = bytes.len() as u64;
    let file_path = Path::from(file.file_path.as_str());
    let store_context = commit_data_files(
        &mut read_scan,
        &context,
        PartitionSpec::unpartitioned_spec(),
        vec![file],
    )
    .await?;
    store_context.prefixed.put(&file_path, bytes.into()).await?;
    let read_scan = Arc::new(read_scan);
    let source = Arc::new(IcebergTableSource::new(Arc::clone(&read_scan)));
    let state = context.state();
    let mut rewritten_scans = vec![];
    for expressions in [
        vec![count(lit(1)), sum(col("score"))],
        vec![min(col("score"))],
    ] {
        let plan = LogicalPlanBuilder::scan("t", source.clone(), None)?
            .aggregate(Vec::<Expr>::new(), expressions)?
            .build()?;
        let rewritten = IcebergMetadataAggregateRewriter
            .rewrite(plan, &state)
            .await?;
        rewritten.data.apply(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                rewritten_scans.push(scan.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    assert_eq!(rewritten_scans.len(), 2);
    let aggregate = LogicalPlanBuilder::scan("t", source, None)?
        .aggregate(Vec::<Expr>::new(), vec![min(col("score"))])?
        .build()?;
    let repeated = LogicalPlanBuilder::from(aggregate.clone())
        .union(aggregate)?
        .build()?;
    let rewritten = IcebergMetadataAggregateRewriter
        .rewrite(repeated, &state)
        .await?;
    let mut prepared_requests = vec![];
    rewritten.data.apply(|node| {
        if let LogicalPlan::TableScan(scan) = node {
            let source = scan
                .source
                .downcast_ref::<IcebergTableSource>()
                .expect("Iceberg source");
            prepared_requests.push(
                source
                    .prepared(&scan.filters, scan.fetch)
                    .expect("prepared request"),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert_eq!(prepared_requests.len(), 2);
    assert!(Arc::ptr_eq(&prepared_requests[0], &prepared_requests[1]));
    store_context
        .prefixed
        .delete(&Path::from("manifest.avro"))
        .await?;
    store_context
        .prefixed
        .delete(&Path::from("list.avro"))
        .await?;
    // The session's cache holds decoded manifests by path (Iceberg files are immutable), so
    // planning does not read them from the store again.
    assert!(read_scan.plan_files(&state, &[], None).await.is_ok());
    for scan in rewritten_scans {
        let source = scan
            .source
            .downcast_ref::<IcebergTableSource>()
            .expect("Iceberg source");
        let prepared = source
            .prepared(&scan.filters, scan.fetch)
            .expect("prepared file plan");
        assert_eq!(prepared.tasks.len(), 1);
        assert!(source.prepared(&[col("id").gt(lit(2))], None).is_none());
        assert!(source.prepared(&[], Some(1)).is_none());
        for refined in [
            source.with_file_column("_file")?,
            source.with_row_index_column("_row")?,
        ] {
            let refined = refined
                .downcast_ref::<IcebergTableSource>()
                .expect("refined Iceberg source");
            assert!(refined.prepared(&scan.filters, scan.fetch).is_none());
        }
        source
            .scan()
            .create_physical_plan(
                &state,
                scan.projection.as_ref(),
                &scan.filters,
                scan.fetch,
                Some(prepared),
            )
            .await?;
    }
    Ok(())
}

/// A data or delete file of the statistics fixture's table with `ids` in its `id` column.
fn file_of_ids(
    scan: &IcebergScan,
    template: &DataFile,
    path: &str,
    ids: &[i32],
) -> Result<(DataFile, Vec<u8>)> {
    use datafusion::arrow::array::{Float64Array, Int32Array};
    use parquet::arrow::ArrowWriter;

    let batch = RecordBatch::try_new(
        Arc::clone(&scan.arrow_schema),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(Float64Array::from(vec![2.5; ids.len()])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
    writer.write(&batch)?;
    let bytes = writer.into_inner()?;
    let bound = |id: Option<&i32>| {
        id.map(|&id| (1, Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(id))))
            .into_iter()
            .collect()
    };
    let mut file = template.clone();
    file.file_path = path.to_string();
    file.record_count = ids.len() as u64;
    file.file_size_in_bytes = bytes.len() as u64;
    file.lower_bounds = bound(ids.iter().min());
    file.upper_bounds = bound(ids.iter().max());
    Ok((file, bytes))
}

/// The `id`s that the scan of `read_scan` with `filters` returns, in order, and the scans
/// of its plan that apply deletes to one file's rows.
async fn scanned_ids(
    read_scan: &IcebergScan,
    state: &datafusion::execution::SessionState,
    filters: &[Expr],
) -> Result<(Vec<i32>, usize)> {
    use datafusion::arrow::array::Int32Array;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::collect;

    let plan = read_scan
        .create_physical_plan(state, Some(&vec![0]), filters, None, None)
        .await?;
    let mut delete_scans = 0;
    plan.apply(|node| {
        delete_scans += usize::from(node.is::<IcebergDeleteApplyExec>());
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut ids: Vec<i32> = collect(plan, state.task_ctx())
        .await?
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .map(|ids| ids.values().to_vec())
                .unwrap_or_default()
        })
        .collect();
    ids.sort_unstable();
    Ok((ids, delete_scans))
}

/// Commits to the statistics fixture's table `data.parquet` with ids 0 to 5 and
/// `other.parquet` with ids 10 to 13, a position delete file that deletes two rows of the
/// first and one of the second, and, if asked, an equality delete of id 11.
async fn commit_deletes(
    read_scan: &mut IcebergScan,
    template: &DataFile,
    context: &datafusion::prelude::SessionContext,
    equality_delete: bool,
) -> Result<()> {
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field};
    use object_store::ObjectStoreExt;
    use object_store::path::Path;
    use parquet::arrow::ArrowWriter;

    use crate::spec::manifest::DataContentType;

    let data = file_of_ids(read_scan, template, "data.parquet", &[0, 1, 2, 3, 4, 5])?;
    let other = file_of_ids(read_scan, template, "other.parquet", &[10, 11, 12, 13])?;
    let positions = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("file_path", DataType::Utf8, false),
            Field::new("pos", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "data.parquet",
                "data.parquet",
                "other.parquet",
            ])),
            Arc::new(Int64Array::from(vec![1, 4, 0])),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(Vec::new(), positions.schema(), None)?;
    writer.write(&positions)?;
    let positions = writer.into_inner()?;
    let mut position_delete = template.clone();
    position_delete.content = DataContentType::PositionDeletes;
    position_delete.file_path = "position-deletes.parquet".to_string();
    position_delete.record_count = 3;
    position_delete.file_size_in_bytes = positions.len() as u64;
    position_delete.lower_bounds.clear();
    position_delete.upper_bounds.clear();
    position_delete.null_value_counts.clear();
    let mut delete_files = vec![position_delete];
    let mut objects = vec![
        ("data.parquet", data.1),
        ("other.parquet", other.1),
        ("position-deletes.parquet", positions),
    ];
    if equality_delete {
        let (mut file, bytes) =
            file_of_ids(read_scan, template, "equality-deletes.parquet", &[11])?;
        file.content = DataContentType::EqualityDeletes;
        file.equality_ids = vec![1];
        delete_files.push(file);
        objects.push(("equality-deletes.parquet", bytes));
    }
    let store = commit_files(
        read_scan,
        context,
        PartitionSpec::unpartitioned_spec(),
        vec![data.0, other.0],
        delete_files,
    )
    .await?;
    for (path, bytes) in objects {
        store.prefixed.put(&Path::from(path), bytes.into()).await?;
    }
    Ok(())
}

#[tokio::test]
async fn position_deletes_select_rows_of_the_scan_of_all_files() -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};

    let (mut read_scan, file) = statistics_fixture("position-deletes")?;
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    commit_deletes(&mut read_scan, &file, &context, false).await?;
    let state = context.state();

    assert_eq!(
        scanned_ids(&read_scan, &state, &[]).await?,
        (vec![0, 2, 3, 5, 11, 12, 13], 0)
    );
    assert_eq!(
        scanned_ids(&read_scan, &state, &[col("id").gt_eq(lit(3))]).await?,
        (vec![3, 5, 11, 12, 13], 0)
    );
    // One scan reads both files, and its statistics no longer count their rows.
    let plan = read_scan
        .create_physical_plan(&state, None, &[], None, None)
        .await?;
    let mut rows = vec![];
    plan.apply(|node| {
        if let Some(scan) = node.downcast_ref::<DataSourceExec>() {
            rows.push(scan.data_source().partition_statistics(None)?.num_rows);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert_eq!(rows, vec![Precision::Inexact(10)]);
    Ok(())
}

#[tokio::test]
async fn equality_deletes_apply_beside_the_scan_of_the_other_files() -> Result<()> {
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};

    let (mut read_scan, file) = statistics_fixture("equality-deletes")?;
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    commit_deletes(&mut read_scan, &file, &context, true).await?;
    let state = context.state();

    // The equality delete can only match the rows of `other.parquet`.
    assert_eq!(
        scanned_ids(&read_scan, &state, &[]).await?,
        (vec![0, 2, 3, 5, 12, 13], 1)
    );
    assert_eq!(
        scanned_ids(&read_scan, &state, &[col("id").gt_eq(lit(3))]).await?,
        (vec![3, 5, 12, 13], 1)
    );

    // No rule tells the rows that equality deletes leave, so the scan has no fingerprint.
    let plan = read_scan
        .create_physical_plan(&state, Some(&vec![0]), &[], None, None)
        .await?;
    let options = state.config_options();
    let fingerprints = lakeserve_common_datafusion::fingerprint::plan_fingerprints(
        plan.as_ref(),
        options.as_ref(),
    );
    let reason = fingerprints.fingerprint.err().map(|none| none.to_string());
    assert!(
        reason
            .as_ref()
            .is_some_and(|reason| reason.contains("IcebergDeleteApplyExec")),
        "{reason:?}"
    );
    Ok(())
}

/// A table of `id` and `name` partitioned by `id`, its first column, whose files
/// `id=2/data.parquet` and `id=3/data.parquet` hold names `a`, `b`, `c` and `d`, `e`, and if
/// asked, a position delete of `b` and an equality delete of `e`.
async fn commit_identity_partitioned(
    context: &datafusion::prelude::SessionContext,
    deletes: bool,
) -> Result<IcebergScan> {
    use datafusion::arrow::array::{Int32Array, Int64Array, StringArray};
    use object_store::ObjectStoreExt;
    use object_store::path::Path;
    use parquet::arrow::ArrowWriter;

    use crate::spec::manifest::DataContentType;

    fn parquet(batch: &RecordBatch) -> Result<Vec<u8>> {
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
        writer.write(batch)?;
        Ok(writer.into_inner()?)
    }

    let schema = Schema::builder()
        .with_schema_id(0)
        .with_fields([
            Arc::new(NestedField::optional(
                1,
                "id",
                Type::Primitive(PrimitiveType::Int),
            )),
            Arc::new(NestedField::optional(
                2,
                "name",
                Type::Primitive(PrimitiveType::String),
            )),
        ])
        .build()
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    let spec = PartitionSpec::builder()
        .with_spec_id(0)
        .add_field_with_id(1, 1000, "id", Transform::Identity)
        .build();
    let table = format!("file:///tmp/identity-partitioned-{deletes}/");
    let mut read_scan = IcebergScan::new_empty(table, schema, vec![spec.clone()], 0)?;
    let file = |path: &str, id: i32, names: &[&str]| -> Result<(DataFile, Vec<u8>)> {
        let batch = RecordBatch::try_new(
            Arc::clone(&read_scan.arrow_schema),
            vec![
                Arc::new(Int32Array::from(vec![id; names.len()])),
                Arc::new(StringArray::from(names.to_vec())),
            ],
        )?;
        let bytes = parquet(&batch)?;
        let bound = HashMap::from([(1, Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(id)))]);
        let mut file: DataFile = serde_json::from_value(serde_json::json!({
            "content": "DATA", "file_path": path, "file_format": "PARQUET",
            "partition": [], "record_count": names.len(),
            "file_size_in_bytes": bytes.len(), "partition_spec_id": 0
        }))
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
        file.partition = vec![Some(Literal::Primitive(PrimitiveLiteral::Int(id)))];
        file.lower_bounds = bound.clone();
        file.upper_bounds = bound;
        file.null_value_counts = HashMap::from([(1, 0), (2, 0)]);
        Ok((file, bytes))
    };
    let mut objects = vec![];
    let mut data_files = vec![];
    for (path, id, names) in [
        ("id=2/data.parquet", 2, &["a", "b", "c"][..]),
        ("id=3/data.parquet", 3, &["d", "e"][..]),
    ] {
        let (data_file, bytes) = file(path, id, names)?;
        data_files.push(data_file);
        objects.push((path.to_string(), bytes));
    }
    let mut delete_files = vec![];
    if deletes {
        let positions = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("file_path", DataType::Utf8, false),
                Field::new("pos", DataType::Int64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["id=2/data.parquet"])),
                Arc::new(Int64Array::from(vec![1])),
            ],
        )?;
        let bytes = parquet(&positions)?;
        let (mut position_delete, _) = file("id=2/position-deletes.parquet", 2, &["b"])?;
        position_delete.content = DataContentType::PositionDeletes;
        position_delete.file_size_in_bytes = bytes.len() as u64;
        position_delete.lower_bounds.clear();
        position_delete.upper_bounds.clear();
        position_delete.null_value_counts.clear();
        delete_files.push(position_delete);
        objects.push(("id=2/position-deletes.parquet".to_string(), bytes));
        let (mut equality_delete, bytes) = file("id=3/equality-deletes.parquet", 3, &["e"])?;
        equality_delete.content = DataContentType::EqualityDeletes;
        equality_delete.equality_ids = vec![2];
        delete_files.push(equality_delete);
        objects.push(("id=3/equality-deletes.parquet".to_string(), bytes));
    }
    let store = commit_files(&mut read_scan, context, spec, data_files, delete_files).await?;
    for (path, bytes) in objects {
        store.prefixed.put(&Path::from(path), bytes.into()).await?;
    }
    Ok(read_scan)
}

#[tokio::test]
async fn identity_partition_columns_keep_their_place_in_the_table_schema() -> Result<()> {
    use datafusion::assert_batches_sorted_eq;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};

    for deletes in [false, true] {
        let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
        let read_scan = commit_identity_partitioned(&context, deletes).await?;
        let state = context.state();
        let scan = |read_scan: IcebergScan, projection: Option<Vec<usize>>, filters: Vec<Expr>| {
            let state = &state;
            async move {
                let plan = read_scan
                    .create_physical_plan(state, projection.as_ref(), &filters, None, None)
                    .await?;
                collect(plan, state.task_ctx()).await
            }
        };
        let all = if deletes {
            vec![
                "+----+------+",
                "| id | name |",
                "+----+------+",
                "| 2  | a    |",
                "| 2  | c    |",
                "| 3  | d    |",
                "+----+------+",
            ]
        } else {
            vec![
                "+----+------+",
                "| id | name |",
                "+----+------+",
                "| 2  | a    |",
                "| 2  | b    |",
                "| 2  | c    |",
                "| 3  | d    |",
                "| 3  | e    |",
                "+----+------+",
            ]
        };
        assert_eq!(read_scan.schema().field(0).name(), "id");
        assert_batches_sorted_eq!(all, &scan(read_scan.clone(), None, vec![]).await?);
        assert_batches_sorted_eq!(
            all,
            &scan(
                read_scan.clone().with_file_column("_file")?,
                Some(vec![0, 1]),
                vec![]
            )
            .await?
        );
        assert_batches_sorted_eq!(
            [
                "+------+----+",
                "| name | id |",
                "+------+----+",
                "| d    | 3  |",
                "+------+----+",
            ],
            &scan(
                read_scan.clone(),
                Some(vec![1, 0]),
                vec![col("id").eq(lit(3)), col("name").eq(lit("d"))]
            )
            .await?
        );
        // Without deletes, the scan of `id` alone takes the constants of the files.
        let ids = if deletes {
            vec![
                "+----+", "| id |", "+----+", "| 2  |", "| 2  |", "| 3  |", "+----+",
            ]
        } else {
            vec![
                "+----+", "| id |", "+----+", "| 2  |", "| 2  |", "| 2  |", "| 3  |", "| 3  |",
                "+----+",
            ]
        };
        assert_batches_sorted_eq!(ids, &scan(read_scan, Some(vec![0]), vec![]).await?);
    }
    Ok(())
}

#[tokio::test]
async fn predicate_overwrite_selects_files_of_a_table_with_a_required_column() -> Result<()> {
    use datafusion::prelude::{SessionConfig, SessionContext, col, lit};

    let schema = Schema::builder()
        .with_schema_id(0)
        .with_fields([
            Arc::new(NestedField::required(
                1,
                "n",
                Type::Primitive(PrimitiveType::Long),
            )),
            Arc::new(NestedField::optional(
                2,
                "k",
                Type::Primitive(PrimitiveType::String),
            )),
        ])
        .build()
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
    let spec = PartitionSpec::builder()
        .with_spec_id(0)
        .add_field_with_id(2, 1000, "k", Transform::Identity)
        .build();
    let mut read_scan = IcebergScan::new_empty(
        "file:///tmp/predicate-overwrite/",
        schema,
        vec![spec.clone()],
        0,
    )?;
    let mut files = vec![];
    for key in ["a", "b"] {
        let mut file: DataFile = serde_json::from_value(serde_json::json!({
            "content": "DATA", "file_path": format!("k={key}/data.parquet"),
            "file_format": "PARQUET", "partition": [], "record_count": 1,
            "file_size_in_bytes": 100, "partition_spec_id": 0
        }))
        .map_err(|error| datafusion_common::plan_datafusion_err!("{error}"))?;
        file.partition = vec![Some(Literal::Primitive(PrimitiveLiteral::String(
            key.to_string(),
        )))];
        files.push(file);
    }
    let context = SessionContext::new_with_config(with_metadata_cache(SessionConfig::new()));
    commit_data_files(&mut read_scan, &context, spec, files).await?;

    let paths = read_scan
        .predicate_overwrite_paths(&context.state(), &col("k").eq(lit("a")))
        .await?;
    assert_eq!(paths, vec!["k=a/data.parquet".to_string()]);
    Ok(())
}
