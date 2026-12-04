//! A benchmark of scans of a merge-on-read table with many partitions, each with its own delete
//! manifests of position deletes and some with equality deletes, and a global equality delete,
//! served by an in-memory store that adds a latency to each GET and counts GETs and bytes.
//!
//! ```text
//! cargo test --profile fast-release -p lakeserve-iceberg --lib delete_manifest_bench -- \
//!     --ignored --nocapture --test-threads=1
//! ```
//!
//! `DELETE_BENCH_LATENCY_MS` (default 10) sets the latency of a GET, `DELETE_BENCH_PARTITIONS`
//! (default 256) the partitions of the large table and `DELETE_BENCH_REPEAT` (default 5) how
//! many times each case runs, and `DELETE_BENCH_CASES` (default all) which cases run, by name,
//! separated by commas. Each scan prints one JSON line, with a digest of the rows it read, which
//! it checks against the rows the table's deletes leave.
#![expect(clippy::unwrap_used, clippy::print_stdout)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use datafusion::arrow::array::{AsArray, Int32Array, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Int64Type, Schema as ArrowSchema};
use datafusion::logical_expr::Expr;
use datafusion::parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
use datafusion::physical_plan::collect;
use datafusion::prelude::{SessionConfig, SessionContext, col, lit};
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path;
use url::Url;

use super::IcebergScan;
use crate::cache::{IcebergMetadataCache, IcebergMetadataCacheOptions};
use crate::io::StoreContext;
use crate::spec::manifest::{DataContentType, ManifestMetadata, ManifestWriterBuilder};
use crate::spec::manifest_list::ManifestListWriter;
use crate::spec::snapshots::{Operation, SnapshotBuilder, Summary};
use crate::spec::types::{Datum, Literal, NestedField, PrimitiveLiteral, PrimitiveType, Type};
use crate::spec::{DataFile, FormatVersion, ManifestContentType, PartitionSpec, Schema, Transform};

const ROWS_PER_PARTITION: i64 = 2000;

/// A store that adds `latency` to each GET and counts GETs and the bytes they return.
#[derive(Debug)]
struct SlowStore {
    inner: InMemory,
    latency: Mutex<Duration>,
    gets: AtomicU64,
    bytes: AtomicU64,
}

impl std::fmt::Display for SlowStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for SlowStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let latency = *self.latency.lock().unwrap();
        if !latency.is_zero() {
            tokio::time::sleep(latency).await;
        }
        let result = self.inner.get_opts(location, options).await?;
        self.gets.fetch_add(1, Ordering::Relaxed);
        (self.bytes).fetch_add(result.range.end - result.range.start, Ordering::Relaxed);
        Ok(result)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// A merge-on-read table and the rows its deletes leave: count and sum of `v` by partition.
struct Table {
    scan: IcebergScan,
    store: Arc<SlowStore>,
    expected: BTreeMap<i32, (u64, i64)>,
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn with_field_id(field: Field, id: i32) -> Field {
    field.with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string())])
}

fn parquet(batch: &RecordBatch) -> Vec<u8> {
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.into_inner().unwrap()
}

fn file(content: DataContentType, path: String, spec_id: i32, partition: Vec<i32>) -> DataFile {
    let mut file: DataFile = serde_json::from_value(serde_json::json!({
        "content": "DATA", "file_path": path, "file_format": "PARQUET",
        "partition": [], "record_count": 0, "file_size_in_bytes": 0,
        "partition_spec_id": spec_id
    }))
    .unwrap();
    file.content = content;
    file.partition = partition
        .into_iter()
        .map(|p| Some(Literal::Primitive(PrimitiveLiteral::Int(p))))
        .collect();
    file
}

fn id_bounds(file: &mut DataFile, ids: &[i64]) {
    let datum = |v: i64| Datum::new(PrimitiveType::Long, PrimitiveLiteral::Long(v));
    file.lower_bounds
        .insert(1, datum(*ids.iter().min().unwrap()));
    file.upper_bounds
        .insert(1, datum(*ids.iter().max().unwrap()));
    file.null_value_counts.insert(1, 0);
    file.value_counts.insert(1, ids.len() as u64);
}

/// `partitions` partitions of `p`, each appended by a commit of its own with one data file of
/// `ROWS_PER_PARTITION` rows, then each given a delete commit of position deletes of 2% of its
/// rows; every fourth also an equality delete of 10 IDs, and the table one global equality delete
/// of 3 IDs under its earlier unpartitioned spec.
async fn table(name: &str, partitions: i32, spark: bool) -> Table {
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
                "p",
                Type::Primitive(PrimitiveType::Int),
            )),
            Arc::new(NestedField::optional(
                3,
                "v",
                Type::Primitive(PrimitiveType::Long),
            )),
        ])
        .build()
        .unwrap();
    let specs = vec![
        PartitionSpec::unpartitioned_spec(),
        PartitionSpec::builder()
            .with_spec_id(1)
            .add_field_with_id(2, 1000, "p", Transform::Identity)
            .build(),
    ];
    let mut scan = IcebergScan::new_empty(format!("memory:///{name}/"), schema, specs, 1).unwrap();
    let store = Arc::new(SlowStore {
        inner: InMemory::new(),
        latency: Mutex::new(Duration::ZERO),
        gets: AtomicU64::new(0),
        bytes: AtomicU64::new(0),
    });
    let table_url = Url::parse(scan.table_uri()).unwrap();
    let objects = StoreContext::new(Arc::clone(&store) as _, &table_url)
        .unwrap()
        .prefixed;
    let put = |path: String, bytes: Vec<u8>| {
        let objects = Arc::clone(&objects);
        async move { objects.put(&Path::from(path), bytes.into()).await.unwrap() }
    };
    let mut list = ManifestListWriter::new();
    let mut sequence = 0;
    let mut manifest = |spec: &PartitionSpec,
                        content: ManifestContentType,
                        files: Vec<DataFile>,
                        sequence: i64| {
        let mut writer = ManifestWriterBuilder::new(
            Some(sequence),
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
        let bytes = writer.to_avro_bytes_v2().unwrap();
        let path = format!("metadata/m-{sequence}.avro");
        let mut entry = writer
            .into_manifest_file(path.clone(), sequence, sequence)
            .unwrap();
        entry.manifest_length = bytes.len() as i64;
        list.append(entry);
        (path, bytes)
    };
    let spec = scan.partition_specs[1].clone();
    let unpartitioned = scan.partition_specs[0].clone();
    let mut expected = BTreeMap::new();
    let mut live = BTreeMap::<i64, (i32, i64)>::new();
    let data_schema = Arc::clone(&scan.arrow_schema);
    // Appends.
    for p in 0..partitions {
        sequence += 1;
        let ids = (0..ROWS_PER_PARTITION)
            .map(|row| i64::from(p) * ROWS_PER_PARTITION + row)
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&data_schema),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(Int32Array::from(vec![p; ids.len()])),
                Arc::new(Int64Array::from(
                    ids.iter().map(|id| id * 7 % 1000).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let bytes = parquet(&batch);
        let path = format!("data/p={p}/data.parquet");
        let mut data = file(DataContentType::Data, path.clone(), 1, vec![p]);
        data.record_count = ids.len() as u64;
        data.file_size_in_bytes = bytes.len() as u64;
        id_bounds(&mut data, &ids);
        put(path, bytes).await;
        let (path, bytes) = manifest(&spec, ManifestContentType::Data, vec![data], sequence);
        put(path, bytes).await;
        for id in ids {
            live.insert(id, (p, id * 7 % 1000));
        }
    }
    // Position deletes, file-scoped as Iceberg Java writes them by default.
    let positions_schema = Arc::new(ArrowSchema::new(vec![
        with_field_id(
            Field::new("file_path", DataType::Utf8, false),
            2_147_483_546,
        ),
        with_field_id(Field::new("pos", DataType::Int64, false), 2_147_483_545),
    ]));
    if spark {
        // One delete commit of all partitions, as a Spark MERGE writes it: 16 partition-scoped
        // position delete files of each, in one manifest.
        sequence += 1;
        let mut deletes = vec![];
        for p in 0..partitions {
            let data_path = format!("data/p={p}/data.parquet");
            for k in 0..16 {
                let positions = (0..5)
                    .map(|j| k * 120 + j * 7 + i64::from(p % 5))
                    .collect::<Vec<_>>();
                let batch = RecordBatch::try_new(
                    Arc::clone(&positions_schema),
                    vec![
                        Arc::new(StringArray::from(vec![data_path.as_str(); positions.len()])),
                        Arc::new(Int64Array::from(positions.clone())),
                    ],
                )
                .unwrap();
                let bytes = parquet(&batch);
                let path = format!("data/p={p}/pos-{sequence}-{k}.parquet");
                let mut delete = file(DataContentType::PositionDeletes, path.clone(), 1, vec![p]);
                delete.record_count = positions.len() as u64;
                delete.file_size_in_bytes = bytes.len() as u64;
                put(path, bytes).await;
                deletes.push(delete);
                for row in positions {
                    live.remove(&(i64::from(p) * ROWS_PER_PARTITION + row));
                }
            }
        }
        let (path, bytes) = manifest(&spec, ManifestContentType::Deletes, deletes, sequence);
        put(path, bytes).await;
    }
    // In the Spark layout, small later delete commits of a few partitions.
    let small_commits = if spark { partitions.min(4) } else { partitions };
    for p in 0..small_commits {
        sequence += 1;
        let data_path = format!("data/p={p}/data.parquet");
        let positions = (0..ROWS_PER_PARTITION)
            .filter(|row| (row + i64::from(p)) % 50 == 0)
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&positions_schema),
            vec![
                Arc::new(StringArray::from(vec![data_path.as_str(); positions.len()])),
                Arc::new(Int64Array::from(positions.clone())),
            ],
        )
        .unwrap();
        let bytes = parquet(&batch);
        let path = format!("data/p={p}/pos-{sequence}.parquet");
        let mut delete = file(DataContentType::PositionDeletes, path.clone(), 1, vec![p]);
        delete.record_count = positions.len() as u64;
        delete.file_size_in_bytes = bytes.len() as u64;
        delete.referenced_data_file = Some(data_path);
        put(path, bytes).await;
        let (path, bytes) = manifest(&spec, ManifestContentType::Deletes, vec![delete], sequence);
        put(path, bytes).await;
        for row in positions {
            live.remove(&(i64::from(p) * ROWS_PER_PARTITION + row));
        }
    }
    // Equality deletes by ID.
    let ids_schema = Arc::new(ArrowSchema::new(vec![with_field_id(
        Field::new("id", DataType::Int64, true),
        1,
    )]));
    let mut equality = |spec: &PartitionSpec, partition: Vec<i32>, ids: Vec<i64>, sequence| {
        let batch = RecordBatch::try_new(
            Arc::clone(&ids_schema),
            vec![Arc::new(Int64Array::from(ids.clone()))],
        )
        .unwrap();
        let bytes = parquet(&batch);
        let path = format!("data/eq-{sequence}.parquet");
        let mut delete = file(
            DataContentType::EqualityDeletes,
            path.clone(),
            spec.spec_id(),
            partition,
        );
        delete.equality_ids = vec![1];
        delete.record_count = ids.len() as u64;
        delete.file_size_in_bytes = bytes.len() as u64;
        id_bounds(&mut delete, &ids);
        for id in &ids {
            live.remove(id);
        }
        let manifest = manifest(spec, ManifestContentType::Deletes, vec![delete], sequence);
        ((path, bytes), manifest)
    };
    let mut objects_to_put = vec![];
    for p in (0..partitions).step_by(4).filter(|_| !spark) {
        sequence += 1;
        let base = i64::from(p) * ROWS_PER_PARTITION;
        let ids = (0..10).map(|i| base + 1 + i * 97).collect();
        objects_to_put.push(equality(&spec, vec![p], ids, sequence));
    }
    sequence += 1;
    let global = (0..3)
        .map(|i| i64::from(partitions - 1).min(i * 5) * ROWS_PER_PARTITION + 3)
        .collect();
    if !spark {
        objects_to_put.push(equality(&unpartitioned, vec![], global, sequence));
    }
    for ((path, bytes), (manifest_path, manifest_bytes)) in objects_to_put {
        put(path, bytes).await;
        put(manifest_path, manifest_bytes).await;
    }
    let bytes = list.to_bytes(FormatVersion::V2).unwrap();
    put("metadata/snap.avro".to_string(), bytes).await;
    scan.snapshot = Some(
        SnapshotBuilder::new()
            .with_snapshot_id(sequence)
            .with_sequence_number(sequence)
            .with_manifest_list("metadata/snap.avro")
            .with_summary(Summary::new(Operation::Overwrite))
            .build()
            .unwrap(),
    );
    for (p, v) in live.values() {
        let entry = expected.entry(*p).or_insert((0u64, 0i64));
        entry.0 += 1;
        entry.1 += v;
    }
    Table {
        scan,
        store,
        expected,
    }
}

/// A session over `cache`, as a server's, with `target_partitions`.
fn session(
    table: &Table,
    cache: &Arc<IcebergMetadataCache>,
    target_partitions: usize,
) -> SessionContext {
    let context = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(target_partitions)
            .with_extension(Arc::clone(cache)),
    );
    let table_url = Url::parse(table.scan.table_uri()).unwrap();
    context.register_object_store(&table_url, Arc::clone(&table.store) as _);
    context
}

/// Runs the scan with `filters` and returns the rows it read by partition, the time it took
/// and the GETs and bytes it read.
async fn run(
    table: &Table,
    context: &SessionContext,
    filters: &[Expr],
) -> (BTreeMap<i32, (u64, i64)>, Duration, u64, u64) {
    let (gets, bytes) = (
        table.store.gets.load(Ordering::Relaxed),
        table.store.bytes.load(Ordering::Relaxed),
    );
    let start = Instant::now();
    let state = context.state();
    let plan = table
        .scan
        .create_physical_plan(&state, None, filters, None, None)
        .await
        .unwrap();
    let batches = collect(plan, context.task_ctx()).await.unwrap();
    let elapsed = start.elapsed();
    let mut rows = BTreeMap::new();
    for batch in batches {
        let p = batch
            .column_by_name("p")
            .unwrap()
            .as_primitive::<Int32Type>();
        let v = batch
            .column_by_name("v")
            .unwrap()
            .as_primitive::<Int64Type>();
        for row in 0..batch.num_rows() {
            let entry = rows.entry(p.value(row)).or_insert((0u64, 0i64));
            entry.0 += 1;
            entry.1 += v.value(row);
        }
    }
    (
        rows,
        elapsed,
        table.store.gets.load(Ordering::Relaxed) - gets,
        table.store.bytes.load(Ordering::Relaxed) - bytes,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "a benchmark"]
async fn delete_manifest_bench() {
    let latency = Duration::from_millis(env("DELETE_BENCH_LATENCY_MS", 10));
    let partitions = env("DELETE_BENCH_PARTITIONS", 256) as i32;
    let repeat = env("DELETE_BENCH_REPEAT", 5);
    let selective = |p: i32| vec![col("p").eq(lit(p))];
    let large = table("large", partitions, false).await;
    let small = table("small", 4, false).await;
    let spark = table("spark", partitions, true).await;
    // A cold scan, scans of 16 other partitions, then of the 3 with small delete commits of their
    // own, then of the first of those 16 again.
    let spark_scans = std::iter::once(("cold", selective(100)))
        .chain((101..117).map(|p| ("warm_other", selective(p))))
        .chain((1..4).map(|p| ("warm_other_small", selective(p))))
        .chain([("warm_same", selective(101))])
        .collect::<Vec<_>>();
    for iteration in 0..repeat {
        // Each case: its table, target partitions, and the filters of the scans of one cache,
        // of which every scan is reported.
        let mut cases: Vec<(&str, &Table, usize, Vec<Vec<Expr>>)> = vec![
            (
                "selective",
                &large,
                8,
                vec![selective(7), selective(7), selective(partitions / 2 + 2)],
            ),
            (
                "selective_one_target",
                &large,
                1,
                vec![selective(7), selective(7)],
            ),
            ("full", &large, 8, vec![vec![], vec![]]),
            (
                "selective_after_full",
                &large,
                8,
                vec![vec![], selective(7)],
            ),
            (
                "small_selective",
                &small,
                8,
                vec![selective(2), selective(2)],
            ),
            ("small_full", &small, 8, vec![vec![], vec![]]),
            // With manifest prefetch, which loads the snapshot's manifests in the background
            // after the first scan, and a pause for it.
            (
                "selective_prefetch",
                &large,
                8,
                vec![selective(7), vec![], selective(partitions / 2 + 2)],
            ),
        ];
        // The scans of the Spark layout, by group.
        let mut groups = BTreeMap::<&str, Vec<&str>>::new();
        for case in ["spark_warm", "spark_small_cache"] {
            groups.insert(case, spark_scans.iter().map(|(group, _)| *group).collect());
            let scans = spark_scans.iter().map(|(_, filters)| filters.clone());
            cases.push((case, &spark, 8, scans.collect()));
        }
        cases.push(("spark_full", &spark, 8, vec![vec![], vec![]]));
        let only = std::env::var("DELETE_BENCH_CASES").ok();
        for (case, table, target_partitions, scans) in cases {
            if only
                .as_deref()
                .is_some_and(|only| !only.split(',').any(|name| name == case))
            {
                continue;
            }
            let prefetch = case.ends_with("_prefetch");
            let defaults = IcebergMetadataCacheOptions::default();
            let cache = Arc::new(IcebergMetadataCache::new(&IcebergMetadataCacheOptions {
                manifest_prefetch: prefetch,
                // Smaller than the Spark layout's delete manifest of every partition.
                manifest_size_limit: if case.ends_with("_small_cache") {
                    64 << 10
                } else {
                    defaults.manifest_size_limit
                },
                ..defaults
            }));
            *table.store.latency.lock().unwrap() = latency;
            let context = session(table, &cache, target_partitions);
            for (index, filters) in scans.iter().enumerate() {
                if prefetch && filters.is_empty() {
                    tokio::time::sleep(Duration::from_secs(3)).await;
                    continue;
                }
                let (rows, elapsed, gets, bytes) = run(table, &context, filters).await;
                let expected = table
                    .expected
                    .iter()
                    .filter(|(p, _)| filters.is_empty() || filters == &selective(**p))
                    .map(|(p, rows)| (*p, *rows))
                    .collect::<BTreeMap<_, _>>();
                assert_eq!(rows, expected, "{case} scan {index}");
                let digest = rows
                    .iter()
                    .map(|(p, (n, v))| format!("{p}:{n}:{v}"))
                    .collect::<Vec<_>>()
                    .join(",");
                println!(
                    "{}",
                    serde_json::json!({
                        "case": case, "scan": index, "iteration": iteration,
                        "group": groups.get(case).map_or_else(|| index.to_string(), |g| g[index].to_string()),
                        "latency_ms": latency.as_millis() as u64, "partitions": partitions,
                        "ms": elapsed.as_secs_f64() * 1000.0, "gets": gets, "bytes": bytes,
                        "rows": rows.values().map(|(n, _)| n).sum::<u64>(),
                        "digest": format!("{:016x}", fxhash(&digest)),
                    })
                );
            }
        }
    }
}

fn fxhash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
