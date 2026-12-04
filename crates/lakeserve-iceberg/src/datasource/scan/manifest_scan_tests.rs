//! A table whose interleaved file bounds select one Parquet file per manifest.
use std::future::Future;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use datafusion::arrow::array::{Float64Array, Int32Array, RecordBatch};
use datafusion::common::Result;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::{ExecutionPlanProperties, execute_stream};
use datafusion::prelude::{SessionConfig, SessionContext, col, lit};
use futures::TryStreamExt;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use parquet::arrow::ArrowWriter;
use url::Url;

use super::files_relation::{MANIFEST_FETCH_CONCURRENCY, MAX_SELECTION_CONCURRENCY};
use super::tests::statistics_fixture;
use super::{Datum, IcebergScan};
use crate::cache::{IcebergMetadataCache, IcebergMetadataCacheOptions};
use crate::io::StoreContext;
use crate::spec::manifest::{ManifestMetadata, ManifestWriterBuilder};
use crate::spec::manifest_list::ManifestListWriter;
use crate::spec::snapshots::{Operation, SnapshotBuilder, Summary};
use crate::spec::types::{PrimitiveLiteral, PrimitiveType};
use crate::spec::{FormatVersion, ManifestContentType, PartitionSpec};

struct Fixture {
    scan: IcebergScan,
    store: Arc<InMemory>,
    table: Url,
}

async fn fixture(manifests: usize, files: usize, match_every: usize) -> Result<Fixture> {
    fixture_listing(manifests, files, match_every, |_| {}).await
}

/// [`fixture`], with each manifest's entry in the manifest list changed by `edit`.
#[expect(clippy::expect_used)]
async fn fixture_listing(
    manifests: usize,
    files: usize,
    match_every: usize,
    edit: impl Fn(&mut crate::spec::ManifestFile),
) -> Result<Fixture> {
    let (mut scan, template) = statistics_fixture("parallel-manifests")?;
    let table = Url::parse(scan.table_uri()).expect("fixture URL");
    let store = Arc::new(InMemory::new());
    let objects = StoreContext::new(store.clone(), &table)?.prefixed;
    let mut list = ManifestListWriter::new();
    let parquet = |id| -> Result<bytes::Bytes> {
        let batch = RecordBatch::try_new(
            scan.arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![id])),
                Arc::new(Float64Array::from(vec![2.5])),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
        writer.write(&batch)?;
        Ok(writer.into_inner()?.into())
    };
    let discarded = parquet(-1)?;
    for m in 0..manifests {
        let meta = ManifestMetadata::new(
            Arc::new(scan.schema.clone()),
            0,
            PartitionSpec::unpartitioned_spec(),
            FormatVersion::V2,
            ManifestContentType::Data,
        );
        let mut writer = ManifestWriterBuilder::new(Some(1), None, meta).build();
        let selected = parquet(m as i32 + 1)?;
        for n in 0..files {
            let (id, bytes) = if n.is_multiple_of(match_every) {
                (m as i32 + 1, &selected)
            } else {
                (-1, &discarded)
            };
            let mut file = template.clone();
            file.file_path = format!("data-{m}-{n}.parquet");
            file.record_count = 1;
            file.file_size_in_bytes = bytes.len() as u64;
            let bound = Datum::new(PrimitiveType::Int, PrimitiveLiteral::Int(id));
            file.lower_bounds.insert(1, bound.clone());
            if n.is_multiple_of(match_every) {
                // A matching file must read the projected ID from Parquet.
                file.upper_bounds.remove(&1);
            } else {
                file.upper_bounds.insert(1, bound);
            }
            objects
                .put(&Path::from(file.file_path.as_str()), bytes.clone().into())
                .await?;
            writer.add(file);
        }
        let path = format!("manifest-{m}.avro");
        let bytes = writer.to_avro_bytes_v2().expect("manifest bytes");
        let length = bytes.len() as i64;
        objects
            .put(&Path::from(path.as_str()), bytes.into())
            .await?;
        let mut manifest = writer
            .into_manifest_file(path, 1, 1)
            .expect("manifest entry");
        manifest.manifest_length = length;
        edit(&mut manifest);
        list.append(manifest);
    }
    objects
        .put(
            &Path::from("list.avro"),
            list.to_bytes(FormatVersion::V2)
                .expect("manifest list")
                .into(),
        )
        .await?;
    scan.snapshot = Some(
        SnapshotBuilder::new()
            .with_snapshot_id(1)
            .with_sequence_number(1)
            .with_manifest_list("list.avro")
            .with_summary(Summary::new(Operation::Append))
            .build()
            .expect("snapshot"),
    );
    Ok(Fixture { scan, store, table })
}

impl Fixture {
    fn session(&self, read_delay: Duration) -> SessionContext {
        let store: Arc<dyn object_store::ObjectStore> = if read_delay.is_zero() {
            self.store.clone()
        } else {
            use object_store::throttle::{ThrottleConfig, ThrottledStore};
            Arc::new(ThrottledStore::new(
                self.store.clone(),
                ThrottleConfig {
                    wait_get_per_call: read_delay,
                    ..Default::default()
                },
            ))
        };
        self.session_with(store, 8)
    }

    fn session_with(
        &self,
        store: Arc<dyn object_store::ObjectStore>,
        partitions: usize,
    ) -> SessionContext {
        let options = IcebergMetadataCacheOptions {
            manifest_prefetch: false,
            ..Default::default()
        };
        let config = SessionConfig::new()
            .with_target_partitions(partitions)
            .with_extension(Arc::new(IcebergMetadataCache::new(&options)));
        let ctx = SessionContext::new_with_config(config);
        ctx.register_object_store(&self.table, store);
        ctx
    }

    fn recording(&self, delay: Duration) -> Arc<Recording> {
        self.recording_through(delay, None)
    }

    /// A [`Recording`] store that makes the reads of a scan meet: see [`Gate`].
    fn gated(&self) -> Arc<Recording> {
        self.recording_through(Duration::ZERO, Some(Gate::default()))
    }

    fn recording_through(&self, delay: Duration, gate: Option<Gate>) -> Arc<Recording> {
        Arc::new(Recording {
            inner: self.store.clone(),
            delay,
            gate,
            manifests: Default::default(),
            parquet: Default::default(),
            manifest_gets: Default::default(),
            most_manifests: Default::default(),
            overlapped: Default::default(),
        })
    }
}

/// Holds a scan's first manifest read open until the scan has issued the read of another
/// manifest, for at most [`Gate::WAIT`]. A scan that loads the manifests after its current one
/// while it reads the current one's files has started those loads before it can read any file,
/// and issues their reads whatever the timing; one that loads the next manifest only once it is
/// given the current one's files issues none while the current one is loading.
#[derive(Debug, Default)]
struct Gate {
    /// The manifest reads issued so far.
    manifest_gets: tokio::sync::watch::Sender<usize>,
}

impl Gate {
    /// How long the first manifest read waits: long enough for a loaded machine to run the
    /// loads that the scan has already started.
    const WAIT: Duration = Duration::from_secs(10);
}

/// A store that waits `delay` on each read and records how many reads of manifests and of
/// Parquet files are in flight.
#[derive(Debug)]
struct Recording {
    inner: Arc<InMemory>,
    delay: Duration,
    gate: Option<Gate>,
    manifests: AtomicUsize,
    parquet: AtomicUsize,
    manifest_gets: AtomicUsize,
    most_manifests: AtomicUsize,
    /// Reads of manifests or Parquet files that started while one of the other was in flight.
    overlapped: AtomicUsize,
}

impl std::fmt::Display for Recording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Recording")
    }
}

impl Recording {
    async fn read<T>(&self, location: &Path, read: impl Future<Output = T>) -> T {
        if let Some(gate) = &self.gate {
            return self.read_gated(gate, location, read).await;
        }
        let name = location.as_ref();
        let counter = if name.contains("/manifest-") {
            self.manifest_gets.fetch_add(1, Ordering::SeqCst);
            let now = self.manifests.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_manifests.fetch_max(now, Ordering::SeqCst);
            if self.parquet.load(Ordering::SeqCst) > 0 {
                self.overlapped.fetch_add(1, Ordering::SeqCst);
            }
            Some(&self.manifests)
        } else if name.ends_with(".parquet") {
            self.parquet.fetch_add(1, Ordering::SeqCst);
            if self.manifests.load(Ordering::SeqCst) > 0 {
                self.overlapped.fetch_add(1, Ordering::SeqCst);
            }
            Some(&self.parquet)
        } else {
            None
        };
        tokio::time::sleep(self.delay).await;
        let result = read.await;
        if let Some(counter) = counter {
            counter.fetch_sub(1, Ordering::SeqCst);
        }
        result
    }

    /// [`Self::read`] through `gate`.
    async fn read_gated<T>(
        &self,
        gate: &Gate,
        location: &Path,
        read: impl Future<Output = T>,
    ) -> T {
        if location.as_ref().contains("/manifest-") {
            let gets = self.manifest_gets.fetch_add(1, Ordering::SeqCst) + 1;
            gate.manifest_gets.send_replace(gets);
            if gets == 1 {
                // The first manifest read stays open until the scan has issued another.
                let mut gets = gate.manifest_gets.subscribe();
                let waited = tokio::time::timeout(Gate::WAIT, gets.wait_for(|gets| *gets > 1));
                if waited.await.is_ok() {
                    self.most_manifests.store(2, Ordering::SeqCst);
                }
            }
        }
        read.await
    }
}

#[async_trait::async_trait]
impl ObjectStore for Recording {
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
        self.read(location, self.inner.get_opts(location, options))
            .await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.read(location, self.inner.get_ranges(location, ranges))
            .await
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

async fn query(
    f: &Fixture,
    ctx: &SessionContext,
    lazy: bool,
    filters: &[Expr],
    limit: Option<usize>,
) -> Result<(Vec<i32>, usize, [f64; 3])> {
    run_query(f, ctx, lazy, filters, limit, false).await
}

/// [`query`], with the scan split over the session's target partitions when `optimize`, as the
/// optimizer splits it for a query: the default planner's single file group by byte ranges.
#[expect(clippy::expect_used)]
async fn run_query(
    f: &Fixture,
    ctx: &SessionContext,
    lazy: bool,
    filters: &[Expr],
    limit: Option<usize>,
    optimize: bool,
) -> Result<(Vec<i32>, usize, [f64; 3])> {
    let scan = f.scan.clone().with_streamed_files(lazy);
    let start = Instant::now();
    let ms = || start.elapsed().as_secs_f64() * 1000.;
    let state = ctx.state();
    let mut plan = scan
        .create_physical_plan(&state, Some(&vec![0]), filters, limit, None)
        .await?;
    // A pushed limit keeps the scan on the one partition its limit operator requires.
    if optimize && limit.is_none() {
        use datafusion::common::tree_node::{Transformed, TreeNode};
        // What the optimizer does to a scan below an operator that runs on all partitions.
        let partitions = state.config().target_partitions();
        plan = plan
            .transform_up(|node| {
                Ok(
                    match node.repartitioned(partitions, state.config_options())? {
                        Some(split) => Transformed::yes(split),
                        None => Transformed::no(node),
                    },
                )
            })?
            .data;
    }
    let planned = ms();
    let partitions = plan.output_partitioning().partition_count();
    let mut stream = execute_stream(plan, ctx.task_ctx())?;
    let mut ids = vec![];
    let mut first = None;
    while let Some(batch) = stream.try_next().await? {
        if batch.num_rows() > 0 {
            first.get_or_insert_with(ms);
            ids.extend_from_slice(
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("id column")
                    .values(),
            );
        }
    }
    let total = ms();
    ids.sort_unstable();
    Ok((ids, partitions, [planned, first.unwrap_or(total), total]))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pushed_limit_opens_only_the_manifests_that_cover_it() -> Result<()> {
    let f = fixture(11, 5, 5).await?;
    // Each manifest holds five one-row files, so six rows need the first two manifests.
    let objects = StoreContext::new(f.store.clone(), &f.table)?.prefixed;
    for m in 2..11 {
        objects
            .delete(&Path::from(format!("manifest-{m}.avro")))
            .await?;
    }
    let ctx = f.session(Duration::from_millis(1));
    for lazy in [false, true] {
        let (ids, _, _) = query(&f, &ctx, lazy, &[], Some(6)).await?;
        assert_eq!(ids, [-1, -1, -1, -1, 1, 2]);
        // A filter or no limit at all still reads every manifest.
        assert!(query(&f, &ctx, lazy, &[], None).await.is_err());
        assert!(
            query(&f, &ctx, lazy, &[col("id").gt(lit(0))], Some(6))
                .await
                .is_err()
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_manifest_is_read_on_every_partition() -> Result<()> {
    let f = fixture(1, 64, 4).await?;
    let ctx = f.session(Duration::ZERO);
    let (ids, partitions, _) = query(&f, &ctx, true, &[col("id").gt(lit(0))], None).await?;
    assert_eq!(partitions, 8);
    assert_eq!(ids, [1; 16]);
    let (all, _, _) = query(&f, &ctx, true, &[], None).await?;
    let expected: Vec<_> = std::iter::repeat_n(-1, 48).chain([1; 16]).collect();
    assert_eq!(all, expected);
    Ok(())
}

/// A listing holds every file once even where the manifest list counts too few or too many.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn listings_read_each_file_once_whatever_the_list_counts() -> Result<()> {
    for listed in [0, 1, 3, 100] {
        let f = fixture_listing(2, 7, 1, |manifest| {
            manifest.added_files_count = Some(listed);
            manifest.existing_files_count = Some(0);
        })
        .await?;
        let ctx = f.session(Duration::ZERO);
        let (ids, _, _) = query(&f, &ctx, true, &[col("id").gt(lit(0))], None).await?;
        assert_eq!(
            ids,
            [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2],
            "{listed:?}"
        );
    }
    Ok(())
}

/// Resolving a table reads its snapshot's few manifests ahead of planning its scan, which then
/// finds them in the cache rather than read them again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolving_a_table_reads_its_snapshot_ahead_of_planning() -> Result<()> {
    let f = fixture(2, 2, 1).await?;
    let store = f.recording(Duration::ZERO);
    let ctx = f.session_with(store.clone(), 1);
    f.scan.load_snapshot_early(&ctx.state());
    for _ in 0..400 {
        if store.manifest_gets.load(Ordering::SeqCst) == 2
            && store.manifests.load(Ordering::SeqCst) == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 2);
    for lazy in [false, true] {
        let (ids, _, _) = query(&f, &ctx, lazy, &[col("id").gt(lit(0))], None).await?;
        assert_eq!(ids, [1, 1, 2, 2], "lazy: {lazy}");
    }
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 2);
    Ok(())
}

/// A snapshot with more than a few manifests is planned from its list: resolving reads only its
/// list.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolving_a_table_with_many_manifests_reads_only_its_list() -> Result<()> {
    let f = fixture(6, 1, 1).await?;
    let store = f.recording(Duration::ZERO);
    let ctx = f.session_with(store.clone(), 1);
    f.scan.load_snapshot_early(&ctx.state());
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 0);
    let (ids, _, _) = query(&f, &ctx, false, &[col("id").gt(lit(0))], None).await?;
    assert_eq!(ids, [1, 2, 3, 4, 5, 6]);
    Ok(())
}

/// A stream loads the manifests after its current one while the Parquet scan reads, instead
/// of one at a time after each scan drains.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streaming_scans_load_manifests_ahead_of_their_parquet_reads() -> Result<()> {
    // More manifests than a stream keeps in flight, so that later ones load while the files of
    // earlier ones are read.
    let manifests = 2 * MANIFEST_FETCH_CONCURRENCY;
    let f = fixture(manifests, 2, 1).await?;
    let store = f.gated();
    let ctx = f.session_with(store.clone(), 1);
    let (ids, _, _) = query(&f, &ctx, true, &[col("id").gt(lit(0))], None).await?;
    let expected: Vec<_> = (1..=manifests as i32).flat_map(|id| [id, id]).collect();
    assert_eq!(ids, expected);
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), manifests);
    // Another manifest was loading while the first was: the scan had started loading the
    // manifests after it before it could read the first one's files.
    assert_eq!(store.most_manifests.load(Ordering::SeqCst), 2);
    Ok(())
}

/// Streaming scans and the default planner decode each manifest of a table once between them,
/// into one entry of the cache they share, whichever reads the table first, and return the same
/// rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streaming_scans_reuse_decoded_manifests() -> Result<()> {
    let f = fixture(11, 5, 5).await?;
    let filters = [col("id").gt(lit(0))];
    for streaming_first in [true, false] {
        let store = f.recording(Duration::ZERO);
        let ctx = f.session_with(store.clone(), 8);
        let cache = IcebergMetadataCache::of(ctx.state().config())?;
        let (first, _, _) = query(&f, &ctx, streaming_first, &filters, None).await?;
        assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 11);
        let (second, _, _) = query(&f, &ctx, !streaming_first, &filters, None).await?;
        let (again, _, _) = query(&f, &ctx, streaming_first, &filters, None).await?;
        assert_eq!(first, second);
        assert_eq!(first, again);
        assert_eq!(first, (1..=11).collect::<Vec<_>>());
        assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 11);
        cache.manifests.run_pending_tasks().await;
        assert_eq!(cache.manifests.entry_count(), 11, "{streaming_first}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_a_streaming_scan_stops_its_manifest_loads() -> Result<()> {
    // More manifests than a listing of small ones keeps in flight.
    let manifests = 2 * MAX_SELECTION_CONCURRENCY;
    let f = fixture(manifests, 2, 1).await?;
    let store = f.recording(Duration::from_millis(20));
    let ctx = f.session_with(store.clone(), 1);
    let plan = f
        .scan
        .clone()
        .with_streamed_files(true)
        .create_physical_plan(&ctx.state(), Some(&vec![0]), &[], None, None)
        .await?;
    let mut stream = execute_stream(plan, ctx.task_ctx())?;
    assert!(stream.try_next().await?.is_some());
    drop(stream);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let gets = store.manifest_gets.load(Ordering::SeqCst);
    assert!(gets < manifests, "{gets} manifests read");
    let cache = IcebergMetadataCache::of(ctx.state().config())?;
    assert_eq!(cache.manifests.callers_in_flight(), 0);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), gets);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scan_every_manifest_once_and_respect_the_global_limit() -> Result<()> {
    let f = fixture(11, 5, 5).await?;
    let ctx = f.session(Duration::ZERO);
    for lazy in [false, true] {
        let (ids, partitions, _) = query(&f, &ctx, lazy, &[col("id").gt(lit(0))], None).await?;
        if lazy {
            assert_eq!(partitions, 8);
        }
        assert_eq!(ids, (1..=11).collect::<Vec<_>>());
        // The listing gives a read under a limit only the files that hold its rows.
        let (ids, _, _) = query(&f, &ctx, lazy, &[], Some(6)).await?;
        assert_eq!(ids, [-1, -1, -1, -1, 1, 2]);
    }
    let (all, _, _) = query(&f, &ctx, true, &[], None).await?;
    let expected: Vec<_> = std::iter::repeat_n(-1, 44).chain(1..=11).collect();
    assert_eq!(all, expected);
    Ok(())
}

/// Run in an optimized build. Each mode gets fresh decoded-metadata and Parquet caches, reads
/// a cold and then a warm pass, and prints one JSON line per pass.
///
/// `MANIFEST_BENCH_MANIFESTS` and `MANIFEST_BENCH_FILES` shape the table,
/// `MANIFEST_BENCH_MATCH_EVERY` keeps one file in so many, `MANIFEST_BENCH_LIMIT` reads an
/// unfiltered `LIMIT n` instead, `MANIFEST_BENCH_GET_MS` adds latency to each read,
/// `MANIFEST_BENCH_PARTITIONS` sets the session's target partitions and
/// `MANIFEST_BENCH_MODES` lists the modes in the order they run (`default`, which plans the
/// files, and `streaming`, which reads them as they are listed).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "manifest scan benchmark"]
async fn benchmark_manifest_scans() -> Result<()> {
    let size = |key: &str, default| {
        std::env::var(key)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let count = size("MANIFEST_BENCH_MANIFESTS", 96);
    let files = size("MANIFEST_BENCH_FILES", 256);
    let delay = Duration::from_millis(size("MANIFEST_BENCH_GET_MS", 0) as u64);
    let match_every = size("MANIFEST_BENCH_MATCH_EVERY", files).max(1);
    let partitions = size("MANIFEST_BENCH_PARTITIONS", 8).max(1);
    // An unfiltered `LIMIT n` scan instead of the selective filter.
    let limit = Some(size("MANIFEST_BENCH_LIMIT", 0)).filter(|&n| n > 0);
    let modes = std::env::var("MANIFEST_BENCH_MODES").unwrap_or("default,streaming".into());
    let f = fixture(count, files, match_every).await?;
    let expected = (1..=count as i32)
        .flat_map(|id| std::iter::repeat_n(id, files.div_ceil(match_every)))
        .collect::<Vec<_>>();
    let filters = match limit {
        Some(_) => vec![],
        None => vec![col("id").gt(lit(0))],
    };
    for mode in modes.split(',') {
        let lazy = mode == "streaming";
        let store: Arc<dyn object_store::ObjectStore> = if delay.is_zero() {
            f.store.clone()
        } else {
            use object_store::throttle::{ThrottleConfig, ThrottledStore};
            Arc::new(ThrottledStore::new(
                f.store.clone(),
                ThrottleConfig {
                    wait_get_per_call: delay,
                    ..Default::default()
                },
            ))
        };
        let ctx = f.session_with(store, partitions);
        // The fixture's files are tiny; real ones pass the size at which the optimizer splits
        // a file scan by byte ranges.
        ctx.state_ref()
            .write()
            .config_mut()
            .options_mut()
            .optimizer
            .repartition_file_min_size = 0;
        for pass in ["cold", "warm"] {
            let (ids, scan_partitions, [plan, first, total]) =
                run_query(&f, &ctx, lazy, &filters, limit, true).await?;
            match limit {
                Some(limit) => assert_eq!(ids.len(), limit),
                None => assert_eq!(ids, expected),
            }
            println!(
                "MANIFEST_SCAN {{\"mode\":\"{mode}\",\"pass\":\"{pass}\",\"partitions\":{scan_partitions},\"plan_ms\":{plan:.3},\"first_ms\":{first:.3},\"total_ms\":{total:.3},\"rows\":{}}}",
                ids.len()
            );
        }
    }
    Ok(())
}

/// A store that records the most reads of data files in flight at once since it was last reset,
/// each taking `delay`.
#[derive(Debug)]
struct ConcurrentReads {
    inner: Arc<InMemory>,
    delay: Duration,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    reads: AtomicUsize,
}

impl ConcurrentReads {
    fn reset(&self) {
        self.peak.store(0, Ordering::SeqCst);
        self.reads.store(0, Ordering::SeqCst);
    }

    /// The reads of data files since the store was last reset.
    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl std::fmt::Display for ConcurrentReads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ConcurrentReads")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for ConcurrentReads {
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
        if !location.as_ref().ends_with(".parquet") {
            return self.inner.get_opts(location, options).await;
        }
        self.reads.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        let result = self.inner.get_opts(location, options).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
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

/// The files that an unfiltered limit keeps hold the rows it needs, all of them: the scan reads
/// them at once, in a stream each up to the session's partitions, rather than one after another.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unfiltered_limit_reads_the_files_it_keeps_at_once() -> Result<()> {
    // Ten one-row files in a manifest, every one read for its ID.
    let f = fixture(1, 10, 1).await?;
    let store = Arc::new(ConcurrentReads {
        inner: f.store.clone(),
        delay: Duration::from_millis(20),
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        reads: AtomicUsize::new(0),
    });
    for streamed in [false, true] {
        let options = IcebergMetadataCacheOptions {
            manifest_prefetch: false,
            ..Default::default()
        };
        let config = SessionConfig::new()
            .with_target_partitions(4)
            .with_extension(Arc::new(IcebergMetadataCache::new(&options)));
        let ctx = SessionContext::new_with_config(config);
        ctx.register_object_store(&f.table, store.clone());
        let scan = f.scan.clone().with_streamed_files(streamed);
        let plan = scan
            .create_physical_plan(&ctx.state(), Some(&vec![0]), &[], Some(10), None)
            .await?;
        // Planning reads the files' footers together, or the read as they are listed; the scan
        // reads their rows.
        store.reset();
        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 10);
        assert!(
            store.peak() > 1,
            "the scan read its files one at a time ({} at once, streamed: {streamed})",
            store.peak()
        );

        // A limit below the rows of the files keeps fewer, which the scan reads all the same.
        let plan = scan
            .create_physical_plan(&ctx.state(), Some(&vec![0]), &[], Some(3), None)
            .await?;
        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }
    Ok(())
}

/// The streams that a scan's files are grouped in: up to the partitions, each file once, of
/// similar weight by bytes and the cost of opening a file.
#[test]
fn files_spread_over_the_partitions_by_weight() {
    use datafusion::datasource::listing::PartitionedFile;

    let files = |sizes: &[u64]| -> Vec<PartitionedFile> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| PartitionedFile::new(format!("f{i}"), size))
            .collect()
    };
    let paths = |groups: &[datafusion::datasource::physical_plan::FileGroup]| {
        groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|file| file.path().to_string())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    // Ten equal files over four streams: three, three, two and two, in their order.
    let groups = IcebergScan::create_file_groups(files(&[100; 10]), 4);
    let mut sizes: Vec<_> = groups.iter().map(|group| group.len()).collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [2, 2, 3, 3]);
    let mut all: Vec<_> = paths(&groups).concat();
    for group in paths(&groups) {
        let mut sorted = group.clone();
        sorted.sort_by_key(|path| path[1..].parse::<usize>().unwrap_or(0));
        assert_eq!(group, sorted);
    }
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 10);
    // More streams than files: a stream each. None for no files; one for no partitions.
    assert_eq!(IcebergScan::create_file_groups(files(&[1; 3]), 8).len(), 3);
    assert!(IcebergScan::create_file_groups(vec![], 8).is_empty());
    assert_eq!(IcebergScan::create_file_groups(files(&[1; 3]), 0).len(), 1);
    assert_eq!(IcebergScan::create_file_groups(files(&[7]), 1).len(), 1);
    // A large file streams alone beside the small files, which open as much as it reads.
    let groups = paths(&IcebergScan::create_file_groups(
        files(&[64 << 20, 1 << 10, 1 << 10, 1 << 10, 1 << 10]),
        3,
    ));
    assert!(groups.contains(&vec!["f0".to_string()]));
    assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), 5);
}

/// A filtered limit needs the rows of the files its streams get to: planning reads the footers
/// of a first wave of files, not of every file, and the scan finds the rest as it reaches them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_filtered_limit_plans_a_first_wave_of_files() -> Result<()> {
    // Twenty one-row files in a manifest, each matching the filter.
    let f = fixture(1, 20, 1).await?;
    let store = Arc::new(ConcurrentReads {
        inner: f.store.clone(),
        delay: Duration::ZERO,
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        reads: AtomicUsize::new(0),
    });
    let session = || {
        let options = IcebergMetadataCacheOptions {
            manifest_prefetch: false,
            ..Default::default()
        };
        let config = SessionConfig::new()
            .with_target_partitions(2)
            .with_extension(Arc::new(IcebergMetadataCache::new(&options)));
        let ctx = SessionContext::new_with_config(config);
        ctx.register_object_store(&f.table, store.clone());
        ctx
    };
    let ctx = session();
    let filters = [col("id").gt(lit(0))];
    let planned_scan = f.scan.clone().with_streamed_files(false);
    let plan = planned_scan
        .create_physical_plan(&ctx.state(), Some(&vec![0]), &filters, Some(3), None)
        .await?;
    let planned = store.reads();
    assert!(planned > 0 && planned < 20, "planning read {planned} files");
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);

    // Without a limit, planning reads every footer.
    store.reset();
    planned_scan
        .create_physical_plan(&session().state(), Some(&vec![0]), &filters, None, None)
        .await?;
    assert!(store.reads() >= 20, "planning read {} files", store.reads());

    // A read of the files as they are listed plans none, and finds the limit's rows.
    store.reset();
    let ctx = session();
    let plan = f
        .scan
        .clone()
        .with_streamed_files(true)
        .create_physical_plan(&ctx.state(), Some(&vec![0]), &filters, Some(3), None)
        .await?;
    assert_eq!(store.reads(), 0, "planning read {} files", store.reads());
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    Ok(())
}

/// The rows that a snapshot's files hold of a value are a query over its files relation, which
/// the snapshot answers from what it keeps once every manifest that may hold the value was
/// decoded: an index of the column's bounds. A count from manifests not yet decoded estimates
/// them, and the next query counts again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_snapshot_keeps_the_rows_its_files_hold_of_a_value_once_counted_exactly() -> Result<()> {
    use datafusion::common::ScalarValue;

    // Four manifests of two one-row files whose IDs are at least the manifest's number.
    let f = fixture(4, 2, 1).await?;
    let ctx = f.session(Duration::ZERO);
    let cache = IcebergMetadataCache::of(ctx.state().config())?;
    let store_ctx =
        StoreContext::new(f.store.clone(), &f.table)?.with_metadata_cache(Some(Arc::clone(&cache)));
    let two = [ScalarValue::Int32(Some(2))];
    let may_hold = async || -> Result<u64> {
        let rows = f.scan.file_rows("id", 1, &two, &cache, &store_ctx).await?;
        Ok(rows[0].1.may_hold)
    };
    let kept = async || -> Result<bool> {
        let snapshot_files = f.scan.load_snapshot_files(&cache, &store_ctx).await?;
        Ok(snapshot_files.value_rows(1, &two[0]).is_some()
            || matches!(snapshot_files.bounds_index(1), Some(Some(_))))
    };
    // No manifest is decoded: each counts all its rows, which is not kept.
    assert_eq!(may_hold().await?, 8);
    assert!(!kept().await?);
    // A scan decodes them: only the first two manifests' files may hold 2.
    query(&f, &ctx, false, &[], None).await?;
    assert_eq!(may_hold().await?, 4);
    assert!(kept().await?);
    // The exact count is kept, whatever the manifest cache keeps.
    cache.manifests.invalidate_all();
    cache.manifests.run_pending_tasks().await;
    assert_eq!(may_hold().await?, 4);
    Ok(())
}

/// A snapshot finds its manifests' files through the references it keeps while anything holds
/// them, and through the cache again once nothing does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_snapshot_reads_its_files_again_once_nothing_holds_them() -> Result<()> {
    use super::snapshot_files::SnapshotFiles;

    let f = fixture(3, 2, 1).await?;
    let store = f.recording(Duration::ZERO);
    let store_ctx = StoreContext::new(store.clone(), &f.table)?;
    let new_cache = || {
        Arc::new(IcebergMetadataCache::new(&IcebergMetadataCacheOptions {
            manifest_prefetch: false,
            ..Default::default()
        }))
    };
    let cache = new_cache();
    let snapshot = f
        .scan
        .current_snapshot()
        .ok_or_else(|| datafusion::common::DataFusionError::Internal("no snapshot".into()))?;
    let files = SnapshotFiles::load(
        &cache,
        &f.table,
        &store_ctx,
        snapshot.manifest_list(),
        crate::spec::FormatVersion::V2,
    )
    .await?;
    let manifest = &files.data_manifests()[0];
    drop(manifest.files(&cache.manifests, &store_ctx, false).await?);
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 1);
    // While the cache holds the files, the snapshot finds them without reading.
    assert!(manifest.cached_files(&cache.manifests).await.is_some());
    manifest.files(&cache.manifests, &store_ctx, false).await?;
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 1);
    // Once nothing holds them, the snapshot asks a cache, which reads them again.
    drop(cache);
    let cache = new_cache();
    assert!(manifest.cached_files(&cache.manifests).await.is_none());
    let reread = manifest.files(&cache.manifests, &store_ctx, false).await?;
    assert_eq!(store.manifest_gets.load(Ordering::SeqCst), 2);
    assert_eq!(reread.len(), 2);
    Ok(())
}

/// Planning a scan by its one filter `id = v` counts what the frequencies of `id` would of `v`:
/// the counts it keeps equal those a walk of every file finds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn planning_by_an_equality_keeps_the_rows_a_walk_of_the_files_counts() -> Result<()> {
    use datafusion::common::{ScalarValue, plan_datafusion_err};
    use lakeserve_common_datafusion::scan::FileRows;

    let f = fixture(5, 3, 2).await?;
    for value in [1, 2, 4] {
        let ctx = f.session(Duration::ZERO);
        let cache = IcebergMetadataCache::of(ctx.state().config())?;
        let store_ctx = StoreContext::new(f.store.clone(), &f.table)?;
        let literal = ScalarValue::Int32(Some(value));
        f.scan
            .plan_files(&ctx.state(), &[col("id").eq(lit(value))], None)
            .await?;
        let snapshot_files = f.scan.load_snapshot_files(&cache, &store_ctx).await?;
        let kept = snapshot_files
            .value_rows(1, &literal)
            .ok_or_else(|| plan_datafusion_err!("planning by id = {value} kept no rows"))?;
        // A walk of every file of the snapshot, all decoded, counts the same.
        query(&f, &ctx, false, &[], None).await?;
        let mut walked = [FileRows::default()];
        let complete = f
            .scan
            .count_file_rows("id", &[&literal], &mut walked, &snapshot_files, &cache)
            .await;
        assert!(complete, "id = {value}");
        assert_eq!(kept, walked[0], "id = {value}");
    }
    Ok(())
}

/// A read of the files as they are listed returns the rows that a read of the files chosen at
/// planning returns, whether the snapshot's files are listed from its manifests or, once they are
/// all decoded, from the listing the snapshot keeps.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn listed_reads_return_what_planned_reads_return() -> Result<()> {
    let f = fixture(6, 4, 2).await?;
    let cases: Vec<(Vec<Expr>, Option<usize>)> = vec![
        (vec![], None),
        (vec![col("id").gt(lit(0))], None),
        (vec![col("id").eq(lit(3))], None),
        (vec![col("id").gt(lit(2)), col("id").lt(lit(5))], None),
        (vec![col("id").lt(lit(0))], None),
        (vec![], Some(5)),
        (vec![col("id").gt(lit(0))], Some(3)),
    ];
    for (filters, limit) in cases {
        let planned = {
            let ctx = f.session(Duration::ZERO);
            query(&f, &ctx, false, &filters, limit).await?.0
        };
        let ctx = f.session(Duration::ZERO);
        let cache = IcebergMetadataCache::of(ctx.state().config())?;
        for pass in ["manifests", "kept listing"] {
            let (listed, _, _) = query(&f, &ctx, true, &filters, limit).await?;
            match limit {
                // A limit takes any rows: as many as there are.
                Some(_) => assert_eq!(listed.len(), planned.len(), "{filters:?} from {pass}"),
                None => assert_eq!(listed, planned, "{filters:?} from {pass}"),
            }
        }
        // Every manifest was decoded, and the snapshot keeps its listing.
        let store_ctx = StoreContext::new(f.store.clone(), &f.table)?;
        let files = f.scan.load_snapshot_files(&cache, &store_ctx).await?;
        if limit.is_none() {
            assert!(files.listing(&cache.manifests).await.is_some());
        }
    }
    Ok(())
}

/// The top-N of a read of the files as they are listed takes the files that may hold its first
/// rows, as planning does, from the manifests and from the kept listing alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_listed_top_n_reads_the_files_that_hold_its_first_rows() -> Result<()> {
    use super::planning::TopNFiles;

    let f = fixture(5, 3, 1).await?;
    for descending in [true, false] {
        let top_n = TopNFiles {
            field_id: 1,
            descending,
            nulls_first: false,
            fetch: 4,
        };
        let rows = async |streamed: bool, ctx: &SessionContext| -> Result<Vec<i32>> {
            let plan = f
                .scan
                .clone()
                .with_top_n(top_n.clone())
                .with_streamed_files(streamed)
                .create_physical_plan(&ctx.state(), Some(&vec![0]), &[], None, None)
                .await?;
            let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
            let mut ids: Vec<i32> = batches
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
            if descending {
                ids.reverse();
            }
            ids.truncate(4);
            Ok(ids)
        };
        let planned = rows(false, &f.session(Duration::ZERO)).await?;
        let ctx = f.session(Duration::ZERO);
        assert_eq!(rows(true, &ctx).await?, planned, "descending: {descending}");
        assert_eq!(
            rows(true, &ctx).await?,
            planned,
            "descending: {descending}, kept"
        );
    }
    Ok(())
}

/// An aggregate that metadata answers for some files is, over a read of the files as they are
/// listed, the union of its aggregate over their metadata and over the other files' rows: it
/// returns what the aggregate over every row returns.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_aggregate_over_listed_files_takes_what_their_metadata_answers() -> Result<()> {
    use datafusion::functions_aggregate::expr_fn::{count, max, min};
    use datafusion::logical_expr::LogicalPlanBuilder;
    use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};
    use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;

    use crate::logical::{IcebergMetadataAggregateRewriter, IcebergTableSource};

    let f = fixture(4, 3, 2).await?;
    let filters_of = [
        vec![],
        vec![col("id").gt(lit(0))],
        vec![col("id").gt(lit(2))],
        vec![col("id").lt(lit(0))],
    ];
    for filters in filters_of {
        let answer = async |streamed: bool| -> Result<(String, bool)> {
            let options = IcebergMetadataCacheOptions {
                manifest_prefetch: false,
                stream_files: streamed,
                ..Default::default()
            };
            let config = SessionConfig::new()
                .with_target_partitions(4)
                .with_extension(Arc::new(IcebergMetadataCache::new(&options)));
            let ctx = SessionContext::new_with_config(config);
            ctx.register_object_store(&f.table, f.store.clone());
            let source = Arc::new(IcebergTableSource::new(Arc::new(
                f.scan.clone().with_streamed_files(streamed),
            )));
            let plan = LogicalPlanBuilder::scan_with_filters("t", source, None, filters.clone())?
                .aggregate(
                    Vec::<Expr>::new(),
                    vec![
                        count(lit(1)),
                        count(col("id")),
                        min(col("id")),
                        max(col("id")),
                    ],
                )?
                .build()?;
            let state = ctx.state();
            let rewritten = IcebergMetadataAggregateRewriter
                .rewrite(plan, &state)
                .await?;
            let union = format!("{}", rewritten.data.display_indent()).contains("answered_files");
            let planner = DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(
                crate::IcebergPhysicalPlanner,
            )]);
            let physical = planner
                .create_physical_plan(&rewritten.data, &state)
                .await?;
            let batches = datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
            Ok((
                datafusion::arrow::util::pretty::pretty_format_batches(&batches)?.to_string(),
                union,
            ))
        };
        let (planned, _) = answer(false).await?;
        let (listed, union) = answer(true).await?;
        assert_eq!(listed, planned, "{filters:?}");
        assert!(union, "{filters:?}: no union with the files' metadata");
    }
    Ok(())
}
