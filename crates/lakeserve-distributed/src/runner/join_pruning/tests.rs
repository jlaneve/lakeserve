use datafusion::arrow::array::{Float64Array, Int64Array, StringArray, StringViewArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::ColumnStatistics;
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::object_store::memory::InMemory;
use datafusion::object_store::path::Path;
use datafusion::object_store::{ObjectStore, ObjectStoreExt};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::physical_expr::expressions::lit;
use datafusion::physical_plan::collect;
use lakeserve_common_datafusion::scan::ParquetRowGroup;
use lakeserve_execution::job_runner::LocalJobRunner;
use lakeserve_execution::options::default_session_options;
use lakeserve_iceberg::utils::transform::{bucket_bytes, bucket_long};
use tokio::runtime::Handle;

use super::*;
use crate::runner::rerun::reset_for_rerun;
use crate::runner::{Background, BackgroundOptions};

/// The selection of every join, chains as given.
fn selection(chains: bool) -> Selection {
    Selection {
        prune: true,
        max_rows: usize::MAX,
        chains,
        partitioned: false,
        skip_unprunable: true,
        build_once: None,
        adaptive: None,
    }
}

/// A deterministic sequence of numbers below `bound`.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self, bound: i64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % bound as u64) as i64
    }
}

fn int_set(values: &[Option<i64>]) -> KeySet {
    let array: ArrayRef = Arc::new(Int64Array::from(values.to_vec()));
    KeySet::try_new(&DataType::Int64, &[array])
        .unwrap()
        .unwrap()
}

#[test]
fn an_adapted_join_collects_its_build_and_reads_its_probe_side_where_it_is() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let side = || -> Arc<dyn ExecutionPlan> {
        Arc::new(datafusion::physical_plan::empty::EmptyExec::new(
            Arc::clone(&schema),
        ))
    };
    let key = || -> PhysicalExprRef { Arc::new(Column::new("k", 0)) };
    let hashed = |plan| -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(RepartitionExec::try_new(
            plan,
            Partitioning::Hash(vec![key()], 8),
        )?))
    };
    let probe = side();
    let join = HashJoinExec::try_new(
        hashed(side())?,
        hashed(Arc::clone(&probe))?,
        vec![(key(), key())],
        None,
        &JoinType::Inner,
        None,
        PartitionMode::Partitioned,
        NullEquality::NullEqualsNothing,
        false,
    )?;
    let build = side();
    let adapted = with_adapted_build(&join, Arc::clone(&build), false)?;
    let collected = adapted.downcast_ref::<HashJoinExec>().unwrap();
    assert_eq!(*collected.partition_mode(), PartitionMode::CollectLeft);
    assert!(Arc::ptr_eq(collected.left(), &build));
    assert!(Arc::ptr_eq(collected.right(), &probe));
    // For an operator above, its output is exchanged as the partitioned join's was.
    let rehashed = with_adapted_build(&join, build, true)?;
    let exchange = rehashed.downcast_ref::<RepartitionExec>().unwrap();
    assert_eq!(exchange.partitioning(), &join.properties().partitioning);
    assert!(exchange.input().is::<HashJoinExec>());
    Ok(())
}

#[test]
fn an_adaptive_build_sends_its_workers_at_most_half_the_probe_side() {
    let adaptive = super::Adaptive {
        workers: 4,
        min_probe_bytes: 1 << 30,
        rows: 2_000_000,
        bytes: 128 << 20,
    };
    // Below the least probe side, or on one worker, nothing adapts.
    assert_eq!(adaptive.caps((1 << 30) - 1), None);
    assert_eq!(
        super::Adaptive {
            workers: 1,
            ..adaptive
        }
        .caps(8 << 30),
        None
    );
    // 1 GiB of probe: each of four workers may receive 128 MiB, half of it all told.
    assert_eq!(adaptive.caps(1 << 30), Some((2_000_000, 128 << 20)));
    // The collected-join thresholds bound it whatever the probe side.
    assert_eq!(adaptive.caps(64 << 30), Some((2_000_000, 128 << 20)));
    assert_eq!(
        super::Adaptive {
            workers: 16,
            ..adaptive
        }
        .caps(1 << 30),
        Some((2_000_000, 32 << 20))
    );
}

#[test]
fn the_set_agrees_with_brute_force() {
    let mut numbers = Numbers(7);
    for round in 0..200 {
        let count = (round % 40) as usize;
        let keys: Vec<i64> = (0..count).map(|_| numbers.next(1000) - 500).collect();
        // Split over two arrays, as over two batches.
        let (a, b) = keys.split_at(count / 2);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(a.to_vec())),
            Arc::new(Int64Array::from(b.to_vec())),
        ];
        let set = KeySet::try_new(&DataType::Int64, &arrays).unwrap().unwrap();
        let strings: Vec<String> = keys.iter().map(|k| format!("{:04}", k + 500)).collect();
        let string_array: ArrayRef = Arc::new(StringArray::from(strings.clone()));
        let string_set = KeySet::try_new(&DataType::Utf8, &[string_array])
            .unwrap()
            .unwrap();
        for _ in 0..50 {
            let (x, y) = (numbers.next(1100) - 550, numbers.next(1100) - 550);
            let (lo, hi) = (x.min(y), x.max(y));
            let expected = keys.iter().any(|k| (lo..=hi).contains(k));
            let got = set.may_contain(&ScalarValue::Int64(Some(lo)), &ScalarValue::Int64(Some(hi)));
            assert_eq!(got, expected, "keys {keys:?} bounds [{lo}, {hi}]");
            // Strings by their bytes, against string bounds read as views.
            let (slo, shi) = (format!("{:04}", lo + 550), format!("{:04}", hi + 550));
            let expected = strings
                .iter()
                .any(|s| slo.as_str() <= s.as_str() && s.as_str() <= shi.as_str());
            let got = string_set.may_contain(
                &ScalarValue::Utf8View(Some(slo.clone())),
                &ScalarValue::Utf8View(Some(shi.clone())),
            );
            assert_eq!(got, expected, "strings {strings:?} bounds [{slo}, {shi}]");
        }
    }
}

#[test]
fn nulls_are_not_keys_and_unknown_bounds_keep_a_unit() {
    let set = int_set(&[Some(5), None, Some(5), Some(9), None]);
    assert_eq!(set.key_count(), 2);
    assert!(set.may_contain(&ScalarValue::Int64(Some(5)), &ScalarValue::Int64(Some(5))));
    assert!(!set.may_contain(&ScalarValue::Int64(Some(6)), &ScalarValue::Int64(Some(8))));
    // Integers compare by value whatever their width.
    assert!(!set.may_contain(&ScalarValue::Int32(Some(6)), &ScalarValue::Int32(Some(8))));
    // A NULL bound, or one of another type, keeps the unit.
    assert!(set.may_contain(&ScalarValue::Int64(None), &ScalarValue::Int64(Some(8))));
    assert!(set.may_contain(&ScalarValue::Date32(Some(6)), &ScalarValue::Date32(Some(8))));
    // An empty set holds nothing.
    let empty = int_set(&[None]);
    assert_eq!(empty.key_count(), 0);
    assert!(!empty.may_contain(
        &ScalarValue::Int64(Some(i64::MIN)),
        &ScalarValue::Int64(Some(i64::MAX))
    ));
}

#[test]
fn floating_point_and_boolean_keys_get_no_set() {
    let floats: ArrayRef = Arc::new(Float64Array::from(vec![0.0, -0.0, f64::NAN]));
    assert!(
        KeySet::try_new(&DataType::Float64, &[floats])
            .unwrap()
            .is_none()
    );
    let booleans: ArrayRef = Arc::new(datafusion::arrow::array::BooleanArray::from(vec![true]));
    assert!(
        KeySet::try_new(&DataType::Boolean, &[booleans])
            .unwrap()
            .is_none()
    );
}

#[test]
fn dictionary_keys_compare_by_their_values() {
    use datafusion::arrow::array::DictionaryArray;
    use datafusion::arrow::datatypes::Int32Type as Key;
    let dictionary: DictionaryArray<Key> = vec!["b", "d", "b"].into_iter().collect();
    let data_type = dictionary.data_type().clone();
    let set = KeySet::try_new(&data_type, &[Arc::new(dictionary) as ArrayRef])
        .unwrap()
        .unwrap();
    assert_eq!(set.key_count(), 2);
    let bound = |s: &str| {
        ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some(s.to_string()))),
        )
    };
    assert!(set.may_contain(&bound("a"), &bound("b")));
    assert!(!set.may_contain(&bound("c"), &bound("cz")));
    assert!(set.may_contain(&bound("c"), &bound("e")));
}

#[test]
fn buckets_follow_the_iceberg_bucket_function() {
    let set = int_set(&[Some(1), Some(2), Some(1000)]);
    let bits = set.buckets("iceberg.bucket(long)", 16).unwrap();
    for bucket in 0..16 {
        let expected = [1i64, 2, 1000]
            .iter()
            .any(|&key| bucket_long(key, 16) == bucket);
        assert_eq!(bits[bucket as usize], expected);
    }
    // A function the pass does not know, or one of another type, gives no buckets.
    assert!(set.buckets("iceberg.bucket(int)", 16).is_none());
    assert!(set.buckets("spark.hash", 16).is_none());
    assert!(
        set.buckets("iceberg.bucket(long)", i32::MAX as u32)
            .is_none()
    );
    let strings: ArrayRef = Arc::new(StringViewArray::from(vec!["x", "y"]));
    let strings = KeySet::try_new(&DataType::Utf8View, &[strings])
        .unwrap()
        .unwrap();
    let bits = strings.buckets("iceberg.bucket(string)", 8).unwrap();
    assert!(bits[bucket_bytes(b"x", 8) as usize] && bits[bucket_bytes(b"y", 8) as usize]);
    assert_eq!(
        bits.iter().filter(|bit| **bit).count() as i32,
        if bucket_bytes(b"x", 8) == bucket_bytes(b"y", 8) {
            1
        } else {
            2
        }
    );
}

#[test]
fn a_build_scan_keeps_the_constants_and_ordering_of_its_build() {
    use datafusion::physical_expr::PhysicalSortExpr;
    use datafusion::physical_plan::sorts::sort::SortExec;
    let schema = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Int64, true),
        Field::new("c", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7, 7, 7])),
            Arc::new(Int64Array::from(vec![3, 1, 2])),
        ],
    )
    .unwrap();
    let memory =
        MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], Arc::clone(&schema), None)
            .unwrap();
    let b: PhysicalExprRef = Arc::new(Column::new("b", 0));
    let c: PhysicalExprRef = Arc::new(Column::new("c", 1));
    let filtered: Arc<dyn ExecutionPlan> = Arc::new(
        FilterExec::try_new(
            Arc::new(BinaryExpr::new(Arc::clone(&b), Operator::Eq, lit(7i64))),
            memory,
        )
        .unwrap(),
    );
    let ordering = LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::clone(&c))]).unwrap();
    let build: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(ordering.clone(), filtered));
    let constant = |plan: &Arc<dyn ExecutionPlan>| {
        plan.equivalence_properties()
            .constants()
            .iter()
            .any(|constant| {
                constant
                    .expr
                    .downcast_ref::<Column>()
                    .is_some_and(|col| col.name() == "b")
            })
    };
    assert!(constant(&build));
    // The rows the build gave, sorted by `c`: the scan is ordered and `b` stays constant.
    let sorted_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7, 7, 7])),
            Arc::new(Int64Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();
    let scan = build_scan(&build, Arc::clone(&schema), vec![sorted_batch], false)
        .unwrap()
        .0;
    assert!(constant(&scan));
    assert_eq!(scan.output_ordering(), Some(&ordering));
    // Rows out of order, or a column that is not constant in them, are not declared so.
    let unsorted = build_scan(&build, Arc::clone(&schema), vec![batch], false)
        .unwrap()
        .0;
    assert!(unsorted.output_ordering().is_none());
    let varied = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7, 8])),
            Arc::new(Int64Array::from(vec![1, 2])),
        ],
    )
    .unwrap();
    assert!(!constant(
        &build_scan(&build, schema, vec![varied], false).unwrap().0
    ));
}

#[test]
#[expect(deprecated)]
fn builds_know_the_filters_they_read_from_outside_and_copies_keep_their_own() {
    use crate::test::{files, hash_join, parquet_scan_of};
    let key: PhysicalExprRef = Arc::new(Column::new("a", 0));
    let foreign = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&key)],
        lit(true),
    ));
    // A scan pruned by a join elsewhere in the plan.
    let scan = parquet_scan_of(files(&["s.parquet"]), Some(Arc::clone(&foreign) as _));
    let id = (Arc::clone(&foreign) as PhysicalExprRef)
        .expression_id()
        .unwrap();
    assert_eq!(outside_filters(&scan).unwrap(), Some(HashSet::from([id])));
    // The same filter produced by a join of the build itself.
    let inner = hash_join(
        parquet_scan_of(files(&["b.parquet"]), None),
        scan,
        JoinType::Inner,
        PartitionMode::CollectLeft,
    )
    .build()
    .unwrap()
    .with_dynamic_filter_expr(Arc::clone(&foreign))
    .unwrap();
    let inner: Arc<dyn ExecutionPlan> = Arc::new(inner);
    assert_eq!(outside_filters(&inner).unwrap(), Some(HashSet::new()));
    // A fresh copy is a new join that still produces that filter.
    let copy = fresh_copy(&inner).unwrap();
    assert!(!Arc::ptr_eq(&copy, &inner));
    let ids = |plan: &Arc<dyn ExecutionPlan>| {
        plan.dynamic_expressions_produced()
            .iter()
            .filter_map(|expr| expr.expression_id())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&copy), ids(&inner));
    assert!(!ids(&copy).is_empty());
}

/// A unit of `bytes` bytes whose `k` values lie in `[lo, hi]`, as Iceberg bounds them.
fn unit(name: &str, bytes: u64, bounds: Option<(i64, i64)>) -> PartitionedFile {
    let mut file = PartitionedFile::new(name, bytes);
    let column = match bounds {
        Some((lo, hi)) => ColumnStatistics {
            min_value: Precision::Inexact(ScalarValue::Int64(Some(lo))),
            max_value: Precision::Inexact(ScalarValue::Int64(Some(hi))),
            ..ColumnStatistics::new_unknown()
        },
        None => ColumnStatistics::new_unknown(),
    };
    file.extensions.insert(FileBounds(Arc::new(Statistics {
        num_rows: Precision::Exact(10),
        total_byte_size: Precision::Absent,
        column_statistics: vec![column],
    })));
    file
}

fn bucketed(name: &str, bucket: Option<u32>) -> PartitionedFile {
    let mut file = PartitionedFile::new(name, 100);
    file.extensions.insert(FileBuckets(vec![FileBucket {
        column: "k".to_string(),
        function: "iceberg.bucket(long)".to_string(),
        count: 16,
        bucket,
    }]));
    file
}

fn scan_config(groups: Vec<Vec<PartitionedFile>>) -> FileScanConfig {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    FileScanConfigBuilder::new(
        ObjectStoreUrl::local_filesystem(),
        Arc::new(ParquetSource::new(schema)),
    )
    .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
    .build()
}

fn names(config: &FileScanConfig) -> Vec<Vec<String>> {
    config
        .file_groups
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|f| f.object_meta.location.to_string())
                .collect()
        })
        .collect()
}

fn test_of(set: KeySet) -> Vec<KeyTest> {
    vec![KeyTest {
        column: 0,
        name: "k".to_string(),
        set: Arc::new(set),
    }]
}

#[test]
fn units_without_a_key_in_their_bounds_are_dropped_and_groups_kept() {
    let config = scan_config(vec![
        vec![
            unit("a", 400, Some((0, 99))),
            unit("b", 300, Some((100, 199))),
        ],
        vec![unit("c", 200, Some((200, 299))), unit("d", 100, None)],
    ]);
    let (pruned, counts) = prune_scan(
        &config,
        &test_of(int_set(&[Some(150), Some(250)])),
        false,
        None,
    );
    let pruned = pruned.unwrap();
    // `a` holds no key; `d` has no bounds and is kept. Survivors spread over both groups.
    assert_eq!(
        names(&pruned),
        vec![
            vec!["b".to_string()],
            vec!["c".to_string(), "d".to_string()]
        ]
    );
    assert_eq!(
        (counts.units, counts.kept_units, counts.by_bounds),
        (4, 3, 1)
    );
    assert_eq!((counts.bytes, counts.kept_bytes), (1000, 600));
    // Nothing to drop leaves the scan as it is.
    let (unchanged, _) = prune_scan(
        &config,
        &test_of(int_set(&[Some(50), Some(150), Some(250)])),
        false,
        None,
    );
    assert!(unchanged.is_none());
    // An empty build drops every unit, and the groups stay.
    let (none, counts) = prune_scan(&config, &[], true, None);
    assert_eq!(none.unwrap().file_groups.len(), 2);
    assert_eq!(counts.kept_units, 0);
}

#[test]
fn units_whose_bucket_holds_no_key_are_dropped() {
    let keys = [Some(3i64), Some(40)];
    let held: HashSet<i32> = keys.iter().map(|k| bucket_long(k.unwrap(), 16)).collect();
    let files: Vec<PartitionedFile> = (0..16)
        .map(|b| bucketed(&format!("f{b}"), Some(b)))
        .chain([bucketed("null", None)])
        .collect();
    let config = scan_config(vec![files]);
    let (pruned, counts) = prune_scan(&config, &test_of(int_set(&keys)), false, None);
    let kept: Vec<String> = names(&pruned.unwrap()).concat();
    let expected: Vec<String> = (0..16)
        .filter(|b| held.contains(b))
        .map(|b| format!("f{b}"))
        .collect();
    assert_eq!(kept, expected);
    assert_eq!(counts.by_buckets, 17 - expected.len());
}

#[test]
fn groups_that_are_buckets_or_ordered_keep_their_units() {
    use datafusion::physical_expr::Partitioning;
    let mut config = scan_config(vec![
        vec![
            unit("a", 400, Some((0, 99))),
            unit("b", 300, Some((100, 199))),
        ],
        vec![unit("c", 200, Some((200, 299)))],
    ]);
    config.output_partitioning = Some(Partitioning::UnknownPartitioning(2));
    let (pruned, _) = prune_scan(
        &config,
        &test_of(int_set(&[Some(150), Some(250)])),
        false,
        None,
    );
    assert_eq!(
        names(&pruned.unwrap()),
        vec![vec!["b".to_string()], vec!["c".to_string()]]
    );
}

/// A Parquet file of `k` values `keys` and a `v` of each, in an in-memory store.
async fn put_file(store: &InMemory, name: &str, keys: std::ops::Range<i64>) -> PartitionedFile {
    let k: ArrayRef = Arc::new(Int64Array::from_iter_values(keys.clone()));
    let v: ArrayRef = Arc::new(Int64Array::from_iter_values(keys.clone().map(|k| k * 10)));
    let batch = RecordBatch::try_from_iter([("k", k), ("v", v)]).unwrap();
    let mut bytes = vec![];
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let size = bytes.len() as u64;
    store.put(&Path::from(name), bytes.into()).await.unwrap();
    let column = |lo: i64, hi: i64| ColumnStatistics {
        min_value: Precision::Inexact(ScalarValue::Int64(Some(lo))),
        max_value: Precision::Inexact(ScalarValue::Int64(Some(hi))),
        ..ColumnStatistics::new_unknown()
    };
    let mut file = PartitionedFile::new(name, size);
    file.extensions.insert(FileBounds(Arc::new(Statistics {
        num_rows: Precision::Exact(keys.clone().count()),
        total_byte_size: Precision::Absent,
        column_statistics: vec![
            column(keys.start, keys.end - 1),
            column(keys.start * 10, (keys.end - 1) * 10),
        ],
    })));
    file
}

fn runner() -> DistributedJobRunner {
    DistributedJobRunner {
        local: Arc::new(LocalJobRunner::new("join-pruning-test".into())),
        cluster: None,
        background: Arc::new(Background::new(
            BackgroundOptions {
                runtime: Handle::current(),
                scan_bytes_threshold: u64::MAX,
                max_waiting: 1,
            },
            0,
        )),
        local_queries: Arc::default(),
        here: lakeserve_common_datafusion::session::topology::ProcessResources::with_cores(4),
        warm_written: false,
        analysis: None,
    }
}

fn context(settings: &[(&str, &str)]) -> SessionContext {
    let mut options: ConfigOptions = default_session_options();
    for (key, value) in settings {
        options.set(key, value).unwrap();
    }
    SessionContext::new_with_config(SessionConfig::from(options).with_target_partitions(2))
}

/// `keys` joined, as a build of `join_type`, to a probe table of four files of keys 0..400
/// whose scan the join's dynamic filter reaches.
#[expect(deprecated)]
async fn plan_of(
    ctx: &SessionContext,
    build_keys: Vec<Option<i64>>,
    join_type: JoinType,
) -> Arc<dyn ExecutionPlan> {
    let store = Arc::new(InMemory::new());
    let mut files = vec![];
    for (i, range) in [0..100, 100..200, 200..300, 300..400]
        .into_iter()
        .enumerate()
    {
        files.push(put_file(&store, &format!("p{i}.parquet"), range).await);
    }
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store as Arc<dyn ObjectStore>);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let probe_key: PhysicalExprRef = Arc::new(Column::new("k", 0));
    let filter = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&probe_key)],
        lit(true),
    ));
    let source = ParquetSource::new(schema).with_predicate(Arc::clone(&filter) as _);
    let probe = DataSourceExec::from_data_source(
        FileScanConfigBuilder::new(url, Arc::new(source))
            .with_file_groups(vec![
                FileGroup::new(files[..2].to_vec()),
                FileGroup::new(files[2..].to_vec()),
            ])
            .build(),
    );
    let build_schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Int64, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&build_schema),
        vec![Arc::new(Int64Array::from(build_keys))],
    )
    .unwrap();
    let build = MemorySourceConfig::try_new_exec(&[vec![batch]], build_schema, None).unwrap();
    let join = HashJoinExec::try_new(
        build,
        probe,
        vec![(Arc::new(Column::new("b", 0)) as _, probe_key)],
        None,
        &join_type,
        None,
        PartitionMode::CollectLeft,
        NullEquality::NullEqualsNothing,
        false,
    )
    .unwrap()
    .with_dynamic_filter_expr(filter)
    .unwrap();
    Arc::new(join)
}

fn probe_units(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
    let mut units = vec![];
    plan.apply(|node| {
        if let Some((config, _)) = parquet_scan(node) {
            units.extend(
                config
                    .file_groups
                    .iter()
                    .flat_map(FileGroup::iter)
                    .map(|f| f.object_meta.location.to_string()),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    units.sort();
    units
}

async fn rows(plan: Arc<dyn ExecutionPlan>, ctx: &SessionContext) -> Vec<String> {
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    let mut rows = vec![];
    for batch in batches {
        for row in 0..batch.num_rows() {
            let values: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| ScalarValue::try_from_array(c, row).unwrap().to_string())
                .collect();
            rows.push(values.join("|"));
        }
    }
    rows.sort();
    rows
}

/// With the option on, the probe reads only the files of the build's keys, and every join
/// type the pass takes answers as without it; past a cap, the plan runs as planned.
#[tokio::test]
async fn a_pruned_plan_answers_as_the_plan_does() {
    let keys = vec![Some(150), Some(160), None, Some(350), Some(999)];
    for join_type in [
        JoinType::Inner,
        JoinType::LeftSemi,
        JoinType::RightSemi,
        JoinType::LeftAnti,
        JoinType::Left,
    ] {
        let off = context(&[]);
        let expected = rows(plan_of(&off, keys.clone(), join_type).await, &off).await;
        let on = context(&[("lakeserve.distributed.join_pruning", "true")]);
        let plan = plan_of(&on, keys.clone(), join_type).await;
        let pruned = runner().prune_joins(&on, Arc::clone(&plan)).await.unwrap();
        assert_eq!(
            probe_units(&pruned),
            ["p1.parquet", "p3.parquet"],
            "{join_type}"
        );
        // The build is now rows in the plan, which workers may run.
        let join = pruned.downcast_ref::<HashJoinExec>().unwrap();
        assert!(
            join.left()
                .downcast_ref::<DataSourceExec>()
                .is_some_and(|s| s.data_source().is::<MemorySourceConfig>())
        );
        assert!(!join.dynamic_expressions_produced().is_empty());
        let answer = rows(Arc::clone(&pruned), &on).await;
        assert_eq!(answer, expected, "{join_type}");
        // A rerun of the rewritten plan answers alike.
        let again = rows(reset_for_rerun(pruned).unwrap(), &on).await;
        assert_eq!(again, expected, "{join_type}");
        // The original plan's build was never run: it still answers.
        assert_eq!(rows(plan, &on).await, expected, "{join_type}");
    }
    // A build past the row cap is abandoned and the plan is the same plan.
    let capped = context(&[
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_max_build_rows", "2"),
    ]);
    let plan = plan_of(&capped, keys.clone(), JoinType::Inner).await;
    let estimate_skipped = runner()
        .prune_joins(&capped, Arc::clone(&plan))
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&plan, &estimate_skipped));
}

/// A versioned build may prune different probe files on each hit. Replacing the
/// build at the same path, changing the join key, and an unversioned scan all miss.
#[tokio::test]
#[expect(deprecated)]
async fn cached_builds_prune_the_current_probe() {
    use lakeserve_execution::reuse::ArtifactCache;
    let ctx = context(&[
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.reuse.join_builds", "true"),
    ]);
    let cache = ArtifactCache::new(1 << 20).unwrap();
    ctx.state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(PlanReuse(cache.clone())));
    let store = Arc::new(InMemory::new());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store.clone());
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let facts = [
        put_file(&store, "f0", 0..100).await,
        put_file(&store, "f1", 100..200).await,
        put_file(&store, "f2", 200..300).await,
    ];
    let mut dim = put_file(&store, "d", 120..125).await;
    dim.object_meta = store.head(&Path::from("d")).await.unwrap();
    let plan = |dim: &PartitionedFile, facts: &[PartitionedFile], column| {
        let probe_key = Arc::new(Column::new("k", 0)) as PhysicalExprRef;
        let build_key = Arc::new(Column::new(if column == 0 { "k" } else { "v" }, column));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![probe_key.clone()],
            lit(true),
        ));
        let scan = |files, source| {
            DataSourceExec::from_data_source(
                FileScanConfigBuilder::new(url.clone(), Arc::new(source))
                    .with_file_groups(vec![FileGroup::new(files)])
                    .build(),
            )
        };
        let build = scan(vec![dim.clone()], ParquetSource::new(schema.clone()));
        let probe = scan(
            facts.to_vec(),
            ParquetSource::new(schema.clone()).with_predicate(filter.clone()),
        );
        Arc::new(
            HashJoinExec::try_new(
                build,
                probe,
                vec![(build_key, probe_key)],
                None,
                &JoinType::Inner,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap()
            .with_dynamic_filter_expr(filter)
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>
    };
    async fn check(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>, hit: bool, count: usize) {
        let expected = rows(fresh_copy(&plan).unwrap(), ctx).await;
        let pruned = runner().prune_joins_reporting(ctx, plan).await.unwrap();
        let report = pruned.report.unwrap();
        assert_eq!(report.builds[0].outcome == BuildOutcome::Reused, hit);
        assert_eq!(report.evaluated, usize::from(!hit));
        let actual = rows(pruned.plan, ctx).await;
        assert_eq!(actual.len(), count);
        assert_eq!(actual, expected);
    }
    check(&ctx, plan(&dim, &facts, 0), false, 5).await;
    check(&ctx, plan(&dim, &facts[1..], 0), true, 5).await;
    check(
        &ctx,
        plan(&dim, &[facts[0].clone(), facts[2].clone()], 0),
        true,
        0,
    )
    .await;
    check(&ctx, plan(&dim, &facts, 1), false, 0).await;
    let mut dim = put_file(&store, "d", 210..213).await;
    dim.object_meta = store.head(&Path::from("d")).await.unwrap();
    check(&ctx, plan(&dim, &facts, 0), false, 3).await;
    check(&ctx, plan(&dim, &facts, 0), true, 3).await;
    assert!(
        cache
            .entries()
            .iter()
            .any(|entry| entry.kind == "pruning_keys")
    );
    let set = |key, value| {
        ctx.state_ref()
            .write()
            .config_mut()
            .options_mut()
            .set(key, value)
            .unwrap();
    };
    for key in [
        "lakeserve.reuse.enabled",
        "lakeserve.reuse.join_builds",
        "lakeserve.reuse.pruning_keys",
    ] {
        set(key, "false");
        check(&ctx, plan(&dim, &facts, 0), false, 3).await;
        set(key, "true");
    }
    set("lakeserve.reuse.verify", "true");
    check(&ctx, plan(&dim, &facts, 0), false, 3).await;
    set("lakeserve.reuse.verify", "false");
    // Past the row-buffer byte cap, keep only the summaries; the join itself
    // reads its build again. A later probe still returns exactly its own rows.
    set("lakeserve.distributed.join_pruning_max_build_bytes", "1");
    check(&ctx, plan(&dim, &facts, 0), false, 3).await;
    check(&ctx, plan(&dim, &facts, 0), true, 3).await;
    cache.resize(0);
    check(&ctx, plan(&dim, &facts, 0), false, 3).await;
    cache.resize(cache.limit());
    dim.object_meta.e_tag = None;
    dim.object_meta.version = None;
    for _ in 0..2 {
        check(&ctx, plan(&dim, &facts, 0), false, 3).await;
    }
}

#[test]
fn a_cached_build_charges_this_query_for_shared_rows() {
    use lakeserve_execution::reuse::ArtifactCache;
    let cache = ArtifactCache::new(1 << 20).unwrap();
    let reuse = PruningReuse {
        artifacts: cache.clone(),
        key: Fingerprinter::part().finish(),
        max_bytes: 1 << 16,
    };
    let column = Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef;
    let set = Arc::new(
        KeySet::try_new(&DataType::Int64, &[Arc::clone(&column)])
            .unwrap()
            .unwrap(),
    );
    let batch = RecordBatch::try_from_iter([("k", column)]).unwrap();
    let bytes = batch.get_array_memory_size();
    reuse.store(
        &EvaluatedBuild {
            sets: vec![Some(set)],
            batches: Some(vec![batch]),
            rows: 3,
            bytes,
            millis: 1,
            shared: true,
            reused: false,
            summary_only: None,
        },
        std::time::Duration::from_millis(1),
    );
    let keep = Keep {
        bytes,
        rows: 3,
        shipped: 1,
        shared: Some(SharedBudget::new(bytes as u64)),
        workers: 2,
    };
    let memory = BuildMemory::new(Arc::clone(&context(&[]).runtime_env().memory_pool));
    let first = reuse.take(&memory, &keep).unwrap().build.unwrap();
    assert!(first.shared && first.batches.is_some());
    let second = reuse.take(&memory, &keep).unwrap().build.unwrap();
    assert_eq!(second.summary_only, Some(SummaryOnly::Budget));
    assert!(second.batches.is_none() && !second.shared);
    assert_eq!(second.sets[0].as_ref().unwrap().key_count(), 3);
    // A running query pins its artifact even under pressure.
    cache.resize(0);
    assert!(cache.held() > 0);
    drop((first, second, memory));
    cache.resize(0);
    assert_eq!(cache.held(), 0);
}

#[tokio::test]
async fn a_limit_cannot_reuse_keys_from_an_earlier_execution() {
    use datafusion::physical_plan::limit::GlobalLimitExec;
    let plan = chain_plan(&context(&[]), vec![1, 2]).await;
    let build = plan.downcast_ref::<HashJoinExec>().unwrap().left();
    assert!(can_reuse_summary(build).unwrap());
    let limited =
        Arc::new(GlobalLimitExec::new(Arc::clone(build), 0, Some(1))) as Arc<dyn ExecutionPlan>;
    assert!(!can_reuse_summary(&limited).unwrap());
}

/// `fact ⋈ parent ⋈ grandparent`: the fact table (four files of keys 0..400) joined to a
/// parent table (four files of keys 0..400 and grandparent keys `v` = 10 × key), whose scan
/// the filter of the grandparent's join reaches; the grandparent is `keys` of `v`.
#[expect(deprecated)]
async fn chain_plan(ctx: &SessionContext, keys: Vec<i64>) -> Arc<dyn ExecutionPlan> {
    let store = Arc::new(InMemory::new());
    let ranges = [0..100, 100..200, 200..300, 300..400];
    let (mut facts, mut parents) = (vec![], vec![]);
    for (i, range) in ranges.into_iter().enumerate() {
        facts.push(put_file(&store, &format!("f{i}.parquet"), range.clone()).await);
        parents.push(put_file(&store, &format!("q{i}.parquet"), range).await);
    }
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store as Arc<dyn ObjectStore>);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    // A scan of `files` in `groups` partitions.
    let scan =
        |files: Vec<PartitionedFile>, groups: usize, filter: &Arc<DynamicFilterPhysicalExpr>| {
            // Scans filter rows by their predicates, as Lakeserve's do.
            let source = ParquetSource::new(Arc::clone(&schema))
                .with_pushdown_filters(true)
                .with_predicate(Arc::clone(filter) as _);
            let per_group = files.len().div_ceil(groups);
            DataSourceExec::from_data_source(
                FileScanConfigBuilder::new(url.clone(), Arc::new(source))
                    .with_file_groups(
                        files
                            .chunks(per_group)
                            .map(|chunk| FileGroup::new(chunk.to_vec()))
                            .collect(),
                    )
                    .build(),
            )
        };
    let k: PhysicalExprRef = Arc::new(Column::new("k", 0));
    let v: PhysicalExprRef = Arc::new(Column::new("v", 1));
    // The parent's join of the fact table, its filter on the fact's key.
    let parent_filter = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&k)],
        lit(true),
    ));
    // The grandparent's join, its filter on the parent's `v`, which reaches the parent's scan.
    let grandparent_filter = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&v)],
        lit(true),
    ));
    let parent = HashJoinExec::try_new(
        // A collected join's build is one partition.
        scan(parents, 1, &grandparent_filter),
        scan(facts, 2, &parent_filter),
        vec![(Arc::clone(&k), Arc::clone(&k))],
        None,
        &JoinType::Inner,
        None,
        PartitionMode::CollectLeft,
        NullEquality::NullEqualsNothing,
        false,
    )
    .unwrap()
    .with_dynamic_filter_expr(parent_filter)
    .unwrap();
    let build_schema = Arc::new(Schema::new(vec![Field::new("g", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&build_schema),
        vec![Arc::new(Int64Array::from(keys))],
    )
    .unwrap();
    let grandparent = MemorySourceConfig::try_new_exec(&[vec![batch]], build_schema, None).unwrap();
    let join = HashJoinExec::try_new(
        grandparent,
        Arc::new(parent),
        vec![(Arc::new(Column::new("g", 0)) as _, v)],
        None,
        &JoinType::Inner,
        None,
        PartitionMode::CollectLeft,
        NullEquality::NullEqualsNothing,
        false,
    )
    .unwrap()
    .with_dynamic_filter_expr(grandparent_filter)
    .unwrap();
    Arc::new(join)
}

/// The fact table's units in `plan`.
fn fact_units(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
    probe_units(plan)
        .into_iter()
        .filter(|unit| unit.starts_with('f'))
        .collect()
}

/// With chains, the parent's build runs after the grandparent's, reading its keys in place
/// of its filter, and prunes the fact table by the reduced parent; without, only the
/// grandparent's join prunes, the parent's scan. Answers are the plan's either way.
#[tokio::test]
async fn a_chain_prunes_the_fact_by_the_reduced_parent() {
    // Grandparent keys of the parents 150, 160 and 350.
    let keys = vec![1500, 1600, 3500];
    let pushdown = ("datafusion.execution.parquet.pushdown_filters", "true");
    let off = context(&[pushdown]);
    let expected = rows(chain_plan(&off, keys.clone()).await, &off).await;
    assert_eq!(expected.len(), 3);
    for (chains, units) in [
        ("true", vec!["f1.parquet", "f3.parquet"]),
        (
            "false",
            vec!["f0.parquet", "f1.parquet", "f2.parquet", "f3.parquet"],
        ),
    ] {
        let ctx = context(&[
            pushdown,
            ("lakeserve.distributed.join_pruning", "true"),
            ("lakeserve.distributed.join_pruning_chains", chains),
        ]);
        let plan = chain_plan(&ctx, keys.clone()).await;
        let candidates = select(&plan, selection(chains == "true")).unwrap();
        assert_eq!(candidates.len(), if chains == "true" { 2 } else { 1 });
        let pruned = runner()
            .prune_joins_reporting(&ctx, Arc::clone(&plan))
            .await
            .unwrap();
        let report = pruned.report.unwrap();
        assert_eq!(fact_units(&pruned.plan), units, "chains {chains}");
        if chains == "true" {
            // Two waves: the grandparent's build, then the parent's with its keys.
            let waves: Vec<usize> = report.builds.iter().map(|b| b.wave).collect();
            assert_eq!(waves, [0, 1]);
            assert_eq!(report.builds[1].substituted, 1);
            // The parent's build is the three parents of the grandparent's keys.
            assert_eq!(report.builds[1].rows, 3);
            assert!(pruned.memory.as_ref().unwrap().size() > 0);
        }
        assert_eq!(rows(pruned.plan, &ctx).await, expected, "chains {chains}");
    }
    // With predicate transfer on in one process, the pass leaves chains to it.
    let transfer = context(&[
        pushdown,
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.optimizer.predicate_transfer", "true"),
    ]);
    let plan = chain_plan(&transfer, keys.clone()).await;
    let pruned = runner()
        .prune_joins_reporting(&transfer, Arc::clone(&plan))
        .await
        .unwrap();
    assert_eq!(pruned.report.unwrap().builds.len(), 1);
    // Past its caps, the grandparent's build is never thrown away: its keys' summary stands
    // in for its filter in the parent's build and prunes the fact table, while the join
    // builds the grandparent as planned.
    let capped = context(&[
        pushdown,
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_max_build_bytes", "1"),
    ]);
    let plan = chain_plan(&capped, keys.clone()).await;
    let pruned = runner()
        .prune_joins_reporting(&capped, Arc::clone(&plan))
        .await
        .unwrap();
    let report = pruned.report.unwrap();
    let outcomes: Vec<BuildOutcome> = report.builds.iter().map(|b| b.outcome).collect();
    assert_eq!(
        outcomes,
        [
            BuildOutcome::SummaryOnly(SummaryOnly::Caps),
            BuildOutcome::SummaryOnly(SummaryOnly::Caps)
        ]
    );
    assert_eq!(report.summary_only, 2);
    assert_eq!(fact_units(&pruned.plan), ["f1.parquet", "f3.parquet"]);
    // The joins build as planned: no build was replaced by its rows.
    assert_eq!(report.shipped_bytes, 0);
    assert_eq!(rows(pruned.plan, &capped).await, expected);
    // Past the summary's row limit a build is abandoned, and the builds that read it are
    // not run.
    let abandoned = context(&[
        pushdown,
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_max_summary_rows", "1"),
    ]);
    let plan = chain_plan(&abandoned, keys).await;
    let pruned = runner()
        .prune_joins_reporting(&abandoned, Arc::clone(&plan))
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&plan, &pruned.plan));
    let outcomes: Vec<BuildOutcome> = pruned
        .report
        .unwrap()
        .builds
        .iter()
        .map(|b| b.outcome)
        .collect();
    assert_eq!(outcomes, [BuildOutcome::Abandoned, BuildOutcome::Skipped]);
    assert_eq!(rows(plan, &abandoned).await, expected);
}

/// A build's substitute for another join's filter is that join's keys: it drops the rows
/// and prunes the units the filter would once that join's build is done.
#[tokio::test]
async fn substitutes_stand_in_for_the_filters_they_replace() {
    let ctx = context(&[("datafusion.execution.parquet.pushdown_filters", "true")]);
    let plan = chain_plan(&ctx, vec![1500]).await;
    let join = plan.downcast_ref::<HashJoinExec>().unwrap();
    let filter = join.dynamic_expressions_produced()[0]
        .expression_id()
        .unwrap();
    let parent = join.right().downcast_ref::<HashJoinExec>().unwrap();
    let build = Arc::clone(parent.left());
    let keys: ArrayRef = Arc::new(Int64Array::from(vec![1500, 3990]));
    let summary = Arc::new(KeySummary::try_new(&[keys], 16).unwrap().unwrap());
    let substituted =
        with_substitutes(build, &HashMap::from([(filter, vec![Some(summary)])])).unwrap();
    assert_eq!(outside_filters(&substituted).unwrap(), Some(HashSet::new()));
    let answer = rows(substituted, &ctx).await;
    assert_eq!(answer, ["150|1500", "399|3990"]);
}

/// A partitioned join of a small build becomes a collected join of its evaluated rows, with
/// `join_pruning_partitioned`: its probe stays partitioned and is pruned, and it answers as the
/// plan does.
#[tokio::test]
#[expect(deprecated)]
async fn a_partitioned_join_of_a_small_build_collects_it() {
    let keys = vec![Some(150), Some(160), None, Some(350)];
    // The join of `plan_of`, partitioned by its keys into two partitions on both sides.
    let partitioned = |plan: Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
        let join = plan.downcast_ref::<HashJoinExec>().unwrap();
        #[expect(deprecated)]
        let filter = join.dynamic_filter_expr().cloned().unwrap();
        let hash = |side: &Arc<dyn ExecutionPlan>, key: &PhysicalExprRef| {
            Arc::new(
                RepartitionExec::try_new(
                    Arc::clone(side),
                    Partitioning::Hash(vec![Arc::clone(key)], 2),
                )
                .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let (build_key, probe_key) = &join.on()[0];
        let rebuilt = join
            .builder()
            .with_partition_mode(PartitionMode::Partitioned)
            .with_new_children(vec![
                hash(join.left(), build_key),
                hash(join.right(), probe_key),
            ])
            .unwrap()
            .build()
            .unwrap()
            .with_dynamic_filter_expr(filter)
            .unwrap();
        Arc::new(rebuilt)
    };
    for join_type in [JoinType::Inner, JoinType::RightSemi] {
        let off = context(&[]);
        let expected = rows(
            partitioned(plan_of(&off, keys.clone(), join_type).await),
            &off,
        )
        .await;
        let on = context(&[
            ("lakeserve.distributed.join_pruning", "true"),
            ("lakeserve.distributed.join_pruning_partitioned", "true"),
        ]);
        let plan = partitioned(plan_of(&on, keys.clone(), join_type).await);
        let pruned = runner().prune_joins(&on, Arc::clone(&plan)).await.unwrap();
        let join = pruned.downcast_ref::<HashJoinExec>().unwrap();
        assert_eq!(
            *join.partition_mode(),
            PartitionMode::CollectLeft,
            "{join_type}"
        );
        assert_eq!(
            probe_units(&pruned),
            ["p1.parquet", "p3.parquet"],
            "{join_type}"
        );
        assert_eq!(
            pruned.output_partitioning().partition_count(),
            plan.output_partitioning().partition_count()
        );
        assert_eq!(rows(pruned, &on).await, expected, "{join_type}");
        // Without the option, partitioned joins are left alone.
        let left_alone = context(&[("lakeserve.distributed.join_pruning", "true")]);
        let plan = partitioned(plan_of(&left_alone, keys.clone(), join_type).await);
        let same = runner()
            .prune_joins(&left_alone, Arc::clone(&plan))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&plan, &same));
    }
    // A partitioned build past its caps is let go rather than kept to its summary, whose
    // join would read the build's scans again.
    let capped = context(&[
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_partitioned", "true"),
        ("lakeserve.distributed.join_pruning_max_build_bytes", "8"),
    ]);
    let plan = partitioned(plan_of(&capped, keys.clone(), JoinType::Inner).await);
    let pruned = runner()
        .prune_joins_reporting(&capped, Arc::clone(&plan))
        .await
        .unwrap();
    let report = pruned.report.unwrap();
    assert_eq!((report.abandoned, report.summary_only), (1, 0));
    assert!(Arc::ptr_eq(&plan, &pruned.plan));
    // Joins whose rows are build rows are not taken.
    let on = context(&[
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_partitioned", "true"),
    ]);
    let plan = partitioned(plan_of(&on, keys, JoinType::LeftSemi).await);
    let same = runner().prune_joins(&on, Arc::clone(&plan)).await.unwrap();
    assert!(Arc::ptr_eq(&plan, &same));
}

#[tokio::test]
async fn a_build_past_its_byte_cap_prunes_by_its_summary() {
    let ctx = context(&[
        ("lakeserve.distributed.join_pruning", "true"),
        ("lakeserve.distributed.join_pruning_max_build_bytes", "8"),
    ]);
    let plan = plan_of(&ctx, vec![Some(150)], JoinType::Inner).await;
    let before = JOIN_PRUNING.joins_summary_only.load(Ordering::Relaxed);
    let pruned = runner()
        .prune_joins_reporting(&ctx, Arc::clone(&plan))
        .await
        .unwrap();
    assert!(JOIN_PRUNING.joins_summary_only.load(Ordering::Relaxed) > before);
    let report = pruned.report.unwrap();
    assert_eq!(report.summary_only, 1);
    assert_eq!(report.shipped_bytes, 0);
    // The probe is pruned by the build's keys; the join keeps its own build.
    assert_eq!(probe_units(&pruned.plan), ["p1.parquet"]);
    let join = pruned.plan.downcast_ref::<HashJoinExec>().unwrap();
    let original = plan.downcast_ref::<HashJoinExec>().unwrap();
    assert!(Arc::ptr_eq(join.left(), original.left()));
    assert_eq!(rows(pruned.plan, &ctx).await, ["150|150|1500"]);
}

/// A collected join whose build aggregates a scan, over a probe of four files that each hold
/// every key 0..400, whose bounds rule none out; with `aggregate` off, the build only scans.
#[expect(deprecated)]
async fn build_once_plan(ctx: &SessionContext, aggregate: bool) -> Arc<dyn ExecutionPlan> {
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};

    let store = Arc::new(InMemory::new());
    let mut files = vec![];
    for i in 0..4 {
        files.push(put_file(&store, &format!("p{i}.parquet"), 0..400).await);
    }
    let build_file = put_file(&store, "b.parquet", 150..160).await;
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store as Arc<dyn ObjectStore>);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let probe_key: PhysicalExprRef = Arc::new(Column::new("k", 0));
    let filter = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&probe_key)],
        lit(true),
    ));
    let source = ParquetSource::new(Arc::clone(&schema)).with_predicate(Arc::clone(&filter) as _);
    let probe = DataSourceExec::from_data_source(
        FileScanConfigBuilder::new(url.clone(), Arc::new(source))
            .with_file_groups(vec![
                FileGroup::new(files[..2].to_vec()),
                FileGroup::new(files[2..].to_vec()),
            ])
            .build(),
    );
    let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        FileScanConfigBuilder::new(url, Arc::new(ParquetSource::new(Arc::clone(&schema))))
            .with_file_groups(vec![FileGroup::new(vec![build_file])])
            .build(),
    );
    let build: Arc<dyn ExecutionPlan> = if aggregate {
        Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                PhysicalGroupBy::new_single(vec![(
                    Arc::new(Column::new("k", 0)) as _,
                    "k".to_string(),
                )]),
                vec![],
                vec![],
                Arc::clone(&scan),
                scan.schema(),
            )
            .unwrap(),
        )
    } else {
        scan
    };
    let join = HashJoinExec::try_new(
        build,
        probe,
        vec![(Arc::new(Column::new("k", 0)) as _, probe_key)],
        None,
        &JoinType::Inner,
        None,
        PartitionMode::CollectLeft,
        NullEquality::NullEqualsNothing,
        false,
    )
    .unwrap()
    .with_dynamic_filter_expr(filter)
    .unwrap();
    Arc::new(join)
}

/// A join whose probe its keys cannot prune is selected for the work that building it once
/// saves: on a cluster of more than one worker, and by what its build decodes and computes.
#[tokio::test]
async fn joins_that_save_work_are_selected_to_be_built_once() {
    let ctx = context(&[]);
    let computed = build_once_plan(&ctx, true).await;
    let scanned = build_once_plan(&ctx, false).await;
    let build = |plan: &Arc<dyn ExecutionPlan>| {
        Arc::clone(plan.downcast_ref::<HashJoinExec>().unwrap().left())
    };
    let bytes = replicated_build_bytes(&build(&computed), 0).unwrap();
    assert!(bytes > 0);
    assert_eq!(build_work(&build(&computed), bytes).unwrap(), bytes);
    assert_eq!(build_work(&build(&scanned), bytes).unwrap(), bytes / 4);
    let on = |workers, min_bytes| Selection {
        build_once: Some(BuildOnce {
            workers,
            min_bytes,
            max_replicated_bytes: u64::MAX,
            rows_inline_max: 0,
        }),
        ..selection(false)
    };
    // Its probe's units each span the keys' whole range: nothing to prune.
    assert!(select(&computed, selection(false)).unwrap().is_empty());
    let selected = select(&computed, on(4, 3 * bytes)).unwrap();
    assert_eq!(selected.len(), 1);
    assert!(selected[0].build_once && !selected[0].prunes);
    assert_eq!(selected[0].reason(), "build once");
    // Without pruning, the join is selected to be built once alone: it reaches no scan, and
    // nothing is selected for any other reason.
    let once_alone = |workers, min_bytes| Selection {
        prune: false,
        ..on(workers, min_bytes)
    };
    let selected = select(&computed, once_alone(4, 3 * bytes)).unwrap();
    assert_eq!(selected.len(), 1);
    assert!(selected[0].build_once && !selected[0].prunes && selected[0].scans.is_empty());
    assert!(
        select(&computed, once_alone(4, 3 * bytes + 1))
            .unwrap()
            .is_empty()
    );
    let neither = Selection {
        prune: false,
        ..selection(false)
    };
    assert!(select(&computed, neither).unwrap().is_empty());
    // One worker builds it once anyway; a build that only scans saves a quarter of the work.
    assert!(select(&computed, on(1, 0)).unwrap().is_empty());
    assert!(select(&computed, on(4, 3 * bytes + 1)).unwrap().is_empty());
    // A build that only scans returns about the rows it reads: it is never built once, however
    // much it would save.
    assert!(select(&scanned, on(4, 3 * bytes)).unwrap().is_empty());
    assert!(select(&scanned, on(4, 0)).unwrap().is_empty());
    // A build larger than every worker may read whole is partitioned, not collected.
    let small = Selection {
        build_once: Some(BuildOnce {
            workers: 4,
            min_bytes: 0,
            max_replicated_bytes: bytes - 1,
            rows_inline_max: 0,
        }),
        ..selection(false)
    };
    assert!(select(&computed, small).unwrap().is_empty());
    // A join whose probe no stage reads from files runs on the coordinator, which builds it
    // once.
    let join = computed.downcast_ref::<HashJoinExec>().unwrap();
    let rows = RecordBatch::try_new(
        join.right().schema(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![10, 20])),
        ],
    )
    .unwrap();
    let memory_probe = MemorySourceConfig::try_new_exec(
        &[vec![rows.clone()], vec![rows]],
        join.right().schema(),
        None,
    )
    .unwrap();
    let coordinated: Arc<dyn ExecutionPlan> = Arc::new(
        join.builder()
            .with_new_children(vec![Arc::clone(join.left()), memory_probe])
            .unwrap()
            .build()
            .unwrap(),
    );
    assert!(replicated_scans(&coordinated, 0).is_empty());
    assert!(select(&coordinated, on(4, 0)).unwrap().is_empty());
    assert!(!replicated_scans(&computed, 0).is_empty());
}

/// A build whose keys so far rule out no probe unit stops at the first test, as more keys
/// cannot rule out more; the join runs as planned, and answers alike. Off, it runs to the end.
#[tokio::test]
async fn builds_whose_keys_rule_out_nothing_stop_early() {
    let keys: Vec<Option<i64>> = (0..100_000).map(|i| Some(i % 400)).collect();
    for early in [true, false] {
        let ctx = context(&[
            ("lakeserve.distributed.join_pruning", "true"),
            (
                "lakeserve.distributed.join_pruning_early_exit",
                if early { "true" } else { "false" },
            ),
            (
                "lakeserve.distributed.join_pruning_max_build_rows",
                "10000000",
            ),
            (
                "lakeserve.distributed.join_pruning_max_build_bytes",
                "1000000000",
            ),
        ]);
        let plan = plan_of(&ctx, keys.clone(), JoinType::Inner).await;
        let exited = JOIN_PRUNING.builds_exited.load(Ordering::Relaxed);
        let pruned = runner()
            .prune_joins_reporting(&ctx, Arc::clone(&plan))
            .await
            .unwrap();
        let report = pruned.report.unwrap();
        if early {
            assert_eq!(report.abandoned, 1);
            assert!(JOIN_PRUNING.builds_exited.load(Ordering::Relaxed) > exited);
        } else {
            assert_eq!(report.evaluated, 1);
        }
        assert_eq!(probe_units(&pruned.plan).len(), 4);
        // Every build row meets one probe row.
        assert_eq!(rows(pruned.plan, &ctx).await.len(), 100_000);
    }
}

/// A build kept to be shared that passes the caps or the query's shared bytes keeps the
/// summary of its keys if they prune; else nothing would use it, and it is let go at once.
#[tokio::test]
async fn builds_past_their_caps_or_shared_bytes_are_kept_only_where_their_keys_prune() {
    let ctx = context(&[]);
    let plan = build_once_plan(&ctx, true).await;
    let join = plan.downcast_ref::<HashJoinExec>().unwrap();
    let keys: Vec<PhysicalExprRef> = join.on().iter().map(|(l, _)| Arc::clone(l)).collect();
    let options = DistributedOptions::default();
    let memory = BuildMemory::new(Arc::clone(&ctx.runtime_env().memory_pool));
    let evaluate_saving = |keep: Keep, summary_used: bool, saved: u64| {
        let (keys, options, memory) = (&keys, &options, &memory);
        let (ctx, build) = (&ctx, Arc::clone(join.left()));
        async move {
            let build = runner()
                .evaluate_build(
                    ctx,
                    &build,
                    keys,
                    options,
                    &HashMap::new(),
                    memory,
                    &keep,
                    summary_used,
                    None,
                    saved,
                )
                .await
                .build;
            (build, keep)
        }
    };
    let evaluate = |keep: Keep, summary_used: bool| evaluate_saving(keep, summary_used, 0);
    let shared = |rows, budget| Keep {
        rows,
        bytes: usize::MAX,
        shipped: 0,
        shared: Some(SharedBudget::new(budget)),
        workers: 4,
    };
    // Within the caps and the budget: shared, its bytes taken from the budget.
    let (build, keep) = evaluate(shared(usize::MAX, u64::MAX), false).await;
    let build = build.unwrap();
    assert!(build.shared && build.batches.is_some() && build.summary_only.is_none());
    let left = keep.shared.unwrap().left.load(Ordering::Relaxed);
    assert_eq!(u64::MAX - left, build.bytes as u64);
    // Past the caps: its keys' summary if they prune, else nothing.
    let (build, _) = evaluate(shared(5, u64::MAX), true).await;
    assert_eq!(build.unwrap().summary_only, Some(SummaryOnly::Caps));
    let (build, _) = evaluate(shared(5, u64::MAX), false).await;
    assert!(build.is_none());
    // Past the query's shared bytes: the same, and the budget is whole again.
    let (build, keep) = evaluate(shared(usize::MAX, 8), true).await;
    assert_eq!(build.unwrap().summary_only, Some(SummaryOnly::Budget));
    let budget = keep.shared.unwrap();
    assert_eq!(budget.passed.load(Ordering::Relaxed), 1);
    assert_eq!(budget.left.load(Ordering::Relaxed), 8);
    let (build, _) = evaluate(shared(usize::MAX, 8), false).await;
    assert!(build.is_none());
    // Rows that would move more bytes to the workers than building once saves are let go,
    // or kept to their summary where it prunes.
    let (build, _) = evaluate_saving(shared(usize::MAX, u64::MAX), false, 8).await;
    assert!(build.is_none());
    let (build, _) = evaluate_saving(shared(usize::MAX, u64::MAX), true, 8).await;
    assert_eq!(
        build.unwrap().summary_only,
        Some(SummaryOnly::NotWorthSending)
    );
    let (build, _) = evaluate_saving(shared(usize::MAX, u64::MAX), false, u64::MAX).await;
    assert!(build.unwrap().shared);
    // Only a want of memory is worth evaluating again alone.
    assert!(short_of_memory(
        &datafusion::common::DataFusionError::ResourcesExhausted("sort".into())
    ));
    assert!(short_of_memory(
        &datafusion::common::DataFusionError::Execution(
            "task on worker w1: the server is short of memory".into()
        )
    ));
    assert!(!short_of_memory(
        &datafusion::common::DataFusionError::Execution("no such column".into())
    ));
}

/// A build's batch keeps only its own rows' strings, not the buffers of the rows it was cut
/// from.
#[test]
fn compact_batches_hold_only_their_own_strings() {
    let long: Vec<String> = (0..1000).map(|i| format!("{i:0>64}")).collect();
    let strings: ArrayRef = Arc::new(StringViewArray::from_iter_values(long.iter()));
    let batch = RecordBatch::try_from_iter([("s", strings)]).unwrap();
    let slice = batch.slice(10, 2);
    assert!(slice.get_array_memory_size() > 60_000);
    let compacted = compact(&slice).unwrap();
    assert!(compacted.get_array_memory_size() < 2_000);
    assert_eq!(compacted.column(0).as_string_view().value(1), long[11]);
}

/// In one process builds keep their rows within the build caps; on a cluster only small ones
/// ride in plans, and with shared builds larger ones are kept up to the collected-join
/// thresholds, within the query's shared bytes over its workers.
#[test]
fn only_small_builds_ride_in_plans_on_a_cluster() {
    let mut options = DistributedOptions::default();
    let collected = (4_000_000, 64 << 20);
    let local = Keep::of(false, 1, &options, collected);
    assert_eq!(local.shipped, usize::MAX);
    assert_eq!(
        (local.rows, local.bytes),
        (
            options.join_pruning_max_build_rows,
            options.join_pruning_max_build_bytes
        )
    );
    assert!(local.shared.is_none());
    let shared = Keep::of(true, 4, &options, collected);
    assert_eq!(shared.shipped, options.replicated_rows_inline_max_size);
    assert_eq!((shared.rows, shared.bytes), collected);
    let budget = shared.shared.unwrap();
    let per_worker = options.join_pruning_max_shared_bytes / 4;
    assert!(budget.take(per_worker - 10));
    assert!(!budget.take(11));
    budget.give_back(1);
    assert!(budget.take(11));
    options.join_pruning_share_up_to_collected = false;
    let capped = Keep::of(true, 4, &options, collected);
    assert_eq!(
        (capped.rows, capped.bytes),
        (
            options.join_pruning_max_build_rows,
            options.join_pruning_max_build_bytes
        )
    );
    assert!(capped.shared.is_some());
    options.join_pruning_share_builds = false;
    let shipped = Keep::of(true, 4, &options, collected);
    assert_eq!(shipped.shipped, options.replicated_rows_inline_max_size);
    assert_eq!(shipped.bytes, options.join_pruning_max_build_bytes);
    assert!(shipped.shared.is_none());
}

/// Scans whose units each span the whole range of the key are not selected; one narrower
/// unit, or buckets, make them prunable.
#[test]
fn scans_whose_units_span_the_whole_range_are_not_worth_pruning() {
    let wide = [
        unit("a", 10 << 20, Some((0, 1000))),
        unit("b", 10 << 20, Some((1, 999))),
    ];
    let wide: Vec<&PartitionedFile> = wide.iter().collect();
    assert!(!bounds_tell_units_apart(&wide, 0));
    let narrow = [
        unit("a", 10 << 20, Some((0, 1000))),
        unit("b", 10 << 20, Some((0, 100))),
    ];
    let narrow: Vec<&PartitionedFile> = narrow.iter().collect();
    assert!(bounds_tell_units_apart(&narrow, 0));
    let unbounded = [unit("a", 10 << 20, None), unit("b", 10 << 20, None)];
    let unbounded: Vec<&PartitionedFile> = unbounded.iter().collect();
    assert!(!bounds_tell_units_apart(&unbounded, 0));
}

/// Builds of more keys than a summary folds at once are summarized in pieces, and still hold
/// every key.
#[test]
fn keys_past_the_caps_fold_into_a_summary_that_holds_them_all() {
    let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Int64, true)]));
    let key: PhysicalExprRef = Arc::new(Column::new("b", 0));
    let mut keys = KeyCollector::try_new(std::slice::from_ref(&key), &schema).unwrap();
    keys.summarize_only().unwrap();
    let mut numbers = Numbers(11);
    let mut all = vec![];
    for _ in 0..3 {
        let values: Vec<i64> = (0..FOLD_ROWS / 2 + 7)
            .map(|_| numbers.next(1 << 40))
            .collect();
        all.extend(values.iter().copied());
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(values))],
        )
        .unwrap();
        keys.add(&batch).unwrap();
    }
    let sets = keys.finish().unwrap();
    let set = sets[0].as_ref().unwrap();
    // Bounds of no key may still be ruled out; bounds of a key never are.
    for key in all.iter().step_by(997) {
        let key = ScalarValue::Int64(Some(*key));
        assert!(set.may_contain(&key, &key));
    }
    // Its keys are not kept: it has no buckets.
    assert!(set.buckets("iceberg.bucket(long)", 16).is_none());
}

#[tokio::test]
async fn an_empty_build_reads_no_probe_unit() {
    let ctx = context(&[("lakeserve.distributed.join_pruning", "true")]);
    for keys in [vec![], vec![None, None]] {
        let plan = plan_of(&ctx, keys, JoinType::Inner).await;
        let pruned = runner().prune_joins(&ctx, plan).await.unwrap();
        assert!(probe_units(&pruned).is_empty());
        assert!(rows(pruned, &ctx).await.is_empty());
    }
}

#[tokio::test]
async fn the_pass_is_off_by_default_and_skips_joins_that_keep_probe_rows() {
    let off = context(&[]);
    let plan = plan_of(&off, vec![Some(150)], JoinType::Inner).await;
    assert!(Arc::ptr_eq(
        &plan,
        &runner().prune_joins(&off, Arc::clone(&plan)).await.unwrap()
    ));
    let on = context(&[("lakeserve.distributed.join_pruning", "true")]);
    for join_type in [
        JoinType::Right,
        JoinType::Full,
        JoinType::RightAnti,
        JoinType::RightMark,
    ] {
        let plan = plan_of(&on, vec![Some(150)], join_type).await;
        assert!(
            select(&plan, selection(true)).unwrap().is_empty(),
            "{join_type}"
        );
    }
    // Nor a join whose NULLs match.
    let plan = plan_of(&on, vec![Some(150)], JoinType::Inner).await;
    let join = plan.downcast_ref::<HashJoinExec>().unwrap();
    let nulls_match = join
        .builder()
        .with_null_equality(NullEquality::NullEqualsNull)
        .build_exec()
        .unwrap();
    assert!(select(&nulls_match, selection(true)).unwrap().is_empty());
    assert_eq!(select(&plan, selection(true)).unwrap().len(), 1);
}

/// A file of four row groups of 100 keys each, 0..400, its footer in `ctx`'s metadata cache
/// if `cached`, as units of one row group each.
async fn row_group_units(ctx: &SessionContext, cached: bool) -> Vec<PartitionedFile> {
    use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
    use datafusion::parquet::file::properties::WriterProperties;
    let k: ArrayRef = Arc::new(Int64Array::from_iter_values(0..400));
    let batch = RecordBatch::try_from_iter([("k", k)]).unwrap();
    let mut bytes = vec![];
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .build();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let store = Arc::new(InMemory::new());
    let size = bytes.len() as u64;
    store
        .put(&Path::from("g.parquet"), bytes.into())
        .await
        .unwrap();
    let file = PartitionedFile::new("g.parquet", size);
    let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
    let footer = DFParquetMetadata::new(store.as_ref(), &file.object_meta)
        .with_file_metadata_cache(cached.then(|| Arc::clone(&cache)))
        .fetch_metadata()
        .await
        .unwrap();
    let groups: Vec<ParquetRowGroup> = footer
        .row_groups()
        .iter()
        .map(|group| {
            let column = group.column(0);
            ParquetRowGroup {
                offset: column
                    .dictionary_page_offset()
                    .unwrap_or(column.data_page_offset()),
                compressed_size: group.compressed_size() as u64,
                num_rows: group.num_rows() as u64,
                column_sizes: vec![group.compressed_size() as u64],
            }
        })
        .collect();
    assert_eq!(groups.len(), 4);
    let offsets: Vec<i64> = groups.iter().map(|g| g.offset).collect();
    let metadata = Arc::new(ParquetScanMetadata {
        row_groups: groups,
        columns: vec!["k".to_string()].into(),
    });
    (0..4)
        .map(|index| {
            let mut unit = file.clone();
            unit.extensions.insert_arc(Arc::clone(&metadata));
            // The file's bounds hold every key: level 1 keeps every unit.
            unit.extensions.insert(FileBounds(Arc::new(Statistics {
                num_rows: Precision::Exact(400),
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    min_value: Precision::Inexact(ScalarValue::Int64(Some(0))),
                    max_value: Precision::Inexact(ScalarValue::Int64(Some(399))),
                    ..ColumnStatistics::new_unknown()
                }],
            })));
            unit.range = Some(datafusion::datasource::listing::FileRange {
                start: offsets[index],
                end: offsets.get(index + 1).copied().unwrap_or(size as i64),
            });
            unit
        })
        .collect()
}

#[tokio::test]
async fn row_groups_whose_footer_bounds_hold_no_key_are_dropped() {
    let ctx = context(&[]);
    let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
    let config = scan_config(vec![row_group_units(&ctx, true).await]);
    let mut levels = RowGroupBounds::new(cache.as_ref());
    let (pruned, counts) = prune_scan(
        &config,
        &test_of(int_set(&[Some(150), Some(160), Some(399)])),
        false,
        Some(&mut levels),
    );
    let ranges: Vec<i64> = pruned
        .unwrap()
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .map(|u| u.range.as_ref().unwrap().start)
        .collect();
    let units = config.file_groups[0]
        .iter()
        .map(|u| u.range.as_ref().unwrap().start)
        .collect::<Vec<_>>();
    let mut ranges = ranges;
    ranges.sort();
    assert_eq!(ranges, vec![units[1], units[3]]);
    assert_eq!((counts.by_bounds, counts.by_row_groups), (0, 2));
    // Without the footer in the cache, or at level 1 only, every unit stays.
    let uncached = context(&[]);
    let config = scan_config(vec![row_group_units(&uncached, false).await]);
    let cache = uncached
        .runtime_env()
        .cache_manager
        .get_file_metadata_cache();
    let mut levels = RowGroupBounds::new(cache.as_ref());
    let (pruned, _) = prune_scan(
        &config,
        &test_of(int_set(&[Some(150)])),
        false,
        Some(&mut levels),
    );
    assert!(pruned.is_none());
    let (pruned, _) = prune_scan(&config, &test_of(int_set(&[Some(150)])), false, None);
    assert!(pruned.is_none());
}
