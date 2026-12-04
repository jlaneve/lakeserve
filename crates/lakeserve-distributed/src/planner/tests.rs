use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{JoinType, ScalarValue};
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfigBuilder, FileSource, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::functions_aggregate::count::count_udaf;
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr, lit};
use datafusion::physical_expr::{
    KeyGroupedPartitioning, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::ExecutionPlanProperties;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{CrossJoinExec, PartitionMode};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::{InterleaveExec, UnionExec};
use lakeserve_execution::row_fetch::RowFetchExec;
use lakeserve_mesh::{Coordinator, Secret};
use tokio::runtime::Handle;

use super::*;
use crate::options::OptionChanges;
use crate::test::{files, hash_join, parquet_scan_of, scan_with_row_identity, worker};

/// A build every worker of a stage runs whole must return the same rows on each (U1): one
/// that keeps the first rows it reads, or computes a volatile expression, would not, and its
/// join stays where the build runs once.
#[test]
fn a_build_run_whole_by_every_worker_returns_the_same_rows_on_each() {
    let scan = parquet_scan_of(files(&["t.parquet"]), None);
    assert!(replicated_build_bytes(&scan, 0).is_some());
    let limited: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::limit::GlobalLimitExec::new(Arc::clone(&scan), 0, Some(10)),
    );
    assert!(replicated_build_bytes(&limited, 0).is_none());
    let schema = scan.schema();
    let random: Arc<dyn PhysicalExpr> = Arc::new(
        datafusion::physical_expr::ScalarFunctionExpr::try_new(
            datafusion::functions::math::random(),
            vec![],
            &schema,
            Arc::new(ConfigOptions::default()),
        )
        .unwrap(),
    );
    let projected: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            vec![
                (
                    Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
                    "a".to_string(),
                ),
                (random, "r".to_string()),
            ],
            Arc::clone(&scan),
        )
        .unwrap(),
    );
    assert!(replicated_build_bytes(&projected, 0).is_none());
    let mut inputs = StageInputs::default();
    assert!(!qualify::replicated(&projected, &mut inputs));
    assert_eq!(
        inputs.refused.map(|why| why.to_string()).as_deref(),
        Some("not_repeatable at ProjectionExec")
    );
}

#[test]
fn plans_that_read_no_table_files_stay_here_by_design() {
    let options = DistributedOptions::default();
    let workers = [worker("a", 4), worker("b", 4)];
    let values: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::empty::EmptyExec::new(Arc::new(Schema::empty())),
    );
    assert_eq!(
        kept_here(&workers, &values, &options).unwrap(),
        Some(Unplaced::NoFiles)
    );
    // A scan whose table has no files reads none either.
    let empty_table = parquet_scan_of(vec![], None);
    assert_eq!(
        kept_here(&workers, &empty_table, &options).unwrap(),
        Some(Unplaced::NoFiles)
    );
    let scan = parquet_scan_of(files(&["t.parquet"]), None);
    assert_eq!(kept_here(&workers, &scan, &options).unwrap(), None);
    assert_eq!(
        kept_here(&[], &scan, &options).unwrap(),
        Some(Unplaced::NoWorkers)
    );
}

/// A plan join pruning did not act on loses what the summaries of join keys need of its
/// scans; one it acted on keeps it.
#[test]
fn scans_keep_their_bounds_only_where_join_pruning_acted() {
    use datafusion::common::Statistics;

    let mut unit = PartitionedFile::new("u.parquet", 1000);
    unit.statistics = Some(Arc::new(Statistics::new_unknown(&Schema::new(vec![
        Field::new("a", DataType::Int64, true),
    ]))));
    unit.extensions.insert(StatisticsForBounds);
    let whole = PartitionedFile::new("w.parquet", 1000);
    let scan = parquet_scan_of(vec![unit, whole], None);
    let (config, source) = parquet_scan(&scan).unwrap();
    let scan = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source.clone().with_statistics_bounds(true)))
            .build(),
    ) as Arc<dyn ExecutionPlan>;
    assert!(!touched_by_join_pruning(&scan, 256 << 10).unwrap());
    let stripped = without_key_summary_scans(Arc::clone(&scan)).unwrap();
    let (config, source) = parquet_scan(&stripped).unwrap();
    assert!(!source.statistics_bounds());
    let units: Vec<_> = config.file_groups.iter().flat_map(|g| g.iter()).collect();
    assert!(units[0].statistics.is_none());
    // A scan that join pruning cut is acted on.
    let (config, _) = parquet_scan(&scan).unwrap();
    let mut pruned = config.file_groups[0][0].clone();
    pruned.extensions.insert(JoinPruned {
        bytes_before: 1,
        replicate_by_before: true,
    });
    let cut = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![vec![pruned].into()])
            .build(),
    ) as Arc<dyn ExecutionPlan>;
    assert!(touched_by_join_pruning(&cut, 256 << 10).unwrap());
}

/// An expression the remote codec cannot encode.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Unencodable;

impl std::fmt::Display for Unencodable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.fmt_sql(f)
    }
}

impl PhysicalExpr for Unencodable {
    fn data_type(&self, _schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _schema: &Schema) -> Result<bool> {
        Ok(false)
    }

    fn evaluate(&self, _batch: &RecordBatch) -> Result<ColumnarValue> {
        Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unencodable")
    }
}

/// A planner of an interactive query on `workers`, with the default options.
async fn planner<'a>(
    workers: &'a [WorkerInfo],
    options: &'a DistributedOptions,
) -> StagePlanner<'a> {
    let (coordinator, _) =
        Coordinator::bind("127.0.0.1:0", Secret::new(b"test"), Handle::current())
            .await
            .unwrap();
    let query = Arc::new(Query {
        id: Arc::from("q"),
        cluster: Cluster::new(coordinator),
        policy: Default::default(),
        options: OptionChanges::default(),
        shared_sent: Default::default(),
    });
    StagePlanner::new(query, workers, options)
}

#[tokio::test]
async fn stages_the_codec_cannot_encode_stay_on_the_coordinator() {
    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let mut planner = planner(&workers, &options).await;
    let scan = parquet_scan_of(files(&["t.parquet"]), None);
    let filter = FilterExec::try_new(Arc::new(Unencodable), scan).unwrap();
    let plan: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(Arc::new(filter)));
    assert!(planner.single_worker_plan(&plan).unwrap().is_none());
    assert!(!planner.cut(plan).unwrap().transformed);
}

#[tokio::test]
async fn gathering_and_finishing_rows_is_no_residue() {
    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let mut planner = planner(&workers, &options).await;
    let scan = parquet_scan_of(files(&["t.parquet", "u.parquet"]), None);
    let plan: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(scan));
    let placed = planner
        .cut_checked(Arc::clone(&plan), &ConfigOptions::default())
        .unwrap()
        .unwrap();
    assert!(placed.exists(|node| Ok(node.is::<GatherExec>())).unwrap());
    assert!(coordinator_residue(&placed).unwrap().is_empty());
    assert_eq!(stripped_dynamic_filters(&plan, &placed).unwrap(), 0);
    let summary = PlacementSummary {
        class: PlacementClass::FanOut { workers: 2 },
        residue: vec![],
        stripped_filters: 0,
    };
    assert_eq!(summary.to_string(), "fan_out(2), full");
    let summary = PlacementSummary {
        class: PlacementClass::SingleWorker,
        residue: vec!["HashJoinExec".into(), "AggregateExec".into()],
        stripped_filters: 3,
    };
    assert_eq!(
        summary.to_string(),
        "single_worker, partial (HashJoinExec, AggregateExec); 3 dynamic filters stripped"
    );
}

#[tokio::test]
async fn stages_whose_scans_have_no_files_stay_on_the_coordinator() {
    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let mut planner = planner(&workers, &options).await;
    let plan: Arc<dyn ExecutionPlan> =
        Arc::new(CoalescePartitionsExec::new(parquet_scan_of(vec![], None)));
    assert!(!planner.cut(plan).unwrap().transformed);
}

#[tokio::test]
async fn scans_left_on_the_coordinator_lose_dynamic_filters_nothing_produces() {
    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let mut planner = planner(&workers, &options).await;
    let orphan = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("a", 0))],
        lit(true),
    ));
    let staged = Arc::new(CoalescePartitionsExec::new(parquet_scan_of(
        files(&["t.parquet"]),
        None,
    )));
    // A scan without files stays on the coordinator.
    let kept = parquet_scan_of(vec![], Some(orphan));
    let plan = UnionExec::try_new(vec![staged, kept]).unwrap();
    let placed = planner
        .cut_checked(Arc::clone(&plan), &ConfigOptions::default())
        .unwrap()
        .unwrap();
    // The coordinator unions the gathered rows with those of a scan it reads itself, which
    // lost its filter.
    assert_eq!(
        coordinator_residue(&placed).unwrap(),
        ["UnionExec", "DataSourceExec"]
    );
    assert_eq!(stripped_dynamic_filters(&plan, &placed).unwrap(), 1);
    let mut predicates = vec![];
    placed
        .apply(|node| {
            if let Some((_, source)) = parquet_scan(node) {
                predicates.push(source.filter().map(|p| p.to_string()));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    assert_eq!(predicates, [Some("true".to_string())]);
}

#[tokio::test]
async fn workers_fetch_the_rows_of_the_top_n_of_their_splits() {
    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let mut planner = planner(&workers, &options).await;
    let ordering =
        LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("a", 0)))]).unwrap();
    let top = SortExec::new(ordering.clone(), scan_with_row_identity("a"))
        .with_fetch(Some(10))
        .with_preserve_partitioning(true);
    let top = SortPreservingMergeExec::new(ordering.clone(), Arc::new(top)).with_fetch(Some(10));
    let fetch: Arc<dyn ExecutionPlan> = Arc::new(
        RowFetchExec::try_new(Arc::new(top), scan_with_row_identity("b"), vec![0]).unwrap(),
    );
    let stage_of = |plan: &Arc<dyn ExecutionPlan>| {
        let gather = plan.downcast_ref::<GatherExec>().unwrap();
        gather.stage().name().to_string()
    };

    // Below a merge of the top-N of all, each worker fetches the rows of its own.
    let merge = |rows| -> Arc<dyn ExecutionPlan> {
        let merge = SortPreservingMergeExec::new(ordering.clone(), Arc::clone(&fetch));
        Arc::new(merge.with_fetch(Some(rows)))
    };
    let placed = planner.cut(merge(10)).unwrap().data;
    assert_eq!(stage_of(placed.children()[0]), "RowFetchExec");

    // A gather of more rows, or of every row, would return rows of each worker's top-N
    // that are not in the top-N of all: the coordinator merges them and fetches the rows.
    let gathers = [
        merge(11),
        Arc::new(CoalescePartitionsExec::new(Arc::clone(&fetch))),
    ];
    for gather in gathers {
        let placed = planner.cut(gather).unwrap().data;
        let fetch = placed.children()[0];
        assert_eq!(fetch.name(), "RowFetchExec");
        let top = fetch.children()[0].children()[0];
        assert_eq!(stage_of(top), "SortExec(TopK)");
    }
}

#[tokio::test]
async fn window_group_limits_below_an_exchange_run_in_the_stage_that_feeds_it() {
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use lakeserve_execution::window_group_limit::{Placement, Ranked, WindowGroupLimitExec};

    let (workers, options) = (
        [worker("a", 4), worker("b", 4)],
        DistributedOptions::default(),
    );
    let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
    let ordering = LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&a))]).unwrap();
    let cut = |input: Arc<dyn ExecutionPlan>, placement| -> Arc<dyn ExecutionPlan> {
        Arc::new(
            WindowGroupLimitExec::try_new(
                input,
                vec![Arc::clone(&a)],
                ordering.clone(),
                1,
                Ranked::Rows,
                placement,
                1 << 15,
            )
            .unwrap(),
        )
    };
    // A sort of hash-partitioned rows, as below a window, with or without the cuts.
    let plan = |cuts: bool| -> Arc<dyn ExecutionPlan> {
        let mut input = parquet_scan_of(files(&["t.parquet", "u.parquet"]), None);
        if cuts {
            input = cut(input, Placement::BelowExchange);
        }
        let partitioning = Partitioning::Hash(vec![Arc::clone(&a)], 8);
        input = Arc::new(RepartitionExec::try_new(input, partitioning).unwrap());
        if cuts {
            input = cut(input, Placement::BelowSort);
        }
        let sort = SortExec::new(ordering.clone(), input).with_preserve_partitioning(true);
        Arc::new(CoalescePartitionsExec::new(Arc::new(sort)))
    };
    // The nodes of a placed plan, those of its stages in brackets, without the cuts.
    fn shape(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<String>) {
        if let Some(gather) = plan.downcast_ref::<GatherExec>() {
            out.push("[".to_string());
            shape(gather.stage(), out);
            out.push("]".to_string());
        } else if !plan.is::<WindowGroupLimitExec>() {
            out.push(plan.name().to_string());
        }
        for child in plan.children() {
            shape(child, out);
        }
    }
    let mut shapes = vec![];
    for cuts in [false, true] {
        let mut planner = planner(&workers, &options).await;
        let placed = planner.cut(plan(cuts)).unwrap();
        assert!(placed.transformed);
        let mut out = vec![];
        shape(&placed.data, &mut out);
        shapes.push(out);
        // The partial cut runs in the stage below the exchange, the final one here.
        let mut stages = vec![];
        placed
            .data
            .apply(|node| {
                if let Some(gather) = node.downcast_ref::<GatherExec>() {
                    stages.push(gather.stage().name().to_string());
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        let staged = if cuts {
            "WindowGroupLimitExec"
        } else {
            "DataSourceExec"
        };
        assert_eq!(stages, [staged]);
        if cuts {
            let shown = displayable(placed.data.as_ref()).indent(true).to_string();
            assert!(shown.contains("WindowGroupLimitExec: final"), "{shown}");
        }
        // A query that runs whole on one worker carries both.
        assert!(planner.single_worker_plan(&plan(cuts)).unwrap().is_some());
    }
    assert_eq!(shapes[0], shapes[1]);
}

/// A scan of an `a` column whose files are in `groups` groups of the buckets of `a`, of
/// two files each.
fn bucketed_scan(table: &str, groups: usize) -> Arc<dyn ExecutionPlan> {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
    let file_groups = (0..groups)
        .map(|group| {
            FileGroup::new(vec![
                PartitionedFile::new(format!("{table}/{group}-0.parquet"), 1000),
                PartitionedFile::new(format!("{table}/{group}-1.parquet"), 10 << 20),
            ])
        })
        .collect();
    let partitioning = KeyGroupedPartitioning::try_new(
        vec![Arc::new(Column::new("a", 0))],
        vec![Arc::from(format!("iceberg.bucket(long)[{groups}]"))],
        groups,
    )
    .unwrap();
    let config = FileScanConfigBuilder::new(
        ObjectStoreUrl::local_filesystem(),
        Arc::new(ParquetSource::new(schema)),
    )
    .with_file_groups(file_groups)
    .with_output_partitioning(Some(Partitioning::KeyGrouped(partitioning)))
    .build();
    DataSourceExec::from_data_source(config)
}

/// The paths of the files of each group of each scan of `plan`.
fn scan_groups(plan: &Arc<dyn ExecutionPlan>) -> Vec<Vec<Vec<String>>> {
    let mut scans = vec![];
    plan.apply(|node| {
        if let Some((config, _)) = parquet_scan(node) {
            scans.push(
                config
                    .file_groups
                    .iter()
                    .map(|group| {
                        group
                            .iter()
                            .map(|file| file.object_meta.location.to_string())
                            .collect()
                    })
                    .collect(),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    scans
}

#[tokio::test]
async fn workers_read_whole_bucket_groups_of_every_scan_of_a_join() {
    let workers = [worker("a", 4), worker("b", 4), worker("c", 2)];
    let options = DistributedOptions {
        single_worker_threshold: 0,
        ..Default::default()
    };
    let mut planner = planner(&workers, &options).await;
    let (left, right) = (bucketed_scan("l", 8), bucketed_scan("r", 8));
    let join: Arc<dyn ExecutionPlan> = Arc::new(
        hash_join(
            Arc::clone(&left),
            Arc::clone(&right),
            JoinType::Full,
            PartitionMode::Partitioned,
        )
        .build()
        .unwrap(),
    );
    let Some(StagePlan::Leaf { plan, partitioned }) = planner.stage_plan(&join).unwrap() else {
        panic!("a join of bucket groups is a leaf stage");
    };
    let assignments = planner.place_leaf(&partitioned);
    assert!(assignments.len() > 1, "the groups spread over the workers");
    let mut placed = vec![0; 8];
    for assignment in assignments {
        let groups = assignment.groups.clone().unwrap();
        let task = planner.with_splits(plan, &partitioned, assignment).unwrap();
        // The worker's plan still reads groups that line up, as distribution needs.
        check_plan_tree_sanity(&task, &ConfigOptions::default().optimizer).unwrap();
        let [left_groups, right_groups] = scan_groups(&task).try_into().unwrap();
        for (scan, original) in [(left_groups, &left), (right_groups, &right)] {
            assert_eq!(scan.len(), 8);
            for (group, files) in scan.iter().enumerate() {
                if groups.contains(&group) {
                    assert_eq!(files, &scan_groups(original)[0][group]);
                } else {
                    assert!(files.is_empty());
                }
            }
        }
        for group in groups {
            placed[group] += 1;
        }
    }
    assert_eq!(placed, [1; 8], "every group is read once, of both scans");
}

#[tokio::test]
async fn stages_reading_bucket_groups_alongside_other_scans_stay_on_the_coordinator() {
    let workers = [worker("a", 4), worker("b", 4)];
    let options = DistributedOptions::default();
    let mut planner = planner(&workers, &options).await;
    let union: Arc<dyn ExecutionPlan> = UnionExec::try_new(vec![
        bucketed_scan("l", 4),
        parquet_scan_of(files(&["t.parquet"]), None),
    ])
    .unwrap();
    assert!(planner.stage_plan(&union).unwrap().is_none());
    let union: Arc<dyn ExecutionPlan> =
        UnionExec::try_new(vec![bucketed_scan("l", 4), bucketed_scan("r", 4)]).unwrap();
    assert!(planner.stage_plan(&union).unwrap().is_some());
}

#[tokio::test]
async fn key_groups_of_a_probe_every_worker_reads_whole_are_not_read_as_groups() {
    let workers = [worker("a", 4), worker("b", 4)];
    let options = DistributedOptions {
        single_worker_threshold: 0,
        ..Default::default()
    };
    let mut planner = planner(&workers, &options).await;
    // The interleaved probe qualifies only read whole, so the build side is split.
    let probe: Arc<dyn ExecutionPlan> = Arc::new(
        InterleaveExec::try_new(vec![bucketed_scan("l", 4), bucketed_scan("r", 4)]).unwrap(),
    );
    let build = parquet_scan_of(files(&["s/0.parquet", "s/1.parquet"]), None);
    let join: Arc<dyn ExecutionPlan> = Arc::new(
        hash_join(build, probe, JoinType::Inner, PartitionMode::CollectLeft)
            .build()
            .unwrap(),
    );
    assert!(matches!(
        join.output_partitioning(),
        Partitioning::KeyGrouped(_)
    ));
    // An aggregation of the probe's key groups would see each key once per worker.
    let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 1));
    let aggregate: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::SinglePartitioned,
            PhysicalGroupBy::new_single(vec![(key, "a".to_string())]),
            vec![],
            vec![],
            Arc::clone(&join),
            join.schema(),
        )
        .unwrap(),
    );
    assert!(planner.stage_plan(&aggregate).unwrap().is_none());
}

#[tokio::test]
async fn a_session_plans_what_tells_the_rows_of_its_exchanges_apart_only_if_it_reuses_them() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use datafusion::physical_plan::fingerprint::{Fingerprint, fingerprint_plan, no_rule};
    use datafusion::physical_plan::repartition::RepartitionExec;
    use lakeserve_execution::options::default_session_options;

    use crate::runtime_filter::filter_id;

    // Two workers that exchange rows.
    let secret = Secret::new(b"fingerprints");
    let (coordinator, address) =
        Coordinator::bind("127.0.0.1:0", secret.clone(), Handle::current())
            .await
            .unwrap();
    let mut membership = coordinator.membership();
    let mut registrations = vec![];
    for id in ["a", "b"] {
        let info = WorkerInfo {
            address: "127.0.0.1:1".into(),
            build_fingerprint: build_fingerprint(),
            ..worker(id, 2)
        };
        let runtime = Handle::current();
        let registered = lakeserve_mesh::register(address, &secret, info, &runtime);
        registrations.push(registered.await.unwrap());
    }
    membership
        .wait_for(|membership| membership.workers.len() == 2)
        .await
        .unwrap();
    let cluster = Cluster::new(coordinator);
    // A join of two tables on `a`, each hashed by it between the workers.
    let hashed = |path: &str| -> Arc<dyn ExecutionPlan> {
        let keys = Partitioning::Hash(vec![Arc::new(Column::new("a", 0))], 4);
        let scan = parquet_scan_of(files(&[path]), None);
        Arc::new(RepartitionExec::try_new(scan, keys).unwrap())
    };
    let join = hash_join(
        hashed("l.parquet"),
        hashed("r.parquet"),
        JoinType::Inner,
        PartitionMode::Partitioned,
    );
    let join: Arc<dyn ExecutionPlan> = Arc::new(join.build().unwrap());
    // Whether a session with the options has the fingerprints: one whose queries keep the
    // rows of parts of their plans, or whose joins keep their tables.
    for (enabled, subplans, join_builds, reuses) in [
        (false, true, true, false),
        (true, true, true, true),
        (true, false, true, true),
        (true, true, false, true),
        (true, false, false, false),
    ] {
        let mut config = default_session_options();
        for (option, value) in [
            (
                "lakeserve.distributed.single_worker_threshold",
                "0".to_string(),
            ),
            ("lakeserve.reuse.enabled", enabled.to_string()),
            ("lakeserve.reuse.subplans", subplans.to_string()),
            ("lakeserve.reuse.join_builds", join_builds.to_string()),
        ] {
            config.set(option, &value).unwrap();
        }
        let plan = Arc::clone(&join);
        let config = SessionConfig::from(config);
        let placed = distribute(&cluster, plan, &config)
            .map(Distributed::into_plan)
            .unwrap()
            .unwrap();
        let gather = placed.children()[0].downcast_ref::<GatherExec>().unwrap();
        let salt = Fingerprint::from_bytes([0; 16]);
        let gathered = fingerprint_plan(gather, &salt, &no_rule);
        assert_eq!(gathered.fingerprint.is_ok(), reuses, "{gathered:?}");
        assert_eq!(gather.tasks().len(), 2);
        for task in gather.tasks() {
            // The join's filter of the exchange of its probe side is planned either way.
            let [build] = task.filter_builds.as_slice() else {
                panic!("one filter: {:?}", task.filter_builds);
            };
            let [first, second] = task.inputs.as_slice() else {
                panic!("two exchanges: {:?}", task.inputs);
            };
            assert_ne!(first.exchange, second.exchange);
            for input in [first, second] {
                assert_eq!(input.partition_count, 4);
                assert!(!input.partial);
                if !reuses {
                    assert!(input.fingerprint.is_empty() && input.filters.is_empty());
                    continue;
                }
                assert_eq!(input.fingerprint.len(), 16);
                // Its id is with the exchange that it filters, and with no other.
                let filtered = input.exchange == build.exchange;
                let filters = filtered.then(|| filter_id(build.exchange, build.filter));
                assert_eq!(input.filters, filters.into_iter().collect::<Vec<_>>());
            }
            // The rows of the two tables are not the same.
            assert!(!reuses || first.fingerprint != second.fingerprint);
        }
    }
    // A query that carries the fingerprints of its nodes plans its stages and exchanges with
    // them, which walk each scan once for the query.
    let scans = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&scans);
    let fingerprints = PlanFingerprints::new(Fingerprint::from_bytes([1; 16]), move |node, _| {
        if node.is::<DataSourceExec>() {
            counted.fetch_add(1, Ordering::Relaxed);
        }
        None
    });
    let mut config = default_session_options();
    for option in [
        "lakeserve.distributed.single_worker_threshold=0",
        "lakeserve.reuse.subplans=true",
    ] {
        let (option, value) = option.split_once('=').unwrap();
        config.set(option, value).unwrap();
    }
    let config = SessionConfig::from(config).with_extension(Arc::new(fingerprints));
    let plan = Arc::clone(&join);
    distribute(&cluster, plan, &config)
        .map(Distributed::into_plan)
        .unwrap()
        .unwrap();
    assert_eq!(scans.load(Ordering::Relaxed), 2);
}

/// A query whose scan join pruning cut to a few small units is placed by what its joins see,
/// the scan before pruning: it fans out when that is large, though the survivors are small
/// and few, and runs on one worker when that is small too.
#[tokio::test]
async fn a_pruned_query_is_placed_by_the_work_before_pruning() {
    let workers = [worker("a", 8), worker("b", 8)];
    let options = DistributedOptions::default();
    let planner = planner(&workers, &options).await;
    let pruned = |before: u64| {
        let mut units = files(&["t/data/a.parquet", "t/data/b.parquet"]);
        for unit in &mut units {
            unit.extensions.insert(JoinPruned {
                bytes_before: before,
                replicate_by_before: true,
            });
        }
        parquet_scan_of(units, None)
    };
    let fanned = JOIN_PRUNING
        .fanned_out
        .load(std::sync::atomic::Ordering::Relaxed);
    let large = pruned(options.single_worker_threshold * 100);
    let scans = SingleWorkerScans::of(&large, 0).unwrap().unwrap();
    assert!(scans.pruned);
    assert!(scans.bytes <= options.single_worker_threshold);
    assert!(planner.single_worker_plan(&large).unwrap().is_none());
    assert!(
        JOIN_PRUNING
            .fanned_out
            .load(std::sync::atomic::Ordering::Relaxed)
            > fanned
    );
    let small = pruned(1000);
    assert!(planner.single_worker_plan(&small).unwrap().is_some());
    // Without pruning, the same small scan runs on one worker as before.
    let plain = parquet_scan_of(files(&["t/data/a.parquet", "t/data/b.parquet"]), None);
    assert!(!SingleWorkerScans::of(&plain, 0).unwrap().unwrap().pruned);
    assert!(planner.single_worker_plan(&plain).unwrap().is_some());
}

#[test]
fn a_query_runs_on_a_single_worker_when_small_few_ranged_or_on_the_only_worker() {
    let small = DistributedOptions::default().single_worker_threshold;
    let four = [
        worker("a", 8),
        worker("b", 8),
        worker("c", 4),
        worker("d", 8),
    ];
    assert!(runs_on_single_worker(small, 100, &four, small));
    assert!(!runs_on_single_worker(small + 1, 5, &four, small));
    // As many ranges as the smallest worker has cores, while one worker reads them fast.
    assert!(runs_on_single_worker(small + 1, 4, &four, small));
    assert!(runs_on_single_worker(4 * small, 4, &four, small));
    assert!(!runs_on_single_worker(4 * small + 1, 4, &four, small));
    assert!(runs_on_single_worker(small + 1, 100, &four[..1], small));
}

/// A scan of an `a` column over `count` files of 256 MiB, each a group of its own: more than a
/// single worker reads, or every worker of a stage reads whole.
fn fact_scan(table: &str, count: usize) -> Arc<dyn ExecutionPlan> {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
    let groups = (0..count)
        .map(|file| {
            FileGroup::new(vec![PartitionedFile::new(
                format!("{table}/{file}.parquet"),
                256 << 20,
            )])
        })
        .collect();
    let config = FileScanConfigBuilder::new(
        ObjectStoreUrl::local_filesystem(),
        Arc::new(ParquetSource::new(schema)),
    )
    .with_file_groups(groups)
    .build();
    DataSourceExec::from_data_source(config)
}

/// `SELECT count(a) AS a FROM input`: the partial counts of its partitions, gathered and
/// finished.
fn count_of(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![Arc::new(Column::new("a", 0))])
            .schema(Arc::clone(&schema))
            .alias("a")
            .build()
            .unwrap(),
    );
    let aggregate = |mode: AggregateMode, input: Arc<dyn ExecutionPlan>| {
        Arc::new(
            AggregateExec::try_new(
                mode,
                PhysicalGroupBy::default(),
                vec![Arc::clone(&count)],
                vec![None],
                input,
                Arc::clone(&schema),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>
    };
    let partial = aggregate(AggregateMode::Partial, input);
    aggregate(
        AggregateMode::Final,
        Arc::new(CoalescePartitionsExec::new(partial)),
    )
}

/// The scans that `placed` leaves here, outside its stages, and the number of its gathers.
fn scans_here_and_gathers(placed: &Arc<dyn ExecutionPlan>) -> (usize, usize) {
    let (mut scans, mut gathers) = (0, 0);
    placed
        .apply(|node| {
            if node.is::<GatherExec>() {
                gathers += 1;
                return Ok(TreeNodeRecursion::Jump);
            }
            scans += usize::from(node.is::<DataSourceExec>());
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    (scans, gathers)
}

/// A join of aggregations too large for every worker of a stage to read whole, as a cross
/// join of several aggregating subqueries, stays here; each of its sides runs as a stage of
/// its own, its build side as its probe side, and the coordinator reads no files.
#[tokio::test]
async fn each_side_of_a_join_collected_here_runs_as_a_stage_of_its_own() {
    let workers = [worker("a", 4), worker("b", 4)];
    let options = DistributedOptions::default();
    let mut planner = planner(&workers, &options).await;
    let side = |table: &str| count_of(fact_scan(table, 16));
    // An aggregation of a large scan joined with a small dimension every worker reads whole.
    let joined = |table: &str| {
        let dimension = parquet_scan_of(files(&[&format!("{table}-dim.parquet")]), None);
        let join = hash_join(
            dimension,
            fact_scan(table, 16),
            JoinType::Inner,
            PartitionMode::CollectLeft,
        );
        count_of(Arc::new(join.build().unwrap()))
    };
    let crossed: Arc<dyn ExecutionPlan> = Arc::new(CrossJoinExec::new(
        side("b1"),
        Arc::new(CrossJoinExec::new(joined("b2"), joined("b3"))),
    ));
    let collected: Arc<dyn ExecutionPlan> = Arc::new(
        hash_join(
            side("l"),
            side("r"),
            JoinType::Inner,
            PartitionMode::CollectLeft,
        )
        .build()
        .unwrap(),
    );
    for (plan, joins, dimensions) in [
        (crossed, vec!["CrossJoinExec", "CrossJoinExec"], 2),
        (collected, vec!["HashJoinExec"], 0),
    ] {
        assert!(planner.single_worker_plan(&plan).unwrap().is_none());
        let placed = planner
            .cut_checked(Arc::clone(&plan), &ConfigOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(coordinator_residue(&placed).unwrap(), joins);
        assert_eq!(scans_here_and_gathers(&placed), (0, joins.len() + 1));
        // The dimensions that the stages of both sides read whole are found as the cut finds
        // them.
        assert_eq!(replicated_scans(&plan, 0).len(), dimensions);
    }
}

/// The subqueries of a scalar subquery run as stages of their own, as the runner runs each
/// first; the input that uses their values runs on the workers once they are evaluated.
#[tokio::test]
async fn scalar_subqueries_and_the_input_that_uses_them_run_on_the_workers() {
    use datafusion::logical_expr::Operator;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::expressions::BinaryExpr;
    use datafusion::physical_expr::scalar_subquery::ScalarSubqueryExpr;
    use datafusion::physical_plan::scalar_subquery::{ScalarSubqueryExec, ScalarSubqueryLink};

    let workers = [worker("a", 4), worker("b", 4)];
    let options = DistributedOptions::default();
    let mut planner = planner(&workers, &options).await;
    let (results, index) = (ScalarSubqueryResults::new(1), SubqueryIndex::new(0));
    let value = ScalarSubqueryExpr::new(DataType::Int64, true, index, results.clone());
    let below = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("a", 0)),
        Operator::Lt,
        Arc::new(value),
    ));
    let input = count_of(Arc::new(
        FilterExec::try_new(below, fact_scan("t", 16)).unwrap(),
    ));
    let subquery = ScalarSubqueryLink {
        plan: count_of(fact_scan("s", 16)),
        index,
    };
    let plan: Arc<dyn ExecutionPlan> = Arc::new(ScalarSubqueryExec::new(
        Arc::clone(&input),
        vec![subquery],
        results.clone(),
    ));
    let placed = planner.cut(Arc::clone(&plan)).unwrap().data;
    let staged = placed.children()[1];
    assert_eq!(scans_here_and_gathers(staged), (0, 1));
    assert_eq!(coordinator_residue(staged).unwrap(), Vec::<String>::new());
    // Evaluated, the subquery's value is a literal of the input, which runs on the workers.
    results.set(index, ScalarValue::Int64(Some(10))).unwrap();
    let placed = planner.cut(Arc::clone(&input)).unwrap().data;
    assert_eq!(scans_here_and_gathers(&placed), (0, 1));
    assert!(coordinator_residue(&placed).unwrap().is_empty());
}
