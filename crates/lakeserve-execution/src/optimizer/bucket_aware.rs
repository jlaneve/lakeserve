//! Joins and aggregations over bucketed tables without a shuffle.
//!
//! A table whose partition spec buckets a column holds the rows of each bucket in files of their
//! own, and two tables bucketed alike hold equal values in buckets of equal index. This rule reads
//! the scans below a partitioned join, or below an aggregation or window, one bucket per
//! partition, declaring those groups ([`Partitioning::KeyGrouped`]), when the buckets serve the
//! operator's keys: the distribution enforcement that follows then keeps them instead of hashing
//! both inputs.
//!
//! Tables bucketed into different counts meet in the greatest common divisor of their counts:
//! bucket `b` of `n` buckets holds the values of bucket `b mod m` of `m` buckets when `m`
//! divides `n`. A scan stays as planned unless an operator above it needs its buckets, and unless
//! they make at least a quarter of the session's target partitions, below which the lost
//! parallelism outweighs the shuffle.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::logical_expr::Aggregate;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Distribution, Partitioning, PhysicalExprRef};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode, SortMergeJoinExec};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
};
use lakeserve_common_datafusion::scan::{
    ScanBucketing, gcd, group_by_bucket, parquet_scan, scan_bucketings,
};

use crate::options::LakeserveOptions;

/// Reads bucketed scans one bucket per partition where a join or aggregation above needs them.
///
/// Runs after join selection, which decides the joins that are partitioned, and before
/// distribution enforcement.
#[derive(Debug, Default)]
pub struct BucketAwarePartitioning;

impl PhysicalOptimizerRule for BucketAwarePartitioning {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !LakeserveOptions::of(config)?.optimizer.bucket_aware_joins {
            return Ok(plan);
        }
        let min_partitions = config.execution.target_partitions.div_ceil(4).max(2);
        plan.transform_up(|node| read_in_buckets(node, min_partitions))
            .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "BucketAwarePartitioning"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// How an input of an operator can be grouped by the buckets of one of its keys.
struct Grouping {
    /// The function that buckets the key, as [`ScanBucketing::function`].
    function: String,
    /// The position of the key among the operator's keys of the input.
    positions: Vec<usize>,
    counts: Counts,
}

enum Counts {
    /// Already grouped in this many buckets.
    Fixed(usize),
    /// A scan below reads in any count of groups that divides this one.
    Divisors(ScanBucketing),
}

/// `node` with the scans below it read in buckets, if it needs its inputs partitioned by keys
/// that some scans' buckets serve, in at least `min_partitions` partitions.
fn read_in_buckets(
    node: Arc<dyn ExecutionPlan>,
    min_partitions: usize,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let keys: Vec<Option<Vec<PhysicalExprRef>>> = node
        .input_distribution_requirements()
        .into_per_child()
        .into_iter()
        .map(|distribution| match distribution {
            Distribution::KeyPartitioned(keys) if !keys.iter().any(is_grouping_id) => Some(keys),
            _ => None,
        })
        .collect();
    let children: Vec<Arc<dyn ExecutionPlan>> = node.children().into_iter().cloned().collect();
    let keyed: Vec<usize> = (0..keys.len()).filter(|&i| keys[i].is_some()).collect();
    let regrouped = match keyed.as_slice() {
        [index] => {
            let keys = keys[*index].as_deref().unwrap_or_default();
            read_input_in_buckets(&children[*index], keys, min_partitions)?.map(|child| {
                let mut children = children.clone();
                children[*index] = child;
                children
            })
        }
        [left, right] if is_partitioned_join(&node) => read_inputs_in_matching_buckets(
            [&children[*left], &children[*right]],
            [
                keys[*left].as_deref().unwrap_or_default(),
                keys[*right].as_deref().unwrap_or_default(),
            ],
            min_partitions,
        )?
        .map(|[left_child, right_child]| {
            let mut children = children.clone();
            children[*left] = left_child;
            children[*right] = right_child;
            children
        }),
        _ => None,
    };
    let Some(regrouped) = regrouped else {
        return Ok(Transformed::no(node));
    };
    let plan = Arc::clone(&node).replace_children(regrouped, recompute())?;
    // The enforcement that follows keeps the groups only where the inputs line up.
    let inputs: Vec<&dyn ExecutionPlan> = plan.children().into_iter().map(|c| c.as_ref()).collect();
    let requirements = plan.input_distribution_requirements();
    let lined_up = requirements
        .unsatisfied_co_partitioned_children(plan.name(), &inputs)?
        .is_empty()
        && keyed.iter().all(|&index| {
            let child = inputs[index];
            requirements
                .child_distribution(index)
                .is_some_and(|required| {
                    child
                        .output_partitioning()
                        .satisfaction(required, child.equivalence_properties(), true)
                        .is_satisfied()
                })
        });
    Ok(if lined_up {
        Transformed::yes(plan)
    } else {
        Transformed::no(node)
    })
}

fn is_partitioned_join(node: &Arc<dyn ExecutionPlan>) -> bool {
    node.downcast_ref::<HashJoinExec>()
        .is_some_and(|join| *join.partition_mode() == PartitionMode::Partitioned)
        || node.is::<SortMergeJoinExec>()
}

fn is_grouping_id(expr: &PhysicalExprRef) -> bool {
    expr.downcast_ref::<Column>()
        .is_some_and(|column| column.name() == Aggregate::INTERNAL_GROUPING_ID)
}

/// `input` read in the buckets of the scan below it that serve `keys` best, unless it is
/// partitioned by them already or no scan's buckets make `min_partitions` partitions.
fn read_input_in_buckets(
    input: &Arc<dyn ExecutionPlan>,
    keys: &[PhysicalExprRef],
    min_partitions: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let required = Distribution::KeyPartitioned(keys.to_vec());
    if input
        .output_partitioning()
        .satisfaction(&required, input.equivalence_properties(), true)
        .is_satisfied()
    {
        return Ok(None);
    }
    let best = groupings(input, keys)?
        .into_iter()
        .filter_map(|grouping| match grouping.counts {
            Counts::Divisors(bucketing) => Some(bucketing),
            Counts::Fixed(_) => None,
        })
        .filter(|bucketing| bucketing.count as usize >= min_partitions)
        .max_by_key(|bucketing| bucketing.count);
    match best {
        Some(bucketing) => regroup(input, &bucketing, bucketing.count),
        None => Ok(None),
    }
}

/// Both inputs of a partitioned join read in buckets of a common count, of keys at the same
/// positions among the join keys and bucketed by the same function, if they can be.
fn read_inputs_in_matching_buckets(
    inputs: [&Arc<dyn ExecutionPlan>; 2],
    keys: [&[PhysicalExprRef]; 2],
    min_partitions: usize,
) -> Result<Option<[Arc<dyn ExecutionPlan>; 2]>> {
    let left = groupings(inputs[0], keys[0])?;
    let right = groupings(inputs[1], keys[1])?;
    for l in &left {
        for r in &right {
            if l.function != r.function || l.positions != r.positions {
                continue;
            }
            let count = match (&l.counts, &r.counts) {
                (Counts::Fixed(_), Counts::Fixed(_)) => continue,
                (Counts::Fixed(count), Counts::Divisors(bucketing))
                | (Counts::Divisors(bucketing), Counts::Fixed(count)) => {
                    if !(bucketing.count as usize).is_multiple_of(*count) {
                        continue;
                    }
                    *count
                }
                (Counts::Divisors(l), Counts::Divisors(r)) => {
                    let count = gcd(l.count, r.count) as usize;
                    if count < min_partitions {
                        continue;
                    }
                    count
                }
            };
            let read = |input: &Arc<dyn ExecutionPlan>, grouping: &Grouping| match &grouping.counts
            {
                Counts::Fixed(_) => Ok(Some(Arc::clone(input))),
                Counts::Divisors(bucketing) => regroup(input, bucketing, count as u32),
            };
            if let (Some(left), Some(right)) = (read(inputs[0], l)?, read(inputs[1], r)?) {
                return Ok(Some([left, right]));
            }
        }
    }
    Ok(None)
}

/// The ways `input` can be grouped by the buckets of one of `keys`: as it is grouped already,
/// or by the buckets of each column that the scan below it buckets.
fn groupings(input: &Arc<dyn ExecutionPlan>, keys: &[PhysicalExprRef]) -> Result<Vec<Grouping>> {
    let required = Distribution::KeyPartitioned(keys.to_vec());
    if let Partitioning::KeyGrouped(grouped) = input.output_partitioning() {
        let eq_properties = input.equivalence_properties();
        let satisfied = input
            .output_partitioning()
            .satisfaction(&required, eq_properties, true)
            .is_satisfied();
        // Only groups of a single key, as this rule declares them.
        return Ok(
            match (
                grouped.schemes(),
                grouped.key_positions(keys, eq_properties),
            ) {
                ([scheme], Some(positions)) if satisfied => scheme
                    .strip_suffix(&format!("[{}]", grouped.partition_count()))
                    .map(|function| Grouping {
                        function: function.to_string(),
                        positions,
                        counts: Counts::Fixed(grouped.partition_count()),
                    })
                    .into_iter()
                    .collect(),
                _ => vec![],
            },
        );
    }
    let Some(scan) = scan_below(input) else {
        return Ok(vec![]);
    };
    let mut groupings = vec![];
    for bucketing in scan_bucketings(scan) {
        let Some(grouped) = regroup(input, &bucketing, bucketing.count)? else {
            continue;
        };
        let eq_properties = grouped.equivalence_properties();
        let Partitioning::KeyGrouped(partitioning) = grouped.output_partitioning() else {
            continue;
        };
        if !grouped
            .output_partitioning()
            .satisfaction(&required, eq_properties, true)
            .is_satisfied()
        {
            continue;
        }
        if let Some(positions) = partitioning.key_positions(keys, eq_properties) {
            groupings.push(Grouping {
                function: bucketing.function.clone(),
                positions,
                counts: Counts::Divisors(bucketing),
            });
        }
    }
    Ok(groupings)
}

/// The input of `plan` whose partition `i` makes its partition `i` alone, if any: the input of
/// a node that maps partitions one to one, or the probe side of a join that collects its build
/// side.
fn partition_input(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    if plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<CooperativeExec>()
        || plan
            .downcast_ref::<AggregateExec>()
            .is_some_and(|aggregate| *aggregate.mode() == AggregateMode::Partial)
        || plan
            .downcast_ref::<SortExec>()
            .is_some_and(|sort| sort.preserve_partitioning())
    {
        return Some(0);
    }
    plan.downcast_ref::<HashJoinExec>()
        .filter(|join| *join.partition_mode() == PartitionMode::CollectLeft)
        .map(|_| 1)
}

/// The Parquet scan whose partitions make the partitions of `plan`.
fn scan_below(plan: &Arc<dyn ExecutionPlan>) -> Option<&FileScanConfig> {
    if let Some((scan, _)) = parquet_scan(plan) {
        return Some(scan);
    }
    scan_below(plan.children()[partition_input(plan)?])
}

/// `plan` with the scan below it read in `count` groups of the buckets of `bucketing`, if it
/// can be.
fn regroup(
    plan: &Arc<dyn ExecutionPlan>,
    bucketing: &ScanBucketing,
    count: u32,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if let Some((scan, _)) = parquet_scan(plan) {
        return Ok(group_by_bucket(scan, bucketing, count)
            .map(|scan| DataSourceExec::from_data_source(scan) as Arc<dyn ExecutionPlan>));
    }
    let Some(index) = partition_input(plan) else {
        return Ok(None);
    };
    let mut children: Vec<Arc<dyn ExecutionPlan>> = plan.children().into_iter().cloned().collect();
    let Some(child) = regroup(&children[index], bucketing, count)? else {
        return Ok(None);
    };
    children[index] = child;
    Ok(Some(
        Arc::clone(plan).replace_children(children, recompute())?,
    ))
}

fn recompute() -> ReplaceChildrenOptions {
    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeMap;

    use async_trait::async_trait;
    use datafusion::arrow::array::{ArrayRef, Int32Array, Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::catalog::{Session, TableProvider};
    use datafusion::common::JoinType;
    use datafusion::datasource::TableType;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::functions_aggregate::expr_fn::{count, sum};
    use datafusion::functions_window::expr_fn::rank;
    use datafusion::logical_expr::{
        Expr, ExprFunctionExt, GroupingSet, Operator, binary_expr, col, lit,
    };
    use datafusion::object_store::memory::InMemory;
    use datafusion::object_store::path::Path;
    use datafusion::object_store::{ObjectStore, ObjectStoreExt};
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::execution_plan::reset_plan_states;
    use datafusion::physical_plan::joins::HashJoinExecBuilder;
    use datafusion::prelude::{DataFrame, SessionConfig, SessionContext};
    use lakeserve_common_datafusion::scan::{FileBucket, FileBuckets};
    use lakeserve_physical_optimizer::{PhysicalOptimizerOptions, get_physical_optimizers};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::options::default_session_options;

    const PARTITIONS: usize = 8;

    /// Rows of a key, NULL in some, and a value.
    type Rows = Vec<(Option<i64>, i64)>;

    type Tables<'a> = [(&'a str, Arc<BucketedTable>)];

    /// A table of a key column and a `v` column whose scans read its files in
    /// [`PARTITIONS`] groups without regard to their buckets.
    #[derive(Debug)]
    struct BucketedTable {
        schema: SchemaRef,
        files: Vec<PartitionedFile>,
    }

    #[async_trait]
    impl TableProvider for BucketedTable {
        fn schema(&self) -> SchemaRef {
            Arc::clone(&self.schema)
        }

        fn table_type(&self) -> TableType {
            TableType::Base
        }

        async fn scan(
            &self,
            _state: &dyn Session,
            projection: Option<&[usize]>,
            _filters: &[Expr],
            _limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let mut groups = vec![vec![]; PARTITIONS];
            for (index, file) in self.files.iter().enumerate() {
                groups[index % PARTITIONS].push(file.clone());
            }
            let config = FileScanConfigBuilder::new(
                ObjectStoreUrl::parse("memory://")?,
                Arc::new(ParquetSource::new(Arc::clone(&self.schema))),
            )
            .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
            .with_projection_indices(projection.map(<[usize]>::to_vec))?
            .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    /// A table `name` of a `k` column of type `key` and a `v` column holding `rows` in two
    /// files of each bucket of `bucketed`, a column and a count: `k mod count`, or NULL.
    async fn table(
        store: &InMemory,
        name: &str,
        key: DataType,
        rows: &[(Option<i64>, i64)],
        bucketed: Option<(&str, u32)>,
    ) -> Arc<BucketedTable> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", key.clone(), true),
            Field::new("v", DataType::Int64, false),
        ]));
        let mut files: BTreeMap<(Option<u32>, usize), Rows> = BTreeMap::new();
        for (index, &(k, v)) in rows.iter().enumerate() {
            let bucket = match bucketed {
                Some((column, count)) => {
                    let value = if column == "v" { Some(v) } else { k };
                    value.map(|value| value.rem_euclid(i64::from(count)) as u32)
                }
                None => Some((index % 3) as u32),
            };
            files.entry((bucket, index % 2)).or_default().push((k, v));
        }
        let mut partitioned = vec![];
        for ((bucket, part), rows) in files {
            let keys: ArrayRef = match key {
                DataType::Int32 => Arc::new(Int32Array::from_iter(
                    rows.iter().map(|(k, _)| k.map(|k| k as i32)),
                )),
                _ => Arc::new(Int64Array::from_iter(rows.iter().map(|(k, _)| *k))),
            };
            let values = Arc::new(Int64Array::from_iter_values(rows.iter().map(|(_, v)| *v)));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![keys, values]).unwrap();
            let mut bytes = vec![];
            let mut writer = ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            let bucket_name = bucket.map_or("null".to_string(), |bucket| bucket.to_string());
            let path = format!("{name}/{bucket_name}-{part}.parquet");
            let size = bytes.len() as u64;
            store
                .put(&Path::from(path.as_str()), bytes.into())
                .await
                .unwrap();
            let mut file = PartitionedFile::new(path, size);
            if let Some((column, count)) = bucketed {
                let column_type = if column == "k" {
                    &key
                } else {
                    &DataType::Int64
                };
                file.extensions.insert(FileBuckets(vec![FileBucket {
                    column: column.to_string(),
                    function: format!("test.mod({column_type})"),
                    count,
                    bucket,
                }]));
            }
            partitioned.push(file);
        }
        Arc::new(BucketedTable {
            schema,
            files: partitioned,
        })
    }

    /// A session over `store` that partitions every join, with the rule on or off where a
    /// server runs it.
    fn session(store: &Arc<InMemory>, bucket_aware: bool) -> SessionContext {
        let mut options = default_session_options();
        options
            .set(
                "lakeserve.optimizer.bucket_aware_joins",
                &bucket_aware.to_string(),
            )
            .unwrap();
        options.optimizer.hash_join_single_partition_threshold = 0;
        options.optimizer.hash_join_single_partition_threshold_rows = 0;
        let rules = get_physical_optimizers(PhysicalOptimizerOptions {
            before_requirements: vec![Arc::new(BucketAwarePartitioning)],
            ..Default::default()
        });
        let state = SessionStateBuilder::new()
            .with_config(SessionConfig::from(options).with_target_partitions(PARTITIONS))
            .with_default_features()
            .with_physical_optimizer_rules(rules)
            .build();
        let session = SessionContext::new_with_state(state);
        let url = ObjectStoreUrl::parse("memory://").unwrap();
        session
            .runtime_env()
            .register_object_store(url.as_ref(), Arc::clone(store) as Arc<dyn ObjectStore>);
        session
    }

    /// The table `name` of `tables`, by that name.
    fn read(session: &SessionContext, tables: &Tables<'_>, name: &str) -> DataFrame {
        let (_, table) = tables.iter().find(|(table, _)| *table == name).unwrap();
        session
            .read_table(Arc::clone(table) as Arc<dyn TableProvider>)
            .unwrap()
            .alias(name)
            .unwrap()
    }

    /// The plan of `frame` and its rows, sorted.
    async fn run(session: &SessionContext, frame: DataFrame) -> (String, Vec<String>) {
        let plan = frame.create_physical_plan().await.unwrap();
        let batches = datafusion::physical_plan::collect(Arc::clone(&plan), session.task_ctx())
            .await
            .unwrap();
        let mut rows: Vec<String> = pretty_format_batches(&batches)
            .unwrap()
            .to_string()
            .lines()
            .filter(|line| line.starts_with('|'))
            .skip(1)
            .map(str::to_string)
            .collect();
        rows.sort();
        (displayable(plan.as_ref()).indent(true).to_string(), rows)
    }

    #[tokio::test]
    async fn bucketed_joins_and_aggregations_return_the_rows_of_shuffled_ones() {
        let mut random = StdRng::seed_from_u64(7);
        let mut rows = |count: usize| -> Rows {
            (0..count)
                .map(|_| {
                    let key = random
                        .random_bool(0.97)
                        .then(|| random.random_range(0..300));
                    (key, random.random_range(0..50))
                })
                .collect()
        };
        // `l` has no rows in bucket 7, nor in bucket 3 of 4 once grouped with `r`'s.
        let left: Vec<_> = rows(2000)
            .into_iter()
            .map(|(k, v)| (k.map(|k| if k % 4 == 3 { k - 1 } else { k }), v))
            .collect();
        let store = Arc::new(InMemory::new());
        let tables = [
            (
                "l",
                table(&store, "l", DataType::Int64, &left, Some(("k", 8))).await,
            ),
            (
                "r",
                table(&store, "r", DataType::Int64, &rows(1500), Some(("k", 4))).await,
            ),
            (
                "x",
                table(&store, "x", DataType::Int64, &rows(800), None).await,
            ),
            (
                "c",
                table(&store, "c", DataType::Int32, &rows(800), Some(("k", 8))).await,
            ),
            (
                "w",
                table(&store, "w", DataType::Int64, &rows(1000), Some(("v", 8))).await,
            ),
        ];
        let (on, off) = (session(&store, true), session(&store, false));
        for (index, shuffled) in [
            false, false, false, false, false, false, false, false, false, false, true, true, true,
            true,
        ]
        .into_iter()
        .enumerate()
        {
            let (plan, rows) = run(&on, query(&on, &tables, index)).await;
            let (shuffled_plan, expected) = run(&off, query(&off, &tables, index)).await;
            assert!(
                shuffled_plan.contains("partitioning=Hash"),
                "{index}\n{shuffled_plan}"
            );
            assert_eq!(
                plan.contains("partitioning=Hash"),
                shuffled,
                "{index}\n{plan}"
            );
            assert!(!expected.is_empty(), "{index}");
            assert_eq!(rows, expected, "{index}\n{plan}");
        }
        let (plan, _) = run(&on, query(&on, &tables, 0)).await;
        assert!(plan.contains("test.mod(Int64)[4]], 4)"), "{plan}");
    }

    /// The `index`th query of the tables of
    /// [`bucketed_joins_and_aggregations_return_the_rows_of_shuffled_ones`].
    fn query(session: &SessionContext, tables: &Tables<'_>, index: usize) -> DataFrame {
        let table = |name: &str| read(session, tables, name);
        let (l, r) = (table("l"), table("r"));
        let k = |table: &str| col(format!("{table}.k"));
        let v = |table: &str| col(format!("{table}.v"));
        let join = |left: DataFrame, right: DataFrame, join_type, on: Vec<Expr>| {
            left.join_on(right, join_type, on).unwrap()
        };
        let frame =
            match index {
                // Tables of 8 and 4 buckets meet in 4.
                0 => join(l, r, JoinType::Inner, vec![k("l").eq(k("r"))]).select(vec![
                    k("l"),
                    v("l"),
                    v("r"),
                ]),
                1 => join(l, r, JoinType::Full, vec![k("l").eq(k("r"))]).select(vec![
                    k("l"),
                    v("l"),
                    k("r"),
                    v("r"),
                ]),
                // A subset of the keys.
                2 => join(
                    l,
                    r,
                    JoinType::Left,
                    vec![k("l").eq(k("r")), v("l").eq(v("r"))],
                )
                .select(vec![k("l"), v("l"), v("r")]),
                // NULL keys meet in group 0.
                3 => join(
                    l,
                    r,
                    JoinType::Inner,
                    vec![binary_expr(k("l"), Operator::IsNotDistinctFrom, k("r"))],
                )
                .select(vec![k("l"), k("r"), v("l")]),
                4 => join(l, r, JoinType::LeftSemi, vec![k("l").eq(k("r"))])
                    .select(vec![k("l"), v("l")]),
                5 => join(r, l, JoinType::LeftAnti, vec![k("r").eq(k("l"))])
                    .select(vec![k("r"), v("r")]),
                // A filter and a renamed key between the scan and the join.
                6 => {
                    let s = l
                        .filter(v("l").gt(lit(10)))
                        .unwrap()
                        .select(vec![k("l").alias("kk"), v("l")])
                        .unwrap()
                        .alias("s")
                        .unwrap();
                    join(s, r, JoinType::Inner, vec![col("s.kk").eq(k("r"))]).select(vec![
                        col("s.kk"),
                        col("s.v"),
                        v("r"),
                    ])
                }
                7 => l.aggregate(vec![k("l")], vec![count(lit(1)), sum(v("l"))]),
                8 => join(l, r, JoinType::Inner, vec![k("l").eq(k("r"))])
                    .aggregate(vec![k("l")], vec![count(lit(1))]),
                9 => l.select(vec![
                    k("l"),
                    v("l"),
                    rank()
                        .partition_by(vec![k("l")])
                        .order_by(vec![v("l").sort(true, true)])
                        .build()
                        .unwrap(),
                ]),
                // A third input hashed on the key: every input is.
                10 => join(
                    join(l, r, JoinType::Inner, vec![k("l").eq(k("r"))]),
                    table("x"),
                    JoinType::Inner,
                    vec![k("r").eq(k("x"))],
                )
                .select(vec![k("l"), v("x")]),
                // Keys of different types.
                11 => join(l, table("c"), JoinType::Inner, vec![k("l").eq(k("c"))])
                    .select(vec![k("l"), v("c")]),
                // A table bucketed by another column.
                12 => join(l, table("w"), JoinType::Inner, vec![k("l").eq(k("w"))])
                    .select(vec![k("l"), v("w")]),
                _ => l.aggregate(
                    vec![Expr::GroupingSet(GroupingSet::GroupingSets(vec![
                        vec![k("l")],
                        vec![k("l"), v("l")],
                    ]))],
                    vec![count(lit(1))],
                ),
            };
        frame.unwrap()
    }

    #[tokio::test]
    async fn too_few_buckets_are_shuffled() {
        let rows: Vec<_> = (0..100).map(|k| (Some(k), k)).collect();
        let store = Arc::new(InMemory::new());
        let tables = [
            (
                "l",
                table(&store, "l", DataType::Int64, &rows, Some(("k", 8))).await,
            ),
            (
                "r",
                table(&store, "r", DataType::Int64, &rows, Some(("k", 3))).await,
            ),
            (
                "o",
                table(&store, "o", DataType::Int64, &rows, Some(("k", 1))).await,
            ),
        ];
        let session = session(&store, true);
        let (l, r) = (read(&session, &tables, "l"), read(&session, &tables, "r"));
        // Their counts have no common divisor above 1.
        let join = l
            .join_on(r.clone(), JoinType::Inner, vec![col("l.k").eq(col("r.k"))])
            .unwrap();
        let (plan, _) = run(&session, join).await;
        assert!(plan.contains("partitioning=Hash"), "{plan}");
        // Fewer buckets than a quarter of the target partitions, unlike 3 of 8.
        let one = read(&session, &tables, "o");
        let grouped = one
            .aggregate(vec![col("o.k")], vec![count(lit(1))])
            .unwrap();
        let (plan, _) = run(&session, grouped).await;
        assert!(plan.contains("partitioning=Hash"), "{plan}");
        let grouped = r.aggregate(vec![col("r.k")], vec![count(lit(1))]).unwrap();
        let (plan, _) = run(&session, grouped).await;
        assert!(!plan.contains("partitioning=Hash"), "{plan}");
    }

    /// A partitioned join of a bucketed table missing a bucket over a collect-left join of
    /// another, alone and inside the grace hash joins of workers, where the empty group's
    /// partition ends without reading its part of the collect-left join.
    #[tokio::test]
    async fn empty_bucket_groups_above_collect_left_joins_complete() {
        let mut random = StdRng::seed_from_u64(9);
        let mut rows = |count: usize, keys: i64| -> Rows {
            (0..count)
                .map(|_| {
                    (
                        Some(random.random_range(0..keys)),
                        random.random_range(0..50),
                    )
                })
                .collect()
        };
        let o_rows: Rows = rows(3000, 1000)
            .into_iter()
            .filter(|(k, _)| k.is_some_and(|k| k.rem_euclid(8) != 3))
            .collect();
        let (l_rows, s_rows) = (rows(9000, 1000), rows(20, 50));
        let expected: usize = l_rows
            .iter()
            .map(|(k, v)| {
                s_rows.iter().filter(|(_, s)| s == v).count()
                    * o_rows.iter().filter(|(o, _)| o == k).count()
            })
            .sum();
        let store = Arc::new(InMemory::new());
        let o = table(&store, "o", DataType::Int64, &o_rows, Some(("k", 8))).await;
        let l = table(&store, "l", DataType::Int64, &l_rows, Some(("k", 8))).await;
        let s = table(&store, "s", DataType::Int64, &s_rows, None).await;
        let session = session(&store, true);
        let state = session.state();
        let column = |name: &str, index| Arc::new(Column::new(name, index)) as PhysicalExprRef;
        let collect_left = HashJoinExecBuilder::new(
            Arc::new(CoalescePartitionsExec::new(
                s.scan(&state, None, &[], None).await.unwrap(),
            )),
            l.scan(&state, None, &[], None).await.unwrap(),
            vec![(column("v", 1), column("v", 1))],
            JoinType::Inner,
        )
        .with_partition_mode(PartitionMode::CollectLeft)
        .build()
        .unwrap();
        let partitioned = HashJoinExecBuilder::new(
            o.scan(&state, None, &[], None).await.unwrap(),
            Arc::new(collect_left),
            vec![(column("k", 0), column("k", 2))],
            JoinType::Inner,
        )
        .with_partition_mode(PartitionMode::Partitioned)
        .build()
        .unwrap();
        let config = state.config_options();
        let plan = BucketAwarePartitioning
            .optimize(Arc::new(partitioned), config)
            .unwrap();
        let plan = FilterPushdown::new_post_optimization()
            .optimize(plan, config)
            .unwrap();
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert!(shown.contains("DynamicFilter"), "{shown}");
        // As the joins run when they may spill: they keep their dynamic filters.
        let spilling = Arc::clone(&plan)
            .transform_up(|node| {
                // The broadcast join, whose partitioning the join above relies on, does not
                // spill.
                Ok(match node.downcast_ref::<HashJoinExec>() {
                    Some(join) => {
                        let level =
                            (*join.partition_mode() == PartitionMode::Partitioned).then_some(0);
                        Transformed::yes(Arc::new(
                            HashJoinExecBuilder::from(join)
                                .with_spill_level(level)
                                .build()?,
                        ) as Arc<dyn ExecutionPlan>)
                    }
                    None => Transformed::no(node),
                })
            })
            .unwrap()
            .data;
        // A fresh state, as a plan that runs again gets: the copy shares the first plan's scans,
        // build sides and dynamic filters otherwise.
        let spilling = reset_plan_states(spilling).unwrap();
        let shown = displayable(spilling.as_ref()).indent(true).to_string();
        assert!(shown.contains("DynamicFilter"), "{shown}");
        for plan in [plan, spilling] {
            let batches = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                datafusion::physical_plan::collect(plan, session.task_ctx()),
            )
            .await
            .unwrap()
            .unwrap();
            let count: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(count, expected);
        }
    }
}
