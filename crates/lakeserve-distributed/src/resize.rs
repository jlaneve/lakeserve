//! A query planned for the workers' cores that runs whole on the coordinator, sized for its cores.
//!
//! A query is planned in the partitions of the processes that run its operators: a worker's
//! cores where a coordinator has workers. One that the workers cannot take runs whole on the
//! coordinator, which may have far fewer cores, or more: its repartitions then repartition into
//! the coordinator's partitions instead, as it would have been planned without workers.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{
    Distribution, ExecutionPlan, ExecutionPlanProperties, Partitioning,
};

use crate::planner::{Effects, effects};

/// `plan`, planned in `planned` partitions, with its repartitions into that many repartitioning
/// into `partitions` instead, the options of the process that runs it being `config`.
///
/// `plan` stays as it is if it has effects, whose writers the plan sizes for its output files,
/// or if it would no longer give each operator the distribution it requires, as when only one
/// side of a partitioned join is repartitioned while the other keeps its scan's partitions.
pub(crate) fn sized_for(
    plan: Arc<dyn ExecutionPlan>,
    planned: usize,
    partitions: usize,
    config: &ConfigOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    if planned == partitions || partitions == 0 || effects(&plan)? != Effects::None {
        return Ok(plan);
    }
    let resized = Arc::clone(&plan).transform_up(|node| resized(node, planned, partitions));
    let resized = match resized {
        Ok(resized) if resized.transformed => resized.data,
        Ok(_) => return Ok(plan),
        Err(e) => {
            log::debug!("running the plan in the partitions it was planned in: {e}");
            return Ok(plan);
        }
    };
    if hash_inputs_differ(&resized)? {
        return Ok(plan);
    }
    match check_plan_tree_sanity(&resized, &config.optimizer) {
        Ok(_) => Ok(resized),
        Err(e) => {
            log::debug!("running the plan in the partitions it was planned in: {e}");
            Ok(plan)
        }
    }
}

/// `node` repartitioning into `partitions` if it is a hash or round-robin repartition into
/// `planned`.
fn resized(
    node: Arc<dyn ExecutionPlan>,
    planned: usize,
    partitions: usize,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(repartition) = node.downcast_ref::<RepartitionExec>() else {
        return Ok(Transformed::no(node));
    };
    let partitioning = match repartition.partitioning() {
        Partitioning::Hash(exprs, count) if *count == planned => {
            Partitioning::Hash(exprs.clone(), partitions)
        }
        Partitioning::RoundRobinBatch(count) if *count == planned => {
            Partitioning::RoundRobinBatch(partitions)
        }
        _ => return Ok(Transformed::no(node)),
    };
    let mut resized = RepartitionExec::try_new(Arc::clone(repartition.input()), partitioning)?;
    if repartition.preserve_order() {
        resized = resized.with_preserve_order();
    }
    Ok(Transformed::yes(Arc::new(resized)))
}

/// Whether an operator that requires several inputs hashed alike, such as a partitioned join,
/// reads them in different numbers of partitions.
fn hash_inputs_differ(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|node| {
        let required = node.input_distribution_requirements();
        let mut counts = node
            .children()
            .into_iter()
            .enumerate()
            .filter(|(index, _)| {
                matches!(
                    required.child_distribution(*index),
                    Some(Distribution::KeyPartitioned(_))
                )
            })
            .map(|(_, child)| child.output_partitioning().partition_count());
        let first = counts.next();
        Ok(counts.any(|count| Some(count) != first))
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::JoinType;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::PartitionMode;
    use datafusion::prelude::SessionContext;

    use super::*;
    use crate::test::hash_join;

    /// A source of `partitions` partitions of ten rows of the column `name`, from 0 on.
    fn input(name: &str, partitions: usize) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int64, false)]));
        let batches = (0..partitions as i64)
            .map(|p| {
                let values = (0..10).map(|v| v * partitions as i64 + p);
                let column = Arc::new(Int64Array::from_iter_values(values));
                vec![RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap()]
            })
            .collect::<Vec<_>>();
        MemorySourceConfig::try_new_exec(&batches, schema, None).unwrap()
    }

    fn hashed(plan: Arc<dyn ExecutionPlan>, partitions: usize) -> Arc<dyn ExecutionPlan> {
        let key = Arc::new(Column::new(plan.schema().field(0).name(), 0));
        let partitioning = Partitioning::Hash(vec![key], partitions);
        Arc::new(RepartitionExec::try_new(plan, partitioning).unwrap())
    }

    fn join(left: Arc<dyn ExecutionPlan>, right: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        hash_join(left, right, JoinType::Inner, PartitionMode::Partitioned)
            .build_exec()
            .unwrap()
    }

    /// The partitions of the plan's repartitions, from the top down.
    fn counts(plan: &Arc<dyn ExecutionPlan>) -> Vec<usize> {
        let mut counts = vec![];
        plan.apply(|node| {
            if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
                counts.push(repartition.partitioning().partition_count());
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        counts
    }

    async fn rows(plan: Arc<dyn ExecutionPlan>) -> usize {
        let plan = Arc::new(CoalescePartitionsExec::new(plan));
        let batches = collect(plan, SessionContext::new().task_ctx())
            .await
            .unwrap();
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    #[tokio::test]
    async fn a_join_planned_for_workers_runs_in_the_partitions_of_the_coordinator() {
        let config = ConfigOptions::default();
        let plan = join(hashed(input("a", 3), 32), hashed(input("b", 2), 32));
        let resized = sized_for(Arc::clone(&plan), 32, 4, &config).unwrap();
        assert_eq!(counts(&resized), [4, 4]);
        assert_eq!(resized.output_partitioning().partition_count(), 4);
        assert_eq!(rows(resized).await, rows(plan).await);
        // A coordinator with more cores than its workers runs it in more.
        let plan = join(hashed(input("a", 3), 4), hashed(input("b", 2), 4));
        assert_eq!(counts(&sized_for(plan, 4, 32, &config).unwrap()), [32, 32]);
    }

    #[test]
    fn repartitions_into_other_counts_keep_them() {
        let round_robin =
            RepartitionExec::try_new(input("a", 1), Partitioning::RoundRobinBatch(32));
        let plan = hashed(Arc::new(round_robin.unwrap()), 7);
        let resized = sized_for(plan, 32, 4, &ConfigOptions::default()).unwrap();
        assert_eq!(counts(&resized), [7, 4]);
    }

    #[test]
    fn a_join_with_a_side_of_other_partitions_stays_as_planned() {
        // The probe side keeps the partitions it has, as a bucketed scan's.
        let plan = join(hashed(input("a", 3), 32), hashed(input("b", 2), 7));
        let kept = sized_for(Arc::clone(&plan), 32, 4, &ConfigOptions::default()).unwrap();
        assert!(Arc::ptr_eq(&kept, &plan));
    }

    #[test]
    fn plans_in_the_partitions_of_this_process_stay() {
        let plan = join(hashed(input("a", 3), 4), hashed(input("b", 2), 4));
        let kept = sized_for(Arc::clone(&plan), 4, 4, &ConfigOptions::default()).unwrap();
        assert!(Arc::ptr_eq(&kept, &plan));
    }
}
