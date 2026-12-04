//! The input orderings that a planned stage's operators require, which rewrites after planning
//! may lose: a hash join that spills ([`spilling_joins`]) gives the rows of its spilled groups
//! last, so a window or a sort-preserving merge planned on the order of the join's probe side
//! would read unsorted rows. `spilling_joins` gives such joins no spill level; this restores the
//! orderings that any rewrite after planning breaks.
//!
//! [`spilling_joins`]: crate::spilling::spilling_joins

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::physical_optimizer::utils::add_sort_above_with_distribution;
use datafusion::physical_plan::tree_node::PlanContext;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, replace_children_if_necessary,
};

/// `plan` with a sort below each operator whose input no longer has the ordering the operator
/// requires, as sorting planned it: by the requirement, keeping the input's partitions. Sorts
/// spill, so a stage that lost an ordering stays within its memory. A plan whose requirements
/// hold is returned as it is.
pub(crate) fn restore_orderings(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let distributions = node.input_distribution_requirements();
        let mut sorted = false;
        let children = node
            .children()
            .into_iter()
            .zip(node.required_input_ordering())
            .zip(distributions.per_child_distributions())
            .map(|((child, requirement), distribution)| {
                let Some(requirement) = requirement else {
                    return Ok(Arc::clone(child));
                };
                let (alternatives, soft) = requirement.into_alternatives();
                let properties = child.equivalence_properties();
                if soft {
                    return Ok(Arc::clone(child));
                }
                for alternative in &alternatives {
                    if properties.ordering_satisfy_requirement(alternative.clone())? {
                        return Ok(Arc::clone(child));
                    }
                }
                let Some(requirement) = alternatives.into_iter().next() else {
                    return Ok(Arc::clone(child));
                };
                log::debug!(
                    "{} reads {} sorted again: a rewrite after planning lost its ordering",
                    node.name(),
                    child.name()
                );
                sorted = true;
                let child = PlanContext::<()>::new_default(Arc::clone(child));
                Ok(add_sort_above_with_distribution(child, requirement, None, distribution).plan)
            })
            .collect::<Result<Vec<_>>>()?;
        if !sorted {
            return Ok(Transformed::no(node));
        }
        Ok(Transformed::yes(replace_children_if_necessary(
            node, children,
        )?))
    })
    .map(|t| t.data)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{Int64Array, RecordBatch};
    use datafusion::arrow::compute::concat_batches;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::JoinType;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::datasource::MemTable;
    use datafusion::functions_window::expr_fn::row_number;
    use datafusion::logical_expr::ExprFunctionExt;
    use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::HashJoinExec;
    use datafusion::prelude::{DataFrame, SessionConfig, SessionContext, col};

    use super::*;
    use crate::spilling::{OrderedJoinBudget, spilling_joins};

    /// A session with four partitions whose hash joins are partitioned whatever their size.
    fn session() -> Session {
        let mut config = SessionConfig::new().with_target_partitions(4);
        let options = config.options_mut();
        options.optimizer.hash_join_single_partition_threshold = 0;
        options.optimizer.hash_join_single_partition_threshold_rows = 0;
        let ctx = SessionContext::new_with_config(config);
        let events = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("seq", DataType::Int64, false),
        ]));
        // 2,000 events of 200 keys in four partitions, out of order; 100 of the keys match.
        let partitions = (0..4)
            .map(|part| {
                let mut rows = (part..2_000).step_by(4).collect::<Vec<i64>>();
                rows.reverse();
                let batch = RecordBatch::try_new(
                    Arc::clone(&events),
                    vec![
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r % 200))),
                        Arc::new(Int64Array::from(rows)),
                    ],
                )
                .unwrap();
                vec![batch]
            })
            .collect::<Vec<_>>();
        let events = MemTable::try_new(Arc::clone(&events), partitions).unwrap();
        let keys = Arc::new(Schema::new(vec![Field::new("key", DataType::Int64, false)]));
        let partitions = (0..4)
            .map(|part| {
                let rows = (part..100).step_by(4).map(|k| k * 2).collect::<Vec<i64>>();
                vec![
                    RecordBatch::try_new(Arc::clone(&keys), vec![Arc::new(Int64Array::from(rows))])
                        .unwrap(),
                ]
            })
            .collect::<Vec<_>>();
        let keys = MemTable::try_new(keys, partitions).unwrap();
        Session {
            ctx,
            events: Arc::new(events),
            keys: Arc::new(keys),
        }
    }

    struct Session {
        ctx: SessionContext,
        events: Arc<MemTable>,
        keys: Arc<MemTable>,
    }

    /// `events LEFT SEMI JOIN keys ON key = k`.
    fn semi_join(session: &Session) -> DataFrame {
        let keys = session.ctx.read_table(session.keys.clone()).unwrap();
        session
            .ctx
            .read_table(session.events.clone())
            .unwrap()
            .join(keys, JoinType::LeftSemi, &["k"], &["key"], None)
            .unwrap()
    }

    fn count<T: ExecutionPlan>(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let mut found = 0;
        plan.apply(|node| {
            found += usize::from(node.downcast_ref::<T>().is_some());
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        found
    }

    fn sane(ctx: &SessionContext, plan: &Arc<dyn ExecutionPlan>) -> bool {
        let state = ctx.state();
        check_plan_tree_sanity(plan, &state.config_options().optimizer).is_ok()
    }

    /// A window planned on the order of a partitioned join's probe side, as workers run it.
    #[tokio::test]
    async fn a_window_over_a_join_reads_its_rows_in_order() {
        let session = session();
        let ctx = &session.ctx;
        // SELECT k, seq, ROW_NUMBER() OVER (PARTITION BY k ORDER BY seq) AS rn
        // FROM events LEFT SEMI JOIN keys ON key = k
        let rn = row_number()
            .partition_by(vec![col("k")])
            .order_by(vec![col("seq").sort(true, false)])
            .build()
            .unwrap()
            .alias("rn");
        let plan = semi_join(&session)
            .window(vec![rn])
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert_eq!(
            count::<HashJoinExec>(&plan),
            1,
            "a partitioned join, as reported"
        );
        // The window relies on the join's order, which a join that spills does not keep: the
        // join gets no spill level, and the plan keeps its orderings.
        let spilling = spilling_joins(Arc::clone(&plan), None).unwrap();
        assert!(sane(ctx, &spilling));
        let restored = restore_orderings(Arc::clone(&spilling)).unwrap();
        assert!(Arc::ptr_eq(&spilling, &restored));
        let too_small = OrderedJoinBudget {
            pool: 1,
            merge_per_partition: 1,
        };
        let guarded = spilling_joins(Arc::clone(&plan), Some(too_small)).unwrap();
        assert!(sane(ctx, &guarded));
        let spilling = spilling_joins(
            Arc::clone(&plan),
            Some(OrderedJoinBudget {
                pool: 1,
                merge_per_partition: 0,
            }),
        )
        .unwrap();
        let repaired = restore_orderings(Arc::clone(&spilling)).unwrap();
        assert!(!Arc::ptr_eq(&spilling, &repaired));
        assert!(sane(ctx, &repaired));
        let batches = collect(repaired, ctx.task_ctx()).await.unwrap();
        let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(rows.num_rows(), 1_000);
        let column = |i: usize| {
            rows.column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        let (k, seq) = (column(0), column(1));
        let rn = rows
            .column(2)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::UInt64Array>()
            .unwrap();
        for row in 0..rows.num_rows() {
            // Key k's events are k, k + 200, ...: the n-th has rank n.
            let expected = (seq[row] - k[row]) / 200 + 1;
            assert_eq!(
                rn.value(row) as i64,
                expected,
                "k {} seq {}",
                k[row],
                seq[row]
            );
        }
    }

    #[tokio::test]
    async fn a_plan_whose_orderings_hold_is_left_alone() {
        let session = session();
        let plan = semi_join(&session).create_physical_plan().await.unwrap();
        let spilling = spilling_joins(plan, None).unwrap();
        let restored = restore_orderings(Arc::clone(&spilling)).unwrap();
        assert!(Arc::ptr_eq(&spilling, &restored));
    }

    /// Any operator that requires an ordering, here a merge of sorted partitions.
    #[tokio::test]
    async fn a_merge_over_a_join_that_spills_merges_sorted_partitions() {
        let session = session();
        let ctx = &session.ctx;
        let plan = semi_join(&session)
            .sort(vec![
                col("k").sort(true, false),
                col("seq").sort(true, false),
            ])
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let spilling = spilling_joins(plan, None).unwrap();
        let restored = restore_orderings(spilling).unwrap();
        assert!(sane(ctx, &restored));
        let batches = collect(restored, ctx.task_ctx()).await.unwrap();
        let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(rows.num_rows(), 1_000);
        let k = rows
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let seq = rows
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for row in 1..rows.num_rows() {
            let (a, b) = (
                (k.value(row - 1), seq.value(row - 1)),
                (k.value(row), seq.value(row)),
            );
            assert!(a <= b, "{a:?} before {b:?}");
        }
    }
}
