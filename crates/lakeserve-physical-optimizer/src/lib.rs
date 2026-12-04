//! The physical optimizer rules of a session: [`get_physical_optimizers`] lists DataFusion's rules
//! with Lakeserve's among them, such as the join reorder on estimated or observed cardinalities,
//! semi-join pushdown, empty-input propagation and the partitioning of scans and aggregates.

use std::sync::Arc;

use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::aggregate_statistics::AggregateStatistics;
use datafusion::physical_optimizer::combine_partial_final_agg::CombinePartialFinalAggregate;
use datafusion::physical_optimizer::eliminate_constant_join::EliminateConstantJoin;
use datafusion::physical_optimizer::ensure_coop::EnsureCooperative;
use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
use datafusion::physical_optimizer::hash_join_buffering::HashJoinBuffering;
use datafusion::physical_optimizer::join_selection::JoinSelection;
use datafusion::physical_optimizer::limit_pushdown::LimitPushdown;
use datafusion::physical_optimizer::limit_pushdown_past_window::LimitPushPastWindows;
use datafusion::physical_optimizer::limited_distinct_aggregation::LimitedDistinctAggregation;
use datafusion::physical_optimizer::output_requirements::OutputRequirements;
use datafusion::physical_optimizer::pushdown_sort::PushdownSort;
use datafusion::physical_optimizer::topk_aggregation::TopKAggregation;
use datafusion::physical_optimizer::topk_repartition::TopKRepartition;
use datafusion::physical_optimizer::update_aggr_exprs::OptimizeAggregateOrder;
use datafusion::physical_optimizer::window_topn::WindowTopN;
use lakeserve_common_datafusion::history::CardinalityHistory;

use crate::barrier::EnforceBarrierPartitioning;
use crate::collect_left::RewriteCollectLeftHashJoin;
use crate::empty_inputs::PropagateEmptyInputs;
use crate::explicit_repartition::RewriteExplicitRepartition;
use crate::filter_pushdown::PostFilterPushdown;
use crate::input_file_name::{
    PushDownInputFileMetadata, PushDownStreamedJoinInputFileMetadata,
    RewriteInputFileMetadataFallback, WrapInputFileMetadataSource,
};
use crate::join_reorder::JoinReorder;
pub use crate::join_reorder::{JoinReorderOptions, reduce_join_groups};
use crate::narrow_partitioning::NarrowAggregatePartitioning;
use crate::offset::OffsetSafeRequirements;
use crate::projection_pushdown::ContextSafeProjectionPushdown;
use crate::select_semi_join_build_side::SelectSemiJoinBuildSide;
pub use crate::statistics::{statistics_registry, statistics_registry_with_history};

mod barrier;
mod collect_left;
mod correlation_cast;
mod empty_inputs;
mod explicit_repartition;
mod filter_pushdown;
mod input_file_name;
mod join_reorder;
mod mixed_numeric;
mod narrow_partitioning;
mod offset;
mod projection_pushdown;
mod scan_partitions;
mod select_semi_join_build_side;
mod semi_join_pushdown;
pub mod statistics;

#[derive(Debug, Clone, Default)]
pub struct PhysicalOptimizerOptions {
    pub enable_join_reorder: bool,
    pub join_reorder: JoinReorderOptions,
    /// Rules that run once sorts and limits are in place, before the filter pushdown that
    /// hands scans the dynamic filters of the operators above them.
    pub before_filter_pushdown: Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>,
    /// Rules that run once joins have their modes, before the enforcement of distribution and
    /// sorting: they choose how scans partition their output.
    pub before_requirements: Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>,
    /// The rows that earlier queries observed of scans and joins, which the join reorder takes
    /// in place of its estimates, if the server keeps them.
    pub history: Option<Arc<CardinalityHistory>>,
}

pub fn get_physical_optimizers(
    options: PhysicalOptimizerOptions,
) -> Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>> {
    let mut rules: Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>> = vec![
        Arc::new(OutputRequirements::new_add_mode()),
        // First of all: what the rules after it estimate, reorder, choose modes for and
        // distribute over workers is what the plan returns once the scans that planning found
        // empty are, and not the joins and aggregations over them that return no rows. Nothing
        // after it plans another empty scan, and it runs before anything links operators across
        // the plan or enforces what an operator needs of its inputs.
        Arc::new(PropagateEmptyInputs),
        Arc::new(statistics::EstimateScalarSubqueries),
        Arc::new(semi_join_pushdown::PushDownSemiJoins),
        // FIXME: DataFusion's CAST statistics can retain invalid exact bounds/null
        // counts. Fix their propagation for non-order-preserving and fallible casts.
        Arc::new(AggregateStatistics::new()),
        // After AggregateStatistics, which can fold a scalar subquery into a row of literals, so
        // that a join against such a row becomes a filter that keeps the other input's order.
        Arc::new(EliminateConstantJoin::new()),
    ];
    if options.enable_join_reorder {
        rules.push(Arc::new(JoinReorder::new(JoinReorderOptions {
            // The join reorder plans with the history only if it is asked to.
            history: options
                .history
                .clone()
                .filter(|history| history.options().join_reorder),
            ..options.join_reorder
        })));
    }
    rules.push(Arc::new(JoinSelection::new()));
    rules.push(Arc::new(SelectSemiJoinBuildSide));
    rules.push(Arc::new(LimitedDistinctAggregation::new()));
    rules.push(Arc::new(correlation_cast::OptimizeCorrelationCasts));
    rules.push(Arc::new(FilterPushdown::new()));
    // WindowTopN checks DataFusion's `enable_window_topn`, which defaults to false because
    // PartitionedTopKExec can regress memory and runtime for high-cardinality partition keys.
    // Revisit the opt-in default when that trade-off is addressed.
    rules.push(Arc::new(WindowTopN::new()));
    rules.push(Arc::new(WrapInputFileMetadataSource::new()));
    rules.push(Arc::new(PushDownInputFileMetadata::new()));
    rules.extend(options.before_requirements);
    rules.push(Arc::new(OffsetSafeRequirements));
    rules.push(Arc::new(NarrowAggregatePartitioning));
    rules.push(Arc::new(scan_partitions::OptimizeScanPartitions));
    rules.push(Arc::new(CombinePartialFinalAggregate::new()));
    rules.push(Arc::new(OptimizeAggregateOrder::new()));
    rules.push(Arc::new(ContextSafeProjectionPushdown::new()));
    rules.push(Arc::new(OutputRequirements::new_remove_mode()));
    rules.push(Arc::new(TopKAggregation::new()));
    rules.push(Arc::new(LimitPushPastWindows::new()));
    rules.push(Arc::new(HashJoinBuffering::new()));
    rules.push(Arc::new(LimitPushdown::new()));
    rules.push(Arc::new(TopKRepartition::new()));
    rules.push(Arc::new(ContextSafeProjectionPushdown::new()));
    rules.push(Arc::new(PushdownSort::new()));
    rules.extend(options.before_filter_pushdown);
    rules.push(Arc::new(EnsureCooperative::new()));
    rules.push(Arc::new(PostFilterPushdown));
    rules.push(Arc::new(PushDownStreamedJoinInputFileMetadata));
    rules.push(Arc::new(RewriteInputFileMetadataFallback::new()));
    rules.push(Arc::new(RewriteExplicitRepartition::new()));
    rules.push(Arc::new(RewriteCollectLeftHashJoin::new()));
    rules.push(Arc::new(EnforceBarrierPartitioning::new()));
    // The physical planner checks the final plan's requirements after the rules.

    rules
}

#[cfg(test)]
mod tests {
    use datafusion::physical_optimizer::optimizer::PhysicalOptimizer;

    use super::*;

    #[test]
    fn test_optimizer_rules() -> datafusion::common::Result<()> {
        let datafusion_optimizers = PhysicalOptimizer::default().rules;

        let datafusion_optimizer_names: Vec<&str> =
            datafusion_optimizers.iter().map(|opt| opt.name()).collect();
        // `JoinReorder` and `JoinSelection` estimate cardinality from the `FilterExec` above
        // a scan, which `FilterPushdown` removes when the source applies the predicate exactly
        // (e.g. Parquet with `pushdown_filters`). Enabling join reorder must not move it earlier.
        for enable_join_reorder in [false, true] {
            let optimizers = get_physical_optimizers(PhysicalOptimizerOptions {
                enable_join_reorder,
                ..Default::default()
            });
            let names: Vec<_> = optimizers.iter().map(|rule| rule.name()).collect();
            assert!(names.windows(3).any(|rules| rules
                == [
                    PostFilterPushdown.name(),
                    PushDownStreamedJoinInputFileMetadata.name(),
                    RewriteInputFileMetadataFallback::new().name(),
                ]));
            let actual_datafusion_optimizer_names: Vec<&str> = optimizers
                .iter()
                .map(|opt| opt.name())
                .filter(|name| datafusion_optimizer_names.contains(name))
                .collect();
            assert_eq!(
                datafusion_optimizer_names, actual_datafusion_optimizer_names,
                "the custom physical optimizer rules should include all the default DataFusion optimizer rules in the same order (enable_join_reorder = {enable_join_reorder})"
            );
        }

        Ok(())
    }

    #[test]
    fn empty_inputs_are_propagated_before_joins_are_ordered_and_requirements_enforced() {
        for enable_join_reorder in [false, true] {
            let optimizers = get_physical_optimizers(PhysicalOptimizerOptions {
                enable_join_reorder,
                ..Default::default()
            });
            let names: Vec<_> = optimizers.iter().map(|rule| rule.name()).collect();
            let position = |name: &str| names.iter().position(|rule| *rule == name);
            let propagated = position(PropagateEmptyInputs.name());
            assert_eq!(propagated, Some(1), "{names:?}");
            for later in [
                AggregateStatistics::new().name(),
                JoinSelection::new().name(),
                JoinReorder::new(JoinReorderOptions::default()).name(),
                OffsetSafeRequirements.name(),
                PostFilterPushdown.name(),
            ] {
                if let Some(later) = position(later) {
                    assert!(propagated < Some(later), "{names:?}");
                }
            }
        }
    }
}
