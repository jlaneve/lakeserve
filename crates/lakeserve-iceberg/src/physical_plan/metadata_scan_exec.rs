use std::sync::Arc;

use datafusion::common::stats::{ColumnStatistics, Statistics};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, internal_err};
use datafusion::config::ConfigOptions;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, LimitBehavior, PlanProperties,
    replace_children_if_necessary,
};

/// Rows synthesized from Iceberg metadata, with conservative physical column statistics.
#[derive(Debug, Clone)]
pub struct IcebergMetadataScanExec {
    input: Arc<dyn ExecutionPlan>,
    /// The same rows, each held once per partition: the partitions of `input` and their
    /// orderings, for an operator above that only needs the values that occur.
    distinct: Option<Arc<dyn ExecutionPlan>>,
}

impl IcebergMetadataScanExec {
    pub fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            distinct: None,
        }
    }

    pub fn with_distinct(mut self, distinct: Arc<dyn ExecutionPlan>) -> Self {
        self.distinct = Some(distinct);
        self
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// The scan of the values its rows hold, without their repetitions, if it knows them.
    pub fn distinct_rows(&self) -> Option<Arc<dyn ExecutionPlan>> {
        let distinct = self.distinct.as_ref()?;
        Some(Arc::new(Self::new(Arc::clone(distinct))))
    }
}

/// Hands an aggregate that only groups rows the distinct rows of the metadata scans below it:
/// a scan that answers `SELECT DISTINCT` of partition values from file metadata would otherwise
/// generate every row of every file only for the aggregate to drop all but one of each value.
#[derive(Debug)]
pub struct DistinctMetadataRows;

impl PhysicalOptimizerRule for DistinctMetadataRows {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let Some(aggregate) = plan.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(plan));
            };
            if !aggregate.aggr_expr().is_empty() {
                return Ok(Transformed::no(plan));
            }
            let Some(input) = distinct_input(aggregate.input())? else {
                return Ok(Transformed::no(plan));
            };
            replace_children_if_necessary(plan, vec![input]).map(Transformed::yes)
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "DistinctMetadataRows"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// `plan` over the distinct rows of the metadata scan it reads, if it reads one only through
/// operators that treat each row alike, whatever repeats it.
fn distinct_input(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if let Some(scan) = plan.downcast_ref::<IcebergMetadataScanExec>() {
        return Ok(scan.distinct_rows());
    }
    let row_wise = plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<RepartitionExec>()
        || plan.is::<CoalescePartitionsExec>();
    if !row_wise || plan.fetch().is_some() {
        return Ok(None);
    }
    let mut volatile = false;
    plan.apply_expressions(&mut |expr| {
        volatile |= is_volatile(expr);
        Ok(TreeNodeRecursion::Continue)
    })?;
    let [child] = plan.children()[..] else {
        return Ok(None);
    };
    if volatile {
        return Ok(None);
    }
    let Some(child) = distinct_input(child)? else {
        return Ok(None);
    };
    replace_children_if_necessary(Arc::clone(plan), vec![child]).map(Some)
}

impl DisplayAs for IcebergMetadataScanExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

impl ExecutionPlan for IcebergMetadataScanExec {
    fn name(&self) -> &'static str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn limit_behavior(&self) -> LimitBehavior {
        LimitBehavior::CopyToChildren
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [_; 1] = children.try_into().map_err(|_| {
            datafusion::common::internal_datafusion_err!(
                "IcebergMetadataScanExec requires exactly one child"
            )
        })?;
        // Distinct rows of another input would not be those of this one.
        if Arc::ptr_eq(&input, &self.input) {
            return Ok(self);
        }
        Ok(Arc::new(Self::new(input)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let [statistics] = input_stats else {
            return internal_err!("IcebergMetadataScanExec requires statistics from one child");
        };
        let mut statistics = statistics.as_ref().clone();
        // Literal projections regenerate exact column statistics. Keep these local to the
        // metadata scan so unsafe CASTs above it cannot be folded by AggregateStatistics.
        statistics.column_statistics = statistics
            .column_statistics
            .into_iter()
            .map(ColumnStatistics::to_inexact)
            .collect();
        Ok(Arc::new(statistics))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.input.execute(partition, context)
    }
}
