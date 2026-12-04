//! Cardinality estimates through DataFusion's statistics registry.

use std::borrow::Cow;
use std::sync::Arc;

use datafusion::common::{Result, Statistics};
use datafusion::physical_optimizer::PhysicalOptimizerContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::operator_statistics::{
    ExtendedStatistics, StatisticsProvider, StatisticsRegistry, StatisticsResult,
};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs, StatisticsContext};
use lakeserve_common_datafusion::history::CardinalityHistory;
use lakeserve_common_datafusion::statistics::planning_statistics_registry;

pub use self::expression::{ExpressionStatisticsProvider, GroupStatisticsProvider};
pub use self::filter::{
    ConjunctStatisticsProvider, FilterStatisticsProvider, ScanStatisticsProvider,
};
pub use self::history::HistoryStatisticsProvider;
pub use self::join::EquiJoinStatisticsProvider;
pub use self::subquery::EstimateScalarSubqueries;

mod aggregate;
pub(crate) mod column_groups;
mod comparison;
mod domain;
mod expression;
mod filter;
mod history;
mod join;
mod pattern;
mod subquery;
mod values;

/// The statistics registry of Lakeserve sessions: estimates of filter conjuncts that DataFusion
/// cannot estimate, in filters and in the filters of scans, of equi-joins, and of the distinct
/// values of computed columns and groups of computed keys, DataFusion's filter estimate, and each other operator's own
/// estimate from the registry's statistics of its inputs.
pub fn statistics_registry() -> StatisticsRegistry {
    StatisticsRegistry::with_providers(estimating_providers())
}

/// The statistics registry of Lakeserve sessions that keep a history of row counts: the rows
/// that earlier queries observed of scans and inner joins first, and the estimates of
/// [`statistics_registry`] for the rest.
pub fn statistics_registry_with_history(
    history: Option<Arc<CardinalityHistory>>,
) -> StatisticsRegistry {
    match history {
        Some(history) => StatisticsRegistry::with_providers(vec![Arc::new(
            HistoryStatisticsProvider::new(history, estimating_providers()),
        )]),
        None => statistics_registry(),
    }
}

fn estimating_providers() -> Vec<Arc<dyn StatisticsProvider>> {
    vec![
        Arc::new(ConjunctStatisticsProvider),
        Arc::new(ScanStatisticsProvider),
        Arc::new(FilterStatisticsProvider),
        Arc::new(EquiJoinStatisticsProvider),
        Arc::new(ExpressionStatisticsProvider),
        Arc::new(GroupStatisticsProvider),
        Arc::new(InputStatisticsProvider),
    ]
}

/// The statistics the optimizer rules of a session estimate with: the session's registry when
/// `datafusion.optimizer.use_statistics_registry` is set, as DataFusion's join selection uses
/// it, and each operator's own estimate otherwise.
pub(crate) struct SessionStatistics<'a> {
    registry: Option<Cow<'a, StatisticsRegistry>>,
}

impl SessionStatistics<'_> {
    pub(crate) fn registry(&self) -> Option<&StatisticsRegistry> {
        self.registry.as_deref()
    }

    pub(crate) fn compute(&self, plan: &dyn ExecutionPlan) -> Result<Arc<Statistics>> {
        match &self.registry {
            Some(registry) => StatisticsContext::new_with_registry(registry.clone().into_owned())
                .compute(plan, &StatisticsArgs::new()),
            None => StatisticsContext::new().compute(plan, &StatisticsArgs::new()),
        }
    }
}

pub(crate) fn session_statistics(context: &dyn PhysicalOptimizerContext) -> SessionStatistics<'_> {
    let registry = match planning_statistics_registry(context) {
        Some(registry) => Some(Cow::Borrowed(registry)),
        None if context.config_options().optimizer.use_statistics_registry => {
            Some(Cow::Owned(statistics_registry()))
        }
        None => None,
    };
    SessionStatistics { registry }
}

/// An operator's own estimate from the registry's statistics of its inputs, so that operators
/// without a provider of their own build on the providers' estimates below them.
#[derive(Debug, Default)]
pub struct InputStatisticsProvider;

impl StatisticsProvider for InputStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let inputs = plan
            .children()
            .into_iter()
            .zip(plan.child_stats_requests(None))
            .zip(child_stats)
            .map(|((child, request), statistics)| match request {
                ChildStats::At(None) => Ok(Arc::clone(statistics.base_arc())),
                ChildStats::At(partition) => StatisticsContext::new().compute(
                    child.as_ref(),
                    &StatisticsArgs::new().with_partition(partition),
                ),
                ChildStats::Skip => Ok(Arc::new(Statistics::new_unknown(&child.schema()))),
            })
            .collect::<Result<Vec<_>>>()?;
        let statistics = plan.statistics_from_inputs(&inputs, &StatisticsArgs::new())?;
        Ok(StatisticsResult::Computed(ExtendedStatistics::new_arc(
            statistics,
        )))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{ColumnStatistics, ScalarValue, Statistics};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::test::exec::StatisticsExec;

    /// A table of `rows` rows whose integer columns `{name}0`, `{name}1`... have the given
    /// distinct counts, each ranging from 1 to its distinct count.
    pub(crate) fn table(name: &str, rows: usize, distinct: &[usize]) -> Arc<dyn ExecutionPlan> {
        let fields = (0..distinct.len())
            .map(|index| Field::new(format!("{name}{index}"), DataType::Int64, false))
            .collect::<Vec<_>>();
        let statistics = Statistics {
            num_rows: Precision::Exact(rows),
            total_byte_size: Precision::Exact(rows * 8 * distinct.len()),
            column_statistics: distinct
                .iter()
                .map(|&distinct| ColumnStatistics {
                    distinct_count: Precision::Inexact(distinct),
                    null_count: Precision::Exact(0),
                    min_value: Precision::Exact(ScalarValue::Int64(Some(1))),
                    max_value: Precision::Exact(ScalarValue::Int64(Some(distinct as i64))),
                    byte_size: Precision::Exact(rows * 8),
                    ..ColumnStatistics::new_unknown()
                })
                .collect(),
        };
        Arc::new(StatisticsExec::new(statistics, Schema::new(fields)))
    }
}
