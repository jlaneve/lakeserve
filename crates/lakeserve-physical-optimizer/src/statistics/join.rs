use std::sync::Arc;

use datafusion::common::stats::Precision;
use datafusion::common::{ColumnStatistics, JoinType, NullEquality, Result, Statistics};
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::physical_expr::PhysicalExprRef;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::joins::{HashJoinExec, SortMergeJoinExec};
use datafusion::physical_plan::operator_statistics::{
    ExtendedStatistics, StatisticsProvider, StatisticsResult,
};
use lakeserve_common_datafusion::scan::ColumnGroupStatistics;

use super::column_groups::{GroupUse, TableColumns, leaf_group_statistics, table_column};
use super::domain::{ColumnDomain, Origin, base_column, column_domain, column_origins};

/// The fraction of its rows an anti join keeps at least when a key has no domain, as in Trino's
/// `SemiJoinStatsCalculator`: distinct counts of filtered inputs tell how many values the two
/// sides have, not how many of them match.
const MIN_ANTI_JOIN_SELECTIVITY: f64 = 0.5;

/// Estimates equi-joins from the domains of their keys. An inner join of `l` and `r` rows keeps
/// `l * r / d` rows, where `d` is the largest domain of the joined keys, as in PostgreSQL's
/// `eqjoinsel_inner` and DuckDB's join order optimizer. A semi join keeps the fraction of the
/// domain the other side's key values cover, as in PostgreSQL's `eqjoinsel_semi`. Keys without
/// a domain count their distinct values, as DataFusion's own estimate does, and then an anti
/// join keeps at least [`MIN_ANTI_JOIN_SELECTIVITY`] of its rows.
#[derive(Debug, Default)]
pub struct EquiJoinStatisticsProvider;

impl StatisticsProvider for EquiJoinStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let (on, join_type, null_equality, projection) =
            if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
                (
                    join.on(),
                    *join.join_type(),
                    join.null_equality(),
                    join.projection.as_deref(),
                )
            } else if let Some(join) = plan.downcast_ref::<SortMergeJoinExec>() {
                (join.on(), join.join_type(), join.null_equality(), None)
            } else {
                return Ok(StatisticsResult::Delegate);
            };
        let children = plan.children();
        let ([left, right], [left_input, right_input]) = (child_stats, children.as_slice()) else {
            return Ok(StatisticsResult::Delegate);
        };
        let (left, right) = (left.base(), right.base());
        let (Some(&left_rows), Some(&right_rows)) =
            (left.num_rows.get_value(), right.num_rows.get_value())
        else {
            return Ok(StatisticsResult::Delegate);
        };
        if on.is_empty() || matches!(join_type, JoinType::LeftMark | JoinType::RightMark) {
            return Ok(StatisticsResult::Delegate);
        }
        let keys = on
            .iter()
            .map(|(l, r)| {
                Ok((
                    JoinKey::try_new(left_input, left, left_rows, l)?,
                    JoinKey::try_new(right_input, right, right_rows, r)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let (rows, column_statistics) = match join_type {
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                let inner = inner_join_rows(left_rows, right_rows, &keys);
                let rows = match join_type {
                    JoinType::Left => inner.max(left_rows),
                    JoinType::Right => inner.max(right_rows),
                    JoinType::Full => inner.max(left_rows) + inner.max(right_rows) - inner,
                    _ => inner,
                };
                let left_padded = matches!(join_type, JoinType::Right | JoinType::Full);
                let right_padded = matches!(join_type, JoinType::Left | JoinType::Full);
                let columns = scale_columns(left, rows, left_padded)
                    .chain(scale_columns(right, rows, right_padded))
                    .collect::<Vec<_>>();
                (rows, columns)
            }
            _ => {
                let is_left = matches!(join_type, JoinType::LeftSemi | JoinType::LeftAnti);
                let is_anti = matches!(join_type, JoinType::LeftAnti | JoinType::RightAnti);
                let (outer, outer_rows, keys) = if is_left {
                    (left, left_rows, keys)
                } else {
                    let keys = keys.into_iter().map(|(l, r)| (r, l)).collect();
                    (right, right_rows, keys)
                };
                let semi = semi_join_rows(outer_rows, &keys, null_equality);
                let rows = if is_anti {
                    let has_domains = keys
                        .iter()
                        .all(|(outer, inner)| outer.domain.is_some() && inner.domain.is_some());
                    let floor = if has_domains {
                        0
                    } else {
                        (outer_rows as f64 * MIN_ANTI_JOIN_SELECTIVITY).ceil() as usize
                    };
                    (outer_rows - semi).max(floor)
                } else {
                    semi
                };
                let key_indices = keys
                    .iter()
                    .filter_map(|(key, _)| key.index)
                    .collect::<Vec<_>>();
                let columns = scale_columns(outer, rows, false)
                    .enumerate()
                    .map(|(index, mut column)| {
                        if key_indices.contains(&index) {
                            column.null_count = key_null_count(
                                &outer.column_statistics[index],
                                outer_rows,
                                rows,
                                is_anti,
                                null_equality,
                            );
                        }
                        column
                    })
                    .collect();
                (rows, columns)
            }
        };
        let statistics = Statistics {
            num_rows: Precision::Inexact(rows),
            total_byte_size: Precision::Absent,
            column_statistics,
        }
        .project(projection.as_ref());
        let statistics = Statistics {
            total_byte_size: total_byte_size(&statistics.column_statistics),
            ..statistics
        }
        .with_fetch(plan.fetch(), 0, 1)?;
        Ok(StatisticsResult::Computed(ExtendedStatistics::new(
            statistics,
        )))
    }
}

/// What one side of a join knows about one of its keys.
struct JoinKey {
    /// The key's column on its side, if the key is a column.
    index: Option<usize>,
    statistics: ColumnStatistics,
    /// The distinct values on this side.
    distinct: usize,
    domain: Option<ColumnDomain>,
    /// The leaves the key's values come from: see [`column_origins`]; none if unknown.
    origins: Vec<Origin>,
    /// The rows of this side.
    rows: usize,
    /// The table column the key reads, if its table's statistics count groups of its columns.
    table: Option<KeyTable>,
}

/// The table column that a key reads, of a scan with counts of groups of the table's columns.
struct KeyTable {
    leaf: Arc<dyn ExecutionPlan>,
    statistics: Arc<ColumnGroupStatistics>,
    column: String,
}

impl JoinKey {
    fn try_new(
        input: &Arc<dyn ExecutionPlan>,
        statistics: &Statistics,
        rows: usize,
        key: &PhysicalExprRef,
    ) -> Result<Self> {
        let index = key.downcast_ref::<Column>().map(Column::index);
        let (statistics, domain, origins) = match index {
            Some(index) => (
                statistics.column_statistics[index].clone(),
                column_domain(input, index)?,
                column_origins(input, index)?,
            ),
            None => (ColumnStatistics::new_unknown(), None, vec![]),
        };
        let table = index.and_then(|index| {
            let (leaf, index) = base_column(input, index)?;
            let (config, statistics) = leaf_group_statistics(leaf)?;
            Some(KeyTable {
                leaf: Arc::clone(leaf),
                statistics,
                column: table_column(config, index)?,
            })
        });
        Ok(Self {
            index,
            distinct: distinct_count(rows, &statistics),
            statistics,
            domain,
            origins,
            rows,
            table,
        })
    }

    /// Whether this key's values come from a relation that `other`'s come from too, or the
    /// relations of either are unknown.
    fn may_share_origin(&self, other: &Self) -> bool {
        self.origins.is_empty()
            || other.origins.is_empty()
            || self
                .origins
                .iter()
                .any(|a| other.origins.iter().any(|b| Arc::ptr_eq(&a.leaf, &b.leaf)))
    }

    /// The distinct values the key can hold.
    fn domain(&self) -> usize {
        self.domain.map_or(self.distinct, |domain| domain.distinct)
    }

    /// The rows the key's values were read from.
    fn domain_rows(&self) -> usize {
        self.domain.map_or(self.rows, |domain| domain.rows)
    }

    fn null_fraction(&self) -> f64 {
        match self.statistics.null_count.get_value() {
            Some(&nulls) if self.rows > 0 && nulls <= self.rows => nulls as f64 / self.rows as f64,
            _ => 0.0,
        }
    }

    /// Whether this key's values and `other`'s cannot meet, by their bounds.
    fn is_disjoint(&self, other: &Self) -> bool {
        let below = |a: &ColumnStatistics, b: &ColumnStatistics| {
            matches!(
                (a.max_value.get_value(), b.min_value.get_value()),
                (Some(max), Some(min)) if max < min
            )
        };
        below(&self.statistics, &other.statistics) || below(&other.statistics, &self.statistics)
    }
}

/// The distinct values of a column in `rows` rows, as DataFusion's join estimate counts them:
/// the distinct count, or else the non-null rows, at most the values between its bounds.
fn distinct_count(rows: usize, statistics: &ColumnStatistics) -> usize {
    if let Some(&distinct) = statistics.distinct_count.get_value() {
        return distinct.min(rows);
    }
    let non_null = rows.saturating_sub(*statistics.null_count.get_value().unwrap_or(&0));
    let range = match (
        statistics.min_value.get_value(),
        statistics.max_value.get_value(),
    ) {
        (Some(min), Some(max)) => Interval::try_new(min.clone(), max.clone())
            .ok()
            .and_then(|interval| interval.cardinality()),
        _ => None,
    };
    range.map_or(non_null, |range| non_null.min(range as usize))
}

fn inner_join_rows(left_rows: usize, right_rows: usize, keys: &[(JoinKey, JoinKey)]) -> usize {
    if left_rows == 0 || right_rows == 0 || keys.iter().any(|(l, r)| l.is_disjoint(r)) {
        return 0;
    }
    // Keys are taken as correlated when their values on both sides come from a shared relation
    // or they share a column, as `a = x AND a = y` when `x = y` already holds, and keys of
    // different groups as independent, as PostgreSQL multiplies the selectivities of join clauses
    // that are neither in one equivalence class nor related by extended statistics: their domains
    // multiply.
    let mut groups: Vec<Vec<&(JoinKey, JoinKey)>> = vec![];
    for key in keys {
        let (related, mut others): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|group| group.iter().any(|other| are_correlated(other, key)));
        let mut group = related.into_iter().flatten().collect::<Vec<_>>();
        group.push(key);
        others.push(group);
        groups = others;
    }
    let domain = groups.iter().fold(1usize, |domain, group| {
        domain.saturating_mul(correlated_domain(group))
    });
    let rows = left_rows as u128 * right_rows as u128 / domain.max(1) as u128;
    usize::try_from(rows).unwrap_or(usize::MAX)
}

/// Whether the values of two keys come from a shared relation on both sides, or the keys share a
/// column.
fn are_correlated((l1, r1): &(JoinKey, JoinKey), (l2, r2): &(JoinKey, JoinKey)) -> bool {
    let same_column = |a: &JoinKey, b: &JoinKey| a.index.is_some() && a.index == b.index;
    same_column(l1, l2)
        || same_column(r1, r2)
        || (l1.may_share_origin(l2) && r1.may_share_origin(r2))
}

/// The domain of correlated keys. As DataFusion does, take the most selective key, and as many
/// values as the keys can hold together on the side where they can hold fewer: those of the
/// combinations of a table's columns that its statistics count, or bound, if one side's keys are
/// columns of one table, and else the product of the keys' domains.
fn correlated_domain(keys: &[&(JoinKey, JoinKey)]) -> usize {
    let mut domain = keys
        .iter()
        .map(|(l, r)| l.domain().max(r.domain()))
        .max()
        .unwrap_or(1);
    if keys.len() > 1 {
        // A column that several keys share holds its values once.
        let composite = |side: &[&JoinKey]| {
            let mut columns = vec![];
            let (product, rows) = side.iter().fold((1usize, 0usize), |(product, rows), key| {
                if key.index.is_some() && columns.contains(&key.index) {
                    return (product, rows);
                }
                columns.push(key.index);
                (
                    product.saturating_mul(key.domain().max(1)),
                    rows.max(key.domain_rows()),
                )
            });
            let rows = rows.max(shared_rows(side));
            group_domain(side, rows).unwrap_or_else(|| product.min(rows))
        };
        let left = composite(&keys.iter().map(|(l, _)| l).collect::<Vec<_>>());
        let right = composite(&keys.iter().map(|(_, r)| r).collect::<Vec<_>>());
        domain = domain.max(left.min(right));
    }
    domain.max(1)
}

/// The combinations of the values of one side's keys, of at most `rows`, if they are columns of
/// one table whose statistics count groups of columns that bound them.
fn group_domain(side: &[&JoinKey], rows: usize) -> Option<usize> {
    let first = side.first()?.table.as_ref()?;
    let columns = side
        .iter()
        .map(|key| {
            let table = key.table.as_ref()?;
            Arc::ptr_eq(&table.leaf, &first.leaf)
                .then(|| (table.column.clone(), key.domain().max(1)))
        })
        .collect::<Option<Vec<_>>>()?;
    TableColumns::new(Arc::clone(&first.statistics), columns).estimate(rows, GroupUse::Join)
}

/// The most rows of a relation that the values of two of `keys` come from: a relation holds at
/// most as many combinations of its columns as it has rows.
fn shared_rows(keys: &[&JoinKey]) -> usize {
    let mut rows = 0;
    for (i, key) in keys.iter().enumerate() {
        for origin in &key.origins {
            let shared = keys[i + 1..].iter().any(|other| {
                other
                    .origins
                    .iter()
                    .any(|o| Arc::ptr_eq(&o.leaf, &origin.leaf))
            });
            if shared {
                rows = rows.max(origin.rows.unwrap_or(0));
            }
        }
    }
    rows
}

/// The rows of the outer side that find a match: each key's values match in the fraction of
/// the domain the inner side's distinct values cover.
fn semi_join_rows(
    outer_rows: usize,
    keys: &[(JoinKey, JoinKey)],
    null_equality: NullEquality,
) -> usize {
    if keys
        .iter()
        .any(|(outer, inner)| inner.rows == 0 || outer.is_disjoint(inner))
    {
        return 0;
    }
    let selectivity = keys
        .iter()
        .map(|(outer, inner)| {
            let domain = outer.domain().max(inner.domain()).max(1);
            let matched = (inner.distinct as f64 / domain as f64).min(1.0);
            match null_equality {
                NullEquality::NullEqualsNothing => matched * (1.0 - outer.null_fraction()),
                NullEquality::NullEqualsNull => matched,
            }
        })
        .product::<f64>();
    ((outer_rows as f64 * selectivity).ceil() as usize).min(outer_rows)
}

/// One input's column statistics in `rows` output rows, as DataFusion scales them: sizes and
/// null counts follow the rows, distinct counts are at most the rows, and sums are unknown.
/// Columns the join pads with nulls have an unknown null count.
fn scale_columns(
    input: &Statistics,
    rows: usize,
    null_padded: bool,
) -> impl Iterator<Item = ColumnStatistics> + '_ {
    let input_rows = input.num_rows.get_value().copied().unwrap_or(0);
    input.column_statistics.iter().map(move |column| {
        let null_count = if null_padded {
            Precision::Absent
        } else {
            scale(column.null_count, input_rows, rows).min(&Precision::Inexact(rows))
        };
        ColumnStatistics {
            null_count,
            max_value: column.max_value.clone().to_inexact(),
            min_value: column.min_value.clone().to_inexact(),
            sum_value: Precision::Absent,
            distinct_count: column
                .distinct_count
                .to_inexact()
                .min(&Precision::Inexact(rows)),
            byte_size: scale(column.byte_size, input_rows, rows),
        }
    })
}

/// The null count of a key column of a semi or anti join's output: a semi join drops null keys
/// unless nulls match, and an anti join keeps them.
fn key_null_count(
    input: &ColumnStatistics,
    input_rows: usize,
    rows: usize,
    is_anti: bool,
    null_equality: NullEquality,
) -> Precision<usize> {
    match (is_anti, null_equality) {
        (false, NullEquality::NullEqualsNothing) => Precision::Exact(0),
        (true, NullEquality::NullEqualsNothing) => {
            input.null_count.to_inexact().min(&Precision::Inexact(rows))
        }
        (_, NullEquality::NullEqualsNull) => {
            scale(input.null_count, input_rows, rows).min(&Precision::Inexact(rows))
        }
    }
}

/// `count` of `from` rows, scaled to `to` rows; rounding up keeps a small count from vanishing.
fn scale(count: Precision<usize>, from: usize, to: usize) -> Precision<usize> {
    match count.get_value() {
        Some(_) if from == 0 => Precision::Inexact(0),
        Some(&count) => Precision::Inexact(
            usize::try_from((count as u128 * to as u128).div_ceil(from as u128))
                .unwrap_or(usize::MAX),
        ),
        None => Precision::Absent,
    }
}

fn total_byte_size(columns: &[ColumnStatistics]) -> Precision<usize> {
    columns
        .iter()
        .try_fold(0usize, |total, column| {
            Some(total.saturating_add(*column.byte_size.get_value()?))
        })
        .map_or(Precision::Absent, Precision::Inexact)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{JoinType, NullEquality, Result, Statistics};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExprRef;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion::physical_plan::test::exec::StatisticsExec;

    use crate::statistics::statistics_registry;
    use crate::statistics::tests::table;

    fn column(plan: &Arc<dyn ExecutionPlan>, index: usize) -> PhysicalExprRef {
        Arc::new(Column::new(plan.schema().field(index).name(), index))
    }

    /// `plan` filtered to the rows where its column `index` is 1.
    fn equals_one(plan: Arc<dyn ExecutionPlan>, index: usize) -> Result<Arc<dyn ExecutionPlan>> {
        let predicate = Arc::new(BinaryExpr::new(
            column(&plan, index),
            Operator::Eq,
            lit(1i64),
        ));
        Ok(Arc::new(FilterExec::try_new(predicate, plan)?))
    }

    fn join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        keys: &[(usize, usize)],
        join_type: JoinType,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let on = keys
            .iter()
            .map(|&(l, r)| (column(&left, l), column(&right, r)))
            .collect();
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    fn estimated_rows(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<usize>> {
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute_extended(plan.as_ref(), &StatisticsArgs::new())?;
        Ok(statistics.base().num_rows.get_value().copied())
    }

    fn own_estimated_rows(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<usize>> {
        let statistics = StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new())?;
        Ok(statistics.num_rows.get_value().copied())
    }

    #[test]
    fn joins_of_filtered_inputs_divide_by_the_key_domain() -> Result<()> {
        // 1000 orders with 3 statuses; 4000 line items of 50 suppliers.
        let orders = equals_one(table("o", 1000, &[1000, 3]), 1)?;
        let lineitem = equals_one(table("l", 4000, &[1000, 50]), 1)?;
        let plan = join(lineitem, orders, &[(0, 0)], JoinType::Inner)?;
        // 80 line items match a third of the orders. The filtered orders' keys hold 333 values,
        // but the line items' keys are drawn from all 1000 orders.
        assert_eq!(estimated_rows(&plan)?, Some(26));
        assert_eq!(own_estimated_rows(&plan)?, Some(80));
        Ok(())
    }

    #[test]
    fn composite_keys_hold_at_most_their_table_rows() -> Result<()> {
        // 80 part suppliers of 20 parts and 10 suppliers, filtered to one supplier; 600 line
        // items of the same parts and suppliers.
        let partsupp = equals_one(table("ps", 80, &[20, 10]), 1)?;
        let lineitem = table("l", 600, &[20, 10]);
        let plan = join(lineitem, partsupp, &[(0, 0), (1, 1)], JoinType::Inner)?;
        assert_eq!(estimated_rows(&plan)?, Some(60));
        Ok(())
    }

    #[test]
    fn keys_from_different_relations_are_independent() -> Result<()> {
        // 100 suppliers in 25 nations; 2000 line items of the suppliers, each with a customer
        // of 500 in the same 25 nations.
        let supplier = table("s", 100, &[100, 25]);
        let lineitem = table("l", 2000, &[100, 500]);
        let customer = table("c", 500, &[500, 25]);
        let sold = join(lineitem, customer, &[(1, 0)], JoinType::Inner)?;
        // A line item's supplier is one of 100, and in its customer's nation one time in 25.
        let plan = join(supplier, sold, &[(0, 0), (1, 3)], JoinType::Inner)?;
        assert_eq!(estimated_rows(&plan)?, Some(2000 / 25));
        Ok(())
    }

    /// An inner join of `left` and `right` on `keys` that outputs only the columns `projection`.
    fn projected_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        keys: &[(usize, usize)],
        projection: Vec<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let on = keys
            .iter()
            .map(|&(l, r)| (column(&left, l), column(&right, r)))
            .collect();
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            Some(projection),
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    #[test]
    fn keys_of_one_relation_through_a_join_are_correlated() -> Result<()> {
        // 20 parts; 80 part suppliers, each part with 4 of 10 suppliers; 600 line items of the
        // part suppliers' pairs. Above part JOIN partsupp on the part key, keeping the part's
        // key and the supplier's, the part's key holds partsupp's values: both keys of the
        // join with the line items take partsupp's pairs.
        let part = table("p", 20, &[20]);
        let partsupp = table("ps", 80, &[20, 10]);
        let lineitem = table("l", 600, &[20, 10]);
        let parts = projected_join(part, partsupp, &[(0, 0)], vec![0, 2])?;
        let plan = join(parts, lineitem, &[(0, 0), (1, 1)], JoinType::Inner)?;
        assert_eq!(estimated_rows(&plan)?, Some(600));
        Ok(())
    }

    #[test]
    fn keys_correlated_through_a_relation_hold_its_rows() -> Result<()> {
        // As above, with the supplier's key read from the suppliers joined to partsupp: both keys
        // still take partsupp's 80 pairs, more than either the parts or the suppliers hold.
        let part = table("p", 20, &[20]);
        let partsupp = table("ps", 80, &[20, 10]);
        let supplier = table("s", 10, &[10]);
        let lineitem = table("l", 600, &[20, 10]);
        let parts = projected_join(part, partsupp, &[(0, 0)], vec![0, 2])?;
        let parts = projected_join(parts, supplier, &[(1, 0)], vec![0, 2])?;
        let plan = join(parts, lineitem, &[(0, 0), (1, 1)], JoinType::Inner)?;
        assert_eq!(estimated_rows(&plan)?, Some(600));
        Ok(())
    }

    #[test]
    fn keys_sharing_a_column_count_it_once() -> Result<()> {
        // As above, with the customers' nations joined: the supplier's nation equals both the
        // customer's and the nation's, which are already equal.
        let supplier = table("s", 100, &[100, 25]);
        let lineitem = table("l", 2000, &[100, 500]);
        let customer = table("c", 500, &[500, 25]);
        let nation = table("n", 25, &[25]);
        let sold = join(lineitem, customer, &[(1, 0)], JoinType::Inner)?;
        let sold = join(sold, nation, &[(3, 0)], JoinType::Inner)?;
        let plan = join(supplier, sold, &[(0, 0), (1, 3), (1, 4)], JoinType::Inner)?;
        assert_eq!(estimated_rows(&plan)?, Some(2000 / 25));
        Ok(())
    }

    #[test]
    fn semi_joins_keep_the_keys_the_other_side_covers() -> Result<()> {
        // 150 customers; 1000 orders of 100 of them.
        let customer = table("c", 150, &[150]);
        let orders = table("o", 1000, &[100]);
        let semi = join(
            Arc::clone(&customer),
            Arc::clone(&orders),
            &[(0, 0)],
            JoinType::LeftSemi,
        )?;
        assert_eq!(estimated_rows(&semi)?, Some(100));
        let anti = join(customer, orders, &[(0, 0)], JoinType::LeftAnti)?;
        assert_eq!(estimated_rows(&anti)?, Some(50));
        Ok(())
    }

    #[test]
    fn anti_joins_without_key_domains_keep_at_least_half_their_rows() -> Result<()> {
        let orders = table("o", 1000, &[1000]);
        let lineitem = table("l", 4000, &[1000]);
        // Every order has line items.
        let anti = join(orders, lineitem, &[(0, 0)], JoinType::LeftAnti)?;
        assert_eq!(estimated_rows(&anti)?, Some(0));
        // Orders whose keys have no distinct count.
        let schema = Schema::new(vec![Field::new("o0", DataType::Int64, false)]);
        let orders: Arc<dyn ExecutionPlan> = Arc::new(StatisticsExec::new(
            Statistics {
                num_rows: Precision::Exact(1000),
                ..Statistics::new_unknown(&schema)
            },
            schema,
        ));
        let anti = join(
            orders,
            table("l", 4000, &[1000]),
            &[(0, 0)],
            JoinType::LeftAnti,
        )?;
        assert_eq!(estimated_rows(&anti)?, Some(500));
        Ok(())
    }

    #[test]
    fn join_output_columns_follow_the_estimated_rows() -> Result<()> {
        let orders = equals_one(table("o", 1000, &[1000, 3]), 1)?;
        let lineitem = equals_one(table("l", 4000, &[1000, 50]), 1)?;
        let plan = join(lineitem, orders, &[(0, 0)], JoinType::Inner)?;
        let statistics = StatisticsContext::new_with_registry(statistics_registry())
            .compute(plan.as_ref(), &StatisticsArgs::new())?;
        // 26 rows of four 8-byte columns.
        assert_eq!(statistics.total_byte_size, Precision::Inexact(26 * 8 * 4));
        assert_eq!(
            statistics.column_statistics[0].distinct_count,
            Precision::Inexact(26)
        );
        Ok(())
    }
}
