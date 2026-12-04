//! Operators over inputs that return no rows, replaced by what they then return. Planning finds
//! some scans empty only once it plans their files: a scan whose filter prunes every file is an
//! [`EmptyExec`], which DataFusion's `PropagateEmptyRelation`, a logical rule, never sees. A join
//! that builds on such a scan returns no rows, yet still holds the scans of its other input, which
//! the join order, the choice of join modes and the distribution of joins over workers price as
//! though the join returned rows of them. This rule does on the physical plan what that logical
//! rule does, as Spark's `AQEPropagateEmptyRelation` does once a stage of a plan returned no rows.
//!
//! Only operators that this rule knows return no rows over an input without rows, or exactly the
//! rows of their other input, are replaced: any other operator keeps its inputs, folded or not,
//! and stops what is folded at it. The replacements return the schema of the operator they
//! replace exactly. They may partition and order their rows otherwise, which the enforcement of
//! distribution and sorting that runs after this rule makes good where the operators above need
//! it; the rule runs before any rule that links operators across the plan, such as dynamic
//! filters, which the post-optimization filter pushdown hands scans.

use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{JoinSide, JoinType, Result, ScalarValue};
use datafusion::config::ConfigOptions;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::expressions::{CastExpr, Column, Literal};
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::buffer::BufferExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::utils::{ColumnIndex, build_join_schema};
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec,
};
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::partial_sort::PartialSortExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::{InterleaveExec, UnionExec};
use datafusion::physical_plan::unnest::UnnestExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};

/// Replaces the operators over inputs that return no rows by what they return. It runs before
/// the join order and modes are chosen and before distribution and sorting are enforced: what it
/// replaces may partition or order its rows otherwise than the operator it replaces.
#[derive(Debug, Default)]
pub struct PropagateEmptyInputs;

impl PhysicalOptimizerRule for PropagateEmptyInputs {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(fold).map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "PropagateEmptyInputs"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// What `node` returns, if its inputs, already folded, let this rule say so.
fn fold(node: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    // A wrapper that delegates downcasts to the operator it wraps is an operator of its own, and
    // a plan that streams has no rows known before it runs.
    if node.downcast_delegate().is_some()
        || node.boundedness().is_unbounded()
        || planned_empty(&node)
        || !node.children().iter().any(|child| is_empty(child))
    {
        return Ok(Transformed::no(node));
    }
    let replacement = if is_empty(&node) {
        Some(empty_like(&node))
    } else if let Some(join) = Join::of(node.as_ref()) {
        join.rows(&node)?
    } else if let Some(union) = node.downcast_ref::<UnionExec>() {
        without_empty_inputs(&node, union.inputs(), UnionExec::try_new)?
    } else if let Some(interleave) = node.downcast_ref::<InterleaveExec>() {
        without_empty_inputs(&node, interleave.inputs(), |inputs| {
            Ok(Arc::new(InterleaveExec::try_new(inputs)?))
        })?
    } else {
        None
    };
    Ok(
        match replacement.filter(|replacement| places_rows_alike(&node, replacement)) {
            Some(replacement) => Transformed::yes(replacement),
            None => Transformed::no(node),
        },
    )
}

/// Whether `plan` returns no rows whatever its inputs hold: it is planned empty, or it is an
/// operator this rule knows that returns no rows over its inputs, which return none. An operator
/// that returns no rows stays in the plan where its replacement would not partition rows as it
/// does, and is empty to the operators above it all the same.
fn is_empty(plan: &Arc<dyn ExecutionPlan>) -> bool {
    // A wrapper that delegates downcasts to the operator it wraps is an operator of its own, and
    // a plan that streams has no rows known before it runs.
    if plan.downcast_delegate().is_some() || plan.boundedness().is_unbounded() {
        return false;
    }
    if planned_empty(plan) {
        return true;
    }
    let children = plan.children();
    if let [input] = children.as_slice()
        && (passes_rows(plan.as_ref()) || groups_rows(plan.as_ref()))
    {
        return is_empty(input);
    }
    if let Some(join) = Join::of(plan.as_ref()) {
        return join.is_empty();
    }
    (plan.is::<UnionExec>() || plan.is::<InterleaveExec>())
        && children.iter().all(|input| is_empty(input))
}

/// Whether `plan` returns no rows by how it was planned: an empty relation, or a scan of
/// batches held in memory that hold no rows. A row count of statistics does not say so, not even
/// an exact one: it is only as good as what reported it, such as the metadata of a table, which
/// can disagree with the files it lists. A file scan without file groups is not taken as empty
/// either: the planners of tables plan a scan that pruning leaves without files as an empty
/// relation already, and what a file source reads besides its groups is up to the source.
/// [`PlaceholderRowExec`] returns one row.
fn planned_empty(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.downcast_delegate().is_some() {
        return false;
    }
    if plan.is::<EmptyExec>() {
        return true;
    }
    plan.downcast_ref::<DataSourceExec>()
        .and_then(|scan| scan.data_source().downcast_ref::<MemorySourceConfig>())
        .is_some_and(|memory| {
            memory
                .partitions()
                .iter()
                .flatten()
                .all(|batch| batch.num_rows() == 0)
        })
}

/// Whether `replacement` partitions its rows as `node` does, where `node` says which partition
/// each row goes to: an operator above it, such as an interleave, may need its inputs to.
fn places_rows_alike(node: &Arc<dyn ExecutionPlan>, replacement: &Arc<dyn ExecutionPlan>) -> bool {
    match node.output_partitioning() {
        Partitioning::RoundRobinBatch(_) | Partitioning::UnknownPartitioning(_) => true,
        partitioning => replacement.output_partitioning() == partitioning,
    }
}

/// An empty relation of `node`'s schema, in as many partitions as `node` has.
fn empty_like(node: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    Arc::new(
        EmptyExec::new(node.schema()).with_partitions(node.output_partitioning().partition_count()),
    )
}

/// Whether `plan` returns, of each row of its one input, at most the row or rows that it makes
/// of that row, and nothing without input rows: filters, projections, sorts, limits, the
/// operators that move rows between partitions or batches, windows, which add their values to
/// each row, and unnesting, which makes rows of the values of each row.
fn passes_rows(plan: &dyn ExecutionPlan) -> bool {
    plan.is::<FilterExec>()
        || plan.is::<ProjectionExec>()
        || plan.is::<SortExec>()
        || plan.is::<PartialSortExec>()
        || plan.is::<SortPreservingMergeExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<RepartitionExec>()
        || plan.is::<CooperativeExec>()
        || plan.is::<BufferExec>()
        || plan.is::<GlobalLimitExec>()
        || plan.is::<LocalLimitExec>()
        || plan.is::<BoundedWindowAggExec>()
        || plan.is::<WindowAggExec>()
        || plan.is::<UnnestExec>()
}

/// Whether `plan` is an aggregation that returns a row of each group its input has, and nothing
/// for an input without rows: one with grouping expressions, none of whose grouping sets is the
/// empty one. An aggregation without grouping returns one row over no rows, and so does the empty
/// grouping set of `ROLLUP`, `CUBE` and `GROUPING SETS (...)`, in every mode: the partial
/// aggregation of such a plan is kept, and so then is its final one above it.
fn groups_rows(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<AggregateExec>()
        .is_some_and(|aggregate| {
            let group_by = aggregate.group_expr();
            !group_by.is_empty()
                && !group_by.groups().is_empty()
                && group_by
                    .groups()
                    .iter()
                    .all(|nulls| nulls.iter().any(|null| !null))
        })
}

/// Whether this rule may drop `plan` with the operator above it: every operator of it is one
/// that only reads and computes rows, which a plan that does not need them need not run. One that
/// this rule does not know, such as one that writes, may act beyond the rows it returns.
fn may_drop(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let unknown = plan.exists(|node| {
        Ok(node.downcast_delegate().is_some()
            || node.boundedness().is_unbounded()
            || !(node.is::<DataSourceExec>()
                || node.is::<EmptyExec>()
                || node.is::<PlaceholderRowExec>()
                || node.is::<AggregateExec>()
                || node.is::<UnionExec>()
                || node.is::<InterleaveExec>()
                || passes_rows(node.as_ref())
                || Join::of(node.as_ref()).is_some()))
    });
    // Visiting the nodes does not fail.
    unknown.is_ok_and(|unknown| !unknown)
}

/// `node`, a union of `inputs` that `union` makes again of the inputs that return rows, without
/// those that return none. The union keeps its columns' names, which come from its first input,
/// by a projection that names them, and is not folded if the inputs left would change anything
/// else of its schema, such as the nullability of a column only a dropped input could make null.
fn without_empty_inputs(
    node: &Arc<dyn ExecutionPlan>,
    inputs: &[Arc<dyn ExecutionPlan>],
    union: impl FnOnce(Vec<Arc<dyn ExecutionPlan>>) -> Result<Arc<dyn ExecutionPlan>>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let mut left = inputs
        .iter()
        .filter(|input| !is_empty(input))
        .cloned()
        .collect::<Vec<_>>();
    let folded = match left.len() {
        0 => return Ok(Some(empty_like(node))),
        1 => left.remove(0),
        _ => union(left)?,
    };
    named_as(folded, &node.schema())
}

/// `plan` with the columns named as in `schema`, if that is all that tells their schemas apart.
fn named_as(
    plan: Arc<dyn ExecutionPlan>,
    schema: &SchemaRef,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let input = plan.schema();
    if &input == schema {
        return Ok(Some(plan));
    }
    if input.fields().len() != schema.fields().len() {
        return Ok(None);
    }
    let columns = input
        .fields()
        .iter()
        .zip(schema.fields())
        .enumerate()
        .map(|(index, (field, named))| ProjectionExpr {
            expr: Arc::new(Column::new(field.name(), index)),
            alias: named.name().clone(),
        })
        .collect::<Vec<_>>();
    let projected: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(columns, plan)?);
    Ok((&projected.schema() == schema).then_some(projected))
}

/// What a join returns when one or both of its inputs return no rows.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Folded {
    /// No rows.
    Empty,
    /// Each row of the input on this side once, the columns of the other input null and the
    /// mark of a mark join false.
    Rows(JoinSide),
}

/// What a join of `join_type` returns when its left input (`left_empty`) or its right one
/// (`right_empty`) returns no rows, as DataFusion's `PropagateEmptyRelation` and Spark's
/// `PropagateEmptyRelationBase` say: an inner or semi join returns no rows if either input does;
/// an outer, anti or mark join returns no rows if the input whose rows it keeps does, and that
/// input's rows if the other input has none to match them; a full join returns the rows of
/// whichever input has them.
fn folded(join_type: JoinType, left_empty: bool, right_empty: bool) -> Option<Folded> {
    use JoinType::*;
    match join_type {
        Inner | LeftSemi | RightSemi if left_empty || right_empty => Some(Folded::Empty),
        Full if left_empty && right_empty => Some(Folded::Empty),
        Left | LeftAnti | LeftMark if left_empty => Some(Folded::Empty),
        Right | RightAnti | RightMark if right_empty => Some(Folded::Empty),
        Left | LeftAnti | LeftMark | Full if right_empty => Some(Folded::Rows(JoinSide::Left)),
        Right | RightAnti | RightMark | Full if left_empty => Some(Folded::Rows(JoinSide::Right)),
        _ => None,
    }
}

/// A join, of any of the operators that join two bounded inputs by their whole rows.
struct Join<'a> {
    left: &'a Arc<dyn ExecutionPlan>,
    right: &'a Arc<dyn ExecutionPlan>,
    join_type: JoinType,
    /// The columns of the joined rows the join returns, if not all of them.
    projection: Option<&'a [usize]>,
}

impl<'a> Join<'a> {
    fn of(plan: &'a dyn ExecutionPlan) -> Option<Self> {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            Some(Self {
                left: &join.left,
                right: &join.right,
                join_type: join.join_type,
                projection: join.projection.as_deref(),
            })
        } else if let Some(join) = plan.downcast_ref::<SortMergeJoinExec>() {
            Some(Self {
                left: &join.left,
                right: &join.right,
                join_type: join.join_type,
                projection: None,
            })
        } else if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
            Some(Self {
                left: join.left(),
                right: join.right(),
                join_type: *join.join_type(),
                projection: join.projection().as_deref(),
            })
        } else {
            plan.downcast_ref::<CrossJoinExec>().map(|join| Self {
                left: join.left(),
                right: join.right(),
                join_type: JoinType::Inner,
                projection: None,
            })
        }
    }

    /// Whether this join returns no rows by its inputs, and has none that it then need not run
    /// but this rule may not drop.
    fn is_empty(&self) -> bool {
        let (left_empty, right_empty) = (is_empty(self.left), is_empty(self.right));
        folded(self.join_type, left_empty, right_empty) == Some(Folded::Empty)
            && [(self.left, left_empty), (self.right, right_empty)]
                .into_iter()
                .all(|(input, empty)| empty || may_drop(input))
    }

    /// What `node`, this join, returns, if one of its inputs returns no rows and the other's rows
    /// are what it returns. A limit on the join's rows, or a filter that the join hands the scans
    /// of the input it would return, would be lost with it.
    fn rows(&self, node: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if node.fetch().is_some() || !node.dynamic_expressions_produced().is_empty() {
            return Ok(None);
        }
        match folded(self.join_type, is_empty(self.left), is_empty(self.right)) {
            Some(Folded::Rows(side)) => self.rows_of(node, side),
            Some(Folded::Empty) | None => Ok(None),
        }
    }

    /// `node`, this join, as the rows of its input on `side`: the columns of that input as they
    /// are, those of the other input null, and the mark of a mark join false, as the join returns
    /// them. Not folded if the projection of them would not have the join's schema exactly, such
    /// as where a column of the other input has metadata that a null does not.
    fn rows_of(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        side: JoinSide,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let kept = match side {
            JoinSide::Left => self.left,
            JoinSide::Right => self.right,
            JoinSide::None => return Ok(None),
        };
        let (_, columns) =
            build_join_schema(&self.left.schema(), &self.right.schema(), &self.join_type);
        let returned = match self.projection {
            Some(projection) => projection
                .iter()
                .map(|index| columns.get(*index))
                .collect::<Option<Vec<&ColumnIndex>>>(),
            None => Some(columns.iter().collect()),
        };
        let output = node.schema();
        let Some(returned) = returned.filter(|returned| returned.len() == output.fields().len())
        else {
            return Ok(None);
        };
        let input = kept.schema();
        // Whether the join returns the kept input's columns as they are.
        let mut identity = input == output;
        let mut columns = Vec::with_capacity(returned.len());
        for (position, (column, field)) in returned.iter().zip(output.fields()).enumerate() {
            identity &= column.side == side && column.index == position;
            let expr: Arc<dyn PhysicalExpr> = match column.side {
                side_of_column if side_of_column == side => {
                    let Some(input_field) = input.fields().get(column.index) else {
                        return Ok(None);
                    };
                    Arc::new(Column::new(input_field.name(), column.index))
                }
                JoinSide::None => {
                    let mark: Arc<dyn PhysicalExpr> =
                        Arc::new(Literal::new(ScalarValue::Boolean(Some(false))));
                    // DataFusion 56 declares the mark nullable: a cast to the mark's field
                    // gives the constant its nullability.
                    match field.is_nullable() {
                        true => Arc::new(CastExpr::new_with_target_field(
                            mark,
                            Arc::clone(field),
                            None,
                        )),
                        false => mark,
                    }
                }
                _ => Arc::new(Literal::new(ScalarValue::try_from(field.data_type())?)),
            };
            columns.push(ProjectionExpr {
                expr,
                alias: field.name().clone(),
            });
        }
        let rows: Arc<dyn ExecutionPlan> = match identity {
            true => Arc::clone(kept),
            false => Arc::new(ProjectionExec::try_new(columns, Arc::clone(kept))?),
        };
        Ok((rows.schema() == output).then_some(rows))
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Formatter;

    use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
    use datafusion::arrow::compute::SortOptions;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::common::{NullEquality, internal_err};
    use datafusion::execution::{SendableRecordBatchStream, TaskContext};
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
    use datafusion::physical_expr::expressions::DynamicFilterPhysicalExpr;
    use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::joins::PartitionMode;
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, PlanProperties, collect, displayable,
    };
    use datafusion_datasource::memory::MemSink;
    use datafusion_datasource::sink::DataSinkExec;

    use super::*;
    use crate::{PhysicalOptimizerOptions, get_physical_optimizers};

    const JOIN_TYPES: [JoinType; 10] = [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::RightSemi,
        JoinType::LeftAnti,
        JoinType::RightAnti,
        JoinType::LeftMark,
        JoinType::RightMark,
    ];

    /// The schema of an input whose columns are named with `prefix`: a key and a value.
    fn schema(prefix: &str) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(format!("{prefix}_key"), DataType::Int32, true),
            Field::new(format!("{prefix}_value"), DataType::Utf8, true),
        ]))
    }

    /// Three rows of `schema`, in the order of their keys with nulls first: a null key, 1 and 2.
    fn rows(schema: &SchemaRef) -> Result<Arc<dyn ExecutionPlan>> {
        let batch = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])),
                Arc::new(StringArray::from(vec!["n", "one", "two"])),
            ],
        )?;
        Ok(MemorySourceConfig::try_new_exec(
            &[vec![batch]],
            Arc::clone(schema),
            None,
        )?)
    }

    fn empty(schema: &SchemaRef) -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::clone(schema)))
    }

    /// The left input with rows, or empty.
    fn left(is_empty: bool) -> Result<Arc<dyn ExecutionPlan>> {
        match is_empty {
            true => Ok(empty(&schema("l"))),
            false => rows(&schema("l")),
        }
    }

    /// The right input with rows, or empty.
    fn right(is_empty: bool) -> Result<Arc<dyn ExecutionPlan>> {
        match is_empty {
            true => Ok(empty(&schema("r"))),
            false => rows(&schema("r")),
        }
    }

    fn keys(
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
    ) -> Vec<(Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExpr>)> {
        vec![(
            Arc::new(Column::new(left.schema().field(0).name(), 0)),
            Arc::new(Column::new(right.schema().field(0).name(), 0)),
        )]
    }

    fn hash_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
        projection: Option<Vec<usize>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let on = keys(&left, &right);
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            projection,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    /// Each join operator, of `join_type`, over `left` and `right`, where it joins by that type.
    fn joins(
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
        join_type: JoinType,
    ) -> Result<Vec<Arc<dyn ExecutionPlan>>> {
        let mut joins = vec![];
        if let Ok(join) = hash_join(Arc::clone(left), Arc::clone(right), join_type, None) {
            joins.push(join);
        }
        if let Ok(join) = SortMergeJoinExec::try_new(
            Arc::clone(left),
            Arc::clone(right),
            keys(left, right),
            None,
            join_type,
            vec![SortOptions::default()],
            NullEquality::NullEqualsNothing,
        ) {
            joins.push(Arc::new(join));
        }
        if let Ok(join) =
            NestedLoopJoinExec::try_new(Arc::clone(left), Arc::clone(right), None, &join_type, None)
        {
            joins.push(Arc::new(join));
        }
        if join_type == JoinType::Inner {
            joins.push(Arc::new(CrossJoinExec::new(
                Arc::clone(left),
                Arc::clone(right),
            )));
        }
        Ok(joins)
    }

    fn optimize(plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        PropagateEmptyInputs.optimize(Arc::clone(plan), &ConfigOptions::default())
    }

    /// The rows that `plan` returns, each its values joined by `|`, in order.
    async fn rows_of(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<String>> {
        let batches = collect(Arc::clone(plan), Arc::new(TaskContext::default())).await?;
        let mut rows = vec![];
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let values = batch
                    .columns()
                    .iter()
                    .map(|column| array_value_to_string(column, row))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows.push(values.join("|"));
            }
        }
        rows.sort();
        Ok(rows)
    }

    fn contains<T: ExecutionPlan>(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
        plan.exists(|node| Ok(node.is::<T>()))
    }

    fn is_join(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
        plan.exists(|node| Ok(Join::of(node.as_ref()).is_some()))
    }

    /// Asserts that `folded`, what this rule made of `plan`, has its schema and returns its rows.
    async fn assert_same_rows(
        plan: &Arc<dyn ExecutionPlan>,
        folded: &Arc<dyn ExecutionPlan>,
    ) -> Result<()> {
        assert_eq!(folded.schema(), plan.schema(), "{}", show(folded));
        assert_eq!(
            rows_of(folded).await?,
            rows_of(plan).await?,
            "{}",
            show(folded)
        );
        Ok(())
    }

    fn show(plan: &Arc<dyn ExecutionPlan>) -> String {
        displayable(plan.as_ref()).indent(true).to_string()
    }

    #[tokio::test]
    async fn every_join_over_an_empty_input_returns_what_the_semantics_table_says() -> Result<()> {
        let mut folds = 0;
        for join_type in JOIN_TYPES {
            for (left_empty, right_empty) in [(true, false), (false, true), (true, true)] {
                let (l, r) = (left(left_empty)?, right(right_empty)?);
                for join in joins(&l, &r, join_type)? {
                    let folded = optimize(&join)?;
                    let expected = folded_join(join_type, left_empty, right_empty);
                    let described = format!(
                        "{join_type} of {} with left empty {left_empty} and right empty {right_empty}: {}",
                        join.name(),
                        show(&folded)
                    );
                    match expected {
                        Some(Folded::Empty) => assert!(folded.is::<EmptyExec>(), "{described}"),
                        Some(Folded::Rows(_)) => assert!(!is_join(&folded)?, "{described}"),
                        None => assert!(Arc::ptr_eq(&folded, &join), "{described}"),
                    }
                    assert_same_rows(&join, &folded).await?;
                    folds += 1;
                }
            }
        }
        // At least hash joins of every type and cross joins; nested loop and sort-merge joins of
        // the types they support.
        assert!(folds >= 10 * 3 + 3, "{folds}");
        Ok(())
    }

    /// What the table of [`folded`] says, written out by join type.
    fn folded_join(join_type: JoinType, left_empty: bool, right_empty: bool) -> Option<Folded> {
        let (empty, left_rows, right_rows) = (
            Some(Folded::Empty),
            Some(Folded::Rows(JoinSide::Left)),
            Some(Folded::Rows(JoinSide::Right)),
        );
        match (join_type, left_empty, right_empty) {
            (JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi, _, _) => empty,
            (JoinType::Full, true, true) => empty,
            (JoinType::Full, false, true) => left_rows,
            (JoinType::Full, true, false) => right_rows,
            (JoinType::Left | JoinType::LeftAnti | JoinType::LeftMark, true, _) => empty,
            (JoinType::Left | JoinType::LeftAnti | JoinType::LeftMark, false, true) => left_rows,
            (JoinType::Right | JoinType::RightAnti | JoinType::RightMark, _, true) => empty,
            (JoinType::Right | JoinType::RightAnti | JoinType::RightMark, true, false) => {
                right_rows
            }
            _ => None,
        }
    }

    #[tokio::test]
    async fn a_join_that_returns_some_of_the_joined_columns_returns_them_of_its_kept_input()
    -> Result<()> {
        // The right input's value, then the left input's key, of a full and a left join whose
        // right input is empty, and of the anti join, which returns the left input's columns.
        for (join_type, projection) in [
            (JoinType::Full, vec![3, 0]),
            (JoinType::Left, vec![3, 0]),
            (JoinType::LeftAnti, vec![1, 0]),
            (JoinType::LeftAnti, vec![0, 1]),
        ] {
            let join = hash_join(left(false)?, right(true)?, join_type, Some(projection))?;
            let folded = optimize(&join)?;
            assert!(!is_join(&folded)?, "{}", show(&folded));
            assert_same_rows(&join, &folded).await?;
        }
        // NOT IN over no rows holds for every row, also one whose key is null.
        let not_in: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            left(false)?,
            right(true)?,
            keys(&left(false)?, &right(true)?),
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?);
        let folded = optimize(&not_in)?;
        assert!(!is_join(&folded)?, "{}", show(&folded));
        assert_same_rows(&not_in, &folded).await?;
        assert_eq!(rows_of(&folded).await?.len(), 3);
        // An anti join that returns its kept input's columns as they are is that input.
        let kept = left(false)?;
        let join = hash_join(Arc::clone(&kept), right(true)?, JoinType::LeftAnti, None)?;
        assert!(Arc::ptr_eq(&optimize(&join)?, &kept));
        Ok(())
    }

    #[tokio::test]
    async fn an_outer_join_is_not_folded_where_a_null_would_not_have_the_columns_metadata()
    -> Result<()> {
        let described = Arc::new(Schema::new(vec![
            Field::new("r_key", DataType::Int32, true),
            Field::new("r_value", DataType::Utf8, true).with_metadata([("PARQUET:field_id", "2")]),
        ]));
        let join = hash_join(left(false)?, empty(&described), JoinType::Left, None)?;
        assert!(Arc::ptr_eq(&optimize(&join)?, &join));
        // Its anti join returns the left input's columns only, and is folded.
        let anti = hash_join(left(false)?, empty(&described), JoinType::LeftAnti, None)?;
        assert!(!is_join(&optimize(&anti)?)?);
        Ok(())
    }

    #[tokio::test]
    #[expect(deprecated)]
    async fn a_join_with_a_limit_or_a_dynamic_filter_keeps_the_input_it_would_return() -> Result<()>
    {
        let limited = HashJoinExec::try_new(
            left(false)?,
            right(true)?,
            keys(&left(false)?, &right(true)?),
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?
        .builder()
        .with_fetch(Some(1))
        .build_exec()?;
        assert!(Arc::ptr_eq(&optimize(&limited)?, &limited));

        let probe = right(false)?;
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("r_key", 0));
        let filtered: Arc<dyn ExecutionPlan> = Arc::new(
            HashJoinExec::try_new(
                left(true)?,
                Arc::clone(&probe),
                keys(&left(true)?, &probe),
                None,
                &JoinType::RightAnti,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )?
            .with_dynamic_filter_expr(Arc::new(DynamicFilterPhysicalExpr::new(
                vec![key],
                Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
            )))?,
        );
        assert!(Arc::ptr_eq(&optimize(&filtered)?, &filtered));
        // Either returns no rows at all where its kept input is empty.
        let inner = HashJoinExec::try_new(
            left(true)?,
            right(false)?,
            keys(&left(true)?, &right(false)?),
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?
        .builder()
        .with_fetch(Some(1))
        .build_exec()?;
        assert!(optimize(&inner)?.is::<EmptyExec>());
        Ok(())
    }

    #[tokio::test]
    async fn operators_that_pass_rows_on_return_none_over_an_empty_input() -> Result<()> {
        let schema = schema("l");
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)).with_partitions(3));
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("l_key", 0));
        let sort = datafusion::physical_expr::LexOrdering::new(vec![
            datafusion::physical_expr::PhysicalSortExpr::new_default(Arc::clone(&key)),
        ])
        .ok_or_else(|| datafusion::common::internal_datafusion_err!("no ordering"))?;
        let filter = Arc::new(FilterExec::try_new(
            Arc::new(datafusion::physical_expr::expressions::IsNotNullExpr::new(
                Arc::clone(&key),
            )),
            input,
        )?) as Arc<dyn ExecutionPlan>;
        let projected = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr {
                expr: Arc::clone(&key),
                alias: "k".to_string(),
            }],
            Arc::clone(&filter),
        )?) as Arc<dyn ExecutionPlan>;
        let repartitioned = Arc::new(RepartitionExec::try_new(
            Arc::clone(&filter),
            Partitioning::RoundRobinBatch(4),
        )?) as Arc<dyn ExecutionPlan>;
        let sorted = Arc::new(
            SortExec::new(sort.clone(), Arc::clone(&repartitioned))
                .with_preserve_partitioning(true),
        ) as Arc<dyn ExecutionPlan>;
        let merged = Arc::new(SortPreservingMergeExec::new(
            sort.clone(),
            Arc::clone(&sorted),
        )) as Arc<dyn ExecutionPlan>;
        let top = Arc::new(SortExec::new(sort, Arc::clone(&filter)).with_fetch(Some(5)))
            as Arc<dyn ExecutionPlan>;
        let coalesced =
            Arc::new(CoalescePartitionsExec::new(Arc::clone(&filter))) as Arc<dyn ExecutionPlan>;
        let limited = Arc::new(GlobalLimitExec::new(Arc::clone(&coalesced), 2, Some(3)))
            as Arc<dyn ExecutionPlan>;
        let local = Arc::new(LocalLimitExec::new(Arc::clone(&filter), 3)) as Arc<dyn ExecutionPlan>;
        for plan in [
            filter,
            projected,
            repartitioned,
            sorted,
            merged,
            top,
            coalesced,
            limited,
            local,
        ] {
            let folded = optimize(&plan)?;
            assert!(folded.is::<EmptyExec>(), "{}", show(&folded));
            assert_eq!(folded.schema(), plan.schema());
            assert_eq!(
                folded.output_partitioning().partition_count(),
                plan.output_partitioning().partition_count()
            );
        }
        Ok(())
    }

    fn count(input: &Arc<dyn ExecutionPlan>) -> Result<Arc<AggregateFunctionExpr>> {
        let schema = input.schema();
        Ok(Arc::new(
            AggregateExprBuilder::new(
                count_udaf(),
                vec![Arc::new(Column::new(schema.field(1).name(), 1))],
            )
            .schema(schema)
            .alias("n")
            .build()?,
        ))
    }

    /// A partial aggregation of `input` by `group_by` and, of it, an aggregation in `mode`.
    fn aggregate(
        input: Arc<dyn ExecutionPlan>,
        group_by: PhysicalGroupBy,
        mode: AggregateMode,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = input.schema();
        let aggregates = vec![count(&input)?];
        if matches!(
            mode,
            AggregateMode::Single | AggregateMode::SinglePartitioned
        ) {
            return Ok(Arc::new(AggregateExec::try_new(
                mode,
                group_by,
                aggregates,
                vec![None],
                input,
                schema,
            )?));
        }
        let partial: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None],
            input,
            Arc::clone(&schema),
        )?);
        if mode == AggregateMode::Partial {
            return Ok(partial);
        }
        Ok(Arc::new(AggregateExec::try_new(
            mode,
            group_by.as_final(),
            aggregates,
            vec![None],
            partial,
            schema,
        )?))
    }

    #[tokio::test]
    async fn a_grouped_aggregation_returns_no_rows_and_a_global_one_its_row_over_an_empty_input()
    -> Result<()> {
        let input = left(true)?;
        let key = || -> Vec<(Arc<dyn PhysicalExpr>, String)> {
            vec![(Arc::new(Column::new("l_key", 0)), "l_key".to_string())]
        };
        let null = || -> Vec<(Arc<dyn PhysicalExpr>, String)> {
            vec![(
                Arc::new(Literal::new(ScalarValue::Int32(None))),
                "l_key".to_string(),
            )]
        };
        let grouped = PhysicalGroupBy::new_single(key());
        // GROUPING SETS ((l_key)), and ROLLUP (l_key), which also groups by the empty set.
        let one_set = PhysicalGroupBy::new(key(), null(), vec![vec![false]], true);
        let rollup = PhysicalGroupBy::new(key(), null(), vec![vec![false], vec![true]], true);
        for mode in [
            AggregateMode::Partial,
            AggregateMode::Final,
            AggregateMode::FinalPartitioned,
            AggregateMode::Single,
            AggregateMode::SinglePartitioned,
        ] {
            for (group_by, folds) in [
                (grouped.clone(), true),
                (one_set.clone(), true),
                (rollup.clone(), false),
                (PhysicalGroupBy::default(), false),
            ] {
                let plan = aggregate(Arc::clone(&input), group_by, mode)?;
                let folded = optimize(&plan)?;
                match folds {
                    true => assert!(folded.is::<EmptyExec>(), "{mode:?}: {}", show(&folded)),
                    false => {
                        assert!(Arc::ptr_eq(&folded, &plan), "{mode:?}: {}", show(&folded));
                    }
                }
                assert_same_rows(&plan, &folded).await?;
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_union_keeps_the_inputs_that_return_rows_and_its_schema() -> Result<()> {
        let schema = schema("l");
        let union = UnionExec::try_new;
        // Empty first: the union's columns are named as its first input's are.
        let renamed = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Utf8, true),
        ]));
        for (inputs, kept) in [
            (vec![empty(&schema), rows(&schema)?], 1),
            (vec![rows(&schema)?, empty(&schema), rows(&schema)?], 2),
            (vec![empty(&renamed), rows(&schema)?], 1),
            (vec![empty(&schema), empty(&schema)], 0),
        ] {
            let plan = union(inputs)?;
            let folded = optimize(&plan)?;
            assert!(!Arc::ptr_eq(&folded, &plan));
            let inputs = folded
                .downcast_ref::<UnionExec>()
                .map_or(1, |union| union.inputs().len());
            match kept {
                0 => assert!(folded.is::<EmptyExec>()),
                kept => assert_eq!(inputs, kept, "{}", show(&folded)),
            }
            // Each input has one partition, and an empty union keeps the union's.
            let partitions = match kept {
                0 => plan.output_partitioning().partition_count(),
                kept => kept,
            };
            assert_eq!(folded.output_partitioning().partition_count(), partitions);
            assert_same_rows(&plan, &folded).await?;
        }
        // A union casts each input to its schema, so an input left over that holds no nulls is
        // nullable as the union is, and the in-memory scan without rows is empty.
        let required = Arc::new(Schema::new(vec![
            Field::new("l_key", DataType::Int32, false),
            Field::new("l_value", DataType::Utf8, false),
        ]));
        let constant = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr {
                    expr: Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
                    alias: "l_key".to_string(),
                },
                ProjectionExpr {
                    expr: Arc::new(Literal::new(ScalarValue::Utf8(Some("v".to_string())))),
                    alias: "l_value".to_string(),
                },
            ],
            Arc::new(PlaceholderRowExec::new(Arc::new(Schema::empty()))),
        )?);
        let plan = union(vec![
            empty(&schema),
            MemorySourceConfig::try_new_exec(&[vec![]], required, None)?,
            constant,
        ])?;
        let folded = optimize(&plan)?;
        assert!(!folded.is::<UnionExec>(), "{}", show(&folded));
        assert_same_rows(&plan, &folded).await?;
        Ok(())
    }

    #[tokio::test]
    async fn an_interleave_keeps_the_inputs_that_return_rows() -> Result<()> {
        let schema = schema("l");
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("l_key", 0));
        let hashed = |input: Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(RepartitionExec::try_new(
                input,
                Partitioning::Hash(vec![Arc::clone(&key)], 4),
            )?))
        };
        let plan: Arc<dyn ExecutionPlan> = Arc::new(InterleaveExec::try_new(vec![
            hashed(rows(&schema)?)?,
            hashed(empty(&schema))?,
            hashed(rows(&schema)?)?,
        ])?);
        let folded = optimize(&plan)?;
        let inputs = folded
            .downcast_ref::<InterleaveExec>()
            .map(|interleave| interleave.inputs().len());
        assert_eq!(inputs, Some(2), "{}", show(&folded));
        assert_eq!(folded.output_partitioning(), plan.output_partitioning());
        assert_eq!(folded.schema(), plan.schema());
        // The exchange of no rows stays where it hashes them, and a join over it returns none.
        let exchange = hashed(empty(&schema))?;
        assert!(Arc::ptr_eq(&optimize(&exchange)?, &exchange));
        let join = hash_join(exchange, right(false)?, JoinType::Inner, None)?;
        assert!(optimize(&join)?.is::<EmptyExec>());
        Ok(())
    }

    /// An operator this rule does not know: it returns its input's rows, delegating downcasts to
    /// its input if `delegates`, and is unbounded if `unbounded`.
    #[derive(Debug)]
    struct Opaque {
        input: Arc<dyn ExecutionPlan>,
        delegates: bool,
        properties: Arc<PlanProperties>,
    }

    impl Opaque {
        fn new(input: Arc<dyn ExecutionPlan>, delegates: bool, unbounded: bool) -> Arc<Self> {
            let properties = PlanProperties::new(
                EquivalenceProperties::new(input.schema()),
                input.output_partitioning().clone(),
                EmissionType::Incremental,
                match unbounded {
                    true => Boundedness::Unbounded {
                        requires_infinite_memory: false,
                    },
                    false => Boundedness::Bounded,
                },
            );
            Arc::new(Self {
                input,
                delegates,
                properties: Arc::new(properties),
            })
        }
    }

    impl DisplayAs for Opaque {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            write!(f, "Opaque")
        }
    }

    impl ExecutionPlan for Opaque {
        fn name(&self) -> &str {
            "Opaque"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
            self.delegates.then_some(self.input.as_ref())
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let (Some(input), true) = (children.pop(), children.is_empty()) else {
                return internal_err!("Opaque has one input");
            };
            Ok(Opaque::new(
                input,
                self.delegates,
                self.properties.boundedness.is_unbounded(),
            ))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            self.input.execute(partition, context)
        }
    }

    #[tokio::test]
    async fn operators_this_rule_does_not_know_stop_what_it_folds() -> Result<()> {
        let filter_of = |input: Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>> {
            let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("l_key", 0));
            Ok(Arc::new(FilterExec::try_new(
                Arc::new(datafusion::physical_expr::expressions::IsNotNullExpr::new(
                    key,
                )),
                input,
            )?))
        };
        // The filter below the unknown operator is folded; the operator and the one above it
        // are kept.
        let plan = filter_of(Opaque::new(filter_of(left(true)?)?, false, false))?;
        let folded = optimize(&plan)?;
        assert!(folded.is::<FilterExec>(), "{}", show(&folded));
        assert!(folded.children()[0].children()[0].is::<EmptyExec>());
        // A wrapper of an empty relation that delegates downcasts to it is not empty.
        let wrapped = filter_of(Opaque::new(left(true)?, true, false))?;
        assert!(Arc::ptr_eq(&optimize(&wrapped)?, &wrapped));
        // A join is not folded if that would drop an input that holds an unknown operator, or
        // one that writes, or one that never ends.
        let sink = Arc::new(MemSink::try_new(
            vec![Arc::new(tokio::sync::RwLock::new(vec![]))],
            schema("r"),
        )?);
        let write =
            Arc::new(DataSinkExec::new(right(false)?, sink, None)) as Arc<dyn ExecutionPlan>;
        for kept in [
            Opaque::new(right(false)?, false, false) as Arc<dyn ExecutionPlan>,
            Opaque::new(right(false)?, false, true),
            Arc::new(CrossJoinExec::new(right(false)?, Arc::clone(&write))),
        ] {
            let join = Arc::new(CrossJoinExec::new(left(true)?, kept)) as Arc<dyn ExecutionPlan>;
            assert!(Arc::ptr_eq(&optimize(&join)?, &join), "{}", show(&join));
        }
        // A write of no rows still writes, and so do explaining and analyzing it.
        let write = Arc::new(DataSinkExec::new(
            left(true)?,
            Arc::new(MemSink::try_new(
                vec![Arc::new(tokio::sync::RwLock::new(vec![]))],
                schema("l"),
            )?),
            None,
        )) as Arc<dyn ExecutionPlan>;
        assert!(Arc::ptr_eq(&optimize(&write)?, &write));
        Ok(())
    }

    #[tokio::test]
    async fn a_row_of_a_placeholder_or_an_in_memory_scan_with_rows_is_not_empty() -> Result<()> {
        let placeholder: Arc<dyn ExecutionPlan> = Arc::new(PlaceholderRowExec::new(schema("l")));
        for input in [placeholder, left(false)?] {
            let join = hash_join(input, right(false)?, JoinType::Inner, None)?;
            assert!(Arc::ptr_eq(&optimize(&join)?, &join));
        }
        // An in-memory scan of batches without rows is empty.
        let none = MemorySourceConfig::try_new_exec(
            &[vec![RecordBatch::new_empty(schema("l"))], vec![]],
            schema("l"),
            None,
        )?;
        let join = hash_join(none, right(false)?, JoinType::Inner, None)?;
        assert!(optimize(&join)?.is::<EmptyExec>());
        Ok(())
    }

    /// Runs every rule of a session's physical optimizer over `plan`, as planning does.
    fn optimize_fully(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let config = ConfigOptions::default();
        let mut plan = plan;
        for rule in get_physical_optimizers(PhysicalOptimizerOptions {
            enable_join_reorder: true,
            ..Default::default()
        }) {
            plan = rule.optimize(plan, &config)?;
        }
        Ok(plan)
    }

    #[tokio::test]
    async fn a_plan_over_a_join_with_an_empty_build_side_runs_no_join_and_reads_no_table()
    -> Result<()> {
        // SELECT l_key, count(l_value) FROM l JOIN r ON l_key = r_key GROUP BY l_key, then the
        // same without grouping, and an outer join that keeps the rows of `l`, with `r` empty.
        let join = || {
            hash_join(
                right(true)?,
                left(false)?,
                JoinType::Inner,
                Some(vec![2, 3]),
            )
        };
        let key = || -> Vec<(Arc<dyn PhysicalExpr>, String)> {
            vec![(Arc::new(Column::new("l_key", 0)), "l_key".to_string())]
        };
        let grouped = aggregate(
            join()?,
            PhysicalGroupBy::new_single(key()),
            AggregateMode::FinalPartitioned,
        )?;
        let plan = optimize_fully(Arc::clone(&grouped))?;
        assert!(!contains::<DataSourceExec>(&plan)?, "{}", show(&plan));
        assert!(!is_join(&plan)?, "{}", show(&plan));
        assert!(rows_of(&plan).await?.is_empty());

        let global = aggregate(join()?, PhysicalGroupBy::default(), AggregateMode::Final)?;
        let plan = optimize_fully(Arc::clone(&global))?;
        assert!(!contains::<DataSourceExec>(&plan)?, "{}", show(&plan));
        assert!(!is_join(&plan)?, "{}", show(&plan));
        assert_eq!(rows_of(&plan).await?, ["0"]);

        let outer = hash_join(left(false)?, right(true)?, JoinType::Left, None)?;
        let plan = optimize_fully(Arc::clone(&outer))?;
        assert!(!is_join(&plan)?, "{}", show(&plan));
        assert_same_rows(&outer, &plan).await?;
        Ok(())
    }
}
