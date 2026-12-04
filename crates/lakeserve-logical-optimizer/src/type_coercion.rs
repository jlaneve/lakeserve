//! [CREDIT]: https://github.com/apache/datafusion/blob/c18e5d974c49382ba892fa9f89ce71d3aa0ab8ae/datafusion/optimizer/src/analyzer/type_coercion.rs
//!
//! Spark-compatible type coercion for Lakeserve's logical analyzer.
//!
//! Spark implements type coercion as Catalyst analyzer rules in the `Resolution` batch.
//! `Analyzer.scala` is `AnsiTypeCoercion.typeCoercionRules` when ANSI mode is enabled, otherwise
//! `TypeCoercion.typeCoercionRules`, and inserts into `Batch("Resolution", fixedPoint, ...)`.
//!
//! Spark reference points, in Spark 4.1's
//! [`sql/catalyst/.../analysis`](https://github.com/apache/spark/tree/v4.1.0/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/analysis):
//! - `Analyzer.scala`: the `Resolution` batch and the coercion rules it runs
//! - `TypeCoercion.scala`, `AnsiTypeCoercion.scala` and `TypeCoercionBase.scala`: the rules
//! - `resolver/CoercesExpressionTypes.scala`: coercion in the single-pass resolver
//!
//! This rule starts from DataFusion's analyzer coercion and keeps DataFusion behavior where it is
//! already more permissive than Spark. Lakeserve-specific changes should only add cases Spark
//! accepts but DataFusion rejects, or resolve conflicts in favor of Spark semantics, except for the
//! intentional divergences below.
//!
//! # Intentional divergences from Spark
//!
//! Lakeserve diverges from Spark only when correctness is preserved: to fix Spark's bugs or
//! incorrect errors, to replace undesirable Spark inconsistencies with more consistent behavior
//! within Lakeserve, or as a deliberate design choice. Each divergence below states which.
//!
//! - Explicit casts: `CAST(expr AS type)` supports some casts that Spark rejects.
//! - `IN` lists of constants that a cast between TIMESTAMP_NTZ and TIMESTAMP is compared with match
//!   like an `OR` of `=` comparisons, which replaces an inconsistency within Spark. Spark converts
//!   only one-value lists to `=` and unwraps the cast for them, but compares longer lists with the
//!   cast value, so the two forms can disagree for wall-clock times in DST gaps and overlaps.
//! - A TIMESTAMP cast to TIMESTAMP_NTZ and compared with a TIMESTAMP_NTZ constant that is a
//!   wall-clock time repeated in a DST overlap is compared per row, which fixes a Spark bug.
//!   Spark's `UnwrapCastInBinaryComparison` compares the TIMESTAMP with the earlier instant only,
//!   which drops the rows of the later one.

use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

use arrow::compute::can_cast_types;
use arrow::datatypes::{DataType, Field, IntervalUnit, Schema, TimeUnit};
use arrow::temporal_conversions::SECONDS_IN_DAY;
use datafusion::optimizer::AnalyzerRule;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion, TreeNodeRewriter};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, DataFusionError, Result, ScalarValue, TableReference, exec_err,
    internal_datafusion_err, internal_err, not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion_expr::expr::{
    self, AggregateFunctionParams, Alias, Between, BinaryExpr, Case, Exists, HigherOrderFunction,
    InList, InSubquery, Like, ScalarFunction, SetComparison, Sort, WindowFunction,
    in_subquery_tuple_values,
};
use datafusion_expr::expr_rewriter::{NamePreserver, coerce_plan_expr_for_schema};
use datafusion_expr::expr_schema::{cast_subquery, cast_subquery_columns};
use datafusion_expr::logical_plan::Subquery;
use datafusion_expr::type_coercion::functions::{
    UDFCoercionExt, fields_with_udf, value_fields_with_higher_order_udf_and_lambdas,
};
use datafusion_expr::type_coercion::other::get_coerce_type_for_case_expression;
use datafusion_expr::type_coercion::{is_datetime, is_interval, is_signed_numeric, is_timestamp};
use datafusion_expr::utils::merge_schema;
// DataFusion's MERGE statement is coerced as in DataFusion, though Lakeserve does not create it.
#[expect(clippy::disallowed_types)]
use datafusion_expr::{
    AsOfJoin, AsOfMatch, Cast, DmlStatement, Expr, ExprSchemable, Join, Limit, LogicalPlan,
    MaterializedCte, MaterializedCteId, MaterializedCtePlan, MaterializedCteScan, Operator,
    Projection, Union, ValueOrLambda, WindowFrame, WindowFrameBound, WindowFrameUnits, WriteOp,
    is_false, is_not_false, is_not_true, is_not_unknown, is_true, is_unknown, lit, not,
};
use itertools::{Itertools as _, izip};
use lakeserve_common_datafusion::type_coercion::binary_type_coercion::{
    BinaryTypeCoercer, comparison_coercion_with_session_timezone, like_coercion, regex_coercion,
    type_union_coercion,
};
use lakeserve_common_datafusion::utils::datetime::arrow_timezone_label;
use lakeserve_function::scalar::datetime::timestamp_cast::session_wall_clock;

use crate::session_timestamp::convert_session_timestamp_casts;

/// Performs type coercion by determining the schema
/// and performing the expression rewrites.
#[derive(Default, Debug)]
pub struct TypeCoercion {}

impl TypeCoercion {
    pub fn new() -> Self {
        Self {}
    }
}

/// Coerce output schema based upon optimizer config.
fn coerce_output(plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
    if !config.optimizer.expand_views_at_output {
        return Ok(plan);
    }

    let outer_refs = plan.expressions();
    if outer_refs.is_empty() {
        return Ok(plan);
    }

    if let Some(dfschema) = transform_schema_to_nonview(plan.schema()) {
        coerce_plan_expr_for_schema(plan, &dfschema?)
    } else {
        Ok(plan)
    }
}

impl AnalyzerRule for TypeCoercion {
    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
        // Record bare row-count parameter types before coercion makes them indistinguishable
        // from explicit casts. A type inferred elsewhere takes precedence over the default.
        let parameter_fields = plan.get_parameter_fields()?;
        let plan = plan
            .transform_up_with_subqueries(|plan| {
                if !matches!(plan, LogicalPlan::Limit(_)) {
                    return Ok(Transformed::no(plan));
                }
                plan.map_expressions(|expr| match expr {
                    Expr::Placeholder(mut placeholder) if placeholder.field.is_none() => {
                        placeholder.field =
                            parameter_fields.get(&placeholder.id).cloned().flatten();
                        Ok(Transformed::yes(Expr::Placeholder(placeholder)))
                    }
                    expr => Ok(Transformed::no(expr)),
                })
            })?
            .data;

        // recurse
        let transformed_plan = coerce_plan_and_subqueries(plan, config)?;
        let transformed_plan = convert_session_timestamp_casts(transformed_plan, config)?;

        // finish
        coerce_output(transformed_plan, config)
    }

    fn name(&self) -> &str {
        "type_coercion"
    }
}

/// Coerce each node of `plan` and of its subqueries, from the leaves up.
fn coerce_plan_and_subqueries(plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
    static EMPTY_SCHEMA: LazyLock<DFSchema> = LazyLock::new(DFSchema::empty);
    let session_time_zone = config
        .execution
        .time_zone
        .as_ref()
        .map(|time_zone| arrow_timezone_label(time_zone.as_str()));
    let session_time_zone = session_time_zone.as_deref();

    // The schemas that coercion changed: a node above one recomputes its own.
    let mut changed: HashSet<*const DFSchema> = HashSet::new();
    plan.transform_down_up_with_subqueries(
        |plan| match plan {
            // Coercion can change the types of the body, for example the type
            // of a `NULL` column of a `UNION`. Coerce the body first, and give
            // its new schema to the scans before the continuation is coerced.
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) => {
                let body = coerce_plan_and_subqueries(Arc::unwrap_or_clone(cte.cte), config)?;
                let continuation = with_materialized_cte_scan_schema(
                    Arc::unwrap_or_clone(cte.continuation),
                    cte.id,
                    body.schema(),
                )?;
                let continuation = coerce_plan_and_subqueries(continuation, config)?;
                Ok(Transformed::new(
                    LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(MaterializedCte {
                        cte: Arc::new(body),
                        continuation: Arc::new(continuation),
                        ..cte
                    })),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            _ => Ok(Transformed::no(plan)),
        },
        |plan| {
            // A materialized CTE was coerced on the way down, which may have changed the schema of
            // its continuation, and so its own.
            let rebuilt = matches!(
                plan,
                LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(_))
            );
            let inputs_changed = plan
                .inputs()
                .iter()
                .any(|input| changed.contains(&Arc::as_ptr(input.schema())));
            let schema = Arc::clone(plan.schema());
            let plan = analyze_internal(&EMPTY_SCHEMA, plan, session_time_zone, inputs_changed)?;
            if rebuilt || !Arc::ptr_eq(plan.data.schema(), &schema) {
                changed.insert(Arc::as_ptr(plan.data.schema()));
            }
            Ok(plan)
        },
    )
    .map(|t| t.data)
}

// Give the fields of `body_schema` to each scan of the materialized CTE `id`
// in `continuation`, also in subquery expressions. A scan keeps its
// qualifiers.
fn with_materialized_cte_scan_schema(
    continuation: LogicalPlan,
    id: MaterializedCteId,
    body_schema: &DFSchemaRef,
) -> Result<LogicalPlan> {
    continuation
        .transform_down_with_subqueries(|node| match node {
            // A nested occurrence of the same CTE owns the scans below it.
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(ref nested))
                if nested.id == id =>
            {
                Ok(Transformed::new(node, false, TreeNodeRecursion::Jump))
            }
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(scan))
                if scan.id == id && scan.schema.inner() != body_schema.inner() =>
            {
                let qualifiers = scan.schema.iter().map(|(q, _)| q.cloned()).collect();
                let schema = DFSchema::from_field_specific_qualified_schema(
                    qualifiers,
                    body_schema.inner(),
                )?
                .with_functional_dependencies(body_schema.functional_dependencies().clone())?;
                Ok(Transformed::yes(LogicalPlan::MaterializedCte(
                    MaterializedCtePlan::Scan(MaterializedCteScan {
                        schema: Arc::new(schema),
                        ..scan
                    }),
                )))
            }
            _ => Ok(Transformed::no(node)),
        })
        .map(|t| t.data)
}

/// use the external schema to handle the correlated subqueries case
///
/// Assumes that children have already been optimized, and that `inputs_changed` tells whether
/// that changed the schema of any of them.
fn analyze_internal(
    external_schema: &DFSchema,
    plan: LogicalPlan,
    session_time_zone: Option<&str>,
    inputs_changed: bool,
) -> Result<Transformed<LogicalPlan>> {
    // get schema representing all available input fields. This is used for data type
    // resolution only, so order does not matter here
    let mut schema = merge_schema(&plan.inputs());

    if let LogicalPlan::TableScan(ts) = &plan {
        let source_schema =
            DFSchema::try_from_qualified_schema(ts.table_name.clone(), &ts.source.schema())?;
        schema.merge(&source_schema);
    }

    // MERGE expressions (ON / WHEN clauses) reference the target table, which
    // is not one of `plan.inputs()`. Use the operation's visible qualifier
    // when adding its target schema.
    if let Some(merge_schema) = merge_into_schema(&plan)? {
        schema = merge_schema;
    }

    // merge the outer schema for correlated subqueries
    // like case:
    // select t2.c2 from t1 where t1.c1 in (select t2.c1 from t2 where t2.c2=t1.c3)
    schema.merge(external_schema);

    // Coerce filter predicates to boolean (handles `WHERE NULL`)
    let plan = if let LogicalPlan::Filter(mut filter) = plan {
        filter.predicate = filter.predicate.cast_to(&DataType::Boolean, &schema)?;
        LogicalPlan::Filter(filter)
    } else {
        plan
    };

    let mut expr_rewrite =
        TypeCoercionRewriter::new(&schema).with_session_time_zone(session_time_zone);

    let name_preserver = NamePreserver::new(&plan);
    let mut coerce_expr = |expr: Expr| {
        let original_name = name_preserver.save(&expr);

        // A lambda variable carries the field recorded when the plan was built, which
        // need not be the one its function derives from the arguments. Resolve them
        // before coercing, so lambda bodies are coerced against the types they receive.
        let expr = if expr.exists(|e| Ok(matches!(e, Expr::HigherOrderFunction(_))))? {
            expr.resolve_lambda_variables(&schema)?.data
        } else {
            expr
        };

        expr.rewrite(&mut expr_rewrite)
            .map(|transformed| transformed.update_data(|e| original_name.restore(e)))
    };

    // apply coercion rewrite all expressions in the plan individually
    let plan = plan.map_expressions(|expr| {
        // Preserve the names of grouping set members, not of the grouping set itself.
        // An aliased grouping set is no longer recognized as a grouping set.
        if let Expr::GroupingSet(_) = &expr {
            expr.map_children(&mut coerce_expr)
        } else {
            coerce_expr(expr)
        }
    })?;
    let expressions_changed = plan.transformed;
    // some plans need extra coercion after their expressions are coerced
    plan.map_data(|plan| expr_rewrite.coerce_plan(plan))?
        // recompute the schema after the expressions have been rewritten as the types may have
        // changed. A projection whose expressions and input are as they were keeps its schema:
        // recomputing it resolves every column again, which dominates planning a wide table.
        .map_data(|plan| {
            if !expressions_changed && !inputs_changed && matches!(plan, LogicalPlan::Projection(_))
            {
                Ok(plan)
            } else {
                plan.recompute_schema()
            }
        })
}

/// Rewrite expressions to apply type coercion.
pub struct TypeCoercionRewriter<'a> {
    pub(crate) schema: &'a DFSchema,
    session_time_zone: Option<&'a str>,
}

impl<'a> TypeCoercionRewriter<'a> {
    /// Create a new [`TypeCoercionRewriter`] with a provided schema
    /// representing both the inputs and output of the [`LogicalPlan`] node.
    pub fn new(schema: &'a DFSchema) -> Self {
        Self {
            schema,
            session_time_zone: None,
        }
    }

    pub(crate) fn with_session_time_zone(mut self, session_time_zone: Option<&'a str>) -> Self {
        self.session_time_zone = session_time_zone;
        self
    }

    /// Coerce the [`LogicalPlan`].
    ///
    /// Refer to [`TypeCoercionRewriter::coerce_join`] and [`TypeCoercionRewriter::coerce_union`]
    /// for type-coercion approach.
    pub fn coerce_plan(&mut self, plan: LogicalPlan) -> Result<LogicalPlan> {
        match plan {
            LogicalPlan::Join(join) => self.coerce_join(join),
            LogicalPlan::AsOfJoin(join) => self.coerce_asof_join(join),
            LogicalPlan::Union(union) => Self::coerce_union(union),
            LogicalPlan::Limit(limit) => Self::coerce_limit(limit),
            LogicalPlan::Dml(dml) => self.coerce_dml(dml),
            _ => Ok(plan),
        }
    }

    #[expect(clippy::disallowed_types)]
    fn coerce_dml(&self, mut dml: DmlStatement) -> Result<LogicalPlan> {
        let WriteOp::MergeInto(merge_op) = &dml.op else {
            return Ok(LogicalPlan::Dml(dml));
        };

        let target_schema =
            DFSchema::try_from_qualified_schema(dml.table_name.clone(), &dml.target.schema())?;
        let mut merge_op = (**merge_op).clone();
        merge_op.on = self.coerce_predicate(merge_op.on, "MERGE ON condition")?;
        for clause in &mut merge_op.clauses {
            clause.predicate = clause
                .predicate
                .take()
                .map(|expr| self.coerce_predicate(expr, "MERGE WHEN condition"))
                .transpose()?;

            match &mut clause.action {
                datafusion_expr::dml::MergeIntoAction::Update(assignments) => {
                    for (column, value) in assignments {
                        let field = target_schema.field_with_unqualified_name(column)?;
                        *value = value.clone().cast_to(field.data_type(), self.schema)?;
                    }
                }
                datafusion_expr::dml::MergeIntoAction::Insert { columns, values } => {
                    if columns.is_empty() {
                        for (value, field) in values.iter_mut().zip(target_schema.fields()) {
                            *value = value.clone().cast_to(field.data_type(), self.schema)?;
                        }
                    } else {
                        for (column, value) in columns.iter().zip(values) {
                            let field = target_schema.field_with_unqualified_name(column)?;
                            *value = value.clone().cast_to(field.data_type(), self.schema)?;
                        }
                    }
                }
                datafusion_expr::dml::MergeIntoAction::Delete => {}
            }
        }
        dml.op = WriteOp::MergeInto(Box::new(merge_op));
        Ok(LogicalPlan::Dml(dml))
    }

    /// Coerce join equality expressions and join filter
    ///
    /// Joins must be treated specially as their equality expressions are stored
    /// as a parallel list of left and right expressions, rather than a single
    /// equality expression
    ///
    /// For example, on_exprs like `t1.a = t2.b AND t1.x = t2.y` will be stored
    /// as a list of `(t1.a, t2.b), (t1.x, t2.y)`
    pub fn coerce_join(&mut self, mut join: Join) -> Result<LogicalPlan> {
        join.on = join
            .on
            .into_iter()
            .map(|(lhs, rhs)| {
                // coerce the arguments as though they were a single binary equality
                // expression
                let left_schema = join.left.schema();
                let right_schema = join.right.schema();
                let (lhs, rhs) =
                    self.coerce_binary_op(lhs, left_schema, Operator::Eq, rhs, right_schema)?;
                Ok((lhs, rhs))
            })
            .collect::<Result<Vec<_>>>()?;

        // Join filter must be boolean
        join.filter = join
            .filter
            .map(|expr| self.coerce_predicate(expr, "Join condition"))
            .transpose()?;

        Ok(LogicalPlan::Join(join))
    }

    /// Coerce ASOF equality and ordered match expressions across input schemas.
    pub fn coerce_asof_join(&mut self, mut join: AsOfJoin) -> Result<LogicalPlan> {
        join.on = join
            .on
            .into_iter()
            .map(|(left, right)| {
                self.coerce_binary_op(
                    left,
                    join.left.schema(),
                    Operator::Eq,
                    right,
                    join.right.schema(),
                )
            })
            .collect::<Result<_>>()?;
        let (left, right) = self.coerce_binary_op(
            join.match_condition.left,
            join.left.schema(),
            join.match_condition.op,
            join.match_condition.right,
            join.right.schema(),
        )?;
        join.match_condition = Box::new(AsOfMatch {
            left,
            op: join.match_condition.op,
            right,
        });
        Ok(LogicalPlan::AsOfJoin(join))
    }

    /// Coerce the union’s inputs to a common schema compatible with all inputs.
    /// This occurs after wildcard expansion and the coercion of the input expressions.
    pub fn coerce_union(union_plan: Union) -> Result<LogicalPlan> {
        let union_schema = Arc::new(coerce_union_schema_with_schema(
            &union_plan.inputs,
            &union_plan.schema,
        )?);
        let new_inputs = union_plan
            .inputs
            .into_iter()
            .map(|p| {
                let plan = coerce_plan_expr_for_schema(Arc::unwrap_or_clone(p), &union_schema)?;
                match plan {
                    LogicalPlan::Projection(Projection { expr, input, .. }) => Ok(Arc::new(
                        project_with_column_index(expr, input, Arc::clone(&union_schema))?,
                    )),
                    other_plan => Ok(Arc::new(other_plan)),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(LogicalPlan::Union(Union {
            inputs: new_inputs,
            schema: union_schema,
        }))
    }

    /// Coerce the fetch and skip expression to Int64 type.
    fn coerce_limit(limit: Limit) -> Result<LogicalPlan> {
        fn coerce_limit_expr(expr: Expr, schema: &DFSchema, expr_name: &str) -> Result<Expr> {
            let dt = expr.get_type(schema)?;
            if dt.is_integer() || dt.is_null() {
                expr.cast_to(&DataType::Int64, schema)
            } else {
                plan_err!("Expected {expr_name} to be an integer or null, but got {dt}")
            }
        }

        let empty_schema = DFSchema::empty();
        let new_fetch = limit
            .fetch
            .map(|expr| coerce_limit_expr(*expr, &empty_schema, "LIMIT"))
            .transpose()?;
        let new_skip = limit
            .skip
            .map(|expr| coerce_limit_expr(*expr, &empty_schema, "OFFSET"))
            .transpose()?;
        Ok(LogicalPlan::Limit(Limit {
            input: limit.input,
            fetch: new_fetch.map(Box::new),
            skip: new_skip.map(Box::new),
        }))
    }

    fn coerce_predicate(&self, expr: Expr, description: &str) -> Result<Expr> {
        let expr_type = expr.get_type(self.schema)?;
        match expr_type {
            DataType::Boolean => Ok(expr),
            DataType::Null => expr.cast_to(&DataType::Boolean, self.schema),
            other => {
                plan_err!("{description} must be boolean type, but got {other:?}")
            }
        }
    }

    fn coerce_binary_op(
        &self,
        left: Expr,
        left_schema: &DFSchema,
        op: Operator,
        right: Expr,
        right_schema: &DFSchema,
    ) -> Result<(Expr, Expr)> {
        let left_data_type = left.get_type(left_schema)?;
        let right_data_type = right.get_type(right_schema)?;
        let (left_type, right_type) =
            BinaryTypeCoercer::new(&left_data_type, &op, &right_data_type)
                .with_session_time_zone(self.session_time_zone)
                .get_input_types()?;
        let left_cast_ok = can_cast_types(&left_data_type, &left_type);
        let right_cast_ok = can_cast_types(&right_data_type, &right_type);

        // handle special cases for
        // * Date +/- int => Date
        // * Date + time => Timestamp
        let left_expr = if !left_cast_ok {
            Self::coerce_date_time_math_op(left, &op, &left_data_type, &left_type, &right_type)?
        } else {
            self.cast_operand(left, &op, &left_data_type, &left_type, left_schema)?
        };

        let right_expr = if !right_cast_ok {
            Self::coerce_date_time_math_op(right, &op, &right_data_type, &right_type, &left_type)?
        } else {
            self.cast_operand(right, &op, &right_data_type, &right_type, right_schema)?
        };

        Ok((left_expr, right_expr))
    }

    /// Casts an operand of `op` to `target_type`. Spark subtracts TIMESTAMP_NTZ mixed with
    /// TIMESTAMP as wall-clock times, so the TIMESTAMP operand takes its wall-clock time in the
    /// session time zone.
    fn cast_operand(
        &self,
        expr: Expr,
        op: &Operator,
        data_type: &DataType,
        target_type: &DataType,
        schema: &DFSchema,
    ) -> Result<Expr> {
        match (op, data_type, target_type, self.session_time_zone) {
            (
                Operator::Minus,
                DataType::Timestamp(_, Some(_)),
                DataType::Timestamp(_, None),
                Some(timezone),
            ) => Ok(session_wall_clock(expr, target_type, timezone)),
            _ => expr.cast_to(target_type, schema),
        }
    }

    fn coerce_date_time_math_op(
        expr: Expr,
        op: &Operator,
        left_current_type: &DataType,
        left_target_type: &DataType,
        right_target_type: &DataType,
    ) -> Result<Expr, DataFusionError> {
        use DataType::*;

        fn cast(expr: Expr, target_type: DataType) -> Expr {
            Expr::Cast(Cast::new(Box::new(expr), target_type))
        }

        fn time_to_nanos(expr: Expr, expr_type: &DataType) -> Result<Expr, DataFusionError> {
            let expr = match expr_type {
                Time32(TimeUnit::Second) => {
                    cast(cast(expr, Int32), Int64) * lit(ScalarValue::Int64(Some(1_000_000_000)))
                }
                Time32(TimeUnit::Millisecond) => {
                    cast(cast(expr, Int32), Int64) * lit(ScalarValue::Int64(Some(1_000_000)))
                }
                Time64(TimeUnit::Microsecond) => {
                    cast(expr, Int64) * lit(ScalarValue::Int64(Some(1_000)))
                }
                Time64(TimeUnit::Nanosecond) => cast(expr, Int64),
                t => return internal_err!("Unexpected time data type {t}"),
            };

            Ok(expr)
        }

        let e = match (
            &op,
            &left_current_type,
            &left_target_type,
            &right_target_type,
        ) {
            // int +/- date => date
            (
                Operator::Plus | Operator::Minus,
                Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64,
                Interval(IntervalUnit::MonthDayNano),
                Date32 | Date64,
            ) => {
                // cast to i64 first
                let expr = match *left_current_type {
                    Int64 => expr,
                    _ => cast(expr, Int64),
                };
                // next, multiply by 86400 to get seconds
                let expr = expr * lit(ScalarValue::from(SECONDS_IN_DAY));
                // cast to duration
                let expr = cast(expr, Duration(TimeUnit::Second));
                // finally cast to interval
                cast(expr, Interval(IntervalUnit::MonthDayNano))
            }
            // For arrow to do date + time arithmetic, date must be cast to Timestamp(Nanosecond)
            // and time cast to Duration(Nanosecond) (they must be the same time unit).
            //
            // For Time32/64 we first need to cast to an Int64, convert that to nanoseconds based
            // on the time unit, then cast that to duration.
            //
            // Time + date -> timestamp or
            (
                Operator::Plus | Operator::Minus,
                Time32(_) | Time64(_),
                Duration(TimeUnit::Nanosecond),
                Timestamp(TimeUnit::Nanosecond, None),
            ) => {
                // cast to int64, convert to nanoseconds
                let expr = time_to_nanos(expr, left_current_type)?;
                // cast to duration
                cast(expr, Duration(TimeUnit::Nanosecond))
            }
            // Similar to above, for arrow to do time - time we need to convert to an interval.
            // To do that we first need to cast to an Int64, convert that to nanoseconds based
            // on the time unit, then cast that to duration, then finally cast to an interval.
            //
            // Time - time -> timestamp
            (
                Operator::Plus | Operator::Minus,
                Time32(_) | Time64(_),
                Interval(IntervalUnit::MonthDayNano),
                Interval(IntervalUnit::MonthDayNano),
            ) => {
                // cast to int64, convert to nanoseconds
                let expr = time_to_nanos(expr, left_current_type)?;
                // cast to duration
                let expr = cast(expr, Duration(TimeUnit::Nanosecond));
                // finally cast to interval
                cast(expr, Interval(IntervalUnit::MonthDayNano))
            }
            _ => {
                return plan_err!(
                    "Cannot automatically convert {left_current_type} to {left_target_type}"
                );
            }
        };

        Ok(e)
    }

    /// Coerce the value and pattern expressions of a string pattern matching
    /// expression (`LIKE`, `ILIKE` or `SIMILAR TO`) to a common type using
    /// the provided coercion rules. `LIKE` can preserve a dictionary-encoded
    /// value expression, while regex array kernels require both operands to
    /// have the same physical string type.
    fn coerce_like_operands(
        &self,
        expr: Expr,
        pattern: Expr,
        coercion: fn(&DataType, &DataType) -> Option<DataType>,
        op_name: &str,
        preserve_utf8_dictionary: bool,
    ) -> Result<(Box<Expr>, Box<Expr>)> {
        let left_type = expr.get_type(self.schema)?;
        let right_type = pattern.get_type(self.schema)?;
        let coerced_type = coercion(&left_type, &right_type).ok_or_else(|| {
            plan_datafusion_err!(
                "There isn't a common type to coerce {left_type} and {right_type} in {op_name} expression"
            )
        })?;
        let expr = match left_type {
            DataType::Dictionary(_, inner)
                if preserve_utf8_dictionary && *inner == DataType::Utf8 =>
            {
                Box::new(expr)
            }
            _ => Box::new(expr.cast_to(&coerced_type, self.schema)?),
        };
        let pattern = Box::new(pattern.cast_to(&coerced_type, self.schema)?);
        Ok((expr, pattern))
    }
}

impl TreeNodeRewriter for TypeCoercionRewriter<'_> {
    type Node = Expr;

    fn f_up(&mut self, expr: Expr) -> Result<Transformed<Expr>> {
        match expr {
            Expr::Unnest(_) => not_impl_err!(
                "Unnest should be rewritten to LogicalPlan::Unnest before type coercion"
            ),
            Expr::ScalarSubquery(Subquery {
                subquery,
                outer_ref_columns,
                spans,
            }) => {
                let new_plan = analyze_internal(
                    self.schema,
                    Arc::unwrap_or_clone(subquery),
                    self.session_time_zone,
                    true,
                )?
                .data;
                Ok(Transformed::yes(Expr::ScalarSubquery(Subquery {
                    subquery: Arc::new(new_plan),
                    outer_ref_columns,
                    spans,
                })))
            }
            Expr::Exists(Exists { subquery, negated }) => {
                let new_plan = analyze_internal(
                    self.schema,
                    Arc::unwrap_or_clone(subquery.subquery),
                    self.session_time_zone,
                    true,
                )?
                .data;
                Ok(Transformed::yes(Expr::Exists(Exists {
                    subquery: Subquery {
                        subquery: Arc::new(new_plan),
                        outer_ref_columns: subquery.outer_ref_columns,
                        spans: subquery.spans,
                    },
                    negated,
                })))
            }
            Expr::InSubquery(InSubquery {
                expr,
                subquery,
                negated,
            }) => {
                let new_plan = analyze_internal(
                    self.schema,
                    Arc::unwrap_or_clone(subquery.subquery),
                    self.session_time_zone,
                    true,
                )?
                .data;
                let new_subquery = Subquery {
                    subquery: Arc::new(new_plan),
                    outer_ref_columns: subquery.outer_ref_columns,
                    spans: subquery.spans,
                };
                let is_tuple = in_subquery_tuple_values(&expr, &new_subquery.subquery)?.is_some();
                match *expr {
                    // Multi-column `(a, b) IN (SELECT x, y ...)`: the tuple is
                    // planned as a `struct` call whose arguments are compared
                    // pairwise with the subquery columns, so coerce each pair.
                    Expr::ScalarFunction(func) if is_tuple => {
                        let (expr, subquery) = coerce_multi_column_in_subquery(
                            func,
                            new_subquery,
                            self.schema,
                            self.session_time_zone,
                        )?;
                        Ok(Transformed::yes(Expr::InSubquery(InSubquery::new(
                            Box::new(expr),
                            subquery,
                            negated,
                        ))))
                    }
                    expr => {
                        let expr_type = expr.get_type(self.schema)?;
                        let subquery_type = new_subquery.subquery.schema().field(0).data_type();
                        let common_type = comparison_coercion_with_session_timezone(
                            &expr_type,
                            subquery_type,
                            self.session_time_zone,
                        )
                        .ok_or(plan_datafusion_err!(
                            "expr type {expr_type} can't cast to {subquery_type} in InSubquery"
                        ))?;
                        Ok(Transformed::yes(Expr::InSubquery(InSubquery::new(
                            Box::new(expr.cast_to(&common_type, self.schema)?),
                            cast_subquery(new_subquery, &common_type)?,
                            negated,
                        ))))
                    }
                }
            }
            Expr::SetComparison(SetComparison {
                expr,
                subquery,
                op,
                quantifier,
            }) => {
                let new_plan = analyze_internal(
                    self.schema,
                    Arc::unwrap_or_clone(subquery.subquery),
                    self.session_time_zone,
                    true,
                )?
                .data;
                let expr_type = expr.get_type(self.schema)?;
                let subquery_type = new_plan.schema().field(0).data_type();
                if (expr_type.is_numeric() && subquery_type.is_string())
                    || (subquery_type.is_numeric() && expr_type.is_string())
                {
                    return plan_err!(
                        "expr type {expr_type} can't cast to {subquery_type} in SetComparison"
                    );
                }
                let common_type = comparison_coercion_with_session_timezone(
                    &expr_type,
                    subquery_type,
                    self.session_time_zone,
                )
                .ok_or(plan_datafusion_err!(
                    "expr type {expr_type} can't cast to {subquery_type} in SetComparison"
                ))?;
                let new_subquery = Subquery {
                    subquery: Arc::new(new_plan),
                    outer_ref_columns: subquery.outer_ref_columns,
                    spans: subquery.spans,
                };
                Ok(Transformed::yes(Expr::SetComparison(SetComparison::new(
                    Box::new(expr.cast_to(&common_type, self.schema)?),
                    cast_subquery(new_subquery, &common_type)?,
                    op,
                    quantifier,
                ))))
            }
            Expr::Not(expr) => Ok(Transformed::yes(not(get_casted_expr_for_bool_op(
                *expr,
                self.schema,
            )?))),
            Expr::IsTrue(expr) => Ok(Transformed::yes(is_true(get_casted_expr_for_bool_op(
                *expr,
                self.schema,
            )?))),
            Expr::IsNotTrue(expr) => Ok(Transformed::yes(is_not_true(
                get_casted_expr_for_bool_op(*expr, self.schema)?,
            ))),
            Expr::IsFalse(expr) => Ok(Transformed::yes(is_false(get_casted_expr_for_bool_op(
                *expr,
                self.schema,
            )?))),
            Expr::IsNotFalse(expr) => Ok(Transformed::yes(is_not_false(
                get_casted_expr_for_bool_op(*expr, self.schema)?,
            ))),
            Expr::IsUnknown(expr) => Ok(Transformed::yes(is_unknown(get_casted_expr_for_bool_op(
                *expr,
                self.schema,
            )?))),
            Expr::IsNotUnknown(expr) => Ok(Transformed::yes(is_not_unknown(
                get_casted_expr_for_bool_op(*expr, self.schema)?,
            ))),
            Expr::Negative(expr) => {
                let data_type = expr.get_type(self.schema)?;
                if data_type.is_null()
                    || is_signed_numeric(&data_type)
                    || is_interval(&data_type)
                    || is_timestamp(&data_type)
                {
                    Ok(Transformed::no(Expr::Negative(expr)))
                } else {
                    plan_err!("Negation only supports numeric, interval and timestamp types")
                }
            }
            Expr::Like(Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
            }) => {
                let op_name = if case_insensitive { "ILIKE" } else { "LIKE" };
                let (expr, pattern) =
                    self.coerce_like_operands(*expr, *pattern, like_coercion, op_name, true)?;
                Ok(Transformed::yes(Expr::Like(Like::new(
                    negated,
                    expr,
                    pattern,
                    escape_char,
                    case_insensitive,
                ))))
            }
            Expr::SimilarTo(Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
            }) => {
                // `SIMILAR TO` is planned as a regex operator, so its operands
                // must be coerced to a common string type using the same
                // coercion rules as the physical regex operators. Otherwise
                // mismatched operand types panic during execution.
                let (expr, pattern) = self.coerce_like_operands(
                    *expr,
                    *pattern,
                    regex_coercion,
                    "SIMILAR TO",
                    false,
                )?;
                Ok(Transformed::yes(Expr::SimilarTo(Like::new(
                    negated,
                    expr,
                    pattern,
                    escape_char,
                    case_insensitive,
                ))))
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                let (left, right) =
                    self.coerce_binary_op(*left, self.schema, op, *right, self.schema)?;
                Ok(Transformed::yes(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(left),
                    op,
                    Box::new(right),
                ))))
            }
            Expr::Between(Between {
                expr,
                negated,
                low,
                high,
            }) => {
                let expr_type = expr.get_type(self.schema)?;
                let low_type = low.get_type(self.schema)?;
                let low_coerced_type = comparison_coercion_with_session_timezone(
                    &expr_type,
                    &low_type,
                    self.session_time_zone,
                )
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Failed to coerce types {expr_type} and {low_type} in BETWEEN expression"
                    )
                })?;
                let high_type = high.get_type(self.schema)?;
                let coercion_type = comparison_coercion_with_session_timezone(
                    &low_coerced_type,
                    &high_type,
                    self.session_time_zone,
                )
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Failed to coerce types {expr_type}, {low_type} and {high_type} in BETWEEN expression"
                        )
                    })?;
                Ok(Transformed::yes(Expr::Between(Between::new(
                    Box::new(expr.cast_to(&coercion_type, self.schema)?),
                    negated,
                    Box::new(low.cast_to(&coercion_type, self.schema)?),
                    Box::new(high.cast_to(&coercion_type, self.schema)?),
                ))))
            }
            Expr::InList(InList {
                expr,
                list,
                negated,
            }) => {
                let expr_data_type = expr.get_type(self.schema)?;
                let list_data_types = list
                    .iter()
                    .map(|list_expr| list_expr.get_type(self.schema))
                    .collect::<Result<Vec<_>>>()?;
                let result_type = list_data_types.iter().try_fold(
                    expr_data_type.clone(),
                    |coerced_type, list_data_type| {
                        comparison_coercion_with_session_timezone(
                            &coerced_type,
                            list_data_type,
                            self.session_time_zone,
                        )
                    },
                );
                match result_type {
                    None => plan_err!(
                        "Can not find compatible types to compare {expr_data_type} with [{}]",
                        list_data_types.iter().join(", ")
                    ),
                    Some(coerced_type) => {
                        // find the coerced type
                        let cast_expr = expr.cast_to(&coerced_type, self.schema)?;
                        let cast_list_expr = list
                            .into_iter()
                            .map(|list_expr| list_expr.cast_to(&coerced_type, self.schema))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(Transformed::yes(Expr::InList(InList::new(
                            Box::new(cast_expr),
                            cast_list_expr,
                            negated,
                        ))))
                    }
                }
            }
            Expr::Case(case) => {
                let case = coerce_case_expression(case, self.schema, self.session_time_zone)?;
                Ok(Transformed::yes(Expr::Case(case)))
            }
            Expr::ScalarFunction(ScalarFunction { func, args }) => {
                let new_expr = coerce_scalar_function_arguments_for_signature(
                    args,
                    self.schema,
                    func.as_ref(),
                )?;
                Ok(Transformed::yes(Expr::ScalarFunction(
                    ScalarFunction::new_udf(func, new_expr),
                )))
            }
            Expr::AggregateFunction(expr::AggregateFunction {
                func,
                params:
                    AggregateFunctionParams {
                        args,
                        distinct,
                        filter,
                        order_by,
                        null_treatment,
                    },
            }) => {
                let new_expr = coerce_arguments_for_signature(args, self.schema, func.as_ref())?;

                let filter = filter
                    .map(|filter| filter.cast_to(&DataType::Boolean, self.schema))
                    .transpose()?
                    .map(Box::new);

                Ok(Transformed::yes(Expr::AggregateFunction(
                    expr::AggregateFunction::new_udf(
                        func,
                        new_expr,
                        distinct,
                        filter,
                        order_by,
                        null_treatment,
                    ),
                )))
            }
            Expr::WindowFunction(window_fun) => {
                let WindowFunction {
                    fun,
                    params:
                        expr::WindowFunctionParams {
                            args,
                            partition_by,
                            order_by,
                            window_frame,
                            filter,
                            null_treatment,
                            distinct,
                        },
                } = *window_fun;
                let window_frame = coerce_window_frame(window_frame, self.schema, &order_by)?;

                let args = match &fun {
                    expr::WindowFunctionDefinition::AggregateUDF(udf) => {
                        coerce_arguments_for_signature(args, self.schema, udf.as_ref())?
                    }
                    expr::WindowFunctionDefinition::WindowUDF(udf) => {
                        coerce_arguments_for_signature(args, self.schema, udf.as_ref())?
                    }
                };

                let filter = filter
                    .map(|filter| filter.cast_to(&DataType::Boolean, self.schema))
                    .transpose()?
                    .map(Box::new);

                let new_expr = Expr::from(WindowFunction {
                    fun,
                    params: expr::WindowFunctionParams {
                        args,
                        partition_by,
                        order_by,
                        window_frame,
                        filter,
                        null_treatment,
                        distinct,
                    },
                });
                Ok(Transformed::yes(new_expr))
            }
            Expr::HigherOrderFunction(HigherOrderFunction { func, args }) => {
                let current_fields = args
                    .iter()
                    .map(|arg| match arg {
                        Expr::Lambda(lambda) => {
                            Ok(ValueOrLambda::Lambda(lambda.body.to_field(self.schema)?.1))
                        }
                        _ => Ok(ValueOrLambda::Value(arg.to_field(self.schema)?.1)),
                    })
                    .collect::<Result<Vec<_>>>()?;

                let new_fields =
                    value_fields_with_higher_order_udf_and_lambdas(&current_fields, func.as_ref())?;

                let new_args = std::iter::zip(args, new_fields)
                    .map(|(arg, new_field)| match (&arg, new_field) {
                        (Expr::Lambda(_lambda), ValueOrLambda::Lambda(_)) => Ok(arg),
                        (Expr::Lambda(_lambda), ValueOrLambda::Value(_)) => internal_err!("value_fields_with_higher_order_udf returned a value for a lambda argument"),
                        (_, ValueOrLambda::Value(new_field)) => arg.cast_to(new_field.data_type(), self.schema),
                        (_, ValueOrLambda::Lambda(_)) => internal_err!("value_fields_with_higher_order_udf returned a lambda for a value argument"),
                    })
                    .collect::<Result<_>>()?;

                Ok(Transformed::yes(Expr::HigherOrderFunction(
                    HigherOrderFunction::new(func, new_args),
                )))
            }
            // TODO: remove the next line after `Expr::Wildcard` is removed
            #[expect(deprecated)]
            Expr::Alias(_)
            | Expr::Column(_)
            | Expr::ScalarVariable(_, _)
            | Expr::Literal(_, _)
            | Expr::IsNotNull(_)
            | Expr::IsNull(_)
            | Expr::Cast(_)
            | Expr::TryCast(_)
            | Expr::Wildcard { .. }
            | Expr::GroupingSet(_)
            | Expr::Placeholder(_)
            | Expr::OuterReferenceColumn(_, _)
            | Expr::Lambda(_)
            | Expr::LambdaVariable(_) => Ok(Transformed::no(expr)),
        }
    }
}

/// Transform a schema to use non-view types for Utf8View and BinaryView
fn transform_schema_to_nonview(dfschema: &DFSchemaRef) -> Option<Result<DFSchema>> {
    let metadata = dfschema.as_arrow().metadata.clone();
    let mut transformed = false;

    let (qualifiers, transformed_fields): (Vec<Option<TableReference>>, Vec<Arc<Field>>) = dfschema
        .iter()
        .map(|(qualifier, field)| match field.data_type() {
            DataType::Utf8View => {
                transformed = true;
                (
                    qualifier.cloned() as Option<TableReference>,
                    Arc::new(Field::new(
                        field.name(),
                        DataType::LargeUtf8,
                        field.is_nullable(),
                    )),
                )
            }
            DataType::BinaryView => {
                transformed = true;
                (
                    qualifier.cloned() as Option<TableReference>,
                    Arc::new(Field::new(
                        field.name(),
                        DataType::LargeBinary,
                        field.is_nullable(),
                    )),
                )
            }
            _ => (
                qualifier.cloned() as Option<TableReference>,
                Arc::clone(field),
            ),
        })
        .unzip();

    if !transformed {
        return None;
    }

    let schema = Schema::new_with_metadata(transformed_fields, metadata);
    Some(DFSchema::from_field_specific_qualified_schema(
        qualifiers,
        &Arc::new(schema),
    ))
}

/// Casts the given `value` to `target_type`. Only `Null` and `Utf8` values are cast.
fn coerce_scalar(target_type: &DataType, value: &ScalarValue) -> Result<ScalarValue> {
    match value {
        // Coerce Utf8 values:
        ScalarValue::Utf8(Some(val)) => ScalarValue::try_from_string(val.clone(), target_type),
        s => {
            if s.is_null() {
                // Coerce `Null` values:
                ScalarValue::try_from(target_type)
            } else {
                // Values except `Utf8`/`Null` variants already have the right type
                // (casted before) since we convert `sqlparser` outputs to `Utf8`
                // for all possible cases. Therefore, we return a clone here.
                Ok(s.clone())
            }
        }
    }
}

/// Coerces `value` to `target_type` in a range-aware fashion. If `target_type` is not wide
/// enough (the value coerces to a wider type in the same family but not to `target_type`),
/// returns a `Null` of `target_type`, which downstream code treats as *unbounded*.
fn coerce_scalar_range_aware(target_type: &DataType, value: &ScalarValue) -> Result<ScalarValue> {
    coerce_scalar(target_type, value).or_else(|err| {
        // If type coercion fails, check if the largest type in family works:
        if let Some(largest_type) = get_widest_type_in_family(target_type) {
            coerce_scalar(largest_type, value).map_or_else(
                |_| exec_err!("Cannot cast {value} to {target_type}"),
                |_| ScalarValue::try_from(target_type),
            )
        } else {
            Err(err)
        }
    })
}

/// The widest type in the family of `given_type`, such as `Int64` for `Int8`, or `None` if
/// `given_type` is already the widest.
fn get_widest_type_in_family(given_type: &DataType) -> Option<&DataType> {
    match given_type {
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => Some(&DataType::UInt64),
        DataType::Int8 | DataType::Int16 | DataType::Int32 => Some(&DataType::Int64),
        DataType::Float16 | DataType::Float32 => Some(&DataType::Float64),
        _ => None,
    }
}

/// Coerces the given (window frame) `bound` to `target_type`.
fn coerce_frame_bound(target_type: &DataType, bound: WindowFrameBound) -> Result<WindowFrameBound> {
    match bound {
        WindowFrameBound::Preceding(v) => {
            coerce_scalar_range_aware(target_type, &v).map(WindowFrameBound::Preceding)
        }
        WindowFrameBound::CurrentRow => Ok(WindowFrameBound::CurrentRow),
        WindowFrameBound::Following(v) => {
            coerce_scalar_range_aware(target_type, &v).map(WindowFrameBound::Following)
        }
    }
}

/// The type that RANGE frame offsets are coerced to for an ORDER BY column of
/// `col_type`, or `None` if there is no offset type to coerce to (the column
/// type has no arithmetic). `None` does not mean the type is unusable in a
/// RANGE frame: a free frame has no offsets, see `supports_free_range_frame`.
fn extract_window_frame_target_type(col_type: &DataType) -> Option<DataType> {
    if col_type.is_numeric()
        || col_type.is_string()
        || col_type.is_binary()
        || col_type.is_null()
        || matches!(
            col_type,
            DataType::List(_)
                | DataType::LargeList(_)
                | DataType::FixedSizeList(_, _)
                | DataType::Boolean
                | DataType::Time32(_)
                | DataType::Time64(_)
        )
    {
        Some(col_type.clone())
    } else if is_datetime(col_type) {
        Some(DataType::Interval(IntervalUnit::MonthDayNano))
    } else if let DataType::Dictionary(_, value_type) = col_type {
        extract_window_frame_target_type(value_type)
    } else if let DataType::RunEndEncoded(_, value_type) = col_type {
        extract_window_frame_target_type(value_type.data_type())
    } else {
        None
    }
}

/// Whether a free RANGE frame (all bounds `UNBOUNDED` or `CURRENT ROW`) can
/// run over an ORDER BY column of `col_type` even though the type has no
/// arithmetic for finite offsets.
///
/// This fallback admits durations and intervals, including encoded values.
/// Admission remains conservative: Arrow peer comparison also supports nested
/// types, but admitting structs and maps requires separate validation.
fn supports_free_range_frame(col_type: &DataType) -> bool {
    match col_type {
        DataType::Duration(_) | DataType::Interval(_) => true,
        DataType::Dictionary(_, value_type) => supports_free_range_frame(value_type),
        DataType::RunEndEncoded(_, value_type) => supports_free_range_frame(value_type.data_type()),
        _ => false,
    }
}

/// Whether `col_type` is a list, possibly behind dictionary or run-end
/// encoding. Free-range fallback still excludes lists conservatively, although
/// Arrow can now find peers for supported list keys.
fn is_list_type(col_type: &DataType) -> bool {
    match col_type {
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => true,
        DataType::Dictionary(_, value_type) => is_list_type(value_type),
        DataType::RunEndEncoded(_, value_type) => is_list_type(value_type.data_type()),
        _ => false,
    }
}

/// Errors if any ORDER BY expression has a type not supported in a free RANGE
/// frame: a type with neither an offset target nor support in the free-range
/// fallback, or a list (see `is_list_type`). These conservative admission rules
/// can be relaxed separately from the nested peer-comparison fix.
fn check_free_range_order_by_types(expressions: &[Sort], schema: &DFSchema) -> Result<()> {
    for sort in expressions {
        let t = sort.expr.get_type(schema)?;
        let supported = supports_free_range_frame(&t)
            || (extract_window_frame_target_type(&t).is_some() && !is_list_type(&t));
        if !supported {
            return plan_err!("RANGE window frames are not supported for ORDER BY type {t}");
        }
    }
    Ok(())
}

// Coerces the given `window_frame` to use appropriate natural types.
// For example, ROWS and GROUPS frames use `UInt64` during calculations.
fn coerce_window_frame(
    window_frame: WindowFrame,
    schema: &DFSchema,
    expressions: &[Sort],
) -> Result<WindowFrame> {
    let mut window_frame = window_frame;
    let target_type = match window_frame.units {
        WindowFrameUnits::Range => {
            let current_types = expressions
                .first()
                .map(|s| s.expr.get_type(schema))
                .transpose()?;
            if let Some(col_type) = current_types {
                let target_type = match extract_window_frame_target_type(&col_type) {
                    // TODO: Check the later keys of a range frame as DataFusion does, if
                    //  Lakeserve's window functions support no more of them than DataFusion's.
                    //  Lakeserve's window functions default to a range frame, and DataFusion 55
                    //  supported it for any later key.
                    // Some(target_type) => {
                    //     if window_frame.free_range() {
                    //         // The first key established the target type above, but
                    //         // every later key also participates in peer comparison.
                    //         check_free_range_order_by_types(&expressions[1..], schema)?;
                    //     }
                    //     target_type
                    // }
                    Some(target_type) => target_type,
                    // A free range frame has no offsets to coerce. Check whether
                    // its ORDER BY types are supported by the free-range fallback.
                    None if window_frame.free_range() => {
                        check_free_range_order_by_types(expressions, schema)?;
                        return Ok(window_frame);
                    }
                    None => {
                        return plan_err!(
                            "RANGE window frames are not supported for ORDER BY type {col_type}"
                        );
                    }
                };
                // A finite offset bound (e.g. `5 PRECEDING`) is computed as
                // `current_value ± offset`, so it is only meaningful for target
                // types that support arithmetic. Other orderable target types can
                // still use free range frames, whose bounds require comparison only.
                // REE arrays are not supported by arrow's numeric kernesl.
                // Tracked at https://github.com/apache/arrow-rs/issues/10891).
                let supports_offset_arithmetic = !matches!(col_type, DataType::RunEndEncoded(_, _))
                    && (target_type.is_numeric() || is_interval(&target_type));
                if !supports_offset_arithmetic && !window_frame.free_range() {
                    return plan_err!(
                        "RANGE with offset PRECEDING/FOLLOWING is not supported for ORDER BY type {target_type}"
                    );
                }
                target_type
            } else {
                return internal_err!("ORDER BY column cannot be empty");
            }
        }
        WindowFrameUnits::Rows | WindowFrameUnits::Groups => DataType::UInt64,
    };
    window_frame.start_bound = coerce_frame_bound(&target_type, window_frame.start_bound)?;
    window_frame.end_bound = coerce_frame_bound(&target_type, window_frame.end_bound)?;
    Ok(window_frame)
}

// Support the `IsTrue` `IsNotTrue` `IsFalse` `IsNotFalse` type coercion.
// The above op will be rewrite to the binary op when creating the physical op.
fn get_casted_expr_for_bool_op(expr: Expr, schema: &DFSchema) -> Result<Expr> {
    let left_type = expr.get_type(schema)?;
    BinaryTypeCoercer::new(&left_type, &Operator::IsDistinctFrom, &DataType::Boolean)
        .get_input_types()?;
    expr.cast_to(&DataType::Boolean, schema)
}

/// Returns `expressions` coerced to types compatible with
/// `signature`, if possible.
///
/// See the module level documentation for more detail on coercion.
fn coerce_arguments_for_signature<F: UDFCoercionExt>(
    expressions: Vec<Expr>,
    schema: &DFSchema,
    func: &F,
) -> Result<Vec<Expr>> {
    let coerced_types = coerced_argument_types(&expressions, schema, func)?;

    expressions
        .into_iter()
        .zip(coerced_types)
        .map(|(expr, data_type)| expr.cast_to(&data_type, schema))
        .collect()
}

/// Coerces scalar function arguments while materializing successful implicit
/// casts of literals. This preserves the literal for subsequent calls to
/// `return_field_from_args` without treating user-written `Cast` or `TryCast`
/// expressions as scalar arguments.
fn coerce_scalar_function_arguments_for_signature<F: UDFCoercionExt>(
    expressions: Vec<Expr>,
    schema: &DFSchema,
    func: &F,
) -> Result<Vec<Expr>> {
    let coerced_types = coerced_argument_types(&expressions, schema, func)?;

    expressions
        .into_iter()
        .zip(coerced_types)
        .map(|(expr, data_type)| coerce_scalar_function_argument(expr, &data_type, schema))
        .collect()
}

fn coerced_argument_types<F: UDFCoercionExt>(
    expressions: &[Expr],
    schema: &DFSchema,
    func: &F,
) -> Result<Vec<DataType>> {
    let current_fields = expressions
        .iter()
        .map(|e| e.to_field(schema).map(|(_, f)| f))
        .collect::<Result<Vec<_>>>()?;

    fields_with_udf(&current_fields, func).map(|fields| {
        fields
            .into_iter()
            .map(|field| field.data_type().clone())
            .collect()
    })
}

fn coerce_scalar_function_argument(
    expr: Expr,
    data_type: &DataType,
    schema: &DFSchema,
) -> Result<Expr> {
    if matches!(&expr, Expr::Cast(_) | Expr::TryCast(_)) && expr.get_type(schema)? == *data_type {
        return Ok(expr);
    }

    let Expr::Literal(value, metadata) = expr else {
        return expr.cast_to(data_type, schema);
    };

    if value.data_type() != *data_type
        && let Ok(value) = value.cast_to(data_type)
    {
        return Ok(Expr::Literal(value, metadata));
    }

    // A failed value cast remains an expression cast so execution produces the
    // same error as before. Since it is no longer a literal at the coerced type,
    // it is reported as `None` in `ReturnFieldArgs::scalar_arguments`.
    Expr::Literal(value, metadata).cast_to(data_type, schema)
}

fn coerce_case_expression(
    case: Case,
    schema: &DFSchema,
    session_time_zone: Option<&str>,
) -> Result<Case> {
    // Given expressions like:
    //
    // CASE a1
    //   WHEN a2 THEN b1
    //   WHEN a3 THEN b2
    //   ELSE b3
    // END
    //
    // or:
    //
    // CASE
    //   WHEN x1 THEN b1
    //   WHEN x2 THEN b2
    //   ELSE b3
    // END
    //
    // Then all aN (a1, a2, a3) must be converted to a common data type in the first example
    // (case-when expression coercion)
    //
    // All xN (x1, x2) must be converted to a boolean data type in the second example
    // (when-boolean expression coercion)
    //
    // And all bN (b1, b2, b3) must be converted to a common data type in both examples
    // (then-else expression coercion)
    //
    // If any fail to find and cast to a common/specific data type, will return error
    //
    // Case-when and when-boolean expression coercions are mutually exclusive: only one of them
    // can occur for a case expression, while then-else expression coercion always occurs.

    // prepare types
    let case_type = case
        .expr
        .as_ref()
        .map(|expr| expr.get_type(schema))
        .transpose()?;
    let then_types = case
        .when_then_expr
        .iter()
        .map(|(_when, then)| then.get_type(schema))
        .collect::<Result<Vec<_>>>()?;
    let else_type = case
        .else_expr
        .as_ref()
        .map(|expr| expr.get_type(schema))
        .transpose()?;

    // find common coercible types
    let case_when_coerce_type = case_type
        .as_ref()
        .map(|case_type| {
            let when_types = case
                .when_then_expr
                .iter()
                .map(|(when, _then)| when.get_type(schema))
                .collect::<Result<Vec<_>>>()?;
            let coerced_type =
                when_types
                    .iter()
                    .try_fold(case_type.clone(), |coerced_type, when_type| {
                        comparison_coercion_with_session_timezone(
                            &coerced_type,
                            when_type,
                            session_time_zone,
                        )
                    });
            coerced_type.ok_or_else(|| {
                plan_datafusion_err!(
                    "Failed to coerce case ({case_type}) and when ({}) \
                     to common types in CASE WHEN expression",
                    when_types.iter().join(", ")
                )
            })
        })
        .transpose()?;
    let then_else_coerce_type =
        get_coerce_type_for_case_expression(&then_types, else_type.as_ref()).ok_or_else(|| {
            if let Some(else_type) = else_type {
                plan_datafusion_err!(
                    "Failed to coerce then ({}) and else ({else_type}) \
                         to common types in CASE WHEN expression",
                    then_types.iter().join(", ")
                )
            } else {
                plan_datafusion_err!(
                    "Failed to coerce then ({}) and else (None) \
                         to common types in CASE WHEN expression",
                    then_types.iter().join(", ")
                )
            }
        })?;

    // do cast if found common coercible types
    let case_expr = case
        .expr
        .zip(case_when_coerce_type.as_ref())
        .map(|(case_expr, coercible_type)| case_expr.cast_to(coercible_type, schema))
        .transpose()?
        .map(Box::new);
    let when_then = case
        .when_then_expr
        .into_iter()
        .map(|(when, then)| {
            let when_type = case_when_coerce_type.as_ref().unwrap_or(&DataType::Boolean);
            let when = when.cast_to(when_type, schema).map_err(|e| {
                DataFusionError::Context(
                    format!(
                        "WHEN expressions in CASE couldn't be \
                         converted to common type ({when_type})"
                    ),
                    Box::new(e),
                )
            })?;
            let then = then.cast_to(&then_else_coerce_type, schema)?;
            Ok((Box::new(when), Box::new(then)))
        })
        .collect::<Result<Vec<_>>>()?;
    let else_expr = case
        .else_expr
        .map(|expr| expr.cast_to(&then_else_coerce_type, schema))
        .transpose()?
        .map(Box::new);

    Ok(Case::new(case_expr, when_then, else_expr))
}

/// Get a common schema that is compatible with all inputs of UNION.
///
/// This method presumes that the wildcard expansion is unneeded, or has already
/// been applied.
///
/// ## Schema and Field Handling in Union Coercion
///
/// **Processing order**: The function starts with the base schema and then
/// processes the inputs sequentially, with later inputs taking precedence in merging.
///
/// **Schema-level metadata merging**: Later schemas take precedence for duplicate keys.
///
/// **Field-level metadata merging**: Later fields take precedence for duplicate metadata keys.
///
/// **Type coercion precedence**: The coerced type is determined by iteratively applying
/// `type_union_coercion()` between the accumulated type and each new input's type. The
/// result depends on type coercion rules, not input order.
///
/// **Nullability merging**: Nullability is accumulated using logical OR (`||`).
/// Once any input field is nullable, the result field becomes nullable permanently.
/// Later inputs can make a field nullable but cannot make it non-nullable.
///
/// **Field precedence**: Field names come from the first (base) schema, but the field properties
/// (nullability and field-level metadata) have later schemas taking precedence.
///
/// **Example**:
/// ```sql
/// SELECT a, b FROM table1  -- a: Int32, metadata {"source": "t1"}, nullable=false
/// UNION
/// SELECT a, b FROM table2  -- a: Int64, metadata {"source": "t2"}, nullable=true
/// UNION
/// SELECT a, b FROM table3  -- a: Int32, metadata {"encoding": "utf8"}, nullable=false
/// -- Result:
/// -- a: Int64 (from type coercion), nullable=true (from table2),
/// -- metadata: {"source": "t2", "encoding": "utf8"} (later inputs take precedence)
/// ```
///
/// **Precedence Summary**:
/// - **Datatypes**: Determined by `type_union_coercion()` rules, not input order
/// - **Nullability**: Later inputs can add nullability but cannot remove it (logical OR)
/// - **Metadata**: Later inputs take precedence for same keys (HashMap::extend semantics)
fn coerce_union_schema_with_schema(
    inputs: &[Arc<LogicalPlan>],
    base_schema: &DFSchemaRef,
) -> Result<DFSchema> {
    // The types of the first input, coerced with the others': the union's own schema may hold
    // DataFusion's common type of the inputs, which DataFusion infers as it builds the union.
    let mut union_datatypes = inputs
        .first()
        .map_or(base_schema, |input| input.schema())
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect::<Vec<_>>();
    let mut union_nullabilities = base_schema
        .fields()
        .iter()
        .map(|f| f.is_nullable())
        .collect::<Vec<_>>();
    let mut union_field_meta = base_schema
        .fields()
        .iter()
        .map(|f| f.metadata().clone())
        .collect::<Vec<_>>();

    let mut metadata = base_schema.metadata().clone();

    for (i, plan) in inputs.iter().enumerate() {
        let plan_schema = plan.schema();
        metadata.extend(plan_schema.metadata().clone());

        if plan_schema.fields().len() != base_schema.fields().len() {
            return plan_err!(
                "Union schemas have different number of fields: \
                query 1 has {} fields whereas query {} has {} fields",
                base_schema.fields().len(),
                i + 1,
                plan_schema.fields().len()
            );
        }

        // coerce data type and nullability for each field
        for (union_datatype, union_nullable, union_field_map, plan_field) in izip!(
            union_datatypes.iter_mut(),
            union_nullabilities.iter_mut(),
            union_field_meta.iter_mut(),
            plan_schema.fields().iter()
        ) {
            let coerced_type = type_union_coercion(union_datatype, plan_field.data_type())
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "Incompatible inputs for Union: Previous inputs were \
                            of type {}, but got incompatible type {} on column '{}'",
                        union_datatype,
                        plan_field.data_type(),
                        plan_field.name()
                    )
                })?;

            *union_datatype = coerced_type;
            *union_nullable = *union_nullable || plan_field.is_nullable();
            union_field_map.extend(plan_field.metadata().clone());
        }
    }
    let union_qualified_fields = izip!(
        base_schema.fields(),
        union_datatypes.into_iter(),
        union_nullabilities,
        union_field_meta.into_iter()
    )
    .map(|(field, datatype, nullable, metadata)| {
        let mut field = Field::new(field.name().clone(), datatype, nullable);
        field.set_metadata(metadata);
        (None, field.into())
    })
    .collect::<Vec<_>>();

    DFSchema::new_with_metadata(union_qualified_fields, metadata)
}

/// See `<https://github.com/apache/datafusion/pull/2108>`
fn project_with_column_index(
    expr: Vec<Expr>,
    input: Arc<LogicalPlan>,
    schema: DFSchemaRef,
) -> Result<LogicalPlan> {
    let alias_expr = expr
        .into_iter()
        .enumerate()
        .map(|(i, e)| match e {
            Expr::Alias(Alias { ref name, .. }) if name != schema.field(i).name() => {
                Ok(e.unalias().alias(schema.field(i).name()))
            }
            Expr::Column(Column {
                relation: _,
                ref name,
                spans: _,
            }) if name != schema.field(i).name() => Ok(e.alias(schema.field(i).name())),
            Expr::Alias { .. } | Expr::Column { .. } => Ok(e),
            #[expect(deprecated)]
            Expr::Wildcard { .. } => {
                plan_err!("Wildcard should be expanded before type coercion")
            }
            _ => Ok(e.alias(schema.field(i).name())),
        })
        .collect::<Result<Vec<_>>>()?;

    Projection::try_new_with_schema(alias_expr, input, schema).map(LogicalPlan::Projection)
}

/// Coerces a multi-column `(a, b, ...) IN (SELECT x, y, ...)`.
///
/// Each tuple element and the subquery column at the same position are cast
/// to their common comparison type, like the single-column form does for its
/// one pair.
fn coerce_multi_column_in_subquery(
    func: ScalarFunction,
    subquery: Subquery,
    schema: &DFSchema,
    session_time_zone: Option<&str>,
) -> Result<(Expr, Subquery)> {
    let subquery_schema = Arc::clone(subquery.subquery.schema());
    let mut common_types = Vec::with_capacity(func.args.len());
    let mut args = Vec::with_capacity(func.args.len());
    for (arg, field) in func.args.into_iter().zip(subquery_schema.fields()) {
        let expr_type = arg.get_type(schema)?;
        let subquery_type = field.data_type();
        let common_type =
            comparison_coercion_with_session_timezone(&expr_type, subquery_type, session_time_zone)
                .ok_or(plan_datafusion_err!(
                    "expr type {expr_type} can't cast to {subquery_type} in InSubquery"
                ))?;
        args.push(arg.cast_to(&common_type, schema)?);
        common_types.push(common_type);
    }
    Ok((
        Expr::ScalarFunction(ScalarFunction::new_udf(func.func, args)),
        cast_subquery_columns(subquery, &common_types)?,
    ))
}

// [CREDIT]: https://github.com/apache/datafusion/blob/c18e5d974c49382ba892fa9f89ce71d3aa0ab8ae/datafusion/optimizer/src/utils.rs#L85-L94
/// Return the expression schema for a MERGE DML node.
fn merge_into_schema(plan: &LogicalPlan) -> Result<Option<DFSchema>> {
    let LogicalPlan::Dml(dml) = plan else {
        return Ok(None);
    };
    let WriteOp::MergeInto(_) = &dml.op else {
        return Ok(None);
    };
    dml.merge_schema().map(Some)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::disallowed_types
)]
mod test;
