// [Credit]: <https://github.com/apache/datafusion/blob/c18e5d974c49382ba892fa9f89ce71d3aa0ab8ae/datafusion/optimizer/src/analyzer/type_coercion.rs>
// (the tests of DataFusion's analyzer type coercion)

use std::sync::Arc;

use arrow::datatypes::DataType::Utf8;
use arrow::datatypes::{DataType, Field, Schema, SchemaBuilder, TimeUnit};
use datafusion::functions_aggregate::average::AvgAccumulator;
use datafusion::optimizer::{Analyzer, AnalyzerRule};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{TransformedResult, TreeNode};
use datafusion_common::{DFSchema, DFSchemaRef, Result, ScalarValue, Spans, TableReference};
use datafusion_expr::expr::{self, InSubquery, Like, ScalarFunction, SetComparison, SetQuantifier};
use datafusion_expr::logical_plan::{EmptyRelation, Projection, Sort, table_scan};
use datafusion_expr::test::function_stub::avg_udaf;
use datafusion_expr::{
    AccumulatorFactoryFunction, AggregateUDF, BinaryExpr, Case, ColumnarValue, Expr, ExprSchemable,
    Filter, LogicalPlan, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    SimpleAggregateUDF, Subquery, Union, Volatility, cast, col, create_udaf, grouping_set, is_true,
    lit,
};
use insta::assert_snapshot;

use crate::type_coercion::{TypeCoercion, TypeCoercionRewriter, coerce_case_expression};

fn empty() -> Arc<LogicalPlan> {
    Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::empty()),
    }))
}

fn empty_with_type(data_type: DataType) -> Arc<LogicalPlan> {
    Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(
            DFSchema::from_unqualified_fields(
                vec![Field::new("a", data_type, true)].into(),
                std::collections::HashMap::new(),
            )
            .unwrap(),
        ),
    }))
}

macro_rules! assert_analyzed_plan_with_config_eq_snapshot {
(
    $options:expr,
    $rule:expr,
    $plan:expr,
    @ $expected:literal $(,)?
) => {{
let analyzed_plan = $crate::Analyzer::with_rules(vec![$rule]).execute_and_check($plan, &$options, |_, _| {})?;

insta::assert_snapshot!(analyzed_plan, @ $expected);

Ok::<(), datafusion_common::DataFusionError>(())
}};
}

macro_rules! assert_analyzed_plan_eq {
    (
        $plan: expr,
        @ $expected: literal $(,)?
    ) => {{
        let options = ConfigOptions::default();
        let rule = Arc::new(TypeCoercion::new());
        assert_analyzed_plan_with_config_eq_snapshot!(
            options,
            rule,
            $plan,
            @ $expected,
        )
        }};
}

macro_rules! coerce_on_output_if_viewtype {
    (
        $is_viewtype: expr,
        $plan: expr,
        @ $expected: literal $(,)?
    ) => {{
        let mut options = ConfigOptions::default();
        // coerce on output
        if $is_viewtype {options.optimizer.expand_views_at_output = true;}
        let rule = Arc::new(TypeCoercion::new());

        assert_analyzed_plan_with_config_eq_snapshot!(
            options,
            rule,
            $plan,
            @ $expected,
        )
    }};
}

fn assert_type_coercion_error(plan: LogicalPlan, expected_substr: &str) -> Result<()> {
    let options = ConfigOptions::default();
    let analyzer = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())]);

    match analyzer.execute_and_check(plan, &options, |_, _| {}) {
        Ok(succeeded_plan) => {
            panic!("Expected a type coercion error, but analysis succeeded: \n{succeeded_plan:#?}");
        }
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains(expected_substr),
                "Error did not contain expected substring.\n  expected to find: `{expected_substr}`\n  actual error: `{msg}`"
            );
        }
    }

    Ok(())
}

#[test]
fn simple_case() -> Result<()> {
    let expr = col("a").lt(lit(2_u32));
    let empty = empty_with_type(DataType::Float64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a < CAST(UInt32(2) AS Float64)
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn negative_expr_wrapped_by_is_null_errors() -> Result<()> {
    let predicate = Expr::IsNull(Box::new(Expr::Negative(Box::new(lit("a")))));
    let plan = LogicalPlan::Filter(Filter::try_new(predicate, empty())?);

    assert_type_coercion_error(
        plan,
        "Negation only supports numeric, interval and timestamp types",
    )
}

#[test]
fn test_coerce_union() -> Result<()> {
    let left_plan = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(
            DFSchema::try_from_qualified_schema(
                TableReference::full("datafusion", "test", "foo"),
                &Schema::new(vec![Field::new("a", DataType::Int32, false)]),
            )
            .unwrap(),
        ),
    }));
    let right_plan = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(
            DFSchema::try_from_qualified_schema(
                TableReference::full("datafusion", "test", "foo"),
                &Schema::new(vec![Field::new("a", DataType::Int64, false)]),
            )
            .unwrap(),
        ),
    }));
    let union = LogicalPlan::Union(Union::try_new_with_loose_types(vec![
        left_plan, right_plan,
    ])?);
    let analyzed_union = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())])
        .execute_and_check(union, &ConfigOptions::default(), |_, _| {})?;
    let top_level_plan = LogicalPlan::Projection(Projection::try_new(
        vec![col("a")],
        Arc::new(analyzed_union),
    )?);

    assert_analyzed_plan_eq!(
        top_level_plan,
        @r"
        Projection: a
          Union
            Projection: CAST(datafusion.test.foo.a AS Int64) AS a
              EmptyRelation: rows=0
            EmptyRelation: rows=0
        "
    )
}

#[test]
fn merge_into_resolves_and_coerces_target_and_source_columns() -> Result<()> {
    use datafusion_expr::dml::{
        MergeIntoAction, MergeIntoClause, MergeIntoClauseKind, MergeIntoOp,
    };
    use datafusion_expr::logical_plan::table_scan;
    use datafusion_expr::{DmlStatement, WriteOp};

    // Target table `target(id: UInt32)`.
    let target_table_name = TableReference::bare("target");
    let target_arrow_schema = Schema::new(vec![Field::new("id", DataType::UInt32, false)]);
    let target_plan =
        table_scan(Some(target_table_name.clone()), &target_arrow_schema, None)?.build()?;
    let target_source = match &target_plan {
        LogicalPlan::TableScan(ts) => Arc::clone(&ts.source),
        _ => unreachable!("table_scan() always builds a TableScan"),
    };

    // Source plan `source(id: Int64)`: deliberately a different numeric
    // type than `target.id` so the `ON` comparison needs a CAST.
    let source_arrow_schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
    let source_plan = table_scan(Some("source"), &source_arrow_schema, None)?.build()?;

    // `ON target.id = source.id`. Resolving `target.id` requires the
    // target schema to be visible to the analyzer, which only sees
    // `plan.inputs()` (the source plan) by default.
    let on = col("target.id").eq(col("source.id"));
    let merge_op = MergeIntoOp::new(
        target_table_name.clone(),
        on,
        vec![
            MergeIntoClause {
                kind: MergeIntoClauseKind::Matched,
                predicate: None,
                action: MergeIntoAction::Update(vec![("id".to_string(), col("source.id"))]),
            },
            MergeIntoClause {
                kind: MergeIntoClauseKind::NotMatched,
                predicate: None,
                action: MergeIntoAction::Insert {
                    columns: vec!["id".to_string()],
                    values: vec![col("source.id")],
                },
            },
        ],
    );
    let plan = LogicalPlan::Dml(DmlStatement::new(
        target_table_name,
        target_source,
        WriteOp::MergeInto(Box::new(merge_op)),
        Arc::new(source_plan),
    ));

    let analyzed = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())]).execute_and_check(
        plan,
        &ConfigOptions::default(),
        |_, _| {},
    )?;
    let LogicalPlan::Dml(dml) = analyzed else {
        panic!("expected Dml");
    };
    let WriteOp::MergeInto(merge_op) = dml.op else {
        panic!("expected MergeInto");
    };
    assert_eq!(
        merge_op.on.to_string(),
        "CAST(target.id AS Int64) = source.id"
    );
    let MergeIntoAction::Update(assignments) = &merge_op.clauses[0].action else {
        panic!("expected UPDATE");
    };
    assert_eq!(assignments[0].1.to_string(), "CAST(source.id AS UInt32)");
    let MergeIntoAction::Insert { values, .. } = &merge_op.clauses[1].action else {
        panic!("expected INSERT");
    };
    assert_eq!(values[0].to_string(), "CAST(source.id AS UInt32)");
    Ok(())
}

#[test]
fn coerce_utf8view_output() -> Result<()> {
    // Plan A
    // scenario: outermost utf8view projection
    let expr = col("a");
    let empty = empty_with_type(DataType::Utf8View);
    let plan =
        LogicalPlan::Projection(Projection::try_new(vec![expr.clone()], Arc::clone(&empty))?);

    // Plan A: no coerce
    coerce_on_output_if_viewtype!(
        false,
        plan.clone(),
        @r"
        Projection: a
          EmptyRelation: rows=0
        "
    )?;

    // Plan A: coerce requested: Utf8View => LargeUtf8
    coerce_on_output_if_viewtype!(
        true,
        plan.clone(),
        @r"
        Projection: CAST(a AS LargeUtf8) AS a
          EmptyRelation: rows=0
        "
    )?;

    // Plan B
    // scenario: outermost bool projection
    let bool_expr = col("a").lt(lit("foo"));
    let bool_plan =
        LogicalPlan::Projection(Projection::try_new(vec![bool_expr], Arc::clone(&empty))?);
    // Plan B: no coerce
    coerce_on_output_if_viewtype!(
        false,
        bool_plan.clone(),
        @r#"
        Projection: a < CAST(Utf8("foo") AS Utf8View)
          EmptyRelation: rows=0
        "#
    )?;

    coerce_on_output_if_viewtype!(
        false,
        plan.clone(),
        @r"
        Projection: a
          EmptyRelation: rows=0
        "
    )?;

    // Plan B: coerce requested: no coercion applied
    coerce_on_output_if_viewtype!(
        true,
        plan.clone(),
        @r"
        Projection: CAST(a AS LargeUtf8) AS a
          EmptyRelation: rows=0
        "
    )?;

    // Plan C
    // scenario: with a non-projection root logical plan node
    let sort_expr = expr.sort(true, true);
    let sort_plan = LogicalPlan::Sort(Sort {
        expr: vec![sort_expr],
        input: Arc::new(plan),
        fetch: None,
    });

    // Plan C: no coerce
    coerce_on_output_if_viewtype!(
        false,
        sort_plan.clone(),
        @r"
        Sort: a ASC NULLS FIRST
          Projection: a
            EmptyRelation: rows=0
        "
    )?;

    // Plan C: coerce requested: Utf8View => LargeUtf8
    coerce_on_output_if_viewtype!(
        true,
        sort_plan.clone(),
        @r"
        Projection: CAST(a AS LargeUtf8) AS a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;

    // Plan D
    // scenario: two layers of projections with view types
    let plan = LogicalPlan::Projection(Projection::try_new(vec![col("a")], Arc::new(sort_plan))?);
    // Plan D: no coerce
    coerce_on_output_if_viewtype!(
        false,
        plan.clone(),
        @r"
        Projection: a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;
    // Plan B: coerce requested: Utf8View => LargeUtf8 only on outermost
    coerce_on_output_if_viewtype!(
        true,
        plan.clone(),
        @r"
        Projection: CAST(a AS LargeUtf8) AS a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;

    Ok(())
}

#[test]
fn coerce_binaryview_output() -> Result<()> {
    // Plan A
    // scenario: outermost binaryview projection
    let expr = col("a");
    let empty = empty_with_type(DataType::BinaryView);
    let plan =
        LogicalPlan::Projection(Projection::try_new(vec![expr.clone()], Arc::clone(&empty))?);

    // Plan A: no coerce
    coerce_on_output_if_viewtype!(
        false,
        plan.clone(),
        @r"
        Projection: a
          EmptyRelation: rows=0
        "
    )?;

    // Plan A: coerce requested: BinaryView => LargeBinary
    coerce_on_output_if_viewtype!(
        true,
        plan.clone(),
        @r"
        Projection: CAST(a AS LargeBinary) AS a
          EmptyRelation: rows=0
        "
    )?;

    // Plan B
    // scenario: outermost bool projection
    let bool_expr = col("a").lt(lit(vec![8, 1, 8, 1]));
    let bool_plan =
        LogicalPlan::Projection(Projection::try_new(vec![bool_expr], Arc::clone(&empty))?);

    // Plan B: no coerce
    coerce_on_output_if_viewtype!(
        false,
        bool_plan.clone(),
        @r#"
        Projection: a < CAST(Binary("8,1,8,1") AS BinaryView)
          EmptyRelation: rows=0
        "#
    )?;

    // Plan B: coerce requested: no coercion applied
    coerce_on_output_if_viewtype!(
        true,
        bool_plan.clone(),
        @r#"
        Projection: a < CAST(Binary("8,1,8,1") AS BinaryView)
          EmptyRelation: rows=0
        "#
    )?;

    // Plan C
    // scenario: with a non-projection root logical plan node
    let sort_expr = expr.sort(true, true);
    let sort_plan = LogicalPlan::Sort(Sort {
        expr: vec![sort_expr],
        input: Arc::new(plan),
        fetch: None,
    });

    // Plan C: no coerce
    coerce_on_output_if_viewtype!(
        false,
        sort_plan.clone(),
        @r"
        Sort: a ASC NULLS FIRST
          Projection: a
            EmptyRelation: rows=0
        "
    )?;
    // Plan C: coerce requested: BinaryView => LargeBinary
    coerce_on_output_if_viewtype!(
        true,
        sort_plan.clone(),
        @r"
        Projection: CAST(a AS LargeBinary) AS a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;

    // Plan D
    // scenario: two layers of projections with view types
    let plan = LogicalPlan::Projection(Projection::try_new(vec![col("a")], Arc::new(sort_plan))?);

    // Plan D: no coerce
    coerce_on_output_if_viewtype!(
        false,
        plan.clone(),
        @r"
        Projection: a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;

    // Plan B: coerce requested: BinaryView => LargeBinary only on outermost
    coerce_on_output_if_viewtype!(
        true,
        plan.clone(),
        @r"
        Projection: CAST(a AS LargeBinary) AS a
          Sort: a ASC NULLS FIRST
            Projection: a
              EmptyRelation: rows=0
        "
    )?;

    Ok(())
}

#[test]
fn nested_case() -> Result<()> {
    let expr = col("a").lt(lit(2_u32));
    let empty = empty_with_type(DataType::Float64);

    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr.clone().or(expr)], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a < CAST(UInt32(2) AS Float64) OR a < CAST(UInt32(2) AS Float64)
          EmptyRelation: rows=0
        "
    )
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct TestScalarUDF {
    signature: Signature,
}

impl ScalarUDFImpl for TestScalarUDF {
    fn name(&self) -> &str {
        "TestScalarUDF"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _args: &[DataType]) -> Result<DataType> {
        Ok(Utf8)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        Ok(ColumnarValue::Scalar(ScalarValue::from("a")))
    }
}

#[derive(Debug, Hash, PartialEq, Eq)]
struct TestArrayElementUDF;

impl ScalarUDFImpl for TestArrayElementUDF {
    fn name(&self) -> &str {
        "TestArrayElementUDF"
    }

    fn signature(&self) -> &Signature {
        static SIGNATURE: std::sync::LazyLock<Signature> =
            std::sync::LazyLock::new(|| Signature::array_and_index(Volatility::Immutable));
        &SIGNATURE
    }

    fn return_type(&self, _args: &[DataType]) -> Result<DataType> {
        Ok(Utf8)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        Ok(ColumnarValue::Scalar(ScalarValue::from("a")))
    }
}

#[test]
fn scalar_udf() -> Result<()> {
    let empty = empty();

    let udf = ScalarUDF::from(TestScalarUDF {
        signature: Signature::uniform(1, vec![DataType::Float32], Volatility::Stable),
    })
    .call(vec![lit(123_i32)]);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![udf], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: TestScalarUDF(Float32(123)) AS TestScalarUDF(Int32(123))
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn scalar_udf_in_grouping_set() -> Result<()> {
    let udf = ScalarUDF::from(TestScalarUDF {
        signature: Signature::uniform(1, vec![DataType::Float32], Volatility::Stable),
    })
    .call(vec![lit(123_i32)]);
    let schema = Schema::new(vec![Field::new("a", Utf8, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![grouping_set(vec![
                vec![col("t.a"), udf.clone()],
                vec![udf],
                vec![],
            ])],
            Vec::<Expr>::new(),
        )?
        .build()?;

    // Each renamed member is aliased to its original name, not the grouping set
    let analyzed = TypeCoercion::new().analyze(plan, &ConfigOptions::default())?;
    assert_snapshot!(
        analyzed,
        @r#"
        Aggregate: groupBy=[[GROUPING SETS ((t.a, TestScalarUDF(Float32(123)) AS TestScalarUDF(Int32(123))), (TestScalarUDF(Float32(123)) AS TestScalarUDF(Int32(123))), ())]], aggr=[[]]
          TableScan: t
        "#
    );

    // A second pass leaves the plan unchanged
    let reanalyzed = TypeCoercion::new().analyze(analyzed.clone(), &ConfigOptions::default())?;
    assert_eq!(analyzed, reanalyzed);
    Ok(())
}

#[test]
fn scalar_udf_invalid_input() -> Result<()> {
    let empty = empty();
    let udf = ScalarUDF::from(TestScalarUDF {
        signature: Signature::uniform(1, vec![DataType::Float32], Volatility::Stable),
    })
    .call(vec![lit("Apple")]);
    Projection::try_new(vec![udf], empty)
        .expect_err("Expected an error due to incorrect function input");

    Ok(())
}

#[test]
fn scalar_function() -> Result<()> {
    // test that automatic argument type coercion for scalar functions work
    let empty = empty();
    let lit_expr = lit(10i64);
    let fun = ScalarUDF::new_from_impl(TestScalarUDF {
        signature: Signature::uniform(1, vec![DataType::Float32], Volatility::Stable),
    });
    let scalar_function_expr =
        Expr::ScalarFunction(ScalarFunction::new_udf(Arc::new(fun), vec![lit_expr]));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![scalar_function_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: TestScalarUDF(Float32(10)) AS TestScalarUDF(Int64(10))
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn agg_udaf() -> Result<()> {
    let empty = empty();
    let my_avg = create_udaf(
        "MY_AVG",
        vec![DataType::Float64],
        Arc::new(DataType::Float64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::<AvgAccumulator>::default())),
        Arc::new(vec![DataType::UInt64, DataType::Float64]),
    );
    let udaf = Expr::AggregateFunction(expr::AggregateFunction::new_udf(
        Arc::new(my_avg),
        vec![lit(10i64)],
        false,
        None,
        vec![],
        None,
    ));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![udaf], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: MY_AVG(CAST(Int64(10) AS Float64))
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn agg_udaf_invalid_input() -> Result<()> {
    let empty = empty();
    let return_type = DataType::Float64;
    let accumulator: AccumulatorFactoryFunction =
        Arc::new(|_| Ok(Box::<AvgAccumulator>::default()));
    let my_avg = AggregateUDF::from(SimpleAggregateUDF::new_with_signature(
        "MY_AVG",
        Signature::uniform(1, vec![DataType::Float64], Volatility::Immutable),
        return_type,
        accumulator,
        vec![
            Field::new("count", DataType::UInt64, true).into(),
            Field::new("avg", DataType::Float64, true).into(),
        ],
    ));
    let udaf = Expr::AggregateFunction(expr::AggregateFunction::new_udf(
        Arc::new(my_avg),
        vec![lit("10")],
        false,
        None,
        vec![],
        None,
    ));

    let err = Projection::try_new(vec![udaf], empty).err().unwrap();
    assert!(
        err.strip_backtrace().starts_with("Error during planning: Failed to coerce arguments to satisfy a call to 'MY_AVG' function: coercion from Utf8 to the signature Uniform(1, [Float64]) failed")
    );
    Ok(())
}

#[test]
fn agg_function_case() -> Result<()> {
    let empty = empty();
    let agg_expr = Expr::AggregateFunction(expr::AggregateFunction::new_udf(
        avg_udaf(),
        vec![lit(12f64)],
        false,
        None,
        vec![],
        None,
    ));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![agg_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: avg(Float64(12))
          EmptyRelation: rows=0
        "
    )?;

    let empty = empty_with_type(DataType::Int32);
    let agg_expr = Expr::AggregateFunction(expr::AggregateFunction::new_udf(
        avg_udaf(),
        vec![cast(col("a"), DataType::Float64)],
        false,
        None,
        vec![],
        None,
    ));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![agg_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: avg(CAST(a AS Float64))
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn agg_function_invalid_input_avg() -> Result<()> {
    let empty = empty();
    let agg_expr = Expr::AggregateFunction(expr::AggregateFunction::new_udf(
        avg_udaf(),
        vec![lit("1")],
        false,
        None,
        vec![],
        None,
    ));
    let err = Projection::try_new(vec![agg_expr], empty)
        .err()
        .unwrap()
        .strip_backtrace();
    assert!(
        err.contains("Function 'avg' failed to match any signature"),
        "Err: {err:?}"
    );
    Ok(())
}

#[test]
fn binary_op_date32_op_interval() -> Result<()> {
    // CAST(Utf8("1998-03-18") AS Date32) + IntervalDayTime("...")
    let expr =
        cast(lit("1998-03-18"), DataType::Date32) + lit(ScalarValue::new_interval_dt(123, 456));
    let empty = empty();
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: CAST(Utf8("1998-03-18") AS Date32) + IntervalDayTime("IntervalDayTime { days: 123, milliseconds: 456 }")
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn inlist_case() -> Result<()> {
    // a in (1,4,8), a is int64
    let expr = col("a").in_list(vec![lit(1_i32), lit(4_i8), lit(8_i64)], false);
    let empty = empty_with_type(DataType::Int64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);
    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IN ([CAST(Int32(1) AS Int64), CAST(Int8(4) AS Int64), Int64(8)])
          EmptyRelation: rows=0
        ")?;

    // a in (1,4,8), a is decimal
    let expr = col("a").in_list(vec![lit(1_i32), lit(4_i8), lit(8_i64)], false);
    let empty = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::from_unqualified_fields(
            vec![Field::new("a", DataType::Decimal128(12, 4), true)].into(),
            std::collections::HashMap::new(),
        )?),
    }));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);
    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: CAST(a AS Decimal128(24, 4)) IN ([CAST(Int32(1) AS Decimal128(24, 4)), CAST(Int8(4) AS Decimal128(24, 4)), CAST(Int64(8) AS Decimal128(24, 4))])
          EmptyRelation: rows=0
        ")
}

#[test]
fn between_case() -> Result<()> {
    let expr = col("a").between(
        lit("2002-05-08"),
        // (cast('2002-05-08' as date) + interval '1 months')
        cast(lit("2002-05-08"), DataType::Date32) + lit(ScalarValue::new_interval_ym(0, 1)),
    );
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Filter(Filter::try_new(expr, empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Filter: CAST(a AS Date32) BETWEEN CAST(Utf8("2002-05-08") AS Date32) AND CAST(Utf8("2002-05-08") AS Date32) + IntervalYearMonth("1")
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn between_infer_cheap_type() -> Result<()> {
    let expr = col("a").between(
        // (cast('2002-05-08' as date) + interval '1 months')
        cast(lit("2002-05-08"), DataType::Date32) + lit(ScalarValue::new_interval_ym(0, 1)),
        lit("2002-12-08"),
    );
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Filter(Filter::try_new(expr, empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Filter: CAST(a AS Date32) BETWEEN CAST(Utf8("2002-05-08") AS Date32) + IntervalYearMonth("1") AND CAST(Utf8("2002-12-08") AS Date32)
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn between_null() -> Result<()> {
    let expr = lit(ScalarValue::Null).between(lit(ScalarValue::Null), lit(2i64));
    let empty = empty();
    let plan = LogicalPlan::Filter(Filter::try_new(expr, empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Filter: CAST(NULL AS Int64) BETWEEN CAST(NULL AS Int64) AND Int64(2)
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn is_bool_for_type_coercion() -> Result<()> {
    // is true
    let expr = col("a").is_true();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr.clone()], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS TRUE
          EmptyRelation: rows=0
        "
    )?;

    let empty = empty_with_type(DataType::Int64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);
    assert_type_coercion_error(
        plan,
        "Cannot infer common argument type for comparison operation Int64 IS DISTINCT FROM Boolean",
    )?;

    // is not true
    let expr = col("a").is_not_true();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS NOT TRUE
          EmptyRelation: rows=0
        "
    )?;

    // is false
    let expr = col("a").is_false();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS FALSE
          EmptyRelation: rows=0
        "
    )?;

    // is not false
    let expr = col("a").is_not_false();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS NOT FALSE
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn like_for_type_coercion() -> Result<()> {
    // like : utf8 like "abc"
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let like_expr = Expr::Like(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![like_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: a LIKE Utf8("abc")
          EmptyRelation: rows=0
        "#
    )?;

    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::Null));
    let like_expr = Expr::Like(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![like_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a LIKE CAST(NULL AS Utf8)
          EmptyRelation: rows=0
        "
    )?;

    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let like_expr = Expr::Like(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(DataType::Int64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![like_expr], empty)?);
    assert_type_coercion_error(
        plan,
        "There isn't a common type to coerce Int64 and Utf8 in LIKE expression",
    )?;

    // ilike
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let ilike_expr = Expr::Like(Like::new(false, expr, pattern, None, true));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![ilike_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: a ILIKE Utf8("abc")
          EmptyRelation: rows=0
        "#
    )?;

    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::Null));
    let ilike_expr = Expr::Like(Like::new(false, expr, pattern, None, true));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![ilike_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a ILIKE CAST(NULL AS Utf8)
          EmptyRelation: rows=0
        "
    )?;

    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let ilike_expr = Expr::Like(Like::new(false, expr, pattern, None, true));
    let empty = empty_with_type(DataType::Int64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![ilike_expr], empty)?);
    assert_type_coercion_error(
        plan,
        "There isn't a common type to coerce Int64 and Utf8 in ILIKE expression",
    )?;

    Ok(())
}

#[test]
fn similar_to_for_type_coercion() -> Result<()> {
    // similar to : utf8 similar to "abc"
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: a SIMILAR TO Utf8("abc")
          EmptyRelation: rows=0
        "#
    )?;

    // NULL pattern is coerced to a typed NULL instead of panicking
    // (https://github.com/apache/datafusion/issues/22886)
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::Null));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a SIMILAR TO CAST(NULL AS Utf8)
          EmptyRelation: rows=0
        "
    )?;

    // Utf8View value and Utf8 pattern are coerced to Utf8View
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(DataType::Utf8View);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: a SIMILAR TO CAST(Utf8("abc") AS Utf8View)
          EmptyRelation: rows=0
        "#
    )?;

    // Utf8 value and Utf8View pattern are coerced to Utf8View
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::Utf8View(Some("abc".to_string()))));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: CAST(a AS Utf8View) SIMILAR TO Utf8View("abc")
          EmptyRelation: rows=0
        "#
    )?;

    // Dictionary values are coerced to the common regex operand type
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(DataType::Dictionary(
        Box::new(DataType::Int32),
        Box::new(Utf8),
    ));
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: CAST(a AS Utf8) SIMILAR TO Utf8("abc")
          EmptyRelation: rows=0
        "#
    )?;

    // incompatible types are a planning error, not a panic
    let expr = Box::new(col("a"));
    let pattern = Box::new(lit(ScalarValue::new_utf8("abc")));
    let similar_to_expr = Expr::SimilarTo(Like::new(false, expr, pattern, None, false));
    let empty = empty_with_type(DataType::Int64);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![similar_to_expr], empty)?);
    assert_type_coercion_error(
        plan,
        "There isn't a common type to coerce Int64 and Utf8 in SIMILAR TO expression",
    )?;

    Ok(())
}

#[test]
fn unknown_for_type_coercion() -> Result<()> {
    // unknown
    let expr = col("a").is_unknown();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr.clone()], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS UNKNOWN
          EmptyRelation: rows=0
        "
    )?;

    let empty = empty_with_type(Utf8);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);
    assert_type_coercion_error(
        plan,
        "Cannot infer common argument type for comparison operation Utf8 IS DISTINCT FROM Boolean",
    )?;

    // is not unknown
    let expr = col("a").is_not_unknown();
    let empty = empty_with_type(DataType::Boolean);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Projection: a IS NOT UNKNOWN
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn concat_for_type_coercion() -> Result<()> {
    let empty = empty_with_type(Utf8);
    let args = [col("a"), lit("b"), lit(true), lit(false), lit(13)];

    // concat-type signature
    let expr = ScalarUDF::new_from_impl(TestScalarUDF {
        signature: Signature::variadic(vec![Utf8], Volatility::Immutable),
    })
    .call(args.to_vec());
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], Arc::clone(&empty))?);
    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: TestScalarUDF(a, Utf8("b"), Utf8("true"), Utf8("false"), Utf8("13")) AS TestScalarUDF(a,Utf8("b"),Boolean(true),Boolean(false),Int32(13))
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn test_type_coercion_rewrite() -> Result<()> {
    // gt
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![Field::new("a", DataType::Int64, true)].into(),
        std::collections::HashMap::new(),
    )?);
    let mut rewriter = TypeCoercionRewriter::new(&schema);
    let expr = is_true(lit(12i32).gt(lit(13i64)));
    let expected = is_true(cast(lit(12i32), DataType::Int64).gt(lit(13i64)));
    let result = expr.rewrite(&mut rewriter).data()?;
    assert_eq!(expected, result);

    // eq
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![Field::new("a", DataType::Int64, true)].into(),
        std::collections::HashMap::new(),
    )?);
    let mut rewriter = TypeCoercionRewriter::new(&schema);
    let expr = is_true(lit(12i32).eq(lit(13i64)));
    let expected = is_true(cast(lit(12i32), DataType::Int64).eq(lit(13i64)));
    let result = expr.rewrite(&mut rewriter).data()?;
    assert_eq!(expected, result);

    // lt
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![Field::new("a", DataType::Int64, true)].into(),
        std::collections::HashMap::new(),
    )?);
    let mut rewriter = TypeCoercionRewriter::new(&schema);
    let expr = is_true(lit(12i32).lt(lit(13i64)));
    let expected = is_true(cast(lit(12i32), DataType::Int64).lt(lit(13i64)));
    let result = expr.rewrite(&mut rewriter).data()?;
    assert_eq!(expected, result);

    Ok(())
}

#[test]
fn binary_op_date32_eq_ts() -> Result<()> {
    let expr = cast(
        lit("1998-03-18"),
        DataType::Timestamp(TimeUnit::Nanosecond, None),
    )
    .eq(cast(lit("1998-03-18"), DataType::Date32));
    let empty = empty();
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: CAST(Utf8("1998-03-18") AS Timestamp(ns)) = CAST(CAST(Utf8("1998-03-18") AS Date32) AS Timestamp(ns))
          EmptyRelation: rows=0
        "#
    )
}

#[expect(
    clippy::unnecessary_box_returns,
    reason = "`Case` stores boxed expressions, so returning the box reuses the allocation"
)]
fn cast_if_not_same_type(expr: Box<Expr>, data_type: &DataType, schema: &DFSchemaRef) -> Box<Expr> {
    if &expr.get_type(schema).unwrap() != data_type {
        Box::new(cast(*expr, data_type.clone()))
    } else {
        expr
    }
}

fn cast_helper(
    case: Case,
    case_when_type: &DataType,
    then_else_type: &DataType,
    schema: &DFSchemaRef,
) -> Case {
    let expr = case
        .expr
        .map(|e| cast_if_not_same_type(e, case_when_type, schema));
    let when_then_expr = case
        .when_then_expr
        .into_iter()
        .map(|(when, then)| {
            (
                cast_if_not_same_type(when, case_when_type, schema),
                cast_if_not_same_type(then, then_else_type, schema),
            )
        })
        .collect::<Vec<_>>();
    let else_expr = case
        .else_expr
        .map(|e| cast_if_not_same_type(e, then_else_type, schema));

    Case {
        expr,
        when_then_expr,
        else_expr,
    }
}

#[test]
fn test_case_expression_coercion() -> Result<()> {
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![
            Field::new("boolean", DataType::Boolean, true),
            Field::new("integer", DataType::Int32, true),
            Field::new("float", DataType::Float32, true),
            Field::new(
                "timestamp",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
            Field::new("date", DataType::Date32, true),
            Field::new(
                "interval",
                DataType::Interval(arrow::datatypes::IntervalUnit::MonthDayNano),
                true,
            ),
            Field::new("binary", DataType::Binary, true),
            Field::new("string", Utf8, true),
            Field::new("decimal", DataType::Decimal128(10, 10), true),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?);

    let case = Case {
        expr: None,
        when_then_expr: vec![
            (Box::new(col("boolean")), Box::new(col("integer"))),
            (Box::new(col("integer")), Box::new(col("float"))),
            (Box::new(col("string")), Box::new(col("string"))),
        ],
        else_expr: None,
    };
    let case_when_common_type = DataType::Boolean;
    let then_else_common_type = Utf8;
    let expected = cast_helper(
        case.clone(),
        &case_when_common_type,
        &then_else_common_type,
        &schema,
    );
    let actual = coerce_case_expression(case, &schema, None)?;
    assert_eq!(expected, actual);

    // CASE string WHEN float/integer/string: comparison coercion
    // prefers numeric, so the common type for the CASE expr and
    // WHEN values is Float32.
    let case = Case {
        expr: Some(Box::new(col("string"))),
        when_then_expr: vec![
            (Box::new(col("float")), Box::new(col("integer"))),
            (Box::new(col("integer")), Box::new(col("float"))),
            (Box::new(col("string")), Box::new(col("string"))),
        ],
        else_expr: Some(Box::new(col("string"))),
    };
    let case_when_common_type = DataType::Float32;
    let then_else_common_type = Utf8;
    let expected = cast_helper(
        case.clone(),
        &case_when_common_type,
        &then_else_common_type,
        &schema,
    );
    let actual = coerce_case_expression(case, &schema, None)?;
    assert_eq!(expected, actual);

    let case = Case {
        expr: Some(Box::new(col("interval"))),
        when_then_expr: vec![
            (Box::new(col("float")), Box::new(col("integer"))),
            (Box::new(col("binary")), Box::new(col("float"))),
            (Box::new(col("string")), Box::new(col("string"))),
        ],
        else_expr: Some(Box::new(col("string"))),
    };
    let err = coerce_case_expression(case, &schema, None).unwrap_err();
    assert_snapshot!(
        err.strip_backtrace(),
        @"Error during planning: Failed to coerce case (Interval(MonthDayNano)) and when (Float32, Binary, Utf8) to common types in CASE WHEN expression"
    );

    let case = Case {
        expr: Some(Box::new(col("string"))),
        when_then_expr: vec![
            (Box::new(col("float")), Box::new(col("date"))),
            (Box::new(col("string")), Box::new(col("float"))),
            (Box::new(col("string")), Box::new(col("binary"))),
        ],
        else_expr: Some(Box::new(col("timestamp"))),
    };
    let err = coerce_case_expression(case, &schema, None).unwrap_err();
    assert_snapshot!(
        err.strip_backtrace(),
        @"Error during planning: Failed to coerce then (Date32, Float32, Binary) and else (Timestamp(ns)) to common types in CASE WHEN expression"
    );

    Ok(())
}

macro_rules! test_case_expression {
    ($expr:expr, $when_then:expr, $case_when_type:expr, $then_else_type:expr, $schema:expr) => {
        let case = Case {
            expr: $expr.map(|e| Box::new(col(e))),
            when_then_expr: $when_then,
            else_expr: None,
        };

        let expected = cast_helper(case.clone(), &$case_when_type, &$then_else_type, &$schema);

        let actual = coerce_case_expression(case, &$schema, None)?;
        assert_eq!(expected, actual);
    };
}

#[test]
fn tes_case_when_list() -> Result<()> {
    let inner_field = Arc::new(Field::new_list_field(DataType::Int64, true));
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![
            Field::new(
                "large_list",
                DataType::LargeList(Arc::clone(&inner_field)),
                true,
            ),
            Field::new(
                "fixed_list",
                DataType::FixedSizeList(Arc::clone(&inner_field), 3),
                true,
            ),
            Field::new("list", DataType::List(inner_field), true),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?);

    test_case_expression!(
        Some("list"),
        vec![(Box::new(col("large_list")), Box::new(lit("1")))],
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );

    test_case_expression!(
        Some("large_list"),
        vec![(Box::new(col("list")), Box::new(lit("1")))],
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );

    test_case_expression!(
        Some("list"),
        vec![(Box::new(col("fixed_list")), Box::new(lit("1")))],
        DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );

    test_case_expression!(
        Some("fixed_list"),
        vec![(Box::new(col("list")), Box::new(lit("1")))],
        DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );

    test_case_expression!(
        Some("fixed_list"),
        vec![(Box::new(col("large_list")), Box::new(lit("1")))],
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );

    test_case_expression!(
        Some("large_list"),
        vec![(Box::new(col("fixed_list")), Box::new(lit("1")))],
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        Utf8,
        schema
    );
    Ok(())
}

#[test]
fn test_then_else_list() -> Result<()> {
    let inner_field = Arc::new(Field::new_list_field(DataType::Int64, true));
    let schema = Arc::new(DFSchema::from_unqualified_fields(
        vec![
            Field::new("boolean", DataType::Boolean, true),
            Field::new(
                "large_list",
                DataType::LargeList(Arc::clone(&inner_field)),
                true,
            ),
            Field::new(
                "fixed_list",
                DataType::FixedSizeList(Arc::clone(&inner_field), 3),
                true,
            ),
            Field::new("list", DataType::List(inner_field), true),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?);

    // large list and list
    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("large_list"))),
            (Box::new(col("boolean")), Box::new(col("list")))
        ],
        DataType::Boolean,
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );

    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("list"))),
            (Box::new(col("boolean")), Box::new(col("large_list")))
        ],
        DataType::Boolean,
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );

    // fixed list and list
    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("fixed_list"))),
            (Box::new(col("boolean")), Box::new(col("list")))
        ],
        DataType::Boolean,
        DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );

    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("list"))),
            (Box::new(col("boolean")), Box::new(col("fixed_list")))
        ],
        DataType::Boolean,
        DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );

    // fixed list and large list
    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("fixed_list"))),
            (Box::new(col("boolean")), Box::new(col("large_list")))
        ],
        DataType::Boolean,
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );

    test_case_expression!(
        None::<String>,
        vec![
            (Box::new(col("boolean")), Box::new(col("large_list"))),
            (Box::new(col("boolean")), Box::new(col("fixed_list")))
        ],
        DataType::Boolean,
        DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
        schema
    );
    Ok(())
}

#[test]
fn test_map_with_diff_name() -> Result<()> {
    let mut builder = SchemaBuilder::new();
    builder.push(Field::new("key", Utf8, false));
    builder.push(Field::new("value", DataType::Float64, true));
    let struct_fields = builder.finish().fields;

    let fields = Field::new("entries", DataType::Struct(struct_fields.clone()), false);
    let map_type_entries = DataType::Map(Arc::new(fields), false);

    let fields = Field::new("key_value", DataType::Struct(struct_fields), false);
    let may_type_custom = DataType::Map(Arc::new(fields), false);

    let expr = col("a").eq(cast(col("a"), may_type_custom));
    let empty = empty_with_type(map_type_entries);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: a = CAST(CAST(a AS Map("key_value": non-null Struct("key": non-null Utf8, "value": Float64), unsorted)) AS Map("entries": non-null Struct("key": non-null Utf8, "value": Float64), unsorted))
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn array_element_preserves_parquet_list_field_name() -> Result<()> {
    let list_type = DataType::List(Arc::new(Field::new(
        "element",
        DataType::Struct(
            vec![
                Field::new("id", Utf8, true),
                Field::new("prim", DataType::Boolean, true),
            ]
            .into(),
        ),
        true,
    )));

    let expr = ScalarUDF::from(TestArrayElementUDF).call(vec![col("a"), lit(1_i64)]);
    let empty = empty_with_type(list_type);
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: TestArrayElementUDF(a, Int64(1))
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn interval_plus_timestamp() -> Result<()> {
    // SELECT INTERVAL '1' YEAR + '2000-01-01T00:00:00'::timestamp;
    let expr = Expr::BinaryExpr(BinaryExpr::new(
        Box::new(lit(ScalarValue::IntervalYearMonth(Some(12)))),
        Operator::Plus,
        Box::new(cast(
            lit("2000-01-01T00:00:00"),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        )),
    ));
    let empty = empty();
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: IntervalYearMonth("12") + CAST(Utf8("2000-01-01T00:00:00") AS Timestamp(ns))
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn timestamp_subtract_timestamp() -> Result<()> {
    let expr = Expr::BinaryExpr(BinaryExpr::new(
        Box::new(cast(
            lit("1998-03-18"),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        )),
        Operator::Minus,
        Box::new(cast(
            lit("1998-03-18"),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        )),
    ));
    let empty = empty();
    let plan = LogicalPlan::Projection(Projection::try_new(vec![expr], empty)?);

    assert_analyzed_plan_eq!(
        plan,
        @r#"
        Projection: CAST(Utf8("1998-03-18") AS Timestamp(ns)) - CAST(Utf8("1998-03-18") AS Timestamp(ns))
          EmptyRelation: rows=0
        "#
    )
}

#[test]
fn timestamp_subtraction_uses_session_timezone() -> Result<()> {
    let schema = DFSchema::from_unqualified_fields(
        vec![
            Field::new(
                "tstz",
                DataType::Timestamp(TimeUnit::Second, Some("America/New_York".into())),
                true,
            ),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let input = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(schema),
    }));
    let subtract = |left, right| {
        Expr::BinaryExpr(BinaryExpr::new(
            Box::new(col(left)),
            Operator::Minus,
            Box::new(col(right)),
        ))
    };
    let plan = LogicalPlan::Projection(Projection::try_new(
        vec![subtract("tstz", "ts"), subtract("ts", "tstz")],
        input,
    )?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("+08:00".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Projection: CAST(convert_tz(Utf8("UTC"), Utf8("+08:00"), CAST(tstz AS Timestamp(µs))) AS Timestamp(ns)) - ts AS tstz - ts, ts - CAST(convert_tz(Utf8("UTC"), Utf8("+08:00"), CAST(tstz AS Timestamp(µs))) AS Timestamp(ns)) AS ts - tstz
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn in_subquery_cast_subquery() -> Result<()> {
    let empty_int32 = empty_with_type(DataType::Int32);
    let empty_int64 = empty_with_type(DataType::Int64);

    let in_subquery_expr = Expr::InSubquery(InSubquery::new(
        Box::new(col("a")),
        Subquery {
            subquery: empty_int32,
            outer_ref_columns: vec![],
            spans: Spans::new(),
        },
        false,
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(in_subquery_expr, empty_int64)?);
    // add cast for subquery

    assert_analyzed_plan_eq!(
        plan,
        @r"
        Filter: a IN (<subquery>)
          Subquery:
            Projection: CAST(a AS Int64)
              EmptyRelation: rows=0
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn in_subquery_cast_expr() -> Result<()> {
    let empty_int32 = empty_with_type(DataType::Int32);
    let empty_int64 = empty_with_type(DataType::Int64);

    let in_subquery_expr = Expr::InSubquery(InSubquery::new(
        Box::new(col("a")),
        Subquery {
            subquery: empty_int64,
            outer_ref_columns: vec![],
            spans: Spans::new(),
        },
        false,
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(in_subquery_expr, empty_int32)?);

    // add cast for subquery
    assert_analyzed_plan_eq!(
        plan,
        @r"
        Filter: CAST(a AS Int64) IN (<subquery>)
          Subquery:
            EmptyRelation: rows=0
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn in_subquery_cast_all() -> Result<()> {
    let empty_inside = empty_with_type(DataType::Decimal128(10, 5));
    let empty_outside = empty_with_type(DataType::Decimal128(8, 8));

    let in_subquery_expr = Expr::InSubquery(InSubquery::new(
        Box::new(col("a")),
        Subquery {
            subquery: empty_inside,
            outer_ref_columns: vec![],
            spans: Spans::new(),
        },
        false,
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(in_subquery_expr, empty_outside)?);

    // add cast for subquery
    assert_analyzed_plan_eq!(
        plan,
        @r"
        Filter: CAST(a AS Decimal128(13, 8)) IN (<subquery>)
          Subquery:
            Projection: CAST(a AS Decimal128(13, 8))
              EmptyRelation: rows=0
          EmptyRelation: rows=0
        "
    )
}

#[test]
fn timestamp_subtraction_uses_session_wall_clock() -> Result<()> {
    let schema = DFSchema::from_unqualified_fields(
        vec![
            Field::new(
                "tstz",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let input = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(schema),
    }));
    let subtract = |left, right| {
        Expr::BinaryExpr(BinaryExpr::new(
            Box::new(col(left)),
            Operator::Minus,
            Box::new(col(right)),
        ))
    };
    let plan = LogicalPlan::Projection(Projection::try_new(
        vec![subtract("tstz", "ts"), subtract("ts", "tstz")],
        input,
    )?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("America/Los_Angeles".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Projection: convert_tz(Utf8("UTC"), Utf8("America/Los_Angeles"), CAST(tstz AS Timestamp(µs))) - ts AS tstz - ts, ts - convert_tz(Utf8("UTC"), Utf8("America/Los_Angeles"), CAST(tstz AS Timestamp(µs))) AS ts - tstz
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn timestamp_comparison_with_constant_uses_wall_clock() -> Result<()> {
    let input = empty_with_type(DataType::Timestamp(TimeUnit::Microsecond, None));
    // 2020-06-13 21:00:00 in America/Los_Angeles
    let constant = lit(ScalarValue::TimestampMicrosecond(
        Some(1_592_107_200_000_000),
        Some("America/Los_Angeles".into()),
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(col("a").eq(constant), input)?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("America/Los_Angeles".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Filter: a = TimestampMicrosecond(1592082000000000, None)
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn timestamp_comparison_with_constant_out_of_wall_clock_range_keeps_cast() -> Result<()> {
    let input = empty_with_type(DataType::Timestamp(TimeUnit::Microsecond, None));
    // The wall-clock time of the constant in the session time zone is out of range.
    let constant = lit(ScalarValue::TimestampMicrosecond(
        Some(8_210_266_876_799_999_999),
        Some("+05:30".into()),
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(col("a").lt_eq(constant), input)?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("+05:30".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Filter: convert_tz(Utf8("+05:30"), Utf8("UTC"), CAST(a AS Timestamp(µs))) <= TimestampMicrosecond(8210266876799999999, Some("+05:30"))
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn nested_timestamp_comparison_converts_in_session_time_zone() -> Result<()> {
    let item = |data_type| Arc::new(Field::new_list_field(data_type, true));
    let schema = DFSchema::from_unqualified_fields(
        vec![
            Field::new(
                "ntz",
                DataType::List(item(DataType::Timestamp(TimeUnit::Microsecond, None))),
                true,
            ),
            Field::new(
                "ltz",
                DataType::List(item(DataType::Timestamp(
                    TimeUnit::Microsecond,
                    Some("UTC".into()),
                ))),
                true,
            ),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let input = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(schema),
    }));
    let plan = LogicalPlan::Filter(Filter::try_new(col("ntz").eq(col("ltz")), input)?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("America/Los_Angeles".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Filter: convert_tz(Utf8("America/Los_Angeles"), Utf8("UTC"), CAST(ntz AS List(Timestamp(µs)))) = CAST(ltz AS List(Timestamp(µs, "America/Los_Angeles")))
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn timestamp_date_comparison_uses_session_day_start() -> Result<()> {
    let input = empty_with_type(DataType::Timestamp(
        TimeUnit::Microsecond,
        Some("UTC".into()),
    ));
    // 2020-06-14
    let date = lit(ScalarValue::Date32(Some(18_427)));
    let plan = LogicalPlan::Filter(Filter::try_new(
        cast(col("a"), DataType::Date32).eq(date),
        input,
    )?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("America/Los_Angeles".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Filter: a >= TimestampMicrosecond(1592118000000000, Some("UTC")) AND a < TimestampMicrosecond(1592204400000000, Some("UTC"))
          EmptyRelation: rows=0
        "#,
    )
}

#[test]
fn timestamp_set_comparison_uses_session_timezone() -> Result<()> {
    let outer = empty_with_type(DataType::Timestamp(
        TimeUnit::Second,
        Some("America/New_York".into()),
    ));
    let subquery = empty_with_type(DataType::Timestamp(TimeUnit::Nanosecond, None));
    let set_comparison = Expr::SetComparison(SetComparison::new(
        Box::new(col("a")),
        Subquery {
            subquery,
            outer_ref_columns: vec![],
            spans: Spans::new(),
        },
        Operator::Eq,
        SetQuantifier::Any,
    ));
    let plan = LogicalPlan::Filter(Filter::try_new(set_comparison, outer)?);

    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("+08:00".parse()?);
    let rule = Arc::new(TypeCoercion::new());
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        rule,
        plan,
        @r#"
        Filter: CAST(a AS Timestamp(ns, "+08:00")) = ANY (<subquery>)
          Subquery:
            Projection: CAST(convert_tz(Utf8("+08:00"), Utf8("UTC"), CAST(a AS Timestamp(µs))) AS Timestamp(ns, "+08:00")) AS a
              EmptyRelation: rows=0
          EmptyRelation: rows=0
        "#,
    )
}

/// A DATE `d` and a TIMESTAMP `t` labeled UTC, in a session in America/Los_Angeles.
fn date_and_timestamp() -> Result<(Arc<LogicalPlan>, ConfigOptions)> {
    let schema = DFSchema::from_unqualified_fields(
        vec![
            Field::new("d", DataType::Date32, true),
            Field::new(
                "t",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let input = Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(schema),
    }));
    let mut options = ConfigOptions::default();
    options.execution.time_zone = Some("America/Los_Angeles".parse()?);
    Ok((input, options))
}

#[test]
fn date_and_timestamp_case_is_a_timestamp() -> Result<()> {
    let (input, options) = date_and_timestamp()?;
    let case = datafusion_expr::when(col("d").is_null(), col("t")).otherwise(col("d"))?;
    let plan = LogicalPlan::Projection(Projection::try_new(vec![case.alias("c")], input)?);
    let plan = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())]).execute_and_check(
        plan,
        &options,
        |_, _| {},
    )?;
    assert_eq!(
        plan.schema().field(0).data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    );
    assert_snapshot!(plan, @r#"
        Projection: CASE WHEN d IS NULL THEN t ELSE CAST(convert_tz(Utf8("America/Los_Angeles"), Utf8("UTC"), CAST(d AS Timestamp(µs))) AS Timestamp(µs, "UTC")) END AS c
          EmptyRelation: rows=0
        "#);
    Ok(())
}

#[test]
fn date_and_timestamp_comparison_takes_the_date_in_the_session_time_zone() -> Result<()> {
    let (input, options) = date_and_timestamp()?;
    let plan = LogicalPlan::Filter(Filter::try_new(col("d").eq(col("t")), input)?);
    assert_analyzed_plan_with_config_eq_snapshot!(
        options,
        Arc::new(TypeCoercion::new()),
        plan,
        @r#"
        Filter: CAST(convert_tz(Utf8("America/Los_Angeles"), Utf8("UTC"), CAST(d AS Timestamp(µs))) AS Timestamp(µs, "UTC")) = t
          EmptyRelation: rows=0
        "#,
    )
}
