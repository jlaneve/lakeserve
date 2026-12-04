use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::stats::ColumnStatistics;
use datafusion::common::tree_node::{Transformed, TreeNodeRecursion};
use datafusion::common::{Column, Result};
use datafusion::logical_expr::expr_rewriter::unnormalize_cols;
use datafusion::logical_expr::{Aggregate, Expr, LogicalPlan, Operator};
use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;
use lakeserve_common_datafusion::metadata_aggregate::{
    AggregateInput, ExactAggregateStatistics, distinct_count_column, rewrite_aggregate,
};

use super::IcebergTableSource;
use crate::datasource::scan::{IcebergScan, IcebergScanPlan};

#[derive(Debug)]
pub struct IcebergMetadataAggregateRewriter;

struct AggregateRequest {
    scan: Arc<IcebergScan>,
    filters: Vec<Expr>,
    planned: Option<Arc<IcebergScanPlan>>,
    /// The snapshot summary's row count, for an unfiltered scan whose aggregates only count
    /// rows: the request is answered without planning files.
    summary_rows: Option<usize>,
    /// Whether the scan's files are listed as it reads them, rather than planned: the aggregate
    /// is the union of what metadata answers of some files and what reading the others gives.
    listed: bool,
}

#[async_trait]
impl LogicalRewriter for IcebergMetadataAggregateRewriter {
    fn name(&self) -> &str {
        "iceberg_metadata_aggregate"
    }

    async fn rewrite(
        &self,
        plan: LogicalPlan,
        session: &dyn Session,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut requests: Vec<AggregateRequest> = vec![];
        plan.apply_with_subqueries(|plan| {
            let LogicalPlan::Aggregate(aggregate) = plan else {
                return Ok(TreeNodeRecursion::Continue);
            };
            if !aggregate.group_expr.is_empty()
                && (!aggregate
                    .group_expr
                    .iter()
                    .all(|expr| matches!(expr, Expr::Column(_)))
                    || !aggregate
                        .aggr_expr
                        .iter()
                        .any(|expr| distinct_count_column(expr).is_some()))
            {
                return Ok(TreeNodeRecursion::Continue);
            }
            let Some(input) = AggregateInput::try_new(aggregate.input.as_ref()) else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let scan = input.scan();
            let Some(source) = scan.source.downcast_ref::<IcebergTableSource>() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            if scan.fetch.is_some() || !source.scan().metadata_aggregate_enabled() {
                return Ok(TreeNodeRecursion::Continue);
            }
            if !aggregate.aggr_expr.iter().any(supported_aggregate)
                && aggregate_filter(aggregate, &input).is_none()
            {
                return Ok(TreeNodeRecursion::Continue);
            }
            let filters = unnormalize_cols(scan.filters.clone());
            let summary_rows = (filters.is_empty() && aggregate.aggr_expr.iter().all(counts_rows))
                .then(|| source.scan().summary_row_count())
                .flatten();
            match requests.iter_mut().find(|request| {
                Arc::ptr_eq(&request.scan, source.scan()) && request.filters == filters
            }) {
                // Another aggregate over the same scan needs its files.
                Some(request) if summary_rows.is_none() => request.summary_rows = None,
                Some(_) => {}
                None => requests.push(AggregateRequest {
                    scan: Arc::clone(source.scan()),
                    filters,
                    planned: None,
                    summary_rows,
                    listed: false,
                }),
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        for request in requests
            .iter_mut()
            .filter(|request| request.summary_rows.is_none())
        {
            // A scan of files not at hand reads them as it lists them: planning reads none.
            if request
                .scan
                .streams_files(session, &request.filters, None)
                .await?
            {
                request.listed = true;
                continue;
            }
            request.planned = Some(Arc::new(
                request
                    .scan
                    .plan_files(session, &request.filters, None)
                    .await?,
            ));
        }
        plan.transform_up_with_subqueries(|plan| {
            let LogicalPlan::Aggregate(mut aggregate) = plan else {
                return Ok(Transformed::no(plan));
            };
            let Some(input) = AggregateInput::try_new(aggregate.input.as_ref()) else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
            };
            let scan = input.scan();
            let Some(source) = scan.source.downcast_ref::<IcebergTableSource>() else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
            };
            let filters = unnormalize_cols(scan.filters.clone());
            let Some(request) = requests.iter().find(|request| {
                Arc::ptr_eq(&request.scan, source.scan())
                    && request.filters == filters
                    && scan.fetch.is_none()
            }) else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
            };
            if let Some(rows) = request.summary_rows {
                let statistics = SummaryRows {
                    schema: source.scan().schema(),
                    rows,
                };
                return Ok(match rewrite_aggregate(&aggregate, &statistics)? {
                    Some(rewritten) => Transformed::yes(rewritten),
                    None => Transformed::no(LogicalPlan::Aggregate(aggregate)),
                });
            }
            if request.listed {
                // Rows outside every count's filter count for none: the scan's listing leaves
                // out the files that hold none of them, as it reads.
                if let Some(filter) = aggregate_filter(&aggregate, &input) {
                    let mut filters = scan.filters.clone();
                    filters.push(filter);
                    aggregate.input =
                        Arc::new(input.replace_scan(Arc::new(source.clone()), filters)?);
                    return Ok(Transformed::yes(LogicalPlan::Aggregate(aggregate)));
                }
                return Ok(
                    match answered_union(&aggregate, &input, source, &request.filters)? {
                        Some(plan) => Transformed::yes(plan),
                        None => Transformed::no(LogicalPlan::Aggregate(aggregate)),
                    },
                );
            }
            let Some(planned) = &request.planned else {
                return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
            };
            if let Some(filter) = aggregate_filter(&aggregate, &input)
                && let Some(pruned) = source.scan().prune_aggregate_files(planned, &filter)
            {
                let mut filters = scan.filters.clone();
                filters.push(filter);
                aggregate.input = Arc::new(
                    input.replace_scan(Arc::new(source.prepare(Arc::new(pruned))), filters)?,
                );
                return Ok(Transformed::yes(LogicalPlan::Aggregate(aggregate)));
            }
            let statistics =
                source
                    .scan()
                    .has_exact_statistics(planned)
                    .then(|| AggregateStatistics {
                        scan: Arc::clone(source.scan()),
                        planned: Arc::clone(planned),
                    });
            aggregate.input =
                Arc::new(input.replace_source(Arc::new(source.prepare(Arc::clone(planned))))?);
            if let Some(statistics) = statistics
                && let Some(rewritten) = rewrite_aggregate(&aggregate, &statistics)?
            {
                return Ok(Transformed::yes(rewritten));
            }
            // Even when metrics are incomplete, the residual scan reuses this request's file plan.
            Ok(Transformed::yes(LogicalPlan::Aggregate(aggregate)))
        })
    }
}

/// What an aggregate function takes of a scan's rows, which a file's metadata may give.
enum Answer {
    /// `COUNT(*)`: the rows.
    Rows,
    /// `COUNT(column)`: the column's values.
    Values(i32),
    Min(i32),
    Max(i32),
}

/// What `expression`, an aggregate over `input`, takes of the rows, if a file's metadata may
/// give it.
fn answer(expression: &Expr, input: &AggregateInput<'_>, schema: &SchemaRef) -> Option<Answer> {
    use datafusion::functions_aggregate::count::Count;
    use datafusion::functions_aggregate::min_max::{Max, Min};
    let expression = match expression {
        Expr::Alias(alias) => alias.expr.as_ref(),
        expression => expression,
    };
    let Expr::AggregateFunction(call) = expression else {
        return None;
    };
    let params = &call.params;
    if params.filter.is_some()
        || params.distinct
        || !params.order_by.is_empty()
        || params.null_treatment.is_some()
    {
        return None;
    }
    let function = call.func.inner();
    let field_id = |arg: &Expr| {
        let Expr::Column(column) = arg else {
            return None;
        };
        let name = input.source_column(column, schema)?;
        crate::datasource::type_converter::iceberg_field_id(schema.field_with_name(&name).ok()?)
            .ok()?
    };
    match params.args.as_slice() {
        args if function.is::<Count>()
            && !args.is_empty()
            && args
                .iter()
                .all(|arg| matches!(arg, Expr::Literal(value, _) if !value.is_null())) =>
        {
            Some(Answer::Rows)
        }
        [arg] if function.is::<Count>() => Some(Answer::Values(field_id(arg)?)),
        [arg] if function.is::<Min>() => Some(Answer::Min(field_id(arg)?)),
        [arg] if function.is::<Max>() => Some(Answer::Max(field_id(arg)?)),
        _ => None,
    }
}

/// `aggregate` over a scan whose files are listed as it reads them, with `filters`, as the union
/// of its aggregate over the metadata of the files that metadata answers it for, and over the
/// rows of the others; `None` if metadata answers none of its aggregates.
fn answered_union(
    aggregate: &Aggregate,
    input: &AggregateInput<'_>,
    source: &IcebergTableSource,
    filters: &[Expr],
) -> Result<Option<LogicalPlan>> {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::datasource::provider_as_source;
    use datafusion::functions_aggregate::expr_fn::{max, min, sum};
    use datafusion::logical_expr::{LogicalPlanBuilder, cast, lit, when};

    use crate::datasource::predicate::Predicate;
    use crate::datasource::scan::answered::{AnsweredFiles, max_column, min_column, nulls_column};
    use crate::datasource::scan::list_files::{Answers, FileColumn};

    if !aggregate.group_expr.is_empty() {
        return Ok(None);
    }
    let scan = source.scan();
    let schema = scan.schema();
    let Some(answers) = aggregate
        .aggr_expr
        .iter()
        .map(|expression| answer(expression, input, &schema))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let mut bounded = vec![];
    let mut counted = vec![];
    for answer in &answers {
        match answer {
            Answer::Rows => {}
            Answer::Values(id) => counted.push(*id),
            Answer::Min(id) | Answer::Max(id) => bounded.push(*id),
        }
    }
    let columns = schema
        .fields()
        .iter()
        .filter_map(|field| {
            let field_id = crate::datasource::type_converter::iceberg_field_id(field).ok()??;
            (bounded.contains(&field_id) || counted.contains(&field_id)).then(|| FileColumn {
                field_id,
                data_type: field.data_type().clone(),
            })
        })
        .collect::<Vec<_>>();
    let answers_of = Arc::new(Answers {
        filters: filters
            .iter()
            .map(|filter| Predicate::new(scan.iceberg_schema(), filter))
            .collect(),
        bounded,
        counted,
    });

    // The others' rows, read.
    let unanswered =
        IcebergTableSource::new(Arc::new(scan.without_answered(Arc::clone(&answers_of))));
    let read = LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::new(input.replace_source(Arc::new(unanswered))?),
        vec![],
        aggregate.aggr_expr.clone(),
    )?);
    let names: Vec<(String, DataType)> = read
        .schema()
        .fields()
        .iter()
        .map(|field| (field.name().clone(), field.data_type().clone()))
        .collect();
    let column = |name: &str| Expr::Column(Column::new_unqualified(name));

    // The answered files' metadata, aggregated alike.
    let files = AnsweredFiles::new(Arc::clone(scan), filters.to_vec(), answers_of, columns);
    let rows = cast(
        column(crate::datasource::scan::list_files::RECORD_COUNT),
        DataType::Int64,
    );
    let metadata = answers
        .iter()
        .zip(&names)
        .map(|(answer, (name, _))| {
            match answer {
                Answer::Rows => sum(rows.clone()),
                Answer::Values(id) => {
                    sum(rows.clone() - cast(column(&nulls_column(*id)), DataType::Int64))
                }
                Answer::Min(id) => min(column(&min_column(*id))),
                Answer::Max(id) => max(column(&max_column(*id))),
            }
            .alias(name)
        })
        .collect::<Vec<_>>();
    let metadata =
        LogicalPlanBuilder::scan("answered_files", provider_as_source(Arc::new(files)), None)?
            .aggregate(Vec::<Expr>::new(), metadata)?
            .project(
                names
                    .iter()
                    .map(|(name, data_type)| cast(column(name), data_type.clone()).alias(name)),
            )?
            .build()?;

    // Their union, aggregated again.
    let merged = answers
        .iter()
        .zip(&names)
        .enumerate()
        .map(|(index, (answer, (name, _)))| {
            match answer {
                Answer::Rows | Answer::Values(_) => sum(column(name)),
                Answer::Min(_) => min(column(name)),
                Answer::Max(_) => max(column(name)),
            }
            .alias(format!("__answered_{index}"))
        })
        .collect::<Vec<_>>();
    let plan = LogicalPlanBuilder::from(metadata)
        .union(read)?
        .aggregate(Vec::<Expr>::new(), merged)?
        .project(
            answers
                .iter()
                .zip(&names)
                .enumerate()
                .map(|(index, (answer, (name, _)))| {
                    let merged = column(&format!("__answered_{index}"));
                    Ok(match answer {
                        // A count of no rows is zero.
                        Answer::Rows | Answer::Values(_) => {
                            when(merged.clone().is_null(), lit(0i64)).otherwise(merged)?
                        }
                        Answer::Min(_) | Answer::Max(_) => merged,
                    }
                    .alias(name))
                })
                .collect::<Result<Vec<_>>>()?,
        )?
        .build()?;
    Ok(Some(plan))
}

/// Rows outside the union of the filters cannot contribute to a global count.
fn aggregate_filter(aggregate: &Aggregate, input: &AggregateInput<'_>) -> Option<Expr> {
    use datafusion::functions_aggregate::count::Count;
    if !aggregate.group_expr.is_empty() || !input.scan().filters.is_empty() {
        return None;
    }
    let schema = input.scan().source.schema();
    let mut key = None;
    let mut values = Vec::new();
    for expr in &aggregate.aggr_expr {
        let Expr::AggregateFunction(call) = expr else {
            return None;
        };
        if !call.func.inner().is::<Count>() || !call.params.order_by.is_empty() {
            return None;
        }
        let Expr::BinaryExpr(eq) = call.params.filter.as_deref()? else {
            return None;
        };
        for arg in &call.params.args {
            match arg {
                Expr::Column(col) => {
                    input.source_column(col, &schema)?;
                }
                Expr::Literal(_, _) => (),
                _ => return None,
            }
        }
        if eq.op != Operator::Eq {
            return None;
        }
        let (col, value) = match (&*eq.left, &*eq.right) {
            (Expr::Column(col), Expr::Literal(value, _))
            | (Expr::Literal(value, _), Expr::Column(col)) => (col, value),
            _ => return None,
        };
        let name = input.source_column(col, &schema)?;
        if schema.field_with_name(&name).ok()?.data_type() != &value.data_type()
            || key.as_ref().is_some_and(|k| *k != name)
        {
            return None;
        }
        key = Some(name);
        values.push(Expr::Literal(value.clone(), None));
    }
    Some(Expr::Column(Column::new_unqualified(key?)).in_list(values, false))
}

/// Whether an aggregate counts rows, as `COUNT(*)` and `COUNT(1)` do.
fn counts_rows(expression: &Expr) -> bool {
    match expression {
        Expr::Alias(alias) => counts_rows(&alias.expr),
        Expr::AggregateFunction(function) => {
            use datafusion::functions_aggregate::count::Count;
            function.func.inner().is::<Count>()
                && function.params.filter.is_none()
                && !function.params.distinct
                && function
                    .params
                    .args
                    .iter()
                    .all(|arg| matches!(arg, Expr::Literal(value, _) if !value.is_null()))
        }
        _ => false,
    }
}

/// The row count of a snapshot from its summary, which knows no column statistics.
struct SummaryRows {
    schema: SchemaRef,
    rows: usize,
}

impl ExactAggregateStatistics for SummaryRows {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
    fn row_count(&self) -> Option<usize> {
        Some(self.rows)
    }
    fn column_statistics(&self, _logical_path: &[String]) -> Option<ColumnStatistics> {
        None
    }
}

fn supported_aggregate(expression: &Expr) -> bool {
    match expression {
        Expr::Alias(alias) => supported_aggregate(&alias.expr),
        Expr::AggregateFunction(function) => {
            use datafusion::functions_aggregate::count::Count;
            use datafusion::functions_aggregate::min_max::{Max, Min};
            if function.params.filter.is_some()
                || !function.params.order_by.is_empty()
                || function.params.null_treatment.is_some()
            {
                return false;
            }
            let function = function.func.inner();
            function.is::<Count>() || function.is::<Min>() || function.is::<Max>()
        }
        _ => false,
    }
}

/// The exact statistics of a scan's planned files, built for the columns the aggregate asks
/// about: a wide table's other columns would cost more than the rest of planning.
struct AggregateStatistics {
    scan: Arc<IcebergScan>,
    planned: Arc<IcebergScanPlan>,
}

impl ExactAggregateStatistics for AggregateStatistics {
    fn schema(&self) -> SchemaRef {
        self.scan.schema()
    }
    fn row_count(&self) -> Option<usize> {
        Some(
            self.planned
                .tasks
                .iter()
                .map(|task| task.data_file.record_count() as usize)
                .sum(),
        )
    }
    fn uniform_value(&self, column: &str) -> Option<datafusion::common::ScalarValue> {
        self.scan.uniform_value(&self.planned, column)
    }
    fn column_statistics(&self, logical_path: &[String]) -> Option<ColumnStatistics> {
        let [name] = logical_path else {
            return None;
        };
        let column = self.scan.schema().index_of(name).ok()?;
        self.scan.exact_column_statistics(&self.planned, column)
    }
}

#[cfg(test)]
mod tests {
    use datafusion::functions_aggregate::expr_fn::{count, count_distinct, max};
    use datafusion::logical_expr::{col, lit};

    use super::counts_rows;

    #[test]
    fn only_row_counts_are_answered_by_the_summary() {
        assert!(counts_rows(&count(lit(1))));
        assert!(counts_rows(&count(lit(1)).alias("n")));
        assert!(!counts_rows(&count(col("a"))));
        assert!(!counts_rows(&count(lit(
            datafusion::common::ScalarValue::Int64(None)
        ))));
        assert!(!counts_rows(&count_distinct(lit(1))));
        assert!(!counts_rows(&max(col("a"))));
    }
}
