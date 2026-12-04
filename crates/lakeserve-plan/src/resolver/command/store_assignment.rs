//! Spark's store assignment: which types a write accepts for a table column, and how it converts
//! the written values.

use std::sync::Arc;

use datafusion::functions::core::get_field;
use datafusion_common::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion_common::{DFSchemaRef, ScalarValue};
use datafusion_expr::expr::{HigherOrderFunction, Lambda, LambdaVariable};
use datafusion_expr::{Expr, ExprSchemable, HigherOrderUDF, ScalarUDF, cast, lit, when};
use lakeserve_common_datafusion::extension::SessionExtensionAccessor;
use lakeserve_common_datafusion::session::plan::PlanService;
use lakeserve_common_datafusion::variant::is_variant_storage_type;
use lakeserve_function::scalar::array::spark_array_transform::SparkArrayTransform;
use lakeserve_function::scalar::map::spark_transform_keys::SparkTransformKeys;
use lakeserve_function::scalar::map::spark_transform_values::SparkTransformValues;
use lakeserve_function::scalar::misc::raise_error::RaiseError;
use lakeserve_function::scalar::spark_struct_rename::SparkStructRename;
use lakeserve_function::scalar::struct_function::StructFunction;

use crate::config::StoreAssignmentPolicy;
use crate::error::{PlanError, PlanResult};
use crate::resolver::PlanResolver;

mod types;
pub(super) use types::store_assignment_compatible;
use types::{
    ansi_store_assignment_compatible, is_nested_type, is_numeric_type, list_element_field,
    map_fields, strict_store_assignment_compatible,
};

/// How the fields of a written struct are matched to the fields of a table's struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FieldMatch {
    Position,
    /// By position, as for an INSERT with a column list, which reports missing fields as
    /// missing data.
    PositionInColumnList,
    Name,
}

impl PlanResolver<'_> {
    /// Converts a value written to the column `column` of `table` as Spark's table output
    /// resolution does under the session's store assignment policy.
    pub(super) fn store_assign(
        &self,
        expr: Expr,
        column: &Field,
        fields: FieldMatch,
        table: &str,
        schema: &DFSchemaRef,
    ) -> PlanResult<Expr> {
        self.assign_field(
            expr,
            column,
            fields,
            table,
            schema,
            &[column.name().clone()],
        )
    }

    fn assign_field(
        &self,
        expr: Expr,
        column: &Field,
        fields: FieldMatch,
        table: &str,
        schema: &DFSchemaRef,
        path: &[String],
    ) -> PlanResult<Expr> {
        let source = expr.get_type(schema)?;
        let target = column.data_type();
        let policy = self.config.store_assignment_policy;
        let value = if source == *target {
            expr.clone()
        } else if is_variant_storage_type(&source) && is_variant_storage_type(target) {
            cast(expr.clone(), target.clone())
        } else if policy == StoreAssignmentPolicy::Legacy {
            self.cast_value(expr.clone(), target.clone(), None, false, false, schema)?
        } else {
            self.check_store_assignment(&source, target, fields, table, path)?;
            if is_nested_type(&source) && is_nested_type(target) {
                self.assign_nested(expr.clone(), column, fields, table, schema, path)?
            } else if policy == StoreAssignmentPolicy::Ansi
                && is_numeric_type(&source)
                && is_numeric_type(target)
                && !strict_store_assignment_compatible(&source, target)
            {
                let value =
                    self.cast_value(expr.clone(), target.clone(), None, true, true, schema)?;
                let message = format!(
                    "[CAST_OVERFLOW_IN_TABLE_INSERT] Fail to assign a value of {} type to the {} \
                     type column or variable {} due to an overflow. Use `try_cast` on the input \
                     value to tolerate overflow and return NULL instead.",
                    self.sql_type(&source)?,
                    self.sql_type(target)?,
                    quote_path(path)
                );
                when(
                    expr.clone().is_not_null().and(value.clone().is_null()),
                    raise(message),
                )
                .otherwise(value)?
            } else {
                self.cast_value(expr.clone(), target.clone(), None, false, true, schema)?
            }
        };
        if column.is_nullable() || !value.nullable(schema)? {
            return Ok(value);
        }
        let message = format!(
            "[NOT_NULL_ASSERT_VIOLATION] NULL value appeared in non-nullable field: {}.",
            quote_path(path)
        );
        Ok(when(value.clone().is_null(), raise(message)).otherwise(value)?)
    }

    fn assign_nested(
        &self,
        expr: Expr,
        column: &Field,
        fields: FieldMatch,
        table: &str,
        schema: &DFSchemaRef,
        path: &[String],
    ) -> PlanResult<Expr> {
        let source = expr.get_type(schema)?;
        let target = column.data_type();
        let child = |name: &str| [path, &[name.to_string()]].concat();
        let value = if let (DataType::Struct(source), DataType::Struct(target)) = (&source, target)
        {
            let pairs = self.match_struct_fields(source, target, fields, table, path)?;
            let unique_fields = source
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    Arc::new(
                        field
                            .as_ref()
                            .clone()
                            .with_name(format!("__store_field_{i}")),
                    )
                })
                .collect::<Fields>();
            let renamed = ScalarUDF::from(SparkStructRename::new(DataType::Struct(unique_fields)))
                .call(vec![expr.clone()]);
            let values = pairs
                .into_iter()
                .map(|(source_field, target_field)| {
                    let index = source
                        .iter()
                        .position(|field| std::ptr::eq(field, source_field))
                        .ok_or_else(|| PlanError::internal("missing store assignment field"))?;
                    let value = get_field()
                        .call(vec![renamed.clone(), lit(format!("__store_field_{index}"))]);
                    self.assign_field(
                        value,
                        target_field,
                        fields,
                        table,
                        schema,
                        &child(target_field.name()),
                    )
                })
                .collect::<PlanResult<Vec<_>>>()?;
            let names = target.iter().map(|field| field.name().clone()).collect();
            let value = ScalarUDF::from(StructFunction::new(names)).call(values);
            // The fields already hold the target types and were checked for nulls one by one:
            // the struct takes the target's fields, including non-null ones, which a cast from
            // nullable fields refuses.
            let value = ScalarUDF::from(SparkStructRename::new(column.data_type().clone()))
                .call(vec![value]);
            when(
                expr.clone().is_null(),
                lit(ScalarValue::try_new_null(column.data_type())?),
            )
            .otherwise(value)?
        } else if let (Some(source), Some(target)) =
            (list_element_field(&source), list_element_field(target))
        {
            let parameter = format!("__store_element_{}", path.len());
            let variable =
                Expr::LambdaVariable(LambdaVariable::new(parameter.clone(), Some(source.clone())));
            let body =
                self.assign_field(variable, target, fields, table, schema, &child("element"))?;
            let input = cast(expr.clone(), DataType::List(source.clone()));
            Expr::HigherOrderFunction(HigherOrderFunction::new(
                Arc::new(HigherOrderUDF::new_from_impl(SparkArrayTransform::new())),
                vec![input, Expr::Lambda(Lambda::new(vec![parameter], body))],
            ))
        } else if let (Some((source_key, source_value)), Some((target_key, target_value))) =
            (map_fields(&source), map_fields(target))
        {
            let key_name = format!("__store_key_{}", path.len());
            let value_name = format!("__store_value_{}", path.len());
            let key = Expr::LambdaVariable(LambdaVariable::new(
                key_name.clone(),
                Some(Arc::new(source_key.clone())),
            ));
            let key = self.assign_field(key, target_key, fields, table, schema, &child("key"))?;
            let value = Expr::HigherOrderFunction(HigherOrderFunction::new(
                Arc::new(HigherOrderUDF::new_from_impl(SparkTransformKeys::new(
                    false,
                ))),
                vec![
                    expr.clone(),
                    Expr::Lambda(Lambda::new(vec![key_name.clone(), value_name.clone()], key)),
                ],
            ));
            let variable = Expr::LambdaVariable(LambdaVariable::new(
                value_name.clone(),
                Some(Arc::new(source_value.clone())),
            ));
            let body = self.assign_field(
                variable,
                target_value,
                fields,
                table,
                schema,
                &child("value"),
            )?;
            Expr::HigherOrderFunction(HigherOrderFunction::new(
                Arc::new(HigherOrderUDF::new_from_impl(SparkTransformValues::new())),
                vec![
                    value,
                    Expr::Lambda(Lambda::new(vec![key_name, value_name], body)),
                ],
            ))
        } else {
            return Err(self.cannot_safely_cast(&source, target, table, path));
        };
        if matches!(target, DataType::Map(_, _)) {
            // The keys and values already hold the target types and were checked for nulls one
            // by one: the map takes the target's fields, including a non-null value, which a cast
            // from a nullable value refuses since DataFusion 56 casts the structs in maps by name.
            return Ok(ScalarUDF::from(SparkStructRename::new(target.clone())).call(vec![value]));
        }
        Ok(cast(value, target.clone()))
    }

    /// Checks that a value of type `source` can be stored in a field of type `target` at `path`.
    fn check_store_assignment(
        &self,
        source: &DataType,
        target: &DataType,
        fields: FieldMatch,
        table: &str,
        path: &[String],
    ) -> PlanResult<()> {
        let child = |name: &str| [path, &[name.to_string()]].concat();
        if let DataType::Dictionary(_, source) = source {
            return self.check_store_assignment(source, target, fields, table, path);
        }
        if let DataType::Dictionary(_, target) = target {
            return self.check_store_assignment(source, target, fields, table, path);
        }
        if source == &DataType::Null {
            return Ok(());
        }
        if let (Some(source), Some(target)) =
            (list_element_field(source), list_element_field(target))
        {
            return self.check_store_assignment(
                source.data_type(),
                target.data_type(),
                fields,
                table,
                &child("element"),
            );
        }
        if let (Some((source_key, source_value)), Some((target_key, target_value))) =
            (map_fields(source), map_fields(target))
        {
            self.check_store_assignment(
                source_key.data_type(),
                target_key.data_type(),
                fields,
                table,
                &child("key"),
            )?;
            return self.check_store_assignment(
                source_value.data_type(),
                target_value.data_type(),
                fields,
                table,
                &child("value"),
            );
        }
        if let (DataType::Struct(source_fields), DataType::Struct(target_fields)) = (source, target)
        {
            for (source_field, target_field) in
                self.match_struct_fields(source_fields, target_fields, fields, table, path)?
            {
                self.check_store_assignment(
                    source_field.data_type(),
                    target_field.data_type(),
                    fields,
                    table,
                    &child(target_field.name()),
                )?;
            }
            return Ok(());
        }
        let compatible = !is_nested_type(source)
            && !is_nested_type(target)
            && match self.config.store_assignment_policy {
                StoreAssignmentPolicy::Strict => strict_store_assignment_compatible(source, target),
                _ => ansi_store_assignment_compatible(source, target),
            };
        if compatible {
            Ok(())
        } else {
            Err(self.cannot_safely_cast(source, target, table, path))
        }
    }

    /// Pairs the fields of a written struct with the table struct's fields they are stored in.
    fn match_struct_fields<'a>(
        &self,
        source: &'a Fields,
        target: &'a Fields,
        fields: FieldMatch,
        table: &str,
        path: &[String],
    ) -> PlanResult<Vec<(&'a FieldRef, &'a FieldRef)>> {
        let names = |fields: &[FieldRef]| {
            quote_names(&fields.iter().map(|f| f.name().clone()).collect::<Vec<_>>())
        };
        let extra_fields = |extra: &[FieldRef]| {
            incompatible(
                table,
                "EXTRA_STRUCT_FIELDS",
                format!(
                    "Cannot write extra fields {} to the struct {}.",
                    names(extra),
                    quote_path(path)
                ),
            )
        };
        match fields {
            FieldMatch::Position | FieldMatch::PositionInColumnList => {
                if source.len() < target.len() && fields == FieldMatch::PositionInColumnList {
                    let path = [path, &[target[source.len()].name().clone()]].concat();
                    return Err(incompatible(
                        table,
                        "CANNOT_FIND_DATA",
                        format!(
                            "Cannot find data for the output column {}.",
                            quote_path(&path)
                        ),
                    ));
                }
                if source.len() < target.len() {
                    return Err(incompatible(
                        table,
                        "STRUCT_MISSING_FIELDS",
                        format!(
                            "Struct {} missing fields: {}.",
                            quote_path(path),
                            names(&target[source.len()..])
                        ),
                    ));
                }
                if source.len() > target.len() {
                    return Err(extra_fields(&source[target.len()..]));
                }
                Ok(source.iter().zip(target.iter()).collect())
            }
            FieldMatch::Name => {
                let same_name = |a: &FieldRef, b: &FieldRef| {
                    if self.config.case_sensitive {
                        a.name() == b.name()
                    } else {
                        a.name().eq_ignore_ascii_case(b.name())
                    }
                };
                let pairs = target
                    .iter()
                    .map(|target_field| {
                        let mut matches = source
                            .iter()
                            .filter(|source_field| same_name(source_field, target_field));
                        let source_field = matches.next().ok_or_else(|| {
                            let path = [path, &[target_field.name().clone()]].concat();
                            incompatible(
                                table,
                                "CANNOT_FIND_DATA",
                                format!(
                                    "Cannot find data for the output column {}.",
                                    quote_path(&path)
                                ),
                            )
                        })?;
                        if matches.next().is_some() {
                            return Err(incompatible(
                                table,
                                "AMBIGUOUS_COLUMN_NAME",
                                format!(
                                    "Ambiguous column name {} in the input data.",
                                    quote_path(&[path, &[target_field.name().clone()]].concat())
                                ),
                            ));
                        }
                        Ok((source_field, target_field))
                    })
                    .collect::<PlanResult<Vec<_>>>()?;
                let extra = source
                    .iter()
                    .filter(|source_field| !target.iter().any(|t| same_name(source_field, t)))
                    .cloned()
                    .collect::<Vec<_>>();
                if extra.is_empty() {
                    Ok(pairs)
                } else {
                    Err(extra_fields(&extra))
                }
            }
        }
    }

    fn cannot_safely_cast(
        &self,
        source: &DataType,
        target: &DataType,
        table: &str,
        path: &[String],
    ) -> PlanError {
        let types = self
            .sql_type(source)
            .and_then(|source| Ok((source, self.sql_type(target)?)));
        match types {
            Ok((source, target)) => incompatible(
                table,
                "CANNOT_SAFELY_CAST",
                format!(
                    "Cannot safely cast {} {source} to {target}.",
                    quote_path(path)
                ),
            ),
            Err(e) => e,
        }
    }

    /// A type as Spark's error messages name it, quoted: `"INT"`, `"DECIMAL(2,1)"`.
    pub(in crate::resolver) fn sql_type(&self, data_type: &DataType) -> PlanResult<String> {
        let name = self
            .ctx
            .extension::<PlanService>()?
            .plan_formatter()
            .data_type_to_simple_string(data_type)?;
        Ok(format!("\"{}\"", name.to_ascii_uppercase()))
    }
}

fn raise(message: String) -> Expr {
    ScalarUDF::from(RaiseError::new()).call(vec![lit(message)])
}

fn incompatible(table: &str, condition: &str, detail: String) -> PlanError {
    PlanError::AnalysisError(format!(
        "[INCOMPATIBLE_DATA_FOR_TABLE.{condition}] Cannot write incompatible data for the table \
         {table}: {detail}"
    ))
}

/// The error of a write whose query has more or fewer columns than it writes.
pub(super) fn arity_mismatch(
    table: &str,
    table_columns: &[String],
    data_columns: &[String],
) -> PlanError {
    let (condition, reason) = if data_columns.len() > table_columns.len() {
        ("TOO_MANY_DATA_COLUMNS", "too many")
    } else {
        ("NOT_ENOUGH_DATA_COLUMNS", "not enough")
    };
    PlanError::AnalysisError(format!(
        "[INSERT_COLUMN_ARITY_MISMATCH.{condition}] Cannot write to {table}, the reason is \
         {reason} data columns:\nTable columns: {}.\nData columns: {}.",
        quote_names(table_columns),
        quote_names(data_columns)
    ))
}

/// The error of a write by name whose query has columns the table does not have.
pub(super) fn extra_columns(table: &str, columns: &[String]) -> PlanError {
    incompatible(
        table,
        "EXTRA_COLUMNS",
        format!("Cannot write extra columns {}.", quote_names(columns)),
    )
}

/// The error of a write by name whose query lacks a column that must be written.
pub(super) fn cannot_find_data(table: &str, column: &str) -> PlanError {
    incompatible(
        table,
        "CANNOT_FIND_DATA",
        format!(
            "Cannot find data for the output column {}.",
            quote_identifier(column)
        ),
    )
}

fn quote_names(names: &[String]) -> String {
    names
        .iter()
        .map(|name| quote_identifier(name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Quotes an identifier as Spark's error messages do.
pub(super) fn quote_identifier(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

fn quote_path(path: &[String]) -> String {
    path.iter()
        .map(|name| quote_identifier(name))
        .collect::<Vec<_>>()
        .join(".")
}
