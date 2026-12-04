/// [CREDIT]: https://github.com/apache/datafusion/blob/f911d529a57b211eb44a98b253f97d839f60019f/datafusion/functions-nested/src/lambda_utils.rs
///
/// Shared helpers for `(array, lambda)` higher-order array functions
/// (`filter`, `transform`, `exists`, `forall`, ...).
///
/// Mirrors the `pub(crate)` helpers in `datafusion-functions-nested` 54's
/// `src/lambda_utils.rs`, kept here so every Spark HOF reuses the same
/// argument-unpacking and list-coercion logic instead of duplicating it, with
/// the Spark-specific addition of the optional 0-based index parameter
/// (`index_array`/`offsets_to_indices`).
use std::ops::ControlFlow;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, BooleanBuilder, Int32Array, LargeListArray, ListArray,
    OffsetSizeTrait, new_empty_array, new_null_array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::take_arrays;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::utils::{
    adjust_offsets_for_slice, list_values, list_values_row_number, take_function_args,
};
use datafusion_common::{Result, ScalarValue, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, HigherOrderFunctionArgs, HigherOrderSignature, LambdaArgument, ValueOrLambda,
    Volatility,
};

use crate::error::generic_exec_err;

/// Extracts a `(value, lambda)` pair from a [`ValueOrLambda`] slice.
pub(crate) fn value_lambda_pair<'a, V: std::fmt::Debug, L: std::fmt::Debug>(
    name: &str,
    args: &'a [ValueOrLambda<V, L>],
) -> Result<(&'a V, &'a L)> {
    let [value, lambda] = take_function_args(name, args)?;

    let (ValueOrLambda::Value(value), ValueOrLambda::Lambda(lambda)) = (value, lambda) else {
        return plan_err!(
            "{name} expects a value followed by a lambda, got {value:?} and {lambda:?}"
        );
    };

    Ok((value, lambda))
}

/// Coerces a single list argument for `(array, lambda)` style higher-order functions.
///
/// Normalises `ListView`/`FixedSizeList` → `List` and `LargeListView` → `LargeList`.
pub(crate) fn coerce_single_list_arg(name: &str, arg_types: &[DataType]) -> Result<Vec<DataType>> {
    let list = if arg_types.len() == 1 {
        &arg_types[0]
    } else {
        return plan_err!(
            "{name} function requires 1 value argument, got {}",
            arg_types.len()
        );
    };

    let coerced = match list {
        DataType::List(_) | DataType::LargeList(_) => list.clone(),
        DataType::ListView(field) | DataType::FixedSizeList(field, _) => {
            DataType::List(Arc::clone(field))
        }
        DataType::LargeListView(field) => DataType::LargeList(Arc::clone(field)),
        _ => return plan_err!("{name} expected a list as first argument, got {list}"),
    };

    Ok(vec![coerced])
}

/// Result of extracting flat list values, with fast-path short-circuits handled.
pub(crate) enum ListValuesResult {
    /// Caller should return this value immediately.
    EarlyReturn(ColumnarValue),
    /// Flat values extracted from the list; continue with execution.
    Values(ArrayRef),
}

/// Extracts flat list values, handling all fast-path short-circuits.
///
/// - All-null input → `EarlyReturn(null scalar)`
/// - All sublists empty and non-null → `EarlyReturn(default empty-list scalar)`
/// - Otherwise → `Values(flat_values)`
pub(crate) fn extract_list_values(
    list_array: &ArrayRef,
    return_type: &DataType,
) -> Result<ListValuesResult> {
    // The early returns build arrays of the return type directly. Scalar values would
    // rename the list field (for example, an `element` field to `item`), and the
    // result would then no longer match the planned return type.
    if list_array.null_count() == list_array.len() {
        return Ok(ListValuesResult::EarlyReturn(ColumnarValue::Array(
            new_null_array(return_type, list_array.len()),
        )));
    }

    let values = list_values(list_array)?;

    if values.is_empty() && list_array.null_count() == 0 {
        match return_type {
            DataType::List(field) => {
                return Ok(ListValuesResult::EarlyReturn(ColumnarValue::Array(
                    Arc::new(ListArray::new(
                        Arc::clone(field),
                        OffsetBuffer::new_zeroed(list_array.len()),
                        new_empty_array(field.data_type()),
                        None,
                    )),
                )));
            }
            DataType::LargeList(field) => {
                return Ok(ListValuesResult::EarlyReturn(ColumnarValue::Array(
                    Arc::new(LargeListArray::new(
                        Arc::clone(field),
                        OffsetBuffer::new_zeroed(list_array.len()),
                        new_empty_array(field.data_type()),
                        None,
                    )),
                )));
            }
            _ => {}
        }
    }

    Ok(ListValuesResult::Values(values))
}

/// Arguments of an `(array, lambda)` call whose result needs the lambda.
pub(crate) struct ListLambdaCall<'a> {
    pub(crate) lambda: &'a LambdaArgument,
    pub(crate) list_array: ArrayRef,
    /// Flattened values of `list_array`, see [`list_values`].
    pub(crate) values: ArrayRef,
    /// Element field of the planned list return type.
    pub(crate) field: FieldRef,
}

/// Unpacks the arguments of an `(array, lambda)` function that returns a list.
///
/// Breaks with the result when [`extract_list_values`] short-circuits.
pub(crate) fn list_lambda_call<'a>(
    name: &str,
    args: &'a HigherOrderFunctionArgs,
) -> Result<ControlFlow<ColumnarValue, ListLambdaCall<'a>>> {
    let (list, lambda) = value_lambda_pair(name, &args.args)?;
    let list_array = list.to_array(args.number_rows)?;

    let values = match extract_list_values(&list_array, args.return_type())? {
        ListValuesResult::EarlyReturn(v) => return Ok(ControlFlow::Break(v)),
        ListValuesResult::Values(v) => v,
    };

    let field = match args.return_field.data_type() {
        DataType::List(field) | DataType::LargeList(field) => Arc::clone(field),
        _ => {
            return exec_err!(
                "{name} expected return_field to be a list, got {}",
                args.return_field
            );
        }
    };

    Ok(ControlFlow::Continue(ListLambdaCall {
        lambda,
        list_array,
        values,
        field,
    }))
}

/// Signature of an `(array, lambda)` function.
pub(crate) fn value_lambda_signature() -> HigherOrderSignature {
    HigherOrderSignature::exact(
        vec![ValueOrLambda::Value(()), ValueOrLambda::Lambda(())],
        Volatility::Immutable,
    )
}

/// Element field of the list argument, the type of the lambda's element parameter.
pub(crate) fn list_element_field(name: &str, list: &FieldRef) -> Result<FieldRef> {
    match list.data_type() {
        DataType::List(field) | DataType::LargeList(field) => Ok(Arc::clone(field)),
        other => plan_err!("{name} expected a list, got {other}"),
    }
}

/// Lambda parameters `[element, index]`, or `[index, element]` for an
/// `index_first` instance. Spark lambdas may declare the element alone or the
/// element and its 0-based `Int32` index.
pub(crate) fn element_index_params(element: FieldRef, index_first: bool) -> Vec<FieldRef> {
    let index = Arc::new(Field::new("", DataType::Int32, false));
    if index_first {
        vec![index, element]
    } else {
        vec![element, index]
    }
}

/// Evaluates `lambda` once over the flattened elements of `list_array`, with
/// captured columns repeated once per element of their row.
pub(crate) fn evaluate_per_element(
    lambda: &LambdaArgument,
    params: &[&dyn Fn() -> Result<ArrayRef>],
    list_array: &ArrayRef,
) -> Result<ColumnarValue> {
    lambda.evaluate(params, |arrays| {
        let indices = list_values_row_number(list_array)?;
        Ok(take_arrays(arrays, &indices, None)?)
    })
}

/// [`evaluate_per_element`] for a lambda over the element and its 0-based index.
///
/// `lambda.evaluate` only calls the closures of parameters the body uses, so
/// the index array is never built for a lambda such as `x -> ...`.
pub(crate) fn evaluate_with_element_and_index(
    name: &str,
    lambda: &LambdaArgument,
    list_array: &ArrayRef,
    values: &ArrayRef,
    index_first: bool,
) -> Result<ColumnarValue> {
    let values_param = || Ok(Arc::clone(values));
    let index_param = || index_array(name, list_array);
    let params: [&dyn Fn() -> Result<ArrayRef>; 2] = if index_first {
        [&index_param, &values_param]
    } else {
        [&values_param, &index_param]
    };
    evaluate_per_element(lambda, &params, list_array)
}

/// Per-row boundaries into the flattened values of `list_array`. A null row has
/// an empty range.
pub(crate) fn list_offsets(name: &str, list_array: &ArrayRef) -> Result<Vec<usize>> {
    match list_array.data_type() {
        DataType::List(_) => Ok(offsets_to_usize(&adjust_offsets_for_slice(
            list_array.as_list::<i32>(),
        ))),
        DataType::LargeList(_) => Ok(offsets_to_usize(&adjust_offsets_for_slice(
            list_array.as_list::<i64>(),
        ))),
        other => exec_err!("{name} expected list, got {other}"),
    }
}

/// A list with the kind, offsets and nulls of `list_array` over `values`, which
/// are aligned with the flattened values of `list_array`.
pub(crate) fn list_with_values(
    name: &str,
    list_array: &ArrayRef,
    field: FieldRef,
    values: ArrayRef,
) -> Result<ArrayRef> {
    Ok(match list_array.data_type() {
        DataType::List(_) => {
            let list = list_array.as_list::<i32>();
            Arc::new(ListArray::new(
                field,
                adjust_offsets_for_slice(list),
                values,
                list.nulls().cloned(),
            ))
        }
        DataType::LargeList(_) => {
            let list = list_array.as_list::<i64>();
            Arc::new(LargeListArray::new(
                field,
                adjust_offsets_for_slice(list),
                values,
                list.nulls().cloned(),
            ))
        }
        other => return exec_err!("{name} expected list, got {other}"),
    })
}

/// Invokes `exists` (`stop_on = true`) or `forall` (`stop_on = false`).
///
/// Per row, with Spark's three-valued logic: a `NULL` array gives `NULL`; an
/// element whose predicate is `stop_on` gives `stop_on`; otherwise any `NULL`
/// predicate gives `NULL`; otherwise, including the empty array, `!stop_on`.
pub(crate) fn invoke_boolean_reduce(
    name: &str,
    args: &HigherOrderFunctionArgs,
    stop_on: bool,
) -> Result<ColumnarValue> {
    let (list, lambda) = value_lambda_pair(name, &args.args)?;
    let list_array = list.to_array(args.number_rows)?;
    let values = list_values(&list_array)?;

    let values_param = || Ok(Arc::clone(&values));
    let params: [&dyn Fn() -> Result<ArrayRef>; 1] = [&values_param];
    let result = match evaluate_per_element(lambda, &params, &list_array) {
        Ok(output) => reduce_predicate(name, &list_array, &output, values.len(), stop_on)?,
        // Evaluating every element at once can raise on an element that Spark
        // would never reach; retry in Spark's order before giving up.
        Err(_) => short_circuit_boolean_reduce(name, &list_array, &values, lambda, stop_on)?,
    };
    Ok(ColumnarValue::Array(Arc::new(result)))
}

fn reduce_predicate(
    name: &str,
    list_array: &ArrayRef,
    output: &ColumnarValue,
    num_values: usize,
    stop_on: bool,
) -> Result<BooleanArray> {
    let offsets = list_offsets(name, list_array)?;

    // The lambda body folds to a constant, e.g. `x -> true` or `x -> NULL`.
    if let ColumnarValue::Scalar(ScalarValue::Boolean(value)) = output {
        return three_valued_reduce(list_array, &offsets, stop_on, |_| Ok(*value));
    }

    let predicate = output.clone().into_array(num_values)?;
    let Some(predicate) = predicate.as_any().downcast_ref::<BooleanArray>() else {
        return exec_err!(
            "{name} lambda must return boolean, got {}",
            predicate.data_type()
        );
    };
    three_valued_reduce(list_array, &offsets, stop_on, |index| {
        Ok(if predicate.is_null(index) {
            None
        } else {
            Some(predicate.value(index))
        })
    })
}

/// Evaluates a boolean lambda element by element, stopping each row at the first
/// `stop_on` value, and reduces with Spark's three-valued logic.
///
/// Spark's `ArrayExists`/`ArrayForAll` walk the elements in order and stop at the
/// first `true`/`false`, so an element past the stopping point is never evaluated
/// and can never raise. Evaluating the whole flattened batch at once, as the
/// vectorized path does, raises on elements Spark would have skipped.
/// This is the recovery path for that case: it costs one lambda
/// evaluation per element, so callers must only reach it once the vectorized
/// evaluation has already failed.
fn short_circuit_boolean_reduce(
    name: &str,
    list_array: &ArrayRef,
    values: &ArrayRef,
    lambda: &LambdaArgument,
    stop_on: bool,
) -> Result<BooleanArray> {
    let offsets = list_offsets(name, list_array)?;
    let row_numbers = list_values_row_number(list_array)?;

    three_valued_reduce(list_array, &offsets, stop_on, |index| {
        let element = values.slice(index, 1);
        let element_param = || Ok(Arc::clone(&element));
        let params: [&dyn Fn() -> Result<ArrayRef>; 1] = [&element_param];
        let output = lambda.evaluate(&params, |arrays| {
            Ok(take_arrays(arrays, &row_numbers.slice(index, 1), None)?)
        })?;
        single_boolean(name, &output)
    })
}

/// Reduces each row of `list_array` over the per-element values `element`
/// returns, in order, stopping at the first `stop_on`. See
/// [`invoke_boolean_reduce`] for the result.
fn three_valued_reduce(
    list_array: &ArrayRef,
    offsets: &[usize],
    stop_on: bool,
    mut element: impl FnMut(usize) -> Result<Option<bool>>,
) -> Result<BooleanArray> {
    let nulls = list_array.nulls();
    let num_rows = list_array.len();
    let mut builder = BooleanBuilder::with_capacity(num_rows);

    for row in 0..num_rows {
        if nulls.is_some_and(|n| n.is_null(row)) {
            builder.append_null();
            continue;
        }
        let mut stopped = false;
        let mut any_null = false;
        for index in offsets[row]..offsets[row + 1] {
            match element(index)? {
                Some(value) if value == stop_on => {
                    stopped = true;
                    break;
                }
                Some(_) => {}
                None => any_null = true,
            }
        }
        if stopped {
            builder.append_value(stop_on);
        } else if any_null {
            builder.append_null();
        } else {
            builder.append_value(!stop_on);
        }
    }

    Ok(builder.finish())
}

fn offsets_to_usize<O: OffsetSizeTrait>(offsets: &OffsetBuffer<O>) -> Vec<usize> {
    offsets.iter().map(|offset| offset.as_usize()).collect()
}

fn single_boolean(name: &str, output: &ColumnarValue) -> Result<Option<bool>> {
    if let ColumnarValue::Scalar(ScalarValue::Boolean(value)) = output {
        return Ok(*value);
    }
    let array = output.clone().into_array(1)?;
    let Some(array) = array.as_any().downcast_ref::<BooleanArray>() else {
        return exec_err!(
            "{name} lambda must return boolean, got {}",
            array.data_type()
        );
    };
    if array.is_null(0) {
        Ok(None)
    } else {
        Ok(Some(array.value(0)))
    }
}

/// 0-based per-sublist positions aligned with the flattened values of `list_array`.
pub(crate) fn index_array(name: &str, list_array: &ArrayRef) -> Result<ArrayRef> {
    match list_array.data_type() {
        DataType::List(_) => {
            offsets_to_indices(name, &adjust_offsets_for_slice(list_array.as_list::<i32>()))
        }
        DataType::LargeList(_) => {
            offsets_to_indices(name, &adjust_offsets_for_slice(list_array.as_list::<i64>()))
        }
        other => exec_err!("{name} expected list, got {other}"),
    }
}

fn offsets_to_indices<O: OffsetSizeTrait>(
    name: &str,
    offsets: &OffsetBuffer<O>,
) -> Result<ArrayRef> {
    let total = offsets.last().as_usize() - offsets.first().as_usize();
    let mut out: Vec<i32> = Vec::with_capacity(total);
    for &[start, end] in offsets.array_windows::<2>() {
        let len = end.as_usize() - start.as_usize();
        let len = i32::try_from(len)
            .map_err(|_| generic_exec_err(name, "array too large for Int32 index"))?;
        out.extend(0..len);
    }
    Ok(Arc::new(Int32Array::from(out)) as ArrayRef)
}

/// Extracts a `(value, value, lambda)` triple from a [`ValueOrLambda`] slice.
pub(crate) fn values_lambda_triple<'a, V: std::fmt::Debug, L: std::fmt::Debug>(
    name: &str,
    args: &'a [ValueOrLambda<V, L>],
) -> Result<(&'a V, &'a V, &'a L)> {
    let [left, right, lambda] = take_function_args(name, args)?;
    let (ValueOrLambda::Value(left), ValueOrLambda::Value(right), ValueOrLambda::Lambda(lambda)) =
        (left, right, lambda)
    else {
        return plan_err!(
            "{name} expects two values followed by a lambda, got {left:?}, {right:?} and {lambda:?}"
        );
    };
    Ok((left, right, lambda))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Array, ArrayRef, Int32Array, ListArray};
    use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion_common::Result;
    use datafusion_expr::ColumnarValue;

    use super::{ListValuesResult, extract_list_values};

    fn element_list(offsets: Vec<i32>, nulls: Option<NullBuffer>) -> (ArrayRef, DataType) {
        let field = Arc::new(Field::new("element", DataType::Int32, true));
        let list = ListArray::new(
            Arc::clone(&field),
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(Vec::<i32>::new())),
            nulls,
        );
        (Arc::new(list), DataType::List(field))
    }

    fn early_return_type(list: &ArrayRef, return_type: &DataType) -> Result<Option<DataType>> {
        Ok(match extract_list_values(list, return_type)? {
            ListValuesResult::EarlyReturn(ColumnarValue::Array(array))
                if array.len() == list.len() =>
            {
                Some(array.data_type().clone())
            }
            _ => None,
        })
    }

    #[test]
    fn early_returns_keep_the_return_list_field() -> Result<()> {
        let (empty, return_type) = element_list(vec![0, 0, 0], None);
        assert_eq!(early_return_type(&empty, &return_type)?, Some(return_type));

        let (null, return_type) =
            element_list(vec![0, 0, 0], Some(NullBuffer::from(vec![false, false])));
        assert_eq!(early_return_type(&null, &return_type)?, Some(return_type));
        Ok(())
    }
}
