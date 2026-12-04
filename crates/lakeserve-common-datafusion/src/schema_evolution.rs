use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, FixedSizeListArray, LargeListArray, ListArray, MapArray, StructArray,
    new_null_array,
};
use datafusion::arrow::compute::{CastOptions, can_cast_types, cast_with_options};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::ipc::writer::StreamWriter;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{DataFusionError, Result, ScalarValue, exec_datafusion_err, exec_err};
use datafusion::functions::core::getfield::GetFieldFunc;
use datafusion::parquet::arrow::{PARQUET_FIELD_ID_META_KEY, RowNumber};
use datafusion::physical_expr::expressions::{self, CastExpr, Column, Literal};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_expr_adapter::{PhysicalExprAdapter, PhysicalExprAdapterFactory};
use datafusion::physical_plan::ColumnarValue;
use datafusion::physical_plan::fingerprint::{Fingerprinter, NoFingerprint};
use datafusion_common::format::DEFAULT_CAST_OPTIONS;
use parquet_variant_compute::{VariantArray, unshred_variant};

use crate::array::record_batch::cast_array_recursively;
use crate::variant::{is_binary_variant_field, is_variant_arrow_field, is_variant_storage_type};

pub const FIELD_DEFAULT_METADATA_KEY: &str = "lakeserve.schema_evolution.default";
pub const FIELD_ALIASES_METADATA_KEY: &str = "lakeserve.schema_evolution.aliases";

/// Preserve the Arrow type and value of a missing-field default across plan serialization.
pub fn encode_field_default(value: &ScalarValue) -> Result<String> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        value.data_type(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![value.to_array_of_size(1)?])?;
    let mut bytes = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut bytes, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
    }
    serde_json::to_string(&bytes).map_err(|error| DataFusionError::External(Box::new(error)))
}

pub(crate) fn field_default_array(field: &Field, rows: usize) -> Result<Option<ArrayRef>> {
    let Some(encoded) = field.metadata().get(FIELD_DEFAULT_METADATA_KEY) else {
        return Ok(None);
    };
    let value = decode_field_default_array(encoded)?;
    let value = cast_array_with_schema_evolution(
        &value,
        field,
        &DEFAULT_CAST_OPTIONS,
        StructFieldMatching::Name,
    )?;
    let indices = datafusion::arrow::array::UInt32Array::from(vec![0; rows]);
    Ok(Some(datafusion::arrow::compute::take(
        value.as_ref(),
        &indices,
        None,
    )?))
}

fn decode_field_default_array(encoded: &str) -> Result<ArrayRef> {
    let bytes: Vec<u8> = serde_json::from_str(encoded)
        .map_err(|error| DataFusionError::External(Box::new(error)))?;
    let mut reader = StreamReader::try_new(Cursor::new(bytes), None)?;
    let batch = reader
        .next()
        .transpose()?
        .ok_or_else(|| exec_datafusion_err!("Missing encoded field default"))?;
    if batch.num_rows() != 1 || batch.num_columns() != 1 || reader.next().is_some() {
        return exec_err!("Invalid encoded field default");
    }
    Ok(batch.column(0).clone())
}

pub fn decode_field_default(encoded: &str) -> Result<ScalarValue> {
    default_array_to_scalar(decode_field_default_array(encoded)?)
}

pub fn field_default(field: &Field) -> Result<Option<ScalarValue>> {
    let Some(value) = field_default_array(field, 1)? else {
        return Ok(None);
    };
    default_array_to_scalar(value).map(Some)
}

fn default_array_to_scalar(value: ArrayRef) -> Result<ScalarValue> {
    // ScalarValue::try_from_array reconstructs list fields without their metadata.
    let scalar = match value.data_type() {
        DataType::List(_) => ScalarValue::List(Arc::new(
            value
                .as_any()
                .downcast_ref::<ListArray>()
                .ok_or_else(|| exec_datafusion_err!("Expected list default"))?
                .clone(),
        )),
        DataType::LargeList(_) => ScalarValue::LargeList(Arc::new(
            value
                .as_any()
                .downcast_ref::<LargeListArray>()
                .ok_or_else(|| exec_datafusion_err!("Expected large-list default"))?
                .clone(),
        )),
        DataType::FixedSizeList(_, _) => ScalarValue::FixedSizeList(Arc::new(
            value
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| exec_datafusion_err!("Expected fixed-list default"))?
                .clone(),
        )),
        _ => ScalarValue::try_from_array(&value, 0)?,
    };
    Ok(scalar)
}

/// A typed missing-field default whose nested field metadata survives constant folding.
#[derive(Debug, Clone)]
pub struct SchemaEvolutionDefaultExpr {
    field: Arc<Field>,
    value: ArrayRef,
}

impl SchemaEvolutionDefaultExpr {
    pub fn try_new(field: Arc<Field>) -> Result<Self> {
        let value = field_default_array(&field, 1)?
            .ok_or_else(|| exec_datafusion_err!("Missing default for '{}'", field.name()))?;
        Ok(Self { field, value })
    }
    pub fn field(&self) -> &Arc<Field> {
        &self.field
    }
}

impl PartialEq for SchemaEvolutionDefaultExpr {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field
    }
}
impl Eq for SchemaEvolutionDefaultExpr {}
impl std::hash::Hash for SchemaEvolutionDefaultExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.field.hash(state);
    }
}
impl std::fmt::Display for SchemaEvolutionDefaultExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SCHEMA_EVOLUTION_DEFAULT({})", self.field.name())
    }
}
impl PhysicalExpr for SchemaEvolutionDefaultExpr {
    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
    fn data_type(&self, _input: &Schema) -> Result<DataType> {
        Ok(self.field.data_type().clone())
    }
    fn nullable(&self, _input: &Schema) -> Result<bool> {
        Ok(self.field.is_nullable())
    }
    fn return_field(&self, _input: &Schema) -> Result<Arc<Field>> {
        Ok(self.field.clone())
    }
    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        if !children.is_empty() {
            return exec_err!("SchemaEvolutionDefaultExpr has no children");
        }
        Ok(self)
    }
    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let indices = datafusion::arrow::array::UInt32Array::from(vec![0; batch.num_rows()]);
        Ok(ColumnarValue::Array(datafusion::arrow::compute::take(
            self.value.as_ref(),
            &indices,
            None,
        )?))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StructFieldMatching {
    #[default]
    Name,
    FieldId,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SchemaEvolutionTimezoneMode {
    #[default]
    Strict,
    Relaxed,
}

#[derive(Debug)]
pub struct SchemaEvolutionPhysicalExprAdapterFactory {}

impl PhysicalExprAdapterFactory for SchemaEvolutionPhysicalExprAdapterFactory {
    fn fingerprint(&self, state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
        let Self {} = self;
        // What the factory below writes of the same adapter.
        state.write_hash(&StructFieldMatching::Name);
        state.write_hash(&SchemaEvolutionTimezoneMode::Strict);
        Ok(())
    }

    fn create(
        &self,
        logical_file_schema: SchemaRef,
        physical_file_schema: SchemaRef,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        create_schema_evolution_adapter(
            logical_file_schema,
            physical_file_schema,
            StructFieldMatching::Name,
            SchemaEvolutionTimezoneMode::Strict,
        )
    }
}

#[derive(Debug)]
pub struct SchemaEvolutionPhysicalExprAdapterFactoryWithMatching {
    matching: StructFieldMatching,
    timezone_mode: SchemaEvolutionTimezoneMode,
}

impl SchemaEvolutionPhysicalExprAdapterFactoryWithMatching {
    pub fn new(matching: StructFieldMatching) -> Self {
        Self {
            matching,
            timezone_mode: SchemaEvolutionTimezoneMode::Strict,
        }
    }

    pub fn new_relaxed_timezone(matching: StructFieldMatching) -> Self {
        Self {
            matching,
            timezone_mode: SchemaEvolutionTimezoneMode::Relaxed,
        }
    }
}

impl PhysicalExprAdapterFactory for SchemaEvolutionPhysicalExprAdapterFactoryWithMatching {
    fn fingerprint(&self, state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
        let Self {
            matching,
            timezone_mode,
        } = self;
        state.write_hash(matching);
        state.write_hash(timezone_mode);
        Ok(())
    }

    fn create(
        &self,
        logical_file_schema: SchemaRef,
        physical_file_schema: SchemaRef,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        create_schema_evolution_adapter(
            logical_file_schema,
            physical_file_schema,
            self.matching,
            self.timezone_mode,
        )
    }
}

fn create_schema_evolution_adapter(
    logical_file_schema: SchemaRef,
    physical_file_schema: SchemaRef,
    matching: StructFieldMatching,
    timezone_mode: SchemaEvolutionTimezoneMode,
) -> Result<Arc<dyn PhysicalExprAdapter>> {
    let (column_mapping, default_values) =
        create_column_mapping(&logical_file_schema, &physical_file_schema, matching)?;

    Ok(Arc::new(SchemaEvolutionPhysicalExprAdapter {
        logical_file_schema,
        physical_file_schema,
        column_mapping,
        default_values,
        matching,
        timezone_mode,
    }))
}

type ColumnMapping = (Vec<Option<usize>>, Vec<Option<ScalarValue>>);

pub(crate) fn create_column_mapping(
    logical_schema: &Schema,
    physical_schema: &Schema,
    matching: StructFieldMatching,
) -> Result<ColumnMapping> {
    let mut column_mapping = Vec::with_capacity(logical_schema.fields().len());
    let mut default_values = Vec::with_capacity(logical_schema.fields().len());
    // Matching each logical field by scanning every physical field is quadratic in a wide
    // table's columns, and runs for every file a scan opens.
    let by_field_id = (matching == StructFieldMatching::FieldId)
        .then(|| FieldsById::new(physical_schema.fields()));

    for logical_field in logical_schema.fields() {
        // Reader-generated positions have no field ID.
        // Match their typed virtual fields before applying persisted-column rules.
        let physical_field = if logical_field.try_extension_type::<RowNumber>().is_ok() {
            physical_schema
                .fields()
                .iter()
                .enumerate()
                .find(|(_, field)| {
                    field.name() == logical_field.name()
                        && field.try_extension_type::<RowNumber>().is_ok()
                })
        } else if let Some(found) = by_field_id
            .as_ref()
            .map(|fields| fields.find(logical_field))
            .transpose()?
            .flatten()
        {
            Some(found)
        } else {
            find_matching_struct_field(physical_schema.fields(), logical_field, matching)?
        };
        match physical_field {
            Some((physical_index, _)) => {
                column_mapping.push(Some(physical_index));
                default_values.push(None);
            }
            None => {
                column_mapping.push(None);
                let default_value = if let Some(value) = field_default(logical_field)? {
                    Some(value)
                } else if logical_field.is_nullable() {
                    Some(
                        ScalarValue::try_from(logical_field.data_type())
                            .unwrap_or(ScalarValue::Null),
                    )
                } else if matching == StructFieldMatching::FieldId {
                    None
                } else {
                    Some(
                        ScalarValue::new_zero(logical_field.data_type())
                            .unwrap_or(ScalarValue::Null),
                    )
                };
                default_values.push(default_value);
            }
        }
    }

    Ok((column_mapping, default_values))
}

#[derive(Debug, Clone)]
struct SchemaEvolutionPhysicalExprAdapter {
    logical_file_schema: SchemaRef,
    physical_file_schema: SchemaRef,
    column_mapping: Vec<Option<usize>>,
    default_values: Vec<Option<ScalarValue>>,
    matching: StructFieldMatching,
    timezone_mode: SchemaEvolutionTimezoneMode,
}

impl PhysicalExprAdapter for SchemaEvolutionPhysicalExprAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let rewriter = SchemaEvolutionPhysicalExprRewriter {
            logical_file_schema: &self.logical_file_schema,
            physical_file_schema: &self.physical_file_schema,
            column_mapping: &self.column_mapping,
            default_values: &self.default_values,
            matching: self.matching,
            timezone_mode: self.timezone_mode,
        };
        expr.transform(|expr| rewriter.rewrite_expr(Arc::clone(&expr)))
            .data()
    }
}

struct SchemaEvolutionPhysicalExprRewriter<'a> {
    logical_file_schema: &'a Schema,
    physical_file_schema: &'a Schema,
    column_mapping: &'a [Option<usize>],
    default_values: &'a [Option<ScalarValue>],
    matching: StructFieldMatching,
    timezone_mode: SchemaEvolutionTimezoneMode,
}

impl<'a> SchemaEvolutionPhysicalExprRewriter<'a> {
    fn rewrite_expr(
        &self,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        if let Some(transformed) = self.try_rewrite_struct_field_access(&expr)? {
            return Ok(Transformed::yes(transformed));
        }
        if let Some(column) = expr.downcast_ref::<Column>() {
            return self.rewrite_column(Arc::clone(&expr), column);
        }
        Ok(Transformed::no(expr))
    }

    fn try_rewrite_struct_field_access(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        let get_field_expr =
            match ScalarFunctionExpr::try_downcast_func::<GetFieldFunc>(expr.as_ref()) {
                Some(expr) => expr,
                None => return Ok(None),
            };

        let source_expr = match get_field_expr.args().first() {
            Some(expr) => expr,
            None => return Ok(None),
        };
        let field_name_expr = match get_field_expr.args().get(1) {
            Some(expr) => expr,
            None => return Ok(None),
        };

        let lit = match field_name_expr.downcast_ref::<expressions::Literal>() {
            Some(lit) => lit,
            None => return Ok(None),
        };
        let field_name = match lit.value().try_as_str().flatten() {
            Some(name) => name,
            None => return Ok(None),
        };

        let column = match source_expr.downcast_ref::<Column>() {
            Some(column) => column,
            None => return Ok(None),
        };

        let logical_field_index = match self.logical_file_schema.index_of(column.name()) {
            Ok(index) => index,
            Err(_) => return Ok(None),
        };
        let physical_field_index = match self.column_mapping.get(logical_field_index) {
            Some(Some(index)) => *index,
            _ => return Ok(None),
        };
        let physical_field = self.physical_file_schema.field(physical_field_index);
        let physical_struct_fields = match physical_field.data_type() {
            DataType::Struct(fields) => fields,
            _ => return Ok(None),
        };
        let logical_field = self.logical_file_schema.field(logical_field_index);
        let logical_struct_fields = match logical_field.data_type() {
            DataType::Struct(fields) => fields,
            _ => return Ok(None),
        };
        let logical_struct_field = match logical_struct_fields
            .iter()
            .find(|f| f.name() == field_name)
        {
            Some(field) => field,
            None => return Ok(None),
        };
        if find_matching_struct_field(physical_struct_fields, logical_struct_field, self.matching)?
            .is_some()
        {
            return Ok(None);
        }

        // The structural cast also preserves null parents when a child has a default.
        if field_default(logical_struct_field)?.is_some() {
            return Ok(None);
        }
        if !logical_struct_field.is_nullable() && self.matching == StructFieldMatching::FieldId {
            return exec_err!(
                "Required field '{}' is missing and has no default",
                logical_struct_field.name()
            );
        }
        let null_value = ScalarValue::Null.cast_to(logical_struct_field.data_type())?;
        Ok(Some(Arc::new(Literal::new(null_value))))
    }

    fn rewrite_column(
        &self,
        expr: Arc<dyn PhysicalExpr>,
        column: &Column,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        let logical_field_index = match self.logical_file_schema.index_of(column.name()) {
            Ok(index) => index,
            Err(_) => {
                if self
                    .physical_file_schema
                    .field_with_name(column.name())
                    .is_ok()
                {
                    return Ok(Transformed::no(expr));
                } else {
                    return exec_err!(
                        "Column '{}' not found in either logical or physical schema",
                        column.name()
                    );
                }
            }
        };

        let logical_field = self.logical_file_schema.field(logical_field_index);

        match self.column_mapping.get(logical_field_index) {
            Some(Some(physical_index)) => {
                let physical_field = self.physical_file_schema.field(*physical_index);
                self.handle_existing_column(
                    expr,
                    column,
                    logical_field,
                    physical_field,
                    *physical_index,
                )
            }
            Some(None) => {
                if let Some(Some(default_value)) = self.default_values.get(logical_field_index) {
                    if logical_field.data_type().is_nested()
                        && logical_field
                            .metadata()
                            .contains_key(FIELD_DEFAULT_METADATA_KEY)
                    {
                        return Ok(Transformed::yes(Arc::new(
                            SchemaEvolutionDefaultExpr::try_new(Arc::new(logical_field.clone()))?,
                        )));
                    }
                    Ok(Transformed::yes(Arc::new(Literal::new(
                        default_value.clone(),
                    ))))
                } else if logical_field.is_nullable() {
                    let null_value = ScalarValue::Null.cast_to(logical_field.data_type())?;
                    Ok(Transformed::yes(Arc::new(Literal::new(null_value))))
                } else {
                    exec_err!(
                        "Non-nullable column '{}' is missing from physical schema and no default value provided",
                        column.name()
                    )
                }
            }
            None => exec_err!(
                "Column mapping not found for logical field index {}",
                logical_field_index
            ),
        }
    }

    fn handle_existing_column(
        &self,
        expr: Arc<dyn PhysicalExpr>,
        column: &Column,
        logical_field: &Field,
        physical_field: &Field,
        physical_index: usize,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        let needs_column_update =
            column.index() != physical_index || column.name() != physical_field.name();
        let needs_type_cast = logical_field.data_type() != physical_field.data_type();

        match (needs_column_update, needs_type_cast) {
            (false, false) => Ok(Transformed::no(expr)),
            (true, false) => {
                let new_column =
                    Column::new_with_schema(physical_field.name(), self.physical_file_schema)?;
                Ok(Transformed::yes(Arc::new(new_column)))
            }
            (false, true) => self.apply_type_cast(expr, logical_field, physical_field),
            (true, true) => {
                let new_column =
                    Column::new_with_schema(physical_field.name(), self.physical_file_schema)?;
                self.apply_type_cast(Arc::new(new_column), logical_field, physical_field)
            }
        }
    }

    fn apply_type_cast(
        &self,
        column_expr: Arc<dyn PhysicalExpr>,
        logical_field: &Field,
        physical_field: &Field,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        if !can_cast_field_with_schema_evolution(physical_field, logical_field, self.matching)? {
            return exec_err!(
                "Cannot cast column '{}' from '{}' (physical) to '{}' (logical)",
                logical_field.name(),
                physical_field.data_type(),
                logical_field.data_type()
            );
        }

        // TODO: Expose a pruning target for FieldId casts so Iceberg can prune nested Parquet
        // leaves without weakening its field-identity semantics.
        if self.matching == StructFieldMatching::Name
            && is_pure_name_structural_narrowing(physical_field, logical_field)
        {
            return Ok(Transformed::yes(Arc::new(CastExpr::new_with_target_field(
                column_expr,
                Arc::new(logical_field.clone()),
                None,
            ))));
        }

        // A plain cast lets a comparison with a literal run on the file's narrower decimals.
        if is_decimal_widening(physical_field.data_type(), logical_field.data_type()) {
            return Ok(Transformed::yes(Arc::new(CastExpr::new_with_target_field(
                column_expr,
                Arc::new(logical_field.clone()),
                None,
            ))));
        }

        let input_field = Arc::new(physical_field.clone());
        let target_field = Arc::new(logical_field.clone());
        let cast = match self.timezone_mode {
            SchemaEvolutionTimezoneMode::Strict => {
                SchemaEvolutionCastColumnExpr::new_with_matching(
                    column_expr,
                    input_field,
                    target_field,
                    None,
                    self.matching,
                )
            }
            SchemaEvolutionTimezoneMode::Relaxed => {
                SchemaEvolutionCastColumnExpr::new_relaxed_timezone(
                    column_expr,
                    input_field,
                    target_field,
                    None,
                    self.matching,
                )
            }
        };
        Ok(Transformed::yes(Arc::new(cast)))
    }
}

/// Returns whether casting `source` to `target` widens a decimal without changing any value.
fn is_decimal_widening(source: &DataType, target: &DataType) -> bool {
    let (source_precision, source_scale) = match source {
        DataType::Decimal32(precision, scale)
        | DataType::Decimal64(precision, scale)
        | DataType::Decimal128(precision, scale) => (precision, scale),
        _ => return false,
    };
    matches!(target, DataType::Decimal128(precision, scale)
        if precision >= source_precision && scale == source_scale)
}

/// Returns whether DataFusion's name-based nested cast is equivalent to Lakeserve's cast.
/// Keeping the native cast for these shapes lets Parquet derive a leaf-level projection.
fn is_pure_name_structural_narrowing(source: &Field, target: &Field) -> bool {
    if is_variant_arrow_field(source)
        || is_variant_arrow_field(target)
        || is_variant_storage_type(source.data_type())
        || is_variant_storage_type(target.data_type())
    {
        return false;
    }

    match (source.data_type(), target.data_type()) {
        (DataType::Struct(source_fields), DataType::Struct(target_fields)) => {
            target_fields.iter().all(|target_field| {
                source_fields
                    .iter()
                    .find(|source_field| source_field.name() == target_field.name())
                    .is_some_and(|source_field| {
                        is_pure_name_structural_narrowing(source_field, target_field)
                    })
            })
        }
        (DataType::List(source_item), DataType::List(target_item))
        | (DataType::LargeList(source_item), DataType::LargeList(target_item)) => {
            is_pure_name_structural_narrowing(source_item, target_item)
        }
        _ => {
            source.data_type() == target.data_type()
                && !source.data_type().is_nested()
                && !target.data_type().is_nested()
        }
    }
}

fn can_cast_field_with_schema_evolution(
    source: &Field,
    target: &Field,
    matching: StructFieldMatching,
) -> Result<bool> {
    if source.data_type() == &DataType::Null {
        return Ok(target.is_nullable());
    }
    if source.is_nullable() && !target.is_nullable() {
        return Ok(false);
    }
    if source.data_type() == target.data_type() {
        return Ok(true);
    }
    if crate::uuid::is_uuid_field(target)
        && matches!(
            (source.data_type(), target.data_type()),
            (
                DataType::FixedSizeBinary(16),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) | (
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
                DataType::FixedSizeBinary(16)
            )
        )
    {
        return Ok(true);
    }
    if is_binary_variant_field(source) && is_binary_variant_field(target) {
        return Ok(true);
    }
    if is_variant_arrow_field(target) && is_variant_storage_type(source.data_type()) {
        return Ok(true);
    }

    match (source.data_type(), target.data_type()) {
        (DataType::Struct(from_fields), DataType::Struct(to_fields)) => {
            validate_struct_compatibility_with_variant(from_fields, to_fields, matching)?;
            Ok(true)
        }
        (
            DataType::List(from_elem) | DataType::LargeList(from_elem),
            DataType::List(to_elem) | DataType::LargeList(to_elem),
        ) => can_cast_field_with_schema_evolution(from_elem, to_elem, matching),
        (
            DataType::FixedSizeList(from_elem, from_len),
            DataType::FixedSizeList(to_elem, to_len),
        ) => {
            if from_len != to_len {
                return Ok(false);
            }
            can_cast_field_with_schema_evolution(from_elem, to_elem, matching)
        }
        (DataType::Map(from_entries, _), DataType::Map(to_entries, _)) => {
            validate_map_entries_compatibility(from_entries, to_entries, matching)?;
            Ok(true)
        }
        _ => Ok(can_cast_types(source.data_type(), target.data_type())),
    }
}

// Arrow Parquet readers and writers spell the field-ID metadata key differently.
const STRUCT_FIELD_ID_METADATA_KEYS: [&str; 2] = [PARQUET_FIELD_ID_META_KEY, "parquet.field.id"];

/// Fields by their field ID, for matching many fields against one list of them.
struct FieldsById<'a> {
    fields: &'a [Arc<Field>],
    /// Each ID's field, or `None` when several fields have it.
    indices: HashMap<&'a str, Option<usize>>,
}

impl<'a> FieldsById<'a> {
    fn new(fields: &'a [Arc<Field>]) -> Self {
        let mut indices = HashMap::with_capacity(fields.len());
        for (index, field) in fields.iter().enumerate() {
            if let Some(id) = struct_field_id(field) {
                indices
                    .entry(id)
                    .and_modify(|found: &mut Option<usize>| *found = None)
                    .or_insert(Some(index));
            }
        }
        Self { fields, indices }
    }

    /// The field with `target`'s field ID, as [`find_matching_struct_field`] finds it; `None` if
    /// no field has that ID.
    fn find(&self, target: &Field) -> Result<Option<(usize, &'a Arc<Field>)>> {
        let Some(target_id) = struct_field_id(target) else {
            return Ok(None);
        };
        match self.indices.get(target_id) {
            None => Ok(None),
            Some(None) => exec_err!("Multiple physical fields match field ID {target_id}"),
            Some(Some(index)) => Ok(Some((*index, &self.fields[*index]))),
        }
    }
}

fn struct_field_id(field: &Field) -> Option<&str> {
    STRUCT_FIELD_ID_METADATA_KEYS
        .iter()
        .find_map(|key| field.metadata().get(key).map(String::as_str))
}

fn find_matching_struct_field<'a>(
    source_fields: &'a [Arc<Field>],
    target_field: &Field,
    matching: StructFieldMatching,
) -> Result<Option<(usize, &'a Arc<Field>)>> {
    Ok(match matching {
        StructFieldMatching::Name => source_fields
            .iter()
            .enumerate()
            .find(|(_, source)| source.name() == target_field.name()),
        StructFieldMatching::FieldId => {
            if let Some(target_id) = struct_field_id(target_field) {
                let mut identified = source_fields
                    .iter()
                    .enumerate()
                    .filter(|(_, source)| struct_field_id(source) == Some(target_id));
                if let Some(found) = identified.next() {
                    if identified.next().is_some() {
                        return exec_err!("Multiple physical fields match field ID {target_id}");
                    }
                    return Ok(Some(found));
                }
            }
            let aliases: Vec<String> = target_field
                .metadata()
                .get(FIELD_ALIASES_METADATA_KEY)
                .map(|value| serde_json::from_str(value))
                .transpose()
                .map_err(|error| DataFusionError::External(Box::new(error)))?
                .unwrap_or_default();
            let mut matches = source_fields.iter().enumerate().filter(|(_, source)| {
                match struct_field_id(source) {
                    Some(_) => false,
                    None => aliases.contains(source.name()),
                }
            });
            let found = matches.next();
            if matches.next().is_some() {
                return exec_err!(
                    "Multiple physical fields match aliases of {}",
                    target_field.name()
                );
            }
            found
        }
    })
}

fn validate_struct_compatibility_with_variant(
    source_fields: &[Arc<Field>],
    target_fields: &[Arc<Field>],
    matching: StructFieldMatching,
) -> Result<()> {
    if matching == StructFieldMatching::Name
        && !target_fields.iter().any(|target| {
            find_matching_struct_field(source_fields, target, matching)
                .is_ok_and(|field| field.is_some())
        })
    {
        return exec_err!(
            "Cannot cast struct with {} fields to {} fields because there is no field name overlap",
            source_fields.len(),
            target_fields.len()
        );
    }

    for target_field in target_fields {
        match find_matching_struct_field(source_fields, target_field, matching)? {
            Some((_, source_field)) => {
                if !can_cast_field_with_schema_evolution(source_field, target_field, matching)? {
                    return exec_err!(
                        "Cannot cast struct field '{}' from type {} to type {}",
                        target_field.name(),
                        source_field.data_type(),
                        target_field.data_type()
                    );
                }
            }
            None if target_field.is_nullable() => {}
            None if field_default(target_field)?.is_some_and(|value| !value.is_null()) => {}
            None => {
                return exec_err!(
                    "Cannot cast struct: target field '{}' is non-nullable but missing from source. \
                     Cannot fill with NULL.",
                    target_field.name()
                );
            }
        }
    }

    Ok(())
}

fn validate_map_entries_compatibility(
    source_entries: &Field,
    target_entries: &Field,
    matching: StructFieldMatching,
) -> Result<()> {
    let (DataType::Struct(source_fields), DataType::Struct(target_fields)) =
        (source_entries.data_type(), target_entries.data_type())
    else {
        return exec_err!("map entries must use struct types");
    };

    for target_field in target_fields {
        // Arrow map key/value fields are structural wrappers without column-mapping metadata.
        match source_fields
            .iter()
            .find(|source| source.name() == target_field.name())
        {
            Some(source_field)
                if can_cast_field_with_schema_evolution(source_field, target_field, matching)? => {}
            Some(source_field) => {
                return exec_err!(
                    "Cannot cast map entry '{}' from type {} to type {}",
                    target_field.name(),
                    source_field.data_type(),
                    target_field.data_type()
                );
            }
            None if target_field.is_nullable() => {}
            None => {
                return exec_err!(
                    "Cannot cast map: target entry '{}' is non-nullable but missing from source. \
                     Cannot fill with NULL.",
                    target_field.name()
                );
            }
        }
    }

    Ok(())
}

#[derive(Debug, Clone, Eq)]
pub struct SchemaEvolutionCastColumnExpr {
    expr: Arc<dyn PhysicalExpr>,
    input_field: Arc<Field>,
    target_field: Arc<Field>,
    cast_options: CastOptions<'static>,
    matching: StructFieldMatching,
    timezone_mode: SchemaEvolutionTimezoneMode,
}

impl PartialEq for SchemaEvolutionCastColumnExpr {
    fn eq(&self, other: &Self) -> bool {
        self.expr.eq(&other.expr)
            && self.input_field.eq(&other.input_field)
            && self.target_field.eq(&other.target_field)
            && self.cast_options.eq(&other.cast_options)
            && self.matching.eq(&other.matching)
            && self.timezone_mode.eq(&other.timezone_mode)
    }
}

impl std::hash::Hash for SchemaEvolutionCastColumnExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.expr.hash(state);
        self.input_field.hash(state);
        self.target_field.hash(state);
        self.cast_options.hash(state);
        self.matching.hash(state);
        self.timezone_mode.hash(state);
    }
}

impl std::fmt::Display for SchemaEvolutionCastColumnExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SCHEMA_EVOLUTION_CAST_COLUMN({} AS {:?})",
            self.expr,
            self.target_field.data_type()
        )
    }
}

impl SchemaEvolutionCastColumnExpr {
    pub fn new(
        expr: Arc<dyn PhysicalExpr>,
        input_field: Arc<Field>,
        target_field: Arc<Field>,
        cast_options: Option<CastOptions<'static>>,
    ) -> Self {
        Self::new_with_matching(
            expr,
            input_field,
            target_field,
            cast_options,
            StructFieldMatching::Name,
        )
    }

    pub fn new_with_matching(
        expr: Arc<dyn PhysicalExpr>,
        input_field: Arc<Field>,
        target_field: Arc<Field>,
        cast_options: Option<CastOptions<'static>>,
        matching: StructFieldMatching,
    ) -> Self {
        Self::from_parts(
            expr,
            input_field,
            target_field,
            cast_options,
            matching,
            SchemaEvolutionTimezoneMode::Strict,
        )
    }

    pub fn new_relaxed_timezone(
        expr: Arc<dyn PhysicalExpr>,
        input_field: Arc<Field>,
        target_field: Arc<Field>,
        cast_options: Option<CastOptions<'static>>,
        matching: StructFieldMatching,
    ) -> Self {
        Self::from_parts(
            expr,
            input_field,
            target_field,
            cast_options,
            matching,
            SchemaEvolutionTimezoneMode::Relaxed,
        )
    }

    fn from_parts(
        expr: Arc<dyn PhysicalExpr>,
        input_field: Arc<Field>,
        target_field: Arc<Field>,
        cast_options: Option<CastOptions<'static>>,
        matching: StructFieldMatching,
        timezone_mode: SchemaEvolutionTimezoneMode,
    ) -> Self {
        Self {
            expr,
            input_field,
            target_field,
            cast_options: cast_options.unwrap_or(DEFAULT_CAST_OPTIONS),
            matching,
            timezone_mode,
        }
    }

    pub fn input_field(&self) -> &Arc<Field> {
        &self.input_field
    }

    pub fn target_field(&self) -> &Arc<Field> {
        &self.target_field
    }

    pub const fn matching(&self) -> StructFieldMatching {
        self.matching
    }

    pub const fn timezone_mode(&self) -> SchemaEvolutionTimezoneMode {
        self.timezone_mode
    }

    fn cast_array(&self, array: &ArrayRef) -> Result<ArrayRef> {
        match self.timezone_mode {
            SchemaEvolutionTimezoneMode::Strict => cast_array_with_schema_evolution(
                array,
                self.target_field.as_ref(),
                &self.cast_options,
                self.matching,
            ),
            SchemaEvolutionTimezoneMode::Relaxed => cast_array_with_schema_evolution_relaxed_tz(
                array,
                self.target_field.as_ref(),
                &self.cast_options,
                self.matching,
            ),
        }
    }
}

impl PhysicalExpr for SchemaEvolutionCastColumnExpr {
    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(self.target_field.data_type().clone())
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(self.target_field.is_nullable())
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let value = self.expr.evaluate(batch)?;
        match value {
            ColumnarValue::Array(array) => Ok(ColumnarValue::Array(self.cast_array(&array)?)),
            ColumnarValue::Scalar(scalar)
                if scalar.data_type() == *self.target_field.data_type() =>
            {
                Ok(ColumnarValue::Scalar(scalar))
            }
            ColumnarValue::Scalar(scalar) => {
                let as_array = scalar.to_array_of_size(1)?;
                let casted = self.cast_array(&as_array)?;
                Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                    casted.as_ref(),
                    0,
                )?))
            }
        }
    }

    fn return_field(&self, _input_schema: &Schema) -> Result<Arc<Field>> {
        Ok(Arc::clone(&self.target_field))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.expr]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        assert_eq!(children.len(), 1);
        let child = children.pop().ok_or_else(|| {
            DataFusionError::Plan("SchemaEvolutionCastColumnExpr requires a child".to_string())
        })?;
        Ok(Arc::new(Self::from_parts(
            child,
            Arc::clone(&self.input_field),
            Arc::clone(&self.target_field),
            Some(self.cast_options.clone()),
            self.matching,
            self.timezone_mode,
        )))
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

pub fn cast_array_with_schema_evolution(
    source: &ArrayRef,
    target_field: &Field,
    cast_options: &CastOptions,
    matching: StructFieldMatching,
) -> Result<ArrayRef> {
    cast_array_with_schema_evolution_inner(source, target_field, cast_options, matching, false)
}

pub fn cast_array_with_schema_evolution_relaxed_tz(
    source: &ArrayRef,
    target_field: &Field,
    cast_options: &CastOptions,
    matching: StructFieldMatching,
) -> Result<ArrayRef> {
    cast_array_with_schema_evolution_inner(source, target_field, cast_options, matching, true)
}

fn cast_array_with_schema_evolution_inner(
    source: &ArrayRef,
    target_field: &Field,
    cast_options: &CastOptions,
    matching: StructFieldMatching,
    relaxed_timezone: bool,
) -> Result<ArrayRef> {
    if is_variant_arrow_field(target_field) && is_variant_storage_type(source.data_type()) {
        return cast_variant_array_with_schema_evolution(source, target_field, cast_options);
    }

    if source.data_type() == target_field.data_type() {
        return Ok(Arc::clone(source));
    }

    if let Some(array) = crate::uuid::cast_uuid_array(source, target_field)? {
        return Ok(array);
    }

    if relaxed_timezone
        && let (DataType::Timestamp(source_unit, _), DataType::Timestamp(target_unit, _)) =
            (source.data_type(), target_field.data_type())
    {
        let source_without_timezone = DataType::Timestamp(*source_unit, None);
        let source = cast_array_recursively(source, &source_without_timezone)?;
        let target_without_timezone = DataType::Timestamp(*target_unit, None);
        let scaled = cast_with_options(&source, &target_without_timezone, cast_options)?;
        return cast_array_recursively(&scaled, target_field.data_type());
    }

    // Convert only offsets here so nested values retain schema-evolution field matching.
    let offset_cast = match (source.data_type(), target_field.data_type()) {
        (DataType::LargeList(element), DataType::List(_)) => Some(cast_with_options(
            source,
            &DataType::List(Arc::clone(element)),
            cast_options,
        )?),
        (DataType::List(element), DataType::LargeList(_)) => Some(cast_with_options(
            source,
            &DataType::LargeList(Arc::clone(element)),
            cast_options,
        )?),
        _ => None,
    };
    let source = offset_cast.as_ref().unwrap_or(source);

    match target_field.data_type() {
        DataType::Struct(target_fields) => cast_struct_array_with_schema_evolution(
            source,
            target_fields,
            cast_options,
            matching,
            relaxed_timezone,
        ),
        DataType::List(target_elem) => {
            let Some(source_list) = source.as_any().downcast_ref::<ListArray>() else {
                return exec_err!(
                    "Cannot cast column of type {} to list type. Source must be a list to cast to list.",
                    source.data_type()
                );
            };
            let casted_values = cast_array_with_schema_evolution_inner(
                source_list.values(),
                target_elem.as_ref(),
                cast_options,
                matching,
                relaxed_timezone,
            )?;
            Ok(Arc::new(ListArray::new(
                Arc::clone(target_elem),
                source_list.offsets().clone(),
                casted_values,
                source_list.nulls().cloned(),
            )))
        }
        DataType::LargeList(target_elem) => {
            let Some(source_list) = source.as_any().downcast_ref::<LargeListArray>() else {
                return exec_err!(
                    "Cannot cast column of type {} to large list type. Source must be a large list to cast to large list.",
                    source.data_type()
                );
            };
            let casted_values = cast_array_with_schema_evolution_inner(
                source_list.values(),
                target_elem.as_ref(),
                cast_options,
                matching,
                relaxed_timezone,
            )?;
            Ok(Arc::new(LargeListArray::new(
                Arc::clone(target_elem),
                source_list.offsets().clone(),
                casted_values,
                source_list.nulls().cloned(),
            )))
        }
        DataType::FixedSizeList(target_elem, target_len) => {
            let Some(source_list) = source.as_any().downcast_ref::<FixedSizeListArray>() else {
                return exec_err!(
                    "Cannot cast column of type {} to fixed size list type. Source must be a fixed size list to cast to fixed size list.",
                    source.data_type()
                );
            };
            let source_len = source_list.value_length();
            if &source_len != target_len {
                return exec_err!(
                    "Cannot cast fixed size list with length {} to length {}",
                    source_len,
                    target_len
                );
            }
            let casted_values = cast_array_with_schema_evolution_inner(
                source_list.values(),
                target_elem.as_ref(),
                cast_options,
                matching,
                relaxed_timezone,
            )?;
            Ok(Arc::new(FixedSizeListArray::new(
                Arc::clone(target_elem),
                *target_len,
                casted_values,
                source_list.nulls().cloned(),
            )))
        }
        DataType::Map(target_entries, ordered) => {
            let Some(source_map) = source.as_any().downcast_ref::<MapArray>() else {
                return exec_err!(
                    "Cannot cast column of type {} to map type. Source must be a map to cast to map.",
                    source.data_type()
                );
            };

            let DataType::Struct(target_kv_fields) = target_entries.data_type() else {
                return exec_err!(
                    "Invalid map entries type {}, expected struct",
                    target_entries.data_type()
                );
            };

            let num_entries = source_map.entries().len();
            let mut kv_arrays: Vec<ArrayRef> = Vec::with_capacity(target_kv_fields.len());
            let mut kv_fields: Vec<Arc<Field>> = Vec::with_capacity(target_kv_fields.len());

            for target_child in target_kv_fields {
                // Match the synthetic key/value wrapper by name, then apply mapping recursively.
                kv_fields.push(Arc::clone(target_child));
                match source_map.entries().column_by_name(target_child.name()) {
                    Some(source_child) => kv_arrays.push(cast_array_with_schema_evolution_inner(
                        source_child,
                        target_child.as_ref(),
                        cast_options,
                        matching,
                        relaxed_timezone,
                    )?),
                    None => kv_arrays.push(new_null_array(target_child.data_type(), num_entries)),
                }
            }

            let new_entries = StructArray::new(kv_fields.into(), kv_arrays, None);
            Ok(Arc::new(MapArray::try_new(
                Arc::clone(target_entries),
                source_map.offsets().clone(),
                new_entries,
                source_map.nulls().cloned(),
                *ordered,
            )?))
        }
        _ => Ok(cast_with_options(
            source,
            target_field.data_type(),
            cast_options,
        )?),
    }
}

fn cast_variant_array_with_schema_evolution(
    source: &ArrayRef,
    target_field: &Field,
    cast_options: &CastOptions,
) -> Result<ArrayRef> {
    let DataType::Struct(target_fields) = target_field.data_type() else {
        return exec_err!(
            "Cannot cast variant column to non-struct type {}",
            target_field.data_type()
        );
    };
    let variant = VariantArray::try_new(source.as_ref())?;
    let unshredded = unshred_variant(&variant)?;
    let unshredded = Arc::new(unshredded.into_inner()) as ArrayRef;
    cast_struct_array_to_fields(
        &unshredded,
        target_fields,
        cast_options,
        StructFieldMatching::Name,
        false,
    )
}

fn cast_struct_array_with_schema_evolution(
    source: &ArrayRef,
    target_fields: &[Arc<Field>],
    cast_options: &CastOptions,
    matching: StructFieldMatching,
    relaxed_timezone: bool,
) -> Result<ArrayRef> {
    if source.data_type() == &DataType::Null
        || (!source.is_empty() && source.null_count() == source.len())
    {
        return Ok(new_null_array(
            &DataType::Struct(target_fields.to_vec().into()),
            source.len(),
        ));
    }

    let Some(source_struct) = source.as_any().downcast_ref::<StructArray>() else {
        return exec_err!(
            "Cannot cast column of type {} to struct type. Source must be a struct to cast to struct.",
            source.data_type()
        );
    };
    validate_struct_compatibility_with_variant(source_struct.fields(), target_fields, matching)?;
    cast_struct_array_to_fields(
        source,
        target_fields,
        cast_options,
        matching,
        relaxed_timezone,
    )
}

fn cast_struct_array_to_fields(
    source: &ArrayRef,
    target_fields: &[Arc<Field>],
    cast_options: &CastOptions,
    matching: StructFieldMatching,
    relaxed_timezone: bool,
) -> Result<ArrayRef> {
    let Some(source_struct) = source.as_any().downcast_ref::<StructArray>() else {
        return exec_err!(
            "Cannot cast column of type {} to struct type. Source must be a struct to cast to struct.",
            source.data_type()
        );
    };
    let num_rows = source.len();
    let mut fields: Vec<Arc<Field>> = Vec::with_capacity(target_fields.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(target_fields.len());

    for target_child in target_fields {
        fields.push(Arc::clone(target_child));
        match find_matching_struct_field(source_struct.fields(), target_child, matching)? {
            Some((source_index, _)) => {
                arrays.push(cast_array_with_schema_evolution_inner(
                    source_struct.column(source_index),
                    target_child.as_ref(),
                    cast_options,
                    matching,
                    relaxed_timezone,
                )?);
            }
            None => arrays.push(match field_default_array(target_child, num_rows)? {
                Some(value) => value,
                None => new_null_array(target_child.data_type(), num_rows),
            }),
        }
    }

    Ok(Arc::new(StructArray::new(
        fields.into(),
        arrays,
        source_struct.nulls().cloned(),
    )))
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::unwrap_used)]
mod tests;
