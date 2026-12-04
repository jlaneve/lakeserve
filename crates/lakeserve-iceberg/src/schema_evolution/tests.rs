#![expect(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::collections::HashMap;

use datafusion::arrow::datatypes::{Field, Fields, Schema};
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

use super::*;
use crate::datasource::type_converter::iceberg_schema_to_arrow;
use crate::spec::metadata::format::FormatVersion;
use crate::spec::partition::PartitionSpec;
use crate::spec::transform::Transform;
use crate::spec::types::PrimitiveType;
use crate::spec::types::values::{Literal, PrimitiveLiteral};

#[test]
fn assign_schema_field_ids_assigns_nested_children() {
    let nested_struct = StructType::new(vec![
        Arc::new(NestedField::new(
            0,
            "inner_a",
            Type::Primitive(PrimitiveType::Int),
            true,
        )),
        Arc::new(NestedField::new(
            0,
            "inner_b",
            Type::Primitive(PrimitiveType::String),
            false,
        )),
    ]);

    let fields = vec![
        Arc::new(NestedField::new(
            0,
            "id",
            Type::Primitive(PrimitiveType::Long),
            true,
        )),
        Arc::new(NestedField::new(
            0,
            "payload",
            Type::Struct(nested_struct),
            false,
        )),
    ];

    let schema = IcebergSchema::builder()
        .with_fields(fields)
        .build()
        .expect("schema");

    let assigned = SchemaEvolver::assign_schema_field_ids(&schema).expect("assign ids");
    let id_field = assigned.field_by_name("id").expect("id field");
    assert_eq!(id_field.id, 1);

    let payload_field = assigned.field_by_name("payload").expect("payload field");
    assert!(payload_field.id > id_field.id);

    let Type::Struct(payload_struct) = payload_field.field_type.as_ref() else {
        panic!("payload not struct");
    };
    for child in payload_struct.fields() {
        assert!(
            child.id != 0,
            "expected nested field '{}' to have non-zero id",
            child.name
        );
    }
    assert_ne!(
        payload_struct.fields()[0].id,
        payload_struct.fields()[1].id,
        "nested field ids should be unique"
    );
}

#[test]
fn fresh_ids_assign_siblings_before_nested_children() {
    let schema: IcebergSchema = serde_json::from_value(serde_json::json!({
        "type": "struct",
        "schema-id": 0,
        "fields": [
            {"id": 20, "name": "m", "required": false, "type": {
                "type": "map", "key-id": 21, "value-id": 23, "value-required": false,
                "key": {"type": "struct", "fields": [
                    {"id": 22, "name": "x", "required": true, "type": "int"}
                ]},
                "value": {"type": "list", "element-id": 24, "element": "string", "element-required": false}
            }},
            {"id": 30, "name": "s", "required": false, "type": {"type": "struct", "fields": [
                {"id": 31, "name": "items", "required": false, "type": {
                    "type": "list", "element-id": 32, "element": "int", "element-required": false
                }},
                {"id": 33, "name": "label", "required": false, "type": "string"}
            ]}},
            {"id": 40, "name": "tail", "required": false, "type": "string"}
        ]
    })).expect("schema");
    for start in [1, 11] {
        let assigned =
            SchemaEvolver::assign_schema_field_ids_starting_at(&schema, start).expect("fresh IDs");
        let mut actual = Vec::new();
        crate::spec::schema::utils::visit_fields_bfs(&assigned, |id, field| {
            actual.push((id, field.name.clone()));
        });
        actual.sort_unstable();
        let expected = [
            "m", "s", "tail", "key", "value", "x", "element", "items", "label", "element",
        ]
        .into_iter()
        .enumerate()
        .map(|(offset, name)| (start + offset as i32, name.to_string()))
        .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}

#[test]
fn validate_exact_schema_allows_small_integers_into_int_and_long() {
    let iceberg_schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            Arc::new(NestedField::new(
                1,
                "i",
                Type::Primitive(PrimitiveType::Int),
                true,
            )),
            Arc::new(NestedField::new(
                2,
                "l",
                Type::Primitive(PrimitiveType::Long),
                true,
            )),
        ])
        .build()
        .expect("schema");
    let table_schema = Arc::new(iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema"));
    for (int, long) in [
        (DataType::Int8, DataType::Int16),
        (DataType::Int16, DataType::UInt32),
        (DataType::UInt8, DataType::UInt16),
    ] {
        let input_schema = Schema::new(vec![
            Field::new("i", int.clone(), false),
            Field::new("l", long.clone(), false),
        ]);
        SchemaEvolver::validate_exact_schema(table_schema.as_ref(), &iceberg_schema, &input_schema)
            .unwrap_or_else(|e| panic!("{int} into int and {long} into long: {e}"));
    }
    // An unsigned 32-bit value may not fit an `int`.
    let input_schema = Schema::new(vec![
        Field::new("i", DataType::UInt32, false),
        Field::new("l", DataType::Int64, false),
    ]);
    assert!(
        SchemaEvolver::validate_exact_schema(table_schema.as_ref(), &iceberg_schema, &input_schema)
            .is_err()
    );
}

#[test]
fn validate_exact_schema_allows_int_to_long() {
    let iceberg_schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![Arc::new(NestedField::new(
            1,
            "value",
            Type::Primitive(PrimitiveType::Long),
            true,
        ))])
        .build()
        .expect("schema");
    let table_schema = Arc::new(iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema"));
    let input_schema = Schema::new(vec![Field::new("value", DataType::Int32, false)]);

    SchemaEvolver::validate_exact_schema(table_schema.as_ref(), &iceberg_schema, &input_schema)
        .expect("int -> long promotion should be allowed");
}

#[test]
fn binary_storage_width_equivalence_is_recursive_but_excludes_fixed() {
    let table_type = DataType::Struct(
        vec![
            Field::new("payload", DataType::LargeBinary, true),
            Field::new(
                "items",
                DataType::List(Arc::new(Field::new("element", DataType::LargeBinary, true))),
                true,
            ),
            Field::new(
                "lookup",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("key", DataType::Utf8, false),
                                Field::new("value", DataType::LargeBinary, true),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]
        .into(),
    );
    let input_type = DataType::Struct(
        vec![
            Field::new("payload", DataType::Binary, true),
            Field::new(
                "items",
                DataType::LargeList(Arc::new(Field::new("element", DataType::BinaryView, true))),
                true,
            ),
            Field::new(
                "lookup",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("key", DataType::Utf8, false),
                                Field::new("value", DataType::Binary, true),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]
        .into(),
    );

    assert!(SchemaEvolver::field_types_equivalent(
        &table_type,
        &input_type
    ));
    assert!(!SchemaEvolver::field_types_equivalent(
        &DataType::LargeBinary,
        &DataType::FixedSizeBinary(3),
    ));
}

fn string_and_binary_schema() -> IcebergSchema {
    let string = || Type::Primitive(PrimitiveType::String);
    IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            Arc::new(NestedField::new(1, "name", string(), false)),
            Arc::new(NestedField::new(
                2,
                "payload",
                Type::Primitive(PrimitiveType::Binary),
                false,
            )),
            Arc::new(NestedField::new(
                3,
                "info",
                Type::Struct(StructType::new(vec![Arc::new(NestedField::new(
                    4,
                    "label",
                    string(),
                    false,
                ))])),
                false,
            )),
            Arc::new(NestedField::new(
                5,
                "tags",
                Type::List(ListType::new(Arc::new(NestedField::new(
                    6,
                    "element",
                    string(),
                    false,
                )))),
                false,
            )),
            Arc::new(NestedField::new(
                7,
                "attrs",
                Type::Map(MapType::new(
                    Arc::new(NestedField::new(8, "key", string(), true)),
                    Arc::new(NestedField::new(9, "value", string(), false)),
                )),
                false,
            )),
        ])
        .build()
        .expect("schema")
}

/// The type with every string and binary type in it, at any depth, as a view.
fn view_type(data_type: &DataType) -> DataType {
    let view_field = |field: &FieldRef| {
        Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(view_type(field.data_type())),
        )
    };
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
        DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(view_field).collect()),
        DataType::List(field) => DataType::List(view_field(field)),
        DataType::Map(entries, sorted) => DataType::Map(view_field(entries), *sorted),
        other => other.clone(),
    }
}

fn view_schema(schema: &Schema) -> Schema {
    Schema::new(
        schema
            .fields()
            .iter()
            .map(|field| {
                field
                    .as_ref()
                    .clone()
                    .with_data_type(view_type(field.data_type()))
            })
            .collect::<Vec<_>>(),
    )
}

#[test]
fn validate_exact_schema_accepts_view_types() {
    let iceberg_schema = string_and_binary_schema();
    let table_schema = iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema");
    let input_schema = view_schema(&table_schema);

    SchemaEvolver::validate_exact_schema(&table_schema, &iceberg_schema, &input_schema)
        .expect("views of the table's string and binary types should be accepted");
}

#[test]
fn merge_schema_keeps_table_types_for_view_input() {
    let schema = string_and_binary_schema();
    let table_meta = test_table_metadata(schema.clone(), None);
    let input_schema = view_schema(&iceberg_schema_to_arrow(&schema).expect("arrow schema"));

    let outcome =
        SchemaEvolver::merge_schema(&table_meta, &schema, &input_schema, TypeChanges::Widen)
            .expect("merge");
    assert!(!outcome.changed);
    assert_eq!(outcome.iceberg_schema.fields(), schema.fields());
}

#[test]
fn validate_exact_schema_rejects_string_for_binary() {
    let iceberg_schema = string_and_binary_schema();
    let table_schema = iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema");
    let input_schema = Schema::new(
        table_schema
            .fields()
            .iter()
            .map(|field| match field.name().as_str() {
                "payload" => field.as_ref().clone().with_data_type(DataType::Utf8View),
                _ => field.as_ref().clone(),
            })
            .collect::<Vec<_>>(),
    );

    let err = SchemaEvolver::validate_exact_schema(&table_schema, &iceberg_schema, &input_schema)
        .expect_err("a string column cannot be written to a binary column");
    assert!(err.to_string().contains("'payload'"), "{err}");
}

#[test]
fn validate_exact_schema_rejects_missing_required_column() {
    let iceberg_schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![Arc::new(NestedField::new(
            1,
            "required_col",
            Type::Primitive(PrimitiveType::String),
            true,
        ))])
        .build()
        .expect("schema");
    let table_schema = Arc::new(iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema"));
    let input_schema = Schema::new(Vec::<Field>::new());

    let err =
        SchemaEvolver::validate_exact_schema(table_schema.as_ref(), &iceberg_schema, &input_schema)
            .expect_err("missing required column should fail");
    match err {
        DataFusionError::Plan(msg) => assert!(
            msg.contains("required_col"),
            "unexpected plan error message: {msg}"
        ),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn validate_exact_schema_allows_missing_required_with_default() {
    let iceberg_schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![Arc::new(
            NestedField::new(
                1,
                "generated_col",
                Type::Primitive(PrimitiveType::Int),
                true,
            )
            .with_write_default(Literal::Primitive(PrimitiveLiteral::Int(42))),
        )])
        .build()
        .expect("schema");
    let table_schema = Arc::new(iceberg_schema_to_arrow(&iceberg_schema).expect("arrow schema"));
    let input_schema = Schema::new(Vec::<Field>::new());

    SchemaEvolver::validate_exact_schema(table_schema.as_ref(), &iceberg_schema, &input_schema)
        .expect("write defaults should allow omission");
}

#[test]
fn merge_schema_allows_safe_int_to_long_writes() {
    let fields = vec![Arc::new(NestedField::new(
        1,
        "value",
        Type::Primitive(PrimitiveType::Long),
        true,
    ))];
    let schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(fields)
        .build()
        .expect("schema");
    let table_meta = test_table_metadata(schema.clone(), None);

    let input_schema = Schema::new(vec![Field::new("value", DataType::Int32, false)]);
    assert!(
        !input_schema
            .field_with_name("value")
            .expect("value field present")
            .is_nullable(),
        "value column should be non-nullable in input schema"
    );

    let outcome =
        SchemaEvolver::merge_schema(&table_meta, &schema, &input_schema, TypeChanges::Widen)
            .expect("merge");
    assert!(
        !outcome.changed,
        "Safe writes should not force schema evolution"
    );
    let merged_field = outcome
        .iceberg_schema
        .field_by_name("value")
        .expect("value field");
    assert!(merged_field.required, "existing field must remain required");
    assert!(
        matches!(
            merged_field.field_type.as_ref(),
            Type::Primitive(PrimitiveType::Long)
        ),
        "Field type should remain LONG"
    );
}

#[test]
fn build_field_from_arrow_reassigns_nested_ids() {
    let inner_field = Field::new("child", DataType::Int32, false)
        .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "777".to_string())]);
    let arrow_struct = Field::new(
        "parent",
        DataType::Struct(Fields::from(vec![inner_field])),
        false,
    )
    .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "555".to_string())]);

    let mut next_id = 10;
    let field = SchemaEvolver::build_field_from_arrow(&arrow_struct, &mut next_id).expect("build");
    assert_eq!(field.id, 10);
    let Type::Struct(struct_ty) = field.field_type.as_ref() else {
        panic!("expected struct");
    };
    let child = &struct_ty.fields()[0];
    assert_eq!(
        child.id, 11,
        "child id should come from next_field_id, not metadata"
    );
    assert_eq!(next_id, 12);
}

#[test]
fn overwrite_schema_preserves_nested_identifier_fields() {
    let customer_struct = StructType::new(vec![
        Arc::new(NestedField::new(
            2,
            "id",
            Type::Primitive(PrimitiveType::Long),
            true,
        )),
        Arc::new(NestedField::new(
            3,
            "name",
            Type::Primitive(PrimitiveType::String),
            true,
        )),
    ]);
    let schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(vec![Arc::new(NestedField::new(
            1,
            "customer",
            Type::Struct(customer_struct),
            true,
        ))])
        .with_identifier_field_ids([2])
        .build()
        .expect("schema");
    let table_meta = test_table_metadata(schema.clone(), None);

    let input_schema = Schema::new(vec![Field::new(
        "customer",
        DataType::Struct(
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
            ]
            .into(),
        ),
        false,
    )]);

    let result = SchemaEvolver::overwrite_schema(&table_meta, &schema, &input_schema).unwrap();
    let identifiers: Vec<i32> = result.iceberg_schema.identifier_field_ids().collect();
    assert_eq!(
        identifiers,
        vec![2],
        "identifier should remain nested field id"
    );
}

#[test]
fn overwrite_schema_rejects_partition_columns_removal() {
    let fields = vec![Arc::new(NestedField::new(
        1,
        "event_ts",
        Type::Primitive(PrimitiveType::Timestamp),
        false,
    ))];
    let schema = IcebergSchema::builder()
        .with_schema_id(1)
        .with_fields(fields)
        .build()
        .expect("schema");

    let spec = PartitionSpec::builder()
        .with_spec_id(7)
        .add_field(1, "event_ts_bucket", Transform::Identity)
        .build();

    let table_meta = test_table_metadata(schema.clone(), Some(spec));

    let input_schema = Schema::new(vec![Field::new("other", DataType::Utf8, true)]);
    let err = SchemaEvolver::overwrite_schema(&table_meta, &schema, &input_schema).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("Partition field"),
        "expected partition validation error, got {msg}"
    );
}

fn test_table_metadata(
    schema: IcebergSchema,
    partition_spec: Option<PartitionSpec>,
) -> TableMetadata {
    let last_column_id = schema.highest_field_id();
    let partition_specs: Vec<PartitionSpec> =
        partition_spec.clone().into_iter().collect::<Vec<_>>();
    let default_spec_id = partition_spec
        .as_ref()
        .map(|spec| spec.spec_id())
        .unwrap_or(0);
    let last_partition_id = partition_spec
        .as_ref()
        .and_then(|spec| spec.highest_field_id())
        .unwrap_or(0);
    TableMetadata {
        format_version: FormatVersion::V2,
        table_uuid: None,
        location: "file:///tmp/iceberg".to_string(),
        last_sequence_number: 0,
        last_updated_ms: 0,
        last_column_id,
        schemas: vec![schema.clone()],
        current_schema_id: schema.schema_id(),
        partition_specs,
        default_spec_id,
        last_partition_id,
        properties: HashMap::new(),
        current_snapshot_id: None,
        next_row_id: None,
        encryption_keys: vec![],
        snapshots: vec![],
        snapshot_log: vec![],
        metadata_log: vec![],
        sort_orders: vec![],
        default_sort_order_id: None,
        refs: HashMap::new(),
        statistics: vec![],
        partition_statistics: vec![],
    }
}

/// A table of `id BIGINT, i INT, f DOUBLE, st STRUCT<a: INT>`, with `id` required.
fn evolve_table() -> (IcebergSchema, TableMetadata) {
    let st = StructType::new(vec![Arc::new(NestedField::optional(
        5,
        "a",
        Type::Primitive(PrimitiveType::Int),
    ))]);
    let schema = IcebergSchema::builder()
        .with_schema_id(0)
        .with_fields(vec![
            Arc::new(NestedField::required(
                1,
                "id",
                Type::Primitive(PrimitiveType::Long),
            )),
            Arc::new(NestedField::optional(
                2,
                "i",
                Type::Primitive(PrimitiveType::Int),
            )),
            Arc::new(NestedField::optional(
                3,
                "f",
                Type::Primitive(PrimitiveType::Double),
            )),
            Arc::new(NestedField::optional(4, "st", Type::Struct(st))),
        ])
        .build()
        .expect("schema");
    let metadata = test_table_metadata(schema.clone(), None);
    (schema, metadata)
}

fn evolve_input(i: DataType, f: DataType, a: DataType) -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("i", i, true),
        Field::new("f", f, true),
        Field::new(
            "st",
            DataType::Struct(
                vec![
                    Field::new("a", a, true),
                    Field::new("b", DataType::Utf8, true),
                ]
                .into(),
            ),
            true,
        ),
        Field::new("extra", DataType::Utf8, true),
    ])
}

#[test]
fn evolution_promotes_initial_and_write_defaults() {
    for mode in [SchemaMode::Merge, SchemaMode::Evolve] {
        let field = NestedField::optional(1, "f", Type::Primitive(PrimitiveType::Float))
            .with_initial_default(Literal::Primitive(PrimitiveLiteral::Float(1.25.into())))
            .with_write_default(Literal::Primitive(PrimitiveLiteral::Float(2.5.into())));
        let schema = IcebergSchema::builder()
            .with_fields(vec![Arc::new(field)])
            .build()
            .expect("schema");
        let mut metadata = test_table_metadata(schema, None);
        metadata.format_version = FormatVersion::V3;
        let input = Schema::new(vec![Field::new("f", DataType::Float64, true)]);
        let outcome = SchemaEvolver::evolve(&metadata, &input, Some(mode)).expect("evolve");
        let field = outcome.iceberg_schema.field_by_id(1).expect("field");
        assert_eq!(
            field.initial_default,
            Some(Literal::Primitive(PrimitiveLiteral::Double(1.25.into())))
        );
        assert_eq!(
            field.write_default,
            Some(Literal::Primitive(PrimitiveLiteral::Double(2.5.into())))
        );
        let encoded = serde_json::to_vec(&outcome.iceberg_schema).expect("serialize");
        let decoded: IcebergSchema = serde_json::from_slice(&encoded).expect("deserialize");
        assert_eq!(decoded, outcome.iceberg_schema);
    }
}

#[test]
fn evolve_applies_promotions_and_adds_columns() {
    let (_, metadata) = evolve_table();
    let input = evolve_input(DataType::Int64, DataType::Float64, DataType::Int64);
    let outcome =
        SchemaEvolver::evolve(&metadata, &input, Some(SchemaMode::Evolve)).expect("evolve");
    assert!(outcome.changed);
    let schema = &outcome.iceberg_schema;
    let field_type = |id| {
        schema
            .field_by_id(id)
            .expect("field")
            .field_type
            .as_ref()
            .clone()
    };
    assert_eq!(field_type(2), Type::Primitive(PrimitiveType::Long));
    assert_eq!(field_type(5), Type::Primitive(PrimitiveType::Long));
    assert!(schema.field_by_id(1).expect("id").required);
    assert_eq!(schema.field_by_name("st.b").expect("st.b").id, 6);
    assert_eq!(schema.field_by_name("extra").expect("extra").id, 7);
}

#[test]
fn evolve_rejects_type_changes_that_are_not_promotions() {
    let (_, metadata) = evolve_table();
    for (input, message) in [
        (
            evolve_input(DataType::Int32, DataType::Float32, DataType::Int32),
            "f: double -> float",
        ),
        (
            evolve_input(DataType::Utf8, DataType::Float64, DataType::Int32),
            "i: int -> string",
        ),
        (
            evolve_input(
                DataType::Int32,
                DataType::Float64,
                DataType::Decimal128(10, 0),
            ),
            "st.a: int -> decimal(10,0)",
        ),
        (
            evolve_input(DataType::Int16, DataType::Float64, DataType::Int32),
            "i: int -> Int16",
        ),
    ] {
        let error = SchemaEvolver::evolve(&metadata, &input, Some(SchemaMode::Evolve))
            .expect_err("not a promotion");
        assert!(error.to_string().contains(message), "{error}");
    }
    let widened = SchemaEvolver::evolve(
        &metadata,
        &evolve_input(DataType::Int32, DataType::Float32, DataType::Int32),
        Some(SchemaMode::Merge),
    )
    .expect("mergeSchema writes narrower types as the table's");
    assert_eq!(
        widened
            .iceberg_schema
            .field_by_id(3)
            .expect("f")
            .field_type
            .as_ref(),
        &Type::Primitive(PrimitiveType::Double)
    );
}
