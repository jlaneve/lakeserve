//! Column-feature metadata carried on arrow `Field::metadata`.
//!
//! Column features (generation expressions, identity columns, default values,
//! internal markers) travel on field metadata through the plan pipeline:
//! catalog table statuses attach them to their fields, and the write, `UPDATE`
//! and `MERGE` planners read them to compute generated, identity and default
//! values. The keys and a typed read/write API are defined here so callers
//! do not reach for raw string keys.
//!
//! Keys with the `__lakeserve.` prefix are private to the engine. A lake
//! source that stores a feature in its own table metadata translates between
//! its representation and these keys when it reads and writes that metadata.

use std::collections::HashMap;

use datafusion::arrow::datatypes::{Field, Metadata};

use crate::catalog::CatalogTableColumnIdentity;

/// Lakeserve-private field metadata used while planning writes. It records the target
/// catalog field nullability so lake sources can preserve it even if expression
/// simplification proves the current write value itself is non-null.
pub const WRITE_TARGET_NULLABLE_METADATA_KEY: &str = "__lakeserve.writeTargetNullable";

/// Keys identifying column features carried on arrow field metadata.
///
/// `#[non_exhaustive]` so additional features (identity, default value,
/// constraints, ...) can be added without breaking downstream matches.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnFeatureKey {
    /// SQL expression that deterministically produces the column's value.
    GenerationExpression,
    /// SQL expression used when a write explicitly or implicitly requests the column default.
    /// The key is the one Spark uses for the current default in `StructField.metadata`.
    CurrentDefault,
    /// Typed literal used as a write default when supplied by a table format.
    CurrentDefaultValue,
    /// Starting value of an identity column.
    IdentityStart,
    /// Increment between generated identity values.
    IdentityStep,
    /// Highest identity value generated so far.
    IdentityHighWaterMark,
    /// Whether explicit inserts are allowed for the identity column.
    IdentityAllowExplicitInsert,
}

impl ColumnFeatureKey {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GenerationExpression => "__lakeserve.generationExpression",
            Self::CurrentDefault => "CURRENT_DEFAULT",
            Self::CurrentDefaultValue => "lakeserve.column.defaultValue",
            Self::IdentityStart => "__lakeserve.identity.start",
            Self::IdentityStep => "__lakeserve.identity.step",
            Self::IdentityHighWaterMark => "__lakeserve.identity.highWaterMark",
            Self::IdentityAllowExplicitInsert => "__lakeserve.identity.allowExplicitInsert",
        }
    }
}

impl AsRef<str> for ColumnFeatureKey {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Typed read-only view over a column's engine-level feature metadata.
///
/// Construct via [`ColumnFeatures::from_field`] or [`ColumnFeatures::from_map`]
/// to read generation expressions, identity specs, defaults, etc.
/// without touching raw string keys.
#[derive(Debug, Clone, Copy)]
pub struct ColumnFeatures<'a> {
    metadata: &'a Metadata,
}

impl<'a> ColumnFeatures<'a> {
    pub fn from_map(metadata: &'a Metadata) -> Self {
        Self { metadata }
    }

    pub fn from_field(field: &'a Field) -> Self {
        Self {
            metadata: field.metadata(),
        }
    }

    /// Returns the generation expression SQL text, if this column is generated.
    ///
    /// External tables sometimes serialize the expression as a JSON string
    /// (i.e. wrapped in extra quotes). The decoded value is returned in that
    /// case, with the raw string as a fallback.
    pub fn generation_expression(&self) -> Option<String> {
        self.metadata
            .get(ColumnFeatureKey::GenerationExpression.as_str())
            .map(|v| serde_json::from_str::<String>(v).unwrap_or_else(|_| v.clone()))
    }

    /// Returns the current default expression SQL text, if this column has one.
    pub fn current_default(&self) -> Option<String> {
        self.metadata
            .get(ColumnFeatureKey::CurrentDefault.as_str())
            .map(|v| serde_json::from_str::<String>(v).unwrap_or_else(|_| v.clone()))
    }

    pub fn current_default_value(
        &self,
    ) -> datafusion_common::Result<Option<datafusion_common::ScalarValue>> {
        self.metadata
            .get(ColumnFeatureKey::CurrentDefaultValue.as_str())
            .map(|value| crate::schema_evolution::decode_field_default(value))
            .transpose()
    }

    /// Returns identity column metadata if the column is an identity column.
    pub fn identity(&self) -> Option<CatalogTableColumnIdentity> {
        let start = self.parse_i64(ColumnFeatureKey::IdentityStart)?;
        let step = self.parse_i64(ColumnFeatureKey::IdentityStep)?;
        let allow_explicit_insert =
            self.parse_bool(ColumnFeatureKey::IdentityAllowExplicitInsert)?;
        let high_water_mark = self.parse_i64(ColumnFeatureKey::IdentityHighWaterMark);
        Some(CatalogTableColumnIdentity {
            start,
            step,
            allow_explicit_insert,
            high_water_mark,
        })
    }

    /// Returns the raw stored value for a feature key, bypassing decoding.
    pub fn raw(&self, key: ColumnFeatureKey) -> Option<&str> {
        self.metadata.get(key.as_str()).map(String::as_str)
    }

    fn parse_i64(&self, key: ColumnFeatureKey) -> Option<i64> {
        self.metadata.get(key.as_str()).and_then(|value| {
            serde_json::from_str::<i64>(value)
                .or_else(|_| value.parse())
                .ok()
        })
    }

    fn parse_bool(&self, key: ColumnFeatureKey) -> Option<bool> {
        self.metadata.get(key.as_str()).and_then(|value| {
            serde_json::from_str::<bool>(value)
                .or_else(|_| value.parse())
                .ok()
        })
    }
}

/// Builder for column-feature metadata.
///
/// Emits a `HashMap<String, String>` suitable for attachment to either an
/// arrow `Field` or a DataFusion `FieldMetadata`.
#[derive(Debug, Default, Clone)]
pub struct ColumnFeaturesBuilder {
    entries: HashMap<String, String>,
}

impl ColumnFeaturesBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_generation_expression(mut self, expr: impl Into<String>) -> Self {
        self.entries.insert(
            ColumnFeatureKey::GenerationExpression.as_str().to_string(),
            expr.into(),
        );
        self
    }

    pub fn with_current_default(mut self, expr: impl Into<String>) -> Self {
        self.entries.insert(
            ColumnFeatureKey::CurrentDefault.as_str().to_string(),
            expr.into(),
        );
        self
    }

    pub fn with_identity(mut self, identity: &CatalogTableColumnIdentity) -> Self {
        self.entries.insert(
            ColumnFeatureKey::IdentityStart.as_str().to_string(),
            identity.start.to_string(),
        );
        self.entries.insert(
            ColumnFeatureKey::IdentityStep.as_str().to_string(),
            identity.step.to_string(),
        );
        self.entries.insert(
            ColumnFeatureKey::IdentityAllowExplicitInsert
                .as_str()
                .to_string(),
            identity.allow_explicit_insert.to_string(),
        );
        if let Some(high_water_mark) = identity.high_water_mark {
            self.entries.insert(
                ColumnFeatureKey::IdentityHighWaterMark.as_str().to_string(),
                high_water_mark.to_string(),
            );
        }
        self
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn build(self) -> HashMap<String, String> {
        self.entries
    }
}
