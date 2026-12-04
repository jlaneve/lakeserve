use std::collections::BTreeMap;
use std::path::Path;

use figment::Figment;
use figment::providers::{Env, Format, Serialized, Toml};
use figment::value::{Dict, Value};
use secrecy::SecretString;
use serde::{Deserialize, Serialize};

use crate::config::loader::{ConfigDefinition, deserialize_non_empty_string, deserialize_non_zero};
use crate::config::observer::{
    serialize_non_empty_string, serialize_non_zero, serialize_optional_secret,
};
use crate::error::{CommonError, CommonResult};

const APP_CONFIG: &str = include_str!("application.yaml");

/// Environment variables with this prefix set configuration keys: `LAKESERVE_A__B` sets `a.b`.
pub const ENV_VAR_PREFIX: &str = "LAKESERVE_";

/// The configuration of the sections that `application.yaml` defines. [`AppConfig::figment`]
/// rejects unknown sections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub runtime: RuntimeConfig,
    pub execution: ExecutionConfig,
    pub parquet: ParquetConfig,
    pub catalog: CatalogConfig,
    pub optimizer: OptimizerConfig,
    pub spark: SparkConfig,
    pub iceberg: IcebergConfig,
    pub telemetry: TelemetryConfig,
    /// Settings of every session, by their dotted keys.
    #[serde(deserialize_with = "deserialize_settings")]
    pub session: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointConfig {
    #[serde(
        serialize_with = "serialize_non_empty_string",
        deserialize_with = "deserialize_non_empty_string"
    )]
    pub path: Option<String>,
}

fn invalid(e: figment::Error) -> CommonError {
    CommonError::InvalidArgument(e.to_string())
}

impl AppConfig {
    /// The configuration: the defaults, then the TOML `file` if any, then the environment.
    pub fn load(file: Option<&Path>) -> CommonResult<Self> {
        Self::from_figment(&Self::figment(ENV_VAR_PREFIX, &[], &[], file)?)
    }

    /// The defaults of the sections of `application.yaml`, then `defaults` (pairs of a dotted key
    /// and its value, read as the value of a variable is), then the TOML `file` if any, then the environment variables with `prefix`
    /// that name a section: `PREFIX_A__B` sets `a.b`. The sections are those of `application.yaml`
    /// and `sections`, which other configuration reads from the same figment; the file may set no
    /// other.
    pub fn figment(
        prefix: &str,
        sections: &[&str],
        defaults: &[(&str, String)],
        file: Option<&Path>,
    ) -> CommonResult<Figment> {
        let mut figment = Figment::from(ConfigDefinition::new(APP_CONFIG));
        let mut known: Vec<String> = figment
            .extract::<Dict>()
            .map_err(invalid)?
            .into_keys()
            .collect();
        known.extend(sections.iter().map(|section| section.to_string()));
        // Variables that name no section belong to other tools sharing the prefix.
        let env_sections = known.clone();
        let env = Env::prefixed(prefix)
            .map(|p| p.as_str().replace("__", ".").into())
            .filter(move |key| {
                let section = key.as_str().split('.').next().unwrap_or_default();
                env_sections.iter().any(|s| s.eq_ignore_ascii_case(section))
            });
        for (key, value) in defaults {
            let Ok(value) = value.parse::<Value>();
            figment = figment.merge(Serialized::default(key, value));
        }
        if let Some(file) = file {
            figment = figment.merge(Toml::file_exact(file));
        }
        let figment = figment.merge(env);
        let keys = figment.extract::<Dict>().map_err(invalid)?;
        if let Some(section) = keys.keys().find(|key| !known.contains(key)) {
            return Err(CommonError::invalid(format!(
                "unknown configuration section: {section}"
            )));
        }
        Ok(figment)
    }

    /// The configuration of the sections of `application.yaml` in `figment`.
    pub fn from_figment(figment: &Figment) -> CommonResult<Self> {
        let config: Self = figment.extract().map_err(invalid)?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> CommonResult<()> {
        for catalog in &self.catalog.list {
            catalog.validate()?;
        }
        if self.spark.max_sessions == 0 {
            return Err(CommonError::invalid(
                "spark.max_sessions must be positive, such as 1024",
            ));
        }
        self.telemetry.validate()
    }
}

/// Flattens nested tables of settings to dotted keys, as SQL `SET` names them.
fn deserialize_settings<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Setting {
        Table(BTreeMap<String, Setting>),
        Bool(bool),
        Int(i64),
        Float(f64),
        String(String),
    }

    fn flatten(
        prefix: &str,
        settings: BTreeMap<String, Setting>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (key, setting) in settings {
            let key = if prefix.is_empty() {
                key
            } else {
                format!("{prefix}.{key}")
            };
            let value = match setting {
                Setting::Table(table) => {
                    flatten(&key, table, out);
                    continue;
                }
                Setting::Bool(value) => value.to_string(),
                Setting::Int(value) => value.to_string(),
                Setting::Float(value) => value.to_string(),
                Setting::String(value) => value,
            };
            out.insert(key, value);
        }
    }

    let mut out = BTreeMap::new();
    flatten("", BTreeMap::deserialize(deserializer)?, &mut out);
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    pub stack_size: usize,
    pub temporary_files: TemporaryFilesConfig,
    /// Whether queries read files at `http://` and `https://` URLs of hosts other than object
    /// stores.
    pub read_http_urls: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporaryFilesConfig {
    pub paths: Vec<String>,
    pub max_size: TemporaryFilesMaxSize,
    pub compression: TemporaryFileCompression,
}

/// The most disk space that temporary files take together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporaryFilesMaxSize {
    /// Chosen from the free space where the files go, as the server decides at startup.
    Auto,
    /// A number of bytes; `0` disables temporary files.
    Bytes(u64),
}

impl Serialize for TemporaryFilesMaxSize {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Bytes(bytes) => serializer.serialize_u64(*bytes),
        }
    }
}

impl<'de> Deserialize<'de> for TemporaryFilesMaxSize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Bytes(u64),
            Text(String),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Bytes(bytes) => Ok(Self::Bytes(bytes)),
            Raw::Text(text) if text.eq_ignore_ascii_case("auto") => Ok(Self::Auto),
            Raw::Text(text) => text.trim().parse().map(Self::Bytes).map_err(|_| {
                serde::de::Error::custom(format!(
                    "the size of temporary files must be `auto` or a number of bytes, not {text:?}"
                ))
            }),
        }
    }
}

/// Compression for temporary Arrow IPC spill files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporaryFileCompression {
    Uncompressed,
    Lz4Frame,
    Zstd,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionConfig {
    pub batch_size: usize,
    pub repartition_buffer_size: usize,
    pub default_parallelism: usize,
    pub meta_fetch_concurrency: usize,
    pub collect_statistics: bool,
    pub use_row_number_estimates_to_optimize_partitioning: bool,
    pub file_listing_cache: FileListingCacheConfig,
    pub checkpoint: CheckpointConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileListingCacheConfig {
    pub r#type: CacheType,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub ttl: Option<u64>,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub max_entries: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetConfig {
    pub enable_page_index: bool,
    pub pruning: bool,
    pub skip_metadata: bool,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub metadata_size_hint: Option<usize>,
    pub pushdown_filters: bool,
    pub adaptive_row_filters: bool,
    pub verified_join_probe: bool,
    pub reorder_filters: bool,
    pub schema_force_view_types: bool,
    pub binary_as_string: bool,
    pub max_predicate_cache_size: usize,
    pub data_page_size_limit: usize,
    pub write_batch_size: usize,
    pub writer_version: ParquetWriterVersion,
    pub skip_arrow_metadata: bool,
    pub compression: String,
    pub dictionary_enabled: bool,
    pub dictionary_page_size_limit: usize,
    pub statistics_enabled: String,
    pub max_row_group_size: usize,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub column_index_truncate_length: Option<usize>,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub statistics_truncate_length: Option<usize>,
    pub data_page_row_count_limit: usize,
    #[serde(
        serialize_with = "serialize_non_empty_string",
        deserialize_with = "deserialize_non_empty_string"
    )]
    pub encoding: Option<String>,
    pub bloom_filter_on_read: bool,
    pub bloom_filter_on_write: bool,
    pub bloom_filter_fpp: f64,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub bloom_filter_ndv: Option<u64>,
    pub allow_single_file_parallelism: bool,
    pub maximum_parallel_row_group_writers: usize,
    pub maximum_buffered_record_batches_per_stream: usize,
    pub content_defined_chunking: ParquetCdcConfig,
    pub file_statistics_cache: FileStatisticsCacheConfig,
    pub file_metadata_cache: FileMetadataCacheConfig,
    pub condition_cache_size_limit: usize,
    pub decompressed_pages: DecompressedPagesConfig,
}

/// The Parquet format version of the files the server writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParquetWriterVersion {
    #[serde(rename = "1.0")]
    V1_0,
    #[serde(rename = "2.0")]
    V2_0,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetCdcConfig {
    pub enabled: bool,
    pub min_chunk_size: usize,
    pub max_chunk_size: usize,
    pub norm_level: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileStatisticsCacheConfig {
    pub r#type: CacheType,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub ttl: Option<u64>,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub max_entries: Option<u64>,
}

/// The cache of decompressed Parquet pages.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecompressedPagesConfig {
    pub enabled: bool,
    pub size_limit: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileMetadataCacheConfig {
    pub r#type: CacheType,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub ttl: Option<u64>,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub size_limit: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheType {
    None,
    Global,
    Session,
}

fn default_catalog_cache_type() -> CacheType {
    CacheType::None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogCacheConfig {
    #[serde(default = "default_catalog_cache_type")]
    pub database_cache_type: CacheType,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub database_cache_size: Option<usize>,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub database_cache_ttl_secs: Option<u64>,
    #[serde(default = "default_catalog_cache_type")]
    pub table_cache_type: CacheType,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub table_cache_size: Option<usize>,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub table_cache_ttl_secs: Option<u64>,
    #[serde(default = "default_catalog_cache_type")]
    pub view_cache_type: CacheType,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub view_cache_size: Option<usize>,
    #[serde(
        default,
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub view_cache_ttl_secs: Option<u64>,
    /// The soft limit: loaded table state younger than this is used without a catalog request,
    /// and older state is used while one background request revalidates it.
    #[serde(default = "default_table_revalidate_secs")]
    pub table_revalidate_secs: u64,
    /// The hard limit: loaded table state older than this is never used, so a query waits for
    /// the catalog to revalidate it, and fails while the catalog is unreachable.
    #[serde(default = "default_table_max_staleness_secs")]
    pub table_max_staleness_secs: u64,
    /// The tables whose loaded state is held.
    #[serde(default = "default_table_max_entries")]
    pub table_max_entries: u64,
    /// The time limit of one request to load a table.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
}

fn default_table_revalidate_secs() -> u64 {
    10
}

fn default_table_max_staleness_secs() -> u64 {
    600
}

fn default_table_max_entries() -> u64 {
    4096
}

fn default_request_timeout_secs() -> u64 {
    10
}

impl Default for CatalogCacheConfig {
    fn default() -> Self {
        Self {
            database_cache_type: CacheType::None,
            database_cache_size: None,
            database_cache_ttl_secs: None,
            table_cache_type: CacheType::None,
            table_cache_size: None,
            table_cache_ttl_secs: None,
            view_cache_type: CacheType::None,
            view_cache_size: None,
            view_cache_ttl_secs: None,
            table_revalidate_secs: default_table_revalidate_secs(),
            table_max_staleness_secs: default_table_max_staleness_secs(),
            table_max_entries: default_table_max_entries(),
            request_timeout_secs: default_request_timeout_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogConfig {
    #[serde(
        serialize_with = "serialize_non_empty_string",
        deserialize_with = "deserialize_non_empty_string"
    )]
    pub default_catalog: Option<String>,
    pub default_database: Vec<String>,
    pub global_temporary_database: Vec<String>,
    pub list: Vec<CatalogType>,
    pub system: SystemCatalogConfig,
}

/// Configuration for the local materialized system catalog store.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    into = "system_catalog::SystemCatalog",
    from = "system_catalog::SystemCatalog"
)]
pub struct SystemCatalogConfig {
    pub store: SystemCatalogStore,
}

#[derive(Debug, Clone)]
pub enum SystemCatalogStore {
    Memory,
    Disk { path: String },
}

mod system_catalog {
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Store {
        Memory,
        Disk,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Disk {
        pub path: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SystemCatalog {
        pub store: Store,
        pub disk: Disk,
    }

    impl From<SystemCatalog> for super::SystemCatalogConfig {
        fn from(value: SystemCatalog) -> Self {
            let store = match value.store {
                Store::Memory => super::SystemCatalogStore::Memory,
                Store::Disk => super::SystemCatalogStore::Disk {
                    path: value.disk.path,
                },
            };
            Self { store }
        }
    }

    impl From<super::SystemCatalogConfig> for SystemCatalog {
        fn from(value: super::SystemCatalogConfig) -> Self {
            match value.store {
                super::SystemCatalogStore::Memory => Self {
                    store: Store::Memory,
                    disk: Disk {
                        path: String::new(),
                    },
                },
                super::SystemCatalogStore::Disk { path } => Self {
                    store: Store::Disk,
                    disk: Disk { path },
                },
            }
        }
    }
}

/// The rows that planning keeps of what queries observed of their scans and joins.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryStatisticsConfig {
    pub enabled: bool,
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub size_limit: Option<u64>,
    pub max_drift: f64,
    pub switch_margin: f64,
    pub join_reorder: bool,
    pub validate_plans: bool,
}

/// The scope of the distinct aggregate rewrite at server startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SingleDistinctToGroupByMode {
    #[serde(rename = "auto")]
    Auto,
    #[serde(untagged)]
    Explicit(bool),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerConfig {
    pub enable_join_reorder: bool,
    pub enable_join_swap: bool,
    pub prefer_hash_join: bool,
    pub use_statistics_registry: bool,
    pub history_statistics: HistoryStatisticsConfig,
    pub enable_window_topn: bool,
    pub enable_single_distinct_to_group_by: SingleDistinctToGroupByMode,
    pub expand_views_at_output: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CatalogType {
    Memory {
        name: String,
        initial_database: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_database_comment: Option<String>,
    },
    #[serde(alias = "iceberg-rest")]
    IcebergRest {
        name: String,
        uri: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        warehouse: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefix: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace_separator: Option<String>,
        #[serde(
            skip_serializing_if = "Option::is_none",
            serialize_with = "serialize_optional_secret"
        )]
        oauth_access_token: Option<SecretString>,
        #[serde(
            skip_serializing_if = "Option::is_none",
            serialize_with = "serialize_optional_secret"
        )]
        bearer_access_token: Option<SecretString>,
        /// Path to a file holding the bearer token. When set, the token is
        /// re-read from this file for every request, so a rotated token (for
        /// example a kubelet-projected service account token) is picked up
        /// without restarting the server. Takes precedence over
        /// `bearer_access_token`. The path is not a secret, so it is kept as a
        /// plain string.
        #[serde(skip_serializing_if = "Option::is_none")]
        bearer_access_token_file: Option<String>,
        /// Sign catalog requests with AWS SigV4 for this region, as AWS Glue and S3 Tables
        /// endpoints require. Credentials come from the default AWS credential chain.
        #[serde(skip_serializing_if = "Option::is_none")]
        sigv4_region: Option<String>,
        /// The SigV4 service name: `glue` for AWS Glue, `s3tables` for S3 Tables.
        /// Defaults to `execute-api`.
        #[serde(skip_serializing_if = "Option::is_none")]
        sigv4_service: Option<String>,
        /// Where tables of a namespace without a location are created, as
        /// `<warehouse_location>/<namespace>.db/<table>`, as Iceberg's Glue and Hive catalogs
        /// name them. AWS Glue's Iceberg REST endpoint needs a location for every new table.
        #[serde(skip_serializing_if = "Option::is_none")]
        warehouse_location: Option<String>,
        #[serde(flatten)]
        cache: CatalogCacheConfig,
    },
    /// Iceberg tables in a warehouse, in the layout of Iceberg's Hadoop catalog, without a
    /// catalog service.
    #[serde(alias = "iceberg-local")]
    IcebergLocal {
        name: String,
        /// The warehouse: a URL such as `s3://bucket/prefix`, or a local path.
        warehouse: String,
        #[serde(flatten)]
        cache: CatalogCacheConfig,
    },
    /// Iceberg tables in the AWS Glue Data Catalog, kept as Iceberg's `GlueCatalog` keeps
    /// them: Lakeserve writes the metadata files and Glue holds each table's current one.
    Glue {
        name: String,
        /// The AWS region of the Data Catalog.
        region: String,
        /// The catalog (AWS account) id; the caller's account when unset (`glue.id`).
        #[serde(skip_serializing_if = "Option::is_none")]
        catalog_id: Option<String>,
        /// Where tables of a database without a location are created, as
        /// `<warehouse>/<database>.db/<table>` (`warehouse`).
        #[serde(skip_serializing_if = "Option::is_none")]
        warehouse: Option<String>,
        /// The Glue API endpoint, `https://glue.<region>.amazonaws.com` when unset
        /// (`glue.endpoint`).
        #[serde(skip_serializing_if = "Option::is_none")]
        endpoint: Option<String>,
        /// Whether commits skip archiving the previous table version in Glue
        /// (`glue.skip-archive`, default true).
        #[serde(default = "default_true")]
        skip_archive: bool,
        #[serde(flatten)]
        cache: CatalogCacheConfig,
    },
}

fn default_true() -> bool {
    true
}

impl CatalogType {
    /// The name that statements give the catalog.
    pub fn name(&self) -> &str {
        match self {
            CatalogType::Memory { name, .. }
            | CatalogType::IcebergRest { name, .. }
            | CatalogType::IcebergLocal { name, .. }
            | CatalogType::Glue { name, .. } => name,
        }
    }

    /// Checks what deserializing the entry does not: the checks that a configuration file's
    /// entries pass.
    pub fn validate(&self) -> CommonResult<()> {
        match self {
            CatalogType::Memory { .. } => Ok(()),
            CatalogType::IcebergRest {
                name,
                sigv4_region,
                sigv4_service,
                cache,
                ..
            } => {
                if sigv4_region
                    .as_ref()
                    .is_some_and(|region| region.is_empty())
                {
                    return Err(CommonError::invalid(format!(
                        "catalog {name}: sigv4_region must not be empty"
                    )));
                }
                if sigv4_service.is_some() && sigv4_region.is_none() {
                    return Err(CommonError::invalid(format!(
                        "catalog {name}: sigv4_service requires sigv4_region"
                    )));
                }
                Self::validate_table_state(name, cache)
            }
            CatalogType::Glue {
                name,
                region,
                cache,
                ..
            } => {
                if region.is_empty() {
                    return Err(CommonError::invalid(format!(
                        "catalog {name}: region must not be empty"
                    )));
                }
                Self::validate_table_state(name, cache)
            }
            CatalogType::IcebergLocal {
                name,
                warehouse,
                cache,
            } => {
                if warehouse.trim().is_empty() {
                    return Err(CommonError::invalid(format!(
                        "catalog {name}: warehouse must not be empty"
                    )));
                }
                Self::validate_table_state(name, cache)
            }
        }
    }

    /// Checks how long an Iceberg catalog holds the state of its tables.
    fn validate_table_state(name: &str, cache: &CatalogCacheConfig) -> CommonResult<()> {
        if cache.table_revalidate_secs > cache.table_max_staleness_secs {
            return Err(CommonError::invalid(format!(
                "catalog {name}: table_revalidate_secs exceeds table_max_staleness_secs"
            )));
        }
        if cache.table_max_entries == 0 {
            return Err(CommonError::invalid(format!(
                "catalog {name}: table_max_entries must be positive"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkConfig {
    pub session_timeout_secs: u64,
    pub max_sessions: usize,
    pub execution_heartbeat_interval_secs: u64,
    pub reattach_timeout_secs: u64,
    pub shutdown_grace_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IcebergConfig {
    pub manifest_prefetch: bool,
    pub stream_files: bool,
    pub manifest_prefetch_on_refresh: bool,
    pub statistics_on_write: bool,
    pub statistics_max_column_groups: usize,
    pub metadata_cache: IcebergEntryCacheConfig,
    pub snapshot_cache: IcebergEntryCacheConfig,
    pub manifest_cache: IcebergSizedCacheConfig,
    pub position_delete_cache: IcebergSizedCacheConfig,
    pub storage_credentials: IcebergStorageCredentialsConfig,
}

/// What reads of Iceberg tables with storage credentials of their own may do.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IcebergStorageCredentialsConfig {
    pub max_views_per_session: u64,
    pub allowed_endpoint_hosts: String,
}

impl IcebergStorageCredentialsConfig {
    /// The hosts of `allowed_endpoint_hosts`, a comma-separated list.
    pub fn allowed_endpoint_hosts(&self) -> Vec<String> {
        self.allowed_endpoint_hosts
            .split(',')
            .map(str::trim)
            .filter(|host| !host.is_empty())
            .map(str::to_string)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IcebergEntryCacheConfig {
    pub max_entries: u64,
    pub max_idle_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IcebergSizedCacheConfig {
    /// `None` to size the cache from the server's memory.
    #[serde(
        serialize_with = "serialize_non_zero",
        deserialize_with = "deserialize_non_zero"
    )]
    pub size_limit: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryConfig {
    pub export_traces: bool,
    pub export_logs: bool,
    pub exporter: TelemetryExporterConfig,
    pub traces_export_interval_secs: u64,
    pub logs_export_interval_secs: u64,
    pub logs_export_max_queue_size: u64,
    pub logs_export_batch_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryExporterConfig {
    pub otlp: TelemetryOtlpExporterConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryOtlpExporterConfig {
    #[serde(
        serialize_with = "serialize_non_empty_string",
        deserialize_with = "deserialize_non_empty_string"
    )]
    pub endpoint: Option<String>,
    pub protocol: OtlpProtocol,
    pub timeout_secs: u64,
}

impl TelemetryConfig {
    /// Checks the exporter settings whether or not an export is on, so that a setting no export
    /// could work with fails at startup.
    fn validate(&self) -> CommonResult<()> {
        let otlp = &self.exporter.otlp;
        if let Some(endpoint) = &otlp.endpoint {
            let scheme = endpoint
                .split_once("://")
                .map(|(scheme, _)| scheme.to_ascii_lowercase());
            match (scheme.as_deref(), &otlp.protocol) {
                (Some("http"), _) | (Some("https"), OtlpProtocol::Grpc) => {}
                // The OTLP/HTTP client is built without TLS.
                (Some("https"), _) => {
                    return Err(CommonError::invalid(
                        "telemetry.exporter.otlp.endpoint: an https endpoint needs the grpc protocol, as http-binary and http-json export over plain http only",
                    ));
                }
                _ => {
                    return Err(CommonError::invalid(format!(
                        "telemetry.exporter.otlp.endpoint: {endpoint} is not an http:// or https:// URL"
                    )));
                }
            }
        }
        // A zero timeout fails every export, a zero queue drops every log record, and a zero
        // batch size is not a limit.
        let positive = [
            ("exporter.otlp.timeout_secs", otlp.timeout_secs),
            (
                "logs_export_max_queue_size",
                self.logs_export_max_queue_size,
            ),
            ("logs_export_batch_size", self.logs_export_batch_size),
        ];
        if let Some((key, _)) = positive.iter().find(|(_, value)| *value == 0) {
            return Err(CommonError::invalid(format!(
                "telemetry.{key} must be positive"
            )));
        }
        Ok(())
    }
}

/// How OTLP exports are sent: `grpc`, or `http-binary` and `http-json` over HTTP.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OtlpProtocol {
    Grpc,
    HttpBinary,
    HttpJson,
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Loads the configuration with a TOML file of `contents`, in a jail as the tests that set
    /// variables load theirs, so that none of their variables is set meanwhile.
    #[expect(
        clippy::result_large_err,
        reason = "the closure type of figment's jail"
    )]
    fn load_with_file(name: &str, contents: &str) -> CommonResult<AppConfig> {
        let path =
            std::env::temp_dir().join(format!("lakeserve-{name}-{}.toml", std::process::id()));
        std::fs::write(&path, contents).unwrap();
        let mut config = None;
        figment::Jail::expect_with(|_| {
            config = Some(AppConfig::load(Some(&path)));
            Ok(())
        });
        std::fs::remove_file(&path).unwrap();
        config.unwrap()
    }

    #[test]
    fn a_file_sets_keys_and_session_settings_by_their_dotted_names() {
        let config = load_with_file(
            "settings",
            r#"
            runtime.stack_size = 1048576
            [session.datafusion.execution]
            batch_size = 1024
            "#,
        )
        .unwrap();
        assert_eq!(config.runtime.stack_size, 1 << 20);
        assert_eq!(
            config.session,
            BTreeMap::from([(
                "datafusion.execution.batch_size".to_string(),
                "1024".to_string()
            )])
        );
    }

    #[test]
    fn unknown_keys_and_invalid_values_are_rejected() {
        assert!(load_with_file("unknown", "runtime.size = 1").is_err());
        assert!(load_with_file("section", "[runtimes]\nstack_size = 1").is_err());
        let version = r#"parquet.writer_version = "3.0""#;
        assert!(load_with_file("writer", version).is_err());
    }

    #[test]
    fn the_most_sessions_must_be_positive() {
        assert_eq!(AppConfig::load(None).unwrap().spark.max_sessions, 1024);
        assert_eq!(
            load_with_file("sessions", "spark.max_sessions = 8")
                .unwrap()
                .spark
                .max_sessions,
            8
        );
        let error = load_with_file("no-sessions", "spark.max_sessions = 0").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("spark.max_sessions must be positive"),
            "{error}"
        );
    }

    #[test]
    fn otlp_protocols_are_the_documented_values() {
        let protocol = |value: &str| format!(r#"telemetry.exporter.otlp.protocol = "{value}""#);
        for value in ["grpc", "http-binary", "http-json"] {
            let name = format!("otlp-{value}");
            assert!(load_with_file(&name, &protocol(value)).is_ok(), "{value}");
        }
        let error = load_with_file("otlp-http", &protocol("http")).unwrap_err();
        assert!(error.to_string().contains("`http-binary`"), "{error}");
        assert!(load_with_file("otlp-snake", &protocol("http_binary")).is_err());
    }

    #[test]
    fn otlp_exporter_settings_are_validated_with_exports_off() {
        let endpoint = |endpoint: &str, protocol: &str| {
            format!(
                r#"
                telemetry.exporter.otlp.endpoint = "{endpoint}"
                telemetry.exporter.otlp.protocol = "{protocol}"
                "#
            )
        };
        let config = endpoint("http://collector:4318", "http-json");
        assert!(load_with_file("otlp-plain", &config).is_ok());
        let config = endpoint("https://collector:4317", "grpc");
        assert!(load_with_file("otlp-grpc-tls", &config).is_ok());
        let config = endpoint("https://collector:4318", "http-binary");
        let error = load_with_file("otlp-http-tls", &config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("an https endpoint needs the grpc protocol"),
            "{error}"
        );
        let config = endpoint("collector:4317", "grpc");
        let error = load_with_file("otlp-scheme", &config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("is not an http:// or https:// URL"),
            "{error}"
        );
        for (name, setting) in [
            ("otlp-timeout", "exporter.otlp.timeout_secs"),
            ("otlp-queue", "logs_export_max_queue_size"),
            ("otlp-batch", "logs_export_batch_size"),
        ] {
            let error = load_with_file(name, &format!("telemetry.{setting} = 0")).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("telemetry.{setting} must be positive")),
                "{error}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::result_large_err,
        reason = "the closure type of figment's jail"
    )]
    fn variables_name_settings_only_of_known_sections() {
        figment::Jail::expect_with(|jail| {
            jail.set_env("LAKESERVE_URL", "https://example.com/lakeserve");
            jail.set_env("LAKESERVE_CATALOG__DEFAULT_CATALOG", "glue");
            let config = AppConfig::load(None).unwrap();
            assert_eq!(config.catalog.default_catalog.as_deref(), Some("glue"));
            Ok(())
        });
    }

    #[test]
    fn refresh_prefetch_defaults_on_independently_of_scan_prefetch() {
        let config = load_with_file("refresh-default", "").unwrap();
        assert!(config.iceberg.manifest_prefetch_on_refresh);
        assert!(!config.iceberg.manifest_prefetch);
        let config = load_with_file(
            "refresh-opt-out",
            "iceberg.manifest_prefetch_on_refresh = false",
        )
        .unwrap();
        assert!(!config.iceberg.manifest_prefetch_on_refresh);
    }

    #[test]
    fn iceberg_rest_catalogs_are_validated() {
        let catalog = |settings: &str| {
            format!(
                r#"catalog.list = [{{ type = "iceberg_rest", name = "glue", uri = "https://glue", {settings} }}]"#
            )
        };
        let config = load_with_file("sigv4", &catalog(r#"sigv4_region = "us-east-1""#)).unwrap();
        let CatalogType::IcebergRest { cache, .. } = &config.catalog.list[0] else {
            unreachable!()
        };
        assert_eq!(cache.table_max_entries, 4096);
        assert_eq!(cache.table_revalidate_secs, 10);
        assert_eq!(cache.table_max_staleness_secs, 600);
        assert!(load_with_file("service", &catalog(r#"sigv4_service = "glue""#)).is_err());
        assert!(load_with_file("region", &catalog(r#"sigv4_region = """#)).is_err());
        let stale = catalog("table_revalidate_secs = 900");
        assert!(load_with_file("stale", &stale).is_err());
    }

    #[test]
    fn iceberg_local_catalogs_are_validated() {
        let catalog = |settings: &str| {
            format!(r#"catalog.list = [{{ type = "iceberg_local", name = "local", {settings} }}]"#)
        };
        let config = load_with_file("local", &catalog(r#"warehouse = "/tmp/warehouse""#)).unwrap();
        let CatalogType::IcebergLocal {
            warehouse, cache, ..
        } = &config.catalog.list[0]
        else {
            unreachable!()
        };
        assert_eq!(warehouse, "/tmp/warehouse");
        assert_eq!(cache.table_revalidate_secs, 10);
        assert!(load_with_file("missing", &catalog("")).is_err());
        assert!(load_with_file("empty", &catalog(r#"warehouse = " ""#)).is_err());
        let stale = catalog(r#"warehouse = "/tmp/warehouse", table_revalidate_secs = 900"#);
        assert!(load_with_file("stale_local", &stale).is_err());
    }
}
