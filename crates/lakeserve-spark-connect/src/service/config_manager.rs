use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::StringArray;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::prelude::SessionContext;
use lakeserve_common::spec;
use lakeserve_common::utils::datetime::get_system_timezone;
use lakeserve_common_datafusion::extension::SessionExtensionAccessor;
use lakeserve_common_datafusion::options::{
    AutoDistinctRewrite, SINGLE_DISTINCT_TO_GROUP_BY, SessionDefaults, option_entries,
};
use lakeserve_common_datafusion::session::parallelism::{Parallelism, TARGET_PARTITIONS};
use lakeserve_common_datafusion::utils::datetime::config_time_zone;
use lakeserve_plan::resolver::PlanResolver;
use lakeserve_sql_analyzer::parser::parse_native_config_value;
use log::warn;

use crate::config::{ConfigKeyValue, check_value};
use crate::error::{SparkError, SparkResult};
use crate::service::time_zone::is_valid_time_zone;
use crate::session::SparkSession;
use crate::spark::config::SparkConfigKey;
use crate::spark::connect::{ConfigResponse, KeyValue};

const DATAFUSION_TIME_ZONE_KEY: &str = "datafusion.execution.time_zone";

/// The settings of the server's runtime (its memory pool, spill files and caches), which sessions
/// share and clients may not change.
const DATAFUSION_RUNTIME_PREFIX: &str = "datafusion.runtime.";

/// Fails for a setting that clients may not change.
fn check_settable(key: &str) -> SparkResult<()> {
    if key.starts_with(crate::config::LAKESERVE_CAPABILITIES_PREFIX) {
        return Err(SparkError::invalid(format!(
            "{key} is read-only: it reports a capability of the server"
        )));
    }
    if key.starts_with(DATAFUSION_RUNTIME_PREFIX) {
        return Err(SparkError::invalid(format!(
            "{key} is a setting of the server and cannot be changed by a session"
        )));
    }
    Ok(())
}

/// Fails for a key whose first name differs only in case from `datafusion` or the name of an
/// extension's options, such as `Lakeserve.reuse.enabled`: as a Spark setting it would be kept
/// but change nothing.
fn check_name_case(ctx: &SessionContext, key: &str) -> SparkResult<()> {
    let Some((prefix, _)) = key.split_once('.') else {
        return Ok(());
    };
    let differs_in_case = |name: &str| name != prefix && name.eq_ignore_ascii_case(prefix);
    let name = if differs_in_case("datafusion") {
        Some("datafusion".to_string())
    } else {
        ctx.state_ref()
            .read()
            .config_options()
            .extensions
            .iter()
            .find_map(|(extension, _)| {
                let extension: &str = extension;
                differs_in_case(extension).then(|| extension.to_string())
            })
    };
    match name {
        Some(name) => Err(SparkError::invalid(format!(
            "{key} is not a setting: setting names are case-sensitive, and those of {name} \
            start with `{name}.`"
        ))),
        None => Ok(()),
    }
}

/// Fails for a session time zone that Spark does not accept, set by the key `variable`.
fn check_time_zone(variable: &str, value: &str) -> SparkResult<()> {
    if is_valid_time_zone(value) {
        return Ok(());
    }
    warn!(
        "invalid time zone {:?} for {variable}: the request is rejected and the session keeps \
        its time zone, as Spark does",
        value.chars().take(64).collect::<String>()
    );
    Err(SparkError::invalid(format!(
        "[INVALID_CONF_VALUE.TIME_ZONE] The value '{value}' in the config \"{variable}\" \
        is invalid. Cannot resolve the given timezone. SQLSTATE: 22022"
    )))
}

pub(crate) async fn handle_sql_config(
    ctx: &SessionContext,
    plan: &spec::Plan,
) -> SparkResult<Option<RecordBatch>> {
    let spec::Plan::Command(command) = plan else {
        return Ok(None);
    };
    match &command.node {
        spec::CommandNode::SetVariable { variable, .. }
        | spec::CommandNode::ResetVariable {
            variable: Some(variable),
        } => check_settable(variable)?,
        _ => {}
    }
    if let spec::CommandNode::SetVariable { variable, .. } = &command.node {
        check_name_case(ctx, variable)?;
    }
    match &command.node {
        spec::CommandNode::SetVariable { variable, .. }
            if is_native_option(ctx, variable)
                && !variable.starts_with(DATAFUSION_TIME_ZONE_KEY) =>
        {
            let spark = ctx.extension::<SparkSession>()?;
            execute_native_config(ctx, command.node.clone()).await?;
            spark.add_native_config_key(variable.to_string())?;
            record_native_override(ctx, variable, true);
            Ok(Some(RecordBatch::new_empty(Arc::new(Schema::empty()))))
        }
        spec::CommandNode::SetVariable { variable, value } => {
            // `datafusion.execution.time_zone` sets the session time zone, so that the DataFusion
            // time zone cannot differ from it. Spark stores it as an unrelated key.
            let (key, value) = if variable == DATAFUSION_TIME_ZONE_KEY {
                // A DataFusion setting decodes a quoted SQL literal.
                let value = parse_native_config_value(value).unwrap_or_else(|_| value.clone());
                (SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE, value)
            } else {
                (variable.as_str(), value.clone())
            };
            if key == SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE {
                check_time_zone(variable, &value)?;
            }
            set_spark_config(
                ctx,
                vec![KeyValue {
                    key: key.to_string(),
                    value: Some(value.clone()),
                }],
            )?;
            let schema = Arc::new(Schema::new(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Utf8, false),
            ]));
            Ok(Some(RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(vec![variable.as_str()])),
                    Arc::new(StringArray::from(vec![value.as_str()])),
                ],
            )?))
        }
        spec::CommandNode::ResetVariable { variable } => {
            let spark = ctx.extension::<SparkSession>()?;
            // `datafusion.execution.time_zone` resets the session time zone. Spark unsets only the
            // key.
            let variable = match variable.as_deref() {
                Some(DATAFUSION_TIME_ZONE_KEY) => {
                    Some(SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE.to_string())
                }
                _ => variable.clone(),
            };
            if let Some(key) = variable.as_deref().filter(|key| is_native_option(ctx, key)) {
                reset_native_config(ctx, &spark, key)?;
                return Ok(Some(RecordBatch::new_empty(Arc::new(Schema::empty()))));
            }
            if variable.is_none() {
                // Only reset native settings changed by SQL, preserving Lakeserve's other defaults.
                for key in spark.native_config_keys()? {
                    reset_native_config(ctx, &spark, &key)?;
                }
            }
            let keys = match &variable {
                Some(key) => vec![key.clone()],
                None => spark
                    .get_all_config(None)?
                    .into_iter()
                    .map(|kv| kv.key)
                    .collect(),
            };
            unset_spark_config(ctx, keys)?;
            // The session starts with the system time zone rather than a static config default.
            if variable
                .as_deref()
                .is_none_or(|key| key == SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE)
            {
                set_spark_config(
                    ctx,
                    vec![KeyValue {
                        key: SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE.to_string(),
                        value: Some(get_system_timezone().to_string()),
                    }],
                )?;
            }
            Ok(Some(RecordBatch::new_empty(Arc::new(Schema::empty()))))
        }
        _ => Ok(None),
    }
}

/// Whether `key` names an option of the session's DataFusion configuration, DataFusion's own or a
/// registered extension's, rather than of its Spark configuration.
fn is_native_option(ctx: &SessionContext, key: &str) -> bool {
    // The capabilities are settings of the Spark configuration, though Lakeserve's own options
    // share their first name.
    if key.starts_with(crate::config::LAKESERVE_CAPABILITIES_PREFIX) {
        return false;
    }
    let Some((prefix, _)) = key.split_once('.') else {
        return false;
    };
    prefix == "datafusion"
        || ctx
            .state_ref()
            .read()
            .config_options()
            .extensions
            .iter()
            .any(|(extension, _)| extension == prefix)
}

async fn execute_native_config(
    ctx: &SessionContext,
    command: spec::CommandNode,
) -> SparkResult<()> {
    let spark = ctx.extension::<SparkSession>()?;
    let resolver = PlanResolver::new(ctx, spark.plan_config()?);
    let plan = spec::Plan::Command(spec::CommandPlan::new(command));
    let plan = resolver.resolve_named_plan(plan).await?.plan;
    ctx.execute_logical_plan(plan).await?;
    Ok(())
}

/// Sets the option `key` back to the value the server's sessions start with.
fn reset_native_config(ctx: &SessionContext, spark: &SparkSession, key: &str) -> SparkResult<()> {
    let defaults = ctx.extension::<SessionDefaults>()?;
    defaults.reset(ctx.state_ref().write().config_mut().options_mut(), key)?;
    record_native_override(ctx, key, false);
    spark.remove_native_config_key(key)
}

/// Records explicit native options whose server defaults permit automatic planning.
fn record_native_override(ctx: &SessionContext, key: &str, set: bool) {
    if key.eq_ignore_ascii_case(TARGET_PARTITIONS)
        && let Ok(parallelism) = ctx.extension::<Parallelism>()
    {
        parallelism.record_set(set);
    } else if key.eq_ignore_ascii_case(SINGLE_DISTINCT_TO_GROUP_BY)
        && let Ok(scope) = ctx.extension::<AutoDistinctRewrite>()
    {
        scope.record_set(set);
    }
}

/// The options of the session's DataFusion configuration by key, read when first asked for.
struct NativeOptions<'a> {
    ctx: &'a SessionContext,
    values: OnceCell<HashMap<String, Option<String>>>,
}

impl<'a> NativeOptions<'a> {
    fn new(ctx: &'a SessionContext) -> Self {
        Self {
            ctx,
            values: OnceCell::new(),
        }
    }

    /// The value of the option `key`, or `None` if there is no such option.
    fn get(&self, key: &str) -> Option<Option<String>> {
        let values = self.values.get_or_init(|| {
            let state = self.ctx.state();
            option_entries(state.config_options())
                .map(|entry| (entry.key, entry.value))
                .collect()
        });
        values.get(key).cloned()
    }
}

pub(crate) fn handle_config_get(
    ctx: &SessionContext,
    keys: Vec<String>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let warnings = spark.get_config_warnings_by_keys(&keys)?;
    let native = NativeOptions::new(ctx);
    let pairs = keys
        .into_iter()
        .map(|key| {
            let value = if is_native_option(ctx, &key) {
                native
                    .get(&key)
                    .ok_or_else(|| SparkError::invalid(format!("configuration not found: {key}")))?
            } else {
                spark.get_config(&key)?
            };
            Ok(KeyValue { key, value })
        })
        .collect::<SparkResult<_>>()?;
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs,
        warnings,
    })
}

/// Sets options of the session: those of its DataFusion configuration as SQL `SET` does, one by
/// one, and then the others in its Spark configuration, all of them or none.
pub(crate) async fn handle_config_set(
    ctx: &SessionContext,
    kv: Vec<KeyValue>,
) -> SparkResult<ConfigResponse> {
    let (native, kv): (Vec<_>, Vec<_>) = kv
        .into_iter()
        .partition(|pair| is_native_option(ctx, &pair.key));
    // The values of the Spark settings are checked before any setting changes, so that a request
    // with an invalid one changes nothing.
    for KeyValue { key, value } in &kv {
        check_name_case(ctx, key)?;
        if let Some(value) = value {
            if key == SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE {
                check_time_zone(key, value)?;
            }
            check_value(key, value)?;
        }
    }
    for KeyValue { key, value } in native {
        let value = value.ok_or_else(|| SparkError::invalid(format!("no value for {key}")))?;
        let node = spec::CommandNode::SetVariable {
            variable: key,
            value,
        };
        handle_sql_config(ctx, &spec::Plan::Command(spec::CommandPlan::new(node))).await?;
    }
    set_spark_config(ctx, kv)
}

/// Sets each of `kv` as [`handle_config_set`] does, leaving out those that cannot be set, as
/// Spark does for a `Set` that is marked silent, and returning why as a warning of the response,
/// which clients show. PySpark sends the options of a session builder so.
pub(crate) async fn handle_config_set_silently(
    ctx: &SessionContext,
    kv: Vec<KeyValue>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let mut warnings = Vec::new();
    for pair in kv {
        let key = pair.key.clone();
        match handle_config_set(ctx, vec![pair]).await {
            Ok(response) => warnings.extend(response.warnings),
            Err(e) => {
                warn!("a silent configuration set leaves out {key}: {e}");
                warnings.push(format!("{key} is not set: {e}"));
            }
        }
    }
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs: Vec::new(),
        warnings,
    })
}

fn set_spark_config(ctx: &SessionContext, kv: Vec<KeyValue>) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let kv: Vec<ConfigKeyValue> = kv.into_iter().map(Into::into).collect();
    let warnings = spark.get_config_warnings(&kv)?;
    let sets_session_timezone = {
        let key = SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE.to_string();
        kv.iter().any(|pair| pair.key == key)
    };
    spark.set_config(kv)?;
    if sets_session_timezone {
        // Mirror `spark.sql.session.timeZone` onto the DataFusion session configuration. Parquet
        // listing-table schema inference reads `execution.time_zone` to reconcile mixed-timezone
        // timestamps and to render adjusted timestamps in the session zone; Lakeserve otherwise
        // keeps the session timezone only in `PlanConfig`, leaving `execution.time_zone` unset. The
        // optimizer rules read it as the session time zone.
        let session_timezone = config_time_zone(&spark.plan_config()?.session_timezone)?;
        ctx.state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .time_zone = Some(session_timezone);
    }
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs: Vec::new(),
        warnings,
    })
}

pub(crate) fn handle_config_get_with_default(
    ctx: &SessionContext,
    kv: Vec<KeyValue>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let kv: Vec<ConfigKeyValue> = kv.into_iter().map(Into::into).collect();
    let warnings = spark.get_config_warnings(&kv)?;
    let native = NativeOptions::new(ctx);
    let pairs = kv
        .into_iter()
        .map(
            |ConfigKeyValue {
                 key,
                 value: default,
             }| {
                let value = if is_native_option(ctx, &key) {
                    native.get(&key).flatten().or(default)
                } else {
                    spark.get_config_with_default(&key, default.as_deref())?
                };
                Ok(KeyValue { key, value })
            },
        )
        .collect::<SparkResult<_>>()?;
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs,
        warnings,
    })
}

pub(crate) fn handle_config_get_option(
    ctx: &SessionContext,
    keys: Vec<String>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let warnings = spark.get_config_warnings_by_keys(&keys)?;
    let native = NativeOptions::new(ctx);
    let pairs = keys
        .into_iter()
        .map(|key| {
            let value = if is_native_option(ctx, &key) {
                native.get(&key).flatten()
            } else {
                spark.get_config_option(&key)?
            };
            Ok(KeyValue { key, value })
        })
        .collect::<SparkResult<_>>()?;
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs,
        warnings,
    })
}

pub(crate) fn handle_config_get_all(
    ctx: &SessionContext,
    prefix: Option<String>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let mut kv = spark.get_all_config(prefix.as_deref())?;
    // The options of the DataFusion configuration that the client set, with their current values.
    let native = NativeOptions::new(ctx);
    for key in spark.native_config_keys()? {
        if prefix
            .as_deref()
            .is_none_or(|prefix| key.starts_with(prefix))
        {
            let value = native.get(&key).flatten();
            kv.push(ConfigKeyValue { key, value });
        }
    }
    let warnings = spark.get_config_warnings(&kv)?;
    let pairs = kv.into_iter().map(Into::into).collect();
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs,
        warnings,
    })
}

/// Unsets options of the session: those of its DataFusion configuration as SQL `RESET` does, and
/// the others in its Spark configuration.
pub(crate) async fn handle_config_unset(
    ctx: &SessionContext,
    keys: Vec<String>,
) -> SparkResult<ConfigResponse> {
    let (native, keys): (Vec<_>, Vec<_>) =
        keys.into_iter().partition(|key| is_native_option(ctx, key));
    for key in native {
        let node = spec::CommandNode::ResetVariable {
            variable: Some(key),
        };
        handle_sql_config(ctx, &spec::Plan::Command(spec::CommandPlan::new(node))).await?;
    }
    unset_spark_config(ctx, keys)
}

fn unset_spark_config(ctx: &SessionContext, keys: Vec<String>) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let warnings = spark.get_config_warnings_by_keys(&keys)?;
    let unsets_session_timezone = {
        let key = SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE.to_string();
        keys.iter().any(|k| k == &key)
    };
    spark.unset_config(keys)?;
    if unsets_session_timezone {
        // Unsetting `spark.sql.session.timeZone` reverts it toward the default, so re-sync
        // `execution.time_zone` to the now-effective session zone instead of leaving the last
        // explicitly-set value behind. Mirrors the sync in `set_spark_config`.
        let session_timezone = config_time_zone(&spark.plan_config()?.session_timezone)?;
        ctx.state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .time_zone = Some(session_timezone);
    }
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs: Vec::new(),
        warnings,
    })
}

pub(crate) fn handle_config_is_modifiable(
    ctx: &SessionContext,
    keys: Vec<String>,
) -> SparkResult<ConfigResponse> {
    let spark = ctx.extension::<SparkSession>()?;
    let warnings = spark.get_config_warnings_by_keys(&keys)?;
    let pairs = keys
        .into_iter()
        .map(|key| -> SparkResult<_> {
            let modifiable = spark.is_config_modifiable(key.as_str())?;
            let value = if modifiable { "true" } else { "false" };
            Ok(KeyValue {
                key: key.clone(),
                value: Some(value.to_string()),
            })
        })
        .collect::<SparkResult<Vec<_>>>()?;
    Ok(ConfigResponse {
        session_id: spark.session_id().to_string(),
        server_side_session_id: spark.server_side_session_id().to_string(),
        pairs,
        warnings,
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::time::Duration;

    use datafusion::common::extensions_options;
    use datafusion::config::{ConfigExtension, ConfigOptions};
    use datafusion::prelude::SessionConfig;
    use lakeserve_common_datafusion::session::topology::Deployment;

    use super::*;
    use crate::session::SparkSessionOptions;

    extensions_options! {
        struct TestOptions {
            threshold: u64, default = 128
            enabled: bool, default = true
        }
    }

    impl ConfigExtension for TestOptions {
        const PREFIX: &'static str = "test";
    }

    extensions_options! {
        /// Options under the name that Lakeserve's own options have.
        struct LakeserveTestOptions {
            limit: u64, default = 1
        }
    }

    impl ConfigExtension for LakeserveTestOptions {
        const PREFIX: &'static str = "lakeserve";
    }

    /// DataFusion's options and an extension's at their defaults.
    fn default_options() -> ConfigOptions {
        let mut options = ConfigOptions::default();
        options.extensions.insert(TestOptions::default());
        options
    }

    fn spark_context() -> SessionContext {
        spark_context_with(default_options())
    }

    /// A session of a server whose sessions start with `defaults`.
    fn spark_context_with(defaults: ConfigOptions) -> SessionContext {
        let options = SparkSessionOptions {
            execution_heartbeat_interval: Duration::from_secs(3600),
            reattach_timeout: Duration::from_secs(60),
        };
        let spark = SparkSession::try_new("s".to_string(), "u".to_string(), options).unwrap();
        let config = SessionConfig::from(defaults.clone())
            .with_extension(Arc::new(spark))
            .with_extension(Arc::new(SessionDefaults::new(defaults)))
            .with_extension(Arc::new(Parallelism::new(false)))
            .with_extension(Arc::new(AutoDistinctRewrite::new(
                Deployment::SingleProcess,
            )));
        SessionContext::new_with_config(config)
    }

    /// The value of the option `key` of the session `ctx`.
    fn option(ctx: &SessionContext, key: &str) -> Option<String> {
        option_entries(ctx.state().config_options())
            .find(|entry| entry.key == key)
            .unwrap()
            .value
    }

    fn command(node: spec::CommandNode) -> spec::Plan {
        spec::Plan::Command(spec::CommandPlan::new(node))
    }

    /// The server reports that views read with storage credentials of their own, through a
    /// setting that reads `"true"` without being set and that no client can change.
    #[tokio::test]
    async fn capabilities_are_reported_and_read_only() {
        let mut options = default_options();
        options.extensions.insert(LakeserveTestOptions::default());
        let ctx = spark_context_with(options);
        let key = crate::config::VIEW_STORAGE_CREDENTIALS_CAPABILITY;
        let read = |ctx: &SessionContext| {
            handle_config_get(ctx, vec![key.to_string()])
                .unwrap()
                .pairs
                .into_iter()
                .map(|pair| pair.value)
                .collect::<Vec<_>>()
        };
        assert_eq!(read(&ctx), vec![Some("true".to_string())]);
        let pair = |value: &str| KeyValue {
            key: key.to_string(),
            value: Some(value.to_string()),
        };
        let response = handle_config_get_option(&ctx, vec![key.to_string()]).unwrap();
        assert_eq!(response.pairs[0].value.as_deref(), Some("true"));
        let response = handle_config_get_with_default(&ctx, vec![pair("false")]).unwrap();
        assert_eq!(response.pairs[0].value.as_deref(), Some("true"));

        assert!(handle_config_set(&ctx, vec![pair("false")]).await.is_err());
        let other = format!("{}other", crate::config::LAKESERVE_CAPABILITIES_PREFIX);
        let claim = KeyValue {
            key: other.clone(),
            value: Some("true".to_string()),
        };
        assert!(handle_config_set(&ctx, vec![claim]).await.is_err());
        assert!(handle_config_get(&ctx, vec![other.clone()]).is_err());
        let set = command(spec::CommandNode::SetVariable {
            variable: key.to_string(),
            value: "false".to_string(),
        });
        assert!(handle_sql_config(&ctx, &set).await.is_err());
        assert!(
            handle_config_unset(&ctx, vec![key.to_string()])
                .await
                .is_err()
        );
        let reset = command(spec::CommandNode::ResetVariable {
            variable: Some(key.to_string()),
        });
        assert!(handle_sql_config(&ctx, &reset).await.is_err());
        assert_eq!(read(&ctx), vec![Some("true".to_string())]);
        let modifiable = handle_config_is_modifiable(&ctx, vec![key.to_string()]).unwrap();
        assert_eq!(modifiable.pairs[0].value.as_deref(), Some("false"));
    }

    #[tokio::test]
    async fn setting_and_resetting_the_native_distinct_rewrite_restores_automatic_scope() {
        let ctx = spark_context();
        let scope = ctx.extension::<AutoDistinctRewrite>().unwrap();
        for enabled in [true, false] {
            let key = SINGLE_DISTINCT_TO_GROUP_BY.to_string();
            handle_config_set(
                &ctx,
                vec![KeyValue {
                    key: key.clone(),
                    value: Some(enabled.to_string()),
                }],
            )
            .await
            .unwrap();
            assert!(!scope.is_automatic());
            assert_eq!(
                ctx.state()
                    .config_options()
                    .optimizer
                    .enable_single_distinct_to_group_by,
                enabled
            );
            handle_config_unset(&ctx, vec![key]).await.unwrap();
            assert!(scope.is_automatic());
            assert!(
                ctx.state()
                    .config_options()
                    .optimizer
                    .enable_single_distinct_to_group_by
            );
        }
    }

    #[tokio::test]
    async fn clients_cannot_change_the_runtime() {
        let ctx = spark_context();
        let key = "datafusion.runtime.memory_limit";
        let set = command(spec::CommandNode::SetVariable {
            variable: key.to_string(),
            value: "'1G'".to_string(),
        });
        assert!(handle_sql_config(&ctx, &set).await.is_err());
        let reset = command(spec::CommandNode::ResetVariable {
            variable: Some(key.to_string()),
        });
        assert!(handle_sql_config(&ctx, &reset).await.is_err());
        let pair = KeyValue {
            key: key.to_string(),
            value: Some("1G".to_string()),
        };
        assert!(handle_config_set(&ctx, vec![pair]).await.is_err());
        assert!(
            handle_config_unset(&ctx, vec![key.to_string()])
                .await
                .is_err()
        );
        // Other settings of the session can change.
        let set = command(spec::CommandNode::SetVariable {
            variable: "datafusion.execution.batch_size".to_string(),
            value: "1024".to_string(),
        });
        handle_sql_config(&ctx, &set).await.unwrap();
        assert_eq!(ctx.state().config().batch_size(), 1024);
    }

    #[tokio::test]
    async fn sql_and_the_config_rpc_set_options_of_extensions() {
        let ctx = spark_context();
        let threshold = |ctx: &SessionContext| {
            let state = ctx.state();
            let options = state.config_options().extensions.get::<TestOptions>();
            options.unwrap().threshold
        };
        let key = "test.threshold";
        let set = command(spec::CommandNode::SetVariable {
            variable: key.to_string(),
            value: "1024".to_string(),
        });
        handle_sql_config(&ctx, &set).await.unwrap();
        assert_eq!(threshold(&ctx), 1024);
        let pair = KeyValue {
            key: key.to_string(),
            value: Some("2048".to_string()),
        };
        handle_config_set(&ctx, vec![pair]).await.unwrap();
        assert_eq!(threshold(&ctx), 2048);
        handle_config_unset(&ctx, vec![key.to_string()])
            .await
            .unwrap();
        assert_eq!(threshold(&ctx), 128);
        // Keys of no registered extension, or without a dot, belong to the Spark configuration.
        for key in ["other.threshold", "test", "datafusion"] {
            let pair = KeyValue {
                key: key.to_string(),
                value: Some("1".to_string()),
            };
            handle_config_set(&ctx, vec![pair.clone()]).await.unwrap();
            let keys = vec![pair.key.clone()];
            assert_eq!(handle_config_get(&ctx, keys).unwrap().pairs, [pair]);
        }
    }

    #[tokio::test]
    async fn the_config_rpc_reads_back_options_of_datafusion_and_extensions() {
        let ctx = spark_context();
        let pairs = vec![
            KeyValue {
                key: "datafusion.execution.batch_size".to_string(),
                value: Some("1024".to_string()),
            },
            KeyValue {
                key: "test.enabled".to_string(),
                value: Some("false".to_string()),
            },
        ];
        handle_config_set(&ctx, pairs.clone()).await.unwrap();
        let keys: Vec<_> = pairs.iter().map(|pair| pair.key.clone()).collect();
        assert_eq!(handle_config_get(&ctx, keys.clone()).unwrap().pairs, pairs);
        assert_eq!(handle_config_get_option(&ctx, keys).unwrap().pairs, pairs);
        let all = handle_config_get_all(&ctx, Some("test.".to_string())).unwrap();
        assert_eq!(all.pairs, pairs[1..]);
    }

    #[tokio::test]
    async fn reset_restores_the_server_defaults() {
        let mut defaults = default_options();
        let threshold = "test.threshold";
        defaults.set(threshold, "268435456").unwrap();
        let broadcast = "datafusion.optimizer.hash_join_single_partition_threshold";
        defaults.set(broadcast, "67108864").unwrap();
        defaults.execution.parquet.metadata_size_hint = None;
        let hint = "datafusion.execution.parquet.metadata_size_hint";
        let ctx = spark_context_with(defaults);
        for key in [threshold, broadcast, hint] {
            let set = command(spec::CommandNode::SetVariable {
                variable: key.to_string(),
                value: "1024".to_string(),
            });
            handle_sql_config(&ctx, &set).await.unwrap();
            assert_eq!(option(&ctx, key).as_deref(), Some("1024"));
        }
        for variable in [Some(threshold.to_string()), None] {
            let reset = command(spec::CommandNode::ResetVariable { variable });
            handle_sql_config(&ctx, &reset).await.unwrap();
        }
        assert_eq!(option(&ctx, threshold).as_deref(), Some("268435456"));
        assert_eq!(option(&ctx, broadcast).as_deref(), Some("67108864"));
        assert_eq!(option(&ctx, hint), None);
    }

    fn pair(key: &str, value: &str) -> KeyValue {
        KeyValue {
            key: key.to_string(),
            value: Some(value.to_string()),
        }
    }

    /// The value of the Spark setting `key`, as `spark.conf.get` reads it.
    fn spark_value(ctx: &SessionContext, key: &str) -> Option<String> {
        let response = handle_config_get(ctx, vec![key.to_string()]).unwrap();
        response.pairs[0].value.clone()
    }

    #[tokio::test]
    async fn an_invalid_spark_value_is_refused_and_the_session_still_runs() {
        let ctx = spark_context();
        let ansi = SparkConfigKey::SPARK_SQL_ANSI_ENABLED;
        let set = command(spec::CommandNode::SetVariable {
            variable: ansi.to_string(),
            value: "maybe".to_string(),
        });
        let refused = handle_sql_config(&ctx, &set).await;
        assert!(
            matches!(&refused, Err(e) if e.to_string().contains(
                "spark.sql.ansi.enabled should be boolean, but was maybe"
            )),
            "{refused:?}"
        );
        assert!(
            handle_config_set(&ctx, vec![pair(ansi, "maybe")])
                .await
                .is_err()
        );
        assert_eq!(spark_value(&ctx, ansi).as_deref(), Some("true"));
        // The session still plans statements, such as a native `SET`.
        let batch = command(spec::CommandNode::SetVariable {
            variable: "datafusion.execution.batch_size".to_string(),
            value: "1024".to_string(),
        });
        handle_sql_config(&ctx, &batch).await.unwrap();
        let spark = ctx.extension::<SparkSession>().unwrap();
        assert!(spark.plan_config().unwrap().ansi_mode);
        handle_config_set(&ctx, vec![pair(ansi, "FALSE")])
            .await
            .unwrap();
        assert!(!spark.plan_config().unwrap().ansi_mode);
    }

    #[tokio::test]
    async fn a_config_rpc_set_with_an_invalid_spark_value_changes_nothing() {
        let ctx = spark_context();
        let batch_size = || ctx.state().config().batch_size();
        let before = batch_size();
        let case = SparkConfigKey::SPARK_SQL_CASE_SENSITIVE;
        let pairs = vec![
            pair("datafusion.execution.batch_size", "1024"),
            pair(case, "true"),
            pair(SparkConfigKey::SPARK_SQL_STORE_ASSIGNMENT_POLICY, "loose"),
        ];
        assert!(handle_config_set(&ctx, pairs).await.is_err());
        assert_eq!(batch_size(), before);
        assert_eq!(spark_value(&ctx, case).as_deref(), Some("false"));
    }

    #[tokio::test]
    async fn the_config_rpc_refuses_an_invalid_session_time_zone() {
        let ctx = spark_context();
        let key = SparkConfigKey::SPARK_SQL_SESSION_TIME_ZONE;
        let before = spark_value(&ctx, key);
        let refused = handle_config_set(&ctx, vec![pair(key, "Mars/Olympus_Mons")]).await;
        assert!(
            matches!(&refused, Err(e) if e.to_string().contains("INVALID_CONF_VALUE.TIME_ZONE")),
            "{refused:?}"
        );
        assert_eq!(spark_value(&ctx, key), before);
        handle_config_set(&ctx, vec![pair(key, "Asia/Tokyo")])
            .await
            .unwrap();
        assert_eq!(spark_value(&ctx, key).as_deref(), Some("Asia/Tokyo"));
    }

    #[tokio::test]
    async fn a_silent_set_leaves_out_what_it_cannot_set() {
        let ctx = spark_context();
        let ansi = SparkConfigKey::SPARK_SQL_ANSI_ENABLED;
        let case = SparkConfigKey::SPARK_SQL_CASE_SENSITIVE;
        let pairs = vec![pair(ansi, "maybe"), pair(case, "True")];
        let response = handle_config_set_silently(&ctx, pairs).await.unwrap();
        assert!(
            matches!(response.warnings.as_slice(), [warning] if warning.contains(ansi)),
            "{:?}",
            response.warnings
        );
        assert_eq!(spark_value(&ctx, ansi).as_deref(), Some("true"));
        assert_eq!(spark_value(&ctx, case).as_deref(), Some("True"));
    }

    #[tokio::test]
    async fn a_native_name_in_another_case_is_refused() {
        let mut options = default_options();
        options.extensions.insert(LakeserveTestOptions::default());
        let ctx = spark_context_with(options);
        for key in [
            "Lakeserve.limit",
            "LAKESERVE.limit",
            "DataFusion.execution.batch_size",
            "Test.threshold",
        ] {
            let set = command(spec::CommandNode::SetVariable {
                variable: key.to_string(),
                value: "2".to_string(),
            });
            let refused = handle_sql_config(&ctx, &set).await;
            assert!(
                matches!(&refused, Err(e) if e.to_string().contains("case-sensitive")),
                "{key}: {refused:?}"
            );
            assert!(
                handle_config_set(&ctx, vec![pair(key, "2")]).await.is_err(),
                "{key}"
            );
            assert!(handle_config_get(&ctx, vec![key.to_string()]).is_err());
        }
        // Other keys belong to the Spark configuration, whatever their case.
        handle_config_set(&ctx, vec![pair("Spark.custom", "2")])
            .await
            .unwrap();
        assert_eq!(spark_value(&ctx, "Spark.custom").as_deref(), Some("2"));
    }

    #[tokio::test]
    async fn setting_the_partitions_keeps_them_until_reset() {
        let ctx = spark_context();
        let set = || ctx.extension::<Parallelism>().unwrap().is_set();
        // Set to the number the server would have chosen, they are still set.
        let partitions = ctx.state().config().target_partitions().to_string();
        let sql = command(spec::CommandNode::SetVariable {
            variable: TARGET_PARTITIONS.to_string(),
            value: partitions.clone(),
        });
        handle_sql_config(&ctx, &sql).await.unwrap();
        assert!(set());
        let reset = command(spec::CommandNode::ResetVariable {
            variable: Some(TARGET_PARTITIONS.to_string()),
        });
        handle_sql_config(&ctx, &reset).await.unwrap();
        assert!(!set());
        let pair = KeyValue {
            key: TARGET_PARTITIONS.to_string(),
            value: Some(partitions),
        };
        handle_config_set(&ctx, vec![pair]).await.unwrap();
        assert!(set());
        let reset_all = command(spec::CommandNode::ResetVariable { variable: None });
        handle_sql_config(&ctx, &reset_all).await.unwrap();
        assert!(!set());
        // Other options leave them to the server.
        let batch = command(spec::CommandNode::SetVariable {
            variable: "datafusion.execution.batch_size".to_string(),
            value: "1024".to_string(),
        });
        handle_sql_config(&ctx, &batch).await.unwrap();
        assert!(!set());
    }
}
