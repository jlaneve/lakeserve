//! The options of a server's sessions: the defaults that `RESET` restores, and the entries of
//! DataFusion's options and of their extensions by full key.

use std::sync::atomic::{AtomicBool, Ordering};

use datafusion::common::{Result, config_datafusion_err, config_err};
use datafusion::config::{ConfigEntry, ConfigField, ConfigOptions};

use crate::extension::SessionExtension;
use crate::session::topology::Deployment;

pub const SINGLE_DISTINCT_TO_GROUP_BY: &str =
    "datafusion.optimizer.enable_single_distinct_to_group_by";

/// Installed only when the server leaves the distinct rewrite on automatic. An explicit
/// session SET uses the native boolean for all queries until RESET restores automatic scope.
#[derive(Debug)]
pub struct AutoDistinctRewrite {
    /// Whether the server places queries on workers, from the job runner's
    /// [`Topology`](crate::session::topology::Topology).
    pub deployment: Deployment,
    explicit: AtomicBool,
}

impl AutoDistinctRewrite {
    pub fn new(deployment: Deployment) -> Self {
        Self {
            deployment,
            explicit: AtomicBool::new(false),
        }
    }

    pub fn record_set(&self, set: bool) {
        self.explicit.store(set, Ordering::Relaxed);
    }

    pub fn is_automatic(&self) -> bool {
        !self.explicit.load(Ordering::Relaxed)
    }
}

impl SessionExtension for AutoDistinctRewrite {
    fn name() -> &'static str {
        "AutoDistinctRewrite"
    }
}

/// The options a server's sessions start with, which `RESET` restores: a session extension.
#[derive(Debug)]
pub struct SessionDefaults(ConfigOptions);

impl SessionDefaults {
    pub fn new(options: ConfigOptions) -> Self {
        Self(options)
    }

    pub fn options(&self) -> &ConfigOptions {
        &self.0
    }

    /// Sets the option at `key` of `options` back to its value here.
    pub fn reset(&self, options: &mut ConfigOptions, key: &str) -> Result<()> {
        let default = option_entries(&self.0)
            .find(|entry| entry.key == key)
            .ok_or_else(|| config_datafusion_err!("no option {key}"))?;
        match default.value {
            Some(value) => options.set(key, &value),
            None => unset_option(options, key),
        }
    }
}

impl SessionExtension for SessionDefaults {
    fn name() -> &'static str {
        "SessionDefaults"
    }
}

/// Sets the option at `key` to none, which `ConfigOptions::set` cannot: the Parquet options below
/// default to a value, and the others reset to none.
pub fn unset_option(options: &mut ConfigOptions, key: &str) -> Result<()> {
    let parquet = &mut options.execution.parquet;
    match key.strip_prefix("datafusion.execution.parquet.") {
        Some("metadata_size_hint") => parquet.metadata_size_hint = None,
        Some("compression") => parquet.compression = None,
        Some("dictionary_enabled") => parquet.dictionary_enabled = None,
        Some("statistics_enabled") => parquet.statistics_enabled = None,
        Some("column_index_truncate_length") => parquet.column_index_truncate_length = None,
        Some("statistics_truncate_length") => parquet.statistics_truncate_length = None,
        _ => {
            options.reset(key)?;
            if option_entries(options).any(|entry| entry.key == key && entry.value.is_some()) {
                return config_err!("option {key} cannot be unset");
            }
        }
    }
    Ok(())
}

/// The prefix of the options of Lakeserve. Planning reads those that it needs by their keys, as
/// the crate of the options is above this one.
const LAKESERVE: &str = "lakeserve";

/// The option of the staleness that a session allows the tables its queries read, in seconds.
pub const MAX_STALENESS_OPTION: &str = "lakeserve.max_staleness_secs";

/// The option of whether the queries of a session reuse what earlier queries computed.
pub(crate) const REUSE_OPTION: &str = "lakeserve.reuse.enabled";

/// The value of the option of Lakeserve at the full key `key`, if `options` have the options of
/// Lakeserve and the option is set. It reads the options of Lakeserve alone: every query asks.
fn lakeserve_option(options: &ConfigOptions, key: &str) -> Option<String> {
    let key = key.strip_prefix(LAKESERVE)?.strip_prefix('.')?;
    let mut extensions = options.extensions.iter();
    let (_, lakeserve) = extensions.find(|(prefix, _)| *prefix == LAKESERVE)?;
    let mut entries = lakeserve.entries().into_iter();
    entries.find(|entry| entry.key == key)?.value
}

/// The staleness that a session with `options` allows the tables its queries read, if any.
pub fn max_staleness(options: &ConfigOptions) -> Result<Option<std::time::Duration>> {
    lakeserve_option(options, MAX_STALENESS_OPTION)
        .map(|seconds| match seconds.parse() {
            Ok(seconds) => Ok(std::time::Duration::from_secs(seconds)),
            Err(_) => config_err!("{MAX_STALENESS_OPTION} is {seconds}, not a number of seconds"),
        })
        .transpose()
}

/// Whether the queries of a session with `options` reuse what earlier queries computed.
pub fn reuses(options: &ConfigOptions) -> bool {
    lakeserve_option(options, REUSE_OPTION).is_some_and(|enabled| enabled == "true")
}

/// The entries of `options`, extensions' included, by the full keys `ConfigOptions::set` takes.
pub fn option_entries(options: &ConfigOptions) -> impl Iterator<Item = ConfigEntry> {
    // `ConfigOptions::entries` names the entries of extensions without their prefix.
    let datafusion = options
        .entries()
        .into_iter()
        .filter(|entry| entry.key.starts_with("datafusion."));
    let extensions = options.extensions.iter().flat_map(|(prefix, extension)| {
        extension
            .entries()
            .into_iter()
            .map(move |entry| ConfigEntry {
                key: format!("{prefix}.{}", entry.key),
                ..entry
            })
    });
    datafusion.chain(extensions)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::common::extensions_options;
    use datafusion::config::ConfigExtension;

    use super::*;

    extensions_options! {
        struct TestOptions {
            threshold: u64, default = 128
        }
    }

    impl ConfigExtension for TestOptions {
        const PREFIX: &'static str = "test";
    }

    fn options() -> ConfigOptions {
        let mut options = ConfigOptions::default();
        options.extensions.insert(TestOptions::default());
        options
    }

    #[test]
    fn options_are_reset_to_the_session_defaults() {
        let mut defaults = options();
        let threshold = "test.threshold";
        defaults.set(threshold, "1024").unwrap();
        defaults.execution.parquet.statistics_truncate_length = None;
        let defaults = SessionDefaults::new(defaults);
        let mut options = options();
        options.set(threshold, "2048").unwrap();
        defaults.reset(&mut options, threshold).unwrap();
        let truncate = "datafusion.execution.parquet.statistics_truncate_length";
        defaults.reset(&mut options, truncate).unwrap();
        let test = options.extensions.get::<TestOptions>().unwrap();
        assert_eq!(test.threshold, 1024);
        assert_eq!(options.execution.parquet.statistics_truncate_length, None);
        // Options whose default is none are reset to none.
        options.execution.time_zone = Some("+01:00".parse().unwrap());
        unset_option(&mut options, "datafusion.execution.time_zone").unwrap();
        assert_eq!(options.execution.time_zone, None);
        assert!(unset_option(&mut options, "datafusion.execution.batch_size").is_err());
    }
}
