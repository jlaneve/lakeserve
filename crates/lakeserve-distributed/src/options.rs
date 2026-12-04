//! A session's options as workers receive them: the changes from their defaults.

use std::collections::HashMap;

use datafusion::common::Result;
use datafusion::config::ConfigOptions;
use lakeserve_common_datafusion::options::{option_entries, unset_option};
use lakeserve_common_datafusion::session::parallelism::TARGET_PARTITIONS;
use lakeserve_execution::options::default_session_options;

/// A coordinator with workers proposes collecting a join below 128 MiB of estimated build
/// output, falling back to 2,000,000 rows when the byte estimate is missing or implausible;
/// `CostedJoinDistribution` then prices each inner join's distribution against the workers.
pub const CLUSTERED_SESSION_DEFAULTS: [(&str, &str); 2] = [
    (
        "datafusion.optimizer.hash_join_single_partition_threshold",
        "134217728",
    ),
    (
        "datafusion.optimizer.hash_join_single_partition_threshold_rows",
        "2000000",
    ),
];

/// The changes from the default session options that make a session's options.
#[derive(Debug, Clone, Default)]
pub(crate) struct OptionChanges {
    /// The options set to other values than their defaults, by key.
    pub(crate) values: HashMap<String, String>,
    /// The options without a value whose defaults have one.
    pub(crate) unset: Vec<String>,
}

/// Setting this option also sets [`DYNAMIC_FILTER_KINDS`], so it is applied before them.
const DYNAMIC_FILTER_PUSHDOWN: &str = "datafusion.optimizer.enable_dynamic_filter_pushdown";
/// The options for each kind of dynamic filter, which travel with [`DYNAMIC_FILTER_PUSHDOWN`].
const DYNAMIC_FILTER_KINDS: [&str; 3] = [
    "datafusion.optimizer.enable_topk_dynamic_filter_pushdown",
    "datafusion.optimizer.enable_join_dynamic_filter_pushdown",
    "datafusion.optimizer.enable_aggregate_dynamic_filter_pushdown",
];

/// The changes that make `options` from the defaults, whose entries with a value are `defaults`,
/// and the partitions the query was planned in, whatever the defaults: a worker runs it in those,
/// not in the coordinator's or its own default, so that the partitions a session set reach it
/// even where they equal the coordinator's cores.
pub(crate) fn changed_options(
    options: &ConfigOptions,
    defaults: &HashMap<String, String>,
) -> OptionChanges {
    let mut changes = OptionChanges::default();
    changes.values.insert(
        TARGET_PARTITIONS.to_string(),
        options.execution.target_partitions.to_string(),
    );
    for entry in option_entries(options) {
        match entry.value {
            Some(value) if defaults.get(&entry.key) != Some(&value) => {
                changes.values.insert(entry.key, value);
            }
            None if defaults.contains_key(&entry.key) => changes.unset.push(entry.key),
            _ => {}
        }
    }
    if changes.values.contains_key(DYNAMIC_FILTER_PUSHDOWN) {
        for entry in option_entries(options) {
            if let (true, Some(value)) = (
                DYNAMIC_FILTER_KINDS.contains(&entry.key.as_str()),
                entry.value,
            ) {
                changes.values.insert(entry.key, value);
            }
        }
    }
    changes
}

/// The entries of the default session options that have a value.
pub(crate) fn default_entries() -> HashMap<String, String> {
    option_entries(&default_session_options())
        .filter_map(|entry| Some((entry.key, entry.value?)))
        .collect()
}

/// The default session options with `values` set and the `unset` options without a value, as
/// the coordinator's session has them.
pub(crate) fn session_options(
    values: &HashMap<String, String>,
    unset: &[String],
) -> Result<ConfigOptions> {
    let mut options = default_session_options();
    if let Some(value) = values.get(DYNAMIC_FILTER_PUSHDOWN) {
        options.set(DYNAMIC_FILTER_PUSHDOWN, value)?;
    }
    for (key, value) in values
        .iter()
        .filter(|(key, _)| *key != DYNAMIC_FILTER_PUSHDOWN)
    {
        options.set(key, value)?;
    }
    for key in unset {
        unset_option(&mut options, key)?;
    }
    Ok(options)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use lakeserve_execution::options::LakeserveOptions;

    use super::*;

    #[test]
    fn workers_set_the_options_a_session_changed() {
        let defaults = default_entries();
        let mut session = default_session_options();
        session
            .set(
                "datafusion.optimizer.hash_join_inlist_pushdown_max_size",
                "0",
            )
            .unwrap();
        session
            .set("datafusion.execution.time_zone", "Asia/Tokyo")
            .unwrap();
        session
            .set("lakeserve.distributed.runtime_filter_max_size", "1024")
            .unwrap();
        let changed = changed_options(&session, &defaults);
        // The three, and the partitions the query was planned in.
        assert_eq!(changed.values.len(), 4);
        assert!(changed.unset.is_empty());

        let worker = session_options(&changed.values, &changed.unset).unwrap();
        assert_eq!(worker.optimizer.hash_join_inlist_pushdown_max_size, 0);
        assert_eq!(
            worker.execution.time_zone.as_ref().map(|tz| tz.as_str()),
            Some("Asia/Tokyo")
        );
        let lakeserve = worker.extensions.get::<LakeserveOptions>().unwrap();
        assert_eq!(lakeserve.distributed.runtime_filter_max_size, 1024);
    }

    #[test]
    fn workers_apply_join_admission_overrides_and_restore_the_default() {
        let defaults = default_entries();
        let mut session = default_session_options();
        for (setting, override_sent) in [("false", true), ("true", true), ("auto", false)] {
            let key = "lakeserve.reuse.join_builds";
            session.set(key, setting).unwrap();
            let changed = changed_options(&session, &defaults);
            assert_eq!(changed.values.contains_key(key), override_sent);
            let worker = session_options(&changed.values, &changed.unset).unwrap();
            assert_eq!(
                LakeserveOptions::of(&worker)
                    .unwrap()
                    .reuse
                    .join_builds
                    .to_string(),
                setting
            );
        }
    }

    #[test]
    fn workers_run_in_the_partitions_the_query_was_planned_in() {
        let defaults = default_entries();
        let mut session = default_session_options();
        for partitions in [
            session.execution.target_partitions,
            1,
            session.execution.target_partitions * 8,
        ] {
            session.execution.target_partitions = partitions;
            let changed = changed_options(&session, &defaults);
            let worker = session_options(&changed.values, &changed.unset).unwrap();
            assert_eq!(worker.execution.target_partitions, partitions);
        }
    }

    #[test]
    fn a_dynamic_filter_kind_enabled_after_disabling_all_stays_enabled() {
        let mut session = default_session_options();
        session.set(DYNAMIC_FILTER_PUSHDOWN, "false").unwrap();
        session
            .set(
                "datafusion.optimizer.enable_topk_dynamic_filter_pushdown",
                "true",
            )
            .unwrap();
        let changes = changed_options(&session, &default_entries());
        let worker = session_options(&changes.values, &changes.unset).unwrap();
        assert!(!worker.optimizer.enable_dynamic_filter_pushdown);
        assert!(worker.optimizer.enable_topk_dynamic_filter_pushdown);
        assert!(!worker.optimizer.enable_join_dynamic_filter_pushdown);
    }

    #[test]
    fn workers_unset_the_options_a_session_has_no_value_for() {
        let mut session = default_session_options();
        session.execution.parquet.metadata_size_hint = None;
        session.execution.parquet.statistics_truncate_length = None;
        let changed = changed_options(&session, &default_entries());
        let worker = session_options(&changed.values, &changed.unset).unwrap();
        assert_eq!(worker.execution.parquet.metadata_size_hint, None);
        assert_eq!(worker.execution.parquet.statistics_truncate_length, None);
    }

    #[test]
    fn every_option_reaches_workers_as_set() {
        let mut session = default_session_options();
        for (key, value) in CLUSTERED_SESSION_DEFAULTS {
            session.set(key, value).unwrap();
        }
        let values = option_entries(&session)
            .filter_map(|entry| Some((entry.key, entry.value?)))
            .collect();
        let worker = session_options(&values, &[]).unwrap();
        let entries = |options: &ConfigOptions| {
            option_entries(options)
                .map(|entry| (entry.key, entry.value))
                .collect::<HashMap<_, _>>()
        };
        assert_eq!(entries(&worker), entries(&session));
    }
}
