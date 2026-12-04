//! How a node divides its memory between queries and decoded metadata.

use std::time::Duration;

use lakeserve_common::config::{AppConfig, CacheType};
use lakeserve_common::error::{CommonError, CommonResult};
use lakeserve_iceberg::cache::IcebergMetadataCacheOptions;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};

use crate::config::Config;
use crate::governor::GovernorOptions;
use crate::huge_pages::HugePages;

/// Decoded Iceberg manifests take at most this share of a coordinator's memory unless configured.
const MANIFEST_SHARE: f64 = 1.0 / 16.0;
/// Decoded Parquet footers take at most this share of a node's memory unless configured.
const FOOTER_SHARE: f64 = 1.0 / 64.0;
/// Decoded Iceberg position deletes take at most this share of a node's memory unless configured.
const POSITION_DELETE_SHARE: f64 = 1.0 / 64.0;
/// Decompressed Parquet pages hold at most this share of a node's memory unless configured; they
/// take it only while queries leave it and it saves time.
const PAGE_SHARE: f64 = 1.0 / 4.0;
/// The artifacts kept for later queries hold at most this share of the server's memory unless
/// configured; like the pages, they take it only while queries leave it.
const REUSE_SHARE: f64 = 1.0 / 16.0;
/// The rows observed of scans and joins take at most this share of a coordinator's memory, and at
/// most [`HISTORY_MAX`], unless configured.
const HISTORY_SHARE: f64 = 1.0 / 256.0;
const HISTORY_MAX: f64 = (64 << 20) as f64;
/// Queries leave decoded metadata this share of the server's memory to grow into, so that it can
/// fill while queries hold all they may.
const METADATA_ROOM_SHARE: f64 = 1.0 / 64.0;
/// Allocations of at least this many bytes have mappings of their own that ask for huge pages: the
/// tables and accumulators of millions of groups, which queries reach at random.
const HUGE_PAGE_MIN_ALLOCATION: u64 = 8 << 20;
/// Under `memory.huge_pages = "auto"`, the process keeps huge pages only as `advised` does once
/// the slack that they hold passes this share of the server's memory near the budget: high enough
/// that ordinary slack keeps huge pages, low enough to give them up before the node swaps.
const HUGE_PAGE_SLACK_SHARE: f64 = 1.0 / 5.0;

/// The `memory` section of the server's configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct MemoryConfig {
    /// The share of the node's memory the server uses, for queries and decoded metadata; the OS
    /// page cache holds cached blocks in what it leaves. The node's memory is its physical
    /// memory, or its cgroup's memory limit if lower.
    #[serde(deserialize_with = "deserialize_fraction")]
    pub fraction: f64,
    /// The share of the query pool one query may always hold. A query may hold more while fewer
    /// queries run: all of the pool alone, an equal part of it beside others.
    #[serde(deserialize_with = "deserialize_fraction")]
    pub query_fraction: f64,
    /// The share of the server's memory that the results of parts of plans, kept for later
    /// queries that compute the same, may hold while queries leave it; 0 keeps none.
    #[serde(deserialize_with = "deserialize_share")]
    pub reuse_fraction: f64,
    /// The node's memory in bytes, if less than its physical memory or cgroup limit: set it when
    /// the node shares its host, so that the hard limit, past which the server cancels the query
    /// that holds the most, is below what the OS would end the process at.
    pub limit: Option<u64>,
    /// Transparent huge pages: `auto`, `always`, `advised` or `never` (see [`HugePages`]). Unset,
    /// `MIMALLOC_ALLOW_THP` decides (`0` never, otherwise always), else `auto`.
    pub huge_pages: Option<HugePages>,
    /// Allocations of at least this many bytes, and at least 2 MiB, have mappings of their own that
    /// ask for huge pages, under every `huge_pages` but `never`.
    pub huge_page_min_allocation: u64,
    /// Under `huge_pages = "auto"`: the share of the server's memory that the slack the governor
    /// measures (what the process holds beyond what it allocated) may reach near the budget
    /// before the process keeps huge pages only as `advised` does.
    #[serde(deserialize_with = "deserialize_fraction")]
    pub huge_page_slack_fraction: f64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            fraction: 0.8,
            query_fraction: 0.3,
            reuse_fraction: REUSE_SHARE,
            limit: None,
            huge_pages: None,
            huge_page_min_allocation: HUGE_PAGE_MIN_ALLOCATION,
            huge_page_slack_fraction: HUGE_PAGE_SLACK_SHARE,
        }
    }
}

/// A share in (0, 1].
fn deserialize_fraction<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let fraction = f64::deserialize(deserializer)?;
    if fraction > 0.0 && fraction <= 1.0 {
        Ok(fraction)
    } else {
        Err(D::Error::custom(format!("{fraction} is not in (0, 1]")))
    }
}

/// A share in [0, 1].
fn deserialize_share<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let share = f64::deserialize(deserializer)?;
    if (0.0..=1.0).contains(&share) {
        Ok(share)
    } else {
        Err(D::Error::custom(format!("{share} is not in [0, 1]")))
    }
}

/// What a node runs, which decides how it divides its memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeRole {
    Coordinator,
    Worker,
}

/// How a node's memory is divided.
#[derive(Debug)]
pub(crate) struct MemoryBudget {
    /// The memory the process may use.
    pub memory: usize,
    /// All the memory the server uses.
    pub server: usize,
    /// The most decoded Iceberg manifests, position deletes and Parquet footers hold. The
    /// governor counts what they hold with the memory nothing accounts for.
    pub iceberg_manifests: usize,
    pub iceberg_position_deletes: usize,
    pub parquet_footers: usize,
    /// The most the rows observed of scans and joins hold, which only a coordinator keeps, to
    /// plan with; the governor counts them with decoded metadata.
    pub cardinality_history: usize,
    /// The most decompressed Parquet pages hold. They are not set aside: they fill what queries
    /// leave and give it back to them.
    pub parquet_pages: usize,
    /// The most the artifacts kept for later queries hold. They are not set aside either.
    pub reuse: usize,
    /// What queries leave decoded metadata to grow into.
    pub metadata_room: usize,
    /// The pool that queries execute in, and what one query may always hold of it.
    pub execution: usize,
    pub query_floor: usize,
    /// Transparent huge pages as configured (see [`HugePages::resolve`]), the allocations that
    /// ask for them under `advised`, and the slack past which `auto` gives them up.
    pub huge_pages: Option<HugePages>,
    pub huge_page_min_allocation: usize,
    pub huge_page_slack: usize,
}

impl MemoryBudget {
    /// The budget of a node of `memory` bytes in `role`, or of the lower limit `config` sets, with
    /// the sizes `config` sets; fails if they leave queries no memory.
    pub(crate) fn new(config: &Config, memory: u64, role: NodeRole) -> CommonResult<Self> {
        let memory = config
            .memory
            .limit
            .map_or(memory, |limit| limit.min(memory));
        let app = &config.app;
        let server = memory as f64 * config.memory.fraction;
        let sized = |size: Option<u64>, share: f64| size.map_or(server * share, |s| s as f64);
        // Workers plan no Iceberg scans, so they keep no decoded manifests.
        let iceberg_manifests = match role {
            NodeRole::Worker => 0.0,
            NodeRole::Coordinator => sized(app.iceberg.manifest_cache.size_limit, MANIFEST_SHARE),
        };
        let iceberg_position_deletes = sized(
            app.iceberg.position_delete_cache.size_limit,
            POSITION_DELETE_SHARE,
        );
        let parquet_footers = match app.parquet.file_metadata_cache.r#type {
            CacheType::None => 0.0,
            CacheType::Global | CacheType::Session => {
                sized(app.parquet.file_metadata_cache.size_limit, FOOTER_SHARE)
            }
        };
        // Workers plan nothing, so they keep no history of row counts.
        let history = &app.optimizer.history_statistics;
        let cardinality_history = match role {
            NodeRole::Coordinator if history.enabled => history
                .size_limit
                .map_or((server * HISTORY_SHARE).min(HISTORY_MAX), |s| s as f64),
            NodeRole::Coordinator | NodeRole::Worker => 0.0,
        };
        // Queries take the server's memory but the room left to decoded metadata.
        let metadata =
            iceberg_manifests + iceberg_position_deletes + parquet_footers + cardinality_history;
        let metadata_room = metadata.min(server * METADATA_ROOM_SHARE);
        let execution = server - metadata_room;
        if server - metadata < 1.0 {
            return Err(CommonError::invalid(
                "the metadata caches leave queries no memory when full: lower \
                 iceberg.manifest_cache.size_limit, iceberg.position_delete_cache.size_limit, \
                 parquet.file_metadata_cache.size_limit or optimizer.history_statistics.size_limit",
            ));
        }
        Ok(Self {
            memory: memory as usize,
            server: server as usize,
            iceberg_manifests: iceberg_manifests as usize,
            iceberg_position_deletes: iceberg_position_deletes as usize,
            parquet_footers: parquet_footers as usize,
            cardinality_history: cardinality_history as usize,
            parquet_pages: match &app.parquet.decompressed_pages {
                pages if !pages.enabled => 0,
                pages if pages.size_limit == 0 => (server * PAGE_SHARE) as usize,
                pages => (pages.size_limit as f64).min(server) as usize,
            },
            reuse: (server * config.memory.reuse_fraction) as usize,
            metadata_room: metadata_room as usize,
            execution: execution as usize,
            query_floor: (execution * config.memory.query_fraction) as usize,
            huge_pages: config.memory.huge_pages,
            huge_page_min_allocation: config.memory.huge_page_min_allocation as usize,
            huge_page_slack: (server * config.memory.huge_page_slack_fraction) as usize,
        })
    }

    /// The Iceberg metadata cache of this budget, with the bounds `config` sets.
    pub(crate) fn iceberg_cache(&self, config: &AppConfig) -> IcebergMetadataCacheOptions {
        let iceberg = &config.iceberg;
        IcebergMetadataCacheOptions {
            metadata_max_entries: iceberg.metadata_cache.max_entries,
            metadata_max_idle: Duration::from_secs(iceberg.metadata_cache.max_idle_secs),
            snapshot_max_entries: iceberg.snapshot_cache.max_entries,
            snapshot_max_idle: Duration::from_secs(iceberg.snapshot_cache.max_idle_secs),
            // A sixteenth of the manifests' share, at most 64 MiB, for the files commits wrote,
            // and as much for the frequent values that statistics files count.
            manifest_size_limit: self.iceberg_manifests as u64 - 2 * self.iceberg_written(),
            manifest_prefetch: iceberg.manifest_prefetch,
            stream_files: iceberg.stream_files,
            position_delete_size_limit: self.iceberg_position_deletes as u64,
            written_size_limit: self.iceberg_written(),
            statistics_size_limit: self.iceberg_written(),
            statistics_on_write: iceberg.statistics_on_write,
            statistics_max_column_groups: iceberg.statistics_max_column_groups,
        }
    }

    fn iceberg_written(&self) -> u64 {
        (self.iceberg_manifests as u64 / 16).min(64 << 20)
    }

    /// What ranged reads, the row groups that scans decode above all, may hold at once: a quarter
    /// of the server's memory. Past this, reads wait for others to let theirs go.
    pub(crate) fn reads(&self) -> usize {
        self.server / 4
    }

    /// The memory governor's limits. Operators that cannot spill stop an eighth short of the
    /// node's memory, at least 1 GiB, for what the allocator's count lags, what grows before the
    /// governor cancels a query and the kernel's own; light queries may still hold a quarter of
    /// that margin together.
    pub(crate) fn governor(&self) -> GovernorOptions {
        let margin = (self.memory / 8).max(1 << 30);
        GovernorOptions {
            budget: self.server,
            hard_limit: self.memory.saturating_sub(margin).max(self.server),
            metadata_room: self.metadata_room,
            light_allowance: margin / 4,
            huge_page_slack: None,
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_server_divides_its_share_of_the_memory() {
        const MIB: usize = 1 << 20;
        let mut config = crate::config::tests::load();
        config.memory.fraction = 0.5;
        let budget = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        assert_eq!(budget.server, 5120 * MIB);
        assert_eq!(budget.iceberg_manifests, 320 * MIB);
        assert_eq!(budget.iceberg_position_deletes, 80 * MIB);
        assert_eq!(budget.parquet_footers, 80 * MIB);
        assert_eq!(budget.metadata_room, 80 * MIB);
        assert_eq!(budget.execution, 5040 * MIB);
        // Workers keep no decoded Iceberg manifests.
        let worker = MemoryBudget::new(&config, 10 << 30, NodeRole::Worker).unwrap();
        assert_eq!(worker.iceberg_manifests, 0);
        // Operators that cannot spill stop an eighth short of the node's memory.
        assert_eq!(budget.governor().hard_limit, 8960 * MIB);
    }

    #[test]
    fn a_limit_below_the_node_s_memory_is_the_memory_it_divides() {
        let mut config = crate::config::tests::load();
        config.memory.limit = Some(4 << 30);
        let budget = MemoryBudget::new(&config, 10 << 30, NodeRole::Worker).unwrap();
        assert_eq!(budget.server, ((4u64 << 30) as f64 * 0.8) as usize);
        // An eighth short of 4 GiB, at least 1 GiB, is below the budget: the hard limit is the
        // budget.
        assert_eq!(budget.governor().hard_limit, budget.server);
        // A limit above the node's memory changes nothing.
        config.memory.limit = Some(64 << 30);
        let budget = MemoryBudget::new(&config, 10 << 30, NodeRole::Worker).unwrap();
        assert_eq!(budget.server, ((10u64 << 30) as f64 * 0.8) as usize);
    }

    #[test]
    fn queries_leave_decoded_metadata_room_to_grow_into_not_its_limits() {
        let mut config = crate::config::tests::load();
        let budget = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        config.app.iceberg.manifest_cache.size_limit = Some(1 << 30);
        config.app.parquet.file_metadata_cache.size_limit = Some(1 << 30);
        let larger = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        assert_eq!(larger.execution, budget.execution);
        // Small limits leave queries what the room of larger ones would take.
        config.app.iceberg.manifest_cache.size_limit = Some(1 << 20);
        config.app.iceberg.position_delete_cache.size_limit = Some(1 << 20);
        config.app.parquet.file_metadata_cache.size_limit = Some(1 << 20);
        config.app.optimizer.history_statistics.size_limit = Some(1 << 20);
        let small = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        assert_eq!(small.metadata_room, 4 << 20);
        assert_eq!(
            small.execution,
            budget.execution + budget.metadata_room - (4 << 20)
        );
    }

    #[test]
    fn only_a_coordinator_keeps_a_history_of_row_counts_within_its_share() {
        const MIB: usize = 1 << 20;
        let mut config = crate::config::tests::load();
        let coordinator = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        assert_eq!(coordinator.cardinality_history, coordinator.server / 256);
        let worker = MemoryBudget::new(&config, 10 << 30, NodeRole::Worker).unwrap();
        assert_eq!(worker.cardinality_history, 0);
        // At most 64 MiB unless configured.
        let large = MemoryBudget::new(&config, 1 << 40, NodeRole::Coordinator).unwrap();
        assert_eq!(large.cardinality_history, 64 * MIB);
        config.app.optimizer.history_statistics.size_limit = Some(128 << 20);
        let configured = MemoryBudget::new(&config, 1 << 40, NodeRole::Coordinator).unwrap();
        assert_eq!(configured.cardinality_history, 128 * MIB);
        config.app.optimizer.history_statistics.enabled = false;
        let disabled = MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).unwrap();
        assert_eq!(disabled.cardinality_history, 0);
    }

    #[test]
    fn decompressed_pages_are_kept_only_when_enabled() {
        let mut config = crate::config::tests::load();
        config.app.parquet.decompressed_pages.enabled = false;
        let disabled = MemoryBudget::new(&config, 16 << 30, NodeRole::Worker).unwrap();
        assert_eq!(disabled.parquet_pages, 0);
        config.app.parquet.decompressed_pages.enabled = true;
        let budget = MemoryBudget::new(&config, 16 << 30, NodeRole::Worker).unwrap();
        assert_eq!(budget.parquet_pages, budget.server / 4);
        config.app.parquet.decompressed_pages.size_limit = 1 << 40;
        let budget = MemoryBudget::new(&config, 16 << 30, NodeRole::Worker).unwrap();
        assert_eq!(budget.parquet_pages, budget.server);
        // They are not set aside: queries take what the pages do not hold.
        assert_eq!(budget.execution, disabled.execution);
    }

    #[test]
    fn artifacts_take_a_share_of_the_server_that_is_not_set_aside() {
        let mut config = crate::config::tests::load();
        let budget = MemoryBudget::new(&config, 16 << 30, NodeRole::Worker).unwrap();
        assert_eq!(budget.reuse, budget.server / 16);
        config.memory.reuse_fraction = 0.0;
        let none = MemoryBudget::new(&config, 16 << 30, NodeRole::Worker).unwrap();
        assert_eq!(none.reuse, 0);
        // Queries take what the artifacts do not hold.
        assert_eq!(none.execution, budget.execution);
    }

    #[test]
    fn metadata_caches_must_leave_queries_memory() {
        let mut config = crate::config::tests::load();
        config.app.iceberg.manifest_cache.size_limit = Some(16 << 30);
        assert!(MemoryBudget::new(&config, 10 << 30, NodeRole::Coordinator).is_err());
    }
}
