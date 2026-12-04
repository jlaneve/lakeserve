//! What each physical operator allows of the process that runs it: one table, by name, that the
//! stage planner reads instead of lists of types scattered over its checks.
//!
//! Every operator a LakeServe plan may hold has an [`Entry`]. The coverage test reads the sources
//! of LakeServe and of its DataFusion fork, and fails for an operator without one, so a new
//! operator is placed by a decision rather than by whatever a check falls back to.
//!
//! An entry says:
//! - how the operator runs in a stage split between workers ([`Split`]);
//! - its [`Effects`], which keep a plan that writes or acts at once on the coordinator;
//! - whether two processes running it over the same rows return the same rows ([`Repeatable`]),
//!   which a subtree every worker runs whole must be;
//! - whether it computes (joins, aggregates, sorts, windows) rather than passing rows on.
//!
//! Operators are found by [`ExecutionPlan::name`], after any wrapper that delegates downcasts
//! to the node it wraps: many live in crates this one does not depend on, and some have names
//! other than their type's, which their entries list.

use std::collections::HashMap;
use std::sync::LazyLock;

use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::Partitioning;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use lakeserve_execution::group_limit::GroupLimitExec;
use lakeserve_physical_plan::repartition::ExplicitRepartitionExec;

use super::qualify::Effects;

/// How an operator runs in a stage whose partitions are split between workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Split {
    /// Runs each partition on its own: in a leaf or an intermediate stage.
    PerPartition,
    /// Runs each partition on its own in a leaf stage, which reads files: it deals or merges
    /// partitions, which an intermediate stage's exchanges partition by key.
    LeafPerPartition,
    /// Reads every input partitioned by its keys: in an intermediate stage, over exchanges.
    KeyPartitioned,
    /// Collects its first input whole in each partition: every worker reads that input whole
    /// and joins its share of the other.
    CollectsBuild,
    /// Hashes rows into partitions: where an intermediate stage reads an exchange.
    Exchange,
    /// A scan of files that a leaf stage splits between workers.
    FileScan,
    /// As its input distribution requirements say: in a leaf stage when its inputs are grouped
    /// by key, in an intermediate stage when it requires them partitioned by key and keeps no
    /// number of rows. Operators not otherwise classified, such as windows partitioned by key.
    ByRequirement,
}

/// Whether two processes that run an operator over the same input rows return the same rows.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Repeatable {
    Yes,
    /// It does not: the operator's entry says why.
    No,
    /// It depends on the node.
    Of(fn(&dyn ExecutionPlan) -> bool),
}

/// How an operator's split role is decided.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SplitRule {
    Is(Split),
    /// By the node's mode, such as an aggregate's or a join's.
    Of(fn(&dyn ExecutionPlan) -> Split),
}

/// What one operator allows of the process that runs it.
#[derive(Debug)]
pub(crate) struct Entry {
    /// The names the operator gives itself: its type's name first, then any other its
    /// [`ExecutionPlan::name`] returns.
    pub(crate) names: &'static [&'static str],
    pub(crate) split: SplitRule,
    pub(crate) effects: Effects,
    pub(crate) repeatable: Repeatable,
    /// Whether it computes (joins, aggregates, sorts, windows) rather than passing rows on.
    pub(crate) computes: bool,
}

impl Entry {
    const fn new(names: &'static [&'static str]) -> Self {
        Self {
            names,
            split: SplitRule::Is(Split::ByRequirement),
            effects: Effects::None,
            repeatable: Repeatable::Yes,
            computes: false,
        }
    }

    const fn split(mut self, split: Split) -> Self {
        self.split = SplitRule::Is(split);
        self
    }

    const fn split_by(mut self, split: fn(&dyn ExecutionPlan) -> Split) -> Self {
        self.split = SplitRule::Of(split);
        self
    }

    const fn effects(mut self, effects: Effects) -> Self {
        self.effects = effects;
        self
    }

    const fn not_repeatable(mut self) -> Self {
        self.repeatable = Repeatable::No;
        self
    }

    const fn repeatable_by(mut self, repeatable: fn(&dyn ExecutionPlan) -> bool) -> Self {
        self.repeatable = Repeatable::Of(repeatable);
        self
    }

    const fn computes(mut self) -> Self {
        self.computes = true;
        self
    }

    /// How `plan`, a node of this operator, runs in a split stage.
    pub(crate) fn split_of(&self, plan: &dyn ExecutionPlan) -> Split {
        match self.split {
            SplitRule::Is(split) => split,
            SplitRule::Of(split) => split(plan),
        }
    }

    /// Whether two processes running `plan`, a node of this operator, over the same rows
    /// return the same rows.
    pub(crate) fn repeatable_of(&self, plan: &dyn ExecutionPlan) -> bool {
        match self.repeatable {
            Repeatable::Yes => true,
            Repeatable::No => false,
            Repeatable::Of(repeatable) => repeatable(plan),
        }
    }
}

fn aggregate_split(plan: &dyn ExecutionPlan) -> Split {
    match plan
        .downcast_ref::<AggregateExec>()
        .map(AggregateExec::mode)
    {
        Some(AggregateMode::Partial) => Split::PerPartition,
        Some(AggregateMode::FinalPartitioned | AggregateMode::SinglePartitioned) => {
            Split::KeyPartitioned
        }
        _ => Split::ByRequirement,
    }
}

/// The aggregate functions whose result, without an ordering of their own, depends on the order
/// in which their input rows arrive.
const ORDER_DEPENDENT_AGGREGATES: [&str; 9] = [
    "any_value",
    "array_agg",
    "collect_list",
    "collect_set",
    "first_value",
    "last_value",
    "nth_value",
    "string_agg",
    "listagg",
];

/// An aggregate is repeatable unless one of its functions returns what depends on the order of
/// its input rows, as `first_value` without an ordering does.
fn aggregate_repeatable(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<AggregateExec>()
        .is_some_and(|aggregate| {
            aggregate.aggr_expr().iter().all(|expr| {
                !expr.order_bys().is_empty()
                    || !ORDER_DEPENDENT_AGGREGATES
                        .contains(&expr.fun().name().to_ascii_lowercase().as_str())
            })
        })
}

fn sort_split(plan: &dyn ExecutionPlan) -> Split {
    match plan
        .downcast_ref::<SortExec>()
        .is_some_and(SortExec::preserve_partitioning)
    {
        true => Split::PerPartition,
        false => Split::ByRequirement,
    }
}

fn hash_join_split(plan: &dyn ExecutionPlan) -> Split {
    match plan
        .downcast_ref::<HashJoinExec>()
        .map(HashJoinExec::partition_mode)
    {
        Some(PartitionMode::CollectLeft) => Split::CollectsBuild,
        Some(PartitionMode::Partitioned) => Split::KeyPartitioned,
        _ => Split::ByRequirement,
    }
}

fn repartition_split(plan: &dyn ExecutionPlan) -> Split {
    let Some(repartition) = plan.downcast_ref::<RepartitionExec>() else {
        return Split::ByRequirement;
    };
    match (repartition.partitioning(), repartition.preserve_order()) {
        (Partitioning::RoundRobinBatch(_), false) => Split::LeafPerPartition,
        (Partitioning::Hash(_, _), false) => Split::Exchange,
        _ => Split::ByRequirement,
    }
}

fn explicit_repartition_split(plan: &dyn ExecutionPlan) -> Split {
    match plan
        .downcast_ref::<ExplicitRepartitionExec>()
        .map(|r| &r.properties().partitioning)
    {
        Some(Partitioning::RoundRobinBatch(_)) => Split::LeafPerPartition,
        _ => Split::ByRequirement,
    }
}

fn data_source_split(plan: &dyn ExecutionPlan) -> Split {
    match plan
        .downcast_ref::<DataSourceExec>()
        .is_some_and(|source| source.downcast_to_file_source::<ParquetSource>().is_some())
    {
        true => Split::FileScan,
        false => Split::ByRequirement,
    }
}

fn group_limit_split(plan: &dyn ExecutionPlan) -> Split {
    match group_limit_admitted(plan) {
        true => Split::PerPartition,
        false => Split::ByRequirement,
    }
}

/// Whether a group limit's groups were admitted before it runs: it then admits the same ones in
/// every partition of every process. One that admits the groups its partitions see does so in one
/// process only, and keeps different groups in another.
fn group_limit_admitted(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<GroupLimitExec>()
        .is_some_and(|limit| !limit.admits_as_seen())
}

const fn immediate(names: &'static [&'static str]) -> Entry {
    Entry::new(names).effects(Effects::Immediate)
}

/// Every operator a LakeServe plan may hold. Keep the names sorted within each group.
pub(crate) static OPERATORS: &[Entry] = &[
    // Operators that pass rows on, partition by partition.
    Entry::new(&["CooperativeExec"]).split(Split::PerPartition),
    Entry::new(&["FilterExec"]).split(Split::PerPartition),
    Entry::new(&["LocalLimitExec"]).split(Split::PerPartition),
    Entry::new(&["ProjectionExec"]).split(Split::PerPartition),
    Entry::new(&["WindowGroupLimitExec"])
        .split(Split::PerPartition)
        .computes(),
    Entry::new(&["GroupLimitExec"])
        .split_by(group_limit_split)
        .repeatable_by(group_limit_admitted),
    // Operators that compute, split by their modes.
    Entry::new(&["AggregateExec"])
        .split_by(aggregate_split)
        .repeatable_by(aggregate_repeatable)
        .computes(),
    Entry::new(&["HashJoinExec"])
        .split_by(hash_join_split)
        .computes(),
    Entry::new(&["SortExec", "SortExec(TopK)"])
        .split_by(sort_split)
        .computes(),
    Entry::new(&["CrossJoinExec"])
        .split(Split::CollectsBuild)
        .computes(),
    Entry::new(&["NestedLoopJoinExec"])
        .split(Split::CollectsBuild)
        .computes(),
    // Operators that read or deal partitions.
    Entry::new(&["DataSourceExec"]).split_by(data_source_split),
    Entry::new(&["ExplicitRepartitionExec"]).split_by(explicit_repartition_split),
    Entry::new(&["PartitionedUnionExec"]).split(Split::KeyPartitioned),
    Entry::new(&["RepartitionExec"]).split_by(repartition_split),
    Entry::new(&["UnionExec"]).split(Split::LeafPerPartition),
    // Writers: a stage writes its share of the rows, which the coordinator commits.
    Entry::new(&["IcebergEqualityDeleteWriterExec"])
        .split(Split::PerPartition)
        .effects(Effects::Staged),
    Entry::new(&["IcebergWriterExec"])
        .split(Split::PerPartition)
        .effects(Effects::Staged),
    // Operators that act at once: the coordinator runs them.
    immediate(&["BarrierExec"]),
    immediate(&["CatalogCommandExec"]),
    immediate(&["DataSinkExec"]),
    immediate(&["FileDeleteExec"]),
    immediate(&["IcebergCommitExec"]),
    immediate(&["IcebergProcedureExec"]),
    immediate(&["LakeProcedureExec"]),
    // DataFusion's DML of in-memory tables.
    immediate(&["MemDeleteExec"]),
    immediate(&["MemUpdateExec"]),
    immediate(&["NoopSinkExec"]),
    immediate(&["RemoteCheckpointCommitExec"]),
    immediate(&["RemoteCheckpointWriteExec"]),
    // A materialized CTE's scans read the rows that its node keeps in the process that runs it:
    // the coordinator runs the plan.
    immediate(&["MaterializedCteExec"]),
    immediate(&["MaterializedCteScanExec"]),
    // Operators whose rows differ between two runs over the same rows.
    Entry::new(&["AsyncFuncExec", "async_func"])
        // Not repeatable: an asynchronous function may answer differently each time it is called.
        .not_repeatable(),
    Entry::new(&["MonotonicIdExec"])
        // Not repeatable: its ids number rows by the partitions that hold them.
        .not_repeatable(),
    Entry::new(&["PartitionedTopKExec"])
        // Not repeatable: which rows tie at its limit depends on their order.
        .not_repeatable(),
    Entry::new(&["SparkPartitionIdExec"])
        // Not repeatable: it returns the partition that holds a row.
        .not_repeatable(),
    // Not repeatable: a stream returns its rows once.
    Entry::new(&["StreamingTableExec"]).not_repeatable(),
    // Operators that compute, in no split stage but one their requirements allow.
    Entry::new(&["AsOfJoinExec"]).computes(),
    Entry::new(&["BoundedWindowAggExec"]).computes(),
    Entry::new(&["LambdaJoinFilterBoundaryExec"]).computes(),
    Entry::new(&["PartialSortExec"]).computes(),
    Entry::new(&["PiecewiseMergeJoinExec"]).computes(),
    Entry::new(&["SortMergeJoinExec"]).computes(),
    Entry::new(&["SortPreservingMergeExec"]).computes(),
    Entry::new(&["SymmetricHashJoinExec"]).computes(),
    Entry::new(&["WindowAggExec"]).computes(),
    Entry::new(&[
        "ScreenedScan",
        "RankedDistinctAggregateExec",
        "RankedDistinctScanExec",
    ])
    .computes(),
    // Other operators, placed by their requirements.
    Entry::new(&["AnalyzeExec"]),
    Entry::new(&["BufferExec"]),
    Entry::new(&["CoalesceBatchesExec"]),
    Entry::new(&["CoalesceExec"]),
    Entry::new(&["CoalescePartitionsExec"]),
    Entry::new(&["EmptyExec"]),
    Entry::new(&["ExplainExec"]),
    Entry::new(&["ForeignExecutionPlan"]),
    Entry::new(&["GlobalLimitExec"]),
    Entry::new(&["IcebergDeleteApplyExec"]),
    Entry::new(&["IcebergDiscoveryExec"]),
    Entry::new(&["IcebergManifestScanExec"]),
    Entry::new(&["IcebergMergeMetadataExec"]),
    Entry::new(&["IcebergMetadataRelationExec"]),
    Entry::new(&["IcebergMetadataScanExec"]),
    Entry::new(&["IcebergScanByDataFilesExec"]),
    Entry::new(&["InterleaveExec"]),
    Entry::new(&["LazyMemoryExec"]),
    Entry::new(&["MergeCardinalityCheckExec"]),
    Entry::new(&["OffsetBoundary"]),
    Entry::new(&["OutputRequirementExec"]),
    Entry::new(&["PlaceholderRowExec"]),
    Entry::new(&["PredicateTransferExec"]),
    Entry::new(&["ProjectionBoundaryExec"]),
    Entry::new(&["RangeExec"]),
    Entry::new(&["RecursiveQueryExec"]),
    Entry::new(&["RemoteDataSourceExec"]),
    Entry::new(&["RowFetchExec"]),
    Entry::new(&["ScalarSubqueryExec"]),
    Entry::new(&["SchemaPivotExec"]),
    Entry::new(&["SerialScalarSubqueryExec"]),
    Entry::new(&["ShowStringExec"]),
    Entry::new(&["SystemTableExec"]),
    Entry::new(&["TransferLeafExec"]),
    Entry::new(&["UnnestExec"]),
    Entry::new(&["WorkTableExec"]),
    // Operators that placement itself puts in plans, and wrappers.
    Entry::new(&["GatherExec"]),
    Entry::new(&["PlanAsRun"]),
    Entry::new(&["ReuseRowsExec"]),
    Entry::new(&["RuntimeFilterBuildExec"]),
    Entry::new(&["SharedBuildExec"]),
    // Shares a part of the plan between its copies, after placement, on the process that runs them.
    Entry::new(&["SharedSubplanExec"]),
    Entry::new(&["ShuffleReaderExec"]),
    Entry::new(&["StageInputExec"]),
    Entry::new(&["TracingExec"]),
];

/// An operator no entry names: one that only a test builds. It is placed by its requirements,
/// and is not run whole by several workers, since nothing says it would return the same rows.
static UNKNOWN: Entry = Entry::new(&[]).not_repeatable();

static BY_NAME: LazyLock<HashMap<&'static str, &'static Entry>> = LazyLock::new(|| {
    OPERATORS
        .iter()
        .flat_map(|entry| entry.names.iter().map(move |name| (*name, entry)))
        .collect()
});

/// The node `plan` stands for: a wrapper that delegates downcasts to the node it wraps is that
/// node.
fn unwrapped(mut plan: &dyn ExecutionPlan) -> &dyn ExecutionPlan {
    while let Some(inner) = plan.downcast_delegate() {
        plan = inner;
    }
    plan
}

/// The entry of `plan`'s operator.
pub(crate) fn entry(plan: &dyn ExecutionPlan) -> &'static Entry {
    BY_NAME
        .get(unwrapped(plan).name())
        .copied()
        .unwrap_or(&UNKNOWN)
}

/// How `plan` runs in a stage split between workers.
pub(crate) fn split(plan: &dyn ExecutionPlan) -> Split {
    let plan = unwrapped(plan);
    entry(plan).split_of(plan)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;

    /// The directory of `datafusion-physical-plan` in the DataFusion fork: a checkout beside
    /// this repository, which `ci/local-forks.toml` builds against, or else Cargo's checkout of
    /// the commit that Cargo.toml pins.
    fn fork_physical_plan(workspace: &Path) -> PathBuf {
        let beside = workspace.join("../datafusion/datafusion/physical-plan");
        if beside.is_dir() {
            return beside;
        }
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let output = std::process::Command::new(cargo)
            .args(["metadata", "--format-version", "1", "--locked"])
            .arg("--manifest-path")
            .arg(workspace.join("Cargo.toml"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let manifest = metadata["packages"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|package| package["name"] == "datafusion-physical-plan")
            .and_then(|package| package["manifest_path"].as_str())
            .expect("cargo metadata lists datafusion-physical-plan");
        Path::new(manifest).parent().unwrap().to_path_buf()
    }

    /// The directories whose operators a Lakeserve plan may hold: Lakeserve's crates, and the
    /// crates of the DataFusion fork that define operators.
    fn source_roots() -> Vec<PathBuf> {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fork = fork_physical_plan(&workspace).join("..");
        let mut roots = vec![workspace.join("crates")];
        for crate_dir in fs::read_dir(&fork).unwrap() {
            let crate_dir = crate_dir.unwrap().path();
            let name = crate_dir.file_name().unwrap().to_string_lossy().to_string();
            if name.starts_with("datasource")
                || ["physical-plan", "physical-optimizer", "catalog", "ffi"]
                    .contains(&name.as_str())
            {
                roots.push(crate_dir.join("src"));
            }
        }
        roots
    }

    fn is_test_path(path: &Path) -> bool {
        path.components().any(|part| {
            matches!(
                part.as_os_str().to_str(),
                Some("tests" | "test" | "benches" | "examples")
            )
        }) || path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name == "test.rs"
                    || name == "tests.rs"
                    || name.ends_with("_tests.rs")
                    || name.ends_with("_test.rs")
                    || name.starts_with("test_")
            })
    }

    /// The index after the item that starts at `start`: past its balanced braces, its `;`, or
    /// the `,` that ends a field; or at the brace that closes the block around it.
    fn item_end(text: &str, start: usize) -> usize {
        let mut depth = 0usize;
        for (offset, c) in text[start..].char_indices() {
            match c {
                ';' | ',' if depth == 0 => return start + offset + 1,
                '}' if depth == 0 => return start + offset,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return start + offset + 1;
                    }
                }
                _ => {}
            }
        }
        text.len()
    }

    /// Where the next item only tests build starts in `text`, and where its marker ends: one
    /// under a `cfg` attribute that names `test`, or a module named `tests`.
    fn next_test_item(text: &str) -> Option<(usize, usize)> {
        const MARKERS: [&str; 5] = [
            "#[cfg(test)]",
            "#[cfg(any(test",
            "#[cfg(all(test",
            "mod tests {",
            "mod test {",
        ];
        MARKERS
            .iter()
            .filter_map(|marker| {
                let at = text.find(marker)?;
                // A module's block starts at its brace; an attribute's item after the attribute.
                let after = match marker.ends_with('{') {
                    true => at + marker.len() - 1,
                    false => at + text[at..].find(']')? + 1,
                };
                Some((at, after))
            })
            .min()
    }

    /// `text` without comment lines and without the items only tests build.
    fn production(text: &str) -> String {
        let text: String = text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .map(|line| format!("{line}\n"))
            .collect();
        let mut out = String::new();
        let mut rest = text.as_str();
        while let Some((at, after)) = next_test_item(rest) {
            out.push_str(&rest[..at]);
            rest = &rest[item_end(rest, after)..];
        }
        out.push_str(rest);
        out
    }

    /// The operators that `text` implements, by type, with the names their `name()` returns.
    fn operators(text: &str, found: &mut BTreeMap<String, BTreeSet<String>>) {
        let mut rest = text;
        while let Some(at) = rest.find("ExecutionPlan for ") {
            let before = &rest[..at];
            let line_start = before.rfind('\n').map_or(0, |i| i + 1);
            let is_impl = before[line_start..].trim_start().starts_with("impl");
            let after = &rest[at + "ExecutionPlan for ".len()..];
            let ty: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let Some(open) = after.find('{') else {
                break;
            };
            let end = item_end(after, open);
            if is_impl && !ty.is_empty() {
                let body = &after[open..end];
                let mut names = BTreeSet::new();
                match body.find("fn name(&self)") {
                    Some(name_at) => {
                        let name_open = name_at + body[name_at..].find('{').unwrap();
                        let name_body = &body[name_open..item_end(body, name_open)];
                        let literals: Vec<&str> = name_body.split('"').skip(1).step_by(2).collect();
                        if literals.is_empty() || name_body.contains("static_name") {
                            names.insert(ty.clone());
                        }
                        names.extend(literals.into_iter().map(str::to_string));
                    }
                    None => {
                        names.insert(ty.clone());
                    }
                }
                found.entry(ty).or_default().extend(names);
            }
            rest = &after[end.min(after.len())..];
        }
    }

    fn visit(dir: &Path, found: &mut BTreeMap<String, BTreeSet<String>>) {
        for item in fs::read_dir(dir).unwrap() {
            let path = item.unwrap().path();
            if is_test_path(&path) {
                continue;
            }
            if path.is_dir() {
                visit(&path, found);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                operators(&production(&fs::read_to_string(&path).unwrap()), found);
            }
        }
    }

    fn source_operators() -> BTreeMap<String, BTreeSet<String>> {
        let mut found = BTreeMap::new();
        for root in source_roots() {
            visit(&root, &mut found);
        }
        found
    }

    #[test]
    fn every_operator_has_an_entry() {
        let found = source_operators();
        // The scan finds the operators it should: a broken scan would pass with none.
        for known in [
            "HashJoinExec",
            "GatherExec",
            "IcebergWriterExec",
            "DataSourceExec",
        ] {
            assert!(found.contains_key(known), "the scan misses {known}");
        }
        let missing: Vec<String> = found
            .iter()
            .flat_map(|(ty, names)| names.iter().map(move |name| (ty, name)))
            .filter(|(_, name)| !BY_NAME.contains_key(name.as_str()))
            .map(|(ty, name)| format!("{ty} (named {name})"))
            .collect();
        assert!(
            missing.is_empty(),
            "operators without an entry: {missing:?}; add a line for each to \
             crates/lakeserve-distributed/src/planner/portability.rs, deciding how it runs on \
             workers"
        );
        // An entry's first name is its type's, which its operator may not call itself.
        let named: BTreeSet<&str> = found
            .iter()
            .flat_map(|(ty, names)| names.iter().chain([ty]))
            .map(String::as_str)
            .collect();
        let stale: Vec<&str> = OPERATORS
            .iter()
            .flat_map(|entry| entry.names.iter().copied())
            .filter(|name| !named.contains(name))
            .collect();
        assert!(
            stale.is_empty(),
            "entries for operators that no longer exist: {stale:?}"
        );
    }

    #[test]
    fn every_name_has_one_entry() {
        let mut seen = BTreeSet::new();
        for name in OPERATORS.iter().flat_map(|entry| entry.names.iter()) {
            assert!(seen.insert(*name), "{name} has two entries");
        }
    }

    #[test]
    fn the_scan_reads_names_and_skips_tests() {
        let source = r#"
// impl ExecutionPlan for Commented {}
impl ExecutionPlan for Plain {
    fn execute(&self) {}
}
impl<T> ExecutionPlan for Named<T> {
    fn name(&self) -> &str {
        if self.fetch { "Named(TopK)" } else { "Named" }
    }
}
#[cfg(test)]
mod tests {
    impl ExecutionPlan for OnlyInTests {}
}
pub mod tests {
    impl ExecutionPlan for InUngatedTests {}
}
#[cfg(any(test, feature = "testing"))]
impl ExecutionPlan for UnderAnyTest {}
"#;
        let mut found = BTreeMap::new();
        operators(&production(source), &mut found);
        assert_eq!(
            found,
            BTreeMap::from([
                (
                    "Named".to_string(),
                    BTreeSet::from(["Named".into(), "Named(TopK)".into()])
                ),
                ("Plain".to_string(), BTreeSet::from(["Plain".into()])),
            ])
        );
    }
}
