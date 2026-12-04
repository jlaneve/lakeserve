//! Reading a scan's file ranges in parts. Each part reads a slice of a range's rows, which its
//! access plan selects.
//!
//! A scan of few ranges reads them in parts so that a range of a few large row groups is read by
//! as many cores; the slices hold equal shares of the rows that the scan's predicate keeps, by
//! the page index. A scan below a top-N reads its ranges in parts of their own bounds: see
//! [`top_n`].

mod top_n;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::listing::{FileRange, PartitionedFile};
use datafusion::datasource::physical_plan::parquet::metadata::{
    CachedParquetMetaData, DFParquetMetadata,
};
use datafusion::datasource::physical_plan::parquet::{
    PagePruningAccessPlanFilter, ParquetAccessPlan, ParquetFileMetrics, ParquetRowSelection,
    RowGroupAccess,
};
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfig, FileScanConfigBuilder, FileSource, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use datafusion::parquet::arrow::{PARQUET_FIELD_ID_META_KEY, parquet_to_arrow_schema};
use datafusion::parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, RowGroupMetaData};
use datafusion::physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::tree_node::PlanContext;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, Distribution, ExecutionPlan, ReplaceChildrenOptions,
};
use datafusion_datasource::ScanCost;
use lakeserve_common_datafusion::scan::{
    CachedBytes, MetadataReads, ParquetScanMetadata, ScanPart, file_metadata_cache_for,
    parquet_scan, read_columns,
};

/// The most parts a file range is read in on fewer cores than this; on more, a part per core.
const MAX_READ_PARTS: usize = 8;

/// The fewest compressed bytes of row groups in a part: several pages of each column, since the
/// parts on both sides of a slice's edge decode the pages there.
const MIN_PART_BYTES: u128 = 8 << 20;

/// The fewest bytes that a scan reading through a cache fetches from its store for its remote
/// reads to overlap in more partitions: fewer take a round trip or two, which its streams
/// overlap already, while more partitions cost every operator above the scan their overhead.
const MIN_REMOTE_BYTES: u64 = 64 << 20;

/// The most files of a scan that tell whether it fetches [`MIN_REMOTE_BYTES`] of its store: see
/// [`Cached::fetches_less`].
const SAMPLED_FILES: usize = 256;

/// The parts per core that a scan is read in where its ranges are large: its partitions then
/// finish within a part of each other, rather than within a row group, which a writer without a
/// row limit (Spark's, Iceberg Java's) makes 128 MB.
const PARTS_PER_CORE: u128 = 4;

/// The largest part, in compressed bytes of the columns it reads, of a range that a process with
/// `read_room` bytes of room for ranged reads and `cores` cores reads in parts: what each core's
/// stream may hold for the part it decodes and the one it reads ahead, so that the streams of
/// every query together fit the room, as Trino reads a column chunk in pieces of at most
/// `parquet.max-buffer-size`. A stream that holds a whole row group larger than its share would
/// wait, holding it, for room for the rest; the room then lets reads past it, and memory grows
/// until queries are cancelled. At least [`MIN_PART_BYTES`]. A range is read in at most
/// [`MAX_READ_PARTS`] or one part per core (`parts_of`), so a part of a range larger than that
/// many times this bound holds more than it.
pub(crate) fn largest_part(read_room: u64, cores: usize) -> u128 {
    (u128::from(read_room) / (2 * cores.max(1) as u128)).max(MIN_PART_BYTES)
}

/// How a scan reads its file ranges in parts.
#[derive(Debug, PartialEq)]
enum Parts {
    /// Each range in this many parts, each part a partition of its own: ranges of no known cost.
    Spread(usize),
    /// Each range in the parts given for it, packed by their cost into this many partitions.
    Packed(Vec<usize>, usize),
}

/// `plan` with each Parquet scan whose output may have any number of partitions reading its ranges
/// in parts: below a top-N each in `top_n_parts` parts where that pays, otherwise if it has fewer
/// ranges than twice `cores` or ranges larger than its share of a core, as [`parts_of`] has it.
pub(crate) async fn scans_in_parts(
    runtime: &RuntimeEnv,
    plan: Arc<dyn ExecutionPlan>,
    cores: usize,
    top_n_parts: usize,
    largest_part: Option<u128>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let scans = free_scans(&plan)?;
    let mut parted: Vec<_> = futures::future::join_all(scans.into_iter().map(|scan| async {
        let parts = scan_in_parts(runtime, &scan, cores, largest_part).await?;
        Some((scan, parts))
    }))
    .await
    .into_iter()
    .flatten()
    .collect();
    for scan in top_n::top_n_scans(&plan)? {
        // The top-N's files first, then the parts of those it reads.
        let selected = scan.select_files();
        let scan = selected.as_ref().unwrap_or(&scan);
        let parts = match top_n_parts >= 2 {
            true => scan.in_parts(runtime, cores, top_n_parts).await,
            false => None,
        };
        let Some(parts) = parts.or_else(|| selected.as_ref().map(|s| Arc::clone(s.scan()))) else {
            continue;
        };
        // Replace this merge's subtree only: another consumer of the scan may rely on its
        // partitioning or apply its limit once per partition.
        let replace = |node: &Arc<dyn ExecutionPlan>, child| {
            Arc::clone(node).replace_children(
                vec![child],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
        };
        let merge = Arc::clone(&scan.merge);
        let sort = replace(merge.children()[0], parts)?;
        let result = replace(&merge, sort)?;
        parted.push((merge, result));
    }
    if parted.is_empty() {
        return Ok(plan);
    }
    plan.transform_down(|node| {
        let Some(index) = parted.iter().position(|(scan, _)| Arc::ptr_eq(scan, &node)) else {
            return Ok(Transformed::no(node));
        };
        Ok(Transformed::yes(parted.swap_remove(index).1))
    })
    .map(|t| t.data)
}

/// The Parquet scans of `plan` whose output may have any number of partitions.
///
/// A stage's output may have any number of partitions, since writers hash it and tasks stream it
/// whole. So may an input that a node takes in any distribution, if the node's own output may
/// or the node repartitions it, but not a collected join's build side or the inputs of a
/// partitioned join. Nor may the input of a node that keeps at most a number of rows, such as a
/// join that took a limit: it keeps that many of each partition, and the limit above it that
/// would have kept them of all was removed when it had one partition.
pub(crate) fn free_scans(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<Arc<dyn ExecutionPlan>>> {
    let mut scans = vec![];
    // A node's data is whether its output may have any number of partitions.
    let mut root = PlanContext::<bool>::new_default(Arc::clone(plan));
    root.data = true;
    root.transform_down(|mut node| {
        if parquet_scan(&node.plan).is_some() {
            if node.data {
                scans.push(Arc::clone(&node.plan));
            }
            return Ok(Transformed::no(node));
        }
        let repartitions = node.plan.downcast_ref::<RepartitionExec>().is_some()
            || node.plan.downcast_ref::<CoalescePartitionsExec>().is_some()
            || node
                .plan
                .downcast_ref::<SortPreservingMergeExec>()
                .is_some();
        let required = node.plan.input_distribution_requirements();
        for (index, child) in node.children.iter_mut().enumerate() {
            let any = matches!(
                required.child_distribution(index),
                Some(Distribution::UnspecifiedDistribution)
            );
            child.data = any && (repartitions || (node.data && node.plan.fetch().is_none()));
        }
        Ok(Transformed::no(node))
    })?;
    Ok(scans)
}

/// Overlap remote reads of existing row-group ranges, or whole files, in an idle local reader.
/// The number of hash, sort, aggregate and explicitly distributed partitions is unchanged. With
/// `cached`, the scans read through a cache, which reads what it holds from local disk: only
/// those that fetch at least [`MIN_REMOTE_BYTES`] of what they read from their store are read in
/// more partitions.
pub(super) fn overlap_remote_reads(
    plan: Arc<dyn ExecutionPlan>,
    cores: usize,
    available: usize,
    cached: Option<Cached<'_>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    // Only automatic, read-only local queries call this. A scan may change its
    // partition count only where its parent accepts an unspecified distribution.
    let free = free_scans(&plan)?;
    let mut remaining = available / 8;
    plan.transform_down(|node| {
        if !free.iter().any(|s| Arc::ptr_eq(s, &node)) {
            return Ok(Transformed::no(node));
        }
        let Some((config, _)) = parquet_scan(&node) else {
            return Ok(Transformed::no(node));
        };
        if cached
            .as_ref()
            .is_some_and(|cached| cached.fetches_less(config, MIN_REMOTE_BYTES))
        {
            return Ok(Transformed::no(node));
        }
        let Some(groups) = remote_read_groups(config, cores, &mut remaining) else {
            return Ok(Transformed::no(node));
        };
        let config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(groups)
            .build();
        Ok(Transformed::yes(DataSourceExec::from_data_source(config)))
    })
    .map(|change| change.data)
}

/// A cache that scans read through, and the runtime of their stores.
pub(super) struct Cached<'a> {
    pub(super) runtime: &'a RuntimeEnv,
    pub(super) bytes: &'a CachedBytes,
}

impl Cached<'_> {
    /// Whether `config`'s scan fetches fewer than `least` bytes from its store: of the chunks of
    /// the columns it reads of the row groups in its ranges, by the footers that planning cached,
    /// those that the cache does not hold. A file whose footer is not cached counts as not held.
    ///
    /// A scan of more than [`SAMPLED_FILES`] files is told by an evenly spread sample of that
    /// many, each standing for its share of the scan's files, as Oracle's dynamic sampling and
    /// PostgreSQL's `ANALYZE` estimate from a bounded sample rather than from every block: asking
    /// the cache about every file costs a scan of many files more than the rest of its planning.
    /// The sample is the same for the same files, and the answer chooses partitions, not rows.
    fn fetches_less(&self, config: &FileScanConfig, least: u64) -> bool {
        let Ok(store) = self.runtime.object_store(&config.object_store_url) else {
            return false;
        };
        let footers =
            file_metadata_cache_for(&self.runtime.cache_manager, &config.object_store_url);
        let columns = read_columns(config);
        let fetched = |file: &PartitionedFile| {
            let footer = footers
                .get(&file.object_meta.location)
                .filter(|entry| entry.is_valid_for(&file.object_meta))
                .and_then(|entry| {
                    let footer = entry
                        .file_metadata
                        .as_any()
                        .downcast_ref::<CachedParquetMetaData>()?;
                    Some(Arc::clone(footer.parquet_metadata()))
                });
            let Some(footer) = footer else {
                return read_cost(file);
            };
            let ranges = chunk_ranges(&footer, file.range.as_ref(), columns.as_deref());
            let read = ranges
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u64>();
            read.saturating_sub((self.bytes)(&store, &file.object_meta.location, &ranges))
        };
        let files: Vec<&PartitionedFile> = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .collect();
        let sampled = files.len().min(SAMPLED_FILES);
        // The bytes the scan fetches, as far as the files of the sample tell: each stands for
        // `files / sampled` of the scan's files. More of the sample only adds to them.
        let estimate = |bytes: u64| {
            u64::try_from(u128::from(bytes) * files.len() as u128 / sampled.max(1) as u128)
                .unwrap_or(u64::MAX)
        };
        let mut bytes = 0u64;
        for n in 0..sampled {
            bytes = bytes.saturating_add(fetched(files[n * files.len() / sampled]));
            if estimate(bytes) >= least {
                return false;
            }
        }
        true
    }
}

/// The byte ranges of the chunks of the top-level `columns` (all, if `None`) of the row groups of
/// `footer` that start in `range`, as a scan of the range reads them.
fn chunk_ranges(
    footer: &ParquetMetaData,
    range: Option<&FileRange>,
    columns: Option<&[String]>,
) -> Vec<Range<u64>> {
    let schema = footer.file_metadata().schema_descr();
    let leaves: Vec<usize> = (0..schema.num_columns())
        .filter(|&leaf| {
            let column = schema.column(leaf);
            let root = column.path().parts()[0].as_str();
            columns.is_none_or(|columns| columns.iter().any(|column| column == root))
        })
        .collect();
    footer
        .row_groups()
        .iter()
        .filter(|group| {
            let start = group
                .columns()
                .iter()
                .map(|chunk| chunk.byte_range().0)
                .min();
            range.is_none_or(|range| {
                start.is_some_and(|start| {
                    i64::try_from(start)
                        .is_ok_and(|start| (range.start..range.end).contains(&start))
                })
            })
        })
        .flat_map(|group| {
            leaves.iter().map(|&leaf| {
                let (start, length) = group.column(leaf).byte_range();
                start..start + length
            })
        })
        .collect()
}

fn remote_read_groups(
    config: &FileScanConfig,
    cores: usize,
    remaining: &mut usize,
) -> Option<Vec<FileGroup>> {
    if !config.object_store_url.as_str().starts_with("s3://")
        || !reads_in_any_order(config)
        || config.file_groups.len() > cores
        || config.file_groups.iter().any(chosen)
    {
        return None;
    }
    let mut groups = Vec::with_capacity(config.file_groups.len().saturating_mul(2));
    let mut added_working_set = 0usize;
    for group in &config.file_groups {
        let files = group.files();
        let mut cost = 0u64;
        let mut largest = 0u64;
        for file in files {
            let read = read_cost(file);
            cost = cost.saturating_add(read);
            largest = largest.max(read);
        }
        if files.len() < 2 || u128::from(cost) < 2 * MIN_PART_BYTES {
            groups.push(group.clone());
            continue;
        }
        // Planning balances row groups by projected size. Preserve the ranges and
        // their attached pruning information, and start the second half independently.
        let mut prefix = 0u64;
        let split = files
            .iter()
            .take(files.len() - 1)
            .position(|file| {
                prefix = prefix.saturating_add(read_cost(file));
                prefix >= cost / 2
            })
            .map_or(files.len() - 1, |index| index + 1);
        let (a, b) = files.split_at(split);
        groups.push(FileGroup::new(a.to_vec()));
        groups.push(FileGroup::new(b.to_vec()));
        added_working_set = added_working_set.saturating_add(usize::try_from(largest).ok()?);
    }
    // Leave room for decompression and the operators consuming this scan.
    if groups.len() <= config.file_groups.len() || added_working_set > *remaining {
        return None;
    }
    *remaining -= added_working_set;
    Some(groups)
}

/// The bytes a scan reads of `file`: its planned cost, or else its range's or the whole file's
/// bytes, as a scan balanced by its files as it runs leaves them whole.
fn read_cost(file: &PartitionedFile) -> u64 {
    file.extensions
        .get::<ScanCost>()
        .map_or_else(|| file.effective_size(), |cost| cost.0)
}

/// How many parts each file range of a scan with file `groups` is read in on `cores` cores: enough
/// for two per core, at most [`MAX_READ_PARTS`] or one per core, as the scan may rule out most of
/// a range. `None` if the scan reads its ranges as planned:
/// it has at least twice `cores` of them, or a file that chooses its rows already.
fn part_count(groups: &[FileGroup], cores: usize) -> Option<usize> {
    let files: Vec<&PartitionedFile> = groups.iter().flat_map(FileGroup::iter).collect();
    // Some ranges hold no row group's first page and read nothing: twice the cores in parts.
    let wanted = 2 * cores;
    if files.is_empty() || files.len() >= wanted || groups.iter().any(chosen) {
        return None;
    }
    // Row-group planning has already balanced these groups by compressed bytes
    // of the columns the scan reads. With a group per core and no large read,
    // splitting by the size of all columns only repeats opens and Bloom probes.
    if groups.iter().filter(|group| !group.is_empty()).count() >= cores
        && files.iter().all(|file| {
            file.extensions.contains::<ParquetScanMetadata>()
                && file
                    .extensions
                    .get::<ScanCost>()
                    .is_some_and(|cost| u128::from(cost.0) <= MIN_PART_BYTES)
        })
    {
        return None;
    }
    Some(wanted.div_ceil(files.len()).min(MAX_READ_PARTS.max(cores)))
}

/// How a scan with file `groups` on `cores` cores reads its ranges in parts. A scan of few
/// ranges, as [`part_count`] has it, is read in parts of [`PARTS_PER_CORE`] a core in all, as many
/// of each range as it holds of the scan's cost, in a partition a core; a scan of fewer ranges
/// than [`PARTS_PER_CORE`] a core in the partitions it has, where a range holds more than such a
/// part and [`MIN_PART_BYTES`]. A range larger than `largest_part` ([`largest_part`]) is read in
/// enough parts that none is larger, in any scan, but in at most [`MAX_READ_PARTS`] or one per
/// core, so that a part of a very large range may still be larger. `None` if the scan reads its
/// ranges as planned: with as many ranges and none too large, its partitions already finish
/// within a range of each other, and each part's edges would decode a page of each column again.
fn parts_of(groups: &[FileGroup], cores: usize, largest_part: Option<u128>) -> Option<Parts> {
    let costs = groups
        .iter()
        .flat_map(FileGroup::iter)
        .map(|file| {
            file.extensions
                .get::<ScanCost>()
                .map(|cost| u128::from(cost.0))
        })
        .collect::<Option<Vec<_>>>();
    if let Some(count) = part_count(groups, cores) {
        return Some(match costs {
            Some(costs) => {
                let counts = within(shares(&costs, cores, 1), &costs, cores, largest_part);
                Parts::Packed(counts, groups.len().max(cores))
            }
            None => Parts::Spread(count),
        });
    }
    if groups.iter().any(chosen) {
        return None;
    }
    let costs = costs?;
    let counts = match costs.len() as u128 >= PARTS_PER_CORE * cores.max(1) as u128 {
        true => vec![1; costs.len()],
        false => shares(&costs, cores, MIN_PART_BYTES),
    };
    let counts = within(counts, &costs, cores, largest_part);
    counts
        .iter()
        .any(|&count| count > 1)
        .then_some(Parts::Packed(counts, groups.len()))
}

/// `counts` parts of the ranges of `costs`, raised where a part would hold more than
/// `largest_part`, to at most [`MAX_READ_PARTS`] or one per core.
fn within(
    counts: Vec<usize>,
    costs: &[u128],
    cores: usize,
    largest_part: Option<u128>,
) -> Vec<usize> {
    let Some(largest) = largest_part.filter(|&largest| largest > 0) else {
        return counts;
    };
    let most = MAX_READ_PARTS.max(cores);
    counts
        .into_iter()
        .zip(costs)
        .map(|(count, cost)| count.max((cost.div_ceil(largest) as usize).min(most)))
        .collect()
}

/// How many parts each range of `costs` is read in on `cores` cores: enough that none holds more
/// than the scan's cost over [`PARTS_PER_CORE`] parts a core, unless it would hold less than
/// `least`, and at most [`MAX_READ_PARTS`] or one per core.
fn shares(costs: &[u128], cores: usize, least: u128) -> Vec<usize> {
    let cores = cores.max(1);
    let least = least.max(1);
    let part = (costs.iter().sum::<u128>() / (PARTS_PER_CORE * cores as u128)).max(least);
    let most = MAX_READ_PARTS.max(cores) as u128;
    costs
        .iter()
        .map(|cost| cost.div_ceil(part).min(cost / least).clamp(1, most) as usize)
        .collect()
}

/// `parts`, each with its weight, in `partitions` file groups: the heaviest first, each in the
/// group that weighs least so far, as row-group planning packs ranges. Groups left empty are left
/// out.
fn packed(mut parts: Vec<(u128, PartitionedFile)>, partitions: usize) -> Vec<FileGroup> {
    parts.sort_by_key(|(weight, _)| Reverse(*weight));
    let mut groups = vec![vec![]; partitions.max(1)];
    let mut loads: BinaryHeap<_> = (0..groups.len()).map(|index| Reverse((0, index))).collect();
    for (weight, part) in parts {
        let Some(Reverse((load, index))) = loads.pop() else {
            break;
        };
        groups[index].push(part);
        loads.push(Reverse((load + weight, index)));
    }
    groups
        .into_iter()
        .filter(|group| !group.is_empty())
        .map(FileGroup::new)
        .collect()
}

/// Whether a file of `group` chooses its rows already.
fn chosen(group: &FileGroup) -> bool {
    group.iter().any(|file| {
        file.extensions.get::<ParquetAccessPlan>().is_some()
            || file.extensions.get::<ParquetRowSelection>().is_some()
    })
}

/// Whether the scan of `config` promises neither an order nor a partitioning, which its file
/// groups would have to keep, and applies no limit, which each part would apply on its own.
fn reads_in_any_order(config: &FileScanConfig) -> bool {
    !config.preserve_order
        && config.output_ordering.is_empty()
        && config.output_partitioning.is_none()
        && config.limit.is_none()
}

/// `scan` reading each of its file ranges in parts, in file groups as [`parts_of`] has them. `None`
/// if it reads them as planned, or if a footer cannot be read, which leaves the error to the scan.
async fn scan_in_parts(
    runtime: &RuntimeEnv,
    scan: &Arc<dyn ExecutionPlan>,
    cores: usize,
    largest_part: Option<u128>,
) -> Option<Arc<dyn ExecutionPlan>> {
    let (config, source) = parquet_scan(scan)?;
    if !reads_in_any_order(config) {
        return None;
    }
    let parts = parts_of(&config.file_groups, cores, largest_part)?;
    let files: Vec<&PartitionedFile> = config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .collect();
    let ranges = files.len();
    let (footers, of_file) = match footers(runtime, config, &files).await {
        Ok(footers) => footers,
        Err(e) => {
            log::debug!("cannot read a scan in parts: {e}");
            return None;
        }
    };
    let pages = page_filter(config, source);
    let pruned = pages.is_some() && files_prune_as_planned(config, source, &footers);
    let file_schema = Arc::clone(config.file_schema());
    let layouts = page_layouts(pages, file_schema, read_columns(config), &footers, cores)
        .await
        .ok()?;
    let mut planned: Vec<(&PartitionedFile, usize, ParquetAccessPlan)> = files
        .into_iter()
        .zip(of_file)
        .enumerate()
        .flat_map(|(index, (file, object))| {
            let layout = &layouts[object];
            let count = match &parts {
                Parts::Spread(count) => *count,
                Parts::Packed(counts, _) => counts[index],
            };
            part_plans(
                footers[object].row_groups(),
                file.range.as_ref(),
                count,
                &layout.kept,
                &layout.starts,
                pruned,
            )
            .into_iter()
            .map(move |plan| (file, index, plan))
        })
        .collect();
    let mut builder = FileScanConfigBuilder::from(config.clone());
    if pruned {
        // Parts that read no row are left out, but for one if all would be.
        let first = planned.remove(0);
        planned.retain(|(_, _, plan)| plan.row_group_index_iter().next().is_some());
        if planned.is_empty() || first.2.row_group_index_iter().next().is_some() {
            planned.insert(0, first);
        }
        // The parts' plans hold only the pages the files keep: they do not prune them again.
        builder = builder.with_source(Arc::new(source.clone().with_enable_page_index(false)));
    }
    // Each part says which it is of those of its range, which follow one another: the parts of
    // a range read all of what the scan keeps of it, and a scan with all of them reads the range.
    let mut places = Vec::with_capacity(planned.len());
    while places.len() < planned.len() {
        let file = planned[places.len()].0;
        let rest = &planned[places.len()..];
        let of = rest
            .iter()
            .take_while(|part| std::ptr::eq(part.0, file))
            .count();
        places.extend((0..of).map(|index| ScanPart { index, of }));
    }
    let parts_in_place = planned
        .into_iter()
        .zip(places)
        .map(|((file, index, plan), place)| {
            (
                index,
                file.clone().with_extension(plan).with_extension(place),
            )
        });
    let groups = match parts {
        Parts::Spread(_) => parts_in_place
            .map(|(_, part)| FileGroup::new(vec![part]))
            .collect(),
        Parts::Packed(_, partitions) => {
            // Each part weighs its share of its range's cost.
            let mut parts_of_range = vec![0u128; ranges];
            let parts: Vec<(usize, PartitionedFile)> = parts_in_place.collect();
            for (index, _) in &parts {
                parts_of_range[*index] += 1;
            }
            let weighed = parts
                .into_iter()
                .map(|(index, part)| {
                    let cost = part
                        .extensions
                        .get::<ScanCost>()
                        .map_or(1, |cost| u128::from(cost.0));
                    (cost / parts_of_range[index], part)
                })
                .collect();
            packed(weighed, partitions)
        }
    };
    Some(DataSourceExec::from_data_source(
        builder.with_file_groups(groups).build(),
    ))
}

/// Whether each of `footers`, of the files of `config`'s scan, prunes when it opens the pages
/// that its predicate rules out by the page index as [`kept_rows`] does by the scan's schema: the
/// predicate has no dynamic filter, which only an opening file sees, and each file column it
/// reads is the field of the same place, name and field ID in every file as in the scan's file
/// schema, of the same type but for the encoding of strings and binaries. Both then evaluate
/// the same predicate on the same column's page index.
fn files_prune_as_planned(
    config: &FileScanConfig,
    source: &ParquetSource,
    footers: &[Arc<ParquetMetaData>],
) -> bool {
    let Some(predicate) = source.filter() else {
        return false;
    };
    let dynamic =
        predicate.exists(|expr| Ok(expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some()));
    if !matches!(dynamic, Ok(false)) {
        return false;
    }
    let schema = config.file_schema();
    let columns: Vec<usize> = collect_columns(&predicate)
        .iter()
        .filter_map(|column| schema.index_of(column.name()).ok())
        .collect();
    footers.iter().all(|footer| {
        let metadata = footer.file_metadata();
        let Ok(file) =
            parquet_to_arrow_schema(metadata.schema_descr(), metadata.key_value_metadata())
        else {
            return false;
        };
        columns.iter().all(|&index| {
            let field = schema.field(index);
            file.fields().get(index).is_some_and(|read| {
                read.name() == field.name()
                    && plain(read.data_type()) == plain(field.data_type())
                    && read.metadata().get(PARQUET_FIELD_ID_META_KEY)
                        == field.metadata().get(PARQUET_FIELD_ID_META_KEY)
            })
        })
    })
}

/// `data_type` with its strings and binaries in their plain encoding.
fn plain(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Utf8View | DataType::LargeUtf8 => &DataType::Utf8,
        DataType::BinaryView | DataType::LargeBinary => &DataType::Binary,
        other => other,
    }
}

/// The footers of the objects of `files` of `config`'s scan, and the index among them of each
/// file's, read as the scan reads them: through the metadata cache, and with the page index,
/// which then every part that selects rows finds there.
async fn footers(
    runtime: &RuntimeEnv,
    config: &FileScanConfig,
    files: &[&PartitionedFile],
) -> Result<(Vec<Arc<ParquetMetaData>>, Vec<usize>)> {
    // Reads of metadata that the cache does not hold are probes, kept apart from data.
    let store = MetadataReads::new(runtime.object_store(&config.object_store_url)?);
    // Keyed by the store, and none for a store of a read with storage credentials of its own.
    let cache = file_metadata_cache_for(&runtime.cache_manager, &config.object_store_url);
    // Row-group planning can put many ranges of one object in different partitions.
    // A completed metadata cache entry is shared, but concurrent misses would each
    // load and decode its page index. Fetch it once for this set of ranges.
    let mut objects = HashMap::new();
    let mut unique = Vec::new();
    let mut indices = Vec::with_capacity(files.len());
    for &file in files {
        let meta = &file.object_meta;
        let key = (
            &meta.location,
            meta.size,
            meta.last_modified,
            &meta.e_tag,
            &meta.version,
        );
        let index = objects.entry(key).or_insert_with(|| {
            let index = unique.len();
            unique.push(file);
            index
        });
        indices.push(*index);
    }
    let footers = futures::future::try_join_all(unique.into_iter().map(|file| {
        let (store, cache) = (&store, &cache);
        async move {
            DFParquetMetadata::new(store, &file.object_meta)
                .with_metadata_size_hint(file.metadata_size_hint)
                .with_file_metadata_cache(Some(Arc::clone(cache)))
                .with_page_index_policy(Some(PageIndexPolicy::Optional))
                .fetch_metadata()
                .await
        }
    }))
    .await?;
    Ok((footers, indices))
}

/// `plan` of each of `items`, in order, computed by up to `cores` tasks of the runtime: planning
/// parts reads every file's page index, which one task takes long over the many files of a scan.
async fn plan_each<T: Send + 'static, R: Send + 'static>(
    items: Vec<T>,
    cores: usize,
    plan: impl Fn(&T) -> R + Send + Sync + 'static,
) -> Result<Vec<R>> {
    let count = items.len();
    let per_task = count.div_ceil(cores.max(1)).max(1);
    let plan = Arc::new(plan);
    let mut items = items.into_iter();
    let mut tasks = vec![];
    loop {
        let chunk: Vec<T> = items.by_ref().take(per_task).collect();
        if chunk.is_empty() {
            break;
        }
        let plan = Arc::clone(&plan);
        tasks.push(SpawnedTask::spawn(async move {
            chunk.iter().map(|item| plan(item)).collect::<Vec<_>>()
        }));
    }
    let mut planned = Vec::with_capacity(count);
    for task in tasks {
        planned.extend(
            task.join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?,
        );
    }
    Ok(planned)
}

/// What a scan keeps of the rows of a file and where the pages of its widest read column start,
/// which the parts of every range of the file share.
struct PageLayout {
    /// See [`kept_rows`].
    kept: Vec<Option<RowSelection>>,
    /// See [`page_starts`].
    starts: Vec<Option<Vec<u128>>>,
}

/// The [`PageLayout`] of each of `footers`, for a scan of files of `file_schema` that reads
/// `columns` and keeps the rows of its `pages` filter, planned on up to `cores` tasks.
async fn page_layouts(
    pages: Option<PagePruningAccessPlanFilter>,
    file_schema: SchemaRef,
    columns: Option<Vec<String>>,
    footers: &[Arc<ParquetMetaData>],
    cores: usize,
) -> Result<Vec<PageLayout>> {
    plan_each(footers.to_vec(), cores, move |footer| PageLayout {
        kept: kept_rows(pages.as_ref(), &file_schema, footer),
        starts: page_starts(footer, columns.as_deref()),
    })
    .await
}

/// The filter of the pages of `config`'s files that the predicate of its `source` keeps.
fn page_filter(
    config: &FileScanConfig,
    source: &ParquetSource,
) -> Option<PagePruningAccessPlanFilter> {
    source.filter().map(|predicate| {
        PagePruningAccessPlanFilter::new(&predicate, Arc::clone(config.file_schema()))
    })
}

/// The rows of each row group of a file with metadata `footer` that the scan's predicate keeps,
/// as its `pages` filter finds them from the page index over the scan's `file_schema`; `None`
/// for one it keeps whole.
///
/// Unless the files prune their pages as planned (see [`files_prune_as_planned`]), this is an
/// estimate that only places the parts' edges: each part prunes its pages again when it opens
/// the file, by the file's own schema.
fn kept_rows(
    pages: Option<&PagePruningAccessPlanFilter>,
    file_schema: &SchemaRef,
    footer: &ParquetMetaData,
) -> Vec<Option<RowSelection>> {
    let groups = footer.num_row_groups();
    let Some(pages) = pages else {
        return vec![None; groups];
    };
    let metrics = ParquetFileMetrics::new(0, "parts", &ExecutionPlanMetricsSet::new());
    let plan = pages.prune_plan_with_page_index(
        ParquetAccessPlan::new_all(groups),
        file_schema,
        footer.file_metadata().schema_descr(),
        footer,
        &metrics,
    );
    plan.inner()
        .iter()
        .map(|access| match access {
            RowGroupAccess::Scan => None,
            RowGroupAccess::Skip => Some(RowSelection::from(vec![])),
            RowGroupAccess::Selection(selection) => Some(selection.clone()),
        })
        .collect()
}

/// The access plans of the parts of what `range` reads of a file with row groups `groups`, of
/// which the scan keeps `kept` rows (see [`kept_rows`]) and its widest column starts pages at the
/// rows `pages` (see [`page_starts`]); parts that would read nothing are left out.
///
/// Of the rows of the row groups whose first page is in the range, in order, up to `parts` parts
/// read the slices of [`part_slices`]: the kept rows, and in one part the rows before and after
/// them, which it prunes when it opens the file. Without an offset index on every column chunk, with which a
/// reader reads some rows of a row group cheaply, one part reads the range whole. If the files
/// prune their pages as `kept` does (`pruned`), the parts read the kept rows only, and none the
/// others.
fn part_plans(
    groups: &[RowGroupMetaData],
    range: Option<&FileRange>,
    parts: usize,
    kept: &[Option<RowSelection>],
    pages: &[Option<Vec<u128>>],
    pruned: bool,
) -> Vec<ParquetAccessPlan> {
    let plans = plans_of_slices(groups, range, parts, kept, pages, pruned);
    if !pruned {
        return plans;
    }
    plans
        .into_iter()
        .map(|plan| {
            let accesses = plan
                .into_inner()
                .into_iter()
                .zip(kept)
                .map(|(access, kept)| of_kept(access, kept.as_ref()))
                .collect();
            ParquetAccessPlan::new(accesses)
        })
        .collect()
}

/// What `access` reads of a row group of which the scan keeps `kept` rows (all if `None`).
fn of_kept(access: RowGroupAccess, kept: Option<&RowSelection>) -> RowGroupAccess {
    let Some(kept) = kept else {
        return access;
    };
    let selection = match access {
        RowGroupAccess::Skip => return RowGroupAccess::Skip,
        RowGroupAccess::Scan => kept.clone(),
        RowGroupAccess::Selection(selection) if kept.selects_any() => selection.intersection(kept),
        RowGroupAccess::Selection(_) => return RowGroupAccess::Skip,
    };
    if selection.selects_any() {
        RowGroupAccess::Selection(selection)
    } else {
        RowGroupAccess::Skip
    }
}

/// The access plans of the parts of [`part_plans`], before they take only the kept rows.
fn plans_of_slices(
    groups: &[RowGroupMetaData],
    range: Option<&FileRange>,
    parts: usize,
    kept: &[Option<RowSelection>],
    pages: &[Option<Vec<u128>>],
    pruned: bool,
) -> Vec<ParquetAccessPlan> {
    let read = row_groups_in(groups, range);
    let rows = |index: usize| u128::try_from(groups[index].num_rows()).unwrap_or(0);
    let total: u128 = read.iter().map(|&index| rows(index)).sum();
    if !has_offset_indexes(groups, &read) || total == 0 {
        let mut plan = vec![RowGroupAccess::Skip; groups.len()];
        for &index in &read {
            plan[index] = RowGroupAccess::Scan;
        }
        return vec![ParquetAccessPlan::new(plan)];
    }
    part_slices(groups, &read, parts, kept, pages, !pruned)
        .into_iter()
        .map(|slices| {
            let mut plan = vec![RowGroupAccess::Skip; groups.len()];
            let mut start = 0;
            for &index in &read {
                let count = rows(index);
                let within: Vec<(usize, usize)> = slices
                    .iter()
                    .filter_map(|slice| {
                        let (low, high) = (slice.start.max(start), slice.end.min(start + count));
                        (low < high).then(|| ((low - start) as usize, (high - start) as usize))
                    })
                    .collect();
                if let [(0, end)] = within[..]
                    && end as u128 == count
                {
                    plan[index] = RowGroupAccess::Scan;
                } else if !within.is_empty() {
                    plan[index] = RowGroupAccess::Selection(selection(&within, count as usize));
                }
                start += count;
            }
            ParquetAccessPlan::new(plan)
        })
        .collect()
}

/// The rows that each part reads of the rows of row groups `read` of `groups`, in order, as
/// ranges of their positions among those rows.
///
/// The `kept` rows (all of a row group that keeps `None`) are split in equal slices, as many as
/// they fill with the kept rows in [`MIN_PART_BYTES`] and at most `parts`, each from the first
/// kept row of its share to the first of the next, so that no part reads past the kept rows.
/// Edges move to the nearest row of `pages` at which the row group's widest column starts a page,
/// so that the parts on its two sides do not both decode that page. A part beyond them reads the
/// rows before the first kept row and after the last, if any and if `outside`; the parts open the
/// file and prune its pages again, by the file's own schema, so that every row is read once
/// though the estimate differs. With none kept, or one part, one part reads all the rows.
fn part_slices(
    groups: &[RowGroupMetaData],
    read: &[usize],
    parts: usize,
    kept: &[Option<RowSelection>],
    pages: &[Option<Vec<u128>>],
    outside: bool,
) -> Vec<Vec<Range<u128>>> {
    let rows = |index: usize| u128::try_from(groups[index].num_rows()).unwrap_or(0);
    let kept_in = |index: usize| match kept.get(index) {
        Some(Some(selection)) => selection.row_count() as u128,
        _ => rows(index),
    };
    let weights: Vec<u128> = read.iter().map(|&index| kept_in(index)).collect();
    let total: u128 = weights.iter().sum();
    let all: u128 = read.iter().map(|&index| rows(index)).sum();
    if total == 0 {
        let rows = 0..all;
        return vec![vec![rows]];
    }
    let bytes: u128 = read
        .iter()
        .zip(&weights)
        .map(|(&index, &weight)| {
            let size = u128::try_from(groups[index].compressed_size()).unwrap_or(0);
            size * weight / rows(index).max(1)
        })
        .sum();
    let grid = (total * MIN_PART_BYTES).div_ceil(bytes.max(1)).max(1);
    // The row, of all the rows in order, of the `nth` kept row, and the row group it is in.
    let row_of = |nth: u128| {
        let (mut start, mut before) = (0, 0);
        for (&index, &weight) in read.iter().zip(&weights) {
            if nth < before + weight {
                let within = (nth - before) as usize;
                let position = match kept.get(index) {
                    Some(Some(selection)) if weight != rows(index) => {
                        kept_position(selection, within) as u128
                    }
                    _ => within as u128,
                };
                return start + position;
            }
            start += rows(index);
            before += weight;
        }
        all
    };
    // `row` moved to the nearest start of a page of its row group's widest column.
    let on_page = |row: u128| {
        let mut start = 0;
        for &index in read {
            let count = rows(index);
            if row < start + count {
                let within = row - start;
                let Some(Some(starts)) = pages.get(index) else {
                    return row;
                };
                let nearest = starts
                    .iter()
                    .copied()
                    .chain([count])
                    .min_by_key(|&first| first.abs_diff(within))
                    .unwrap_or(within);
                return start + nearest;
            }
            start += count;
        }
        row
    };
    let (first, last) = (row_of(0), row_of(total - 1) + 1);
    if parts <= 1 {
        let rows = 0..all;
        return vec![vec![rows]];
    }
    // The part that prunes the rows outside the kept ones decodes none of them, so it takes
    // none of the cores that `parts` stand for.
    let slices = total.div_ceil(grid).clamp(1, parts as u128);
    let mut edges = vec![first];
    for slice in 1..slices {
        let edge = on_page(row_of(total * slice / slices)).clamp(first, last);
        if edge > edges[edges.len() - 1] {
            edges.push(edge);
        }
    }
    if last > edges[edges.len() - 1] {
        edges.push(last);
    }
    let mut parted: Vec<Vec<Range<u128>>> = edges
        .windows(2)
        .map(|pair| {
            let rows = pair[0]..pair[1];
            vec![rows]
        })
        .collect();
    let rest: Vec<Range<u128>> = [0..first, last..all]
        .into_iter()
        .filter(|range| outside && !range.is_empty())
        .collect();
    if !rest.is_empty() {
        parted.push(rest);
    }
    parted
}

/// For each row group of the file with metadata `footer`, the rows at which the pages of its
/// widest column of `columns` (all, if `None`) start, from its offset index; `None` for a row
/// group without one.
fn page_starts(footer: &ParquetMetaData, columns: Option<&[String]>) -> Vec<Option<Vec<u128>>> {
    let groups = footer.num_row_groups();
    let Some(page_index) = footer
        .page_index()
        .filter(|page_index| page_index.has_offset_indexes())
    else {
        return vec![None; groups];
    };
    let schema = footer.file_metadata().schema_descr();
    let read = |leaf: usize| {
        let name = schema.column(leaf).path().parts().first().cloned();
        columns.is_none_or(|columns| name.is_some_and(|name| columns.contains(&name)))
    };
    (0..groups)
        .map(|index| {
            let group = footer.row_group(index);
            let widest = (0..group.num_columns())
                .filter(|&leaf| read(leaf))
                .max_by_key(|&leaf| group.column(leaf).compressed_size())?;
            let locations = page_index.offset_index(index, widest)?.page_locations();
            Some(
                locations
                    .iter()
                    .map(|page| u128::try_from(page.first_row_index).unwrap_or(0))
                    .collect(),
            )
        })
        .collect()
}

/// The position in its row group of the `nth` row that `selection` selects.
fn kept_position(selection: &RowSelection, nth: usize) -> usize {
    let (mut position, mut selected) = (0, 0);
    for selector in selection.iter() {
        if !selector.skip {
            if nth < selected + selector.row_count {
                return position + nth - selected;
            }
            selected += selector.row_count;
        }
        position += selector.row_count;
    }
    position
}

/// The row groups of `groups` whose first page is in `range`, in order.
fn row_groups_in(groups: &[RowGroupMetaData], range: Option<&FileRange>) -> Vec<usize> {
    (0..groups.len())
        .filter(|&index| {
            groups[index].columns().first().is_some_and(|column| {
                let offset = column
                    .dictionary_page_offset()
                    .unwrap_or_else(|| column.data_page_offset());
                range.is_none_or(|range| range.contains(offset))
            })
        })
        .collect()
}

/// Whether every column chunk of the row groups `read` of `groups` has an offset index.
fn has_offset_indexes(groups: &[RowGroupMetaData], read: &[usize]) -> bool {
    read.iter().all(|&index| {
        groups[index]
            .columns()
            .iter()
            .all(|column| column.offset_index_offset().is_some())
    })
}

/// The rows of a row group of `count` rows in `ranges`, which are in order and apart.
fn selection(ranges: &[(usize, usize)], count: usize) -> RowSelection {
    let mut selectors = Vec::with_capacity(2 * ranges.len() + 1);
    let mut at = 0;
    for &(start, end) in ranges {
        if start > at {
            selectors.push(RowSelector::skip(start - at));
        }
        selectors.push(RowSelector::select(end - start));
        at = end;
    }
    if count > at {
        selectors.push(RowSelector::skip(count - at));
    }
    RowSelection::from(selectors)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests;
