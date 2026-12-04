//! The files relation of an Iceberg snapshot: its live data and delete files, read from the
//! snapshot's manifests. Every reader of a snapshot's files reads them through it (data-scan
//! planning, the streaming manifest scan, the `.files` relation, prefetch and the delete index),
//! so the same caching, pruning and concurrency serve them all.
//!
//! A read keeps many manifests in flight: an object store's latency per request hardly depends
//! on the request's size, so a snapshot of thousands of manifests is read in as many rounds of
//! that latency as the concurrency divides it into. Each manifest is decoded once, on a CPU
//! worker, into the manifest cache that all readers share, and its files are pruned as soon as
//! it arrives.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use datafusion::common::Result;
use futures::future::Either;
use futures::{Future, Stream, StreamExt, TryStreamExt, stream};

use super::snapshot_files::{CachedManifest, ManifestCache, ResolvedDataFile, ResolvedManifest};
use crate::datasource::predicate::Predicate;
use crate::io::StoreContext;
use crate::spec::{DataFile, PartitionSpec};

/// How many manifests a read of the relation keeps in flight, and the fewest that a read of
/// the manifests a scan selects keeps in flight (see [`selection_concurrency`]).
pub(crate) const MANIFEST_FETCH_CONCURRENCY: usize = 128;

/// The most manifests that a read of the manifests a scan selects keeps in flight.
pub(crate) const MAX_SELECTION_CONCURRENCY: usize = 512;

/// The bytes of manifests that a read of the manifests a scan selects keeps in flight, by their
/// listed lengths, as Spark bounds the bytes and the requests of its shuffle fetches in flight.
const SELECTION_BYTES_IN_FLIGHT: u64 = 16 << 20;

/// How many of manifests of `lengths`, by the lengths their manifest list gives, a read keeps in
/// flight: about [`SELECTION_BYTES_IN_FLIGHT`] of them, at least [`MANIFEST_FETCH_CONCURRENCY`]
/// and at most [`MAX_SELECTION_CONCURRENCY`]. Small manifests are read many at once, as each
/// waits for a request more than for its bytes; large ones fewer, as a process that opens a
/// connection for each one at once waits for them all to arrive together.
pub(crate) fn selection_concurrency(lengths: impl Iterator<Item = i64>) -> usize {
    let (count, bytes) = lengths
        .filter_map(|length| u64::try_from(length).ok().filter(|length| *length > 0))
        .fold((0u64, 0u64), |(count, bytes), length| {
            (count + 1, bytes.saturating_add(length))
        });
    if count == 0 {
        return MANIFEST_FETCH_CONCURRENCY;
    }
    let average = (bytes / count).max(1);
    usize::try_from(SELECTION_BYTES_IN_FLIGHT / average)
        .unwrap_or(usize::MAX)
        .clamp(MANIFEST_FETCH_CONCURRENCY, MAX_SELECTION_CONCURRENCY)
}

/// The fewest manifests that a partition of a plan reading the relation keeps in flight: each
/// reads its own in order, and waits on one at a time with fewer.
const PARTITION_CONCURRENCY: usize = 16;

/// The manifests that each of `partitions` partitions of a plan reading the relation keeps in
/// flight: a share of the relation's, or more where the partitions are many.
pub(crate) fn partition_concurrency(partitions: usize) -> usize {
    MANIFEST_FETCH_CONCURRENCY
        .div_ceil(partitions.max(1))
        .max(PARTITION_CONCURRENCY)
}

/// Pruning this many files of a manifest is CPU work for a decode worker; fewer are cheaper to
/// prune where they arrive.
const PRUNE_ON_WORKER: usize = 128;

/// The files of `files`, a resolved manifest of partition spec `spec`, that `predicate` may
/// match, with their data sequence numbers, in manifest order.
fn select_files(
    files: &[ResolvedDataFile],
    predicate: Option<&Predicate>,
    spec: Option<&PartitionSpec>,
) -> Vec<(Arc<DataFile>, i64)> {
    files
        .iter()
        .filter(|file| {
            // The partition values rule out many files more cheaply than the metrics.
            predicate.is_none_or(|predicate| {
                spec.is_none_or(|spec| {
                    predicate
                        .partition(spec, &file.data_file.partition)
                        .may_match()
                }) && predicate.file(&file.data_file, None).may_match()
            })
        })
        .map(|file| (Arc::clone(&file.data_file), file.sequence_number))
        .collect()
}

/// [`select_files`] of a manifest as it arrives: on a decode worker if it has many files to
/// prune, where it arrives otherwise.
pub(crate) async fn select_arriving_files<P, S>(
    files: ResolvedManifest,
    predicate: Option<P>,
    spec: Option<S>,
) -> Result<Vec<(Arc<DataFile>, i64)>>
where
    P: Deref<Target = Predicate> + Send + 'static,
    S: Deref<Target = PartitionSpec> + Send + 'static,
{
    if predicate.is_none() || files.len() < PRUNE_ON_WORKER {
        return Ok(select_files(&files, predicate.as_deref(), spec.as_deref()));
    }
    crate::io::manifest_cpu(move || Ok(select_files(&files, predicate.as_deref(), spec.as_deref())))
        .await
}

/// The live files of `manifests`, data manifests of a snapshot, that `predicate` may match, in
/// list order, with their data sequence numbers. The cache's manifests are pruned where they
/// are, one after another, as their files take no time to come by; the others are read
/// concurrently and pruned as they arrive.
pub(crate) async fn data_files(
    manifests: &[&CachedManifest],
    cache: &ManifestCache,
    store_ctx: &StoreContext,
    predicate: Option<Arc<Predicate>>,
    specs: &HashMap<i32, Arc<PartitionSpec>>,
) -> Result<Vec<(Arc<DataFile>, i64)>> {
    let mut selected = vec![Vec::new(); manifests.len()];
    let mut missing = vec![];
    for (index, manifest) in manifests.iter().enumerate() {
        match manifest.cached_files(cache).await {
            Some(files) if predicate.is_none() || files.len() < PRUNE_ON_WORKER => {
                let spec = specs.get(&manifest.entry.partition_spec_id);
                selected[index] =
                    select_files(&files, predicate.as_deref(), spec.map(AsRef::as_ref));
            }
            _ => missing.push(index),
        }
    }
    let single = missing.len() == 1;
    let concurrency = selection_concurrency(
        missing
            .iter()
            .map(|&index| manifests[index].entry.manifest_length),
    );
    let mut reads = std::pin::pin!(read_manifests(missing.len(), concurrency, false, |read| {
        let manifest = manifests[missing[read]];
        let predicate = predicate.clone();
        let spec = specs.get(&manifest.entry.partition_spec_id).cloned();
        async move {
            let files = manifest.files(cache, store_ctx, single).await?;
            select_arriving_files(files, predicate, spec).await
        }
    },));
    while let Some((read, files)) = reads.try_next().await? {
        selected[missing[read]] = files;
    }
    Ok(selected.into_iter().flatten().collect())
}

/// Reads the `count` manifests of a read of the relation, the `i`th by `read(i)`, with
/// `concurrency` of them in flight: what each read yields with its position, in the order the
/// reads finish, or in list order if `ordered`.
pub(crate) fn read_manifests<'a, T, Fut>(
    count: usize,
    concurrency: usize,
    ordered: bool,
    mut read: impl FnMut(usize) -> Fut + 'a,
) -> impl Stream<Item = Result<(usize, T)>> + 'a
where
    T: 'a,
    Fut: Future<Output = Result<T>> + 'a,
{
    let reads = stream::iter(0..count).map(move |index| {
        let read = read(index);
        async move { Ok((index, read.await?)) }
    });
    let concurrency = concurrency.max(1);
    if ordered {
        Either::Left(reads.buffered(concurrency))
    } else {
        Either::Right(reads.buffer_unordered(concurrency))
    }
}

#[cfg(test)]
mod tests {
    use super::{MANIFEST_FETCH_CONCURRENCY, MAX_SELECTION_CONCURRENCY, selection_concurrency};

    #[test]
    fn small_manifests_are_read_many_at_once_and_large_ones_fewer() {
        // Manifests of a few files each wait for their requests, not their bytes.
        assert_eq!(
            selection_concurrency([3_600; 5_000].into_iter()),
            MAX_SELECTION_CONCURRENCY
        );
        // About 16 MiB in flight: 256 manifests of 64 KiB.
        assert_eq!(selection_concurrency([64 << 10; 1_000].into_iter()), 256);
        // Never fewer than before, however large the manifests.
        assert_eq!(
            selection_concurrency([150_000; 300].into_iter()),
            MANIFEST_FETCH_CONCURRENCY
        );
        // Lengths a manifest list does not give, or gives as zero or less, count as unknown.
        assert_eq!(
            selection_concurrency([0, -1].into_iter()),
            MANIFEST_FETCH_CONCURRENCY
        );
        assert_eq!(
            selection_concurrency(std::iter::empty()),
            MANIFEST_FETCH_CONCURRENCY
        );
    }
}
