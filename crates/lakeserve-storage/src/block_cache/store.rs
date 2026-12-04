//! An object store that serves range reads through the block cache.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::StreamExt;
use futures::future::{Either, try_join_all};
use futures::stream::{self, BoxStream};
use lakeserve_common_datafusion::scan::ProbeRead;
use lakeserve_memory::{Charged, Tracked};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result, UploadPart,
};

use super::completion::Partial;
use super::fetch::{FetchFor, Started};
use super::files::{BeyondEnd, Block, BlockFiles, Piece, ReadError, Reading};
use super::meta::{Object, decode_meta};
use super::pread::PiecesRead;
use super::write_through::StagedUpload;
use super::{
    BLOCK_SIZE, BlockCache, Fetch, SLICE_SIZE, TINY_READ_BYTES, Unit, keep_meta, lock, meta_key,
};

/// The slices of a block.
const BLOCK_SLICES: u64 = BLOCK_SIZE / SLICE_SIZE;

/// A read of data fetches a block whole if it would leave at most this many of its slices
/// unfetched: an eighth of a block, for which a file and a piece of each later read of the block
/// rather than up to 28 are worth fetching.
const SPARE_SLICES: u32 = 4;

/// A read of data that misses slices of a block on both sides of at most this many that it does
/// not want fetches those too, in one request rather than two: 256 KiB, a quarter of the gap
/// that [`object_store::OBJECT_STORE_COALESCE_DEFAULT`] reads over, as the cache keeps what it
/// fetches.
const GAP_SLICES: u32 = 4;

/// Serves range reads of a remote store through the block cache.
#[derive(Debug, Clone)]
pub struct BlockCacheObjectStore {
    pub(super) inner: Arc<dyn ObjectStore>,
    pub(super) cache: Arc<BlockCache>,
    /// The store's scheme and authority, so equal paths in different buckets differ.
    scope: Arc<str>,
    /// Whether reads fill the cache: write the blocks they fetch, and count as uses of those
    /// they find.
    pub(super) fill: bool,
}

/// Whether a read through the block cache fills it, as a [`GetOptions`] extension: a read that
/// skips it is served from what the cache holds and from the store, as RocksDB's reads without
/// `fill_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFill {
    Fill,
    Skip,
}

/// The units of an object that the request that learned the object fetched: `unit`s from
/// `first` on.
pub(super) struct Learned {
    unit: Unit,
    first: u64,
    bytes: Vec<Bytes>,
}

impl Learned {
    /// The bytes of unit `n` of kind `unit`, if the request fetched it.
    fn get(&self, unit: Unit, n: u64) -> Option<&Bytes> {
        (self.unit == unit && n >= self.first)
            .then(|| self.bytes.get((n - self.first) as usize))
            .flatten()
    }
}

/// What reads of data fetch of an object: see [`BlockCacheObjectStore::fills`].
#[derive(Default)]
struct Fills {
    /// The units to fetch, in the order of their bytes.
    units: Vec<(Unit, u64)>,
    /// The blocks that the slices among them complete.
    completed: Vec<u64>,
}

/// The slices of a block that the non-empty `part` of it covers, by bit.
fn slice_bits(part: &Range<usize>) -> u32 {
    let (first, last) = (
        part.start as u64 / SLICE_SIZE,
        (part.end as u64 - 1) / SLICE_SIZE,
    );
    (u32::MAX >> (31 - last)) & (u32::MAX << first)
}

/// What the read that learned an object by fetching units of kind `unit` reads through.
fn read_through(unit: Unit) -> Unit {
    match unit {
        Unit::DataSlice => Unit::Block,
        unit => unit,
    }
}

/// What a read finds of a unit.
enum Found {
    Unit(Block),
    Fetching(Fetch),
    /// Cached pieces of the other unit size that cover the read.
    Pieces(Vec<Piece>),
    Missing,
}

/// Where a range read is served from.
#[derive(Clone, Copy)]
enum Source<'a> {
    Empty,
    /// The tiny reads the cache keeps in memory, else exactly the range from the store: without a
    /// directory.
    Tiny,
    /// Cached units of the object, fetching those that are not: slices for a read of
    /// [`Unit::Slice`], and for one of [`Unit::Block`] blocks and the data slices of the blocks
    /// that it covers little of.
    Units(&'a Arc<BlockFiles>, &'a Arc<Object>, Unit),
    Store,
}

impl BlockCacheObjectStore {
    pub fn new(inner: Arc<dyn ObjectStore>, cache: Arc<BlockCache>, scope: String) -> Self {
        Self {
            inner,
            cache,
            scope: scope.into(),
            fill: true,
        }
    }

    /// This store, through the same cache, with reads that do not fill it.
    pub(crate) fn without_fill(&self) -> Self {
        Self {
            fill: false,
            ..self.clone()
        }
    }

    /// Block `id` as a read finds it, counting as a use of it if reads fill the cache.
    fn find(&self, files: &BlockFiles, id: u128) -> Option<Block> {
        files.get(id, self.fill)
    }

    /// The bytes of `ranges` of the object at `location` that the cache holds, as reads know
    /// the object: in its blocks, or in the slices of the blocks it holds in part. None of an
    /// object that reads have not learned.
    pub fn cached_bytes(&self, location: &Path, ranges: &[Range<u64>]) -> u64 {
        self.cached_bytes_of_each(location, ranges).iter().sum()
    }

    /// The bytes of each of `ranges` of the object at `location` that the cache holds, as
    /// [`Self::cached_bytes`] counts them.
    pub fn cached_bytes_of_each(&self, location: &Path, ranges: &[Range<u64>]) -> Vec<u64> {
        let none = || vec![0; ranges.len()];
        let Some(files) = &self.cache.files else {
            return none();
        };
        let Some(object) = self.cache.known(&self.location_key(location)) else {
            return none();
        };
        let holds = |unit: Unit, n: u64| {
            let id = unit.key(&object.key, n);
            files.contains(id) || files.is_held(id)
        };
        let held_of = |range: &Range<u64>| {
            if range.is_empty() {
                return 0;
            }
            let mut held = 0;
            for block in Unit::Block.of(range) {
                if holds(Unit::Block, block) {
                    held += Unit::Block.within(block, range).len() as u64;
                    continue;
                }
                let slices = Unit::DataSlice.of(range);
                let first = (block * BLOCK_SLICES).max(*slices.start());
                let last = ((block + 1) * BLOCK_SLICES - 1).min(*slices.end());
                for slice in first..=last {
                    if holds(Unit::DataSlice, slice) || holds(Unit::Slice, slice) {
                        held += Unit::DataSlice.within(slice, range).len() as u64;
                    }
                }
            }
            held
        };
        ranges.iter().map(held_of).collect()
    }

    pub(super) fn location_key(&self, location: &Path) -> String {
        format!("{}/{}", self.scope, location)
    }

    /// The key of the version of the object under `location` whose blocks reads find, if reads
    /// learned it: of its location, size and entity tag. A version the cache forgets, as it
    /// does when the store shows the object at another, is never read again.
    pub(crate) fn object_version(&self, location: &Path) -> Option<u128> {
        let object = self.cache.known(&self.location_key(location))?;
        Some(twox_hash::XxHash3_128::oneshot(object.key.as_bytes()))
    }

    /// Where `range` of `object`, if the cache knows it, is read from: with a directory, from
    /// units, of the [`unit`](Self::unit) of the read, a `probe` or not.
    fn source<'a>(
        &'a self,
        object: Option<&'a Arc<Object>>,
        range: &Range<u64>,
        probe: bool,
        fetches: Option<&HashMap<u128, Fetch>>,
    ) -> Source<'a> {
        if range.is_empty() {
            return Source::Empty;
        }
        let tiny = range.end - range.start <= TINY_READ_BYTES;
        // What planning sent of a file that this process scans is in memory.
        let planned = |object: &Object| {
            let read = (object.key.clone(), range.start, range.end);
            tiny && self.cache.tiny_reads.contains_key(&read)
        };
        match (&self.cache.files, object) {
            (Some(_), Some(object)) if planned(object) => Source::Tiny,
            (Some(files), Some(object)) => Source::Units(
                files,
                object,
                self.unit(files, object, range, probe, fetches),
            ),
            _ if tiny => Source::Tiny,
            _ => Source::Store,
        }
    }

    /// The unit that a read of `range` of `object` takes: slices for a probe that planning
    /// marked, a tiny read, or a read of up to a block's bytes that ends at the end of the
    /// object, as footers do, unless blocks or data slices cached or being fetched cover it, and
    /// else blocks, or the data slices of the blocks that it covers little of (see
    /// [`Self::fills`]).
    fn unit(
        &self,
        files: &BlockFiles,
        object: &Object,
        range: &Range<u64>,
        probe: bool,
        fetches: Option<&HashMap<u128, Fetch>>,
    ) -> Unit {
        let len = range.end - range.start;
        let small =
            probe || len <= TINY_READ_BYTES || (range.end == object.meta.size && len <= BLOCK_SIZE);
        // Whether blocks, or data slices, cached or being fetched cover the read.
        let in_data = || {
            let held = |unit: Unit, n: u64| {
                let id = unit.key(&object.key, n);
                files.contains(id)
                    || fetches.is_some_and(|fetches| fetches.contains_key(&id))
                    || lock(&self.cache.fetching).contains_key(&id)
            };
            Unit::Slice
                .of(range)
                .all(|n| held(Unit::Block, n / BLOCK_SLICES) || held(Unit::DataSlice, n))
        };
        match small && !in_data() {
            true => Unit::Slice,
            false => Unit::Block,
        }
    }

    async fn read(
        &self,
        source: Source<'_>,
        location: &Path,
        known: Option<&Arc<Object>>,
        range: Range<u64>,
        fetches: Option<&HashMap<u128, Fetch>>,
    ) -> Result<Bytes> {
        match source {
            Source::Empty => Ok(Bytes::new()),
            Source::Tiny => self.read_tiny(location, known, range).await,
            Source::Units(files, object, unit) => {
                let pieces = self
                    .pieces(files, location, object, &range, unit, None, fetches, None)
                    .await?;
                self.read_pieces(files, location, object, &range, pieces)
                    .await
            }
            Source::Store => self.inner.get_range(location, range).await,
        }
    }

    /// The object under `location` as reads know it: in memory, else by the metadata kept in
    /// `files`, which is read back.
    async fn known(&self, location: &Path, files: &Arc<BlockFiles>) -> Option<Arc<Object>> {
        let key = self.location_key(location);
        if let Some(object) = self.cache.known(&key) {
            return Some(object);
        }
        let id = meta_key(&key);
        let block = files.get(id, true)?;
        let generation = match block {
            Block::File(file) => Some(file.generation),
            Block::Fetched(_) => None,
        };
        let read = files.read_whole(block).await;
        match read.and_then(|bytes| decode_meta(location, &bytes)) {
            Some(meta) => Some(self.cache.remember(&key, &meta)),
            None => {
                // Lost or unreadable: learned again.
                if let Some(generation) = generation {
                    files.forget(id, generation);
                }
                None
            }
        }
    }

    /// The object under `location`, as reads know it, else learned from a request for the units
    /// of `range` that the read would take: the slices that a probe or a tiny read covers, and
    /// else the first block it covers, or the data slices of what it covers of that block if
    /// that is little of it. The units are kept and handed to the read.
    async fn object(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        range: &Range<u64>,
        probe: bool,
    ) -> Result<(Arc<Object>, Option<Learned>)> {
        if let Some(object) = self.known(location, files).await {
            return Ok((object, None));
        }
        let block = range.start / BLOCK_SIZE;
        let in_block = slice_bits(&Unit::Block.within(block, range));
        let unit = match probe || range.end - range.start <= TINY_READ_BYTES {
            true => Unit::Slice,
            false if BLOCK_SLICES as u32 - in_block.count_ones() <= SPARE_SLICES => Unit::Block,
            false => Unit::DataSlice,
        };
        let (first, last) = match unit {
            Unit::Slice => (*unit.of(range).start(), *unit.of(range).end()),
            Unit::Block => (block, block),
            Unit::DataSlice => {
                let first = block * BLOCK_SLICES;
                (
                    first + u64::from(in_block.trailing_zeros()),
                    first + u64::from(31 - in_block.leading_zeros()),
                )
            }
        };
        let size = unit.size();
        let options = GetOptions {
            range: Some(GetRange::Bounded(first * size..(last + 1) * size)),
            ..Default::default()
        };
        let result = self.inner.get_opts(location, options).await?;
        let meta = result.meta.clone();
        let object = self.cache.observe(&self.location_key(location), &meta);
        // A copy of its own, so that the cache does not hold the response's buffer.
        let fetched = Bytes::copy_from_slice(&result.bytes().await?);
        // Another read learned the object at another version meanwhile.
        if !object.is_version_of(&meta) {
            return Err(changed(location));
        }
        let bytes = (fetched.chunks(size as usize))
            .map(|chunk| fetched.slice_ref(chunk))
            .collect::<Vec<_>>();
        if self.fill {
            keep_meta(files, &object);
            for (n, bytes) in (first..).zip(&bytes) {
                let id = unit.key(&object.key, n);
                if !files.contains(id) && !lock(&self.cache.fetching).contains_key(&id) {
                    files.write(id, bytes.clone());
                }
            }
        }
        let learned = Learned { unit, first, bytes };
        Ok((object, Some(learned)))
    }

    /// The pieces of the units that a read of `range` through `unit` takes, fetching those that
    /// are not cached or `learned`. A read of blocks takes the part of a block that is not cached
    /// from slices, those that the cache holds and those of [`Self::fills`] that it fetches. A
    /// probe that misses slices of a piece `within` of up to a
    /// block's bytes, such as a Bloom filter, fetches all of `within` with them, as probes of
    /// other values read its other slices, and waits for its own.
    #[expect(clippy::too_many_arguments)]
    async fn pieces(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        range: &Range<u64>,
        unit: Unit,
        learned: Option<&Learned>,
        fetches: Option<&HashMap<u128, Fetch>>,
        within: Option<&Range<u64>>,
    ) -> Result<Vec<Piece>> {
        // A read of data on its own starts the fetches of what it misses, as reads of ranges
        // together do before they read each.
        let own;
        let fetches = match (unit, fetches) {
            (Unit::Block, None) => {
                (own, _) = self.fill(files, location, object, [range], learned, FetchFor::Reads);
                Some(&own)
            }
            _ => fetches,
        };
        let parts = self.parts(files, object, range, unit, learned, fetches);
        let found = parts
            .iter()
            .map(|&(unit, n)| {
                if let Some(fetch) =
                    fetches.and_then(|fetches| fetches.get(&unit.key(&object.key, n)))
                {
                    return Found::Fetching(fetch.clone());
                }
                match self.find_learned(files, object, unit, n, learned) {
                    Some(block) => Found::Unit(block),
                    None => match self.in_other_units(files, object, unit, n, range) {
                        Some(pieces) => Found::Pieces(pieces),
                        None => Found::Missing,
                    },
                }
            })
            .collect::<Vec<_>>();
        let missing = (parts.iter().zip(&found))
            .filter(|(_, found)| matches!(found, Found::Missing))
            .map(|(&part, _)| part)
            .collect::<Vec<_>>();
        let wanted = match within {
            Some(within)
                if unit == Unit::Slice
                    && !missing.is_empty()
                    && within.start < within.end.min(object.meta.size)
                    && within.end - within.start <= BLOCK_SIZE =>
            {
                let within = within.start..within.end.min(object.meta.size);
                let mut wanted = (unit.of(&within))
                    .chain(missing.iter().map(|&(_, n)| n))
                    .collect::<Vec<_>>();
                wanted.sort_unstable();
                wanted.dedup();
                wanted.into_iter().map(|n| (unit, n)).collect()
            }
            _ => missing.clone(),
        };
        let started = self.start_fetches(files, location, object, &wanted, FetchFor::Reads);
        let mut started = (wanted.iter().zip(started))
            .filter(|(part, _)| missing.contains(part))
            .map(|(_, started)| started);
        let found = try_join_all(parts.iter().zip(found).map(|(&(unit, n), found)| {
            let started = matches!(found, Found::Missing)
                .then(|| started.next())
                .flatten();
            async move {
                let block = match (found, started) {
                    (Found::Pieces(pieces), _) => return Ok(Either::Right(pieces)),
                    (Found::Unit(block), _) => block,
                    (Found::Fetching(fetch), _) => {
                        Block::Fetched(fetch.await.map_err(fetch_error)?)
                    }
                    (Found::Missing, Some(Started::Fetching(fetch))) => {
                        Block::Fetched(fetch.await.map_err(fetch_error)?)
                    }
                    (Found::Missing, _) => (self.unit_of(files, location, object, unit, n)).await?,
                };
                Ok::<_, object_store::Error>(Either::Left(block))
            }
        }))
        .await?;
        let mut pieces = Vec::with_capacity(found.len());
        for ((unit, n), found) in parts.into_iter().zip(found) {
            match found {
                Either::Left(block) => pieces.push(Piece {
                    block,
                    range: unit.within(n, range),
                    unit,
                    n,
                }),
                Either::Right(slices) => pieces.extend(slices),
            }
        }
        Ok(pieces)
    }

    /// The units that a read of the non-empty `range` of `object` through `unit` takes, in the
    /// order of their bytes: the slices that it covers, or, of each block that it covers, the
    /// block if it is cached, `learned`, among `fetches` or being fetched, and else the slices of
    /// what it covers of the block, a data slice unless only the slice of the share of small
    /// reads is cached.
    fn parts(
        &self,
        files: &BlockFiles,
        object: &Object,
        range: &Range<u64>,
        unit: Unit,
        learned: Option<&Learned>,
        fetches: Option<&HashMap<u128, Fetch>>,
    ) -> Vec<(Unit, u64)> {
        if unit != Unit::Block {
            return unit.of(range).map(|n| (unit, n)).collect();
        }
        let fetching = |id| fetches.is_some_and(|fetches| fetches.contains_key(&id));
        let mut parts = vec![];
        for block in unit.of(range) {
            let id = unit.key(&object.key, block);
            if learned.is_some_and(|learned| learned.get(unit, block).is_some())
                || fetching(id)
                || files.contains(id)
                || files.is_held(id)
                || lock(&self.cache.fetching).contains_key(&id)
            {
                parts.push((unit, block));
                continue;
            }
            let part = unit.within(block, range);
            let start = unit.start(block);
            let part = start + part.start as u64..start + part.end as u64;
            parts.extend(Unit::Slice.of(&part).map(|n| {
                let data = Unit::DataSlice.key(&object.key, n);
                let small = !fetching(data)
                    && !files.contains(data)
                    && files.contains(Unit::Slice.key(&object.key, n));
                match small {
                    true => (Unit::Slice, n),
                    false => (Unit::DataSlice, n),
                }
            }));
        }
        parts
    }

    /// The units to fetch for reads of the data in `ranges` of `object` together, in the order
    /// of their bytes: of each block that the cache does not hold, the slices that the ranges
    /// cover and the cache holds as neither data slices nor slices of small reads, with the
    /// slices between them that no range covers where those are at most [`GAP_SLICES`], so
    /// that one request fetches both sides; and the block rather than its slices if that leaves
    /// at most [`SPARE_SLICES`] of its slices out. A block, or a slice, being fetched is among
    /// them, for its readers to await. With them, the blocks that the slices fetched complete:
    /// those of which the cache then holds all but at most [`SPARE_SLICES`] slices, which are
    /// fetched too.
    ///
    /// So a scan that reads all of a block, as the scans of whole row groups do of all but the
    /// blocks that the row groups begin and end in, fetches whole blocks, while a read of a
    /// column chunk or of a few pages of one fetches what it reads, to the slice, rather than
    /// up to a block around each end of it.
    fn fills<'r>(
        &self,
        files: &BlockFiles,
        object: &Object,
        ranges: impl IntoIterator<Item = &'r Range<u64>>,
        learned: Option<&Learned>,
    ) -> Fills {
        // The slices of each block that the ranges cover, by bit.
        let mut covered = BTreeMap::<u64, u32>::new();
        for range in ranges {
            if range.is_empty() {
                continue;
            }
            for block in Unit::Block.of(range) {
                *covered.entry(block).or_default() |= slice_bits(&Unit::Block.within(block, range));
            }
        }
        let has = |unit: Unit, n: u64| {
            let id = unit.key(&object.key, n);
            learned.is_some_and(|learned| learned.get(unit, n).is_some())
                || files.contains(id)
                || files.is_held(id)
        };
        let size = object.meta.size;
        let mut fills = Fills::default();
        for (block, covered) in covered {
            if has(Unit::Block, block) {
                continue;
            }
            let start = Unit::Block.start(block);
            let fetching = lock(&self.cache.fetching);
            // A read beyond the end of the object fails as the fetch of its block does.
            if start >= size || fetching.contains_key(&Unit::Block.key(&object.key, block)) {
                fills.units.push((Unit::Block, block));
                continue;
            }
            let slices = (size - start).min(BLOCK_SIZE).div_ceil(SLICE_SIZE) as u32;
            let first = block * BLOCK_SLICES;
            // The slices of the block that the cache holds, and those being fetched: of those
            // that the ranges cover first, as a read of what the cache holds needs no more.
            let all = u32::MAX >> (32 - slices);
            let (mut held, mut awaited) = (0_u32, 0_u32);
            let mut look = |slices: u32| {
                for slice in (0..32_u32).filter(|slice| slices & (1 << slice) != 0) {
                    let n = first + u64::from(slice);
                    if has(Unit::DataSlice, n) || has(Unit::Slice, n) {
                        held |= 1 << slice;
                    } else if fetching.contains_key(&Unit::DataSlice.key(&object.key, n)) {
                        awaited |= 1 << slice;
                    }
                }
                (held, awaited)
            };
            let (held, _) = look(covered & all);
            if covered & all & !held == 0 {
                continue;
            }
            let (held, awaited) = look(all & !covered);
            drop(fetching);
            let missing = covered & all & !held & !awaited;
            let (mut fill, mut last) = (missing, None::<u32>);
            for slice in (0..slices).filter(|slice| missing & (1 << slice) != 0) {
                if let Some(last) = last {
                    let between = (u32::MAX >> (31 - slice)) & (u32::MAX << last);
                    if slice - last - 1 <= GAP_SLICES && between & (held | awaited) == 0 {
                        fill |= between;
                    }
                }
                last = Some(slice);
            }
            if missing != 0 && slices - fill.count_ones() <= SPARE_SLICES {
                fills.units.push((Unit::Block, block));
                continue;
            }
            if missing != 0 && (all & !(fill | held | awaited)).count_ones() <= SPARE_SLICES {
                fill = all & !held & !awaited;
                fills.completed.push(block);
            }
            let fetch = fill | (covered & awaited);
            fills.units.extend(
                (0..slices)
                    .filter(|slice| fetch & (1 << slice) != 0)
                    .map(|slice| (Unit::DataSlice, first + u64::from(slice))),
            );
        }
        fills
    }

    /// Starts fetching what reads of the data in `ranges` of `object` together miss, for
    /// `purpose` (see [`Self::fills`]), and has the blocks that the fetches complete made of
    /// their slices; then the fetches of the units being fetched, by key, and whether it
    /// started on all of them, which it does unless a prefetch has no room.
    pub(super) fn fill<'r>(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        ranges: impl IntoIterator<Item = &'r Range<u64>>,
        learned: Option<&Learned>,
        purpose: FetchFor<'_>,
    ) -> (HashMap<u128, Fetch>, bool) {
        let Fills { units, completed } = self.fills(files, object, ranges, learned);
        let started = self.start_fetches(files, location, object, &units, purpose);
        let all = (started.iter()).all(|started| !matches!(started, Started::NoRoom));
        let fetches = (units.iter().zip(started))
            .filter_map(|(&(unit, n), started)| match started {
                Started::Fetching(fetch) => Some((unit.key(&object.key, n), fetch)),
                _ => None,
            })
            .collect::<HashMap<_, _>>();
        if self.fill && all {
            for &block in &completed {
                self.complete(files, object, block, &fetches);
            }
        }
        if self.fill && self.cache.prefetch_config.complete_blocks {
            let partial = (units.iter())
                .filter(|(unit, _)| *unit == Unit::DataSlice)
                .map(|(_, n)| n / BLOCK_SLICES)
                .filter(|block| !completed.contains(block))
                .collect::<BTreeSet<_>>();
            for block in partial {
                self.cache.completions.defer(
                    &self.cache,
                    Partial {
                        store: self.clone(),
                        files: Arc::clone(files),
                        location: location.clone(),
                        object: Arc::clone(object),
                        block,
                    },
                );
            }
        }
        (fetches, all)
    }

    /// Fetches the slices of block `block` of `object` that the cache neither holds nor fetches,
    /// and makes the block one file of its slices once they arrive (see [`Self::complete`]); then
    /// the fetches started.
    pub(super) fn complete_rest(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        block: u64,
    ) -> HashMap<u128, Fetch> {
        if files.contains(Unit::Block.key(&object.key, block)) {
            return HashMap::new();
        }
        let len = (object.meta.size - Unit::Block.start(block)).min(BLOCK_SIZE);
        let missing = (block * BLOCK_SLICES..block * BLOCK_SLICES + len.div_ceil(SLICE_SIZE))
            .filter(|&n| {
                ![Unit::DataSlice, Unit::Slice]
                    .into_iter()
                    .any(|unit| files.contains(unit.key(&object.key, n)))
            })
            .map(|n| (Unit::DataSlice, n))
            .collect::<Vec<_>>();
        // The block waits for those that other fetches bring, but they are not the completion's.
        let others = {
            let fetching = lock(&self.cache.fetching);
            (missing.iter())
                .map(|&(unit, n)| unit.key(&object.key, n))
                .filter(|id| fetching.contains_key(id))
                .collect::<HashSet<_>>()
        };
        let started = self.start_fetches(files, location, object, &missing, FetchFor::Reads);
        let mut fetches = (missing.iter().zip(started))
            .filter_map(|(&(unit, n), started)| match started {
                Started::Fetching(fetch) => Some((unit.key(&object.key, n), fetch)),
                _ => None,
            })
            .collect::<HashMap<_, _>>();
        self.complete(files, object, block, &fetches);
        fetches.retain(|id, _| !others.contains(id));
        fetches
    }

    /// Makes block `block` of `object` of its slices, which the cache holds or fetches, those
    /// among `fetches` and the rest: once they have arrived, the block is written as one file,
    /// as the fetch of the block would have left it, and its data slices go, so that the reads
    /// of a scan, which take the blocks that its row groups meet in a part at a time, leave
    /// them as a file each and not as 32. Nothing is done if a slice is missing or lost, or
    /// the queue of writes is full: the slices stay.
    fn complete(
        &self,
        files: &Arc<BlockFiles>,
        object: &Arc<Object>,
        block: u64,
        fetches: &HashMap<u128, Fetch>,
    ) {
        let len = (object.meta.size - Unit::Block.start(block)).min(BLOCK_SIZE);
        let slices = block * BLOCK_SLICES..block * BLOCK_SLICES + len.div_ceil(SLICE_SIZE);
        let parts = {
            let fetching = lock(&self.cache.fetching);
            slices
                .clone()
                .map(|n| {
                    let id = Unit::DataSlice.key(&object.key, n);
                    let fetch = fetches.get(&id).or_else(|| fetching.get(&id));
                    fetch.cloned().map(Either::Left).or_else(|| {
                        [Unit::DataSlice, Unit::Slice]
                            .into_iter()
                            .find_map(|unit| files.peek(unit.key(&object.key, n)))
                            .map(Either::Right)
                    })
                })
                .collect::<Option<Vec<_>>>()
        };
        let Some(parts) = parts else {
            return;
        };
        let (cache, files, object) = (
            Arc::clone(&self.cache),
            Arc::clone(files),
            Arc::clone(object),
        );
        self.cache.runtime.spawn(async move {
            let mut bytes = BytesMut::with_capacity(len as usize);
            for part in parts {
                let slice = match part {
                    Either::Left(fetch) => fetch.await.ok(),
                    Either::Right(slice) => files.read_whole(slice).await,
                };
                let Some(slice) = slice else {
                    return;
                };
                bytes.extend_from_slice(&slice);
            }
            let id = Unit::Block.key(&object.key, block);
            // A read that fetched the block meanwhile keeps its own.
            if bytes.len() as u64 != len
                || files.contains(id)
                || lock(&cache.fetching).contains_key(&id)
            {
                return;
            }
            if files.write(id, bytes.freeze()) {
                files.remove_all(slices.map(|n| Unit::DataSlice.key(&object.key, n)));
            }
        });
    }

    /// Cached units of other kinds that hold the requested part of unit `n`: for a block, the
    /// slices of either kind that cover the part; for a slice, the slice of the other kind, else
    /// its block.
    fn in_other_units(
        &self,
        files: &BlockFiles,
        object: &Object,
        unit: Unit,
        n: u64,
        range: &Range<u64>,
    ) -> Option<Vec<Piece>> {
        let part = unit.within(n, range);
        let start = unit.start(n);
        let part = start + part.start as u64..start + part.end as u64;
        let piece = |other: Unit, n: u64| {
            let block = self.find(files, other.key(&object.key, n))?;
            let range = other.within(n, &part);
            Some(Piece {
                block,
                range,
                unit: other,
                n,
            })
        };
        match unit {
            Unit::Block => Unit::Slice
                .of(&part)
                .map(|n| piece(Unit::DataSlice, n).or_else(|| piece(Unit::Slice, n)))
                .collect(),
            Unit::Slice => piece(Unit::DataSlice, n)
                .or_else(|| piece(Unit::Block, n / BLOCK_SLICES))
                .map(|piece| vec![piece]),
            Unit::DataSlice => piece(Unit::Slice, n)
                .or_else(|| piece(Unit::Block, n / BLOCK_SLICES))
                .map(|piece| vec![piece]),
        }
    }

    /// Reads `pieces` of the units that `range` covers, fetching again a unit whose file could
    /// not be read.
    async fn read_pieces(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        range: &Range<u64>,
        pieces: Vec<Piece>,
    ) -> Result<Bytes> {
        self.read_rest(files, location, object, range, PiecesRead::new(pieces))
            .await
    }

    /// The bytes of `read` of `range`, reading the rest of it, and fetching again the unit of a
    /// piece whose file could not be read to read that piece again.
    async fn read_rest(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        range: &Range<u64>,
        read: PiecesRead,
    ) -> Result<Bytes> {
        let mut read = files.read(read).await;
        loop {
            match read {
                Ok(bytes) => return Ok(bytes),
                Err(ReadError::Lost { read: mut lost, at }) => {
                    let (unit, n) = lost.unit(at);
                    let id = unit.key(&object.key, n);
                    if let Block::File(file) = *lost.block(at) {
                        files.forget(id, file.generation);
                    }
                    lost.replace(at, self.unit_of(files, location, object, unit, n).await?);
                    read = files.read(lost).await;
                }
                Err(ReadError::Short) => return Err(out_of_range(location, range)),
                Err(ReadError::Failed(e)) => return Err(cache_error(e)),
            }
        }
    }

    /// The pieces of the units that a read of `range` of `object` through `unit` takes, if
    /// every one of them is cached or `learned`, or held by cached units of other kinds.
    fn cached_pieces(
        &self,
        files: &BlockFiles,
        object: &Object,
        range: &Range<u64>,
        unit: Unit,
        learned: Option<&Learned>,
    ) -> Option<Vec<Piece>> {
        if range.is_empty() {
            return Some(vec![]);
        }
        let parts = self.parts(files, object, range, unit, learned, None);
        let mut pieces = Vec::with_capacity(parts.len());
        for (unit, n) in parts {
            match self.find_learned(files, object, unit, n, learned) {
                Some(block) => pieces.push(Piece {
                    block,
                    range: unit.within(n, range),
                    unit,
                    n,
                }),
                None => pieces.extend(self.in_other_units(files, object, unit, n, range)?),
            }
        }
        Some(pieces)
    }

    /// Unit `n` of `object`: the bytes of it that `learned` holds, else as a read finds it. The
    /// read that learned a unit takes its bytes, whether or not its file is written by then, and
    /// counts no further use of it.
    fn find_learned(
        &self,
        files: &BlockFiles,
        object: &Object,
        unit: Unit,
        n: u64,
        learned: Option<&Learned>,
    ) -> Option<Block> {
        match learned.and_then(|learned| learned.get(unit, n)) {
            Some(bytes) => Some(Block::Fetched(bytes.clone())),
            None => self.find(files, unit.key(&object.key, n)),
        }
    }

    /// Starts fetching the units of `ranges` of `object` that are not cached, of those ranges read through units, a `probe` or not: the [fills](Self::fills) of the
    /// ranges of data together, and the slices of the others.
    fn start_fetches_of(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        ranges: &[&Range<u64>],
        probe: bool,
    ) -> HashMap<u128, Fetch> {
        let mut fetches = HashMap::new();
        if ranges.is_empty() {
            return fetches;
        }
        for unit in [Unit::Block, Unit::Slice] {
            let read = ranges.iter().copied().filter(|range| {
                let source = self.source(Some(object), range, probe, Some(&fetches));
                matches!(source, Source::Units(_, _, of) if of == unit)
            });
            let started: HashMap<u128, Fetch> = match unit {
                Unit::Slice => {
                    let mut missing: Vec<(Unit, u64)> = read
                        .flat_map(|range| {
                            unit.of(range).filter(|&n| {
                                !files.contains(unit.key(&object.key, n))
                                    && self.in_other_units(files, object, unit, n, range).is_none()
                            })
                        })
                        .map(|n| (unit, n))
                        .collect();
                    missing.sort_unstable_by_key(|&(_, n)| n);
                    missing.dedup();
                    let started =
                        self.start_fetches(files, location, object, &missing, FetchFor::Reads);
                    (missing.into_iter().zip(started))
                        .filter_map(|((unit, n), started)| match started {
                            Started::Fetching(fetch) => Some((unit.key(&object.key, n), fetch)),
                            _ => None,
                        })
                        .collect()
                }
                _ => {
                    self.fill(files, location, object, read, None, FetchFor::Reads)
                        .0
                }
            };
            fetches.extend(started);
        }
        fetches
    }

    /// Without a directory, `ranges` in runs, in their order: each run of more than one range is
    /// of contiguous ranges that are not in memory and that one tiny read can fetch together.
    /// None if no ranges join.
    fn tiny_runs(&self, object: &Object, ranges: &[Range<u64>]) -> Option<Vec<Range<usize>>> {
        let missing = |range: &Range<u64>| {
            !range.is_empty()
                && !self.cache.tiny_reads.contains_key(&(
                    object.key.clone(),
                    range.start,
                    range.end,
                ))
        };
        let mut runs: Vec<Range<usize>> = Vec::new();
        for (i, range) in ranges.iter().enumerate() {
            if let Some(run) = runs.last_mut() {
                let (first, last) = (&ranges[run.start], &ranges[run.end - 1]);
                if last.end == range.start
                    && missing(range)
                    && (run.len() > 1 || missing(first))
                    && range.end - first.start <= TINY_READ_BYTES
                {
                    run.end = i + 1;
                    continue;
                }
            }
            runs.push(i..i + 1);
        }
        (runs.len() < ranges.len()).then_some(runs)
    }

    /// The ranges as [`ObjectStore::get_ranges`] reads them: see [`Self::get_ranges`].
    async fn read_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let Some(files) = &self.cache.files else {
            let known = self.cache.known(&self.location_key(location));
            let Some(runs) = known
                .as_ref()
                .and_then(|object| self.tiny_runs(object, ranges))
            else {
                let read =
                    self.get_uncached(location, known.as_ref(), ranges, false, HashMap::new());
                return read.await;
            };
            // Ranges on their own are read as before, together; a run with one request.
            let alone = (runs.iter().filter(|run| run.len() == 1))
                .map(|run| ranges[run.start].clone())
                .collect::<Vec<_>>();
            let joined = (runs.iter().filter(|run| run.len() > 1))
                .map(|run| self.read_tiny_run(location, known.as_ref(), &ranges[run.clone()]));
            let (alone, joined) = futures::try_join!(
                self.get_uncached(location, known.as_ref(), &alone, false, HashMap::new()),
                try_join_all(joined),
            )?;
            let (mut alone, mut joined) = (alone.into_iter(), joined.into_iter());
            let mut read = Vec::with_capacity(ranges.len());
            for run in &runs {
                match run.len() {
                    1 => read.extend(alone.next()),
                    _ => read.extend(joined.next().into_iter().flatten()),
                }
            }
            return Ok(read);
        };
        let Some(first) = ranges.iter().find(|range| !range.is_empty()) else {
            return Ok(vec![Bytes::new(); ranges.len()]);
        };
        let (object, learned) = self.object(files, location, first, false).await?;
        let pieces = ranges
            .iter()
            .map(|range| {
                let unit = match (range == first, &learned) {
                    (true, Some(learned)) => read_through(learned.unit),
                    _ => self.unit(files, &object, range, false, None),
                };
                self.cached_pieces(files, &object, range, unit, learned.as_ref())
            })
            .collect::<Vec<_>>();
        let uncached: Vec<&Range<u64>> = ranges
            .iter()
            .zip(&pieces)
            .filter(|(_, pieces)| pieces.is_none())
            .map(|(range, _)| range)
            .collect();
        let fetches = self.start_fetches_of(files, location, &object, &uncached, false);
        let mut read = Vec::with_capacity(ranges.len());
        let (mut waiting, mut uncached) = (vec![], vec![]);
        for (at, (range, pieces)) in ranges.iter().zip(pieces).enumerate() {
            let Some(pieces) = pieces else {
                read.push(None);
                uncached.push(at);
                continue;
            };
            match files.start_read(PiecesRead::new(pieces)) {
                Ok(Reading::Read(bytes)) => read.push(Some(bytes)),
                Ok(Reading::Waiting(pieces)) => {
                    read.push(None);
                    waiting.push((at, pieces));
                }
                Err(BeyondEnd) => return Err(out_of_range(location, range)),
            }
        }
        if !waiting.is_empty() || !uncached.is_empty() {
            let rest = uncached
                .iter()
                .map(|&at| ranges[at].clone())
                .collect::<Vec<_>>();
            let (finished, rest) = futures::try_join!(
                try_join_all(waiting.into_iter().map(|(at, pieces)| {
                    let object = &object;
                    async move {
                        let range = &ranges[at];
                        let read = self.read_rest(files, location, object, range, pieces);
                        let bytes = read.await?;
                        Ok::<_, object_store::Error>((at, bytes))
                    }
                })),
                self.get_uncached(location, Some(&object), &rest, false, fetches),
            )?;
            for (at, bytes) in finished.into_iter().chain(uncached.into_iter().zip(rest)) {
                read[at] = Some(bytes);
            }
        }
        read.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| {
            let unread = std::io::Error::other("a range was left unread");
            cache_error(unread)
        })
    }

    /// `ranges` of the object under `location`, of `object` if the cache knows it, a `probe` or
    /// not: from the cache's units, fetching those that are not cached, and the ranges that only
    /// the store serves from it together, for it to coalesce.
    async fn get_uncached(
        &self,
        location: &Path,
        object: Option<&Arc<Object>>,
        ranges: &[Range<u64>],
        probe: bool,
        fetches: HashMap<u128, Fetch>,
    ) -> Result<Vec<Bytes>> {
        let sources = ranges
            .iter()
            .map(|range| self.source(object, range, probe, Some(&fetches)))
            .collect::<Vec<_>>();
        let (stored, cached): (Vec<_>, Vec<_>) = ranges
            .iter()
            .zip(&sources)
            .partition(|(_, source)| matches!(source, Source::Store));
        let stored = stored
            .into_iter()
            .map(|(range, _)| range.clone())
            .collect::<Vec<_>>();
        let cached = cached
            .into_iter()
            .map(|(range, &source)| {
                let pending = match source {
                    Source::Units(_, object, unit) => {
                        // A read of data awaits blocks and the data slices of others.
                        let slices = (unit == Unit::Block).then_some(Unit::DataSlice);
                        (unit.of(range).map(|n| (unit, n)))
                            .chain(
                                slices
                                    .into_iter()
                                    .flat_map(|unit| unit.of(range).map(move |n| (unit, n))),
                            )
                            .filter_map(|(unit, n)| {
                                let id = unit.key(&object.key, n);
                                fetches.get(&id).map(|fetch| (id, fetch.clone()))
                            })
                            .collect()
                    }
                    _ => HashMap::new(),
                };
                async move {
                    self.read(source, location, object, range.clone(), Some(&pending))
                        .await
                }
            })
            .collect::<Vec<_>>();
        drop(fetches);
        let (stored, cached) = futures::try_join!(
            async {
                if stored.is_empty() {
                    return Ok(vec![]);
                }
                self.inner.get_ranges(location, &stored).await
            },
            try_join_all(cached),
        )?;
        let (mut stored, mut cached) = (stored.into_iter(), cached.into_iter());
        Ok(sources
            .iter()
            .filter_map(|source| match source {
                Source::Store => stored.next(),
                _ => cached.next(),
            })
            .collect())
    }

    /// Unit `n` of `object`, fetched unless it is cached.
    async fn unit_of(
        &self,
        files: &Arc<BlockFiles>,
        location: &Path,
        object: &Arc<Object>,
        unit: Unit,
        n: u64,
    ) -> Result<Block> {
        loop {
            if let Some(data) = self.find(files, unit.key(&object.key, n)) {
                return Ok(data);
            }
            // A slice that went as its block was made of its slices is read from the block.
            let of = n / BLOCK_SLICES;
            if unit != Unit::Block
                && let Some(block) = self.find(files, Unit::Block.key(&object.key, of))
            {
                let slice = unit.start(n)..(unit.start(n) + unit.size()).min(object.meta.size);
                let piece = Piece {
                    block,
                    range: Unit::Block.within(of, &slice),
                    unit: Unit::Block,
                    n: of,
                };
                if let Ok(bytes) = files.read(PiecesRead::new(vec![piece])).await {
                    return Ok(Block::Fetched(bytes));
                }
            }
            let started =
                self.start_fetches(files, location, object, &[(unit, n)], FetchFor::Reads);
            if let Some(Started::Fetching(fetch)) = started.into_iter().next() {
                return fetch.await.map(Block::Fetched).map_err(fetch_error);
            }
        }
    }

    /// The metadata of the object under `location`, as reads know it, else asked of the store.
    async fn meta(&self, location: &Path, known: Option<&Arc<Object>>) -> Result<ObjectMeta> {
        if let Some(object) = known {
            return Ok(object.meta.clone());
        }
        let key = self.location_key(location);
        if let Some(object) = self.cache.known(&key) {
            return Ok(object.meta.clone());
        }
        let meta = self.inner.head(location).await?;
        Ok(self.cache.observe(&key, &meta).meta.clone())
    }

    /// The object under `location` at the version of `meta`, which a request for a part of it
    /// gave, if that is `known`'s; else the object changed, the cache forgets what it held of
    /// it, and the read fails rather than mix its versions.
    pub(super) fn checked(
        &self,
        location: &Path,
        known: Option<&Arc<Object>>,
        meta: &ObjectMeta,
    ) -> Result<Arc<Object>> {
        let key = self.location_key(location);
        match known {
            Some(known) if known.is_version_of(meta) => Ok(Arc::clone(known)),
            Some(known) => {
                self.cache.forget(known);
                self.cache.observe(&key, meta);
                Err(changed(location))
            }
            None => Ok(self.cache.observe(&key, meta)),
        }
    }

    /// Reads a tiny `range` of blocks that no file holds, of `known` if the cache knows the
    /// object: from memory if read before, else exactly from the store.
    async fn read_tiny(
        &self,
        location: &Path,
        known: Option<&Arc<Object>>,
        range: Range<u64>,
    ) -> Result<Bytes> {
        let known = known
            .cloned()
            .or_else(|| self.cache.known(&self.location_key(location)));
        let extent = |object: &Object| (object.key.clone(), range.start, range.end);
        if let Some(object) = &known
            && let Some(bytes) = self.cache.tiny_reads.get(&extent(object))
        {
            return Ok(bytes);
        }
        let (object, fetched) = self.fetch_tiny(location, known.as_ref(), &range).await?;
        // A copy of its own, so that the cache does not hold the response's buffer.
        let bytes = Bytes::copy_from_slice(&fetched);
        self.cache.tiny_reads.insert(extent(&object), bytes.clone());
        Ok(bytes)
    }

    /// Reads `run`, contiguous tiny ranges of blocks that no file holds, of `known` if the cache
    /// knows the object, with one exact request for the range that they span; each is then in
    /// memory on its own.
    async fn read_tiny_run(
        &self,
        location: &Path,
        known: Option<&Arc<Object>>,
        run: &[Range<u64>],
    ) -> Result<Vec<Bytes>> {
        let (Some(first), Some(last)) = (run.first(), run.last()) else {
            return Ok(vec![]);
        };
        let start = first.start;
        let (object, fetched) = self.fetch_tiny(location, known, &(start..last.end)).await?;
        let read = run.iter().map(|range| {
            let at = (range.start - start) as usize..(range.end - start) as usize;
            // Each a copy of its own, for the cache to weigh and release on its own.
            let bytes = Bytes::copy_from_slice(&fetched[at]);
            let extent = (object.key.clone(), range.start, range.end);
            self.cache.tiny_reads.insert(extent, bytes.clone());
            bytes
        });
        Ok(read.collect())
    }

    /// Exactly `range` of the object under `location`, at the version of `known` if the cache
    /// knows it, and the object as the cache then knows it.
    async fn fetch_tiny(
        &self,
        location: &Path,
        known: Option<&Arc<Object>>,
        range: &Range<u64>,
    ) -> Result<(Arc<Object>, Bytes)> {
        let _fetch = self
            .cache
            .tiny_fetches
            .acquire()
            .await
            .map_err(cache_error)?;
        let options = GetOptions {
            range: Some(GetRange::Bounded(range.clone())),
            if_match: known.and_then(|object| object.meta.e_tag.clone()),
            ..Default::default()
        };
        let result = self
            .inner
            .get_opts(location, options)
            .await
            .inspect_err(|e| self.failed(known.map(|object| &**object), e))?;
        let object = self.checked(location, known, &result.meta)?;
        let bytes = result.bytes().await?;
        if bytes.len() as u64 != range.end - range.start {
            return Err(out_of_range(location, range));
        }
        Ok((object, bytes))
    }

    /// Forgets `known` if a request for a part of it failed because it changed.
    pub(super) fn failed(&self, known: Option<&Object>, e: &object_store::Error) {
        if let (Some(known), object_store::Error::Precondition { .. }) = (known, e) {
            self.cache.forget(known);
        }
    }

    /// The store's answer to a read that the cache does not serve, whose metadata, if it is
    /// that of the object as it is now, the cache observes.
    async fn get_passing(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        let current = options.version.is_none();
        let result = self.inner.get_opts(location, options).await?;
        if current {
            self.cache
                .observe(&self.location_key(location), &result.meta);
        }
        Ok(result)
    }

    /// Forgets the object under `location`, which a write of this process changed.
    fn written(&self, location: &Path) {
        let key = self.location_key(location);
        if let Some(staging) = &self.cache.staging {
            staging.written(&key);
        }
        self.cache.forget_location(&key);
    }
}

/// The blocks that the non-empty `range` covers.
pub(super) fn blocks(range: &Range<u64>) -> RangeInclusive<u64> {
    range.start / BLOCK_SIZE..=(range.end - 1) / BLOCK_SIZE
}

/// The part of `range` in block `block`, as offsets in the block.
pub(super) fn within(block: u64, range: &Range<u64>) -> Range<usize> {
    let start = block * BLOCK_SIZE;
    let end = range.end.min(start + BLOCK_SIZE);
    (range.start.max(start) - start) as usize..(end - start) as usize
}

/// The error of a read of an object that changed while it was read.
pub(super) fn changed(location: &Path) -> object_store::Error {
    object_store::Error::Precondition {
        path: location.to_string(),
        source: "the object changed while it was read".into(),
    }
}

fn out_of_range(location: &Path, range: &Range<u64>) -> object_store::Error {
    object_store::Error::Generic {
        store: "BlockCache",
        source: format!("range {range:?} is beyond the end of {location}").into(),
    }
}

/// The error of a read whose block's fetch failed with `e`: a missing or changed object as
/// such, and the rest as the cache's.
fn fetch_error(e: Arc<object_store::Error>) -> object_store::Error {
    match &*e {
        object_store::Error::NotFound { path, .. } => object_store::Error::NotFound {
            path: path.clone(),
            source: e.to_string().into(),
        },
        object_store::Error::Precondition { path, .. } => object_store::Error::Precondition {
            path: path.clone(),
            source: e.to_string().into(),
        },
        _ => cache_error(e),
    }
}

pub(super) fn cache_error(
    error: impl std::error::Error + Send + Sync + 'static,
) -> object_store::Error {
    object_store::Error::Generic {
        store: "BlockCache",
        source: Box::new(error),
    }
}

impl fmt::Display for BlockCacheObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockCacheObjectStore({})", self.inner)
    }
}

#[async_trait::async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for BlockCacheObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        let staged = self.cache.staging.as_ref().map(|staging| {
            let mut staged = StagedUpload::start(staging);
            staged.append(&payload);
            staged
        });
        let put = self.inner.put_opts(location, payload, opts).await;
        self.written(location);
        if let (Ok(put), Some(staged)) = (&put, staged) {
            self.write_through(location, staged, put.e_tag.clone());
        }
        put
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        let upload = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(Upload {
            upload,
            staged: self.cache.staging.as_ref().map(StagedUpload::start),
            store: self.clone(),
            location: location.clone(),
        }))
    }

    /// A read of cached blocks fetches the blocks that are not cached when it is opened. It copies
    /// the range at once if a block of it is in memory, so that it holds none, and else reads the
    /// blocks' files when its payload is polled.
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if self.fill && options.extensions.get::<CacheFill>() == Some(&CacheFill::Skip) {
            return self.without_fill().get_opts(location, options).await;
        }
        let cacheable = !options.head
            && options.if_match.is_none()
            && options.if_none_match.is_none()
            && options.if_modified_since.is_none()
            && options.if_unmodified_since.is_none()
            && options.version.is_none();
        let range = match (&options.range, cacheable) {
            (Some(GetRange::Bounded(range)), true) => range.clone(),
            _ => return self.get_passing(location, options).await,
        };
        let within = options
            .extensions
            .get::<ProbeRead>()
            .map(|probe| &probe.within);
        let probe = within.is_some();
        let (object, learned) = match &self.cache.files {
            Some(files) if !range.is_empty() => {
                let (object, learned) = self.object(files, location, &range, probe).await?;
                (Some(object), learned)
            }
            Some(files) => (self.known(location, files).await, None),
            None => (self.cache.known(&self.location_key(location)), None),
        };
        // The read that learned the object takes the units it fetched.
        let source = match (self.source(object.as_ref(), &range, probe, None), &learned) {
            (Source::Units(files, object, _), Some(learned)) => {
                Source::Units(files, object, read_through(learned.unit))
            }
            (source, _) => source,
        };
        let payload = match source {
            Source::Store => return self.get_passing(location, options).await,
            Source::Units(files, object, unit) => {
                let learned = learned.as_ref();
                let pieces = self
                    .pieces(files, location, object, &range, unit, learned, None, within)
                    .await?;
                if pieces
                    .iter()
                    .any(|piece| matches!(piece.block, Block::Fetched(_)))
                {
                    let bytes = self
                        .read_pieces(files, location, object, &range, pieces)
                        .await?;
                    stream::once(async { Ok(bytes) }).boxed()
                } else {
                    let (store, files, object) =
                        (self.clone(), Arc::clone(files), Arc::clone(object));
                    let (location, range) = (location.clone(), range.clone());
                    stream::once(async move {
                        store
                            .read_pieces(&files, &location, &object, &range, pieces)
                            .await
                    })
                    .boxed()
                }
            }
            Source::Empty | Source::Tiny => {
                let bytes = self
                    .read(source, location, object.as_ref(), range.clone(), None)
                    .await?;
                stream::once(async { Ok(bytes) }).boxed()
            }
        };
        let meta = self.meta(location, object.as_ref()).await?;
        Ok(GetResult {
            payload: GetResultPayload::Stream(payload),
            meta,
            range,
            attributes: Default::default(),
        })
    }

    /// A range whose blocks are all cached is read as far as memory and the page cache hold it
    /// right away, and the rest of it on a blocking thread, once the fetches of the blocks that
    /// other ranges lack have started. Other ranges are read through the cache's blocks, or from
    /// the store, together.
    ///
    /// The cache reads for no query, whichever thread runs it, as fetches are shared; what it
    /// returns counts toward the query whose reader holds it, while it holds it.
    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let reader = lakeserve_memory::current();
        let Some(mut held) = self.cache.admit_read(ranges, reader.as_ref()).await else {
            return Err(object_store::Error::Generic {
                store: "block cache",
                source: "the query was cancelled while its read waited for memory".into(),
            });
        };
        let read = Tracked::detached(self.read_ranges(location, ranges)).await?;
        held.read();
        let read = match reader {
            None => read,
            Some(query) => read
                .into_iter()
                .map(|bytes| match bytes.len() {
                    0 => bytes,
                    len => Bytes::from_owner(Charged::new(bytes, len, Arc::clone(&query))),
                })
                .collect(),
        };
        Ok(self.cache.handed_out(read, held))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        let store = self.clone();
        // An object is forgotten as its deletion is asked for, and again once it is deleted.
        let locations = locations.inspect(move |location| {
            if let Ok(location) = location {
                store.written(location);
            }
        });
        let store = self.clone();
        self.inner
            .delete_stream(locations.boxed())
            .inspect(move |deleted| {
                if let Ok(location) = deleted {
                    store.written(location);
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.noticing(self.inner.list(prefix))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.noticing(self.inner.list_with_offset(prefix, offset))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let listed = self.inner.list_with_delimiter(prefix).await?;
        for meta in &listed.objects {
            self.cache.notice(&self.location_key(&meta.location), meta);
        }
        Ok(listed)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        let copied = self.inner.copy_opts(from, to, options).await;
        self.written(to);
        copied
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        let renamed = self.inner.rename_opts(from, to, options).await;
        self.written(from);
        self.written(to);
        renamed
    }
}

impl BlockCacheObjectStore {
    /// `listed`, whose objects the cache notes as they are now.
    fn noticing(
        &self,
        listed: BoxStream<'static, Result<ObjectMeta>>,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let store = self.clone();
        listed
            .inspect(move |meta| {
                if let Ok(meta) = meta {
                    store
                        .cache
                        .notice(&store.location_key(&meta.location), meta);
                }
            })
            .boxed()
    }
}

/// A multipart upload through the cache, which forgets the object once the upload completes.
#[derive(Debug)]
struct Upload {
    upload: Box<dyn MultipartUpload>,
    /// The parts so far, staged to be written through once the upload completes.
    staged: Option<StagedUpload>,
    store: BlockCacheObjectStore,
    location: Path,
}

#[async_trait::async_trait]
impl MultipartUpload for Upload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        if let Some(staged) = &mut self.staged {
            staged.append(&data);
        }
        self.upload.put_part(data)
    }

    async fn complete(&mut self) -> Result<PutResult> {
        let completed = self.upload.complete().await;
        self.store.written(&self.location);
        if let (Ok(put), Some(staged)) = (&completed, self.staged.take()) {
            self.store
                .write_through(&self.location, staged, put.e_tag.clone());
        }
        completed
    }

    async fn abort(&mut self) -> Result<()> {
        self.staged = None;
        self.upload.abort().await
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use futures::FutureExt;
    use object_store::memory::InMemory;

    use super::*;
    use crate::block_cache::{BlockCacheConfig, BlockCacheDiskConfig};

    #[tokio::test]
    async fn completed_ranges_release_fetches_while_other_ranges_wait() {
        let dir = tempfile::tempdir().unwrap();
        let config = BlockCacheConfig {
            disk: BlockCacheDiskConfig {
                path: Some(dir.path().display().to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let cache = Arc::new(
            BlockCache::try_new(&config, None, tokio::runtime::Handle::current()).unwrap(),
        );
        let store = BlockCacheObjectStore::new(
            Arc::new(InMemory::new()),
            cache,
            "memory://test".to_string(),
        )
        .without_fill();
        let path = Path::from("f");
        let object = Arc::new(Object::new(
            store.location_key(&path),
            ObjectMeta {
                location: path.clone(),
                last_modified: chrono::Utc::now(),
                size: 2 * BLOCK_SIZE,
                e_tag: None,
                version: None,
            },
        ));
        let bytes = Bytes::from(vec![7; BLOCK_SIZE as usize]);
        let (release, wait) = tokio::sync::oneshot::channel::<Bytes>();
        let fetches: HashMap<u128, Fetch> = HashMap::from([
            (
                Unit::Block.key(&object.key, 0),
                futures::future::ready(Ok(bytes.clone())).boxed().shared(),
            ),
            (
                Unit::Block.key(&object.key, 1),
                async move { Ok(wait.await.unwrap()) }.boxed().shared(),
            ),
        ]);
        let ranges = [0..8192, BLOCK_SIZE..BLOCK_SIZE + 8192, 4..12];
        let read = store.get_uncached(&path, Some(&object), &ranges, false, fetches);
        futures::pin_mut!(read);
        assert!(futures::poll!(&mut read).is_pending());
        assert!(bytes.is_unique());
        release
            .send(Bytes::from(vec![9; BLOCK_SIZE as usize]))
            .unwrap();
        let result = read.await.unwrap();
        assert_eq!(&result[0][..], &[7; 8192]);
        assert_eq!(&result[1][..], &[9; 8192]);
        assert_eq!(&result[2][..], &[7; 8]);
    }
}
