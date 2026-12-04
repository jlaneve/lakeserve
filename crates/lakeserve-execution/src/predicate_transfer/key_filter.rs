//! The filter an eager leaf publishes to its parent: the bounds of its keys and a Bloom filter of
//! their hashes, which the parent tests its own key columns against.
//!
//! The keys are hashed as a hash join hashes them, with [`HASH_JOIN_SEED`], and the parent's rows
//! are tested by DataFusion's [`BloomLookupExpr`], the check of a hash join's own Bloom filter.
//! The planner pairs a leaf's key columns with its parent's only where both have the same type,
//! so equal values hash alike on both sides. A row with a NULL key matches nothing in an inner
//! or semi join, so such rows add nothing to the filter and fail its test.

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, RecordBatch};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::hash_utils::with_hashes;
use datafusion::common::{Result, ScalarValue};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::functions_aggregate::min_max::{MaxAccumulator, MinAccumulator};
use datafusion::logical_expr::{Accumulator, Operator};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};
use datafusion::physical_expr::utils::conjunction;
use datafusion::physical_plan::joins::{
    BloomLookupExpr, BuildLookup, HASH_JOIN_SEED, JoinBloomFilter,
};

/// Whether the bounds of a key of `data_type` go into the filter. Floating-point keys are tested
/// by their hashes only, which follow the join's equality, rather than by an ordering that NaN
/// and signed zeros make doubtful; dictionaries would need their values' type in the bounds.
fn bounded(data_type: &DataType) -> bool {
    !data_type.is_floating() && !matches!(data_type, DataType::Dictionary(_, _))
}

/// The keys of one partition of a leaf: the hashes of those without a NULL, and their bounds.
pub(super) struct KeyCollector {
    columns: Vec<usize>,
    hashes: Vec<u64>,
    /// The bytes reserved for `hashes`.
    pub(super) reserved: usize,
    bounds: Vec<Option<(MinAccumulator, MaxAccumulator)>>,
}

impl KeyCollector {
    /// A collector of the values of `columns` of rows of `schema`.
    pub(super) fn try_new(columns: &[usize], schema: &Schema) -> Result<Self> {
        let bounds = columns
            .iter()
            .map(|&column| {
                let data_type = schema.field(column).data_type();
                if !bounded(data_type) {
                    return Ok(None);
                }
                // A type without an ordering for the accumulators goes without bounds.
                Ok(MinAccumulator::try_new(data_type)
                    .and_then(|min| Ok((min, MaxAccumulator::try_new(data_type)?)))
                    .ok())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            columns: columns.to_vec(),
            hashes: Vec::new(),
            reserved: 0,
            bounds,
        })
    }

    /// Adds the keys of `batch`.
    pub(super) fn update(&mut self, batch: &RecordBatch) -> Result<()> {
        let keys: Vec<ArrayRef> = self
            .columns
            .iter()
            .map(|&column| Arc::clone(batch.column(column)))
            .collect();
        let nulls = keys.iter().fold(None, |nulls: Option<NullBuffer>, key| {
            NullBuffer::union(nulls.as_ref(), key.logical_nulls().as_ref())
        });
        with_hashes(&keys, HASH_JOIN_SEED.random_state(), |hashes| {
            match &nulls {
                None => self.hashes.extend_from_slice(hashes),
                Some(nulls) => self.hashes.extend(
                    hashes
                        .iter()
                        .zip(nulls.iter())
                        .filter_map(|(&hash, valid)| valid.then_some(hash)),
                ),
            }
            Ok(())
        })?;
        for (key, bounds) in keys.iter().zip(&mut self.bounds) {
            if let Some((min, max)) = bounds {
                min.update_batch(std::slice::from_ref(key))?;
                max.update_batch(std::slice::from_ref(key))?;
            }
        }
        Ok(())
    }

    /// The bytes that `rows` more keys take beyond those reserved.
    pub(super) fn growth(&self, rows: usize) -> usize {
        let wanted = (self.hashes.len() + rows).max(self.hashes.capacity());
        let size = if wanted > self.hashes.capacity() {
            wanted.max(self.hashes.capacity() * 2) * size_of::<u64>()
        } else {
            wanted * size_of::<u64>()
        };
        size.saturating_sub(self.reserved)
    }
}

/// What a leaf publishes to its parent, built from the keys of all its partitions.
pub(super) struct PublishedFilter {
    /// The test of the parent's rows.
    pub(super) expr: Arc<dyn PhysicalExpr>,
    /// The Bloom filter in it, if any, to let go when the run ends.
    pub(super) bloom: Option<Arc<BuildLookup<JoinBloomFilter>>>,
    /// The keys and the bytes of the Bloom filter, for the leaf's metrics.
    pub(super) keys: usize,
    pub(super) bloom_bytes: usize,
}

/// The filter of the keys of `collectors` on `parent_columns`, the parent's columns that equal
/// the collected ones in order; its Bloom filter is left out if larger than `max_bloom_bytes` or
/// than `reservation` can grow by.
pub(super) fn publish(
    collectors: Vec<KeyCollector>,
    parent_columns: Vec<Column>,
    max_bloom_bytes: usize,
    reservation: &MemoryReservation,
) -> Result<PublishedFilter> {
    let keys: usize = collectors.iter().map(|c| c.hashes.len()).sum();
    if keys == 0 {
        // No row of the leaf can match: neither can any row of its parent.
        return Ok(PublishedFilter {
            expr: lit(false),
            bloom: None,
            keys,
            bloom_bytes: 0,
        });
    }
    let parent: Vec<Arc<dyn PhysicalExpr>> = parent_columns
        .into_iter()
        .map(|column| Arc::new(column) as Arc<dyn PhysicalExpr>)
        .collect();
    let size = JoinBloomFilter::size_for(keys);
    let mut filter = (size <= max_bloom_bytes && reservation.try_grow(size).is_ok())
        .then(|| JoinBloomFilter::with_keys(keys));
    if let Some(filter) = &mut filter {
        for collector in &collectors {
            collector
                .hashes
                .iter()
                .for_each(|&hash| filter.insert(hash));
        }
    }
    let mut tests = bounds_tests(collectors, &parent)?;
    let mut bloom = None;
    if let Some(filter) = filter {
        let lookup = BuildLookup::new(Arc::new(filter));
        tests.push(Arc::new(BloomLookupExpr::new(
            parent,
            HASH_JOIN_SEED,
            Arc::clone(&lookup),
            None,
        )));
        bloom = Some(lookup);
    }
    Ok(PublishedFilter {
        expr: conjunction(tests),
        bloom_bytes: if bloom.is_some() { size } else { 0 },
        bloom,
        keys,
    })
}

/// `min <= column AND column <= max` for each column whose bounds every collector kept.
fn bounds_tests(
    collectors: Vec<KeyCollector>,
    parent: &[Arc<dyn PhysicalExpr>],
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let mut low: Vec<Option<ScalarValue>> = vec![None; parent.len()];
    let mut high: Vec<Option<ScalarValue>> = vec![None; parent.len()];
    let mut kept = vec![true; parent.len()];
    for collector in collectors {
        for (index, bounds) in collector.bounds.into_iter().enumerate() {
            let Some((mut min, mut max)) = bounds else {
                kept[index] = false;
                continue;
            };
            let (min, max) = (min.evaluate()?, max.evaluate()?);
            if !min.is_null() && low[index].as_ref().is_none_or(|low| min < *low) {
                low[index] = Some(min);
            }
            if !max.is_null() && high[index].as_ref().is_none_or(|high| max > *high) {
                high[index] = Some(max);
            }
        }
    }
    let mut tests = Vec::new();
    for (index, column) in parent.iter().enumerate() {
        if let (true, Some(low), Some(high)) = (kept[index], low[index].take(), high[index].take())
        {
            tests.push(Arc::new(BinaryExpr::new(
                Arc::clone(column),
                Operator::GtEq,
                lit(low),
            )) as Arc<dyn PhysicalExpr>);
            tests.push(Arc::new(BinaryExpr::new(
                Arc::clone(column),
                Operator::LtEq,
                lit(high),
            )));
        }
    }
    Ok(tests)
}
