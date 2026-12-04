use std::fmt;
use std::io::Cursor;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use datafusion::arrow::array::{ArrayRef, StringArray};
use datafusion::arrow::compute::concat;
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::ParquetFileReaderFactory;
use datafusion::logical_expr::Operator;
use datafusion::parquet::arrow::ProjectionMask;
use datafusion::parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelector,
};
use datafusion::parquet::arrow::async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder};
use datafusion::parquet::basic::{Encoding, Type as PhysicalType};
use datafusion::parquet::column::page::{Page, PageReader};
use datafusion::parquet::column::reader::ColumnReaderImpl;
use datafusion::parquet::data_type::ByteArrayType;
use datafusion::parquet::errors::Result as ParquetResult;
use datafusion::parquet::file::metadata::{ColumnChunkMetaData, PageIndexPolicy, ParquetMetaData};
use datafusion::parquet::file::reader::{ChunkReader, Length};
use datafusion::parquet::file::serialized_reader::SerializedPageReader;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, LikeExpr, NotExpr};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr, split_conjunction};
use datafusion_common::Result;
use futures::TryStreamExt;
use parquet_format_safe::thrift::protocol::TCompactInputProtocol;
use parquet_format_safe::{PageHeader, PageType};

/// The files of a scan whose columns planning samples, spread over the scan.
pub(super) const SAMPLED_FILES: usize = 4;

/// The most values a sample keeps of a column's dictionary, evenly spaced over it.
const MAX_DICTIONARY_VALUES: usize = 4096;

/// The runs of rows a file's sample reads of a column without a dictionary, spread over its first
/// row group: each run reads about a page per column.
const SAMPLE_RUNS: usize = 4;

/// The rows of each run.
const SAMPLE_RUN_ROWS: usize = 256;

/// Values of some of a file's string columns from its first row group, that filter estimates
/// evaluate predicates on which statistics can't estimate, as PostgreSQL evaluates pattern
/// matches on its column statistics. A column's values are its dictionary, the distinct values
/// the writer met before any fallback to plain encoding, or else runs of its rows.
#[derive(Debug, Default)]
pub struct ColumnSamples(pub Vec<(String, ArrayRef)>);

impl ColumnSamples {
    pub fn get(&self, column: &str) -> Option<&ArrayRef> {
        self.0
            .iter()
            .find_map(|(name, values)| (name == column).then_some(values))
    }
}

/// What planning samples: `columns` of a few files, read by readers of `readers`, the scan's
/// reader factory, so that the pages they read are the scan's own.
#[derive(Clone)]
pub struct Sampling {
    pub columns: Vec<String>,
    pub readers: Arc<dyn ParquetFileReaderFactory>,
}

impl fmt::Debug for Sampling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sampling")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// The string column of `schema` that `conjunct` tests by a pattern or a function, which only
/// its values can estimate: `LIKE`, regular expressions and functions of one string column.
pub fn sampled_column(conjunct: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<Column> {
    let tested = match conjunct.downcast_ref::<NotExpr>() {
        Some(not) => not.arg(),
        None => conjunct,
    };
    if !is_pattern(tested) && !has_function(tested) {
        return None;
    }
    let mut columns = collect_columns(conjunct).into_iter();
    let (Some(column), None) = (columns.next(), columns.next()) else {
        return None;
    };
    let field = schema.fields().get(column.index())?;
    (field.name() == column.name()
        && matches!(
            field.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ))
    .then_some(column)
}

fn is_pattern(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<LikeExpr>().is_some()
        || expr.downcast_ref::<BinaryExpr>().is_some_and(|binary| {
            matches!(
                binary.op(),
                Operator::RegexMatch
                    | Operator::RegexIMatch
                    | Operator::RegexNotMatch
                    | Operator::RegexNotIMatch
                    | Operator::LikeMatch
                    | Operator::ILikeMatch
                    | Operator::NotLikeMatch
                    | Operator::NotILikeMatch
            )
        })
}

fn has_function(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<ScalarFunctionExpr>().is_some()
        || expr.children().into_iter().any(has_function)
}

/// The columns of `schema` whose samples estimate the conjuncts of `predicate`.
pub fn sampled_columns(predicate: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Vec<String> {
    let mut columns = split_conjunction(predicate)
        .into_iter()
        .filter_map(|conjunct| sampled_column(conjunct, schema))
        .map(|column| column.name().to_string())
        .collect::<Vec<_>>();
    columns.sort_unstable();
    columns.dedup();
    columns
}

/// The indexes of the files among `count` whose columns planning samples.
pub(super) fn sampled_files(count: usize) -> impl Iterator<Item = usize> {
    let sampled = count.min(SAMPLED_FILES);
    (0..sampled).map(move |i| i * count / sampled)
}

/// Samples `columns` of `file` from the dictionary pages of its first row group, and returns the
/// columns without one there.
pub(super) async fn sample_dictionaries(
    reader: &mut dyn AsyncFileReader,
    file: &PartitionedFile,
    metadata: &ParquetMetaData,
    columns: &[(String, String)],
) -> Result<(ColumnSamples, Vec<(String, String)>)> {
    let Some(group) = metadata.row_groups().first() else {
        return Ok((ColumnSamples::default(), vec![]));
    };
    let mut samples = vec![];
    let mut without = vec![];
    for (logical, physical) in columns {
        let Some(chunk) = group
            .columns()
            .iter()
            .find(|chunk| chunk.column_path().parts() == std::slice::from_ref(physical))
        else {
            continue;
        };
        match dictionary(reader, file, chunk, group.num_rows()).await? {
            Some(values) => samples.push((logical.clone(), values)),
            None => without.push((logical.clone(), physical.clone())),
        }
    }
    Ok((ColumnSamples(samples), without))
}

/// Up to [`MAX_DICTIONARY_VALUES`] values of the dictionary page of a string column `chunk`, if it
/// has one.
async fn dictionary(
    reader: &mut dyn AsyncFileReader,
    file: &PartitionedFile,
    chunk: &ColumnChunkMetaData,
    rows: i64,
) -> Result<Option<ArrayRef>> {
    let Some(start) = chunk.dictionary_page_offset() else {
        return Ok(None);
    };
    let (Ok(start), Ok(end)) = (
        u64::try_from(start),
        u64::try_from(chunk.data_page_offset()),
    ) else {
        return Ok(None);
    };
    if chunk.column_type() != PhysicalType::BYTE_ARRAY || start >= end {
        return Ok(None);
    }
    let bytes = reader.get_bytes(start..end).await?;
    let range = Arc::new(FileRange {
        start,
        bytes,
        file_size: file.object_meta.size,
    });
    let rows = usize::try_from(rows).unwrap_or(0);
    let page = SerializedPageReader::new(range, chunk, rows, None)?.get_next_page()?;
    Ok(match page {
        Some(Page::DictionaryPage {
            buf,
            num_values,
            encoding: Encoding::PLAIN | Encoding::PLAIN_DICTIONARY,
            ..
        }) => Some(plain_strings(&buf, num_values as usize)),
        _ => None,
    })
}

/// Up to [`MAX_DICTIONARY_VALUES`] of the `count` PLAIN-encoded byte arrays of `buf`, evenly
/// spaced, that are valid UTF-8.
fn plain_strings(buf: &Bytes, count: usize) -> ArrayRef {
    let step = count.div_ceil(MAX_DICTIONARY_VALUES).max(1);
    let mut values = Vec::with_capacity(count.min(MAX_DICTIONARY_VALUES));
    let mut offset = 0;
    for index in 0..count {
        let Some(length) = buf.get(offset..offset + 4).map(|length| {
            u32::from_le_bytes([length[0], length[1], length[2], length[3]]) as usize
        }) else {
            break;
        };
        let Some(value) = buf.get(offset + 4..offset + 4 + length) else {
            break;
        };
        offset += 4 + length;
        if index % step == 0
            && let Ok(value) = std::str::from_utf8(value)
        {
            values.push(value);
        }
    }
    Arc::new(StringArray::from(values))
}

/// Samples `columns` of `file` from runs of rows of its first row group, reading only their pages
/// by the file's page index, or a bounded prefix of a column without an index.
pub(super) async fn sample_rows(
    mut reader: Box<dyn AsyncFileReader>,
    file: &PartitionedFile,
    metadata: Arc<ParquetMetaData>,
    columns: &[(String, String)],
) -> Result<Vec<(String, ArrayRef)>> {
    let Some(group) = metadata.row_groups().first() else {
        return Ok(vec![]);
    };
    if columns.is_empty() {
        return Ok(vec![]);
    }
    if !metadata
        .page_index()
        .is_some_and(|index| index.has_offset_indexes())
    {
        let mut samples = vec![];
        // The entire scan samples at most four files. Share each file's budget
        // between requested columns, including the header probes.
        let budget = (1 << 20) / columns.len();
        for (logical, physical) in columns {
            let Some(chunk) = group
                .columns()
                .iter()
                .find(|chunk| chunk.column_path().parts() == std::slice::from_ref(physical))
            else {
                continue;
            };
            if let Some(values) = first_page_sample(reader.as_mut(), file, chunk, budget).await? {
                samples.push((logical.clone(), values));
            }
        }
        return Ok(samples);
    }
    let schema = metadata.file_metadata().schema_descr();
    let roots = schema
        .root_schema()
        .get_fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| columns.iter().any(|(_, physical)| physical == field.name()))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if roots.is_empty() {
        return Ok(vec![]);
    }
    let mask = ProjectionMask::roots(schema, roots);
    let rows = usize::try_from(group.num_rows()).unwrap_or(0);
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let arrow = ArrowReaderMetadata::try_new(Arc::clone(&metadata), options)?;
    let batches = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, arrow)
        .with_projection(mask)
        .with_row_groups(vec![0])
        .with_row_selection(runs(rows))
        .with_batch_size(SAMPLE_RUNS * SAMPLE_RUN_ROWS)
        .build()?
        .try_collect::<Vec<_>>()
        .await?;
    let mut samples = vec![];
    for (logical, physical) in columns {
        let values = batches
            .iter()
            .filter_map(|batch| batch.column_by_name(physical))
            .map(AsRef::as_ref)
            .collect::<Vec<_>>();
        if !values.is_empty() {
            samples.push((logical.clone(), concat(&values)?));
        }
    }
    Ok(samples)
}

/// Bounded fallback for an unindexed flat string column with no dictionary. Probe only the
/// header and the first data page. Use the normal Parquet value and definition-level decoders.
async fn first_page_sample(
    reader: &mut dyn AsyncFileReader,
    file: &PartitionedFile,
    chunk: &ColumnChunkMetaData,
    budget: usize,
) -> Result<Option<ArrayRef>> {
    let descriptor = chunk.column_descr_ptr();
    if chunk.dictionary_page_offset().is_some()
        || descriptor.max_rep_level() != 0
        || chunk.column_type() != PhysicalType::BYTE_ARRAY
    {
        return Ok(None);
    }
    let (Ok(start), Ok(chunk_len)) = (
        u64::try_from(chunk.data_page_offset()),
        usize::try_from(chunk.compressed_size()),
    ) else {
        return Ok(None);
    };
    let available =
        usize::try_from(file.object_meta.size.saturating_sub(start)).unwrap_or(usize::MAX);
    let limit = budget.min(available).min(chunk_len);
    if limit == 0 {
        return Ok(None);
    }
    let prefix = reader
        .get_bytes(start..start + limit.min(4096) as u64)
        .await?;
    let Some((size, levels)) = first_page_size(&prefix, limit) else {
        return Ok(None);
    };
    let bytes = if size <= prefix.len() {
        prefix.slice(..size)
    } else {
        let rest = reader
            .get_bytes(start + prefix.len() as u64..start + size as u64)
            .await?;
        let mut bytes = BytesMut::with_capacity(size);
        bytes.extend_from_slice(&prefix);
        bytes.extend_from_slice(&rest);
        bytes.freeze()
    };
    let range = Arc::new(FileRange {
        start,
        bytes,
        file_size: file.object_meta.size,
    });
    let pages = SerializedPageReader::new(range, chunk, levels, None)?;
    let mut decoder = ColumnReaderImpl::<ByteArrayType>::new(descriptor.clone(), Box::new(pages));
    let mut values = vec![];
    let mut definitions = vec![];
    let (rows, _, _) = decoder.read_records(
        levels.min(SAMPLE_RUN_ROWS),
        Some(&mut definitions),
        None,
        &mut values,
    )?;
    let mut strings = values.iter();
    let mut out = Vec::with_capacity(rows);
    if descriptor.max_def_level() == 0 {
        definitions.resize(rows, 0);
    }
    for level in definitions {
        if level < descriptor.max_def_level() {
            out.push(None);
        } else {
            let Some(value) = strings.next().and_then(|value| value.as_utf8().ok()) else {
                return Ok(None);
            };
            out.push(Some(value));
        }
    }
    Ok(Some(Arc::new(StringArray::from(out))))
}

/// Total first-page bytes (including the header) and flat row count. Declining a page
/// outside either budget leaves the selectivity estimator's ordinary fallback in place.
fn first_page_size(prefix: &[u8], limit: usize) -> Option<(usize, usize)> {
    let mut cursor = Cursor::new(prefix);
    let header =
        PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut cursor, 16384))
            .ok()?;
    let levels = match header.type_ {
        PageType::DATA_PAGE => header.data_page_header.map(|page| page.num_values),
        PageType::DATA_PAGE_V2 => header.data_page_header_v2.map(|page| page.num_values),
        _ => None,
    };
    let levels = levels.filter(|levels| (1..=1_048_576).contains(levels))?;
    let payload = usize::try_from(header.compressed_page_size).ok()?;
    let size = cursor.position() as usize + payload;
    if size > limit || !(1..=4_194_304).contains(&header.uncompressed_page_size) {
        return None;
    }
    Some((size, levels as usize))
}

/// [`SAMPLE_RUNS`] runs of [`SAMPLE_RUN_ROWS`] rows spread over `rows` rows, or all of them.
fn runs(rows: usize) -> RowSelection {
    if rows <= SAMPLE_RUNS * SAMPLE_RUN_ROWS {
        return RowSelection::from(vec![RowSelector::select(rows)]);
    }
    let mut selectors = vec![];
    let mut end = 0;
    for run in 0..SAMPLE_RUNS {
        let start = run * rows / SAMPLE_RUNS;
        selectors.push(RowSelector::skip(start - end));
        selectors.push(RowSelector::select(SAMPLE_RUN_ROWS));
        end = start + SAMPLE_RUN_ROWS;
    }
    selectors.push(RowSelector::skip(rows - end));
    RowSelection::from(selectors)
}

/// A byte range of a file, read by file offsets.
struct FileRange {
    start: u64,
    bytes: Bytes,
    file_size: u64,
}

impl Length for FileRange {
    fn len(&self) -> u64 {
        self.file_size
    }
}

impl ChunkReader for FileRange {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        self.bytes.get_read(start.saturating_sub(self.start))
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        self.bytes
            .get_bytes(start.saturating_sub(self.start), length)
    }
}

#[cfg(test)]
mod tests {
    use parquet_format_safe::thrift::protocol::TCompactOutputProtocol;
    use parquet_format_safe::{DataPageHeader, Encoding, PageHeader, PageType};

    use super::first_page_size;

    #[test]
    fn header_limits_apply_before_fetching_or_decompressing_a_page()
    -> parquet_format_safe::thrift::Result<()> {
        let encode = |raw, compressed, rows| -> parquet_format_safe::thrift::Result<Vec<u8>> {
            let data =
                DataPageHeader::new(rows, Encoding::PLAIN, Encoding::RLE, Encoding::RLE, None);
            let header = PageHeader::new(
                PageType::DATA_PAGE,
                raw,
                compressed,
                None,
                data,
                None,
                None,
                None,
            );
            let mut bytes = vec![];
            header.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
            Ok(bytes)
        };
        let header = encode(1000, 250, 128)?;
        let size = header.len() + 250;
        assert_eq!(first_page_size(&header, size), Some((size, 128)));
        assert_eq!(first_page_size(&header, size - 1), None);
        assert_eq!(first_page_size(&encode(4_194_305, 250, 128)?, 4096), None);
        assert_eq!(first_page_size(&encode(1000, 250, 1_048_577)?, 4096), None);
        assert_eq!(first_page_size(&header[..3], 4096), None);
        Ok(())
    }
}
