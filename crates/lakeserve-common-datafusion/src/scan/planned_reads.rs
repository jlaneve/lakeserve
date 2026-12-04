use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::parquet::file::metadata::{
    PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader, ParquetMetaDataWriter,
};
use datafusion_common::Result;

/// What planning read of a file it kept after probing its Bloom filters: its metadata, with the
/// page index, and the filter blocks it probed. A scan of the file starts from them instead of
/// reading them again.
#[derive(Debug, Clone)]
pub struct PlannedReads {
    pub metadata: Arc<ParquetMetaData>,
    pub reads: Vec<(Range<u64>, Bytes)>,
}

impl PlannedReads {
    /// The metadata as Parquet writes it at the end of a file, page index included: the form
    /// [`Self::decode_metadata`] reads back.
    pub fn encode_metadata(&self) -> Result<Vec<u8>> {
        let mut out = vec![];
        ParquetMetaDataWriter::new(&mut out, &self.metadata).finish()?;
        Ok(out)
    }

    /// Metadata that [`Self::encode_metadata`] wrote, page index included.
    pub fn decode_metadata(bytes: Bytes) -> Result<ParquetMetaData> {
        Ok(ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::tests::file_with_bloom_filter;

    #[test]
    fn planned_metadata_keeps_its_page_index_through_encoding() -> Result<()> {
        let data = file_with_bloom_filter(0..200_000)?;
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&data)?;
        assert!(
            metadata
                .page_index()
                .is_some_and(|index| index.has_offset_indexes())
        );
        let planned = PlannedReads {
            metadata: Arc::new(metadata),
            reads: vec![],
        };
        let decoded = PlannedReads::decode_metadata(Bytes::from(planned.encode_metadata()?))?;
        assert_eq!(decoded.num_row_groups(), planned.metadata.num_row_groups());
        let indexes = |metadata: &ParquetMetaData| {
            (0..metadata.num_row_groups())
                .flat_map(|group| {
                    let index = metadata.page_index_for_row_group(group);
                    (0..metadata.row_group(group).num_columns())
                        .map(|column| {
                            (
                                index.offset_index(column).cloned(),
                                index.column_index(column).cloned(),
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(indexes(&decoded), indexes(&planned.metadata));
        // Data and filters stay where the file has them.
        let column = decoded.row_group(0).column(0);
        let original = planned.metadata.row_group(0).column(0);
        assert_eq!(column.data_page_offset(), original.data_page_offset());
        assert_eq!(column.bloom_filter_offset(), original.bloom_filter_offset());
        Ok(())
    }
}
