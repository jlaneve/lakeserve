mod job_runner;
mod server;

use datafusion::common::Result;
use datafusion::common::config::ParquetOptions;
use datafusion::common::parquet_config::{DFParquetWriterVersion, DFTimeUnit};
use datafusion::prelude::SessionContext;
pub use job_runner::SessionJobRunnerFactory;
use lakeserve_common::config::{ParquetConfig, ParquetWriterVersion, TemporaryFileCompression};
pub use server::{ServerSessionFactory, ServerSessionInfo, ServerSessionMutator};

/// Creates the sessions of a server, in the tasks of the requests that need them.
pub trait SessionFactory<I>: Send + Sync {
    /// A DataFusion [`SessionContext`] for `info`, opaque session-specific information.
    fn create(&self, info: I) -> Result<SessionContext>;
}

fn temporary_file_compression(
    compression: TemporaryFileCompression,
) -> datafusion::common::config::SpillCompression {
    use datafusion::common::config::SpillCompression;

    match compression {
        TemporaryFileCompression::Uncompressed => SpillCompression::Uncompressed,
        TemporaryFileCompression::Lz4Frame => SpillCompression::Lz4Frame,
        TemporaryFileCompression::Zstd => SpillCompression::Zstd,
    }
}

/// Sets the Parquet options of the server's sessions from `config`.
fn apply_parquet_config(parquet: &mut ParquetOptions, config: &ParquetConfig) -> Result<()> {
    parquet.created_by = concat!("lakeserve version ", env!("CARGO_PKG_VERSION")).into();
    parquet.enable_page_index = config.enable_page_index;
    parquet.pruning = config.pruning;
    parquet.skip_metadata = config.skip_metadata;
    parquet.metadata_size_hint = config.metadata_size_hint;
    parquet.pushdown_filters = config.pushdown_filters;
    parquet.adaptive_row_filters = config.adaptive_row_filters;
    parquet.verified_join_probe = config.verified_join_probe;
    parquet.reorder_filters = config.reorder_filters;
    parquet.schema_force_view_types = config.schema_force_view_types;
    parquet.binary_as_string = config.binary_as_string;
    parquet.max_predicate_cache_size = Some(config.max_predicate_cache_size);
    parquet.coerce_int96 = Some(DFTimeUnit::Microsecond);
    parquet.data_pagesize_limit = config.data_page_size_limit;
    parquet.write_batch_size = config.write_batch_size;
    parquet.writer_version = match config.writer_version {
        ParquetWriterVersion::V1_0 => DFParquetWriterVersion::V1_0,
        ParquetWriterVersion::V2_0 => DFParquetWriterVersion::V2_0,
    };
    parquet.skip_arrow_metadata = config.skip_arrow_metadata;
    parquet.compression = Some(config.compression.parse()?);
    parquet.dictionary_enabled = Some(config.dictionary_enabled);
    parquet.dictionary_page_size_limit = config.dictionary_page_size_limit;
    parquet.statistics_enabled = Some(config.statistics_enabled.parse()?);
    parquet.max_row_group_size = config.max_row_group_size;
    parquet.column_index_truncate_length = config.column_index_truncate_length;
    parquet.statistics_truncate_length = config.statistics_truncate_length;
    parquet.data_page_row_count_limit = config.data_page_row_count_limit;
    parquet.encoding = config.encoding.as_deref().map(str::parse).transpose()?;
    parquet.bloom_filter_on_read = config.bloom_filter_on_read;
    parquet.bloom_filter_on_write = config.bloom_filter_on_write;
    parquet.bloom_filter_fpp = Some(config.bloom_filter_fpp);
    parquet.bloom_filter_ndv = config.bloom_filter_ndv;
    parquet.allow_single_file_parallelism = config.allow_single_file_parallelism;
    parquet.maximum_parallel_row_group_writers = config.maximum_parallel_row_group_writers;
    parquet.maximum_buffered_record_batches_per_stream =
        config.maximum_buffered_record_batches_per_stream;
    parquet.content_defined_chunking.enabled = config.content_defined_chunking.enabled;
    parquet.content_defined_chunking.min_chunk_size =
        config.content_defined_chunking.min_chunk_size;
    parquet.content_defined_chunking.max_chunk_size =
        config.content_defined_chunking.max_chunk_size;
    parquet.content_defined_chunking.norm_level = config.content_defined_chunking.norm_level;
    Ok(())
}
