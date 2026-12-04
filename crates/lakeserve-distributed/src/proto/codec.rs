use std::collections::HashMap;
use std::convert::TryInto;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, LazyLock};

use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::common::config::{CsvOptions, TableParquetOptions};
use datafusion::common::key_summary::KeySummary;
use datafusion::common::parsers::CompressionTypeVariant;
use datafusion::common::{
    Constraint, Constraints, JoinSide, Result, ScalarValue, Statistics, plan_datafusion_err,
    plan_err,
};
use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::{
    ArrowSource, FileGroup, FileScanConfig, FileScanConfigBuilder, FileSink, FileSinkConfig,
    FileSource, JsonSource, ParquetSource,
};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::execution::{SessionStateDefaults, TaskContext};
use datafusion::functions::core::coalesce::CoalesceFunc;
use datafusion::functions::core::greatest::GreatestFunc;
use datafusion::functions::core::input_file_name::InputFileNameFunc;
use datafusion::functions::core::least::LeastFunc;
use datafusion::functions::core::overlay::OverlayFunc;
use datafusion::functions::core::with_metadata::WithMetadataFunc;
use datafusion::functions::string::repeat::RepeatFunc;
use datafusion::functions_nested::extract::ArrayElement;
use datafusion::functions_nested::map_extract::MapExtract;
use datafusion::functions_window::cume_dist::cume_dist_udwf;
use datafusion::functions_window::lead_lag::{lag_udwf, lead_udwf};
use datafusion::functions_window::nth_value::{first_value_udwf, last_value_udwf, nth_value_udwf};
use datafusion::functions_window::rank::{dense_rank_udwf, percent_rank_udwf, rank_udwf};
use datafusion::functions_window::row_number::row_number_udwf;
use datafusion::logical_expr::{AggregateUDF, ScalarUDF, WindowUDF};
use datafusion::optimizer::aggregate_state::{AggregateMerge, AggregateState};
use datafusion::parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use datafusion::physical_expr::equivalence::{EquivalenceClass, EquivalenceGroup};
use datafusion::physical_expr::expressions::{Column, KeySetExpr, LambdaExpr, LambdaVariable};
use datafusion::physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion::physical_expr::{
    AcrossPartitions, ConstExpr, EquivalenceProperties, LexOrdering, LexRequirement, Partitioning,
    PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx;
use datafusion::physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::joins::SortMergeJoinExec;
use datafusion::physical_plan::joins::utils::{ColumnIndex, JoinFilter};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::recursive_query::RecursiveQueryExec;
use datafusion::physical_plan::sorts::partitioned_topk::{PartitionedTopKExec, WindowFnKind};
use datafusion::physical_plan::work_table::WorkTableExec;
use datafusion::physical_plan::{ExecutionPlan, PlanProperties};
use datafusion_proto::generated::datafusion_common as gen_datafusion_common;
use datafusion_proto::physical_plan::from_proto::{
    parse_physical_sort_exprs, parse_protobuf_file_scan_config, parse_protobuf_partitioning,
};
use datafusion_proto::physical_plan::to_proto::{
    serialize_file_scan_config, serialize_partitioning, serialize_physical_sort_exprs,
};
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::{JoinType as ProtoJoinType, PhysicalSortExprNode};
use datafusion_spark::function::aggregate::try_sum::SparkTrySum;
use datafusion_spark::function::array::shuffle::SparkShuffle;
use datafusion_spark::function::bitmap::bitmap_count::BitmapCount;
use datafusion_spark::function::bitwise::bit_count::SparkBitCount;
use datafusion_spark::function::bitwise::bit_get::SparkBitGet;
use datafusion_spark::function::bitwise::bitwise_not::SparkBitwiseNot;
use datafusion_spark::function::datetime::make_dt_interval::SparkMakeDtInterval;
use datafusion_spark::function::datetime::make_interval::SparkMakeInterval;
use datafusion_spark::function::hash::crc32::SparkCrc32;
use datafusion_spark::function::hash::murmur3::SparkMurmur3Hash;
use datafusion_spark::function::hash::sha1::SparkSha1;
use datafusion_spark::function::hash::xxhash64::SparkXxhash64;
use datafusion_spark::function::json::json_tuple::JsonTuple;
use datafusion_spark::function::map::map_from_arrays::MapFromArrays;
use datafusion_spark::function::map::map_from_entries::MapFromEntries;
use datafusion_spark::function::math::expm1::SparkExpm1;
use datafusion_spark::function::math::hex::SparkHex;
use datafusion_spark::function::math::width_bucket::SparkWidthBucket;
use datafusion_spark::function::string::elt::SparkElt;
use datafusion_spark::function::string::format_string::FormatStringFunc;
use datafusion_spark::function::string::length::SparkLengthFunc;
use datafusion_spark::function::string::luhn_check::SparkLuhnCheck;
use datafusion_spark::function::url::try_url_decode::TryUrlDecode;
use datafusion_spark::function::url::url_decode::UrlDecode;
use datafusion_spark::function::url::url_encode::UrlEncode;
use lakeserve_catalog_system::physical_plan::SystemTableExec;
use lakeserve_common_datafusion::array::record_batch::{read_record_batches, write_record_batches};
use lakeserve_common_datafusion::catalog::{
    CatalogPartitionField, LakehouseExecutionContext, PartitionTransform,
};
use lakeserve_common_datafusion::command::CommandOutput;
use lakeserve_common_datafusion::input_file::{
    InputFileBlockLengthFunc, InputFileBlockStartFunc, InputFileMetadataSource,
};
use lakeserve_common_datafusion::scan::parquet_reader_factory;
use lakeserve_common_datafusion::schema_evolution::{
    SchemaEvolutionCastColumnExpr, SchemaEvolutionDefaultExpr,
    SchemaEvolutionPhysicalExprAdapterFactoryWithMatching, SchemaEvolutionTimezoneMode,
    StructFieldMatching,
};
use lakeserve_data_source::formats::binary::source::BinarySource;
use lakeserve_data_source::formats::csv::CsvSource;
use lakeserve_data_source::formats::noop::NoopSinkExec;
use lakeserve_data_source::formats::text::source::TextSource;
use lakeserve_data_source::formats::text::writer::{TextSink, TextWriterOptions};
use lakeserve_data_source::listing::delete::FileDeleteExec;
use lakeserve_function::aggregate::approx_percentile::{
    PercentileAlgorithm, PercentileSpec, SparkApproxPercentile,
};
use lakeserve_function::aggregate::approx_top_k::{
    SparkApproxTopK, SparkApproxTopKAccumulate, SparkApproxTopKCombine, SparkApproxTopKEstimate,
};
use lakeserve_function::aggregate::avg::{SparkAvg, spark_avg_udaf};
use lakeserve_function::aggregate::bitmap_and_agg::BitmapAndAggFunction;
use lakeserve_function::aggregate::bitmap_construct_agg::BitmapConstructAggFunction;
use lakeserve_function::aggregate::bitmap_or_agg::BitmapOrAggFunction;
use lakeserve_function::aggregate::checked_sum::CheckedSum;
use lakeserve_function::aggregate::collect_set::SparkCollectSet;
use lakeserve_function::aggregate::count_min_sketch::CountMinSketchFunction;
use lakeserve_function::aggregate::grouping_id::GroupingIdFunction;
use lakeserve_function::aggregate::histogram_numeric::HistogramNumericFunction;
use lakeserve_function::aggregate::hll_sketch::{HllSketchAggFunction, HllUnionAggFunction};
use lakeserve_function::aggregate::kll_sketch::{
    KllOperation, KllType, SparkKllAggregate, SparkKllFunction,
};
use lakeserve_function::aggregate::kurtosis::KurtosisFunction;
use lakeserve_function::aggregate::max_min_by::{MaxByFunction, MinByFunction};
use lakeserve_function::aggregate::mode::ModeFunction;
use lakeserve_function::aggregate::percentile::PercentileFunction;
use lakeserve_function::aggregate::percentile_disc::PercentileDisc;
use lakeserve_function::aggregate::product::ProductFunction;
use lakeserve_function::aggregate::regr::{Regr, RegrType};
use lakeserve_function::aggregate::schema_of_variant_agg::SchemaOfVariantAggFunction;
use lakeserve_function::aggregate::skewness::SkewnessFunc;
use lakeserve_function::aggregate::theta_sketch::{
    ThetaIntersectionAggFunction, ThetaSketchAggFunction, ThetaUnionAggFunction,
};
use lakeserve_function::aggregate::try_avg::TryAvgFunction;
use lakeserve_function::aggregate::tuple_sketch::TupleSketchAggregate;
use lakeserve_function::aggregate::vector::avg::VectorAvg;
use lakeserve_function::aggregate::vector_sum::VectorSum;
use lakeserve_function::scalar::array::array_intersect::ArrayIntersect;
use lakeserve_function::scalar::array::array_position::SparkArrayPosition;
use lakeserve_function::scalar::array::arrays_zip::ArraysZip;
use lakeserve_function::scalar::array::spark_array::SparkArray;
use lakeserve_function::scalar::array::spark_array_compact::SparkArrayCompact;
use lakeserve_function::scalar::array::spark_array_item_with_position::ArrayItemWithPosition;
use lakeserve_function::scalar::array::spark_array_min_max::{ArrayMax, ArrayMin};
use lakeserve_function::scalar::array::spark_sequence::SparkSequence;
use lakeserve_function::scalar::array_struct_field::ArrayStructField;
use lakeserve_function::scalar::collection::spark_concat::SparkConcat;
use lakeserve_function::scalar::collection::spark_reverse::SparkReverse;
use lakeserve_function::scalar::correlation_cast::CorrelationCast;
use lakeserve_function::scalar::csv::SparkSchemaOfCsv;
use lakeserve_function::scalar::csv::spark_from_csv::SparkFromCSV;
use lakeserve_function::scalar::csv::spark_to_csv::SparkToCsv;
use lakeserve_function::scalar::datetime::convert_tz::{ConvertTz, ConvertTzMode};
use lakeserve_function::scalar::datetime::negate_duration::NegateDuration;
use lakeserve_function::scalar::datetime::spark_date::SparkDate;
use lakeserve_function::scalar::datetime::spark_date_format::SparkDateFormat;
use lakeserve_function::scalar::datetime::spark_date_part::SparkDatePart;
use lakeserve_function::scalar::datetime::spark_date_trunc::SparkDateTrunc;
use lakeserve_function::scalar::datetime::spark_interval::{
    SparkCalendarInterval, SparkDayTimeInterval, SparkDayTimeIntervalToCalendarInterval,
    SparkYearMonthInterval, YearMonthIntervalMonths,
};
use lakeserve_function::scalar::datetime::spark_last_day::SparkLastDay;
use lakeserve_function::scalar::datetime::spark_make_time::SparkMakeTime;
use lakeserve_function::scalar::datetime::spark_make_timestamp_ntz::SparkMakeTimestampNtz;
use lakeserve_function::scalar::datetime::spark_make_ym_interval::SparkMakeYmInterval;
use lakeserve_function::scalar::datetime::spark_next_day::SparkNextDay;
use lakeserve_function::scalar::datetime::spark_time::SparkTime;
use lakeserve_function::scalar::datetime::spark_time_bucket::SparkTimeBucket;
use lakeserve_function::scalar::datetime::spark_time_diff::SparkTimeDiff;
use lakeserve_function::scalar::datetime::spark_time_trunc::SparkTimeTrunc;
use lakeserve_function::scalar::datetime::spark_timestamp::SparkTimestamp;
use lakeserve_function::scalar::datetime::spark_timestamp_add_interval::SparkTimestampAddInterval;
use lakeserve_function::scalar::datetime::spark_trunc::SparkTrunc;
use lakeserve_function::scalar::datetime::spark_unix_timestamp::SparkUnixTimestamp;
use lakeserve_function::scalar::datetime::spark_window_buckets::SparkWindowBuckets;
use lakeserve_function::scalar::datetime::spark_year::SparkYear;
use lakeserve_function::scalar::datetime::timestamp_now::TimestampNow;
use lakeserve_function::scalar::drop_struct_field::DropStructField;
use lakeserve_function::scalar::explode::{Explode, explode_name_to_kind};
use lakeserve_function::scalar::geo::st_asbinary::StAsBinary;
use lakeserve_function::scalar::geo::st_geogfromwkb::StGeogFromWKB;
use lakeserve_function::scalar::geo::st_geomfromwkb::StGeomFromWKB;
use lakeserve_function::scalar::json::{
    JsonObjectKeys, SparkFromJson, SparkSchemaOfJson, SparkToJson,
};
use lakeserve_function::scalar::map::map_entries::SparkMapEntries;
use lakeserve_function::scalar::map::map_from::{SparkMapFromArrays, SparkMapFromEntries};
use lakeserve_function::scalar::map::str_to_map::StrToMap;
use lakeserve_function::scalar::math::rand_poisson::RandPoisson;
use lakeserve_function::scalar::math::randn::Randn;
use lakeserve_function::scalar::math::random::Random;
use lakeserve_function::scalar::math::spark_abs::SparkAbs;
use lakeserve_function::scalar::math::spark_bin::SparkBin;
use lakeserve_function::scalar::math::spark_ceil_floor::{SparkCeil, SparkFloor};
use lakeserve_function::scalar::math::spark_checked_arithmetic::SparkCheckedArithmetic;
use lakeserve_function::scalar::math::spark_conv::SparkConv;
use lakeserve_function::scalar::math::spark_decimal_arithmetic::{
    DecimalOperation, SparkDecimalArithmetic,
};
use lakeserve_function::scalar::math::spark_decimal_divide::SparkDecimalDivide;
use lakeserve_function::scalar::math::spark_div::SparkDiv;
use lakeserve_function::scalar::math::spark_isnan::SparkIsNan;
use lakeserve_function::scalar::math::spark_negative::SparkNegative;
use lakeserve_function::scalar::math::spark_pmod::SparkPmod;
use lakeserve_function::scalar::math::spark_round::SparkRound;
use lakeserve_function::scalar::math::spark_signum::SparkSignum;
use lakeserve_function::scalar::math::spark_sqrt::SparkSqrt;
use lakeserve_function::scalar::math::spark_try_add::SparkTryAdd;
use lakeserve_function::scalar::math::spark_try_div::SparkTryDiv;
use lakeserve_function::scalar::math::spark_try_mod::SparkTryMod;
use lakeserve_function::scalar::math::spark_try_mult::SparkTryMult;
use lakeserve_function::scalar::math::spark_try_subtract::SparkTrySubtract;
use lakeserve_function::scalar::math::spark_unhex::SparkUnHex;
use lakeserve_function::scalar::math::spark_uniform::SparkUniform;
use lakeserve_function::scalar::misc::hll_sketch::{HllSketchEstimateFunction, HllUnionFunction};
use lakeserve_function::scalar::misc::raise_error::RaiseError;
use lakeserve_function::scalar::misc::scalar_subquery_result::ScalarSubqueryResult;
use lakeserve_function::scalar::misc::spark_aes::{
    SparkAESDecrypt, SparkAESEncrypt, SparkTryAESDecrypt, SparkTryAESEncrypt,
};
use lakeserve_function::scalar::misc::theta_sketch::{
    ThetaDifferenceFunction, ThetaIntersectionFunction, ThetaSketchEstimateFunction,
    ThetaUnionFunction,
};
use lakeserve_function::scalar::misc::tuple_sketch::TupleSketchFunction;
use lakeserve_function::scalar::misc::version::SparkVersion;
use lakeserve_function::scalar::mixed_numeric::MixedNumeric;
use lakeserve_function::scalar::multi_expr::MultiExpr;
use lakeserve_function::scalar::normalize_float_keys::NormalizeFloatKeys;
use lakeserve_function::scalar::predicate::rewrite_like_pattern::RewriteLikePatternFunc;
use lakeserve_function::scalar::spark_cast_string_to_int32::SparkCastStringToInt32;
use lakeserve_function::scalar::spark_numeric_cast::SparkNumericCast;
use lakeserve_function::scalar::spark_string_to_decimal::SparkStringToDecimal;
use lakeserve_function::scalar::spark_struct_rename::SparkStructRename;
use lakeserve_function::scalar::spark_to_string::{SparkToLargeUtf8, SparkToUtf8, SparkToUtf8View};
use lakeserve_function::scalar::string::format_number::FormatNumber;
use lakeserve_function::scalar::string::levenshtein::Levenshtein;
use lakeserve_function::scalar::string::make_valid_utf8::MakeValidUtf8;
use lakeserve_function::scalar::string::randstr::Randstr;
use lakeserve_function::scalar::string::soundex::Soundex;
use lakeserve_function::scalar::string::spark_base64::{SparkBase64, SparkUnbase64};
use lakeserve_function::scalar::string::spark_binary_pad::SparkBinaryPad;
use lakeserve_function::scalar::string::spark_binary_substring::SparkBinarySubstring;
use lakeserve_function::scalar::string::spark_chr::SparkChr;
use lakeserve_function::scalar::string::spark_concat_ws::SparkConcatWs;
use lakeserve_function::scalar::string::spark_encode_decode::{SparkDecode, SparkEncode};
use lakeserve_function::scalar::string::spark_initcap::SparkInitcap;
use lakeserve_function::scalar::string::spark_length::{SparkBitLength, SparkOctetLength};
use lakeserve_function::scalar::string::spark_mask::SparkMask;
use lakeserve_function::scalar::string::spark_quote::SparkQuote;
use lakeserve_function::scalar::string::spark_regex::{SparkRegex, SparkRegexKind};
use lakeserve_function::scalar::string::spark_regexp_extract_all::{
    SparkRegexpExtract, SparkRegexpExtractAll,
};
use lakeserve_function::scalar::string::spark_sentences::SparkSentences;
use lakeserve_function::scalar::string::spark_split::SparkSplit;
use lakeserve_function::scalar::string::spark_to_binary::{SparkToBinary, SparkTryToBinary};
use lakeserve_function::scalar::string::spark_to_char::SparkToChar;
use lakeserve_function::scalar::string::spark_to_number::SparkToNumber;
use lakeserve_function::scalar::struct_function::StructFunction;
use lakeserve_function::scalar::update_struct_field::UpdateStructField;
use lakeserve_function::scalar::url::parse_url::ParseUrl;
use lakeserve_function::scalar::url::spark_try_parse_url::SparkTryParseUrl;
use lakeserve_function::scalar::variant::spark_cast_to_variant::SparkCastToVariant;
use lakeserve_function::scalar::variant::spark_is_variant_null::SparkIsVariantNullUdf;
use lakeserve_function::scalar::variant::spark_parse_json::SparkParseJson;
use lakeserve_function::scalar::variant::spark_schema_of_variant::SparkSchemaOfVariantUdf;
use lakeserve_function::scalar::variant::spark_to_variant_object::SparkToVariantObjectUdf;
use lakeserve_function::scalar::variant::spark_variant_explode::SparkVariantExplodeUdf;
use lakeserve_function::scalar::variant::spark_variant_get::SparkVariantGet;
use lakeserve_function::scalar::variant::spark_variant_to_json::SparkVariantToJsonUdf;
use lakeserve_function::scalar::vector::cosine_similarity::VectorCosineSimilarity;
use lakeserve_function::scalar::vector::inner_product::VectorInnerProduct;
use lakeserve_function::scalar::vector::l2_distance::VectorL2Distance;
use lakeserve_function::scalar::vector::norm::VectorNorm;
use lakeserve_function::scalar::vector::normalize::VectorNormalize;
use lakeserve_function::scalar::xml::from_xml::SparkFromXml;
use lakeserve_function::scalar::xml::to_xml::SparkToXml;
use lakeserve_function::scalar::xml::xpath::Xpath;
use lakeserve_function::scalar::xml::xpath_typed::{XpathTyped, xpath_typed_name_to_kind};
use lakeserve_function::window::{SparkFirstLastValue, SparkFirstLastValueKind, SparkNtile};
use lakeserve_iceberg::physical_plan::{
    IcebergCommitExec, IcebergDeleteApplyExec, IcebergDiscoveryExec,
    IcebergEqualityDeleteWriterExec, IcebergManifestScanExec, IcebergMergeMetadataExec,
    IcebergMetadataRelationExec, IcebergMetadataScanExec, IcebergPartitionTransformExpr,
    IcebergProcedureExec, IcebergScanByDataFilesExec, IcebergWriterExec,
};
use lakeserve_iceberg::position_deletes::{PositionDeleteReader, PositionDeletes};
use lakeserve_iceberg::spec::Transform as IcebergTransform;
use lakeserve_iceberg::{IcebergWriteContext, IcebergWriterExecOptions, SnapshotUpdateKind};
use lakeserve_logical_plan::range::Range;
use lakeserve_logical_plan::show_string::{ShowStringFormat, ShowStringStyle};
use lakeserve_physical_plan::barrier::BarrierExec;
use lakeserve_physical_plan::catalog_command::CatalogCommandExec;
use lakeserve_physical_plan::coalesce::CoalesceExec;
use lakeserve_physical_plan::data_source::RemoteDataSourceExec;
use lakeserve_physical_plan::lake_procedure::LakeProcedureExec;
use lakeserve_physical_plan::merge_cardinality_check::MergeCardinalityCheckExec;
use lakeserve_physical_plan::monotonic_id::MonotonicIdExec;
use lakeserve_physical_plan::range::RangeExec;
use lakeserve_physical_plan::remote_checkpoint::{
    CheckpointDataSource, RemoteCheckpointCommitExec, RemoteCheckpointWriteExec,
};
use lakeserve_physical_plan::schema_pivot::SchemaPivotExec;
use lakeserve_physical_plan::show_string::ShowStringExec;
use lakeserve_physical_plan::spark_partition_id::SparkPartitionIdExec;
use lakeserve_source::datasource::PhysicalSinkMode;
use lakeserve_source::lakeprocedure::LakeProcedureRootPlacement;
use lakeserve_system_store::catalog::SystemTable;
use prost::Message;
use serde::Serialize;
use serde::de::DeserializeOwned;
use url::Url;

use crate::partitioned_union::PartitionedUnionExec;
use crate::proto::decode::{
    try_decode_field_ref, try_decode_message, try_decode_physical_expr_with_converter,
    try_decode_physical_plan_with_converter, try_decode_schema,
};
#[cfg(test)]
use crate::proto::decode::{try_decode_physical_expr, try_decode_physical_plan};
use crate::proto::encode::{
    physical_expr_to_proto_with_converter, try_encode_field_ref, try_encode_message,
    try_encode_physical_expr_with_converter, try_encode_physical_plan_with_converter,
    try_encode_schema,
};
#[cfg(test)]
use crate::proto::encode::{try_encode_physical_expr, try_encode_physical_plan};
use crate::proto::r#gen;
use crate::proto::r#gen::extended_aggregate_udf::UdafKind;
use crate::proto::r#gen::extended_physical_expr_node::ExprKind;
use crate::proto::r#gen::extended_physical_plan_node::NodeKind;
use crate::proto::r#gen::extended_scalar_udf::UdfKind;
use crate::proto::r#gen::extended_window_udf::UdwfKind;
use crate::proto::r#gen::{
    CastColumnExprNode, ExtendedAggregateUdf, ExtendedPhysicalExprNode, ExtendedPhysicalPlanNode,
    ExtendedScalarUdf, ExtendedWindowUdf, IcebergPartitionTransformExprNode, LambdaExprNode,
    LambdaVariableExprNode,
};
use crate::stage_input::StageInputExec;

mod expressions;
mod functions;
mod helpers;
mod plan_decode;
mod plan_encode;

pub struct RemoteExecutionCodec;

impl Debug for RemoteExecutionCodec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "RemoteExecutionCodec")
    }
}

impl PhysicalExtensionCodec for RemoteExecutionCodec {
    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.decode_plan(buf, inputs, ctx, proto_converter)
    }

    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        self.encode_plan(node, buf, proto_converter)
    }

    fn try_decode_udf(&self, name: &str, buf: &[u8]) -> Result<Arc<ScalarUDF>> {
        self.decode_udf(name, buf)
    }

    fn try_encode_udf(&self, node: &ScalarUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.encode_udf(node, buf)
    }

    fn try_decode_udaf(&self, name: &str, buf: &[u8]) -> Result<Arc<AggregateUDF>> {
        self.decode_udaf(name, buf)
    }

    fn try_encode_udaf(&self, node: &AggregateUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.encode_udaf(node, buf)
    }

    fn try_decode_udwf(&self, name: &str, buf: &[u8]) -> Result<Arc<WindowUDF>> {
        self.decode_udwf(name, buf)
    }

    fn try_encode_udwf(&self, node: &WindowUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.encode_udwf(node, buf)
    }

    fn try_decode_expr(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn PhysicalExpr>],
        ctx: &PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        self.decode_expr(buf, inputs, ctx)
    }

    fn try_encode_expr(
        &self,
        node: &Arc<dyn PhysicalExpr>,
        buf: &mut Vec<u8>,
        ctx: &PhysicalExprEncodeCtx<'_>,
    ) -> Result<()> {
        self.encode_expr(node, buf, ctx)
    }
}

#[cfg(test)]
mod tests;
