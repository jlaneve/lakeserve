/// Spark orders NaNs above all numbers. Break ties between their representations,
/// and between signed zeros, so a cached percentile or mode has a stable bit pattern.
fn float_order<T: datafusion::arrow::array::ArrowNativeTypeOp>(a: T, b: T) -> std::cmp::Ordering {
    let nan = |value: T| value.partial_cmp(&value).is_none();
    nan(a).cmp(&nan(b)).then_with(|| a.compare(b))
}

pub mod approx_percentile;
pub mod approx_top_k;
pub mod avg;
pub mod bitmap_and_agg;
pub mod bitmap_construct_agg;
pub mod bitmap_or_agg;
pub mod checked_sum;
pub mod collect_set;
pub mod count_min_sketch;
pub mod grouping_id;
pub mod histogram_numeric;
pub mod hll_sketch;
pub mod iceberg_column_statistics;
pub mod iceberg_frequent_items;
pub mod iceberg_theta_sketch;
mod iceberg_value;
pub mod kll_sketch;
pub mod kurtosis;
pub mod max_min_by;
pub mod mode;
pub mod percentile;
pub mod percentile_disc;
pub mod percentile_disc_groups;
pub mod product;
pub mod regr;
pub mod schema_of_variant_agg;
pub mod skewness;
pub mod theta_sketch;
pub mod try_avg;
pub mod tuple_sketch;
pub mod utils;
pub mod vector;
pub mod vector_sum;

#[cfg(test)]
mod tests {
    use datafusion::logical_expr::AggregateUDF;
    use datafusion::logical_expr::utils::AggregateOrderSensitivity;

    use super::avg::SparkAvg;
    use super::bitmap_and_agg::BitmapAndAggFunction;
    use super::bitmap_construct_agg::BitmapConstructAggFunction;
    use super::bitmap_or_agg::BitmapOrAggFunction;
    use super::count_min_sketch::CountMinSketchFunction;
    use super::grouping_id::GroupingIdFunction;
    use super::histogram_numeric::HistogramNumericFunction;
    use super::hll_sketch::{HllSketchAggFunction, HllUnionAggFunction};
    use super::iceberg_theta_sketch::IcebergThetaSketchFunction;
    use super::kurtosis::KurtosisFunction;
    use super::max_min_by::{MaxByFunction, MinByFunction};
    use super::mode::ModeFunction;
    use super::percentile::PercentileFunction;
    use super::percentile_disc::PercentileDisc;
    use super::product::ProductFunction;
    use super::regr::{Regr, RegrType};
    use super::schema_of_variant_agg::SchemaOfVariantAggFunction;
    use super::skewness::SkewnessFunc;
    use super::theta_sketch::{
        ThetaIntersectionAggFunction, ThetaSketchAggFunction, ThetaUnionAggFunction,
    };
    use super::try_avg::TryAvgFunction;
    use super::vector::avg::VectorAvg;
    use super::vector_sum::VectorSum;

    /// The rows of a plan are kept for the queries to come only if they are the one result of
    /// the rows that it reads, and an aggregate is taken to give one of several unless it says
    /// that the order of its rows is nothing to it. One that adds floating-point numbers says so
    /// as well: what keeps the rows sees the types for itself. One whose value follows from
    /// its rows even over floating-point numbers, or whatever order it asks for, says that too.
    #[test]
    fn every_aggregate_says_whether_the_order_of_its_rows_changes_its_result() {
        let any_order: Vec<AggregateUDF> = vec![
            BitmapAndAggFunction::new().into(),
            BitmapConstructAggFunction::new().into(),
            BitmapOrAggFunction::new().into(),
            CountMinSketchFunction::new().into(),
            GroupingIdFunction::new().into(),
            IcebergThetaSketchFunction::new().into(),
            KurtosisFunction::new().into(),
            ModeFunction::new().into(),
            PercentileFunction::new().into(),
            ProductFunction::new().into(),
            Regr::new(RegrType::Slope, "regr_slope").into(),
            SkewnessFunc::new().into(),
            // SparkAvg inherits the order sensitivity of DataFusion's avg, which says since
            // DataFusion 56 that the order is nothing to it.
            SparkAvg::new().into(),
            ThetaIntersectionAggFunction::new().into(),
            ThetaSketchAggFunction::new().into(),
            ThetaUnionAggFunction::new().into(),
            VectorAvg::new().into(),
            VectorSum::new().into(),
        ];
        let one_order: Vec<AggregateUDF> = vec![
            super::checked_sum::CheckedSum::default().into(),
            // Of the rows that share the greatest key, the first to come gives the value.
            MaxByFunction::new().into(),
            MinByFunction::new().into(),
            // A partial sum that overflows makes the result null, and which partial sums there
            // are depends on the order.
            TryAvgFunction::new().into(),
            // The direction is read from the ORDER BY of the call, which a plan drops from an
            // aggregate that says the order is nothing to it.
            PercentileDisc::new(false).into(),
            // A sketch lists its first values in the order of their arrival, and adds up its
            // estimate as they arrive.
            HllSketchAggFunction::new().into(),
            HllUnionAggFunction::new().into(),
            // Bins are merged as the values arrive.
            HistogramNumericFunction::new().into(),
            // The state of a partition is its type as text, which is read back as another type
            // if the name of a field holds what separates fields.
            SchemaOfVariantAggFunction::new().into(),
        ];
        for function in &any_order {
            assert_eq!(
                function.order_sensitivity(),
                AggregateOrderSensitivity::Insensitive,
                "{}",
                function.name()
            );
        }
        for function in &one_order {
            assert_ne!(
                function.order_sensitivity(),
                AggregateOrderSensitivity::Insensitive,
                "{}",
                function.name()
            );
        }
        // Floats counted by their bits and ties broken in a total order; floats sorted in a total
        // order and read at ranks, where the ORDER BY of a call says only the direction of ranks.
        let follow_from_rows = ["mode", "percentile", "percentile_disc", "spark_checked_sum"];
        for function in any_order.iter().chain(&one_order) {
            assert_eq!(
                function.follows_from_rows(),
                follow_from_rows.contains(&function.name()),
                "{}",
                function.name()
            );
        }
    }
}
