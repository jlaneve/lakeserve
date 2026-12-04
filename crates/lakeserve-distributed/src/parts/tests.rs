use datafusion::arrow::array::{ArrayRef, AsArray, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Schema, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::execution::TaskContext;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{JoinType, Operator};
use datafusion::object_store::memory::InMemory;
use datafusion::object_store::path::Path;
use datafusion::object_store::{ObjectStore, ObjectStoreExt};
use datafusion::parquet::arrow::{ArrowSchemaConverter, ArrowWriter};
use datafusion::parquet::file::metadata::ColumnChunkMetaData;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_plan::collect_partitioned;
use datafusion::physical_plan::joins::PartitionMode;
use lakeserve_common_datafusion::fingerprint::plan_fingerprints;

use super::*;
use crate::test::{files, hash_join, parquet_scan_of};

fn file(name: &str) -> PartitionedFile {
    PartitionedFile::new(name.to_string(), 100 << 20)
}

#[tokio::test]
async fn scans_that_fetch_little_of_their_store_keep_their_partitions() {
    let values: Vec<i32> = (0..2000).collect();
    let batch = datafusion::arrow::record_batch::RecordBatch::try_from_iter([
        (
            "a",
            Arc::new(datafusion::arrow::array::Int32Array::from(values.clone()))
                as datafusion::arrow::array::ArrayRef,
        ),
        (
            "b",
            Arc::new(datafusion::arrow::array::Int32Array::from(values)) as _,
        ),
    ])
    .unwrap();
    let mut bytes = vec![];
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1000))
        .build();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let footer = datafusion::parquet::file::metadata::ParquetMetaDataReader::new()
        .parse_and_finish(&bytes::Bytes::from(bytes.clone()))
        .unwrap();
    let store = Arc::new(InMemory::new());
    let path = Path::from("t.parquet");
    store.put(&path, bytes.into()).await.unwrap();
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("s3://bucket").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let file = PartitionedFile::from(store.head(&path).await.unwrap());
    let config = FileScanConfigBuilder::new(url, Arc::new(ParquetSource::new(batch.schema())))
        .with_file_groups(vec![FileGroup::new(vec![file.clone()])])
        .with_projection_indices(Some(vec![0]))
        .unwrap()
        .build();
    let runtime = ctx.runtime_env();
    let all: &CachedBytes = &|_, _, ranges| ranges.iter().map(|r| r.end - r.start).sum();
    let none: &CachedBytes = &|_, _, _| 0;
    let fetches_less = |bytes, least| {
        Cached {
            runtime: &runtime,
            bytes,
        }
        .fetches_less(&config, least)
    };
    // Until planning caches the file's footer, the cache holds none of it.
    assert!(!fetches_less(all, 1));
    footers(&runtime, &config, &[&file]).await.unwrap();
    assert!(fetches_less(all, 1));
    assert!(!fetches_less(none, 1));
    // A scan that fetches little of its store keeps its partitions.
    assert!(fetches_less(none, MIN_REMOTE_BYTES));
    // What a scan reads: the chunks of its columns, of the row groups its range starts.
    let a = |group: usize| {
        let (start, length) = footer.row_group(group).column(0).byte_range();
        start..start + length
    };
    let columns = ["a".to_string()];
    assert_eq!(chunk_ranges(&footer, None, Some(&columns)), [a(0), a(1)]);
    let first = FileRange {
        start: 0,
        end: i64::try_from(a(1).start).unwrap(),
    };
    assert_eq!(
        chunk_ranges(&footer, Some(&first), Some(&columns)),
        std::slice::from_ref(&a(0))
    );
    assert_eq!(chunk_ranges(&footer, Some(&first), None).len(), 2);
}

/// A scan of more files than a sample takes tells what it fetches by an evenly spread sample
/// of them, each standing for its share of the scan.
#[test]
fn scans_of_many_files_tell_what_they_fetch_by_a_sample_of_them() {
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("s3://bucket").unwrap();
    ctx.runtime_env().register_object_store(
        url.as_ref(),
        Arc::new(InMemory::new()) as Arc<dyn ObjectStore>,
    );
    let runtime = ctx.runtime_env();
    let none: &CachedBytes = &|_, _, _| 0;
    // Files whose footers planning did not cache fetch their bytes whole.
    let fetches_less = |count: usize, size: u64| {
        let files = (0..count)
            .map(|n| PartitionedFile::new(format!("f{n}"), size))
            .collect::<Vec<_>>();
        let groups = files
            .chunks(count.div_ceil(4))
            .map(|files| FileGroup::new(files.to_vec()));
        let config = FileScanConfigBuilder::new(
            url.clone(),
            Arc::new(ParquetSource::new(Arc::new(Schema::empty()))),
        )
        .with_file_groups(groups.collect())
        .build();
        Cached {
            runtime: &runtime,
            bytes: none,
        }
        .fetches_less(&config, MIN_REMOTE_BYTES)
    };
    // As many files as a sample are all asked about: they fetch the least bytes or fewer.
    let share = MIN_REMOTE_BYTES / SAMPLED_FILES as u64;
    assert!(fetches_less(SAMPLED_FILES, share - 1));
    assert!(!fetches_less(SAMPLED_FILES, share));
    // Twice as many: the sample's files each stand for two.
    assert!(fetches_less(2 * SAMPLED_FILES, share / 2 - 1));
    assert!(!fetches_less(2 * SAMPLED_FILES, share / 2));
}

#[test]
fn parallel_remote_reads_keep_each_range_and_respect_memory_and_limits() {
    let source = ParquetSource::new(Arc::new(Schema::empty()));
    let unit = |i: i64| {
        let mut range = file("a").with_extension(ScanCost(12 << 20));
        range.range = Some(FileRange {
            start: i,
            end: i + 1,
        });
        range
    };
    let config = FileScanConfigBuilder::new(
        ObjectStoreUrl::parse("s3://test").unwrap(),
        Arc::new(source),
    )
    .with_file_groups(vec![
        FileGroup::new(vec![unit(0), unit(1)]),
        FileGroup::new(vec![unit(2), unit(3)]),
    ])
    .build();
    let mut remaining = 32 << 20;
    let groups = remote_read_groups(&config, 2, &mut remaining).unwrap();
    assert_eq!(remaining, 8 << 20);
    assert!(remote_read_groups(&config, 2, &mut remaining).is_none());
    assert_eq!(remaining, 8 << 20);
    assert_eq!(groups.len(), 4);
    assert_eq!(
        groups
            .iter()
            .flat_map(FileGroup::iter)
            .map(|file| file.range.as_ref().unwrap().start)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert!(remote_read_groups(&config, 1, &mut (64 << 20)).is_none());
    assert!(remote_read_groups(&config, 2, &mut (8 << 20)).is_none());
    let limited = FileScanConfigBuilder::from(config.clone())
        .with_limit(Some(1))
        .build();
    assert!(remote_read_groups(&limited, 2, &mut (64 << 20)).is_none());
    // Whole files, as a scan balanced by its files as it runs leaves them, cost their bytes.
    let whole = |name: &str| PartitionedFile::new(name.to_string(), 12 << 20);
    let whole = FileScanConfigBuilder::from(config)
        .with_file_groups(vec![
            FileGroup::new(vec![whole("w0"), whole("w1")]),
            FileGroup::new(vec![whole("w2"), whole("w3")]),
        ])
        .build();
    let mut remaining = 32 << 20;
    let groups = remote_read_groups(&whole, 2, &mut remaining).unwrap();
    assert_eq!(remaining, 8 << 20);
    assert_eq!(groups.len(), 4);
}

#[test]
fn few_ranges_are_read_in_parts() {
    let groups = vec![
        FileGroup::new(vec![file("a"), file("b")]),
        FileGroup::new(vec![file("c")]),
    ];
    // Three ranges on 8 cores: 6 parts each.
    assert_eq!(part_count(&groups, 8), Some(6));
    // Enough ranges, or a file whose rows are chosen already, read as planned.
    assert_eq!(part_count(&groups, 1), None);
    let chosen = vec![FileGroup::new(vec![
        file("a").with_extension(ParquetAccessPlan::new_all(1)),
    ])];
    assert_eq!(part_count(&chosen, 8), None);
    // At most 8 parts of a range, or one per core.
    assert_eq!(part_count(&[FileGroup::new(vec![file("a")])], 6), Some(8));
    assert_eq!(part_count(&[FileGroup::new(vec![file("a")])], 32), Some(32));
}

#[test]
fn narrow_balanced_ranges_keep_their_scan_parallelism() {
    let group = |bytes| {
        FileGroup::new(vec![
            file("a")
                .with_extension(ParquetScanMetadata {
                    row_groups: vec![],
                    columns: vec![].into(),
                })
                .with_extension(ScanCost(bytes)),
        ])
    };
    let small = || group(200 << 10);
    assert_eq!(part_count(&[small(), small(), small()], 2), None);
    assert_eq!(part_count(&[small(), small(), group(16 << 20)], 2), Some(2));
    assert_eq!(part_count(&[small()], 2), Some(4));
}

#[test]
fn ranges_are_read_in_parts_as_large_as_their_cost() {
    let costing = |costs: &[u64]| {
        costs
            .iter()
            .map(|&cost| FileGroup::new(vec![file("a").with_extension(ScanCost(cost))]))
            .collect::<Vec<_>>()
    };
    // Few ranges: four parts a core in all, as many of each as it holds of the cost, packed
    // in a partition a core.
    let groups = costing(&[60 << 20, 20 << 20]);
    assert_eq!(part_count(&groups, 2), Some(2));
    assert_eq!(
        parts_of(&groups, 2, None),
        Some(Parts::Packed(vec![6, 2], 2))
    );
    // Without costs, each range in like parts, a partition each.
    let groups = vec![FileGroup::new(vec![file("a"), file("b")])];
    assert_eq!(parts_of(&groups, 2, None), Some(Parts::Spread(2)));
    // Many ranges: 160 MiB over 2 cores, parts of 20 MiB in the scan's partitions.
    let groups = costing(&[80 << 20, 20 << 20, 20 << 20, 20 << 20, 20 << 20]);
    assert_eq!(part_count(&groups, 2), None);
    assert_eq!(
        parts_of(&groups, 2, None),
        Some(Parts::Packed(vec![4, 1, 1, 1, 1], 5))
    );
    // Five like ranges on two cores are read in halves, which the partitions share evenly;
    // those under twice the smallest part are read whole.
    assert_eq!(
        parts_of(&costing(&[20 << 20; 5]), 2, None),
        Some(Parts::Packed(vec![2; 5], 5))
    );
    assert_eq!(parts_of(&costing(&[16 << 20; 32]), 2, None), None);
    assert_eq!(
        parts_of(&costing(&[12 << 20, 1 << 20, 1 << 20, 1 << 20]), 2, None),
        None
    );
    // Four ranges a core or more are read as planned, however large one of them.
    let mut costs = vec![20 << 20; 8];
    costs.push(80 << 20);
    assert_eq!(parts_of(&costing(&costs), 2, None), None);
    // At most 8 parts of a range, or one per core.
    let groups = costing(&[1 << 30, 1 << 20, 1 << 20, 1 << 20, 1 << 20]);
    assert_eq!(
        parts_of(&groups, 2, None),
        Some(Parts::Packed(vec![8, 1, 1, 1, 1], 5))
    );
    // A range without a cost, or one whose rows are chosen already, leaves the scan as planned.
    let mut groups = costing(&[80 << 20, 20 << 20, 20 << 20, 20 << 20]);
    groups.push(FileGroup::new(vec![file("b")]));
    assert_eq!(parts_of(&groups, 2, None), None);
    let mut groups = costing(&[80 << 20, 20 << 20, 20 << 20, 20 << 20]);
    groups.push(FileGroup::new(vec![
        file("b")
            .with_extension(ScanCost(20 << 20))
            .with_extension(ParquetAccessPlan::new_all(1)),
    ]));
    assert_eq!(parts_of(&groups, 2, None), None);
}

#[test]
fn ranges_larger_than_a_streams_share_of_the_read_room_are_read_in_parts() {
    let costing = |costs: &[u64]| {
        costs
            .iter()
            .map(|&cost| FileGroup::new(vec![file("a").with_extension(ScanCost(cost))]))
            .collect::<Vec<_>>()
    };
    // Eight ranges of 128 MiB on two cores, four a core, are read as planned unless a stream
    // may hold less of them.
    let groups = costing(&[128 << 20; 8]);
    assert_eq!(parts_of(&groups, 2, None), None);
    assert_eq!(parts_of(&groups, 2, Some(128 << 20)), None);
    assert_eq!(
        parts_of(&groups, 2, Some(40 << 20)),
        Some(Parts::Packed(vec![4; 8], 8))
    );
    // Few ranges: the counts their cost gives, raised where a part would hold too much.
    let groups = costing(&[60 << 20, 20 << 20]);
    assert_eq!(
        parts_of(&groups, 2, Some(5 << 20)),
        Some(Parts::Packed(vec![8, 4], 2))
    );
    // At most 8 parts of a range, or one per core.
    assert_eq!(
        parts_of(&costing(&[1 << 30; 8]), 2, Some(8 << 20)),
        Some(Parts::Packed(vec![8; 8], 8))
    );
}

#[test]
fn a_part_takes_a_streams_share_of_the_read_room() {
    // 1.2 GiB of room over 16 cores: two parts a core in flight.
    assert_eq!(largest_part(1229 << 20, 16), (1229 << 20) / 32);
    assert_eq!(largest_part(64 << 20, 16), MIN_PART_BYTES);
    assert_eq!(largest_part(64 << 20, 0), 32 << 20);
}

#[test]
fn parts_are_packed_by_weight() {
    let parts = [5u128, 3, 3, 2, 2, 1]
        .into_iter()
        .map(|weight| (weight, file(&weight.to_string())))
        .collect();
    let groups = packed(parts, 3);
    let names = |group: &FileGroup| {
        group
            .iter()
            .map(|file| file.object_meta.location.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        groups.iter().map(names).collect::<Vec<_>>(),
        [vec!["5", "1"], vec!["3", "2"], vec!["3", "2"]]
    );
    // More partitions than parts: none is empty.
    assert_eq!(packed(vec![(1, file("a"))], 4).len(), 1);
}

#[tokio::test]
async fn parts_of_large_ranges_read_each_row_once() {
    let rows = 3_000_000;
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows));
    let batch = RecordBatch::try_from_iter([("a", a)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "large.parquet", &batch, true).await;
    for (index, name) in ["s1.parquet", "s2.parquet", "s3.parquet", "s4.parquet"]
        .into_iter()
        .enumerate()
    {
        let start = rows + 10 * index as i32;
        let small: ArrayRef = Arc::new(Int32Array::from_iter_values(start..start + 10));
        let small = RecordBatch::try_from_iter([("a", small)]).unwrap();
        write_parquet(&store, name, &small, true).await;
    }
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let mut ranges = vec![];
    for (name, cost) in [
        ("large.parquet", 80 << 20),
        ("s1.parquet", 1 << 20),
        ("s2.parquet", 1 << 20),
        ("s3.parquet", 1 << 20),
        ("s4.parquet", 1 << 20),
    ] {
        let meta = store.head(&Path::from(name)).await.unwrap();
        ranges.push(PartitionedFile::from(meta).with_extension(ScanCost(cost)));
    }
    // Five ranges in two partitions: on two cores more than one range a core, which keep
    // their partitions; on four few, which are read in a partition a core.
    let groups = vec![
        FileGroup::new(ranges[..3].to_vec()),
        FileGroup::new(ranges[3..].to_vec()),
    ];
    for (cores, partitions) in [(2, 2), (4, 4)] {
        let config =
            FileScanConfigBuilder::new(url.clone(), Arc::new(ParquetSource::new(batch.schema())))
                .with_file_groups(groups.clone())
                .build();
        let scan = scans_in_parts(
            &ctx.runtime_env(),
            DataSourceExec::from_data_source(config),
            cores,
            16,
            None,
        )
        .await
        .unwrap();
        assert_eq!(scan.properties().partitioning.partition_count(), partitions);
        let (config, _) = parquet_scan(&scan).unwrap();
        let in_parts = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .filter(|file| file.object_meta.location.as_ref() == "large.parquet")
            .filter_map(|file| file.extensions.get::<ScanPart>())
            .collect::<Vec<_>>();
        assert!(in_parts.len() > 1, "{in_parts:?}");
        assert!(in_parts.iter().all(|part| part.of == in_parts.len()));
        let mut values: Vec<i32> = collect_partitioned(scan, Arc::clone(&ctx))
            .await
            .unwrap()
            .iter()
            .flatten()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        values.sort_unstable();
        assert_eq!(values, (0..rows + 40).collect::<Vec<_>>());
    }
}

#[test]
fn only_scans_whose_partitions_are_free_are_read_in_parts() {
    let build = parquet_scan_of(files(&["build"]), None);
    let probe = parquet_scan_of(files(&["probe"]), None);
    let join = |mode| -> Arc<dyn ExecutionPlan> {
        hash_join(
            Arc::clone(&build),
            Arc::clone(&probe),
            JoinType::Inner,
            mode,
        )
        .build_exec()
        .unwrap()
    };
    // A collected join's build side stays one partition; its probe side may be read in parts.
    let free = free_scans(&join(PartitionMode::CollectLeft)).unwrap();
    assert!(matches!(free.as_slice(), [scan] if Arc::ptr_eq(scan, &probe)));
    assert!(
        free_scans(&join(PartitionMode::Partitioned))
            .unwrap()
            .is_empty()
    );
    // A join that took a limit keeps it of each partition: its probe side stays as planned.
    let limited = join(PartitionMode::CollectLeft)
        .with_fetch(Some(5))
        .unwrap();
    assert!(free_scans(&limited).unwrap().is_empty());
}

/// `count` row groups of 1M rows in 512 MiB, of two columns, from byte 4.
fn row_groups(count: i64, indexed: bool) -> Vec<RowGroupMetaData> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let descr = Arc::new(ArrowSchemaConverter::new().convert(&schema).unwrap());
    (0..count)
        .map(|group| {
            let offset = 4 + group * (512 << 20);
            let columns = (0..2)
                .map(|column| {
                    ColumnChunkMetaData::builder(descr.column(column))
                        .set_data_page_offset(offset + column as i64 * (256 << 20))
                        .set_total_compressed_size(256 << 20)
                        .set_num_values(1_000_000)
                        .set_offset_index_offset(indexed.then_some(8 << 30))
                        .set_offset_index_length(indexed.then_some(100))
                        .build()
                        .unwrap()
                })
                .collect();
            RowGroupMetaData::builder(Arc::clone(&descr))
                .set_num_rows(1_000_000)
                .set_total_byte_size(512 << 20)
                .set_column_metadata(columns)
                .build()
                .unwrap()
        })
        .collect()
}

#[tokio::test]
async fn items_are_planned_in_order_by_any_number_of_tasks() {
    let items: Vec<usize> = (0..7).collect();
    for cores in [1, 3, 7, 16] {
        let planned = plan_each(items.clone(), cores, |item| item * 10)
            .await
            .unwrap();
        assert_eq!(planned, [0, 10, 20, 30, 40, 50, 60], "cores: {cores}");
    }
}

#[test]
fn parts_read_slices_of_the_rows_of_a_range() {
    // The rows of each row group that each of `parts` parts of `range` reads.
    let rows = |groups: &[RowGroupMetaData], range: (i64, i64), parts| -> Vec<Vec<usize>> {
        let range = FileRange {
            start: range.0,
            end: range.1,
        };
        let (kept, pages) = (vec![None; groups.len()], vec![None; groups.len()]);
        part_plans(groups, Some(&range), parts, &kept, &pages, false)
            .iter()
            .map(|plan| {
                plan.inner()
                    .iter()
                    .map(|access| match access {
                        RowGroupAccess::Skip => 0,
                        RowGroupAccess::Scan => 1_000_000,
                        RowGroupAccess::Selection(selection) => selection.row_count(),
                    })
                    .collect()
            })
            .collect()
    };
    let indexed = row_groups(3, true);
    let whole = (0, 2 << 30);
    // Five parts tile the 3M rows in equal slices.
    let parts = rows(&indexed, whole, 5);
    let totals: Vec<usize> = parts.iter().map(|rows| rows.iter().sum()).collect();
    assert_eq!(totals, vec![600_000; 5]);
    assert_eq!(parts[0], vec![600_000, 0, 0]);
    assert_eq!(parts[1], vec![400_000, 200_000, 0]);
    // Only the row groups of the range are sliced: the first two.
    let first_two = rows(&indexed, (0, 600 << 20), 2);
    assert_eq!(first_two.iter().flatten().sum::<usize>(), 2_000_000);
    assert_eq!(first_two[1][2], 0);
    // Without offset indexes, one part reads the range whole.
    assert_eq!(
        rows(&row_groups(3, false), whole, 3),
        vec![vec![1_000_000; 3]]
    );
}

#[test]
fn parts_share_the_rows_the_scan_keeps_and_one_more_prunes_the_rest() {
    let groups = row_groups(1, true);
    let slices = |parts, kept: &[Option<RowSelection>], pages: &[Option<Vec<u128>>]| {
        part_slices(&groups, &[0], parts, kept, pages, true)
    };
    let (whole, unknown): ([Option<RowSelection>; 1], [Option<Vec<u128>>; 1]) = ([None], [None]);
    // The predicate keeps 250K rows from row 600K, 128 MiB: the grid is 15625 kept rows.
    let kept = [Some(RowSelection::from(vec![
        RowSelector::skip(600_000),
        RowSelector::select(250_000),
        RowSelector::skip(150_000),
    ]))];
    // Two parts share the kept rows, and one beyond them prunes the rest.
    let outside = vec![0..600_000, 850_000..1_000_000];
    assert_eq!(
        slices(2, &kept, &unknown),
        vec![
            vec![600_000..725_000],
            vec![725_000..850_000],
            outside.clone()
        ]
    );
    assert_eq!(
        slices(4, &kept, &unknown),
        vec![
            vec![600_000..662_500],
            vec![662_500..725_000],
            vec![725_000..787_500],
            vec![787_500..850_000],
            outside.clone(),
        ]
    );
    // An edge moves to the nearest page of the widest column: they start every 20K rows.
    let pages = [Some((0..50).map(|page| page * 20_000).collect())];
    assert_eq!(
        slices(3, &kept, &pages),
        vec![
            vec![600_000..680_000],
            vec![680_000..760_000],
            vec![760_000..850_000],
            outside.clone(),
        ]
    );
    // One part reads all the rows.
    assert_eq!(slices(1, &kept, &unknown), vec![vec![0..1_000_000]]);
    // Fewer kept rows than fill a slice each: as many slices as they fill.
    let few = [Some(RowSelection::from(vec![
        RowSelector::skip(600_000),
        RowSelector::select(31_250),
        RowSelector::skip(368_750),
    ]))];
    assert_eq!(
        slices(4, &few, &unknown),
        vec![
            vec![600_000..615_625],
            vec![615_625..631_250],
            vec![0..600_000, 631_250..1_000_000],
        ]
    );
    // Keeping the row group whole, the parts share its rows; keeping none, one part prunes all.
    assert_eq!(
        slices(2, &whole, &unknown),
        vec![vec![0..500_000], vec![500_000..1_000_000]]
    );
    let nothing = [Some(RowSelection::from(vec![RowSelector::skip(1_000_000)]))];
    assert_eq!(slices(2, &nothing, &unknown), vec![vec![0..1_000_000]]);
}

#[test]
fn parts_of_files_that_prune_as_planned_read_only_the_kept_rows() {
    let groups = row_groups(1, true);
    // Two runs of kept rows, from row 600K and from row 800K.
    let kept = [Some(RowSelection::from(vec![
        RowSelector::skip(600_000),
        RowSelector::select(100_000),
        RowSelector::skip(100_000),
        RowSelector::select(50_000),
        RowSelector::skip(150_000),
    ]))];
    let pages = [None];
    let range = FileRange {
        start: 0,
        end: 2 << 30,
    };
    let plans = part_plans(&groups, Some(&range), 3, &kept, &pages, true);
    // No part reads the rows outside the kept ones, and each kept row is read once.
    let mut read = vec![];
    for plan in &plans {
        let selection = match &plan.inner()[0] {
            RowGroupAccess::Selection(selection) => selection,
            other => {
                assert!(
                    matches!(other, RowGroupAccess::Skip),
                    "a part reads {other:?}"
                );
                continue;
            }
        };
        let mut row = 0;
        for selector in selection.iter() {
            if !selector.skip {
                read.push(row..row + selector.row_count);
            }
            row += selector.row_count;
        }
    }
    read.sort_by_key(|range| range.start);
    let rows: usize = read.iter().map(|range| range.len()).sum();
    assert_eq!(rows, 150_000);
    assert!(read.iter().all(|range| {
        (600_000..700_000).contains(&range.start) && range.end <= 700_000
            || (800_000..850_000).contains(&range.start) && range.end <= 850_000
    }));
    // Pruned again in the opener instead, one more part reads the rows outside.
    assert_eq!(
        part_plans(&groups, Some(&range), 3, &kept, &pages, false).len(),
        plans.len() + 1
    );
}

#[test]
fn what_a_part_reads_of_the_kept_rows() {
    let kept = RowSelection::from(vec![RowSelector::skip(10), RowSelector::select(10)]);
    let half = RowSelection::from(vec![RowSelector::select(15), RowSelector::skip(5)]);
    let rows = |access: RowGroupAccess| match access {
        RowGroupAccess::Skip => None,
        RowGroupAccess::Scan => Some(20),
        RowGroupAccess::Selection(selection) => Some(selection.row_count()),
    };
    assert_eq!(rows(of_kept(RowGroupAccess::Scan, Some(&kept))), Some(10));
    assert_eq!(
        rows(of_kept(
            RowGroupAccess::Selection(half.clone()),
            Some(&kept)
        )),
        Some(5)
    );
    assert_eq!(rows(of_kept(RowGroupAccess::Scan, None)), Some(20));
    let none = RowSelection::from(vec![]);
    assert_eq!(rows(of_kept(RowGroupAccess::Scan, Some(&none))), None);
    assert_eq!(
        rows(of_kept(RowGroupAccess::Selection(half), Some(&none))),
        None
    );
    assert_eq!(rows(of_kept(RowGroupAccess::Skip, Some(&kept))), None);
}

#[test]
fn a_part_selects_its_ranges_of_a_row_group() {
    let selection = selection(&[(0, 10), (20, 25)], 30);
    let selectors: Vec<(bool, usize)> = selection
        .iter()
        .map(|selector| (selector.skip, selector.row_count))
        .collect();
    assert_eq!(
        selectors,
        vec![(false, 10), (true, 10), (false, 5), (true, 5)]
    );
}

#[test]
fn the_position_of_a_kept_row() {
    let selection = RowSelection::from(vec![
        RowSelector::skip(10),
        RowSelector::select(5),
        RowSelector::skip(3),
        RowSelector::select(4),
    ]);
    assert_eq!(kept_position(&selection, 0), 10);
    assert_eq!(kept_position(&selection, 4), 14);
    assert_eq!(kept_position(&selection, 5), 18);
    assert_eq!(kept_position(&selection, 8), 21);
}

/// Writes `batch` to `name` in row groups of many pages, several times the smallest part,
/// with offset indexes if `indexed`.
async fn write_parquet(store: &InMemory, name: &str, batch: &RecordBatch, indexed: bool) {
    let mut properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000_000))
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(20_000);
    if !indexed {
        properties = properties
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true);
    }
    let mut bytes = vec![];
    let mut writer =
        ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties.build())).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    store.put(&Path::from(name), bytes.into()).await.unwrap();
}

/// The sorted values of column `a` that a scan of `name` in parts on two cores keeps of the
/// rows where `filter` holds, and the number of parts that read rows.
async fn read_in_parts(
    ctx: &Arc<TaskContext>,
    schema: &SchemaRef,
    name: &str,
    filter: Option<(usize, Operator, i32)>,
) -> (Vec<i32>, usize) {
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    let store = ctx.runtime_env().object_store(&url).unwrap();
    let meta = store.head(&Path::from(name)).await.unwrap();
    let mut source = ParquetSource::new(Arc::clone(schema));
    if let Some((column, op, value)) = filter {
        source = source
            .with_predicate(Arc::new(BinaryExpr::new(
                Arc::new(Column::new(schema.field(column).name(), column)),
                op,
                Arc::new(Literal::new(ScalarValue::Int32(Some(value)))),
            )))
            .with_pushdown_filters(true);
    }
    let config = FileScanConfigBuilder::new(url, Arc::new(source))
        .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::from(meta)])])
        .build();
    let scan = scans_in_parts(
        &ctx.runtime_env(),
        DataSourceExec::from_data_source(config),
        2,
        16,
        None,
    )
    .await
    .unwrap();
    // Two cores: up to four parts, those that would read nothing left out, and one more that
    // prunes the rows outside the kept ones.
    assert!(scan.properties().partitioning.partition_count() <= 5);
    // The parts are one way to read the file: a plan over them has a fingerprint.
    let fingerprint = plan_fingerprints(scan.as_ref(), &ConfigOptions::new());
    assert!(fingerprint.fingerprint.is_ok(), "{fingerprint:?}");
    let partitions = collect_partitioned(scan, Arc::clone(ctx)).await.unwrap();
    let with_rows = partitions
        .iter()
        .filter(|batches| batches.iter().any(|batch| batch.num_rows() > 0))
        .count();
    let mut values: Vec<i32> = partitions
        .iter()
        .flatten()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .to_vec()
        })
        .collect();
    values.sort_unstable();
    (values, with_rows)
}

/// A scan that applies a limit, as a LIMIT over a filter that the scan applies, reads its
/// files as planned: parts would each apply the limit.
#[tokio::test]
async fn a_scan_under_a_limit_is_read_as_planned() {
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..100_000));
    let batch = RecordBatch::try_from_iter([("a", a)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "f.parquet", &batch, true).await;
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let size = store.head(&Path::from("f.parquet")).await.unwrap().size;
    let source = ParquetSource::new(batch.schema())
        .with_predicate(Arc::new(BinaryExpr::new(
            Arc::new(Column::new("a", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        )))
        .with_pushdown_filters(true);
    let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        FileScanConfigBuilder::new(url, Arc::new(source))
            .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::new(
                "f.parquet",
                size,
            )])])
            .with_limit(Some(3))
            .build(),
    );
    let planned = scans_in_parts(&ctx.runtime_env(), Arc::clone(&scan), 2, 16, None)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&planned, &scan));
    let rows: usize = collect_partitioned(planned, ctx)
        .await
        .unwrap()
        .iter()
        .flatten()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(rows, 3);
}

#[tokio::test]
async fn files_prune_as_planned_where_the_predicate_reads_the_same_columns() {
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..100_000));
    let b: ArrayRef = Arc::new(Int32Array::from_iter_values(0..100_000));
    let batch = RecordBatch::try_from_iter([("a", a), ("b", b)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "f.parquet", &batch, true).await;
    let ctx = TaskContext::default();
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let size = store.head(&Path::from("f.parquet")).await.unwrap().size;
    let file = PartitionedFile::new("f.parquet", size);
    // Whether a scan by `schema` with `predicate` on its column `name` prunes as its file.
    let prunes = async |schema: Schema, predicate: Option<Arc<dyn PhysicalExpr>>| {
        let schema = Arc::new(schema);
        let mut source = ParquetSource::new(Arc::clone(&schema));
        if let Some(predicate) = predicate {
            source = source.with_predicate(predicate);
        }
        let config = FileScanConfigBuilder::new(url.clone(), Arc::new(source.clone()))
            .with_file_groups(vec![FileGroup::new(vec![file.clone()])])
            .build();
        let (footers, of_file) = footers(&ctx.runtime_env(), &config, &[&file, &file])
            .await
            .unwrap();
        assert_eq!((footers.len(), of_file), (1, vec![0, 0]));
        files_prune_as_planned(&config, &source, &footers)
    };
    let gt = |name: &str, index: usize| -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new(name, index)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(5)))),
        ))
    };
    let field = |name: &str, data_type: DataType| Field::new(name, data_type, false);
    let same = Schema::new(vec![
        field("a", DataType::Int32),
        field("b", DataType::Int32),
    ]);
    assert!(prunes(same.clone(), Some(gt("b", 1))).await);
    assert!(!prunes(same.clone(), None).await);
    // The scan's schema places `b` first: its page index would be looked up in `a`'s.
    let swapped = Schema::new(vec![
        field("b", DataType::Int32),
        field("a", DataType::Int32),
    ]);
    assert!(!prunes(swapped, Some(gt("b", 0))).await);
    let wider = Schema::new(vec![
        field("a", DataType::Int32),
        field("b", DataType::Int64),
    ]);
    assert!(!prunes(wider, Some(gt("b", 1))).await);
    // A field ID the file's field lacks.
    let with_id = Schema::new(vec![
        field("a", DataType::Int32),
        field("b", DataType::Int32)
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "7".to_string())]),
    ]);
    assert!(!prunes(with_id, Some(gt("b", 1))).await);
    // A dynamic filter prunes only in the opener.
    let dynamic: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("b", 1))],
        gt("b", 1),
    ));
    assert!(!prunes(same, Some(dynamic)).await);
}

#[tokio::test]
async fn a_scan_whose_files_prune_as_planned_prunes_no_page_again() {
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..3_000_000));
    let batch = RecordBatch::try_from_iter([("a", a)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "indexed.parquet", &batch, true).await;
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let size = store
        .head(&Path::from("indexed.parquet"))
        .await
        .unwrap()
        .size;
    let source = ParquetSource::new(batch.schema()).with_predicate(Arc::new(BinaryExpr::new(
        Arc::new(Column::new("a", 0)),
        Operator::GtEq,
        Arc::new(Literal::new(ScalarValue::Int32(Some(2_400_000)))),
    )));
    let config = FileScanConfigBuilder::new(url, Arc::new(source))
        .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::new(
            "indexed.parquet",
            size,
        )])])
        .build();
    let whole: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
    let scan = scans_in_parts(&ctx.runtime_env(), Arc::clone(&whole), 2, 16, None)
        .await
        .unwrap();
    let (config, source) = parquet_scan(&scan).unwrap();
    assert!(!source.table_parquet_options().global.enable_page_index);
    // The parts read the kept pages and no part the rows before them.
    let selected: usize = config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .map(|file| {
            let plan = file.extensions.get::<ParquetAccessPlan>().unwrap();
            plan.inner()
                .iter()
                .map(|access| match access {
                    RowGroupAccess::Skip => 0,
                    RowGroupAccess::Scan => 1_000_000,
                    RowGroupAccess::Selection(selection) => selection.row_count(),
                })
                .sum::<usize>()
        })
        .sum();
    // From the start of the page that holds row 2.4M, of 20K rows or a little more.
    assert!((600_000..=625_000).contains(&selected), "{selected}");
    let read: usize = collect_partitioned(scan, Arc::clone(&ctx))
        .await
        .unwrap()
        .iter()
        .flatten()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(read, selected);
    // The file read whole keeps the same pages when it opens.
    let opened: usize = collect_partitioned(whole, Arc::clone(&ctx))
        .await
        .unwrap()
        .iter()
        .flatten()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(opened, selected);
}

#[tokio::test]
async fn a_scan_that_promises_an_order_is_read_as_planned() {
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..3_000_000));
    let batch = RecordBatch::try_from_iter([("a", a)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "indexed.parquet", &batch, true).await;
    let size = store
        .head(&Path::from("indexed.parquet"))
        .await
        .unwrap()
        .size;
    let ctx = TaskContext::default();
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store as Arc<dyn ObjectStore>);

    let source = Arc::new(ParquetSource::new(batch.schema()));
    let config = FileScanConfigBuilder::new(url, source)
        .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::new(
            "indexed.parquet",
            size,
        )])])
        .with_preserve_order(true)
        .build();
    let scan = scans_in_parts(
        &ctx.runtime_env(),
        DataSourceExec::from_data_source(config),
        2,
        16,
        None,
    )
    .await
    .unwrap();
    assert_eq!(scan.properties().partitioning.partition_count(), 1);
}

#[tokio::test]
async fn parts_of_a_scan_read_each_row_once() {
    let rows = 3_000_000;
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows));
    let b: ArrayRef = Arc::new(Int32Array::from_iter_values((0..rows).map(|v| v % 7)));
    let batch = RecordBatch::try_from_iter([("a", a), ("b", b)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "indexed.parquet", &batch, true).await;
    write_parquet(&store, "plain.parquet", &batch, false).await;
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), store as Arc<dyn ObjectStore>);

    let schema = batch.schema();
    let all: Vec<i32> = (0..rows).collect();
    let (values, with_rows) = read_in_parts(&ctx, &schema, "indexed.parquet", None).await;
    assert_eq!(values, all);
    assert!(with_rows > 1, "{with_rows}");
    // The parts found the page index in the footer that planning them cached.
    let cached = file_metadata_cache_for(&ctx.runtime_env().cache_manager, &url)
        .get(&Path::from("indexed.parquet"))
        .unwrap();
    assert_eq!(
        cached.file_metadata.extra_info().get("page_index"),
        Some(&"true".to_string())
    );
    let (values, _) =
        read_in_parts(&ctx, &schema, "indexed.parquet", Some((1, Operator::Eq, 3))).await;
    assert_eq!(
        values,
        all.iter()
            .copied()
            .filter(|v| v % 7 == 3)
            .collect::<Vec<_>>()
    );
    // The parts' edges follow the pages the page index keeps; every kept row is read once.
    let (values, _) = read_in_parts(
        &ctx,
        &schema,
        "indexed.parquet",
        Some((0, Operator::GtEq, 2_400_000)),
    )
    .await;
    assert_eq!(values, (2_400_000..rows).collect::<Vec<_>>());
    // Without an offset index, one part reads the file whole.
    let (values, with_rows) = read_in_parts(&ctx, &schema, "plain.parquet", None).await;
    assert_eq!(values, all);
    assert_eq!(with_rows, 1);
}

#[tokio::test]
async fn a_filter_the_parts_prove_for_some_rows_keeps_the_others_out() {
    let rows = 3_000_000;
    let a: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows));
    let b: ArrayRef = Arc::new(Int32Array::from_iter_values((0..rows).map(|v| v % 7)));
    let batch = RecordBatch::try_from_iter([("a", a), ("b", b)]).unwrap();
    let store = Arc::new(InMemory::new());
    write_parquet(&store, "indexed.parquet", &batch, true).await;
    let ctx = Arc::new(TaskContext::default());
    let url = ObjectStoreUrl::parse("memory://").unwrap();
    ctx.runtime_env()
        .register_object_store(url.as_ref(), Arc::clone(&store) as Arc<dyn ObjectStore>);
    let size = store
        .head(&Path::from("indexed.parquet"))
        .await
        .unwrap()
        .size;
    for (op, value, expected) in [
        (Operator::Lt, 1_200_000, 1_200_000),
        (Operator::GtEq, 1_200_000, 1_800_000),
        (Operator::Lt, 2_400_000, 2_400_000),
    ] {
        for projection in [vec![0], vec![], vec![1]] {
            let source = ParquetSource::new(batch.schema())
                .with_predicate(Arc::new(BinaryExpr::new(
                    Arc::new(Column::new("a", 0)),
                    op,
                    Arc::new(Literal::new(ScalarValue::Int32(Some(value)))),
                )))
                .with_pushdown_filters(true);
            let config = FileScanConfigBuilder::new(url.clone(), Arc::new(source))
                .with_file_groups(vec![FileGroup::new(vec![PartitionedFile::new(
                    "indexed.parquet",
                    size,
                )])])
                .with_projection_indices(Some(projection.clone()))
                .unwrap()
                .build();
            let scan = scans_in_parts(
                &ctx.runtime_env(),
                DataSourceExec::from_data_source(config),
                2,
                16,
                None,
            )
            .await
            .unwrap();
            let read: usize = collect_partitioned(scan, Arc::clone(&ctx))
                .await
                .unwrap()
                .iter()
                .flatten()
                .map(RecordBatch::num_rows)
                .sum();
            assert_eq!(read, expected, "a {op} {value}, projection {projection:?}");
        }
    }
}
