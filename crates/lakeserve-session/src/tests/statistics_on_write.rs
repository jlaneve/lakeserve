//! Writes keep the statistics of the Iceberg snapshots they commit.

use std::sync::Arc;

use datafusion::common::stats::Precision;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use lakeserve_iceberg::cache::{IcebergMetadataCache, IcebergMetadataCacheOptions};
use lakeserve_iceberg::spec::TableMetadata;
use lakeserve_plan::config::PlanConfig;
use lakeserve_plan::resolver::PlanResolver;
use lakeserve_plan::resolver::plan::NamedPlan;
use lakeserve_sql_analyzer::parser::parse_one_statement;
use lakeserve_sql_analyzer::statement::from_ast_statement;

use super::tables::{Result, Tables};

/// The table's current metadata: the metadata file of its location with the latest version,
/// named `v3.metadata.json` or `00003-<uuid>.metadata.json`.
pub(super) fn metadata(tables: &Tables, name: &str) -> Result<TableMetadata> {
    let version = |name: &str| -> Option<u64> {
        let name = name.strip_suffix(".metadata.json")?;
        let name = name.strip_prefix('v').unwrap_or(name);
        name.split('-').next()?.parse().ok()
    };
    let directory = tables.dir.path().join(name).join("metadata");
    let (_, latest) = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| Some((version(&entry.file_name().to_string_lossy())?, entry.path())))
        .max_by_key(|(version, _)| *version)
        .ok_or("no metadata file")?;
    Ok(TableMetadata::from_json(&std::fs::read(latest)?)?)
}

/// The distinct values of field `field` that the statistics of the current snapshot, or of its
/// nearest ancestor with statistics, count, and the snapshot they are of.
fn ndv(metadata: &TableMetadata, field: i32) -> Option<(i64, i64)> {
    let mut id = metadata.current_snapshot_id;
    while let Some(snapshot_id) = id {
        if let Some(file) = metadata
            .statistics
            .iter()
            .find(|file| file.snapshot_id == snapshot_id)
        {
            let blob = file
                .blob_metadata
                .iter()
                .find(|blob| blob.fields == [field])?;
            return Some((blob.properties.get("ndv")?.parse().ok()?, snapshot_id));
        }
        id = metadata
            .snapshots
            .iter()
            .find(|snapshot| snapshot.snapshot_id() == snapshot_id)?
            .parent_snapshot_id();
    }
    None
}

/// The rows the plan of `sql` is estimated to return.
pub(super) async fn estimated_rows(tables: &Tables, sql: &str) -> Result<Precision<usize>> {
    let resolver = PlanResolver::new(&tables.session, Arc::new(PlanConfig::default()));
    let plan = from_ast_statement(parse_one_statement(sql)?)?;
    let NamedPlan { plan, .. } = resolver.resolve_named_plan(plan).await?;
    let plan = tables.session.state().create_physical_plan(&plan).await?;
    let statistics = StatisticsContext::new_with_registry(
        lakeserve_physical_optimizer::statistics::statistics_registry(),
    )
    .compute(plan.as_ref(), &StatisticsArgs::new())?;
    Ok(statistics.num_rows)
}

#[tokio::test]
async fn membership_can_read_frequencies_when_files_prove_the_filter() -> Result<()> {
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::logical_expr::LogicalPlan;
    use lakeserve_iceberg::logical::IcebergTableSource;

    let tables = Tables::new()?;
    tables
        .session
        .state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(IcebergMetadataCache::new(
            &IcebergMetadataCacheOptions::default(),
        )));
    tables.create("t", "g BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id % 2 FROM range(1000)")
        .await?;
    let df = tables
        .dataframe("SELECT g FROM t WHERE g <> 9", PlanConfig::default())
        .await?;
    let state = tables.session.state();
    let plan = df.into_optimized_plan()?;
    let physical = state.create_physical_plan(&plan).await?;
    let physical = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(false)
        .to_string();
    assert!(physical.contains("DataSourceExec") && !physical.contains("predicate="));
    let mut snapshot = None;
    plan.apply_with_subqueries(|p| {
        if let LogicalPlan::TableScan(scan) = p
            && let Some(source) = scan.source.downcast_ref::<IcebergTableSource>()
        {
            snapshot = Some((Arc::clone(source.scan()), scan.filters.clone()));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let (scan, filters) = snapshot.ok_or("missing Iceberg scan")?;
    let frequencies = scan
        .filter_value_frequencies(&state, &filters)
        .await
        .ok_or("missing sketch")?;
    let groups = frequencies.get("g").ok_or("missing group frequencies")?;
    assert_eq!(
        groups.frequent.iter().map(|(_, n)| *n).collect::<Vec<_>>(),
        [500, 500]
    );
    assert_eq!(groups.files[0].1.may_hold, 0);
    Ok(())
}

/// Planning reads a table's frequent values beside the scan's footers, and every file of the
/// planned scan carries them for the filter estimates.
#[tokio::test]
async fn planned_scans_carry_the_frequencies_read_beside_their_footers() -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use lakeserve_common_datafusion::scan::{ValueFrequencies, parquet_scan};

    let tables = Tables::new()?;
    tables
        .session
        .state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(IcebergMetadataCache::new(
            &IcebergMetadataCacheOptions::default(),
        )));
    tables.create("t", "g BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id % 2 FROM range(1000)")
        .await?;
    let df = tables
        .dataframe("SELECT g FROM t WHERE g = 1", PlanConfig::default())
        .await?;
    let state = tables.session.state();
    let physical = state
        .create_physical_plan(&df.into_optimized_plan()?)
        .await?;
    let (mut files, mut with) = (0, 0);
    physical.apply(|node| {
        if let Some((config, _)) = parquet_scan(node) {
            for file in config.file_groups.iter().flat_map(|group| group.iter()) {
                files += 1;
                with += usize::from(file.extensions.contains::<ValueFrequencies>());
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert!(files > 0);
    assert_eq!(with, files);
    Ok(())
}

#[tokio::test]
async fn writes_keep_the_statistics_of_their_snapshots() -> Result<()> {
    let tables = Tables::new()?;
    tables
        .session
        .state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(IcebergMetadataCache::new(
            &IcebergMetadataCacheOptions::default(),
        )));
    tables
        .create("t", "id BIGINT, status STRING", "iceberg")
        .await?;
    let count_f = "SELECT id FROM t WHERE status = 'F'";

    // The first rows are all the table's: a quarter of them finished.
    tables
        .sql("INSERT INTO t SELECT id, CASE WHEN id % 4 = 0 THEN 'F' ELSE 'O' END FROM range(1000)")
        .await?;
    let first = metadata(&tables, "t")?;
    assert_eq!(
        ndv(&first, 1),
        Some((1000, first.current_snapshot_id.ok_or("no snapshot")?))
    );
    assert_eq!(
        estimated_rows(&tables, count_f).await?,
        Precision::Inexact(250)
    );

    // An append merges its rows' sketches into those of the table: half of them finished.
    tables
        .sql("INSERT INTO t SELECT id, CASE WHEN id % 2 = 0 THEN 'F' ELSE 'O' END FROM range(1000, 1500)")
        .await?;
    let second = metadata(&tables, "t")?;
    let appended = second.current_snapshot_id.ok_or("no snapshot")?;
    assert_eq!(ndv(&second, 1), Some((1500, appended)));
    assert_eq!(
        estimated_rows(&tables, count_f).await?,
        Precision::Inexact(500)
    );

    // A delete can't remove rows from sketches: the table keeps the append's statistics.
    tables.sql("DELETE FROM t WHERE id < 100").await?;
    let third = metadata(&tables, "t")?;
    assert_ne!(third.current_snapshot_id, Some(appended));
    assert_eq!(ndv(&third, 1), Some((1500, appended)));

    // A table that CREATE TABLE AS SELECT creates has the statistics of its rows.
    let location = tables.dir.path().join("u");
    tables
        .sql(&format!(
            "CREATE TABLE u USING iceberg LOCATION '{}' AS SELECT id, status FROM t WHERE status = 'F'",
            location.display()
        ))
        .await?;
    let created = metadata(&tables, "u")?;
    assert_eq!(
        ndv(&created, 1),
        Some((475, created.current_snapshot_id.ok_or("no snapshot")?))
    );
    Ok(())
}

/// The statistics entry of the table's current snapshot, if it has its own.
fn current_entry(metadata: &TableMetadata) -> Option<&lakeserve_iceberg::spec::StatisticsFile> {
    metadata
        .statistics
        .iter()
        .find(|file| Some(file.snapshot_id) == metadata.current_snapshot_id)
}

fn property<'a>(
    file: &'a lakeserve_iceberg::spec::StatisticsFile,
    field: i32,
    key: &str,
) -> Option<&'a str> {
    file.blob_metadata
        .iter()
        .find(|blob| blob.fields == [field])?
        .properties
        .get(key)
        .map(String::as_str)
}

#[tokio::test]
async fn statistics_follow_deletes_and_analyze() -> Result<()> {
    let tables = Tables::new()?;
    tables
        .session
        .state_ref()
        .write()
        .config_mut()
        .set_extension(Arc::new(IcebergMetadataCache::new(
            &IcebergMetadataCacheOptions::default(),
        )));
    tables
        .create("t", "id BIGINT, status STRING", "iceberg")
        .await?;
    tables
        .sql("INSERT INTO t SELECT id, CASE WHEN id % 4 = 0 THEN 'F' ELSE 'O' END FROM range(1000)")
        .await?;
    let inserted = metadata(&tables, "t")?;
    let path = current_entry(&inserted)
        .ok_or("no statistics")?
        .statistics_path
        .clone();

    // Sketches can't remove the rows a delete deletes: the statistics leave them unreflected.
    tables.sql("DELETE FROM t WHERE id < 100").await?;
    let unreflected = tables
        .sql("SELECT unreflected_rows FROM t.statistics WHERE current")
        .await?;
    let unreflected =
        datafusion::arrow::util::pretty::pretty_format_batches(&unreflected)?.to_string();
    assert!(unreflected.contains("| 100 "), "{unreflected}");
    let deleted = metadata(&tables, "t")?;

    // Without FOR COLUMNS, as in Spark, ANALYZE computes table statistics, which Iceberg keeps.
    tables.sql("ANALYZE TABLE t COMPUTE STATISTICS").await?;
    assert_eq!(metadata(&tables, "t")?.statistics, deleted.statistics);

    // Some columns: the others keep their sketches, as stale as they were.
    tables
        .sql("ANALYZE TABLE t COMPUTE STATISTICS FOR COLUMNS status")
        .await?;
    let partial = metadata(&tables, "t")?;
    let entry = current_entry(&partial).ok_or("no statistics")?;
    assert_ne!(entry.statistics_path, path);
    assert_eq!(property(entry, 1, "ndv"), Some("1000"));
    assert_eq!(property(entry, 2, "ndv"), Some("2"));
    assert_eq!(
        property(entry, 2, "lakeserve.unreflected-rows"),
        Some("100")
    );

    // All columns: the statistics reflect every row.
    tables
        .sql("ANALYZE TABLE t COMPUTE STATISTICS FOR ALL COLUMNS")
        .await?;
    let analyzed = metadata(&tables, "t")?;
    let entry = current_entry(&analyzed).ok_or("no statistics")?;
    assert_eq!(property(entry, 1, "ndv"), Some("900"));
    assert_eq!(property(entry, 1, "lakeserve.unreflected-rows"), None);
    Ok(())
}
