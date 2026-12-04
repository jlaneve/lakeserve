//! The fingerprints that EXPLAIN shows for plans over Iceberg tables.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::prelude::SessionContext;
use lakeserve_common_datafusion::fingerprint::{plan_fingerprints, query_fingerprints};
use lakeserve_execution::options::LakeserveOptions;
use lakeserve_execution::reuse_rows::{none_remote, reuse_subplans};
use lakeserve_iceberg::cache::{IcebergMetadataCache, IcebergMetadataCacheOptions};
use lakeserve_plan::config::{MapKeyDedupPolicy, PlanConfig};

use super::tables::{Result, Tables, rows_of};

/// A session over Iceberg tables whose scans apply their filters, as a server's do.
fn iceberg() -> Result<Tables> {
    let tables = Tables::new()?;
    {
        let state = tables.session.state_ref();
        let mut state = state.write();
        let config = state.config_mut();
        let options = config.options_mut();
        options.execution.parquet.pushdown_filters = true;
        // A session that reuses what its plans compute is shown their fingerprints.
        let mut lakeserve = LakeserveOptions::default();
        lakeserve.reuse.enabled = true;
        options.extensions.insert(lakeserve);
        config.set_extension(Arc::new(IcebergMetadataCache::new(
            &IcebergMetadataCacheOptions::default(),
        )));
    }
    Ok(tables)
}

/// The plan of `query`, a node to a line with its fingerprint.
async fn fingerprints(tables: &Tables, query: &str) -> Result<String> {
    fingerprints_with(tables, query, PlanConfig::default()).await
}

/// The plan of `query` in a session of `config`, a node to a line with its fingerprint.
async fn fingerprints_with(tables: &Tables, query: &str, config: PlanConfig) -> Result<String> {
    let rows = tables
        .sql_with_config(&format!("EXPLAIN VERBOSE {query}"), config)
        .await?;
    let explained = array_value_to_string(rows[0].column(0), 0)?;
    let (_, section) = explained
        .split_once("== Physical Plan (with fingerprints) ==\n")
        .ok_or("no fingerprints in EXPLAIN VERBOSE")?;
    let section = section.split("\n\n==").next().unwrap_or(section);
    Ok(section.to_string())
}

/// The fingerprint of the node of `plan` whose line holds every one of `parts`, if it has one.
fn fingerprint_of<'a>(plan: &'a str, parts: &[&str]) -> Result<Option<&'a str>> {
    let line = plan
        .lines()
        .find(|line| parts.iter().all(|part| line.contains(part)))
        .ok_or_else(|| format!("no node with {parts:?} in\n{plan}"))?;
    let fingerprint = line.split_whitespace().next().unwrap_or_default();
    Ok((fingerprint != "-").then_some(fingerprint))
}

#[tokio::test]
async fn explain_shows_the_fingerprints_of_a_join_of_iceberg_tables() -> Result<()> {
    let tables = iceberg()?;
    tables
        .create("fact", "k BIGINT, v BIGINT", "iceberg")
        .await?;
    tables
        .create("dim", "k BIGINT, name STRING", "iceberg")
        .await?;
    tables
        .sql("INSERT INTO fact SELECT id % 10, id FROM range(1000)")
        .await?;
    tables
        .sql("INSERT INTO dim SELECT id, CAST(id AS STRING) FROM range(10)")
        .await?;
    let query = |bound: i64| {
        format!("SELECT d.name, f.v FROM fact f JOIN dim d ON f.k = d.k WHERE f.v > {bound}")
    };
    let dim = ["DataSourceExec", "/dim/"];
    let fact = ["DataSourceExec", "/fact/"];
    let join = ["HashJoinExec"];

    // The side of the join that the filter does not reach keeps its fingerprint as the filter
    // changes, and the join does not.
    let first = fingerprints(&tables, &query(10)).await?;
    let second = fingerprints(&tables, &query(20)).await?;
    let build = fingerprint_of(&first, &dim)?.ok_or_else(|| first.clone())?;
    assert_eq!(build.len(), 32, "{first}");
    assert_eq!(fingerprint_of(&second, &dim)?, Some(build), "{second}");
    let joined = fingerprint_of(&first, &join)?.ok_or_else(|| first.clone())?;
    assert_ne!(fingerprint_of(&second, &join)?, Some(joined), "{second}");
    assert_eq!(
        fingerprints(&tables, &query(10)).await?,
        first,
        "the same query has the same fingerprints"
    );

    // The scan that reads the filter the join fills returns rows that depend on when it is
    // filled, and has no fingerprint of its own.
    assert_eq!(fingerprint_of(&first, &fact)?, None, "{first}");
    assert!(first.contains("reads a dynamic filter"), "{first}");

    // A write to a table changes the fingerprint of its scans, and no other.
    tables.sql("INSERT INTO fact VALUES (3, 5000)").await?;
    let written = fingerprints(&tables, &query(10)).await?;
    assert_eq!(fingerprint_of(&written, &dim)?, Some(build), "{written}");
    assert_ne!(fingerprint_of(&written, &join)?, Some(joined), "{written}");
    tables.sql("INSERT INTO dim VALUES (10, 'ten')").await?;
    let written = fingerprints(&tables, &query(10)).await?;
    assert_ne!(fingerprint_of(&written, &dim)?, Some(build), "{written}");

    // Only the verbose modes compute fingerprints.
    let plain = tables.sql(&format!("EXPLAIN {}", query(10))).await?;
    let plain = array_value_to_string(plain[0].column(0), 0)?;
    assert!(!plain.contains("fingerprints"), "{plain}");
    Ok(())
}

/// The fingerprint of the scan of table `name` in `plan`, which must have one.
fn scan_of<'a>(plan: &'a str, name: &str) -> Result<&'a str> {
    let path = format!("/{name}/");
    let scan = fingerprint_of(plan, &["DataSourceExec", &path])?;
    Ok(scan.ok_or_else(|| format!("the scan of {name} has no fingerprint in\n{plan}"))?)
}

/// The fingerprint of the root of `plan`, if it has one.
fn root_of(plan: &str) -> Result<Option<&str>> {
    fingerprint_of(plan, &[""])
}

/// The files that the scan of table `name` reads in `plan`, as the plan shows them.
fn files_of<'a>(plan: &'a str, name: &str) -> Result<&'a str> {
    let path = format!("/{name}/");
    let line = plan
        .lines()
        .find(|line| line.contains("DataSourceExec") && line.contains(&path))
        .ok_or_else(|| format!("no scan of {name} in\n{plan}"))?;
    let (_, files) = line.split_once("file_groups=").ok_or("no files")?;
    Ok(files.split("]]").next().unwrap_or(files))
}

/// The values of the first column of the rows of `query`.
async fn values(tables: &Tables, query: &str) -> Result<Vec<String>> {
    let mut values = vec![];
    for batch in tables.sql(query).await? {
        for row in 0..batch.num_rows() {
            values.push(array_value_to_string(batch.column(0), row)?);
        }
    }
    Ok(values)
}

/// The rows of `query` in a session of `config`, sorted.
async fn rows_with(tables: &Tables, query: &str, config: PlanConfig) -> Result<Vec<String>> {
    let mut rows = rows_of(&tables.sql_with_config(query, config).await?)?;
    rows.sort_unstable();
    Ok(rows)
}

/// Checks that `query` has the same fingerprint in sessions of `first` and of `second` only if
/// it returns the same rows in both. Returns whether the rows are the same, if the query has a
/// fingerprint in both.
async fn same_rows_if_same_fingerprint(
    tables: &Tables,
    query: &str,
    first: &PlanConfig,
    second: &PlanConfig,
) -> Result<Option<bool>> {
    let plans = [
        fingerprints_with(tables, query, first.clone()).await?,
        fingerprints_with(tables, query, second.clone()).await?,
    ];
    let rows = [
        rows_with(tables, query, first.clone()).await?,
        rows_with(tables, query, second.clone()).await?,
    ];
    if root_of(&plans[0])?.is_none() || root_of(&plans[1])?.is_none() {
        return Ok(None);
    }
    if root_of(&plans[0])? == root_of(&plans[1])? {
        assert_eq!(rows[0], rows[1], "{query}\n{}\n{}", plans[0], plans[1]);
    }
    // A freshly registered, configured UDF may have a different key on each plan.
    Ok(Some(rows[0] == rows[1]))
}

#[tokio::test]
async fn a_change_to_the_rows_of_a_table_changes_the_fingerprint_of_its_scan() -> Result<()> {
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, v BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id, id * 2 FROM range(100)")
        .await?;
    let query = "SELECT k, v FROM t";
    let mut plans = vec![fingerprints(&tables, query).await?];
    for change in [
        "DELETE FROM t WHERE k = 3",
        "UPDATE t SET v = 0 WHERE k = 4",
        "INSERT INTO t VALUES (100, 200)",
        "INSERT OVERWRITE t SELECT id, id FROM range(5)",
    ] {
        tables.sql(change).await?;
        let plan = fingerprints(&tables, query).await?;
        let scan = scan_of(&plan, "t")?;
        for earlier in &plans {
            assert_ne!(scan_of(earlier, "t")?, scan, "{change}\n{earlier}\n{plan}");
            assert_ne!(root_of(earlier)?, root_of(&plan)?, "{change}");
        }
        assert_eq!(fingerprints(&tables, query).await?, plan, "{change}");
        plans.push(plan);
    }

    // A snapshot of the table has the fingerprint it had when it was the table.
    let snapshots = "SELECT snapshot_id FROM t.snapshots ORDER BY committed_at";
    let snapshots = values(&tables, snapshots).await?;
    assert_eq!(snapshots.len(), plans.len());
    let mut travelled = vec![];
    for snapshot in snapshots {
        let query = format!("{query} VERSION AS OF {snapshot}");
        let plan = fingerprints(&tables, &query).await?;
        travelled.push((
            scan_of(&plan, "t")?.to_string(),
            root_of(&plan)?.map(str::to_string),
        ));
    }
    let mut expected = vec![];
    for plan in &plans {
        expected.push((
            scan_of(plan, "t")?.to_string(),
            root_of(plan)?.map(str::to_string),
        ));
    }
    // Each snapshot has those of the table when it was written, and of no other time.
    assert_eq!(travelled, expected);
    Ok(())
}

#[tokio::test]
async fn deletes_that_leave_a_file_in_place_change_the_fingerprint_of_its_scan() -> Result<()> {
    let tables = iceberg()?;
    // Position deletes in files of their own, and deletion vectors.
    for version in [2, 3] {
        let name = format!("m{version}");
        tables
            .sql(&format!(
                "CREATE TABLE {name} (k BIGINT, v BIGINT) USING iceberg LOCATION '{}' \
                 TBLPROPERTIES ('format-version' = '{version}', \
                 'write.delete.mode' = 'merge-on-read', 'write.update.mode' = 'merge-on-read')",
                tables.dir.path().join(&name).display()
            ))
            .await?;
        tables
            .sql(&format!(
                "INSERT INTO {name} SELECT id, id * 2 FROM range(100)"
            ))
            .await?;
        let query = format!("SELECT k, v FROM {name}");
        let whole = fingerprints(&tables, &query).await?;
        let mut scans = vec![scan_of(&whole, &name)?.to_string()];
        for delete in ["k = 3", "k = 4", "k > 90"] {
            tables
                .sql(&format!("DELETE FROM {name} WHERE {delete}"))
                .await?;
            let plan = fingerprints(&tables, &query).await?;
            assert_eq!(
                files_of(&plan, &name)?,
                files_of(&whole, &name)?,
                "version {version}: the delete rewrote the file"
            );
            let scan = scan_of(&plan, &name)?.to_string();
            assert!(
                !scans.contains(&scan),
                "version {version}, {delete}\n{plan}"
            );
            assert_eq!(fingerprints(&tables, &query).await?, plan);
            scans.push(scan);
        }
        let rows = values(&tables, &format!("SELECT count(*) FROM {name}")).await?;
        assert_eq!(rows, ["89"], "version {version}");
    }
    Ok(())
}

#[tokio::test]
async fn a_table_that_is_compacted_is_read_as_other_files() -> Result<()> {
    let tables = iceberg()?;
    tables.create("c", "k BIGINT, v BIGINT", "iceberg").await?;
    for start in [0, 100, 200] {
        tables
            .sql(&format!(
                "INSERT INTO c SELECT id + {start}, id FROM range(100)"
            ))
            .await?;
    }
    let query = "SELECT k, v FROM c";
    let spread = fingerprints(&tables, query).await?;
    let rows = rows_with(&tables, query, PlanConfig::default()).await?;
    tables
        .sql("INSERT OVERWRITE c SELECT id, id % 100 FROM range(300)")
        .await?;
    let compacted = fingerprints(&tables, query).await?;
    assert_ne!(
        files_of(&compacted, "c")?,
        files_of(&spread, "c")?,
        "{compacted}"
    );
    // The same rows from other files: nothing tells that they are the same without reading them.
    assert_ne!(scan_of(&compacted, "c")?, scan_of(&spread, "c")?);
    assert_eq!(
        rows_with(&tables, query, PlanConfig::default()).await?,
        rows
    );
    Ok(())
}

#[tokio::test]
async fn a_plan_that_may_return_other_rows_the_next_time_says_so() -> Result<()> {
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, v BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id, id * 2 FROM range(100)")
        .await?;

    // Any three rows are a valid result of a limit.
    let limited = fingerprints(&tables, "SELECT k FROM t LIMIT 3").await?;
    let root = limited.lines().next().unwrap_or_default();
    assert!(root.contains("[one of several valid results]"), "{limited}");
    assert!(root_of(&limited)?.is_some(), "{limited}");
    let whole = fingerprints(&tables, "SELECT k FROM t").await?;
    assert!(!whole.contains("one of several"), "{whole}");
    assert_ne!(root_of(&whole)?, root_of(&limited)?);

    // A volatile function has no fingerprint, and the scan under it has.
    let random = fingerprints(&tables, "SELECT k FROM t WHERE rand() < 0.5").await?;
    assert_eq!(root_of(&random)?, None, "{random}");
    assert!(random.contains("is volatile"), "{random}");
    scan_of(&random, "t")?;
    let random = fingerprints(&tables, "SELECT k, uuid() FROM t").await?;
    assert_eq!(root_of(&random)?, None, "{random}");
    // Encryption draws a vector for each value where the query gives none.
    let encrypted = "SELECT k, aes_encrypt(CAST(v AS STRING), '0000111122223333') FROM t";
    let random = fingerprints(&tables, encrypted).await?;
    assert_eq!(root_of(&random)?, None, "{random}");

    // The time of a query is a value of its plan: two plans of the query have one
    // fingerprint if they show one time, and two if they show two.
    let query = "SELECT k, current_timestamp() FROM t";
    let first = fingerprints(&tables, query).await?;
    let second = fingerprints(&tables, query).await?;
    // The nodes of a plan as it shows them, without their fingerprints.
    let nodes = |plan: &str| {
        let node = |line: &str| {
            line.trim_start()
                .split_once(' ')
                .map(|(_, node)| node.to_string())
        };
        plan.lines().map(node).collect::<Vec<_>>()
    };
    assert!(root_of(&first)?.is_some(), "{first}");
    assert_eq!(
        root_of(&first)? == root_of(&second)?,
        nodes(&first) == nodes(&second),
        "{first}\n{second}"
    );
    Ok(())
}

#[tokio::test]
async fn averages_preserve_the_underlying_aggregate_order_sensitivity() -> Result<()> {
    let tables = iceberg()?;
    tables
        .create("t", "k BIGINT, v DECIMAL(10, 2), f DOUBLE", "iceberg")
        .await?;
    tables
        .sql(
            "INSERT INTO t SELECT id % 3, CAST(id AS DECIMAL(10, 2)) / 4, id / 4.0 FROM range(100)",
        )
        .await?;

    // DataFusion's avg says that the order of its rows is nothing to it: an average of decimals
    // follows from the rows.
    let exact = fingerprints(&tables, "SELECT k, avg(v) FROM t GROUP BY k").await?;
    assert!(root_of(&exact)?.is_some(), "{exact}");
    assert!(!exact.contains("one of several"), "{exact}");
    // A sum of floating-point numbers depends on the order in which they are added.
    let rounded = fingerprints(&tables, "SELECT k, avg(f) FROM t GROUP BY k").await?;
    let root = rounded.lines().next().unwrap_or_default();
    assert!(root.contains("[one of several valid results]"), "{rounded}");
    Ok(())
}

#[tokio::test]
async fn float_aggregate_fingerprints_reflect_their_order_sensitivity() -> Result<()> {
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, f DOUBLE", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id % 3, IF(id % 7 = 0, -0.0, id / 4.0) FROM range(100)")
        .await?;

    for query in [
        "SELECT k, mode(f) FROM t GROUP BY k",
        "SELECT k, percentile_cont(0.25) WITHIN GROUP (ORDER BY f DESC) FROM t GROUP BY k",
    ] {
        let exact = fingerprints(&tables, query).await?;
        assert!(root_of(&exact)?.is_some(), "{exact}");
        assert!(!exact.contains("one of several"), "{exact}");
    }
    for query in [
        "SELECT k, max(f) FROM t GROUP BY k",
        "SELECT k, min(f), median(f) FROM t GROUP BY k",
        "SELECT k, sum(f) FROM t GROUP BY k",
    ] {
        let rounded = fingerprints(&tables, query).await?;
        let root = rounded.lines().next().unwrap_or_default();
        assert!(root.contains("[one of several valid results]"), "{rounded}");
    }
    Ok(())
}

#[tokio::test]
async fn the_settings_of_a_session_that_change_rows_change_the_fingerprint() -> Result<()> {
    let tables = iceberg()?;
    tables
        .create("e", "k BIGINT, v BIGINT, ts TIMESTAMP", "iceberg")
        .await?;
    tables
        .sql("INSERT INTO e SELECT id, id * 2, timestamp_seconds(1704069000 + id * 3600) FROM range(100)")
        .await?;
    let zone = |zone: &str| PlanConfig {
        session_timezone: zone.into(),
        ..Default::default()
    };
    // Whether the time zone changes the rows of each: those that it does have a fingerprint in
    // both sessions, and they are two.
    for (query, changes) in [
        ("SELECT k, v FROM e", false),
        ("SELECT k, ts FROM e", false),
        ("SELECT k, hour(ts) FROM e", true),
        ("SELECT k, date_format(ts, 'HH') FROM e", true),
        ("SELECT k, CAST(ts AS DATE) FROM e", false),
        ("SELECT k, CAST(ts AS STRING) FROM e", true),
        ("SELECT k, to_date(ts) FROM e", true),
        (
            "SELECT k, dayofmonth(ts), date_add(ts, 1), last_day(ts) FROM e",
            true,
        ),
        ("SELECT k FROM e WHERE ts > '2024-01-02'", true),
        (
            "SELECT k FROM e WHERE CAST(ts AS DATE) = DATE '2024-01-02'",
            false,
        ),
        ("SELECT k, date_trunc('day', ts) FROM e", true),
        ("SELECT k, trunc(ts, 'MM') FROM e", false),
        ("SELECT k, unix_timestamp(CAST(ts AS STRING)) FROM e", false),
        (
            "SELECT k, to_timestamp(concat('2024-01-0', CAST(k % 9 + 1 AS STRING))) FROM e",
            false,
        ),
        (
            "SELECT k, CAST(CAST(ts AS TIMESTAMP_NTZ) AS STRING) FROM e",
            true,
        ),
        (
            "SELECT k, from_utc_timestamp(ts, 'Europe/Paris') FROM e",
            true,
        ),
        (
            "SELECT k, extract(DAY FROM ts), weekofyear(ts) FROM e",
            true,
        ),
        (
            "SELECT d.k FROM e JOIN e d ON CAST(e.ts AS DATE) = CAST(d.ts AS DATE) AND d.k = 20 WHERE e.k < 30",
            false,
        ),
    ] {
        let same = same_rows_if_same_fingerprint(&tables, query, &zone("UTC"), &zone("Asia/Tokyo"))
            .await?;
        assert!(!changes || same == Some(false), "{query}: {same:?}");
    }

    let ansi = |ansi_mode: bool| PlanConfig {
        ansi_mode,
        ..Default::default()
    };
    for query in [
        "SELECT k, v FROM e",
        "SELECT CAST(v AS INT) + 1 FROM e",
        "SELECT k / v FROM e WHERE v > 0",
        "SELECT try_divide(k, v) FROM e",
        "SELECT CAST(concat('x', CAST(k AS STRING)) AS INT) IS NULL FROM e WHERE k > 1000",
        "SELECT abs(k), -k, k % 7, array(k, v)[1] FROM e",
        "SELECT k FROM e WHERE v * 10 > 5",
    ] {
        // Each has a fingerprint in both sessions, and the rows that the other returns.
        let same = same_rows_if_same_fingerprint(&tables, query, &ansi(true), &ansi(false)).await?;
        assert_eq!(same, Some(true), "{query}");
    }
    // A query that fails with ANSI on and returns rows with it off is not the same query.
    for query in [
        "SELECT k / v FROM e",
        "SELECT CAST(concat('x', CAST(k AS STRING)) AS INT) FROM e",
        "SELECT CAST(v AS INT) * 2000000000 FROM e",
        "SELECT array(k, v)[5] FROM e",
    ] {
        let on = fingerprints_with(&tables, query, ansi(true)).await?;
        let off = fingerprints_with(&tables, query, ansi(false)).await?;
        assert!(root_of(&off)?.is_some(), "{query}\n{off}");
        assert_ne!(root_of(&on)?, root_of(&off)?, "{query}\n{on}\n{off}");
    }
    Ok(())
}

#[tokio::test]
async fn a_change_to_the_columns_of_a_table_changes_the_fingerprint_if_it_changes_rows()
-> Result<()> {
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, v BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id, id * 2 FROM range(100)")
        .await?;
    let query = "SELECT k, v FROM t";
    tables.sql("ALTER TABLE t ADD COLUMN w BIGINT").await?;
    let added = fingerprints(&tables, query).await?;
    scan_of(&added, "t")?;

    // A column that takes the name of a dropped one has none of its values.
    tables.sql("ALTER TABLE t DROP COLUMN v").await?;
    tables.sql("ALTER TABLE t ADD COLUMN v BIGINT").await?;
    let replaced = fingerprints(&tables, query).await?;
    assert_eq!(files_of(&replaced, "t")?, files_of(&added, "t")?);
    assert_ne!(
        scan_of(&replaced, "t")?,
        scan_of(&added, "t")?,
        "{replaced}"
    );
    assert_eq!(values(&tables, "SELECT count(v) FROM t").await?, ["0"]);

    // Columns that trade names trade values.
    tables.sql("ALTER TABLE t RENAME COLUMN k TO x").await?;
    tables.sql("ALTER TABLE t RENAME COLUMN w TO k").await?;
    let traded = fingerprints(&tables, "SELECT k FROM t").await?;
    tables.sql("ALTER TABLE t RENAME COLUMN k TO w").await?;
    tables.sql("ALTER TABLE t RENAME COLUMN x TO k").await?;
    let restored = fingerprints(&tables, "SELECT k FROM t").await?;
    assert_ne!(scan_of(&traded, "t")?, scan_of(&restored, "t")?, "{traded}");
    Ok(())
}

#[tokio::test]
async fn a_write_to_a_partition_keeps_the_fingerprints_of_scans_of_the_others() -> Result<()> {
    let tables = iceberg()?;
    tables
        .sql(&format!(
            "CREATE TABLE p (k BIGINT, part INT) USING iceberg PARTITIONED BY (part) LOCATION '{}'",
            tables.dir.path().join("p").display()
        ))
        .await?;
    tables
        .sql("INSERT INTO p SELECT id, CAST(id % 2 AS INT) FROM range(10)")
        .await?;
    let query = "SELECT k FROM p WHERE part = 1";
    let first = fingerprints(&tables, query).await?;
    tables.sql("INSERT INTO p VALUES (100, 0)").await?;
    assert_eq!(fingerprints(&tables, query).await?, first);
    tables.sql("DELETE FROM p WHERE part = 0 AND k = 2").await?;
    assert_eq!(fingerprints(&tables, query).await?, first);
    tables.sql("INSERT INTO p VALUES (101, 1)").await?;
    let written = fingerprints(&tables, query).await?;
    assert_ne!(scan_of(&written, "p")?, scan_of(&first, "p")?, "{written}");
    assert_ne!(root_of(&written)?, root_of(&first)?);
    Ok(())
}

#[tokio::test]
async fn the_shapes_of_plans_that_have_fingerprints() -> Result<()> {
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, v BIGINT", "iceberg").await?;
    tables.create("d", "k BIGINT, v BIGINT", "iceberg").await?;
    tables
        .sql("INSERT INTO t SELECT id, id * 2 FROM range(100)")
        .await?;
    tables
        .sql("INSERT INTO d SELECT id, id * 3 FROM range(10)")
        .await?;

    // A semi join builds on the table that it looks keys up in.
    let semi = fingerprints(&tables, "SELECT k FROM t WHERE k IN (SELECT k FROM d)").await?;
    assert!(
        fingerprint_of(&semi, &["HashJoinExec"])?.is_some(),
        "{semi}"
    );
    scan_of(&semi, "d")?;
    let anti = fingerprints(
        &tables,
        "SELECT k FROM t WHERE v > 7 AND NOT EXISTS (SELECT 1 FROM d WHERE d.k = t.k)",
    )
    .await?;
    assert!(
        fingerprint_of(&anti, &["HashJoinExec"])?.is_some(),
        "{anti}"
    );
    assert_ne!(
        fingerprint_of(&anti, &["HashJoinExec"])?,
        fingerprint_of(&semi, &["HashJoinExec"])?
    );
    // The names that planning gives the columns of a scan are part of its fingerprint, and
    // they are the same in queries of the same shape.
    let filtered = fingerprints(
        &tables,
        "SELECT k FROM t WHERE v > 9 AND k IN (SELECT k FROM d)",
    )
    .await?;
    let refiltered = fingerprints(
        &tables,
        "SELECT k FROM t WHERE v > 11 AND k IN (SELECT k FROM d)",
    )
    .await?;
    assert_eq!(
        scan_of(&filtered, "d")?,
        scan_of(&refiltered, "d")?,
        "{filtered}"
    );
    scan_of(&anti, "d")?;

    let union = fingerprints(&tables, "SELECT k FROM t UNION ALL SELECT k FROM d").await?;
    assert!(root_of(&union)?.is_some(), "{union}");
    assert!(fingerprint_of(&union, &["UnionExec"])?.is_some(), "{union}");

    // Aggregations, sorts and windows have fingerprints, and so do the plans over them: the
    // same for the same query, and another for a query that groups or orders otherwise.
    for (query, other, node) in [
        (
            "SELECT v % 3, count(*) FROM t GROUP BY v % 3",
            "SELECT v % 4, count(*) FROM t GROUP BY v % 4",
            "AggregateExec",
        ),
        (
            "SELECT k FROM t ORDER BY v",
            "SELECT k FROM t ORDER BY v DESC",
            "SortExec",
        ),
        (
            "SELECT k, row_number() OVER (ORDER BY k) FROM t",
            "SELECT k, row_number() OVER (ORDER BY v) FROM t",
            "WindowAggExec",
        ),
    ] {
        let plan = fingerprints(&tables, query).await?;
        assert!(root_of(&plan)?.is_some(), "{plan}");
        assert!(fingerprint_of(&plan, &[node])?.is_some(), "{plan}");
        assert!(!plan.contains("no fingerprint"), "{plan}");
        assert_eq!(fingerprints(&tables, query).await?, plan, "{query}");
        let other = fingerprints(&tables, other).await?;
        assert_ne!(
            fingerprint_of(&other, &[node])?,
            fingerprint_of(&plan, &[node])?,
            "{plan}\n{other}"
        );
    }
    // A scan that reads the value of a scalar subquery has no fingerprint of its own, as the
    // value comes from above it: the node that evaluates the subquery has one, and the plan.
    let subquery =
        fingerprints(&tables, "SELECT k FROM t WHERE v > (SELECT avg(v) FROM d)").await?;
    assert!(root_of(&subquery)?.is_some(), "{subquery}");
    assert!(
        fingerprint_of(&subquery, &["ScalarSubqueryExec"])?.is_some(),
        "{subquery}"
    );
    assert!(
        fingerprint_of(&subquery, &["AggregateExec"])?.is_some(),
        "{subquery}"
    );
    assert_eq!(
        fingerprint_of(&subquery, &["DataSourceExec", "/t/"])?,
        None,
        "{subquery}"
    );
    scan_of(&subquery, "d")?;
    // A node whose rows no rule covers has no fingerprint, and says why; nor has a node over
    // it, while the nodes under it have theirs.
    let random = fingerprints(
        &tables,
        "SELECT t.k, rand() FROM t JOIN d ON t.k = d.k WHERE t.v > 3",
    )
    .await?;
    assert_eq!(root_of(&random)?, None, "{random}");
    assert!(random.contains("no fingerprint: "), "{random}");
    scan_of(&random, "d")?;
    Ok(())
}

#[tokio::test]
async fn explain_shows_fingerprints_to_the_sessions_that_reuse_and_to_no_others() -> Result<()> {
    let explained = async |tables: &Tables| -> Result<String> {
        let rows = tables.sql("EXPLAIN VERBOSE SELECT k FROM t").await?;
        Ok(array_value_to_string(rows[0].column(0), 0)?)
    };
    let tables = iceberg()?;
    tables.create("t", "k BIGINT, v BIGINT", "iceberg").await?;
    let shown = explained(&tables).await?;
    assert!(shown.contains("(with fingerprints)"), "{shown}");
    // A session that does not reuse is shown what it was shown before there were any.
    let set = |value: &str| {
        let state = tables.session.state_ref();
        let mut state = state.write();
        let options = state.config_mut().options_mut();
        options.set("lakeserve.reuse.enabled", value)
    };
    set("false")?;
    let plain = explained(&tables).await?;
    assert!(!plain.contains("fingerprint"), "{plain}");
    let (before, _) = shown
        .split_once("\n\n== Physical Plan (with fingerprints)")
        .ok_or("no section")?;
    assert!(plain.starts_with(before), "{plain}\n{shown}");
    // As is a session without the options of Lakeserve.
    let tables = Tables::new()?;
    tables.create("t", "k BIGINT, v BIGINT", "parquet").await?;
    let plain = explained(&tables).await?;
    assert!(!plain.contains("fingerprint"), "{plain}");
    Ok(())
}

#[tokio::test]
async fn a_query_of_several_joins_has_one_plan_however_often_it_is_planned() -> Result<()> {
    // A session whose optimizer reorders joins, as a server's does.
    let tables = iceberg()?;
    let options = lakeserve_physical_optimizer::PhysicalOptimizerOptions {
        enable_join_reorder: true,
        ..Default::default()
    };
    let state = datafusion::execution::session_state::SessionStateBuilder::new_from_existing(
        tables.session.state(),
    )
    .with_physical_optimizer_rules(lakeserve_physical_optimizer::get_physical_optimizers(
        options,
    ))
    .build();
    let tables = Tables {
        session: SessionContext::new_with_state(state),
        ..tables
    };
    for (name, rows) in [("a", 1000), ("b", 300), ("c", 100), ("d", 30)] {
        tables.create(name, "k BIGINT, v BIGINT", "iceberg").await?;
        tables
            .sql(&format!(
                "INSERT INTO {name} SELECT id % 30, id FROM range({rows})"
            ))
            .await?;
    }
    let query = "SELECT a.v, b.v, c.v, d.v FROM a \
                 JOIN b ON a.k = b.k AND a.v < b.v + 500 \
                 JOIN c ON b.k = c.k AND a.v + b.v > c.v \
                 JOIN d ON c.k = d.k AND a.v + c.v > d.v + b.v";
    let first = fingerprints(&tables, query).await?;
    assert!(root_of(&first)?.is_some(), "{first}");
    for _ in 0..20 {
        assert_eq!(fingerprints(&tables, query).await?, first);
    }
    Ok(())
}

#[tokio::test]
async fn the_settings_of_a_session_that_change_what_its_queries_mean_change_the_fingerprint()
-> Result<()> {
    let tables = iceberg()?;
    tables
        .create("e", "k BIGINT, v BIGINT, tags ARRAY<BIGINT>", "iceberg")
        .await?;
    tables
        .sql("INSERT INTO e SELECT id, id * 2, IF(id % 2 = 0, array(id), NULL) FROM range(100)")
        .await?;
    // Each setting changes the rows of some of its queries, or they would tell nothing.
    let size = |legacy_size_of_null: bool| PlanConfig {
        legacy_size_of_null,
        ansi_mode: false,
        ..Default::default()
    };
    let mut differ = 0;
    for query in [
        "SELECT k, v FROM e",
        "SELECT k, size(tags) FROM e",
        "SELECT k, cardinality(tags) FROM e",
        "SELECT k FROM e WHERE size(tags) < 0",
        "SELECT k, size(array(k, v)) FROM e",
    ] {
        let same = same_rows_if_same_fingerprint(&tables, query, &size(true), &size(false)).await?;
        differ += usize::from(same == Some(false));
    }
    assert!(differ >= 2, "{differ}");

    let keys = |map_key_dedup_policy: MapKeyDedupPolicy| PlanConfig {
        map_key_dedup_policy,
        ..Default::default()
    };
    let (fails, last) = (
        keys(MapKeyDedupPolicy::Exception),
        keys(MapKeyDedupPolicy::LastWin),
    );
    for query in [
        "SELECT k, v FROM e",
        "SELECT map(k, v, k + 1, v) FROM e",
        "SELECT map_from_arrays(array(k, k + 1), array(v, v)) FROM e",
    ] {
        same_rows_if_same_fingerprint(&tables, query, &fails, &last).await?;
    }
    // A query that fails under one policy and returns rows under the other is not one query.
    let query = "SELECT map(k % 2, k, k % 2, v) FROM e";
    let failing = fingerprints_with(&tables, query, fails.clone()).await?;
    let returning = fingerprints_with(&tables, query, last.clone()).await?;
    assert!(root_of(&returning)?.is_some(), "{returning}");
    assert_ne!(root_of(&failing)?, root_of(&returning)?, "{failing}");
    assert!(rows_with(&tables, query, fails).await.is_err());
    rows_with(&tables, query, last).await?;

    let case = |case_sensitive: bool| PlanConfig {
        case_sensitive,
        ..Default::default()
    };
    for query in [
        "SELECT k, v FROM e",
        "SELECT k AS K, v FROM e WHERE v > 10",
        "SELECT s.a FROM (SELECT named_struct('a', k, 'b', v) AS s FROM e)",
        "SELECT x.k FROM e x JOIN e y ON x.k = y.v",
    ] {
        same_rows_if_same_fingerprint(&tables, query, &case(true), &case(false)).await?;
    }
    Ok(())
}

/// The directory of the TPC-DS queries in DataFusion's tests: in a checkout of the fork beside
/// this repository, which `ci/local-forks.toml` builds against, or else in Cargo's checkout of
/// the commit that Cargo.toml pins.
fn tpcds_queries() -> Result<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let beside = manifest_dir.join("../../../datafusion/datafusion/core/tests/tpc-ds");
    if beside.is_dir() {
        return Ok(beside);
    }
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--locked"])
        .arg("--manifest-path")
        .arg(manifest_dir.join("Cargo.toml"))
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
    }
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let manifest = metadata["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|package| package["name"] == "datafusion")
        .and_then(|package| package["manifest_path"].as_str())
        .ok_or("cargo metadata lists no datafusion package")?;
    Ok(Path::new(manifest).with_file_name("tests").join("tpc-ds"))
}

/// The tables of TPC-DS, one to a line: its name, and its columns with their types.
const TPCDS_TABLES: &str = include_str!("tpcds_tables.txt");

/// The values of row `id` of a table of `columns`, as Spark selects them from `range`.
fn values_of(columns: &str) -> String {
    let value = |column: &str| match column.split_once(' ') {
        Some((_, "DATE")) => "date_add(DATE'2000-01-01', CAST(id AS INT))".to_string(),
        Some((_, data_type)) => format!("CAST(id AS {data_type})"),
        None => "id".to_string(),
    };
    columns
        .split(", ")
        .map(value)
        .collect::<Vec<_>>()
        .join(", ")
}

#[test]
fn the_fingerprints_of_a_query_are_those_of_each_node_alone_in_the_plans_of_tpcds() -> Result<()> {
    super::tables::on_server_stack(check_tpcds_fingerprints)
}

async fn check_tpcds_fingerprints() -> Result<()> {
    let tables = iceberg()?;
    for line in TPCDS_TABLES.lines() {
        let (name, columns) = line.split_once(": ").ok_or("no columns")?;
        tables.create(name, columns, "iceberg").await?;
        let values = values_of(columns);
        tables
            .sql(&format!("INSERT INTO {name} SELECT {values} FROM range(2)"))
            .await?;
    }
    let options = Arc::clone(tables.session.state_ref().read().config().options());
    let queries = tpcds_queries()?;
    let queries = queries.display();
    let (mut statements, mut nodes, mut with_fingerprint) = (0, 0, 0);
    let mut unplanned = vec![];
    for number in 1..=99 {
        let sql = std::fs::read_to_string(format!("{queries}/{number}.sql"))?;
        for statement in sql.split(';').filter(|sql| !sql.trim().is_empty()) {
            let planned = async {
                let dataframe = tables.dataframe(statement, PlanConfig::default()).await?;
                Ok::<_, Box<dyn std::error::Error>>(dataframe.create_physical_plan().await?)
            };
            let plan = match planned.await {
                Ok(plan) => plan,
                Err(e) => {
                    unplanned.push(format!("{number}: {e}"));
                    continue;
                }
            };
            // One query's fingerprints, asked about the plan and then about the plan with the
            // parts that keep their rows placed in it, as a query asks.
            let fingerprints = query_fingerprints(&options);
            let placed = reuse_subplans(Arc::clone(&plan), &options, &none_remote)?;
            for plan in [&plan, &placed] {
                let walked = plan_fingerprints(plan.as_ref(), &options);
                assert_eq!(fingerprints.plan(plan), walked, "{number}");
                plan.apply(|node| {
                    let mut alone = plan_fingerprints(node.as_ref(), &options);
                    alone.inputs.clear();
                    assert_eq!(fingerprints.of(node), alone, "{number}");
                    nodes += 1;
                    with_fingerprint += usize::from(alone.fingerprint.is_ok());
                    Ok(TreeNodeRecursion::Continue)
                })?;
            }
            statements += 1;
        }
    }
    println!(
        "{statements} statements planned, {nodes} nodes compared, {with_fingerprint} with a \
         fingerprint; not planned: {unplanned:?}"
    );
    // Of the 103 statements, the others are written in DataFusion's dialect (names in double
    // quotes, `30 days`) or do not resolve in this harness.
    assert!(statements >= 91, "{statements}: {unplanned:?}");
    assert!(
        with_fingerprint > nodes / 2,
        "{with_fingerprint} of {nodes}"
    );
    Ok(())
}
