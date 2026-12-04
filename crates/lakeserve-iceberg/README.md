# lakeserve-iceberg

This crate is the Apache Iceberg table format inside DataFusion. It reads table metadata and
manifests, plans scans, writes Parquet data and delete files, plans `DELETE`, `UPDATE`, `MERGE`
and `TRUNCATE`, commits new snapshots, and serves metadata tables (`t.files`, `t.snapshots`) and
`CALL ... system.<procedure>`. It does not hold catalogs: `lakeserve-catalog-iceberg` (REST and
local warehouses) and `lakeserve-catalog-glue` answer the requests that this crate sends through
`lakeserve_catalog::manager::CatalogManager`. It does not parse or resolve SQL: `lakeserve-plan`
builds the logical plans and asks the `LakeSource` traits of `lakeserve-source` for Iceberg's
part. The block cache and Parquet reader live in `lakeserve-storage` and
`lakeserve-common-datafusion` (`scan::parquet_reader_factory`). `lakeserve-session` registers
the crate: `formats.rs` adds `IcebergLakeSource`, `planner.rs` adds `IcebergPhysicalPlanner` and
the two logical rewriters.

## Layout

Read in this order:

- `src/lake_source.rs`: `IcebergLakeSource`, the entry point. It implements `DataSource`,
  `LakeSource` and `LakeRelationProvider`: reads (`build_iceberg_scan`), writes
  (`IcebergWriteNode`, `plan_iceberg_write`), row-level commands, `CREATE` and `ALTER TABLE`.
- `src/table/`: `Table`, a loaded metadata file and its `StoreContext`. `Table::new_scan` picks the
  snapshot from the read options. `metadata_loader.rs` finds and names metadata files.
- `src/spec/`: the format itself: schemas, types, partition specs, manifests, manifest lists,
  snapshots, table metadata, `TableUpdate` and `TableRequirement`. Files with iceberg-rust's
  license header are derived from it (see `NOTICE`).
- `src/logical/`: `IcebergTableSource` (the `TableSource` of a scan), the row-level expansions
  (`delete.rs`, `update.rs`, `merge.rs`), and the rewriters `IcebergMetadataAggregateRewriter`
  (answers `COUNT`, `MIN`, `MAX` from metadata) and `IcebergTopNRewriter`.
- `src/physical/`: `IcebergPhysicalPlanner`, the `ExtensionPlanner` for table scans and
  Iceberg's logical nodes. `row_level_planner.rs` plans `RowLevelWriteNode`.
- `src/datasource/scan.rs` and `scan/`: `IcebergScan`. `scan/planning.rs` selects files,
  `snapshot_files.rs` and `files_relation.rs` read and cache a snapshot's manifests,
  `delete_manifests.rs` picks the delete manifests a scan needs, `statistics.rs`,
  `frequencies.rs` and `value_index.rs` feed estimates.
- `src/datasource/`: also `predicate.rs` (pruning by bounds and partitions),
  `position_deletes.rs` (position deletes as row selections) and `copy_on_write.rs`.
- `src/physical_plan/`: the execution plans. Writes: `plan_builder.rs` (`IcebergPlanBuilder`),
  `writer_exec.rs`, `write_requirements.rs` and `write_distribution.rs` (the exchange below a
  writer). Commits: `commit/commit_exec.rs` and `commit/validation.rs`. Reads:
  `delete_apply_exec.rs`, `manifest_scan_exec.rs`, `discovery_exec.rs`,
  `scan_by_data_files_exec.rs`, `merge_metadata_exec.rs`. `action_schema.rs` is the row format in
  which writers hand files to the commit.
- `src/operations/`: building a snapshot. `snapshot.rs` (`SnapshotProducer`,
  `SnapshotUpdateKind`), `manifests.rs`, `manifest_merge.rs`, `dv_merge.rs`, `summary.rs`,
  `statement.rs` (`CommitStatement`), `metadata_commit.rs`, `bootstrap.rs`, `staged.rs`,
  `commit_retry.rs`, `statistics_file.rs` (Puffin), and `write/` (Parquet file writers).
- `src/catalog_support/commit.rs`: `IcebergCatalogCommitMode` and
  `IcebergCatalogCommitCoordinator`, the commit requests to a catalog.
- `src/procedure/`: `CALL` procedures. `descriptor.rs` lists them, `mod.rs` plans and runs them.
- `src/metadata_relation/`: the metadata tables. `kind.rs` lists them and says which are supported.
- `src/ddl.rs`, `src/schema_evolution.rs`: `ALTER TABLE` and schema merges on write.
- `src/cache.rs`: `IcebergMetadataCache`, decoded metadata shared by a server's sessions.
- `src/options.rs` and `data/options/iceberg.yaml`: read and write options and table properties.
  `build.rs` generates `IcebergReadOptions` and `IcebergWriteOptions` from the YAML.
- `src/scoped.rs`: reads with storage credentials passed in the read's options.

## How it works

### Read

1. `IcebergLakeSource::create_source` calls `build_iceberg_scan`: resolve the table URL and
   metadata location, load `Table` through `IcebergMetadataCache`, then `Table::new_scan`.
2. Before physical planning, `IcebergFileBindingRewriter` decides how each scan takes its
   snapshot's files (below), `IcebergMetadataAggregateRewriter` answers an aggregate from
   metadata, and `IcebergTopNRewriter` hands an `ORDER BY ... LIMIT` to the scan.
3. `IcebergPhysicalPlanner::plan_table_scan` calls `IcebergScan::create_physical_plan`. A scan's
   files are the rows of its snapshot's files relation, `ListFiles` in `scan/list_files.rs`:
   the live data files that its filters may match, by partition summaries and bounds, with a limit
   or a top-N of their bounds. Decoded manifests stay in the manifest cache, and once every data
   manifest of a snapshot is there, the snapshot keeps its files as columns (`SnapshotListing` in
   `scan/listing.rs`), which a listing prunes with DataFusion's `PruningPredicate` at once.
4. The scan binds to the relation in one of two ways:
   - When the files are not at hand and the scan is the only one of a read-only query, the plan
     lists them as it reads them: `IcebergListFilesExec` streams the files as their manifests
     arrive, and `IcebergReadFilesExec` (`scan/read_files.rs`) plans each file from its footer as
     it arrives and hands it to the Parquet scan's partitions through a queue they share (the
     fork's `SharedWorkSource::fed`). Data files are read while later manifests are still being
     fetched. An aggregate whose files metadata answers is the union of its aggregate over those
     files' metadata (`scan/answered.rs`) and over the rows of the others.
   - Otherwise `plan_files` in `scan/planning.rs` chooses the files at planning, with the delete
     index for those it keeps, which joins, placement on workers and the reuse of what queries
     compute need. Planned files can be reused by a later query (`PlannedFiles`, `FilesReuse`).
     Files without equality deletes become one Parquet `DataSourceExec`. Position deletes and
     deletion vectors are row selections of that scan. Files with equality deletes go through
     `IcebergDeleteApplyExec` in a second branch of a `UnionExec`.
   `iceberg.stream_files = false` chooses every scan's files at planning.

### Write

1. `IcebergLakeSource::create_writer` returns an `IcebergWriteNode`. `IcebergPhysicalPlanner`
   plans it with `plan_iceberg_write`, which loads the table, resolves partitioning and the
   conflict validation of overwrites, and builds the write context
   (`prepare_iceberg_write_context`, which picks the schema mode for `mergeSchema`).
2. `IcebergPlanBuilder::build` places `IcebergWriterExec` over the exchange that
   `table_write_requirements` asks for, then `IcebergCommitExec` on top. Writers emit the files
   they wrote as action rows (`action_schema.rs`).
3. `IcebergCommitExec::execute` collects the files into a `CommitStatement`, picks an
   `IcebergCatalogCommitMode`, and loops: load the latest metadata, run `CommitValidation`
   against commits since the snapshot the write read, then `SnapshotProducer::prepare` writes
   manifests and the manifest list. A catalog table is published by
   `IcebergCatalogCommitCoordinator`. A path table writes the next metadata file with a
   create-only put (`MetadataFileCommit`). A conflict retries under `CommitRetryPolicy`
   (`commit.retry.*`). When the outcome is unknown, files are deleted only once the table is
   known not to have the snapshot.
4. `CREATE TABLE AS SELECT` and `REPLACE TABLE` commit a `StagedTable` with the first snapshot in
   one request (`operations/staged.rs`).

### Row-level commands

`LakeSource::plan_row_level_operation` expands `DELETE`, `UPDATE` and `MERGE` into a
`RowLevelWriteNode` (from `lakeserve-logical-plan`) in `logical/delete.rs`, `update.rs` and
`merge.rs`. `plan_iceberg_row_level_write` then plans one of three shapes: a metadata-only delete
of whole files (`plan_metadata_delete`), merge-on-read (`IcebergWriterExec::new_merge` writes
position deletes or deletion vectors), or copy-on-write (`IcebergWriterExec::new_copy_on_write`
rewrites the affected files). The table's `write.<command>.mode` property chooses. All three end
in `IcebergCommitExec` with a validation for the table's isolation level.

## Adding a procedure

`IcebergProcedureType` in `src/procedure/descriptor.rs` already names every Iceberg procedure.
To implement one:

1. Return its parameters, output fields and access from `IcebergProcedureType::descriptor`.
   `LakeProcedureAccess::MetadataRead` may run on a worker; `MetadataCommit` runs on the
   coordinator.
2. Add a match arm in `execute_iceberg_procedure` in `src/procedure/mod.rs`. Read arguments with
   the helpers in `procedure/arguments.rs`. A procedure that moves refs adds a `SnapshotOperation`
   variant in `procedure/snapshot/operation.rs`; `commit_snapshot_operation` prepares it again on
   each retry. A procedure that reads rows first is planned in `plan_procedure` with an input
   plan, as `compute_table_stats` is (`ProcedureInput`).
3. Update `descriptors_are_available_only_for_supported_procedures` in `procedure/mod.rs`, unit
   test the preparation next to it, and add a SQL test in `crates/lakeserve-session/src/tests/`.
4. Update the Procedures table in `docs/iceberg.md` and the `CALL` row in
   `docs/sql-reference.md`.

`IcebergProcedureExec` already crosses the wire. A new execution plan does not: add it to
`lakeserve-distributed/src/proto/codec/plan_encode.rs` and `plan_decode.rs` and to
`planner/portability.rs`. A new option or table property is an entry in
`data/options/iceberg.yaml` and a row in `docs/iceberg.md`.

## Tests

- Unit tests sit next to the code, in `#[cfg(test)]` modules and `tests.rs` files. There is no
  `tests/` directory. `cargo test -p lakeserve-iceberg` runs them.
- `physical_plan/write_plan_tests.rs` checks write plans after the physical optimizer.
  `commit/commit_exec/tests.rs` and `catalog_outcome_tests.rs` cover commits and lost answers.
- SQL-level tests of Iceberg tables are in `crates/lakeserve-session/src/tests/`
  (`merge_on_read.rs`, `insert.rs`, `time_travel.rs` and others), on the `Tables` helper of
  `tables.rs`. Run them with `cargo test -p lakeserve-session`.
- There are no gold files. Three benchmarks are `#[ignore]`d: `delete_manifest_bench`
  (`DELETE_BENCH_*`), `benchmark_manifest_scans` in `scan/manifest_scan_tests.rs`
  (`MANIFEST_BENCH_*`) and `exact_check_cost` in `scan/delete_manifests.rs`. Run them in an
  optimized build with `--ignored --nocapture`.

## Links

- [Iceberg](../../docs/iceberg.md): supported features, table properties, options, procedures.
- [Catalogs and storage](../../docs/catalogs.md): catalogs, credentials and table freshness.
- [Consistency and durability](../../docs/consistency.md): snapshots, commits and failed writes.
- [Architecture](../../docs/architecture.md): where this crate sits in a query.
