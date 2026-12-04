# Iceberg

Lakeserve reads and writes Apache Iceberg tables in a catalog (`iceberg_rest`, `iceberg_local`,
`glue`) or at a path:

```python
spark.read.format("iceberg").load("s3://bucket/table")
```

Set table properties with `TBLPROPERTIES` or the writer's `tableProperty(...)`. Set options with
`option(...)` or SQL `OPTIONS`. See [SQL statements](sql-reference.md) and
[Status](README.md#status).

> **Unknown option keys are ignored** without a warning, as in Iceberg's Spark source.
> Unimplemented options that would change a result, such as incremental reads, fail the statement.
> See [Rejected options](#rejected-options) and [Options without effect](#options-without-effect).
> Table properties are never rejected. An unimplemented standard property is stored and has no
> effect.

## Supported features

| Feature | Status | Notes |
|---|---|---|
| Format version 2, read and write | Stable | `CREATE TABLE` makes version 2 tables unless `format-version` is set. |
| Format version 1, read and write | Experimental | Appends and overwrites work. `DELETE`, `UPDATE` and `MERGE` must use copy-on-write. Merge-on-read fails at commit. |
| Format version 3, read and write | Experimental | Deletion vectors, row lineage, column defaults and the version 3 types. Set `'format-version' = '3'` in `CREATE TABLE` or `ALTER TABLE ... SET TBLPROPERTIES`. A version 3 type or default in an older table (from `CREATE TABLE`, a write or `ALTER TABLE`) fails with `Invalid schema for v2:` and the columns at fault. A version can be raised, never lowered. |
| Position delete files | Stable | Read in every version. Written by merge-on-read `DELETE`, `UPDATE` and `MERGE` on version 2 tables, one file per data file unless `write.delete.granularity` is `partition`. A commit that adds them to a version 3 table is rejected. |
| Equality delete files | Stable | Read and applied. Never written. |
| Deletion vectors | Stable | Read. Written by merge-on-read commands on version 3 tables, merged with the data file's existing vector. |
| Row lineage | Stable | Version 3: row IDs and last-updated sequence numbers are assigned on write and kept through `UPDATE` and `MERGE`. |
| Partition transforms | Stable | `identity`, `bucket[N]`, `truncate[W]`, `year`, `month`, `day`, `hour` and `void`. Multi-argument transforms are read but cannot be added to a spec. |
| Partition evolution | Stable | `ALTER TABLE ... ADD`, `DROP` and `REPLACE PARTITION FIELD`. A dynamic or predicate overwrite fails if live files use partition specs that cannot be compared. |
| Schema evolution | Stable | Add (also nested, `FIRST`, `AFTER`), drop, rename, reorder and comment columns, and drop `NOT NULL`. Promotions: `int` to `long`, `float` to `double`, decimal to higher precision with the same scale, and on version 3 `unknown` to any type. `date` to `timestamp` is refused. A required column cannot be added to an existing table. `mergeSchema` and `MERGE ... WITH SCHEMA EVOLUTION` evolve the schema on write. |
| Column defaults | Experimental | `initial-default` and `write-default` set by other engines apply on read and write. `DEFAULT` in `CREATE TABLE`, `ADD COLUMN` or `ALTER COLUMN` is rejected. |
| `timestamp_ns`, `timestamptz_ns` | Stable | Read and written as nanosecond timestamps. |
| `variant` | Experimental | Read and written. Shredded with the `shred-variants` option. |
| `unknown` | Experimental | Read as a column of nulls. |
| `geometry`, `geography` | Experimental | Read as binary, without the geometry or geography type. |
| Time travel | Stable | By snapshot ID, branch or tag, in SQL (`VERSION AS OF`) or with read options. See [Time travel](#time-travel). |
| Time travel by timestamp | Experimental | SQL `TIMESTAMP AS OF`, the `timestampAsOf` read option and Iceberg's `as-of-timestamp` read option. |
| Branches and tags | Stable | `ALTER TABLE ... CREATE`, `REPLACE` and `DROP BRANCH` or `TAG`, with Iceberg's retention clauses. Reads of a branch or tag. The `fast_forward` procedure. |
| Writes to a branch | Not implemented | The `branch` write option is rejected, and so is writing to `table.branch_<name>`. |
| Write-audit-publish | Not implemented | The `wap-id` write option is rejected. A table with `write.wap.enabled=true` rejects every write. `publish_changes` and `cherrypick_snapshot` are not implemented. |
| Name mapping | Stable | `schema.name-mapping.default` resolves columns of data files without field IDs. Schema changes update the mapping. |
| Sort order and distribution | Stable | `ALTER TABLE ... WRITE ORDERED BY`, `LOCALLY ORDERED BY`, `DISTRIBUTED BY PARTITION` and `UNORDERED`. Writes follow `write.distribution-mode` as Iceberg's Spark integration does. |
| Copy-on-write and merge-on-read | Stable | Per command, with `write.delete.mode`, `write.update.mode` and `write.merge.mode`. Copy-on-write unless set. |
| Isolation levels | Stable | `serializable` (default) or `snapshot`, per command with `write.delete.isolation-level`, `write.update.isolation-level` and `write.merge.isolation-level`. Appends never conflict. `INSERT OVERWRITE` and dynamic overwrites are checked only when the `isolation-level` write option is set. |
| Table statistics (Puffin) | Experimental | `compute_table_stats` and `ANALYZE TABLE ... FOR COLUMNS` write theta sketches (`apache-datasketches-theta-v1`) with `ndv`, which planning reads. Also two [Lakeserve blob types](#lakeserve-extensions). No partition statistics. |
| Metadata tables | Stable | `files`, `history`, `manifests`, `metadata_log_entries`, `refs`, `snapshots`, and `statistics` (Lakeserve's own), read as `<table>.<name>`. Time travel on a metadata table is rejected. |
| Other metadata tables | Not implemented | `entries`, `data_files`, `delete_files`, `partitions`, `position_deletes`, `all_data_files`, `all_delete_files`, `all_entries`, `all_files` and `all_manifests` are rejected. |
| ORC and Avro data files | Not implemented | Lakeserve writes Parquet only, whatever `write.format.default` says. Reading ORC or Avro data files fails. |
| Table encryption | Not implemented | Encryption keys and `key_metadata` are ignored. An encrypted table cannot be read. |
| Views | Experimental | In `iceberg_rest` catalogs whose server offers the view endpoints, with the `spark` dialect. See [SQL statements](sql-reference.md). |
| Paged listings from an `iceberg_rest` catalog | Stable | `SHOW DATABASES`, `SHOW TABLES`, `SHOW VIEWS` and `DROP DATABASE ... CASCADE` read every page. A repeated page token fails the statement. |
| Vended credentials from an `iceberg_rest` catalog | Not implemented | Requested, and a warning is logged when vended. Reads and writes use the server's own storage credentials. |
| Remote signing from an `iceberg_rest` catalog | Not implemented | Logged as a warning. Requests are signed with the server's own credentials. |
| Server-side scan planning | Not implemented | A table whose catalog requires it is rejected when read. |

### Time travel

```sql
SELECT * FROM events VERSION AS OF 123456789;
SELECT * FROM events TIMESTAMP AS OF '2019-01-29 00:37:58';
```

- `VERSION AS OF` (or `FOR SYSTEM_VERSION AS OF`) takes a snapshot ID or a string. A numeric string
  is a snapshot ID. Any other string names a branch or tag.
- `TIMESTAMP AS OF` (or `FOR SYSTEM_TIME AS OF`) takes a constant expression in the session time
  zone. It reads the last snapshot log entry, in log order, at or before that time, or without a
  log, the latest snapshot committed by then.
- A new snapshot becomes current at its commit time (`committed_at` in `snapshots`). A rollback
  makes a snapshot current at the time of the rollback.
- Reads of a tag, snapshot ID or timestamp use that snapshot's schema. Reads of a branch use the
  table's current schema.
- Among read options, `snapshot-id` wins over a branch or tag, which wins over `timestampAsOf`.
  Giving several is not an error.
- `as-of-timestamp` with any of the others fails with `Cannot set both snapshot-id and
  as-of-timestamp to select which table snapshot to scan` (naming the other option).
- A time before the first snapshot log entry fails with `Cannot find a snapshot older than` and
  the time, such as `2017-11-16T22:31:08.123+00:00`.

### Storage credentials

Pass storage credentials for one read as read options, with Iceberg's FileIO names:

| Store | Options |
|---|---|
| S3 | `s3.access-key-id`, `s3.secret-access-key`, `s3.session-token`, `s3.region` (or `client.region`), `s3.endpoint`, `s3.path-style-access` |
| Google Cloud Storage | `gcs.oauth2.token` |
| Azure | `adls.token` or `adls.sas-token.<account host>` |

The read then uses only these credentials and bypasses the server's shared caches. Give options
for one store only. Any other option under `s3.`, `gcs.`, `adls.`, `azure.` or `client.` is an
error. Writes with storage options are rejected.

## Table properties

Unless a row says otherwise, Lakeserve reads these standard Iceberg properties when it plans or
commits a write, and an invalid value is an error.

| Property | Default | Meaning | Status |
|---|---|---|---|
| `format-version` | `2` | `1`, `2` or `3` for a new table. Setting it on an existing table upgrades it. Lowering it is an error. Version 3 types and defaults need `3`. | Stable |
| `write.delete.mode` | `copy-on-write` | How `DELETE` changes rows. `copy-on-write` rewrites data files. `merge-on-read` writes delete files or deletion vectors. Also used by `TRUNCATE TABLE`. | Stable |
| `write.update.mode` | `copy-on-write` | The same for `UPDATE`. | Stable |
| `write.merge.mode` | `copy-on-write` | The same for `MERGE`. | Stable |
| `write.delete.isolation-level` | `serializable` | `serializable` or `snapshot`: which concurrent commits make a `DELETE` fail at commit. | Experimental |
| `write.update.isolation-level` | `serializable` | The same for `UPDATE`. | Experimental |
| `write.merge.isolation-level` | `serializable` | The same for `MERGE`. | Experimental |
| `write.target-file-size-bytes` | `512 MiB` (536870912) | Size at which a writer closes a data file and starts another. | Stable |
| `write.delete.target-file-size-bytes` | `64 MiB` (67108864) | Size at which a position delete file is closed. | Experimental |
| `write.delete.granularity` | `file` | Version 2 position deletes: `file` writes one file per data file, `partition` one per partition. Version 3 always uses one deletion vector per data file. | Stable |
| `write.distribution-mode` | see below | How insert rows are spread over writers: `none`, `hash` (by partition) or `range` (by sort order). Unset: `range` if sorted, `hash` if partitioned, else `none`. | Stable |
| `write.delete.distribution-mode` | `hash` | The same for `DELETE`. | Stable |
| `write.update.distribution-mode` | `hash` | The same for `UPDATE`. | Stable |
| `write.merge.distribution-mode` | see below | The same for `MERGE`. Unset: `hash` if partitioned. Copy-on-write on an unpartitioned table uses the insert rule. | Stable |
| `write.spark.fanout.enabled` | `true` | Keeps a file open per partition, so rows need not be clustered by partition. The `fanout-enabled` write option overrides it. | Stable |
| `write.parquet.compression-codec` | `zstd` | `zstd`, `snappy`, `gzip`, `lz4` or `uncompressed` (`none`). `CREATE TABLE` sets `zstd` on new tables. | Stable |
| `write.parquet.compression-level` | `3` for zstd | Level of `zstd` or `gzip`. | Stable |
| `write.parquet.row-group-size-bytes` | `128 MiB` (134217728) | Most bytes in a row group of a data file. | Stable |
| `write.parquet.page-size-bytes` | `1 MiB` (1048576) | Size limit of a data page. | Experimental |
| `write.parquet.page-row-limit` | `20000` | Most rows in a data page. | Experimental |
| `write.parquet.dict-size-bytes` | `2 MiB` (2097152) | Size limit of a column chunk's dictionary page. Beyond it, the column falls back to plain values. | Stable |
| `write.parquet.bloom-filter-enabled.column.<name>` | unset | `true` writes a Bloom filter for the column (dotted path for a nested field). `false` excludes it from the default filters. See [Bloom filters](#bloom-filters). | Stable |
| `write.parquet.bloom-filter-fpp.column.<name>` | `0.01` | False positive probability of the column's filter, above 0 and below 1. | Stable |
| `write.parquet.bloom-filter-max-bytes` | `1 MiB` (1048576) | Most bytes of one column's filter in one row group. | Stable |
| `write.parquet.shred-variants` | `false` | Writes `variant` columns shredded, with a schema inferred from the first rows. The `shred-variants` write option overrides it. | Experimental |
| `write.parquet.variant-inference-buffer-size` | `100` | Rows buffered to infer the shredding schema. The `variant-inference-buffer-size` write option overrides it. | Experimental |
| `write.metadata.metrics.default` | `truncate(16)` | Column metrics kept in manifests: `none`, `counts`, `full` or `truncate(N)`. An invalid value is logged and the default used. | Stable |
| `write.metadata.metrics.column.<name>` | unset | Metrics mode of one column. | Stable |
| `write.metadata.metrics.max-inferred-column-defaults` | `100` | If `write.metadata.metrics.default` is unset and the table has more fields, only this many get `truncate(16)` and the rest `none`. Sort order columns always keep bounds. | Stable |
| `write.data.path` | `<table location>/data` | Where data files are written. | Stable |
| `write.folder-storage.path` | unset | Older name of `write.data.path`, used when that is unset. | Stable |
| `write.metadata.compression-codec` | `none` | `none` or `gzip` (written as `.gz.metadata.json`) for new metadata files. | Stable |
| `write.metadata.previous-versions-max` | `100` | Earlier metadata files kept in the metadata log. | Stable |
| `write.metadata.delete-after-commit.enabled` | `false` | `true` deletes the metadata files a commit drops from the metadata log. | Stable |
| `commit.retry.num-retries` | `4` | Retries after a commit conflict. | Stable |
| `commit.retry.min-wait-ms` | `100` | First wait before a retry, doubled each retry, with jitter. | Stable |
| `commit.retry.max-wait-ms` | `60000` | Longest wait between retries. | Stable |
| `commit.retry.total-timeout-ms` | `1800000` | Time after which a write stops retrying. | Stable |
| `commit.manifest-merge.enabled` | `true` | Whether a commit merges small manifests. | Stable |
| `commit.manifest.target-size-bytes` | `8 MiB` (8388608) | Target size of merged manifests. | Stable |
| `commit.manifest.min-count-to-merge` | `100` | Manifests a partition spec needs before they are merged. | Stable |
| `schema.name-mapping.default` | unset | JSON name mapping for data files without field IDs. | Stable |
| `gc.enabled` | `true` | `false` makes `DROP TABLE ... PURGE` fail. In an `iceberg_local` catalog, `DROP TABLE` without `PURGE` deletes the directory anyway. | Experimental |
| `write.wap.enabled` | `false` | `true` makes every write fail with an error naming the property. | Not implemented |

`commit.retry.*` applies to writes and to `ALTER TABLE` on tables in a catalog. The snapshot
procedures (`rollback_to_snapshot` and the others) and `ALTER TABLE` on a path table retry a
conflict five times without waiting, whatever these properties say.

These keys are reserved and not stored as properties: `uuid`, `snapshot-count`,
`current-snapshot-id`, `current-snapshot-summary`, `current-snapshot-timestamp-ms`,
`current-schema`, `default-partition-spec`, `default-sort-order`, `metadata-location`,
`metadata_location` and `previous_metadata_location` (in any case), and keys starting with
`metadata.` or `__lakeserve.`. `format-version` sets the table's version instead.

`OPTIONS` given to `CREATE TABLE` are stored as `option.<key>` properties. None is read back
from them.

### Standard properties without effect

Lakeserve stores and ignores these. Other engines apply them as Iceberg defines.

| Property | Default | Meaning | Status |
|---|---|---|---|
| `write.format.default` | `parquet` | Data file format. Lakeserve always writes Parquet. The value only labels the table in `DESCRIBE`. | Not implemented |
| `write.delete.format.default` | `parquet` | Delete file format. | Not implemented |
| `write.parquet.bloom-filter-ndv.column.<name>` | unset | Expected distinct values of a column's Bloom filter. Lakeserve sizes filters from `write.parquet.bloom-filter-max-bytes`. | Not implemented |
| `write.parquet.stats-enabled.column.<name>` | unset | Whether a column's Parquet statistics are written. Lakeserve writes them for every column. Renamed with its column. | Not implemented |
| `write.parquet.row-group-check-min-record-count`, `write.parquet.row-group-check-max-record-count` | Iceberg's | Row group size checks. | Not implemented |
| `write.delete.parquet.*` | Iceberg's | Parquet settings of delete files (row group, page and dictionary size, codec, level, row group checks). | Not implemented |
| `write.avro.*`, `write.delete.avro.*` | Iceberg's | Avro data and delete files. | Not implemented |
| `write.orc.*`, `write.delete.orc.*` | Iceberg's | ORC data and delete files. | Not implemented |
| `write.manifest.compression-codec`, `write.manifest.compression-level`, `write.manifest-lists.enabled` | Iceberg's | Manifest file compression. | Not implemented |
| `write.metadata.path` | `<table location>/metadata` | Where metadata files are written. | Not implemented |
| `write.object-storage.enabled`, `write.object-storage.partitioned-paths`, `write.object-storage.path` | Iceberg's | Hashed object-storage file layout. | Not implemented |
| `write.location-provider.impl` | unset | Custom location provider. | Not implemented |
| `write.summary.partition-limit` | `0` | Partition summaries in snapshot summaries. | Not implemented |
| `write.upsert.enabled` | `false` | Upsert writes. | Not implemented |
| `write.spark.accept-any-schema`, `write.spark.auto-schema-evolution.enabled`, `write.spark.advisory-partition-size-bytes` | Iceberg's | Spark write behaviour. Use the `mergeSchema` write option for schema evolution. | Not implemented |
| `commit.status-check.num-retries`, `commit.status-check.min-wait-ms`, `commit.status-check.max-wait-ms`, `commit.status-check.total-timeout-ms` | Iceberg's | Checks of an unknown commit outcome. | Not implemented |
| `history.expire.max-snapshot-age-ms`, `history.expire.min-snapshots-to-keep`, `history.expire.max-ref-age-ms` | Iceberg's | Snapshot retention for `expire_snapshots`, which Lakeserve does not run. | Not implemented |
| `read.split.target-size`, `read.split.metadata-target-size`, `read.split.planning-lookback`, `read.split.open-file-cost`, `read.split.adaptive-size.enabled` | Iceberg's | Scan split planning. Lakeserve plans splits its own way. | Not implemented |
| `read.parquet.vectorization.enabled`, `read.parquet.vectorization.batch-size`, `read.orc.vectorization.enabled`, `read.orc.vectorization.batch-size` | Iceberg's | Vectorized reads. | Not implemented |
| `read.data-planning-mode`, `read.delete-planning-mode` | Iceberg's | Local or distributed planning. | Not implemented |
| `identifier-fields.rely` | `false` | Identifier fields as an optimizer hint. | Not implemented |
| `compatibility.snapshot-id-inheritance.enabled` | `false` | Snapshot ID inheritance. | Not implemented |
| `engine.hive.enabled`, `engine.hive.lock-enabled` | Iceberg's | Hive integration. | Not implemented |
| `encryption.key-id`, `encryption.data-key-length` | unset | Table encryption. | Not implemented |

### Lakeserve extensions

These properties are Lakeserve's own, in Iceberg's `write.parquet.` namespace. Other engines
ignore them, and the files they shape are ordinary Parquet.

| Property | Default | Meaning | Status |
|---|---|---|---|
| `write.parquet.bloom-filter-enabled.default` | `true` | Writes Bloom filters for up to 32 top-level `int`, `long`, `string`, `uuid`, `fixed` and `binary` columns, except the leading sort column and identity partition sources. `false` writes filters only for columns named by `write.parquet.bloom-filter-enabled.column.<name>`. | Experimental |
| `write.parquet.bloom-filter-workload-aware` | `false` | `true` picks the default filter columns from recent point lookups on the table, instead of schema order. What the server learns is lost on restart. | Experimental |
| `write.parquet.adaptive-compression.enabled` | `true` | Writes uncompressed the columns that the table's codec barely shrinks. | Experimental |
| `write.parquet.delta-encoding.enabled` | `true` | Lets data files use Parquet's DELTA encodings. `false` writes plain values for columns without a dictionary, for Iceberg readers before 1.10, which cannot vectorize DELTA. | Experimental |

`compute_table_stats` also writes two Lakeserve Puffin blob types, both Experimental:

- `lakeserve-frequent-items-v1`: the most frequent values of each column.
- `lakeserve-column-group-theta-v1`: distinct counts of the column groups named by the
  procedure's `column_groups` argument.

They are listed only in the Puffin file's footer, not in the table's metadata, so other readers
are unaffected.

### Bloom filters

A Bloom filter lets a scan skip row groups that cannot hold a value looked up by equality: `=`,
`IN`, and join keys passed from a join's selective side. Unlike min/max statistics, it helps on
columns that are not sorted or clustered. Lakeserve writes filters by default. Iceberg Java and
Spark write none unless the table names columns.

- Each filter covers one column chunk and shrinks to its row group's distinct values: about 1.2
  bytes per value, up to `write.parquet.bloom-filter-max-bytes`.
- A default filter is skipped for a row group where the column repeats each value 100 times or
  more on average.

Cost and benefit of the defaults on 100 GB across eight tables, 16 cores:

| | Default filters | No filters |
|---|---|---|
| Size of the 8 tables | 26.4 GB | 22.7 GB |
| Write CPU of the 8 tables | 829 s | 652 s |
| Warm point lookups on high-cardinality columns (free-text comments, part and order keys, a join filtered by part name) | 23 to 86 ms | 100 to 1,375 ms |
| 22 analytical queries over the tables, warm | 18.2 s | 18.4 s |

To turn them off, set `'write.parquet.bloom-filter-enabled.default' = 'false'`. To choose
columns, set `write.parquet.bloom-filter-enabled.column.<name>` to `true` or `false`. Changes
apply to files written later. Existing files keep their filters.

## Read and write options

Option names are case-insensitive.

### Read options

| Option | Default | Meaning | Status |
|---|---|---|---|
| `snapshot-id` (`snapshotId`, `snapshot_id`, `versionAsOf`, `version_as_of`) | unset | Reads the snapshot with this ID. | Stable |
| `branch` (`tag`, `ref`, `use_ref`, `iceberg.ref`) | unset | Reads the snapshot that this branch or tag names. `main` is the current snapshot. | Stable |
| `timestampAsOf` (`timestamp_as_of`) | unset | Reads the snapshot current at this time: RFC 3339 (`2024-01-02T03:04:05Z`), or `yyyy-MM-dd HH:mm:ss[.SSS]` with a space or `T`, as UTC. Not epoch milliseconds. | Experimental |
| `as-of-timestamp` | unset | The same, in epoch milliseconds, as in Iceberg. Not allowed with `snapshot-id`, a branch or tag, or `timestampAsOf`. | Experimental |
| `metadata_as_data_read` (`metadataAsDataRead`; table property `option.metadata_as_data_read`) | `false` | No effect. Scans list their snapshot's files in the plan, and read them as they are listed when they are not cached (see `iceberg.stream_files`). Accepted so that reads and tables that set it keep working. | Not implemented |
| storage options (`s3.*`, `gcs.*`, `adls.*`) | unset | Credentials of the read. See [Storage credentials](#storage-credentials). | Experimental |

### Write options

| Option | Default | Meaning | Status |
|---|---|---|---|
| `mergeSchema` (`merge-schema`, `merge_schema`) | `false` | `true` adds the input's new columns to the table and widens types as Iceberg allows. | Stable |
| `overwriteSchema` (`overwrite_schema`) | `false` | `true` lets an overwrite replace the table's schema with the input's. | Stable |
| `overwrite-mode` | `static` | `dynamic` makes a full overwrite replace only the partitions the input has rows for. | Stable |
| `isolation-level` | unset | `serializable` or `snapshot`. Checks an overwrite against commits since `validate-from-snapshot-id`, or since the table's start. Unset, overwrites are not checked. | Experimental |
| `validate-from-snapshot-id` | unset | Snapshot from which `isolation-level` checks commits. | Experimental |
| `target-file-size-bytes` | `write.target-file-size-bytes` | Overrides the table's target data file size. | Stable |
| `distribution-mode` | `write.distribution-mode` | Overrides the table's distribution mode: `none`, `hash` or `range`. | Stable |
| `fanout-enabled` | `write.spark.fanout.enabled` | Overrides whether writers keep a file open for every partition. | Stable |
| `compression-codec` | `write.parquet.compression-codec` | Overrides the table's codec for this write. | Stable |
| `compression-level` | `write.parquet.compression-level` | Overrides the table's compression level for this write. | Stable |
| `shred-variants` (`shredVariants`, `shred_variants`) | `write.parquet.shred-variants` | Overrides whether `variant` columns are written shredded. | Experimental |
| `variant-inference-buffer-size` (`variantInferenceBufferSize`, `variant_inference_buffer_size`) | `write.parquet.variant-inference-buffer-size` | Overrides the rows buffered to infer the shredding schema. | Experimental |
| `branch`, `wap-id` | unset | Rejected. See [Rejected options](#rejected-options). | Not implemented |

### Rejected options

Ignoring these would change a result, so a read or write that sets one fails at planning with an
`invalid option` error naming it. A table property with the same name is stored and ignored.

| Option | Scope | Iceberg meaning | Status |
|---|---|---|---|
| `start-snapshot-id`, `end-snapshot-id` | read | Incremental reads of the rows appended after one snapshot, up to another. | Not implemented |
| `start-timestamp`, `end-timestamp` | read | Changelog reads between two times. | Not implemented |
| `scan-task-set-id` | read | Reads a scan task set that a Spark procedure planned. | Not implemented |
| `branch` | write | Writes to a branch. | Not implemented |
| `wap-id` | write | Stages the write for write-audit-publish. | Not implemented |
| `snapshot-property.<key>` | write | Custom snapshot summary properties. | Not implemented |
| `rewritten-file-scan-task-set-id` | write | Files that a rewrite replaces. | Not implemented |
| `output-spec-id` | write | Partition spec of the written files. | Not implemented |

### Options without effect

Lakeserve accepts and ignores these.

| Option | Scope | Iceberg meaning | Status |
|---|---|---|---|
| `split-size`, `lookback`, `file-open-cost` | read | Split planning. | Not implemented |
| `vectorization-enabled`, `batch-size` | read | Vectorized reads. | Not implemented |
| `aggregate-push-down-enabled` | read | Aggregate pushdown. | Not implemented |
| `locality` | read | Locality-aware split planning. | Not implemented |
| `streaming-skip-delete-snapshots`, `streaming-skip-overwrite-snapshots`, `stream-from-timestamp`, `streaming-max-files-per-micro-batch`, `streaming-max-rows-per-micro-batch`, `streaming-snapshot-polling-interval-ms`, `async-micro-batch-planning-enabled`, `async-queue-preload-file-limit`, `async-queue-preload-row-limit` | read | Streaming reads. | Not implemented |
| `write-format`, `delete-format` | write | Data and delete file format. Lakeserve writes Parquet. | Not implemented |
| `target-delete-file-size-bytes` | write | Delete file size. Use the `write.delete.target-file-size-bytes` property. | Not implemented |
| `delete-granularity` | write | Delete granularity. Use the `write.delete.granularity` property. | Not implemented |
| `check-nullability`, `check-ordering` | write | Input schema checks. | Not implemented |
| `output-sort-order-id` | write | Sort order recorded for the written files. | Not implemented |
| `use-table-distribution-and-ordering` | write | Whether the table's distribution and ordering apply. | Not implemented |
| `compression-strategy`, `advisory-partition-size` | write | ORC strategy, Spark partition size. | Not implemented |

## Procedures

Call a procedure as `CALL [catalog.]system.<name>(...)`, with positional or named
(`name => value`) arguments:

```sql
CALL spark_catalog.system.rollback_to_snapshot(table => 'events', snapshot_id => 42);
```

`ANALYZE TABLE ... COMPUTE STATISTICS FOR COLUMNS` runs `compute_table_stats`.

| Procedure | Arguments | Meaning | Status |
|---|---|---|---|
| `rollback_to_snapshot` | `table`, `snapshot_id` | Makes an ancestor of the current snapshot current. Returns `previous_snapshot_id`, `current_snapshot_id`. | Stable |
| `rollback_to_timestamp` | `table`, `timestamp` | Makes current the snapshot that was current at the timestamp. Returns the same columns. | Stable |
| `set_current_snapshot` | `table`, `snapshot_id` or `ref` (exactly one) | Makes any snapshot, or the one a branch or tag names, current. Returns the same columns. | Stable |
| `fast_forward` | `table`, `branch`, `to` | Moves `branch` to the head of `to`, which must descend from it. Returns `branch_updated`, `previous_ref`, `updated_ref`. | Stable |
| `ancestors_of` | `table`, `snapshot_id` (optional) | Lists the snapshot (default current) and its ancestors. Returns `snapshot_id`, `timestamp` (milliseconds). | Stable |
| `compute_table_stats` | `table`, `snapshot_id`, `columns`, `column_groups` (all but `table` optional) | Writes and registers a statistics file for the snapshot (default current). It sketches `columns` (default every primitive top-level column) and `column_groups` (`array('a,b', 'c,d')`). Returns `statistics_file`. | Experimental |

These procedures are Not implemented:

- `rewrite_data_files`, `rewrite_manifests`, `rewrite_position_delete_files`,
  `remove_orphan_files` and `expire_snapshots` fail with an error pointing to Spark or the
  catalog's table optimizers.
- `cherrypick_snapshot`, `publish_changes`, `add_files`, `migrate`, `snapshot`, `register_table`,
  `create_changelog_view`, `compute_partition_stats` and `rewrite_table_path` are rejected.

Any other name in the `system` namespace is an unknown procedure.

## Maintenance and file deletion

Lakeserve does not compact, expire snapshots or remove orphan files. Use Spark
(`rewrite_data_files`, `expire_snapshots`, `remove_orphan_files`) or the catalog's table
optimizers.

Lakeserve deletes files only in these cases, and when it drops a table in an
[`iceberg_local` catalog](#iceberg_local-catalogs):

- A failed or stopped write deletes the files it wrote, unless it may have committed.
- With `write.metadata.delete-after-commit.enabled`, a commit deletes the metadata files it drops
  from the metadata log.
- `compute_table_stats` and `ANALYZE TABLE ... FOR COLUMNS` delete superseded statistics files.
  If the new file's commit fails, it stays as an orphan.
- `DROP TABLE ... PURGE` drops the table from the catalog, then deletes every file its metadata
  versions reach (data, delete, manifest, manifest list, statistics and metadata files). A table
  with `gc.enabled=false` is not dropped.

During `PURGE`, a file that cannot be deleted stays, with a warning in the server log, and the
statement succeeds. Everything the current snapshots reach must be readable. Missing manifests and
manifest lists that only earlier metadata names (as after `expire_snapshots`) are skipped.

In a REST or Glue catalog:

- `DROP TABLE ... PURGE` deletes the files from Lakeserve and never asks the catalog to purge
  (`purgeRequested=false`). If the files cannot be listed, the table is dropped, nothing is
  deleted and the server logs a warning.
- `DROP TABLE` without `PURGE` and `DROP DATABASE ... CASCADE` only remove tables from the
  catalog. No files are deleted.

### `iceberg_local` catalogs

`lakeserve start` creates an `iceberg_local` catalog. A table is its directory
`<warehouse>/<namespace>/<table>`, as in Iceberg's Hadoop catalog.

Keep the warehouse under a path without spaces if other engines are to read its tables. Lakeserve
records a table's location and its files' as `file:` URLs, in which a space is `%20`
(`file:///data/my%20lake/...`). Lakeserve reads them back; Spark and other readers that take a
location as a plain path look for a directory named `my%20lake` and do not find the files.

- `DROP TABLE`, with or without `PURGE`, deletes the directory and everything in it, data files
  included. The table cannot be recovered.
- Without `PURGE`, this ignores `gc.enabled` and deletes nothing outside the directory, such as
  data files under a `write.data.path` elsewhere.
- `PURGE` also deletes files outside the directory that the table's metadata reaches. A table with
  `gc.enabled=false`, or whose files cannot be listed, is not dropped.
- Metadata files are deleted first. A drop that fails partway leaves either the table as it was,
  or a directory that is no longer a table, whose files are listed as a namespace.
- `DROP DATABASE ... CASCADE` drops each table as `DROP TABLE` does, then deletes the namespace's
  directory.
