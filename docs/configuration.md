# Server configuration

A Lakeserve process reads its configuration at startup from built-in defaults, an optional TOML
file (`--config FILE`) and `LAKESERVE_<SECTION>__<KEY>` environment variables. Per-session
settings are [session settings](sql-settings.md); addresses, secrets and files are
[command-line flags](cli.md). The Status column is defined in [README.md](README.md#status).
Settings for developers' testing and tuning are on [internal settings](internal-settings.md).

```toml
[memory]
fraction = 0.7

[block_cache.disk]
path = "/data/cache"
size = 429496729600

[catalog]
default_catalog = "lake"
list = [
  { name = "lake", type = "iceberg_rest", uri = "https://catalog.example.com", warehouse = "analytics", bearer_access_token_file = "/var/run/secrets/catalog-token" },
]

[session.lakeserve.distributed]
single_worker_threshold = 268435456
```

## How settings combine

Each key takes the last value given, in this order:

1. The built-in default listed on this page.
2. The command's defaults: `block_cache.disk.path = "auto"` for `coordinator` and `worker`, and
   [these](cli.md#lakeserve-start) for `start`.
3. The TOML file, as tables or dotted keys (`block_cache.disk.path = "/data/cache"`).
4. Environment variables: `LAKESERVE_` plus the key in any case, with `__` for each dot.
   `LAKESERVE_BLOCK_CACHE__DISK__PATH=/data/cache` sets `block_cache.disk.path`.

Variable values are read as TOML:

| Value | Example |
|---|---|
| Number or boolean, plain | `LAKESERVE_SESSION__DATAFUSION__EXECUTION__BATCH_SIZE=4096` |
| List or table, inline | `LAKESERVE_RUNTIME__TEMPORARY_FILES__PATHS='["/data/spill"]'` |
| String that would read as a number, quoted | `LAKESERVE_PARQUET__WRITER_VERSION='"2.0"'` |

A list, such as `catalog.list`, replaces the earlier list whole, including `start`'s `local`
catalog. Tables, including `session`, merge key by key.

Startup fails on an unknown section or key, or an invalid value (a share out of range, an unknown
enumeration value, a block cache under 1 GiB). Variables whose first part is not a section, such as
`LAKESERVE_PASSWORD`, are ignored.

## Seeing the configuration in use

```sql
SELECT * FROM system.session.options
```

This returns one row per key of `runtime`, `execution`, `parquet`, `catalog`, `optimizer`,
`spark`, `iceberg`, `telemetry` and `session`, as dotted keys and TOML values. The server logs what
it derived from `memory`, `block_cache`, `admission` and `mesh` at startup, in lines starting
`memory:` and `admission:`.

## Secrets

- `oauth_access_token` and `bearer_access_token` show as `[REDACTED]`. No other key is treated as
  secret. Prefer `bearer_access_token_file`, which keeps the token out of the environment and the
  configuration file.
- AWS credentials come from the default AWS credential chain, never from configuration.

## Runtime

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `runtime.temporary_files.paths` | `[]` | Local directories for spill files, spread across them. Empty: `spill` beside the block cache directory if any, else the OS temporary directory if it is on a disk. Each server uses a directory of its own in each. | Stable |
| `runtime.temporary_files.max_size` | `auto` | Most bytes all spill files take; `0` disables spilling, so a query that needs to spill fails. `auto` is 90% of the free space plus the block cache's usage on that disk (at most 64 GiB in the OS temporary directory), recomputed every 5 s. | Stable |
| `runtime.temporary_files.compression` | `lz4_frame` | Codec of spill files (Arrow IPC): `uncompressed`, `lz4_frame` or `zstd`. Workers take the coordinator's value. | Stable |
| `runtime.read_http_urls` | `false`; `true` for `lakeserve local` and a `lakeserve start` on loopback addresses | Read files at `http://` and `https://` URLs of web servers ([HTTP and HTTPS URLs](sql-data-sources.md#http-and-https-urls)). It lets any client make the server request any URL it reaches, including private addresses and cloud metadata endpoints. | Experimental |
| `runtime.stack_size` | `8388608` (8 MiB) | Stack bytes per runtime thread. Raise it if deeply nested expressions overflow the stack while planning. | Stable |

## Execution

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `execution.default_parallelism` | `0` | Partitions per plan node. `0` uses the cores of the process that runs the query (a worker's, when there are workers). Above `0`, every query uses exactly that many, like `SET datafusion.execution.target_partitions`. | Stable |
| `execution.batch_size` | `8192` | Rows per batch in execution. Workers take the coordinator's value. | Stable |
| `execution.meta_fetch_concurrency` | `512` | Files a scan reads metadata from at once while planning, including Bloom filters for point lookups. Workers take the coordinator's value. | Stable |
| `execution.collect_statistics` | `true` | Whether statistics are collected when a path-based table is first created. Workers take the coordinator's value. | Stable |
| `execution.use_row_number_estimates_to_optimize_partitioning` | `false` | Whether estimated row counts, not only exact ones, decide when to raise parallelism. Workers take the coordinator's value. | Experimental |
| `execution.checkpoint.path` | `""` | Object storage base path for DataFrame checkpoints, readable and writable by the coordinator and every worker. Empty: checkpoints are rejected. | Experimental |
| `execution.file_listing_cache.type` | `none` | Cache of directory listings of path-based tables: `none`, `global` or `session`. A cached listing hides changes until it expires. | Experimental |
| `execution.file_listing_cache.ttl` | `1800` | Seconds a cached listing is kept; `0` for no expiry. | Experimental |
| `execution.file_listing_cache.max_entries` | `10000` | Listings kept; `0` for no limit. | Experimental |

## Parquet

Reading and writing keys preset the matching `datafusion.execution.parquet.*` session settings.
Workers take the coordinator's values. Writing keys do not apply to Iceberg tables, which use their
`write.parquet.*` properties.

### Reading

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `parquet.adaptive_row_filters` | `true` | Whether scans apply filters (including dynamic join and top-k filters) during decoding where that is measured to skip enough rows, and after decoding otherwise. Independent of `pushdown_filters`. | Stable |
| `parquet.pruning` | `true` | Whether row groups are skipped by the predicate and their minimum and maximum values. | Stable |
| `parquet.enable_page_index` | `true` | Whether the page index is read, when present, to skip pages. | Stable |
| `parquet.bloom_filter_on_read` | `true` | Whether Bloom filters in the files are used. | Stable |
| `parquet.metadata_size_hint` | `65536` (64 KiB) | Bytes read from the end of a file to get its footer in one request; `0` reads the footer length first. A scan raises it to the largest footer it has seen. | Stable |
| `parquet.schema_force_view_types` | `true` | Whether string and binary columns are read as `Utf8View` and `BinaryView`. | Stable |
| `parquet.skip_metadata` | `true` | Whether embedded schema metadata is ignored, so files whose schemas differ only in metadata can be read together. | Stable |
| `parquet.binary_as_string` | `false` | Whether binary columns are read as strings, for files whose writer did not mark strings as UTF-8. | Stable |
| `parquet.pushdown_filters` | `false` | Whether all filter expressions are applied during decoding (late materialization). | Experimental |
| `parquet.reorder_filters` | `false` | Whether filters applied during decoding are reordered by estimated cost rather than kept in query order. | Experimental |
| `parquet.max_predicate_cache_size` | `104857600` (100 MiB) | Bytes of predicate results cached between filter evaluation and output with `pushdown_filters`; `0` for none. | Experimental |
| `parquet.verified_join_probe` | `false` | With `adaptive_row_filters`, whether a scan checks a completed hash join's exact membership while decoding, to skip other columns' pages of rejected batches. | Experimental |

### Writing

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `parquet.compression` | `zstd(3)` | Codec: `uncompressed`, `snappy`, `gzip(level)`, `lzo`, `brotli(level)`, `lz4`, `zstd(level)` or `lz4_raw`, in any case. | Stable |
| `parquet.max_row_group_size` | `1048576` | Target maximum rows per row group. | Stable |
| `parquet.data_page_size_limit` | `1048576` (1 MiB) | Best-effort maximum bytes of a data page. | Stable |
| `parquet.data_page_row_count_limit` | `20000` | Best-effort maximum rows of a data page. | Stable |
| `parquet.dictionary_enabled` | `true` | Whether dictionary encoding is used. | Stable |
| `parquet.dictionary_page_size_limit` | `1048576` (1 MiB) | Best-effort maximum bytes of a dictionary page. | Stable |
| `parquet.encoding` | `""` | Encoding of every column: `plain`, `plain_dictionary`, `rle`, `bit_packed`, `delta_binary_packed`, `delta_length_byte_array`, `delta_byte_array`, `rle_dictionary` or `byte_stream_split`. Empty lets the writer choose per column. | Stable |
| `parquet.statistics_enabled` | `page` | Statistics written: `none`, `chunk` or `page`. | Stable |
| `parquet.statistics_truncate_length` | `64` | Bytes that minimum and maximum statistics are truncated to; `0` for no truncation. | Stable |
| `parquet.column_index_truncate_length` | `64` | Bytes that column index values are truncated to; `0` for no truncation. | Stable |
| `parquet.writer_version` | `"1.0"` | Parquet format version: `"1.0"` or `"2.0"`. Any other value fails startup. | Stable |
| `parquet.write_batch_size` | `1024` | Rows the writer handles at a time; page limits are checked between batches. | Stable |
| `parquet.skip_arrow_metadata` | `false` | Whether the Arrow schema is left out of the file metadata. | Stable |
| `parquet.allow_single_file_parallelism` | `true` | Whether the columns of each row group of one file are serialized in parallel. | Stable |
| `parquet.maximum_parallel_row_group_writers` | `2` | Row group writers per file, trading memory for speed. | Stable |
| `parquet.maximum_buffered_record_batches_per_stream` | `16` | Batches buffered per stream by the parallel writer. | Stable |
| `parquet.bloom_filter_on_write` | `false` | Whether a Bloom filter is written for every column. | Experimental |
| `parquet.bloom_filter_fpp` | `0.05` | False positive probability of written Bloom filters. | Experimental |
| `parquet.bloom_filter_ndv` | `0` | Expected distinct values per row group of written Bloom filters; `0` sizes them from `max_row_group_size`. | Experimental |
| `parquet.content_defined_chunking.enabled` | `false` | Whether data page boundaries follow a rolling hash of the values, which helps deduplicating storage. | Experimental |
| `parquet.content_defined_chunking.min_chunk_size` | `262144` (256 KiB) | Bytes before the rolling hash may split a page. | Experimental |
| `parquet.content_defined_chunking.max_chunk_size` | `1048576` (1 MiB) | Bytes after which a split is forced. | Experimental |
| `parquet.content_defined_chunking.norm_level` | `0` | Normalization level, from `-3` to `3`: higher deduplicates better and fragments more. | Experimental |

### Caches

Read once at startup.

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `parquet.file_metadata_cache.type` | `global` | Cache of decoded footers and page indexes: `none`, `global` (one per server) or `session`. | Stable |
| `parquet.file_metadata_cache.size_limit` | `0` | Most bytes the cache holds; `0` for 1/64 of the server's memory. Not set aside from queries. | Stable |
| `parquet.file_metadata_cache.ttl` | `0` | Seconds an entry is kept after it was cached; `0` for no expiry. | Stable |
| `parquet.decompressed_pages.enabled` | `true` | Whether scans through the block cache keep pages read twice recently in memory, decompressed. The cache sizes itself between 64 MiB and `size_limit` and gives memory back to queries. Needs a block cache. | Stable |
| `parquet.decompressed_pages.size_limit` | `0` | Most bytes of decompressed pages; `0` for a quarter of the server's memory. | Stable |
| `parquet.condition_cache_size_limit` | `104857600` (100 MiB) | Most bytes of the query condition cache. It records which 8192-row granules of a file version matched no rows of a fully evaluated filter, so later scans skip them. `0` disables it. | Stable |
| `parquet.file_statistics_cache.type` | `global` | Cache of the file statistics of path-based tables: `none`, `global` or `session`. | Experimental |
| `parquet.file_statistics_cache.ttl` | `1800` | Seconds a statistics entry is kept; `0` for no expiry. | Experimental |
| `parquet.file_statistics_cache.max_entries` | `10000` | Files whose statistics are kept, least recently used evicted first; `0` for no limit. | Experimental |

## Catalogs

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `catalog.list` | one `memory` catalog `spark_catalog` with database `default` | The catalogs, each a table with a `name`, a `type` and the options of its type (below). The name `system` is reserved. | Stable |
| `catalog.default_catalog` | `""` | The catalog unqualified names resolve in. Empty uses the only catalog; with several, every session fails at creation. | Stable |
| `catalog.default_database` | `["default"]` | The database (namespace) sessions start in, one string per part. | Stable |
| `catalog.global_temporary_database` | `["global_temp"]` | The database of global temporary views, one string per part. `spark.sql.globalTempDatabase` has no effect. | Stable |
| `catalog.system.store` | `memory` | Where the `system` catalog keeps sessions and options: `memory` or `disk`. | Experimental |
| `catalog.system.disk.path` | `""` | Existing directory of the `disk` store. | Experimental |

### Catalog entries

`type` is `memory`, `iceberg_rest` (or `iceberg-rest`), `iceberg_local` (or `iceberg-local`) or
`glue`. Every type requires `name`. [Catalogs and storage](catalogs.md) has examples.

| Option | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `memory`: `initial_database` | required | The database the catalog starts with, one string per part. Everything in a `memory` catalog is lost at restart. | Stable |
| `memory`: `initial_database_comment` | unset | Comment of that database. | Stable |
| `iceberg_rest`: `uri` | required | Base URI of the Iceberg REST catalog. | Stable |
| `iceberg_rest`: `warehouse` | unset | The `warehouse` property sent to the catalog. | Stable |
| `iceberg_rest`: `prefix` | unset | The `prefix` property of the REST paths. | Stable |
| `iceberg_rest`: `namespace_separator` | unset | The `namespace-separator` property, for multi-part namespaces. | Stable |
| `iceberg_rest`: `bearer_access_token_file` | unset | File holding the bearer token, read for every request so rotated tokens are picked up. Takes precedence over the tokens below. | Stable |
| `iceberg_rest`: `bearer_access_token` | unset | Static bearer token. Secret. | Stable |
| `iceberg_rest`: `oauth_access_token` | unset | Static token sent as a bearer token when `bearer_access_token` is unset. No OAuth exchange takes place. Secret. | Stable |
| `iceberg_rest`: `sigv4_region` | unset | Sign requests with AWS SigV4 for this region, using the default AWS credential chain. Required by AWS Glue's and S3 Tables' REST endpoints. Must not be empty. | Stable |
| `iceberg_rest`: `sigv4_service` | `execute-api` | SigV4 service name: `glue` for AWS Glue, `s3tables` for S3 Tables. Requires `sigv4_region`. | Stable |
| `iceberg_rest`: `warehouse_location` | unset | Where tables of a namespace without a location are created, as `<warehouse_location>/<namespace>.db/<table>`. AWS Glue's REST endpoint needs it for such namespaces. | Stable |
| `iceberg_local`: `warehouse` | required | Warehouse directory, a local path or a URL such as `s3://bucket/prefix`, in Iceberg's Hadoop catalog layout (`<warehouse>/<namespace>/<table>/metadata/v<N>.metadata.json`). A local path may contain spaces but no other URL-escaped character, such as a non-ASCII letter, `%` or `#`. A `file:` URL may escape only a space, as `%20`. Tables under a path with a space can be read by Lakeserve only (see [`iceberg_local` catalogs](iceberg.md#iceberg_local-catalogs)). | Stable |
| `glue`: `region` | required | AWS region of the Glue Data Catalog. Lakeserve writes the metadata files and Glue points to the current one, as Iceberg's `GlueCatalog` does. | Stable |
| `glue`: `catalog_id` | unset | Catalog (AWS account) id; the caller's account when unset. | Stable |
| `glue`: `warehouse` | unset | Where tables of a database without a location are created, as `<warehouse>/<database>.db/<table>`. | Stable |
| `glue`: `endpoint` | `https://glue.<region>.amazonaws.com` | Glue API endpoint. | Stable |
| `glue`: `skip_archive` | `true` | Whether commits skip archiving the previous table version in Glue. | Stable |

`iceberg_rest`, `iceberg_local` and `glue` entries also take these options:

| Option | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `table_revalidate_secs` | `10` | Soft limit, in seconds, of held table state (see below). In a `glue` catalog, how long a loaded table is used before it is loaded again. | Stable |
| `table_max_staleness_secs` | `600` | Hard limit, in seconds, of held table state; at least `table_revalidate_secs`. Ignored by `glue` catalogs. | Experimental |
| `table_max_entries` | `4096` | Tables whose state is held; at least 1. Ignored by `glue` catalogs, which hold 4096. | Stable |
| `request_timeout_secs` | `10` | Time limit, in seconds, of a table load request. Other `iceberg_rest` reads get 60 s or this value if longer, and commits and DDL get 300 s; all have a 10 s connect timeout. Timed-out lookups and `SHOW` listings fail with a retryable error; a timed-out commit has an unknown outcome. Ignored by `glue` catalogs, which use 60 s. | Stable |
| `database_cache_type` | `none` | Cache of database listings: `none`, `global` (one per catalog) or `session`. This server's writes invalidate it; other writers' changes appear when entries expire. | Experimental |
| `database_cache_size` | `0` | Listings kept; `0` for no limit. | Experimental |
| `database_cache_ttl_secs` | `0` | Seconds a listing is kept; `0` for no expiry. | Experimental |
| `table_cache_type` | `none` | Cache of table listings, as `database_cache_type`. | Experimental |
| `table_cache_size` | `0` | Listings kept; `0` for no limit. | Experimental |
| `table_cache_ttl_secs` | `0` | Seconds a listing is kept; `0` for no expiry. | Experimental |
| `view_cache_type` | `none` | Cache of view listings, as `database_cache_type`. | Experimental |
| `view_cache_size` | `0` | Listings kept; `0` for no limit. | Experimental |
| `view_cache_ttl_secs` | `0` | Seconds a listing is kept; `0` for no expiry. | Experimental |

On `glue` entries, `table_max_staleness_secs`, `table_max_entries` and `request_timeout_secs`
are validated but Not implemented.

### Table state limits

An `iceberg_rest` or `iceberg_local` catalog holds the state of tables it loads:

- Younger than `table_revalidate_secs`: used without asking the catalog.
- Older: used at once while a background request revalidates it.
- Older than `table_max_staleness_secs`: never used. The query waits for the catalog, and fails
  with a retryable error if it cannot be reached.

This server's own commits and DDL update the state at once. `REFRESH TABLE` drops it. See
[table freshness](catalogs.md#table-freshness).

## Optimizer

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `optimizer.enable_join_reorder` | `true` | Whether joins are reordered by cost. | Stable |
| `optimizer.enable_join_swap` | `true` | Whether join inputs may be swapped by their statistics; `false` keeps the SQL order of hash join inputs. Workers take the coordinator's value. | Stable |
| `optimizer.prefer_hash_join` | `true` | Whether hash joins are preferred to sort-merge joins when both inputs need repartitioning. Hash joins are faster but may need much more memory. Workers take the coordinator's value. | Stable |
| `optimizer.use_statistics_registry` | `true` | Whether join reorder and join input selection use Lakeserve's cardinality estimates (key distinct counts, column ranges, sampled rows). Workers take the coordinator's value. | Stable |
| `optimizer.expand_views_at_output` | `true` | Whether `Utf8View` and `BinaryView` results are returned as `LargeUtf8` and `LargeBinary`. Workers take the coordinator's value. | Stable |
| `optimizer.history_statistics.enabled` | `true` | Whether the coordinator plans with row counts observed by earlier queries on Iceberg scans and inner equi-joins, while the tables changed by at most `max_drift`. Kept in memory only. | Stable |
| `optimizer.history_statistics.size_limit` | `0` | Most bytes of those observations, least recently used dropped first; `0` for 1/256 of the server's memory, at most 64 MiB. | Stable |
| `optimizer.history_statistics.validate_plans` | `true` | Whether a repeated query keeps a plan that uses those observations only while it is not slower. A query that runs again is also tried without the observed joins and without the observations, keeps the fastest (the observations win unless the others are 5% faster), and every 32nd run times another again, so its plan can change between runs. `false` always plans with the observations. | Stable |
| `optimizer.enable_single_distinct_to_group_by` | `auto` | Rewrite `count(DISTINCT x)` as a two-stage group by. `auto` decides per query from the deployment, idle cores, memory and Iceberg statistics; `true` always rewrites eligible aggregates; `false` never does. | Experimental |
| `optimizer.enable_window_topn` | `false` | Whether partitioned `ROW_NUMBER` and `RANK` windows with an upper bound (`rn <= K`, `rn < K`, `rn = 1`) use a per-partition top-k instead of a full sort. It does not spill, so many partition keys or large limits can exceed a query's memory. Workers take the coordinator's value. | Experimental |

## Spark Connect

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `spark.session_timeout_secs` | `900` | Seconds a session may be idle before it is removed. A session with a running operation is not idle. | Stable |
| `spark.max_sessions` | `1024` | Most sessions at once, Spark Connect and HTTP together; must be positive. At the limit, a new session replaces the longest-idle one if idle for 60 s or more, else the request fails with retryable gRPC `UNAVAILABLE` (HTTP `503`). See [HTTP sessions](http-api.md#sessions). | Stable |
| `spark.execution_heartbeat_interval_secs` | `15` | Seconds between the empty responses that keep long operations alive. | Stable |
| `spark.reattach_timeout_secs` | `300` | Seconds a reattachable execution waits for a client that went away, like Spark's `spark.connect.execute.manager.detachedTimeout`. A command keeps running meanwhile; a query stops once it has a response to send. Both hold memory and an admission place until interrupted. | Stable |
| `spark.shutdown_grace_secs` | `5` | Seconds a stopping server (SIGINT or SIGTERM) lets running executions continue before interrupting them. See [stopping](cli.md#stopping). | Experimental |

## Iceberg

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `iceberg.statistics_on_write` | `true` | Whether writes keep table statistics: overwrites and writes into empty tables compute them, appends merge into the latest, and row-level writes and partition overwrites keep the parent's. | Stable |
| `iceberg.statistics_max_column_groups` | `8` | Most column groups that `compute_table_stats` without `column_groups`, or `ANALYZE TABLE ... FOR ALL COLUMNS`, adds from those planning asked for; `0` adds none. | Stable |
| `iceberg.manifest_cache.size_limit` | `0` | Most bytes of decoded manifests a coordinator keeps; `0` for 1/16 of the server's memory. Workers keep none. Not set aside from queries. | Stable |
| `iceberg.position_delete_cache.size_limit` | `0` | Most bytes of decoded position deletes and deletion vectors; `0` for 1/64 of the server's memory. Not set aside from queries. | Stable |
| `iceberg.metadata_cache.max_entries` | `4096` | Table metadata files kept decoded. | Stable |
| `iceberg.metadata_cache.max_idle_secs` | `3600` | Seconds a decoded metadata file is kept after its last use. | Stable |
| `iceberg.snapshot_cache.max_entries` | `256` | Snapshots whose manifest lists are kept decoded. | Stable |
| `iceberg.snapshot_cache.max_idle_secs` | `3600` | Seconds a decoded snapshot is kept after its last use. | Stable |
| `iceberg.storage_credentials.max_views_per_session` | `64` | Most views per session that read Iceberg tables with their own storage credentials (`CREATE TEMPORARY VIEW ... USING iceberg OPTIONS ('s3.access-key-id' ...)`). | Stable |
| `iceberg.storage_credentials.allowed_endpoint_hosts` | `""` | Comma-separated `s3.endpoint` hosts such views may reach over plain HTTP or at non-public addresses. Other endpoints must be HTTPS at a public address, checked at view creation and on every connection. | Stable |
| `iceberg.manifest_prefetch` | `false` | Whether all data manifests are warmed in the background after a scan or local commit. By default scans fetch only manifests whose partition summaries may match. | Experimental |
| `iceberg.stream_files` | `true` | Whether a scan whose snapshot's files are not cached reads them as its plan lists them, so data files are read while later manifests are still fetched. It applies to the only scan of a read-only query on a single node; other scans list their files before the query starts, as every scan does when this is `false`. | Experimental |

## Telemetry

These keys export traces and logs to an OpenTelemetry collector (see [monitoring](monitoring.md)).

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `telemetry.export_traces` | `false` | Whether traces are exported. Needs `exporter.otlp.endpoint`. | Experimental |
| `telemetry.export_logs` | `false` | Whether logs are exported. Needs `exporter.otlp.endpoint`. | Experimental |
| `telemetry.exporter.otlp.endpoint` | `""` | OTLP endpoint, an `http://` or `https://` URL; empty exports nothing. With an HTTP protocol it is the collector's base URL (traces to `/v1/traces`, logs to `/v1/logs`) and must be `http://`. | Experimental |
| `telemetry.exporter.otlp.protocol` | `grpc` | `grpc`, `http-binary` (OTLP/HTTP with protobuf) or `http-json` (OTLP/HTTP with JSON). | Experimental |
| `telemetry.exporter.otlp.timeout_secs` | `10` | Seconds an export may take; must be positive. | Experimental |
| `telemetry.traces_export_interval_secs` | `5` | Seconds between trace exports. | Experimental |
| `telemetry.logs_export_interval_secs` | `1` | Seconds between log exports. | Experimental |
| `telemetry.logs_export_max_queue_size` | `65536` | Log records queued between exports; more are dropped. Must be positive. | Experimental |
| `telemetry.logs_export_batch_size` | `512` | Log records per export request; must be positive. | Experimental |

## Session

The `session` section presets any [session setting](sql-settings.md) by its `SET` key, overriding
the keys above that map to session settings. An unknown key fails startup.

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `session` | `{}` | Initial session settings, by their dotted keys. | Stable |

## Memory

The node's memory is the lowest of physical memory, the cgroup limit and `memory.limit`. The
server's memory, which caches take shares of, is `memory.fraction` of that. See
[capacity](capacity.md#memory).

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `memory.fraction` | `0.8` | Share of the node's memory the server uses for queries and decoded metadata, above 0 and at most 1. The OS page cache holds cached blocks in the rest. | Stable |
| `memory.limit` | unset | The node's memory in bytes, when below its physical memory or cgroup limit. Set it when processes share a host. | Stable |
| `memory.query_fraction` | `0.3` | Share of the query pool one query may always hold, above 0 and at most 1. A query may hold more while fewer run. | Stable |
| `memory.reuse_fraction` | `0.0625` | Share of the server's memory that results kept for later queries may hold while queries leave it, from 0 to 1; `0` keeps none. | Stable |
| `memory.huge_pages` | `auto` | Transparent huge pages: `auto`, `always`, `advised` (large allocations only, Linux 6.18 and later) or `never`. `auto` is `advised` on nodes under 48 GiB; on larger nodes it uses them everywhere until their slack passes `huge_page_slack_fraction`, then `advised`. Unset, `MIMALLOC_ALLOW_THP=0` means `never` and any other value `always`. | Stable |

## Block cache

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `block_cache.disk.path` | `auto` (`lakeserve start`: `cache` in its data directory) | Local directory for cached blocks, used by this process alone. `""` disables the block cache (only tiny reads are cached). With `paths` set, `""` and `auto` put the cache in `paths` alone. `auto` is described below. | Stable |
| `block_cache.disk.paths` | `[]` | More cache directories, each on its own disk, after `path`. With `path` unset, `""` or `auto`, only these are used, and queries spill beside the first unless `runtime.temporary_files.paths` is set. Duplicates count once. Blocks are spread in proportion to disk size. | Experimental |
| `block_cache.disk.size` | unset (`lakeserve start`: 10 GiB) | Most disk bytes the blocks take across all directories, including blocks being written; at least 1 GiB. Unset, up to 80% of each disk less its other files. | Stable |
| `block_cache.disk.large_scan_bytes` | `0` | A Parquet scan reading more bytes than this on a node reads through the cache without filling it; `0` for `size`, or the cache's disk space when `size` is unset. | Stable |
| `block_cache.disk.open_files` | the cache's disk space / 64 KiB, at most 65,536 and a quarter of the open-file limit | Block files kept open for reads, least recently read closed first. Keep it below the process's open-file limit. | Stable |
| `block_cache.disk.write_through` | `true` | Whether objects the server uploads, such as data files, are cached as reads would cache them, up to `size`/8 across uploads. A coordinator with workers also has the workers that will scan a committed file cache it. | Stable |

### How the block cache directory is chosen

With `path = "auto"` and no `paths`, the cache is `block-cache` in each spill directory that is on a
disk of its own. With none, or under 10 GiB available in all, reads are not cached and the server
logs a warning. Whatever the path, the cache takes at most 80% of each disk less its other files (at
least 1 GiB, and at most `size` if set). See [Block cache and spill files](block-cache.md).

## Admission

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `admission.max_running` | `0` | Queries that run at once; `0` for twice the cores that run queries. On a coordinator with workers, those are the workers' cores, tracked as workers join and leave. | Stable |
| `admission.max_queued` | `0` | Queries that may wait for a place; more are refused at once with a retryable error. `0` for 1000. | Stable |
| `admission.min_wait_ms` | `1000` | Least time in milliseconds a query may wait for a place, however short queries are. | Stable |
| `admission.max_wait_ms` | `300000` | Most time in milliseconds a query may wait for a place, however long queries are. | Stable |
| `admission.background_scan_bytes` | `1073741824` (1 GiB) | Queries whose scans read more bytes than this run in the background, at a lower OS priority. | Stable |
| `admission.queue_timeout_ms` | unset | A fixed wait in milliseconds, in arrival order without shedding, instead of a wait based on how long queries hold their places. | Experimental |
| `admission.background_max_running` | `0` | Background queries that run at once; `0` adds no limit beyond `max_running`. | Experimental |
| `admission.cpu_slots.mode` | `enforce` | How running queries share the cores: `enforce` (work beyond a query's share waits), `observe` (shares computed, nothing waits) or `off`. | Experimental |

## Mesh

The mesh carries data between the nodes of a cluster (see [deploying](deploying.md)).

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `mesh.compression` | `none` | Compression of the batches a worker sends to other nodes: `none`, `lz4` or `zstd`. | Experimental |

## Banner

| Property | Default | Meaning | [Status](README.md#status) |
|---|---|---|---|
| `banner.contrast_link` | `true` | Whether a server started on a terminal prints a line about Lakeserve on Contrast, and the web UI links to it. | Stable |
