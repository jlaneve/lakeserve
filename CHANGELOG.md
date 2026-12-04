# Changelog

What changed for people who run or query Lakeserve, newest release first. Each release lists what
needs action before upgrading, then what was fixed and added. Changes that only move code are not
listed. [docs/README.md](docs/README.md#versions) says what a version number promises.

## Unreleased

### Fixed

- `mode(col)` and `mode(col, false)` return the same value as Spark among equally frequent values
  (Spark reading the rows as one partition), instead of the highest one, or the lowest string.

### Faster

- A query that reads one Iceberg table whose manifests are not cached reads its data files while
  later manifests are still being fetched: the scan lists the snapshot's files in its plan and
  reads each as it is listed, planning its footer as it arrives. On S3, cold scans of tables of
  thousands of files took 15-35% less time. A count, minimum or maximum over such a scan takes what
  the files' metadata answers for the files that every row of matches, and reads only the others.
  `iceberg.stream_files = false` lists every scan's files before the query starts, as queries of
  several tables, writes and clusters still do.
- Without a block cache directory (`block_cache.disk.path = ""`), contiguous small Parquet pages
  that one read asks for together are fetched with one request instead of one each, which cuts
  the requests of a cold scan of files with large row groups by up to ten times.

### Behaviour that changed

- The read option and table property `metadata_as_data_read` (`metadataAsDataRead`) has no
  effect: whether a scan reads its files as they are listed is chosen for each query (see
  `iceberg.stream_files`). It is still accepted.

## 0.2.0 (2026-12-03)

### Before you upgrade

- **Usage stats.** Lakeserve no longer asks to share usage stats or sends anything at startup. A
  configuration file that still has a `usage_stats` section stops the start with "unknown
  configuration section": remove the section. `usage_stats.json` in the data directory can be
  deleted.

### Behaviour that changed

- **Spill files in the OS temporary directory** go to `lakeserve-spill-<uid>`, a directory
  private to the server's user (mode 0700), instead of a `lakeserve-spill` that every user of the
  host shared; a server does not use one that another user created. The old
  `lakeserve-spill` directory, with any block cache in it, can be deleted.
- **Container images** spill to `/data/spill` and keep the block cache in
  `/data/spill/block-cache`, where they used `/tmp` in the container, by setting
  `LAKESERVE_RUNTIME__TEMPORARY_FILES__PATHS`.
- **`lakeserve start`** uses half of the machine's memory (`memory.fraction = 0.5`), where it
  used 0.8 as a server does.
- **`optimizer.history_statistics.validate_plans`** is documented with the other settings.
- **String literals.** A quote written twice inside a string is one quote, as in Spark 4:
  `'it''s'` is `it's`, where it was read as two adjacent strings and gave `its`. A backslash
  before a quote still escapes it, and strings apart (`'a' 'b'`) are still one string.
- **Link to Contrast.** `banner.contrast_link = false` also removes the web UI's link to
  Contrast, as well as the terminal line. The link sends no referrer.
- **Bucket names in credentialed reads.** A read with its own credentials accepts only metadata
  and files in the bucket it was given, with the same letter case: `s3://Bucket` and `s3://bucket`
  are different buckets. `s3a://` and `s3://` URLs of a bucket share its block cache entries.
- **User agent.** Requests to REST catalogs send `lakeserve/<version>`, in lower case.

### Fixed

- A write to a file table whose first columns are named `_marker` and `_retracted` is no longer
  refused as streaming data.
- A cold query on S3 no longer stalls for about 5 seconds now and then. A scan opens hundreds of
  connections at once, and each looked the host up separately; on hosts whose DNS goes through
  systemd-resolved, some lookups were dropped and retried 5 s later. The connections now share
  one lookup.

### Added

- `lakeserve local` runs SQL in its own process, without a server, like `clickhouse local`: over
  files, data piped to standard input as the table `stdin`, and Iceberg tables, writing results
  as a table, TSV, CSV, JSON lines or Parquet.
- Files by path in SQL: `SELECT * FROM 'data/*.parquet'`, with the format from the extension, and
  the table functions `read_files`, `read_parquet`, `read_csv`, `read_json` and `read_iceberg`.
- Files at `http://` and `https://` URLs, with `runtime.read_http_urls`, which `lakeserve local`
  and a `lakeserve start` on this host turn on.
- `lakeserve local --rest-catalog NAME=URI` attaches an Iceberg REST catalog, with
  `--catalog-option NAME.KEY=VALUE` for its options and `--default-catalog NAME`.
- `lakeserve client` and `lakeserve local` prompt with line editing and a history kept in
  `~/.lakeserve_history`, and `client --query` takes several statements separated by `;`.

### Faster

- An aggregation grouped by a key that a filter fixes, such as one year, runs as an unordered
  aggregation again. In 0.1.10 it held every group until its input ended, at a higher cost per
  row, which slowed such queries on a cluster.
- A filtered scan whose file selection answers its filters, such as a partition filter, takes its
  files from the planned scan of all of the snapshot's files instead of planning them again.

## 0.1.10 (2026-12-02)

### Before you upgrade

- **Password file.** The password is stored as a PBKDF2 hash. A server whose file holds the earlier
  `sha256:` form does not start: delete the file and run `lakeserve password --file PATH`, or let
  `lakeserve start` ask again.
- **Coordinators need a password.** `lakeserve coordinator` refuses an address beyond its own host
  without `--password-file`, or `--no-password` where a proxy or a private network authenticates
  clients.
- **Mesh secret.** A secret shorter than 32 bytes is refused. The coordinator and every worker must
  run the same version, as before.
- **HTTP API path.** The query endpoint is `POST /v1/query`; `POST /query` is gone.
- **HTTP host names.** A server reached by a DNS name needs `--http-allowed-host NAME`, or its HTTP
  endpoint answers 403. A value that is not a host name, an address or `*` stops the start.
- **Block cache.** Every cache directory is emptied once, on the first start, and filled again as
  queries run. On a large cache that start takes longer.
- **Linux builds** need glibc 2.34 or later (Amazon Linux 2023, RHEL 9, Debian 12, Ubuntu 22.04);
  0.1.9 needed 2.38. The installer says so on an older host.

### Behaviour that changed

- **CSV.** The escape character defaults to a backslash, as documented and as in Spark, for reads
  and writes; in effect it was none. Without `multiLine`, a line break inside a quoted value ends
  the row. Writes escape a quote as `\"`. Read `compression` is ignored for CSV and JSON: the
  file's extension decides. `escapeQuotes` is ignored.
- **SQL.** A name followed by a string is a typed literal: `X'0A'` is binary, and `N'..'`, `E'..'`
  or `a 'x'` are errors, where the name was dropped. `DISTINCT` in a window function is an error,
  as in Spark.
- **Structured Streaming** requests are refused, and the `socket`, `rate` and `console` sources
  are removed.
- **`DROP DATABASE ... CASCADE`** through a REST or Glue catalog drops tables without purging
  their files, as `DROP TABLE` without `PURGE` does.
- **Iceberg options.** `as-of-timestamp` selects the snapshot; the incremental-read, branch-write,
  `wap-id`, `snapshot-property.*` and scan-task-set options are errors, where they were ignored.
  No write upgrades a table's format version.
- **Time travel by timestamp** reads the snapshot that was current at the time, where it could
  read the one before; a time before the first snapshot is an error.
- **Sessions.** A closed session's id answers `INVALID_HANDLE.SESSION_CLOSED`. At most
  `spark.max_sessions` (1,024) run at once, the longest idle giving way to a new one. Releasing a
  session the server does not run succeeds.
- **Python user-defined types** read from a file, a table or another session's view come back as
  their SQL type.
- **Functions.** Fifteen Spark functions that only failed are no longer listed by
  `SHOW FUNCTIONS`.
- **Local warehouses** work under a path with a space and refuse a path with another character
  that a URL escapes.
- **Avro files** and `CREATE TEMPORARY TABLE` are refused with a message, and Spark settings are
  checked when they are set.

### Security

- The HTTP endpoint refuses requests from other sites and for hosts it does not know, which closes
  cross-site requests and DNS rebinding against a local server.
- Password attempts are limited per address and overall; a throttled request gets HTTP 429 or
  Spark Connect `UNAVAILABLE`.
- The mesh caps what a peer can ask for before proving the secret. The deployment guide states
  that the mesh is authenticated but not encrypted, and belongs on a private network.
- Sketch and count-min arguments from a query are checked before memory is allocated for them.
- A pickled Python class in a file's schema no longer reaches another user's client.
- The HTTP and metrics listeners close connections that send no request and cap how many they
  serve.

### Fixed

- A commit whose outcome is unknown keeps its files instead of deleting what a committed snapshot
  may name.
- `DROP TABLE ... PURGE` works after `expire_snapshots`, and finds data files in partition
  directories whose names are escaped.
- REST catalog listings follow every page, so `SHOW TABLES` and cascade drops are complete, and
  every REST request has a time limit.
- `block_cache.disk.paths` takes effect on coordinators and workers.
- The memory governor no longer cancels a query for reads that stopped waiting.
- A query that runs longer than the session timeout keeps its session.
- Readers of a shared part whose producer stopped fail rather than wait.
- `to_json` keeps the sign of a decimal between -1 and 0. `bin` trims whitespace and control
  characters and `conv` trims spaces, as Spark does.
- Window functions `array_join`, `median` and `collect_list`, OTLP exporters by protocol, and CSV
  `nullValue`, `quote` and `DROPMALFORMED`.

### Added

- `lakeserve password --file PATH` writes a password file.
- A container image for each release, `ghcr.io/contrastdata/lakeserve`, for linux/amd64 and
  linux/arm64.
- Release archives and the container image hold `LICENSE`, `NOTICE` and the licenses of the linked
  crates.
- Builds take the DataFusion and arrow-rs forks from pinned commits, so a clone builds on its own.

### Faster

- Cold scans read through the block cache in more partitions, and the cache opens the files of
  earlier processes without waiting.
- Large allocations ask for huge pages.
- Planning: filter estimates from an index of file bounds, joins with a scan that pruning left
  empty, and exchange batches encoded on idle writers.
