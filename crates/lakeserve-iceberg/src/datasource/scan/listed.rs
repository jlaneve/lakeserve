//! A scan as a read of its snapshot's files relation: the files are listed by the plan, and read
//! as they are listed.
//!
//! ```text
//! FilterExec                 the filters, on the rows read
//!   IcebergReadFilesExec     reads each listed file
//!     IcebergListFilesExec   lists the files the filters may match
//! ```

use std::collections::BTreeSet;
use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema as ArrowSchema};
use datafusion::catalog::Session;
use datafusion::common::{Result, ToDFSchema};
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::logical_expr::Expr;
use datafusion::logical_expr::utils::conjunction;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::filter::FilterExec;
use lakeserve_common_datafusion::session::job::JobService;

use super::list_files::{Answers, FileColumn, IcebergListFilesExec, ListFiles};
use super::read_files::{FileRows, IcebergReadFilesExec};
use super::snapshot_files::SnapshotFiles;
use super::{IcebergScan, global_limit, iceberg_schema_evolution_adapter, statistics_bounds};
use crate::cache::IcebergMetadataCache;
use crate::datasource::expressions::simplify_expr;
use crate::datasource::predicate::Predicate;
use crate::datasource::type_converter::iceberg_field_id;
use crate::io::StoreContext;
use crate::spec::transform::Transform;
use crate::utils::{get_object_store_from_session, parse_table_uri};

impl IcebergScan {
    /// The field IDs of the identity partitions of every spec of the table, if every spec has
    /// the same ones: the read takes their values from the listing. `None` if specs differ, as a
    /// file of a spec without one holds its values itself.
    fn shared_identities(&self) -> Option<Vec<i32>> {
        let mut specs = self.partition_specs.iter().map(|spec| {
            spec.fields()
                .iter()
                .filter(|field| field.transform == Transform::Identity)
                .map(|field| field.source_id)
                .collect::<BTreeSet<_>>()
        });
        let first = specs.next().unwrap_or_default();
        // A UUID's partition value is not the value the column reads as, as its metrics are not:
        // the files hold it.
        let uuid = first.iter().any(|id| {
            self.arrow_schema.fields().iter().any(|field| {
                iceberg_field_id(field).ok().flatten() == Some(*id)
                    && lakeserve_common_datafusion::uuid::is_uuid_field(field)
            })
        });
        (!uuid && specs.all(|identities| identities == first)).then(|| first.into_iter().collect())
    }

    /// Whether the scan reads its snapshot's files as its plan lists them, rather than from a
    /// list chosen at planning: if it can (see [`crate::logical::IcebergFileBindingRewriter`]),
    /// its manifests are in an object store, whose every request waits for the network, and they
    /// are not at hand. Files chosen at planning give the plan what it does with them: estimates
    /// by their statistics, and the reuse of what queries compute from them.
    pub(crate) async fn streams_files(
        &self,
        session: &dyn Session,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<bool> {
        let cache = self.metadata_cache(session)?;
        if self.snapshot.is_none() || !self.streamed.unwrap_or(cache.stream_files) {
            return Ok(false);
        }
        let table_url = parse_table_uri(&self.table_uri)?;
        let store_ctx = StoreContext::new(
            get_object_store_from_session(session, &table_url)?,
            &table_url,
        )?
        .with_metadata_cache(Some(Arc::clone(&cache)))
        .with_manifest_schemas(Arc::clone(&self.schema_history));
        let files = self.load_snapshot_files(&cache, &store_ctx).await?;
        if !self.can_stream_files(session, &files) {
            return Ok(false);
        }
        Ok(self.streamed == Some(true)
            || (table_url.scheme() != "file"
                && !self.manifests_at_hand(&files, &cache, filters, limit).await))
    }

    /// Whether the manifests that the scan with `filters` and `limit` reads are decoded, which
    /// planning its files then reads none of: those whose partition summaries `filters` may
    /// match, or, for an unfiltered limit, the first that hold its rows.
    async fn manifests_at_hand(
        &self,
        files: &SnapshotFiles,
        cache: &IcebergMetadataCache,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> bool {
        if files.listing(&cache.manifests).await.is_some() {
            return true;
        }
        let predicate =
            (!filters.is_empty()).then(|| Predicate::conjunction(&self.schema, filters));
        let mut rows_wanted = limit
            .filter(|_| filters.is_empty())
            .map(|limit| limit as u64);
        for manifest in files.data_manifests().iter() {
            if rows_wanted == Some(0) {
                break;
            }
            let summarized_out = predicate.as_ref().is_some_and(|predicate| {
                let spec = self
                    .partition_specs
                    .iter()
                    .find(|spec| spec.spec_id() == manifest.entry.partition_spec_id);
                match (spec, manifest.entry.partitions.as_ref()) {
                    (Some(spec), Some(summaries)) => {
                        !predicate.manifest(spec, summaries).may_match()
                    }
                    _ => false,
                }
            });
            if summarized_out {
                continue;
            }
            let Some(decoded) = manifest.cached_files(&cache.manifests).await else {
                return false;
            };
            if let Some(rows) = rows_wanted.as_mut() {
                let held = decoded
                    .iter()
                    .map(|file| file.data_file.record_count())
                    .sum();
                *rows = rows.saturating_sub(held);
            }
        }
        true
    }

    /// The scan, reading its files as they are listed if `streamed`, else from a list chosen at
    /// planning, wherever it can.
    pub(crate) fn with_streamed_files(self, streamed: bool) -> Self {
        Self {
            streamed: Some(streamed),
            ..self
        }
    }

    /// The scan, reading only the files that an aggregate does not answer by `answers`.
    pub(crate) fn without_answered(&self, answers: Arc<Answers>) -> Self {
        Self {
            unanswered: Some(answers),
            ..self.clone()
        }
    }

    /// The listing of the files that an aggregate answers by `answers` from their metadata,
    /// with their rows and the bounds and null counts of the columns `columns`.
    pub(crate) fn answered_listing(
        &self,
        answers: Arc<Answers>,
        filters: &[Expr],
        columns: Vec<FileColumn>,
    ) -> Result<IcebergListFilesExec> {
        let snapshot = self
            .snapshot
            .clone()
            .ok_or_else(|| datafusion::common::plan_datafusion_err!("no snapshot to list"))?;
        IcebergListFilesExec::try_new(ListFiles {
            table_url: self.table_uri.clone(),
            snapshot,
            format_version: self.format_version,
            schema: self.schema.clone(),
            schemas: Arc::clone(&self.schema_history),
            specs: self.partition_specs.clone(),
            predicate: (!filters.is_empty()).then(|| Predicate::conjunction(&self.schema, filters)),
            filter: None,
            read_schema: Arc::clone(&self.arrow_schema),
            limit: None,
            top_n: None,
            statistics: columns,
            identities: vec![],
            answers: Some((answers, true)),
        })
    }

    /// Whether the scan chooses its files at planning wherever it could read them as they are
    /// listed.
    pub(crate) fn plans_files(&self) -> bool {
        self.streamed == Some(false)
    }

    /// Whether the scan can read its files as they are listed. With a mesh, a scan's files are
    /// chosen at planning, where placing the query on workers takes them.
    fn can_stream_files(&self, session: &dyn Session, files: &SnapshotFiles) -> bool {
        session
            .config()
            .get_extension::<JobService>()
            .is_none_or(|service| !service.runner().topology().has_mesh)
            && self.file_sample.is_none()
            && self.scoped.is_none()
            && !self.input_file_metadata_required
            && self.copy_on_write_predicate.is_none()
            && self.file_column_name.is_none()
            && self.row_index_column_name.is_none()
            && !files.has_delete_manifests()
            && self.shared_identities().is_some()
    }

    /// The scan of the snapshot's files that `filters` may match, read as they are listed.
    pub(super) async fn scan_listed_files(
        &self,
        session: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let snapshot = self
            .snapshot
            .clone()
            .ok_or_else(|| datafusion::common::plan_datafusion_err!("no snapshot to list"))?;
        let identities = self.shared_identities().unwrap_or_default();
        let (_, pushdown_filters) = self.separate_filters(filters);
        let columns = self.expanded_projection(projection, &pushdown_filters);
        let field_ids = self
            .arrow_schema
            .fields()
            .iter()
            .map(|field| iceberg_field_id(field).ok().flatten())
            .collect::<Vec<_>>();
        let is_identity =
            |index: usize| field_ids[index].is_some_and(|id| identities.contains(&id));
        // The read's schema: the table's columns, those of identity partitions last, as the
        // partition columns whose values the listing gives.
        let file_columns = (0..self.arrow_schema.fields().len())
            .filter(|&index| !is_identity(index))
            .collect::<Vec<_>>();
        let partition_columns = (0..self.arrow_schema.fields().len())
            .filter(|&index| is_identity(index))
            .collect::<Vec<_>>();
        let file_schema = Arc::new(ArrowSchema::new_with_metadata(
            file_columns
                .iter()
                .map(|&index| self.arrow_schema.field(index).clone())
                .collect::<Vec<Field>>(),
            self.arrow_schema.metadata().clone(),
        ));
        let read_index = |index: usize| {
            file_columns
                .iter()
                .position(|&column| column == index)
                .or_else(|| {
                    partition_columns
                        .iter()
                        .position(|&column| column == index)
                        .map(|position| file_columns.len() + position)
                })
        };
        // The columns read, and those whose bounds prune files: the projected and filtered.
        let read = match &columns {
            Some(columns) => columns.clone(),
            None => (0..self.arrow_schema.fields().len()).collect(),
        };
        // A UUID's metrics bound its bytes, not the strings it reads as.
        let column = |index: usize| {
            let field = self.arrow_schema.field(index);
            field_ids[index]
                .filter(|_| !lakeserve_common_datafusion::uuid::is_uuid_field(field))
                .map(|field_id| FileColumn {
                    field_id,
                    data_type: field.data_type().clone(),
                })
        };
        let statistics = file_columns
            .iter()
            .map(|&index| read.contains(&index).then(|| column(index)).flatten())
            .collect::<Vec<_>>();
        let identities = partition_columns
            .iter()
            .filter_map(|&index| column(index))
            .collect::<Vec<_>>();

        let unfiltered = filters.is_empty();
        let list = ListFiles {
            table_url: self.table_uri.clone(),
            snapshot: snapshot.clone(),
            format_version: self.format_version,
            schema: self.schema.clone(),
            schemas: Arc::clone(&self.schema_history),
            specs: self.partition_specs.clone(),
            predicate: (!unfiltered).then(|| Predicate::conjunction(&self.schema, filters)),
            filter: conjunction(filters.to_vec()).and_then(|filter| {
                let schema = self.arrow_schema.as_ref().clone().to_dfschema().ok()?;
                simplify_expr(session, &schema, filter).ok()
            }),
            read_schema: Arc::clone(&self.arrow_schema),
            limit: limit.filter(|_| unfiltered),
            top_n: self.top_n.clone().filter(|_| unfiltered),
            statistics: statistics.iter().flatten().cloned().collect(),
            identities: identities.clone(),
            answers: self
                .unanswered
                .as_ref()
                .map(|answers| (Arc::clone(answers), false)),
        };
        let listing: Arc<dyn ExecutionPlan> = Arc::new(IcebergListFilesExec::try_new(list)?);

        let table_url = parse_table_uri(&self.table_uri)?;
        let store_ctx = StoreContext::new(
            get_object_store_from_session(session, &table_url)?,
            &table_url,
        )?;
        let object_store_url = self.object_store_url()?;
        let reader_factory = self.reader_factory(session, &object_store_url)?;
        let options = session.config().options().execution.parquet.clone();
        let parquet_options =
            crate::datasource::parquet::parquet_options(&self.arrow_schema, false, options);
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(
                partition_columns
                    .iter()
                    .map(|&index| Arc::new(self.arrow_schema.field(index).clone()))
                    .collect::<Vec<_>>(),
            )
            .build();
        let source = Arc::new(
            ParquetSource::new(table_schema)
                .with_table_parquet_options(parquet_options)
                .with_parquet_file_reader_factory(reader_factory)
                .with_statistics_bounds(statistics_bounds(session)),
        );
        let partitions = session.config().target_partitions().max(1);
        let projection_indices = read
            .iter()
            .map(|&index| {
                read_index(index).ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!("column {index} not read")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let config = FileScanConfigBuilder::new(object_store_url, source)
            .with_file_groups(vec![FileGroup::new(vec![]); partitions])
            .with_projection_indices(Some(projection_indices))?
            .with_limit(if pushdown_filters.is_empty() {
                limit
            } else {
                None
            })
            .with_expr_adapter(Some(iceberg_schema_evolution_adapter()))
            .build();
        let rows = FileRows {
            table_url: self.table_uri.clone(),
            store_ctx,
            statistics,
            identities,
            scan_table: self.scan_table(),
            limited: limit.is_some(),
        };
        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(IcebergReadFilesExec::new(
            listing,
            config,
            rows,
            self.summary_row_count(),
        ));
        if let Some(predicate) = conjunction(pushdown_filters.to_vec()) {
            let schema = plan.schema().to_dfschema()?;
            let predicate = simplify_expr(session, &schema, predicate)?;
            plan = Arc::new(FilterExec::try_new(predicate, plan)?);
        }
        let target = self.projected_arrow_schema(projection)?;
        plan = self.project_scan_schema(plan, &target)?;
        if let Some(limit) = limit {
            plan = global_limit(plan, limit);
        }
        Ok(plan)
    }
}
