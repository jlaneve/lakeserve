//! Chooses how each Iceberg scan of a query takes its snapshot's files: as its plan lists them,
//! while it reads them, or from a list chosen at planning.
//!
//! A scan whose files are not at hand reads them as they are listed when it is the only scan of a
//! read-only query: nothing else in the plan asks for its files. A query of several scans, or one
//! that writes, chooses the files of each at planning, where joins are planned by the scans'
//! statistics, a join with a side without files is dropped, joins prune each other's files, and
//! what the query computes is kept for later queries by the files it read.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNodeRecursion};
use datafusion::logical_expr::{LogicalPlan, TableScan};
use lakeserve_common_datafusion::logical_rewriter::LogicalRewriter;

use super::IcebergTableSource;

/// The logical extensions that only read: a plan with any other may write, or run a command.
const READ_ONLY_EXTENSIONS: &[&str] = &[
    "ExplicitRepartition",
    "MonotonicId",
    "Range",
    "RemoteCheckpointRelation",
    "RequiredSort",
    "SchemaPivot",
    "ShowString",
    "SortWithinPartitions",
    "SparkPartitionId",
];

#[derive(Debug)]
pub struct IcebergFileBindingRewriter;

#[async_trait]
impl LogicalRewriter for IcebergFileBindingRewriter {
    fn name(&self) -> &str {
        "iceberg_file_binding"
    }

    async fn rewrite(
        &self,
        plan: LogicalPlan,
        _session: &dyn Session,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut scans = 0usize;
        let mut writes = false;
        plan.apply_with_subqueries(|node| {
            match node {
                LogicalPlan::TableScan(_) => scans += 1,
                LogicalPlan::Dml(_) | LogicalPlan::Copy(_) => writes = true,
                LogicalPlan::Extension(extension) => {
                    writes |= !READ_ONLY_EXTENSIONS.contains(&extension.node.name())
                }
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if scans <= 1 && !writes {
            return Ok(Transformed::no(plan));
        }
        plan.transform_up_with_subqueries(|node| {
            let LogicalPlan::TableScan(scan) = node else {
                return Ok(Transformed::no(node));
            };
            let Some(source) = scan.source.downcast_ref::<IcebergTableSource>() else {
                return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
            };
            if source.scan().plans_files() {
                return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
            }
            Ok(Transformed::yes(LogicalPlan::TableScan(TableScan {
                source: Arc::new(source.with_planned_files()),
                ..scan
            })))
        })
    }
}
