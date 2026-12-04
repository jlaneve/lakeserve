//! The files of a scan that an aggregate answers from their metadata, as a relation: their rows,
//! and the bounds and null counts of the columns the aggregate asks about. An aggregate over the
//! scan is the union of its aggregate over this relation and over the scan's other files.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::Result;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::projection::ProjectionExec;

use super::IcebergScan;
use super::list_files::{Answers, FileColumn, RECORD_COUNT};

/// The name of the column of the least value of the column with field ID `id`.
pub(crate) fn min_column(id: i32) -> String {
    format!("min:{id}")
}

/// The name of the column of the greatest value of the column with field ID `id`.
pub(crate) fn max_column(id: i32) -> String {
    format!("max:{id}")
}

/// The name of the column of the null count of the column with field ID `id`.
pub(crate) fn nulls_column(id: i32) -> String {
    format!("nulls:{id}")
}

/// The files of `scan` with `filters` that an aggregate answers by `answers`.
#[derive(Debug)]
pub(crate) struct AnsweredFiles {
    scan: Arc<IcebergScan>,
    filters: Vec<Expr>,
    answers: Arc<Answers>,
    /// The columns whose bounds or null counts the relation has.
    columns: Vec<FileColumn>,
    schema: SchemaRef,
}

impl AnsweredFiles {
    pub(crate) fn new(
        scan: Arc<IcebergScan>,
        filters: Vec<Expr>,
        answers: Arc<Answers>,
        columns: Vec<FileColumn>,
    ) -> Self {
        let mut fields = vec![Field::new(RECORD_COUNT, DataType::UInt64, false)];
        for column in &columns {
            if answers.bounded.contains(&column.field_id) {
                fields.push(Field::new(
                    min_column(column.field_id),
                    column.data_type.clone(),
                    true,
                ));
                fields.push(Field::new(
                    max_column(column.field_id),
                    column.data_type.clone(),
                    true,
                ));
            }
            if answers.counted.contains(&column.field_id) {
                fields.push(Field::new(
                    nulls_column(column.field_id),
                    DataType::UInt64,
                    true,
                ));
            }
        }
        Self {
            scan,
            filters,
            answers,
            columns,
            schema: Arc::new(ArrowSchema::new(fields)),
        }
    }
}

#[async_trait]
impl TableProvider for AnsweredFiles {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let listing: Arc<dyn ExecutionPlan> = Arc::new(self.scan.answered_listing(
            Arc::clone(&self.answers),
            &self.filters,
            self.columns.clone(),
        )?);
        let listed = listing.schema();
        let fields: Vec<usize> = match projection {
            Some(projection) => projection.clone(),
            None => (0..self.schema.fields().len()).collect(),
        };
        let expressions = fields
            .into_iter()
            .map(|index| {
                let name = self.schema.field(index).name();
                let column: Arc<dyn PhysicalExpr> =
                    Arc::new(Column::new(name, listed.index_of(name)?));
                Ok((column, name.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(ProjectionExec::try_new(expressions, listing)?))
    }
}
