//! Encoding of the physical plan nodes that DataFusion's codec does not know.

use super::*;

impl RemoteExecutionCodec {
    pub(super) fn encode_plan(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        let node_kind = if let Some(range) = node.downcast_ref::<RangeExec>() {
            let schema = try_encode_schema(range.original_schema().as_ref())?;
            let projection = self.try_encode_projection(range.projection())?;
            NodeKind::Range(r#gen::RangeExecNode {
                start: range.range().start,
                end: range.range().end,
                step: range.range().step,
                num_partitions: range.num_partitions() as u64,
                schema,
                projection,
            })
        } else if let Some(show_string) = node.downcast_ref::<ShowStringExec>() {
            let schema = try_encode_schema(show_string.schema().as_ref())?;
            NodeKind::ShowString(r#gen::ShowStringExecNode {
                input: try_encode_physical_plan_with_converter(
                    self,
                    proto_converter,
                    show_string.input().clone(),
                )?,
                names: show_string.names().to_vec(),
                limit: show_string.limit() as u64,
                style: self.try_encode_show_string_style(show_string.format().style())?,
                truncate: show_string.format().truncate() as u64,
                schema,
                timezone: show_string.format().timezone().map(|x| x.to_string()),
            })
        } else if let Some(stage_input) = node.downcast_ref::<StageInputExec<usize>>() {
            let eq_properties = self.try_encode_equivalence_properties(
                stage_input.properties().equivalence_properties(),
                proto_converter,
            )?;
            let partitioning = self.try_encode_partitioning(
                stage_input.properties().output_partitioning(),
                proto_converter,
            )?;
            let bounded = match stage_input.properties().boundedness {
                Boundedness::Bounded => true,
                Boundedness::Unbounded {
                    requires_infinite_memory: _,
                } => false,
            };
            NodeKind::StageInput(r#gen::StageInputExecNode {
                input: *stage_input.input() as u64,
                eq_properties: Some(eq_properties),
                partitioning,
                bounded,
            })
        } else if let Some(system_table) = node.downcast_ref::<SystemTableExec>() {
            let table = serde_json::to_string(&system_table.table())
                .map_err(|e| plan_datafusion_err!("{e}"))?;
            let projection = system_table
                .projection()
                .map(|x| r#gen::PhysicalProjection {
                    columns: x.iter().map(|c| *c as u64).collect(),
                });
            let filters = system_table
                .filters()
                .iter()
                .map(|expr| try_encode_physical_expr_with_converter(self, proto_converter, expr))
                .collect::<Result<_>>()?;
            let fetch = system_table.fetch().map(|f| f as u64);
            NodeKind::SystemTable(r#gen::SystemTableExecNode {
                table,
                projection,
                filters,
                fetch,
            })
        } else if let Some(schema_pivot) = node.downcast_ref::<SchemaPivotExec>() {
            let schema = try_encode_schema(schema_pivot.schema().as_ref())?;
            NodeKind::SchemaPivot(r#gen::SchemaPivotExecNode {
                input: try_encode_physical_plan_with_converter(
                    self,
                    proto_converter,
                    schema_pivot.input().clone(),
                )?,
                names: schema_pivot.names().to_vec(),
                schema,
            })
        } else if let Some(checkpoint) = node.downcast_ref::<RemoteCheckpointWriteExec>() {
            NodeKind::RemoteCheckpointWrite(r#gen::RemoteCheckpointWriteExecNode {
                input: try_encode_physical_plan_with_converter(
                    self,
                    proto_converter,
                    checkpoint.input().clone(),
                )?,
                object_store_url: checkpoint.object_store_url().as_str().to_string(),
                prefix: checkpoint.prefix().to_string(),
                storage_schema: try_encode_schema(checkpoint.storage_schema().as_ref())?,
                input_ordering: checkpoint
                    .input_ordering()
                    .map(|ordering| self.try_encode_lex_ordering(ordering, proto_converter))
                    .transpose()?,
            })
        } else if let Some(checkpoint) = node.downcast_ref::<RemoteCheckpointCommitExec>() {
            NodeKind::RemoteCheckpointCommit(r#gen::RemoteCheckpointCommitExecNode {
                input: try_encode_physical_plan_with_converter(
                    self,
                    proto_converter,
                    checkpoint.input().clone(),
                )?,
                relation_id: checkpoint.relation_id().to_string(),
                object_store_url: checkpoint.object_store_url().as_str().to_string(),
                prefix: checkpoint.prefix().to_string(),
                logical_schema: try_encode_schema(checkpoint.logical_schema().as_ref())?,
                storage_schema: try_encode_schema(checkpoint.storage_schema().as_ref())?,
                output_partitioning: self.try_encode_partitioning(
                    checkpoint.checkpoint_partitioning(),
                    proto_converter,
                )?,
                output_ordering: checkpoint
                    .checkpoint_ordering()
                    .map(|ordering| self.try_encode_lex_ordering(ordering, proto_converter))
                    .transpose()?,
            })
        } else if let Some(work_table) = node.downcast_ref::<WorkTableExec>() {
            let name = work_table.name().to_string();
            let schema = try_encode_schema(work_table.schema().as_ref())?;
            NodeKind::WorkTable(r#gen::WorkTableExecNode { name, schema })
        } else if let Some(recursive_query) = node.downcast_ref::<RecursiveQueryExec>() {
            let name = recursive_query.name().to_string();
            let static_term = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                recursive_query.static_term().clone(),
            )?;
            let recursive_term = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                recursive_query.recursive_term().clone(),
            )?;
            let is_distinct = recursive_query.is_distinct();
            let output_schema = try_encode_schema(recursive_query.schema().as_ref())?;
            NodeKind::RecursiveQuery(r#gen::RecursiveQueryExecNode {
                name,
                static_term,
                recursive_term,
                is_distinct,
                output_schema,
            })
        } else if let Some(sort_merge_join) = node.downcast_ref::<SortMergeJoinExec>() {
            let left = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                sort_merge_join.left().clone(),
            )?;
            let right = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                sort_merge_join.right().clone(),
            )?;
            let on: Vec<r#gen::JoinOn> = sort_merge_join
                .on()
                .iter()
                .map(|(left, right)| {
                    let left =
                        try_encode_physical_expr_with_converter(self, proto_converter, left)?;
                    let right =
                        try_encode_physical_expr_with_converter(self, proto_converter, right)?;
                    Ok(r#gen::JoinOn { left, right })
                })
                .collect::<Result<_>>()?;
            let filter = sort_merge_join
                .filter()
                .as_ref()
                .map(|join_filter| {
                    let expression = try_encode_physical_expr_with_converter(
                        self,
                        proto_converter,
                        join_filter.expression(),
                    )?;
                    let column_indices = join_filter
                        .column_indices()
                        .iter()
                        .map(|i| {
                            let index = i.index as u32;
                            let side: gen_datafusion_common::JoinSide = i.side.into();
                            let side = side.as_str_name().to_string();
                            r#gen::ColumnIndex { index, side }
                        })
                        .collect();
                    let schema = try_encode_schema(join_filter.schema())?;
                    Ok(r#gen::JoinFilter {
                        expression,
                        column_indices,
                        schema,
                    })
                })
                .map_or(Ok(None), |v: Result<r#gen::JoinFilter>| v.map(Some))?;
            let join_type = ProtoJoinType::from(sort_merge_join.join_type());
            let join_type = join_type.as_str_name().to_string();
            let sort_options = sort_merge_join
                .sort_options()
                .iter()
                .map(|x| r#gen::SortOptions {
                    descending: x.descending,
                    nulls_first: x.nulls_first,
                })
                .collect();
            let null_equals_null = match sort_merge_join.null_equality() {
                datafusion::common::NullEquality::NullEqualsNull => true,
                datafusion::common::NullEquality::NullEqualsNothing => false,
            };
            NodeKind::SortMergeJoin(r#gen::SortMergeJoinExecNode {
                left,
                right,
                on,
                filter,
                join_type,
                sort_options,
                null_equals_null,
            })
        } else if let Some(top_k) = node.downcast_ref::<PartitionedTopKExec>() {
            let expr = Some(self.try_encode_lex_ordering(top_k.expr(), proto_converter)?);
            let partition_prefix_len =
                u64::try_from(top_k.partition_prefix_len()).map_err(|_| {
                    plan_datafusion_err!(
                        "PartitionedTopKExec partition prefix length is too large: {}",
                        top_k.partition_prefix_len()
                    )
                })?;
            let fetch = u64::try_from(top_k.fetch()).map_err(|_| {
                plan_datafusion_err!("PartitionedTopKExec fetch is too large: {}", top_k.fetch())
            })?;
            NodeKind::PartitionedTopK(r#gen::PartitionedTopKExecNode {
                expr,
                partition_prefix_len,
                fetch,
                window_fn_kind: Self::try_encode_partitioned_top_k_window_fn_kind(top_k.fn_kind()),
            })
        } else if let Some(data_source) = node.downcast_ref::<RemoteDataSourceExec>() {
            let data_source = data_source.data_source();
            let (source, output_partitioning) =
                if let Some(checkpoint) = data_source.downcast_ref::<CheckpointDataSource>() {
                    (
                        checkpoint.source(),
                        self.try_encode_partitioning(
                            checkpoint.checkpoint_partitioning(),
                            proto_converter,
                        )?,
                    )
                } else {
                    (data_source, Vec::new())
                };
            if let Some(file_scan) = source.downcast_ref::<FileScanConfig>() {
                let file_source = file_scan.file_source();
                if let Some(metadata_source) = file_source.downcast_ref::<InputFileMetadataSource>()
                {
                    let mut source_config = file_scan.clone();
                    source_config.file_source = Arc::clone(metadata_source.file_source());
                    let source_scan = DataSourceExec::new(Arc::new(source_config));
                    let remote_scan =
                        Arc::new(RemoteDataSourceExec::new(&source_scan)) as Arc<dyn ExecutionPlan>;
                    let projection = Arc::new(ProjectionExec::try_new(
                        metadata_source
                            .metadata_projection()
                            .as_ref()
                            .iter()
                            .cloned(),
                        remote_scan,
                    )?) as Arc<dyn ExecutionPlan>;
                    let projection_plan =
                        try_encode_physical_plan_with_converter(self, proto_converter, projection)?;
                    NodeKind::InputFileMetadata(r#gen::InputFileMetadataExecNode {
                        projection_plan,
                    })
                } else if let Some(text_source) = file_source.downcast_ref::<TextSource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    let file_compression_type =
                        self.try_encode_file_compression_type(file_scan.file_compression_type)?;
                    NodeKind::Text(r#gen::TextExecNode {
                        base_config,
                        file_compression_type,
                        whole_text: text_source.whole_text(),
                        line_sep: text_source.line_sep().map(|x| vec![x]),
                    })
                } else if file_source.is::<BinarySource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    NodeKind::BinarySource(r#gen::BinarySourceExecNode { base_config })
                } else if let Some(csv_source) = file_source.downcast_ref::<CsvSource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    let mut csv_options = csv_source.options().clone();
                    csv_options.compression = file_scan.file_compression_type.into();
                    let options = try_encode_message(gen_datafusion_common::CsvOptions::try_from(
                        &csv_options,
                    )?)?;
                    NodeKind::Csv(r#gen::CsvExecNode {
                        base_config,
                        options,
                    })
                } else if let Some(parquet_source) = file_source.downcast_ref::<ParquetSource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    let options = gen_datafusion_common::TableParquetOptions::try_from(
                        parquet_source.table_parquet_options(),
                    )?;
                    let options = try_encode_message(options)?;
                    let predicate = parquet_source
                        .filter()
                        .map(|predicate| {
                            try_encode_physical_expr_with_converter(
                                self,
                                proto_converter,
                                &predicate,
                            )
                        })
                        .transpose()?;
                    let (struct_field_matching, timezone_mode) =
                        Self::parquet_schema_evolution_modes(file_scan)?;
                    NodeKind::Parquet(r#gen::ParquetExecNode {
                        base_config,
                        options,
                        predicate,
                        output_partitioning,
                        struct_field_matching: Self::try_encode_struct_field_matching(
                            struct_field_matching,
                        ),
                        timezone_mode: Self::try_encode_schema_evolution_timezone_mode(
                            timezone_mode,
                        ),
                        virtual_columns: parquet_source
                            .table_schema()
                            .virtual_columns()
                            .iter()
                            .map(try_encode_field_ref)
                            .collect::<Result<Vec<_>>>()?,
                        position_deletes: Self::try_encode_position_deletes(file_scan)?,
                        statistics_bounds: parquet_source.statistics_bounds(),
                    })
                } else if file_source.is::<JsonSource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    let file_compression_type =
                        self.try_encode_file_compression_type(file_scan.file_compression_type)?;
                    NodeKind::NdJson(r#gen::NdJsonExecNode {
                        base_config,
                        file_compression_type,
                    })
                } else if file_source.is::<ArrowSource>() {
                    let base_config = try_encode_message(serialize_file_scan_config(
                        file_scan,
                        self,
                        proto_converter,
                    )?)?;
                    NodeKind::Arrow(r#gen::ArrowExecNode { base_config })
                } else {
                    return plan_err!("unsupported data source node: {data_source:?}");
                }
            } else if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
                // `memory.schema()` is the schema after projection; the original schema is
                // needed here.
                let schema = memory.original_schema();
                let partitions = memory
                    .partitions()
                    .iter()
                    .map(|x| write_record_batches(x, schema.as_ref()))
                    .collect::<Result<_>>()?;
                let projection = memory
                    .projection()
                    .as_ref()
                    .map(|x| r#gen::PhysicalProjection {
                        columns: x.iter().map(|c| *c as u64).collect(),
                    });
                let schema = try_encode_schema(schema.as_ref())?;
                let sort_information =
                    self.try_encode_lex_orderings(memory.sort_information(), proto_converter)?;
                NodeKind::Memory(r#gen::MemoryExecNode {
                    partitions,
                    schema,
                    projection,
                    show_sizes: memory.show_sizes(),
                    sort_information,
                    limit: memory.fetch().map(|x| x as u64),
                    output_partitioning,
                })
            } else {
                return plan_err!("unsupported data source node: {data_source:?}");
            }
        } else if let Some(noop_sink) = node.downcast_ref::<NoopSinkExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                noop_sink.input().clone(),
            )?;
            NodeKind::NoopSink(r#gen::NoopSinkExecNode { input })
        } else if let Some(data_sink) = node.downcast_ref::<DataSinkExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                data_sink.input().clone(),
            )?;
            let sort_order = match data_sink.sort_order() {
                Some(requirements) => {
                    let expr = requirements
                        .iter()
                        .map(|requirement| {
                            let expr: PhysicalSortExpr = requirement.to_owned().into();
                            let sort_expr = PhysicalSortExprNode {
                                expr: Some(Box::new(physical_expr_to_proto_with_converter(
                                    self,
                                    proto_converter,
                                    &expr.expr,
                                )?)),
                                asc: !expr.options.descending,
                                nulls_first: expr.options.nulls_first,
                            };
                            Ok(sort_expr)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Some(datafusion_proto::protobuf::PhysicalSortExprNodeCollection {
                        physical_sort_expr_nodes: expr,
                    })
                }
                None => None,
            };
            let sort_order = if let Some(sort_order) = sort_order {
                let physical_sort_expr_nodes = sort_order
                    .physical_sort_expr_nodes
                    .into_iter()
                    .map(try_encode_message)
                    .collect::<Result<_>>()?;
                Some(r#gen::PhysicalSortExprNodeCollection {
                    physical_sort_expr_nodes,
                })
            } else {
                None
            };
            if let Some(sink) = data_sink.sink().downcast_ref::<TextSink>() {
                let base_config = try_encode_message(
                    datafusion_proto::protobuf::FileSinkConfig::try_from(sink.config())
                        .map_err(|e| plan_datafusion_err!("failed to encode text sink: {e}"))?,
                )?;
                let writer_options = sink.writer_options();
                let compression_type_variant =
                    self.try_encode_compression_type_variant(writer_options.compression)?;
                let line_sep = vec![writer_options.line_sep];
                let schema = try_encode_schema(data_sink.schema().as_ref())?;
                NodeKind::TextSink(r#gen::TextSinkExecNode {
                    input,
                    base_config,
                    schema,
                    line_sep,
                    compression_type_variant,
                    sort_order,
                })
            } else {
                return plan_err!("unsupported data sink node: {data_sink:?}");
            }
        } else if let Some(cardinality_check) = node.downcast_ref::<MergeCardinalityCheckExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                cardinality_check.input().clone(),
            )?;
            NodeKind::MergeCardinalityCheck(r#gen::MergeCardinalityCheckExecNode {
                input,
                target_row_id_col: cardinality_check.target_row_id_col().to_string(),
                target_present_col: cardinality_check.target_present_col().to_string(),
                source_present_col: cardinality_check.source_present_col().to_string(),
            })
        } else if let Some(monotonic_id) = node.downcast_ref::<MonotonicIdExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                monotonic_id.input().clone(),
            )?;
            let schema = try_encode_schema(monotonic_id.schema().as_ref())?;
            NodeKind::MonotonicId(r#gen::MonotonicIdExecNode {
                input,
                column_name: monotonic_id.column_name().to_string(),
                schema,
            })
        } else if let Some(spark_partition_id) = node.downcast_ref::<SparkPartitionIdExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                spark_partition_id.input().clone(),
            )?;
            let schema = try_encode_schema(spark_partition_id.schema().as_ref())?;
            NodeKind::SparkPartitionId(r#gen::SparkPartitionIdExecNode {
                input,
                column_name: spark_partition_id.column_name().to_string(),
                schema,
            })
        } else if let Some(union) = node.downcast_ref::<PartitionedUnionExec>() {
            let inputs = union
                .inputs()
                .iter()
                .map(|input| {
                    try_encode_physical_plan_with_converter(
                        self,
                        proto_converter,
                        Arc::clone(input),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            NodeKind::PartitionedUnion(r#gen::PartitionedUnionExecNode {
                inputs,
                schema: try_encode_schema(union.schema().as_ref())?,
            })
        } else if let Some(coalesce) = node.downcast_ref::<CoalesceExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                coalesce.input().clone(),
            )?;
            NodeKind::Coalesce(r#gen::CoalesceExecNode {
                input,
                output_partitions: u64::try_from(coalesce.output_partitions())
                    .map_err(|e| plan_datafusion_err!("{e}"))?,
            })
        } else if let Some(iceberg_writer_exec) = node.downcast_ref::<IcebergWriterExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                iceberg_writer_exec.input().clone(),
            )?;
            let sink_mode = self.try_encode_physical_sink_mode(iceberg_writer_exec.sink_mode())?;
            let options = serde_json::to_string(iceberg_writer_exec.options())
                .map_err(|e| plan_datafusion_err!("failed to encode Iceberg options: {e}"))?;
            let write_context_json = serde_json::to_string(iceberg_writer_exec.write_context())
                .map_err(|error| {
                    plan_datafusion_err!("failed to encode Iceberg write context: {error}")
                })?;
            NodeKind::IcebergWriter(r#gen::IcebergWriterExecNode {
                input,
                table_url: iceberg_writer_exec.table_url().to_string(),
                partition_columns: iceberg_writer_exec
                    .partition_columns()
                    .iter()
                    .map(|field| self.try_encode_catalog_partition_field(field))
                    .collect::<Result<Vec<_>>>()?,
                sink_mode: Some(sink_mode),
                table_exists: iceberg_writer_exec.table_exists(),
                options,
                lakehouse_table_json: self
                    .try_encode_lakehouse_table(iceberg_writer_exec.lakehouse_table())?,
                row_level_mode: iceberg_writer_exec.row_level_mode().map(|mode| match mode {
                    lakeserve_source::datasource::RowLevelWriteMode::CopyOnWrite => {
                        r#gen::IcebergRowLevelWriteMode::CopyOnWrite as i32
                    }
                    lakeserve_source::datasource::RowLevelWriteMode::MergeOnRead => {
                        r#gen::IcebergRowLevelWriteMode::MergeOnRead as i32
                    }
                }),
                write_context_json,
            })
        } else if let Some(iceberg_commit_exec) = node.downcast_ref::<IcebergCommitExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                iceberg_commit_exec.input().clone(),
            )?;
            let expected_snapshot_id = iceberg_commit_exec.expected_snapshot_id();
            NodeKind::IcebergCommit(r#gen::IcebergCommitExecNode {
                input,
                table_url: iceberg_commit_exec.table_url().to_string(),
                lakehouse_table_json: self
                    .try_encode_lakehouse_table(iceberg_commit_exec.lakehouse_table())?,
                validate_read_snapshot: expected_snapshot_id.is_some(),
                expected_snapshot_id: expected_snapshot_id.flatten(),
                snapshot_update_kind: Self::try_encode_iceberg_snapshot_update_kind(
                    iceberg_commit_exec.snapshot_update_kind(),
                ),
                dynamic_partition_overwrite: iceberg_commit_exec.dynamic_partition_overwrite(),
                removed_data_file_paths: iceberg_commit_exec.removed_data_file_paths().to_vec(),
                snapshot_id: iceberg_commit_exec.snapshot_id(),
                validation_json: iceberg_commit_exec
                    .validation()
                    .map(|validation| self.try_encode_json(validation, "Iceberg commit validation"))
                    .transpose()?
                    .unwrap_or_default(),
                staged_table_json: iceberg_commit_exec
                    .staged_table()
                    .map(|staged| self.try_encode_json(staged, "Iceberg staged table"))
                    .transpose()?,
                output: Some(r#gen::iceberg_commit_exec_node::Output::CommandOutput(
                    Self::encode_command_output(iceberg_commit_exec.output()),
                )),
            })
        } else if let Some(relation) = node.downcast_ref::<IcebergMetadataRelationExec>() {
            NodeKind::IcebergMetadataRelation(r#gen::IcebergMetadataRelationExecNode {
                schema: try_encode_schema(relation.original_schema().as_ref())?,
                scan: relation.serialized_scan()?,
            })
        } else if let Some(metadata_scan) = node.downcast_ref::<IcebergMetadataScanExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                Arc::clone(metadata_scan.input()),
            )?;
            NodeKind::IcebergMetadataScan(r#gen::IcebergMetadataScanExecNode { input })
        } else if let Some(delete_apply) = node.downcast_ref::<IcebergDeleteApplyExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                delete_apply.input().clone(),
            )?;
            let positional_deletes_json = serde_json::to_string(delete_apply.positional_deletes())
                .map_err(|e| {
                    plan_datafusion_err!("failed to encode positional delete refs: {e}")
                })?;
            let equality_deletes_json = serde_json::to_string(delete_apply.equality_deletes())
                .map_err(|e| plan_datafusion_err!("failed to encode equality delete refs: {e}"))?;
            let iceberg_schema_json = serde_json::to_string(delete_apply.iceberg_schema())
                .map_err(|e| plan_datafusion_err!("failed to encode Iceberg schema: {e}"))?;
            let input_file_projection = self.try_encode_physical_projection_exprs(
                delete_apply.input_file_projection(),
                proto_converter,
            )?;
            NodeKind::IcebergDeleteApply(r#gen::IcebergDeleteApplyExecNode {
                input,
                data_file_path: delete_apply.data_file_path().to_string(),
                positional_deletes_json,
                equality_deletes_json,
                table_url: delete_apply.table_url().to_string(),
                iceberg_schema_json,
                input_file_projection,
            })
        } else if let Some(merge_metadata) = node.downcast_ref::<IcebergMergeMetadataExec>() {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                merge_metadata.input().clone(),
            )?;
            NodeKind::IcebergMergeMetadata(r#gen::IcebergMergeMetadataExecNode {
                input,
                file_lineage: merge_metadata
                    .file_lineage()
                    .iter()
                    .map(|(path, lineage)| {
                        (
                            path.clone(),
                            r#gen::IcebergRowLineage {
                                first_row_id: lineage.first_row_id,
                                data_sequence_number: lineage.data_sequence_number,
                            },
                        )
                    })
                    .collect(),
                data_file_path: merge_metadata
                    .data_file_path()
                    .unwrap_or_default()
                    .to_string(),
                file_column_name: merge_metadata.file_column_name().map(ToString::to_string),
                row_index_column_name: merge_metadata
                    .row_index_column_name()
                    .map(ToString::to_string),
                row_lineage: merge_metadata
                    .row_lineage()
                    .map(|lineage| r#gen::IcebergRowLineage {
                        first_row_id: lineage.first_row_id,
                        data_sequence_number: lineage.data_sequence_number,
                    }),
                data_file_partition_spec_id: merge_metadata.data_file_partition_spec_id(),
                data_file_metadata_json: merge_metadata
                    .data_file_metadata_json()
                    .map(ToString::to_string),
            })
        } else if let Some(equality_writer) = node.downcast_ref::<IcebergEqualityDeleteWriterExec>()
        {
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                equality_writer.input().clone(),
            )?;
            let table_properties_json = self.try_encode_json(
                equality_writer.table_properties(),
                "Iceberg table properties",
            )?;
            let write_context_json = serde_json::to_string(equality_writer.write_context())
                .map_err(|error| {
                    plan_datafusion_err!("failed to encode Iceberg write context: {error}")
                })?;
            NodeKind::IcebergEqualityDeleteWriter(r#gen::IcebergEqualityDeleteWriterExecNode {
                input,
                table_url: equality_writer.table_url().to_string(),
                table_properties_json,
                write_data_path: equality_writer.write_data_path().map(ToString::to_string),
                write_folder_storage_path: equality_writer
                    .write_folder_storage_path()
                    .map(ToString::to_string),
                lakehouse_table_json: self
                    .try_encode_lakehouse_table(equality_writer.lakehouse_table())?,
                write_context_json,
            })
        } else if let Some(catalog_command_exec) = node.downcast_ref::<CatalogCommandExec>() {
            let schema = try_encode_schema(catalog_command_exec.schema().as_ref())?;
            let command = serde_json::to_string(catalog_command_exec.command())
                .map_err(|e| plan_datafusion_err!("failed to encode CatalogCommand: {e}"))?;
            NodeKind::CatalogCommand(r#gen::CatalogCommandExecNode { schema, command })
        } else if let Some(procedure_exec) = node.downcast_ref::<LakeProcedureExec>() {
            procedure_exec.validate()?;
            lakeserve_iceberg::physical_plan::validate_iceberg_procedure_call_identity(
                procedure_exec.input(),
                procedure_exec.call(),
            )?;
            let schema = try_encode_schema(procedure_exec.schema_ref().as_ref())?;
            let call = serde_json::to_string(procedure_exec.call())
                .map_err(|e| plan_datafusion_err!("failed to encode LakeProcedureCall: {e}"))?;
            let input = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                procedure_exec.input().clone(),
            )?;
            let root_placement = match procedure_exec.root_placement() {
                LakeProcedureRootPlacement::Coordinator => 0,
                LakeProcedureRootPlacement::Distributed => 1,
            };
            NodeKind::LakeProcedure(r#gen::LakeProcedureExecNode {
                schema,
                call,
                input,
                root_placement,
            })
        } else if let Some(procedure_exec) = node.downcast_ref::<IcebergProcedureExec>() {
            procedure_exec.validate()?;
            let call = serde_json::to_string(procedure_exec.call()).map_err(|e| {
                plan_datafusion_err!("failed to encode Iceberg LakeProcedureCall: {e}")
            })?;
            let planned_table = procedure_exec.serialized_table()?;
            let input_plan = procedure_exec.serialized_input_plan()?;
            let input = procedure_exec
                .input()
                .map(|input| {
                    try_encode_physical_plan_with_converter(
                        self,
                        proto_converter,
                        Arc::clone(input),
                    )
                })
                .transpose()?
                .unwrap_or_default();
            NodeKind::IcebergProcedure(r#gen::IcebergProcedureExecNode {
                call,
                planned_table,
                input,
                input_plan,
            })
        } else if let Some(file_delete_exec) = node.downcast_ref::<FileDeleteExec>() {
            NodeKind::FileDelete(r#gen::FileDeleteExecNode {
                object_store_url: file_delete_exec.object_store_url().as_str().to_string(),
                path: file_delete_exec.path().to_string(),
            })
        } else if let Some(barrier_exec) = node.downcast_ref::<BarrierExec>() {
            let preconditions = barrier_exec
                .preconditions()
                .iter()
                .map(|child| {
                    try_encode_physical_plan_with_converter(self, proto_converter, child.clone())
                })
                .collect::<Result<_>>()?;
            let plan = try_encode_physical_plan_with_converter(
                self,
                proto_converter,
                barrier_exec.plan().clone(),
            )?;
            NodeKind::Barrier(r#gen::BarrierExecNode {
                preconditions,
                plan,
            })
        } else {
            return plan_err!("unsupported physical plan node: {node:?}");
        };
        let node = ExtendedPhysicalPlanNode {
            node_kind: Some(node_kind),
        };
        node.encode(buf)
            .map_err(|e| plan_datafusion_err!("failed to encode plan: {e}"))
    }
}
