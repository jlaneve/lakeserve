//! Decoding of the physical plan nodes that DataFusion's codec does not know.

use super::*;

impl RemoteExecutionCodec {
    pub(super) fn decode_plan(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let node = ExtendedPhysicalPlanNode::decode(buf)
            .map_err(|e| plan_datafusion_err!("failed to decode plan: {e}"))?;
        let ExtendedPhysicalPlanNode { node_kind } = node;
        let node_kind = match node_kind {
            Some(x) => x,
            None => return plan_err!("no physical plan node found"),
        };
        match node_kind {
            NodeKind::Range(r#gen::RangeExecNode {
                start,
                end,
                step,
                num_partitions,
                schema,
                projection,
            }) => {
                let schema = try_decode_schema(&schema)?;
                let projection = self.try_decode_projection(&projection)?;
                Ok(Arc::new(RangeExec::try_new(
                    Range { start, end, step },
                    num_partitions as usize,
                    Arc::new(schema),
                    projection,
                )?))
            }
            NodeKind::ShowString(r#gen::ShowStringExecNode {
                input,
                names,
                limit,
                style,
                truncate,
                schema,
                timezone,
            }) => {
                let schema = try_decode_schema(&schema)?;
                Ok(Arc::new(ShowStringExec::new(
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                    names,
                    limit as usize,
                    ShowStringFormat::new(
                        self.try_decode_show_string_style(style)?,
                        truncate as usize,
                    )
                    .with_timezone(timezone.map(Arc::from)),
                    Arc::new(schema),
                )))
            }
            NodeKind::StageInput(r#gen::StageInputExecNode {
                input,
                eq_properties,
                partitioning,
                bounded,
            }) => {
                let eq_properties = match eq_properties {
                    Some(x) => self.try_decode_equivalence_properties(&x, ctx, proto_converter)?,
                    None => return plan_err!("no equivalence properties found for stage input"),
                };
                let partitioning = self.try_decode_partitioning(
                    &partitioning,
                    eq_properties.schema(),
                    ctx,
                    proto_converter,
                )?;
                let boundedness = if bounded {
                    Boundedness::Bounded
                } else {
                    Boundedness::Unbounded {
                        requires_infinite_memory: false,
                    }
                };
                let properties = Arc::new(PlanProperties::new(
                    eq_properties,
                    partitioning,
                    EmissionType::Both,
                    boundedness,
                ));
                let node = StageInputExec::new(input as usize, properties);
                Ok(Arc::new(node))
            }
            NodeKind::SystemTable(r#gen::SystemTableExecNode {
                table,
                projection,
                filters,
                fetch,
            }) => {
                let table: SystemTable =
                    serde_json::from_str(&table).map_err(|e| plan_datafusion_err!("{e}"))?;
                let schema = table.schema();
                let projection =
                    projection.map(|x| x.columns.into_iter().map(|c| c as usize).collect());
                let filters = filters
                    .iter()
                    .map(|expr| {
                        try_decode_physical_expr_with_converter(
                            ctx,
                            self,
                            proto_converter,
                            expr,
                            &schema,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let fetch = fetch.map(|x| x as usize);
                let node = SystemTableExec::try_new(table, projection, filters, fetch)?;
                Ok(Arc::new(node))
            }
            NodeKind::SchemaPivot(r#gen::SchemaPivotExecNode {
                input,
                names,
                schema,
            }) => {
                let schema = try_decode_schema(&schema)?;
                Ok(Arc::new(SchemaPivotExec::new(
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                    names,
                    Arc::new(schema),
                )))
            }
            NodeKind::Memory(r#gen::MemoryExecNode {
                partitions,
                schema,
                projection,
                show_sizes,
                sort_information,
                limit,
                output_partitioning,
            }) => {
                let schema = try_decode_schema(&schema)?;
                let partitions = partitions
                    .into_iter()
                    .map(|x| read_record_batches(&x))
                    .collect::<Result<Vec<_>>>()?;
                let projection =
                    projection.map(|x| x.columns.into_iter().map(|c| c as usize).collect());
                let sort_information = self.try_decode_lex_orderings(
                    &sort_information,
                    &schema,
                    ctx,
                    proto_converter,
                )?;
                let source =
                    MemorySourceConfig::try_new(&partitions, Arc::new(schema), projection)?
                        .with_show_sizes(show_sizes)
                        .try_with_sort_information(sort_information)?
                        .with_limit(limit.map(|x| x as usize));
                let scan = DataSourceExec::new(Arc::new(source));
                let scan = if output_partitioning.is_empty() {
                    scan
                } else {
                    let output_partitioning = self.try_decode_partitioning(
                        &output_partitioning,
                        &scan.schema(),
                        ctx,
                        proto_converter,
                    )?;
                    scan.with_partitioning(output_partitioning)
                };
                Ok(Arc::new(scan))
            }
            NodeKind::RemoteCheckpointWrite(r#gen::RemoteCheckpointWriteExecNode {
                input,
                object_store_url,
                prefix,
                storage_schema,
                input_ordering,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let object_store_url =
                    datafusion::execution::object_store::ObjectStoreUrl::parse(object_store_url)?;
                let prefix = object_store::path::Path::parse(prefix)
                    .map_err(|error| plan_datafusion_err!("invalid checkpoint prefix: {error}"))?;
                let storage_schema = Arc::new(try_decode_schema(&storage_schema)?);
                let input_ordering = input_ordering
                    .map(|ordering| {
                        self.try_decode_lex_ordering(
                            &ordering,
                            &input.schema(),
                            ctx,
                            proto_converter,
                        )
                    })
                    .transpose()?;
                Ok(Arc::new(RemoteCheckpointWriteExec::try_new(
                    input,
                    object_store_url,
                    prefix,
                    storage_schema,
                    input_ordering,
                )?))
            }
            NodeKind::RemoteCheckpointCommit(r#gen::RemoteCheckpointCommitExecNode {
                input,
                relation_id,
                object_store_url,
                prefix,
                logical_schema,
                storage_schema,
                output_partitioning,
                output_ordering,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let object_store_url =
                    datafusion::execution::object_store::ObjectStoreUrl::parse(object_store_url)?;
                let prefix = object_store::path::Path::parse(prefix)
                    .map_err(|error| plan_datafusion_err!("invalid checkpoint prefix: {error}"))?;
                let logical_schema = Arc::new(try_decode_schema(&logical_schema)?);
                let storage_schema = Arc::new(try_decode_schema(&storage_schema)?);
                let output_partitioning = self.try_decode_partitioning(
                    &output_partitioning,
                    &storage_schema,
                    ctx,
                    proto_converter,
                )?;
                let output_ordering = output_ordering
                    .map(|ordering| {
                        self.try_decode_lex_ordering(
                            &ordering,
                            &storage_schema,
                            ctx,
                            proto_converter,
                        )
                    })
                    .transpose()?;
                Ok(Arc::new(RemoteCheckpointCommitExec::new(
                    input,
                    relation_id,
                    object_store_url,
                    prefix,
                    logical_schema,
                    storage_schema,
                    output_partitioning,
                    output_ordering,
                )))
            }
            NodeKind::NdJson(r#gen::NdJsonExecNode {
                base_config,
                file_compression_type,
            }) => {
                let file_compression_type: FileCompressionType =
                    self.try_decode_file_compression_type(file_compression_type)?;
                let base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(JsonSource::new(table_schema)),
                )?;
                let source = FileScanConfigBuilder::from(source)
                    .with_file_compression_type(file_compression_type)
                    .build();
                Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
            }
            NodeKind::Csv(r#gen::CsvExecNode {
                base_config,
                options,
            }) => {
                let base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let options = try_decode_message::<gen_datafusion_common::CsvOptions>(&options)?;
                let csv_options: CsvOptions = (&options).try_into()?;
                let file_compression_type: FileCompressionType = csv_options.compression.into();
                let source = CsvSource::new(table_schema).with_csv_options(csv_options);
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(source),
                )?;
                let source = FileScanConfigBuilder::from(source)
                    .with_file_compression_type(file_compression_type)
                    .build();
                Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
            }
            NodeKind::Parquet(r#gen::ParquetExecNode {
                base_config,
                options,
                predicate,
                output_partitioning,
                struct_field_matching,
                timezone_mode,
                virtual_columns,
                position_deletes,
                statistics_bounds,
            }) => {
                let mut base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let virtual_columns = virtual_columns
                    .iter()
                    .map(|column| try_decode_field_ref(column))
                    .collect::<Result<Vec<_>>>()?;
                let mut names = table_schema
                    .table_schema()
                    .fields()
                    .iter()
                    .map(|field| field.name().clone())
                    .collect::<std::collections::HashSet<_>>();
                for field in &virtual_columns {
                    datafusion::datasource::physical_plan::parquet::ParquetVirtualColumn::try_from(
                        field,
                    )?;
                    if !names.insert(field.name().clone()) {
                        return plan_err!("Duplicate Parquet virtual column '{}'", field.name());
                    }
                }
                let table_schema = TableSchema::builder(Arc::clone(table_schema.file_schema()))
                    .with_table_partition_cols(table_schema.table_partition_cols().clone())
                    .with_virtual_columns(virtual_columns)
                    .build();
                // DataFusion's base config omits virtual fields, but expression
                // decoding needs the complete file/partition/virtual schema.
                base_config.schema = Some(table_schema.table_schema().as_ref().try_into()?);
                let predicate_schema = Arc::clone(table_schema.table_schema());
                let options =
                    try_decode_message::<gen_datafusion_common::TableParquetOptions>(&options)?;
                let options: TableParquetOptions = (&options).try_into()?;
                let predicate = predicate
                    .map(|predicate| {
                        try_decode_physical_expr_with_converter(
                            ctx,
                            self,
                            proto_converter,
                            &predicate,
                            predicate_schema.as_ref(),
                        )
                    })
                    .transpose()?;
                let object_store_url = match base_config.object_store_url.is_empty() {
                    false => datafusion::execution::object_store::ObjectStoreUrl::parse(
                        &base_config.object_store_url,
                    )?,
                    true => datafusion::execution::object_store::ObjectStoreUrl::local_filesystem(),
                };
                let store = ctx.runtime_env().object_store(&object_store_url)?;
                let reader_factory = parquet_reader_factory(
                    ctx.session_config(),
                    &object_store_url,
                    store,
                    &ctx.runtime_env().cache_manager,
                );
                let mut source = ParquetSource::new(table_schema)
                    .with_parquet_file_reader_factory(reader_factory)
                    .with_table_parquet_options(options)
                    .with_statistics_bounds(statistics_bounds);
                if let Some(predicate) = predicate {
                    source = source.with_predicate(predicate);
                }
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(source),
                )?;
                let struct_field_matching =
                    Self::try_decode_struct_field_matching(struct_field_matching)?;
                let timezone_mode = Self::try_decode_schema_evolution_timezone_mode(timezone_mode)?;
                let adapter_factory = match timezone_mode {
                    SchemaEvolutionTimezoneMode::Strict => {
                        SchemaEvolutionPhysicalExprAdapterFactoryWithMatching::new(
                            struct_field_matching,
                        )
                    }
                    SchemaEvolutionTimezoneMode::Relaxed => {
                        SchemaEvolutionPhysicalExprAdapterFactoryWithMatching::new_relaxed_timezone(
                            struct_field_matching,
                        )
                    }
                };
                let mut source = FileScanConfigBuilder::from(source)
                    .with_expr_adapter(Some(Arc::new(adapter_factory)))
                    .build();
                if let Some(position_deletes) = position_deletes {
                    source.file_groups = Self::try_decode_position_deletes(
                        ctx,
                        source.file_groups,
                        position_deletes,
                    )?;
                }
                let scan = DataSourceExec::new(Arc::new(source));
                let scan = if output_partitioning.is_empty() {
                    scan
                } else {
                    let output_partitioning = self.try_decode_partitioning(
                        &output_partitioning,
                        &scan.schema(),
                        ctx,
                        proto_converter,
                    )?;
                    scan.with_partitioning(output_partitioning)
                };
                Ok(Arc::new(scan))
            }
            NodeKind::Arrow(r#gen::ArrowExecNode { base_config }) => {
                let base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(ArrowSource::new_file_source(table_schema)),
                )?;
                Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
            }
            NodeKind::Text(r#gen::TextExecNode {
                base_config,
                file_compression_type,
                whole_text,
                line_sep,
            }) => {
                let file_compression_type: FileCompressionType =
                    self.try_decode_file_compression_type(file_compression_type)?;
                let line_sep: Option<u8> = match line_sep {
                    None => None,
                    Some(bytes) if bytes.is_empty() => None,
                    Some(bytes) if bytes.len() == 1 => Some(bytes[0]),
                    Some(bytes) => {
                        return plan_err!(
                            "try_decode: line separator must be a single byte or empty, got: {bytes:?}"
                        );
                    }
                };
                let base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(TextSource::new(table_schema, whole_text, line_sep)),
                )?;
                let source = FileScanConfigBuilder::from(source)
                    .with_file_compression_type(file_compression_type)
                    .build();
                Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
            }
            NodeKind::BinarySource(r#gen::BinarySourceExecNode { base_config }) => {
                let base_config = try_decode_message(&base_config)?;
                let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_config)?;
                let source = parse_protobuf_file_scan_config(
                    &base_config,
                    &PhysicalPlanDecodeContext::new(ctx, self),
                    proto_converter,
                    Arc::new(BinarySource::new(table_schema)),
                )?;
                let source = FileScanConfigBuilder::from(source).build();
                Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
            }
            NodeKind::WorkTable(r#gen::WorkTableExecNode { name, schema }) => {
                let schema = try_decode_schema(&schema)?;
                Ok(Arc::new(WorkTableExec::new(name, Arc::new(schema), None)?))
            }
            NodeKind::RecursiveQuery(r#gen::RecursiveQueryExecNode {
                name,
                static_term,
                recursive_term,
                is_distinct,
                output_schema,
            }) => {
                let static_term = try_decode_physical_plan_with_converter(
                    ctx,
                    self,
                    proto_converter,
                    &static_term,
                )?;
                let recursive_term = try_decode_physical_plan_with_converter(
                    ctx,
                    self,
                    proto_converter,
                    &recursive_term,
                )?;
                let output_schema = Arc::new(try_decode_schema(&output_schema)?);
                Ok(Arc::new(RecursiveQueryExec::try_new(
                    name,
                    output_schema,
                    static_term,
                    recursive_term,
                    is_distinct,
                )?))
            }
            NodeKind::SortMergeJoin(r#gen::SortMergeJoinExecNode {
                left,
                right,
                on,
                filter,
                join_type,
                sort_options,
                null_equals_null,
            }) => {
                let left =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &left)?;
                let right =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &right)?;
                let on = on
                    .into_iter()
                    .map(|join_on| {
                        let left = try_decode_physical_expr_with_converter(
                            ctx,
                            self,
                            proto_converter,
                            &join_on.left,
                            &left.schema(),
                        )?;
                        let right = try_decode_physical_expr_with_converter(
                            ctx,
                            self,
                            proto_converter,
                            &join_on.right,
                            &right.schema(),
                        )?;
                        Ok((left, right))
                    })
                    .collect::<Result<_>>()?;
                let filter = if let Some(join_filter) = filter {
                    let schema = try_decode_schema(&join_filter.schema)?;
                    let expression = try_decode_physical_expr_with_converter(
                        ctx,
                        self,
                        proto_converter,
                        &join_filter.expression,
                        &schema,
                    )?;
                    let column_indices = join_filter
                        .column_indices
                        .into_iter()
                        .map(|idx| {
                            let side = gen_datafusion_common::JoinSide::from_str_name(&idx.side)
                                .ok_or_else(|| {
                                    plan_datafusion_err!("invalid join side: {}", idx.side)
                                })?;
                            let side: JoinSide = side.into();
                            Ok(ColumnIndex {
                                index: idx.index as usize,
                                side,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Some(JoinFilter::new(
                        expression,
                        column_indices,
                        Arc::new(schema),
                    ))
                } else {
                    None
                };
                let join_type = ProtoJoinType::from_str_name(&join_type)
                    .ok_or_else(|| plan_datafusion_err!("invalid join type: {}", join_type))?;
                let join_type = datafusion::common::JoinType::from(join_type);
                let sort_options: Vec<SortOptions> = sort_options
                    .into_iter()
                    .map(|opt| SortOptions {
                        descending: opt.descending,
                        nulls_first: opt.nulls_first,
                    })
                    .collect();
                let null_equality = if null_equals_null {
                    datafusion::common::NullEquality::NullEqualsNull
                } else {
                    datafusion::common::NullEquality::NullEqualsNothing
                };
                Ok(Arc::new(SortMergeJoinExec::try_new(
                    left,
                    right,
                    on,
                    filter,
                    join_type,
                    sort_options,
                    null_equality,
                )?))
            }
            NodeKind::PartitionedTopK(r#gen::PartitionedTopKExecNode {
                expr,
                partition_prefix_len,
                fetch,
                window_fn_kind,
            }) => {
                let [input] = inputs else {
                    return plan_err!(
                        "PartitionedTopKExec requires exactly one input, got {}",
                        inputs.len()
                    );
                };
                let expr = expr.ok_or_else(|| {
                    plan_datafusion_err!("PartitionedTopKExec is missing its sort ordering")
                })?;
                let expr = self.try_decode_lex_ordering(
                    &expr,
                    input.schema().as_ref(),
                    ctx,
                    proto_converter,
                )?;
                let window_fn_kind =
                    Self::try_decode_partitioned_top_k_window_fn_kind(window_fn_kind)?;
                let partition_prefix_len = usize::try_from(partition_prefix_len).map_err(|_| {
                    plan_datafusion_err!(
                        "PartitionedTopKExec partition prefix length is too large: {partition_prefix_len}"
                    )
                })?;
                let fetch = usize::try_from(fetch).map_err(|_| {
                    plan_datafusion_err!("PartitionedTopKExec fetch is too large: {fetch}")
                })?;
                if fetch == 0 {
                    return plan_err!("PartitionedTopKExec fetch must be greater than zero");
                }
                if partition_prefix_len == 0 || partition_prefix_len >= expr.len() {
                    return plan_err!(
                        "PartitionedTopKExec partition prefix length must be between 1 and {}, got {partition_prefix_len}",
                        expr.len().saturating_sub(1)
                    );
                }
                Ok(Arc::new(PartitionedTopKExec::try_new(
                    Arc::clone(input),
                    expr,
                    partition_prefix_len,
                    fetch,
                    window_fn_kind,
                )?))
            }
            NodeKind::NoopSink(r#gen::NoopSinkExecNode { input }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                Ok(Arc::new(NoopSinkExec::new(input)))
            }
            NodeKind::TextSink(r#gen::TextSinkExecNode {
                input,
                base_config,
                schema,
                line_sep,
                compression_type_variant,
                sort_order,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let schema = try_decode_schema(&schema)?;
                let compression_type_variant =
                    self.try_decode_compression_type_variant(compression_type_variant)?;
                let line_sep = if line_sep.len() == 1 {
                    line_sep[0]
                } else {
                    return plan_err!(
                        "try_decode: line separator must be a single byte, got: {line_sep:?}"
                    );
                };
                let file_sink_config: datafusion_proto::protobuf::FileSinkConfig =
                    try_decode_message(&base_config)?;
                let file_sink_config = FileSinkConfig::try_from(&file_sink_config)?;
                let writer_options = TextWriterOptions::new(line_sep, compression_type_variant);
                let data_sink = TextSink::new(file_sink_config, writer_options);
                let physical_sort_expr_nodes = if let Some(sort_order) = sort_order {
                    let physical_sort_expr_nodes: Vec<PhysicalSortExprNode> = sort_order
                        .physical_sort_expr_nodes
                        .iter()
                        .map(|x| try_decode_message(x))
                        .collect::<Result<Vec<_>>>()?;
                    Some(physical_sort_expr_nodes)
                } else {
                    None
                };
                let sort_order = physical_sort_expr_nodes
                    .as_ref()
                    .map(|physical_sort_expr_nodes| {
                        parse_physical_sort_exprs(
                            physical_sort_expr_nodes,
                            &PhysicalPlanDecodeContext::new(ctx, self),
                            &schema,
                            proto_converter,
                        )
                        .map(|sort_exprs| {
                            LexRequirement::new(sort_exprs.into_iter().map(Into::into))
                        })
                    })
                    .transpose()?
                    .flatten();
                Ok(Arc::new(DataSinkExec::new(
                    input,
                    Arc::new(data_sink),
                    sort_order,
                )))
            }
            NodeKind::FileDelete(r#gen::FileDeleteExecNode {
                object_store_url,
                path,
            }) => {
                let object_store_url =
                    datafusion::execution::object_store::ObjectStoreUrl::parse(object_store_url)?;
                let path = object_store::path::Path::parse(path)
                    .map_err(|e| plan_datafusion_err!("invalid file delete path: {e}"))?;
                Ok(Arc::new(FileDeleteExec::new(object_store_url, path)))
            }
            NodeKind::MergeCardinalityCheck(r#gen::MergeCardinalityCheckExecNode {
                input,
                target_row_id_col,
                target_present_col,
                source_present_col,
            }) => Ok(Arc::new(MergeCardinalityCheckExec::new(
                try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                target_row_id_col,
                target_present_col,
                source_present_col,
            )?)),
            NodeKind::MonotonicId(r#gen::MonotonicIdExecNode {
                input,
                column_name,
                schema,
            }) => {
                let schema = try_decode_schema(&schema)?;
                Ok(Arc::new(MonotonicIdExec::try_new(
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                    column_name,
                    Arc::new(schema),
                )?))
            }
            NodeKind::SparkPartitionId(r#gen::SparkPartitionIdExecNode {
                input,
                column_name,
                schema,
            }) => {
                let schema = try_decode_schema(&schema)?;
                Ok(Arc::new(SparkPartitionIdExec::try_new(
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                    column_name,
                    Arc::new(schema),
                )?))
            }
            NodeKind::PartitionedUnion(r#gen::PartitionedUnionExecNode { inputs, schema }) => {
                let inputs = inputs
                    .iter()
                    .map(|input| {
                        try_decode_physical_plan_with_converter(ctx, self, proto_converter, input)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let schema = Arc::new(try_decode_schema(&schema)?);
                Ok(Arc::new(PartitionedUnionExec::try_new(inputs, schema)?))
            }
            NodeKind::Coalesce(r#gen::CoalesceExecNode {
                input,
                output_partitions,
            }) => Ok(Arc::new(CoalesceExec::new(
                try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?,
                usize::try_from(output_partitions).map_err(|e| plan_datafusion_err!("{e}"))?,
            ))),
            NodeKind::IcebergWriter(r#gen::IcebergWriterExecNode {
                input,
                table_url,
                partition_columns,
                sink_mode,
                table_exists,
                options,
                lakehouse_table_json,
                row_level_mode,
                write_context_json,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let sink_mode = match sink_mode {
                    Some(mode) => mode,
                    None => return plan_err!("Missing sink_mode for IcebergWriterExec"),
                };
                let sink_mode = self.try_decode_physical_sink_mode(&sink_mode)?;
                let table_url = Url::parse(&table_url)
                    .map_err(|e| plan_datafusion_err!("failed to parse table URL: {e}"))?;
                let partition_columns = partition_columns
                    .into_iter()
                    .map(|field| self.try_decode_catalog_partition_field(&field))
                    .collect::<Result<Vec<_>>>()?;
                let mut options = if options.is_empty() {
                    IcebergWriterExecOptions::default()
                } else {
                    serde_json::from_str(&options).map_err(|e| {
                        plan_datafusion_err!("failed to decode Iceberg options: {e}")
                    })?
                };
                if let Some(lakehouse_table) =
                    self.try_decode_lakehouse_table(&lakehouse_table_json)?
                {
                    options.lakehouse_table = Some(lakehouse_table);
                }
                if write_context_json.is_empty() {
                    return plan_err!("Missing write_context for IcebergWriterExec");
                }
                let write_context: IcebergWriteContext = serde_json::from_str(&write_context_json)
                    .map_err(|error| {
                        plan_datafusion_err!("failed to decode Iceberg write context: {error}")
                    })?;

                let mode = row_level_mode
                    .map(r#gen::IcebergRowLevelWriteMode::try_from)
                    .transpose()
                    .map_err(|error| {
                        plan_datafusion_err!("Invalid Iceberg row-level write mode: {error}")
                    })?;
                let writer = if mode == Some(r#gen::IcebergRowLevelWriteMode::CopyOnWrite) {
                    if !table_exists || !matches!(sink_mode, PhysicalSinkMode::Append) {
                        return plan_err!(
                            "Iceberg COW writer requires an existing table and append sink mode"
                        );
                    }
                    IcebergWriterExec::new_copy_on_write(
                        input,
                        table_url,
                        partition_columns,
                        options,
                        write_context,
                    )?
                } else if mode == Some(r#gen::IcebergRowLevelWriteMode::MergeOnRead) {
                    IcebergWriterExec::new_merge(
                        input,
                        table_url,
                        partition_columns,
                        sink_mode,
                        table_exists,
                        options,
                        write_context,
                    )?
                } else {
                    IcebergWriterExec::new(
                        input,
                        table_url,
                        partition_columns,
                        sink_mode,
                        table_exists,
                        options,
                        write_context,
                    )?
                };
                Ok(Arc::new(writer))
            }
            NodeKind::IcebergCommit(r#gen::IcebergCommitExecNode {
                input,
                table_url,
                lakehouse_table_json,
                validate_read_snapshot,
                expected_snapshot_id,
                snapshot_update_kind,
                dynamic_partition_overwrite,
                removed_data_file_paths,
                output,
                validation_json,
                snapshot_id,
                staged_table_json,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let validation = if validation_json.is_empty() {
                    None
                } else {
                    Some(self.try_decode_json(&validation_json, "Iceberg commit validation")?)
                };
                let table_url = Url::parse(&table_url)
                    .map_err(|e| plan_datafusion_err!("failed to parse table URL: {e}"))?;
                let staged_table = staged_table_json
                    .map(|json| self.try_decode_json(&json, "Iceberg staged table"))
                    .transpose()?;
                let lakehouse_table = self.try_decode_lakehouse_table(&lakehouse_table_json)?;
                let snapshot_update_kind =
                    Self::try_decode_iceberg_snapshot_update_kind(snapshot_update_kind)?;

                let commit =
                    IcebergCommitExec::new(input, table_url, lakehouse_table, snapshot_update_kind)
                        .with_expected_snapshot_id(
                            validate_read_snapshot.then_some(expected_snapshot_id),
                        )
                        .with_validation(validation)
                        .with_snapshot_id(snapshot_id)
                        .with_dynamic_partition_overwrite(dynamic_partition_overwrite)
                        .with_removed_data_file_paths(removed_data_file_paths)
                        .with_staged_table(staged_table);
                use r#gen::iceberg_commit_exec_node::Output;
                let commit = match output {
                    Some(Output::CommandOutput(output)) => {
                        let output = Self::try_decode_command_output(output)?;
                        if !matches!(output, CommandOutput::Empty | CommandOutput::Count) {
                            return plan_err!("unsupported Iceberg command output");
                        }
                        commit.with_output(output)
                    }
                    None => return plan_err!("Missing output for IcebergCommitExec"),
                };
                Ok(Arc::new(commit))
            }
            NodeKind::IcebergMetadataRelation(r#gen::IcebergMetadataRelationExecNode {
                schema,
                scan,
            }) => {
                let schema = Arc::new(try_decode_schema(&schema)?);
                Ok(Arc::new(IcebergMetadataRelationExec::try_from_serialized(
                    schema, &scan,
                )?))
            }
            NodeKind::IcebergMetadataScan(r#gen::IcebergMetadataScanExecNode { input }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                Ok(Arc::new(IcebergMetadataScanExec::new(input)))
            }
            NodeKind::IcebergDeleteApply(r#gen::IcebergDeleteApplyExecNode {
                input,
                data_file_path,
                positional_deletes_json,
                equality_deletes_json,
                table_url,
                iceberg_schema_json,
                input_file_projection,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let positional_deletes: Vec<lakeserve_iceberg::spec::delete_index::DeleteFileRef> =
                    serde_json::from_str(&positional_deletes_json).map_err(|e| {
                        plan_datafusion_err!("failed to decode positional delete refs: {e}")
                    })?;
                let equality_deletes: Vec<lakeserve_iceberg::spec::delete_index::DeleteFileRef> =
                    serde_json::from_str(&equality_deletes_json).map_err(|e| {
                        plan_datafusion_err!("failed to decode equality delete refs: {e}")
                    })?;
                let iceberg_schema: lakeserve_iceberg::spec::Schema =
                    serde_json::from_str(&iceberg_schema_json).map_err(|e| {
                        plan_datafusion_err!("failed to decode Iceberg schema: {e}")
                    })?;
                let input_file_projection = self.try_decode_physical_projection_exprs(
                    &input_file_projection,
                    input.schema().as_ref(),
                    ctx,
                    proto_converter,
                )?;
                Ok(Arc::new(
                    IcebergDeleteApplyExec::new(
                        input,
                        data_file_path,
                        positional_deletes,
                        equality_deletes,
                        table_url,
                        iceberg_schema,
                    )
                    .with_input_file_projection(input_file_projection)?,
                ))
            }
            NodeKind::IcebergMergeMetadata(r#gen::IcebergMergeMetadataExecNode {
                input,
                data_file_path,
                file_column_name,
                row_index_column_name,
                data_file_partition_spec_id,
                data_file_metadata_json,
                row_lineage,
                file_lineage,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let merge_metadata = if data_file_path.is_empty() {
                    IcebergMergeMetadataExec::try_new_partitioned_files(
                        input,
                        file_column_name.ok_or_else(|| {
                            plan_datafusion_err!(
                                "partitioned Iceberg merge metadata plan is missing file column"
                            )
                        })?,
                        row_index_column_name,
                        file_lineage
                            .into_iter()
                            .map(|(path, lineage)| {
                                (
                                    path,
                                    lakeserve_iceberg::physical_plan::RowLineage {
                                        first_row_id: lineage.first_row_id,
                                        data_sequence_number: lineage.data_sequence_number,
                                    },
                                )
                            })
                            .collect(),
                    )?
                } else {
                    IcebergMergeMetadataExec::try_new(
                        input,
                        data_file_path,
                        data_file_partition_spec_id.ok_or_else(|| {
                            plan_datafusion_err!(
                                "Iceberg merge metadata plan is missing partition spec id"
                            )
                        })?,
                        data_file_metadata_json.ok_or_else(|| {
                            plan_datafusion_err!(
                                "Iceberg merge metadata plan is missing partition values"
                            )
                        })?,
                        file_column_name,
                        row_index_column_name,
                        row_lineage.map(|lineage| lakeserve_iceberg::physical_plan::RowLineage {
                            first_row_id: lineage.first_row_id,
                            data_sequence_number: lineage.data_sequence_number,
                        }),
                    )?
                };
                Ok(Arc::new(merge_metadata))
            }
            NodeKind::IcebergEqualityDeleteWriter(r#gen::IcebergEqualityDeleteWriterExecNode {
                input,
                table_url,
                table_properties_json,
                write_data_path,
                write_folder_storage_path,
                lakehouse_table_json,
                write_context_json,
            }) => {
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let table_url = Url::parse(&table_url)
                    .map_err(|e| plan_datafusion_err!("failed to parse table URL: {e}"))?;
                let table_properties =
                    self.try_decode_json(&table_properties_json, "Iceberg table properties")?;
                let lakehouse_table = self.try_decode_lakehouse_table(&lakehouse_table_json)?;
                if write_context_json.is_empty() {
                    return plan_err!("Missing write_context for IcebergEqualityDeleteWriterExec");
                }
                let write_context: IcebergWriteContext = serde_json::from_str(&write_context_json)
                    .map_err(|error| {
                        plan_datafusion_err!("failed to decode Iceberg write context: {error}")
                    })?;
                Ok(Arc::new(IcebergEqualityDeleteWriterExec::new(
                    input,
                    table_url,
                    table_properties,
                    write_data_path,
                    write_folder_storage_path,
                    write_context,
                    lakehouse_table,
                )?))
            }
            NodeKind::CatalogCommand(r#gen::CatalogCommandExecNode { schema, command }) => {
                let schema = Arc::new(try_decode_schema(&schema)?);
                let command: lakeserve_catalog::command::CatalogCommand =
                    serde_json::from_str(&command).map_err(|e| {
                        plan_datafusion_err!("failed to decode CatalogCommand: {e}")
                    })?;
                Ok(Arc::new(CatalogCommandExec::new(command, schema)))
            }
            NodeKind::LakeProcedure(r#gen::LakeProcedureExecNode {
                schema,
                call,
                input,
                root_placement,
            }) => {
                let schema = Arc::new(try_decode_schema(&schema)?);
                let call: lakeserve_source::lakeprocedure::LakeProcedureCall =
                    serde_json::from_str(&call).map_err(|e| {
                        plan_datafusion_err!("failed to decode LakeProcedureCall: {e}")
                    })?;
                let input =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &input)?;
                let root_placement = match root_placement {
                    0 => LakeProcedureRootPlacement::Coordinator,
                    1 => LakeProcedureRootPlacement::Distributed,
                    value => {
                        return plan_err!("invalid lake procedure root placement: {value}");
                    }
                };
                lakeserve_iceberg::physical_plan::validate_iceberg_procedure_call_identity(
                    &input, &call,
                )?;
                let procedure = LakeProcedureExec::try_new(call, input, root_placement)?;
                if procedure.schema_ref().as_ref() != schema.as_ref() {
                    return plan_err!(
                        "decoded lake procedure schema does not match its descriptor"
                    );
                }
                Ok(Arc::new(procedure))
            }
            NodeKind::IcebergProcedure(r#gen::IcebergProcedureExecNode {
                call,
                planned_table,
                input,
                input_plan,
            }) => {
                let call: lakeserve_source::lakeprocedure::LakeProcedureCall =
                    serde_json::from_str(&call).map_err(|e| {
                        plan_datafusion_err!("failed to decode Iceberg LakeProcedureCall: {e}")
                    })?;
                let input = if input.is_empty() {
                    None
                } else {
                    Some(try_decode_physical_plan_with_converter(
                        ctx,
                        self,
                        proto_converter,
                        &input,
                    )?)
                };
                let procedure = IcebergProcedureExec::try_new_from_serialized(
                    call,
                    &planned_table,
                    &input_plan,
                    input,
                )?;
                procedure.validate()?;
                Ok(Arc::new(procedure))
            }
            NodeKind::Barrier(r#gen::BarrierExecNode {
                preconditions,
                plan,
            }) => {
                let preconditions = preconditions
                    .into_iter()
                    .map(|i| {
                        try_decode_physical_plan_with_converter(ctx, self, proto_converter, &i)
                    })
                    .collect::<Result<_>>()?;
                let plan =
                    try_decode_physical_plan_with_converter(ctx, self, proto_converter, &plan)?;
                Ok(Arc::new(BarrierExec::new(preconditions, plan)))
            }
            NodeKind::InputFileMetadata(r#gen::InputFileMetadataExecNode { projection_plan }) => {
                let projection_plan = try_decode_physical_plan_with_converter(
                    ctx,
                    self,
                    proto_converter,
                    &projection_plan,
                )?;
                let projection = projection_plan
                    .downcast_ref::<ProjectionExec>()
                    .ok_or_else(|| {
                        plan_datafusion_err!(
                            "InputFileMetadataExecNode payload is not a ProjectionExec"
                        )
                    })?;
                let scan = projection
                    .input()
                    .downcast_ref::<DataSourceExec>()
                    .ok_or_else(|| {
                        plan_datafusion_err!(
                            "InputFileMetadataExecNode projection input is not a DataSourceExec"
                        )
                    })?;
                let config = scan
                    .data_source()
                    .downcast_ref::<FileScanConfig>()
                    .ok_or_else(|| {
                        plan_datafusion_err!("InputFileMetadataExecNode input is not a file scan")
                    })?;
                let source = Arc::new(InputFileMetadataSource::try_new_with_projection(
                    Arc::clone(&config.file_source),
                    projection.projection_expr().clone(),
                )?) as Arc<dyn FileSource>;
                let statistics = Statistics::new_unknown(source.table_schema().table_schema());
                let mut config = FileScanConfigBuilder::from(config.clone())
                    .with_source(source)
                    .with_statistics(statistics)
                    .with_output_ordering(Vec::new())
                    .with_output_partitioning(None)
                    .build();
                config.constraints = Constraints::default();
                Ok(Arc::new(DataSourceExec::new(Arc::new(config))))
            }
        }
    }
}
