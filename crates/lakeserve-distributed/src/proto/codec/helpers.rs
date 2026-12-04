//! Encoding and decoding of the parts that plan nodes and expressions share: projections,
//! orderings, equivalences, partitioning, compression and table metadata.

use super::*;

impl RemoteExecutionCodec {
    #[expect(clippy::type_complexity)]
    pub(super) fn try_decode_cast_column_expr(
        &self,
        node: &CastColumnExprNode,
        inputs: &[Arc<dyn PhysicalExpr>],
        expr_name: &str,
    ) -> Result<(
        Arc<dyn PhysicalExpr>,
        Arc<Field>,
        Arc<Field>,
        StructFieldMatching,
        SchemaEvolutionTimezoneMode,
    )> {
        let CastColumnExprNode {
            input_schema,
            target_schema,
            struct_field_matching,
            timezone_mode,
        } = node;
        if inputs.len() != 1 {
            return plan_err!(
                "{expr_name} expects exactly one input, got {}",
                inputs.len()
            );
        }

        let input_schema = try_decode_schema(input_schema)?;
        let target_schema = try_decode_schema(target_schema)?;

        let input_field = input_schema
            .fields()
            .first()
            .ok_or_else(|| plan_datafusion_err!("{expr_name} missing input field"))?
            .as_ref()
            .clone();
        let target_field = target_schema
            .fields()
            .first()
            .ok_or_else(|| plan_datafusion_err!("{expr_name} missing target field"))?
            .as_ref()
            .clone();

        Ok((
            inputs[0].clone(),
            Arc::new(input_field),
            Arc::new(target_field),
            Self::try_decode_struct_field_matching(*struct_field_matching)?,
            Self::try_decode_schema_evolution_timezone_mode(*timezone_mode)?,
        ))
    }

    pub(super) fn try_encode_cast_column_expr(
        &self,
        input_field: &Field,
        target_field: &Field,
        matching: StructFieldMatching,
        timezone_mode: SchemaEvolutionTimezoneMode,
    ) -> Result<CastColumnExprNode> {
        let input_schema = Schema::new(vec![input_field.clone()]);
        let input_schema = try_encode_schema(&input_schema)?;
        let target_schema = Schema::new(vec![target_field.clone()]);
        let target_schema = try_encode_schema(&target_schema)?;
        Ok(CastColumnExprNode {
            input_schema,
            target_schema,
            struct_field_matching: Self::try_encode_struct_field_matching(matching),
            timezone_mode: Self::try_encode_schema_evolution_timezone_mode(timezone_mode),
        })
    }

    pub(super) fn try_decode_struct_field_matching(mode: i32) -> Result<StructFieldMatching> {
        match r#gen::StructFieldMatching::try_from(mode)
            .map_err(|_| plan_datafusion_err!("invalid struct field matching mode"))?
        {
            r#gen::StructFieldMatching::Name => Ok(StructFieldMatching::Name),
            r#gen::StructFieldMatching::FieldId => Ok(StructFieldMatching::FieldId),
        }
    }

    pub(super) fn try_encode_struct_field_matching(mode: StructFieldMatching) -> i32 {
        (match mode {
            StructFieldMatching::Name => r#gen::StructFieldMatching::Name,
            StructFieldMatching::FieldId => r#gen::StructFieldMatching::FieldId,
        }) as i32
    }

    pub(super) fn try_decode_schema_evolution_timezone_mode(
        mode: i32,
    ) -> Result<SchemaEvolutionTimezoneMode> {
        match r#gen::SchemaEvolutionTimezoneMode::try_from(mode)
            .map_err(|_| plan_datafusion_err!("invalid schema evolution timezone mode"))?
        {
            r#gen::SchemaEvolutionTimezoneMode::Strict => Ok(SchemaEvolutionTimezoneMode::Strict),
            r#gen::SchemaEvolutionTimezoneMode::Relaxed => Ok(SchemaEvolutionTimezoneMode::Relaxed),
        }
    }

    pub(super) fn try_encode_schema_evolution_timezone_mode(
        mode: SchemaEvolutionTimezoneMode,
    ) -> i32 {
        (match mode {
            SchemaEvolutionTimezoneMode::Strict => r#gen::SchemaEvolutionTimezoneMode::Strict,
            SchemaEvolutionTimezoneMode::Relaxed => r#gen::SchemaEvolutionTimezoneMode::Relaxed,
        }) as i32
    }

    /// The position deletes of the files of `file_scan`, which are files of one Iceberg table.
    pub(super) fn try_encode_position_deletes(
        file_scan: &FileScanConfig,
    ) -> Result<Option<r#gen::IcebergPositionDeletes>> {
        let mut table_url = None;
        let mut files = vec![];
        let scanned = file_scan.file_groups.iter().flat_map(FileGroup::iter);
        for (index, file) in scanned.enumerate() {
            let Some(deletes) = PositionDeletes::of(file) else {
                continue;
            };
            table_url.get_or_insert_with(|| deletes.table_url().to_string());
            files.push(r#gen::IcebergFilePositionDeletes {
                file: index as u64,
                data_file_path: deletes.data_file_path().to_string(),
                delete_files_json: deletes.encode_delete_files()?,
            });
        }
        Ok(table_url.map(|table_url| r#gen::IcebergPositionDeletes { table_url, files }))
    }

    /// `file_groups` with `position_deletes` attached to the files they belong to.
    pub(super) fn try_decode_position_deletes(
        ctx: &TaskContext,
        file_groups: Vec<FileGroup>,
        position_deletes: r#gen::IcebergPositionDeletes,
    ) -> Result<Vec<FileGroup>> {
        let reader = PositionDeleteReader::try_new(
            ctx.runtime_env().as_ref(),
            ctx.session_config(),
            &position_deletes.table_url,
        )?;
        let mut deletes = position_deletes.files.into_iter().peekable();
        let mut index = 0;
        let file_groups = file_groups
            .into_iter()
            .map(|group| {
                let statistics = group.file_statistics(None).cloned();
                let files = group
                    .into_inner()
                    .into_iter()
                    .map(|mut file| {
                        if let Some(deletes) = deletes.next_if(|deletes| deletes.file == index) {
                            let deletes = PositionDeletes::try_decode(
                                reader.clone(),
                                deletes.data_file_path,
                                &deletes.delete_files_json,
                            )?;
                            file.extensions.insert(deletes.into_extension());
                        }
                        index += 1;
                        Ok(file)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let group = FileGroup::new(files);
                Ok(match statistics {
                    Some(statistics) => group.with_statistics(Arc::new(statistics)),
                    None => group,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if deletes.next().is_some() {
            return plan_err!("position deletes of files that the scan does not read");
        }
        Ok(file_groups)
    }

    pub(super) fn parquet_schema_evolution_modes(
        file_scan: &FileScanConfig,
    ) -> Result<(StructFieldMatching, SchemaEvolutionTimezoneMode)> {
        let Some(factory) = file_scan.expr_adapter_factory.as_ref() else {
            return Ok((
                Self::parquet_struct_field_matching(file_scan),
                SchemaEvolutionTimezoneMode::Strict,
            ));
        };

        let field_name = "__lakeserve_schema_evolution_codec_probe";
        let field_id = "1";
        // Name and field-ID matching both resolve the same field, while the type difference
        // forces the adapter to expose its matching and timezone modes through a cast.
        let logical_field = Field::new(field_name, DataType::Int64, true).with_metadata(
            HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), field_id.to_string())]),
        );
        let physical_field = Field::new(field_name, DataType::Int32, true).with_metadata(
            HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), field_id.to_string())]),
        );
        let logical_schema = Arc::new(Schema::new(vec![logical_field]));
        let physical_schema = Arc::new(Schema::new(vec![physical_field]));
        let adapter = factory.create(logical_schema, physical_schema)?;
        let rewritten = adapter.rewrite(Arc::new(Column::new(field_name, 0)))?;
        if let Some(cast) = rewritten.downcast_ref::<SchemaEvolutionCastColumnExpr>() {
            return Ok((cast.matching(), cast.timezone_mode()));
        }

        Ok((
            Self::parquet_struct_field_matching(file_scan),
            SchemaEvolutionTimezoneMode::Strict,
        ))
    }

    pub(super) fn parquet_struct_field_matching(file_scan: &FileScanConfig) -> StructFieldMatching {
        fn field_or_descendant_contains_metadata(field: &Field, keys: &[&str]) -> bool {
            if keys.iter().any(|key| field.metadata().contains_key(key)) {
                return true;
            }
            match field.data_type() {
                DataType::Struct(fields) => fields
                    .iter()
                    .any(|field| field_or_descendant_contains_metadata(field, keys)),
                DataType::List(field)
                | DataType::LargeList(field)
                | DataType::FixedSizeList(field, _)
                | DataType::Map(field, _) => {
                    field_or_descendant_contains_metadata(field.as_ref(), keys)
                }
                _ => false,
            }
        }

        let fields = file_scan
            .file_source()
            .table_schema()
            .file_schema()
            .fields();
        let has_metadata = |keys: &[&str]| {
            fields
                .iter()
                .any(|field| field_or_descendant_contains_metadata(field, keys))
        };

        if has_metadata(&[PARQUET_FIELD_ID_META_KEY]) {
            StructFieldMatching::FieldId
        } else {
            StructFieldMatching::Name
        }
    }

    pub(super) fn try_decode_physical_sink_mode(
        &self,
        proto_mode: &r#gen::PhysicalSinkMode,
    ) -> Result<PhysicalSinkMode> {
        let r#gen::PhysicalSinkMode { mode } = proto_mode;
        match mode {
            Some(r#gen::physical_sink_mode::Mode::Append(r#gen::AppendMode {})) => {
                Ok(PhysicalSinkMode::Append)
            }
            Some(r#gen::physical_sink_mode::Mode::Overwrite(r#gen::OverwriteMode {})) => {
                Ok(PhysicalSinkMode::Overwrite)
            }
            Some(r#gen::physical_sink_mode::Mode::OverwriteIf(r#gen::OverwriteIfMode {
                source,
            })) => Ok(PhysicalSinkMode::OverwriteIf {
                condition: None,
                source: source.clone(),
            }),
            Some(r#gen::physical_sink_mode::Mode::ErrorIfExists(r#gen::ErrorIfExistsMode {})) => {
                Ok(PhysicalSinkMode::ErrorIfExists)
            }
            Some(r#gen::physical_sink_mode::Mode::IgnoreIfExists(r#gen::IgnoreIfExistsMode {})) => {
                Ok(PhysicalSinkMode::IgnoreIfExists)
            }
            Some(r#gen::physical_sink_mode::Mode::OverwritePartitions(
                r#gen::OverwritePartitionsMode {},
            )) => Ok(PhysicalSinkMode::OverwritePartitions),
            None => plan_err!("PhysicalSinkMode is missing"),
        }
    }

    pub(super) fn try_encode_physical_sink_mode(
        &self,
        mode: &PhysicalSinkMode,
    ) -> Result<r#gen::PhysicalSinkMode> {
        let mode = match mode {
            PhysicalSinkMode::Append => {
                r#gen::physical_sink_mode::Mode::Append(r#gen::AppendMode {})
            }
            PhysicalSinkMode::Overwrite => {
                r#gen::physical_sink_mode::Mode::Overwrite(r#gen::OverwriteMode {})
            }
            PhysicalSinkMode::OverwriteIf { source, .. } => {
                r#gen::physical_sink_mode::Mode::OverwriteIf(r#gen::OverwriteIfMode {
                    source: source.clone(),
                })
            }
            PhysicalSinkMode::ErrorIfExists => {
                r#gen::physical_sink_mode::Mode::ErrorIfExists(r#gen::ErrorIfExistsMode {})
            }
            PhysicalSinkMode::IgnoreIfExists => {
                r#gen::physical_sink_mode::Mode::IgnoreIfExists(r#gen::IgnoreIfExistsMode {})
            }
            PhysicalSinkMode::OverwritePartitions => {
                r#gen::physical_sink_mode::Mode::OverwritePartitions(
                    r#gen::OverwritePartitionsMode {},
                )
            }
        };
        Ok(r#gen::PhysicalSinkMode { mode: Some(mode) })
    }

    pub(super) fn try_decode_command_output(output: i32) -> Result<CommandOutput> {
        match r#gen::CommandOutput::try_from(output)
            .map_err(|_| plan_datafusion_err!("invalid command output"))?
        {
            r#gen::CommandOutput::Empty => Ok(CommandOutput::Empty),
            r#gen::CommandOutput::Count => Ok(CommandOutput::Count),
            r#gen::CommandOutput::AffectedRows => Ok(CommandOutput::AffectedRows),
            r#gen::CommandOutput::MergeRows => Ok(CommandOutput::MergeRows),
            r#gen::CommandOutput::Unspecified => plan_err!("command output is unspecified"),
        }
    }

    pub(super) fn encode_command_output(output: CommandOutput) -> i32 {
        (match output {
            CommandOutput::Empty => r#gen::CommandOutput::Empty,
            CommandOutput::Count => r#gen::CommandOutput::Count,
            CommandOutput::AffectedRows => r#gen::CommandOutput::AffectedRows,
            CommandOutput::MergeRows => r#gen::CommandOutput::MergeRows,
        }) as i32
    }

    pub(super) fn try_decode_iceberg_snapshot_update_kind(kind: i32) -> Result<SnapshotUpdateKind> {
        match r#gen::IcebergSnapshotUpdateKind::try_from(kind)
            .map_err(|_| plan_datafusion_err!("invalid Iceberg snapshot update kind"))?
        {
            r#gen::IcebergSnapshotUpdateKind::FastAppend => Ok(SnapshotUpdateKind::FastAppend),
            r#gen::IcebergSnapshotUpdateKind::FullOverwrite => {
                Ok(SnapshotUpdateKind::FullOverwrite)
            }
            r#gen::IcebergSnapshotUpdateKind::RowDelta => Ok(SnapshotUpdateKind::RowDelta),
            r#gen::IcebergSnapshotUpdateKind::CopyOnWrite => Ok(SnapshotUpdateKind::CopyOnWrite),
            r#gen::IcebergSnapshotUpdateKind::RowLevelRewrite => {
                Ok(SnapshotUpdateKind::RowLevelRewrite)
            }
            r#gen::IcebergSnapshotUpdateKind::Truncate => Ok(SnapshotUpdateKind::Truncate),
            r#gen::IcebergSnapshotUpdateKind::Unspecified => {
                plan_err!("Iceberg snapshot update kind is unspecified")
            }
        }
    }

    pub(super) fn try_encode_iceberg_snapshot_update_kind(kind: SnapshotUpdateKind) -> i32 {
        (match kind {
            SnapshotUpdateKind::Truncate => r#gen::IcebergSnapshotUpdateKind::Truncate,
            SnapshotUpdateKind::FastAppend => r#gen::IcebergSnapshotUpdateKind::FastAppend,
            SnapshotUpdateKind::FullOverwrite => r#gen::IcebergSnapshotUpdateKind::FullOverwrite,
            SnapshotUpdateKind::RowDelta => r#gen::IcebergSnapshotUpdateKind::RowDelta,
            SnapshotUpdateKind::CopyOnWrite => r#gen::IcebergSnapshotUpdateKind::CopyOnWrite,
            SnapshotUpdateKind::RowLevelRewrite => {
                r#gen::IcebergSnapshotUpdateKind::RowLevelRewrite
            }
        }) as i32
    }

    pub(super) fn try_decode_json<T: DeserializeOwned>(
        &self,
        value: &str,
        description: &str,
    ) -> Result<T> {
        serde_json::from_str(value)
            .map_err(|e| plan_datafusion_err!("failed to decode {description}: {e}"))
    }

    pub(super) fn try_encode_json<T: Serialize + ?Sized>(
        &self,
        value: &T,
        description: &str,
    ) -> Result<String> {
        serde_json::to_string(value)
            .map_err(|e| plan_datafusion_err!("failed to encode {description}: {e}"))
    }

    pub(super) fn try_decode_lakehouse_table(
        &self,
        value: &str,
    ) -> Result<Option<LakehouseExecutionContext>> {
        if value.is_empty() {
            Ok(None)
        } else {
            self.try_decode_json(value, "lakehouse execution context")
                .map(Some)
        }
    }

    pub(super) fn try_encode_lakehouse_table(
        &self,
        value: Option<&LakehouseExecutionContext>,
    ) -> Result<String> {
        value
            .map(|value| self.try_encode_json(value, "lakehouse execution context"))
            .unwrap_or_else(|| Ok(String::new()))
    }

    pub(super) fn try_decode_catalog_partition_field(
        &self,
        field: &r#gen::CatalogPartitionFieldNode,
    ) -> Result<CatalogPartitionField> {
        let transform_kind = r#gen::PartitionTransformKind::try_from(field.transform_kind)
            .map_err(|_| plan_datafusion_err!("invalid partition transform kind"))?;
        let transform = match transform_kind {
            r#gen::PartitionTransformKind::Unspecified
            | r#gen::PartitionTransformKind::Identity => None,
            r#gen::PartitionTransformKind::Year => Some(PartitionTransform::Year),
            r#gen::PartitionTransformKind::Month => Some(PartitionTransform::Month),
            r#gen::PartitionTransformKind::Day => Some(PartitionTransform::Day),
            r#gen::PartitionTransformKind::Hour => Some(PartitionTransform::Hour),
            r#gen::PartitionTransformKind::Bucket => {
                Some(PartitionTransform::Bucket(field.transform_value))
            }
            r#gen::PartitionTransformKind::Truncate => {
                Some(PartitionTransform::Truncate(field.transform_value))
            }
        };
        Ok(CatalogPartitionField {
            column: field.column.clone(),
            transform,
        })
    }

    pub(super) fn try_encode_catalog_partition_field(
        &self,
        field: &CatalogPartitionField,
    ) -> Result<r#gen::CatalogPartitionFieldNode> {
        let (transform_kind, transform_value) = match field.transform {
            None => (r#gen::PartitionTransformKind::Unspecified as i32, 0),
            Some(PartitionTransform::Identity) => {
                (r#gen::PartitionTransformKind::Identity as i32, 0)
            }
            Some(PartitionTransform::Year) => (r#gen::PartitionTransformKind::Year as i32, 0),
            Some(PartitionTransform::Month) => (r#gen::PartitionTransformKind::Month as i32, 0),
            Some(PartitionTransform::Day) => (r#gen::PartitionTransformKind::Day as i32, 0),
            Some(PartitionTransform::Hour) => (r#gen::PartitionTransformKind::Hour as i32, 0),
            Some(PartitionTransform::Bucket(n)) => {
                (r#gen::PartitionTransformKind::Bucket as i32, n)
            }
            Some(PartitionTransform::Truncate(w)) => {
                (r#gen::PartitionTransformKind::Truncate as i32, w)
            }
        };
        Ok(r#gen::CatalogPartitionFieldNode {
            column: field.column.clone(),
            transform_kind,
            transform_value,
        })
    }

    pub(super) fn try_decode_projection(&self, projection: &[u64]) -> Result<Vec<usize>> {
        let projection = projection
            .iter()
            .map(|x| {
                usize::try_from(*x)
                    .map_err(|_| plan_datafusion_err!("failed to decode projection index: {x}"))
            })
            .collect::<Result<_>>()?;
        Ok(projection)
    }

    pub(super) fn try_encode_projection(&self, projection: &[usize]) -> Result<Vec<u64>> {
        let projection = projection
            .iter()
            .map(|x| {
                u64::try_from(*x)
                    .map_err(|_| plan_datafusion_err!("failed to encode projection index: {x}"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(projection)
    }

    pub(super) fn try_decode_physical_projection_exprs(
        &self,
        projection: &[r#gen::PhysicalProjectionExpr],
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Option<ProjectionExprs>> {
        if projection.is_empty() {
            return Ok(None);
        }
        projection
            .iter()
            .map(|projection| {
                Ok(ProjectionExpr::new(
                    try_decode_physical_expr_with_converter(
                        ctx,
                        self,
                        proto_converter,
                        &projection.expression,
                        schema,
                    )?,
                    projection.alias.clone(),
                ))
            })
            .collect::<Result<Vec<_>>>()
            .map(ProjectionExprs::new)
            .map(Some)
    }

    pub(super) fn try_encode_physical_projection_exprs(
        &self,
        projection: Option<&ProjectionExprs>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Vec<r#gen::PhysicalProjectionExpr>> {
        projection
            .into_iter()
            .flat_map(ProjectionExprs::iter)
            .map(|projection| {
                Ok(r#gen::PhysicalProjectionExpr {
                    expression: try_encode_physical_expr_with_converter(
                        self,
                        proto_converter,
                        &projection.expr,
                    )?,
                    alias: projection.alias.clone(),
                })
            })
            .collect()
    }

    pub(super) fn try_decode_lex_ordering(
        &self,
        lex_ordering: &r#gen::LexOrdering,
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<LexOrdering> {
        let lex_ordering: Vec<PhysicalSortExprNode> = lex_ordering
            .values
            .iter()
            .map(|x| try_decode_message(x))
            .collect::<Result<_>>()?;
        let lex_ordering = LexOrdering::new(
            parse_physical_sort_exprs(
                &lex_ordering,
                &PhysicalPlanDecodeContext::new(ctx, self),
                schema,
                proto_converter,
            )
            .map_err(|e| plan_datafusion_err!("failed to decode lex ordering: {e}"))?,
        );
        match lex_ordering {
            Some(lex_ordering) => Ok(lex_ordering),
            None => plan_err!("failed to decode lex ordering: invalid sort expressions"),
        }
    }

    pub(super) fn try_encode_lex_ordering(
        &self,
        lex_ordering: &LexOrdering,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<r#gen::LexOrdering> {
        let lex_ordering =
            serialize_physical_sort_exprs(lex_ordering.to_vec(), self, proto_converter)?;
        let lex_ordering = lex_ordering
            .into_iter()
            .map(try_encode_message)
            .collect::<Result<_>>()?;
        Ok(r#gen::LexOrdering {
            values: lex_ordering,
        })
    }

    pub(super) fn try_decode_partitioned_top_k_window_fn_kind(kind: i32) -> Result<WindowFnKind> {
        match r#gen::PartitionedTopKWindowFnKind::try_from(kind).map_err(|_| {
            plan_datafusion_err!("invalid PartitionedTopKExec window function kind: {kind}")
        })? {
            r#gen::PartitionedTopKWindowFnKind::Unspecified => {
                plan_err!("PartitionedTopKExec window function kind is unspecified")
            }
            r#gen::PartitionedTopKWindowFnKind::RowNumber => Ok(WindowFnKind::RowNumber),
            r#gen::PartitionedTopKWindowFnKind::Rank => Ok(WindowFnKind::Rank),
            r#gen::PartitionedTopKWindowFnKind::DenseRank => Ok(WindowFnKind::DenseRank),
        }
    }

    pub(super) fn try_encode_partitioned_top_k_window_fn_kind(kind: WindowFnKind) -> i32 {
        (match kind {
            WindowFnKind::RowNumber => r#gen::PartitionedTopKWindowFnKind::RowNumber,
            WindowFnKind::Rank => r#gen::PartitionedTopKWindowFnKind::Rank,
            WindowFnKind::DenseRank => r#gen::PartitionedTopKWindowFnKind::DenseRank,
        }) as i32
    }

    pub(super) fn try_decode_lex_orderings(
        &self,
        lex_orderings: &[r#gen::LexOrdering],
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Vec<LexOrdering>> {
        let mut result: Vec<LexOrdering> = vec![];
        for lex_ordering in lex_orderings {
            let lex_ordering =
                self.try_decode_lex_ordering(lex_ordering, schema, ctx, proto_converter)?;
            result.push(lex_ordering);
        }
        Ok(result)
    }

    pub(super) fn try_encode_lex_orderings(
        &self,
        lex_orderings: &[LexOrdering],
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Vec<r#gen::LexOrdering>> {
        let mut result = vec![];
        for lex_ordering in lex_orderings {
            let lex_ordering = self.try_encode_lex_ordering(lex_ordering, proto_converter)?;
            result.push(lex_ordering)
        }
        Ok(result)
    }

    pub(super) fn try_decode_constraint(
        &self,
        constraint: &r#gen::Constraint,
    ) -> Result<Constraint> {
        let r#gen::Constraint { kind: Some(kind) } = constraint else {
            return plan_err!("missing constraint kind");
        };
        match kind {
            r#gen::constraint::Kind::PrimaryKey(r#gen::PrimaryKeyConstraint { indices }) => {
                let indices = indices.iter().map(|x| *x as usize).collect();
                Ok(Constraint::PrimaryKey(indices))
            }
            r#gen::constraint::Kind::Unique(r#gen::UniqueConstraint { indices }) => {
                let indices = indices.iter().map(|x| *x as usize).collect();
                Ok(Constraint::Unique(indices))
            }
        }
    }

    pub(super) fn try_encode_constraint(
        &self,
        constraint: &Constraint,
    ) -> Result<r#gen::Constraint> {
        let kind = match constraint {
            Constraint::PrimaryKey(indices) => {
                let indices = indices.iter().map(|x| *x as u64).collect();
                r#gen::constraint::Kind::PrimaryKey(r#gen::PrimaryKeyConstraint { indices })
            }
            Constraint::Unique(indices) => {
                let indices = indices.iter().map(|x| *x as u64).collect();
                r#gen::constraint::Kind::Unique(r#gen::UniqueConstraint { indices })
            }
        };
        Ok(r#gen::Constraint { kind: Some(kind) })
    }

    pub(super) fn try_decode_equivalence_class(
        &self,
        class: &r#gen::EquivalenceClass,
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<EquivalenceClass> {
        let r#gen::EquivalenceClass { exprs } = class;
        let exprs = exprs
            .iter()
            .map(|expr| {
                try_decode_physical_expr_with_converter(ctx, self, proto_converter, expr, schema)
            })
            .collect::<Result<Vec<_>>>()?;
        // The constants are set by the equivalence properties.
        Ok(EquivalenceClass::new(exprs))
    }

    pub(super) fn try_encode_equivalence_class(
        &self,
        class: &EquivalenceClass,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<r#gen::EquivalenceClass> {
        let exprs = class
            .iter()
            .map(|expr| try_encode_physical_expr_with_converter(self, proto_converter, expr))
            .collect::<Result<Vec<_>>>()?;
        Ok(r#gen::EquivalenceClass { exprs })
    }

    pub(super) fn try_decode_constant_expression(
        &self,
        const_expr: &r#gen::ConstantExpr,
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<ConstExpr> {
        let r#gen::ConstantExpr {
            expr,
            across_partitions,
        } = const_expr;
        let expr =
            try_decode_physical_expr_with_converter(ctx, self, proto_converter, expr, schema)?;
        let across_partitions = match across_partitions {
            Some(x) => self.try_decode_constant_across_partitions(x)?,
            None => return plan_err!("missing constant expression across partitions"),
        };
        Ok(ConstExpr::new(expr, across_partitions))
    }

    pub(super) fn try_encode_constant_expression(
        &self,
        const_expr: &ConstExpr,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<r#gen::ConstantExpr> {
        let expr =
            try_encode_physical_expr_with_converter(self, proto_converter, &const_expr.expr)?;
        let across_partitions =
            self.try_encode_constant_across_partitions(&const_expr.across_partitions)?;
        Ok(r#gen::ConstantExpr {
            expr,
            across_partitions: Some(across_partitions),
        })
    }

    pub(super) fn try_decode_constant_across_partitions(
        &self,
        constant: &r#gen::ConstantAcrossPartitions,
    ) -> Result<AcrossPartitions> {
        let r#gen::ConstantAcrossPartitions { kind: Some(kind) } = constant else {
            return plan_err!("missing constant across partitions kind");
        };
        match kind {
            r#gen::constant_across_partitions::Kind::Uniform(r#gen::UniformConstant { value }) => {
                let value = value
                    .as_ref()
                    .map(|x| self.try_decode_scalar_value(x))
                    .transpose()?;
                Ok(AcrossPartitions::Uniform(value))
            }
            r#gen::constant_across_partitions::Kind::Heterogeneous(
                r#gen::HeterogeneousConstant {},
            ) => Ok(AcrossPartitions::Heterogeneous),
        }
    }

    pub(super) fn try_encode_constant_across_partitions(
        &self,
        constant: &AcrossPartitions,
    ) -> Result<r#gen::ConstantAcrossPartitions> {
        let kind = match constant {
            AcrossPartitions::Uniform(value) => {
                let value = value
                    .as_ref()
                    .map(|x| self.try_encode_scalar_value(x))
                    .transpose()?;
                r#gen::constant_across_partitions::Kind::Uniform(r#gen::UniformConstant { value })
            }
            AcrossPartitions::Heterogeneous => {
                r#gen::constant_across_partitions::Kind::Heterogeneous(
                    r#gen::HeterogeneousConstant {},
                )
            }
        };
        Ok(r#gen::ConstantAcrossPartitions { kind: Some(kind) })
    }

    pub(super) fn try_decode_equivalence_group(
        &self,
        eq_group: &r#gen::EquivalenceGroup,
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<EquivalenceGroup> {
        let r#gen::EquivalenceGroup { classes } = eq_group;
        let classes = classes
            .iter()
            .map(|class| self.try_decode_equivalence_class(class, schema, ctx, proto_converter))
            .collect::<Result<Vec<_>>>()?;
        Ok(EquivalenceGroup::new(classes))
    }

    pub(super) fn try_encode_equivalence_group(
        &self,
        eq_group: &EquivalenceGroup,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<r#gen::EquivalenceGroup> {
        let classes = eq_group
            .iter()
            .map(|class| self.try_encode_equivalence_class(class, proto_converter))
            .collect::<Result<Vec<_>>>()?;
        Ok(r#gen::EquivalenceGroup { classes })
    }

    pub(super) fn try_decode_equivalence_properties(
        &self,
        eq_properties: &r#gen::EquivalenceProperties,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<EquivalenceProperties> {
        let r#gen::EquivalenceProperties {
            eq_group,
            constants,
            orderings,
            constraints,
            schema,
        } = eq_properties;
        let schema = try_decode_schema(schema)?;
        let eq_group = match eq_group {
            Some(x) => self.try_decode_equivalence_group(x, &schema, ctx, proto_converter)?,
            None => return plan_err!("missing equivalence group"),
        };
        let constants = constants
            .iter()
            .map(|x| self.try_decode_constant_expression(x, &schema, ctx, proto_converter))
            .collect::<Result<Vec<_>>>()?;
        let orderings = self.try_decode_lex_orderings(orderings, &schema, ctx, proto_converter)?;
        let constraints = constraints
            .iter()
            .map(|x| self.try_decode_constraint(x))
            .collect::<Result<Vec<_>>>()?;
        let mut eq_properties =
            EquivalenceProperties::new_with_orderings(Arc::new(schema), orderings)
                .with_constraints(Constraints::new_unverified(constraints));
        eq_properties.add_equivalence_group(eq_group)?;
        eq_properties.add_constants(constants)?;
        Ok(eq_properties)
    }

    pub(super) fn try_encode_equivalence_properties(
        &self,
        eq_properties: &EquivalenceProperties,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<r#gen::EquivalenceProperties> {
        let schema = try_encode_schema(eq_properties.schema().as_ref())?;
        let eq_group =
            self.try_encode_equivalence_group(eq_properties.eq_group(), proto_converter)?;
        let constants = eq_properties
            .constants()
            .iter()
            .map(|x| self.try_encode_constant_expression(x, proto_converter))
            .collect::<Result<Vec<_>>>()?;
        let orderings =
            self.try_encode_lex_orderings(eq_properties.oeq_class(), proto_converter)?;
        let constraints = eq_properties
            .constraints()
            .iter()
            .map(|x| self.try_encode_constraint(x))
            .collect::<Result<Vec<_>>>()?;
        Ok(r#gen::EquivalenceProperties {
            eq_group: Some(eq_group),
            constants,
            orderings,
            constraints,
            schema,
        })
    }

    pub(super) fn try_decode_show_string_style(&self, style: i32) -> Result<ShowStringStyle> {
        let style = r#gen::ShowStringStyle::try_from(style)
            .map_err(|e| plan_datafusion_err!("failed to decode style: {e}"))?;
        let style = match style {
            r#gen::ShowStringStyle::Default => ShowStringStyle::Default,
            r#gen::ShowStringStyle::Vertical => ShowStringStyle::Vertical,
            r#gen::ShowStringStyle::Html => ShowStringStyle::Html,
        };
        Ok(style)
    }

    pub(super) fn try_encode_show_string_style(&self, style: ShowStringStyle) -> Result<i32> {
        let style = match style {
            ShowStringStyle::Default => r#gen::ShowStringStyle::Default,
            ShowStringStyle::Vertical => r#gen::ShowStringStyle::Vertical,
            ShowStringStyle::Html => r#gen::ShowStringStyle::Html,
        };
        Ok(style as i32)
    }

    // Decode/encode grouped aggregate UDF kind (Pandas vs Arrow)

    pub(super) fn try_decode_file_compression_type(
        &self,
        variant: i32,
    ) -> Result<FileCompressionType> {
        Ok(self.try_decode_compression_type_variant(variant)?.into())
    }

    pub(super) fn try_decode_compression_type_variant(
        &self,
        variant: i32,
    ) -> Result<CompressionTypeVariant> {
        let variant = r#gen::CompressionTypeVariant::try_from(variant)
            .map_err(|e| plan_datafusion_err!("failed to decode compression type variant: {e}"))?;
        let variant = match variant {
            r#gen::CompressionTypeVariant::Gzip => CompressionTypeVariant::GZIP,
            r#gen::CompressionTypeVariant::Bzip2 => CompressionTypeVariant::BZIP2,
            r#gen::CompressionTypeVariant::Xz => CompressionTypeVariant::XZ,
            r#gen::CompressionTypeVariant::Zstd => CompressionTypeVariant::ZSTD,
            r#gen::CompressionTypeVariant::Uncompressed => CompressionTypeVariant::UNCOMPRESSED,
        };
        Ok(variant)
    }

    pub(super) fn try_encode_file_compression_type(
        &self,
        file_compression_type: FileCompressionType,
    ) -> Result<i32> {
        let variant: CompressionTypeVariant = file_compression_type.into();
        self.try_encode_compression_type_variant(variant)
    }

    pub(super) fn try_encode_compression_type_variant(
        &self,
        variant: CompressionTypeVariant,
    ) -> Result<i32> {
        let variant = match variant {
            CompressionTypeVariant::GZIP => r#gen::CompressionTypeVariant::Gzip,
            CompressionTypeVariant::BZIP2 => r#gen::CompressionTypeVariant::Bzip2,
            CompressionTypeVariant::XZ => r#gen::CompressionTypeVariant::Xz,
            CompressionTypeVariant::ZSTD => r#gen::CompressionTypeVariant::Zstd,
            CompressionTypeVariant::UNCOMPRESSED => r#gen::CompressionTypeVariant::Uncompressed,
        };
        Ok(variant as i32)
    }

    pub(super) fn try_decode_partitioning(
        &self,
        buf: &[u8],
        schema: &Schema,
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Partitioning> {
        let partitioning = try_decode_message(buf)?;
        parse_protobuf_partitioning(
            Some(&partitioning),
            &PhysicalPlanDecodeContext::new(ctx, self),
            schema,
            proto_converter,
        )?
        .ok_or_else(|| plan_datafusion_err!("no partitioning found"))
    }

    pub(super) fn try_encode_partitioning(
        &self,
        partitioning: &Partitioning,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Vec<u8>> {
        let partitioning = serialize_partitioning(partitioning, self, proto_converter)?;
        try_encode_message(partitioning)
    }

    pub(super) fn try_decode_data_type(&self, buf: &[u8]) -> Result<DataType> {
        let arrow_type = try_decode_message::<gen_datafusion_common::ArrowType>(buf)?;
        Ok((&arrow_type).try_into()?)
    }

    pub(super) fn try_encode_data_type(&self, data_type: &DataType) -> Result<Vec<u8>> {
        try_encode_message::<gen_datafusion_common::ArrowType>(data_type.try_into()?)
    }

    pub(super) fn try_decode_scalar_value(&self, buf: &[u8]) -> Result<ScalarValue> {
        let value = try_decode_message::<gen_datafusion_common::ScalarValue>(buf)?;
        Ok((&value).try_into()?)
    }

    pub(super) fn try_encode_scalar_value(&self, value: &ScalarValue) -> Result<Vec<u8>> {
        try_encode_message::<gen_datafusion_common::ScalarValue>(value.try_into()?)
    }
}
