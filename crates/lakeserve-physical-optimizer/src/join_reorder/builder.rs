use std::collections::HashMap;
use std::sync::Arc;

use datafusion::common::NullEquality;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::{JoinType, Operator};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion_physical_expr::intervals::utils::check_support;
use datafusion_physical_expr::{AnalysisContext, analyze};
use log::trace;

use crate::join_reorder::JoinReorderOptions;
use crate::join_reorder::graph::{JoinEdge, QueryGraph, RelationNode, StableColumn};
use crate::join_reorder::join_set::JoinSet;

type PhysicalExprRef = Arc<dyn PhysicalExpr>;
type EquiPair = (StableColumn, StableColumn);
type PhysicalExprWithEquiPairs = (PhysicalExprRef, Vec<EquiPair>);
type GroupedPredicates = HashMap<(JoinSet, JoinSet), Vec<PhysicalExprWithEquiPairs>>;

/// Maps an output column from an ExecutionPlan back to a stable identifier.
/// The vector is indexed by the column index in the plan's output schema.
pub type ColumnMap = Vec<ColumnMapEntry>;

/// Represents how a column is derived.
#[derive(Debug, Clone)]
pub enum ColumnMapEntry {
    /// The column is a direct reference to a column from a base relation.
    Stable {
        relation_id: usize,
        column_index: usize,
    },
    /// The column is a derived expression (e.g., a + b, or a literal).
    /// We need to store the expression itself and its input context to reconstruct it later.
    Expression {
        expr: Arc<dyn PhysicalExpr>,
        /// This map describes the input schema for the expression `expr`.
        input_map: ColumnMap,
    },
}

/// Builder for constructing query graph from ExecutionPlan.
pub struct GraphBuilder {
    /// The query graph being built.
    graph: QueryGraph,
    /// Counter for assigning unique relation IDs.
    relation_counter: usize,
    /// Maps original PhysicalExprs (specifically Columns) to their stable IDs.
    /// This helps resolve join conditions that reference columns by their expression object.
    /// Key: A Column expression (which is hashable). Value: Stable ID.
    expr_to_stable_id: HashMap<Column, (usize, usize)>,
    options: JoinReorderOptions,
    /// The session's statistics registry, which estimates the filters of relations if set.
    statistics_registry: Option<StatisticsRegistry>,
}

impl GraphBuilder {
    pub fn new(options: JoinReorderOptions) -> Self {
        Self {
            graph: QueryGraph::new(),
            relation_counter: 0,
            expr_to_stable_id: HashMap::new(),
            options,
            statistics_registry: None,
        }
    }

    pub fn with_statistics_registry(mut self, registry: Option<StatisticsRegistry>) -> Self {
        self.statistics_registry = registry;
        self
    }

    /// Build query graph from the given execution plan.
    /// Returns None if the plan contains no reorderable joins.
    /// Returns (QueryGraph, ColumnMap) where ColumnMap represents the original plan's output
    /// columns.
    pub fn build(
        &mut self,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Option<(QueryGraph, ColumnMap)>> {
        trace!("Building query graph from execution plan");
        // Attempt to build a graph starting from this node.
        // visit_plan will return an error if the node is not part of a reorderable region.
        let result = self.visit_plan(plan);

        if let Ok(original_column_map) = result {
            self.add_implied_edges()?;
            // Reordering needs at least 2 relations.
            if self.graph.relation_count() >= 2 {
                Ok(Some((self.graph.clone(), original_column_map)))
            } else {
                Ok(None)
            }
        } else {
            // This node is not the start of a reorderable join chain.
            Ok(None)
        }
    }

    /// Adds an edge for each equality the join predicates imply without stating it: `a = b` and
    /// `b = c` imply `a = c`, as in Postgres's equivalence classes. Without the edge, relations
    /// equal on a key only through a third one can join only through it, which can hold a
    /// selective relation back until after the large joins. The region holds only inner joins, so
    /// the stated predicates still all apply, and an implied one only filters earlier what they
    /// filter anyway.
    fn add_implied_edges(&mut self) -> Result<()> {
        let mut classes: Vec<Vec<StableColumn>> = Vec::new();
        for edge in &self.graph.edges {
            if edge.null_equality != NullEquality::NullEqualsNothing {
                continue;
            }
            for (left, right) in &edge.equi_pairs {
                let class_of = |column: &StableColumn, classes: &[Vec<StableColumn>]| {
                    classes.iter().position(|class| class.contains(column))
                };
                match (class_of(left, &classes), class_of(right, &classes)) {
                    (Some(a), Some(b)) if a == b => {}
                    (Some(a), Some(b)) => {
                        let merged = classes.swap_remove(a.max(b));
                        classes[a.min(b)].extend(merged);
                    }
                    (Some(a), None) => classes[a].push(right.clone()),
                    (None, Some(b)) => classes[b].push(left.clone()),
                    (None, None) => classes.push(vec![left.clone(), right.clone()]),
                }
            }
        }
        for class in classes {
            // One column of each relation in the class, in relation order.
            let mut columns: Vec<&StableColumn> = Vec::new();
            for column in &class {
                if !columns.iter().any(|c| c.relation_id == column.relation_id) {
                    columns.push(column);
                }
            }
            columns.sort_by_key(|c| c.relation_id);
            for (i, left) in columns.iter().enumerate() {
                for right in &columns[i + 1..] {
                    let stated = self.graph.edges.iter().any(|edge| {
                        edge.equi_pairs.iter().any(|(a, b)| {
                            let relations = (a.relation_id, b.relation_id);
                            (relations == (left.relation_id, right.relation_id)
                                || relations == (right.relation_id, left.relation_id))
                                && class.contains(a)
                        })
                    });
                    if stated {
                        continue;
                    }
                    let column =
                        |c: &StableColumn| -> PhysicalExprRef { Arc::new(Column::new(&c.name, 0)) };
                    let filter: PhysicalExprRef =
                        Arc::new(BinaryExpr::new(column(left), Operator::Eq, column(right)));
                    trace!("JoinReorder: implied edge {} = {}", left.name, right.name);
                    self.graph.add_edge(JoinEdge::new(
                        JoinSet::new_singleton(left.relation_id)?,
                        JoinSet::new_singleton(right.relation_id)?,
                        filter,
                        JoinType::Inner,
                        vec![((*left).clone(), (*right).clone())],
                    ))?;
                }
            }
        }
        Ok(())
    }

    /// Recursively traverses the execution plan, building the query graph.
    /// Returns a map of the plan's output columns to our stable IDs.
    fn visit_plan(&mut self, plan: Arc<dyn ExecutionPlan>) -> Result<ColumnMap> {
        trace!("Visiting plan: {}", plan.name());

        // TODO: Extend to support `SortMergeJoinExec`.
        if let Some(join_plan) = plan.downcast_ref::<HashJoinExec>() {
            if join_plan.join_type() == &JoinType::Inner {
                trace!(
                    "Visiting hash join ({:?}): {}",
                    join_plan.join_type(),
                    join_plan.name()
                );
                return self.visit_hash_join(join_plan);
            }
            // Non-inner joins preserve null/row semantics through input orientation, so keep
            // them as reorder boundaries until their reorder correctness is revalidated.
            trace!(
                "Skipping non-inner join ({:?}): {}",
                join_plan.join_type(),
                join_plan.name()
            );
        }

        if let Some(proj_plan) = plan.downcast_ref::<ProjectionExec>() {
            trace!("Visiting projection: {}", proj_plan.name());
            // Only "see through" projections that are a pure column passthrough
            // (possibly pruning/reordering/renaming/duplicating columns).
            //
            // Projections that introduce computed expressions are treated as a boundary leaf:
            // seeing through them can lose the expression semantics and/or create join keys
            // we can't reconstruct from stable base columns.
            if self.is_trivial_projection(proj_plan) {
                if self.graph.relation_count() >= self.options.max_relations {
                    trace!(
                        "GraphBuilder: relation_count={} >= MAX_RELATIONS={}, treating ProjectionExec as boundary leaf",
                        self.graph.relation_count(),
                        self.options.max_relations
                    );
                    return self.visit_boundary_or_leaf(plan);
                }
                return self.visit_projection(proj_plan);
            }
            return self.visit_boundary_or_leaf(plan);
        }

        // Any other node is a leaf of the query graph: scans, non-inner joins, and aggregations
        // such as subqueries joined to tables, which the joins above may join in any order.
        // An aggregation above the joins is no region's: a leaf alone is not reordered.
        // Descent stops here.
        self.visit_boundary_or_leaf(plan)
    }

    /// Creates a `RelationNode` for a node at the boundary of the reorderable region, and stops
    /// further recursion.
    fn visit_boundary_or_leaf(&mut self, plan: Arc<dyn ExecutionPlan>) -> Result<ColumnMap> {
        // Boundary nodes are treated as single relations in the query graph.
        self.create_relation_node(plan)
    }

    fn visit_hash_join(&mut self, join_plan: &HashJoinExec) -> Result<ColumnMap> {
        // Recursively build the graph from both children.
        // This continues building the join chain or hits a boundary to create a RelationNode.
        let left_map = self.visit_plan(join_plan.left().clone())?;
        let right_map = self.visit_plan(join_plan.right().clone())?;

        // Build join predicates and add edges.
        //
        // Avoid creating a single hyperedge that unions unrelated binary predicates
        // (e.g. a join node with ON conditions that touch different base table pairs). Instead,
        // split AND-conjuncts by their base-relation dependencies and create one edge per group.

        // Collect conjunct predicates originating from join `on` conditions.
        // These are equi-join predicates by construction (HashJoin keys), and we require that
        // each side resolves to a single base StableColumn so we can reconstruct HashJoinExec.
        let mut conjuncts: Vec<PhysicalExprWithEquiPairs> = Vec::new();

        for (left_on, right_on) in join_plan.on() {
            let left_stable_col = self
                .resolve_to_single_stable_col(left_on, &left_map)?
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "JoinReorder: join key is not a simple column reference".to_string(),
                    )
                })?;
            let right_stable_col = self
                .resolve_to_single_stable_col(right_on, &right_map)?
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "JoinReorder: join key is not a simple column reference".to_string(),
                    )
                })?;

            // Represent the equality in stable-name form so downstream dependency analysis and
            // join-filter rewriting can work without relying on transient schema names.
            let l: PhysicalExprRef = Arc::new(Column::new(&left_stable_col.name, 0));
            let r: PhysicalExprRef = Arc::new(Column::new(&right_stable_col.name, 0));
            let eq = Arc::new(BinaryExpr::new(l, Operator::Eq, r)) as PhysicalExprRef;

            conjuncts.push((eq, vec![(left_stable_col, right_stable_col)]));
        }

        // Collect conjunct predicates from join filter (non-equi predicates / residuals).
        if let Some(join_filter) = join_plan.filter() {
            // Rewrite join filter to stable column names.
            let extra = self.rewrite_join_filter_to_stable(
                join_plan,
                join_filter.expression(),
                &left_map,
                &right_map,
            )?;

            for c in Self::decompose_conjuncts(&extra) {
                conjuncts.push((c, vec![]));
            }
        }

        // Group conjuncts by their base-relation dependency set and add one edge per group.
        //
        // This avoids generating hyperedges for join nodes where each conjunct is actually
        // a binary predicate between two base relations.
        let mut grouped: GroupedPredicates = HashMap::new();
        let left_relations = self.relations_in_map(&left_map)?;
        let right_relations = self.relations_in_map(&right_map)?;

        if join_plan.join_type() == &JoinType::Inner {
            for (pred, pairs) in conjuncts {
                let deps = self.relations_for_expr(&pred, &left_map, &right_map)?;

                // A predicate that depends on fewer than 2 base relations stays associated with
                // the full join node so it is not lost (it may be a single-side residual
                // predicate).
                let deps = if deps.cardinality() < 2 {
                    self.all_relations_in_maps(&left_map, &right_map)?
                } else {
                    deps
                };

                let mut left_endpoint = deps & left_relations;
                let mut right_endpoint = deps & right_relations;
                if left_endpoint.is_empty() || right_endpoint.is_empty() {
                    let fallback = self.all_relations_in_maps(&left_map, &right_map)?;
                    left_endpoint = fallback & left_relations;
                    right_endpoint = fallback & right_relations;
                }

                if left_endpoint.is_empty() || right_endpoint.is_empty() {
                    return Err(DataFusionError::Internal(
                        "JoinReorder: predicate did not reference both sides of join region"
                            .to_string(),
                    ));
                }

                grouped
                    .entry((left_endpoint, right_endpoint))
                    .or_default()
                    .push((pred, pairs));
            }
        } else {
            if conjuncts.is_empty() {
                return Err(DataFusionError::Internal(format!(
                    "JoinReorder: {:?} join without predicates is not supported",
                    join_plan.join_type()
                )));
            }
            grouped.insert((left_relations, right_relations), conjuncts);
        }

        // In an order that is the same each time the query is planned, so that its plan is.
        let mut grouped = grouped.into_iter().collect::<Vec<_>>();
        grouped.sort_unstable_by_key(|((left, right), _)| (left.bits(), right.bits()));
        for ((left_endpoint, right_endpoint), preds) in grouped {
            let (filter, equi_pairs) = Self::combine_predicates(preds)?;
            let mut edge = JoinEdge::new(
                left_endpoint,
                right_endpoint,
                filter,
                *join_plan.join_type(),
                equi_pairs,
            );
            edge.null_equality = join_plan.null_equality();
            self.graph.add_edge(edge)?;
        }

        // Build and return the output ColumnMap for current Join node.
        let mut output_map =
            Self::join_output_map_for_type(&left_map, &right_map, *join_plan.join_type())?;
        // A projection may be embedded into HashJoinExec; apply it so ColumnMap matches
        // the actual join output schema (reorder/drop columns).
        if let Some(projection) = join_plan.projection.as_ref() {
            let mut projected: ColumnMap = Vec::with_capacity(projection.len());
            for &idx in projection.iter() {
                projected.push(output_map.get(idx).cloned().ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "HashJoinExec projection index {} out of bounds (len {})",
                        idx,
                        output_map.len()
                    ))
                })?);
            }
            output_map = projected;
        }
        Ok(output_map)
    }

    fn join_output_map_for_type(
        left_map: &ColumnMap,
        right_map: &ColumnMap,
        join_type: JoinType,
    ) -> Result<ColumnMap> {
        let mut output = Vec::new();
        match join_type {
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                output.extend(left_map.iter().cloned());
                output.extend(right_map.iter().cloned());
            }
            JoinType::LeftSemi | JoinType::LeftAnti => {
                output.extend(left_map.iter().cloned());
            }
            JoinType::RightSemi | JoinType::RightAnti => {
                output.extend(right_map.iter().cloned());
            }
            JoinType::LeftMark | JoinType::RightMark => {
                return Err(DataFusionError::Internal(format!(
                    "JoinReorder: {:?} is not supported in non-inner join reorder",
                    join_type
                )));
            }
        }
        Ok(output)
    }

    fn decompose_conjuncts(expr: &Arc<dyn PhysicalExpr>) -> Vec<Arc<dyn PhysicalExpr>> {
        let mut result = Vec::new();
        if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
            match binary.op() {
                Operator::And => {
                    result.extend(Self::decompose_conjuncts(binary.left()));
                    result.extend(Self::decompose_conjuncts(binary.right()));
                }
                _ => result.push(Arc::clone(expr)),
            }
        } else {
            result.push(Arc::clone(expr));
        }
        result
    }

    /// Returns true if this projection is a pure column passthrough:
    /// - each output expression is a Column (aliases may differ)
    ///
    /// We allow pruning/reordering/duplication: join reordering will later recompute the
    /// minimal required columns for the chosen join tree, and re-apply projections during
    /// reconstruction.
    fn is_trivial_projection(&self, proj_plan: &ProjectionExec) -> bool {
        is_trivial_projection(proj_plan)
    }

    /// Return the set of base relations referenced by `expr`.
    ///
    /// The expression can refer to:
    /// - stable names ("R{rel}.C{col}") emitted by join-filter rewriting, or
    /// - Column indices into either `left_map` or `right_map` (for expressions that have not
    ///   been rewritten yet).
    fn relations_for_expr(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        left_map: &ColumnMap,
        right_map: &ColumnMap,
    ) -> Result<JoinSet> {
        let cols = collect_columns(expr);
        let mut bits: u64 = 0;

        for c in &cols {
            // Prefer parsing stable names if present.
            if let Some((rel, _cidx)) = StableColumn::parse_stable_name(c.name()) {
                bits |= 1u64 << rel;
                continue;
            }

            // Otherwise, fall back to column index mapping. The same expression can exist in
            // either the left or the right join input; if present in both, it's ambiguous.
            let l = left_map.get(c.index());
            let r = right_map.get(c.index());

            match (l, r) {
                (Some(entry), None) => self.add_relation_bits_from_entry(entry, &mut bits)?,
                (None, Some(entry)) => self.add_relation_bits_from_entry(entry, &mut bits)?,
                (Some(_), Some(_)) => {
                    return Err(DataFusionError::Internal(format!(
                        "JoinReorder: ambiguous column index {} found in both left and right maps while analyzing predicate dependencies",
                        c.index()
                    )));
                }
                (None, None) => {
                    return Err(DataFusionError::Internal(format!(
                        "JoinReorder: column index {} out of bounds for both left_map (len {}) and right_map (len {})",
                        c.index(),
                        left_map.len(),
                        right_map.len()
                    )));
                }
            }
        }

        Ok(JoinSet::from_bits(bits))
    }

    fn add_relation_bits_from_entry(&self, entry: &ColumnMapEntry, bits: &mut u64) -> Result<()> {
        match entry {
            ColumnMapEntry::Stable { relation_id, .. } => {
                *bits |= 1u64 << *relation_id;
                Ok(())
            }
            ColumnMapEntry::Expression { expr, input_map } => {
                // Conservative: if a predicate references a derived column, analyze its base
                // dependencies so we can still attach the predicate at the right time.
                self.add_relation_bits_from_expr(expr, input_map, bits)
            }
        }
    }

    fn add_relation_bits_from_expr(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        column_map: &ColumnMap,
        bits: &mut u64,
    ) -> Result<()> {
        let cols = collect_columns(expr);
        for c in &cols {
            if let Some((rel, _)) = StableColumn::parse_stable_name(c.name()) {
                *bits |= 1u64 << rel;
                continue;
            }

            let entry = column_map.get(c.index()).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "JoinReorder: expression column index {} out of bounds (len {}) while analyzing predicate dependencies",
                    c.index(),
                    column_map.len()
                ))
            })?;

            self.add_relation_bits_from_entry(entry, bits)?;
        }
        Ok(())
    }

    /// Return all base relations present in either column map.
    fn all_relations_in_maps(
        &self,
        left_map: &ColumnMap,
        right_map: &ColumnMap,
    ) -> Result<JoinSet> {
        Ok(self.relations_in_map(left_map)? | self.relations_in_map(right_map)?)
    }

    fn relations_in_map(&self, map: &ColumnMap) -> Result<JoinSet> {
        let mut bits: u64 = 0;
        for e in map {
            self.add_relation_bits_from_entry(e, &mut bits)?;
        }
        Ok(JoinSet::from_bits(bits))
    }

    fn combine_predicates(
        preds: Vec<PhysicalExprWithEquiPairs>,
    ) -> Result<(PhysicalExprRef, Vec<EquiPair>)> {
        if preds.is_empty() {
            return Err(DataFusionError::Internal(
                "JoinReorder: cannot combine empty predicate list".to_string(),
            ));
        }

        let mut filter = preds[0].0.clone();
        let mut equi_pairs: Vec<EquiPair> = Vec::new();
        equi_pairs.extend_from_slice(&preds[0].1);

        for (pred, pairs) in preds.into_iter().skip(1) {
            filter = Arc::new(BinaryExpr::new(filter, Operator::And, pred)) as PhysicalExprRef;
            equi_pairs.extend(pairs);
        }

        Ok((filter, equi_pairs))
    }

    /// Rewrite a HashJoin's JoinFilter expression so that any Column references are
    /// converted to stable names based on base relations: "R{relation_id}.C{column_index}".
    /// This avoids depending on transient projection aliases like "#37" and local indices.
    fn rewrite_join_filter_to_stable(
        &self,
        join_plan: &HashJoinExec,
        expr: &Arc<dyn PhysicalExpr>,
        left_map: &ColumnMap,
        right_map: &ColumnMap,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        if join_plan.filter().is_none() {
            return Ok(Arc::clone(expr));
        }

        let filter = join_plan.filter().ok_or_else(|| {
            DataFusionError::Internal(
                "Filter should exist when join_plan.filter() is not None".to_string(),
            )
        })?;
        let indices = filter.column_indices();

        let expr_arc = Arc::clone(expr);
        let transformed = expr_arc.transform(|node| {
            if let Some(col) = node.downcast_ref::<Column>() {
                let i = col.index();
                // Safeguard: if index out of bounds, return error
                if i >= indices.len() {
                    return Err(DataFusionError::Internal(
                        "Column index out of bounds in join filter rewrite".to_string(),
                    ));
                }
                let ci = &indices[i];
                // Determine which stable column this refers to
                let stable_entry_opt = match ci.side {
                    datafusion::common::JoinSide::Left => left_map.get(ci.index),
                    datafusion::common::JoinSide::Right => right_map.get(ci.index),
                    _ => None,
                };

                if let Some(ColumnMapEntry::Stable {
                    relation_id,
                    column_index,
                }) = stable_entry_opt.cloned()
                {
                    // Build the canonical stable name used by dependency analysis.
                    let stable_name = StableColumn::format_stable_name(relation_id, column_index);
                    // The reconstructor retargets the index to its compact schema.
                    let new_col = Column::new(&stable_name, 0);
                    return Ok(Transformed::yes(Arc::new(new_col) as Arc<dyn PhysicalExpr>));
                }
            }
            Ok(Transformed::no(node))
        })?;

        Ok(transformed.data)
    }

    fn visit_projection(&mut self, proj_plan: &ProjectionExec) -> Result<ColumnMap> {
        // Recursively visit child node
        let input_map = self.visit_plan(proj_plan.input().clone())?;

        // Build output ColumnMap for current projection node
        let mut output_map = Vec::with_capacity(proj_plan.expr().len());
        for proj_expr in proj_plan.expr() {
            let expr = &proj_expr.expr;
            // Try to parse expression directly as a single stable column
            if let Some(col) = expr.downcast_ref::<Column>() {
                // This is a simple column reference, like `SELECT a FROM ...`
                // `col.index()` is its index in the input Schema
                let entry = input_map.get(col.index()).cloned().ok_or_else(|| {
                    DataFusionError::Internal("Projection column index out of bounds".to_string())
                })?;
                output_map.push(entry);
            } else {
                // This is a complex expression, like `SELECT a + 1 FROM ...`
                // We cannot map it back to a single stable column, so save the entire expression
                // and its input context (input_map).
                output_map.push(ColumnMapEntry::Expression {
                    expr: expr.clone(),
                    input_map: input_map.clone(),
                });
            }
        }

        Ok(output_map)
    }

    fn create_relation_node(&mut self, plan: Arc<dyn ExecutionPlan>) -> Result<ColumnMap> {
        if self.graph.relation_count() >= self.options.max_relations {
            return Err(DataFusionError::Internal(format!(
                "JoinReorder: relation_count {} reached MAX_RELATIONS {}",
                self.graph.relation_count(),
                self.options.max_relations
            )));
        }

        let relation_id = self.relation_counter;
        self.relation_counter += 1;

        // Estimate initial cardinality and choose statistics for downstream estimation. A
        // grouped output is estimated with its projected columns and HAVING predicates. A
        // FilterExec is a boundary leaf whose statistics come from its pre-filter input, the
        // datasource's own (e.g. Parquet), with the filter's selectivity applied to the initial
        // cardinality.
        let mut input = &plan;
        loop {
            if let Some(projection) = input.downcast_ref::<ProjectionExec>() {
                input = projection.input();
            } else if let Some(filter) = input.downcast_ref::<FilterExec>() {
                input = filter.input();
            } else {
                break;
            }
        }
        let grouped = input.is::<datafusion::physical_plan::aggregates::AggregateExec>();
        let grouped_stats = self
            .statistics_registry
            .as_ref()
            .filter(|_| grouped)
            .map(|registry| {
                StatisticsContext::new_with_registry(registry.clone())
                    .compute_extended(plan.as_ref(), &StatisticsArgs::new())
            })
            .transpose()?;
        let (stats, initial_cardinality, base_cardinality) = if let Some(estimate) = grouped_stats
            && let Some(&rows) = estimate.base().num_rows.get_value()
        {
            let stats = estimate.base().clone();
            (stats, rows as f64, rows as f64)
        } else if plan.is::<FilterExec>() {
            // FilterExec stays the boundary leaf, but its statistics must not mix a post-filter
            // num_rows with a pre-filter distinct_count (and thus TDom): that mismatch can make
            // greedy join ordering prefer catastrophic NLJs. So this:
            // - read base (pre-filter) datasource statistics from beneath the filter chain, and
            // - estimate a selectivity factor for the filter predicate(s), and
            // - apply that selectivity to num_rows / total_byte_size (inexact) while preserving
            //   base column stats as a best-effort proxy for join planning.
            let (pre_filter_plan, selectivity) =
                self.peel_filter_chain_and_estimate_selectivity(plan.clone())?;
            let pre_stats = overall_statistics(pre_filter_plan.as_ref())?;
            let base = match pre_stats.num_rows {
                Precision::Exact(count) => count as f64,
                Precision::Inexact(count) => count as f64,
                Precision::Absent => 1000.0,
            };

            let mut adjusted = pre_stats.to_inexact();
            adjusted.num_rows = adjusted.num_rows.with_estimated_selectivity(selectivity);
            adjusted.total_byte_size = adjusted
                .total_byte_size
                .with_estimated_selectivity(selectivity);

            (adjusted, base * selectivity, base)
        } else if plan.is::<ProjectionExec>() {
            // Preserve ProjectionExec as a relation leaf, but prefer its input statistics
            // (ProjectionExec may not have accurate stats of its own).
            let mut cur = plan.clone();
            while let Some(p) = cur.downcast_ref::<ProjectionExec>() {
                cur = p.input().clone();
            }
            let stats = overall_statistics(cur.as_ref())?;
            let initial_cardinality = match stats.num_rows {
                Precision::Exact(count) => count as f64,
                Precision::Inexact(count) => count as f64,
                Precision::Absent => 1000.0, // Default estimation
            };
            (stats, initial_cardinality, initial_cardinality)
        } else {
            let stats = overall_statistics(plan.as_ref())?;
            let initial_cardinality = match stats.num_rows {
                Precision::Exact(count) => count as f64,
                Precision::Inexact(count) => count as f64,
                Precision::Absent => 1000.0, // Default estimation
            };
            (stats, initial_cardinality, initial_cardinality)
        };

        let relation_node = RelationNode::new(
            plan.clone(),
            relation_id,
            initial_cardinality,
            base_cardinality,
            stats,
        );
        self.graph.add_relation(relation_node);

        // Create stable IDs for all output columns of this new relation and build ColumnMap
        let mut output_map = Vec::with_capacity(plan.schema().fields().len());
        for i in 0..plan.schema().fields().len() {
            let entry = ColumnMapEntry::Stable {
                relation_id,
                column_index: i,
            };
            output_map.push(entry);

            // Update expr_to_stable_id mapping for subsequent join condition resolution
            let col_expr = Column::new(plan.schema().field(i).name(), i);
            self.expr_to_stable_id.insert(col_expr, (relation_id, i));
        }

        Ok(output_map)
    }

    /// If `plan` is a FilterExec (possibly a chain of stacked FilterExecs), returns:
    /// - the first non-Filter child plan (the "pre-filter" plan), and
    /// - a multiplicative selectivity factor: the statistics registry's estimate if the builder
    ///   has one, and else estimated from filter predicates.
    ///
    /// This is used to keep base datasource statistics (e.g., Parquet) while still
    /// penalizing cardinality for table/subplan filters.
    fn peel_filter_chain_and_estimate_selectivity(
        &self,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<(Arc<dyn ExecutionPlan>, f64)> {
        if let Some(registry) = &self.statistics_registry {
            let mut input = Arc::clone(&plan);
            while let Some(filter) = input.downcast_ref::<FilterExec>() {
                input = Arc::clone(filter.input());
            }
            let rows = |plan: &Arc<dyn ExecutionPlan>| -> Result<Option<usize>> {
                let statistics = StatisticsContext::new_with_registry(registry.clone())
                    .compute_extended(plan.as_ref(), &StatisticsArgs::new())?;
                Ok(statistics.base().num_rows.get_value().copied())
            };
            if let (Some(filtered), Some(rows)) = (rows(&plan)?, rows(&input)?)
                && rows > 0
            {
                return Ok((input, (filtered as f64 / rows as f64).clamp(0.0, 1.0)));
            }
        }

        let mut cur = plan;
        let mut selectivity: f64 = 1.0;

        while let Some(filter) = cur.downcast_ref::<FilterExec>() {
            let input = filter.input().clone();
            let input_stats = overall_statistics(input.as_ref())?;
            let input_schema = input.schema();

            let sel = self.estimate_filter_selectivity(
                filter.predicate(),
                &input_schema,
                &input_stats,
                filter.default_selectivity(),
            );
            selectivity *= sel;
            cur = input;
        }

        Ok((cur, selectivity.clamp(0.0, 1.0)))
    }

    /// Estimate selectivity for a Filter predicate using DataFusion's interval analysis when
    /// possible, falling back to FilterExec's default selectivity otherwise.
    fn estimate_filter_selectivity(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        schema: &datafusion::arrow::datatypes::SchemaRef,
        input_stats: &datafusion::common::Statistics,
        default_selectivity: u8,
    ) -> f64 {
        // Default: `FilterExec.default_selectivity` is expressed as percent [0, 100].
        //
        // In practice this can be configured to 100 (no reduction), which is too optimistic
        // for join ordering when the predicate is selective but cannot be analyzed.
        // Cap our fallback to a conservative upper bound.
        let configured = (default_selectivity as f64 / 100.0).clamp(0.0, 1.0);
        // If configured to 100% ("no filtering"), use a conservative fallback when we can't
        // estimate from stats to avoid catastrophic join orderings.
        let fallback = if configured >= 0.999 { 0.2 } else { configured };

        // First try a small set of cheap, deterministic heuristics that work well for common
        // predicates (e.g. col = literal, range filters, conjunctions).
        if let Some(sel) = Self::estimate_selectivity_from_stats(predicate, schema, input_stats) {
            return sel.clamp(0.0, 1.0);
        }

        if !check_support(predicate, schema) {
            return fallback;
        }

        // Best effort: analyze predicate to derive a selectivity from column statistics.
        let Ok(input_ctx) =
            AnalysisContext::try_from_statistics(schema, &input_stats.column_statistics)
        else {
            return fallback;
        };

        let Ok(ctx) = analyze(predicate, input_ctx, schema) else {
            return fallback;
        };

        ctx.selectivity.unwrap_or(fallback).clamp(0.0, 1.0)
    }

    fn estimate_selectivity_from_stats(
        expr: &Arc<dyn PhysicalExpr>,
        schema: &datafusion::arrow::datatypes::SchemaRef,
        input_stats: &datafusion::common::Statistics,
    ) -> Option<f64> {
        let bin = expr.downcast_ref::<BinaryExpr>()?;
        match bin.op() {
            Operator::And => {
                let l = Self::estimate_selectivity_from_stats(bin.left(), schema, input_stats)?;
                let r = Self::estimate_selectivity_from_stats(bin.right(), schema, input_stats)?;
                Some((l * r).clamp(0.0, 1.0))
            }
            Operator::Or => {
                let l = Self::estimate_selectivity_from_stats(bin.left(), schema, input_stats)?;
                let r = Self::estimate_selectivity_from_stats(bin.right(), schema, input_stats)?;
                // Independence assumption: P(A ∪ B) = P(A) + P(B) - P(A)P(B).
                // This can misestimate correlated predicates (e.g. `x > 10 OR x > 5`), but is
                // still a reasonable fallback when we do not have correlation statistics.
                Some((l + r - l * r).clamp(0.0, 1.0))
            }
            Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => {
                Self::estimate_binary_selectivity_from_stats(bin, schema, input_stats)
            }
            _ => None,
        }
    }

    fn estimate_binary_selectivity_from_stats(
        bin: &BinaryExpr,
        schema: &datafusion::arrow::datatypes::SchemaRef,
        input_stats: &datafusion::common::Statistics,
    ) -> Option<f64> {
        use datafusion::common::ScalarValue;
        use datafusion::physical_expr::expressions::Literal;

        // Normalize into (Column, Literal) if possible.
        let (col, lit) = if let (Some(c), Some(l)) = (
            bin.left().downcast_ref::<Column>(),
            bin.right().downcast_ref::<Literal>(),
        ) {
            (c, l)
        } else if let (Some(l), Some(c)) = (
            bin.left().downcast_ref::<Literal>(),
            bin.right().downcast_ref::<Column>(),
        ) {
            // Flip operator direction if needed.
            // For Eq it's symmetric; for inequalities we can invert.
            let flipped_op = match bin.op() {
                Operator::Lt => Operator::Gt,
                Operator::LtEq => Operator::GtEq,
                Operator::Gt => Operator::Lt,
                Operator::GtEq => Operator::LtEq,
                Operator::Eq => Operator::Eq,
                _ => return None,
            };
            let tmp = BinaryExpr::new(
                Arc::new(Column::new(c.name(), c.index())),
                flipped_op,
                Arc::new(Literal::new(l.value().clone())),
            );
            return Self::estimate_binary_selectivity_from_stats(&tmp, schema, input_stats);
        } else {
            return None;
        };

        let col_idx = schema.index_of(col.name()).ok()?;
        let stats = input_stats.column_statistics.get(col_idx)?;

        // Prefer distinct_count for equality predicates.
        if bin.op() == &Operator::Eq {
            let ndv = match stats.distinct_count {
                Precision::Exact(v) => v as f64,
                Precision::Inexact(v) => v as f64,
                Precision::Absent => 0.0,
            };
            if ndv.is_finite() && ndv > 0.0 {
                return Some((1.0 / ndv).clamp(0.0, 1.0));
            }
        }

        // Best-effort range reasoning from min/max for numeric scalars.
        let (min, max) = match (&stats.min_value, &stats.max_value) {
            (Precision::Exact(min), Precision::Exact(max))
            | (Precision::Inexact(min), Precision::Inexact(max))
            | (Precision::Exact(min), Precision::Inexact(max))
            | (Precision::Inexact(min), Precision::Exact(max)) => (min, max),
            _ => return None,
        };

        // Only implement a small int range model.
        let (min, max, v) = match (min, max, lit.value()) {
            (
                ScalarValue::Int32(Some(min)),
                ScalarValue::Int32(Some(max)),
                ScalarValue::Int32(Some(v)),
            ) => (*min as f64, *max as f64, *v as f64),
            (
                ScalarValue::Int64(Some(min)),
                ScalarValue::Int64(Some(max)),
                ScalarValue::Int64(Some(v)),
            ) => (*min as f64, *max as f64, *v as f64),
            (
                ScalarValue::UInt32(Some(min)),
                ScalarValue::UInt32(Some(max)),
                ScalarValue::UInt32(Some(v)),
            ) => (*min as f64, *max as f64, *v as f64),
            (
                ScalarValue::UInt64(Some(min)),
                ScalarValue::UInt64(Some(max)),
                ScalarValue::UInt64(Some(v)),
            ) => (*min as f64, *max as f64, *v as f64),
            _ => return None,
        };

        if !(min.is_finite() && max.is_finite() && v.is_finite()) || max < min {
            return None;
        }

        let width = (max - min + 1.0).max(1.0);
        let frac = match bin.op() {
            Operator::Eq => {
                if v < min || v > max {
                    0.0
                } else {
                    1.0 / width
                }
            }
            Operator::Lt => ((v - min) / width).clamp(0.0, 1.0),
            Operator::LtEq => (((v - min) + 1.0) / width).clamp(0.0, 1.0),
            Operator::Gt => ((max - v) / width).clamp(0.0, 1.0),
            Operator::GtEq => (((max - v) + 1.0) / width).clamp(0.0, 1.0),
            _ => return None,
        };

        Some(frac.clamp(0.0, 1.0))
    }

    /// Resolves an expression to a single StableColumn, or `None` if it is not a simple column
    /// reference.
    fn resolve_to_single_stable_col(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        column_map: &ColumnMap,
    ) -> Result<Option<StableColumn>> {
        if let Some(col) = expr.downcast_ref::<Column>() {
            // This is a direct column reference
            if let Some(entry) = column_map.get(col.index()) {
                match entry {
                    ColumnMapEntry::Stable {
                        relation_id,
                        column_index,
                    } => {
                        return Ok(Some(StableColumn {
                            relation_id: *relation_id,
                            column_index: *column_index,
                            // A stable, parseable name that uniquely identifies the base column.
                            name: format!("R{}.C{}", relation_id, column_index),
                        }));
                    }
                    ColumnMapEntry::Expression { .. } => {
                        // This column comes from a complex expression
                        return Ok(None);
                    }
                }
            }
        }
        // For complex expressions, return None
        Ok(None)
    }
}

fn overall_statistics(plan: &dyn ExecutionPlan) -> Result<datafusion::common::Statistics> {
    let stats = StatisticsContext::new().compute(plan, &StatisticsArgs::new())?;
    Ok(Arc::unwrap_or_clone(stats))
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new(JoinReorderOptions::default())
    }
}

/// Whether `proj_plan` only passes columns of its input through (pruned, reordered, renamed or
/// repeated): the projections a query graph sees through.
pub(crate) fn is_trivial_projection(proj_plan: &ProjectionExec) -> bool {
    let input_len = proj_plan.input().schema().fields().len();
    let exprs = proj_plan.expr();
    !exprs.is_empty()
        && exprs.iter().all(|p| {
            p.expr
                .downcast_ref::<Column>()
                .is_some_and(|c| c.index() < input_len)
        })
}

#[cfg(test)]
mod tests;
