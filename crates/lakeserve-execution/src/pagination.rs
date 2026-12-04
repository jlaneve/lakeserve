//! Pages of the ordered rows of a query, cut from windows of them that later pages take.
//!
//! An application that pages through the rows of a query asks for one page at a time, as
//! `ORDER BY score DESC LIMIT 25 OFFSET 50` with a growing offset. Each page is a plan of its
//! own, which sorts all of the input to return a few rows, and none keeps what the next could
//! take: their limits differ. In a session that sets `lakeserve.reuse.pagination_window` to
//! `n`, [`paginate`] cuts each page from the window of `n` rows that holds it, aligned at a
//! multiple of `n`: the page at offset `m` from the rows `n * (m / n)` to the `n` after
//! them. The pages of a window share its plan, whose rows are kept as a part
//! ([`ReuseRowsExec`]): the first of them sorts, and the others take the window and cut their
//! rows from it. What the window sorts is the rows under the nodes that arrange those of the
//! plan, which [`reuse_subplans`](crate::reuse_rows::reuse_subplans) keeps as a part of their
//! own where they are work to compute: a page in the other direction sorts them again, and
//! computes nothing under them.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::TreeNode;
use datafusion::config::ConfigOptions;
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};

use crate::group_limit::GroupLimitExec;
use crate::options::LakeserveOptions;
use crate::reuse_rows::{ReuseRowsExec, arranges, cuts, recompute};
use crate::row_fetch::RowFetchExec;

/// `plan`, which this process is about to run all of, with the page of rows that it returns
/// cut from the window of rows that holds it, if a session with `options` pages so and the
/// page lies in one window. The rows of the window are kept as a part, which the plans of the
/// other pages of the window take.
///
/// The page is the rows `[m, m + n)` of those that the first node under the nodes that only
/// arrange the rows of the plan reads, which cuts them (`LIMIT n OFFSET m`), in the order that
/// it reads them. Each node under it that cuts the first `m + n` rows of its input, down to
/// the sort that orders them, takes the first rows of its input in that order: a top-N those
/// that no other row sorts before, a merge of sorted partitions or a gather the first that it
/// reads, a limit of each partition or a scan the first of each. In the window each of them
/// cuts the first `w + N` rows instead, and the window returns the rows `[w, w + N)`, so that
/// it holds the rows `[w, w + N)` of one order `T` of the rows of the plan that the query
/// allows: one consistent with the sort, which breaks ties as the run that computed the window
/// did, or with no `ORDER BY` any order, as a limit without order may return any rows. A page
/// lies in its window (`w <= m` and `m + n <= w + N`), so that the rows `[m - w, m - w + n)`
/// of the window are the rows `[m, m + n)` of `T`: a page that the query allows.
///
/// Two pages taken from one window that was kept are rows of the same order `T`: they hold no
/// row twice and skip none between them, in either order of the sort and with any NULLs, as
/// two pages of one result would. Pages of two windows, or of one window computed again after
/// it was evicted or because its rows were more than a part may keep, come from two runs,
/// which may break ties apart: each is a page that the query allows, and rows that sort alike
/// across the boundary of the two may be repeated or skipped, as they may by pages computed
/// each by itself. The window is one of several valid results, kept only by the process that
/// runs all of the plan, as the only copy of it in its query: on a cluster the coordinator,
/// which cuts it above the stages that the workers run.
///
/// A plan is left as it is if the page has no limit, is more than a window or straddles two
/// (then its own rows are kept, as those of any query), if a node under it cuts other rows
/// before the sort, if an aggregation under it admits the groups of the page only, or if the
/// planner reads it with late materialization, as it reads a first page of few rows: such a
/// page costs what it costs without windows, and the first page after it builds the window.
pub fn paginate(
    plan: Arc<dyn ExecutionPlan>,
    options: &ConfigOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    let reuse = &LakeserveOptions::of(options)?.reuse;
    let window = reuse.pagination_window;
    if !reuse.enabled || !reuse.subplans || window == 0 {
        return Ok(plan);
    }
    Ok(paged(&plan, window)?.unwrap_or(plan))
}

/// `node`, at the top of a plan, with the first node that cuts its rows, under those that only
/// arrange them, cutting them from a window of `window` rows, if it can be: a limit, an order or
/// a gather that returns the first rows, or a scan that reads the first rows of its files.
fn paged(node: &Arc<dyn ExecutionPlan>, window: usize) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if !cuts(node) {
        let children = node.children();
        let ([input], true) = (children.as_slice(), arranges(node)) else {
            return Ok(None);
        };
        return match paged(input, window)? {
            Some(input) => Ok(Some(
                Arc::clone(node).replace_children(vec![input], recompute())?,
            )),
            None => Ok(None),
        };
    }
    // The rows that the page is cut from: those under a limit, or those of the node that cuts
    // the first of them.
    let (skip, rows) = match node.downcast_ref::<GlobalLimitExec>() {
        Some(limit) => (limit.skip(), limit.input()),
        None => (0, node),
    };
    let Some(fetch) = node.fetch() else {
        return Ok(None);
    };
    let start = skip / window * window;
    let (Some(end), Some(last)) = (start.checked_add(window), skip.checked_add(fetch)) else {
        return Ok(None);
    };
    if last > end || rows.output_partitioning().partition_count() != 1 {
        return Ok(None);
    }
    let Some(rows) = widened(rows, last, end)? else {
        return Ok(None);
    };
    // Both limits keep the order of the rows they cut, which is that of the window: the same
    // for every page of it, whether or not the page has an offset.
    let cut = GlobalLimitExec::new(rows, start, Some(window));
    let kept = Arc::new(ReuseRowsExec::window(Arc::new(cut)));
    let page = GlobalLimitExec::new(kept, skip - start, Some(fetch));
    Ok(Some(Arc::new(page)))
}

/// `node` with each node, from it down to the sort that orders the rows, that cuts the first
/// `from` of its rows cutting the first `to` instead; `None` if one cuts another number of
/// them or none can be widened, if the rows are read with late materialization
/// ([`RowFetchExec`]), or if an aggregation under them admits the groups of `from` rows only,
/// as one that [`GroupLimitExec`] feeds does.
fn widened(
    node: &Arc<dyn ExecutionPlan>,
    from: usize,
    to: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let node = match node.fetch() {
        None => Arc::clone(node),
        Some(fetch) if fetch == from => match fetching(node, to) {
            Some(node) => node,
            None => return Ok(None),
        },
        Some(_) => return Ok(None),
    };
    if node
        .downcast_ref::<GlobalLimitExec>()
        .is_some_and(|limit| limit.skip() > 0)
    {
        return Ok(None);
    }
    // A page of few rows whose top-N sorts the columns it orders by and fetches the others for
    // the rows it keeps (late materialization) runs as planned: a window would fetch them for
    // many more rows, and would be another plan than the window of the later pages, which the
    // planner reads whole. The first page after it builds the window that they take.
    if node.is::<RowFetchExec>() {
        return Ok(None);
    }
    // A sort reads all of its input, and a node that computes its rows all of its own.
    let children = node.children();
    let passes = !node.is::<SortExec>() && arranges(&node);
    let ([input], true) = (children.as_slice(), passes) else {
        let admits = node.exists(|node| Ok(node.is::<GroupLimitExec>()))?;
        return Ok((!admits).then_some(node));
    };
    match widened(input, from, to)? {
        Some(input) => Ok(Some(
            Arc::clone(&node).replace_children(vec![input], recompute())?,
        )),
        None => Ok(None),
    }
}

/// `node`, which cuts the first rows of its input, cutting the first `fetch` instead.
fn fetching(node: &Arc<dyn ExecutionPlan>, fetch: usize) -> Option<Arc<dyn ExecutionPlan>> {
    if let Some(limit) = node.downcast_ref::<LocalLimitExec>() {
        return Some(Arc::new(LocalLimitExec::new(
            Arc::clone(limit.input()),
            fetch,
        )));
    }
    if let Some(limit) = node.downcast_ref::<GlobalLimitExec>() {
        return Some(Arc::new(GlobalLimitExec::new(
            Arc::clone(limit.input()),
            limit.skip(),
            Some(fetch),
        )));
    }
    node.with_fetch(Some(fetch))
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::compute::SortOptions;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;

    use super::*;
    use crate::options::default_session_options;
    use crate::test_source::{Source, schema};

    /// The options of a session that reuses rows, with `set` set.
    fn options(set: &[(&str, &str)]) -> ConfigOptions {
        let mut options = default_session_options();
        options.set("lakeserve.reuse.enabled", "true").unwrap();
        options.set("lakeserve.reuse.subplans", "true").unwrap();
        for (key, value) in set {
            options.set(key, value).unwrap();
        }
        options
    }

    const WINDOW: [(&str, &str); 1] = [("lakeserve.reuse.pagination_window", "25")];

    /// Rows in two partitions.
    fn source() -> Arc<dyn ExecutionPlan> {
        Arc::new(Source::new(Some(1), &[&[&[1, 2]], &[&[3]]]))
    }

    /// The `fetch` rows after the first `skip` of the descending order of the [`source`], as
    /// limit pushdown plans them: a top-N of each partition, and a merge of the first.
    fn ordered(skip: usize, fetch: usize) -> Arc<dyn ExecutionPlan> {
        let v = col("v", &schema()).unwrap();
        let order = LexOrdering::new([PhysicalSortExpr::new(v, SortOptions::new(true, true))]);
        let order = order.unwrap();
        let first = Some(skip + fetch);
        let sorted = SortExec::new(order.clone(), source())
            .with_fetch(first)
            .with_preserve_partitioning(true);
        let merged = SortPreservingMergeExec::new(order, Arc::new(sorted)).with_fetch(first);
        match skip {
            0 => Arc::new(merged),
            _ => Arc::new(GlobalLimitExec::new(Arc::new(merged), skip, Some(fetch))),
        }
    }

    /// The `fetch` rows after the first `skip` of rows in no order, with the rows that `input`
    /// returns of each partition and of all cut to the first `skip + fetch`.
    fn unordered(
        skip: usize,
        fetch: usize,
        input: Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        let each = Arc::new(LocalLimitExec::new(input, skip + fetch));
        let gathered = CoalescePartitionsExec::new(each).with_fetch(Some(skip + fetch));
        Arc::new(GlobalLimitExec::new(Arc::new(gathered), skip, Some(fetch)))
    }

    fn lines(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        plan.lines().map(|line| line.trim().to_string()).collect()
    }

    /// The page that `plan` cuts, and the plan of the window that it cuts it from.
    fn cut(plan: &Arc<dyn ExecutionPlan>) -> (String, Vec<String>) {
        let lines = lines(plan);
        assert_eq!(lines[1], "ReuseRowsExec: window", "{lines:?}");
        (lines[0].clone(), lines[2..].to_vec())
    }

    #[test]
    fn the_pages_of_a_window_are_cut_from_one_plan() {
        let options = options(&WINDOW);
        let window = |skip, fetch| cut(&paginate(ordered(skip, fetch), &options).unwrap());
        let (page, first) = window(0, 10);
        assert_eq!(page, "GlobalLimitExec: skip=0, fetch=10");
        assert_eq!(
            first[..3],
            [
                "GlobalLimitExec: skip=0, fetch=25",
                "SortPreservingMergeExec: [v@0 DESC], fetch=25",
                "SortExec: TopK(fetch=25), expr=[v@0 DESC], preserve_partitioning=[true]",
            ]
        );
        // Pages with an offset and without, of any size, that lie in the window.
        for (skip, fetch, page) in [(10, 10, "skip=10, fetch=10"), (20, 5, "skip=20, fetch=5")] {
            assert_eq!(
                window(skip, fetch),
                (format!("GlobalLimitExec: {page}"), first.clone())
            );
        }
        // A page of the next window cuts it from the rows after the first window.
        let (page, next) = window(30, 10);
        assert_eq!(page, "GlobalLimitExec: skip=5, fetch=10");
        assert_eq!(
            next[..3],
            [
                "GlobalLimitExec: skip=25, fetch=25",
                "SortPreservingMergeExec: [v@0 DESC], fetch=50",
                "SortExec: TopK(fetch=50), expr=[v@0 DESC], preserve_partitioning=[true]",
            ]
        );
    }

    #[test]
    fn a_page_in_no_order_is_cut_from_the_first_rows_of_each_partition() {
        let plan = paginate(unordered(30, 10, source()), &options(&WINDOW)).unwrap();
        let (page, window) = cut(&plan);
        assert_eq!(page, "GlobalLimitExec: skip=5, fetch=10");
        assert_eq!(
            window[..3],
            [
                "GlobalLimitExec: skip=25, fetch=25",
                "CoalescePartitionsExec: fetch=50",
                "LocalLimitExec: fetch=50",
            ]
        );
    }

    #[test]
    fn a_page_that_no_window_holds_alone_is_left_as_it_is() {
        let options = options(&WINDOW);
        let offset_only = Arc::new(GlobalLimitExec::new(source(), 10, None)) as _;
        let groups = || vec![col("v", &schema()).unwrap()];
        let admitted = GroupLimitExec::new(source(), groups(), 40).unwrap();
        let by = PhysicalGroupBy::new_single(vec![(groups().remove(0), "v".into())]);
        let aggregate = AggregateExec::try_new(
            AggregateMode::Single,
            by,
            vec![],
            vec![],
            Arc::new(admitted),
            schema(),
        );
        for plan in [
            // Straddles two windows, or is more than one.
            ordered(20, 10),
            ordered(0, 26),
            offset_only,
            // Rows cut to other than the first of the page before the order.
            unordered(30, 10, Arc::new(LocalLimitExec::new(source(), 5))),
            // The groups of the page only, which the rows of a window would not have.
            unordered(30, 10, Arc::new(aggregate.unwrap())),
        ] {
            let paged = paginate(Arc::clone(&plan), &options).unwrap();
            assert!(Arc::ptr_eq(&paged, &plan), "{:?}", lines(&paged));
        }
    }

    #[test]
    fn a_session_pages_only_if_it_keeps_the_rows_of_parts_in_windows() {
        for set in [
            &[("lakeserve.reuse.pagination_window", "0")][..],
            &[WINDOW[0], ("lakeserve.reuse.enabled", "false")],
            &[WINDOW[0], ("lakeserve.reuse.subplans", "false")],
        ] {
            let plan = ordered(10, 10);
            let paged = paginate(Arc::clone(&plan), &options(set)).unwrap();
            assert!(Arc::ptr_eq(&paged, &plan), "{set:?}");
        }
    }
}
