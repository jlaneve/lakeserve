//! Running a query once more when it lost a worker or ran out of memory before any of its output
//! was passed on.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_expr::expressions::{DynamicFilterPhysicalExpr, lit};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use futures::future::BoxFuture;
use lakeserve_common_datafusion::error::UnavailableError;

/// How long a query that lost a worker waits for the membership to drop it before it runs again;
/// a silent worker leaves only at the heartbeat timeout, and the rerun avoids it anyway.
pub(super) const RERUN_MEMBERSHIP_WAIT: Duration = Duration::from_secs(4);

/// The failures after which a query runs once more, if none of its output was passed on.
#[derive(Debug, Clone, Copy)]
pub(super) enum Rerun {
    /// A lost worker: a query whose client has seen nothing can start over on the others.
    WorkerLost,
    /// Out of memory: the second run starts once the background queries running then finish.
    OutOfMemory,
}

impl Rerun {
    fn applies(self, error: &DataFusionError) -> bool {
        match self {
            Rerun::WorkerLost => UnavailableError::caused(error),
            Rerun::OutOfMemory => ran_out_of_memory(error),
        }
    }

    /// The error of a query that has passed on output.
    fn after_output(self, error: DataFusionError) -> DataFusionError {
        match self {
            Rerun::WorkerLost => final_error(error),
            Rerun::OutOfMemory => error,
        }
    }
}

/// `plan` for another run, rid of what its first run left behind: the state of its operators, and
/// the expressions of its dynamic filters. A hash join's filter can hold its build side's hash
/// table, and the plan's scans keep the filter while the join it produced, reset, starts without
/// one: the second run would hold the tables of the first until the query ends.
pub(super) fn reset_for_rerun(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    plan.apply(|node| {
        for expr in node.dynamic_expressions_produced() {
            if let Some(filter) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
                filter.update(lit(true))?;
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    reset_plan_states(plan)
}

/// Runs the query once more when it fails as `when` applies before any of its output was passed
/// on; `rerun` gets the error, to fail with if it cannot run.
pub(super) fn rerun_once<F>(
    first: SendableRecordBatchStream,
    when: Rerun,
    rerun: F,
) -> SendableRecordBatchStream
where
    F: FnOnce(DataFusionError) -> BoxFuture<'static, Result<SendableRecordBatchStream>>
        + Send
        + 'static,
{
    let schema = first.schema();
    let state = (Some(first), Some(rerun), false);
    let stream = futures::stream::unfold(
        state,
        move |(mut stream, mut rerun, mut emitted)| async move {
            loop {
                match stream.as_mut()?.next().await {
                    Some(Ok(batch)) => {
                        emitted = true;
                        return Some((Ok(batch), (stream, rerun, emitted)));
                    }
                    Some(Err(e)) if !emitted && when.applies(&e) => {
                        let Some(rerun) = rerun.take() else {
                            return Some((Err(e), (None, None, emitted)));
                        };
                        log::warn!("running a query again ({when:?}): {e}");
                        // Stop the first run, and return its memory, before the second starts.
                        drop(stream.take());
                        match rerun(e).await {
                            Ok(second) => stream = Some(second),
                            Err(e) => return Some((Err(e), (None, None, emitted))),
                        }
                    }
                    Some(Err(e)) if emitted => {
                        return Some((Err(when.after_output(e)), (None, None, emitted)));
                    }
                    Some(Err(e)) => return Some((Err(e), (None, None, emitted))),
                    None => {
                        drop_in_background((stream, rerun));
                        return None;
                    }
                }
            }
        },
    );
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

/// Drops `value` on a blocking thread when there is a runtime to spawn it on. The plan of a scan of
/// thousands of files, with its files' statistics and metrics, is slow to drop: a finished query's
/// stream hands it off so that the client sees the end of the output first.
fn drop_in_background<T: Send + 'static>(value: T) {
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) => drop(runtime.spawn_blocking(move || drop(value))),
        Err(_) => drop(value),
    }
}

/// Whether a query failed for want of memory, here or on a worker.
fn ran_out_of_memory(error: &DataFusionError) -> bool {
    matches!(error.find_root(), DataFusionError::ResourcesExhausted(_))
}

/// `stream`, with `hold` kept until it ends or is dropped.
pub(super) fn held_while<T: Send + 'static>(
    stream: SendableRecordBatchStream,
    hold: T,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let stream = stream.map(move |batch| {
        let _ = &hold;
        batch
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

/// `stream`, failing with an error that clients retry once none of its plan's operators has
/// returned a batch, as `progress` counts them, for `timeout`: a query that runs again holds
/// memory and runs alone, and must not hold them while it waits on nothing. As is without
/// `progress` or with a zero `timeout`.
pub(super) fn fail_when_stalled(
    stream: SendableRecordBatchStream,
    progress: Option<Arc<AtomicU64>>,
    timeout: Duration,
) -> SendableRecordBatchStream {
    let Some(progress) = progress.filter(|_| !timeout.is_zero()) else {
        return stream;
    };
    let schema = stream.schema();
    // How often an idle stream checks the count.
    let check = (timeout / 10).max(Duration::from_secs(1));
    let state = Some((stream, 0, tokio::time::Instant::now()));
    let stream = futures::stream::unfold(state, move |state| {
        let progress = Arc::clone(&progress);
        async move {
            let (mut stream, mut seen, mut since) = state?;
            loop {
                tokio::select! {
                    batch = stream.next() => return Some((batch?, Some((stream, seen, since)))),
                    () = tokio::time::sleep(check) => {
                        let count = progress.load(Ordering::Relaxed);
                        if count != seen {
                            (seen, since) = (count, tokio::time::Instant::now());
                        } else if since.elapsed() >= timeout {
                            let error = UnavailableError::new(format!(
                                "the query made no progress for {}s after running again for want \
                                 of memory; retry later",
                                timeout.as_secs()
                            ));
                            return Some((Err(DataFusionError::External(Box::new(error))), None));
                        }
                    }
                }
            }
        }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

/// The error of a query that must not run again because the client has seen some of its output
/// or it may have had effects: a lost worker fails it as an ordinary error, not one to retry.
pub(super) fn final_error(error: DataFusionError) -> DataFusionError {
    if UnavailableError::caused(&error) {
        DataFusionError::Execution(error.to_string())
    } else {
        error
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Int32Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{JoinType, NullEquality};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::PhysicalExprRef;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};

    use super::*;

    #[test]
    #[expect(deprecated)]
    fn a_rerun_lets_go_of_the_dynamic_filters_of_the_first_run() {
        let side = |name: &str| {
            let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int32, false)]));
            MemorySourceConfig::try_new_exec(&[vec![]], schema, None).unwrap()
        };
        let probe_key: PhysicalExprRef = Arc::new(Column::new("r", 0));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&probe_key)],
            lit(true),
        ));
        // What the first run's build published, which the probe side's scan would keep.
        filter.update(lit(false)).unwrap();
        let join = HashJoinExec::try_new(
            side("l"),
            side("r"),
            vec![(Arc::new(Column::new("l", 0)) as _, probe_key)],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap()
        .with_dynamic_filter_expr(Arc::clone(&filter))
        .unwrap();
        let plan = reset_for_rerun(Arc::new(join)).unwrap();
        assert_eq!(filter.current().unwrap().to_string(), "true");
        // The reset join keeps its filter, reset as DataFusion resets a join's state: the
        // rerun's build fills it again.
        let produced = plan.dynamic_expressions_produced();
        assert_eq!(produced.len(), 1);
        let produced = produced[0]
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap();
        assert_eq!(produced.current().unwrap().to_string(), "true");
    }

    fn batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1]))]).unwrap()
    }

    fn stream(items: Vec<Result<RecordBatch>>) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            futures::stream::iter(items),
        ))
    }

    /// A stream that returns nothing until it is dropped.
    fn pending() -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            futures::stream::pending(),
        ))
    }

    #[tokio::test(start_paused = true)]
    async fn a_rerun_that_makes_no_progress_fails_after_the_timeout() {
        let progress = Arc::new(AtomicU64::new(0));
        let timeout = Duration::from_secs(600);
        let mut watched = fail_when_stalled(pending(), Some(Arc::clone(&progress)), timeout);
        let started = tokio::time::Instant::now();
        let error = watched.next().await.unwrap().unwrap_err();
        assert!(UnavailableError::caused(&error), "{error}");
        assert!(started.elapsed() >= timeout);
        assert!(started.elapsed() < timeout + Duration::from_secs(61));
        assert!(watched.next().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_rerun_whose_operators_progress_runs_on() {
        let progress = Arc::new(AtomicU64::new(0));
        let mut watched = fail_when_stalled(
            pending(),
            Some(Arc::clone(&progress)),
            Duration::from_secs(600),
        );
        // Its operators return batches every few minutes, but it has no output yet.
        let counting = Arc::clone(&progress);
        tokio::spawn(async move {
            for _ in 0..10 {
                tokio::time::sleep(Duration::from_secs(300)).await;
                counting.fetch_add(1, Ordering::Relaxed);
            }
        });
        let started = tokio::time::Instant::now();
        let error = watched.next().await.unwrap().unwrap_err();
        // It fails only once the operators stop, after the last of them.
        assert!(
            started.elapsed() >= Duration::from_secs(3000 + 600),
            "{error}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_watched_stream_passes_its_batches_on() {
        let progress = Arc::new(AtomicU64::new(0));
        let watched = fail_when_stalled(
            stream(vec![Ok(batch()), Ok(batch())]),
            Some(progress),
            Duration::from_secs(600),
        );
        let out: Vec<_> = watched.collect().await;
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(Result::is_ok));
        // Without a count, or with no timeout, the stream is not watched.
        let unwatched = fail_when_stalled(pending(), None, Duration::from_secs(1));
        assert!(
            tokio::time::timeout(Duration::from_secs(3600), Box::pin(unwatched).next())
                .await
                .is_err()
        );
    }

    fn lost() -> DataFusionError {
        DataFusionError::External(Box::new(UnavailableError::new("worker lost")))
    }

    #[tokio::test]
    async fn a_query_runs_again_once_if_a_worker_is_lost_before_any_output() {
        let reran = rerun_once(stream(vec![Err(lost())]), Rerun::WorkerLost, |_| {
            Box::pin(async { Ok(stream(vec![Ok(batch())])) })
        });
        let out: Vec<_> = reran.collect().await;
        assert_eq!(out.len(), 1);
        assert!(out[0].is_ok());

        // Not once output has been passed on.
        let after = rerun_once(
            stream(vec![Ok(batch()), Err(lost())]),
            Rerun::WorkerLost,
            |_| Box::pin(async { Ok(stream(vec![])) }),
        );
        let out: Vec<_> = after.collect().await;
        assert!(out[0].is_ok());
        // And the client is not told to retry it.
        assert!(!UnavailableError::caused(out[1].as_ref().unwrap_err()));

        // Not twice.
        let twice = rerun_once(stream(vec![Err(lost())]), Rerun::WorkerLost, |_| {
            Box::pin(async { Ok(stream(vec![Err(lost())])) })
        });
        let out: Vec<_> = twice.collect().await;
        assert_eq!(out.len(), 1);
        assert!(out[0].is_err());
    }

    #[tokio::test]
    async fn a_finished_query_drops_its_run() {
        let held = Arc::new(());
        let kept = Arc::clone(&held);
        let rerun = move |_| -> BoxFuture<'static, Result<SendableRecordBatchStream>> {
            let _kept = kept;
            Box::pin(async { Ok(stream(vec![])) })
        };
        let finished = rerun_once(stream(vec![Ok(batch())]), Rerun::WorkerLost, rerun);
        assert_eq!(finished.collect::<Vec<_>>().await.len(), 1);
        for _ in 0..100 {
            if Arc::strong_count(&held) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(Arc::strong_count(&held), 1);
    }

    #[tokio::test]
    async fn a_query_out_of_memory_before_any_output_runs_again_once() {
        let exhausted = || DataFusionError::ResourcesExhausted("short of memory".to_string());
        let reran = rerun_once(stream(vec![Err(exhausted())]), Rerun::OutOfMemory, |_| {
            Box::pin(async { Ok(stream(vec![Ok(batch())])) })
        });
        let out: Vec<_> = reran.collect().await;
        assert_eq!(out.len(), 1);
        assert!(out[0].is_ok());

        // A rerun that cannot run fails with the first error.
        let gave_up = rerun_once(stream(vec![Err(exhausted())]), Rerun::OutOfMemory, |e| {
            Box::pin(async move { Err(e) })
        });
        let out: Vec<_> = gave_up.collect().await;
        assert_eq!(out.len(), 1);
        assert!(ran_out_of_memory(out[0].as_ref().unwrap_err()));

        // Not once output has been passed on, nor for other errors.
        let after = rerun_once(
            stream(vec![Ok(batch()), Err(exhausted())]),
            Rerun::OutOfMemory,
            |_| Box::pin(async { Ok(stream(vec![])) }),
        );
        assert!(after.collect::<Vec<_>>().await[1].is_err());
        let other = rerun_once(
            stream(vec![Err(DataFusionError::Execution("bad".to_string()))]),
            Rerun::OutOfMemory,
            |_| Box::pin(async { Ok(stream(vec![Ok(batch())])) }),
        );
        assert!(other.collect::<Vec<_>>().await[0].is_err());
    }
}
