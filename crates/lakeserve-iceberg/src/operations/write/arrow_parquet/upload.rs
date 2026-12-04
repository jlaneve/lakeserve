// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use lakeserve_object_store::cleanup::{self, Cleanups};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, UploadPart,
};

/// A part in flight when its upload is aborted may still land, and S3 then keeps the upload with
/// the parts that landed: an aborted upload is aborted again after each of these.
const ABORT_AGAIN_AFTER: [Duration; 2] = [Duration::from_secs(5), Duration::from_secs(60)];

#[derive(Debug)]
pub(super) struct AbortOnDropStore(pub(super) Arc<dyn ObjectStore>);

impl std::fmt::Display for AbortOnDropStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ParquetOutput({})", self.0)
    }
}

#[async_trait::async_trait]
impl ObjectStore for AbortOnDropStore {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.0.put_opts(path, payload, options).await
    }

    /// Starts an upload on a task of its own. A writer dropped while the store creates the upload
    /// would otherwise leave it with nobody to abort it: the task aborts an upload that arrives
    /// once nobody waits for it.
    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return Ok(Box::new(AbortOnDropUpload::new(
                self.0.put_multipart_opts(path, options).await?,
            )));
        };
        let (created, receiver) = tokio::sync::oneshot::channel();
        let store = Arc::clone(&self.0);
        let path = path.clone();
        cleanup::process().spawn_on(&runtime, async move {
            let upload = store.put_multipart_opts(&path, options).await;
            if let Err(Ok(mut upload)) = created.send(upload)
                && let Err(error) = upload.abort().await
            {
                log::warn!("Failed to abort Iceberg Parquet upload: {error}");
            }
        });
        let upload = receiver.await.map_err(|_| object_store::Error::Generic {
            store: "Iceberg Parquet upload",
            source: std::io::Error::other("the upload's creation was cancelled").into(),
        })??;
        Ok(Box::new(AbortOnDropUpload::new(upload)))
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        self.0.get_opts(path, options).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.0.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.0.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.0.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.0.copy_opts(from, to, options).await
    }
}

/// An upload that is aborted once dropped, unless it completed. Its aborts run as the cleanups it
/// holds, the process's unless a test gives others, which a server that stops waits for.
#[derive(Debug)]
struct AbortOnDropUpload(Option<Box<dyn MultipartUpload>>, &'static Cleanups);

impl AbortOnDropUpload {
    fn new(upload: Box<dyn MultipartUpload>) -> Self {
        Self(Some(upload), cleanup::process())
    }

    fn upload(&mut self) -> object_store::Result<&mut Box<dyn MultipartUpload>> {
        self.0.as_mut().ok_or_else(|| object_store::Error::Generic {
            store: "Iceberg Parquet upload",
            source: std::io::Error::other("multipart upload is closed").into(),
        })
    }
}

#[async_trait::async_trait]
impl MultipartUpload for AbortOnDropUpload {
    fn put_part(&mut self, payload: PutPayload) -> UploadPart {
        match self.upload() {
            Ok(upload) => upload.put_part(payload),
            Err(error) => Box::pin(async move { Err(error) }),
        }
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        let result = self.upload()?.complete().await?;
        self.0 = None;
        Ok(result)
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        self.upload()?;
        let Some(mut upload) = self.0.take() else {
            return Ok(());
        };
        let aborted = upload.abort().await;
        self.1.spawn(abort_again(self.1, upload));
        aborted
    }
}

impl Drop for AbortOnDropUpload {
    fn drop(&mut self) {
        if let Some(mut upload) = self.0.take() {
            let cleanups = self.1;
            cleanups.spawn(async move {
                if let Err(error) = upload.abort().await {
                    log::warn!("Failed to abort Iceberg Parquet upload: {error}");
                }
                abort_again(cleanups, upload).await;
            });
        }
    }
}

/// Aborts `upload`, which was aborted, again after each of [`ABORT_AGAIN_AFTER`], or once more
/// soon if the server stops meanwhile.
async fn abort_again(cleanups: &Cleanups, mut upload: Box<dyn MultipartUpload>) {
    let aborted = tokio::time::Instant::now();
    for after in ABORT_AGAIN_AFTER {
        let last = cleanups.pause(aborted, after).await;
        // The store knows the upload only if a part landed since.
        match upload.abort().await {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
            Err(error) => log::warn!("Failed to abort Iceberg Parquet upload again: {error}"),
        }
        if last {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// An upload that counts its aborts.
    #[derive(Debug)]
    struct Counted(Arc<AtomicUsize>);

    #[async_trait::async_trait]
    impl MultipartUpload for Counted {
        fn put_part(&mut self, _payload: PutPayload) -> UploadPart {
            Box::pin(async { Ok(()) })
        }

        async fn complete(&mut self) -> object_store::Result<PutResult> {
            Ok(PutResult {
                e_tag: None,
                version: None,
                extensions: Default::default(),
            })
        }

        async fn abort(&mut self) -> object_store::Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_aborted_upload_is_aborted_again_for_parts_that_land_late() {
        let dropped = Arc::new(AtomicUsize::new(0));
        drop(AbortOnDropUpload::new(Box::new(Counted(Arc::clone(
            &dropped,
        )))));
        let aborts = Arc::new(AtomicUsize::new(0));
        let mut aborted = AbortOnDropUpload::new(Box::new(Counted(Arc::clone(&aborts))));
        assert!(aborted.abort().await.is_ok());
        assert_eq!(aborts.load(Ordering::Relaxed), 1);
        tokio::time::sleep(ABORT_AGAIN_AFTER[0] + Duration::from_millis(1)).await;
        assert_eq!(aborts.load(Ordering::Relaxed), 2);
        tokio::time::sleep(ABORT_AGAIN_AFTER[1]).await;
        for count in [&dropped, &aborts] {
            assert_eq!(count.load(Ordering::Relaxed), 1 + ABORT_AGAIN_AFTER.len());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_server_that_stops_aborts_a_dropped_upload_again_before_it_exits() {
        let cleanups: &'static Cleanups = Box::leak(Box::new(Cleanups::new()));
        let aborts = Arc::new(AtomicUsize::new(0));
        let dropped = tokio::time::Instant::now();
        drop(AbortOnDropUpload(
            Some(Box::new(Counted(Arc::clone(&aborts)))),
            cleanups,
        ));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(aborts.load(Ordering::Relaxed), 1);
        // A part that was in flight lands now; the server stops before the next abort was due.
        assert_eq!(cleanups.finish(Duration::from_secs(30)).await, 0);
        assert_eq!(aborts.load(Ordering::Relaxed), 2);
        assert!(dropped.elapsed() < ABORT_AGAIN_AFTER[0]);
    }
}
