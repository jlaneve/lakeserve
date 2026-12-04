use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::time::SystemTime;

use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result,
    UploadPart,
};

/// The most bytes that one call reads in place rather than on a blocking thread: a read that
/// small from the page cache takes less than handing it to another thread and back.
const READ_IN_PLACE: u64 = 1 << 20;

/// Local files, read in place by calls that read at most [`READ_IN_PLACE`] bytes of ranges.
/// A read in place that fails is made again by the local file system, for its error.
///
/// A write is durable when it returns: a put syncs its bytes before they take the object's name
/// and then the directory that names it, and a multipart upload syncs its file and directory when
/// it completes. Directories that a write creates are synced into their parents. A commit to a
/// local warehouse is therefore on disk before it is acknowledged, and a reader never sees a
/// metadata file that a crash could take back. `object_store`'s local file system syncs nothing.
#[derive(Debug, Default)]
pub struct LocalFiles {
    inner: LocalFileSystem,
}

impl LocalFiles {
    pub fn new() -> Self {
        Self::default()
    }

    /// The bytes of `ranges` of the file at `location`, or `None` if they could not all be read.
    fn read_in_place(&self, location: &Path, ranges: &[Range<u64>]) -> Option<Vec<Bytes>> {
        let mut file = File::open(self.inner.path_to_filesystem(location).ok()?).ok()?;
        ranges
            .iter()
            .map(|range| {
                let mut bytes = vec![0; usize::try_from(range.end.checked_sub(range.start)?).ok()?];
                file.seek(SeekFrom::Start(range.start)).ok()?;
                file.read_exact(&mut bytes).ok()?;
                Some(Bytes::from(bytes))
            })
            .collect()
    }
}

impl fmt::Display for LocalFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LocalFiles({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for LocalFiles {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        let create = match opts.mode {
            PutMode::Overwrite => false,
            PutMode::Create => true,
            // The local file system's errors for what it does not support.
            PutMode::Update(_) => return self.inner.put_opts(location, payload, opts).await,
        };
        if !opts.attributes.is_empty() {
            return self.inner.put_opts(location, payload, opts).await;
        }
        let path = self.inner.path_to_filesystem(location)?;
        tokio::task::spawn_blocking(move || put_durably(&path, &payload, create))
            .await
            .map_err(|e| generic(format!("put task failed: {e}")))?
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        let dest = self.inner.path_to_filesystem(location)?;
        if let Some(parent) = dest.parent().map(std::path::Path::to_path_buf) {
            tokio::task::spawn_blocking(move || create_dirs_durably(&parent))
                .await
                .map_err(|e| generic(format!("directory task failed: {e}")))??;
        }
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(DurableUpload { inner, dest }))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let size = ranges
            .iter()
            .map(|range| range.end.saturating_sub(range.start))
            .sum::<u64>();
        if size <= READ_IN_PLACE
            && let Some(bytes) = self.read_in_place(location, ranges)
        {
            return Ok(bytes);
        }
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

/// A local multipart upload whose object is on disk, with its name, once it completes. The
/// object takes its name before it is synced, which is safe for what is written in parts: data
/// files, which no reader finds until a commit that follows the upload names them.
#[derive(Debug)]
struct DurableUpload {
    inner: Box<dyn MultipartUpload>,
    dest: PathBuf,
}

#[async_trait::async_trait]
impl MultipartUpload for DurableUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.inner.put_part(data)
    }

    async fn complete(&mut self) -> Result<PutResult> {
        let result = self.inner.complete().await?;
        let dest = self.dest.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            sync_file(
                &File::open(&dest).map_err(|e| io_error(&dest, "open", e))?,
                &dest,
            )?;
            sync_parent(&dest)
        })
        .await
        .map_err(|e| generic(format!("sync task failed: {e}")))??;
        Ok(result)
    }

    async fn abort(&mut self) -> Result<()> {
        self.inner.abort().await
    }
}

/// Writes `payload` to `path` as the local file system does, through a staging file beside it
/// that is renamed (or, with `create`, linked) to `path`, but syncs the staging file first and the
/// directory after, so that `path` never names bytes that are not on disk.
fn put_durably(path: &std::path::Path, payload: &PutPayload, create: bool) -> Result<PutResult> {
    let (mut file, staging) = new_staging_file(path)?;
    let written = payload
        .iter()
        .try_for_each(|bytes| file.write_all(bytes))
        .map_err(|e| io_error(&staging, "write", e))
        .and_then(|()| sync_file(&file, &staging))
        .and_then(|()| {
            file.metadata()
                .map_err(|e| io_error(&staging, "read the metadata of", e))
        });
    let metadata = match written {
        Ok(metadata) => metadata,
        Err(e) => {
            let _ = std::fs::remove_file(&staging);
            return Err(e);
        }
    };
    // Some FUSE file systems upload a file only when it is closed.
    drop(file);
    let published = if create {
        std::fs::hard_link(&staging, path)
    } else {
        std::fs::rename(&staging, path)
    };
    if create || published.is_err() {
        let _ = std::fs::remove_file(&staging);
    }
    match published {
        Ok(()) => {}
        Err(source) if create && source.kind() == ErrorKind::AlreadyExists => {
            return Err(object_store::Error::AlreadyExists {
                path: path.to_string_lossy().into_owned(),
                source: Box::new(source),
            });
        }
        Err(e) => return Err(io_error(path, "name", e)),
    }
    sync_parent(path)?;
    Ok(PutResult {
        e_tag: Some(etag(&metadata)),
        version: None,
        extensions: Default::default(),
    })
}

/// Opens a new staging file `<path>#<n>`, which listings skip, creating its directories durably.
fn new_staging_file(path: &std::path::Path) -> Result<(File, PathBuf)> {
    let mut n = 1u64;
    loop {
        let mut staging = path.as_os_str().to_owned();
        staging.push(format!("#{n}"));
        let staging = PathBuf::from(staging);
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&staging)
        {
            Ok(file) => return Ok((file, staging)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => n += 1,
            Err(e) if e.kind() == ErrorKind::NotFound => match path.parent() {
                Some(parent) => create_dirs_durably(parent)?,
                None => return Err(io_error(&staging, "create", e)),
            },
            Err(e) => return Err(io_error(&staging, "create", e)),
        }
    }
}

/// Creates `dir` and its missing ancestors, and syncs each into its parent. When `dir` is missing
/// it is synced even if a concurrent writer creates it first.
fn create_dirs_durably(dir: &std::path::Path) -> Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    let mut missing = vec![dir];
    let mut next = dir.parent();
    while let Some(candidate) = next {
        if candidate.is_dir() {
            break;
        }
        missing.push(candidate);
        next = candidate.parent();
    }
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, "create the directory", e))?;
    // Outermost first, so that each directory is named on disk before what it holds.
    for created in missing.into_iter().rev() {
        sync_parent(created)?;
    }
    Ok(())
}

/// Syncs the directory that holds `path`, which makes its entry for `path` durable.
fn sync_parent(path: &std::path::Path) -> Result<()> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    #[cfg(unix)]
    {
        let dir = File::open(parent).map_err(|e| io_error(parent, "open the directory", e))?;
        sync_file(&dir, parent)
    }
    // Windows cannot open a directory as a file, and orders its directory updates itself.
    #[cfg(not(unix))]
    {
        let _ = parent;
        Ok(())
    }
}

/// Makes the contents of `file` durable: `fsync`, which on macOS reaches the drive but not
/// through its write cache, as `F_FULLFSYNC` (Rust's `sync_all` there) would at many times the
/// cost; SQLite and PostgreSQL make the same choice by default.
fn sync_file(file: &File, path: &std::path::Path) -> Result<()> {
    #[cfg(target_vendor = "apple")]
    let synced = {
        use std::os::fd::AsRawFd;
        // SAFETY: `fsync` reads only the descriptor, which `file` keeps open for the call.
        if unsafe { libc::fsync(file.as_raw_fd()) } == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    };
    #[cfg(not(target_vendor = "apple"))]
    let synced = file.sync_all();
    synced.map_err(|e| io_error(path, "sync", e))
}

/// A failed write is a generic error, as the local file system reports one: a missing directory
/// or file here is not the missing object that `NotFound` means to callers.
fn io_error(path: &std::path::Path, action: &str, source: std::io::Error) -> object_store::Error {
    generic(format!("cannot {action} {}: {source}", path.display()))
}

fn generic(message: String) -> object_store::Error {
    object_store::Error::Generic {
        store: "LocalFiles",
        source: message.into(),
    }
}

/// The tag the local file system gives an object, from its inode, modification time and size,
/// quoted as object_store 0.14 quotes it.
fn etag(metadata: &std::fs::Metadata) -> String {
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(metadata);
    #[cfg(not(unix))]
    let inode = 0u64;
    let size = metadata.len();
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_micros();
    format!("\"{inode:x}-{mtime:x}-{size:x}\"")
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::single_range_in_vec_init)]
mod tests {
    use object_store::ObjectStoreExt;

    use super::*;

    fn file(dir: &std::path::Path, content: &[u8]) -> Path {
        let path = dir.join("data.bin");
        std::fs::write(&path, content).unwrap();
        Path::from_filesystem_path(&path).unwrap()
    }

    #[tokio::test]
    async fn puts_write_as_the_local_file_system_writes_and_leave_no_staging_files() {
        let dir = tempfile::tempdir().unwrap();
        let files = LocalFiles::new();
        let root = Path::from_filesystem_path(dir.path()).unwrap();
        let location = root
            .clone()
            .join("ns")
            .join("t")
            .join("metadata")
            .join("v1.json");
        let create = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };

        let put = files
            .put_opts(&location, PutPayload::from_static(b"one"), create.clone())
            .await
            .unwrap();
        assert_eq!(put.e_tag, files.head(&location).await.unwrap().e_tag);
        let again = files
            .put_opts(&location, PutPayload::from_static(b"two"), create)
            .await
            .unwrap_err();
        assert!(matches!(again, object_store::Error::AlreadyExists { .. }));
        let got = files.get(&location).await.unwrap().bytes().await.unwrap();
        assert_eq!(got.as_ref(), b"one");

        files
            .put(&location, PutPayload::from_static(b"three"))
            .await
            .unwrap();
        let got = files.get(&location).await.unwrap().bytes().await.unwrap();
        assert_eq!(got.as_ref(), b"three");

        let mut upload = files
            .put_multipart(
                &root
                    .clone()
                    .join("ns")
                    .join("t")
                    .join("data")
                    .join("a.parquet"),
            )
            .await
            .unwrap();
        upload
            .put_part(PutPayload::from_static(b"par"))
            .await
            .unwrap();
        upload
            .put_part(PutPayload::from_static(b"quet"))
            .await
            .unwrap();
        upload.complete().await.unwrap();

        let mut names = std::fs::read_dir(dir.path().join("ns/t/metadata"))
            .unwrap()
            .chain(std::fs::read_dir(dir.path().join("ns/t/data")).unwrap())
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["a.parquet", "v1.json"]);
        assert_eq!(
            std::fs::read(dir.path().join("ns/t/data/a.parquet")).unwrap(),
            b"parquet"
        );
    }

    #[tokio::test]
    async fn small_ranges_read_in_place_as_the_local_file_system_reads_them() {
        let dir = tempfile::tempdir().unwrap();
        let content = (0..=255).cycle().take(4 << 20).collect::<Vec<u8>>();
        let location = file(dir.path(), &content);
        let (files, local) = (LocalFiles::new(), LocalFileSystem::new());
        for ranges in [
            vec![0..10, 100..200, 4000..4096],
            vec![0..0],
            vec![1..(1 << 20) + 1],
            vec![0..(2 << 20), (3 << 20)..(4 << 20)],
        ] {
            assert_eq!(
                files.get_ranges(&location, &ranges).await.unwrap(),
                local.get_ranges(&location, &ranges).await.unwrap(),
            );
        }
        assert!(files.read_in_place(&location, &[0..10]).is_some());
    }

    #[tokio::test]
    async fn a_read_that_fails_in_place_fails_as_the_local_file_system_fails() {
        let dir = tempfile::tempdir().unwrap();
        let location = file(dir.path(), b"0123456789");
        let files = LocalFiles::new();
        assert!(files.read_in_place(&location, &[5..20]).is_none());
        let error = files.get_ranges(&location, &[5..20]).await.unwrap_err();
        let expected = LocalFileSystem::new()
            .get_ranges(&location, &[5..20])
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), expected.to_string());
        let missing = Path::from_filesystem_path(dir.path())
            .unwrap()
            .join("missing");
        assert!(matches!(
            files.get_ranges(&missing, &[0..1]).await,
            Err(object_store::Error::NotFound { .. })
        ));
        assert_eq!(
            files
                .get(&location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .as_ref(),
            b"0123456789"
        );
    }
}
