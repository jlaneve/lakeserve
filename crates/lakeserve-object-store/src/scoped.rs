//! Stores that read one table with the credentials that its read gave, and nothing else.
//!
//! [`register_scoped_store`] builds the store from the credentials alone, without the process's
//! environment or any default credential chain, and registers it in a session's registry under a
//! URL of its own (see [`scoped_scheme`]). The read then names its table by that URL, so that
//! planning and execution in the session find the store, while the registry of another session or
//! of a worker has nothing for the URL and fails the read rather than reading with other
//! credentials. The store is read-only, bypasses the block cache (which wraps only the stores a
//! registry creates), and its errors never show the credentials. Dropping the last
//! [`ScopedStoreRegistration`] removes it from the registry.

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::Duration;

use bytes::Bytes;
use datafusion::execution::object_store::ObjectStoreRegistry;
use futures::StreamExt;
use futures::stream::BoxStream;
use lakeserve_common::storage_credentials::{
    AzureCredentials, GcsCredentials, S3Credentials, StorageCredentials, StorageSecret,
    scoped_scheme,
};
use lakeserve_common::utils::http::LAKESERVE_USER_AGENT;
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey, resolve_bucket_region};
use object_store::azure::MicrosoftAzureBuilder;
use object_store::client::{HttpClient, HttpConnector};
use object_store::gcp::{GcpCredential, GoogleCloudStorageBuilder};
use object_store::path::Path;
use object_store::{
    ClientOptions, CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult,
    MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result, StaticCredentialProvider,
};
use url::Url;

use crate::layers::lazy::LazyObjectStore;
use crate::layers::logging::LoggingObjectStore;
use crate::lookup::{SharedLookupConnector, SharedResolver};
use crate::s3::parse_s3_url;

const STORE: &str = "ScopedObjectStore";

/// The identities of scoped stores, unique within the process.
static NEXT_SCOPED_STORE: AtomicU64 = AtomicU64::new(1);

/// What an operator allows of the stores that reads with storage credentials register.
#[derive(Debug, Clone)]
pub struct ScopedStorePolicy {
    /// The most stores that the reads of one session hold registered at once.
    pub max_per_session: usize,
    /// The hosts of S3 endpoints that may be reached over plain HTTP or at addresses that are not
    /// public, such as a private S3-compatible service. Any other endpoint is reached over HTTPS
    /// only, at public addresses only, checked when the store is registered and again on every
    /// connection.
    pub allowed_endpoint_hosts: Vec<String>,
}

impl Default for ScopedStorePolicy {
    fn default() -> Self {
        Self {
            max_per_session: 64,
            allowed_endpoint_hosts: vec![],
        }
    }
}

static POLICY: LazyLock<RwLock<ScopedStorePolicy>> =
    LazyLock::new(|| RwLock::new(ScopedStorePolicy::default()));

/// Sets the policy of the process's scoped stores, as the server's configuration gives it.
pub fn set_scoped_store_policy(policy: ScopedStorePolicy) {
    if let Ok(mut current) = POLICY.write() {
        *current = policy;
    }
}

fn policy() -> ScopedStorePolicy {
    POLICY.read().map(|p| p.clone()).unwrap_or_default()
}

/// The stores each registry holds for reads with credentials of their own, by the registry's
/// address: a registration keeps its registry alive, so an address is not reused while counted.
static ACTIVE: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);

fn registry_key(registry: &Arc<dyn ObjectStoreRegistry>) -> usize {
    Arc::as_ptr(registry) as *const () as usize
}

/// A store registered for one read with credentials of its own; dropping the last reference
/// removes it from the registry.
pub struct ScopedStoreRegistration {
    registry: Arc<dyn ObjectStoreRegistry>,
    /// The scheme and authority the store is registered under.
    url: Url,
}

impl ScopedStoreRegistration {
    /// The URL, with no path, that the store is registered under.
    pub fn url(&self) -> &Url {
        &self.url
    }
}

impl fmt::Debug for ScopedStoreRegistration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ScopedStoreRegistration({})", self.url)
    }
}

impl Drop for ScopedStoreRegistration {
    fn drop(&mut self) {
        let _ = self.registry.deregister_store(&self.url);
        if let Ok(mut active) = ACTIVE.lock() {
            let key = registry_key(&self.registry);
            if let Some(count) = active.get_mut(&key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    active.remove(&key);
                }
            }
        }
    }
}

/// Registers in `registry` a store that reads the scheme and authority of `table_url` with
/// `credentials` alone, and returns `table_url` as it names the table through that store.
///
/// A registry holds at most [`ScopedStorePolicy::max_per_session`] such stores at once, and an
/// S3 endpoint must pass [`check_endpoint`].
pub async fn register_scoped_store(
    registry: &Arc<dyn ObjectStoreRegistry>,
    table_url: &Url,
    credentials: &StorageCredentials,
) -> Result<(Url, Arc<ScopedStoreRegistration>)> {
    if !credentials.supports_scheme(table_url.scheme()) {
        return Err(generic(format!(
            "{} storage options cannot read {}",
            credentials.options(),
            store_root(table_url)
        )));
    }
    let policy = policy();
    if let StorageCredentials::S3(S3Credentials {
        endpoint: Some(endpoint),
        ..
    }) = credentials
    {
        check_endpoint(endpoint, &policy).await?;
    }
    let store = scoped_object_store_with(table_url, credentials, &policy)?;
    {
        let mut active = ACTIVE
            .lock()
            .map_err(|_| generic("the scoped store count is poisoned".to_string()))?;
        let count = active.entry(registry_key(registry)).or_default();
        if *count >= policy.max_per_session {
            return Err(generic(format!(
                "a session holds at most {} views read with storage credentials of their own; drop some first",
                policy.max_per_session
            )));
        }
        *count += 1;
    }
    let id = NEXT_SCOPED_STORE.fetch_add(1, Ordering::Relaxed);
    let mut scoped = table_url.clone();
    let mut root = scoped.clone();
    let scoping = scoped
        .set_scheme(&scoped_scheme(table_url.scheme(), id))
        .and_then(|()| root.set_scheme(&scoped_scheme(table_url.scheme(), id)));
    // The registration counts from here, and gives the count back when dropped.
    let registration = Arc::new(ScopedStoreRegistration {
        registry: Arc::clone(registry),
        url: {
            root.set_path("/");
            root.set_query(None);
            root.set_fragment(None);
            root
        },
    });
    scoping.map_err(|()| generic(format!("cannot scope the URL {table_url}")))?;
    registry.register_store(&registration.url, store);
    Ok((scoped, registration))
}

/// The message of an endpoint that resolves to an address that is not public.
const NON_PUBLIC_ADDRESS: &str = "the storage endpoint resolves to an address that is not public";

/// Fails for an S3 endpoint that the policy does not let reads reach: one over plain HTTP, or one
/// whose host is, or resolves to, an address that is not public (loopback, private, link-local,
/// shared, unspecified, multicast or reserved), unless its host is allowed.
pub async fn check_endpoint(endpoint: &str, policy: &ScopedStorePolicy) -> Result<()> {
    let url = Url::parse(endpoint)
        .map_err(|_| generic("storage option 's3.endpoint' is not a URL".to_string()))?;
    let host = url
        .host_str()
        .ok_or_else(|| generic("storage option 's3.endpoint' has no host".to_string()))?;
    if is_allowed_host(host, policy) {
        return Ok(());
    }
    if url.scheme() != "https" {
        return Err(generic(
            "storage option 's3.endpoint' must be an https URL".to_string(),
        ));
    }
    let addresses: Vec<IpAddr> = match url.host() {
        Some(url::Host::Ipv4(ip)) => vec![IpAddr::V4(ip)],
        Some(url::Host::Ipv6(ip)) => vec![IpAddr::V6(ip)],
        _ => {
            let port = url.port_or_known_default().unwrap_or(443);
            tokio::net::lookup_host((host, port))
                .await
                .map_err(|_| generic(format!("the storage endpoint host {host} does not resolve")))?
                .map(|address| address.ip())
                .collect()
        }
    };
    if addresses.is_empty() || !addresses.iter().all(|ip| is_public(*ip)) {
        return Err(generic(format!("{NON_PUBLIC_ADDRESS}: {host}")));
    }
    Ok(())
}

fn is_allowed_host(host: &str, policy: &ScopedStorePolicy) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    policy
        .allowed_endpoint_hosts
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(host))
}

/// Whether `ip` is an address of the public internet.
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => {
            if let Some(v4) = ip.to_ipv4_mapped() {
                return is_public_v4(v4);
            }
            let segments = ip.segments();
            let first = segments[0];
            !(ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_multicast()
                // IPv4-compatible (deprecated), and NAT64 which embeds an IPv4 address.
                || segments[..6] == [0, 0, 0, 0, 0, 0]
                || segments[..6] == [0x64, 0xff9b, 0, 0, 0, 0]
                // Unique local, including fd00:ec2::/32, link-local and site-local.
                || (first & 0xfe00) == 0xfc00
                || (first & 0xffc0) == 0xfe80
                || (first & 0xffc0) == 0xfec0
                // Documentation.
                || (first == 0x2001 && segments[1] == 0x0db8))
        }
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(a == 0
        || a == 10
        || a == 127
        || (a == 100 && (b & 0xc0) == 64)
        || (a == 169 && b == 254)
        || (a == 172 && (b & 0xf0) == 16)
        || (a == 192 && b == 0 && c == 0)
        || (a == 192 && b == 0 && c == 2)
        || (a == 192 && b == 168)
        || (a == 198 && (b & 0xfe) == 18)
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || a >= 224)
}

/// Resolves hosts to their public addresses only, on every connection, so that a host that
/// resolved to a public address when its store was registered cannot later point the store at
/// another network (DNS rebinding). Connections that ask at once share a lookup, and start at
/// different addresses of its answer.
#[derive(Debug)]
struct PublicAddresses;

impl reqwest::dns::Resolve for PublicAddresses {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addresses: Vec<SocketAddr> = SharedResolver::new(true).resolve(&host).await?;
            if addresses.is_empty() || !addresses.iter().all(|a| is_public(a.ip())) {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    NON_PUBLIC_ADDRESS,
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addresses.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// Connects to S3 endpoints over HTTPS, at public addresses, without proxies or redirects, which
/// would reach hosts that no check saw.
#[derive(Debug)]
struct PublicEndpointConnector;

impl HttpConnector for PublicEndpointConnector {
    fn connect(&self, _options: &ClientOptions) -> Result<HttpClient> {
        let client = reqwest::ClientBuilder::new()
            .user_agent(LAKESERVE_USER_AGENT)
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .https_only(true)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .no_gzip()
            .no_brotli()
            .no_zstd()
            .no_deflate()
            .dns_resolver(Arc::new(PublicAddresses))
            .build()
            .map_err(|e| generic(format!("cannot create the storage client: {e}")))?;
        Ok(HttpClient::new(client))
    }
}

/// The store that reads the scheme and authority of `url` with `credentials` alone, under the
/// process's policy.
pub fn scoped_object_store(
    url: &Url,
    credentials: &StorageCredentials,
) -> Result<Arc<dyn ObjectStore>> {
    scoped_object_store_with(url, credentials, &policy())
}

fn scoped_object_store_with(
    url: &Url,
    credentials: &StorageCredentials,
    policy: &ScopedStorePolicy,
) -> Result<Arc<dyn ObjectStore>> {
    let inner = match credentials {
        StorageCredentials::S3(credentials) => s3_store(url, credentials, policy)?,
        StorageCredentials::Gcs(credentials) => gcs_store(url, credentials)?,
        StorageCredentials::Azure(credentials) => azure_store(url, credentials)?,
    };
    let scoped = ScopedObjectStore::new(store_root(url), inner);
    Ok(Arc::new(LoggingObjectStore::new(Arc::new(scoped))))
}

fn s3_store(
    url: &Url,
    credentials: &S3Credentials,
    policy: &ScopedStorePolicy,
) -> Result<Arc<dyn ObjectStore>> {
    // `new`, not `from_env`: nothing of the process's own configuration applies.
    let mut builder = parse_s3_url(AmazonS3Builder::new(), url)?
        .with_http_connector(SharedLookupConnector)
        .with_access_key_id(credentials.access_key_id.expose())
        .with_secret_access_key(credentials.secret_access_key.expose());
    if let Some(token) = &credentials.session_token {
        builder = builder.with_token(token.expose());
    }
    let bucket = builder
        .get_config_value(&AmazonS3ConfigKey::Bucket)
        .ok_or_else(|| generic(format!("no S3 bucket in {}", store_root(url))))?;
    if let Some(endpoint) = &credentials.endpoint {
        let endpoint = match credentials.path_style_access {
            // Virtual-hosted requests name the bucket in the host of the endpoint.
            Some(false) => virtual_hosted_endpoint(endpoint, &bucket)?,
            _ => endpoint.trim_end_matches('/').to_string(),
        };
        let host = Url::parse(&endpoint)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string))
            .unwrap_or_default();
        let allowed = is_allowed_host(&host, policy)
            || credentials
                .endpoint
                .as_deref()
                .and_then(|e| Url::parse(e).ok())
                .and_then(|url| url.host_str().map(|h| is_allowed_host(h, policy)))
                .unwrap_or(false);
        if allowed {
            // An endpoint the operator allows may be private, and plain HTTP.
            if endpoint.starts_with("http://") {
                builder = builder.with_allow_http(true);
            }
        } else {
            builder = builder.with_http_connector(PublicEndpointConnector);
        }
        builder = builder
            .with_endpoint(endpoint)
            .with_virtual_hosted_style_request(credentials.path_style_access == Some(false));
    } else if let Some(path_style) = credentials.path_style_access {
        builder = builder.with_virtual_hosted_style_request(!path_style);
    }
    match &credentials.region {
        Some(region) => Ok(Arc::new(builder.with_region(region).build()?)),
        None if credentials.endpoint.is_some() => Ok(Arc::new(builder.build()?)),
        None => {
            // The bucket's region is looked up, without credentials, on the first request.
            let store = LazyObjectStore::new(move || {
                let builder = builder.clone();
                let bucket = bucket.clone();
                async move {
                    let region = resolve_bucket_region(&bucket, &ClientOptions::default()).await?;
                    builder.with_region(region).build()
                }
            });
            Ok(Arc::new(store))
        }
    }
}

/// `endpoint` with `bucket` as the first label of its host.
fn virtual_hosted_endpoint(endpoint: &str, bucket: &str) -> Result<String> {
    let mut url = Url::parse(endpoint)
        .map_err(|_| generic("storage option 's3.endpoint' is not a URL".to_string()))?;
    let host = url
        .host_str()
        .ok_or_else(|| generic("storage option 's3.endpoint' has no host".to_string()))?
        .to_string();
    url.set_host(Some(&format!("{bucket}.{host}")))
        .map_err(|_| generic("storage option 's3.endpoint' has an invalid host".to_string()))?;
    Ok(url.as_str().trim_end_matches('/').to_string())
}

fn gcs_store(url: &Url, credentials: &GcsCredentials) -> Result<Arc<dyn ObjectStore>> {
    let bucket = url
        .host_str()
        .ok_or_else(|| generic(format!("no GCS bucket in {}", store_root(url))))?;
    let credential = GcpCredential {
        bearer: credentials.token.expose().to_string(),
    };
    // With credentials given, the builder reads no application default credentials.
    let store = GoogleCloudStorageBuilder::new()
        .with_bucket_name(bucket)
        .with_credentials(Arc::new(StaticCredentialProvider::new(credential)))
        .build()?;
    Ok(Arc::new(store))
}

fn azure_store(url: &Url, credentials: &AzureCredentials) -> Result<Arc<dyn ObjectStore>> {
    let host = url.host_str().unwrap_or_default();
    // The URL names the account and container, and a OneLake host the Fabric endpoint.
    let builder = MicrosoftAzureBuilder::new().with_url(store_root(url));
    let builder = match (&credentials.token, credentials.sas_token(host)) {
        (Some(token), _) => builder.with_bearer_token_authorization(token.expose()),
        (None, Some(sas)) => builder.with_sas_authorization(sas_pairs(sas)),
        (None, None) => {
            return Err(generic(format!(
                "no Azure storage credentials for {host}: give 'adls.token' or 'adls.sas-token.{host}'"
            )));
        }
    };
    Ok(Arc::new(builder.build()?))
}

/// The query pairs of a SAS token, with or without its leading `?`.
fn sas_pairs(sas: &StorageSecret) -> Vec<(String, String)> {
    url::form_urlencoded::parse(sas.expose().trim_start_matches('?').as_bytes())
        .into_owned()
        .collect()
}

/// The scheme and authority of `url`, which is what errors may name of it.
fn store_root(url: &Url) -> String {
    format!("{}://{}", url.scheme(), url.authority())
}

fn generic(message: String) -> object_store::Error {
    object_store::Error::Generic {
        store: STORE,
        source: message.into(),
    }
}

/// An error whose message was redacted; it prints the same with `Debug` as with `Display`.
struct RedactedError(String);

impl fmt::Debug for RedactedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Display for RedactedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RedactedError {}

/// Reads a store with credentials of one read: it does not write, and its errors say no more
/// than that a request failed, with its HTTP status, so that they show neither the credentials,
/// nor the signatures of the requests they authorize, nor what the endpoint answered.
struct ScopedObjectStore {
    root: String,
    inner: Arc<dyn ObjectStore>,
}

impl ScopedObjectStore {
    fn new(root: String, inner: Arc<dyn ObjectStore>) -> Self {
        Self { root, inner }
    }

    fn redactor(&self) -> Redactor {
        Redactor(Arc::from(self.root.as_str()))
    }

    fn read_only(&self) -> object_store::Error {
        object_store::Error::NotSupported {
            source: format!(
                "{} is read-only: storage credentials given with a read only read",
                self.root
            )
            .into(),
        }
    }
}

/// Replaces what the errors of a scoped store carry of their requests with a fixed message.
#[derive(Clone)]
struct Redactor(Arc<str>);

impl Redactor {
    /// The fixed message for an error whose full text is `text`: what failed, and the HTTP
    /// status or the kind of failure, but nothing of the request or the response body.
    fn summary(&self, text: &str) -> String {
        let mut message = format!("a storage request to {} failed", self.0);
        if let Some(status) = http_status(text) {
            message.push_str(&format!(" with HTTP status {status}"));
        } else if text.contains(NON_PUBLIC_ADDRESS) {
            message.push_str(&format!(": {NON_PUBLIC_ADDRESS}"));
        } else if text.contains("timed out") || text.contains("timeout") {
            message.push_str(": the request timed out");
        } else if text.contains("error sending request") || text.contains("connect") {
            message.push_str(": the endpoint could not be reached");
        }
        message
    }

    fn source(
        &self,
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    ) -> Box<dyn std::error::Error + Send + Sync + 'static> {
        let mut text = source.to_string();
        let mut next = source.source();
        while let Some(cause) = next {
            text.push_str(": ");
            text.push_str(&cause.to_string());
            next = cause.source();
        }
        Box::new(RedactedError(self.summary(&text)))
    }

    fn error(&self, error: object_store::Error) -> object_store::Error {
        use object_store::Error;
        match error {
            Error::Generic { store, source } => Error::Generic {
                store,
                source: self.source(source),
            },
            Error::NotFound { path, source } => Error::NotFound {
                path,
                source: self.source(source),
            },
            Error::NotSupported { source } => Error::NotSupported {
                source: self.source(source),
            },
            Error::AlreadyExists { path, source } => Error::AlreadyExists {
                path,
                source: self.source(source),
            },
            Error::Precondition { path, source } => Error::Precondition {
                path,
                source: self.source(source),
            },
            Error::NotModified { path, source } => Error::NotModified {
                path,
                source: self.source(source),
            },
            Error::PermissionDenied { path, source } => Error::PermissionDenied {
                path,
                source: self.source(source),
            },
            Error::Unauthenticated { path, source } => Error::Unauthenticated {
                path,
                source: self.source(source),
            },
            // The other errors carry no request.
            error => error,
        }
    }
}

/// The HTTP status that an error's `text` names, as object_store words it.
fn http_status(text: &str) -> Option<u16> {
    for marker in ["status code: ", "status ", "Status "] {
        let mut rest = text;
        while let Some(at) = rest.find(marker) {
            rest = &rest[at + marker.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if digits.len() == 3
                && let Ok(status) = digits.parse::<u16>()
                && (100..600).contains(&status)
            {
                return Some(status);
            }
        }
    }
    None
}

impl fmt::Debug for ScopedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ScopedObjectStore({})", self.root)
    }
}

impl fmt::Display for ScopedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ScopedObjectStore({})", self.root)
    }
}

#[async_trait::async_trait]
#[warn(clippy::missing_trait_methods)]
impl ObjectStore for ScopedObjectStore {
    async fn put_opts(
        &self,
        _location: &Path,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> Result<PutResult> {
        Err(self.read_only())
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        Err(self.read_only())
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        let redactor = self.redactor();
        let result = self
            .inner
            .get_opts(location, options)
            .await
            .map_err(|e| redactor.error(e))?;
        let GetResult {
            payload,
            meta,
            range,
            attributes,
            extensions,
        } = result;
        let payload = match payload {
            GetResultPayload::Stream(stream) => GetResultPayload::Stream(
                stream
                    .map(move |item| item.map_err(|e| redactor.error(e)))
                    .boxed(),
            ),
            payload => payload,
        };
        Ok(GetResult {
            payload,
            meta,
            range,
            attributes,
            extensions,
        })
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.inner
            .get_ranges(location, ranges)
            .await
            .map_err(|e| self.redactor().error(e))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        let error = self.read_only().to_string();
        locations
            .map(move |_| {
                Err(object_store::Error::NotSupported {
                    source: error.clone().into(),
                })
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let redactor = self.redactor();
        self.inner
            .list(prefix)
            .map(move |item| item.map_err(|e| redactor.error(e)))
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let redactor = self.redactor();
        self.inner
            .list_with_offset(prefix, offset)
            .map(move |item| item.map_err(|e| redactor.error(e)))
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner
            .list_with_delimiter(prefix)
            .await
            .map_err(|e| self.redactor().error(e))
    }

    async fn copy_opts(&self, _from: &Path, _to: &Path, _options: CopyOptions) -> Result<()> {
        Err(self.read_only())
    }

    async fn rename_opts(&self, _from: &Path, _to: &Path, _options: RenameOptions) -> Result<()> {
        Err(self.read_only())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::execution::object_store::DefaultObjectStoreRegistry;
    use lakeserve_common::storage_credentials::is_scoped_scheme;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;

    use super::*;

    /// The policy of every test in this process: the mock endpoints of tests are on loopback.
    fn test_policy() -> ScopedStorePolicy {
        let policy = ScopedStorePolicy {
            max_per_session: 3,
            allowed_endpoint_hosts: vec!["127.0.0.1".to_string()],
        };
        set_scoped_store_policy(policy.clone());
        policy
    }

    fn s3_credentials_at(key: &str, endpoint: &str) -> StorageCredentials {
        let mut options = vec![
            ("s3.access-key-id".to_string(), format!("AKIA{key}")),
            ("s3.secret-access-key".to_string(), format!("SECRET{key}")),
            ("s3.session-token".to_string(), format!("TOKEN{key}")),
            ("s3.region".to_string(), "us-east-1".to_string()),
            ("s3.endpoint".to_string(), endpoint.to_string()),
            ("s3.path-style-access".to_string(), "true".to_string()),
        ];
        StorageCredentials::extract(&mut options).unwrap().unwrap()
    }

    fn s3_credentials(key: &str) -> StorageCredentials {
        s3_credentials_at(key, "http://127.0.0.1:1")
    }

    #[test]
    fn scoped_stores_print_no_credentials() {
        test_policy();
        let url = Url::parse("s3://bucket/table/").unwrap();
        let credentials = s3_credentials("_ONE_0123456789");
        let store = scoped_object_store(&url, &credentials).unwrap();
        for text in [format!("{store:?}"), format!("{store}")] {
            assert!(!text.contains("AKIA"), "{text}");
            assert!(!text.contains("SECRET"), "{text}");
            assert!(!text.contains("TOKEN"), "{text}");
            assert!(text.contains("s3://bucket"), "{text}");
        }

        let mut options = vec![("gcs.oauth2.token".to_string(), "ya29.SECRET".to_string())];
        let credentials = StorageCredentials::extract(&mut options).unwrap().unwrap();
        let store =
            scoped_object_store(&Url::parse("gs://bucket/t/").unwrap(), &credentials).unwrap();
        assert!(!format!("{store:?}").contains("SECRET"));

        let mut options = vec![(
            "adls.sas-token.account.dfs.core.windows.net".to_string(),
            "sv=2024&sig=SECRETSIGNATURE".to_string(),
        )];
        let credentials = StorageCredentials::extract(&mut options).unwrap().unwrap();
        let url = Url::parse("abfss://container@account.dfs.core.windows.net/t/").unwrap();
        let store = scoped_object_store(&url, &credentials).unwrap();
        assert!(!format!("{store:?}").contains("SECRET"));

        let url = Url::parse("abfss://workspace@onelake.dfs.fabric.microsoft.com/item/t/").unwrap();
        let mut options = vec![("adls.token".to_string(), "aad-SECRET".to_string())];
        let credentials = StorageCredentials::extract(&mut options).unwrap().unwrap();
        let store = scoped_object_store(&url, &credentials).unwrap();
        assert!(!format!("{store:?}").contains("SECRET"));
    }

    #[test]
    fn azure_needs_a_credential_for_the_table_host() {
        let mut options = vec![(
            "adls.sas-token.other.dfs.core.windows.net".to_string(),
            "sv=2024&sig=SECRETSIGNATURE".to_string(),
        )];
        let credentials = StorageCredentials::extract(&mut options).unwrap().unwrap();
        let url = Url::parse("abfss://container@account.dfs.core.windows.net/t/").unwrap();
        let error = scoped_object_store(&url, &credentials)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("adls.sas-token.account.dfs.core.windows.net"),
            "{error}"
        );
        assert!(!error.contains("SECRET"), "{error}");
    }

    #[tokio::test]
    async fn credentials_must_match_the_table_scheme() {
        test_policy();
        let registry: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let url = Url::parse("gs://bucket/table/").unwrap();
        let error = register_scoped_store(&registry, &url, &s3_credentials("X"))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("s3.* storage options cannot read gs://bucket"),
            "{error}"
        );
    }

    /// Errors say that a request failed and its status, never what the request or the endpoint's
    /// answer carried.
    #[test]
    fn errors_of_scoped_stores_are_fixed_messages() {
        let store = ScopedObjectStore::new(
            "abfss://c@account.dfs.core.windows.net".to_string(),
            Arc::new(InMemory::new()),
        );
        let redactor = store.redactor();
        let error = redactor.error(object_store::Error::NotFound {
            path: "t/x".to_string(),
            source: "Error performing GET \
                     https://account.blob.core.windows.net/c/t/x?sv=2024-01-01&sig=ABCDEFGHIJ%2BKLMNOP%3D \
                     - Server returned non-2xx status code: 404 Not Found: <Error>BODY-SECRET</Error> \
                     token BEARER-TOKEN-VALUE"
                .into(),
        });
        let (display, debug) = (error.to_string(), format!("{error:?}"));
        for text in [&display, &debug] {
            for leak in ["ABCDEFGHIJ", "BEARER-TOKEN-VALUE", "BODY-SECRET", "sv=2024"] {
                assert!(!text.contains(leak), "{text}");
            }
            assert!(text.contains("t/x"), "{text}");
        }
        assert!(display.contains("HTTP status 404"), "{display}");
        assert!(matches!(error, object_store::Error::NotFound { .. }));
        let error = redactor.error(object_store::Error::Generic {
            store: "S3",
            source: "error sending request for url (https://h/x?X-Amz-Signature=SIG): \
                     client error (Connect)"
                .into(),
        });
        assert!(
            error
                .to_string()
                .contains("the endpoint could not be reached"),
            "{error}"
        );
        assert!(!error.to_string().contains("SIG"), "{error}");
    }

    #[tokio::test]
    async fn scoped_stores_are_read_only() {
        let store = ScopedObjectStore::new("s3://bucket".to_string(), Arc::new(InMemory::new()));
        let error = store
            .put(&Path::from("a"), PutPayload::from_static(b"x"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("read-only"), "{error}");
        assert!(store.delete(&Path::from("a")).await.is_err());
        assert!(
            store
                .copy(&Path::from("a"), &Path::from("b"))
                .await
                .is_err()
        );
    }

    /// The table reads through the store registered for its credentials, under a URL that only
    /// that registration serves, and the store is gone once the registration is dropped.
    #[tokio::test]
    async fn registrations_name_stores_of_their_own() {
        test_policy();
        let registry: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let url = Url::parse("s3://bucket/warehouse/t/").unwrap();
        let (one, first) = register_scoped_store(&registry, &url, &s3_credentials("1"))
            .await
            .unwrap();
        let (two, second) = register_scoped_store(&registry, &url, &s3_credentials("2"))
            .await
            .unwrap();
        assert!(is_scoped_scheme(one.scheme()));
        assert_eq!(one.authority(), "bucket");
        assert_eq!(one.path(), "/warehouse/t/");
        assert_ne!(one.scheme(), two.scheme());
        let a = registry.get_store(&one).unwrap();
        let b = registry.get_store(&two).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        // The table's own URL is not served by either.
        assert!(registry.get_store(&url).is_err());
        drop(first);
        assert!(registry.get_store(&one).is_err());
        assert!(registry.get_store(&two).is_ok());
        drop(second);
        assert!(registry.get_store(&two).is_err());
    }

    /// A session holds a bounded number of scoped stores; dropping one makes room.
    #[tokio::test]
    async fn sessions_hold_a_bounded_number_of_scoped_stores() {
        let policy = test_policy();
        let registry: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let other: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let url = Url::parse("s3://bucket/t/").unwrap();
        let mut held = vec![];
        for key in 0..policy.max_per_session {
            held.push(
                register_scoped_store(&registry, &url, &s3_credentials(&key.to_string()))
                    .await
                    .unwrap(),
            );
        }
        let error = register_scoped_store(&registry, &url, &s3_credentials("X"))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("at most 3"), "{error}");
        // Another session's count is its own.
        assert!(
            register_scoped_store(&other, &url, &s3_credentials("Y"))
                .await
                .is_ok()
        );
        held.pop();
        assert!(
            register_scoped_store(&registry, &url, &s3_credentials("Z"))
                .await
                .is_ok()
        );
    }

    /// S3 endpoints are reached over HTTPS at public addresses only, unless the operator allows
    /// their host.
    #[tokio::test]
    async fn endpoints_must_be_public_https_unless_allowed() {
        let policy = test_policy();
        for endpoint in [
            "http://s3.example.com",
            "https://127.0.0.2",
            "https://localhost:9000",
            "https://10.1.2.3",
            "https://172.20.0.1",
            "https://192.168.1.1",
            "https://100.64.0.1",
            "https://169.254.169.254",
            "https://0.0.0.0",
            "https://224.0.0.1",
            "https://[::1]",
            "https://[fe80::1]",
            "https://[fd00:ec2::254]",
            "https://[fc00::1]",
            "https://[::ffff:169.254.169.254]",
            "https://[::]",
        ] {
            assert!(
                check_endpoint(endpoint, &policy).await.is_err(),
                "{endpoint}"
            );
        }
        for endpoint in [
            "https://52.216.0.1",
            "https://[2600:1f18::1]",
            "http://127.0.0.1:9000",
        ] {
            check_endpoint(endpoint, &policy).await.unwrap();
        }
        let registry: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let url = Url::parse("s3://bucket/t/").unwrap();
        let error = register_scoped_store(
            &registry,
            &url,
            &s3_credentials_at("X", "https://169.254.169.254"),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(error.contains("not public"), "{error}");
    }

    /// The resolver of stores with endpoints checks every connection's addresses.
    #[tokio::test]
    async fn connections_resolve_public_addresses_only() {
        use reqwest::dns::Resolve;
        let name = |host: &str| host.parse::<reqwest::dns::Name>().unwrap();
        assert!(PublicAddresses.resolve(name("localhost")).await.is_err());
    }

    /// In a session's registry, a scoped URL is served by its registered store only: never by a
    /// store the registry creates for the table's scheme, and not once the registration is gone.
    #[tokio::test]
    async fn session_registries_never_serve_scoped_urls_with_their_own_stores() {
        use lakeserve_common::runtime::RuntimeHandle;
        use tokio::runtime::Handle;

        use crate::{DynamicObjectStoreRegistry, ObjectStoreLayers};

        test_policy();
        let registry: Arc<dyn ObjectStoreRegistry> = Arc::new(DynamicObjectStoreRegistry::new(
            RuntimeHandle::new(Handle::current(), Handle::current()),
            ObjectStoreLayers::default(),
        ));
        let url = Url::parse("s3://bucket/warehouse/t/").unwrap();
        let (scoped, registration) =
            register_scoped_store(&registry, &url, &s3_credentials("_KEY_0123456789"))
                .await
                .unwrap();
        let store = registry.get_store(&scoped).unwrap();
        let text = format!("{store:?} {registry:?}");
        assert!(text.contains("ScopedObjectStore(s3://bucket)"), "{text}");
        assert!(!text.contains("_KEY_0123456789"), "{text}");
        // The host's store for the bucket is another one.
        let host = registry.get_store(&url).unwrap();
        assert!(!Arc::ptr_eq(&store, &host));
        drop(registration);
        let error = registry.get_store(&scoped).unwrap_err().to_string();
        assert!(error.contains("Unable to recognise URL"), "{error}");
    }

    #[test]
    fn virtual_hosted_endpoints_name_the_bucket() {
        assert_eq!(
            virtual_hosted_endpoint("https://s3.example.com:9000/", "bucket").unwrap(),
            "https://bucket.s3.example.com:9000"
        );
    }
}
