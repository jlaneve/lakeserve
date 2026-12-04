//! Host name lookups that the connections a client opens at once share.
//!
//! An HTTP client looks up the host of every connection it opens, and the C library asks the
//! system's resolver once for each lookup, for IPv4 and for IPv6 addresses. A scan that opens a
//! hundred connections to an object store at once thus sends two hundred queries to the resolver
//! within a millisecond. A local stub resolver, such as systemd-resolved, receives them on one UDP
//! socket, and the kernel drops what overflows its buffer; the C library waits five seconds before
//! it asks again, as long as the client waits for a connection, so the requests of the burst that
//! found no other connection fail together and are sent again. Here a lookup of a host that
//! another connection is already waiting for waits for the same answer, so a burst asks once. An
//! answer is not kept once it is given: the next lookup asks again, so that the system's resolver
//! and its cache decide what is current.

use std::collections::HashMap;
use std::io;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use futures::future::{BoxFuture, FutureExt, Shared};
use object_store::client::{ClientConfigKey, HttpClient, HttpConnector};
use object_store::{ClientOptions, Result};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};

/// The lookups of the process, which every store's client shares.
static LOOKUPS: LazyLock<Arc<Lookups>> =
    LazyLock::new(|| Arc::new(Lookups::new(Arc::new(system_lookup))));

/// How a host is looked up: by the system's resolver, as the C library asks it.
type LookupFn = Arc<dyn Fn(&str) -> io::Result<Vec<SocketAddr>> + Send + Sync>;

fn system_lookup(host: &str) -> io::Result<Vec<SocketAddr>> {
    Ok((host, 0).to_socket_addrs()?.collect())
}

/// The answer to a lookup, which every connection waiting for it gets a copy of.
type Answer = std::result::Result<Arc<[SocketAddr]>, Arc<io::Error>>;

/// A lookup in progress, with the connections that took its answer so far.
#[derive(Clone)]
struct InFlight {
    id: u64,
    answer: Shared<BoxFuture<'static, Answer>>,
    taken: Arc<AtomicUsize>,
}

/// The lookups in progress, by host.
pub(crate) struct Lookups {
    lookup: LookupFn,
    in_flight: Mutex<HashMap<String, InFlight>>,
    next: AtomicU64,
}

impl Lookups {
    fn new(lookup: LookupFn) -> Self {
        Self {
            lookup,
            in_flight: Mutex::default(),
            next: AtomicU64::new(0),
        }
    }

    /// The addresses of `host`: those of the lookup in progress, or of one started now. With
    /// `spread`, the connections that share an answer start at different addresses of it in
    /// turn, so that a burst spreads over the addresses as lookups of its own would.
    async fn resolve(self: &Arc<Self>, host: &str, spread: bool) -> io::Result<Vec<SocketAddr>> {
        let in_flight = self.in_flight(host);
        let turn = in_flight.taken.fetch_add(1, Ordering::Relaxed);
        let mut addresses = match in_flight.answer.await {
            Ok(addresses) => addresses.to_vec(),
            Err(e) => return Err(io::Error::new(e.kind(), e.to_string())),
        };
        if spread && !addresses.is_empty() {
            let len = addresses.len();
            addresses.rotate_left(turn % len);
        }
        Ok(addresses)
    }

    fn in_flight(self: &Arc<Self>, host: &str) -> InFlight {
        let mut in_flight = self
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(lookup) = in_flight.get(host) {
            return lookup.clone();
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (lookups, name, lookup) =
            (Arc::clone(self), host.to_string(), Arc::clone(&self.lookup));
        // The lookup runs on a task of its own, so that it ends, and leaves the table, even if
        // every connection that waits for it gives up first.
        let task = tokio::spawn(async move {
            let blocking = name.clone();
            let answer = match tokio::task::spawn_blocking(move || lookup(&blocking)).await {
                Ok(Ok(addresses)) => Ok(Arc::from(addresses)),
                Ok(Err(e)) => Err(Arc::new(e)),
                Err(e) => Err(Arc::new(io::Error::other(e))),
            };
            lookups.finish(&name, id);
            answer
        });
        let answer = async move {
            task.await
                .unwrap_or_else(|e| Err(Arc::new(io::Error::other(e))))
        }
        .boxed()
        .shared();
        let lookup = InFlight {
            id,
            answer,
            taken: Arc::default(),
        };
        in_flight.insert(host.to_string(), lookup.clone());
        lookup
    }

    /// Forgets the lookup `id` of `host` once it has its answer.
    fn finish(&self, host: &str, id: u64) {
        let mut in_flight = self
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if in_flight.get(host).is_some_and(|lookup| lookup.id == id) {
            in_flight.remove(host);
        }
    }

    #[cfg(test)]
    fn in_progress(&self) -> usize {
        self.in_flight.lock().map_or(0, |in_flight| in_flight.len())
    }
}

/// A resolver for a client of the process's shared lookups.
#[derive(Clone)]
pub(crate) struct SharedResolver {
    lookups: Arc<Lookups>,
    spread: bool,
}

impl SharedResolver {
    /// The resolver of the process's lookups; `spread` as [`ClientConfigKey::RandomizeAddresses`].
    pub(crate) fn new(spread: bool) -> Self {
        Self {
            lookups: Arc::clone(&LOOKUPS),
            spread,
        }
    }

    /// The addresses of `host`, sharing a lookup of it in progress.
    pub(crate) async fn resolve(&self, host: &str) -> io::Result<Vec<SocketAddr>> {
        self.lookups.resolve(host, self.spread).await
    }
}

impl Resolve for SharedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let resolver = self.clone();
        Box::pin(async move {
            let addresses = resolver.resolve(name.as_str()).await?;
            Ok(Box::new(addresses.into_iter()) as Addrs)
        })
    }
}

/// Connects as `object_store`'s own connector does, from the same options, but with host lookups
/// that the client's connections share. It reads the options that the configuration can set;
/// root certificates and default headers set in code are not among them.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SharedLookupConnector;

impl HttpConnector for SharedLookupConnector {
    fn connect(&self, options: &ClientOptions) -> Result<HttpClient> {
        Ok(HttpClient::new(client(options)?))
    }
}

/// The client `object_store` builds from `options`, with the process's shared lookups.
fn client(options: &ClientOptions) -> Result<reqwest::Client> {
    let get = |key: ClientConfigKey| options.get_config_value(&key);
    let mut builder = reqwest::ClientBuilder::new().user_agent(
        get(ClientConfigKey::UserAgent)
            .unwrap_or_else(|| concat!("lakeserve/", env!("CARGO_PKG_VERSION")).to_string()),
    );
    if let Some(url) = get(ClientConfigKey::ProxyUrl) {
        let mut proxy = reqwest::Proxy::all(url).map_err(error)?;
        if let Some(pem) = get(ClientConfigKey::ProxyCaCertificate) {
            let certificate = reqwest::Certificate::from_pem(pem.as_bytes()).map_err(error)?;
            builder = builder.tls_certs_merge(std::iter::once(certificate));
        }
        if let Some(excludes) = get(ClientConfigKey::ProxyExcludes) {
            proxy = proxy.no_proxy(reqwest::NoProxy::from_string(&excludes));
        }
        builder = builder.proxy(proxy);
    }
    if flag(get(ClientConfigKey::NoSystemCertificates))? {
        builder = builder.tls_certs_only(std::iter::empty());
    }
    if let Some(timeout) = duration(get(ClientConfigKey::Timeout))? {
        builder = builder.timeout(timeout);
    }
    if let Some(timeout) = duration(get(ClientConfigKey::ConnectTimeout))? {
        builder = builder.connect_timeout(timeout);
    }
    if let Some(timeout) = duration(get(ClientConfigKey::ReadTimeout))? {
        builder = builder.read_timeout(timeout);
    }
    if let Some(timeout) = duration(get(ClientConfigKey::PoolIdleTimeout))? {
        builder = builder.pool_idle_timeout(timeout);
    }
    if let Some(max) = number::<usize>(get(ClientConfigKey::PoolMaxIdlePerHost))? {
        builder = builder.pool_max_idle_per_host(max);
    }
    if let Some(interval) = duration(get(ClientConfigKey::Http2KeepAliveInterval))? {
        builder = builder.http2_keep_alive_interval(interval);
    }
    if let Some(timeout) = duration(get(ClientConfigKey::Http2KeepAliveTimeout))? {
        builder = builder.http2_keep_alive_timeout(timeout);
    }
    if flag(get(ClientConfigKey::Http2KeepAliveWhileIdle))? {
        builder = builder.http2_keep_alive_while_idle(true);
    }
    if let Some(size) = number::<u32>(get(ClientConfigKey::Http2MaxFrameSize))? {
        builder = builder.http2_max_frame_size(Some(size));
    }
    if flag(get(ClientConfigKey::Http1Only))? {
        builder = builder.http1_only();
    }
    if flag(get(ClientConfigKey::Http2Only))? {
        builder = builder.http2_prior_knowledge();
    }
    if flag(get(ClientConfigKey::AllowInvalidCertificates))? {
        builder = builder.danger_accept_invalid_certs(true);
    }
    let spread = match get(ClientConfigKey::RandomizeAddresses) {
        Some(value) => parse_flag(&value)?,
        None => true,
    };
    builder
        // Compression would change the lengths that ranged reads rely on.
        .no_gzip()
        .no_brotli()
        .no_zstd()
        .no_deflate()
        .dns_resolver(Arc::new(SharedResolver::new(spread)))
        .https_only(!flag(get(ClientConfigKey::AllowHttp))?)
        .build()
        .map_err(error)
}

fn duration(value: Option<String>) -> Result<Option<Duration>> {
    value
        .map(|v| humantime::parse_duration(&v).map_err(|_| invalid(&v, "a duration")))
        .transpose()
}

fn number<T: std::str::FromStr>(value: Option<String>) -> Result<Option<T>> {
    value
        .map(|v| v.parse().map_err(|_| invalid(&v, "a number")))
        .transpose()
}

fn flag(value: Option<String>) -> Result<bool> {
    value.map_or(Ok(false), |v| parse_flag(&v))
}

/// A boolean option, as `object_store` reads one.
fn parse_flag(value: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "y" => Ok(true),
        "0" | "false" | "off" | "no" | "n" => Ok(false),
        _ => Err(invalid(value, "a boolean")),
    }
}

fn invalid(value: &str, what: &str) -> object_store::Error {
    object_store::Error::Generic {
        store: "HTTP client",
        source: format!("the client option \"{value}\" is not {what}").into(),
    }
}

fn error(e: reqwest::Error) -> object_store::Error {
    object_store::Error::Generic {
        store: "HTTP client",
        source: Box::new(e),
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::atomic::AtomicUsize;

    use futures::future::join_all;
    use object_store::ObjectStoreExt;
    use object_store::aws::AmazonS3Builder;
    use object_store::path::Path;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    /// Lookups that answer four addresses after a pause long enough for every caller of a test
    /// to ask, and the number of lookups they made.
    fn slow_lookups() -> (Arc<Lookups>, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&count);
        let lookup = move |_: &str| {
            counted.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(200));
            Ok((1..=4)
                .map(|i| SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, i)), 0))
                .collect())
        };
        (Arc::new(Lookups::new(Arc::new(lookup))), count)
    }

    #[tokio::test]
    async fn connections_that_look_up_a_host_at_once_share_one_lookup() {
        let (lookups, count) = slow_lookups();
        let answers = join_all((0..64).map(|_| lookups.resolve("store.example", true))).await;
        assert_eq!(count.load(Ordering::SeqCst), 1);
        let firsts: std::collections::HashSet<_> = answers
            .iter()
            .map(|answer| answer.as_ref().map(|a| a[0]).ok())
            .collect();
        // The connections of the burst start at every address in turn.
        assert_eq!(firsts.len(), 4);
        for answer in answers {
            assert_eq!(answer.map(|a| a.len()).ok(), Some(4));
        }
        assert_eq!(lookups.in_progress(), 0);
    }

    #[tokio::test]
    async fn a_lookup_after_an_answer_asks_again() {
        let (lookups, count) = slow_lookups();
        lookups.resolve("store.example", false).await.ok();
        lookups.resolve("store.example", false).await.ok();
        assert_eq!(count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn without_spreading_every_connection_gets_the_order_of_the_answer() {
        let (lookups, _) = slow_lookups();
        let answers = join_all((0..8).map(|_| lookups.resolve("store.example", false))).await;
        for answer in answers {
            assert_eq!(
                answer.ok().map(|a| a[0].ip()),
                Some(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)))
            );
        }
    }

    #[tokio::test]
    async fn every_connection_waiting_for_a_failed_lookup_gets_its_error() {
        let lookups = Arc::new(Lookups::new(Arc::new(|_: &str| {
            std::thread::sleep(Duration::from_millis(100));
            Err(io::Error::new(io::ErrorKind::NotFound, "no such host"))
        })));
        let answers = join_all((0..8).map(|_| lookups.resolve("missing.example", true))).await;
        for answer in answers {
            assert_eq!(
                answer.err().map(|e| e.kind()),
                Some(io::ErrorKind::NotFound)
            );
        }
        assert_eq!(lookups.in_progress(), 0);
    }

    #[tokio::test]
    async fn a_lookup_ends_when_the_connections_waiting_for_it_give_up() {
        let (lookups, _) = slow_lookups();
        let waiting = lookups.resolve("store.example", true);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), waiting)
                .await
                .is_err()
        );
        assert_eq!(lookups.in_progress(), 1);
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(lookups.in_progress(), 0);
    }

    /// An HTTP server that answers every request with five bytes, as S3 answers a GET.
    async fn object_server() -> u16 {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut request = vec![0; 8192];
                    while let Ok(n) = socket.read(&mut request).await {
                        if n == 0 {
                            break;
                        }
                        let response = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\
                            Last-Modified: Wed, 02 Dec 2026 00:00:00 GMT\r\nETag: \"e\"\r\n\r\nhello";
                        if socket.write_all(response.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                });
            }
        });
        port
    }

    #[tokio::test]
    async fn a_store_with_shared_lookups_reads_with_the_options_it_was_given() {
        let port = object_server().await;
        let store = AmazonS3Builder::new()
            .with_bucket_name("bucket")
            .with_region("us-east-1")
            .with_endpoint(format!("http://localhost:{port}"))
            .with_allow_http(true)
            .with_skip_signature(true)
            .with_http_connector(SharedLookupConnector)
            .build()
            .unwrap();
        let path = Path::from("object");
        let reads = join_all((0..16).map(|_| store.get(&path))).await;
        for read in reads {
            let bytes = read.unwrap().bytes().await.unwrap();
            assert_eq!(bytes.as_ref(), b"hello");
        }
        // Without allowing plain HTTP, the same store refuses to read.
        let https_only = AmazonS3Builder::new()
            .with_bucket_name("bucket")
            .with_region("us-east-1")
            .with_endpoint(format!("http://localhost:{port}"))
            .with_skip_signature(true)
            .with_retry(object_store::RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .with_http_connector(SharedLookupConnector)
            .build()
            .unwrap();
        assert!(https_only.get(&Path::from("object")).await.is_err());
    }

    #[test]
    fn options_are_read_as_object_store_reads_them() {
        let options = ClientOptions::new()
            .with_config(ClientConfigKey::ConnectTimeout, "250ms")
            .with_config(ClientConfigKey::PoolMaxIdlePerHost, "8")
            .with_config(ClientConfigKey::RandomizeAddresses, "no");
        assert!(client(&options).is_ok());
        let options = ClientOptions::new().with_config(ClientConfigKey::Timeout, "soon");
        assert!(client(&options).is_err());
        assert!(parse_flag("Y").unwrap());
        assert!(!parse_flag("off").unwrap());
    }
}
