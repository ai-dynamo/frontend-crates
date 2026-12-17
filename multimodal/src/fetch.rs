// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolving media sources to raw bytes.
//!
//! Two layers live here, with different trust levels:
//!
//! * [`MediaFetcher`]: a **protected** fetcher for untrusted request URLs
//!   (`http`, `https`, `data:` only). It refuses private and internal
//!   destinations, revalidates every redirect hop, filters DNS answers so a
//!   rebinding hostname cannot reach a blocked address, and caps the number of
//!   bytes read. The policy is a [`FetchPolicy`] fixed when the fetcher is built, and the fetcher owns the
//!   HTTP client that enforces it, so the two cannot drift apart. A caller
//!   that only validates a URL, and leaves the fetch to another process,
//!   needs no fetcher: [`FetchPolicy::check_url`].
//! * [`fetch_bytes`] and friends: a planned trusted-source helper (parity
//!   anchor: `transformers.image_utils.load_image`, which also reads local
//!   files). These are **still stubs**: they always return
//!   [`MmError::Unsupported`](crate::MmError::Unsupported). They are not a
//!   security boundary; do not call them on untrusted input.
//!
//! Nothing here reads environment variables, the HTTP client included: the
//! on-prem opt-ins and the proxy are plain [`FetchPolicy`] fields
//! ([`FetchPolicy::with_internal_access`], [`FetchPolicy::proxy`]) that the
//! consumer sets from its own configuration. There are two exceptions. A
//! consumer that sets [`FetchPolicy::env_proxy`] asks for the proxy
//! environment variables to be read. The other is the system TLS
//! library: OpenSSL on Linux reads `SSL_CERT_FILE` and `SSL_CERT_DIR`, and the
//! macOS and Windows certificate checks can download missing intermediate
//! certificates outside the fetch policy. `fetch-native-tls` selects that
//! library. `fetch` follows reqwest's default, which is the system library when
//! another crate in the build turns on reqwest's `native-tls` or default
//! features, unless a crate also turns on its `http3`.

/// Intended cap on any single resolved payload — HTTP, file, or base64.
pub const MAX_FETCH_BYTES: u64 = 64 << 20;

/// Planned byte allowance shared by every source of one request. Charging is
/// not implemented; the stubbed fetch functions currently return an error.
#[derive(Debug)]
pub struct ByteBudget(#[allow(dead_code)] std::sync::atomic::AtomicU64);

impl ByteBudget {
    pub fn new(total: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(total))
    }
}

/// Planned knobs of the network stage; [`Default`] matches Python engines' defaults.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FetchOptions {
    /// Per-source HTTP GET timeout (default 3 s).
    pub timeout: std::time::Duration,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            timeout: std::time::Duration::from_secs(3),
        }
    }
}

/// Resolve one trusted, string-typed media source into raw encoded bytes.
///
/// Do not call this directly on untrusted request URLs; see the module-level
/// security note.
///
/// # Errors
///
/// Always returns [`MmError::Unsupported`](crate::MmError::Unsupported); not
/// implemented yet.
pub fn fetch_bytes(src: &str) -> crate::Result<Vec<u8>> {
    fetch_bytes_budgeted(src, &ByteBudget::new(MAX_FETCH_BYTES))
}

/// [`fetch_bytes`] against a caller-owned allowance, for resolving several
/// sources under one whole-request bound. [`MAX_FETCH_BYTES`] still caps each.
///
/// # Errors
///
/// Always returns [`MmError::Unsupported`](crate::MmError::Unsupported); not
/// implemented yet.
pub fn fetch_bytes_budgeted(src: &str, budget: &ByteBudget) -> crate::Result<Vec<u8>> {
    fetch_bytes_budgeted_with(src, budget, &FetchOptions::default())
}

/// [`fetch_bytes_budgeted`] with explicit [`FetchOptions`].
///
/// # Errors
///
/// Always returns [`MmError::Unsupported`](crate::MmError::Unsupported); not
/// implemented yet.
pub fn fetch_bytes_budgeted_with(
    src: &str,
    budget: &ByteBudget,
    opts: &FetchOptions,
) -> crate::Result<Vec<u8>> {
    let _ = (src, budget, opts);
    Err(crate::MmError::unsupported(
        "fetch is not implemented yet; resolve media with your own fetcher",
    ))
}

// ---------------------------------------------------------------------------
// Protected fetcher
// ---------------------------------------------------------------------------

use std::collections::HashSet;
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ipnet::IpNet;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;

const DEFAULT_USER_AGENT: &str = concat!("dynamo-multimodal/", env!("CARGO_PKG_VERSION"));
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
/// Redirects followed before the next one is refused.
const MAX_REDIRECTS: usize = 3;
/// A `data:` URL carries its whole payload inline, so it gets a tighter default
/// cap than a download.
const DEFAULT_MAX_DATA_URL_BYTES: usize = 16 << 20;
/// Longest `data:` header (`data:image/png;base64`) accepted before the comma.
const MAX_DATA_URL_HEADER: usize = 256;
/// Longest `http(s)` URL accepted, so `Url::parse` never copies an unbounded
/// input (presigned URLs are a few KiB).
const MAX_URL_BYTES: usize = 16 << 10;
/// Largest buffer reserved up front from a declared `Content-Length`; the
/// server's claim is not trusted with more.
const MAX_INITIAL_RESERVE: u64 = 1 << 20;

// Address ranges a user-controlled URL must never reach. The IPv4 and base IPv6
// entries are the list in ai-dynamo/dynamo (`BLOCKED_IP_NETWORKS`) and its
// Python counterpart: RFC 1918 private, RFC 6598 CGNAT, RFC 5735 loopback and
// link-local (169.254/16 covers the AWS / OpenStack metadata address), RFC 4193
// ULA, RFC 6890 reserved. Added here: IPv6 ranges that carry or translate to
// IPv4 and so can reach a private address through a tunnel or translator
// (IPv4-compatible `::/96`, SIIT `::ffff:0:0:0/96`, local-use NAT64
// `64:ff9b:1::/48`, 6to4 `2002::/16`, Teredo `2001::/32`, SRv6 `5f00::/16`),
// and the deprecated, discard, documentation and special-purpose ranges
// (`fec0::/10`, `100::/64`, `2001:10::/28`, `2001:db8::/32`, `192.31.196.0/24`,
// `192.52.193.0/24`, `192.88.99.0/24`). The list is not exhaustive. The well-known
// NAT64 prefix `64:ff9b::/96` is handled in `is_blocked_ip` by checking the
// IPv4 address it embeds.
static BLOCKED_IP_NETWORKS: LazyLock<Vec<IpNet>> = LazyLock::new(|| {
    [
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.31.196.0/24",
        "192.52.193.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
        "::/96",
        "::ffff:0:0/96",
        "::ffff:0:0:0/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/32",
        "2001:10::/28",
        "2001:db8::/32",
        "2002::/16",
        "5f00::/16",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    ]
    .iter()
    .map(|s| s.parse().expect("invalid CIDR in BLOCKED_IP_NETWORKS"))
    .collect()
});

// Hostnames refused by literal match before any DNS lookup, so a hosts-file
// trick or a hostile resolver cannot alias an internal service to a public
// name. Matched case-insensitively, ignoring a trailing dot.
const BLOCKED_HOSTS: [&str; 12] = [
    "localhost",
    "localhost.localdomain",
    "broadcasthost",
    "ip6-allnodes",
    "ip6-allrouters",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "kubernetes.default",
    "kubernetes.default.svc",
];

// Name suffixes that never name a public host (RFC 6761 `.localhost`, RFC 6762
// `.local`, and the conventional `.internal` and `.localdomain`).
const BLOCKED_SUFFIXES: [&str; 4] = [".localhost", ".localdomain", ".local", ".internal"];

/// `true` if `ip` is inside a blocked range, including an IPv4 address embedded
/// in a well-known NAT64 (`64:ff9b::/96`) address.
pub fn is_blocked_ip(ip: &IpAddr) -> bool {
    if BLOCKED_IP_NETWORKS.iter().any(|net| net.contains(ip)) {
        return true;
    }
    if let IpAddr::V6(v6) = ip
        && is_well_known_nat64(v6)
    {
        let [.., a, b, c, d] = v6.octets();
        return is_blocked_ip(&IpAddr::from([a, b, c, d]));
    }
    false
}

fn is_well_known_nat64(ip: &Ipv6Addr) -> bool {
    ip.octets()[..12] == [0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// A policy refusal. A distinct type so it can ride through reqwest's resolver
/// and redirect hooks and still be recognised afterwards, when reqwest has
/// wrapped it in its own error.
#[derive(Debug)]
struct Rejected(String);

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Rejected {}

impl From<Rejected> for crate::MmError {
    fn from(r: Rejected) -> Self {
        crate::MmError::invalid_input_with_source(r.0, FetchFailure::PolicyRefused)
    }
}

/// Why a [`MediaFetcher`] call failed, for a caller that must branch on the
/// cause without reading the message.
///
/// The fetcher sets it as the [`source`](std::error::Error::source) of the
/// [`MmError`](crate::MmError) it returns, and [`FetchFailure::of`] finds it.
/// [`FetchPolicy::check_url`] reports a refusal the same way.
/// The `MmError` variant does not change: a policy refusal and an HTTP 3xx or
/// 4xx are still `InvalidInput`, an HTTP 5xx is still `Internal`. Every other
/// failure carries no `FetchFailure`: a malformed or over-long URL, a bad
/// `data:` URL, an empty or over-cap body, a timeout, a DNS lookup failure and
/// a transport error, which keeps its `reqwest` and `std::io` source chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FetchFailure {
    /// The [`FetchPolicy`] refused the URL, a redirect target, or the
    /// addresses its host resolves to: a scheme other than `http`, `https` or
    /// `data`, embedded credentials, an IP literal or a port the policy does
    /// not allow, a blocked name or address, a host outside the allowlist, or
    /// one redirect too many. The refused target received no request.
    PolicyRefused,
    /// The server answered the final request, after any redirects, with this
    /// status code, which is not a 2xx.
    HttpStatus(u16),
}

impl FetchFailure {
    /// The `FetchFailure` in `error` or in its source chain, if there is one.
    /// Pass the `MmError` a [`MediaFetcher`] call returned, or an error that
    /// wraps it.
    pub fn of(error: &(dyn std::error::Error + 'static)) -> Option<Self> {
        let mut cause = Some(error);
        while let Some(e) = cause {
            if let Some(failure) = e.downcast_ref::<Self>() {
                return Some(*failure);
            }
            cause = e.source();
        }
        None
    }
}

impl std::fmt::Display for FetchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PolicyRefused => f.write_str("refused by the fetch policy"),
            Self::HttpStatus(code) => write!(f, "HTTP status {code}"),
        }
    }
}

impl std::error::Error for FetchFailure {}

fn rejected(message: impl Into<String>) -> Rejected {
    Rejected(message.into())
}

/// What a [`MediaFetcher`] may reach and how much it may read. Plain data: set
/// the fields, then build the fetcher; changing a policy afterwards does not
/// affect a fetcher that already exists. Its `Debug` output redacts `proxy`,
/// which can hold credentials.
#[derive(Clone)]
#[non_exhaustive]
pub struct FetchPolicy {
    pub user_agent: String,
    /// Allow an IP-literal host (`http://203.0.113.5/x`).
    pub allow_direct_ip: bool,
    /// Allow an explicit non-default port (`http://host:8080/x`). A URL that
    /// spells the scheme's default port (`:80` on http, `:443` on https) is
    /// normalised to none by the URL parser and is not affected.
    pub allow_direct_port: bool,
    /// When `false` (the default), refuse blocked hostnames and name suffixes,
    /// IP literals in a blocked range, and hostnames that resolve to one. This
    /// is one switch for "allow internal / on-prem targets": private ranges and
    /// internal service names are needed together on-prem. Never enable it on a
    /// public-facing service.
    pub allow_private_ips: bool,
    /// If set, only these hostnames may be fetched. Compared case-insensitively
    /// and ignoring a trailing dot; internationalised names must be given in
    /// their punycode form.
    pub allowed_media_domains: Option<HashSet<String>>,
    /// Whole-fetch timeout, DNS pre-flight included. `None` disables it. The
    /// system resolver runs on Tokio's blocking pool, and a lookup already in
    /// flight keeps running after the timeout fires; a stalled resolver can
    /// therefore still occupy blocking threads. A `data:` URL is decoded on
    /// the same pool, so it can queue behind such lookups, and a decode in
    /// flight likewise finishes after the timeout fires; its size is bounded
    /// by `max_data_url_bytes`.
    pub timeout: Option<Duration>,
    /// Cap on a downloaded body, in bytes.
    pub max_bytes: u64,
    /// Cap on a `data:` URL's payload, in bytes, which bounds the work of
    /// decoding it on Tokio's blocking pool.
    pub max_data_url_bytes: usize,
    /// Send every request through this `http`/`https` proxy, e.g.
    /// `http://proxy.corp:3128`. `None` (the default) connects directly.
    ///
    /// Every request goes through the proxy, with no `NO_PROXY` exceptions, so
    /// nothing connects directly without the DNS filter. The proxy resolves
    /// destinations, so [`MediaFetcher::fetch`] skips its local DNS check (it
    /// would refuse hosts only the proxy can resolve); the URL policy checks
    /// still apply. Only the proxy's own hostname is resolved without the
    /// private-range filter, since a proxy usually sits on a private address.
    /// Set it only for a proxy you trust to enforce its own destination
    /// policy. With `proxy` set the proxy environment variables are not read,
    /// whatever `env_proxy` says.
    pub proxy: Option<String>,
    /// Take proxies from the environment, as a reqwest client does unless it
    /// is told not to: `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` name the
    /// proxy for a scheme, and a host that `NO_PROXY` matches is fetched
    /// directly. The lowercase names work too. reqwest reads them once, when
    /// the fetcher is built, and ignores them all when `REQUEST_METHOD` is set
    /// (a CGI process). On macOS and Windows it also reads the system proxy
    /// settings if a crate in the build turns on its `system-proxy` feature.
    /// `false` (the default) reads none of this. `proxy` wins over it.
    ///
    /// What it changes for the SSRF policy:
    ///
    /// * The URL policy checks (scheme, credentials, IP literal, port, blocked
    ///   names and literal addresses, allowlist) still run on the request and
    ///   on every redirect hop, proxied or not.
    /// * A request that a proxy carries is resolved by the proxy. The fetcher
    ///   does not see the address the proxy connects to, so a name that
    ///   resolves there to a private address is not refused, and DNS rebinding
    ///   is the proxy's to stop. Set this only when every proxy the
    ///   environment can name enforces its own destination policy.
    /// * A request that goes direct, because `NO_PROXY` matches its host or
    ///   no variable covers its scheme, keeps the DNS filter in full.
    ///
    /// Unlike `proxy`, this leaves the local DNS checks as they are, for every
    /// request. The fetcher still resolves the destination itself before the
    /// request, so a name that only the proxy can resolve fails. The proxy's
    /// own hostname goes through the DNS filter like any other, so a proxy
    /// that resolves to a private address is refused unless
    /// `allow_private_ips` is set or the variable names it by IP address.
    /// Use `proxy` for either case.
    pub env_proxy: bool,
}

impl std::fmt::Debug for FetchPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Destructured so that a new field must be added here to compile.
        let Self {
            user_agent,
            allow_direct_ip,
            allow_direct_port,
            allow_private_ips,
            allowed_media_domains,
            timeout,
            max_bytes,
            max_data_url_bytes,
            proxy,
            env_proxy,
        } = self;
        f.debug_struct("FetchPolicy")
            .field("user_agent", user_agent)
            .field("allow_direct_ip", allow_direct_ip)
            .field("allow_direct_port", allow_direct_port)
            .field("allow_private_ips", allow_private_ips)
            .field("allowed_media_domains", allowed_media_domains)
            .field("timeout", timeout)
            .field("max_bytes", max_bytes)
            .field("max_data_url_bytes", max_data_url_bytes)
            .field("proxy", &proxy.as_ref().map(|_| "<redacted>"))
            .field("env_proxy", env_proxy)
            .finish()
    }
}

impl Default for FetchPolicy {
    fn default() -> Self {
        Self {
            user_agent: DEFAULT_USER_AGENT.to_string(),
            allow_direct_ip: false,
            allow_direct_port: false,
            allow_private_ips: false,
            allowed_media_domains: None,
            timeout: Some(DEFAULT_HTTP_TIMEOUT),
            max_bytes: MAX_FETCH_BYTES,
            max_data_url_bytes: DEFAULT_MAX_DATA_URL_BYTES,
            proxy: None,
            env_proxy: false,
        }
    }
}

impl FetchPolicy {
    /// The default policy, or the on-prem opt-in: `allow_internal` flips
    /// `allow_direct_ip`, `allow_direct_port` and `allow_private_ips` together.
    pub fn with_internal_access(allow_internal: bool) -> Self {
        Self {
            allow_direct_ip: allow_internal,
            allow_direct_port: allow_internal,
            allow_private_ips: allow_internal,
            ..Self::default()
        }
    }

    /// Check one URL against this policy, without a [`MediaFetcher`] and so
    /// without an HTTP client. For a caller that validates a URL which another
    /// process will fetch.
    ///
    /// It checks the scheme, credentials, host form, port, blocked hostnames
    /// and IP literals, and the domain allowlist. It is synchronous and does
    /// not resolve DNS, so a hostname that resolves to a blocked address
    /// passes; [`MediaFetcher::check_url_with_dns`] and the fetch itself
    /// refuse that one. A `data:` URL passes without a look at its payload.
    /// [`MediaFetcher::check_url`] is this check on the fetcher's policy.
    ///
    /// # Errors
    ///
    /// [`MmError::InvalidInput`](crate::MmError::InvalidInput). When the
    /// policy refuses the URL, [`FetchFailure::of`] gives
    /// [`FetchFailure::PolicyRefused`]. A string that is not a URL, an
    /// `http(s)` URL over 16 KiB, and a `data:` URL that the URL parser
    /// accepts only because it drops a tab or a newline inside the scheme
    /// carry no `FetchFailure`.
    pub fn check_url(&self, url: &str) -> crate::Result<()> {
        match Source::read(url)? {
            Source::Data(_) => Ok(()),
            Source::Url(url) => Ok(self.check(&url)?),
        }
    }

    fn check(&self, url: &url::Url) -> std::result::Result<(), Rejected> {
        if !matches!(url.scheme(), "http" | "https" | "data") {
            return Err(rejected("Only HTTP(S) and data URLs are allowed"));
        }
        if url.scheme() == "data" {
            return Ok(());
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(rejected("URLs with embedded credentials are not allowed"));
        }
        let host = url
            .host()
            .ok_or_else(|| rejected("URL has no host component"))?;
        if !self.allow_direct_ip && !matches!(host, url::Host::Domain(_)) {
            return Err(rejected("Direct IP access is not allowed"));
        }
        if !self.allow_direct_port && url.port().is_some() {
            return Err(rejected("Direct port access is not allowed"));
        }
        if !self.allow_private_ips {
            let ip_literal = match host {
                url::Host::Domain(domain) => {
                    let lowered = domain.trim_end_matches('.').to_ascii_lowercase();
                    if BLOCKED_HOSTS.contains(&lowered.as_str())
                        || BLOCKED_SUFFIXES.iter().any(|s| lowered.ends_with(s))
                    {
                        return Err(rejected(format!(
                            "Host '{domain}' is blocked (internal name)"
                        )));
                    }
                    None
                }
                url::Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
                url::Host::Ipv6(ip) => Some(IpAddr::V6(ip)),
            };
            if let Some(ip) = ip_literal
                && is_blocked_ip(&ip)
            {
                return Err(rejected(format!("IP literal '{ip}' is in a blocked range")));
            }
        }
        if let Some(allowed) = &self.allowed_media_domains
            && let Some(host_str) = url.host_str()
        {
            let host = host_str.trim_end_matches('.');
            if !allowed
                .iter()
                .any(|d| d.trim_end_matches('.').eq_ignore_ascii_case(host))
            {
                return Err(rejected(format!(
                    "Host '{host_str}' is not in the allowed_media_domains list"
                )));
            }
        }
        Ok(())
    }

    /// Whether a redirect to `next` may be followed. `history_len` is reqwest's
    /// `previous().len()`: the original URL plus the hops followed so far.
    fn check_redirect(
        &self,
        history_len: usize,
        next: &url::Url,
    ) -> std::result::Result<(), Rejected> {
        if history_len > MAX_REDIRECTS {
            return Err(rejected(format!(
                "too many redirects (max={MAX_REDIRECTS})"
            )));
        }
        // A redirect can only continue over HTTP; a `data:` target would never
        // reach the decoder and is a refusal, not a transport error.
        if !matches!(next.scheme(), "http" | "https") {
            return Err(rejected("Redirects must stay on HTTP(S)"));
        }
        self.check(next)
    }
}

/// The first bytes of an `http(s)` resource, from
/// [`MediaFetcher::fetch_prefix`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FetchedPrefix {
    /// The resource from its first byte on: never more than the length asked
    /// for, and the whole resource when it is shorter.
    pub bytes: Vec<u8>,
    /// `true` when the server honored the range (HTTP 206): `bytes` is the
    /// whole body of that reply. `false` when it ignored the `Range` header
    /// and began to send the whole resource (any other 2xx): the read stopped
    /// at the length asked for, and `bytes` is the start of that body.
    pub partial: bool,
}

/// Fetches untrusted `http`, `https` and `data:` media URLs under a
/// [`FetchPolicy`].
///
/// Policy refusals are [`MmError::InvalidInput`](crate::MmError::InvalidInput);
/// an over-cap payload is [`MmError::LimitExceeded`](crate::MmError::LimitExceeded);
/// transport failures, timeouts and HTTP 5xx are
/// [`MmError::Internal`](crate::MmError::Internal). [`FetchFailure::of`] tells
/// a policy refusal from other invalid input and gives the HTTP status of a
/// failed response.
///
/// Build one fetcher and reuse it: the connection pool stays warm, and the
/// policy it was built with is applied to the request, to every redirect hop
/// (revalidated and capped), and to DNS answers (blocked addresses are dropped
/// before reqwest sees them, so rebinding cannot reach one). The pre-flight DNS
/// check that gives an early, clear refusal resolves the name once more than the
/// connection does.
///
/// Call [`fetch`](Self::fetch) and [`fetch_prefix`](Self::fetch_prefix) from a
/// Tokio runtime: they are async, and `fetch` decodes `data:` URLs on Tokio's
/// blocking pool.
#[derive(Clone, Debug)]
pub struct MediaFetcher {
    policy: FetchPolicy,
    client: reqwest::Client,
}

impl MediaFetcher {
    /// Build a fetcher that enforces `policy`.
    pub fn new(policy: FetchPolicy) -> crate::Result<Self> {
        let client = client_builder(&policy)?.build().map_err(|e| {
            crate::MmError::internal_with_source("could not build the http client", e)
        })?;
        Ok(Self { policy, client })
    }

    /// The policy this fetcher enforces.
    pub fn policy(&self) -> &FetchPolicy {
        &self.policy
    }

    /// Synchronous policy check of one URL: scheme, credentials, host form,
    /// port, blocked hostnames and IP literals, domain allowlist. Does not
    /// resolve DNS. The same as [`FetchPolicy::check_url`] on
    /// [`policy`](Self::policy).
    pub fn check_url(&self, url: &str) -> crate::Result<()> {
        self.policy.check_url(url)
    }

    /// [`check_url`](Self::check_url), then, for hostnames, resolve DNS and
    /// refuse if any answer is in a blocked range. A lookup failure is refused
    /// too.
    pub async fn check_url_with_dns(&self, url: &str) -> crate::Result<()> {
        match Source::read(url)? {
            Source::Data(_) => Ok(()),
            Source::Url(url) => self.preflight(&url).await,
        }
    }

    async fn preflight(&self, url: &url::Url) -> crate::Result<()> {
        self.policy.check(url)?;
        if self.policy.allow_private_ips || url.scheme() == "data" {
            return Ok(());
        }
        let Some(url::Host::Domain(host)) = url.host() else {
            return Ok(());
        };
        let port = url.port_or_known_default().unwrap_or(0);
        let answers = tokio::net::lookup_host((host, port)).await.map_err(|e| {
            crate::MmError::internal_with_source(format!("could not resolve host '{host}'"), e)
        })?;
        for answer in answers {
            let ip = answer.ip();
            if is_blocked_ip(&ip) {
                return Err(
                    rejected(format!("Host '{host}' resolves to blocked IP '{ip}'")).into(),
                );
            }
        }
        Ok(())
    }

    /// Fetch one media URL into raw bytes.
    ///
    /// `data:` URLs must be base64, up to `max_data_url_bytes`; they are
    /// decoded on Tokio's blocking pool, which `src` moves to without a copy.
    /// `http(s)` bodies are streamed and stop at `max_bytes`. An empty payload
    /// is an error. The whole fetch is bounded by `timeout`.
    pub async fn fetch(&self, src: String) -> crate::Result<Vec<u8>> {
        within(self.policy.timeout, self.fetch_inner(src)).await
    }

    /// Fetch at most the first `len` bytes of an `http(s)` URL, for a caller
    /// that needs only the start of a resource, such as an image header.
    ///
    /// The request carries `Range: bytes=0-{len - 1}` and runs under the same
    /// policy as [`fetch`](Self::fetch): URL check, DNS pre-flight, redirect
    /// revalidation and DNS filter. The policy's `max_bytes` bounds `len` too.
    ///
    /// [`FetchedPrefix::partial`] tells whether the server honored the range:
    ///
    /// - A 206 is read to its end and must hold no more than `len` bytes. One
    ///   that declares a longer `Content-Length` is an error before any of its
    ///   body is read, and one whose body grows past `len` is an error at the
    ///   chunk that passes it. Neither is cut: a server that answers a range
    ///   with more than the range did not send what was asked for.
    /// - Any other 2xx means the server ignored the range and began to send
    ///   the whole resource. The read stops at `len` bytes and the rest of the
    ///   body is not downloaded.
    ///
    /// In both cases no more than `len` bytes are kept.
    ///
    /// `timeout` replaces the policy's timeout for this call, pre-flight
    /// included; `None` keeps the policy's.
    ///
    /// # Errors
    ///
    /// As [`fetch`](Self::fetch), with the same [`FetchFailure`] causes. Also
    /// [`MmError::InvalidInput`](crate::MmError::InvalidInput), with no
    /// `FetchFailure`, for a `data:` URL (its payload is already with the
    /// caller: decode it with `fetch`), for a `len` of 0, for a 206 whose
    /// `Content-Range` does not start at byte 0, and for a 206 that declares
    /// or sends more than `len` bytes.
    pub async fn fetch_prefix(
        &self,
        src: &str,
        len: usize,
        timeout: Option<Duration>,
    ) -> crate::Result<FetchedPrefix> {
        let limit = timeout.or(self.policy.timeout);
        within(limit, self.fetch_prefix_inner(src, len, timeout)).await
    }

    async fn fetch_prefix_inner(
        &self,
        src: &str,
        len: usize,
        timeout: Option<Duration>,
    ) -> crate::Result<FetchedPrefix> {
        let Source::Url(url) = Source::read(src)? else {
            return Err(crate::MmError::invalid_input(
                "a prefix fetch takes an http(s) URL, not a data: URL",
            ));
        };
        if len == 0 {
            return Err(crate::MmError::invalid_input(
                "a prefix fetch must ask for at least one byte",
            ));
        }
        let cap = self.policy.max_bytes;
        let len = len.min(usize::try_from(cap).unwrap_or(usize::MAX));
        if len == 0 {
            return Err(over_cap(cap));
        }
        self.admit(&url).await?;
        let mut request = self
            .client
            .get(url)
            .header(reqwest::header::RANGE, format!("bytes=0-{}", len - 1));
        if let Some(timeout) = timeout {
            request = request.timeout(timeout);
        }
        let mut response = send(request).await?;
        let partial = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        if partial && !starts_at_byte_zero(&response) {
            return Err(crate::MmError::invalid_input(
                "media url returned a range that does not start at byte 0",
            ));
        }
        let declared = response.content_length();
        if partial
            && let Some(declared) = declared
            && declared > len as u64
        {
            return Err(crate::MmError::invalid_input(format!(
                "media url returned a 206 that declares {declared} bytes, more than the {len} \
                 bytes of the range requested"
            )));
        }
        let mut bytes = Vec::with_capacity(reserve(declared, len as u64));
        if partial {
            // To the end of the body: one with no declared length can still
            // grow past the range.
            while let Some(chunk) = response.chunk().await.map_err(map_reqwest)? {
                let delivered = bytes.len() + chunk.len();
                if delivered > len {
                    return Err(crate::MmError::invalid_input(format!(
                        "media url returned a 206 body of at least {delivered} bytes, more than \
                         the {len} bytes of the range requested"
                    )));
                }
                bytes.extend_from_slice(&chunk);
            }
        } else {
            // The server ignored the range: keep the prefix and hang up.
            while bytes.len() < len
                && let Some(chunk) = response.chunk().await.map_err(map_reqwest)?
            {
                let room = len - bytes.len();
                bytes.extend_from_slice(&chunk[..chunk.len().min(room)]);
            }
        }
        if bytes.is_empty() {
            return Err(empty_body());
        }
        Ok(FetchedPrefix { bytes, partial })
    }

    async fn fetch_inner(&self, src: String) -> crate::Result<Vec<u8>> {
        let url = match Source::read(&src)? {
            Source::Data(range) => {
                let limit = self.policy.max_data_url_bytes;
                return tokio::task::spawn_blocking(move || decode_data_url(&src[range], limit))
                    .await
                    .map_err(|e| {
                        crate::MmError::internal_with_source("data URL decode failed", e)
                    })?;
            }
            Source::Url(url) => url,
        };
        self.admit(&url).await?;
        self.download(url).await
    }

    /// The checks before a request is sent to `url`.
    async fn admit(&self, url: &url::Url) -> crate::Result<()> {
        // Behind the policy's proxy the proxy resolves the destination; a
        // local lookup would refuse hosts only it can resolve. A proxy from
        // the environment may not carry this request, so the lookup stays.
        if self.policy.proxy.is_some() {
            Ok(self.policy.check(url)?)
        } else {
            self.preflight(url).await
        }
    }

    async fn download(&self, url: url::Url) -> crate::Result<Vec<u8>> {
        let mut response = send(self.client.get(url)).await?;
        let cap = self.policy.max_bytes;
        let declared = response.content_length();
        if declared.is_some_and(|n| n > cap) {
            return Err(over_cap(cap));
        }
        let mut body = Vec::with_capacity(reserve(declared, cap));
        while let Some(chunk) = response.chunk().await.map_err(map_reqwest)? {
            if (body.len() as u64).saturating_add(chunk.len() as u64) > cap {
                return Err(over_cap(cap));
            }
            body.extend_from_slice(&chunk);
        }
        if body.is_empty() {
            return Err(empty_body());
        }
        Ok(body)
    }
}

/// Run `work` within `limit`, if there is one.
async fn within<T>(
    limit: Option<Duration>,
    work: impl Future<Output = crate::Result<T>>,
) -> crate::Result<T> {
    match limit {
        Some(limit) => tokio::time::timeout(limit, work)
            .await
            .map_err(|_| crate::MmError::internal("media fetch timed out"))?,
        None => work.await,
    }
}

/// Send `request` and return its response when the status is a 2xx.
async fn send(request: reqwest::RequestBuilder) -> crate::Result<reqwest::Response> {
    let response = request.send().await.map_err(map_reqwest)?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let message = format!("media url returned HTTP {status}");
    let cause = FetchFailure::HttpStatus(status.as_u16());
    // A 3xx here is a redirect reqwest declined to follow (a target it
    // cannot request); like a 4xx it is about the URL, not our server.
    Err(if status.is_client_error() || status.is_redirection() {
        crate::MmError::invalid_input_with_source(message, cause)
    } else {
        crate::MmError::internal_with_source(message, cause)
    })
}

/// The buffer to reserve for a body the server declares as `declared` bytes
/// and the caller reads at most `wanted` bytes of. The declared length is the
/// server's claim and is not trusted with a large up-front allocation.
fn reserve(declared: Option<u64>, wanted: u64) -> usize {
    let bytes = declared.unwrap_or(0).min(wanted).min(MAX_INITIAL_RESERVE);
    usize::try_from(bytes).unwrap_or(0)
}

/// Whether a 206 response starts at the first byte of the resource. A
/// response with no `Content-Range` passes: the header is required, but a
/// server that leaves it out most likely sent the range it was asked for.
fn starts_at_byte_zero(response: &reqwest::Response) -> bool {
    let Some(range) = response.headers().get(reqwest::header::CONTENT_RANGE) else {
        return true;
    };
    range.to_str().is_ok_and(|range| {
        let range = range.trim().to_ascii_lowercase();
        range
            .strip_prefix("bytes")
            .is_some_and(|span| span.trim_start().starts_with("0-"))
    })
}

fn empty_body() -> crate::MmError {
    crate::MmError::invalid_input("media url returned an empty body")
}

/// Decode a base64 `data:` URL whose payload is at most `limit` bytes.
fn decode_data_url(src: &str, limit: usize) -> crate::Result<Vec<u8>> {
    // Look for the comma only within the allowed header, so a long run with
    // no comma costs a bounded scan.
    let window = &src.as_bytes()[..src.len().min(MAX_DATA_URL_HEADER + 1)];
    let (header, payload) = window
        .iter()
        .position(|&b| b == b',')
        .map(|comma| (&src[..comma], &src[comma + 1..]))
        .ok_or_else(|| crate::MmError::invalid_input("invalid media data URL"))?;
    if !header.ends_with(";base64") && !header.to_ascii_lowercase().ends_with(";base64") {
        return Err(crate::MmError::invalid_input(
            "media data URLs must be base64-encoded",
        ));
    }
    if payload.len() > limit {
        return Err(crate::MmError::limit_exceeded(format!(
            "data URL payload of {} bytes exceeds the {limit} byte limit",
            payload.len()
        )));
    }
    let bytes = BASE64
        .decode(payload)
        .map_err(|e| crate::MmError::invalid_input_with_source("invalid base64 in data URL", e))?;
    if bytes.is_empty() {
        return Err(crate::MmError::invalid_input("media data URL is empty"));
    }
    Ok(bytes)
}

/// A media URL read without copying a payload of any size.
enum Source {
    /// A `data:` URL: the byte range of the trimmed URL in the source string,
    /// decoded later from that string.
    Data(std::ops::Range<usize>),
    Url(url::Url),
}

impl Source {
    fn read(src: &str) -> crate::Result<Self> {
        // Like `Url::parse`, ignore leading and trailing C0 controls and spaces.
        let blank = |c: char| c <= ' ';
        let start = src.len() - src.trim_start_matches(blank).len();
        let end = src.trim_end_matches(blank).len().max(start);
        let src = &src[start..end];
        if src
            .get(..5)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"))
        {
            return Ok(Self::Data(start..end));
        }
        // Refuse before `Url::parse` copies the input.
        if src.len() > MAX_URL_BYTES {
            return Err(crate::MmError::invalid_input(format!(
                "media url is longer than {MAX_URL_BYTES} bytes"
            )));
        }
        let url = url::Url::parse(src)
            .map_err(|e| crate::MmError::invalid_input_with_source("invalid media url", e))?;
        // `Url::parse` ignores tabs and newlines inside the scheme, so `da\tta:`
        // gets here as a data URL; only a literal `data:` prefix reaches the
        // bounded decoder, so refuse it rather than hand it to the HTTP client.
        if url.scheme() == "data" {
            return Err(crate::MmError::invalid_input(
                "data URLs must start with \"data:\"",
            ));
        }
        Ok(Self::Url(url))
    }
}

fn over_cap(cap: u64) -> crate::MmError {
    crate::MmError::limit_exceeded(format!("media download exceeds the {cap} byte limit"))
}

/// The reqwest client that enforces `policy`: redirect revalidation, a DNS
/// resolver that drops blocked addresses, the user agent, the request timeout
/// and the policy's proxy (the environment's only with `env_proxy`). No `Referer` is
/// sent on redirects: reqwest's would carry the previous URL's query string,
/// which can hold a presigned token, to the redirect target.
fn client_builder(policy: &FetchPolicy) -> crate::Result<reqwest::ClientBuilder> {
    let proxy = policy.proxy.as_deref().map(parse_proxy).transpose()?;
    let for_redirects = policy.clone();
    let redirects = Policy::custom(move |attempt| {
        match for_redirects.check_redirect(attempt.previous().len(), attempt.url()) {
            Ok(()) => attempt.follow(),
            Err(e) => attempt.error(e),
        }
    });
    let mut builder = reqwest::Client::builder()
        .user_agent(&policy.user_agent)
        .redirect(redirects)
        .referer(false)
        .dns_resolver(Arc::new(BlocklistResolver {
            allow_private_ips: policy.allow_private_ips,
            proxy_host: proxy.as_ref().map(|(host, _)| host.clone()),
        }));
    if let Some(timeout) = policy.timeout {
        builder = builder.timeout(timeout);
    }
    // reqwest defaults to rustls when any crate in the build turns on its `http3`.
    #[cfg(feature = "fetch-native-tls")]
    {
        builder = builder.use_native_tls();
    }
    // An explicit proxy also turns off reqwest's environment lookup, and
    // `Proxy::all` has no `NO_PROXY` exceptions.
    Ok(match proxy {
        Some((_, proxy)) => builder.proxy(proxy),
        // reqwest's own lookup of the proxy variables stays on.
        None if policy.env_proxy => builder,
        None => builder.no_proxy(),
    })
}

/// The policy's proxy URL and its hostname, lowercased without a trailing dot.
/// Errors leave the URL out: it can carry proxy credentials.
fn parse_proxy(proxy: &str) -> crate::Result<(String, reqwest::Proxy)> {
    let invalid =
        || crate::MmError::invalid_input("the fetch policy's proxy is not a valid http(s) URL");
    let url = url::Url::parse(proxy).map_err(|_| invalid())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid());
    }
    let host = url
        .host_str()
        .ok_or_else(invalid)?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let proxy = reqwest::Proxy::all(proxy).map_err(|_| invalid())?;
    Ok((host, proxy))
}

/// Turn a reqwest failure into the crate's taxonomy, recovering a policy
/// refusal that reqwest wrapped (resolver and redirect hooks). The retained
/// error has its URL removed: it can carry query-string tokens.
fn map_reqwest(error: reqwest::Error) -> crate::MmError {
    let error = error.without_url();
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    while let Some(e) = cause {
        if let Some(r) = e.downcast_ref::<Rejected>() {
            return rejected(r.0.clone()).into();
        }
        cause = e.source();
    }
    if error.is_redirect() {
        // reqwest uses this category for malformed redirects too, so do not
        // claim policy was necessarily the cause.
        return crate::MmError::invalid_input_with_source(
            "media url redirect was not followed (blocked destination, redirect limit, or invalid redirect)",
            error,
        );
    }
    crate::MmError::internal_with_source("media fetch failed", error)
}

/// The addresses a hostname may be connected to: every answer when private
/// access is allowed, otherwise only the unblocked ones. No answer left is a
/// refusal.
fn filter_resolved(
    host: &str,
    answers: impl Iterator<Item = SocketAddr>,
    allow_private: bool,
) -> std::result::Result<Vec<SocketAddr>, Rejected> {
    let addrs: Vec<SocketAddr> = if allow_private {
        answers.collect()
    } else {
        answers.filter(|sa| !is_blocked_ip(&sa.ip())).collect()
    };
    if addrs.is_empty() {
        return Err(rejected(format!(
            "no non-blocked addresses for host '{host}'"
        )));
    }
    Ok(addrs)
}

async fn resolve_filtered(
    host: &str,
    allow_private: bool,
) -> Result<Vec<SocketAddr>, Box<dyn std::error::Error + Send + Sync>> {
    // Loopback HTTP fixtures also run in sandboxes without /etc/hosts, so tests
    // answer `localhost` themselves; the answer still goes through the filter below.
    let answers: Vec<SocketAddr> = if cfg!(test) && host == "localhost" {
        vec![SocketAddr::from(([127, 0, 0, 1], 0))]
    } else {
        tokio::net::lookup_host((host, 0_u16)).await?.collect()
    };
    Ok(filter_resolved(host, answers.into_iter(), allow_private)?)
}

/// DNS resolver that drops blocked addresses before reqwest sees them.
/// reqwest calls it for every hostname it connects to, redirect targets
/// included, so DNS rebinding cannot slip a blocked address past the policy.
/// Behind a proxy it only ever resolves the proxy, which may be private.
struct BlocklistResolver {
    allow_private_ips: bool,
    proxy_host: Option<String>,
}

impl BlocklistResolver {
    fn allows_private(&self, host: &str) -> bool {
        self.allow_private_ips
            || self
                .proxy_host
                .as_deref()
                .is_some_and(|proxy| host.trim_end_matches('.').eq_ignore_ascii_case(proxy))
    }
}

impl Resolve for BlocklistResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        let allow_private = self.allows_private(&host);
        Box::pin(async move {
            let addrs = resolve_filtered(&host, allow_private).await?;
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

#[cfg(test)]
mod fetcher_tests {
    use super::*;
    use crate::MmError;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

    fn url(s: &str) -> url::Url {
        url::Url::parse(s).unwrap()
    }

    fn refused(r: std::result::Result<(), Rejected>) -> bool {
        r.is_err()
    }

    fn fetcher(policy: FetchPolicy) -> MediaFetcher {
        MediaFetcher::new(policy).unwrap()
    }

    fn internal() -> MediaFetcher {
        fetcher(FetchPolicy::with_internal_access(true))
    }

    /// The typed cause of a failed call, read the way a caller reads it.
    fn cause<T>(r: &crate::Result<T>) -> Option<FetchFailure> {
        FetchFailure::of(r.as_ref().err().expect("the call must fail"))
    }

    /// Serve `handler(request_path)` as the raw bytes of an HTTP response to
    /// every connection on a loopback port; the counter records connections.
    async fn serve(
        handler: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        let connections = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&connections);
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                counted.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(answer(socket, Arc::clone(&handler)));
            }
        });
        (addr, connections)
    }

    /// Like [`serve`], over TLS with a certificate for 127.0.0.1 that a new
    /// CA issued. Returns the address and the CA's certificate.
    async fn serve_tls(
        handler: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> (SocketAddr, reqwest::Certificate) {
        let mut ca = rcgen::CertificateParams::default();
        ca.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        // rcgen gives both certificates one default name, and OpenSSL takes a
        // certificate whose issuer name is its own subject as self-signed.
        ca.distinguished_name
            .push(rcgen::DnType::CommonName, "fetch test CA");
        let ca =
            rcgen::CertifiedIssuer::self_signed(ca, rcgen::KeyPair::generate().unwrap()).unwrap();
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(["127.0.0.1".to_owned()])
            .unwrap()
            .signed_by(&key, &ca)
            .unwrap();
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            rustls::pki_types::PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let (acceptor, handler) = (acceptor.clone(), Arc::clone(&handler));
                tokio::spawn(async move {
                    if let Ok(socket) = acceptor.accept(socket).await {
                        answer(socket, handler).await;
                    }
                });
            }
        });
        (addr, reqwest::Certificate::from_der(ca.der()).unwrap())
    }

    async fn answer(
        mut socket: impl AsyncRead + AsyncWrite + Unpin,
        handler: Arc<impl Fn(&str) -> Vec<u8>>,
    ) {
        let Some(request) = read_request(&mut socket).await else {
            return;
        };
        let _ = socket.write_all(&handler(path_of(&request))).await;
        let _ = socket.shutdown().await;
    }

    /// The head of one HTTP request.
    async fn read_request(socket: &mut (impl AsyncRead + Unpin)) -> Option<String> {
        let mut request = Vec::new();
        let mut buf = [0u8; 1024];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => return None,
                Ok(n) => request.extend_from_slice(&buf[..n]),
            }
        }
        Some(String::from_utf8_lossy(&request).into_owned())
    }

    fn path_of(request: &str) -> &str {
        request.split_whitespace().nth(1).unwrap_or("/")
    }

    /// The last byte a request's `Range: bytes=0-N` header asks for.
    fn range_end(request: &str) -> Option<usize> {
        let (_, range) = request
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("range"))?;
        range.trim().strip_prefix("bytes=0-")?.parse().ok()
    }

    /// Serve `resource` the way an origin with range support does: a 206 with
    /// the bytes a `Range: bytes=0-N` request asks for, else all of it.
    fn ranged(resource: &[u8], request: &str) -> Vec<u8> {
        let Some(end) = range_end(request) else {
            return ok(resource);
        };
        let end = end.min(resource.len() - 1);
        let content_range = format!("0-{end}/{}", resource.len());
        partial_content(&resource[..=end], Some(&content_range))
    }

    fn partial_content(body: &[u8], content_range: Option<&str>) -> Vec<u8> {
        let content_range = content_range
            .map(|range| format!("Content-Range: bytes {range}\r\n"))
            .unwrap_or_default();
        let mut r = format!(
            "HTTP/1.1 206 Partial Content\r\n{content_range}Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        r.extend_from_slice(body);
        r
    }

    /// The message of a call that must fail as `InvalidInput`.
    fn invalid_input<T: std::fmt::Debug>(r: &crate::Result<T>) -> &str {
        match r {
            Err(MmError::InvalidInput { message, .. }) => message,
            other => panic!("not InvalidInput: {other:?}"),
        }
    }

    /// A 206 with no declared length: `range` as one chunk, then one byte more.
    fn growing_content(range: &[u8], content_range: &str) -> Vec<u8> {
        let mut r = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {content_range}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
            range.len()
        )
        .into_bytes();
        r.extend_from_slice(range);
        r.extend_from_slice(b"\r\n1\r\n!\r\n0\r\n\r\n");
        r
    }

    /// An origin for the prefix tests. It records the `Range` end of each
    /// request and serves `resource` at these paths: `/ranged` honors the
    /// range, `/hop` redirects there, `/whole` ignores the range, `/too-much`
    /// answers 206 with the whole resource, `/grows` answers 206 with no
    /// declared length and one byte past the range, `/elsewhere` answers with
    /// another range, `/bare` leaves out `Content-Range`, `/unsatisfiable` is a
    /// 416.
    async fn serve_prefixes(resource: Vec<u8>) -> (SocketAddr, Arc<Mutex<Vec<Option<usize>>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&asked);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let Some(request) = read_request(&mut socket).await else {
                    continue;
                };
                record.lock().unwrap().push(range_end(&request));
                let total = resource.len();
                let end = range_end(&request).unwrap_or(0).min(total - 1);
                let response = match path_of(&request) {
                    "/ranged" => ranged(&resource, &request),
                    "/hop" => redirect("/ranged"),
                    "/whole" => ok(&resource),
                    "/too-much" => {
                        partial_content(&resource, Some(&format!("0-{}/{total}", total - 1)))
                    }
                    "/grows" => growing_content(&resource[..=end], &format!("0-{end}/{total}")),
                    "/elsewhere" => {
                        partial_content(&resource[8..16], Some(&format!("8-15/{total}")))
                    }
                    "/bare" => partial_content(&resource[..=end], None),
                    "/unsatisfiable" => status("416 Range Not Satisfiable"),
                    _ => status("404 Not Found"),
                };
                let _ = socket.write_all(&response).await;
                let _ = socket.shutdown().await;
            }
        });
        (addr, asked)
    }

    fn ok(body: &[u8]) -> Vec<u8> {
        let mut r = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        r.extend_from_slice(body);
        r
    }

    fn status(code: &str) -> Vec<u8> {
        format!("HTTP/1.1 {code}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").into_bytes()
    }

    fn redirect(to: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .into_bytes()
    }

    #[test]
    fn only_http_https_and_data_schemes_pass() {
        let p = FetchPolicy::default();
        for u in [
            "http://example.com/a.jpg",
            "https://example.com/a.jpg",
            "data:image/png;base64,AAAA",
        ] {
            assert!(p.check(&url(u)).is_ok(), "{u}");
        }
        for u in [
            "ftp://example.com/a",
            "file:///etc/passwd",
            "gopher://example.com/",
        ] {
            assert!(refused(p.check(&url(u))), "{u}");
        }
    }

    #[test]
    fn embedded_credentials_are_refused() {
        let p = FetchPolicy::default();
        for u in ["http://user:pw@example.com/a", "http://user@example.com/a"] {
            assert!(refused(p.check(&url(u))), "{u}");
        }
    }

    #[test]
    fn direct_ip_and_port_are_refused_by_default() {
        let p = FetchPolicy::default();
        assert!(refused(p.check(&url("http://203.0.113.5/a"))));
        assert!(refused(p.check(&url("http://[2606:4700::1111]/a"))));
        assert!(refused(p.check(&url("http://example.com:8080/a"))));
        let direct = FetchPolicy {
            allow_direct_ip: true,
            allow_direct_port: true,
            ..FetchPolicy::default()
        };
        assert!(direct.check(&url("http://8.8.8.8:8080/a")).is_ok());
        assert!(refused(direct.check(&url("http://10.0.0.1/a"))));
        assert!(refused(
            direct.check(&url("http://169.254.169.254/latest/meta-data"))
        ));
        assert!(refused(direct.check(&url("http://[::1]/a"))));
    }

    #[test]
    fn numeric_spellings_of_loopback_are_normalised_then_refused() {
        let p = FetchPolicy {
            allow_direct_ip: true,
            ..FetchPolicy::default()
        };
        for u in [
            "http://2130706433/",
            "http://0x7f.1/",
            "http://127.1/",
            "http://0177.0.0.1/",
            "http://[::ffff:7f00:1]/",
            "http://[::ffff:127.0.0.1]/",
        ] {
            assert!(refused(p.check(&url(u))), "{u}");
        }
    }

    #[test]
    fn blocked_hostnames_and_suffixes_are_refused_however_spelled() {
        let p = FetchPolicy::default();
        for u in [
            "http://localhost/a",
            "http://LOCALHOST/a",
            "http://localhost./a",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://kubernetes.default.svc/a",
            "http://app.localhost/a",
            "http://printer.local/a",
            "http://db.corp.internal/a",
            "http://host.localdomain/a",
            "http://broadcasthost/a",
        ] {
            assert!(refused(p.check(&url(u))), "{u}");
        }
        let on_prem = FetchPolicy::with_internal_access(true);
        assert!(on_prem.check(&url("http://localhost/a")).is_ok());
        assert!(on_prem.check(&url("http://db.corp.internal/a")).is_ok());
    }

    #[test]
    fn blocked_ranges() {
        for ip in [
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "127.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "192.88.99.1",
            "192.31.196.1",
            "192.52.193.1",
            "::1",
            "::",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ] {
            assert!(is_blocked_ip(&ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "172.32.0.1",
            "2606:4700::1111",
        ] {
            assert!(!is_blocked_ip(&ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn ipv6_forms_that_reach_ipv4_are_blocked() {
        for ip in [
            "64:ff9b::7f00:1",                      // NAT64 to 127.0.0.1
            "64:ff9b::a00:1",                       // NAT64 to 10.0.0.1
            "64:ff9b::a9fe:a9fe",                   // NAT64 to 169.254.169.254
            "64:ff9b:1::a00:1",                     // local-use NAT64
            "2002:7f00:1::",                        // 6to4 of 127.0.0.1
            "2001:0:4136:e378:8000:63bf:3fff:fdd2", // Teredo
            "::7f00:1",                             // IPv4-compatible
            "fec0::1",                              // site-local
            "100::1",                               // discard
            "2001:db8::1",                          // documentation
            "::ffff:0:7f00:1",                      // SIIT of 127.0.0.1
            "2001:10::1",                           // ORCHID
            "5f00::1",                              // SRv6
        ] {
            assert!(is_blocked_ip(&ip.parse().unwrap()), "{ip}");
        }
        // NAT64 to a public address stays reachable.
        assert!(!is_blocked_ip(&"64:ff9b::808:808".parse().unwrap()));
    }

    #[test]
    fn domain_allowlist_ignores_case_and_trailing_dot() {
        let p = FetchPolicy {
            allowed_media_domains: Some(["CDN.Example.com".to_string()].into()),
            ..FetchPolicy::default()
        };
        assert!(p.check(&url("https://cdn.example.com/a.jpg")).is_ok());
        assert!(p.check(&url("https://cdn.example.com./a.jpg")).is_ok());
        assert!(refused(p.check(&url("https://evil.example.org/a.jpg"))));
        // data: URLs carry no host and are not subject to the allowlist.
        assert!(p.check(&url("data:image/png;base64,AAAA")).is_ok());
    }

    #[test]
    fn redirect_history_counts_the_original_url() {
        let p = FetchPolicy {
            allow_direct_ip: true,
            ..FetchPolicy::default()
        };
        let public = url("http://8.8.8.8/a");
        // reqwest's `previous()` is the original plus the hops followed: with
        // MAX_REDIRECTS = 3, the third redirect arrives with a history of 3.
        assert!(p.check_redirect(1, &public).is_ok());
        assert!(p.check_redirect(MAX_REDIRECTS, &public).is_ok());
        assert!(p.check_redirect(MAX_REDIRECTS + 1, &public).is_err());
        for blocked in [
            "http://169.254.169.254/x",
            "http://localhost/x",
            "data:image/png;base64,AAAA",
        ] {
            assert!(p.check_redirect(1, &url(blocked)).is_err(), "{blocked}");
        }
    }

    #[test]
    fn dns_answers_in_blocked_ranges_are_dropped() {
        let sa = |s: &str| -> SocketAddr { format!("{s}:0").parse().unwrap() };
        let mixed = [sa("10.0.0.5"), sa("93.184.216.34")];
        let kept = filter_resolved("h", mixed.iter().copied(), false).unwrap();
        assert_eq!(kept, vec![sa("93.184.216.34")]);
        // Every answer blocked: refuse rather than fall back to one.
        assert!(filter_resolved("h", [sa("127.0.0.1")].into_iter(), false).is_err());
        // Private access allowed: nothing is dropped.
        assert_eq!(
            filter_resolved("h", mixed.iter().copied(), true)
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn resolver_refuses_a_name_that_resolves_to_loopback() {
        // Use the loopback fixture through the same filter as reqwest's resolver hook.
        let err = resolve_filtered("localhost", false).await.unwrap_err();
        assert!(err.downcast_ref::<Rejected>().is_some(), "{err}");
        assert!(
            !resolve_filtered("localhost", true)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn data_urls_decode_and_are_bounded() {
        let f = fetcher(FetchPolicy::default());
        assert_eq!(
            f.fetch("data:image/png;base64,dGVzdA==".to_string())
                .await
                .unwrap(),
            b"test"
        );
        // Leading and trailing spaces are ignored, as `Url::parse` ignores them.
        assert_eq!(
            f.fetch("  DATA:image/png;BASE64,dGVzdA==\n".to_string())
                .await
                .unwrap(),
            b"test"
        );
        let too_long_header = format!("data:{};base64,dGVzdA==", "x".repeat(MAX_DATA_URL_HEADER));
        for bad in [
            "data:image/png;base64,",     // empty payload
            "data:image/png,hello",       // not base64
            "data:image/png;base64,!!!!", // invalid base64
            "data:image/png;base64",      // no comma
            too_long_header.as_str(),     // header far past the limit
        ] {
            let r = f.fetch(bad.to_string()).await;
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{bad:.40}: {r:?}"
            );
        }
        let small = fetcher(FetchPolicy {
            max_data_url_bytes: 4,
            ..FetchPolicy::default()
        });
        let r = small
            .fetch("data:image/png;base64,dGVzdA==".to_string())
            .await;
        assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
    }

    #[tokio::test]
    async fn fetches_over_http_and_maps_failures() {
        let (addr, _) = serve(|path| match path {
            "/ok" => ok(b"payload"),
            "/missing" => status("404 Not Found"),
            "/boom" => status("500 Internal Server Error"),
            "/empty" => ok(b""),
            _ => status("400 Bad Request"),
        })
        .await;
        let f = internal();
        let get = |p: &str| format!("http://{addr}{p}");
        assert_eq!(f.fetch(get("/ok")).await.unwrap(), b"payload");
        let r = f.fetch(get("/missing")).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "404: {r:?}");
        let r = f.fetch(get("/boom")).await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "500: {r:?}");
        let r = f.fetch(get("/empty")).await;
        assert!(
            matches!(r, Err(MmError::InvalidInput { .. })),
            "empty: {r:?}"
        );
    }

    #[tokio::test]
    async fn a_failed_response_carries_its_http_status() {
        let (addr, _) = serve(|path| match path {
            "/forbidden" => status("403 Forbidden"),
            "/missing" => status("404 Not Found"),
            "/busy" => status("503 Service Unavailable"),
            // reqwest does not follow this one and hands back the 302.
            "/moved" => redirect("data:image/png;base64,dGVzdA=="),
            _ => ok(b"payload"),
        })
        .await;
        let f = internal();
        for (path, code, invalid_input) in [
            ("/forbidden", 403, true),
            ("/missing", 404, true),
            ("/moved", 302, true),
            ("/busy", 503, false),
        ] {
            let r = f.fetch(format!("http://{addr}{path}")).await;
            assert_eq!(
                cause(&r),
                Some(FetchFailure::HttpStatus(code)),
                "{path}: {r:?}"
            );
            // The variant is the one these statuses had before the cause.
            assert_eq!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                invalid_input,
                "{path}: {r:?}"
            );
            assert_eq!(
                matches!(r, Err(MmError::Internal { .. })),
                !invalid_input,
                "{path}: {r:?}"
            );
        }
        // The cause is found through an error that wraps the fetcher's.
        let inner = f.fetch(format!("http://{addr}/missing")).await.unwrap_err();
        let outer = MmError::internal_with_source("image part 2", inner);
        assert_eq!(
            FetchFailure::of(&outer),
            Some(FetchFailure::HttpStatus(404))
        );
    }

    #[tokio::test]
    async fn a_policy_refusal_is_told_from_other_failures() {
        // Refused before any request, by `fetch` and by `check_url` alike.
        let strict = fetcher(FetchPolicy::default());
        for refused in [
            "http://localhost/a",
            "http://db.corp.internal/a",
            "http://user:pw@example.com/a",
            "http://203.0.113.5/a",
            "http://example.com:8080/a",
            "ftp://example.com/a",
        ] {
            let r = strict.fetch(refused.to_string()).await;
            assert_eq!(
                cause(&r),
                Some(FetchFailure::PolicyRefused),
                "{refused}: {r:?}"
            );
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{refused}: {r:?}"
            );
            assert_eq!(
                cause(&strict.check_url(refused)),
                Some(FetchFailure::PolicyRefused),
                "{refused}"
            );
        }

        // Refused by the redirect hook: a target off the allowlist, and one
        // redirect too many.
        let (addr, _) = serve(|path| match path {
            "/out" => redirect("http://elsewhere.example/x"),
            "/loop" => redirect("/loop"),
            "/empty" => ok(b""),
            _ => ok(&[7u8; 64]),
        })
        .await;
        let guarded = fetcher(FetchPolicy {
            allowed_media_domains: Some(["127.0.0.1".to_string()].into()),
            max_bytes: 16,
            ..FetchPolicy::with_internal_access(true)
        });
        let get = |p: &str| format!("http://{addr}{p}");
        for path in ["/out", "/loop"] {
            let r = guarded.fetch(get(path)).await;
            assert_eq!(
                cause(&r),
                Some(FetchFailure::PolicyRefused),
                "{path}: {r:?}"
            );
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{path}: {r:?}"
            );
        }

        // Other failures, invalid input included, are not policy refusals.
        let long = format!("http://example.com/{}", "a".repeat(MAX_URL_BYTES));
        for other in [
            "not a url".to_string(),
            long,
            "data:image/png,hello".to_string(),
            "data:image/png;base64,!!!!".to_string(),
            get("/empty"),
            get("/over-the-cap"),
        ] {
            let r = guarded.fetch(other.clone()).await;
            assert_eq!(cause(&r), None, "{other:.40}: {r:?}");
        }
    }

    #[tokio::test]
    async fn a_transport_failure_keeps_its_io_source() {
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let err = internal()
            .fetch(format!("http://127.0.0.1:{port}/m"))
            .await
            .unwrap_err();
        assert!(matches!(err, MmError::Internal { .. }), "{err:?}");
        assert_eq!(FetchFailure::of(&err), None);
        // A caller classifies the operating system's error from the chain.
        let mut cause = std::error::Error::source(&err);
        let mut io = None;
        while let Some(c) = cause {
            io = io.or(c.downcast_ref::<std::io::Error>());
            cause = c.source();
        }
        let io = io.expect("no std::io::Error in the source chain");
        assert_eq!(io.kind(), std::io::ErrorKind::ConnectionRefused, "{io:?}");
        assert!(io.raw_os_error().is_some(), "{io:?}");
    }

    #[tokio::test]
    async fn policy_refusal_makes_no_connection() {
        let (addr, connections) = serve(|_| ok(b"secret")).await;
        let f = fetcher(FetchPolicy::default());
        let r = f.fetch(format!("http://{addr}/ok")).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        let r = f.fetch("http://user:pw@example.com/".to_string()).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(connections.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn body_over_the_cap_stops_the_download() {
        let big = vec![7u8; 4096];
        let declared = big.clone();
        let (addr, _) = serve(move |path| {
            if path == "/declared" {
                ok(&declared)
            } else {
                // No Content-Length: the cap must still stop the read.
                let mut r = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
                r.extend_from_slice(&declared);
                r
            }
        })
        .await;
        let f = fetcher(FetchPolicy {
            max_bytes: 1024,
            ..FetchPolicy::with_internal_access(true)
        });
        for p in ["/declared", "/streamed"] {
            let r = f.fetch(format!("http://{addr}{p}")).await;
            assert!(
                matches!(r, Err(MmError::LimitExceeded { .. })),
                "{p}: {r:?}"
            );
        }
        let roomy = fetcher(FetchPolicy {
            max_bytes: 4096,
            ..FetchPolicy::with_internal_access(true)
        });
        assert_eq!(
            roomy
                .fetch(format!("http://{addr}/declared"))
                .await
                .unwrap(),
            big
        );
    }

    #[tokio::test]
    async fn a_server_that_never_answers_hits_the_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock); // accept, then say nothing
            }
        });
        let f = fetcher(FetchPolicy {
            timeout: Some(Duration::from_millis(200)),
            ..FetchPolicy::with_internal_access(true)
        });
        let started = std::time::Instant::now();
        let r = f.fetch(format!("http://{addr}/slow")).await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(150),
            "failed early after {waited:?}"
        );
        assert!(waited < Duration::from_secs(5), "{waited:?}");
    }

    #[tokio::test]
    async fn a_prefix_fetch_reads_the_range_it_asks_for() {
        let resource: Vec<u8> = (0..=255u8).cycle().take(10_000).collect();
        let (addr, asked) = serve_prefixes(resource.clone()).await;
        let f = internal();
        let get = |p: &str| format!("http://{addr}{p}");

        let got = f.fetch_prefix(&get("/ranged"), 4096, None).await.unwrap();
        assert!(got.partial);
        assert_eq!(got.bytes, resource[..4096]);
        // A resource shorter than the prefix comes whole.
        let got = f.fetch_prefix(&get("/ranged"), 65536, None).await.unwrap();
        assert!(got.partial);
        assert_eq!(got.bytes, resource);
        // The range goes to the redirect target too.
        let got = f.fetch_prefix(&get("/hop"), 16, None).await.unwrap();
        assert!(got.partial);
        assert_eq!(got.bytes, resource[..16]);
        // A 206 without `Content-Range` is taken as the range asked for.
        let got = f.fetch_prefix(&get("/bare"), 16, None).await.unwrap();
        assert!(got.partial);
        assert_eq!(got.bytes, resource[..16]);
        assert_eq!(
            *asked.lock().unwrap(),
            [Some(4095), Some(65535), Some(15), Some(15), Some(15)]
        );

        // The policy's download cap bounds the prefix.
        let capped = fetcher(FetchPolicy {
            max_bytes: 8,
            ..FetchPolicy::with_internal_access(true)
        });
        let got = capped.fetch_prefix(&get("/ranged"), 4096, None).await;
        assert_eq!(got.unwrap().bytes, resource[..8]);
        assert_eq!(asked.lock().unwrap().last(), Some(&Some(7)));
    }

    #[tokio::test]
    async fn a_prefix_fetch_never_keeps_more_than_it_asked_for() {
        let resource: Vec<u8> = (0..=255u8).cycle().take(10_000).collect();
        let (addr, _) = serve_prefixes(resource.clone()).await;
        let f = internal();
        let get = |p: &str| format!("http://{addr}{p}");

        // The server ignores the range: the caller is told, and still gets
        // the first bytes and no more.
        let got = f.fetch_prefix(&get("/whole"), 4096, None).await.unwrap();
        assert!(!got.partial);
        assert_eq!(got.bytes, resource[..4096]);
        // A 206 that declares more than the range is refused, not cut. It is
        // no policy refusal.
        let r = f.fetch_prefix(&get("/too-much"), 4096, None).await;
        assert_eq!(
            invalid_input(&r),
            "media url returned a 206 that declares 10000 bytes, more than the 4096 bytes of the \
             range requested"
        );
        assert_eq!(cause(&r), None);
        // So is a 206 with no declared length whose body grows past the range.
        let r = f.fetch_prefix(&get("/grows"), 16, None).await;
        assert_eq!(
            invalid_input(&r),
            "media url returned a 206 body of at least 17 bytes, more than the 16 bytes of the \
             range requested"
        );
        assert_eq!(cause(&r), None);
        // A 206 for another range is not the start of the resource.
        let r = f.fetch_prefix(&get("/elsewhere"), 4096, None).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        assert_eq!(cause(&r), None);
    }

    #[tokio::test]
    async fn a_prefix_fetch_refuses_a_declared_length_before_the_body() {
        // This server declares 10,000 bytes for a range of 4,096 and sends no
        // body, so the call returns only if the declared length is enough.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_request(&mut socket).await.unwrap();
            let head = "HTTP/1.1 206 Partial Content\r\nContent-Length: 10000\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            // The connection stays open, with no body, past the end of the test.
            tokio::time::sleep(Duration::from_secs(120)).await;
        });
        let f = fetcher(FetchPolicy {
            timeout: Some(Duration::from_secs(60)),
            ..FetchPolicy::with_internal_access(true)
        });
        let src = format!("http://{addr}/declared");
        let r = tokio::time::timeout(Duration::from_secs(10), f.fetch_prefix(&src, 4096, None))
            .await
            .expect("the call waits for a body");
        assert!(invalid_input(&r).contains("declares 10000 bytes"), "{r:?}");
        assert_eq!(cause(&r), None);
    }

    #[tokio::test]
    async fn a_prefix_fetch_stops_reading_a_body_that_never_ends() {
        // This server ignores the range and streams until the client hangs
        // up, so the call returns only if it stops reading at the prefix.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_request(&mut socket).await.unwrap();
            let head = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n";
            socket.write_all(head).await.unwrap();
            let mut sent = 0_u64;
            while socket.write_all(&[7u8; 4096]).await.is_ok() {
                sent += 4096;
            }
            sent
        });
        let f = fetcher(FetchPolicy {
            timeout: Some(Duration::from_secs(10)),
            ..FetchPolicy::with_internal_access(true)
        });
        let src = format!("http://{addr}/endless");
        let got = f.fetch_prefix(&src, 4096, None).await.unwrap();
        assert!(!got.partial);
        assert_eq!(got.bytes, vec![7u8; 4096]);
        // The connection is closed, not drained: the server's writes fail.
        let sent = tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server is still streaming")
            .unwrap();
        assert!(sent < 64 << 20, "{sent} bytes were streamed");
    }

    #[tokio::test]
    async fn a_prefix_fetch_fails_as_a_fetch_does() {
        let (addr, asked) = serve_prefixes(vec![7u8; 64]).await;
        let get = |p: &str| format!("http://{addr}{p}");
        let f = internal();
        for (path, code) in [("/missing", 404), ("/unsatisfiable", 416)] {
            let r = f.fetch_prefix(&get(path), 16, None).await;
            assert_eq!(
                cause(&r),
                Some(FetchFailure::HttpStatus(code)),
                "{path}: {r:?}"
            );
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{path}: {r:?}"
            );
        }
        let requests = asked.lock().unwrap().len();

        // Not a ranged request: a data: URL, no bytes, a malformed URL.
        for (src, len) in [
            ("data:image/png;base64,dGVzdA==".to_string(), 16),
            (get("/ranged"), 0),
            ("not a url".to_string(), 16),
        ] {
            let r = f.fetch_prefix(&src, len, None).await;
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{src}: {r:?}"
            );
            assert_eq!(cause(&r), None, "{src}: {r:?}");
        }
        // The policy refuses the URL, and a redirect target, as for `fetch`.
        let strict = fetcher(FetchPolicy::default());
        let r = strict.fetch_prefix(&get("/ranged"), 16, None).await;
        assert_eq!(cause(&r), Some(FetchFailure::PolicyRefused), "{r:?}");
        let (origin, _) = serve(|_| redirect("http://elsewhere.example/x")).await;
        let guarded = fetcher(FetchPolicy {
            allowed_media_domains: Some(["127.0.0.1".to_string()].into()),
            ..FetchPolicy::with_internal_access(true)
        });
        let r = guarded
            .fetch_prefix(&format!("http://{origin}/out"), 16, None)
            .await;
        assert_eq!(cause(&r), Some(FetchFailure::PolicyRefused), "{r:?}");
        assert_eq!(asked.lock().unwrap().len(), requests);
    }

    #[tokio::test]
    async fn a_prefix_fetch_timeout_replaces_the_policy_timeout() {
        // This server answers each request after 300 ms.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    if let Some(request) = read_request(&mut socket).await {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        let _ = socket.write_all(&ranged(&[7u8; 64], &request)).await;
                    }
                });
            }
        });
        let src = format!("http://{addr}/slow");
        let patient = internal();
        assert_eq!(patient.policy().timeout, Some(Duration::from_secs(30)));
        let r = patient
            .fetch_prefix(&src, 16, Some(Duration::from_millis(50)))
            .await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        let r = patient.fetch_prefix(&src, 16, None).await;
        assert_eq!(r.unwrap().bytes.len(), 16);

        // A longer per-call timeout outlasts a short policy timeout.
        let hasty = fetcher(FetchPolicy {
            timeout: Some(Duration::from_millis(50)),
            ..FetchPolicy::with_internal_access(true)
        });
        let r = hasty.fetch_prefix(&src, 16, None).await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        let r = hasty
            .fetch_prefix(&src, 16, Some(Duration::from_secs(10)))
            .await;
        assert_eq!(r.unwrap().bytes.len(), 16);
    }

    #[tokio::test]
    async fn redirects_follow_three_hops_and_refuse_a_fourth() {
        let (addr, _) = serve(|path| match path {
            "/a3" => redirect("/a2"),
            "/a2" => redirect("/a1"),
            "/a1" => redirect("/done"),
            "/b4" => redirect("/a3"),
            "/done" => ok(b"arrived"),
            _ => status("404 Not Found"),
        })
        .await;
        let f = internal();
        assert_eq!(
            f.fetch(format!("http://{addr}/a3")).await.unwrap(),
            b"arrived"
        );
        let r = f.fetch(format!("http://{addr}/b4")).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        assert!(format!("{r:?}").contains("too many redirects"), "{r:?}");
    }

    #[tokio::test]
    async fn a_proxy_on_a_private_address_carries_every_request() {
        let asked = Arc::new(Mutex::new(Vec::<String>::new()));
        let record = Arc::clone(&asked);
        let (addr, _) = serve(move |target| {
            record.lock().unwrap().push(target.to_string());
            ok(b"via proxy")
        })
        .await;
        // A default policy: private addresses refused, yet the proxy at
        // localhost is reached, and the target (a `.test` name, which no
        // resolver answers) is resolved by the proxy, not locally.
        let f = fetcher(FetchPolicy {
            proxy: Some(format!("http://localhost:{}", addr.port())),
            ..FetchPolicy::default()
        });
        let r = f
            .fetch("http://media.example.test/clip.mp4".to_string())
            .await;
        assert_eq!(r.unwrap(), b"via proxy");
        assert_eq!(
            *asked.lock().unwrap(),
            ["http://media.example.test/clip.mp4"]
        );
    }

    #[tokio::test]
    async fn behind_a_proxy_the_url_policy_still_applies() {
        let (addr, connections) = serve(|_| ok(b"via proxy")).await;
        let f = fetcher(FetchPolicy {
            proxy: Some(format!("http://localhost:{}", addr.port())),
            ..FetchPolicy::default()
        });
        for blocked in ["http://localhost/x", "http://169.254.169.254/x"] {
            let r = f.fetch(blocked.to_string()).await;
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{blocked}: {r:?}"
            );
        }
        assert_eq!(connections.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn only_the_proxy_host_may_resolve_to_a_private_address() {
        let resolver = BlocklistResolver {
            allow_private_ips: false,
            proxy_host: Some("proxy.corp".to_string()),
        };
        assert!(resolver.allows_private("proxy.corp"));
        assert!(resolver.allows_private("PROXY.corp."));
        assert!(!resolver.allows_private("other.corp"));
        assert!(!resolver.allows_private("proxy.corp.evil.example"));
        let direct = BlocklistResolver {
            allow_private_ips: false,
            proxy_host: None,
        };
        assert!(!direct.allows_private("proxy.corp"));
    }

    #[test]
    fn an_invalid_proxy_is_refused_without_echoing_it() {
        for proxy in [
            "not a url",
            "ftp://user:SENTINEL_SECRET@proxy.corp",
            "http://",
        ] {
            let r = MediaFetcher::new(FetchPolicy {
                proxy: Some(proxy.to_string()),
                ..FetchPolicy::default()
            });
            let Err(err) = r else {
                panic!("{proxy} was accepted");
            };
            assert!(matches!(err, MmError::InvalidInput { .. }), "{err:?}");
            assert!(!format!("{err} {err:?}").contains("SENTINEL_SECRET"));
        }
    }

    #[test]
    fn debug_output_does_not_print_proxy_credentials() {
        let policy = FetchPolicy {
            proxy: Some("http://proxy-user:SENTINEL_SECRET@proxy.corp:3128".to_string()),
            ..FetchPolicy::default()
        };
        let f = MediaFetcher::new(policy.clone()).unwrap();
        for printed in [
            format!("{policy:?}"),
            format!("{policy:#?}"),
            format!("{f:?}"),
            format!("{f:#?}"),
        ] {
            assert!(printed.contains("<redacted>"), "{printed}");
            assert!(!printed.contains("SENTINEL_SECRET"), "{printed}");
            assert!(!printed.contains("proxy-user"), "{printed}");
            // `proxy-user:SENTINEL_SECRET` as a Basic auth header would carry it.
            assert!(
                !printed.contains("cHJveHktdXNlcjpTRU5USU5FTF9TRUNSRVQ="),
                "{printed}"
            );
        }
    }

    #[tokio::test]
    async fn redirects_do_not_send_a_referer() {
        // The redirect target, on another host name, records each request.
        let target = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = target.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let record = Arc::clone(&seen);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = target.accept().await {
                let mut request = Vec::new();
                let mut buf = [0u8; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    match socket.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => request.extend_from_slice(&buf[..n]),
                    }
                }
                record
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&request).to_ascii_lowercase());
                let _ = socket.write_all(&ok(b"arrived")).await;
            }
        });
        let (addr, _) = serve(move |_| redirect(&format!("http://localhost:{port}/media"))).await;
        let r = internal()
            .fetch(format!("http://{addr}/start?token=SENTINEL_SECRET"))
            .await;
        assert_eq!(r.unwrap(), b"arrived");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(!seen[0].contains("referer"), "{}", seen[0]);
        assert!(!seen[0].contains("sentinel_secret"), "{}", seen[0]);
    }

    #[tokio::test]
    async fn redirect_to_a_data_url_is_a_refusal() {
        // reqwest will not follow a non-HTTP target: it returns the 302, which is
        // reported as the caller's problem, and nothing is decoded or requested.
        let (addr, connections) = serve(|_| redirect("data:image/png;base64,dGVzdA==")).await;
        let r = internal().fetch(format!("http://{addr}/x")).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        assert!(format!("{r:?}").contains("302"), "{r:?}");
        assert_eq!(connections.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn redirect_to_a_disallowed_destination_is_refused_without_a_request() {
        // The origin (127.0.0.1) is on the allowlist; it redirects to 127.0.0.2,
        // which is not. The redirect hook must refuse the hop, and the target
        // must never see a request.
        let hits = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen = Arc::clone(&hits);
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let origin = tokio::net::TcpListener::bind(("127.0.0.1", port))
            .await
            .unwrap();
        let victim = tokio::net::TcpListener::bind(("127.0.0.2", port))
            .await
            .unwrap();
        let to_victim = redirect(&format!("http://127.0.0.2:{port}/secret"));
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = origin.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock.write_all(&to_victim).await;
                let _ = sock.shutdown().await;
            }
        });
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = victim.accept().await {
                let mut buf = [0u8; 1024];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let _ = sock.write_all(&ok(b"secret")).await;
            }
        });
        let guarded = fetcher(FetchPolicy {
            allowed_media_domains: Some(["127.0.0.1".to_string()].into()),
            ..FetchPolicy::with_internal_access(true)
        });
        let r = guarded
            .fetch(format!("http://127.0.0.1:{port}/start"))
            .await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            hits.lock().unwrap().is_empty(),
            "redirect target was contacted"
        );
        // Sanity: the same fetcher without the allowlist does follow the redirect.
        let r = internal()
            .fetch(format!("http://127.0.0.1:{port}/start"))
            .await;
        assert_eq!(r.unwrap(), b"secret");
        assert_eq!(hits.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn https_needs_a_trusted_server_certificate() {
        let (addr, ca) = serve_tls(|_| ok(b"img")).await;
        let src = format!("https://{addr}/a.png");
        let err = internal().fetch(src.clone()).await.unwrap_err();
        assert!(matches!(err, MmError::Internal { .. }), "{err:?}");

        let policy = FetchPolicy::with_internal_access(true);
        let client = client_builder(&policy)
            .unwrap()
            .add_root_certificate(ca)
            .build()
            .unwrap();
        let trusting = MediaFetcher { policy, client };
        assert_eq!(trusting.fetch(src).await.unwrap(), b"img");
    }

    #[tokio::test]
    async fn transport_errors_do_not_carry_the_url() {
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let err = internal()
            .fetch(format!("http://127.0.0.1:{port}/m?token=SENTINEL_SECRET"))
            .await
            .unwrap_err();
        assert!(matches!(err, MmError::Internal { .. }), "{err:?}");
        let mut text = format!("{err} {err:?}");
        let mut cause = std::error::Error::source(&err);
        while let Some(c) = cause {
            text.push_str(&format!(" {c} {c:?}"));
            cause = c.source();
        }
        assert!(!text.contains("SENTINEL_SECRET"), "{text}");
    }

    #[tokio::test]
    async fn data_url_spellings_the_url_parser_normalises_are_refused() {
        let f = fetcher(FetchPolicy::default());
        // `Url::parse` drops tabs and newlines inside the scheme, so these look
        // like data URLs to it but not to the bounded decoder.
        for bad in [
            "da\tta:image/png;base64,AAAA",
            "d\na\rta:image/png;base64,AAAA",
        ] {
            let r = f.fetch(bad.to_string()).await;
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{bad:?}: {r:?}"
            );
        }
        // An absurdly long http URL is refused before it is parsed, by the
        // public checks too.
        let long = format!("http://example.com/{}", "a".repeat(MAX_URL_BYTES));
        let r = f.fetch(long.clone()).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        let r = f.check_url(&long);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        let r = f.check_url_with_dns(&long).await;
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        // So are the data URL spellings `fetch` refuses.
        assert!(f.check_url("da\tta:image/png;base64,AAAA").is_err());
    }

    #[tokio::test]
    async fn a_huge_declared_content_length_neither_panics_nor_allocates_it() {
        let (addr, _) = serve(|_| {
            b"HTTP/1.1 200 OK\r\nContent-Length: 9223372036854775808\r\nConnection: close\r\n\r\n"
                .to_vec()
        })
        .await;
        let f = fetcher(FetchPolicy {
            max_bytes: u64::MAX,
            ..FetchPolicy::with_internal_access(true)
        });
        // The body never arrives; the point is no panic and no giant reservation.
        let r = f.fetch(format!("http://{addr}/x")).await;
        assert!(r.is_err(), "{r:?}");
    }

    #[tokio::test]
    async fn reqwest_runs_the_resolver_hook_for_hostnames() {
        // Bypass `check` (which names `localhost`) and drive the policy client
        // directly: the DNS hook alone must refuse a name that resolves to
        // loopback, without ever connecting.
        let (addr, connections) = serve(|_| ok(b"secret")).await;
        let client = client_builder(&FetchPolicy::default())
            .unwrap()
            .build()
            .unwrap();
        let err = client
            .get(format!("http://localhost:{}/", addr.port()))
            .send()
            .await
            .map_err(map_reqwest)
            .unwrap_err();
        assert!(matches!(err, MmError::InvalidInput { .. }), "{err:?}");
        assert_eq!(FetchFailure::of(&err), Some(FetchFailure::PolicyRefused));
        assert!(
            format!("{err:?}").contains("no non-blocked addresses"),
            "{err:?}"
        );
        assert_eq!(connections.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn default_policy_is_conservative() {
        let p = FetchPolicy::default();
        assert!(!p.allow_direct_ip && !p.allow_direct_port && !p.allow_private_ips);
        assert!(p.proxy.is_none());
        assert!(!p.env_proxy, "the environment is read only on request");
        assert_eq!(p.timeout, Some(Duration::from_secs(30)));
        assert_eq!(p.max_bytes, MAX_FETCH_BYTES);
        assert!(p.user_agent.starts_with("dynamo-multimodal/"));
        let on_prem = FetchPolicy::with_internal_access(true);
        assert!(on_prem.allow_direct_ip && on_prem.allow_direct_port && on_prem.allow_private_ips);
        assert!(
            on_prem.proxy.is_none(),
            "internal access does not imply a proxy"
        );
    }

    #[test]
    fn a_policy_checks_a_url_without_a_fetcher() {
        let strict = FetchPolicy::default();
        // Surrounding blanks are ignored, as `fetch` ignores them. A name that
        // cannot resolve passes: nothing is looked up, and no runtime runs.
        for allowed in [
            "https://example.com/a.jpg",
            " https://example.com/a.jpg\n",
            "http://no-such-host.invalid/a",
            "data:image/png;base64,AAAA",
            "DATA:image/png;base64,AAAA",
        ] {
            let r = strict.check_url(allowed);
            assert!(r.is_ok(), "{allowed:?}: {r:?}");
        }
        let refused = [
            "http://localhost/a",
            "http://db.corp.internal/a",
            "http://user:pw@example.com/a",
            "http://203.0.113.5/a",
            "http://example.com:8080/a",
            "ftp://example.com/a",
        ];
        for u in refused {
            let r = strict.check_url(u);
            assert_eq!(cause(&r), Some(FetchFailure::PolicyRefused), "{u}");
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{u}: {r:?}");
        }
        // Invalid input that the policy did not refuse.
        let long = format!("http://example.com/{}", "a".repeat(MAX_URL_BYTES));
        let others = ["not a url", long.as_str(), "da\tta:image/png;base64,AAAA"];
        for u in others {
            let r = strict.check_url(u);
            assert_eq!(cause(&r), None, "{u:.40}");
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{u:.40}: {r:?}"
            );
        }

        // The policy's fields decide, as they do for a fetch.
        let on_prem = FetchPolicy::with_internal_access(true);
        for u in [
            "http://localhost/a",
            "http://10.0.0.1:8080/a",
            "http://db.corp.internal/a",
        ] {
            assert!(on_prem.check_url(u).is_ok(), "{u}");
        }
        let r = on_prem.check_url("http://user:pw@localhost/a");
        assert_eq!(cause(&r), Some(FetchFailure::PolicyRefused));
        let listed = FetchPolicy {
            allowed_media_domains: Some(["cdn.example.com".to_string()].into()),
            ..FetchPolicy::default()
        };
        assert!(listed.check_url("https://CDN.example.com./a.jpg").is_ok());
        let r = listed.check_url("https://example.org/a.jpg");
        assert_eq!(cause(&r), Some(FetchFailure::PolicyRefused));

        // A fetcher answers as its policy does: same variant, message, cause.
        for policy in [strict, on_prem, listed] {
            let f = fetcher(policy.clone());
            for u in refused.into_iter().chain(others).chain([
                "https://example.com/a.jpg",
                "https://cdn.example.com/a.jpg",
                "data:image/png;base64,AAAA",
            ]) {
                assert_eq!(
                    format!("{:?}", f.check_url(u)),
                    format!("{:?}", policy.check_url(u)),
                    "{u:.40}"
                );
            }
        }
    }

    #[test]
    fn a_built_fetcher_keeps_its_policy() {
        let mut policy = FetchPolicy::default();
        let f = fetcher(policy.clone());
        policy.allow_private_ips = true;
        assert!(!f.policy().allow_private_ips);
        assert!(f.check_url("http://localhost/a").is_err());
        assert!(f.check_url("not a url").is_err());
    }
}
