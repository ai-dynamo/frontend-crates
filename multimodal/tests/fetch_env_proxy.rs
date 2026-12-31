// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `FetchPolicy::env_proxy` hands proxy selection to reqwest's lookup of the
//! proxy environment variables. The environment belongs to the whole process,
//! so this is its own test binary with a single test, which sets the
//! variables before it starts a runtime or any other thread.

#![cfg(any(feature = "fetch", feature = "fetch-native-tls"))]

use std::net::ToSocketAddrs;
use std::sync::{Arc, Mutex};

use dynamo_multimodal::MmError;
use dynamo_multimodal::fetch::{FetchFailure, FetchPolicy, MediaFetcher};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Answer every request on `listener` with `body`, and record each request
/// head, lowercased.
fn serve(listener: std::net::TcpListener, body: &'static str) -> Arc<Mutex<Vec<String>>> {
    listener.set_nonblocking(true).unwrap();
    let listener = tokio::net::TcpListener::from_std(listener).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => request.extend_from_slice(&buf[..n]),
                }
            }
            let request = String::from_utf8_lossy(&request).to_ascii_lowercase();
            record.lock().unwrap().push(request);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    seen
}

#[test]
fn env_proxy_follows_the_proxy_variables() {
    // The variables need the proxy's port, so bind before setting them.
    let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_port = proxy.local_addr().unwrap().port();
    let origin_addr = origin.local_addr().unwrap();
    let by_address = format!("http://proxy-user:SENTINEL_SECRET@127.0.0.1:{proxy_port}");
    let by_name = format!("http://localhost:{proxy_port}");
    // A sandbox without `/etc/hosts` (the Bazel test sandbox is one) has no
    // answer for `localhost`. Ask before the environment is changed.
    let localhost_resolves = ("localhost", 0).to_socket_addrs().is_ok();
    // SAFETY: this is the only test in the binary, and it has started no
    // thread yet, so nothing else reads or writes the environment.
    unsafe {
        // The uppercase names win over the lowercase ones a host may set.
        std::env::set_var("HTTP_PROXY", &by_address);
        std::env::set_var("HTTPS_PROXY", &by_name);
        std::env::set_var("NO_PROXY", "127.0.0.1");
        // reqwest ignores the proxy variables in a CGI process.
        std::env::remove_var("REQUEST_METHOD");
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let via_proxy = serve(proxy, "via proxy");
        let direct = serve(origin, "direct");
        let fetcher = |env_proxy: bool, internal: bool| {
            let mut policy = FetchPolicy::with_internal_access(internal);
            policy.env_proxy = env_proxy;
            // A public IP literal passes the URL policy with no DNS lookup.
            policy.allow_direct_ip = true;
            MediaFetcher::new(policy).unwrap()
        };

        // Off, the default: the variables are not read. The name does not
        // resolve (no resolver answers `.invalid`), and no proxy is asked.
        let r = fetcher(false, true)
            .fetch("http://media.example.invalid/clip.mp4".to_string())
            .await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        assert!(via_proxy.lock().unwrap().is_empty());

        // On: HTTP_PROXY carries an http request, under the strict policy.
        // The proxy, named by IP address, is reached without a DNS lookup.
        let strict = fetcher(true, false);
        let r = strict.fetch("http://8.8.8.8/clip.mp4".to_string()).await;
        assert_eq!(r.unwrap(), b"via proxy");
        {
            let seen = via_proxy.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert!(
                seen[0].starts_with("get http://8.8.8.8/clip.mp4 "),
                "{}",
                seen[0]
            );
            // `proxy-user:SENTINEL_SECRET`, as the variable gave it.
            assert!(
                seen[0].contains("proxy-authorization: basic chjvehktdxnlcjptru5usu5ftf9trunsrvq="),
                "{}",
                seen[0]
            );
        }
        // The fetcher's debug output does not print those credentials.
        let printed = format!("{strict:?} {strict:#?}");
        assert!(!printed.contains("SENTINEL_SECRET"), "{printed}");
        assert!(!printed.contains("proxy-user"), "{printed}");

        // The URL policy still applies to a request a proxy would carry.
        for blocked in ["http://localhost/x", "http://169.254.169.254/x"] {
            let r = strict.fetch(blocked.to_string()).await;
            let cause = FetchFailure::of(r.as_ref().unwrap_err());
            assert_eq!(cause, Some(FetchFailure::PolicyRefused), "{blocked}");
        }
        // So does the local DNS pre-flight: a name only the proxy could
        // resolve fails here, where `FetchPolicy::proxy` would pass it on.
        let r = strict
            .fetch("http://media.example.invalid/clip.mp4".to_string())
            .await;
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        assert_eq!(FetchFailure::of(r.as_ref().unwrap_err()), None, "{r:?}");
        // With internal access there is no pre-flight, and the proxy gets it.
        let r = fetcher(true, true)
            .fetch("http://media.example.invalid/clip.mp4".to_string())
            .await;
        assert_eq!(r.unwrap(), b"via proxy");
        assert_eq!(via_proxy.lock().unwrap().len(), 2);

        // HTTPS_PROXY names its proxy by a hostname that resolves to a
        // private address. The DNS filter refuses it, as it would an origin.
        let r = strict.fetch("https://8.8.8.8/clip.mp4".to_string()).await;
        let cause = FetchFailure::of(r.as_ref().unwrap_err());
        if localhost_resolves {
            assert_eq!(cause, Some(FetchFailure::PolicyRefused), "{r:?}");
            assert!(format!("{r:?}").contains("localhost"), "{r:?}");
        } else {
            // With no answer for the name there is no address to refuse:
            // the lookup of the proxy fails instead.
            assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
            assert_eq!(cause, None, "{r:?}");
        }
        // Either way the proxy is not asked.
        assert_eq!(via_proxy.lock().unwrap().len(), 2);

        // NO_PROXY: this host is fetched directly, in origin form.
        let r = fetcher(true, true)
            .fetch(format!("http://{origin_addr}/direct.png"))
            .await;
        assert_eq!(r.unwrap(), b"direct");
        let seen = direct.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].starts_with("get /direct.png "), "{}", seen[0]);
        assert_eq!(via_proxy.lock().unwrap().len(), 2);
    });
}
