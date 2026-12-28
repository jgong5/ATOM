// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The router's HTTP listener, as `mesh::server::bind_http_listener` binds it for
//! the server: a burst of connects past std's backlog of 128 completes before any
//! accept, as a simulated run's opening sends at concurrency 768 need, and the
//! bind keeps std's address and port reuse.

use std::{
    os::fd::{FromRawFd, IntoRawFd},
    time::Duration,
};

use mesh::server::bind_http_listener;
use tokio::{
    net::{TcpSocket, TcpStream},
    task::JoinSet,
    time::timeout,
};

/// Past std's 128, within the default `net.core.somaxconn` and a 1024-file limit.
const BURST: usize = 512;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_burst_of_connects_past_128_completes_before_any_accept() {
    let somaxconn: usize = std::fs::read_to_string("/proc/sys/net/core/somaxconn")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    if somaxconn < BURST {
        eprintln!("skipped: net.core.somaxconn {somaxconn} caps the backlog below {BURST}");
        return;
    }
    let listener = bind_http_listener("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();

    // Nothing accepts: a connect completes only into the accept queue.
    let mut connects = JoinSet::new();
    for _ in 0..BURST {
        connects.spawn(async move {
            timeout(Duration::from_secs(3), TcpStream::connect(address)).await
        });
    }
    let mut streams = Vec::with_capacity(BURST);
    while let Some(connect) = connects.join_next().await {
        if let Ok(Ok(stream)) = connect.unwrap() {
            streams.push(stream);
        }
    }
    assert_eq!(
        streams.len(),
        BURST,
        "{} of {BURST} connects completed before an accept",
        streams.len()
    );
    drop(listener);
}

#[tokio::test]
async fn the_bind_keeps_its_address_and_port_reuse() {
    let listener = bind_http_listener("127.0.0.1:0".parse().unwrap()).unwrap();
    assert!(listener.local_addr().unwrap().ip().is_loopback());
    // SAFETY: the descriptor moves out of `listener`, so `socket` is its only owner.
    let socket = unsafe { TcpSocket::from_raw_fd(listener.into_raw_fd()) };
    assert!(socket.reuseaddr().unwrap(), "SO_REUSEADDR is off");
}
