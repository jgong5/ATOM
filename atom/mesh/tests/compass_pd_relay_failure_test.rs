// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The router LP ends the run when the ATOM PD router fails a request after
//! its relay went to decode, against a scripted clock authority and two
//! scripted workers. The router reads its prefill's TP size at its start; the
//! prefill the request is placed on registers after it, as a `--dp-aware`
//! rank can, so the router fails the request once the prefill has answered and
//! its relay is stamped. Decode would wait on the clock for that request, so
//! the router exits 1, naming it. Under a chunked transfer, a prefill leg that
//! fails with no stamp while decode holds the request ends the run too, once
//! for each way frontend-P fails it. `fail` ends the process, so each request
//! runs in a child process of this test.

use std::{
    process::{Command, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::Request,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use mesh::{
    app_context::AppContext,
    compass_clock::ENDPOINT_ENV,
    compass_router::{self, LOOKAHEADS_ENV, SEED_ENV},
    config::{types::BackendType, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

const TEST: &str = "a_request_failed_after_its_relay_ends_the_run_naming_it";
const CHILD: &str = "COMPASS_RELAY_FAILURE_CHILD";

/// A worker serving `/v1/completions`: prefill answers with the relay stamp
/// its frontend gives, decode with one event.
async fn worker(prefill: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let completions = move || async move {
        if prefill {
            Json(json!({"kv_transfer_params": {"compass": "a:1.5;s:0", "dp_rank": 0}}))
                .into_response()
        } else {
            let events = ": compass a=2.0 s=0\ndata: [DONE]\n\n";
            ([("content-type", "text/event-stream")], events).into_response()
        }
    };
    let app = Router::new()
        .route("/v1/completions", post(completions))
        .route(
            "/kv_transfer_info",
            get(|| async { Json(json!({"tp_size": 1, "kv_role": "kv_producer"})) }),
        );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

fn registered(context: &AppContext, url: &str, kind: WorkerType) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model_id("m")
            .worker_type(kind)
            .build(),
    );
    context.worker_registry.register(worker);
}

/// The request, in the child: it returns only if the router answers it.
async fn request_on_a_prefill_registered_late() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 3.0, "released": {
            "traffic->router:http": [[0, 0.5]],
            "frontend-P->router:relay": [[0, 1.5]],
        }});
        for reply in [json!({"kind": "JOINED", "now": 0.0, "seqs": {}}), grant] {
            read_frame(&mut sock).await;
            write_frame(&mut sock, reply).await;
        }
        // Nothing more is released: the router's next ask waits here.
        read_frame(&mut sock).await;
        std::future::pending::<()>().await
    });
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(
        LOOKAHEADS_ENV,
        r#"{"router->traffic:stream": 0.25, "router->frontend-D:relay": 0.5,
            "router->frontend-P:http": 0.125}"#,
    );
    compass_router::start();

    let config = RouterConfig {
        backend: BackendType::Atom,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        // As a simulated launch runs the router LP: a retry would place the
        // request again, and hold its relay again, past the run's clock.
        disable_retries: true,
        ..Default::default()
    };
    let prepare_runtime =
        mesh::core::prepare_pool::PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap())
            .unwrap();
    let context = Arc::new(
        AppContext::from_config(config, 5, prepare_runtime.handle())
            .await
            .unwrap(),
    );
    let prefill = WorkerType::Prefill {
        bootstrap_port: None,
    };
    let (early, late, decode) = (worker(true).await, worker(true).await, worker(false).await);
    registered(&context, &early, prefill.clone());
    registered(&context, &decode, WorkerType::Decode);
    let router = RouterFactory::create_router(&context).await.unwrap();
    // Registered after the router read the prefills' TP sizes, it alone serves.
    context.worker_registry.remove_by_url(&early);
    registered(&context, &late, prefill);
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let request = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .header("tracestate", "compass=a:0.5;s:0")
        .body(Body::from(
            json!({"model": "m", "prompt": "hi", "stream": true}).to_string(),
        ))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    eprintln!("answered {}", response.status());
}

#[test]
fn a_request_failed_after_its_relay_ends_the_run_naming_it() {
    if std::env::var_os(CHILD).is_some() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        return runtime.block_on(request_on_a_prefill_registered_late());
    }
    let child = Command::new(std::env::current_exe().unwrap())
        .args([TEST, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&child.stderr);
    assert_eq!(child.status.code(), Some(1), "{said}");
    let named = "router LP: request 0 failed 500 Internal Server Error after its relay \
                 went on router->frontend-D:relay as seq 0: ";
    let line = said.lines().find(|l| l.starts_with(named));
    let line = line.unwrap_or_else(|| panic!("no line naming the failure in {said}"));
    assert!(line.contains("tp_size missing for prefill"), "{line}");
    assert!(line.ends_with("; ending the run"), "{line}");
}

const CHUNKED_TEST: &str = "a_chunked_prefill_failed_unstamped_ends_the_run_naming_it";
/// In the child: how frontend-P fails the prefill, `closed`, `cut` or `error`.
const FAILURE: &str = "COMPASS_CHUNKED_PREFILL_FAILURE";

/// Frontend-P on a raw listener: it fails the prefill POST as `failure` says,
/// closing its connection unanswered (`closed`), cutting a 200 reply off
/// mid-body (`cut`) or answering 500 with no stamp (`error`). It answers
/// `GET /kv_transfer_info` with `info` and `Connection: close`, so the POST
/// opens a connection of its own, and anything else 404.
async fn failing_prefill(failure: String, info: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (failure, info) = (failure.clone(), info.clone());
            tokio::spawn(async move {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    match sock.read_u8().await {
                        Ok(byte) => head.push(byte),
                        Err(_) => return,
                    }
                }
                let reply = if head.starts_with(b"GET /kv_transfer_info ") {
                    let length = info.len();
                    format!("200 OK\r\ncontent-type: application/json\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{info}")
                } else if !head.starts_with(b"POST /v1/completions ") {
                    "404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_owned()
                } else if failure == "cut" {
                    "200 OK\r\ncontent-type: application/json\r\ncontent-length: 64\r\n\r\n{\"kv_"
                        .to_owned()
                } else if failure == "error" {
                    "500 Internal Server Error\r\ncontent-length: 4\r\nconnection: close\r\n\r\nboom".to_owned()
                } else {
                    return;
                };
                let _ = sock.write_all(format!("HTTP/1.1 {reply}").as_bytes()).await;
            });
        }
    });
    format!("http://{address}")
}

/// The request, in the child, under a chunked transfer: frontend-D holds its
/// decode request and frontend-P fails as `failure` says. It returns only if
/// the router answers it.
async fn chunked_request_whose_prefill_fails(failure: String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 3.0, "released": {
            "traffic->router:http": [[0, 0.5]],
        }});
        for reply in [json!({"kind": "JOINED", "now": 0.0, "seqs": {}}), grant] {
            read_frame(&mut sock).await;
            write_frame(&mut sock, reply).await;
        }
        // Nothing more is released: the router's next ask waits here.
        read_frame(&mut sock).await;
        std::future::pending::<()>().await
    });
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(
        LOOKAHEADS_ENV,
        r#"{"router->traffic:stream": 0.25, "router->traffic:answer": 0.25,
            "router->frontend-P:http": 0.125, "router->frontend-D:http": 0.0625}"#,
    );
    compass_router::start();

    let config = RouterConfig {
        backend: BackendType::Atom,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        disable_retries: true,
        ..Default::default()
    };
    let prepare_runtime =
        mesh::core::prepare_pool::PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap())
            .unwrap();
    // Past the parent's bound, so decode's held request does not time out first.
    let context = Arc::new(
        AppContext::from_config(config, 120, prepare_runtime.handle())
            .await
            .unwrap(),
    );
    let info = json!({"tp_size": 1, "kv_role": "kv_producer", "chunked_transfer": {
        "remote_host": "compass-simulated.invalid", "remote_handshake_port": 6301,
        "remote_pp_size": 1, "block_size": 16, "dcp_size": 1,
    }});
    let prefill = failing_prefill(failure, info.to_string()).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let decode = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new()
        .route("/v1/completions", post(std::future::pending::<()>))
        .route("/kv_transfer_info", get(move || async move { Json(info) }));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let kind = WorkerType::Prefill {
        bootstrap_port: None,
    };
    registered(&context, &prefill, kind);
    registered(&context, &decode, WorkerType::Decode);
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let request = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .header("tracestate", "compass=a:0.5;s:0")
        .body(Body::from(
            json!({"model": "m", "prompt": "hi", "stream": false}).to_string(),
        ))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    eprintln!("answered {}", response.status());
}

#[test]
fn a_chunked_prefill_failed_unstamped_ends_the_run_naming_it() {
    if let Ok(failure) = std::env::var(FAILURE) {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        return runtime.block_on(chunked_request_whose_prefill_fails(failure));
    }
    let failures = [
        ("closed", "prefill_server_error"),
        ("cut", "prefill_read_error"),
        (
            "error",
            "Prefill server error (500 Internal Server Error): boom",
        ),
    ];
    let children = failures.map(|(failure, named)| {
        let child = Command::new(std::env::current_exe().unwrap())
            .args([CHUNKED_TEST, "--exact", "--nocapture", "--test-threads=1"])
            .env(FAILURE, failure)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        (failure, named, child)
    });
    let deadline = Instant::now() + Duration::from_secs(60);
    let ended = children.map(|(failure, named, mut child)| {
        while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
        let running = child.try_wait().unwrap().is_none();
        if running {
            child.kill().unwrap();
        }
        (failure, named, running, child.wait_with_output().unwrap())
    });
    let running: Vec<_> = (ended.iter()).filter(|e| e.2).map(|e| e.0).collect();
    assert!(
        running.is_empty(),
        "children still running at 60 s: {running:?}"
    );
    for (failure, named, _, child) in ended {
        let said = String::from_utf8_lossy(&child.stderr);
        assert_eq!(child.status.code(), Some(1), "{failure}: {said}");
        let line = said
            .lines()
            .find(|l| l.starts_with("router LP: request 0 failed "));
        let line =
            line.unwrap_or_else(|| panic!("{failure}: no line naming the failure in {said}"));
        let at = " in its prefill while at router->frontend-D:http as seq 0: ";
        assert!(line.contains(at), "{failure}: {line}");
        assert!(line.contains(named), "{failure}: {line}");
        assert!(line.ends_with("; ending the run"), "{failure}: {line}");
    }
}
