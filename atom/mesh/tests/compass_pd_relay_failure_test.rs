// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The router LP ends the run when a request on the ATOM PD router fails with
//! no stamp while a frontend waits on the clock for it, against a scripted
//! clock authority and two scripted workers. The router reads its prefill's TP
//! size at its start; the prefill the first request is placed on registers
//! after it, as a `--dp-aware` rank can, so the router fails the request once
//! the prefill has answered and its relay is stamped. Decode would wait on the
//! clock for that request, so the router exits 1, naming it. A chunked leg that
//! fails ends the run too: a prefill while decode holds the request, a decode
//! before or after its prefill's reply; and so does a relayed decode's reply
//! cut off, and a decode's stream that ends with no stamped `[DONE]`, named
//! before a clock refusal that its client's end brings. A decode's cut after
//! its request's cancel ends no run, and one by a clock
//! refusal that ends the run is not decode's: the router names the refusal. One
//! by a stop, or a cancel that a stop kept from its frontend, ends no run
//! either and is logged with its cause; after a finish's `+inf` grant a cut
//! still ends the run.
//! `fail` ends the process, so each request runs in a child process of this test.

use std::{
    process::{Command, Output, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    compass_clock::ENDPOINT_ENV,
    compass_router::{self, LOOKAHEADS_ENV, SEED_ENV},
    config::{types::BackendType, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::Semaphore,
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

    let mut config = RouterConfig {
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
    config.prepare_pool.queue_timeout_ms = config.prepare_pool.prepare_timeout_ms;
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

/// In a child: the leg that fails, when and how. `early` is while the other leg
/// runs, `late` once prefill's reply is drained, `cancelled` once its cancel is
/// handled too, each under a chunked transfer; `relayed` is on the relay.
/// `undelivered` is `cancelled` with that cancel dropped by decode's frontend,
/// and a stop's grant after it.
/// `aborted` is `late`, once the clock has refused the run while the router
/// waits for an event decode never sent, and `aborting` is with that refusal
/// at the router after the leg has failed. `stopped` is `aborted` with a stop's
/// `+inf` grant, and the clock gone after it; `stopping` is `aborting` with that
/// grant. `finished` is `late` once the router has taken an ordinary `+inf`
/// grant, and `over` a stop's. `answered` is `late`, the clock refusing the run
/// once the client has the whole reply. For how, see [`failure`].
const FAILURE: &str = "COMPASS_LEG_FAILURE";
/// Why the clock refuses the run.
const ABORT: &str = "frontend-P closed its connection, so the run ends here";

/// The bytes a frontend fails its request with before it closes the
/// connection: none (`closed`), a 200 reply cut off mid-body (`cut`), a 500
/// with no stamp (`error`), or a whole stream with no `[DONE]` (`ended`) or
/// with one that carries no stamp (`unstamped`); or one that ends well (`whole`).
fn failure(how: &str) -> String {
    let stream = |events: &str| {
        let length = events.len();
        format!("HTTP/1.1 200 OK\r\ncontent-length: {length}\r\n\r\n{events}")
    };
    match how {
        "ended" => return stream(": compass a=2.0 s=-\ndata: x\n\n"),
        "unstamped" => return stream("data: [DONE]\n\n"),
        "whole" => {
            let events = ": compass a=2.0 s=0\ndata: x\n\n: compass a=2.5 s=1\ndata: [DONE]\n\n";
            return stream(events);
        }
        "closed" => "",
        "cut" => "HTTP/1.1 200 OK\r\ncontent-length: 64\r\n\r\n{\"kv_",
        "error" => "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 4\r\n\r\nboom",
        how => panic!("no failure {how}"),
    }
    .to_owned()
}

fn ok(body: Value) -> String {
    let body = body.to_string();
    let length = body.len();
    format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}")
}

/// A frontend on a raw listener: it answers a request with the bytes `answer`
/// once `open` has a permit, `GET /kv_transfer_info` with `info`, a cancel 204,
/// or nothing if it `drops` them, and anything else 404, and closes the
/// connection after each.
async fn frontend(info: &Value, answer: String, open: Arc<Semaphore>, drops: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let info = ok(info.clone());
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (info, answer, open) = (info.clone(), answer.clone(), open.clone());
            tokio::spawn(async move {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    match sock.read_u8().await {
                        Ok(byte) => head.push(byte),
                        Err(_) => return,
                    }
                }
                let head = String::from_utf8(head).unwrap();
                let length = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length: "));
                let mut body = vec![0; length.map_or(0, |n| n.parse().unwrap())];
                sock.read_exact(&mut body).await.unwrap();
                let reply = if head.starts_with("GET /kv_transfer_info ") {
                    info
                } else if !head.starts_with("POST /v1/completions ") {
                    "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        .to_owned()
                } else if body.starts_with(br#"{"compass_cancel""#) {
                    if drops {
                        return;
                    }
                    "HTTP/1.1 204 No Content\r\nconnection: close\r\n\r\n".to_owned()
                } else {
                    let _ = open.acquire().await.unwrap();
                    answer
                };
                let _ = sock.write_all(reply.as_bytes()).await;
            });
        }
    });
    format!("http://{address}")
}

fn stamped(stamp: &str, body: impl Into<Body>) -> Request<Body> {
    Request::post("/v1/completions")
        .header("content-type", "application/json")
        .header("tracestate", format!("compass={stamp}"))
        .body(body.into())
        .unwrap()
}

/// The request, in the child, a leg of which fails as `case` says
/// ([`FAILURE`]). It returns only if the router answers it.
async fn request_whose_leg_fails(case: &str) {
    let [leg, when, how] = case.split(' ').collect::<Vec<_>>()[..] else {
        panic!("no case {case}");
    };
    // The router's warnings go to its log alone.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
    let [cancelled, undelivered] = ["cancelled", "undelivered"].map(|w| w == when);
    let mut released = json!({"traffic->router:http": [[0, 0.5]]});
    if when != "early" {
        released["frontend-P->router:relay"] = json!([[0, 1.5]]);
    }
    if when == "aborted" || when == "stopped" {
        released["frontend-D->router:stream"] = json!([[0, 2.0]]);
    }
    if cancelled || undelivered {
        released["traffic->router:http"] = json!([[0, 0.5], [1, 2.0]]);
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let [open, handled, never, whole] = [1, 0, 0, 0].map(|n| Arc::new(Semaphore::new(n)));
    let (fails, replied) = (handled.clone(), whole.clone());
    let [aborted, aborting, stopped, stopping, finished] =
        ["aborted", "aborting", "stopped", "stopping", "finished"].map(|w| w == when);
    let [over, answered] = ["over", "answered"].map(|w| w == when);
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 3.0, "released": released});
        for reply in [json!({"kind": "JOINED", "now": 0.0, "seqs": {}}), grant] {
            read_frame(&mut sock).await;
            write_frame(&mut sock, reply).await;
        }
        let abort = json!({"kind": "REFUSED", "error": "ClockAbort", "reason": ABORT, "table": []});
        let finish = json!({"kind": "GRANT", "G": "+inf", "released": {}});
        let mut stop = finish.clone();
        stop["stopped"] = json!(true);
        if aborted {
            write_frame(&mut sock, abort.clone()).await;
        } else if stopped {
            stop["released"] = json!({"frontend-D->router:stream": [[1, 2.5]]});
            write_frame(&mut sock, stop).await;
            drop(sock);
            handled.add_permits(1);
            return;
        } else {
            // The router asks again once all that is released is handled. Nothing
            // more is: the ask waits, and the leg fails.
            read_frame(&mut sock).await;
            if finished || over {
                write_frame(&mut sock, if over { stop.clone() } else { finish }).await;
                // The router leaves the clock once it has taken the grant.
                assert!(sock.read_u8().await.is_err());
            }
        }
        handled.add_permits(1);
        if answered {
            let _ = whole.acquire().await.unwrap();
            write_frame(&mut sock, abort).await;
        } else if aborting || stopping || undelivered {
            tokio::time::sleep(Duration::from_millis(200)).await;
            write_frame(&mut sock, if aborting { abort } else { stop }).await;
        }
        std::future::pending::<()>().await
    });
    let mut lookaheads = json!({"router->traffic:stream": 0.25, "router->traffic:answer": 0.25,
        "router->frontend-P:http": 0.125});
    let mut info = json!({"tp_size": 1, "kv_role": "kv_producer"});
    if when == "relayed" {
        lookaheads["router->frontend-D:relay"] = json!(0.5);
    } else {
        lookaheads["router->frontend-D:http"] = json!(0.0625);
        info["chunked_transfer"] = json!({
            "remote_host": "compass-simulated.invalid", "remote_handshake_port": 6301,
            "remote_pp_size": 1, "block_size": 16, "dcp_size": 1,
        });
    }
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(LOOKAHEADS_ENV, lookaheads.to_string());
    compass_router::start();

    let mut config = RouterConfig {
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
    config.prepare_pool.queue_timeout_ms = config.prepare_pool.prepare_timeout_ms;
    let prepare_runtime =
        mesh::core::prepare_pool::PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap())
            .unwrap();
    // Past the parent's bound, so a leg's held request does not time out first.
    let context = Arc::new(
        AppContext::from_config(config, 120, prepare_runtime.handle())
            .await
            .unwrap(),
    );
    let relay = json!({"kv_transfer_params": {"compass": "a:1.5;s:0", "dp_rank": 0}});
    let (p, d) = match (leg, when) {
        ("prefill", _) => ((failure(how), fails), (String::new(), never)),
        (_, "early") => ((String::new(), never), (failure(how), fails)),
        _ => ((ok(relay), open), (failure(how), fails)),
    };
    let kind = WorkerType::Prefill {
        bootstrap_port: None,
    };
    registered(&context, &frontend(&info, p.0, p.1, false).await, kind);
    let decode = frontend(&info, d.0, d.1, undelivered).await;
    registered(&context, &decode, WorkerType::Decode);
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let request = json!({"model": "m", "prompt": "hi", "stream": leg == "decode"}).to_string();
    let answer = tokio::spawn(app.clone().oneshot(stamped("a:0.5;s:0", request)));
    if cancelled || undelivered {
        let cancel = stamped("a:2.0;s:1", r#"{"compass_cancel": 0}"#);
        let cancelled = app.oneshot(cancel).await.unwrap();
        assert_eq!(cancelled.status(), StatusCode::NO_CONTENT);
    }
    let answer = answer.await.unwrap().unwrap();
    let status = answer.status();
    let whole = answer.into_body().collect().await.is_ok();
    eprintln!("answered {status}, whole: {whole}");
    replied.add_permits(1);
    if how == "unstamped" && !over && !stopping {
        // Its client has the whole reply; only the router ends the run.
        std::future::pending::<()>().await
    }
    if undelivered {
        // Past the second the router waits before it says so.
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

/// Each of `cases` in a process of its own that runs `test`, and that process's
/// output; in such a process, its case, and None.
fn ended<const N: usize>(test: &str, cases: [&str; N]) -> Option<[Output; N]> {
    if let Ok(case) = std::env::var(FAILURE) {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(request_whose_leg_fails(&case));
        return None;
    }
    let children = cases.map(|case| {
        Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact", "--nocapture", "--test-threads=1"])
            .env(FAILURE, case)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut running = Vec::new();
    let mut cases = cases.into_iter();
    let ended = children.map(|mut child| {
        while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
        let case = cases.next();
        if child.try_wait().unwrap().is_none() {
            child.kill().unwrap();
            running.extend(case);
        }
        child.wait_with_output().unwrap()
    });
    assert!(
        running.is_empty(),
        "children still running at 60 s: {running:?}"
    );
    Some(ended)
}

/// `test`'s cases, each the case, where the router says its request failed,
/// and why: each ends the run.
fn each_ends_the_run<const N: usize>(test: &str, cases: [(&str, &str, &str); N]) {
    let Some(ended) = ended(test, cases.map(|(case, ..)| case)) else {
        return;
    };
    for ((case, at, why), child) in cases.into_iter().zip(ended) {
        let said = String::from_utf8_lossy(&child.stderr);
        assert_eq!(child.status.code(), Some(1), "{case}: {said}");
        let line = said
            .lines()
            .find(|l| l.starts_with("router LP: request 0 failed "));
        let line = line.unwrap_or_else(|| panic!("{case}: no line naming the failure in {said}"));
        assert!(line.contains(at), "{case}: {line}");
        assert!(line.contains(why), "{case}: {line}");
        assert!(line.ends_with("; ending the run"), "{case}: {line}");
    }
}

#[test]
fn a_chunked_prefill_failed_unstamped_ends_the_run_naming_it() {
    let at = " in its prefill while at router->frontend-D:http as seq 0: ";
    each_ends_the_run(
        "a_chunked_prefill_failed_unstamped_ends_the_run_naming_it",
        [
            ("prefill early closed", at, "prefill_server_error"),
            ("prefill early cut", at, "prefill_read_error"),
            (
                "prefill early error",
                at,
                "Prefill server error (500 Internal Server Error): boom",
            ),
        ],
    );
}

#[test]
fn a_decode_failed_unstamped_ends_the_run_naming_it() {
    let early = " in its decode while at router->frontend-P:http as seq 0: ";
    let late = " in its decode while at router->frontend-D:http as seq 0: ";
    let stream = " in its decode's stream from frontend-D->router:stream: ";
    let [cut, ended] = ["IncompleteBody", "it ended with no stamped [DONE]"];
    each_ends_the_run(
        "a_decode_failed_unstamped_ends_the_run_naming_it",
        [
            ("decode early closed", early, "decode_server_error"),
            ("decode early cut", stream, cut),
            ("decode early error", early, "boom"),
            ("decode late closed", late, "decode_server_error"),
            ("decode late cut", stream, cut),
            ("decode late error", late, "boom"),
            ("decode relayed cut", stream, cut),
            ("decode early ended", stream, ended),
            ("decode late ended", stream, ended),
            ("decode late unstamped", stream, ended),
            ("decode answered unstamped", stream, ended),
            ("decode relayed ended", stream, ended),
            ("decode finished cut", stream, cut),
        ],
    );
}

#[test]
fn a_decode_failed_by_the_runs_end_is_not_named() {
    let test = "a_decode_failed_by_the_runs_end_is_not_named";
    let cases = [
        "decode aborted cut",
        "decode aborting cut",
        "decode aborting closed",
        "decode aborting unstamped",
    ];
    for child in ended(test, cases).into_iter().flatten() {
        let said = String::from_utf8_lossy(&child.stderr);
        assert_eq!(child.status.code(), Some(1), "{said}");
        let why: Vec<_> = said
            .lines()
            .filter(|l| l.starts_with("router LP: "))
            .collect();
        let abort = format!(
            "router LP: the clock refused the request with ClockAbort: {ABORT}; ending the run"
        );
        assert_eq!(why, [abort], "{said}");
    }
}

#[test]
fn a_stop_while_a_decode_event_is_awaited_leaves_its_stream_whole() {
    let test = "a_stop_while_a_decode_event_is_awaited_leaves_its_stream_whole";
    if let Some([child]) = ended(test, ["decode stopped whole"]) {
        let said = String::from_utf8_lossy(&child.stderr);
        assert!(child.status.success(), "{said}");
        assert!(said.contains("answered 200 OK, whole: true"), "{said}");
    }
}

/// `child` ended no run, and its router logged `failed`, `why` it did, and that
/// it was after a stop.
fn warned(case: &str, child: &Output, failed: &str, why: &str) {
    let said = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{case}: {said}");
    let line = said
        .lines()
        .find(|l| l.contains(&format!("WARN mesh::compass_router: router LP: {failed}")));
    let line = line.unwrap_or_else(|| panic!("{case}: no warning of the failure in {said}"));
    assert!(line.contains(why), "{case}: {line}");
    assert!(line.ends_with(", after a stop"), "{case}: {line}");
}

#[test]
fn a_decode_failed_by_a_stop_ends_no_run() {
    let test = "a_decode_failed_by_a_stop_ends_no_run";
    let stream = "request 0 failed in its decode's stream from frontend-D->router:stream: ";
    let failed_at = "request 0 failed 500 Internal Server Error in its decode while at ";
    let [broken, no_done] = ["IncompleteBody", "it ended with no stamped [DONE]"];
    let [cut, failed, ended_early] = [
        "answered 200 OK, whole: false",
        "answered 500 Internal Server Error, whole: true",
        "answered 200 OK, whole: true",
    ];
    let cases = [
        ("decode stopped cut", cut, stream, broken),
        ("decode stopping cut", cut, stream, broken),
        ("decode stopping unstamped", ended_early, stream, no_done),
        ("decode stopped error", failed, failed_at, "boom"),
        ("decode stopped ended", ended_early, stream, no_done),
        ("decode over unstamped", ended_early, stream, no_done),
    ];
    let children = ended(test, cases.map(|(case, ..)| case));
    for ((case, answer, at, why), child) in cases.into_iter().zip(children.into_iter().flatten()) {
        warned(case, &child, at, why);
        let said = String::from_utf8_lossy(&child.stderr);
        assert!(said.contains(answer), "{case}: {said}");
    }
}

#[test]
fn a_decode_cut_after_its_cancel_ends_no_run() {
    let test = "a_decode_cut_after_its_cancel_ends_no_run";
    if let Some([child]) = ended(test, ["decode cancelled cut"]) {
        let said = String::from_utf8_lossy(&child.stderr);
        assert!(child.status.success(), "{said}");
        assert!(said.contains("answered 200 OK, whole: false"), "{said}");
    }
}

#[test]
fn a_cancel_undelivered_after_a_stop_ends_no_run() {
    let test = "a_cancel_undelivered_after_a_stop_ends_no_run";
    let case = "decode undelivered cut";
    if let Some([child]) = ended(test, [case]) {
        let failed = "a cancel on router->frontend-D:http was not delivered: ";
        warned(case, &child, failed, "error sending request");
    }
}
