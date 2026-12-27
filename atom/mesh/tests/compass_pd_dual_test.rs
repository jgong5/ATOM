// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! The router LP on SGLang's dual dispatch, against a scripted clock authority
//! and one worker a side. Five streamed requests are at both workers at once:
//! `early`'s first decode event is released before its prefill's `[DONE]`,
//! `whole`'s whole decode stream is, `cancelled` is cancelled, and `p_refused`
//! and `d_refused` are refused by prefill and by decode. The last three's other
//! answers stay open until every message is handled, so each load is dropped
//! in a turn. The run is made twice with one seed, each in a process of its own
//! (the router LP is one per process), and draws the same room ids. A leg that
//! fails with no stamp, decode's even after its prefill's end, a prefill's
//! stream that ends with no `[DONE]` or a decode's cut or ended before its own
//! ends the run, naming the request and the leg; `whole`'s decode is cut after
//! its `[DONE]` in the first run and ends there in the second, which ends nothing.

use std::{
    io,
    process::{Command, Output},
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode},
    response::IntoResponse,
    routing::post,
    Router,
};
use futures_util::StreamExt;
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    compass_clock::ENDPOINT_ENV,
    compass_router::{self, ANSWER_HEADER, LOOKAHEADS_ENV, SEED_ENV},
    config::{types::BackendType, PolicyConfig, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    determinism,
    routers::RouterFactory,
    server::{build_app, AppState},
};
use rand::RngCore;
use serde_json::{json, Value};
use tokio::{
    net::{TcpListener, TcpStream},
    runtime::{Handle, Runtime},
    sync::Semaphore,
};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

const TEST: &str = "a_dual_request_is_held_leg_by_leg_and_every_load_drops_in_a_turn";
const LOST_TEST: &str = "a_dual_leg_failed_unstamped_ends_the_run_naming_it";
/// In a child: `all`; `ended`, the same with `whole`'s decode not cut; or the
/// prompt of the one request, which fails with no stamp: the leg that answers
/// it 500, `late`, decode's 500 after prefill's `[DONE]`, or the leg whose
/// stream is cut, `cut` or `decode_cut`, or ends with no `[DONE]`, `decode_ended`.
const RUN_ENV: &str = "COMPASS_DUAL_TEST_RUN";
const REQUESTS: [&str; 5] = ["early", "cancelled", "p_refused", "d_refused", "whole"];
/// The prompts of `early`, a batch: drawing a room id for each takes longer
/// than the next request takes to its own draw, once the turn is passed on.
const BATCH: usize = 1 << 14;

/// What each worker was sent: (prefill, tracestate, body).
type Seen = Arc<Mutex<Vec<(bool, String, Value)>>>;

/// The prompt that names a request, the first of a batch.
fn name(body: &Value) -> Option<&str> {
    let prompt = &body["prompt"];
    prompt.as_str().or_else(|| prompt[0].as_str())
}

/// A worker: it answers a cancel 204, and a request by its prompt.
async fn worker(
    State((seen, prefill, later)): State<(Seen, bool, Arc<Semaphore>)>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    let state = headers["tracestate"].to_str().unwrap().to_owned();
    let body: Value = serde_json::from_slice(&body).unwrap();
    seen.lock().unwrap().push((prefill, state, body.clone()));
    let refusal = |stamp: &str| {
        let body = r#"{"error": {"message": "no room"}}"#;
        (StatusCode::BAD_REQUEST, [(ANSWER_HEADER, stamp)], body).into_response()
    };
    let run = std::env::var(RUN_ENV).unwrap();
    let whole_cut = run == "all" && name(&body) == Some("whole");
    let cut = !prefill && (whole_cut || run == "decode_cut");
    let events = match (name(&body), prefill) {
        (Some("late"), false) => {
            later.acquire().await.unwrap().forget();
            return (StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response();
        }
        (Some("prefill"), true) | (Some("decode"), false) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response()
        }
        (None, _) => return StatusCode::NO_CONTENT.into_response(),
        (Some("p_refused"), true) => return refusal("a=1.5625;s=0;c=frontend-P->router:answer"),
        (Some("d_refused"), false) => return refusal("a=1.625;s=2;c=frontend-D->router:stream"),
        (Some("early"), true) => vec![
            ": compass a=1.125 s=-\ndata: p\n\n",
            ": compass a=1.375 s=0\ndata: p\n\n",
            ": compass a=1.5 s=1\ndata: [DONE]\n\n",
        ],
        (Some("early"), false) => vec![
            ": compass a=1.25 s=0\ndata: x\n\n",
            ": compass a=1.3 s=-\ndata: y\n\n",
            ": compass a=2.0 s=3\ndata: [DONE]\n\n",
        ],
        (Some("cut"), true) => vec![": compass a=1.125 s=-\ndata: p\n\n"],
        (Some("decode_cut" | "decode_ended"), false) => vec![": compass a=1.25 s=-\ndata: x\n\n"],
        (Some("late"), true) => vec![": compass a=1.5 s=0\ndata: [DONE]\n\n"],
        (Some("whole"), true) => vec![": compass a=1.75 s=2\ndata: [DONE]\n\n"],
        (Some("whole"), false) => vec![": compass a=1.4375 s=1\ndata: [DONE]\n\n"],
        _ => vec![],
    };
    let open = events.is_empty();
    let end = futures_util::stream::once(async move {
        if open {
            later.acquire().await.unwrap().forget();
        }
        if cut {
            // An error at once would drop the last event unwritten.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        cut.then(|| Err(io::Error::other("cut")))
    });
    let events = futures_util::stream::iter(events.into_iter().map(|e| Some(Ok(e)))).chain(end);
    let body = events.filter_map(std::future::ready);
    let kind = [("content-type", "text/event-stream")];
    (kind, Body::from_stream(body)).into_response()
}

fn request(stamp: &str, body: String) -> Request<Body> {
    Request::post("/v1/completions")
        .header("content-type", "application/json")
        .header("tracestate", format!("compass={stamp}"))
        .body(Body::from(body))
        .unwrap()
}

/// Release `released` with the grant `until`; the log of handling it.
async fn grant(sock: &mut TcpStream, until: Value, released: Value) -> Value {
    let grant = json!({"kind": "GRANT", "G": until, "released": released});
    write_frame(sock, grant).await;
    let handled = tokio::time::timeout(Duration::from_secs(10), read_frame(sock)).await;
    handled.expect("every released message is handled")["log"].take()
}

async fn run(which: String, clock_loop: &Handle) {
    let requests = match which.as_str() {
        "all" | "ended" => REQUESTS.to_vec(),
        leg => vec![leg],
    };
    let clock = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", clock.local_addr().unwrap());
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(
        LOOKAHEADS_ENV,
        r#"{"router->traffic:stream": 0.25, "router->traffic:answer": 0.25,
            "router->frontend-P:http": 0.125, "router->frontend-D:http": 0.0625}"#,
    );
    {
        let _in = clock_loop.enter();
        compass_router::start();
    }
    let (mut sock, _) = clock.accept().await.unwrap();
    read_frame(&mut sock).await;
    write_frame(&mut sock, json!({"kind": "JOINED", "now": 0.0, "seqs": {}})).await;
    read_frame(&mut sock).await;

    let mut config = RouterConfig {
        backend: BackendType::Sglang,
        // With one worker a side it draws no number: only room ids are drawn.
        policy: PolicyConfig::RoundRobin,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        ..Default::default()
    };
    config.prepare_pool.queue_timeout_ms = config.prepare_pool.prepare_timeout_ms;
    let prepare_runtime =
        mesh::core::prepare_pool::PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap())
            .unwrap();
    let context = AppContext::from_config(config, 5, prepare_runtime.handle()).await;
    let context = Arc::new(context.unwrap());
    let (seen, later) = (Seen::default(), Arc::new(Semaphore::new(0)));
    let mut workers = Vec::new();
    for prefill in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/v1/completions", post(worker))
            .with_state((seen.clone(), prefill, later.clone()));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let bootstrap_port = Some(8998);
        let kind = match prefill {
            true => WorkerType::Prefill { bootstrap_port },
            false => WorkerType::Decode,
        };
        let worker = BasicWorkerBuilder::new(format!("http://{address}"));
        let worker = worker.model_id("m").worker_type(kind).build();
        let worker: Arc<dyn Worker> = Arc::new(worker);
        context.worker_registry.register(worker.clone());
        workers.push(worker);
    }
    let loads = || workers.iter().map(|w| w.load()).collect::<Vec<_>>();
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let (mut clients, mut released) = (Vec::new(), Vec::new());
    for (seq, prompt) in requests.iter().enumerate() {
        let mut body = json!({"model": "m", "prompt": prompt, "stream": true});
        if *prompt == "early" {
            let mut prompts = vec![""; BATCH];
            prompts[0] = prompt;
            body["prompt"] = json!(prompts);
        }
        let at = 0.5 + 0.0625 * seq as f64;
        released.push((seq, at));
        let stamp = format!("a:{at:?};s:{seq}");
        let response = app.clone().oneshot(request(&stamp, body.to_string()));
        clients.push(tokio::spawn(async move {
            let response = response.await.unwrap();
            let refused = response.headers().get(ANSWER_HEADER).cloned();
            let refused = refused.map(|stamp| stamp.to_str().unwrap().to_owned());
            let body = response.into_body().collect().await.unwrap().to_bytes();
            refused.unwrap_or_else(|| String::from_utf8(body.to_vec()).unwrap())
        }));
    }
    let released = json!({"traffic->router:http": released});
    let placed = grant(&mut sock, json!(0.9), released).await;
    if which == "late" {
        let done = json!({"frontend-P->router:relay": [[0, 1.5]]});
        grant(&mut sock, json!(1.7), done).await;
        later.add_permits(1);
    }
    if requests.len() == 1 {
        // The failed leg ends the process first.
        tokio::time::sleep(Duration::from_secs(10)).await;
        std::process::exit(0);
    }
    assert_eq!(placed.as_array().unwrap().len(), 10, "{placed}");
    let posted = |n: usize| {
        let seen = seen.clone();
        let all = async move {
            while seen.lock().unwrap().len() < n {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), all)
    };
    posted(10).await.expect("every request is posted to both");
    assert_eq!(loads(), [5, 5]);

    let cancel = request("a:1.0;s:5", r#"{"compass_cancel": 1}"#.to_owned());
    let cancel = tokio::spawn(app.clone().oneshot(cancel));
    let first = json!({
        "traffic->router:http": [[5, 1.0]],
        "frontend-P->router:relay": [[0, 1.375], [1, 1.5]],
        "frontend-P->router:answer": [[0, 1.5625]],
        "frontend-D->router:stream": [[0, 1.25], [1, 1.4375], [2, 1.625]],
    });
    // Prefill's events, and decode's before their prefill's end, send nothing on.
    assert_eq!(
        grant(&mut sock, json!(1.7), first).await,
        json!([
            ["router->frontend-P:http", 5, 1.125],
            ["router->frontend-D:http", 5, 1.0625],
            ["router->traffic:stream", 0, 1.75],
            ["router->traffic:answer", 0, 1.8125],
            ["router->frontend-D:http", 6, 1.625],
            ["router->traffic:stream", 1, 1.875],
            ["router->frontend-P:http", 6, 1.75],
        ])
    );
    // `whole`'s decode stream has ended by now; its load waits for the turn. This
    // outlasts the second a failure waits before it ends the run.
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(loads(), [1, 2], "`whole` is at both and `early` at decode");
    let rest = json!({
        "frontend-P->router:relay": [[2, 1.75]],
        "frontend-D->router:stream": [[3, 2.0]],
    });
    assert_eq!(
        grant(&mut sock, json!(3.0), rest).await,
        json!([
            ["router->traffic:stream", 2, 2.0],
            ["router->traffic:stream", 3, 2.25],
        ])
    );
    assert_eq!(loads(), [0, 0], "each load is dropped in a turn");
    let end = json!({"kind": "GRANT", "G": "+inf", "released": {}});
    write_frame(&mut sock, end).await;

    later.add_permits(4);
    let cancelled = cancel.await.unwrap().unwrap();
    assert_eq!(cancelled.status(), StatusCode::NO_CONTENT);
    let answers = [
        ": compass a=1.75 s=0\ndata: x\n\n: compass a=1.75 s=-\ndata: y\n\n\
         : compass a=2.25 s=3\ndata: [DONE]\n\n",
        "",
        "a=1.8125;s=0;c=router->traffic:answer",
        "a=1.875;s=1;c=router->traffic:stream",
        ": compass a=2.0 s=2\ndata: [DONE]\n\n",
    ];
    for ((client, answer), prompt) in clients.into_iter().zip(answers).zip(REQUESTS) {
        assert_eq!(client.await.unwrap(), answer, "{prompt}");
    }
    posted(14).await.expect("each cancel is posted on");
    let seen = seen.lock().unwrap().clone();
    let mut cancels: Vec<_> = seen
        .iter()
        .filter_map(|(p, state, body)| Some((*p, &state[..], body["compass_cancel"].as_u64()?)))
        .collect();
    cancels.sort();
    assert_eq!(
        cancels,
        [
            (false, "compass=a:1.0625;s:5", 1),
            (false, "compass=a:1.625;s:6", 2),
            (true, "compass=a:1.125;s:5", 1),
            (true, "compass=a:1.75;s:6", 3),
        ]
    );
    let room = |prefill: bool, prompt: &str| {
        let sent = |(p, _, b): &&(bool, String, Value)| *p == prefill && name(b) == Some(prompt);
        seen.iter().find(sent).unwrap().2["bootstrap_room"].clone()
    };
    let rooms = REQUESTS.map(|prompt| room(true, prompt));
    assert!(rooms == REQUESTS.map(|prompt| room(false, prompt)));
    // A request draws an id for its pair, then one for each prompt of a batch.
    determinism::enable(7);
    let draw = |_| json!(determinism::rng().next_u64() & i64::MAX as u64);
    let drawn = REQUESTS.map(|prompt| match (prompt, draw(0)) {
        ("early", _) => (0..BATCH).map(draw).collect(),
        (_, id) => id,
    });
    assert!(rooms == drawn, "each request draws its ids in its own turn");
    println!("rooms: {:?}", &rooms[1..]);
}

/// The run `which` of `test`, in a process of its own; in that process, the
/// run itself, and None.
fn child(test: &str, which: &str) -> Option<Output> {
    if let Ok(which) = std::env::var(RUN_ENV) {
        // The clock's loop has threads of its own: on the requests', the turn a
        // request passes on would wait for that request's task to yield.
        let [requests, clock] = [(); 2].map(|_| Runtime::new().unwrap());
        requests.block_on(run(which, clock.handle()));
        return None;
    }
    let mut child = Command::new(std::env::current_exe().unwrap());
    let child = child.args([test, "--exact", "--nocapture"]);
    Some(child.env(RUN_ENV, which).output().unwrap())
}

#[test]
fn a_dual_request_is_held_leg_by_leg_and_every_load_drops_in_a_turn() {
    let rooms = |which| {
        let out = child(TEST, which)?;
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "the run failed:\n{stdout}\n{stderr}");
        let line = stdout.lines().find_map(|l| l.split_once("rooms: "));
        Some(line.expect("the run prints its room ids").1.to_owned())
    };
    if let Some(first) = rooms("all") {
        assert_eq!(rooms("ended"), Some(first), "one seed, the same room ids");
    }
}

#[test]
fn a_dual_leg_failed_unstamped_ends_the_run_naming_it() {
    let [in_prefill, early, late] = [
        ("prefill", "frontend-D"),
        ("decode", "frontend-P"),
        ("decode", "frontend-D"),
    ]
    .map(|(leg, at)| format!(" in its {leg} while at router->{at}:http as seq 0: "));
    let stream = " in its decode's stream from frontend-D->router:stream: ".to_owned();
    for (prompt, named, why) in [
        ("prefill", &in_prefill, "boom"),
        ("decode", &early, "boom"),
        ("late", &late, "boom"),
        ("cut", &in_prefill, "no stamped [DONE]"),
        ("decode_cut", &stream, "UnexpectedEof"),
        ("decode_ended", &stream, "no stamped [DONE]"),
    ] {
        let Some(out) = child(LOST_TEST, prompt) else {
            return;
        };
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "the run went on: {stderr}");
        assert!(stderr.contains(named), "{stderr}");
        assert!(stderr.contains(why), "{stderr}");
    }
}
