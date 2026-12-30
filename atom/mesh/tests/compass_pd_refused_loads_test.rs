// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A refused request holds its worker loads until its refusal's turn on the
//! router LP, against a scripted clock authority and two workers on the side
//! placed by `least_load`. Request a is placed at 0.5 and refused at 1.5;
//! request b is placed at 1.0 between them, so it sees a's load wherever the
//! wall clock puts a's refusal. The cases: prefill refuses a, with two
//! prefill workers; prefill refuses a under a chunked transfer, which sent a to
//! decode too, with two decode workers; decode refuses a under a chunked
//! transfer, with two decode workers; decode refuses a's relay, with two
//! decode workers; and on the late-kv dispatch (`atom_pd_concurrent`), with
//! two prefill workers, prefill refuses a, or decode refuses a before prefill
//! answers. Each run is a process of its own (the router LP is one per
//! process): in one, a's refusal reaches the router before b is sent; in the
//! other, only after b has reached its prefill. Both place b alike.

use std::{
    process::Command,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use mesh::{
    app_context::AppContext,
    compass_clock::ENDPOINT_ENV,
    compass_router::{self, ANSWER_HEADER, LOOKAHEADS_ENV, SEED_ENV},
    config::{types::BackendType, PolicyConfig, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::Semaphore};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

/// Set in a child run: `<case> <fast|slow>`, the case and how soon a's
/// refusal comes back.
const RUN_ENV: &str = "COMPASS_REFUSED_LOADS_RUN";

/// Who refuses a and b, and so which side's placement is read.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Case {
    Prefill,
    Chunked,
    ChunkedDecode,
    Decode,
    LateKv,
    LateKvDecode,
}

/// What the workers share: (prefill, worker index, prompt) for each request
/// sent, whether a's refusal waits for b, a's and b's arrival at prefill (a
/// permit once each arrived, never taken), and a's and b's cancels (a permit
/// for each cancel sent of it).
type Shared = (
    Arc<Mutex<Vec<(bool, usize, String)>>>,
    bool,
    Arc<[Semaphore; 2]>,
    Arc<[Semaphore; 2]>,
);

/// A worker on the prefill side or not, `index` on its side. The refusing
/// side refuses a as seq 0 at 1.5 and b as seq 1 at 2.5, on
/// `frontend-P->router:answer` from prefill, else `frontend-D->router:stream`.
/// Under a decode refusal of a relay prefill relays each; elsewhere the side
/// that does not refuse answers only once a cancel came, with 499 and no stamp,
/// as a frontend hung up by one does: under a chunked transfer the other leg
/// gets one. On the late-kv dispatch decode refuses each only once it arrived
/// at prefill: the router drops its prefill leg at decode's answer.
/// A cancel names its request by its seq on the leg's channel, a's 0 and b's
/// 1, as each is sent there first. Each answers a cancel 204.
async fn worker(
    State((prefill, index, case, shared)): State<(bool, usize, Case, Shared)>,
    body: Bytes,
) -> axum::response::Response {
    let (seen, slow, in_prefill, cancels) = shared;
    let body: Value = serde_json::from_slice(&body).unwrap();
    if let Some(seq) = body["compass_cancel"].as_u64() {
        cancels[seq as usize].add_permits(1);
        return StatusCode::NO_CONTENT.into_response();
    }
    let prompt = (body["prompt"].as_str())
        .or(body["messages"][0]["content"].as_str())
        .unwrap()
        .to_owned();
    seen.lock().unwrap().push((prefill, index, prompt.clone()));
    let a = prompt == "a";
    let own = &in_prefill[usize::from(!a)];
    if prefill {
        own.add_permits(1);
    }
    let by_decode = matches!(
        case,
        Case::Decode | Case::LateKvDecode | Case::ChunkedDecode
    );
    let refuses = prefill != by_decode;
    if case == Case::LateKvDecode && !prefill {
        drop(own.acquire().await);
    }
    if refuses && a && slow {
        drop(in_prefill[1].acquire().await);
    }
    if case == Case::Decode && prefill {
        let stamp = if a { "a:0.75;s:0" } else { "a:1.75;s:1" };
        let params = json!({"kv_transfer_params": {"compass": stamp, "dp_rank": 0}});
        return Json(params).into_response();
    }
    if !refuses {
        cancels[usize::from(!a)].acquire().await.unwrap().forget();
        let status = StatusCode::from_u16(499).unwrap();
        return (status, Json(json!({"detail": "client disconnected"}))).into_response();
    }
    let channel = if prefill {
        "frontend-P->router:answer"
    } else {
        "frontend-D->router:stream"
    };
    let stamp = if a { "a=1.5;s=0" } else { "a=2.5;s=1" };
    let stamp = format!("{stamp};c={channel}");
    let body = Json(json!({"error": {"message": "too long"}}));
    (StatusCode::BAD_REQUEST, [(ANSWER_HEADER, stamp)], body).into_response()
}

/// Decode's late-kv route: [`worker`] on line 1, the decode request. Line 2
/// comes only once prefill answers, so the rest of the body is not read.
async fn late_kv_worker(
    state: State<(bool, usize, Case, Shared)>,
    body: Body,
) -> axum::response::Response {
    let mut chunks = body.into_data_stream();
    let mut line = vec![];
    while !line.contains(&b'\n') {
        match chunks.next().await {
            Some(Ok(chunk)) => line.extend_from_slice(&chunk),
            // The router hung up first; nothing reads this answer.
            _ => return StatusCode::BAD_REQUEST.into_response(),
        }
    }
    worker(state, line.into()).await
}

async fn serve(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

fn registered(context: &AppContext, url: &str, kind: WorkerType) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model_id("m")
            .worker_type(kind)
            .build(),
    );
    context.worker_registry.register(worker.clone());
    worker
}

/// One run: prints the worker index a and b went to on the placed side.
async fn run(case: Case, slow: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let released = match case {
        Case::Decode => json!({
            "traffic->router:http": [[0, 0.5], [1, 1.0]],
            "frontend-P->router:relay": [[0, 0.75], [1, 1.75]],
            "frontend-D->router:stream": [[0, 1.5], [1, 2.5]],
        }),
        Case::LateKvDecode | Case::ChunkedDecode => json!({
            "traffic->router:http": [[0, 0.5], [1, 1.0]],
            "frontend-D->router:stream": [[0, 1.5], [1, 2.5]],
        }),
        _ => json!({
            "traffic->router:http": [[0, 0.5], [1, 1.0]],
            "frontend-P->router:answer": [[0, 1.5], [1, 2.5]],
        }),
    };
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 5.0, "released": released});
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
    // An `http` channel to decode makes the transfer chunked.
    let (answer, to_decode) = match case {
        Case::Prefill | Case::LateKv => ("answer", "relay\": 0.5"),
        Case::Chunked => ("answer", "http\": 0.0625"),
        Case::ChunkedDecode => ("stream", "http\": 0.0625"),
        Case::Decode | Case::LateKvDecode => ("stream", "relay\": 0.5"),
    };
    let lookaheads = format!(
        r#"{{"router->traffic:{answer}": 0.25, "router->frontend-P:http": 0.125,
            "router->frontend-D:{to_decode}}}"#
    );
    std::env::set_var(LOOKAHEADS_ENV, lookaheads);
    compass_router::start();

    let least_load = || {
        Some(PolicyConfig::LeastLoad {
            request_token_equivalent: 512,
        })
    };
    // The placed side has two workers and a load-reading policy.
    let late_kv = matches!(case, Case::LateKv | Case::LateKvDecode);
    let by_prefill = case == Case::Prefill || late_kv;
    let (prefill_policy, decode_policy) = match by_prefill {
        true => (least_load(), None),
        false => (None, least_load()),
    };
    let mut config = RouterConfig {
        backend: BackendType::Atom,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy,
            decode_policy,
            encode: Default::default(),
        },
        disable_retries: true,
        atom_pd_concurrent: late_kv,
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
    let shared: Shared = (
        Arc::default(),
        slow,
        Arc::new([Semaphore::new(0), Semaphore::new(0)]),
        Arc::new([Semaphore::new(0), Semaphore::new(0)]),
    );
    let mut info = json!({"tp_size": 1, "kv_role": "kv_producer"});
    if matches!(case, Case::Chunked | Case::ChunkedDecode) {
        info["chunked_transfer"] = json!({
            "remote_host": "compass-simulated.invalid", "remote_handshake_port": 6301,
            "remote_pp_size": 1, "block_size": 16, "dcp_size": 1,
        });
    }
    let mut workers = vec![];
    for prefill in [true, false] {
        for index in 0..1 + usize::from(prefill == by_prefill) {
            let info = info.clone();
            let app = Router::new()
                .route("/v1/completions", post(worker))
                .route("/v1/chat/completions", post(worker))
                .route("/v1/pd/late_kv/chat/completions", post(late_kv_worker))
                .route("/kv_transfer_info", get(move || async move { Json(info) }))
                .with_state((prefill, index, case, shared.clone()));
            let kind = match prefill {
                true => WorkerType::Prefill {
                    bootstrap_port: None,
                },
                false => WorkerType::Decode,
            };
            let url = serve(app).await;
            workers.push((prefill, registered(&context, &url, kind)));
        }
    }
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    // The late-kv dispatch takes chat requests alone.
    let send = |prompt: &str, stamp: &str| {
        let (route, body) = match late_kv {
            true => (
                "/v1/chat/completions",
                json!({"model": "m", "messages": [{"role": "user", "content": prompt}], "stream": true}),
            ),
            false => (
                "/v1/completions",
                json!({"model": "m", "prompt": prompt, "stream": true}),
            ),
        };
        let request = Request::post(route)
            .header("content-type", "application/json")
            .header("tracestate", format!("compass={stamp}"))
            .body(Body::from(body.to_string()))
            .unwrap();
        tokio::spawn(tokio::time::timeout(
            Duration::from_secs(60),
            app.clone().oneshot(request),
        ))
    };
    let a = send("a", "a:0.5;s:0");
    if !slow {
        // a is refused at once; its handler has returned well before b is sent.
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let b = send("b", "a:1.0;s:1");
    for (sent, stamp) in [(a, "a=1.75;s=0"), (b, "a=2.75;s=1")] {
        let response = sent
            .await
            .unwrap()
            .expect("the refusal is answered")
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let stamp = format!("{stamp};c=router->traffic:{answer}");
        assert_eq!(response.headers()[ANSWER_HEADER], stamp.as_str());
    }
    for (_, worker) in &workers {
        assert_eq!(worker.load(), 0, "{} holds no load", worker.url());
    }
    // A worker by its place in the router's order, by base URL: alike in each run.
    let url = |prefill: bool, index: usize| {
        let mut side = workers.iter().filter(|(p, _)| *p == prefill);
        side.nth(index).unwrap().1.url().to_owned()
    };
    let place = |prefill: bool, index: usize| {
        let own = url(prefill, index);
        (workers.iter())
            .filter(|(p, w)| *p == prefill && w.url() < own.as_str())
            .count()
    };
    let mut seen: Vec<_> = (shared.0.lock().unwrap().iter())
        .filter(|(prefill, ..)| *prefill == by_prefill)
        .cloned()
        .collect();
    seen.sort_by(|x, y| x.2.cmp(&y.2));
    let placed: Vec<String> = (seen.iter())
        .map(|(prefill, i, p)| format!("{p}->{}", place(*prefill, *i)))
        .collect();
    println!("placed: {}", placed.join(" "));
}

/// Runs `test` in a child process for `case` twice, a's refusal fast and
/// slow, and checks b is placed alike; in a child run, runs the run it names.
fn two_runs(test: &str, case: Case) {
    if let Ok(run_env) = std::env::var(RUN_ENV) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(run(case, run_env.ends_with(" slow")));
        // Dropping the runtime closes the clock's connection, on which the
        // router LP ends the process with a failure: end it first.
        std::process::exit(0);
    }
    let placed = |mode: &str| {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact", "--nocapture"])
            .env(RUN_ENV, format!("{case:?} {mode}"))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "the {mode} run failed:\n{stdout}\n{stderr}"
        );
        let line = stdout.lines().find_map(|l| l.split_once("placed: "));
        line.expect("the run prints its placements").1.to_owned()
    };
    let (fast, slow) = (placed("fast"), placed("slow"));
    assert_eq!(
        fast, slow,
        "b is placed alike however soon a's refusal comes back"
    );
    assert_eq!(fast, "a->0 b->1", "b sees a's load");
}

#[test]
fn a_refused_request_places_the_next_alike_in_two_runs() {
    two_runs(
        "a_refused_request_places_the_next_alike_in_two_runs",
        Case::Prefill,
    );
}

#[test]
fn a_chunked_prefill_refusal_places_the_next_decode_alike_in_two_runs() {
    two_runs(
        "a_chunked_prefill_refusal_places_the_next_decode_alike_in_two_runs",
        Case::Chunked,
    );
}

#[test]
fn a_chunked_decode_refusal_places_the_next_decode_alike_in_two_runs() {
    two_runs(
        "a_chunked_decode_refusal_places_the_next_decode_alike_in_two_runs",
        Case::ChunkedDecode,
    );
}

#[test]
fn a_decode_refusal_places_the_next_alike_in_two_runs() {
    two_runs(
        "a_decode_refusal_places_the_next_alike_in_two_runs",
        Case::Decode,
    );
}

#[test]
fn a_late_kv_prefill_refusal_places_the_next_alike_in_two_runs() {
    two_runs(
        "a_late_kv_prefill_refusal_places_the_next_alike_in_two_runs",
        Case::LateKv,
    );
}

#[test]
fn a_late_kv_decode_refusal_before_prefill_places_the_next_alike_in_two_runs() {
    two_runs(
        "a_late_kv_decode_refusal_before_prefill_places_the_next_alike_in_two_runs",
        Case::LateKvDecode,
    );
}
