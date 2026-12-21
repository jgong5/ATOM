// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A refused request holds its worker loads until its refusal's turn on the
//! router LP, against a scripted clock authority and two prefill workers
//! placed by `least_load`. Request a is placed at 0.5 and refused at 1.5;
//! request b is placed at 1.0 between them, so it sees a's load wherever the
//! wall clock puts a's refusal. Each run is a process of its own (the router LP
//! is one per process): in one, a's refusal reaches the router before b is
//! sent; in the other, only after b has reached its worker. Both place b alike.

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
use tokio::{net::TcpListener, sync::Notify};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

const TEST: &str = "a_refused_request_places_the_next_alike_in_two_runs";
/// Set in a child run: `fast` or `slow`, how soon a's refusal comes back.
const RUN_ENV: &str = "COMPASS_REFUSED_LOADS_RUN";

/// What the prefill workers share: the prompts each was sent, whether a's
/// refusal waits for b, and b's arrival at a worker.
type Shared = (Arc<Mutex<Vec<(usize, String)>>>, bool, Arc<Notify>);

/// Prefill worker `index`: it refuses each request on
/// `frontend-P->router:answer`, a's as seq 0 at 1.5 and b's as seq 1 at 2.5.
async fn refuse(
    State((index, (seen, slow, b_in))): State<(usize, Shared)>,
    body: Bytes,
) -> axum::response::Response {
    let body: Value = serde_json::from_slice(&body).unwrap();
    let prompt = body["prompt"].as_str().unwrap().to_owned();
    seen.lock().unwrap().push((index, prompt.clone()));
    let stamp = if prompt == "a" {
        if slow {
            b_in.notified().await;
        }
        "a=1.5;s=0;c=frontend-P->router:answer"
    } else {
        b_in.notify_one();
        "a=2.5;s=1;c=frontend-P->router:answer"
    };
    let body = Json(json!({"error": {"message": "too long"}}));
    (StatusCode::BAD_REQUEST, [(ANSWER_HEADER, stamp)], body).into_response()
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

/// One run: prints the prefill worker index a and b went to.
async fn run(slow: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 5.0, "released": {
            "traffic->router:http": [[0, 0.5], [1, 1.0]],
            "frontend-P->router:answer": [[0, 1.5], [1, 2.5]],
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
        r#"{"router->traffic:answer": 0.25, "router->frontend-P:http": 0.125,
            "router->frontend-D:relay": 0.5}"#,
    );
    compass_router::start();

    let config = RouterConfig {
        backend: BackendType::Atom,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: Some(PolicyConfig::LeastLoad {
                request_token_equivalent: 512,
            }),
            decode_policy: None,
            encode: Default::default(),
        },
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
    let shared: Shared = (Arc::default(), slow, Arc::new(Notify::new()));
    let info = || async { Json(json!({"tp_size": 1, "kv_role": "kv_producer"})) };
    let mut workers = vec![];
    for index in 0..2 {
        let app = Router::new()
            .route("/v1/completions", post(refuse))
            .route("/kv_transfer_info", get(info))
            .with_state((index, shared.clone()));
        let kind = WorkerType::Prefill {
            bootstrap_port: None,
        };
        workers.push(registered(&context, &serve(app).await, kind));
    }
    let decode = serve(Router::new().route("/kv_transfer_info", get(info))).await;
    workers.push(registered(&context, &decode, WorkerType::Decode));
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let send = |prompt: &str, stamp: &str| {
        let request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .header("tracestate", format!("compass={stamp}"))
            .body(Body::from(
                json!({"model": "m", "prompt": prompt, "stream": true}).to_string(),
            ))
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
    for (sent, answer) in [
        (a, "a=1.75;s=0;c=router->traffic:answer"),
        (b, "a=2.75;s=1;c=router->traffic:answer"),
    ] {
        let response = sent
            .await
            .unwrap()
            .expect("the refusal is answered")
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()[ANSWER_HEADER], answer);
    }
    for worker in &workers {
        assert_eq!(worker.load(), 0, "{} holds no load", worker.url());
    }
    // A worker by its place in the router's order, by base URL: alike in each run.
    let place = |i: usize| {
        (workers[..2].iter())
            .filter(|w| w.url() < workers[i].url())
            .count()
    };
    let mut seen = shared.0.lock().unwrap().clone();
    seen.sort_by(|x, y| x.1.cmp(&y.1));
    let placed: Vec<String> = (seen.iter())
        .map(|(i, p)| format!("{p}->{}", place(*i)))
        .collect();
    println!("placed: {}", placed.join(" "));
}

#[test]
fn a_refused_request_places_the_next_alike_in_two_runs() {
    if let Ok(mode) = std::env::var(RUN_ENV) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        return runtime.block_on(run(mode == "slow"));
    }
    let placed = |mode: &str| {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact", "--nocapture"])
            .env(RUN_ENV, mode)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "the {mode} run failed:\n{stdout}\n{stderr}"
        );
        let line = stdout.lines().find_map(|l| l.strip_prefix("placed: "));
        line.expect("the run prints its placements").to_owned()
    };
    let (fast, slow) = (placed("fast"), placed("slow"));
    assert_eq!(
        fast, slow,
        "b is placed alike however soon a's refusal comes back"
    );
}
