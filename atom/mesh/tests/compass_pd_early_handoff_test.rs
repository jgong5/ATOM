// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The router LP on an ATOM early handoff (#3773 + #3976), against a scripted
//! clock authority and two scripted workers. Prefill offers early handoff and
//! decode accepts it, so the router asks for it; prefill answers NDJSON, line
//! 1 the handoff (held as a relay) and, at once in wall time, line 2, its end,
//! stamped for its frontend's `done` channel. Decode is sent the relay while
//! prefill's load is still held, and that load ends only in line 2's turn,
//! which the clock releases after decode's first stream event: not at the wall
//! time the line was read.

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use axum::{
    body::Body,
    extract::State,
    http::Request,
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
use tokio::net::TcpListener;
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

/// What decode was sent, and prefill's load when it was.
type Seen = Arc<Mutex<Vec<(Value, usize)>>>;
static PREFILL: OnceLock<Arc<dyn Worker>> = OnceLock::new();

async fn prefill(Json(body): Json<Value>) -> axum::response::Response {
    assert_eq!(body["kv_transfer_params"]["early_handoff"], true, "{body}");
    let one = json!({"kv_transfer_params": {
        "compass": "a:1.5;s:0", "dp_rank": 0, "chunked_transfer": true,
        "do_remote_prefill": true, "transfer_id": "early-x"}});
    let two = json!({"atom_pd_prefill_done": {"ok": true}, "compass": "a:2.25;s:0"});
    let body = format!("{one}\n{two}\n");
    (
        [
            ("content-type", "application/x-ndjson"),
            ("x-atom-pd-early-handoff", "1"),
        ],
        body,
    )
        .into_response()
}

async fn decode(State(seen): State<Seen>, Json(body): Json<Value>) -> axum::response::Response {
    let load = PREFILL.get().map_or(usize::MAX, |p| p.load());
    seen.lock().unwrap().push((body, load));
    let events = ": compass a=2.0 s=0\ndata: x\n\n: compass a=2.5 s=1\ndata: [DONE]\n\n";
    ([("content-type", "text/event-stream")], events).into_response()
}

async fn serve(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

#[tokio::test(flavor = "multi_thread")]
async fn line_two_ends_the_prefill_load_in_its_turn() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let replies = [
        json!({"kind": "JOINED", "now": 0.0, "seqs": {}}),
        json!({"kind": "GRANT", "G": 3.0, "released": {
            "traffic->router:http": [[0, 0.5]],
            "frontend-P->router:relay": [[0, 1.5]],
            "frontend-D->router:stream": [[0, 2.0], [1, 2.5]],
            "frontend-P->router:done": [[0, 2.25]],
        }}),
        json!({"kind": "GRANT", "G": "+inf", "released": {}}),
    ];
    let served = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut read = Vec::new();
        for reply in replies {
            read.push(read_frame(&mut sock).await);
            write_frame(&mut sock, reply).await;
        }
        read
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
    let p_url = serve(Router::new().route("/v1/completions", post(prefill)).route(
        "/kv_transfer_info",
        get(|| async {
            Json(json!({"tp_size": 1, "kv_role": "kv_producer",
                            "early_handoff": {"version": 1}}))
        }),
    ))
    .await;
    let seen = Seen::default();
    let d_url = serve(
        Router::new()
            .route("/v1/completions", post(decode))
            .route(
                "/kv_transfer_info",
                get(|| async {
                    Json(json!({"tp_size": 1, "kv_role": "kv_consumer",
                                "chunked_receive": {"version": 1, "accepts": true,
                                                    "tp_size": 1}}))
                }),
            )
            .with_state(seen.clone()),
    )
    .await;
    let p: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&p_url)
            .model_id("m")
            .worker_type(WorkerType::Prefill {
                bootstrap_port: None,
            })
            .build(),
    );
    let d: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&d_url)
            .model_id("m")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    context.worker_registry.register(p.clone());
    context.worker_registry.register(d.clone());
    let _ = PREFILL.set(p.clone());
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
            json!({"model": "m", "prompt": "hi", "stream": true}).to_string(),
        ))
        .unwrap();
    let answered = async {
        let response = app.oneshot(request).await.unwrap();
        response.into_body().collect().await.unwrap().to_bytes()
    };
    let body = tokio::time::timeout(Duration::from_secs(10), answered)
        .await
        .expect("each hold point, line 2's too, is released in turn");
    assert_eq!(
        String::from_utf8(body.to_vec()).unwrap(),
        ": compass a=2.25 s=0\ndata: x\n\n: compass a=2.75 s=1\ndata: [DONE]\n\n"
    );
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    let (sent, load) = &seen[0];
    assert_eq!(sent["kv_transfer_params"]["compass"], "a:2.0;s:0");
    assert_eq!(sent["kv_transfer_params"]["transfer_id"], "early-x");
    assert_eq!(*load, 1, "prefill's load ended before line 2's turn");
    let read = served.await.unwrap();
    assert_eq!(p.load() + d.load(), 0);
    assert_eq!(
        read[2]["log"],
        json!([
            ["router->frontend-P:http", 0, 0.625],
            ["router->frontend-D:relay", 0, 2.0],
            ["router->traffic:stream", 0, 2.25],
            ["router->traffic:stream", 1, 2.75],
        ])
    );
}
