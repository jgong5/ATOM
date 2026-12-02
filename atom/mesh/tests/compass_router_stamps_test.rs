// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A real (unclocked) router recording an ATOM early handoff (#3773 + #3976)
//! with `ATOM_COMPASS_ROUTER_STAMPS` set: prefill answers NDJSON, line 1 the
//! handoff at once and line 2, its end, 200 ms later; decode is sent the
//! handoff meanwhile. The router keeps its stamps in memory and writes them
//! once asked (as its server does at its stop): P's line 1, decode's send,
//! line 2 and P's load guard's drop, each keyed by the transfer id, in that
//! order, on the host's monotonic clock.

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::Request,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    compass_stamps::{self, monotonic_ns, STAMPS_ENV},
    config::{types::BackendType, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn prefill(Json(body): Json<Value>) -> axum::response::Response {
    assert_eq!(body["kv_transfer_params"]["early_handoff"], true, "{body}");
    let one = json!({"kv_transfer_params": {
        "dp_rank": 0, "chunked_transfer": true,
        "do_remote_prefill": true, "transfer_id": "early-x"}});
    let two = json!({"atom_pd_prefill_done": {"ok": true}});
    let lines = async_stream(format!("{one}\n"), format!("{two}\n"));
    (
        [
            ("content-type", "application/x-ndjson"),
            ("x-atom-pd-early-handoff", "1"),
        ],
        Body::from_stream(lines),
    )
        .into_response()
}

/// Line 1 at once, line 2 200 ms later.
fn async_stream(
    one: String,
    two: String,
) -> impl futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> {
    futures_util::stream::unfold(0, move |k| {
        let (one, two) = (one.clone(), two.clone());
        async move {
            match k {
                0 => Some((Ok(bytes::Bytes::from(one)), 1)),
                1 => {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    Some((Ok(bytes::Bytes::from(two)), 2))
                }
                _ => None,
            }
        }
    })
}

async fn decode(Json(body): Json<Value>) -> axum::response::Response {
    assert_eq!(body["kv_transfer_params"]["transfer_id"], "early-x", "{body}");
    ([("content-type", "text/event-stream")], "data: x\n\ndata: [DONE]\n\n").into_response()
}

async fn serve(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

#[tokio::test(flavor = "multi_thread")]
async fn an_early_handoff_is_stamped_at_line_one_decode_s_send_line_two_and_the_guard_s_drop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("router.stamps");
    // Before the router's first stamp, which reads it once.
    std::env::set_var(STAMPS_ENV, &path);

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
    let d_url = serve(Router::new().route("/v1/completions", post(decode)).route(
        "/kv_transfer_info",
        get(|| async {
            Json(json!({"tp_size": 1, "kv_role": "kv_consumer",
                        "chunked_receive": {"version": 1, "accepts": true, "tp_size": 1}}))
        }),
    ))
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
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let before = monotonic_ns();
    let request = Request::post("/v1/completions")
        .header("content-type", "application/json")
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
        .expect("the request is answered");
    assert_eq!(&body[..], b"data: x\n\ndata: [DONE]\n\n");
    // P's end is watched past D's answer: wait for its load to go.
    for _ in 0..100 {
        if p.load() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(p.load() + d.load(), 0);
    assert!(!path.exists(), "nothing is written while the router serves");
    compass_stamps::write();

    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<(u64, String, String)> = text
        .lines()
        .map(|line| {
            let words: Vec<&str> = line.split(' ').collect();
            assert_eq!(words.len(), 3, "{line}");
            (words[0].parse().unwrap(), words[1].into(), words[2].into())
        })
        .collect();
    let kinds: Vec<&str> = lines.iter().map(|(_, kind, _)| kind.as_str()).collect();
    assert_eq!(kinds, ["l1", "d", "l2", "drop"]);
    assert!(lines.iter().all(|(_, _, key)| key == "early-x"));
    let ns: Vec<u64> = lines.iter().map(|(ns, _, _)| *ns).collect();
    assert!(before <= ns[0] && ns.windows(2).all(|w| w[0] <= w[1]));
    assert!(ns[3] <= monotonic_ns());
    // Line 2 came 200 ms after line 1, and the guard went with it.
    assert!(ns[2] - ns[0] >= 150_000_000, "{ns:?}");
}
