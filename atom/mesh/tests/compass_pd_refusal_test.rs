// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A frontend's stamped refusal passes the router LP to traffic, against a
//! scripted clock authority and two scripted workers: prefill refuses the
//! first request on `frontend-P->router:answer`, and decode the second,
//! relayed one on `frontend-D->router:stream`. Each is held on its channel
//! and answered restamped for the router's channel of its kind to traffic.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use mesh::{
    app_context::AppContext,
    compass_clock::ENDPOINT_ENV,
    compass_router::{self, ANSWER_HEADER, LOOKAHEADS_ENV, SEED_ENV},
    config::{types::BackendType, RouterConfig, RoutingMode},
    core::{BasicWorkerBuilder, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
};
use serde_json::json;
use tokio::net::TcpListener;
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

/// A worker serving `/v1/completions`: prefill refuses its first request and
/// relays its second, decode refuses each.
async fn worker(prefill: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let served = Arc::new(AtomicUsize::new(0));
    let completions = move || {
        let first = served.fetch_add(1, Ordering::SeqCst) == 0;
        async move {
            let refusal = |stamp: &'static str| {
                let body = Json(json!({"error": {"message": "too long"}}));
                (StatusCode::BAD_REQUEST, [(ANSWER_HEADER, stamp)], body).into_response()
            };
            match (prefill, first) {
                (true, true) => refusal("a=1.5;s=0;c=frontend-P->router:answer"),
                (true, false) => {
                    Json(json!({"kv_transfer_params": {"compass": "a:2.5;s:0", "dp_rank": 0}}))
                        .into_response()
                }
                (false, _) => refusal("a=3.5;s=0;c=frontend-D->router:stream"),
            }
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

#[tokio::test(flavor = "multi_thread")]
async fn a_stamped_refusal_goes_on_to_traffic_restamped() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 5.0, "released": {
            "traffic->router:http": [[0, 0.5], [1, 2.0]],
            "frontend-P->router:answer": [[0, 1.5]],
            "frontend-P->router:relay": [[0, 2.5]],
            "frontend-D->router:stream": [[0, 3.5]],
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
            "router->frontend-D:relay": 0.5, "router->frontend-P:http": 0.125}"#,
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
    let (prefill, decode) = (worker(true).await, worker(false).await);
    let prefill_kind = WorkerType::Prefill {
        bootstrap_port: None,
    };
    registered(&context, &prefill, prefill_kind);
    registered(&context, &decode, WorkerType::Decode);
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    for (stamp, answer) in [
        ("a:0.5;s:0", "a=1.75;s=0;c=router->traffic:answer"),
        ("a:2.0;s:1", "a=3.75;s=0;c=router->traffic:stream"),
    ] {
        let request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .header("tracestate", format!("compass={stamp}"))
            .body(Body::from(
                json!({"model": "m", "prompt": "hi", "stream": true}).to_string(),
            ))
            .unwrap();
        let answered = app.clone().oneshot(request);
        let response = tokio::time::timeout(std::time::Duration::from_secs(60), answered)
            .await
            .expect("the refusal is answered")
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()[ANSWER_HEADER], answer);
    }
}
