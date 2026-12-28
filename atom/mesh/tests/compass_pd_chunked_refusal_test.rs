// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! A refusal under the ATOM PD router's chunked transfer reaches traffic
//! stamped, against a scripted clock authority and a prefill and a decode
//! worker. Both legs refuse request a, prefill alone refuses b, and decode
//! alone refuses c. The refusal the router LP takes first goes on to traffic
//! restamped, and its turn sends a cancel to the other leg while the request
//! is still there: a's to prefill, which already refused it, b's to decode and
//! c's to prefill, each waiting until its cancel ends it with 499 and no stamp.
//! a's later prefill refusal is held and sends nothing on. Every load is
//! dropped and the router asks the clock again once all are handled.

use std::{sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode},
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
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::watch};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

/// A worker's state: whether it is prefill, the cancels it was sent, as
/// (tracestate, body), and the seqs those cancels name.
type Side = (
    bool,
    Arc<std::sync::Mutex<Vec<(String, Value)>>>,
    watch::Sender<Vec<u64>>,
);

/// A worker: it answers a cancel 204. Prefill refuses a and b; decode refuses
/// a and c. Any other request waits for its cancel and is answered 499 with
/// no stamp, as a frontend hung up by a cancel answers.
async fn worker(
    State((prefill, cancels, cancelled)): State<Side>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    let state = headers["tracestate"].to_str().unwrap().to_owned();
    let body: Value = serde_json::from_slice(&body).unwrap();
    if let Some(seq) = body["compass_cancel"].as_u64() {
        cancels.lock().unwrap().push((state, body));
        cancelled.send_modify(|seqs| seqs.push(seq));
        return StatusCode::NO_CONTENT.into_response();
    }
    let seq: u64 = state.rsplit("s:").next().unwrap().parse().unwrap();
    let refusal = match (prefill, body["prompt"].as_str().unwrap()) {
        (true, "a") => Some("a=1.5;s=0;c=frontend-P->router:answer"),
        (true, "b") => Some("a=1.625;s=1;c=frontend-P->router:answer"),
        (false, "a") => Some("a=1.25;s=0;c=frontend-D->router:stream"),
        (false, "c") => Some("a=1.75;s=1;c=frontend-D->router:stream"),
        _ => None,
    };
    if let Some(stamp) = refusal {
        let body = Json(json!({"error": {"message": "too long"}}));
        return (StatusCode::BAD_REQUEST, [(ANSWER_HEADER, stamp)], body).into_response();
    }
    let mut seqs = cancelled.subscribe();
    seqs.wait_for(|seqs| seqs.contains(&seq)).await.unwrap();
    let status = StatusCode::from_u16(499).unwrap();
    (status, Json(json!({"detail": "client disconnected"}))).into_response()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chunked_refusal_by_either_leg_or_both_reaches_traffic_stamped() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let served = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let grant = json!({"kind": "GRANT", "G": 3.0, "released": {
            "traffic->router:http": [[0, 0.5], [1, 0.75], [2, 0.875]],
            "frontend-D->router:stream": [[0, 1.25], [1, 1.75]],
            "frontend-P->router:answer": [[0, 1.5], [1, 1.625]],
        }});
        for reply in [json!({"kind": "JOINED", "now": 0.0, "seqs": {}}), grant] {
            read_frame(&mut sock).await;
            write_frame(&mut sock, reply).await;
        }
        let handled = read_frame(&mut sock).await;
        let end = json!({"kind": "GRANT", "G": "+inf", "released": {}});
        write_frame(&mut sock, end).await;
        handled
    });
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(
        LOOKAHEADS_ENV,
        r#"{"router->traffic:stream": 0.25, "router->traffic:answer": 0.25,
            "router->frontend-P:http": 0.125, "router->frontend-D:http": 0.0625}"#,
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
    let mut sides = Vec::new();
    for prefill in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let info = json!({"tp_size": 1, "kv_role": "kv_producer", "chunked_transfer": {
            "remote_host": "compass-simulated.invalid", "remote_handshake_port": 6301,
            "remote_pp_size": 1, "block_size": 16, "dcp_size": 1,
        }});
        let side: Side = (prefill, Arc::default(), watch::Sender::new(Vec::new()));
        let app = Router::new()
            .route("/v1/completions", post(worker))
            .route("/kv_transfer_info", get(move || async move { Json(info) }))
            .with_state(side.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let kind = if prefill {
            WorkerType::Prefill {
                bootstrap_port: None,
            }
        } else {
            WorkerType::Decode
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{address}"))
                .model_id("m")
                .worker_type(kind)
                .build(),
        );
        context.worker_registry.register(worker.clone());
        sides.push((worker, side.1));
    }
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let clients: Vec<_> = [
        ("a", "a:0.5;s:0"),
        ("b", "a:0.75;s:1"),
        ("c", "a:0.875;s:2"),
    ]
    .into_iter()
    .map(|(prompt, stamp)| {
        let request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .header("tracestate", format!("compass={stamp}"))
            .body(Body::from(
                json!({"model": "m", "prompt": prompt, "stream": false}).to_string(),
            ))
            .unwrap();
        tokio::spawn(app.clone().oneshot(request))
    })
    .collect();
    let handled = tokio::time::timeout(Duration::from_secs(60), served)
        .await
        .expect("every refusal is handled and the router asks again")
        .unwrap();
    // a: decode's refusal is taken first; b: prefill's; c: decode's.
    let answers = [
        "a=1.5;s=0;c=router->traffic:stream",
        "a=1.875;s=0;c=router->traffic:answer",
        "a=2.0;s=1;c=router->traffic:stream",
    ];
    for (client, answer) in clients.into_iter().zip(answers) {
        let response = tokio::time::timeout(Duration::from_secs(60), client)
            .await
            .expect("the refusal is answered")
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()[ANSWER_HEADER], answer);
    }
    assert_eq!(
        handled["log"],
        json!([
            ["router->frontend-P:http", 0, 0.625],
            ["router->frontend-D:http", 0, 0.5625],
            ["router->frontend-P:http", 1, 0.875],
            ["router->frontend-D:http", 1, 0.8125],
            ["router->frontend-P:http", 2, 1.0],
            ["router->frontend-D:http", 2, 0.9375],
            ["router->traffic:stream", 0, 1.5],
            ["router->frontend-P:http", 3, 1.375],
            ["router->traffic:answer", 0, 1.875],
            ["router->frontend-D:http", 3, 1.6875],
            ["router->traffic:stream", 1, 2.0],
            ["router->frontend-P:http", 4, 1.875],
        ])
    );
    let loads: Vec<_> = sides.iter().map(|(w, _)| w.load()).collect();
    assert_eq!(loads, [0, 0], "each load is dropped");
    // a's cancel to prefill ends nothing, so nothing waits for it.
    let sent = || -> Vec<Vec<(String, Value)>> {
        (sides.iter())
            .map(|(_, cancels)| cancels.lock().unwrap().clone())
            .collect()
    };
    let all_sent = async {
        while sent().concat().len() < 3 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), all_sent)
        .await
        .expect("each cancel is posted on");
    let mut cancels = sent();
    cancels[0].sort_by_key(|(_, body)| body["compass_cancel"].as_u64());
    assert_eq!(
        cancels,
        [
            vec![
                (
                    "compass=a:1.375;s:3".to_owned(),
                    json!({"compass_cancel": 0})
                ),
                (
                    "compass=a:1.875;s:4".to_owned(),
                    json!({"compass_cancel": 2})
                ),
            ],
            vec![(
                "compass=a:1.6875;s:3".to_owned(),
                json!({"compass_cancel": 1})
            )],
        ]
    );
}
