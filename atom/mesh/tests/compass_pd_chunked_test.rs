// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! The router LP on the ATOM PD router's chunked transfer, against a scripted
//! clock authority, a prefill worker that offers the chunked transfer and a
//! decode worker. Requests a, b and c are each placed in one turn that sends
//! them to prefill and to decode, each with its own stamp, the decode request
//! naming its prefill frontend. a's first stream event is released before its
//! prefill reply, which the router drains, sending nothing on. b's cancel comes
//! while b is at both and goes to both; c's comes after c's reply is drained
//! and goes to decode alone. Every load is dropped in a turn: b's prefill
//! answers its cancel 499 with no stamp, and b's and c's streams stay open,
//! until every message is handled.

use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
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
use tokio::{net::TcpListener, sync::Semaphore};
use tower::ServiceExt;

mod compass_frames;
use compass_frames::{read_frame, write_frame};

/// What each worker was sent: (prefill, tracestate, body).
type Seen = Arc<Mutex<Vec<(bool, Option<String>, Value)>>>;

/// A worker: it answers a cancel 204. Prefill answers a and c with the relay
/// stamp its prompt names, and b 499 with no stamp once `later` lets it, as a
/// prefill hung up by a cancel does. Decode streams a's two events, and ends
/// b's and c's streams with no event once `later` lets it.
async fn worker(
    State((seen, prefill, later)): State<(Seen, bool, Arc<Semaphore>)>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    let state = headers
        .get("tracestate")
        .map(|h| h.to_str().unwrap().to_owned());
    let body: Value = serde_json::from_slice(&body).unwrap();
    seen.lock().unwrap().push((prefill, state, body.clone()));
    let prompt = body["prompt"].as_str().unwrap_or_default().to_owned();
    if body.get("compass_cancel").is_some() {
        StatusCode::NO_CONTENT.into_response()
    } else if prefill && prompt == "b" {
        later.acquire().await.unwrap().forget();
        let status = StatusCode::from_u16(499).unwrap();
        (status, Json(json!({"detail": "client disconnected"}))).into_response()
    } else if prefill {
        let stamp = if prompt == "a" { "a:1.5;s:0" } else { "a:1.625;s:1" };
        Json(json!({"kv_transfer_params": {"compass": stamp}})).into_response()
    } else {
        let (first, rest) = match prompt.as_str() {
            "a" => (
                Some(": compass a=1.25 s=0\ndata: x\n\n"),
                Some(": compass a=2.0 s=1\ndata: [DONE]\n\n"),
            ),
            _ => (None, None),
        };
        let end = futures_util::stream::once(async move {
            if rest.is_none() {
                later.acquire().await.unwrap().forget();
            }
            rest
        });
        let events = futures_util::stream::iter([first]).chain(end);
        let body = events.filter_map(|e| std::future::ready(e.map(Ok::<_, Infallible>)));
        let body = Body::from_stream(body);
        ([("content-type", "text/event-stream")], body).into_response()
    }
}

fn request(stamp: &str, body: String) -> Request<Body> {
    Request::post("/v1/completions")
        .header("content-type", "application/json")
        .header("tracestate", format!("compass={stamp}"))
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chunked_request_goes_to_both_its_reply_is_drained_and_a_cancel_follows_it() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let (go, ready) = tokio::sync::oneshot::channel::<()>();
    let served = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        read_frame(&mut sock).await;
        write_frame(&mut sock, json!({"kind": "JOINED", "now": 0.0, "seqs": {}})).await;
        read_frame(&mut sock).await;
        let requests = json!({"kind": "GRANT", "G": 0.9, "released": {
            "traffic->router:http": [[0, 0.5], [1, 0.75], [2, 0.875]],
        }});
        write_frame(&mut sock, requests).await;
        let placed = read_frame(&mut sock).await;
        ready.await.unwrap();
        let rest = json!({"kind": "GRANT", "G": 3.0, "released": {
            "traffic->router:http": [[3, 1.0], [4, 1.75]],
            "frontend-D->router:stream": [[0, 1.25], [1, 2.0]],
            "frontend-P->router:relay": [[0, 1.5], [1, 1.625]],
        }});
        write_frame(&mut sock, rest).await;
        let handled = read_frame(&mut sock).await;
        write_frame(
            &mut sock,
            json!({"kind": "GRANT", "G": "+inf", "released": {}}),
        )
        .await;
        (placed, handled)
    });
    std::env::set_var(ENDPOINT_ENV, &endpoint);
    std::env::set_var(SEED_ENV, "7");
    std::env::set_var(
        LOOKAHEADS_ENV,
        r#"{"router->traffic:stream": 0.25, "router->frontend-P:http": 0.125,
            "router->frontend-D:http": 0.0625}"#,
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
    let seen = Seen::default();
    let later = Arc::new(Semaphore::new(0));
    let mut workers = Vec::new();
    for prefill in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let info = json!({"tp_size": 1, "kv_role": "kv_producer", "chunked_transfer": {
            "remote_host": "compass-simulated.invalid", "remote_handshake_port": 6301,
            "remote_pp_size": 1, "block_size": 16, "dcp_size": 1,
        }});
        let app = Router::new()
            .route("/v1/completions", post(worker))
            .route("/kv_transfer_info", get(move || async move { Json(info) }))
            .with_state((seen.clone(), prefill, later.clone()));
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
        workers.push(worker);
    }
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let mut clients: Vec<_> = [
        ("a", "a:0.5;s:0"),
        ("b", "a:0.75;s:1"),
        ("c", "a:0.875;s:2"),
    ]
    .into_iter()
    .map(|(prompt, stamp)| {
        let body = json!({"model": "m", "prompt": prompt, "stream": true});
        let response = app.clone().oneshot(request(stamp, body.to_string()));
        tokio::spawn(async move {
            let body = response.await.unwrap().into_body().collect().await;
            String::from_utf8(body.unwrap().to_bytes().to_vec()).unwrap()
        })
    })
    .collect();
    let all_at_both = async {
        while seen.lock().unwrap().len() < 6 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), all_at_both)
        .await
        .expect("every request is placed and posted to prefill and decode");
    let a = clients.remove(0);
    for client in clients {
        client.abort();
    }
    let cancels: Vec<_> = [("a:1.0;s:3", 1), ("a:1.75;s:4", 2)]
        .into_iter()
        .map(|(stamp, seq)| {
            let body = format!(r#"{{"compass_cancel": {seq}}}"#);
            tokio::spawn(app.clone().oneshot(request(stamp, body)))
        })
        .collect();
    go.send(()).unwrap();
    let (placed, handled) = tokio::time::timeout(Duration::from_secs(10), served)
        .await
        .expect("a stream event released before its request's prefill reply is handled")
        .unwrap();
    // b's prefill has not answered and b's and c's streams have not ended.
    let loads: Vec<_> = workers.iter().map(|w| w.load()).collect();
    assert_eq!(loads, [0, 0], "each load is dropped in a turn");
    later.add_permits(3);
    for cancel in cancels {
        assert_eq!(
            cancel.await.unwrap().unwrap().status(),
            StatusCode::NO_CONTENT
        );
    }
    assert_eq!(
        a.await.unwrap(),
        ": compass a=1.5 s=0\ndata: x\n\n: compass a=2.25 s=1\ndata: [DONE]\n\n"
    );

    assert_eq!(
        placed["log"],
        json!([
            ["router->frontend-P:http", 0, 0.625],
            ["router->frontend-D:http", 0, 0.5625],
            ["router->frontend-P:http", 1, 0.875],
            ["router->frontend-D:http", 1, 0.8125],
            ["router->frontend-P:http", 2, 1.0],
            ["router->frontend-D:http", 2, 0.9375],
        ])
    );
    // The drained replies send nothing.
    assert_eq!(
        handled["log"],
        json!([
            ["router->frontend-P:http", 3, 1.125],
            ["router->frontend-D:http", 3, 1.0625],
            ["router->traffic:stream", 0, 1.5],
            ["router->frontend-D:http", 4, 1.8125],
            ["router->traffic:stream", 1, 2.25],
        ])
    );
    // Three requests to each side; b's cancel to both and c's to decode.
    let all_posted = async {
        while seen.lock().unwrap().len() < 9 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), all_posted)
        .await
        .expect("each cancel is posted on");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 9, "{seen:?}");
    let sent = |prefill: bool, prompt: &str| {
        let (_, state, body) = seen
            .iter()
            .find(|(p, _, b)| *p == prefill && b["prompt"] == prompt)
            .unwrap_or_else(|| panic!("{prompt} to prefill={prefill}: {seen:?}"));
        (state.clone().unwrap(), body["kv_transfer_params"].clone())
    };
    for (k, prompt) in ["a", "b", "c"].into_iter().enumerate() {
        let (to_p, _) = sent(true, prompt);
        let (to_d, params) = sent(false, prompt);
        let at = 0.5 + [0.0, 0.25, 0.375][k];
        assert_eq!(to_p, format!("compass=a:{:?};s:{k}", at + 0.125));
        assert_eq!(to_d, format!("compass=a:{:?};s:{k}", at + 0.0625));
        assert_eq!(params["chunked_transfer"], true);
        assert_eq!(params["compass_prefill"], "frontend-P");
    }
    let cancels: Vec<_> = seen
        .iter()
        .filter(|(.., body)| body.get("compass_cancel").is_some())
        .map(|(p, state, body)| (*p, state.clone().unwrap(), body.clone()))
        .collect();
    assert_eq!(cancels.len(), 3, "{seen:?}");
    for cancel in [
        (true, "compass=a:1.125;s:3", json!({"compass_cancel": 1})),
        (false, "compass=a:1.0625;s:3", json!({"compass_cancel": 1})),
        (false, "compass=a:1.8125;s:4", json!({"compass_cancel": 2})),
    ] {
        let cancel = (cancel.0, cancel.1.to_owned(), cancel.2);
        assert!(cancels.contains(&cancel), "{cancel:?} in {cancels:?}");
    }
}
