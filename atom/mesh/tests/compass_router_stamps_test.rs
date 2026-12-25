//! The router's stamps (`ATOM_COMPASS_ROUTER_STAMPS`) for a streamed chat on the
//! gRPC P/D path over ATOM Sessions, against two scripted ATOM instances: each stage
//! of the request is a line of the stamp file, the request's stages under its number,
//! the Sessions' under their URL and the request's seq_id there, in the order the
//! request takes them. The tests of this binary share one stamp file, as one router
//! process does, each finding its request by its `x-request-id`.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};

use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    compass_stamps::{self, STAMPS_ENV},
    config::{
        types::{BackendType, PreparePoolConfig},
        RouterConfig, RoutingMode,
    },
    core::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker, WorkerType},
    routers::RouterFactory,
    server::{build_app, AppState},
    tokenizer::{
        huggingface::HuggingFaceTokenizer, registry::TokenizerRegistry, traits::Tokenizer,
    },
};
use serde_json::{json, Value as Json};
use tower::ServiceExt;

mod compass_atom;
use compass_atom::{serve, Instance, Role};

const TOKENIZER_JSON: &str = r#"{
    "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
    "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": null, "decoder": null,
    "model": {"type": "WordLevel", "vocab": {"test": 0, "[UNK]": 1}, "unk_token": "[UNK]"}
}"#;
const TOKENIZER_CONFIG_JSON: &str = r#"{
    "chat_template": "{% for msg in messages %}{{ msg.content }} {{ msg.content }}{% endfor %}"
}"#;

/// One stamp line: its fixed fields and its `key=value` ones; CPU -1 for none.
#[derive(Debug, Clone)]
struct Line {
    t1: u64,
    kind: String,
    t0: u64,
    size: u64,
    c1: i64,
    c0: i64,
    fields: HashMap<String, String>,
}

impl Line {
    fn f(&self, key: &str) -> &str {
        self.fields
            .get(key)
            .unwrap_or_else(|| panic!("{key} not in {self:?}"))
    }
}

fn parse(line: &str) -> Line {
    let f: Vec<&str> = line.split(' ').collect();
    assert!(f.len() >= 7, "{line}");
    let n = |i: usize| f[i].parse::<u64>().unwrap_or_else(|_| panic!("{line}"));
    let c = |i: usize| f[i].parse::<i64>().unwrap_or_else(|_| panic!("{line}"));
    let fields = f[7..]
        .iter()
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("{line}"));
            assert!(!v.is_empty() && !v.contains('='), "{line}");
            (k.to_owned(), v.to_owned())
        })
        .collect();
    f[1].parse::<i64>().unwrap();
    Line {
        t1: n(0),
        kind: f[2].to_owned(),
        t0: n(3),
        size: n(4),
        c1: c(5),
        c0: c(6),
        fields,
    }
}

async fn tokenizer(dir: &std::path::Path) -> Arc<dyn Tokenizer> {
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER_JSON).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), TOKENIZER_CONFIG_JSON).unwrap();
    let path = dir.join("tokenizer.json");
    Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap())
}

/// The stamp file this process writes, its stamps started on first use.
fn stamp_file() -> &'static PathBuf {
    static FILE: OnceLock<(tempfile::TempDir, PathBuf)> = OnceLock::new();
    let (_, path) = FILE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("router.stamps");
        std::env::set_var(STAMPS_ENV, &path);
        compass_stamps::start(compass_stamps::Servers {
            workers: 3,
            prepare: 2,
            queue: 9,
        });
        (dir, path)
    });
    assert!(compass_stamps::on());
    path
}

/// One streamed chat through a router over `prefill` and `decode`.
struct Chat {
    /// The chat's body as sent, and its response's body.
    sent: Json,
    body: String,
    /// Every line of the stamp file, once the request's `end` was written.
    lines: Vec<Line>,
    /// The request's number (`req`).
    req: String,
}

impl Chat {
    /// The request's lines of `kind`, by their start.
    fn of(&self, kind: &str) -> Vec<Line> {
        let mut found: Vec<Line> = (self.lines.iter())
            .filter(|l| l.kind == kind && l.fields.get("req") == Some(&self.req))
            .cloned()
            .collect();
        found.sort_by_key(|l| l.t0);
        found
    }

    /// The request's one line of `kind`.
    fn one(&self, kind: &str) -> Line {
        let found = self.of(kind);
        assert_eq!(found.len(), 1, "{kind}: {found:?}");
        found[0].clone()
    }

    /// The lines of `kind` of the Sessions to instance `inst`, by message index.
    fn session(&self, inst: &str, kind: &str) -> Vec<Line> {
        let mut found: Vec<Line> = (self.lines.iter())
            .filter(|l| l.kind == kind && l.fields.get("inst").map(String::as_str) == Some(inst))
            .filter(|l| !l.fields.contains_key("req"))
            .cloned()
            .collect();
        found.sort_by_key(|l| l.f("msg").parse::<u64>().unwrap_or(0));
        found
    }
}

/// Streams a chat with `x-request-id` `xrid` through a router over the instances.
async fn chat(prefill: &Instance, decode: &Instance, xrid: &str) -> Chat {
    let stamps = stamp_file();
    let dir = tempfile::tempdir().unwrap();
    let config = RouterConfig {
        backend: BackendType::Atom,
        connection_mode: ConnectionMode::Grpc { port: None },
        atom_grpc_session: true,
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        prepare_pool: PreparePoolConfig::default(),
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
    let tokenizer = tokenizer(dir.path()).await;
    let id = TokenizerRegistry::generate_id();
    let loaded = context
        .tokenizer_registry
        .load(&id, "m", "test", || async { Ok(tokenizer) });
    loaded.await.unwrap();
    for (url, kind) in [
        (
            &prefill.url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ),
        (&decode.url, WorkerType::Decode),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .build(),
        );
        context.worker_registry.register(worker);
    }
    let router = RouterFactory::create_router(&context).await.unwrap();
    let state = Arc::new(AppState {
        router: Arc::from(router),
        context: context.clone(),
        router_manager: None,
    });
    let app = build_app(state, 1 << 20, vec![]);

    let sent = json!({"model": "m", "messages": [{"role": "user", "content": "test"}],
                      "stream": true, "max_tokens": 8});
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-request-id", xrid)
        .body(Body::from(sent.to_string()))
        .unwrap();
    let answered = async {
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), 200);
        response.into_body().collect().await.unwrap().to_bytes()
    };
    let body = tokio::time::timeout(Duration::from_secs(30), answered)
        .await
        .expect("the chat hung");
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    // The request is the one whose body line names `xrid`. Its response's head is
    // answered before its stream ends: wait for its end line.
    let xrid = xrid.replace(' ', "_");
    for _ in 0..100 {
        compass_stamps::finish();
        let text = std::fs::read_to_string(stamps).unwrap();
        let lines = text.lines().map(parse).collect::<Vec<_>>();
        let body_line = (lines.iter()).find(|l| l.kind == "body" && l.f("xrid") == xrid);
        if let Some(req) = body_line.map(|l| l.f("req").to_owned()) {
            let ended = (lines.iter()).any(|l| l.kind == "end" && l.f("req") == req);
            if ended {
                return Chat {
                    sent,
                    body,
                    lines,
                    req,
                };
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no end line for {xrid}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grpc_chat_is_stamped_stage_by_stage() {
    let kv = |_, _| json!({"remote_block_ids": [3, 4], "remote_host": "h"});
    let prefill = serve(
        Role::Prefill { kv: Arc::new(kv) },
        json!({"prefix_hash_block_size": 2}),
        json!({"tp_size": 1, "kv_role": "kv_producer"}),
    )
    .await;
    let steps = vec![vec![0], vec![0, 0]];
    let decode = serve(Role::Decode { steps }, json!({}), json!({})).await;
    let chat = chat(&prefill, &decode, "rq 1").await;
    let (lines, body) = (&chat.lines, &chat.body);
    let events = body.matches("data: ").count() as u64;

    // Shown when an assertion fails.
    eprintln!("{}", std::fs::read_to_string(stamp_file()).unwrap());
    assert_eq!(lines[0].kind, "start");
    assert_eq!(lines[0].f("v"), "1");
    let servers = (
        lines[0].f("workers"),
        lines[0].f("prepare"),
        lines[0].f("queue"),
    );
    assert_eq!(servers, ("3", "2", "9"));
    for line in lines {
        assert!(line.t1 >= line.t0, "{line:?}");
        assert!((line.c0 == -1) == (line.c1 == -1), "{line:?}");
        assert!(line.c1 >= line.c0, "{line:?}");
    }
    let (of, one) = (|kind: &str| chat.of(kind), |kind: &str| chat.one(kind));
    let wall = |line: &Line| assert_eq!((line.c0, line.c1), (-1, -1), "{line:?}");
    let own = |line: &Line| assert!(line.c0 >= 0, "{line:?}");

    // The request's own stages, under its number, named by its rid from its prep on.
    let body_line = one("body");
    wall(&body_line);
    assert_eq!(body_line.size, chat.sent.to_string().len() as u64);
    assert_eq!(body_line.f("xrid"), "rq_1");
    assert_eq!(body_line.f("path"), "/v1/chat/completions");
    let parse_line = one("parse");
    own(&parse_line);
    let pool = one("pool");
    wall(&pool);
    assert!(pool.t0 <= parse_line.t0 && parse_line.t1 <= pool.t1);
    own(&one("pdbody"));
    let render = one("render");
    own(&render);
    assert_eq!(render.size, "test test".len() as u64);
    let tok = one("tok");
    assert_eq!(tok.size, 2);
    assert!(!tok.fields.contains_key("rid"));
    let prep = one("prep");
    assert!(prep.t0 <= render.t0 && tok.t1 <= prep.t1);
    let rid = prep.f("rid").to_owned();
    assert!(rid.starts_with("chatcmpl-"));
    let request_lines = (lines.iter()).filter(|l| l.fields.get("req") == Some(&chat.req));
    for line in request_lines.filter(|l| l.t0 > prep.t1) {
        assert_eq!(line.f("rid"), rid, "{line:?}");
    }
    let picks = of("pick");
    let pools: Vec<&str> = picks.iter().map(|p| p.f("pool")).collect();
    assert_eq!(pools.len(), 2);
    assert!(pools.contains(&"prefill") && pools.contains(&"decode"));
    let plan = one("plan");
    assert_eq!(
        (plan.f("p"), plan.f("d")),
        (prefill.url.as_str(), decode.url.as_str())
    );
    assert_eq!(plan.size, 2);
    let p_pick = picks.iter().find(|p| p.f("pool") == "prefill").unwrap();
    assert_eq!(plan.f("branch"), p_pick.f("branch"));
    let pair = one("pair");
    assert!(pair.t0 >= plan.t1);
    let psos = of("pso");
    psos.iter().for_each(wall);
    let legs: Vec<&str> = psos.iter().map(|l| l.f("leg")).collect();
    assert_eq!(legs, ["prefill", "decode"]);
    assert_eq!(psos[0].f("inst"), prefill.url);
    let hashes = of("hash");
    let insts: Vec<&str> = hashes.iter().map(|l| l.f("inst")).collect();
    assert_eq!(insts, [prefill.url.as_str(), decode.url.as_str()]);
    assert_eq!((hashes[0].size, hashes[0].f("block")), (2, "2"));
    let subs = of("sub");
    assert_eq!(subs.len(), 2);
    let (p_sub, d_sub) = (&subs[0], &subs[1]);
    assert_eq!(
        (p_sub.f("inst"), p_sub.f("leg"), p_sub.f("ses")),
        (prefill.url.as_str(), "prefill", "0")
    );
    assert_eq!(
        (d_sub.f("inst"), d_sub.f("leg"), d_sub.f("ses")),
        (decode.url.as_str(), "decode", "0")
    );
    assert_eq!(p_sub.size, 2);
    assert!(hashes[0].t0 >= p_sub.t0 && hashes[0].t1 <= p_sub.t1);

    // Each instance read the request under the rid and seq_id its sub names.
    let p_read = prefill.read.lock().unwrap()[0].clone();
    let d_read = decode.read.lock().unwrap()[0].clone();
    assert_eq!(p_read.external_request_id.as_deref(), Some(rid.as_str()));
    assert_eq!(d_read.external_request_id.as_deref(), Some(rid.as_str()));
    assert_eq!(p_sub.f("seq"), p_read.seq_id.to_string());
    assert_eq!(d_sub.f("seq"), d_read.seq_id.to_string());

    // Each Session's lines: opened, each message written and read, by its index.
    let session = |inst: &str, kind: &str| chat.session(inst, kind);
    for inst in [&prefill.url, &decode.url] {
        let opened = session(inst, "open");
        assert_eq!((opened.len(), opened[0].f("ses")), (1, "0"));
        let written = session(inst, "wr");
        assert_eq!(written.len(), 1);
        own(&written[0]);
        assert_eq!(
            (written[0].f("msg"), written[0].f("type"), written[0].f("n")),
            ("0", "submit", "1")
        );
    }
    let p_wr = &session(&prefill.url, "wr")[0];
    assert_eq!(p_wr.f("seqs"), p_read.seq_id.to_string());
    assert!(p_wr.t1 >= p_sub.t1);
    let p_rd = session(&prefill.url, "rd");
    let read: Vec<(&str, &str)> = p_rd.iter().map(|l| (l.f("msg"), l.f("type"))).collect();
    assert_eq!(
        read,
        [("0", "ready"), ("1", "stream"), ("2", "completions")]
    );
    assert_eq!(p_rd[2].f("seqs"), p_read.seq_id.to_string());
    let pcomp = one("pcomp");
    assert_eq!(
        (pcomp.f("inst"), pcomp.f("msg")),
        (prefill.url.as_str(), "2")
    );
    assert_eq!(pcomp.f("seq"), p_read.seq_id.to_string());
    assert!(pcomp.t0 >= p_rd[2].t0 && d_sub.t0 >= pcomp.t1);
    let d_rd = session(&decode.url, "rd");
    let read: Vec<(&str, &str)> = d_rd.iter().map(|l| (l.f("msg"), l.f("type"))).collect();
    assert_eq!(
        read,
        [
            ("0", "ready"),
            ("1", "stream"),
            ("2", "stream"),
            ("3", "completions")
        ]
    );
    assert_eq!(d_rd[2].f("tok"), "2");

    // Each decode output's handling, by the message that carried it; the events
    // written outside one; the request's end and its response's head.
    let ents = of("ent");
    let ents: Vec<(u64, &str, &str)> = ents
        .iter()
        .map(|e| (e.size, e.f("msg"), e.f("type")))
        .collect();
    assert_eq!(
        ents,
        [(1, "1", "stream"), (2, "2", "stream"), (0, "3", "done")]
    );
    let ents = of("ent");
    assert!(ents[0].t0 >= d_rd[1].t0);
    let in_ents: u64 = ents.iter().map(|e| e.f("ev").parse::<u64>().unwrap()).sum();
    let sses = of("sse");
    assert_eq!(in_ents + sses.len() as u64, events);
    assert_eq!(sses.last().unwrap().size, "data: [DONE]\n\n".len() as u64);
    let end = one("end");
    wall(&end);
    assert_eq!(end.f("status"), "200");
    assert_eq!(end.f("ev"), events.to_string());
    assert_eq!(end.f("B"), body.len().to_string());
    assert!(end.t1 >= ents[2].t1);
    let resp = one("resp");
    assert_eq!(resp.f("st"), "200");
    assert_eq!(resp.t0, body_line.t0);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_early_handoff_is_relayed_from_the_message_that_carried_it() {
    let handoff = json!({"remote_host": "h", "chunked_transfer": true,
                         "transfer_id": "early-1", "dp_rank": 0});
    let early = json!({"tp_size": 1, "kv_role": "kv_producer", "early_handoff": {"version": 1}});
    let handing = Role::EarlyPrefill {
        handoff: handoff.clone(),
    };
    let prefill = serve(handing, json!({}), early).await;
    let receive = json!({"version": 1, "accepts": true, "tp_size": 1});
    let receives = json!({"kv_role": "kv_consumer", "chunked_receive": receive});
    let steps = vec![vec![0]];
    let decode = serve(Role::Decode { steps }, json!({}), receives).await;
    let chat = chat(&prefill, &decode, "rq 2").await;
    // Shown when an assertion fails.
    eprintln!("{}", std::fs::read_to_string(stamp_file()).unwrap());

    // P was asked for an early handoff, and D was sent the one it gave.
    let p_read = prefill.read.lock().unwrap()[0].clone();
    let d_read = decode.read.lock().unwrap()[0].clone();
    assert_eq!(p_read.kv.unwrap()["early_handoff"], json!(true));
    assert_eq!(d_read.kv.unwrap()["transfer_id"], json!("early-1"));

    // P's Session read the handoff, the token and the Completions item, all at once;
    // the relay names the message of the handoff, not the last it read.
    let p_rd = chat.session(&prefill.url, "rd");
    let read: Vec<(&str, &str)> = p_rd.iter().map(|l| (l.f("msg"), l.f("type"))).collect();
    let all = [
        ("0", "ready"),
        ("1", "stream"),
        ("2", "stream"),
        ("3", "completions"),
    ];
    assert_eq!(read, all);
    let pcomp = chat.one("pcomp");
    let seq = p_read.seq_id.to_string();
    let named = (pcomp.f("inst"), pcomp.f("seq"), pcomp.f("msg"));
    assert_eq!(named, (prefill.url.as_str(), seq.as_str(), "1"));
    assert_eq!(pcomp.size, handoff.to_string().len() as u64);
    assert!(pcomp.t0 >= p_rd[1].t0);
    let subs = chat.of("sub");
    let d_sub = subs.iter().find(|l| l.f("leg") == "decode").unwrap();
    assert!(d_sub.t0 >= pcomp.t1);
}
