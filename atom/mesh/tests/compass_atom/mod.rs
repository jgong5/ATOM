//! A scripted ATOM instance for the router's gRPC Session path: it answers each
//! Session's SubmitBatch requests at once, a prefill with one token and a
//! Completions item carrying its kv_transfer_params (or, for an early handoff,
//! with its handoff first), a decode with one StreamBatch per scripted step and
//! its Completions item. It records each request it read and each Abort.
#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use mesh::atom_engine::{
    grpc::{
        atom_engine_server::{AtomEngine, AtomEngineServer},
        AbortRequest, AbortResponse, Frames, GenerateRequest, GenerateResponse,
        GetModelInfoRequest, GetModelInfoResponse, GetServerInfoRequest, GetServerInfoResponse,
        HealthCheckRequest, HealthCheckResponse, PrepareStructuredOutputRequest,
        PrepareStructuredOutputResponse,
    },
    wire::{
        self,
        pb::{self, envelope::Body, value::Kind},
        Inbound, PROTOCOL_VERSION,
    },
};
use serde_json::Value as Json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{
    transport::{server::TcpIncoming, Server},
    Request, Response, Status, Streaming,
};

/// What an instance answers each request with.
#[derive(Clone)]
pub enum Role {
    /// One token, then a Completions item whose kv_transfer_params_output is the
    /// request's `kv(seq_id, n)` (`n` its order on the instance).
    Prefill {
        kv: Arc<dyn Fn(u64, usize) -> Json + Send + Sync>,
    },
    /// A prefill asked for an early handoff: a StreamBatch entry carrying `handoff` as
    /// its kv_transfer_params and no token, then one token, then a Completions item.
    EarlyPrefill { handoff: Json },
    /// A StreamBatch per step, its tokens, then a Completions item.
    Decode { steps: Vec<Vec<i32>> },
}

/// Each request read: its spec as JSON-ready parts, and its prompt.
#[derive(Clone, Debug)]
pub struct Read {
    pub seq_id: u64,
    pub external_request_id: Option<String>,
    pub kv: Option<Json>,
    pub prompt: Vec<u32>,
    pub data_parallel_rank: Option<i64>,
}

pub struct Instance {
    pub url: String,
    pub read: Arc<Mutex<Vec<Read>>>,
    pub aborted: Arc<Mutex<Vec<u64>>>,
}

struct Fake {
    role: Role,
    server_info: String,
    kv_transfer_info: String,
    read: Arc<Mutex<Vec<Read>>>,
    aborted: Arc<Mutex<Vec<u64>>>,
}

/// Serves an instance of `role` on a free local port; its GetServerInfo answers
/// `server_info` and `kv_transfer_info`.
pub async fn serve(role: Role, server_info: Json, kv_transfer_info: Json) -> Instance {
    let (read, aborted) = (Arc::default(), Arc::default());
    let fake = Arc::new(Fake {
        role,
        server_info: server_info.to_string(),
        kv_transfer_info: kv_transfer_info.to_string(),
        read: Arc::clone(&read),
        aborted: Arc::clone(&aborted),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let server = Server::builder().add_service(AtomEngineServer::from_arc(fake));
    tokio::spawn(server.serve_with_incoming(TcpIncoming::from(listener)));
    Instance { url, read, aborted }
}

fn frames(body: Body, data: Vec<Vec<u8>>) -> Result<Frames, Status> {
    Ok(Frames {
        frames: wire::encode(body, data),
    })
}

fn step(seq_id: u64, tokens: Vec<i32>) -> Result<Frames, Status> {
    let batch = pb::StreamBatch {
        seq_ids: vec![seq_id],
        token_counts: vec![tokens.len() as u32],
        tokens,
        finished: vec![false],
        num_cached_tokens: vec![0],
        ..Default::default()
    };
    frames(Body::Stream(batch), Vec::new())
}

/// An early-handoff prefill's handoff: an entry of its own, no token.
fn handoff(seq_id: u64, kv: &Json) -> Result<Frames, Status> {
    let batch = pb::StreamBatch {
        seq_ids: vec![seq_id],
        token_counts: vec![0],
        finished: vec![false],
        num_cached_tokens: vec![0],
        kv_transfer_params_outputs: [(0, value(kv))].into(),
        ..Default::default()
    };
    frames(Body::Stream(batch), Vec::new())
}

fn done(seq_id: u64, prompt: usize, reason: &str, kv: Option<Json>) -> Result<Frames, Status> {
    let item = pb::Completion {
        seq_id,
        num_prompt_tokens: prompt as u32,
        leave_reason: reason.to_string(),
        arrive_time: 1.0,
        first_token_time: 1.5,
        leave_time: 2.0,
        kv_transfer_params_output: kv.as_ref().map(value),
        ..Default::default()
    };
    let items = vec![item];
    frames(Body::Completions(pb::Completions { items }), Vec::new())
}

/// `json` as an engine_v1 Value.
pub fn value(json: &Json) -> pb::Value {
    let kind = match json {
        Json::Null => Kind::NullValue(true),
        Json::Bool(b) => Kind::BoolValue(*b),
        Json::Number(n) => match n.as_i64() {
            Some(i) => Kind::IntValue(i),
            None => Kind::FloatValue(n.as_f64().unwrap()),
        },
        Json::String(s) => Kind::StringValue(s.clone()),
        Json::Array(items) => Kind::ListValue(pb::ValueList {
            items: items.iter().map(value).collect(),
        }),
        Json::Object(map) => Kind::MapValue(pb::ValueMap {
            entries: map
                .iter()
                .map(|(k, v)| pb::MapEntry {
                    key: Some(value(&Json::String(k.clone()))),
                    value: Some(value(v)),
                })
                .collect(),
        }),
    };
    pb::Value { kind: Some(kind) }
}

/// An engine_v1 Value of `message` as JSON.
pub fn json(v: &pb::Value, message: &Inbound<Vec<u8>>) -> Json {
    match &v.kind {
        Some(Kind::NullValue(_)) | None => Json::Null,
        Some(Kind::BoolValue(b)) => Json::Bool(*b),
        Some(Kind::IntValue(i)) => Json::from(*i),
        Some(Kind::FloatValue(f)) => Json::from(*f),
        Some(Kind::StringValue(s)) => Json::String(s.clone()),
        Some(Kind::IntListValue(ids)) => message.ints(Some(ids)).unwrap().into(),
        Some(Kind::ListValue(l)) => l.items.iter().map(|i| json(i, message)).collect(),
        Some(Kind::MapValue(m)) => {
            let mut object = serde_json::Map::new();
            for e in &m.entries {
                let Some(Kind::StringValue(k)) = e.key.as_ref().and_then(|k| k.kind.as_ref())
                else {
                    panic!("a map key that is not a string")
                };
                object.insert(k.clone(), json(e.value.as_ref().unwrap(), message));
            }
            Json::Object(object)
        }
        Some(other) => panic!("unexpected value {other:?}"),
    }
}

impl Fake {
    /// Answers the Session call's requests until the router ends it.
    async fn run(
        self: Arc<Self>,
        mut inbound: Streaming<Frames>,
        out: mpsc::UnboundedSender<Result<Frames, Status>>,
    ) {
        let ready = Body::Ready(pb::Ready::default());
        let _ = out.send(frames(ready, Vec::new()));
        while let Ok(Some(message)) = inbound.message().await {
            let message = Inbound::decode(message.frames).unwrap();
            match &message.body {
                Body::Submit(batch) => {
                    for spec in &batch.requests {
                        self.answer(spec, &message, &out);
                    }
                }
                Body::Abort(abort) => self.aborted.lock().unwrap().extend(&abort.seq_ids),
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    fn answer(
        &self,
        spec: &pb::RequestSpec,
        message: &Inbound<Vec<u8>>,
        out: &mpsc::UnboundedSender<Result<Frames, Status>>,
    ) {
        let prompt = message.tokens(spec.prompt_token_ids.as_ref()).unwrap();
        let kv = spec.kv_transfer_params.as_ref().map(|v| json(v, message));
        let n = {
            let mut read = self.read.lock().unwrap();
            read.push(Read {
                seq_id: spec.seq_id,
                external_request_id: spec.external_request_id.clone(),
                kv,
                prompt: prompt.clone(),
                data_parallel_rank: spec.data_parallel_rank,
            });
            read.len() - 1
        };
        match &self.role {
            Role::Prefill { kv } => {
                let _ = out.send(step(spec.seq_id, vec![5]));
                let kv = kv(spec.seq_id, n);
                let _ = out.send(done(spec.seq_id, prompt.len(), "max_tokens", Some(kv)));
            }
            Role::EarlyPrefill { handoff: kv } => {
                let _ = out.send(handoff(spec.seq_id, kv));
                let _ = out.send(step(spec.seq_id, vec![5]));
                let _ = out.send(done(spec.seq_id, prompt.len(), "max_tokens", None));
            }
            Role::Decode { steps } => {
                for tokens in steps {
                    let _ = out.send(step(spec.seq_id, tokens.clone()));
                }
                let _ = out.send(done(spec.seq_id, prompt.len(), "stop", None));
            }
        }
    }
}

#[tonic::async_trait]
impl AtomEngine for Fake {
    type GenerateStream = UnboundedReceiverStream<Result<GenerateResponse, Status>>;
    type SessionStream = UnboundedReceiverStream<Result<Frames, Status>>;

    async fn session(
        &self,
        request: Request<Streaming<Frames>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let (out, frames) = mpsc::unbounded_channel();
        let fake = Arc::new(Fake {
            role: self.role.clone(),
            server_info: self.server_info.clone(),
            kv_transfer_info: self.kv_transfer_info.clone(),
            read: Arc::clone(&self.read),
            aborted: Arc::clone(&self.aborted),
        });
        tokio::spawn(fake.run(request.into_inner(), out));
        Ok(Response::new(UnboundedReceiverStream::new(frames)))
    }

    async fn generate(
        &self,
        _: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("generate"))
    }

    async fn abort(&self, _: Request<AbortRequest>) -> Result<Response<AbortResponse>, Status> {
        Err(Status::unimplemented("abort"))
    }

    async fn get_model_info(
        &self,
        _: Request<GetModelInfoRequest>,
    ) -> Result<Response<GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("get_model_info"))
    }

    async fn get_server_info(
        &self,
        _: Request<GetServerInfoRequest>,
    ) -> Result<Response<GetServerInfoResponse>, Status> {
        Ok(Response::new(GetServerInfoResponse {
            protocol_version: PROTOCOL_VERSION,
            kv_transfer_info_json: self.kv_transfer_info.clone(),
            server_info_json: self.server_info.clone(),
            ..Default::default()
        }))
    }

    async fn health_check(
        &self,
        _: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        Err(Status::unimplemented("health_check"))
    }

    async fn prepare_structured_output(
        &self,
        _: Request<PrepareStructuredOutputRequest>,
    ) -> Result<Response<PrepareStructuredOutputResponse>, Status> {
        Err(Status::unimplemented("prepare_structured_output"))
    }
}
