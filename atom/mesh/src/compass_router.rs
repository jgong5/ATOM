//! The router as logical process `router` of a simulated run.
//!
//! With `ATOM_COMPASS_CLOCK_ENDPOINT` set, the router binds LP `router` at
//! startup and handles the messages the clock releases to it one at a time, in
//! (arrival, channel, seq) order: each request from traffic, each prefill
//! response and each decode stream event. A message waits at its hold point
//! until it is released; its handler then runs with the policies' clock at its
//! arrival, and the next message is released only once it is handled. Each
//! message sends one on, but under a chunked transfer (below), on the outbound
//! channel of its kind (`http`, `relay` or `stream`) to the frontend it goes
//! to, stamped at its arrival plus that channel's lookahead, from
//! `ATOM_COMPASS_ROUTER_LOOKAHEADS`
//! (`{"<channel>": seconds}`); a request is sent on once it is placed. An
//! early-handoff prefill's second line, its prefill's end, is held on the
//! relay hop too, and sends nothing on: its turn drops the prefill's load
//! ([`PrefillEndAt`]). Under a
//! stream bypass, which those name as `router->traffic:final`, a decode
//! stream's events but its last go straight to traffic, each naming its
//! channel in its stamp (`c=`), and pass as they are; its last is held and
//! sent on as `final`. Where
//! several frontends take one kind, `ATOM_COMPASS_ROUTER_WORKERS`
//! (`{"<worker base url>": "<frontend LP>"}`) names each worker's. The
//! policies draw from the run's seed, `ATOM_COMPASS_SEED`. With
//! `ATOM_COMPASS_ROUTER_ORDER` (`[["<worker base url>", <DP rank>], ...]`) the
//! registry lists the workers in that order ([`determinism::set_worker_order`]).
//! A periodic task
//! fires on the LP clock instead of a thread ([`periodic`]): its next deadline
//! goes out as the daemon deadline of each request, and it runs before any
//! message arriving at or after that deadline. Any clock error ends the
//! process. Without the endpoint nothing here runs.
//!
//! With `ATOM_COMPASS_ROUTER_QUEUE` (a JSON [`QueueSpec`]) the router's
//! per-request CPU is a queue (`COMPASS_ROUTER_QUEUE=1`, wuhuikx/LLM-Booster#752): a request
//! passes the prepare pool, then a tokio worker; its relay to decode and each
//! stream event take a worker too. Each holds its server for its CPU (bench 3:
//! 0.36 ms + 19.2 ns a request body byte, split between the request and its
//! relay, plus 40 us a relayed event; the prepare pool 0.24 ms + 3.0 ns/B),
//! and a message goes on its channel's lookahead plus its waits for a free
//! server (`mode` `wait`, the router_s the CAL priced staying the service),
//! or past `router_s` once its waits and CPU outlast it (`replace`). A
//! request that finds the prepare queue past its bound is counted and logged,
//! and served: the real router's 503 has no simulated path.
//! Under a chunked transfer, which those name as an `http` channel into a
//! decode frontend, the turn that places a request sends it on to its prefill
//! and its decode at once, each on its own `http` channel with its own stamp
//! ([`header_to`]), the decode request naming its prefill frontend
//! ([`name_prefill`]). The prefill reply comes in on its `relay` channel and is
//! drained there, sending nothing on ([`drained`]).
//!
//! A stamped cancel is answered 204 and goes on to where its request is
//! ([`ingress`]). It is held on `traffic->router:http`, or under a decode lead
//! on the channel its stamp names after its seq, `c:traffic->router:cancel`. A request is handled apart from its client's connection, so
//! a hang-up drops only the response; a prefill response read after its
//! request's cancel sends nothing on. The cancel drops the loads its request
//! still holds, as a hang-up drops them in a router outside a run.
//!
//! A frontend's refusal carries its stamp in a `compass` header
//! (`compass/core/carriers.py`), naming its channel to the router, `answer`
//! from prefill, else decode's stream kind: it is held there and goes on to
//! traffic, restamped in the header ([`Lp::answered`]). The loads its request
//! holds stay held until that turn drops them, as a cancel's does
//! ([`refused`]). Under a chunked transfer each leg's refusal is held as its
//! leg reads it ([`chunked_refused`]): the first goes on to traffic, and its
//! turn sends a cancel to the other leg where the request still is; a later
//! one sends nothing on. A request answered with any other failure once its relay has
//! gone to decode ends the run, naming the failure: decode would wait on the
//! clock for it. So does a chunked prefill leg's failure with no stamp while
//! its request is at its decode too, and its decode leg's before or after its
//! prefill's reply ([`chunked_leg_failed`]). A decode stream cut off, or ended
//! with no stamped `[DONE]`, before its request ends does too, on every dispatch
//! ([`stream`]). A failure after its request ended or was cancelled ends no run.
//! A frontend that a clock refusal stops fails its requests too: each of these
//! ends the run on that refusal instead, where there is one, and one that
//! follows a stop's grant ends no run ([`blame`]).
//! A request whose client's send failed before the router read it never comes:
//! its client tells the clock, whose refusal, naming its channel and seq, ends
//! the wait for it ([`Lp::taken`]).
//!
//! A dual dispatch sends both legs in the placing turn too, and a failure of
//! either with no stamp ends the run as a chunked leg's does. Its streamed
//! prefill reply is held event by event on `relay` and sends nothing on
//! ([`drained_stream`]). The decode events released before that reply's
//! `[DONE]` are handled in their own turns but go on to traffic in the
//! `[DONE]`'s: the router's join gives its client nothing earlier
//! ([`join_prefill`]).

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, Weak,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::{stream::BoxStream, Stream, StreamExt};
use memchr::memmem;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, Notify};
use tracing::{error, warn};

use crate::{
    compass_clock::{ClockClient, ClockError, ENDPOINT_ENV},
    core::WorkerLoadGuard,
    determinism,
};

pub const SEED_ENV: &str = "ATOM_COMPASS_SEED";
pub const LOOKAHEADS_ENV: &str = "ATOM_COMPASS_ROUTER_LOOKAHEADS";
pub const WORKERS_ENV: &str = "ATOM_COMPASS_ROUTER_WORKERS";
pub const ORDER_ENV: &str = "ATOM_COMPASS_ROUTER_ORDER";
pub const QUEUE_ENV: &str = "ATOM_COMPASS_ROUTER_QUEUE";

/// The router's servers under `ATOM_COMPASS_ROUTER_QUEUE`: its tokio workers
/// and its prepare pool, each a CPU term `[fixed s, s per body byte]`.
#[derive(serde::Deserialize, Clone, Debug)]
pub struct QueueSpec {
    pub workers: usize,
    /// A request's worker CPU, over its body's bytes.
    pub request_s: [f64; 2],
    /// Its relay's worker CPU, over the request body's bytes.
    pub relay_s: [f64; 2],
    /// A relayed stream event's worker CPU.
    pub chunk_s: f64,
    pub prepare: Option<PrepareSpec>,
    /// `wait` or `replace`.
    pub mode: String,
    /// The run's router_s, the floor of a hop under `replace`.
    pub router_s: f64,
}

#[derive(serde::Deserialize, Clone, Debug)]
pub struct PrepareSpec {
    pub servers: usize,
    pub queue: usize,
    pub s: [f64; 2],
}

/// What a message asks of the router's servers.
#[derive(Clone, Copy, Debug)]
pub enum Job {
    Request(usize),
    Relay(usize),
    Event,
}

/// The servers' state: each one's free time, the prepare pool's starts still
/// ahead, and the requests that found its queue full.
#[derive(Debug)]
pub struct Queue {
    spec: QueueSpec,
    workers: Vec<f64>,
    prepare: Vec<f64>,
    ahead: std::collections::VecDeque<f64>,
    pub overflowed: u64,
}

fn take(free: &mut [f64], t: f64, service: f64) -> f64 {
    let (k, f) = free
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .expect("a pool has a server");
    let start = t.max(f);
    free[k] = start + service;
    start
}

impl Queue {
    pub fn new(spec: QueueSpec) -> Self {
        if spec.workers == 0 || spec.prepare.as_ref().is_some_and(|p| p.servers == 0) {
            fail("ATOM_COMPASS_ROUTER_QUEUE names a pool of no server");
        }
        if spec.mode != "wait" && spec.mode != "replace" {
            fail(format!(
                "ATOM_COMPASS_ROUTER_QUEUE mode {:?} is not wait or replace",
                spec.mode
            ));
        }
        let prepare = vec![f64::NEG_INFINITY; spec.prepare.as_ref().map_or(0, |p| p.servers)];
        Self {
            workers: vec![f64::NEG_INFINITY; spec.workers],
            prepare,
            ahead: Default::default(),
            overflowed: 0,
            spec,
        }
    }

    /// The time past its channel's lookahead a message handled at `t` goes
    /// on after, holding its servers for `job`'s CPU.
    pub fn admit(&mut self, t: f64, job: Job) -> f64 {
        let (mut at, mut wait, mut cpu) = (t, 0.0, 0.0);
        let term = |c: [f64; 2], n: usize| c[0] + c[1] * n as f64;
        if let (Job::Request(n), Some(p)) = (job, self.spec.prepare.clone()) {
            while self.ahead.front().is_some_and(|s| *s <= t) {
                self.ahead.pop_front();
            }
            if self.ahead.len() >= p.queue {
                self.overflowed += 1;
                if self.overflowed == 1 || self.overflowed % 100 == 0 {
                    warn!(
                        "router LP: {} requests found the prepare queue past {}",
                        self.overflowed, p.queue
                    );
                }
            }
            let service = term(p.s, n);
            let start = take(&mut self.prepare, t, service);
            if start > t {
                self.ahead.push_back(start);
            }
            wait += start - t;
            cpu += service;
            at = start + service;
        }
        let service = match job {
            Job::Request(n) => term(self.spec.request_s, n),
            Job::Relay(n) => term(self.spec.relay_s, n),
            Job::Event => self.spec.chunk_s,
        };
        let start = take(&mut self.workers, at, service);
        wait += start - at;
        cpu += service;
        if self.spec.mode == "replace" {
            (wait + cpu - self.spec.router_s).max(0.0)
        } else {
            wait
        }
    }
}

/// A released message being handled. It holds the clock client, for the
/// messages it sends on; dropping it hands the client back and marks it handled.
pub struct Turn {
    arrival: f64,
    client: Option<ClockClient>,
    back: Option<oneshot::Sender<ClockClient>>,
    /// A prefill response read after its request's cancel, which goes no further.
    pub cancelled: bool,
}

impl Turn {
    /// Sends this message on, on `channel`, at its arrival plus that channel's
    /// lookahead; the stamp it goes with.
    fn send(&mut self, channel: &str) -> (f64, u64) {
        self.send_after(channel, None)
    }

    /// [`Turn::send`], past the router's queue for `job` when it has one.
    fn send_after(&mut self, channel: &str, job: Option<Job>) -> (f64, u64) {
        let lp = LP.get();
        let lookahead = lp.and_then(|lp| lp.lookaheads.get(channel));
        let Some(lookahead) = lookahead else {
            fail(format!("no outbound channel {channel}"));
        };
        let queued = match (lp.and_then(|lp| lp.queue.as_ref()), job) {
            (Some(queue), Some(job)) => queue.lock().admit(self.arrival, job),
            _ => 0.0,
        };
        let arrival = self.arrival + lookahead + queued;
        let client = self.client.as_mut().expect("a turn holds the clock");
        (arrival, client.send(channel, arrival))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if let (Some(client), Some(back)) = (self.client.take(), self.back.take()) {
            let _ = back.send(client);
        }
    }
}

struct Lp {
    /// Outbound channel -> lookahead.
    lookaheads: HashMap<String, f64>,
    /// Worker base URL -> its frontend LP.
    workers: BTreeMap<String, String>,
    /// (channel, seq) of each message read and not yet released.
    waiting: parking_lot::Mutex<HashMap<(String, u64), oneshot::Sender<Turn>>>,
    arrived: Notify,
    /// Periodic tasks, in registration order.
    timers: parking_lot::Mutex<Vec<Timer>>,
    /// Each request placed and not yet ended, by its seq on `traffic->router:http`.
    requests: parking_lot::Mutex<HashMap<u64, Placed>>,
    client: reqwest::Client,
    /// The router's servers, under `QUEUE_ENV`.
    queue: Option<parking_lot::Mutex<Queue>>,
    /// The clock has granted a stop.
    stopped: Arc<AtomicBool>,
}

/// Where a request is: the outbound channel it last went on, the worker's
/// base URL and its seq there, its decode's base URL until it goes there, and
/// the loads it holds ([`cancellable`]), those kept held until a later turn
/// ends them ([`refused`], [`Join`]). Under a chunked transfer it is at its
/// decode too until its prefill reply is drained: `also`, that channel, base
/// URL and seq.
#[derive(Default)]
struct Placed {
    channel: String,
    url: String,
    seq: u64,
    decode: String,
    also: Option<(String, String, u64)>,
    loads: Vec<Weak<parking_lot::Mutex<Option<WorkerLoadGuard>>>>,
    refused: Vec<Load>,
    join: Option<Join>,
}

/// A dual dispatch's join of its two streams ([`join_prefill`]).
enum Join {
    /// Prefill's stream has not ended: the decode events kept until it does,
    /// and where they go then.
    Waiting {
        early: Vec<Vec<u8>>,
        to: Option<mpsc::UnboundedSender<Result<Bytes, reqwest::Error>>>,
    },
    /// The arrival of prefill's `[DONE]`.
    Ended(f64),
}

impl Placed {
    /// Each place the request is, (outbound channel, base URL, seq there).
    fn at(self) -> impl Iterator<Item = (String, String, u64)> {
        std::iter::once((self.channel, self.url, self.seq)).chain(self.also)
    }

    /// Its prefill has ended: from now it is at its decode alone.
    fn leave_prefill(&mut self) {
        if let Some((channel, url, seq)) = self.also.take() {
            (self.channel, self.url, self.seq) = (channel, url, seq);
        }
    }

    /// Drop the loads the request still holds.
    fn drop_loads(&self) {
        for load in self.loads.iter().filter_map(Weak::upgrade) {
            load.lock().take();
        }
    }
}

/// A load a request holds, which its cancel drops if it is still held then.
pub type Load = Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>>;

struct Timer {
    due: f64,
    every: f64,
    stopped: Arc<AtomicBool>,
    task: Box<dyn Fn() + Send>,
}

static LP: OnceLock<Lp> = OnceLock::new();

/// The response header a frontend stamps its refusal in (`compass/core/carriers.py`).
pub const ANSWER_HEADER: &str = "compass";

/// The request being handled: its seq on `traffic->router:http`, its turn
/// until it is placed, then its prefill stamp, its (prefill, decode)
/// frontends and, under a chunked transfer, its decode's base URL and stamp.
#[derive(Default)]
struct Handling {
    seq: u64,
    /// The request body's bytes, for the router queue's CPU terms.
    bytes: usize,
    turn: Option<Turn>,
    stamp: Option<String>,
    pair: Option<(String, String)>,
    decode_stamp: Option<(String, String)>,
}

tokio::task_local! {
    static REQUEST: RefCell<Handling>;
}

pub(crate) fn fail(why: impl std::fmt::Display) -> ! {
    error!("router LP: {why}; ending the run");
    eprintln!("router LP: {why}; ending the run");
    std::process::exit(1)
}

/// End the run on `why`, a failure that a frontend stamped on no message, after
/// a second in which the clock loop ends it first on a refusal: one that stops
/// the frontends fails their requests too, maybe before it reaches the router.
/// A stop cuts them off too and is no failure: after its grant this returns.
async fn blame(why: String) {
    tokio::time::sleep(Duration::from_secs(1)).await;
    if matches!(LP.get(), Some(lp) if lp.stopped.load(Ordering::Relaxed)) {
        return warn!("router LP: {why}, after a stop");
    }
    fail(why)
}

/// Bind LP `router` when the clock endpoint is set; call it before the
/// policies are built.
pub fn start() {
    let Ok(endpoint) = std::env::var(ENDPOINT_ENV) else {
        return;
    };
    let seed = std::env::var(SEED_ENV)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| fail(format!("{SEED_ENV} is not an unsigned integer")));
    let lookaheads = std::env::var(LOOKAHEADS_ENV)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| fail(format!("{LOOKAHEADS_ENV} is not a channel map")));
    let workers = std::env::var(WORKERS_ENV)
        .map_or_else(|_| Some(BTreeMap::new()), |s| serde_json::from_str(&s).ok());
    let workers = workers.unwrap_or_else(|| fail(format!("{WORKERS_ENV} is not a worker map")));
    let order = std::env::var(ORDER_ENV)
        .map_or_else(|_| Some(Vec::new()), |s| serde_json::from_str(&s).ok());
    let order = order.unwrap_or_else(|| fail(format!("{ORDER_ENV} is not a list of [url, rank]")));
    determinism::enable(seed);
    determinism::set_worker_order(order);
    let queue = std::env::var(QUEUE_ENV)
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| {
            let spec: QueueSpec = serde_json::from_str(&s)
                .unwrap_or_else(|e| fail(format!("{QUEUE_ENV} is not a queue spec: {e}")));
            parking_lot::Mutex::new(Queue::new(spec))
        });
    let lp = LP.get_or_init(|| Lp::new(lookaheads, workers, queue));
    tokio::spawn(async move {
        let result = async {
            let mut client = ClockClient::bind(&endpoint, "router").await?;
            client.stopped = lp.stopped.clone();
            lp.serve(client).await
        };
        if let Err(error) = result.await {
            fail(error);
        }
    });
}

/// `builder` for the router's client to the workers: under the router LP, with
/// no TCP user timeout. A frontend leaves a request's body unread until the
/// clock releases the request, which can take more wall time than reqwest's
/// default of 30 s, so a large body's send would end there.
pub fn worker_client(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    match LP.get() {
        Some(_) => held_sends(builder),
        None => builder,
    }
}

#[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
fn held_sends(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    builder.tcp_user_timeout(None)
}

#[cfg(not(any(target_os = "android", target_os = "fuchsia", target_os = "linux")))]
fn held_sends(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    builder
}

fn kind(channel: &str) -> &str {
    channel.rsplit(':').next().unwrap_or_default()
}

fn entry((arrival, seq): (f64, u64)) -> String {
    format!("a:{arrival:?};s:{seq}")
}

impl Lp {
    fn new(
        lookaheads: HashMap<String, f64>,
        workers: BTreeMap<String, String>,
        queue: Option<parking_lot::Mutex<Queue>>,
    ) -> Self {
        Self {
            queue,
            lookaheads,
            workers,
            waiting: Default::default(),
            arrived: Notify::new(),
            timers: Default::default(),
            requests: Default::default(),
            client: reqwest::Client::new(),
            stopped: Default::default(),
        }
    }

    /// The earliest deadline of a task still running.
    fn next_due(&self) -> f64 {
        let mut timers = self.timers.lock();
        timers.retain(|t| !t.stopped.load(Ordering::Relaxed));
        timers.iter().map(|t| t.due).fold(f64::INFINITY, f64::min)
    }

    /// Run each task due by `time`, in deadline then registration order, with
    /// the policies' clock at its deadline. The clock was at `at`: a deadline
    /// past it is a step the router takes on its own. Returns the clock.
    fn fire(&self, time: f64, mut at: f64, client: &mut ClockClient) -> f64 {
        while self.next_due() <= time {
            let mut timers = self.timers.lock();
            let first = timers.iter_mut().min_by(|a, b| a.due.total_cmp(&b.due));
            let timer = first.expect("a due task");
            if timer.due > at {
                client.step(f64::INFINITY, timer.due);
                at = timer.due;
            }
            determinism::set_now(timer.due);
            (timer.task)();
            timer.due += timer.every;
        }
        at
    }

    /// Ask for the next event until the `+inf` grant, handing each release
    /// the client until it is handled. A message released ahead of the grant
    /// is reached by a step the router takes on its own.
    async fn serve(&self, mut client: ClockClient) -> Result<(), ClockError> {
        loop {
            let grant = client.next_event(f64::INFINITY, self.next_due()).await?;
            let mut at = grant.time;
            for message in grant.released {
                at = self.fire(message.arrival, at, &mut client);
                if message.arrival > at {
                    client.step(f64::INFINITY, message.arrival);
                    at = message.arrival;
                }
                determinism::set_now(message.arrival);
                let taken = self.taken(&message.channel, message.seq);
                let take = if grant.time == f64::INFINITY {
                    // The run has ended, and the clock may be gone.
                    taken.await
                } else {
                    // A refusal stops the frontend it was to come from.
                    client.unless_refused(taken).await?
                };
                let (back, done) = oneshot::channel();
                let _ = take.send(Turn {
                    arrival: message.arrival,
                    client: Some(client),
                    back: Some(back),
                    cancelled: false,
                });
                client = done
                    .await
                    .unwrap_or_else(|_| fail("a turn ended holding the clock"));
            }
            if grant.time == f64::INFINITY {
                return Ok(());
            }
            self.fire(grant.time, at, &mut client);
        }
    }

    /// The frontend LP of the worker at base URL `url`, among the frontends of
    /// `side` (`frontend-P` or `frontend-D`) the outbound channels reach: the
    /// one `WORKERS_ENV` names, or the only one.
    fn frontend(&self, url: Option<&str>, side: &str) -> String {
        if let Some(lp) = url.and_then(|u| self.workers.get(u)) {
            return lp.clone();
        }
        let reached: Vec<&str> = (self.lookaheads.keys())
            .filter_map(|ch| ch.strip_prefix("router->")?.split(':').next())
            .filter(|lp| lp.starts_with(side))
            .collect();
        match reached[..] {
            [only] => only.to_owned(),
            _ => fail(format!(
                "{WORKERS_ENV} names no frontend LP for worker {url:?}"
            )),
        }
    }

    /// Whether a request goes to its decode as it goes to its prefill, under a
    /// chunked transfer: an outbound `http` channel reaches a decode frontend.
    fn chunked(&self) -> bool {
        (self.lookaheads.keys())
            .any(|ch| ch.starts_with("router->frontend-D") && kind(ch) == "http")
    }

    /// The hold point that read (`channel`, `seq`), once it has. It warns every
    /// 30 wall seconds and waits on, however slow its send: one its client lost
    /// ends the run through the clock's refusal, which [`Lp::serve`] waits on
    /// beside it.
    async fn taken(&self, channel: &str, seq: u64) -> oneshot::Sender<Turn> {
        let key = (channel.to_owned(), seq);
        loop {
            if let Some(take) = self.waiting.lock().remove(&key) {
                return take;
            }
            let wait = tokio::time::timeout(Duration::from_secs(30), self.arrived.notified());
            if wait.await.is_err() {
                warn!("router LP: released {channel} seq {seq} has not reached the router");
            }
        }
    }

    /// Hold a message read on `channel` until it is released.
    async fn hold(&self, channel: &str, seq: u64) -> Turn {
        let (take, turn) = oneshot::channel();
        let key = (channel.to_owned(), seq);
        if self.waiting.lock().insert(key, take).is_some() {
            fail(format!("{channel} seq {seq} arrived twice"));
        }
        self.arrived.notify_one();
        turn.await
            .unwrap_or_else(|_| fail("the clock loop ended with a message held"))
    }

    /// Handle a cancel, posted to `path`, of the request with seq `seq` on
    /// `traffic->router:http`: it goes on to where that request is, if anywhere,
    /// both its prefill and its decode while it is at both, and that request
    /// ends, dropping the loads it still holds.
    fn cancel(&self, mut turn: Turn, seq: u64, path: &str) -> Response {
        let placed = self.requests.lock().remove(&seq);
        if let Some(at) = placed {
            at.drop_loads();
            self.forward_cancel(&mut turn, at.at(), path);
        }
        StatusCode::NO_CONTENT.into_response()
    }

    /// Send a cancel, posted to `path`, on to each of `places`, (outbound
    /// channel, worker base URL, seq there), in `turn`.
    fn forward_cancel(
        &self,
        turn: &mut Turn,
        places: impl IntoIterator<Item = (String, String, u64)>,
        path: &str,
    ) {
        for (to, url, seq) in places {
            // On a relay the stamp rides in the body, elsewhere in `tracestate`.
            let stamp = entry(turn.send(&to));
            let body = match kind(&to) {
                "relay" => format!(
                    r#"{{"compass_cancel": {seq}, "kv_transfer_params": {{"compass": "{stamp}"}}}}"#
                ),
                _ => format!(r#"{{"compass_cancel": {seq}}}"#),
            };
            let post = (self.client.post(format!("{url}{path}")))
                .header("content-type", "application/json")
                .header("tracestate", format!("compass={stamp}"))
                .body(body);
            tokio::spawn(async move {
                if let Err(error) = post.send().await {
                    blame(format!("a cancel on {to} was not delivered: {error}")).await;
                }
            });
        }
    }

    /// `response`, the answer to the request with seq `seq` on
    /// `traffic->router:http`. A refusal a frontend stamped in its
    /// [`ANSWER_HEADER`], `a=<arrival>;s=<seq>;c=<channel>`, is held as the
    /// message it stamps on that channel, and goes on to traffic on the
    /// router's channel of its kind, restamped in the same header; its request
    /// ends, dropping the loads it still holds. Any other failure of a request
    /// whose relay went to decode ends the run, naming it: decode then waits on
    /// the clock for the request that relay names, which never comes.
    async fn answered(&self, seq: u64, response: Response) -> Response {
        if response.status().is_success() {
            return response;
        }
        if let Some(text) = stamped(&response) {
            // A chunked leg's refusal was sent on in its own turn.
            if refusal_channel(&text).starts_with("router->") {
                return response;
            }
            return self.refusal(seq, &text, response, None).await;
        }
        let relayed = (self.requests.lock().get(&seq))
            .filter(|at| kind(&at.channel) == "relay")
            .map(|at| (at.channel.clone(), at.seq));
        let Some((channel, relay)) = relayed else {
            return response;
        };
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 16).await;
        let body = body.unwrap_or_default();
        blame(format!(
            "request {seq} failed {status} after its relay went on {channel} as seq {relay}: {}",
            String::from_utf8_lossy(&body)
        ))
        .await;
        (status, body).into_response()
    }

    /// Hold the refusal `response` of the request with seq `seq`, stamped
    /// `text`, and send it on to traffic, restamped; its request ends,
    /// dropping the loads it still holds. Under a chunked transfer, `chunked`
    /// the path a cancel is posted to: a request that has ended already sends
    /// nothing on and loses its stamp, and else a cancel goes on to where the
    /// request is but the refusing frontend.
    async fn refusal(
        &self,
        seq: u64,
        text: &str,
        mut response: Response,
        chunked: Option<&str>,
    ) -> Response {
        let from = refusal_channel(text);
        let mut turn = self.hold(from, stamp(text).1).await;
        let placed = self.requests.lock().remove(&seq);
        if chunked.is_some() && placed.is_none() {
            response.headers_mut().remove(ANSWER_HEADER);
            return response;
        }
        let to = format!("router->traffic:{}", kind(from));
        let (arrival, sent) = turn.send_after(&to, Some(Job::Event));
        if let Some(at) = placed {
            at.drop_loads();
            if let Some(path) = chunked {
                let refuser = format!("router->{}:", from.split("->").next().unwrap_or_default());
                let rest = at.at().filter(|(to, ..)| !to.starts_with(&refuser));
                self.forward_cancel(&mut turn, rest, path);
            }
        }
        let value = format!("a={arrival:?};s={sent};c={to}");
        let value = HeaderValue::from_str(&value).expect("a stamp is a header value");
        response.headers_mut().insert(ANSWER_HEADER, value);
        response
    }
}

/// The refusal stamp in `response`'s [`ANSWER_HEADER`], if it carries one.
fn stamped(response: &Response) -> Option<String> {
    (response.headers().get(ANSWER_HEADER))
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned())
}

/// The channel a refusal stamp `a=<arrival>;s=<seq>;c=<channel>` names.
fn refusal_channel(text: &str) -> &str {
    let channel = text.split(';').find_map(|part| part.strip_prefix("c="));
    channel.unwrap_or_else(|| fail(format!("refusal stamp {text:?} names no channel")))
}

/// Under a chunked transfer: a leg's answer `response`, held before the other
/// leg ends where it is a refusal stamped in its [`ANSWER_HEADER`]. The first
/// refusal of a request the router takes goes on to traffic as
/// [`Lp::answered`] sends one, and a cancel, posted to `path`, goes on to the
/// other leg's frontend if the request is still there, as the real router's
/// join drops that leg's connection. A later one sends nothing on and loses
/// its stamp. `response` as it is without the clock or a stamp.
pub async fn chunked_refused(response: Response, path: &str) -> Response {
    let (Some(lp), Ok(seq)) = (LP.get(), REQUEST.try_with(|h| h.borrow().seq)) else {
        return response;
    };
    match stamped(&response) {
        Some(text) => lp.refusal(seq, &text, response, Some(path)).await,
        None => response,
    }
}

/// Under a chunked transfer or a dual dispatch: the failure `response` of
/// `leg`, `prefill` or `decode`. One with no stamp ends the run, naming its
/// request: a prefill's while the request is at its decode too
/// ([`Placed::also`]), a decode's until the request ends. A frontend waits on
/// the clock for it, or its client gets a failure the run did not simulate.
/// `response` as it is without the clock, when stamped, or once its request
/// has ended.
pub async fn chunked_leg_failed(response: Response, leg: &str) -> Response {
    let (Some(lp), Ok(seq)) = (LP.get(), REQUEST.try_with(|h| h.borrow().seq)) else {
        return response;
    };
    if stamped(&response).is_some() {
        return response;
    }
    // Where its other leg still is, or its decode once prefill has ended.
    let other = (lp.requests.lock().get_mut(&seq)).and_then(|at| {
        // It holds a sender of the decode answer's body, read to its end below.
        at.join = None;
        match leg {
            "prefill" => at.also.as_ref().map(|(to, _, seq)| (to.clone(), *seq)),
            _ => Some((at.channel.clone(), at.seq)),
        }
    });
    let Some((channel, at)) = other else {
        return response;
    };
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1 << 16).await;
    let body = body.unwrap_or_default();
    blame(format!(
        "request {seq} failed {status} in its {leg} while at {channel} as seq {at}: {}",
        String::from_utf8_lossy(&body)
    ))
    .await;
    (status, body).into_response()
}

/// The seq a cancel's body `{"compass_cancel": <seq>}` names; None for any other body.
fn cancel_seq(body: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(body).ok()?;
    let seq = text
        .strip_prefix(r#"{"compass_cancel": "#)?
        .strip_suffix('}')?;
    seq.parse().ok()
}

/// The arrival of a stream event that carries its stamp and is no clock
/// message, `a=<arrival> s=-`; None for any other stamp.
fn unsent(text: &str) -> Option<f64> {
    let arrival = text.strip_suffix(" s=-")?.strip_prefix("a=")?;
    Some(
        arrival
            .parse()
            .unwrap_or_else(|_| fail(format!("malformed compass stamp {text:?}"))),
    )
}

/// The channel a stamp names after its seq, `a:<arrival>;s:<seq>;c:<channel>`:
/// a decode lead's cancel's, which traffic sends on a channel of its own;
/// None where it names none.
fn stamp_channel(text: &str) -> Option<&str> {
    text.split(';').find_map(|part| part.strip_prefix("c:"))
}

/// The (arrival, seq) of a stamp written `a:<arrival>;s:<seq>` or
/// `a=<arrival> s=<seq>`. A request a send-order seed jitters carries its
/// intake jitter after the seq, `a:<arrival>;s:<seq>;j:<bytes>`
/// (`compass/core/carriers.py`); the router forwards the header unchanged and
/// takes no jitter of its own, so the seq ends at the next `;`.
fn stamp(text: &str) -> (f64, u64) {
    let parsed = text
        .strip_prefix("a")
        .and_then(|t| t.get(1..))
        .and_then(|t| t.split_once([';', ' ']))
        .and_then(|(a, s)| {
            let seq = s.get(2..)?.split(';').next()?;
            Some((a.parse().ok()?, seq.parse().ok()?))
        });
    parsed.unwrap_or_else(|| fail(format!("malformed compass stamp {text:?}")))
}

/// Ingress layer: a stamped request waits until it is released, and is
/// handled once the router has placed it (`placed`); a cancel,
/// `{"compass_cancel": <its request's seq>}`, at once (`Lp::cancel`), held on
/// the channel its stamp names (`stamp_channel`), else on `http`. It runs
/// as a task of its own, which the client hanging up does not end.
pub async fn ingress(request: Request, next: Next) -> Response {
    let header = request.headers().get("tracestate");
    let entry = header
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.split(',').find_map(|e| e.trim().strip_prefix("compass=")));
    let Some((lp, seq)) = LP.get().zip(entry.map(|e| stamp(e).1)) else {
        return next.run(request).await;
    };
    let channel = entry
        .and_then(stamp_channel)
        .unwrap_or("traffic->router:http")
        .to_owned();
    let (parts, body) = request.into_parts();
    // A body cut off by a hang-up is read as empty, so it is never placed.
    let body = axum::body::to_bytes(body, usize::MAX)
        .await
        .unwrap_or_default();
    let handled = tokio::spawn(async move {
        let turn = lp.hold(&channel, seq).await;
        if let Some(cancelled) = cancel_seq(&body) {
            return lp.cancel(turn, cancelled, parts.uri.path());
        }
        if channel != "traffic->router:http" {
            fail(format!("{channel} seq {seq} carries no cancel"));
        }
        let handling = Handling {
            seq,
            bytes: body.len(),
            turn: Some(turn),
            ..Default::default()
        };
        let request = Request::from_parts(parts, Body::from(body));
        let response = REQUEST
            .scope(RefCell::new(handling), next.run(request))
            .await;
        lp.answered(seq, response).await
    });
    handled
        .await
        .unwrap_or_else(|error| std::panic::resume_unwind(error.into_panic()))
}

/// The request being handled holds the load of the workers at base URLs
/// `prefill` and `decode`: it goes on to that prefill, and under a chunked
/// transfer to that decode too, and is handled.
pub fn placed(prefill: &str, decode: &str) {
    let Some(lp) = LP.get() else {
        return;
    };
    let _ = REQUEST.try_with(|handling| {
        let mut handling = handling.borrow_mut();
        let Some(mut turn) = handling.turn.take() else {
            return;
        };
        let p = lp.frontend(Some(prefill), "frontend-P");
        let channel = format!("router->{p}:http");
        let sent = turn.send_after(&channel, Some(Job::Request(handling.bytes)));
        handling.stamp = Some(entry(sent));
        let d = lp.frontend(Some(decode), "frontend-D");
        let also = lp.chunked().then(|| {
            let to = format!("router->{d}:http");
            let sent = turn.send(&to);
            handling.decode_stamp = Some((decode.to_owned(), entry(sent)));
            (to, decode.to_owned(), sent.1)
        });
        handling.pair = Some((p, d));
        let at = Placed {
            channel,
            url: prefill.to_owned(),
            seq: sent.1,
            decode: decode.to_owned(),
            also,
            ..Default::default()
        };
        lp.requests.lock().insert(handling.seq, at);
    });
}

/// The request being handled holds `loads`, as [`Load`]s that its cancel drops
/// if they are still held then.
pub fn cancellable(loads: [WorkerLoadGuard; 2]) -> [Load; 2] {
    let loads = loads.map(|guard| Arc::new(parking_lot::Mutex::new(Some(guard))));
    let seq = REQUEST.try_with(|h| h.borrow().seq);
    if let (Some(lp), Ok(seq)) = (LP.get(), seq) {
        if let Some(at) = lp.requests.lock().get_mut(&seq) {
            at.loads = loads.iter().map(Arc::downgrade).collect();
        }
    }
    loads
}

/// The request being handled got a worker answer with `headers`: where they
/// carry a refusal's [`ANSWER_HEADER`], the loads that refusal ends, both
/// from prefill (`by_prefill`), else decode's, stay held past the handler's
/// return until the refusal's turn drops them ([`Lp::answered`]). A prefill
/// load a decode refusal leaves is not kept: it drops at its own turn, or at
/// the refusal's if still held then. A second call for a request pins those
/// loads again: the first pin keeps them.
pub fn refused(headers: &HeaderMap, by_prefill: bool) {
    let Some(lp) = LP.get().filter(|_| headers.contains_key(ANSWER_HEADER)) else {
        return;
    };
    let Ok(seq) = REQUEST.try_with(|h| h.borrow().seq) else {
        return;
    };
    if let Some(at) = lp.requests.lock().get_mut(&seq) {
        let ended = at.loads.iter().skip(usize::from(!by_prefill));
        at.refused = ended.filter_map(Weak::upgrade).collect();
    }
}

/// Request header `name`'s `value` as it goes to the worker at base URL `to`:
/// a `tracestate` with its `compass` entry restamped for the prefill the
/// request was placed on, or under a chunked transfer for its decode when `to`
/// is that decode's, and moved first. The other entries keep their order;
/// empty ones are dropped, and so are entries from the end past W3C Trace
/// Context's limit of 32.
pub fn header_to(to: &str, name: &str, value: &str) -> String {
    let stamp = (name == "tracestate")
        .then(|| {
            REQUEST
                .try_with(|h| {
                    let h = h.borrow();
                    match &h.decode_stamp {
                        Some((url, stamp)) if url == to => Some(stamp.clone()),
                        _ => h.stamp.clone(),
                    }
                })
                .ok()
                .flatten()
        })
        .flatten();
    let Some(stamp) = stamp else {
        return value.to_owned();
    };
    let others = value
        .split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty() && !e.starts_with("compass="));
    let restamped = format!("compass={stamp}");
    let entries = std::iter::once(restamped.as_str()).chain(others);
    entries.take(32).collect::<Vec<_>>().join(",")
}

/// Run `task` every `interval_secs` of the LP clock, from now, until `stopped`
/// is set. Without the router LP, hands `task` back.
pub fn periodic<F: Fn() + Send + 'static>(
    interval_secs: u64,
    stopped: &Arc<AtomicBool>,
    task: F,
) -> Result<(), F> {
    let Some(lp) = LP.get() else {
        return Err(task);
    };
    let every = interval_secs as f64;
    lp.timers.lock().push(Timer {
        due: determinism::seconds() + every,
        every,
        stopped: stopped.clone(),
        task: Box::new(task),
    });
    Ok(())
}

/// Hold a prefill response until it is released and restamp its relay entry
/// for the decode the request was placed on; it is handled when the returned
/// turn drops. After its request's cancel it sends nothing on, and the turn
/// says so (`Turn::cancelled`).
pub async fn relay(body: &mut Value) -> Option<Turn> {
    let lp = LP.get()?;
    let entry = body.get_mut("kv_transfer_params")?.get_mut("compass")?;
    let seq = stamp(entry.as_str().unwrap_or_default()).1;
    let (request, pair, bytes) = (REQUEST.try_with(|h| {
        let h = h.borrow();
        (Some(h.seq), h.pair.clone(), h.bytes)
    }))
    .unwrap_or_default();
    let (p, d) = pair.unwrap_or_else(|| {
        (lp.frontend(None, "frontend-P"), lp.frontend(None, "frontend-D"))
    });
    let mut turn = lp.hold(&format!("{p}->router:relay"), seq).await;
    let mut requests = lp.requests.lock();
    let at = request.and_then(|r| requests.get_mut(&r));
    turn.cancelled = request.is_some() && at.is_none();
    if turn.cancelled {
        return Some(turn);
    }
    let channel = format!("router->{d}:relay");
    let sent = turn.send_after(&channel, Some(Job::Relay(bytes)));
    *entry = Value::String(self::entry(sent));
    if let Some(at) = at {
        (at.channel, at.url, at.seq) = (channel, std::mem::take(&mut at.decode), sent.1);
    }
    Some(turn)
}

/// Whether the router runs as LP `router`.
pub fn active() -> bool {
    LP.get().is_some()
}

/// Under a chunked transfer: name in the decode request `body`'s
/// `kv_transfer_params` the prefill frontend the request was placed on, as
/// `compass_prefill`, whose engine decode's KV connector writes to.
pub fn name_prefill(body: &mut Value) {
    let prefill = (REQUEST.try_with(|h| h.borrow().pair.as_ref().map(|(p, _)| p.clone())))
        .ok()
        .flatten();
    let params = body.get_mut("kv_transfer_params").and_then(Value::as_object_mut);
    if let (Some(prefill), Some(params)) = (prefill, params) {
        params.insert("compass_prefill".to_owned(), Value::String(prefill));
    }
}

/// Under a chunked transfer: hold the prefill reply `body` on its `relay`
/// channel until it is released; it sends nothing on, and is handled when the
/// returned turn drops. From then its request is at its decode alone. None for
/// a reply with no stamp.
pub async fn drained(body: &[u8]) -> Option<Turn> {
    let lp = LP.get()?;
    let doc: Value = serde_json::from_slice(body).ok()?;
    let seq = stamp(doc.get("kv_transfer_params")?.get("compass")?.as_str()?).1;
    let (request, pair) =
        (REQUEST.try_with(|h| (Some(h.borrow().seq), h.borrow().pair.clone()))).unwrap_or_default();
    let p = pair.map_or_else(|| lp.frontend(None, "frontend-P"), |(p, _)| p);
    let turn = lp.hold(&format!("{p}->router:relay"), seq).await;
    let mut requests = lp.requests.lock();
    if let Some(at) = request.and_then(|r| requests.get_mut(&r)) {
        at.leave_prefill();
    }
    Some(turn)
}

/// Where an early handoff's prefill end is held: the relay hop into the router
/// from the prefill that the request being handled went to.
pub struct PrefillEndAt(String);

/// The request being handled's [`PrefillEndAt`]; None without the clock.
pub fn prefill_end_at() -> Option<PrefillEndAt> {
    let lp = LP.get()?;
    let pair = REQUEST.try_with(|h| h.borrow().pair.clone()).ok().flatten();
    let p = pair.map_or_else(|| lp.frontend(None, "frontend-P"), |(p, _)| p);
    Some(PrefillEndAt(format!("{p}->router:relay")))
}

impl PrefillEndAt {
    /// Hold an early handoff's prefill end, its line 2 `line`, until it is
    /// released, and drop `load`, the prefill's, in that turn, which sends
    /// nothing on.
    pub async fn hold<G>(&self, line: &Value, load: G) {
        let lp = LP.get().expect("a prefill end is held under the clock");
        let entry = (line.get("kv_transfer_params"))
            .and_then(|params| params.get("compass"))
            .and_then(Value::as_str);
        let Some(entry) = entry else {
            fail(format!("an early handoff's prefill end on {} carries no stamp", self.0));
        };
        let turn = lp.hold(&self.0, stamp(entry).1).await;
        drop(load);
        drop(turn);
    }
}

/// The request being handled is a streamed dual dispatch: its client gets
/// nothing before its prefill's stream has ended ([`drained_stream`]).
pub fn join_prefill() {
    let (Some(lp), Ok(seq)) = (LP.get(), REQUEST.try_with(|h| h.borrow().seq)) else {
        return;
    };
    if let Some(at) = lp.requests.lock().get_mut(&seq) {
        let early = Vec::new();
        at.join = Some(Join::Waiting { early, to: None });
    }
}

/// Hold a dual dispatch's streamed prefill reply `upstream`, each event as it
/// arrives, on its relay hop until it is released; it sends nothing on. The
/// turn of its `[DONE]` drops `load`, the prefill's, and leaves the request at
/// its decode alone ([`Lp::prefill_ended`]). An event stamped `s=-` is no clock
/// message, and passes. Why it failed, where it was cut or held no `[DONE]`
/// before its request ended: a cancel or a refusal ends its stream anyhow.
pub async fn drained_stream<S, G>(upstream: S, load: G) -> Result<(), String>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let (Some(lp), Some(PrefillEndAt(from))) = (LP.get(), prefill_end_at()) else {
        fail("a prefill stream is held under the clock");
    };
    let request = REQUEST.try_with(|h| h.borrow().seq).ok();
    let (mut upstream, mut buf, mut load) = (upstream.boxed(), Vec::new(), Some(load));
    let mut why = "prefill's stream ended with no stamped [DONE]".to_owned();
    while let Some(event) = next_event(&mut upstream, &mut buf).await {
        let event = match event {
            Ok(event) => event,
            Err(error) => {
                why = error.to_string();
                break;
            }
        };
        let Some((_, text)) = event_stamp(&event, &from) else {
            continue;
        };
        if unsent(&text).is_some() {
            continue;
        }
        let mut turn = lp.hold(&from, stamp(&text).1).await;
        if terminal(&event) {
            lp.prefill_ended(request, &mut turn);
            load.take();
        }
    }
    let placed = request.is_some_and(|r| lp.requests.lock().contains_key(&r));
    if load.is_some() && placed {
        return Err(why);
    }
    Ok(())
}

/// The next event of `upstream`, its blank line included, `buf` holding what
/// was read past it; at the end what is left with no blank line, then None.
async fn next_event(
    upstream: &mut BoxStream<'static, Result<Bytes, reqwest::Error>>,
    buf: &mut Vec<u8>,
) -> Option<Result<Vec<u8>, reqwest::Error>> {
    loop {
        if let Some(end) = memmem::find(buf, b"\n\n") {
            return Some(Ok(buf.drain(..end + 2).collect()));
        }
        match upstream.next().await {
            Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
            Some(Err(error)) => return Some(Err(error)),
            None if buf.is_empty() => return None,
            None => return Some(Ok(std::mem::take(buf))),
        }
    }
}

/// Whether an SSE event is its stream's last.
fn terminal(event: &[u8]) -> bool {
    memmem::find(event, b"data: [DONE]").is_some()
}

/// The length of the comment line that stamps an SSE event of the stream from
/// `from`, and its stamp; None without one. A `[DONE]` that is no clock message
/// ends the run: nothing would end its request.
fn event_stamp(event: &[u8], from: &str) -> Option<(usize, String)> {
    let line = event.split(|b| *b == b'\n').next().unwrap_or_default();
    let text = String::from_utf8_lossy(line.strip_prefix(b": compass ")?).into_owned();
    if terminal(event) && unsent(&text).is_some() {
        fail(format!(
            "a stream's [DONE] event from {from} is no clock message"
        ));
    }
    Some((line.len(), text))
}

/// The decode stream, each event held until it is released and restamped for
/// traffic. The terminal event drops `guard`, the decode load, before it
/// counts as handled. A task of its own reads it to its end, so a client
/// that hangs up loses only the forwarding. A stream cut off, or ended with no
/// stamped `[DONE]`, before its request ends ends the run, naming it: an
/// unstamped `[DONE]`, which would end the client's reply, does before it goes
/// on. Without the clock: the stream as is, and the guard.
pub fn stream<S, G>(
    upstream: S,
    guard: G,
) -> (BoxStream<'static, Result<Bytes, reqwest::Error>>, Option<G>)
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
    G: Send + 'static,
{
    let Some(lp) = LP.get() else {
        return (upstream.boxed(), Some(guard));
    };
    let (request, pair) =
        (REQUEST.try_with(|h| (Some(h.borrow().seq), h.borrow().pair.clone()))).unwrap_or_default();
    let decode = pair.map_or_else(|| lp.frontend(None, "frontend-D"), |(_, d)| d);
    let from = format!("{decode}->router:{}", lp.held_stream_kind());
    let (forward, forwarded) = mpsc::unbounded_channel();
    let mut requests = lp.requests.lock();
    if let Some(at) = request.and_then(|r| requests.get_mut(&r)) {
        if let Some(Join::Waiting { to, .. }) = &mut at.join {
            *to = Some(forward.clone());
        }
    }
    drop(requests);
    tokio::spawn(async move {
        let (mut upstream, mut buf, mut guard) = (upstream.boxed(), Vec::new(), Some(guard));
        let mut done = false;
        let unended = |request| {
            format!(
                "request {request} failed in its decode's stream from {from}: \
                 it ended with no stamped [DONE]"
            )
        };
        while let Some(event) = next_event(&mut upstream, &mut buf).await {
            let event = match event {
                Ok(event) if event.ends_with(b"\n\n") => {
                    if terminal(&event) && event_stamp(&event, &from).is_none() {
                        let placed = request.filter(|r| lp.requests.lock().contains_key(r));
                        if let Some(request) = placed {
                            blame(unended(request)).await;
                        }
                    }
                    done |= terminal(&event);
                    match lp.restamp(event, &mut guard, &from, request).await {
                        Some(event) => event,
                        None => continue,
                    }
                }
                Err(error) => {
                    let placed = request.filter(|r| lp.requests.lock().contains_key(r));
                    match placed {
                        // Its reply is whole, kept until its prefill ends ([`Join`]).
                        Some(_) if done => {}
                        Some(request) => {
                            blame(format!(
                                "request {request} failed in its decode's stream from {from}: {error:?}"
                            ))
                            .await;
                            let _ = forward.send(Err(error));
                            return;
                        }
                        None => {
                            // The client sees only a cut body; this names the cause.
                            error!("router LP: request {request:?}'s stream from {from} failed: {error:?}");
                            let _ = forward.send(Err(error));
                        }
                    }
                    break;
                }
                Ok(rest) => rest,
            };
            let _ = forward.send(Ok(event.into()));
        }
        let placed = request.filter(|r| lp.requests.lock().contains_key(r));
        if let (Some(request), false) = (placed, done) {
            blame(unended(request)).await
        }
    });
    let forwarded = tokio_stream::wrappers::UnboundedReceiverStream::new(forwarded);
    (forwarded.boxed(), None)
}

impl Lp {
    /// The kind of the hops a stream's held events take: `final` where a stream
    /// bypass takes its other events straight to traffic, else `stream`.
    fn held_stream_kind(&self) -> &'static str {
        if self.lookaheads.contains_key("router->traffic:final") {
            "final"
        } else {
            "stream"
        }
    }

    /// Hold one event of the stream from `from` until it is released, and
    /// send it on to traffic; the terminal event ends `request`. An event
    /// whose stamp names its channel went straight to traffic, and passes.
    /// None for one its request keeps until its prefill ends ([`Join`]).
    async fn restamp<G>(
        &self,
        event: Vec<u8>,
        guard: &mut Option<G>,
        from: &str,
        request: Option<u64>,
    ) -> Option<Vec<u8>> {
        let Some((_, text)) = event_stamp(&event, from) else {
            return Some(event);
        };
        if text.contains(" c=") {
            return Some(event);
        }
        // An event that is no clock message is not held.
        let mut turn = match unsent(&text) {
            Some(_) => None,
            None => Some(self.hold(from, stamp(&text).1).await),
        };
        let mut since = f64::NEG_INFINITY;
        let mut requests = self.requests.lock();
        if let Some(at) = request.and_then(|r| requests.get_mut(&r)) {
            match &mut at.join {
                Some(Join::Waiting { early, .. }) => {
                    if terminal(&event) {
                        // This stream's end does not drop them: prefill's does.
                        at.refused = at.loads.iter().filter_map(Weak::upgrade).collect();
                    }
                    early.push(event);
                    return None;
                }
                Some(Join::Ended(arrival)) => since = *arrival,
                None => {}
            }
        }
        drop(requests);
        let out = self.send_event(&event, turn.as_mut(), since);
        if terminal(&event) {
            guard.take();
            if let Some(request) = request {
                self.requests.lock().remove(&request);
            }
        }
        Some(out)
    }

    /// The stamped decode stream `event`, restamped as it goes on to traffic:
    /// sent in `turn`, or for one that is no clock message at its arrival, no
    /// sooner than `since`, plus the lookahead.
    fn send_event(&self, event: &[u8], turn: Option<&mut Turn>, since: f64) -> Vec<u8> {
        let to = format!("router->traffic:{}", self.held_stream_kind());
        let (line, text) = event_stamp(event, &to).expect("a stamped event");
        let mut out = match (unsent(&text), turn) {
            (Some(arrival), _) => {
                let Some(lookahead) = self.lookaheads.get("router->traffic:stream") else {
                    fail("no outbound channel router->traffic:stream");
                };
                format!(": compass a={:?} s=-", arrival.max(since) + lookahead)
            }
            (None, Some(turn)) => {
                let (arrival, seq) = turn.send_after(&to, Some(Job::Event));
                format!(": compass a={arrival:?} s={seq}")
            }
            (None, None) => fail(format!("a stream event is sent on {to} outside its turn")),
        }
        .into_bytes();
        out.extend_from_slice(&event[line..]);
        out
    }

    /// `request`'s prefill stream ended in `turn`: it is at its decode alone,
    /// and the decode events it kept until then ([`Join`]) go on to traffic in
    /// this turn. If they end its stream, it ends, dropping the loads it holds.
    fn prefill_ended(&self, request: Option<u64>, turn: &mut Turn) {
        let mut requests = self.requests.lock();
        let Some((request, at)) = request.and_then(|r| Some((r, requests.get_mut(&r)?))) else {
            return;
        };
        at.leave_prefill();
        let since = turn.arrival;
        let Some(Join::Waiting { early, to }) = at.join.replace(Join::Ended(since)) else {
            return;
        };
        let Some(to) = to else {
            return;
        };
        let ended = early.iter().any(|event| terminal(event));
        for event in &early {
            let _ = to.send(Ok(self.send_event(event, Some(&mut *turn), since).into()));
        }
        if ended {
            let at = requests.remove(&request);
            drop(requests);
            at.expect("the request is here").drop_loads();
        }
    }
}

#[cfg(test)]
mod queue_tests {
    use super::{Job, PrepareSpec, Queue, QueueSpec};

    fn spec(mode: &str, workers: usize, prepare: Option<PrepareSpec>) -> QueueSpec {
        QueueSpec {
            workers,
            request_s: [0.18e-3, 4.78e-9],
            relay_s: [0.18e-3, 14.42e-9],
            chunk_s: 40e-6,
            prepare,
            mode: mode.to_owned(),
            router_s: 1.5e-3,
        }
    }

    #[test]
    fn an_idle_router_adds_no_wait() {
        let mut q = Queue::new(spec(
            "wait",
            32,
            Some(PrepareSpec {
                servers: 32,
                queue: 320,
                s: [0.241e-3, 2.984e-9],
            }),
        ));
        assert_eq!(q.admit(1.0, Job::Request(640_000)), 0.0);
        assert_eq!(q.admit(2.0, Job::Relay(640_000)), 0.0);
        assert_eq!(q.admit(3.0, Job::Event), 0.0);
    }

    #[test]
    fn a_burst_past_the_workers_waits_for_the_first_free_one() {
        let mut q = Queue::new(spec("wait", 2, None));
        let cpu = 0.18e-3 + 4.78e-9 * 1000.0;
        assert_eq!(q.admit(0.0, Job::Request(1000)), 0.0);
        assert_eq!(q.admit(0.0, Job::Request(1000)), 0.0);
        let third = q.admit(0.0, Job::Request(1000));
        assert!((third - cpu).abs() < 1e-15, "{third} vs {cpu}");
        let fourth = q.admit(0.0, Job::Request(1000));
        assert!((fourth - cpu).abs() < 1e-15);
        let fifth = q.admit(0.0, Job::Request(1000));
        assert!((fifth - 2.0 * cpu).abs() < 1e-15);
    }

    #[test]
    fn replace_floors_at_router_s_and_charges_the_cpu_past_it() {
        let mut q = Queue::new(spec("replace", 32, None));
        assert_eq!(q.admit(0.0, Job::Event), 0.0);
        let big = q.admit(0.0, Job::Request(1_000_000));
        let cpu = 0.18e-3 + 4.78e-9 * 1e6;
        assert!((big - (cpu - 1.5e-3)).abs() < 1e-12, "{big}");
    }

    #[test]
    fn the_prepare_queue_bound_counts_overflow_and_serves() {
        let p = PrepareSpec {
            servers: 1,
            queue: 2,
            s: [1.0, 0.0],
        };
        let mut q = Queue::new(spec("wait", 32, Some(p)));
        for _ in 0..4 {
            q.admit(0.0, Job::Request(0));
        }
        assert_eq!(q.overflowed, 1);
        let fifth = q.admit(0.0, Job::Request(0));
        assert!((fifth - 4.0).abs() < 1e-12, "{fifth}");
    }
}

#[cfg(test)]
mod tests {
    use super::{header_to, stamp, Handling, REQUEST};
    use std::cell::RefCell;

    /// A send to a worker that leaves the body unread for 40 wall seconds, as a
    /// frontend holding a request does: reqwest's own client ends it at its
    /// 30 s TCP user timeout, the router LP's goes on waiting.
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    #[tokio::test]
    async fn a_held_send_outlasts_30_wall_seconds() {
        use super::held_sends;
        use std::time::Duration;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
        let held = tokio::spawn(async move {
            let mut accepted = Vec::new();
            loop {
                accepted.push(listener.accept().await.unwrap().0);
            }
        });
        let send = |builder: reqwest::ClientBuilder| {
            let post = builder.build().unwrap().post(&url).body(vec![b'x'; 64 << 20]);
            tokio::time::timeout(Duration::from_secs(40), post.send())
        };
        let (plain, lp) = tokio::join!(
            send(reqwest::Client::builder()),
            send(held_sends(reqwest::Client::builder()))
        );
        eprintln!("reqwest's client: {plain:?}; the router LP's: {lp:?}");
        assert!(matches!(plain, Ok(Err(_))));
        assert!(lp.is_err());
        held.abort();
    }

    /// A request that reaches the router ten minutes after its release, past
    /// twenty of its 30 s warnings, is still taken: no wall time ends the wait.
    #[tokio::test(start_paused = true)]
    async fn a_request_ten_minutes_late_is_still_taken() {
        use super::{Lp, Turn};
        use std::{
            collections::{BTreeMap, HashMap},
            sync::Arc,
            time::Duration,
        };

        let http = "traffic->router:http";
        let lp = Arc::new(Lp::new(HashMap::new(), BTreeMap::new(), None));
        let taken = tokio::spawn({
            let lp = lp.clone();
            async move { lp.taken(http, 0).await }
        });
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert!(!taken.is_finished());
        let held = tokio::spawn(async move { lp.hold(http, 0).await.arrival });
        let turn = Turn {
            arrival: 0.5,
            client: None,
            back: None,
            cancelled: false,
        };
        assert!(taken.await.unwrap().send(turn).is_ok());
        assert_eq!(held.await.unwrap(), 0.5);
    }

    #[test]
    fn a_jittered_stamp_parses_to_its_arrival_and_seq() {
        assert_eq!(stamp("a:7.296000000000001e-06;s:2"), (7.296000000000001e-06, 2));
        assert_eq!(
            stamp("a:7.296000000000001e-06;s:2;j:25673.83784298317"),
            (7.296000000000001e-06, 2)
        );
        assert_eq!(stamp("a=0.5 s=7"), (0.5, 7));
    }

    #[test]
    fn restamped_entry_goes_first_within_32_entries() {
        let placed = Handling {
            stamp: Some("a:2.0;s:1".into()),
            ..Default::default()
        };
        let others: Vec<String> = (0..40).map(|i| format!("k{i}=v")).collect();
        let value = format!("k=v, ,compass=a:1.0;s:0,{}", others.join(","));
        let sent = REQUEST.sync_scope(RefCell::new(placed), || {
            header_to("http://p", "tracestate", &value)
        });
        let sent: Vec<&str> = sent.split(',').collect();
        assert_eq!(sent.len(), 32);
        assert_eq!(sent[..3], ["compass=a:2.0;s:1", "k=v", "k0=v"]);
        assert_eq!(sent[31], "k29=v");
    }

    /// A grant's messages past its time, and a task due among them, are each
    /// a step the router takes on its own and reports with its next request.
    #[tokio::test]
    async fn messages_and_tasks_past_the_grant_are_its_own_steps() {
        use super::{ClockClient, Lp, Timer};
        use serde_json::json;
        use std::{
            collections::{BTreeMap, HashMap},
            sync::{atomic::AtomicBool, Arc},
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
        let http = "traffic->router:http";
        let replies = [
            json!({"kind": "JOINED", "now": 0.0, "seqs": {}}),
            json!({"kind": "GRANT", "G": 0.5, "ceiling": 3.0,
                   "released": {"traffic->router:http": [[0, 0.5], [1, 1.0], [2, 2.0]]}}),
            json!({"kind": "GRANT", "G": "+inf", "released": {}}),
        ];
        let served = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut read = Vec::new();
            for reply in replies {
                let mut body = vec![0; sock.read_u32().await.unwrap() as usize];
                sock.read_exact(&mut body).await.unwrap();
                read.push(String::from_utf8(body).unwrap());
                let body = reply.to_string();
                sock.write_u32(body.len() as u32).await.unwrap();
                sock.write_all(body.as_bytes()).await.unwrap();
            }
            read
        });
        let lp = Arc::new(Lp::new(HashMap::new(), BTreeMap::new(), None));
        lp.timers.lock().push(Timer {
            due: 1.5,
            every: 10.0,
            stopped: Arc::new(AtomicBool::new(false)),
            task: Box::new(|| {}),
        });
        for seq in 0..3 {
            let lp = lp.clone();
            tokio::spawn(async move { drop(lp.hold(http, seq).await) });
        }
        let client = ClockClient::bind(&endpoint, "router").await.unwrap();
        lp.serve(client).await.unwrap();
        let read = served.await.unwrap();
        assert_eq!(read[1], r#"{"kind":"NER","log":[],"t":"+inf","t_daemon":1.5}"#);
        assert_eq!(
            read[2],
            concat!(
                r#"{"ahead":true,"kind":"NER","log":[],"steps":[["NER","+inf",1.0,0],"#,
                r#"["NER","+inf",1.5,0],["NER","+inf",2.0,0]],"t":"+inf","t_daemon":11.5}"#,
            )
        );
    }

    #[test]
    fn a_cancel_s_stamp_names_its_channel_after_its_seq() {
        use super::stamp_channel;
        let named = "a:0.5;s:3;c:traffic->router:cancel";
        assert_eq!(stamp(named), (0.5, 3));
        assert_eq!(stamp_channel(named), Some("traffic->router:cancel"));
        assert_eq!(stamp_channel("a:0.5;s:3;j:12.5"), None);
        assert_eq!(stamp_channel("a:0.5;s:3"), None);
    }

    #[test]
    fn reads_both_stamp_spellings() {
        assert_eq!(stamp("a:0.000244140625;s:17"), (0.000244140625, 17));
        assert_eq!(stamp("a=1e-07 s=3"), (1e-7, 3));
        assert_eq!(stamp("a=inf s=0"), (f64::INFINITY, 0));
    }
}
