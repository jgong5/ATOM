//! The router's stamps for a Compass record (`ATOM_COMPASS_ROUTER_STAMPS=<file>`).
//!
//! Read once at startup ([`start`]); unset, every call here returns at once and the
//! router runs as it does outside a record. Set, each request's stages on the router
//! and each Session message go to the file as lines whose first seven fields are those
//! of a recording ATOM frontend's stamps (`compass/engines/atom/run/grpc_stamps.py`):
//!
//! ```text
//! <t1 ns> <tid> <kind> <t0 ns> <size> <c1 ns> <c0 ns> [key=value ...]
//! ```
//!
//! `t0`/`t1` are CLOCK_MONOTONIC (Python's `time.monotonic_ns`) at the stage's start
//! and end, `c0`/`c1` the stamping thread's CPU clock (`time.thread_time_ns`) there,
//! `-1 -1` for a stage that awaits (tokio may move the task, or run others on its
//! thread) or ended on another thread; `tid` is the kernel thread id. A request's lines
//! carry `req`, the router's number for it (from 1, in the order requests reach the
//! inference handler), and from its prompt's render on also `rid`, the id both legs
//! carry as `external_request_id`. A Session's lines carry `inst` (the instance's base
//! URL), `ses` (the k-th Session the router opened to it) and `msg` (the k-th message
//! the router wrote, or read, on it: Ready is read message 0). Lines are buffered and
//! written every [`FLUSH`] and at shutdown ([`finish`]), in no order across threads.
//!
//! The kinds, each with what its size counts:
//!
//! - `start`, the file opened (a point): `v`, `pid`, `wall_ns` (a wall-clock reading
//!   beside the monotonic one), `ent_every` ([`ENTRIES_ENV`]) and the router's
//!   [`Servers`]: `workers`, `prepare`, `queue`.
//! - `body`, the inference handler entered to the client body read; its bytes. `path`,
//!   `xrid` (the client's `x-request-id`, `-` for none).
//! - `pool`, the parse job submitted to the prepare pool to its result back; `parse`
//!   and `pdbody` on the pool thread, the typed parse and the P/D forwarding body's;
//!   `sent`, the chat body parsed again for a model that reads it as sent. Body bytes.
//! - `render` (the prompt's bytes), `tok` (its tokens) and `prep`, the whole of
//!   `prepare_chat_with` (tokens), which names the request's `rid`.
//! - `pick`, one pool's policy choice (its candidates): `pool`, `policy`, `w`, `branch`,
//!   `mr` (match ratio, -1 for none). `plan`, both picks (prompt tokens): `p`, `d`,
//!   and each pool's `branch` and `mr` (`dbranch`, `dmr` for decode's). `pair`, the
//!   pair after the P rank mapping (a point): `p`, `d`.
//! - `pso`, a leg's structured-output step: `inst`, `leg`, `w`, `rpc` (1: the
//!   PrepareStructuredOutput call ran). `hash`, a leg's prompt hash chain (prompt
//!   tokens): `inst`, `block`, `B` (hash bytes). `sub`, the Session in hand to the
//!   request queued for its writer (prompt tokens): `inst`, `ses`, `seq`, `leg`, `w`.
//! - On a Session's thread: `open`, Ready read (a point); `wr`, each message one run of
//!   the writer encoded (its bytes): `msg`, `type` (`submit`, `abort`), `n`, `seqs`;
//!   `rd`, a message read and routed (its bytes): `msg`, `type` (`ready`, `stream`,
//!   `completions`, `rejected`), `n`, `tok`, `seqs` (`-` for a StreamBatch).
//! - `pcomp`, P's handoff in hand to D's request built on it (its kv_transfer_params
//!   bytes, 0 when D was sent beside P): `inst`, `ses`, `seq`, `msg`, the message that
//!   carried the handoff.
//! - `resp`, the handler entered to the response head returned: `st`. `ent`, one decode
//!   output handled by the response task (its tokens): `inst`, `ses`, `msg`, `type`
//!   (`stream`, `done`), `ev` and `B` (the SSE events and bytes it wrote). `sse`, an
//!   event written outside an `ent` (its bytes). `end`, the response task's start to
//!   `[DONE]` written or the client gone, or for a response that is not a stream the
//!   handler's whole: `ev`, `B`, `status`.

use std::{
    collections::{HashMap, VecDeque},
    fmt::{self, Write as _},
    fs::File,
    io::Write as _,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};

use parking_lot::Mutex;

pub const STAMPS_ENV: &str = "ATOM_COMPASS_ROUTER_STAMPS";

/// Stamp the decode entries (`ent`) of every k-th request only (default 1: all): one
/// line per decode output each request otherwise writes.
pub const ENTRIES_ENV: &str = "ATOM_COMPASS_ROUTER_STAMPS_ENT_EVERY";

/// The stamps' format, in the `start` line.
pub const VERSION: u32 = 1;

/// How often the buffered lines go to the file.
pub const FLUSH: Duration = Duration::from_millis(50);

/// The router's servers, for the `start` line: its tokio worker threads, its prepare
/// pool's threads and that pool's queue capacity.
#[derive(Clone, Copy, Debug, Default)]
pub struct Servers {
    pub workers: usize,
    pub prepare: usize,
    pub queue: usize,
}

/// The stamp file, the lines not yet written to it, and what joins lines up.
struct Stamps {
    pending: Mutex<Vec<u8>>,
    file: Mutex<File>,
    requests: AtomicU64,
    entries_every: u64,
    /// Sessions opened to each instance.
    opened: Mutex<HashMap<String, u64>>,
    sessions: AtomicU64,
    /// The read messages carrying each watched request's outputs, by (Session, seq_id),
    /// in order: the reader adds them, the request takes them.
    messages: Mutex<HashMap<(u64, u64), VecDeque<u64>>>,
}

static STAMPS: OnceLock<Stamps> = OnceLock::new();

/// A request's identity and what its lines share across its tasks.
pub struct Request {
    req: u64,
    /// Its `ent` lines are written (`ENTRIES_ENV`).
    entries: bool,
    rid: Mutex<Option<Arc<str>>>,
    /// Each leg's Session, as submitted.
    legs: Mutex<Vec<Leg>>,
    /// Each pool's policy branch and match ratio.
    picks: Mutex<Vec<(&'static str, &'static str, f64)>>,
    events: AtomicU64,
    bytes: AtomicU64,
    /// A decode output's handling ([`Entry`]) is under way.
    in_entry: std::sync::atomic::AtomicBool,
}

/// A leg's request on a Session.
#[derive(Clone, Debug)]
pub struct Leg {
    pub leg: &'static str,
    pub on: SessionId,
    pub seq: u64,
}

/// A Session's identity in the stamps.
#[derive(Clone, Debug, Default)]
pub struct SessionId {
    /// The instance's base URL.
    pub inst: String,
    /// The k-th Session the router opened to it.
    pub ses: u64,
    /// Unique among the router's Sessions.
    pub sid: u64,
}

tokio::task_local! {
    static REQUEST: Arc<Request>;
}

thread_local! {
    static TID: i64 = unsafe { libc::syscall(libc::SYS_gettid) } as i64;
}

fn clock(id: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // Both clocks exist on every Linux; a failure leaves 0.
    unsafe { libc::clock_gettime(id, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// CLOCK_MONOTONIC in ns, Python's `time.monotonic_ns()`.
pub fn mono_ns() -> u64 {
    clock(libc::CLOCK_MONOTONIC)
}

/// This thread's CPU time in ns, Python's `time.thread_time_ns()`.
pub fn cpu_ns() -> u64 {
    clock(libc::CLOCK_THREAD_CPUTIME_ID)
}

/// Open the stamp file `STAMPS_ENV` names, if it names one; call once at startup, with
/// the router's `servers`. A file that cannot be created ends the process: a record
/// without its stamps would read as one whose router did nothing.
pub fn start(servers: Servers) {
    let Some(path) = std::env::var_os(STAMPS_ENV).filter(|p| !p.is_empty()) else {
        return;
    };
    let every = std::env::var(ENTRIES_ENV).ok().filter(|v| !v.is_empty());
    let every = every.map_or(Some(1), |v| v.parse().ok().filter(|k| *k > 0));
    let Some(every) = every else {
        eprintln!("router stamps: {ENTRIES_ENV} is not a positive integer");
        std::process::exit(1)
    };
    let file = File::create(&path).unwrap_or_else(|e| {
        eprintln!("router stamps: cannot create {path:?}: {e}");
        std::process::exit(1)
    });
    let stamps = STAMPS.get_or_init(|| Stamps::new(file, every));
    stamps.started(servers);
    std::thread::Builder::new()
        .name("compass-stamps".into())
        .spawn(|| loop {
            std::thread::sleep(FLUSH);
            if let Some(stamps) = STAMPS.get() {
                stamps.flush();
            }
        })
        .expect("a thread for the router stamps");
}

/// Write the lines still buffered; at shutdown.
pub fn finish() {
    if let Some(stamps) = STAMPS.get() {
        stamps.flush();
    }
}

/// Whether the router stamps.
#[inline]
pub fn on() -> bool {
    STAMPS.get().is_some()
}

impl Stamps {
    fn new(file: File, entries_every: u64) -> Self {
        Self {
            pending: Mutex::new(Vec::with_capacity(1 << 20)),
            file: Mutex::new(file),
            requests: AtomicU64::new(0),
            entries_every,
            opened: Mutex::default(),
            sessions: AtomicU64::new(0),
            messages: Mutex::default(),
        }
    }

    /// The first line: the format, a wall-clock reading beside the monotonic one, the
    /// entry sampling and the router's `servers`.
    fn started(&self, servers: Servers) {
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let (pid, every) = (std::process::id(), self.entries_every);
        let Servers {
            workers,
            prepare,
            queue,
        } = servers;
        let fields = format_args!(
            "v={VERSION} pid={pid} wall_ns={wall} ent_every={every} workers={workers} \
             prepare={prepare} queue={queue}"
        );
        self.line(Span::now(), "start", 0, fields);
    }

    /// One line, `kind` from `span` to now.
    fn line(&self, span: Span, kind: &str, size: u64, fields: fmt::Arguments) {
        let (t1, tid) = (mono_ns(), TID.with(|t| *t));
        let mut line = String::with_capacity(160);
        let _ = write!(line, "{t1} {tid} {kind} {} {size} ", span.t0);
        match span.c0 {
            Some(c0) if tid == span.tid => {
                let _ = write!(line, "{} {c0}", cpu_ns());
            }
            _ => line.push_str("-1 -1"),
        }
        let at = line.len();
        let _ = write!(line, " {fields}");
        if line.len() == at + 1 {
            line.pop();
        }
        line.push('\n');
        self.pending.lock().extend_from_slice(line.as_bytes());
    }

    /// Write the buffered lines to the file.
    fn flush(&self) {
        let mut file = self.file.lock();
        let lines = std::mem::take(&mut *self.pending.lock());
        if !lines.is_empty() {
            let _ = file.write_all(&lines);
            let _ = file.flush();
        }
    }
}

/// A stage's start, on thread `tid`; `c0` None for a stage that awaits.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub t0: u64,
    pub c0: Option<u64>,
    pub tid: i64,
}

impl Span {
    fn now() -> Self {
        Self {
            t0: mono_ns(),
            c0: Some(cpu_ns()),
            tid: TID.with(|t| *t),
        }
    }

    /// Stamp the stage `kind`, from this start to now.
    pub fn end(self, kind: &str, size: u64, fields: fmt::Arguments) {
        if let Some(stamps) = STAMPS.get() {
            stamps.line(self, kind, size, fields);
        }
    }
}

/// A stage with its own CPU time starting now, when the router stamps.
#[inline]
pub fn begin() -> Option<Span> {
    STAMPS.get().map(|_| Span::now())
}

/// A stage that awaits, starting now: its line has no CPU time.
#[inline]
pub fn begin_wall() -> Option<Span> {
    begin().map(|span| Span { c0: None, ..span })
}

/// Stamp stage `kind` from `span`, when it was begun.
#[inline]
pub fn stage(span: Option<Span>, kind: &str, size: u64, fields: fmt::Arguments) {
    if let Some(span) = span {
        span.end(kind, size, fields);
    }
}

/// A request's identity as fields: `req=<n>` and, once known, `rid=<id>`.
pub struct Ids(pub Option<Arc<Request>>);

impl fmt::Display for Ids {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(request) = &self.0 else {
            return f.write_str("req=-");
        };
        write!(f, "req={}", request.req)?;
        match &*request.rid.lock() {
            Some(rid) => write!(f, " rid={rid}"),
            None => Ok(()),
        }
    }
}

/// The task's request's identity fields.
pub fn ids() -> Ids {
    Ids(current())
}

/// The task's request; None outside one, or when the router does not stamp.
pub fn current() -> Option<Arc<Request>> {
    STAMPS.get()?;
    REQUEST.try_with(Arc::clone).ok()
}

/// `future` as a new request's task, when the router stamps: the next request number.
pub async fn new_request<F: std::future::Future>(future: F) -> F::Output {
    let Some(stamps) = STAMPS.get() else {
        return future.await;
    };
    let req = stamps.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let request = Request {
        req,
        entries: req % stamps.entries_every == 0,
        rid: Mutex::default(),
        legs: Mutex::default(),
        picks: Mutex::default(),
        events: AtomicU64::new(0),
        bytes: AtomicU64::new(0),
        in_entry: Default::default(),
    };
    REQUEST.scope(Arc::new(request), future).await
}

/// `future` as `request`'s task, for work a request spawns.
pub async fn as_request<F: std::future::Future>(
    request: Option<Arc<Request>>,
    future: F,
) -> F::Output {
    match request {
        Some(request) => REQUEST.scope(request, future).await,
        None => future.await,
    }
}

/// The task's request is `rid`: its lines carry it from now on.
pub fn named(rid: &str) {
    if let Some(request) = current() {
        *request.rid.lock() = Some(Arc::from(rid));
    }
}

/// The task's request's policy chose in `pool` by `branch`, at match ratio `ratio`.
pub fn picked(pool: &'static str, branch: &'static str, ratio: Option<f64>) {
    if let Some(request) = current() {
        let ratio = ratio.unwrap_or(-1.0);
        request.picks.lock().push((pool, branch, ratio));
    }
}

/// The branch and match ratio of the task's request's latest pick in `pool`.
pub fn pick_of(pool: &str) -> (&'static str, f64) {
    let Some(request) = current() else {
        return ("-", -1.0);
    };
    let picks = request.picks.lock();
    let latest = picks.iter().rev().find(|(p, ..)| *p == pool);
    latest.map_or(("-", -1.0), |(_, branch, ratio)| (*branch, *ratio))
}

/// The task's request's latest leg `leg`.
pub fn leg(leg: &str) -> Option<Leg> {
    let request = current()?;
    let legs = request.legs.lock();
    legs.iter().rev().find(|l| l.leg == leg).cloned()
}

/// The task's request's `leg` went on Session `on` as `seq`.
pub fn submitted(leg: &'static str, on: &SessionId, seq: u64) {
    if let Some(request) = current() {
        let on = on.clone();
        request.legs.lock().push(Leg { leg, on, seq });
    }
}

/// A Session the router opens to `inst`: its identity.
pub fn session(inst: &str) -> SessionId {
    let Some(stamps) = STAMPS.get() else {
        return SessionId::default();
    };
    let mut opened = stamps.opened.lock();
    let ses = opened.entry(inst.to_owned()).or_insert(0);
    let id = SessionId {
        inst: inst.to_owned(),
        ses: *ses,
        sid: stamps.sessions.fetch_add(1, Ordering::Relaxed),
    };
    *ses += 1;
    id
}

/// Note the read messages that carry request `seq`'s outputs on Session `sid`, from now.
pub fn watch(sid: u64, seq: u64) {
    if let Some(stamps) = STAMPS.get() {
        stamps.messages.lock().insert((sid, seq), VecDeque::new());
    }
}

/// Read message `msg` on Session `sid` carries outputs of the requests `seqs`, an
/// entry or item each.
pub fn carried(sid: u64, seqs: impl IntoIterator<Item = u64>, msg: u64) {
    if let Some(stamps) = STAMPS.get() {
        let mut messages = stamps.messages.lock();
        for seq in seqs {
            if let Some(read) = messages.get_mut(&(sid, seq)) {
                read.push_back(msg);
            }
        }
    }
}

/// The next read message carrying an output of `seq` on Session `sid`, in order.
pub fn next_message(sid: u64, seq: u64) -> Option<u64> {
    let stamps = STAMPS.get()?;
    stamps.messages.lock().get_mut(&(sid, seq))?.pop_front()
}

/// The read message that carried the handoff of `seq` on Session `sid`, which is no
/// longer watched: an `early` handoff is the first message carrying its outputs, as its
/// instance sends it before any token; any other comes with its Completions item, the
/// last one.
pub fn handoff_message(sid: u64, seq: u64, early: bool) -> Option<u64> {
    let stamps = STAMPS.get()?;
    let mut read = stamps.messages.lock().remove(&(sid, seq))?;
    if early {
        read.pop_front()
    } else {
        read.pop_back()
    }
}

/// Request `seq` on Session `sid` is no longer watched.
pub fn unwatch(sid: u64, seq: u64) {
    if let Some(stamps) = STAMPS.get() {
        stamps.messages.lock().remove(&(sid, seq));
    }
}

/// Count an SSE event of `bytes` written for the task's request; one written outside
/// a decode entry's handling ([`Entry`]) is stamped `sse` on its own.
pub fn sse(bytes: usize) {
    let Some(request) = STAMPS.get().and_then(|_| current()) else {
        return;
    };
    request.events.fetch_add(1, Ordering::Relaxed);
    request.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    if !request.in_entry.load(Ordering::Relaxed) {
        let ids = Ids(Some(request));
        stage(begin(), "sse", bytes as u64, format_args!("{ids}"));
    }
}

/// One decode output's handling by the response (detokenize, parsers, SSE encode and
/// write), stamped as `ent` when dropped, for a request whose entries are stamped
/// (`ENTRIES_ENV`): size its tokens, `ev` and `B` the SSE events and bytes it wrote,
/// `msg` the read message that carried it. The events it writes are not stamped `sse`.
pub struct Entry {
    stamped: bool,
    span: Span,
    request: Arc<Request>,
    tokens: usize,
    done: bool,
    from: (u64, u64),
    leg: Option<Leg>,
    msg: Option<u64>,
}

impl Entry {
    /// `tokens` of the task's request's decode: its last output (`done`: its
    /// Completions item) or a StreamBatch entry.
    pub fn start(tokens: usize, done: bool) -> Option<Self> {
        let span = begin()?;
        let request = current()?;
        let leg = (request.legs.lock().iter().rev())
            .find(|l| l.leg == "decode")
            .cloned();
        // Taken in order whether or not it is stamped.
        let msg = leg.as_ref().and_then(|l| next_message(l.on.sid, l.seq));
        request.in_entry.store(true, Ordering::Relaxed);
        let events = request.events.load(Ordering::Relaxed);
        let from = (events, request.bytes.load(Ordering::Relaxed));
        Some(Self {
            stamped: request.entries,
            span,
            request,
            tokens,
            done,
            from,
            leg,
            msg,
        })
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        self.request.in_entry.store(false, Ordering::Relaxed);
        if !self.stamped {
            return;
        }
        let events = self.request.events.load(Ordering::Relaxed) - self.from.0;
        let bytes = self.request.bytes.load(Ordering::Relaxed) - self.from.1;
        let kind = if self.done { "done" } else { "stream" };
        let ids = Ids(Some(self.request.clone()));
        let (inst, ses) = match &self.leg {
            Some(l) => (l.on.inst.as_str(), l.on.ses.to_string()),
            None => ("-", "-".into()),
        };
        let msg = self.msg.map_or("-".into(), |m| m.to_string());
        let fields =
            format_args!("{ids} inst={inst} ses={ses} msg={msg} type={kind} ev={events} B={bytes}");
        self.span.end("ent", self.tokens as u64, fields);
    }
}

/// Stamp the end of the task's request from `span` (a wall span): `ev` and `B` the SSE
/// events and bytes written for it; none of its legs is watched any more.
pub fn end(span: Option<Span>, fields: fmt::Arguments) {
    let (Some(span), Some(request)) = (span, current()) else {
        return;
    };
    let events = request.events.load(Ordering::Relaxed);
    let bytes = request.bytes.load(Ordering::Relaxed);
    let legs = request.legs.lock().clone();
    for leg in legs {
        unwatch(leg.on.sid, leg.seq);
    }
    let ids = Ids(Some(request));
    span.end(
        "end",
        0,
        format_args!("{ids} ev={events} B={bytes} {fields}"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(stamps: &Stamps, path: &std::path::Path) -> Vec<String> {
        stamps.flush();
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn a_line_has_the_intake_fields_then_its_extras() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("router.stamps");
        let stamps = Stamps::new(File::create(&path).unwrap(), 1);
        let servers = Servers {
            workers: 8,
            prepare: 4,
            queue: 64,
        };
        stamps.started(servers);
        let span = Span::now();
        std::thread::sleep(Duration::from_millis(2));
        stamps.line(span, "render", 1234, format_args!("req=7 x=1"));
        stamps.line(Span::now(), "body", 5, format_args!(""));
        let wall = Span {
            c0: None,
            ..Span::now()
        };
        stamps.line(wall, "pool", 0, format_args!("req=8"));
        let lines = lines(&stamps, &path);
        assert_eq!(lines.len(), 4);
        let start: Vec<&str> = lines[0].split(' ').collect();
        assert_eq!((start[2], start[7]), ("start", "v=1"));
        assert!(start[8].starts_with("pid=") && start[9].starts_with("wall_ns="));
        assert_eq!(
            start[10..],
            ["ent_every=1", "workers=8", "prepare=4", "queue=64"]
        );
        let f: Vec<&str> = lines[1].split(' ').collect();
        assert_eq!(f.len(), 9);
        let n = |i: usize| f[i].parse::<u64>().unwrap();
        assert_eq!((f[2], n(4), f[7], f[8]), ("render", 1234, "req=7", "x=1"));
        assert!(n(0) >= n(3) + 2_000_000, "t1 {} t0 {}", n(0), n(3));
        assert!(n(5) >= n(6), "c1 {} c0 {}", n(5), n(6));
        assert_eq!(f[1].parse::<i64>().unwrap(), TID.with(|t| *t));
        assert_eq!(lines[2].split(' ').count(), 7);
        let f: Vec<&str> = lines[3].split(' ').collect();
        assert_eq!(f[5..], ["-1", "-1", "req=8"]);
    }

    #[test]
    fn a_stage_that_moved_threads_has_no_cpu_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("router.stamps");
        let stamps = Arc::new(Stamps::new(File::create(&path).unwrap(), 1));
        let span = Span::now();
        let other = stamps.clone();
        std::thread::spawn(move || other.line(span, "end", 9, format_args!("ok=1")))
            .join()
            .unwrap();
        let lines = lines(&stamps, &path);
        let f: Vec<&str> = lines[0].split(' ').collect();
        let t0 = span.t0.to_string();
        assert_eq!(f[2..], ["end", t0.as_str(), "9", "-1", "-1", "ok=1"]);
        assert_ne!(f[1], span.tid.to_string());
    }

    #[test]
    fn the_clocks_are_pythons() {
        // Python's time.monotonic_ns reads CLOCK_MONOTONIC, thread_time_ns the thread's.
        let (a, b) = (mono_ns(), mono_ns());
        assert!(a > 0 && b >= a);
        let spun = cpu_ns();
        let mut x = 0u64;
        for i in 0..2_000_000u64 {
            x = x.wrapping_add(i * i);
        }
        std::hint::black_box(x);
        assert!(cpu_ns() > spun);
    }

    #[tokio::test]
    async fn without_the_file_nothing_is_stamped_and_no_request_is_numbered() {
        // This test binary never sets STAMPS_ENV.
        assert!(!on() && begin().is_none() && begin_wall().is_none());
        assert!(new_request(async { current() }).await.is_none());
        assert!(Entry::start(1, false).is_none());
        assert_eq!(session("grpc://h:1").ses, 0);
        assert_eq!(session("grpc://h:1").ses, 0);
        watch(0, 1);
        carried(0, [1], 3);
        assert_eq!(next_message(0, 1), None);
        assert_eq!(ids().to_string(), "req=-");
    }
}
