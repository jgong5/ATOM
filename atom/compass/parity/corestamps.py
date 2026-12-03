# SPDX-License-Identifier: MIT
"""calseg7's engine-core stamps (#3720 item 74), each group opt-in, on a real or a simulated run.

The spec is S88's L7 + L10 v2 (``calseg7_stamps_L7L10.v2.txt``, sha 2c747c98), merged with item 71's
head-phase spec (76deefca): item 71's in-flight cap state per head step rides here (``fr_hs``), its
per-task and step-line stamps are `headstamps`. Three groups, each a module-level bool read once at
import; `atom.compass.run.engine` imports this module only when one of them is ``1``, so with all three
unset nothing here is imported, wrapped or run:

- ``ATOM_STAMP_LOOKUP=1`` (A): each Store lookup's submit, start (its backend slot taken), Store RPC and
  answer (the backend's lookup returned: its hit tokens), the scheduler's first sight of the answer, every admission pass while it
  is in flight and the pass that clears it, its issue point; each lease renewal's submit, slot, RPC and
  end, and the fresh hit that skips one (``rn_fresh``).
- ``ATOM_STAMP_LOAD=1`` (B): the early tier load's gate per waiting request, logged when its outcome
  changes (``el_gate``; the silent states too: ``retry_wait`` (folded into the watermark / max_frac skip
  it waits out), ``not_reached`` with the scan's stop, ``beyond_scan`` (walked once a second),
  ``tick_cap``), an ``el_tick`` per tick where something moved (unchanged ticks folded into
  ``el_tick_idle`` once a second: the head can tick every millisecond while nothing is schedulable), its
  parks, submits and prefill hand-offs; each tier load armed (``ld_arm``) and handed to the workers
  (``ld_hand``, with the path that parked it).
- ``ATOM_STAMP_HEAD=1`` (C): each scheduler tick (``tk``: enter / exit and the thread's CPU time;
  idle ticks folded into ``tk_idle`` once a second), each forward launched on the head (``fr_launch``)
  and its completion received (``fr_done``: the hand-back, one copy), each head step's in-flight state
  (``fr_hs``; idle ones folded into ``fr_hs_idle``), each runner call (``fr_call``, ``fr_reply``; calls
  other than forward / process_kvconnector_output / pp_collect_output folded into ``fr_calls`` once a
  second) and the last stage's completion send (``fr_send``).

Only the P side's engine cores (and an engine with no P/D role) stamp; a decode engine core installs
nothing. Every line is ``{"ev", "mono", "tid", ...}``: ``mono`` is ``time.monotonic_ns()``
(CLOCK_MONOTONIC, the clock of the parity step stamps, SAVE_STAMPS and py-spy's ``.mono``), ``tid`` the
thread's native id; ``cpu`` where present is ``time.thread_time_ns()`` of the stamping thread. One file per
process, ``<ATOM_STAMP_DIR or the parity record directory>/stamps.<role>.<pid>.jsonl``, never the server
log; its first line (``ev: hdr``) names the groups, the wall clock once and each replica's install.
Lines are buffered in the process and written by the stamping thread at most every second or 4096
lines, and at exit; no thread is added.

ATOM's own code is unchanged (the atom digest stays): entry / exit points are wrapped on the class at
install, and a stamp inside a function runs in a replica of it installed in its place. A replica carries
the sha256 of the source it copies and is installed only when the class's function still has that
source; otherwise it is refused, named in the header, and its stamps are missing.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import inspect
import itertools
import json
import logging
import os
import threading
import time
import types

logger = logging.getLogger("atom")

LOOKUP_ENV, LOAD_ENV, HEAD_ENV = "ATOM_STAMP_LOOKUP", "ATOM_STAMP_LOAD", "ATOM_STAMP_HEAD"
ENVS = (LOOKUP_ENV, LOAD_ENV, HEAD_ENV)
#: Where the stamp files go; unset, the parity record directory (`parity.ENV`).
DIR_ENV = "ATOM_STAMP_DIR"
_ST_LOOKUP = os.environ.get(LOOKUP_ENV) == "1"
_ST_LOAD = os.environ.get(LOAD_ENV) == "1"
_ST_HEAD = os.environ.get(HEAD_ENV) == "1"
SPEC = "L7L10 v2 2c747c98 + item71 76deefca (item 74)"
#: Buffered lines are written at most this often, or once this many are held.
FLUSH_NS, FLUSH_LINES = 1_000_000_000, 4096
#: Calls of the runner logged one line each; the rest are counted once a second.
KEY_CALLS = frozenset({"forward", "process_kvconnector_output", "pp_collect_output"})

_mono = time.monotonic_ns
_cpu = time.thread_time_ns
_tid = threading.get_native_id


def wanted() -> bool:
    """Whether any group is on (read at import)."""
    return _ST_LOOKUP or _ST_LOAD or _ST_HEAD


class Sink:
    """One process's stamp file: lines appended under a lock, written by the thread that stamps once a
    second or `FLUSH_LINES` lines have gathered, and at exit."""

    def __init__(self, path, header: dict) -> None:
        self.path = path
        self._file = open(path, "w")
        self._lock = threading.Lock()
        self._buf: list = []
        self._last = _mono()
        self._file.write(json.dumps(header, default=str) + "\n")
        self._file.flush()

    def put(self, line: dict) -> None:
        with self._lock:
            self._buf.append(line)
            if len(self._buf) < FLUSH_LINES and line["mono"] - self._last < FLUSH_NS:
                return
            buf, self._buf, self._last = self._buf, [], line["mono"]
            self._write(buf)

    def flush(self) -> None:
        with self._lock:
            buf, self._buf, self._last = self._buf, [], _mono()
            self._write(buf)

    def _write(self, buf: list) -> None:
        if buf and not self._file.closed:
            self._file.write("".join(json.dumps(x, default=str) + "\n" for x in buf))
            self._file.flush()


_SINK: Sink | None = None


def _st(ev: str, **fields) -> None:
    """One stamp line, ``ev`` / ``mono`` / ``tid`` first."""
    sink = _SINK
    if sink is not None:
        line = {"ev": ev, "mono": _mono(), "tid": _tid()}
        line.update(fields)
        sink.put(line)


# -- replicas -------------------------------------------------------------------------------------------

#: Each replica's install outcome, named in the header.
REPLICAS: dict[str, str] = {}


def source_sha(func) -> str:
    """sha256 of `func`'s source as `inspect.getsource` reads it."""
    return hashlib.sha256(inspect.getsource(func).encode()).hexdigest()


def rehome(func, module, name: str):
    """`func`'s code with `module`'s globals, so its body resolves every name as the function it copies
    does; closures, defaults and keyword defaults kept."""
    made = types.FunctionType(
        func.__code__, vars(module), name, func.__defaults__, func.__closure__
    )
    made.__kwdefaults__ = func.__kwdefaults__
    made.__doc__, made.__qualname__ = func.__doc__, name
    return made


def install_replica(cls, name: str, pin: str, make, module, label: str) -> bool:
    """`make()`'s function, re-homed into `module`, in place of ``cls.<name>`` when that function's source
    has the sha `pin`; else nothing is installed and `REPLICAS` says why."""
    original = cls.__dict__.get(name)
    if original is None:
        REPLICAS[label] = "refused: no such function"
        return False
    got = source_sha(original)
    if got != pin:
        REPLICAS[label] = f"refused: source sha {got[:12]} is not {pin[:12]}"
        logger.warning("[STAMPS] %s not installed: %s", label, REPLICAS[label])
        return False
    setattr(cls, name, rehome(make(), module, name))
    REPLICAS[label] = "ok"
    return True


def wrap(cls, name: str, make) -> None:
    """The function ``cls.<name>`` resolves to replaced, on the class of `cls`'s MRO that defines it, by
    ``make(original)``."""
    owner = next(k for k in cls.__mro__ if name in vars(k))
    original = vars(owner)[name]
    setattr(owner, name, functools.update_wrapper(make(original), original))


# Source sha256 of the functions the replicas copy (ATOM 62151ee11, atom digest 66015dd7).
PIN_QUERY = "7bad54ac2f05cd6c41bf1854f679e82562e072c565de43615e901aa75a1228eb"
PIN_RENEW = "7484d273d55144fc5c0d262e2ebc90da5ec503079defb81f67d547406ab9c0b5"
PIN_RENEW_KEYS = "f5c67831303e282ad1104aa464b38b0790c073911a492efbdce5f1b9f21ebac4"
PIN_ENSURE_PIN = "c9dde1de1717c39a1ee90b61c87a1490e961f702cf16034091c984f7116e0f39"
PIN_CALL_FUNC = "5598081ce1b08fd88ed5cae86f61b6dfba7bb1466c2b5a09bbfe2438ec055cb0"

# -- state shared by the groups -------------------------------------------------------------------------

_T = threading.local()  # .path: the lookup path; .ctx: (kind, sid) of the Store RPC; .rpc: an RPC's depth
_TICK = [0]  # the scheduler's current tick
_SUBMIT_AT: dict = {}  # sid -> lk_submit mono
_SEEN: dict = {}  # sids whose answer was seen
_PASSES: dict = {}  # sid -> admission passes while in flight
_KEYS_SID: dict = {}  # id(keys) -> sid, for an asynchronous renewal
_ARMED: dict = {}  # sid -> tier tokens last armed
_EARLY: set = set()  # sids an early load parked
_DETACHED: set = set()  # sids whose lookup was detached
_GATE: dict = {}  # seq id -> last early-load gate outcome
_TK = {"loads": 0, "el": 0, "idle": 0, "idle_at": 0}
_HEAD = {"core": None, "frame": 0, "launch": 0, "done": 0, "sent": 0, "steps": 0, "if0": 0, "l0": 0, "in": False}
_FOLD = {"hs_n": 0, "hs_ns": 0, "hs_at": 0, "calls": {}, "calls_at": 0}
_BOUND = 1 << 16


def _bounded(d: dict) -> None:
    while len(d) > _BOUND:
        d.pop(next(iter(d)))


def _path() -> str:
    return getattr(_T, "path", None) or "other"


class _Path:
    """The lookup path for calls made inside, restored after."""

    __slots__ = ("path", "before")

    def __init__(self, path: str) -> None:
        self.path = path

    def __enter__(self):
        self.before = getattr(_T, "path", None)
        _T.path = self.path

    def __exit__(self, *exc):
        _T.path = self.before


def _ntokens(seq) -> int | None:
    if isinstance(seq, (list, tuple)):
        return len(seq)
    n = getattr(seq, "num_prompt_tokens", None)
    return int(n) if n is not None else None


# -- group A: lookups and renewals ----------------------------------------------------------------------


def _lk_start(lookup, sid) -> None:
    """In the `_query` replica, once the backend slot is taken."""
    now = _mono()
    sub = _SUBMIT_AT.get(sid)
    _T.ctx = ("lk", sid)
    _st("lk_start", sid=sid, wait_ns=None if sub is None else now - sub, cpu=_cpu())


def _rn_slot(sid) -> None:
    """In the renewal replicas, once the backend slot is taken."""
    _T.ctx = ("rn", sid)
    _st("rn_slot", sid=sid, cpu=_cpu())


def _rn_fresh(sid, looked_up_at, now) -> None:
    """In the `_ensure_lookup_pin` replica, at the return that keeps a fresh hit."""
    _st("rn_fresh", sid=sid, age_ns=int((now - looked_up_at) * 1e9))


def _make_query(lk_start):
    def _query(self, seq, sid):
        with self.backend_slot.take():
            lk_start(self, sid)  # STAMP
            with self.lock:
                self.asked_at[sid] = time.monotonic()
                self.asked_at.move_to_end(sid)
                while len(self.asked_at) > 2 * self.capacity:
                    self.asked_at.popitem(last=False)
            return self.backend.lookup(seq, lookup_id=sid)

    return _query


def _make_renew(rn_slot):
    def _renew(self, seq, start, end):
        with self.backend_slot.take(renewal=True):
            rn_slot(str(seq.id))  # STAMP
            return self.backend.renew(seq, start, end)

    return _renew


def _make_renew_keys(rn_slot, keys_sid):
    def _renew_keys(self, keys):
        with self.backend_slot.take(renewal=True):
            rn_slot(keys_sid.pop(id(keys), None))  # STAMP
            return self.backend.renew_keys(keys)

    return _renew_keys


def _make_ensure_pin(rn_fresh):
    def _ensure_lookup_pin(
        self, seq: Any, sid: str, spec: LoadSpec
    ) -> bool | LookupPinStatus:
        """Renew the read leases of what a load reads; the load always goes ahead.

        The base trusts a hit it still holds from this request's lookup, a
        live pin for LMCache. A Store lookup holds its chunks only for its
        read lease, which a request waiting for KV blocks outlives, so for a
        hit older than ``_LOOKUP_REUSE_S``, or one answered from the memo, the
        chunks the load reads, ``[hbm, transfer_end)`` of every rank, are asked
        for again: that renews their leases right before the get.

        The answer does not decide the load. The engine parked the request
        when it admitted it, before this dispatch, and only the load's report
        wakes it: a load dropped here would leave it parked for good, holding
        its KV blocks and a ``max_num_seqs`` slot. A prefix evicted meanwhile
        fails the worker's all-or-nothing get instead, and the request prefills
        once that failure reports (``load_failed``).
        """
        looked_up_at = self._looked_up_at.get(sid)
        pending = self._lookup_results.get(sid)
        if (
            pending is not None
            and pending[0] is seq
            and looked_up_at is not None
            and (now_ := clock.now(time.monotonic)) - looked_up_at <= _LOOKUP_REUSE_S  # STAMP
        ):
            rn_fresh(sid, looked_up_at, now_)  # STAMP
            return True
        start = int(spec.hbm_cached_tokens)
        end = int(
            spec.lmcache_cached_tokens
            if spec.transfer_end_tokens is None
            else spec.transfer_end_tokens
        )
        return self._renew_before_load(seq, sid, start, end)

    return _ensure_lookup_pin


#: The original condition line the `_ensure_lookup_pin` replica replaces (it names the clock's reading
#: so the stamp gives the age ATOM compared); the replica test puts it back.
ENSURE_PIN_REPLACED = (
    "            and clock.now(time.monotonic) - looked_up_at <= _LOOKUP_REUSE_S\n"
)


def _install_lookup() -> None:
    from atom.kv_transfer.offload import chunked_scheduler as cs
    from atom.kv_transfer.offload.mooncake_store import async_lookup as al
    from atom.kv_transfer.offload.mooncake_store import scheduler as ms

    A = al.AsyncStoreLookup
    install_replica(A, "_query", PIN_QUERY, lambda: _make_query(_lk_start), al, "AsyncStoreLookup._query")
    install_replica(A, "_renew", PIN_RENEW, lambda: _make_renew(_rn_slot), al, "AsyncStoreLookup._renew")
    install_replica(
        A, "_renew_keys", PIN_RENEW_KEYS, lambda: _make_renew_keys(_rn_slot, _KEYS_SID), al,
        "AsyncStoreLookup._renew_keys",
    )
    install_replica(
        ms.MooncakeStoreOffloadScheduler, "_ensure_lookup_pin", PIN_ENSURE_PIN,
        lambda: _make_ensure_pin(_rn_fresh), ms, "MooncakeStoreOffloadScheduler._ensure_lookup_pin",
    )

    def submit(orig):
        def submit(self, seq, sid, *args, **kwargs):
            ok = orig(self, seq, sid, *args, **kwargs)
            if ok:
                _SUBMIT_AT[sid] = _mono()
                _bounded(_SUBMIT_AT)
                _SEEN.pop(sid, None)
                _T.submitted = getattr(_T, "submitted", 0) + 1
                q = getattr(self.executor, "_queued", None)
                _st("lk_submit", sid=sid, tokens=_ntokens(seq), q=q, path=_path(), tick=_TICK[0])
            return ok

        return submit

    wrap(A, "submit", submit)

    def seen(which):
        def make(orig):
            def polled(self, sid):
                got = orig(self, sid)
                if sid not in _SEEN:
                    f = self.pending.get(sid)
                    if f is not None and f.done():
                        _SEEN[sid] = True
                        _bounded(_SEEN)
                        _st("lk_seen", sid=sid, which=which, tick=_TICK[0])
                return got

            return polled

        return make

    for which in ("is_pending", "answered", "poll"):
        wrap(A, which, seen(which))

    def lookup(orig):
        def lookup(self, seq, lookup_id=None):
            sid = lookup_id or str(seq.id)
            f = self.pending.get(sid)
            admission = _path() == "admission"
            before = getattr(_T, "submitted", 0)
            got = orig(self, seq, lookup_id)
            if sid not in _SEEN and f is not None and f.done():
                _SEEN[sid] = True
                _bounded(_SEEN)
                _st("lk_seen", sid=sid, which="lookup", tick=_TICK[0])
            if admission:
                new = getattr(_T, "submitted", 0) > before
                _st("lk_issue", sid=sid, path="admission", lookup_id=sid, new=new, hit=got)
            return got

        return lookup

    wrap(A, "lookup", lookup)

    def renew(orig):
        def renew(self, seq, start, end):
            sid = str(seq.id)
            skipped = self._renewing
            if not skipped:
                _st("rn_submit", sid=sid, start=int(start), end=int(end), how="sync")
            t0 = _mono()
            held = orig(self, seq, start, end)
            wait = _mono() - t0
            if skipped:
                outcome = "skipped"
            elif held == 0 and wait >= 0.999e9 * al.RENEW_TIMEOUT_S:
                outcome = "timeout"
            else:
                outcome = "ok"
            _st("rn_end", sid=sid, outcome=outcome, held=held, wait_ns=wait, cpu=_cpu())
            return held

        return renew

    wrap(A, "renew", renew)

    def renew_async(orig):
        def renew_async(self, sid, ident, make_keys):
            before = self._renewals.get(sid)

            def keyed():
                keys = make_keys()
                _KEYS_SID[id(keys)] = sid
                _bounded(_KEYS_SID)
                return keys

            got = orig(self, sid, ident, keyed)
            after = self._renewals.get(sid)
            if after is not None and after is not before:
                _st("rn_submit", sid=sid, how="async")
            if got != "pending":
                ticket = after or before
                wait = None if ticket is None else int((time.monotonic() - ticket[2]) * 1e9)
                _st("rn_end", sid=sid, outcome=got, wait_ns=wait, cpu=_cpu())
            return got

        return renew_async

    wrap(A, "renew_async", renew_async)

    def lookup_store(orig):  # the backend's lookup: the context its Store RPC is stamped under
        def lookup(self, seq, lookup_id=None):
            before = getattr(_T, "ctx", None)
            _T.ctx = ("lk", lookup_id)
            try:
                got = orig(self, seq, lookup_id)
            finally:
                _T.ctx = before
            _st("lk_answer", sid=lookup_id, hit=got, cpu=_cpu())
            return got

        return lookup

    wrap(ms._StoreLookup, "lookup", lookup_store)

    def rpc(kind_of):
        def make(orig):
            def call(self, *args):
                depth = getattr(_T, "rpc", 0)
                if depth:
                    return orig(self, *args)
                kind, sid = getattr(_T, "ctx", None) or ("lk", None)
                keys = args[-1]
                _st(f"{kind}_rpc0", sid=sid, keys=len(keys), via=kind_of, cpu=_cpu())
                _T.rpc = 1
                try:
                    got = orig(self, *args)
                finally:
                    _T.rpc = 0
                if kind_of == "ask":
                    present = None if got is None else sum(1 for c in got if c == 1)
                else:
                    present = sum(1 for a in got if a is not None)
                _st(f"{kind}_rpc1", sid=sid, present=present, asked=len(keys), cpu=_cpu())
                return got

            return call

        return make

    wrap(ms._StoreLookup, "_ask", rpc("ask"))
    wrap(ms._StoreLookup, "_exists_on", rpc("exists_on"))

    def lookup_pending(orig):
        def lookup_pending(self, seq):
            got = orig(self, seq)
            sid = str(seq.id)
            if got:
                n = _PASSES[sid] = _PASSES.get(sid, 0) + 1
                first = self._lookup_defer_since.get(sid)
                age = None if first is None else int((cs.clock.now(time.monotonic) - first) * 1e9)
                _st("lk_pass", sid=sid, n=n, age_ns=age, tick=_TICK[0])
            elif sid in _PASSES:
                why = "expired" if sid in self._lookup_defer_since else "answered"
                _st("lk_clear", sid=sid, passes=_PASSES.pop(sid), why=why, tick=_TICK[0])
            return got

        return lookup_pending

    wrap(ms.MooncakeStoreOffloadScheduler, "lookup_pending", lookup_pending)

    def detach(orig):
        def detach_lookup(self, seq, num_hbm_tokens):
            before = getattr(_T, "submitted", 0)
            with _Path("detached"):
                got = orig(self, seq, num_hbm_tokens)
            sid = str(seq.id)
            if got:
                _DETACHED.add(sid)
                if len(_DETACHED) > _BOUND:
                    _DETACHED.clear()
            new = getattr(_T, "submitted", 0) > before
            _st("lk_issue", sid=sid, path="detached", lookup_id=sid, new=new, ok=got)
            return got

        return detach_lookup

    wrap(ms.MooncakeStoreOffloadScheduler, "detach_lookup", detach)


# -- group B: early loads and the load hand-off ---------------------------------------------------------

#: Early-load outcomes after which the scan stops (the loop's ``break``).
_STOPS = ("seq_slots", "pool_full")


def _free_blocks(bm) -> int | None:
    try:
        return int(bm.kv.num_usable_blocks) - int(bm.kv.num_used)
    except Exception:  # noqa: BLE001 - a stamp never fails the tick
        return None


#: An early-load candidate skipped for one of these is retried after `_EARLY_LOAD_RETRY_TICKS`; its
#: retry_wait ticks in between are folded into that reason (else it would flip every 9 ticks).
_LIMITS = ("watermark", "max_frac")
_LIMIT: dict = {}  # seq id -> its last limit skip
_EL = {"out": None, "stop": None, "len": -1, "first": None, "beyond_at": 0, "idle": 0, "idle_at": 0,
       "counts": None, "prune_at": 0}


def _family(i, got: str) -> str:
    if got in _LIMITS:
        _LIMIT[i] = got
        return got
    if got == "retry_wait":
        return _LIMIT.get(i, got)
    return got


def _fold_tick(tick, now) -> None:
    _EL["idle"] += 1
    if now - _EL["idle_at"] >= FLUSH_NS:
        _st("el_tick_idle", n=_EL["idle"], tick=tick)
        _EL["idle"], _EL["idle_at"] = 0, now


def _gate(sched, state, outcome: dict, stop, parked: int) -> None:
    """The tick's early-load outcome per waiting request, logged where it changed (``el_gate``), and an
    ``el_tick``. ATOM's head can run this every millisecond while nothing is schedulable, so a tick whose
    recorded outcomes, stop, waiting length and head are the previous tick's is folded (``el_tick_idle``,
    once a second); the requests past the scan are walked at most once a second."""
    from atom.model_engine.scheduler import Scheduler

    now = _mono()
    waiting = sched.waiting
    first = waiting[0].id if waiting else None
    full = now - _EL["beyond_at"] >= FLUSH_NS
    tick = state.tick
    if (not parked and not full and stop == _EL["stop"] and len(waiting) == _EL["len"]
            and first == _EL["first"] and outcome == _EL["out"]):
        _fold_tick(tick, now)
        return
    _EL.update(out=dict(outcome), stop=stop, len=len(waiting), first=first)
    scan, per_tick = Scheduler._EARLY_LOAD_SCAN, Scheduler._EARLY_LOAD_PER_TICK
    seqs = list(itertools.islice(waiting, 0, None if full else scan))
    if full:
        _EL["beyond_at"] = now
    head = seqs[:scan]
    # Where the scan stopped: the request whose outcome broke the loop, or the last park at the per-tick cap.
    cut = len(head) - 1
    for k, seq in enumerate(head):
        got = outcome.get(seq.id)
        if (stop is not None and got in (stop, "refused")) or (parked >= per_tick and got == "park"):
            cut = k
            if stop is not None:
                break
    bm = sched.block_manager
    held = state.held_blocks()
    free = _free_blocks(bm)
    counts: dict = {}
    moved = 0
    for k, seq in enumerate(seqs):
        i = seq.id
        got = outcome.get(i)
        if got is None:
            if k >= scan:
                got = "beyond_scan"
            elif k > cut:
                got = f"not_reached:{stop}" if stop is not None else "tick_cap"
            elif seq.status.name != "WAITING":
                got = "not_waiting"
            elif i in state.settled:
                got = "settled"
            elif (r := state.retry_at.get(i)) is not None and tick < r:
                got = "retry_wait"
            else:
                got = "unschedulable"
        if k < scan:
            counts[got] = counts.get(got, 0) + 1
        fam = _family(i, got)
        if _GATE.get(i) != fam:
            _GATE[i] = fam
            try:
                want = int(bm.num_pool_blocks(len(seq)))
            except Exception:  # noqa: BLE001
                want = None
            _st("el_gate", sid=str(i), tick=tick, reason=fam, want=want, held=held, free=free)
            _TK["el"] += 1
            moved += 1
    beyond = max(0, len(waiting) - scan)
    if beyond:
        counts["beyond_scan"] = beyond
    if full and now - _EL["prune_at"] >= 10 * FLUSH_NS:
        alive = {seq.id for seq in seqs}
        for d in (_GATE, _LIMIT):
            for i in [i for i in d if i not in alive]:
                del d[i]
        _EL["prune_at"] = now
    if moved or parked or counts != _EL["counts"]:
        _EL["counts"] = counts
        _st(
            "el_tick", tick=tick, n=len(head), waiting=len(waiting), counts=counts, held=held,
            parked=parked, entries=len(state.entries), running=len(sched.running), free=free,
        )
    else:
        _fold_tick(tick, now)


def _install_load() -> None:
    from atom.kv_transfer.offload.mooncake_store import scheduler as ms
    from atom.model_engine import early_load as el
    from atom.model_engine.scheduler import Scheduler

    def tier_prefixes(orig):
        def _early_load_tier_prefixes(self):
            state = self._early_load
            tick = state.tick
            ctx = _T.el = {"outcome": {}, "stop": None}
            try:
                parked = orig(self)
            finally:
                _T.el = None
            if state.tick != tick and (ctx["outcome"] or self.waiting):
                _gate(self, state, ctx["outcome"], ctx["stop"], parked)
            return parked

        return _early_load_tier_prefixes

    wrap(Scheduler, "_early_load_tier_prefixes", tier_prefixes)

    def skip(orig):
        def skip(self, seq_id, reason):
            ctx = getattr(_T, "el", None)
            if ctx is not None:
                ctx["outcome"][seq_id] = reason
                if reason in _STOPS:
                    ctx["stop"] = reason
            return orig(self, seq_id, reason)

        return skip

    wrap(el.EarlyLoadState, "skip", skip)

    def admit(orig):
        def _early_load_admit(self, seq, hbm_probe, needs_remote_load):
            _T.el_submitted = None
            got = orig(self, seq, hbm_probe, needs_remote_load)
            # True "whether the request parked or was taken back": parked only where its load was submitted.
            parked = got and getattr(_T, "el_submitted", None) == seq.id
            ctx = getattr(_T, "el", None)
            outcome = "park" if parked else ("taken_back" if got else ("state_hold" if got is None else "refused"))
            if ctx is not None:
                ctx["outcome"][seq.id] = outcome
                if got is False:
                    ctx["stop"] = "refused"
            if parked:
                sid = str(seq.id)
                _EARLY.add(sid)
                if len(_EARLY) > _BOUND:
                    _EARLY.clear()
                _st(
                    "el_park", sid=sid, blocks=len(seq.block_table),
                    held=self._early_load.held_blocks(), tick=self._early_load.tick,
                )
            return got

        return _early_load_admit

    wrap(Scheduler, "_early_load_admit", admit)

    def submitted(orig):
        def note_submitted(self, seq):
            orig(self, seq)
            _T.el_submitted = seq.id
            _st("el_submit", sid=str(seq.id), blocks=len(seq.block_table), held=self.held_blocks())

        return note_submitted

    wrap(el.EarlyLoadState, "note_submitted", submitted)

    def prefill(orig):
        def note_prefill(self, seq_id):
            entry = self.entries.get(seq_id)
            orig(self, seq_id)
            if entry is not None:
                _st("el_prefill", sid=str(seq_id), wait_ns=int((time.monotonic() - entry[1]) * 1e9))

        return note_prefill

    wrap(el.EarlyLoadState, "note_prefill", prefill)

    def build_load(orig):
        def _build_load_request(self, seq, ls, load_operation, transfer_end):
            got = orig(self, seq, ls, load_operation, transfer_end)
            sid = str(seq.id)
            path = "early_park" if sid in _EARLY else ("detach" if sid in _DETACHED else "phase2_park")
            _EARLY.discard(sid)
            start = int(getattr(seq, "offload_load_start_tokens", 0) or 0)
            _st(
                "ld_hand", sid=sid, start=start, end=int(transfer_end),
                tokens=int(transfer_end) - start, tick=_TICK[0], path=path,
            )
            _TK["loads"] += 1
            return got

        return _build_load_request

    wrap(ms.MooncakeStoreOffloadScheduler, "_build_load_request", build_load)


def _install_matched(load: bool, lookup: bool) -> None:
    """`get_num_new_matched_tokens`: the admission path for group A's lookups, ``ld_arm`` for group B."""
    from atom.kv_transfer.offload.mooncake_store import scheduler as ms

    def matched(orig):
        def get_num_new_matched_tokens(self, seq):
            with _Path("admission"):
                got = orig(self, seq)
            if load and got and got[0]:
                sid = str(seq.id)
                tokens = int(got[0])
                if _ARMED.get(sid) != tokens:
                    _ARMED[sid] = tokens
                    _bounded(_ARMED)
                    _st(
                        "ld_arm", sid=sid, hbm_cached=int(getattr(seq, "num_cached_tokens", 0) or 0),
                        tier_cached=tokens, load_async=bool(got[1]), tick=_TICK[0],
                    )
            return got

        return get_num_new_matched_tokens

    wrap(ms.MooncakeStoreOffloadScheduler, "get_num_new_matched_tokens", matched)
    if lookup:
        def prefetch(orig):
            def prefetch_lookups(self, seqs):
                with _Path("prefetch"):
                    return orig(self, seqs)

            return prefetch_lookups

        wrap(ms.MooncakeStoreOffloadScheduler, "prefetch_lookups", prefetch)

        def offer(orig):
            def offer_lookups(self, seqs):
                with _Path("offer"):
                    return orig(self, seqs)

            return offer_lookups

        wrap(ms.MooncakeStoreOffloadScheduler, "offer_lookups", offer)


# -- group C: ticks, frames and runner calls ------------------------------------------------------------


def _fold_calls(now: int) -> None:
    calls = _FOLD["calls"]
    if calls and now - _FOLD["calls_at"] >= FLUSH_NS:
        _FOLD["calls"], _FOLD["calls_at"] = {}, now
        _st("fr_calls", calls=calls)


def _fr_call(func_name, t0, t1) -> int | None:
    """In the `call_func` replica, once the call is enqueued: its frame, or None when it is folded."""
    if func_name == "forward":
        _HEAD["frame"] += 1
    if func_name in KEY_CALLS:
        frame = _HEAD["frame"]
        _st("fr_call", frame=frame, func=func_name, enq=[t0, t1], head=_HEAD["in"])
        return frame
    calls = _FOLD["calls"]
    calls[func_name] = calls.get(func_name, 0) + 1
    _fold_calls(t1)
    return None


def _fr_reply(func_name, frame, t1) -> None:
    """In the `call_func` replica, once the reply came back."""
    if frame is not None:
        now = _mono()
        _st("fr_reply", frame=frame, func=func_name, wait_ns=now - t1)


def _make_call_func(fr_call, fr_reply, mono):
    def call_func(self, func_name: str, *args, wait_out: bool = False):
        """Standard RPC call for non-KV operations."""
        logger.debug(f"{self.label}: call_func {func_name} {args}")
        args = self._block_table_encoder.encode_rpc(func_name, args)
        msg = (func_name, *args)
        t0_ = mono()  # STAMP
        self.rpc_broadcast_mq.enqueue(msg)
        t1_ = mono()  # STAMP
        frame_ = fr_call(func_name, t0_, t1_)  # STAMP
        if wait_out:
            ret = self.outputs_queue.get()
            fr_reply(func_name, frame_, t1_)  # STAMP
            if isinstance(ret, SystemExit):
                raise ret
            return clock.charge(ret)

    return call_func


def _install_head() -> None:
    from atom.distributed import pp_transport as pt
    from atom.model_engine import async_proc as ap
    from atom.model_engine import pp_engine_core as pe
    from atom.model_engine.scheduler import Scheduler

    install_replica(
        ap.AsyncIOProcManager, "call_func", PIN_CALL_FUNC,
        lambda: _make_call_func(_fr_call, _fr_reply, _mono), ap, "AsyncIOProcManager.call_func",
    )

    def head_step(orig):
        def _pp_head_step(self):
            _HEAD["core"], _HEAD["in"] = self, True
            _HEAD["if0"], _HEAD["l0"] = len(self._in_flight), _HEAD["launch"]
            try:
                return orig(self)
            finally:
                _HEAD["in"] = False

        return _pp_head_step

    wrap(pe.PPEngineCoreProc, "_pp_head_step", head_step)

    def collect(orig):
        def _collect_pp_completions(self, poll_ms):
            if not _HEAD["in"]:
                return orig(self, poll_ms)
            before = len(self._in_flight)
            t0 = _mono()
            try:
                return orig(self, poll_ms)
            finally:
                t1 = _mono()
                retired = before - len(self._in_flight)
                launched = _HEAD["launch"] - _HEAD["l0"]
                cap = self.pp_max_inflight
                if launched or retired:
                    _HEAD["steps"] += 1
                    _st(
                        "fr_hs", step=_HEAD["steps"], in_flight0=_HEAD["if0"], launched=launched,
                        in_flight=before, cap=cap, on_cap=before >= cap, wait=[t0, t1],
                        poll_ms=poll_ms, retired=retired,
                    )
                else:
                    _FOLD["hs_n"] += 1
                    _FOLD["hs_ns"] += t1 - t0
                    if t1 - _FOLD["hs_at"] >= FLUSH_NS:
                        _st("fr_hs_idle", n=_FOLD["hs_n"], wait_ns=_FOLD["hs_ns"])
                        _FOLD.update(hs_n=0, hs_ns=0, hs_at=t1)

        return _collect_pp_completions

    wrap(pe.PPEngineCoreProc, "_collect_pp_completions", collect)

    def inflight(orig):
        def mark_pp_inflight(self, batch):
            orig(self, batch)
            core = _HEAD["core"]
            if _HEAD["in"] and core is not None:
                _HEAD["launch"] += 1
                _st(
                    "fr_launch", frame=_HEAD["launch"], in_flight=len(core._in_flight) + 1,
                    cap=core.pp_max_inflight, tick=self._schedule_tick, reqs=len(batch.req_ids),
                )

        return mark_pp_inflight

    wrap(Scheduler, "mark_pp_inflight", inflight)

    def recv(orig):
        def recv_completion(self, *args, **kwargs):
            t0 = _mono()
            got = orig(self, *args, **kwargs)
            if got is not None:
                _HEAD["done"] += 1
                core = _HEAD["core"]
                _st(
                    "fr_done", frame=_HEAD["done"], n=len(got[0]),
                    in_flight=None if core is None else len(core._in_flight), wait_ns=_mono() - t0,
                )
            return got

        return recv_completion

    wrap(pt.PPStageTransport, "recv_completion", recv)

    def send(orig):
        def send_completion(self, req_ids, *args, **kwargs):
            t0 = _mono()
            got = orig(self, req_ids, *args, **kwargs)
            _HEAD["sent"] += 1
            _st("fr_send", frame=_HEAD["sent"], n=len(req_ids), t=[t0, _mono()])
            return got

        return send_completion

    wrap(pt.PPStageTransport, "send_completion", send)


def _install_tick(head: bool) -> None:
    """`Scheduler.schedule`: the tick every group reads; ``tk`` / ``tk_idle`` lines for group C."""
    from atom.model_engine.scheduler import Scheduler

    def schedule(orig):
        def schedule(self):
            _TICK[0] = self._schedule_tick + 1
            if not head:
                return orig(self)
            _TK["loads"] = _TK["el"] = 0
            run0, wait0 = len(self.running), len(self.waiting)
            m0, c0 = _mono(), _cpu()
            got = orig(self)
            m1, c1 = _mono(), _cpu()
            batch = got[0] if got else None
            if batch is None or not batch.req_ids:
                _TK["idle"] += 1
                if m1 - _TK["idle_at"] >= FLUSH_NS:
                    _st("tk_idle", n=_TK["idle"], tick=self._schedule_tick)
                    _TK["idle"], _TK["idle_at"] = 0, m1
                return got
            _st(
                "tk", tick=self._schedule_tick, t=[m0, m1], cpu=[c0, c1], reqs=len(batch.req_ids),
                tokens=getattr(batch, "total_tokens_num", None),
                prefill=getattr(batch, "total_seqs_num_prefill", None),
                running=[run0, len(self.running)], waiting=[wait0, len(self.waiting)],
                loads=_TK["loads"], el=_TK["el"],
            )
            return got

        return schedule

    wrap(Scheduler, "schedule", schedule)


# -- install --------------------------------------------------------------------------------------------

_INSTALLED = False


def _role(config) -> str | None:
    """``P`` / ``D`` by the engine's P/D role, ``X`` for no role, None where it cannot be read."""
    try:
        from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role

        role = disaggregated_kv_role(config)
    except Exception:  # noqa: BLE001
        role = None
    if role is None:  # a simulated deployment's connector names its side itself
        try:
            from atom.compass.run import _pd_side

            return _pd_side(config) or "X"
        except Exception:  # noqa: BLE001
            return None
    return {"kv_producer": "P", "kv_consumer": "D"}.get(role, str(role))


def install(config) -> bool:
    """Install the groups the environment names, in this engine-core process: before the engine is
    built (`atom.compass.run.engine`). A decode engine core installs nothing. Returns whether it did."""
    global _SINK, _INSTALLED
    if _INSTALLED or not wanted():
        return False
    side = _role(config)
    if side == "D":
        return False
    from atom.compass import parity

    directory = os.environ.get(DIR_ENV) or os.environ.get(parity.ENV)
    if not directory:
        logger.warning("[STAMPS] %s / %s unset: no stamp file, nothing installed", DIR_ENV, parity.ENV)
        return False
    pc = getattr(config, "parallel_config", None)
    pp = getattr(pc, "pipeline_parallel_rank", 0) or 0
    dp = getattr(pc, "data_parallel_rank", 0) or 0
    role = f"{side or 'X'}pp{pp}dp{dp}"
    os.makedirs(directory, exist_ok=True)
    groups = {"lookup": _ST_LOOKUP, "load": _ST_LOAD, "head": _ST_HEAD}
    if _ST_LOOKUP:
        _install_lookup()
    if _ST_LOAD:
        _install_load()
    if _ST_LOOKUP or _ST_LOAD:
        _install_matched(_ST_LOAD, _ST_LOOKUP)
    if _ST_HEAD:
        _install_head()
    _install_tick(_ST_HEAD)
    from atom.kv_transfer.offload.mooncake_store import async_lookup as al
    from atom.model_engine.scheduler import Scheduler
    from atom.utils import envs

    params = {
        "OFFLOAD_LOOKUP_DEFER_S": getattr(envs, "OFFLOAD_LOOKUP_DEFER_S", None),
        "RENEW_TIMEOUT_S": al.RENEW_TIMEOUT_S,
        "EARLY_LOAD_SCAN": Scheduler._EARLY_LOAD_SCAN,
        "EARLY_LOAD_PER_TICK": Scheduler._EARLY_LOAD_PER_TICK,
        "EARLY_LOAD_RETRY_TICKS": Scheduler._EARLY_LOAD_RETRY_TICKS,
    }
    header = {
        "ev": "hdr", "mono": _mono(), "wall": time.time_ns(), "tid": _tid(), "pid": os.getpid(),
        "role": role, "spec": SPEC, "groups": groups, "replicas": dict(REPLICAS), "params": params,
    }
    path = os.path.join(directory, f"stamps.{role}.{os.getpid()}.jsonl")
    _SINK = Sink(path, header)
    atexit.register(_SINK.flush)
    _INSTALLED = True
    logger.info("[STAMPS] %s: groups %s, replicas %s -> %s", role, groups, REPLICAS, path)
    return True
