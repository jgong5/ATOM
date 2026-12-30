# SPDX-License-Identifier: MIT
"""jgong5/ATOM#6441 extended dry-poll check: measurement only, never to land.

On a branch of its own over task-6441's head, with the run file's
``skip_head_polls`` on. Every KV poll of the pipeline head still runs. At each
wait where the skip would pass polls (`LPRuntime._past_dry_polls`: its tick
past the poll, from a pass that followed a quiet poll) a window opens, and at
every window:

* each pass inside it must make no clock call, no stamped send and no worker
  call but a poll's own (`POLL_CALLS`);
* the head's whole state is hashed when it opens and again before each wait
  inside it, attribute by attribute (`_digests`): the engine core, its
  scheduler (the tier memo, the early load and the prefill order in it), the
  block manager, the runner manager, each KV model and the Store's ATOM half;
  the hashes before the window's closing wait (the one returning at the skip's
  tick, or with a message the skip would have woken on) must equal the opening
  ones, but for the fields the replays write;
* those fields (`_fields`) are copied when it opens, the skip's own replays
  run on the copy for each poll passed (`LPRuntime.replay_each`), and the copy
  must equal the fields before the closing wait.

Left out of the hashes, each for a reason no replay can change:

* the clock and its bookkeeping (`_rt`, `rt`), and this check;
* the RPC transport to the workers (`rpc_broadcast_mq`, `kv_outputs_queues`,
  `outputs_queue`, `_block_table_encoder`): each RPC moves its ring index and
  queue counts, and a passed pass sends no RPC, each worker answering a poll
  empty (`SimulatedKVConnector.get_finished`);
* wall-clock diagnostics: the pending KV aggregation (its start, `_KEPT_REAL`),
  the Store half's `_perf_last_log` and its `_perf_counters`' microsecond sums
  (`WALL_KEYS`, from `time.perf_counter`); its counts are replayed fields;
* the connector's stop bookkeeping under ``COMPASS_KV_NOTICE_AT_DONE``
  (`_stops`, `_stop_new`, `_stop_at`, `_stop_of`, `_stop_proj`), written in
  the wait itself, at the same stops either way;
* the worker processes' handles (`procs`);
* locks, threads, sockets, functions and modules, and objects of `_FOREIGN`'s
  modules (torch, zmq, queues, asyncio): no pass the skip passes writes one.

Each difference counts as not dry and is logged with the attribute it names.
With `COUNT_ONLY` the hashes and replays are left out: windows, their passes'
dryness (clock calls, sends, worker calls) and the polls each passes count.
Windows are counted apart by the head's kind: parked, drained (the key's) or
idle (#6213's). Counts every `EVERY` windows, at a +inf grant and at the
finish's hand-in (``"now": "hand_in"``), as ``check6441 <lp> {...}``.
"""

import copy
import hashlib
import json
import logging
import math
import threading
import time
import types

logger = logging.getLogger("compass")

EVERY = 2000
#: Only count windows and the polls each passes, by kind and by jump length
#: (``jumps``: windows by the power of two at or above their polls); no state
#: is hashed or replayed. The full check costs about a second of the head's CPU
#: a window, which K2P c128 to its end does not fit in a lease.
COUNT_ONLY = False
#: Worker calls a pass makes for its poll: the KV aggregation, the PP send flush.
POLL_CALLS = frozenset({"async_proc_aggregation", "flush_pp_send"})
#: Attribute names left out everywhere (the module docstring says why).
SKIP = frozenset(
    "_rt rt check6441 check_kind probe6441 rpc_broadcast_mq kv_outputs_queues "
    "outputs_queue _block_table_encoder _pending_kv_aggregation _perf_last_log "
    "_stops _stop_new _stop_at _stop_of _stop_proj procs".split()
)
#: The Store half's wall-clock microsecond sums in `_perf_counters`.
WALL_KEYS = frozenset(
    "build_meta_us matched_us prefetch_us lookup_us lookup_max_us".split()
)
#: Each root's references to another root, hashed there.
ROOT_REFS = frozenset("scheduler runner_mgr kv_connector block_manager _inner".split())
#: The early load's fields a drained pass's tick writes (its prune's sets).
EARLY_FIELDS = ("tick", "settled", "retry_at", "_counted")
#: The Store shell's fields its replays write.
STORE_FIELDS = ("_decided", "_held", "_timelines", "_pd_done", "_win", "counts")
_ATOMS = (int, float, str, bytes, bool, type(None), complex)
_OPAQUE = (
    type(threading.Lock()),
    type(threading.RLock()),
    threading.Event,
    threading.Condition,
    threading.Thread,
    logging.Logger,
    type,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.ModuleType,
)
_FOREIGN = (
    "zmq",
    "torch",
    "queue",
    "concurrent",
    "asyncio",
    "logging",
    "multiprocessing",
    "socket",
)


class _Hash:
    """A digest of plain values, each object walked once across one snapshot,
    its fields in `skip_pairs` (``(id(obj), name)``) and `SKIP` left out."""

    def __init__(self, skip_pairs=frozenset()):
        self.seen, self.skip_pairs = {}, skip_pairs

    def digest(self, x) -> str:
        h = hashlib.blake2b(digest_size=16)
        stack = [x]
        while stack:
            x = stack.pop()
            if isinstance(x, float):
                h.update(b"f" + repr(x).encode())
                continue
            if isinstance(x, _ATOMS):
                h.update(repr(x).encode())
                continue
            if id(x) in self.seen:
                h.update(b"@%d" % self.seen[id(x)])
                continue
            self.seen[id(x)] = len(self.seen)
            if isinstance(x, _OPAQUE):
                h.update(type(x).__name__.encode())
                continue
            mod = type(x).__module__ or ""
            if mod.startswith(_FOREIGN):
                h.update(mod.split(".")[0].encode())
                continue
            h.update(type(x).__name__.encode())
            if isinstance(x, dict):
                h.update(b"{%d" % len(x))
                for k, v in x.items():
                    if isinstance(k, str) and (
                        k in SKIP or k in WALL_KEYS or (id(x), k) in self.skip_pairs
                    ):
                        continue
                    stack += [v, k]
            elif isinstance(x, (set, frozenset)):
                h.update(repr(sorted(map(repr, x))).encode())
            elif isinstance(x, (list, tuple)) or type(x).__name__ == "deque":
                h.update(b"[%d" % len(x))
                stack += list(x)[::-1]
            elif hasattr(x, "tobytes") and hasattr(x, "shape"):
                try:
                    h.update(repr(tuple(x.shape)).encode() + x.tobytes())
                except (TypeError, ValueError, RuntimeError):
                    h.update(b"<nd>")
            else:
                attrs = dict(vars(x)) if hasattr(x, "__dict__") else {}
                for s in getattr(type(x), "__slots__", ()):
                    if isinstance(s, str) and hasattr(x, s):
                        attrs[s] = getattr(x, s)
                if not attrs:
                    try:
                        h.update(repr((type(x).__name__, list(x))).encode())
                    except TypeError:
                        h.update(repr(x).encode())
                    continue
                for k, v in attrs.items():
                    if k in SKIP or (id(x), k) in self.skip_pairs:
                        continue
                    stack += [v, k]
        return h.hexdigest()


def _copied(x):
    """A copy deep enough for the replays: each list, tuple, set and object of
    lists the replayed fields hold, its lists copied, floats shared."""
    if isinstance(x, list):
        return (
            [_copied(v) for v in x] if x and not isinstance(x[0], _ATOMS) else list(x)
        )
    if isinstance(x, tuple):
        return tuple(_copied(v) for v in x)
    if isinstance(x, dict):
        return copy.copy(x)  # its own type: a Counter stays one
    if isinstance(x, (set, frozenset)):
        return set(x)
    if hasattr(x, "__dict__") and not isinstance(x, _OPAQUE):
        y = copy.copy(x)
        for k, v in vars(y).items():
            if isinstance(v, (list, dict, set)):
                setattr(y, k, copy.copy(v))
        return y
    return x


class Check:
    def __init__(self, rt, engine, models, quiet):
        self.rt, self.engine, self.models, self.quiet = rt, engine, list(models), quiet
        self.sched = engine.scheduler
        self.mgr = getattr(engine, "runner_mgr", None)
        self.c = {
            k: dict.fromkeys(("windows", "passed", "nondry", "broken", "msg_ends"), 0)
            for k in ("parked", "drained", "idle")
        }
        for k in ("parked", "drained", "idle"):
            self.c[k]["jumps"] = {}
        self.c["cpu_s"] = 0.0
        self.why, self.paths = {}, {}
        self.work = {}
        self.win = None
        for name in ("call_func", "call_func_with_aggregation"):
            fn = getattr(self.mgr, name, None)
            if fn is not None:
                setattr(self.mgr, name, self._counted(fn))
        # The counts at the finish, whatever wait came last: ``now`` "hand_in".
        from compass.core.runtime import HAND_IN

        rt.observe(HAND_IN, lambda _rt: self.log("hand_in"))

    def _counted(self, fn):
        def call(func_name, *args, **kwargs):
            self.work[func_name] = self.work.get(func_name, 0) + 1
            return fn(func_name, *args, **kwargs)

        return call

    def _sends(self):
        with self.rt.lock:
            return sum(self.rt.next_seq.values())

    def _works(self):
        return sum(v for k, v in self.work.items() if k not in POLL_CALLS)

    def _fields(self):
        """Each replay-written field as ``(object, name)``: the engine's drain
        time, the scheduler's tick, the early load's tick and what its prune
        keeps, each KV model's Store fields and its ATOM half's counts."""
        e, s = self.engine, self.sched
        out = [(e, "_next_idle_kv_drain"), (s, "_schedule_tick")]
        early = getattr(s, "_early_load", None)
        if early is not None:
            out += [(early, k) for k in EARLY_FIELDS]
        for m in self.models:
            out += [(m, k) for k in STORE_FIELDS if k in vars(m)]
            inner = vars(m).get("_inner")
            if hasattr(inner, "_perf_bump"):  # the counter is made at its first count
                out.append((inner, "_perf_counters"))
        return out

    def _digests(self):
        """The whole state's hashes, by root and attribute, the replayed
        fields (`_fields`) and `SKIP` left out; each object hashed once."""
        e, s = self.engine, self.sched
        pairs = frozenset((id(o), k) for o, k in self._fields())
        hasher, out = _Hash(pairs), {}
        roots = [(f"model{i}", m) for i, m in enumerate(self.models)]
        roots += [
            (f"inner{i}", vars(m).get("_inner")) for i, m in enumerate(self.models)
        ]
        roots += [("bm", getattr(s, "block_manager", None)), ("mgr", self.mgr)]
        roots += [("sched", s), ("engine", e)]
        for name, root in roots:
            if root is None:
                continue
            for k, v in vars(root).items():
                if k in SKIP or k in ROOT_REFS or (id(root), k) in pairs:
                    continue
                out[f"{name}.{k}"] = hasher.digest(v)
        return out

    def _replayed(self):
        """The replay-written fields, live, as digests."""
        return [_Hash().digest(getattr(o, k, None)) for o, k in self._fields()]

    def _shadow(self):
        return [_copied(getattr(o, k, None)) for o, k in self._fields()]

    def _replay(self, shadow, polls):
        """The skip's replays as `LPRuntime._past_dry_polls` runs them, each
        `skipped` for each poll passed, on the shadow: its fields swapped into
        the live objects for the calls and back."""
        fields = self._fields()
        real = [getattr(o, k, None) for o, k in fields]
        for (o, k), v in zip(fields, shadow):
            setattr(o, k, v)
        try:
            for q in polls:
                for _, skipped in self.quiet:
                    skipped(q)
            return [_Hash().digest(getattr(o, k, None)) for o, k in fields]
        finally:
            for (o, k), v in zip(fields, real):
                setattr(o, k, v)

    def _bad(self, kind, key, paths=()):
        self.c[kind]["nondry"] += 1
        self.why[f"{kind}:{key}"] = self.why.get(f"{kind}:{key}", 0) + 1
        for p in paths:
            n = f"{kind}:{p}"
            self.paths[n] = self.paths.get(n, 0) + 1
        if sum(self.c[k]["nondry"] for k in ("parked", "drained", "idle")) <= 40:
            logger.warning(
                "check6441 %s nondry %s at %r: %s %s",
                self.rt.me,
                kind,
                self.rt.now,
                key,
                json.dumps(list(paths)[:20]),
            )

    def _close(self, w):
        kind = w["kind"]
        if not w["polls"]:
            return
        self.c[kind]["passed"] += len(w["polls"])
        at_most = str(1 << (len(w["polls"]) - 1).bit_length())
        jumps = self.c[kind]["jumps"]
        jumps[at_most] = jumps.get(at_most, 0) + 1
        if COUNT_ONLY:
            return
        fields, (got, now) = self._fields(), w["pre"]
        bad = [k for k in w["s0"].keys() | now.keys() if w["s0"].get(k) != now.get(k)]
        want = self._replay(w["shadow"], w["polls"])
        bad += [
            f"replayed:{type(o).__name__}.{k}"
            for (o, k), a, b in zip(fields, want, got)
            if a != b
        ]
        if bad:
            self._bad(kind, "state", sorted(bad))

    def wait(self, t, t_daemon, poll):
        rt, w = self.rt, self.win
        c0 = time.thread_time()
        if w is not None and w["base"] is not None:
            calls, sends, works = w["base"]
            if rt.calls != calls or self._sends() != sends or self._works() != works:
                self._bad(
                    w["kind"],
                    "pass",
                    [
                        f"calls {rt.calls - calls} sends {self._sends() - sends} work {self._works() - works}"
                    ],
                )
                self.c[w["kind"]]["broken"] += 1
                self.win = w = None
        if w is not None and not COUNT_ONLY:
            # The state after the window's passes so far, before this wait:
            # where the skip's own wait would stand, whatever this one releases.
            w["pre"] = (self._replayed(), self._digests())
        if w is None and rt.dry_from == rt.calls:
            until = min(u(rt.now) for u, _ in rt.quiet)
            # As `LPRuntime._past_dry_polls`: the first poll past every `until`
            # and every act of the loop's own (`LPRuntime.acts`, #6223).
            end = min([until, *(a(rt.now) for a in getattr(rt, "acts", ()))])
            tick = poll
            while tick < end:
                tick += rt.poll_s
            if tick > poll:
                kind = getattr(rt, "check_kind", lambda: None)() or "idle"
                self.win = w = {
                    "tick": tick,
                    "kind": kind,
                    "polls": [],
                    "s0": None if COUNT_ONLY else self._digests(),
                    "shadow": None if COUNT_ONLY else self._shadow(),
                    "base": None,
                }
                self.c[kind]["windows"] += 1
        self.c["cpu_s"] += time.thread_time() - c0
        n = rt.n_released
        G = rt._next_stops(t, t_daemon)
        released = rt.n_released != n
        rt.dry_from = rt.calls if G == poll and not released else None
        if w is not None:
            if G == poll and not released and poll < w["tick"]:
                w["polls"].append(poll)
                w["base"] = (rt.calls, self._sends(), self._works())
            else:
                c0 = time.thread_time()
                self.c[w["kind"]]["msg_ends"] += released
                self.win = None
                self._close(w)
                self.c["cpu_s"] += time.thread_time() - c0
                windows = sum(
                    self.c[k]["windows"] for k in ("parked", "drained", "idle")
                )
                if windows % EVERY == 0:
                    self.log(G)
        if G == math.inf:
            self.log(G)
        return G

    def log(self, G):
        out = dict(
            self.c,
            cpu_s=round(self.c["cpu_s"], 3),
            calls=self.rt.calls,
            now=G,
            why=self.why,
            paths=dict(sorted(self.paths.items(), key=lambda kv: -kv[1])[:80]),
        )
        logger.warning("check6441 %s %s", self.rt.me, json.dumps(out, default=str))
