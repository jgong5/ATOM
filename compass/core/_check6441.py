# SPDX-License-Identifier: MIT
"""jgong5/ATOM#6441 extended dry-poll check: measurement only, never to land.

On a branch of its own over task-6441's head, with the run file's
``skip_head_polls`` on. Every KV poll of the pipeline head still runs. At each
wait where the skip would pass polls (`LPRuntime._past_dry_polls`: its tick
past the poll, from a pass that followed a quiet poll), a window opens:

* S0, the head's state as plain values (the engine core, its scheduler with
  the tier memo, the block manager, the runner manager, each KV model and the
  Store's ATOM half), less the fields the skip's replays write;
* a shadow of those fields, deep-copied: the pending KV aggregation, the
  Store shell's `_decided`, `_held`, timelines and wires, the idle drain's
  next time.

Each pass inside the window must make no clock call, no stamped send and no
worker call but a poll's own (`POLL_CALLS`). At the wait the skip would have
returned from (its tick, or a message's release), the skip's `skipped` replays
run on the shadow for each poll the window passed, and the state is compared:
the rest with S0, unchanged; the replayed fields with the shadow, equal. Each
difference counts as not dry and is logged with its path. Windows are counted
apart by whether the head was parked (the key's) or idle (#6213's). Counts per
LP every `EVERY` windows and at the run's end, as ``check6441 <lp> {...}``.
"""

import copy
import json
import logging
import math
import threading
import time
import types
from types import SimpleNamespace

logger = logging.getLogger("compass")

EVERY, BUDGET, BIG, DEEP = 2000, 400000, 48, 8
#: Worker calls a pass makes for its poll: the KV aggregation, the PP send flush.
POLL_CALLS = frozenset({"async_proc_aggregation", "flush_pp_send"})
ENGINE_SKIP = frozenset(
    ["scheduler", "runner_mgr", "pp_transport", "input_queue", "output_queue", "utility_queue", "stream_output_queue", "utility_handler", "config", "_wake_event", "input_thread", "output_thread", "label", "_next_idle_kv_drain"]
)
SCHED_SKIP = frozenset(["kv_connector", "block_manager", "config", "kv_event_publisher"])
MGR_SKIP = frozenset(["procs", "config", "_pending_kv_aggregation"])
#: Model attributes left out of S0: the clock, its sockets and locks, static
#: models and config, the Store's ATOM half (a root of its own), the wall-clock
#: pacing of ATOM's offload log line, and the fields the replays write.
MODEL_SKIP = frozenset(
    ["_rt", "rt", "_socks", "_done_socks", "_lock", "_offer", "config", "_transfer", "_call_law", "_getfab", "_inner", "_perf_last_log", "_decided", "_held", "_timelines", "_pd_done", "_win"]
)
INNER_SKIP = frozenset(["_perf_last_log", "config", "_lock"])
#: Left out of every root: the clock (bookkeeping, and this check), the RPC
#: transport to the workers (its ring index and reply queues move with each
#: RPC; each worker answers a poll the same), and each root's own skips.
ALL_SKIP = (
    ENGINE_SKIP
    | SCHED_SKIP
    | MGR_SKIP
    | MODEL_SKIP
    | INNER_SKIP
    | frozenset(
        "_rt rt check6441 probe6441 check_kind rpc_broadcast_mq kv_outputs_queues "
        "outputs_queue _block_table_encoder".split()
    )
)
#: The Store shell's fields its `skipped` writes.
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


class _Walk:
    """Plain values of a root, each object once (a second sight is a marker)."""

    def __init__(self, skip=frozenset()):
        self.seen, self.n, self.skip, self.cut = set(), 0, skip, 0

    def __call__(self, x, depth=0):
        if isinstance(x, float):
            return ("f", x)
        if isinstance(x, _ATOMS):
            return x
        if self.n >= BUDGET or depth > 40:
            self.cut += 1
            return "<cut>"
        self.n += 1
        if id(x) in self.seen:
            return "<seen>"
        if isinstance(x, _OPAQUE):
            return f"<{type(x).__name__}>"
        mod = type(x).__module__ or ""
        if mod.startswith(_FOREIGN):
            return f"<{mod.split('.')[0]}>"
        self.seen.add(id(x))
        if isinstance(x, dict):
            items = [
                (k, v)
                for k, v in x.items()
                if not (isinstance(k, str) and k in self.skip)
            ]
            if len(items) > BIG and all(isinstance(v, _ATOMS) for _, v in items):
                return (
                    "#dict",
                    len(items),
                    hash(tuple(sorted((repr(k), repr(v)) for k, v in items))),
                )
            return {repr(k): self(v, depth + 1) for k, v in items}
        if isinstance(x, (set, frozenset)):
            return ("#set", len(x), hash(tuple(sorted(map(repr, x)))))
        if isinstance(x, (list, tuple)) or type(x).__name__ == "deque":
            xs = x if isinstance(x, (list, tuple)) else list(x)
            if len(xs) > BIG and isinstance(xs[0], _ATOMS) and isinstance(xs[-1], _ATOMS):
                # its ends: a long id list is appended to, not edited
                return ("#seq", len(xs), hash((tuple(xs[:8]), tuple(xs[-8:]))))
            return [self(v, depth + 1) for v in xs]
        if hasattr(x, "tobytes") and hasattr(x, "shape"):
            try:
                return ("#nd", tuple(x.shape), hash(x.tobytes()))
            except (TypeError, ValueError, RuntimeError):
                return "<nd>"
        attrs = dict(vars(x)) if hasattr(x, "__dict__") else {}
        for s in getattr(type(x), "__slots__", ()):
            if isinstance(s, str) and hasattr(x, s):
                attrs[s] = getattr(x, s)
        if not attrs:
            # a buffer such as `array.array`: its length and ends, never its text
            try:
                return ("#buf", type(x).__name__, len(x), hash((tuple(x[:8]), tuple(x[-8:]))))
            except (TypeError, KeyError, IndexError):
                return f"<{type(x).__name__}>"
        out = {k: self(v, depth + 1) for k, v in attrs.items() if k not in self.skip}
        out["__type__"] = type(x).__name__
        return out


def _diff(a, b, path, out):
    """Each leaf where plain values `a` and `b` differ: (path, a, b)."""
    if len(out) > 200:
        return
    if type(a) is not type(b):
        out.append((path, a, b))
    elif isinstance(a, dict):
        for k in sorted(a.keys() | b.keys()):
            if a.get(k, "<absent>") != b.get(k, "<absent>"):
                _diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}{{{k}}}", out)
    elif isinstance(a, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append((path, a, b))


def _copied(x):
    """A copy deep enough for the replays: each list, tuple and object of lists
    the Store's fields hold, its lists copied, floats shared."""
    if isinstance(x, list):
        return [_copied(v) for v in x] if x and not isinstance(x[0], _ATOMS) else list(x)
    if isinstance(x, tuple):
        return tuple(_copied(v) for v in x)
    if isinstance(x, dict):
        return dict(x)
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
        self.c["cpu_s"] = 0.0
        self.t0 = time.thread_time()
        self.why, self.paths = {}, {}
        self.work = {}
        self.win = None
        for name in ("call_func", "call_func_with_aggregation"):
            fn = getattr(self.mgr, name, None)
            if fn is not None:
                setattr(self.mgr, name, self._counted(fn))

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

    def _snap(self):
        """The head's state as plain values, each object once across the roots
        (models first, so a back reference into one is a marker), less the
        clock, the RPC transport to the workers and the replayed fields."""
        e, s = self.engine, self.sched
        walk = _Walk(ALL_SKIP)
        out = {}
        for i, m in enumerate(self.models):
            out[f"model{i}"] = walk({k: v for k, v in vars(m).items() if k not in ALL_SKIP})
            inner = vars(m).get("_inner")
            if inner is not None:
                out[f"inner{i}"] = walk({k: v for k, v in vars(inner).items() if k not in ALL_SKIP})
        bm = getattr(s, "block_manager", None)
        if bm is not None:
            out["bm"] = walk(bm)
        if self.mgr is not None:
            out["mgr"] = walk({k: v for k, v in vars(self.mgr).items() if k not in ALL_SKIP})
        out["sched"] = walk({k: v for k, v in vars(s).items() if k not in ALL_SKIP})
        out["engine"] = walk({k: v for k, v in vars(e).items() if k not in ALL_SKIP})
        return out

    def _replayed(self):
        """What the replays write, live, as plain values."""
        e = self.engine
        out = {
            "drain": e.__dict__.get("_next_idle_kv_drain"),
            "pending": _Walk()(getattr(self.mgr, "_pending_kv_aggregation", None)),
        }
        for i, m in enumerate(self.models):
            out[f"model{i}"] = _Walk()(
                {k: v for k, v in vars(m).items() if k in STORE_FIELDS}
            )
        return out

    def _shadow(self):
        """The replayed fields, deep-copied: the engine's and each model's."""
        e = self.engine
        engine = SimpleNamespace(
            _next_idle_kv_drain=e.__dict__.get("_next_idle_kv_drain"),
        )
        mgr = SimpleNamespace(
            _pending_kv_aggregation=copy.deepcopy(
                getattr(self.mgr, "_pending_kv_aggregation", None)
            )
        )
        models = []
        for m in self.models:
            shadow = object.__new__(type(m))
            shadow.__dict__.update(
                {k: _copied(v) for k, v in vars(m).items() if k in STORE_FIELDS}
            )
            for k in ("_stage", "_inert", "_get_nic"):
                if k in vars(m):
                    shadow.__dict__[k] = vars(m)[k]  # read by `skipped`, not written
            models.append(shadow)
        return engine, mgr, models

    def _replay(self, shadow, polls):
        """The skip's `skipped` replays, on the shadow: the engine's own, its
        fields swapped in for the call and back; each model's on its copy."""
        engine, mgr, models = shadow
        e = self.engine
        real = (e.__dict__.get("_next_idle_kv_drain"), getattr(self.mgr, "_pending_kv_aggregation", None))
        e._next_idle_kv_drain = engine._next_idle_kv_drain
        self.mgr._pending_kv_aggregation = mgr._pending_kv_aggregation
        try:
            for q in polls:
                self.quiet[0][1](q)
                for m in models:
                    m.skipped(q)
            engine._next_idle_kv_drain = e._next_idle_kv_drain
            mgr._pending_kv_aggregation = self.mgr._pending_kv_aggregation
        finally:
            e._next_idle_kv_drain, self.mgr._pending_kv_aggregation = real
        out = {
            "drain": engine._next_idle_kv_drain,
            "pending": _Walk()(mgr._pending_kv_aggregation),
        }
        for i, m in enumerate(models):
            out[f"model{i}"] = _Walk()({k: v for k, v in vars(m).items() if k in STORE_FIELDS})
        return out

    def _bad(self, kind, key, paths=()):
        self.c[kind]["nondry"] += 1
        self.why[f"{kind}:{key}"] = self.why.get(f"{kind}:{key}", 0) + 1
        for p in paths:
            n = p.split(" ")[0]
            self.paths[n] = self.paths.get(n, 0) + 1
        if sum(self.c[k]["nondry"] for k in ("parked", "drained", "idle")) <= 40:
            logger.warning(
                "check6441 %s nondry %s at %r: %s %s",
                self.rt.me,
                kind,
                self.rt.now,
                key,
                json.dumps(list(paths)[:20], default=str)[:3000],
            )

    def _close(self, w):
        c0 = time.thread_time()
        kind = w["kind"]
        if not w["polls"]:
            return
        self.c[kind]["passed"] += len(w["polls"])
        diff = []
        if w["s0"] is not None:
            self.c[kind]["deep"] = self.c[kind].get("deep", 0) + 1
            now = self._snap()
            for root in sorted(w["s0"].keys() | now.keys()):
                if w["s0"].get(root) != now.get(root):
                    _diff(w["s0"].get(root), now.get(root), root, diff)
        want, got = self._replay(w["shadow"], w["polls"]), self._replayed()
        for root in sorted(want.keys() | got.keys()):
            if want.get(root) != got.get(root):
                _diff(want.get(root), got.get(root), f"replayed:{root}", diff)
        if diff:
            self._bad(
                kind,
                "state",
                [f"{p} {str(a)[:80]} -> {str(b)[:80]}" for p, a, b in diff],
            )
        self.c["cpu_s"] += time.thread_time() - c0

    def wait(self, t, t_daemon, poll):
        rt, w = self.rt, self.win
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
        if w is None and rt.dry_from == rt.calls:
            c0 = time.thread_time()
            until = min(u(rt.now) for u, _ in rt.quiet)
            tick = poll
            while tick < until:
                tick += rt.poll_s
            if tick > poll:
                kind = (
                    "parked" if getattr(rt, "check_parked", lambda: False)() else "idle"
                )
                self.win = w = {
                    "tick": tick,
                    "kind": kind,
                    "polls": [],
                    # the whole state at one window in DEEP; the replayed fields at every one
                    "s0": (
                        self._snap()
                        if self.c[kind]["windows"] % DEEP == 0
                        and self.c["cpu_s"] < 0.2 * (time.thread_time() - self.t0)
                        else None
                    ),
                    "shadow": self._shadow(),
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
                self.c[w["kind"]]["msg_ends"] += released
                self.win = None
                self._close(w)
                windows = sum(self.c[k]["windows"] for k in ("parked", "drained", "idle"))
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
            paths=dict(sorted(self.paths.items(), key=lambda kv: -kv[1])[:40]),
        )
        logger.warning("check6441 %s %s", self.rt.me, json.dumps(out, default=str))
