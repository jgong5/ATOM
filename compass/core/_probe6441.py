# SPDX-License-Identifier: MIT
"""jgong5/ATOM#6441 head-pass probe: measurement only, never to land.

On a branch of its own over task-6213's head. Every KV poll of a pipeline
head runs (no poll is passed). Each pass between two of its KV polls, the
first's wait granted at its poll with no message released, is classified:

* ``full``: the pass called no `schedule()` (the pipeline is full);
* ``none``: `schedule()` ran and launched nothing;
* ``meta``: a connector-only batch went out (worker call and stage sends);
* ``launch``: a forward went out.

Per class and per whether the engine held requests (#6213's `until` at the
poll, and why): the passes, the LP CPU seconds they took (`thread_time`), the
worker calls and stamped sends they made. One held pass in `SAMPLE` has the
head's whole state compared before and after it, as plain values: the engine
core, its scheduler (the tier memo in it), the block manager, each KV model,
the engine stats and metrics; each path that changed is counted with how (an
int's or float's step, a length's, or set). Runs of consecutive held dry
passes are counted by length. Logged as ``probe6441 <lp> {...}`` every
`EVERY` polls and at the run's end.
"""

import json
import logging
import math
import re
import threading
import time
import types

logger = logging.getLogger("compass")

SAMPLE, EVERY, BUDGET, BIG = 256, 10000, 200000, 48
#: Worker calls a poll pass makes itself: the KV aggregation, the PP send flush.
POLL_CALLS = frozenset({"async_proc_aggregation", "flush_pp_send"})
#: Engine attributes left out: other roots, sockets, queues, threads, config.
ENGINE_SKIP = frozenset(
    ["scheduler", "runner_mgr", "pp_transport", "input_queue", "output_queue", "utility_queue", "stream_output_queue", "utility_handler", "config", "_wake_event", "input_thread", "output_thread", "label"]
)
SCHED_SKIP = frozenset(["kv_connector", "block_manager", "config", "kv_event_publisher"])
#: Model attributes left out (as #6213's check): the clock and its sockets,
#: static models and config.
MODEL_SKIP = frozenset(
    ["_rt", "rt", "_socks", "_done_socks", "_lock", "_offer", "config", "_transfer", "_call_law", "_getfab", "_inner"]
)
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
            if len(x) > BIG and isinstance(x[0], _ATOMS) and isinstance(x[-1], _ATOMS):
                # head and tail only: a long id list is appended to, not edited
                xs = x if isinstance(x, (list, tuple)) else list(x)
                return ("#seq", len(xs), hash((tuple(xs[:8]), tuple(xs[-8:]))))
            return [self(v, depth + 1) for v in x]
        if hasattr(x, "tobytes") and hasattr(x, "shape"):
            try:
                if getattr(x, "size", 0) > 4096:
                    flat = x.reshape(-1)
                    return ("#nd", tuple(x.shape), hash(flat[:64].tobytes() + flat[-64:].tobytes()))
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


_IDX = re.compile(r"\[\d+\]")
_KEY = re.compile(r"\{'?(?:[0-9a-f-]{8,}|\d+|cmpl[-\w]*|chatcmpl[-\w]*|req[-\w]*)'?\}")


def _norm(path: str) -> str:
    return _KEY.sub("{*}", _IDX.sub("[]", path))


def _diff(a, b, path, out):
    """Each leaf where plain values `a` and `b` differ: (path, how)."""
    if len(out) > 4000:
        return
    if type(a) is not type(b):
        out.append((path, "type", a, b))
        return
    if isinstance(a, dict):
        for k in a.keys() | b.keys():
            if k not in a:
                out.append((f"{path}{{{k}}}", "add", None, b[k]))
            elif k not in b:
                out.append((f"{path}{{{k}}}", "del", a[k], None))
            elif a[k] != b[k]:
                _diff(a[k], b[k], f"{path}{{{k}}}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, f"len{len(b) - len(a):+d}", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                _diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, tuple) and a and a[0] == "f" and len(a) == 2:
        d = b[1] - a[1]
        how = "float=" if not math.isfinite(d) else f"float{round(d, 6):+g}"
        out.append((path, how, a[1], b[1]))
    elif isinstance(a, tuple) and a and isinstance(a[0], str) and a[0].startswith("#"):
        how = f"{a[0]}len{b[1] - a[1]:+d}" if a[1] != b[1] else f"{a[0]}="
        out.append((path, how, a[1], b[1]))
    elif isinstance(a, bool) or not isinstance(a, int):
        out.append((path, "set", a, b))
    else:
        d = b - a
        out.append((path, f"int{d:+d}" if abs(d) <= 64 else "int+big", a, b))


def _bucket(n: int) -> str:
    return str(1 << (n.bit_length() - 1)) if n > 0 else "0"


class Probe:
    def __init__(self, rt, engine, models):
        self.rt, self.engine, self.models = rt, engine, list(models)
        self.sched = engine.scheduler
        self.c = {}  # (held, kind) -> counters
        self.paths = {}  # (held, kind) -> {normpath: {how: n}}
        self.examples = {}  # (held, kind) -> list of first diffs
        self.reasons = {}
        self.runs = {}
        self.run_len = 0
        self.work, self.sched_calls, self.results = {}, 0, []
        self.waits = 0
        self.t0 = time.thread_time()
        self.quiet = {}  # per state: polls from a dry pass, those its KV models let pass, polls passable
        self.pending = (
            None  # at the end of a wait: (calls, sends, work, cpu, held, why, snap)
        )
        self.cut = 0
        mgr = getattr(engine, "runner_mgr", None)
        for name in ("call_func", "call_func_with_aggregation"):
            fn = getattr(mgr, name, None)
            if fn is not None:
                setattr(mgr, name, self._counted(fn))
        schedule = self.sched.schedule

        def counted_schedule(*args, **kwargs):
            out = schedule(*args, **kwargs)
            self.sched_calls += 1
            if out is None:
                self.results.append("None")
            else:
                batch = out[0]
                self.results.append(
                    "nobatch"
                    if batch is None
                    else ("reqs" if len(batch.req_ids) else "empty")
                )
            return out

        self.sched.schedule = counted_schedule

    def _counted(self, fn):
        def call(func_name, *args, **kwargs):
            self.work[func_name] = self.work.get(func_name, 0) + 1
            return fn(func_name, *args, **kwargs)

        return call

    def _sends(self):
        with self.rt.lock:
            return sum(self.rt.next_seq.values())

    def _why(self):
        """Which of #6213's `until` conditions hold now (empty: none)."""
        e, s = self.engine, self.sched
        loading = getattr(s, "_still_loading", lambda seq: False)
        bm = getattr(s, "block_manager", None)
        why = []
        if s.running:
            why.append("running")
        if not all(map(loading, s.waiting)):
            why.append("waiting")
        elif s.waiting:
            why.append("loading")
        if getattr(e, "_in_flight", None):
            n = len(e._in_flight)
            why.append(
                "inflight_full"
                if n >= getattr(e, "pp_max_inflight", 1 << 30)
                else "inflight"
            )
        if e._is_engine_held():
            why.append("held")
        if bm is not None and bm.has_pending_state_store_pins():
            why.append("pins")
        if getattr(bm, "_orphan_load_slots", None):
            why.append("orphans")
        return tuple(why)

    def _snap(self):
        e, s = self.engine, self.sched
        out = {
            "engine": _Walk(ENGINE_SKIP)(
                {k: v for k, v in vars(e).items() if k not in ENGINE_SKIP}
            ),
            "sched": _Walk(SCHED_SKIP)(
                {k: v for k, v in vars(s).items() if k not in SCHED_SKIP}
            ),
        }
        bm = getattr(s, "block_manager", None)
        if bm is not None:
            out["bm"] = _Walk()(bm)
        mgr = getattr(e, "runner_mgr", None)
        if mgr is not None:
            out["mgr"] = _Walk(frozenset(("procs", "config")))(
                {k: v for k, v in vars(mgr).items() if k not in ("procs", "config")}
            )
        for i, m in enumerate(self.models):
            out[f"model{i}:{type(m).__name__}"] = _Walk(MODEL_SKIP)(
                {k: v for k, v in vars(m).items() if k not in MODEL_SKIP}
            )
            inner = vars(m).get("_inner")
            if inner is not None:
                out[f"inner{i}:{type(inner).__name__}"] = _Walk(MODEL_SKIP)(
                    {k: v for k, v in vars(inner).items() if k not in MODEL_SKIP}
                )
        return out

    def _settle(self):
        p, self.pending = self.pending, None
        if p is None:
            return
        calls, sends, work, cpu, held, why, snap, kinds0 = p
        if self.rt.calls != calls:  # cannot be: the wait is the pass's first clock call
            return
        cpu = time.thread_time() - cpu
        sent = self._sends() - sends
        dwork = {
            k: v - work.get(k, 0) for k, v in self.work.items() if v != work.get(k, 0)
        }
        res = self.results[kinds0:]
        if "forward" in dwork:
            kind = "launch"
        elif "process_kvconnector_output" in dwork or sent:
            kind = "meta"
        elif not res:
            kind = "full"
        else:
            kind = "none"
        key = f"{'held' if held else 'idle'}:{kind}"
        c = self.c.setdefault(
            key,
            {
                "passes": 0,
                "cpu_s": 0.0,
                "sends": 0,
                "work": {},
                "sampled": 0,
                "changed": 0,
            },
        )
        c["passes"] += 1
        c["cpu_s"] += cpu
        c["sends"] += sent
        for k, v in dwork.items():
            c["work"][k] = c["work"].get(k, 0) + v
        if held:
            self.reasons[why] = self.reasons.get(why, 0) + 1
        dry = (
            held and kind in ("full", "none") and not sent and set(dwork) <= POLL_CALLS
        )
        if dry:
            self.run_len += 1
        else:
            if self.run_len:
                b = _bucket(self.run_len)
                self.runs[b] = self.runs.get(b, 0) + 1
            self.run_len = 0
        if snap is not None:
            c["sampled"] += 1
            now = self._snap()
            diff = []
            for root in snap.keys() | now.keys():
                if snap.get(root) != now.get(root):
                    _diff(snap.get(root), now.get(root), root, diff)
            if diff:
                c["changed"] += 1
            agg = self.paths.setdefault(key, {})
            for path, how, _, _ in diff:
                d = agg.setdefault(_norm(path), {})
                d[how] = d.get(how, 0) + 1
            ex = self.examples.setdefault(key, [])
            if diff and len(ex) < 6:
                ex.append(
                    {
                        "now": self.rt.now,
                        "why": why,
                        "res": res,
                        "diff": [
                            (p_, h, repr(a)[:80], repr(b)[:80])
                            for p_, h, a, b in diff[:60]
                        ],
                    }
                )

    def wait(self, t, t_daemon, poll):
        rt = self.rt
        self._settle()
        self.waits += 1
        if rt.dry_from == rt.calls and len(rt.quiet) > 1:
            # Where only the engine held the poll: how far its KV models let it go.
            why0 = self._why()
            mq = min(u(rt.now) for u, _ in rt.quiet[1:])
            key = "parked" if "inflight_full" in why0 else ("held" if why0 else "idle")
            q = self.quiet.setdefault(key, {"polls": 0, "models_quiet": 0, "passable": 0})
            q["polls"] += 1
            if mq > poll:
                q["models_quiet"] += 1
                tick, k = poll, 0
                while tick < mq and k < 100000:
                    tick += rt.poll_s
                    k += 1
                q["passable"] += k
        n = rt.n_released
        G = rt._next_stops(t, t_daemon)
        rt.dry_from = rt.calls if G == poll and rt.n_released == n else None
        if G < math.inf and G == poll and rt.n_released == n:
            why = self._why()
            held = bool(why)
            snap = None
            # at most a tenth of the head's CPU on snapshots
            spent = time.thread_time() - self.t0
            if held and self.waits % SAMPLE == 0 and self.cut < 0.1 * spent:
                c0 = time.thread_time()
                snap = self._snap()
                self.cut += time.thread_time() - c0
            del self.results[:]
            self.pending = (
                rt.calls,
                self._sends(),
                dict(self.work),
                time.thread_time(),
                held,
                why,
                snap,
                0,
            )
        elif self.run_len:
            b = _bucket(self.run_len)
            self.runs[b] = self.runs.get(b, 0) + 1
            self.run_len = 0
        if G == math.inf or self.waits % EVERY == 0:
            self.log(G)
        return G

    def log(self, G):
        top = {}
        for key, agg in self.paths.items():
            top[key] = dict(
                sorted(
                    ((p, h) for p, h in agg.items()),
                    key=lambda kv: -sum(kv[1].values()),
                )[:80]
            )
        out = {
            "now": G,
            "waits": self.waits,
            "snap_cpu_s": round(self.cut, 3),
            "classes": self.c,
            "reasons": {
                "+".join(k): v
                for k, v in sorted(self.reasons.items(), key=lambda kv: -kv[1])
            },
            "runs": self.runs,
            "quiet": self.quiet,
            "paths": top,
        }
        logger.warning("probe6441 %s %s", self.rt.me, json.dumps(out, default=str))
        if G == math.inf:
            logger.warning(
                "probe6441 %s examples %s",
                self.rt.me,
                json.dumps(self.examples, default=str)[:200000],
            )
