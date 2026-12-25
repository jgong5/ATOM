# SPDX-License-Identifier: MIT
"""A gRPC record's Session host terms and its deployment's hops, fitted from
its frontends' and its router's stamps on one clock.

A gRPC `deploy.sh record` OUT holds, for each instance, ``steps/grpc.stamps``
(`records.GRPC_RECORD`, written by `compass/engines/atom/run/grpc_stamps.py`:
its Session loop's slices and its ``_preprocess`` jobs) and the ``server.json``
naming its URLs. OUT also holds the router's ``router.stamps``
(`records.ROUTER_RECORD`, written by `atom/mesh/src/compass_stamps.rs`) and
``clock_pairs.jsonl`` (`records.CLOCK_PAIRS`). The client's raw records
(`records.RAW`) lie beside its client run's export. Each line of both stamp
files reads ``<end ns> <thread> <kind> <start ns> <size> <end cpu ns> <start
cpu ns> [key=value ...]`` (`read`).

`fit` moves every instance's stamps onto the deploy node's clock, the one the
router and the client read (`Clocks`). It then fits on what began within the
graded window: from the first send of a request the client export grades to
the last end (`client_requests`).

Each side's entry gets these terms, its instances pooled:

- ``grpc_intake {fixed_s, per_token_s}``: what each admitted request costs
  the Session loop's CPU, by the host-law solver on ``(1, prompt tokens)``. A
  request's cost is its share of its message's ``recv`` and of the message's
  deserializer (``dser``), plus its ``adm`` and ``send`` slices.
  ``fixed_s`` also holds two costs per request: the loop's unstamped CPU
  (below), and the loop CPU of the ``PrepareStructuredOutput`` calls
  (`STRUCTURED`). Atomesh makes that call once a leg, and a simulated
  frontend serves it uncharged.
- ``grpc_prep {fixed_s, per_token_s}``: the ``_preprocess`` job's wall seconds
  (the loop awaits it), on ``(1, prompt tokens)``.
- ``grpc_stream {per_flush_s, per_entry_s}``: what a ``Session.flush`` costs
  the loop's CPU, on ``(1, entries)``: the flush's own CPU and its messages'
  serializer CPU (``write``'s ``ser``). Its entries count its StreamBatch
  entries and its Completions and Rejected items alike. ``per_flush_s`` also
  holds the unstamped CPU per flush. If every flush holds the same number of
  entries, ``per_entry_s`` is 0 and ``per_flush_s`` prices them.

Every stamp but ``write`` is a synchronous slice, so its CPU is its own. The
loop's other CPU is not stamped: gRPC's poller, the writes' resumptions and
asyncio. It is the loop thread's CPU clock over each `WINDOW_S` window
(`loop_windows`) less the stamps' own CPU. Non-negative least squares over the
windows of load (`LOADED`) splits it per second, per request and per flush.
The per-second part is the loop's polling, which no term prices and no request
waits behind. The report's ``windows`` sets each loaded window's price (the
terms plus that polling) beside the loop's own CPU.

Hops and the relay term, on the deploy clock (`Deployment`):

- ``router_s``: the p10 of a relay alone in flight. A relay runs from
  prefill's write of the Completions message carrying the request's kv
  output (``done`` ``kv=1``) to the arrival of decode's RequestSpec at
  decode's loop (`Deployment.arrival`).
- ``router_in_s``: the lesser p10 of a hop into the router. One hop is a
  client's send to the router's ``body`` read, by ``x-request-id``. The other
  is a frontend's ``write`` to the router's ``rd`` of that message. It stays
  below ``router_s``, as a run requires.
- ``admission_s``: the p10 of the client's send to the router's ``body``, plus
  the p10 of the router's ``wr`` of a submit to its arrival at prefill's loop.
  This is the network alone: the router's own work is its queue's.
- ``stream_s`` (decode): the p10 of decode's ``write`` of the message that
  carried a request's first SSE event (the router's ``ent``) to the client's
  first chunk, less ``router_s``.
- ``grpc_relay {fixed_s, per_token_s}`` (prefill): the host-law solver on
  ``(1, prompt tokens)``, over the relays alone in flight.

`fit` refuses a record that lacks any of: a stamp kind it reads
(`FRONTEND_KINDS`, `ROUTER_KINDS`), a node's clock pairs, the client export
or its raw records, or a term's samples. Each refusal names what is missing.
It also refuses a hop at or below 0 s, which a clock pair's error can give.
"""

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from compass.core.clock.channels import HOP_FLOOR_S
from compass.cost.json_file import read_json
from compass.cost.records import (
    CLOCK_PAIRS,
    GRPC_RECORD,
    LOCAL,
    RAW,
    READY_FILE,
    ROUTER_RECORD,
    SIDES,
    STEPS,
    node,
    read_clock_pairs,
    requests,
    response_id,
    sides,
)
from compass.pricing.step import step_linear_fit

#: The frontend stamp kinds the fit reads, and the router's.
FRONTEND_KINDS = ("open", "recv", "adm", "send", "prep", "flush", "done", "write")
ROUTER_KINDS = ("open", "body", "wr", "rd", "ent")
#: The frontend kinds stamped on the Session loop's thread: all but ``prep``.
LOOP_KINDS = frozenset(
    ("open", "close", "recv", "adm", "send", "rpc", "flush", "done", "write")
)
#: The unary call whose loop CPU `grpc_intake` holds: atomesh makes it once a
#: leg, before the leg's submit.
STRUCTURED = "PrepareStructuredOutput"
#: Seconds a loop window spans, and the share of it its stamps must span.
WINDOW_S, WINDOW_SPAN = 10.0, 0.8
#: A window is loaded when its requests (prefill) or flushes (decode) reach
#: this share of the median over the windows that held any.
LOADED = 0.5
#: The least loaded windows the loop's unstamped CPU is split over.
MIN_WINDOWS = 4
#: At most this many rows go to the host-law solver a term, a stride apart.
MAX_ROWS = 200_000
#: With fewer relays alone than this, router_s is the p10 of all of them.
LONE_MIN = 20


class Stamp(NamedTuple):
    start: int
    end: int
    kind: str
    size: int
    cpu0: int
    cpu1: int
    thread: int
    keys: dict

    @property
    def cpu(self) -> int:
        """Its thread's CPU ns from start to end; 0 where it read none."""
        return 0 if self.cpu0 < 0 or self.cpu1 < 0 else self.cpu1 - self.cpu0


def _value(word: str):
    if word == "-":
        return None
    digits = word[1:] if word[:1] == "-" else word
    return int(word) if digits.isdigit() else word


def read(path, kinds=()) -> list[Stamp]:
    """The stamps at `path`, by start. Refuses a line of fewer than seven
    fields, an extra that is no ``key=value``, and a file lacking any of
    `kinds`, naming it."""
    rows = []
    with open(path) as lines:
        for n, line in enumerate(lines, 1):
            w = line.split()
            if not w:
                continue
            if len(w) < 7:
                raise ValueError(f"{path} line {n}: {len(w)} fields, not 7 and keys")
            keys = {}
            for word in w[7:]:
                k, eq, v = word.partition("=")
                if not eq:
                    raise ValueError(f"{path} line {n}: {word!r} is no key=value")
                keys[k] = _value(v)
            start, end, cpu1, cpu0 = int(w[3]), int(w[0]), int(w[5]), int(w[6])
            rows.append(Stamp(start, end, w[2], int(w[4]), cpu0, cpu1, int(w[1]), keys))
    rows.sort(key=lambda s: (s.start, s.end))
    seen = {s.kind for s in rows}
    if missing := [k for k in kinds if k not in seen]:
        raise ValueError(f"{path}: no {', '.join(missing)} stamp")
    return rows


def _within(ns, window) -> bool:
    return window[0] <= ns <= window[1]


# --------------------------------------------------------------------- clocks


class Clocks:
    """Each instance's monotonic clock moved onto the deploy node's, by the
    node its `READY_FILE` URL names (`records.node`) and that node's pairs in
    `CLOCK_PAIRS` (`records.Offsets`). A loopback address is the deploy node,
    and so, where no instance names one, is the one node that no pair names:
    `deploy.sh` pairs each node an instance ran on through ``--on``. Any other
    node with no pair refuses, by name."""

    def __init__(self, out, urls: dict):
        """`urls`, each instance's URL by its directory's name."""
        path = Path(out) / CLOCK_PAIRS
        pairs = read_clock_pairs(path) if path.is_file() else {}
        nodes = {name: node(url) for name, url in urls.items()}
        unpaired = sorted({n for n in nodes.values() if n is not None} - set(pairs))
        if len(unpaired) > (None not in nodes.values()):
            raise ValueError(
                f"{path}: no clock pairs of nodes {', '.join(unpaired)}; only the "
                "deploy node, named by a loopback address or else the one node "
                "unpaired, goes without"
            )
        self.offsets = {name: pairs.get(n) for name, n in nodes.items()}
        self.error_s = max((e for o in pairs.values() for *_, e in o.rows), default=0)
        self.error_s *= 1e-9
        self.report = {
            name: "deploy node" if n is None or n in unpaired else n
            for name, n in nodes.items()
        }

    def at(self, name: str, ns: int) -> int:
        """`ns` of instance `name`'s clock, on the deploy node's."""
        offsets = self.offsets[name]
        if offsets is None:
            return ns
        offset_s, _ = offsets.at(ns * 1e-9)
        return ns - round(offset_s * 1e9)


# --------------------------------------------------------------------- client


def client_requests(export) -> list[dict]:
    """Each request the client run's `export` grades (`records.requests`),
    timed by the raw records beside it (`records.RAW`, gzipped or not) on the
    deploy node's CLOCK_MONOTONIC, aiperf's perf counter: its ``send``,
    ``end``, ``xrid`` (its x-request-id), ``rid`` (the response id its chunks
    carry) and ``chunks``, each chunk's receipt. Refuses an export or raw
    records that are missing, and raw records holding none of its requests."""
    export = Path(export)
    if not export.is_file():
        raise ValueError(f"no client export {export}")
    graded = requests(export)
    raw = export.with_name(RAW)
    if not raw.is_file():
        raw = raw.with_name(f"{RAW}.gz")
    if not raw.is_file():
        raise ValueError(f"{export}: no {RAW} beside it")
    out = []
    with (gzip.open if raw.suffix == ".gz" else open)(raw, "rb") as lines:
        for r in map(json.loads, lines):
            rid = response_id(r.get("responses"))
            if rid not in graded:
                continue
            meta, sent = r["metadata"], r["start_perf_ns"]
            end = meta.get("request_end_ns")
            out.append(
                {
                    "send": sent,
                    "end": sent + end - meta["request_start_ns"] if end else sent,
                    "xrid": meta.get("x_request_id"),
                    "rid": rid,
                    "chunks": [c["perf_ns"] for c in r.get("responses") or ()],
                }
            )
    if not out:
        raise ValueError(f"{raw}: none of the requests {export} grades")
    return out


# ------------------------------------------------------------------- frontend


def _host_law(x, y, names) -> tuple[list, dict]:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(y) > MAX_ROWS:
        keep = np.arange(0, len(y), math.ceil(len(y) / MAX_ROWS))
        x, y = x[keep], y[keep]
    return step_linear_fit._host_law(x, y, names)


def _pct(values) -> dict:
    if not len(values):
        return {"n": 0}
    p10, p50, p90 = np.percentile(np.asarray(values, dtype=np.float64), [10, 50, 90])
    return {"n": len(values), "p10": float(p10), "p50": float(p50), "p90": float(p90)}


class Frontend:
    """One instance's gRPC stamps, indexed; `at` moves a time of its clock
    onto the deploy clock. Refuses an instance whose server did not exit, or
    whose stamps lack a kind of `FRONTEND_KINDS`."""

    def __init__(self, record, at):
        steps = Path(record) / STEPS
        if (steps / f"{GRPC_RECORD}{LOCAL}").is_file():
            raise ValueError(
                f"{record}: its server did not exit, so its stamps are where "
                f"{STEPS}/{GRPC_RECORD}{LOCAL} names, not in {STEPS}/{GRPC_RECORD}"
            )
        if not (steps / GRPC_RECORD).is_file():
            raise ValueError(f"{record}: no {STEPS}/{GRPC_RECORD}")
        self.stamps = read(steps / GRPC_RECORD, FRONTEND_KINDS)
        self.at = at
        threads = Counter(s.thread for s in self.stamps if s.kind in LOOP_KINDS)
        self.loop = threads.most_common(1)[0][0]
        self.recv, self.write = {}, {}  # (ses, msg) -> stamp
        self.sends = defaultdict(list)  # eid -> its send slices
        self.adm, self.prep, self.flushes, self.done, self.rpc = [], [], [], [], []
        by_kind = {
            "adm": self.adm,
            "prep": self.prep,
            "flush": self.flushes,
            "done": self.done,
            "rpc": self.rpc,
        }
        for s in self.stamps:
            k = s.keys
            if s.kind in ("recv", "write"):
                getattr(self, s.kind)[k.get("ses"), k.get("msg")] = s
            elif s.kind == "send":
                self.sends[k.get("eid")].append(s)
            elif s.kind in by_kind:
                by_kind[s.kind].append(s)

    def requests(self, window=None) -> list[dict]:
        """Each admitted request (an ``adm`` that raised nothing) whose
        admission began within `window` (deploy clock; None: any): its
        ``tokens``, ``loop_ns`` (its share of its message's ``recv`` and
        deserializer CPU, and its ``adm`` and ``send`` slices'), ``rid`` and
        ``recv``, its message's stamp."""
        out = []
        for a in self.adm:
            k = a.keys
            if k.get("err") is not None:
                continue
            if window is not None and not _within(self.at(a.start), window):
                continue
            recv = self.recv.get((k.get("ses"), k.get("msg")))
            shared = 0.0
            if recv is not None:
                shared = (recv.cpu + (recv.keys.get("dser") or 0)) / max(
                    1, recv.keys.get("n") or 1
                )
            own = a.cpu + sum(s.cpu for s in self.sends.get(k.get("eid"), ()))
            out.append(
                {
                    "tokens": a.size,
                    "loop_ns": shared + own,
                    "rid": k.get("rid"),
                    "recv": recv,
                }
            )
        return out

    def flush_rows(self, window) -> list[tuple[int, int]]:
        """Each ``flush`` begun within `window` (deploy clock): its entries
        (StreamBatch entries and Completions and Rejected items) and its loop
        ns, its own CPU and its messages' serializer CPU."""
        rows = []
        for f in self.flushes:
            if not _within(self.at(f.start), window):
                continue
            k = f.keys
            ser = 0
            if (first := k.get("msg")) is not None:
                for m in range(first, first + (k.get("msgs") or 0)):
                    w = self.write.get((k.get("ses"), m))
                    ser += (w.keys.get("ser") or 0) if w is not None else 0
            items = (k.get("done") or 0) + (k.get("rej") or 0)
            rows.append((f.size + items, f.cpu + ser))
        return rows

    def structured_ns(self, window) -> int:
        """The loop CPU of the `STRUCTURED` calls' slices begun within `window`."""
        return sum(
            r.cpu
            for r in self.rpc
            if r.keys.get("m") == STRUCTURED and _within(self.at(r.start), window)
        )


def _own_ns(s: Stamp) -> int:
    """A loop stamp's own CPU: a ``write`` spans an await, so only its
    serializer's is; a ``recv`` adds its message's deserializer's."""
    if s.kind == "write":
        return s.keys.get("ser") or 0
    if s.kind == "recv":
        return s.cpu + (s.keys.get("dser") or 0)
    return s.cpu


def loop_windows(front: Frontend, window) -> list[dict]:
    """`front`'s loop over each `WINDOW_S` window of its clock that lies
    within `window` (deploy clock), between the first and last loop stamps
    ending there, which must span `WINDOW_SPAN` of it: its ``seconds``, its
    CPU (``loop_s``, its thread's CPU clock), its stamps' own CPU
    (``stamped_s``), and the ``requests``, ``tokens``, ``flushes`` and
    ``entries`` it took."""
    loop = sorted(
        (s for s in front.stamps if s.thread == front.loop and s.kind in LOOP_KINDS),
        key=lambda s: s.end,
    )
    if len(loop) < 2:
        return []
    ends = np.array([s.end for s in loop], dtype=np.int64)
    cpu = np.array([s.cpu1 for s in loop], dtype=np.float64)
    counts = {
        "stamped": [_own_ns(s) for s in loop],
        "requests": [s.kind == "adm" and s.keys.get("err") is None for s in loop],
        "tokens": [s.size if s.kind == "adm" else 0 for s in loop],
        "flushes": [s.kind == "flush" for s in loop],
        "entries": [
            (
                s.size + (s.keys.get("done") or 0) + (s.keys.get("rej") or 0)
                if s.kind == "flush"
                else 0
            )
            for s in loop
        ],
    }
    cum = {k: np.cumsum(np.array(v, dtype=np.float64)) for k, v in counts.items()}
    width = int(WINDOW_S * 1e9)
    out = []
    for w in range(int(ends[0]) // width, int(ends[-1]) // width + 1):
        lo, hi = w * width, (w + 1) * width
        if not (_within(front.at(lo), window) and _within(front.at(hi), window)):
            continue
        i = int(np.searchsorted(ends, lo))
        j = int(np.searchsorted(ends, hi)) - 1
        if j <= i or ends[j] - ends[i] < WINDOW_SPAN * width:
            continue
        row = {k: float(v[j] - v[i]) for k, v in cum.items()}
        out.append(
            {
                "seconds": (ends[j] - ends[i]) * 1e-9,
                "loop_s": (cpu[j] - cpu[i]) * 1e-9,
                "stamped_s": row.pop("stamped") * 1e-9,
                **row,
            }
        )
    return out


def _loaded(rows: list[dict], by: str) -> list[dict]:
    """The windows of `rows` whose `by` reaches `LOADED` times the median of
    those holding any."""
    took = [r[by] for r in rows if r[by] > 0]
    if not took:
        return []
    floor = max(LOADED * float(np.median(took)), 1e-12)
    return [r for r in rows if r[by] >= floor]


def unstamped(rows: list[dict]) -> dict:
    """The loop CPU no stamp holds, over the windows `rows`, by non-negative
    least squares on (seconds, requests, flushes): per second, per request
    and per flush. Refuses under `MIN_WINDOWS` windows."""
    from scipy.optimize import nnls

    if len(rows) < MIN_WINDOWS:
        raise ValueError(
            f"{len(rows)} loaded loop windows; the loop's unstamped CPU takes "
            f"{MIN_WINDOWS}"
        )
    x = np.array([[r["seconds"], r["requests"], r["flushes"]] for r in rows])
    y = np.array([r["loop_s"] - r["stamped_s"] for r in rows])
    coef, _ = nnls(x, np.maximum(y, 0.0))
    return dict(zip(("per_second_s", "per_request_s", "per_flush_s"), coef.tolist()))


def window_check(terms: dict, rows: list[dict], per_second_s: float) -> dict:
    """Each loaded window of `rows` priced by `terms`, plus the loop's
    polling `per_second_s`, over the loop's own CPU: the least, median and
    greatest of those ratios, and whether all lie within 10%."""
    i, s = terms["grpc_intake"], terms["grpc_stream"]
    ratios = [
        (
            r["requests"] * i["fixed_s"]
            + r["tokens"] * i["per_token_s"]
            + r["flushes"] * s["per_flush_s"]
            + r["entries"] * s["per_entry_s"]
            + r["seconds"] * per_second_s
        )
        / r["loop_s"]
        for r in rows
    ]
    return {
        "loaded_windows": len(ratios),
        "priced_over_real": [min(ratios), float(np.median(ratios)), max(ratios)],
        "within_10pct": all(abs(q - 1) <= 0.10 for q in ratios),
    }


def frontend_terms(fronts: list[Frontend], window) -> tuple[dict, dict]:
    """The ``grpc_intake``, ``grpc_prep`` and ``grpc_stream`` terms of one
    side's `fronts`, pooled, on what began within `window` (deploy clock), as
    the module says; and their report."""
    reqs = [q for f in fronts for q in f.requests(window)]
    flushes = [r for f in fronts for r in f.flush_rows(window)]
    preps = [
        (p.size, p.end - p.start)
        for f in fronts
        for p in f.prep
        if p.keys.get("err") is None and _within(f.at(p.start), window)
    ]
    for what, got in (
        ("admitted request", reqs),
        ("flush", flushes),
        ("_preprocess job", preps),
    ):
        if not got:
            raise ValueError(f"no {what} in the graded window")
    # A decode side's load is its flushes, a prefill side's its requests.
    by = "flushes" if any(f.size for fr in fronts for f in fr.flushes) else "requests"
    loaded = _loaded([w for f in fronts for w in loop_windows(f, window)], by)
    extra = unstamped(loaded)
    structured_s = sum(f.structured_ns(window) for f in fronts) * 1e-9 / len(reqs)
    tokens = np.array([q["tokens"] for q in reqs], dtype=np.float64)
    (fixed, per_token), intake = _host_law(
        np.column_stack([np.ones(len(reqs)), tokens]),
        np.array([q["loop_ns"] for q in reqs]) * 1e-9,
        ("fixed", "tokens"),
    )
    got = np.array(preps, dtype=np.float64)
    (prep_fixed, prep_per_token), prep = _host_law(
        np.column_stack([np.ones(len(got)), got[:, 0]]),
        got[:, 1] * 1e-9,
        ("fixed", "tokens"),
    )
    rows = np.array(flushes, dtype=np.float64)
    if np.ptp(rows[:, 0]) > 0:
        (per_flush, per_entry), stream = _host_law(
            np.column_stack([np.ones(len(rows)), rows[:, 0]]),
            rows[:, 1] * 1e-9,
            ("flush", "entries"),
        )
    else:  # entries the same on every flush: the flush prices them
        per_flush, per_entry = float(rows[:, 1].mean()) * 1e-9, 0.0
        stream = {"entries_each": int(rows[0, 0])}
    terms = {
        "grpc_intake": {
            "fixed_s": fixed + extra["per_request_s"] + structured_s,
            "per_token_s": per_token,
        },
        "grpc_prep": {"fixed_s": prep_fixed, "per_token_s": prep_per_token},
        "grpc_stream": {
            "per_flush_s": per_flush + extra["per_flush_s"],
            "per_entry_s": per_entry,
        },
    }
    report = {
        "grpc_intake": intake
        | {
            "requests": len(reqs),
            "tokens": [int(tokens.min()), int(tokens.max())],
            "stamped_fixed_s": fixed,
            "unstamped_s": extra["per_request_s"],
            "structured_s": structured_s,
        },
        "grpc_prep": prep
        | {"jobs": len(got), "tokens": [int(got[:, 0].min()), int(got[:, 0].max())]},
        "grpc_stream": stream
        | {
            "flushes": len(rows),
            "stamped_per_flush_s": per_flush,
            "unstamped_s": extra["per_flush_s"],
        },
        "loop_polling_s_per_s": extra["per_second_s"],
        "windows": window_check(terms, loaded, extra["per_second_s"])
        | {"loaded_by": by},
    }
    return terms, report


# ----------------------------------------------------------------- deployment


def _p10_s(ns) -> float:
    return float(np.percentile(np.asarray(ns, dtype=np.float64), 10)) * 1e-9


def _lone(spans: list[tuple[int, int]]) -> list[bool]:
    """Whether each span ``(start, end)`` of `spans` overlaps no other."""
    order = sorted(range(len(spans)), key=lambda k: spans[k])
    lone = [False] * len(spans)
    reach = -math.inf
    for i, k in enumerate(order):
        a, b = spans[k]
        after = spans[order[i + 1]][0] if i + 1 < len(order) else math.inf
        lone[k] = a > reach and b < after
        reach = max(reach, b)
    return lone


class Deployment:
    """A gRPC deployment's record at `out`, joined across its router's, its
    instances' and its client run's (`export`) records, each instance's
    times on the deploy node's clock (`Clocks`), within the client's graded
    window (`client_requests`)."""

    def __init__(self, out, export):
        out = self.out = Path(out)
        self.clients = client_requests(export)
        self.window = (
            min(c["send"] for c in self.clients),
            max(c["end"] for c in self.clients),
        )
        found = sides(out)
        self.prefills = [p.name for p in found if p.name.startswith(SIDES[0])]
        self.decodes = [p.name for p in found if p.name.startswith(SIDES[1])]
        if not self.prefills or not self.decodes:
            raise ValueError(f"{out}: no prefill and decode instance side by side")
        ready = {}
        for p in found:
            held = read_json(p / READY_FILE) if (p / READY_FILE).is_file() else {}
            if not held.get("grpc_url"):
                raise ValueError(f"{p}: no {READY_FILE} naming its grpc_url")
            ready[p.name] = held
        self.clocks = Clocks(out, {n: r["url"] for n, r in ready.items()})
        self.fronts = {
            p.name: Frontend(p, lambda ns, n=p.name: self.clocks.at(n, ns))
            for p in found
        }
        self.urls = {r["grpc_url"]: n for n, r in ready.items()}
        if not (out / ROUTER_RECORD).is_file():
            raise ValueError(f"{out}: no {ROUTER_RECORD}")
        self.router = read(out / ROUTER_RECORD, ROUTER_KINDS)
        self.sessions = self._sessions()
        self.rd, self.wr, self.body = {}, {}, {}
        self.ents = defaultdict(list)
        for st in self.router:
            k = st.keys
            if st.kind in ("rd", "wr") and (name := self.urls.get(k.get("inst"))):
                key = name, self.ses(name, k.get("ses")), k.get("msg")
                (self.rd if st.kind == "rd" else self.wr)[key] = st
            elif st.kind == "body" and k.get("xrid") is not None:
                self.body[k["xrid"]] = st
            elif st.kind == "ent":
                self.ents[k.get("rid")].append(st)

    def _sessions(self) -> dict:
        """Per instance, the router's Session ordinal to its frontend's. The
        router counts its open attempts and the frontend the calls it took, so
        each router ``open`` (its Ready read) takes the latest frontend
        ``open`` (its call begun) not yet taken at or before it."""
        opened = defaultdict(list)
        for st in self.router:
            if st.kind == "open" and (name := self.urls.get(st.keys.get("inst"))):
                opened[name].append((st.start, st.keys.get("ses")))
        out = {}
        for name, f in self.fronts.items():
            calls = sorted(
                (f.at(s.start), s.keys.get("ses")) for s in f.stamps if s.kind == "open"
            )
            taken, pairs = set(), {}
            for at, ses in sorted(opened[name]):
                free = [c for c in calls if c[0] <= at and c[1] not in taken]
                if free:
                    pairs[ses] = free[-1][1]
                    taken.add(free[-1][1])
            out[name] = pairs
        return out

    def ses(self, name: str, ses):
        """The frontend's Session ordinal of the router's `ses` to instance
        `name`; the router's own where no open pairs it."""
        return self.sessions[name].get(ses, ses)

    def arrival(self, name: str, recv: Stamp, sent: int) -> int | None:
        """When `recv`'s message, sent at `sent` (deploy clock), reached
        instance `name`'s loop, on the deploy clock: its decode's start less
        its deserializer's CPU, where the reader awaited it from before it
        was sent (``wait``); else None, the read then timing the reader."""
        front = self.fronts[name]
        if recv is None or front.at(recv.keys.get("wait") or recv.start) > sent:
            return None
        return front.at(recv.start - (recv.keys.get("dser") or 0))

    def relays(self) -> list[dict]:
        """Each relay that left within the window, joined by its ``rid``:
        ``left``, prefill's write of the Completions message carrying its kv
        output; ``got``, its RequestSpec's arrival at decode's loop;
        ``tokens``; and ``alone``, no other relay in flight meanwhile."""
        leaving = {}
        for name in self.prefills:
            f = self.fronts[name]
            for d in f.done:
                k = d.keys
                w = f.write.get((k.get("ses"), k.get("msg")))
                if k.get("kv") == 1 and k.get("rid") is not None and w is not None:
                    leaving[k["rid"]] = f.at(w.end)
        out = []
        for name in self.decodes:
            for q in self.fronts[name].requests():
                left = leaving.get(q["rid"])
                if left is None or not _within(left, self.window):
                    continue
                got = self.arrival(name, q["recv"], left)
                if got is not None and got > left:
                    out.append({"left": left, "got": got, "tokens": q["tokens"]})
        for r, alone in zip(out, _lone([(r["left"], r["got"]) for r in out])):
            r["alone"] = alone
        return out

    def into_router(self) -> list[int]:
        """Each frontend message's hop into the router, ns: its ``write``'s
        end to the router's ``rd`` start."""
        took = []
        for name, f in self.fronts.items():
            for (ses, msg), w in f.write.items():
                r = self.rd.get((name, ses, msg))
                if r is not None and _within(f.at(w.end), self.window):
                    took.append(r.start - f.at(w.end))
        return took

    def client_to_router(self) -> list[int]:
        """Each client request's send to the router's body read, ns."""
        return [
            self.body[c["xrid"]].start - c["send"]
            for c in self.clients
            if c["xrid"] in self.body
        ]

    def router_to_prefill(self) -> list[int]:
        """Each router submit's ``wr`` end to its arrival at prefill's loop, ns."""
        took = []
        for name in self.prefills:
            for (ses, msg), recv in self.fronts[name].recv.items():
                w = self.wr.get((name, ses, msg))
                if w is None or not _within(w.end, self.window):
                    continue
                if (got := self.arrival(name, recv, w.end)) is not None:
                    took.append(got - w.end)
        return took

    def decode_to_client(self) -> list[int]:
        """Per request whose decode outputs the router stamped (``ent``):
        decode's write of the message that carried its first SSE event to the
        client's first chunk, ns."""
        by_rid = {c["rid"]: c for c in self.clients if c["chunks"]}
        took = []
        for rid, lines in self.ents.items():
            c = by_rid.get(rid)
            first = min(
                (st for st in lines if (st.keys.get("ev") or 0) > 0),
                key=lambda st: st.start,
                default=None,
            )
            name = None if first is None else self.urls.get(first.keys.get("inst"))
            if c is None or name is None:
                continue
            f = self.fronts[name]
            w = f.write.get(
                (self.ses(name, first.keys.get("ses")), first.keys.get("msg"))
            )
            if w is not None:
                took.append(c["chunks"][0] - f.at(w.end))
        return took

    def hops(self) -> tuple[dict, dict]:
        """Each side's hops and prefill's ``grpc_relay``, as the module says,
        by side; and their report."""
        relays = self.relays()
        alone = [r for r in relays if r["alone"]]
        use = alone if len(alone) >= LONE_MIN else relays
        if len(use) < 3:
            raise ValueError(
                f"{len(use)} relays joined prefill's write to decode's read"
            )
        took = [r["got"] - r["left"] for r in use]
        seen = {
            "relay": took,
            "into_router": self.into_router(),
            "client_to_router": self.client_to_router(),
            "router_to_prefill": self.router_to_prefill(),
            "decode_to_client": self.decode_to_client(),
        }
        if empty := [k for k, v in seen.items() if not v]:
            raise ValueError(f"{self.out}: no hop joined for {', '.join(empty)}")
        router_s = _p10_s(took)
        (fixed, per_token), relay = _host_law(
            np.column_stack([np.ones(len(use)), [r["tokens"] for r in use]]),
            np.array(took) * 1e-9,
            ("fixed", "tokens"),
        )
        report = {
            "clocks": self.clocks.report,
            "window": list(self.window),
            "seen_ms": {k: _pct(np.array(v) * 1e-6) for k, v in seen.items()},
            "router_s_from": "relays alone" if use is alone else "all relays",
            "grpc_relay": relay | {"relays": len(use)},
        }
        hops = {
            "router_s": router_s,
            "router_in_s": min(
                _p10_s(seen["client_to_router"]), _p10_s(seen["into_router"])
            ),
            "admission_s": _p10_s(seen["client_to_router"])
            + _p10_s(seen["router_to_prefill"]),
        }
        if bad := [k for k, v in hops.items() if v <= 0]:
            raise ValueError(
                f"{self.out}: {', '.join(bad)} at or below 0 s; the clock pairs' "
                f"error, up to {self.clocks.error_s * 1e6:.0f} us, can put a hop there"
            )
        if hops["router_in_s"] >= router_s:
            report["router_in_s_clamped"] = hops["router_in_s"]
            hops["router_in_s"] = router_s / 2
        stream = _p10_s(seen["decode_to_client"]) - router_s
        if stream <= 0:
            report["stream_s_floor"] = stream
            stream = HOP_FLOOR_S
        grpc_relay = {"fixed_s": fixed, "per_token_s": per_token}
        prefill = {"hops": hops, "grpc_relay": grpc_relay}
        return {SIDES[0]: prefill, SIDES[1]: {"hops": {"stream_s": stream}}}, report


def fit(out, export) -> tuple[dict, dict]:
    """The gRPC record at `out`'s prefill and decode entries' gRPC terms and
    hops, by side, its client run named by its `export`; and the report, by
    side and ``hops``."""
    dep = Deployment(out, export)
    entries, report = dep.hops()
    report = {"hops": report}
    for side, names in zip(SIDES, (dep.prefills, dep.decodes)):
        terms, report[side] = frontend_terms([dep.fronts[n] for n in names], dep.window)
        entries[side] |= terms
    return entries, report
