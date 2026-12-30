"""test_dry_check_j8.py TREE: hpsnj8's two check-only fixes to COMPASS_DRY_POLL_CHECK, run on TREE's own code (stdlib
only: the functions are read out of TREE's files with ast and run against stubs, so no torch, zmq or ATOM import).
On 98f11dad53 (hpsnj7) the two faults show; on hpsnj8's tree, both are fixed and the check still catches what it caught.

1. `state()` held `early.skips`, a log counter `EarlyLoadState.maybe_log` clears every LOG_INTERVAL_S of wall time: a
   checked drained pass it fell in raised against its replay. Fixed by leaving it out: a skip that counts adds its key
   to `_counted` (in `state()`), and nothing else in TREE's atom/ writes `.skips` (scanned).
2. `_DryPollCheck`'s start and end held the LP's clock calls and released messages, not its sends: a pass that sent and
   called no clock passed. Fixed by holding the count of `stamp_send`'s seqs (`sum(rt.next_seq.values())`), which only
   `stamp_send` raises (scanned); not `len(rt.send_log)`, which `settle` drains while it puts `calls` back.
Prints one line a check and "N/N pass"; exit 0 when all pass."""

import ast
import importlib.util
import math
import re
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

TREE = Path(sys.argv[1])
RUN = (TREE / "atom/compass/run/__init__.py").read_text()
CLOCK = (TREE / "atom/utils/clock.py").read_text()
results = []


def check(name, ok):
    results.append(ok)
    print(("ok   " if ok else "FAIL ") + name)


def defn(src, *path):
    """The source of the def or class at `path` (each name looked up inside the one before), dedented."""
    node = ast.parse(src)
    for name in path:
        node = next(
            n
            for n in ast.walk(node)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
        )
    return textwrap.dedent(ast.get_source_segment(src, node))


def raises(fn):
    try:
        fn()
    except RuntimeError as e:
        return str(e)
    return None


spec = importlib.util.spec_from_file_location(
    "early_load_j8", TREE / "atom/model_engine/early_load.py"
)
early_load = importlib.util.module_from_spec(spec)
spec.loader.exec_module(early_load)
import logging

logging.getLogger("atom").setLevel(logging.WARNING)  # maybe_log's INFO line


def dry_check(rt, sig, state=None, predict=None, kind=None):
    ns = {
        "atexit": SimpleNamespace(register=lambda *a, **k: None),
        "DRY_POLL_CHECK": "COMPASS_DRY_POLL_CHECK",
        "DRY_CHECK_KINDS": ("parked", "drained", "loading", "idle"),
    }
    exec(defn(RUN, "_DryPollCheck"), ns)  # noqa: S102  (TREE's own code, run against stubs)
    return ns["_DryPollCheck"](rt, sig, state, predict, kind)


# --- 1. state() and early.skips ----------------------------------------------------------------------------------------


def head(waiting=(5, 6)):
    """`skip_dry_polls`' state() and predict() of TREE, over a drained head (no KV model) whose early-load state has
    counted request 5's skip; and its check."""
    early = early_load.EarlyLoadState()
    early.skip(5, "lookup_not_ready")
    scheduler = SimpleNamespace(
        _schedule_tick=0, waiting=[SimpleNamespace(id=i) for i in waiting]
    )
    ns = {
        "builds_counted": lambda m: None,
        "models": [],
        "scheduler": scheduler,
        "early": early,
        "early_ticks": True,
        "checked_kind": lambda: "drained",
    }
    exec(defn(RUN, "skip_dry_polls", "state"), ns)  # noqa: S102  (TREE's own code, run against stubs)
    exec(defn(RUN, "skip_dry_polls", "predict"), ns)  # noqa: S102  (TREE's own code, run against stubs)
    rt = SimpleNamespace(calls=0, n_released=0, next_seq={}, me="engine-P-pp0", now=0.0)
    return (
        early,
        scheduler,
        dry_check(rt, lambda: (), ns["state"], ns["predict"], ns["checked_kind"]),
    )


def drained_pass(early, scheduler, log_due=False, new_skip=None):
    """What a drained head's real pass writes (`Scheduler._schedule` scheduling nothing): its tick, the early load's
    `maybe_log` (its interval of wall time past when `log_due`) and tick, and a skip that counts when `new_skip`.
    """
    scheduler._schedule_tick += 1
    if log_due:
        early._last_log -= early.LOG_INTERVAL_S + 1
    early.maybe_log(100)
    early.tick += 1
    if new_skip is not None:
        early.skip(new_skip, "seq_slots")


early, scheduler, chk = head()
chk.begin(0.001, 0.001, 0.004, False)
drained_pass(early, scheduler, log_due=True)
e = raises(chk.end)
check(
    f"1a. a drained pass that maybe_log's wall interval falls in (skips cleared) passes its check{': ' + e[:160] if e else ''}",
    e is None,
)
early, scheduler, chk = head()
chk.begin(0.001, 0.001, 0.004, False)
drained_pass(early, scheduler)
check("1b. a drained pass with no log due passes, as before", raises(chk.end) is None)
early, scheduler, chk = head()
chk.begin(0.001, 0.001, 0.004, False)
drained_pass(early, scheduler, log_due=True, new_skip=6)
check(
    "1c. a drained pass that counts a skip of its own still raises (its key in _counted)",
    raises(chk.end) is not None,
)
writes = []
for p in sorted((TREE / "atom").rglob("*.py")):
    for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
        if re.search(r"\.skips\b", line.split("#")[0]):  # code, not a comment naming it
            writes.append((str(p.relative_to(TREE)), line.strip()))
outside = [w for w in writes if w[0] != "atom/model_engine/early_load.py"]
check(
    f"1d. TREE's atom/ names `.skips` only in early_load.py (else: {outside})",
    not outside,
)
el = [w[1] for w in writes if w[0] == "atom/model_engine/early_load.py"]
check(
    "1e. early_load.py writes it in skip() (with _counted.add) and maybe_log's clear() alone",
    sorted(x for x in el if re.search(r"skips(\[.*\] \+=|\.clear\(\)|: Counter =)", x))
    == sorted(
        [
            "self.skips: Counter = Counter()",
            "self.skips[reason] += 1",
            "self.skips.clear()",
        ]
    )
    and "self._counted.add(key)"
    in defn(
        (TREE / "atom/model_engine/early_load.py").read_text(), "EarlyLoadState", "skip"
    ),
)

# --- 2. the sends of a checked pass --------------------------------------------------------------------------------------


class Rt:
    """An LPRuntime of TREE's own stamp_send, settle, _own_step and _ca_send, the rest stubbed."""

    CH = "engine->frontend:output#dp0"


ns = {"math": math}
for m in ("stamp_send", "settle", "_own_step", "_ca_send"):
    exec(defn(CLOCK, "LPRuntime", m), ns)  # noqa: S102  (TREE's own code, run against stubs)
    setattr(Rt, m, ns[m])


def rt():
    r = Rt()
    r.me, r.now, r.calls, r.n_released, r.asked, r.refusals = (
        "engine-P-pp0",
        0.001,
        7,
        0,
        False,
        [],
    )
    r.lock, r.next_seq, r.send_log, r.sent_reach, r._back = (
        threading.Lock(),
        {Rt.CH: 0},
        [],
        math.inf,
        {Rt.CH: 0.0},
    )
    r.table = SimpleNamespace(lookahead=lambda ch: 0.002)
    r._require_owner = lambda what: None
    r._make_offers = lambda: None
    r._step_through = lambda G, walk: None
    r.ahead, r.steps, r.floor_fn, r.owed, r.owed_ceiling = [], [], None, [], -math.inf
    r.paid = {"rounds": 0, "ahead": 0, "reports": 0}
    r.conn = SimpleNamespace(sent=[], send=lambda msg: r.conn.sent.append(msg))
    return r


r = rt()
chk = dry_check(r, lambda: ())
chk.begin(0.001, 0.001, 0.004, False)
r.stamp_send(Rt.CH)  # a pass that sends, and calls no clock
e = raises(chk.end)
check(
    f"2a. a checked pass that sends (stamp_send, no clock call) raises{': ' + e[:120] if e else ''}",
    e is not None and "found work" in e,
)
r = rt()
r.stamp_send(Rt.CH)  # sent before the pass: in its start
chk = dry_check(r, lambda: ())
chk.begin(0.001, 0.001, 0.004, False)
check("2b. a send before the pass's start is not the pass's", raises(chk.end) is None)
r = rt()
r.stamp_send(Rt.CH)  # sent before the pass, still in send_log
chk = dry_check(r, lambda: ())
chk.begin(0.001, 0.001, 0.004, False)
n0, c0 = len(r.send_log), r.calls
r.owed, r.owed_ceiling = [
    0.0015
], math.inf  # an owed round below the ceiling: settle steps it, then REPORTs
r.settle()
check(
    f"2c. settle in a pass drains send_log ({n0} -> {len(r.send_log)}) and puts calls back ({c0} -> {r.calls}); no send",
    n0 == 1
    and len(r.send_log) == 0
    and r.calls == c0
    and r.conn.sent
    and r.conn.sent[-1][0] == "REPORT",
)
check(
    "2d. such a pass passes its check (the seqs, not send_log's length)",
    raises(chk.end) is None,
)
sites = [
    (i, line.strip())
    for i, line in enumerate(CLOCK.splitlines(), 1)
    if re.search(r"(?<!_)\bnext_seq\b.*=(?!=)", line)
]
check(
    f"2e. clock.py sets next_seq in __init__ and raises it in stamp_send alone: {sites}",
    [s for _, s in sites]
    == [
        "self.next_seq = {c.name: seqs.get(c.name, 0) for c in table.channels_from(me)}",
        "self.next_seq[ch] = seq + 1",
    ]
    and "self.next_seq[ch] = seq + 1" in defn(CLOCK, "LPRuntime", "stamp_send"),
)
other = [
    str(p.relative_to(TREE))
    for p in sorted((TREE / "atom").rglob("*.py"))
    if p.name != "clock.py"
    and re.search(
        r"(?<![_\w])next_seq\[.*\]\s*[+]?=(?!=)|\.next_seq\s*=(?!=)",
        p.read_text(errors="replace"),
    )
]
check(
    f"2f. nothing else in TREE's atom/ sets an LP's next_seq (else: {other})", not other
)
print(f"{sum(results)}/{len(results)} pass")
sys.exit(0 if all(results) else 1)
