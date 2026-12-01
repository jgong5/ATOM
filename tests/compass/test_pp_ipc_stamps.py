# SPDX-License-Identifier: MIT
"""Item 59 tests for atom.compass.parity.pp_ipc_stamps (COMPASS_PP_IPC_STAMPS=1). CPU only: ATOM's own
`atom.distributed.pp_ipc` ends run on a stand-in torch (events, streams) and stand-in gloo calls."""

import ast
import hashlib
import inspect
import json
import os
import statistics
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import parity
from atom.compass.parity import ENV, StepRecording, pp_ipc_stamps, read
from atom.distributed import pp_ipc
from atom.utils import forward_context
from tests.compass.test_parity_record import GRAPHABLE, LADDER, _config, _drive

REPO = Path(pp_ipc.__file__).resolve().parents[2]


class Ev:
    """torch.cuda.Event's surface pp_ipc reaches, each HIP-side call logged in `LOG`."""

    LOG: list = []
    n = 0

    def __init__(self, interprocess=False, enable_timing=False, handle=None):
        Ev.n += 1
        self.id, self.ipc = Ev.n, interprocess
        Ev.LOG.append(("create", self.id, interprocess, handle))

    def ipc_handle(self):
        Ev.LOG.append(("ipc_handle", self.id))
        return f"h{self.id}".encode()

    def record(self, stream=None):
        Ev.LOG.append(("record", self.id, getattr(stream, "name", None)))

    def query(self):
        return True

    def synchronize(self):
        Ev.LOG.append(("sync", self.id))

    @classmethod
    def from_ipc_handle(cls, device, handle):
        Ev.LOG.append(("open", device, handle))
        return cls(handle=handle)


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_event(self, event):
        Ev.LOG.append(("wait_event", self.name, event.id))

    def wait_stream(self, other):
        Ev.LOG.append(("wait_stream", self.name, other.name))


CUR = Stream("cur")
fake_torch = SimpleNamespace(cuda=SimpleNamespace(Event=Ev, current_stream=lambda: CUR))


class Rows:
    shape = (4, 8)


GLOO: list = []  # what the stand-in gloo receive hands back, in order
SENT: list = []


def _gloo_recv(src, group):
    return GLOO.pop(0)


def _gloo_send(obj, dst, group, blocking=True):
    SENT.append(obj)


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    monkeypatch.setattr(pp_ipc, "torch", fake_torch)
    monkeypatch.setattr(pp_ipc, "_recv_obj", _gloo_recv)
    monkeypatch.setattr(pp_ipc, "_send_obj", _gloo_send)
    Ev.LOG.clear()
    GLOO.clear()
    SENT.clear()
    yield
    pp_ipc_stamps._reset()


def _ends():
    """A connected sender and receiver of ATOM's classes, built without their HIP/gloo setup, on an empty channel."""
    SENT.clear()
    GLOO.clear()
    tx = object.__new__(pp_ipc.PPIpcSender)
    tx.dst, tx.group, tx.device = 1, None, "cuda:0"
    tx.remote, tx.slot_bytes, tx.key_bytes, tx.aux_bytes = 0, 100, 40, 20
    tx.retired = pp_ipc._Retired()
    tx.consumed = pp_ipc._Opened(tx.device, tx.retired)
    tx.ready, tx.aux_ready = pp_ipc._Rotating(tx.retired), pp_ipc._Rotating(tx.retired)
    tx.stream, tx.sent = Stream("copy"), 0
    tx._copy = lambda dst, t, limit: None
    rx = object.__new__(pp_ipc.PPIpcReceiver)
    rx.src, rx.group, rx.device = 0, None, "cuda:1"
    rx.hidden, rx.dtype, rx.aux_cols, rx.key_bytes = 8, None, 0, 40
    rx.retired = pp_ipc._Retired()
    rx.ready, rx.aux_ready = pp_ipc._Opened(rx.device, rx.retired), pp_ipc._Opened(rx.device, rx.retired)
    rx.consumed, rx._aux = pp_ipc._Rotating(rx.retired), None
    rx._view = lambda k, offset, rows, cols: SimpleNamespace(clone=lambda: ("view", k, offset))
    return tx, rx


def _frame(tx, rx):
    """One forward of each end: the sender's send (its ack first once SLOTS are out) and the receiver's recv of it."""
    if tx.sent >= pp_ipc.SLOTS:  # SENT holds the receiver's acks, oldest first: slot sent % SLOTS's comes first
        assert SENT[0]["slot"] == tx.sent % pp_ipc.SLOTS
        GLOO.append(SENT.pop(0))
    tx.send(SimpleNamespace(tensors={"hidden_states": Rows(), "residual": Rows()}), None)
    GLOO.append(SENT.pop())  # the send's metadata, for the recv
    rx.recv()


def _run(n, stamped):
    if stamped:
        pp_ipc_stamps.patch(pp_ipc)
    tx, rx = _ends()
    drained = []
    for _ in range(n):
        _frame(tx, rx)
        drained.append(pp_ipc_stamps.drain())
    return tx, rx, drained


def test_off_imports_and_patches_nothing(tmp_path):
    """Switch off: install is False, nothing patched, no atom/torch module imported (fresh interpreter); the recorder's
    helper is None and does not import the module; runner.py installs only under the switch."""
    code = textwrap.dedent(f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("pp_ipc_stamps", {str(Path(pp_ipc_stamps.__file__))!r})
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        assert m.install({str(tmp_path)!r}) is False
        assert not m._PATCHED and not m._MODE and m.drain() == {{}}
        bad = sorted(k for k in sys.modules if k.startswith(("atom", "torch")))
        assert not bad, bad
        print("OFF-OK")
    """)
    env = {k: v for k, v in os.environ.items() if k != pp_ipc_stamps.ENV}
    out = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert "OFF-OK" in out.stdout, out.stderr
    code = textwrap.dedent("""
        import sys
        from atom.compass import parity
        from atom.distributed import pp_ipc
        assert parity._ipc_drain() is None and parity.StepRecording._ipc_drain is None
        assert "atom.compass.parity.pp_ipc_stamps" not in sys.modules
        fns = (pp_ipc._Rotating.record, pp_ipc._Opened.wait, pp_ipc._Retired.reap, pp_ipc.PPIpcSender.send,
               pp_ipc.PPIpcReceiver.recv, pp_ipc.PPIpcReceiver.finish_aux, pp_ipc._recv_obj)
        assert all(f.__module__ == "atom.distributed.pp_ipc" and not hasattr(f, "__wrapped__") for f in fns)
        print("OFF-OK")
    """)
    out = subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONPATH": str(REPO)}, cwd=REPO,
                         capture_output=True, text=True, timeout=300)
    assert "OFF-OK" in out.stdout, out.stderr
    # runner.py imports and installs it only inside `if os.environ.get("COMPASS_PP_IPC_STAMPS") == "1":`.
    tree = ast.parse((REPO / "atom/compass/parity/runner.py").read_text())
    guarded, everywhere = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "pp_ipc_stamps" for a in node.names):
            everywhere.append(node)
        if isinstance(node, ast.If) and "COMPASS_PP_IPC_STAMPS" in ast.unparse(node.test) and \
                ast.unparse(node.test).endswith("== '1'"):
            guarded += [n for n in ast.walk(node) if isinstance(n, ast.ImportFrom)
                        and any(a.name == "pp_ipc_stamps" for a in n.names)]
    assert len(everywhere) == 1 and guarded == everywhere


def test_replica_behaves_as_the_original():
    """Over 60 frames (replacements at frames 0-2 and 48-50 on every slot), the replica-stamped ends make the same
    calls on the same objects, return the same handles and leave the same state as ATOM's own methods."""
    runs = {}
    for stamped in (False, True):
        Ev.LOG.clear()
        Ev.n = 0
        SENT.clear()
        GLOO.clear()
        tx, rx, _ = _run(60, stamped)
        state = (tx.sent, tx.ready.uses, tx.ready.created, [e.id for e in tx.ready.events],
                 [e.id for e in tx.consumed.events], len(tx.retired), rx.consumed.uses, rx.consumed.created,
                 [e.id for e in rx.ready.events], len(rx.retired))
        runs[stamped] = (list(Ev.LOG), state)
        pp_ipc_stamps._reset()
    assert runs[True] == runs[False]
    assert pp_ipc_stamps._MODE == {}  # reset


def test_each_event_is_stamped():
    mode = pp_ipc_stamps.patch(pp_ipc)
    assert mode == {"_Rotating.record": "replica", "_Opened.wait": "replica"}
    tx, rx = _ends()
    lines = []
    for _ in range(52):
        _frame(tx, rx)
        lines.append(pp_ipc_stamps.drain())
    assert lines[0]["pp_ipc_mode"] == mode and all("pp_ipc_mode" not in x for x in lines[1:])
    replaced = []
    for f, line in enumerate(lines):
        s0, s1 = line["t_ipc_send_ns"]
        r0, r1 = line["t_ipc_recv_ns"]
        assert s0 <= s1 <= r0 <= r1
        evs = line["pp_ipc"]
        tx_evs = [e for e in evs if e["end"] == "tx"]
        rx_evs = [e for e in evs if e["end"] == "rx"]
        assert [e["ev"] for e in tx_evs] == (["reap", "gloo", "wait", "record"] if f >= 3 else ["reap", "record"])
        assert [e["ev"] for e in rx_evs] == ["reap", "gloo", "wait", "record"]
        for e in evs:
            assert e["t"][0] <= e["t"][1] and e["frame"] == f
        rec, wait = tx_evs[-1], rx_evs[2]
        assert (rec["role"], rec["k"], wait["role"], wait["k"]) == ("ready", f % 3, "ready", f % 3)
        assert rx_evs[3]["role"] == "consumed" and rx_evs[3]["k"] == f % 3
        assert rec["t"][0] <= rec["t_rec"][0] <= rec["t_rec"][1] <= rec["t"][1]
        assert wait["t"][0] <= wait["t_wait"][0] <= wait["t_wait"][1] <= wait["t"][1]
        assert all(e["t"][1] <= e2["t"][0] for e, e2 in zip(evs, evs[1:]) if e["end"] == e2["end"])
        if rec["new"]:
            replaced.append(f)
            assert rec["t"][0] <= rec["t_create"][0] <= rec["t_create"][1] <= rec["t_rec"][0]
            assert ("t_retire" in rec) == (f >= 3)
            assert wait["new"] and wait["t_open"][1] <= wait["t_wait"][0] and ("t_retire" in wait) == (f >= 3)
        else:
            assert not wait["new"] and not {"t_create", "t_retire"} & set(rec) and "t_open" not in wait
        if f >= 3:  # the sender's ack wait on the receiver's consumed event
            assert tx_evs[2]["role"] == "consumed" and tx_evs[2]["new"] == (f in (3, 4, 5, 51))
    assert replaced == [0, 1, 2, 48, 49, 50]
    reaps = [e for x in lines for e in x["pp_ipc"] if e["ev"] == "reap"]
    assert all(len(e["n"]) == 2 and e["n"][1] <= e["n"][0] for e in reaps)


def test_source_mismatch_takes_the_wrappers():
    """A method whose source is not the pinned one is wrapped (entry/return only), and still behaves as ATOM's."""
    Ev.n = 0
    tx, rx, _ = _run(52, False)
    plain = list(Ev.LOG)
    pp_ipc_stamps._reset()
    Ev.LOG.clear()
    Ev.n = 0
    SENT.clear()
    mode = pp_ipc_stamps.patch(pp_ipc, pinned={"_Rotating.record": "0" * 64, "_Opened.wait": "0" * 64})
    assert mode == {"_Rotating.record": "wrap", "_Opened.wait": "wrap"}
    assert pp_ipc._Rotating.record._compass_ipc == "wrap" and pp_ipc._Opened.wait.__wrapped__ is not None
    tx, rx = _ends()
    lines = []
    for _ in range(52):
        _frame(tx, rx)
        lines.append(pp_ipc_stamps.drain())
    assert Ev.LOG == plain
    recs = [e for x in lines for e in x["pp_ipc"] if e["ev"] == "record" and e["end"] == "tx"]
    assert [i for i, e in enumerate(recs) if e["new"]] == [0, 1, 2, 48, 49, 50]
    assert not any({"t_create", "t_rec", "t_retire", "t_open", "t_wait"} & set(e) for x in lines for e in x["pp_ipc"])
    assert lines[0]["pp_ipc_mode"] == mode
    # And with the pinned sources the real module takes the replicas.
    pp_ipc_stamps._reset()
    assert pp_ipc_stamps.patch(pp_ipc) == {"_Rotating.record": "replica", "_Opened.wait": "replica"}


def test_finish_aux_cap_and_reset():
    originals = {(c, n): c.__dict__[n] for c, n in ((pp_ipc._Rotating, "record"), (pp_ipc._Opened, "wait"),
                                                  (pp_ipc._Retired, "reap"), (pp_ipc.PPIpcSender, "send"),
                                                  (pp_ipc.PPIpcReceiver, "recv"), (pp_ipc.PPIpcReceiver, "finish_aux"))}
    gloo = pp_ipc._recv_obj
    pp_ipc_stamps.patch(pp_ipc)
    assert pp_ipc_stamps.patch(pp_ipc) and len(pp_ipc_stamps._PATCHED) == 7  # once
    tx, rx = _ends()
    rx.aux_cols = 16
    rx._view = lambda k, offset, rows, cols: SimpleNamespace(clone=lambda: None, copy_=None)
    pp_ipc.torch.empty = lambda *a, **k: SimpleNamespace(copy_=lambda src: None)
    try:
        tx.send(SimpleNamespace(tensors={"hidden_states": Rows(), "residual": Rows()}), None)
        GLOO.append({**SENT.pop(), "aux_cols": 16, "aux_ready": b"ha"})
        rx.recv()
        rx.finish_aux()
    finally:
        del pp_ipc.torch.empty
    line = pp_ipc_stamps.drain()
    aux = [e for e in line["pp_ipc"] if e["end"] == "aux"]
    assert [(e["ev"], e["role"], e["frame"], e["new"]) for e in aux] == [("wait", "aux_ready", 0, True),
                                                                        ("record", "consumed", 0, True)]
    assert line["t_ipc_aux_ns"][0] >= line["t_ipc_recv_ns"][1]
    # A forward with more than MAX_EVENTS events keeps the first MAX_EVENTS and counts the rest; a repeated field too.
    for _ in range(pp_ipc_stamps.MAX_EVENTS + 5):
        rx.retired.reap()
    pp_ipc_stamps._field("t_ipc_send_ns", [1, 2])
    pp_ipc_stamps._field("t_ipc_send_ns", [3, 4])
    line = pp_ipc_stamps.drain()
    assert len(line["pp_ipc"]) == pp_ipc_stamps.MAX_EVENTS and line["pp_ipc_dropped"] == 5
    assert line["t_ipc_send_ns"] == [1, 2] and line["pp_ipc_extra"] == 1 and pp_ipc_stamps.drain() == {}
    pp_ipc_stamps._reset()
    assert all(c.__dict__[n] is f for (c, n), f in originals.items()) and pp_ipc._recv_obj is gloo


def test_install_under_the_switch(monkeypatch):
    monkeypatch.delenv(pp_ipc_stamps.ENV, raising=False)
    assert pp_ipc_stamps.install("rec", pp_ipc) is False and not pp_ipc_stamps._PATCHED
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    assert pp_ipc_stamps.install("rec") is True and pp_ipc_stamps._MODE["_Opened.wait"] == "replica"
    assert parity._ipc_drain() is pp_ipc_stamps.drain


@pytest.mark.parametrize("on", [False, True])
def test_step_lines_carry_the_stamps_only_under_the_switch(tmp_path, monkeypatch, on):
    """A recorded runner (StepRecording) whose model call sends and receives over the boundary: under the switch each
    line has its own forward's send/recv stamps and events, stale ones are dropped at run_model entry; off, none."""
    batches = _drive(tmp_path / "simulated", monkeypatch, {0: [0]})[0][0]
    if on:
        monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
        pp_ipc_stamps.install(None, pp_ipc)
    else:
        monkeypatch.delenv(pp_ipc_stamps.ENV, raising=False)
    tx, rx = _ends()

    class _Base:
        def __init__(self, rank, config):
            self.rank, self.config = rank, config
            self.capture_sizes_np, self.enforce_eager = np.array(LADDER), False
            self.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int32)
            self.tbo_decode_graphs = False
            self.attn_metadata_builder = GRAPHABLE

        def forward(self, batch):
            from atom.compass.runner import projection

            mode = projection.forward_mode(batch, self)
            forward_context._forward_context_local.ctx = SimpleNamespace(context=SimpleNamespace(forward_mode=mode))
            return self.run_model()

        def run_model(self):
            _frame(tx, rx)
            return "ran"

        def exit(self):
            pass

    class _Recorded(StepRecording, _Base):
        step_clock_ns = staticmethod(time.monotonic_ns)

        @staticmethod
        def device_event(event=None):
            return event or SimpleNamespace(query=lambda: True, elapsed_time=lambda _: 1.0)

    monkeypatch.setenv(ENV, str(tmp_path / "real"))
    runner = _Recorded(0, _config())
    assert (runner._ipc_drain is not None) == on
    tx.retired.reap()  # before any forward: stale
    for b in batches:
        assert runner.forward(b) == "ran"
    runner.exit()
    steps = read(tmp_path / "real")[0]
    assert len(steps) == len(batches)
    keys = {"t_ipc_send_ns", "t_ipc_recv_ns", "pp_ipc", "pp_ipc_mode", "pp_ipc_stale"}
    if not on:
        assert not any(keys & set(s) for s in steps)
        return
    assert steps[0]["pp_ipc_stale"] == 1 and all("pp_ipc_stale" not in s for s in steps[1:])
    for i, s in enumerate(steps):
        assert s["t_enter_ns"] <= s["t_ipc_send_ns"][0] <= s["t_ipc_recv_ns"][1] <= s["t_exit_ns"]
        assert {e["frame"] for e in s["pp_ipc"] if e["end"]} == {i}
    assert steps[0]["pp_ipc_mode"]["_Rotating.record"] == "replica"


def test_real_targets_match_the_stamps():
    """ATOM's pp_ipc at this tree: the replicas' sources are the pinned ones, the signatures the wrappers take, and
    send / recv reach `_recv_obj` by its module global and the reap by `self.retired.reap()`."""
    for key, fn in (("_Rotating.record", pp_ipc._Rotating.record), ("_Opened.wait", pp_ipc._Opened.wait)):
        assert hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == pp_ipc_stamps.PINNED[key]
    p = lambda f: list(inspect.signature(f).parameters)  # noqa: E731
    assert p(pp_ipc._Rotating.record) == ["self", "k", "stream"]
    assert p(pp_ipc._Opened.wait) == ["self", "k", "handle", "stream"]
    assert p(pp_ipc.PPIpcSender.send) == ["self", "it", "aux"] and p(pp_ipc.PPIpcReceiver.recv) == ["self"]
    assert p(pp_ipc._recv_obj) == ["src", "group"] and p(pp_ipc._Retired.reap) == ["self"]
    send, recv = inspect.getsource(pp_ipc.PPIpcSender.send), inspect.getsource(pp_ipc.PPIpcReceiver.recv)
    assert "_recv_obj(self.dst, self.group)" in send and "_recv_obj(self.src, self.group)" in recv
    assert "self.retired.reap()" in send and "self.retired.reap()" in recv
    assert pp_ipc.PPIpcSender.send.__globals__ is vars(pp_ipc)


def _frames(n):
    tx, rx = _ends()
    t0 = time.perf_counter_ns()
    for _ in range(n):
        _frame(tx, rx)
        pp_ipc_stamps.drain()
    return (time.perf_counter_ns() - t0) / n


def test_host_overhead_per_frame():
    """Host time the stamps add a frame (one send + one recv: 7-8 events, 2 fields, one drain), torch and gloo being
    stand-ins (on a GPU each stand-in is one HIP call or one gloo receive, untouched by the stamps)."""
    n, reps = 3000, 7
    base = [_frames(n) for _ in range(reps)]
    pp_ipc_stamps.patch(pp_ipc)
    stamped = [_frames(n) for _ in range(reps)]
    tx, rx = _ends()
    events, size = [], []
    for _ in range(96):
        _frame(tx, rx)
        line = pp_ipc_stamps.drain()
        events.append(len(line["pp_ipc"]))
        size.append(len(json.dumps(line)))
    per_frame = statistics.mean(events)
    over_us = (statistics.median(stamped) - statistics.median(base)) / 1000
    out = {"frames": n, "reps": reps, "base_ns_median": statistics.median(base),
           "stamped_ns_median": statistics.median(stamped), "overhead_us_per_frame": round(over_us, 2),
           "events_per_frame": round(per_frame, 2), "overhead_us_per_event": round(over_us / per_frame, 3),
           "overhead_us_min_based": round((min(stamped) - min(base)) / 1000, 2),
           "line_bytes_per_frame_mean": round(statistics.mean(size), 1)}
    dest = os.environ.get("PPIPC_BENCH_OUT")
    if dest:
        Path(dest).write_text(json.dumps(out, indent=1) + "\n")
    print(out)
    assert over_us < 200
