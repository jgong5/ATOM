# SPDX-License-Identifier: MIT
"""Item 60 tests for atom.compass.parity.pp_ipc_reap (COMPASS_PP_IPC_REAP=1 with COMPASS_PP_IPC_STAMPS=1). CPU only:
ATOM's own `atom.distributed.pp_ipc` ends run on a stand-in torch whose events log every HIP-side call, their
destroy (``THCPEvent_dealloc``) included, and on stand-in gloo calls."""

import ast
import gc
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
from atom.compass.parity import ENV, StepRecording, pp_ipc_reap, pp_ipc_stamps, read, save_segs
from atom.distributed import pp_ipc
from atom.utils import forward_context
from tests.compass.test_parity_record import GRAPHABLE, LADDER, _config, _drive

REPO = Path(pp_ipc.__file__).resolve().parents[2]
#: sha256 of atom/compass/parity/pp_ipc_stamps.py at cd909296f (item 59), which item 60 leaves as it is.
ITEM59_STAMPS_SHA = "b30669b0b1f94e6b04cb270406a801c1d5208a26047866d5acc42715fcf11d9c"


def _all_done(ev):
    return True


class Ev:
    """torch.cuda.Event's surface pp_ipc reaches, each HIP-side call logged in `LOG`, its destroy too. A fence (not
    interprocess) answers its query with `DONE(fence)`; `NOW` is the frame `_frame` is in."""

    LOG: list = []
    n = 0
    NOW = 0
    DONE = _all_done

    def __init__(self, interprocess=False, enable_timing=False, handle=None, blocking=False):
        Ev.n += 1
        self.id, self.ipc, self.asked, self.born = Ev.n, interprocess, 0, Ev.NOW
        Ev.LOG.append(("create", self.id, interprocess, handle))

    def ipc_handle(self):
        Ev.LOG.append(("ipc_handle", self.id))
        return f"h{self.id}".encode()

    def record(self, stream=None):
        Ev.LOG.append(("record", self.id, getattr(stream, "name", None)))

    def query(self):
        self.asked += 1
        done = bool(self.ipc or Ev.DONE(self))
        Ev.LOG.append(("query", self.id, done))
        return done

    def synchronize(self):
        Ev.LOG.append(("sync", self.id))

    @classmethod
    def from_ipc_handle(cls, device, handle):
        Ev.LOG.append(("open", device, handle))
        return cls(interprocess=True, handle=handle)

    def __del__(self):
        Ev.LOG.append(("destroy", self.id))


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_event(self, event):
        Ev.LOG.append(("wait_event", self.name, event.id))

    def wait_stream(self, other):
        Ev.LOG.append(("wait_stream", self.name, other.name))


class Probe:
    """A recorded forward's launch event (weakly referable, as torch.cuda.Event): its queries logged apart."""

    LOG: list = []

    def __init__(self, done=False):
        self.done = done

    def query(self):
        Probe.LOG.append(self.done)
        return self.done

    def elapsed_time(self, other):
        return 1.0


CUR = Stream("cur")
fake_torch = SimpleNamespace(cuda=SimpleNamespace(Event=Ev, current_stream=lambda: CUR))


class Rows:
    shape = (4, 8)


GLOO: list = []
SENT: list = []


def _gloo_recv(src, group):
    return GLOO.pop(0)


def _gloo_send(obj, dst, group, blocking=True):
    SENT.append(obj)


def _clean():
    gc.collect()
    Ev.LOG.clear()
    Ev.n = Ev.NOW = 0
    Ev.DONE = _all_done
    Probe.LOG.clear()
    GLOO.clear()
    SENT.clear()


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    monkeypatch.setattr(pp_ipc, "torch", fake_torch)
    monkeypatch.setattr(pp_ipc, "_recv_obj", _gloo_recv)
    monkeypatch.setattr(pp_ipc, "_send_obj", _gloo_send)
    _clean()
    yield
    pp_ipc_reap._reset()
    pp_ipc_stamps._reset()
    _clean()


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
    Ev.NOW += 1
    if tx.sent >= pp_ipc.SLOTS:
        assert SENT[0]["slot"] == tx.sent % pp_ipc.SLOTS
        GLOO.append(SENT.pop(0))
    tx.send(SimpleNamespace(tensors={"hidden_states": Rows(), "residual": Rows()}), None)
    GLOO.append(SENT.pop())
    rx.recv()


def _scenario(n, done, stamped, probe=None):
    """`n` frames with fences answering `done`; the HIP-side call log, the ends' final state, the drained lines."""
    _clean()
    Ev.DONE = done
    if stamped:
        pp_ipc_stamps.patch(pp_ipc)
        assert pp_ipc_reap.patch(pp_ipc) == "replica"
    tx, rx = _ends()
    lines = []
    for f in range(n):
        if probe is not None:
            pp_ipc_reap.note_forward(probe, 1000 + f)
        _frame(tx, rx)
        pp_ipc_reap.note_forward(None)
        lines.append(pp_ipc_stamps.drain())
    state = (tx.sent, tx.ready.uses, tx.ready.created, [e.id for e in tx.ready.events],
             [e.id for e in tx.consumed.events], [(e.id, f.id) for e, f in tx.retired.items], rx.consumed.uses,
             rx.consumed.created, [e.id for e in rx.ready.events], [(e.id, f.id) for e, f in rx.retired.items])
    log = list(Ev.LOG)
    del tx, rx
    gc.collect()
    pp_ipc_reap._reset()
    pp_ipc_stamps._reset()
    return log, state, lines


# Fences done at once (each pair freed inside the replacing record / wait); done only every 5th frame, so a reap
# frees several pairs; never done, with ATOM's overflow cap at 2 (the popped pair's event freed before the sync).
SCENARIOS = {
    "prompt": (150, _all_done, None),
    "backlog": (150, lambda ev: Ev.NOW % 5 == 0 and Ev.NOW > ev.born, None),
    "overflow": (150, lambda ev: False, 2),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_replica_makes_atoms_calls_in_atoms_order(monkeypatch, name):
    """The stamped ends (item 59's stamps + this replica, probe on) make the same HIP-side calls on the same objects
    in the same order as ATOM's own methods, destroys included: fence then event, last pair first; on overflow the
    event freed before the fence's synchronize, the fence after it. Same handles, same final state."""
    n, done, cap = SCENARIOS[name]
    if cap is not None:
        monkeypatch.setattr(pp_ipc, "_RETIRED_MAX", cap)
    plain = _scenario(n, done, False)
    stamped = _scenario(n, done, True, probe=Probe(done=True))
    assert stamped[0] == plain[0] and stamped[1] == plain[1]
    log = plain[0]
    ipc = {x[1] for x in log if x[0] == "create" and x[2]}
    destroys = [x[1] for x in log if x[0] == "destroy"]
    events = [e for x in stamped[2] for e in x.get("pp_ipc", ()) if e["ev"] == "destroy"]
    assert events and Probe.LOG  # the probe ran; its queries are not HIP-side calls of the ends
    assert len(events) == len([i for i in destroys if i in ipc]) == len([i for i in destroys if i not in ipc])
    if name == "overflow":
        syncs = [i for i, x in enumerate(log) if x[0] == "sync"]
        assert syncs and all(e["at"] == "max" for e in events) and len(syncs) == len(events)
        for i in syncs:  # the popped event destroyed just before the fence's sync, the fence just after
            assert log[i - 1][0] == "destroy" and log[i - 1][1] in ipc and log[i + 1] == ("destroy", log[i][1])
        return
    assert not any(x[0] == "sync" for x in log)
    # Per pair the fence (created at the retirement, so after its event) first, then the event.
    assert all(a not in ipc and b in ipc and b < a for a, b in zip(destroys[::2], destroys[1::2]))
    if name == "backlog":  # several pairs a reap, freed last first: fences in falling order
        multi = [e for e in events if e["i"][1] >= 2]
        assert multi and {e["at"] for e in events} >= {"reap"}
        runs = [destroys[i:i + 4:2] for i in range(0, len(destroys) - 2, 2)]
        assert any(a > b for a, b in runs)
    else:
        assert {e["at"] for e in events} == {"add"}


def test_destroy_events_name_the_retirement():
    """Each destroy event: where (end, frame, at, i), the event's own role and slot, its retirement (end, frame, host
    time, created / opened), host spans in order, the device probe at entry and return (on probed frames only).
    Fences born on even frames are done at their first query (the pair freed inside the replacing record / wait),
    the others at their second (mostly at the next send / recv entry)."""
    Ev.DONE = lambda ev: ev.born % 2 == 0 or ev.asked > 1
    pp_ipc_stamps.patch(pp_ipc)
    pp_ipc_reap.patch(pp_ipc)
    tx, rx = _ends()
    probe = Probe(done=False)
    lines = []
    for f in range(150):
        if f % 2 == 0:
            pp_ipc_reap.note_forward(probe, 7000 + f)
        _frame(tx, rx)
        pp_ipc_reap.note_forward(None)
        lines.append(pp_ipc_stamps.drain())
    assert lines[0]["pp_ipc_mode"]["_Retired.reap"] == "replica"
    kinds = {("tx", "ready"): "created", ("tx", "consumed"): "opened", ("rx", "ready"): "opened",
             ("rx", "consumed"): "created"}
    seen, n = set(), 0
    for f, line in enumerate(lines):
        for e in line.get("pp_ipc", ()):
            if e["ev"] == "reap":
                assert e["t"][0] <= e["t_query"][0] <= e["t_query"][1] <= e["t"][1]
            if e["ev"] != "destroy":
                continue
            n += 1
            of = e["of"]
            assert e["frame"] == f and e["at"] in ("reap", "add") and 0 <= e["i"][0] < e["i"][1]
            assert of["kind"] == kinds[(of["end"], e["role"])] and e["k"] == of["frame"] % 3
            assert of["frame"] <= f and of["t"] <= e["t"][0]
            assert e["t"][0] <= e["t_fence"][0] <= e["t_fence"][1] <= e["t_event"][0] <= e["t_event"][1] <= e["t"][1]
            if f % 2 == 0:
                assert e["dev"] == [False, False] and e["dev_t"] == 7000 + f
            else:
                assert "dev" not in e and "dev_t" not in e
            seen.add((e["end"], e["at"], of["end"], e["role"]))
    assert n >= 12
    # Both ends free retired events at their own reap and inside a replacing record / wait, all four roles.
    assert {(s[0], s[1]) for s in seen} == {("tx", "reap"), ("tx", "add"), ("rx", "reap"), ("rx", "add")}
    assert {(s[2], s[3]) for s in seen} == set(kinds)
    assert set(pp_ipc_reap._ORIGIN) == {id(e) for e, _ in tx.retired.items + rx.retired.items}


def test_probe_is_weak_and_never_outlives_its_owner():
    """`note_forward` keeps no reference: the probe's event dies when its last owner drops it, the probe is None
    then; an object without weak references gives no probe; None clears it."""
    probe = Probe(done=True)
    refs = sys.getrefcount(probe)
    pp_ipc_reap.note_forward(probe, 5)
    assert sys.getrefcount(probe) == refs and pp_ipc_reap._probe() is True and pp_ipc_reap._PROBE[1] == 5
    assert sys.getrefcount(probe) == refs
    del probe
    assert pp_ipc_reap._probe() is None
    pp_ipc_reap.note_forward(SimpleNamespace(query=lambda: True), 6)
    assert pp_ipc_reap._probe() is None
    pp_ipc_reap.note_forward(None)
    assert pp_ipc_reap._PROBE == [None, None]


def test_switch_and_refusals(monkeypatch):
    """Unset / 0: off, nothing patched. 1 needs COMPASS_PP_IPC_STAMPS=1; any other value is refused."""
    reap, add = pp_ipc._Retired.__dict__["reap"], pp_ipc._Retired.__dict__["add"]
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    for value in (None, "", "0"):
        if value is None:
            monkeypatch.delenv(pp_ipc_reap.ENV, raising=False)
        else:
            monkeypatch.setenv(pp_ipc_reap.ENV, value)
        assert pp_ipc_reap.install("rec", pp_ipc) is False and parity._ipc_probe() is None
        assert pp_ipc._Retired.__dict__["reap"] is reap and pp_ipc._Retired.__dict__["add"] is add
    monkeypatch.setenv(pp_ipc_reap.ENV, "1")
    monkeypatch.delenv(pp_ipc_stamps.ENV, raising=False)
    with pytest.raises(ValueError, match="without COMPASS_PP_IPC_STAMPS=1"):
        pp_ipc_reap.install("rec", pp_ipc)
    assert parity._ipc_probe() is None and not pp_ipc_reap._PATCHED
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    for value in ("2", "yes", "on"):
        monkeypatch.setenv(pp_ipc_reap.ENV, value)
        with pytest.raises(ValueError, match="is refused: 1"):
            pp_ipc_reap.install("rec", pp_ipc)
    assert not pp_ipc_reap._PATCHED and not pp_ipc_stamps._PATCHED
    monkeypatch.setenv(pp_ipc_reap.ENV, "1")
    assert pp_ipc_reap.install("rec") is True and pp_ipc_stamps._MODE["_Retired.reap"] == "replica"
    assert pp_ipc._Retired.reap._compass_ipc == "replica" and pp_ipc._Retired.add.__wrapped__ is add
    assert parity._ipc_probe() is pp_ipc_reap.note_forward
    assert pp_ipc_reap.install("rec") is True and len(pp_ipc_reap._PATCHED) == 2  # once
    pp_ipc_reap._reset()
    pp_ipc_stamps._reset()
    assert pp_ipc._Retired.__dict__["reap"] is reap and pp_ipc._Retired.__dict__["add"] is add


def test_off_leaves_item59_byte_identical():
    """Switch unset or 0 (item 59's on): pp_ipc_reap is never imported, item 59's module is the cd909296f file byte
    for byte and patches exactly what it did (its own reap wrapper, add untouched, no mode key), the recorder's probe
    is None; runner.py and the recorder import pp_ipc_reap only under the switch."""
    assert hashlib.sha256(Path(pp_ipc_stamps.__file__).read_bytes()).hexdigest() == ITEM59_STAMPS_SHA
    env = {k: v for k, v in os.environ.items() if k != pp_ipc_reap.ENV}
    code = textwrap.dedent("""
        import sys
        from atom.compass import parity
        from atom.compass.parity import pp_ipc_stamps
        from atom.distributed import pp_ipc
        reap, add = pp_ipc._Retired.__dict__["reap"], pp_ipc._Retired.__dict__["add"]
        assert pp_ipc_stamps.install("rec") is True
        assert parity._ipc_probe() is None and parity.StepRecording._ipc_probe is None
        assert "atom.compass.parity.pp_ipc_reap" not in sys.modules
        now = pp_ipc._Retired.__dict__["reap"]
        assert now.__wrapped__ is reap and now.__code__ is pp_ipc_stamps._reap(reap).__code__
        assert pp_ipc._Retired.__dict__["add"] is add and len(pp_ipc_stamps._PATCHED) == 7
        assert "_Retired.reap" not in pp_ipc_stamps._MODE and not hasattr(now, "_compass_ipc")
        print("OFF-OK")
    """)
    for value in (None, "0"):
        run_env = {**env, "PYTHONPATH": str(REPO), pp_ipc_stamps.ENV: "1"}
        if value is not None:
            run_env[pp_ipc_reap.ENV] = value
        out = subprocess.run([sys.executable, "-c", code], env=run_env, cwd=REPO, capture_output=True, text=True,
                             timeout=300)
        assert "OFF-OK" in out.stdout, out.stderr
    tree = ast.parse((REPO / "atom/compass/parity/runner.py").read_text())
    imports = [n for n in ast.walk(tree)
               if isinstance(n, ast.ImportFrom) and any(a.name == "pp_ipc_reap" for a in n.names)]
    guarded = [n for node in ast.walk(tree)
               if isinstance(node, ast.If) and "COMPASS_PP_IPC_REAP" in ast.unparse(node.test)
               for n in ast.walk(node) if n in imports]
    assert len(imports) == 1 and guarded == imports
    fn = inspect.getsource(parity._ipc_probe)
    assert fn.index('"COMPASS_PP_IPC_REAP") != "1"') < fn.index("import pp_ipc_reap")


def test_source_mismatch_keeps_item59_reap():
    """A `reap` whose source is not the pinned one: nothing of this module is patched, item 59's reap stamps stay."""
    pp_ipc_stamps.patch(pp_ipc)
    item59 = pp_ipc._Retired.__dict__["reap"]
    add = pp_ipc._Retired.__dict__["add"]
    assert pp_ipc_reap.patch(pp_ipc, pinned={"_Retired.reap": "0" * 64}) == "wrap"
    assert pp_ipc._Retired.__dict__["reap"] is item59 and pp_ipc._Retired.__dict__["add"] is add
    tx, rx = _ends()
    lines = []
    for _ in range(60):
        _frame(tx, rx)
        lines.append(pp_ipc_stamps.drain())
    evs = [e for x in lines for e in x.get("pp_ipc", ())]
    assert not any(e["ev"] == "destroy" or "t_query" in e for e in evs) and any(e["ev"] == "reap" for e in evs)
    assert lines[0]["pp_ipc_mode"]["_Retired.reap"] == "wrap"


def test_real_target_matches_the_replica():
    """ATOM's pp_ipc at this tree: `reap`'s source is the pinned one, `add`'s signature as wrapped, and the
    retirements are where the replica's origin looks for them (the slot still holds the old event at `add`)."""
    src = inspect.getsource(pp_ipc._Retired.reap)
    assert hashlib.sha256(src.encode()).hexdigest() == pp_ipc_reap.PINNED["_Retired.reap"]
    assert list(inspect.signature(pp_ipc._Retired.add).parameters) == ["self", "event", "stream"]
    assert "self.retired.add(self.events[k], stream)" in inspect.getsource(pp_ipc._Rotating.record)
    assert "self.retired.add(self.events[k], stream)" in inspect.getsource(pp_ipc._Opened.wait)
    assert "self.reap()" in inspect.getsource(pp_ipc._Retired.add)
    assert pp_ipc._Retired.reap.__globals__ is vars(pp_ipc)
    from atom.kv_transfer.offload import atom_lmcache_staging

    fence = atom_lmcache_staging.fence_submitted_work
    assert hashlib.sha256(inspect.getsource(fence).encode()).hexdigest() == save_segs.FENCE_PINNED


class _SegLog:
    """save_segs' line sink: each line, and how many HIP-side calls were logged when it came."""

    def __init__(self):
        self.lines, self.at = [], []

    def emit(self, line):
        self.lines.append(line)
        self.at.append(len(Ev.LOG))


@pytest.mark.parametrize("mode", ["off", "on", "no_stamps", "mismatch"])
def test_fence_split_keeps_atoms_calls(monkeypatch, mode):
    """Under COMPASS_PP_IPC_REAP=1 (with COMPASS_PP_IPC_STAMPS=1) save_segs' fence wrapper runs its replica of ATOM's
    fence: the same HIP-side calls in the same order (event made, recorded, synchronized, freed at the return), and
    the copy line gets t_rec_ns / t_sync_ns between t_fence_ns and t_ret_ns, the event freed before the line. Off,
    without item 59's switch, or with another fence source: ATOM's own fence and item 54's line."""
    from atom.kv_transfer.offload import atom_lmcache_staging as staging

    monkeypatch.setattr(staging, "torch", fake_torch)
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    monkeypatch.setenv(pp_ipc_reap.ENV, "1")
    if mode == "off":
        monkeypatch.delenv(pp_ipc_reap.ENV)
    if mode == "no_stamps":
        monkeypatch.delenv(pp_ipc_stamps.ENV)
    if mode == "mismatch":
        monkeypatch.setattr(save_segs, "FENCE_PINNED", "0" * 64)
    original, stream = staging.fence_submitted_work, Stream("kv")
    original(stream)
    plain = list(Ev.LOG)
    assert [x[0] for x in plain] == ["create", "record", "sync", "destroy"]
    _clean()
    wrapped = save_segs._fence(original)
    log = _SegLog()
    save_segs._tls.seg = {"op": "save", "t_slots_ns": None, "t_enter_ns": 0, "_log": log}
    try:
        assert wrapped(stream) is None
    finally:
        save_segs._tls.seg = None
    assert Ev.LOG == plain and len(log.lines) == 1 and log.at == [len(plain)]
    line = log.lines[0]
    if mode != "on":
        assert not {"t_rec_ns", "t_sync_ns"} & set(line)
        return
    assert line["t_fence_ns"] <= line["t_rec_ns"] <= line["t_sync_ns"] <= line["t_ret_ns"]
    wrapped(stream)  # outside a segment: ATOM's own fence, no line
    assert len(log.lines) == 1


@pytest.mark.parametrize("on", [False, True])
def test_step_lines_carry_destroys_only_under_the_switch(tmp_path, monkeypatch, on):
    """A recorded runner (StepRecording) whose model call sends and receives: under both switches its lines carry
    the destroys with the probe on that forward's launch event (dev_t = its t_launch_event_ns), cleared after the
    model call; with item 59's switch only, item 59's lines and no probe."""
    batches = _drive(tmp_path / "simulated", monkeypatch, {0: [0]})[0][0]
    monkeypatch.setattr(pp_ipc, "EVENT_USES", 1)  # a replacement on every use
    Ev.DONE = lambda ev: ev.id % 2 == 0 or ev.asked > 1
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    pp_ipc_stamps.install(None, pp_ipc)
    if on:
        monkeypatch.setenv(pp_ipc_reap.ENV, "1")
        pp_ipc_reap.install(None, pp_ipc)
    else:
        monkeypatch.delenv(pp_ipc_reap.ENV, raising=False)
    tx, rx = _ends()
    seen = []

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
            seen.append(pp_ipc_reap._PROBE[1])
            for _ in range(4):
                _frame(tx, rx)
            return "ran"

        def exit(self):
            pass

    class _Recorded(StepRecording, _Base):
        step_clock_ns = staticmethod(time.monotonic_ns)

        @staticmethod
        def device_event(event=None):
            return event or Probe(done=True)

    monkeypatch.setenv(ENV, str(tmp_path / "real"))
    runner = _Recorded(0, _config())
    assert (runner._ipc_probe is not None) == on
    for b in batches:
        assert runner.forward(b) == "ran"
        assert pp_ipc_reap._PROBE == [None, None]
    runner.exit()
    steps = read(tmp_path / "real")[0]
    assert len(steps) == len(batches)
    destroys = [(s, e) for s in steps for e in s["pp_ipc"] if e["ev"] == "destroy"]
    if not on:
        assert not destroys and seen == [None] * len(batches)
        assert "_Retired.reap" not in steps[0]["pp_ipc_mode"]
        assert not any("t_query" in e for s in steps for e in s["pp_ipc"])
        return
    assert seen == [s["t_launch_event_ns"] for s in steps]
    assert destroys and steps[0]["pp_ipc_mode"]["_Retired.reap"] == "replica"
    for s, e in destroys:
        assert e["dev"] == [True, True] and e["dev_t"] == s["t_launch_event_ns"]


def _frames(n):
    tx, rx = _ends()
    t0 = time.perf_counter_ns()
    for _ in range(n):
        _frame(tx, rx)
        pp_ipc_stamps.drain()
    return (time.perf_counter_ns() - t0) / n


class _Light:
    """A stand-in event for timing: query only, nothing logged."""

    __slots__ = ("__weakref__",)

    def query(self):
        return True


def _reaps(reps, pairs, probe):
    """Median ns of one standalone reap that frees `pairs` pairs, over `reps` reaps."""
    out = []
    for _ in range(reps):
        r = pp_ipc._Retired()
        r.items = [(_Light(), _Light()) for _ in range(pairs)]
        pp_ipc_reap.note_forward(probe, 1)
        t0 = time.perf_counter_ns()
        r.reap()
        out.append(time.perf_counter_ns() - t0)
        pp_ipc_reap.note_forward(None)
        pp_ipc_stamps.drain()
    return statistics.median(out)


class _LightFence:
    """A stand-in fence event for timing: nothing logged."""

    def __init__(self, blocking=False):
        pass

    def record(self, stream):
        pass

    def synchronize(self):
        pass


class _NullLog:
    def emit(self, line):
        pass


def _fences(wrapped, reps):
    """Median ns of one save_segs-stamped fence (in a segment), over `reps` batches of 200."""
    out, log = [], _NullLog()
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        for _ in range(200):
            save_segs._tls.seg = {"op": "save", "t_slots_ns": None, "t_enter_ns": 0, "_log": log}
            wrapped(None)
        out.append((time.perf_counter_ns() - t0) / 200)
    save_segs._tls.seg = None
    return statistics.median(out)


def test_host_overhead(monkeypatch):
    """Host time the destroy stamps add, torch being a stand-in (on a GPU each stand-in call is one HIP call, untouched
    by the stamps; the probe adds one hipEventQuery at a pair's entry and one at its return, not timed here): per
    pair freed (one standalone reap of 8 pairs, probe off / on) and per frame (one send + one recv, ATOM's event
    cadence), both against item 59's stamps alone; and per save_segs fence, the record / synchronize split on vs off."""
    from atom.kv_transfer.offload import atom_lmcache_staging as staging

    monkeypatch.setattr(staging, "torch", SimpleNamespace(cuda=SimpleNamespace(Event=_LightFence)))
    monkeypatch.delenv(pp_ipc_reap.ENV, raising=False)
    fence_off = _fences(save_segs._fence(staging.fence_submitted_work), 200)
    monkeypatch.setenv(pp_ipc_stamps.ENV, "1")
    monkeypatch.setenv(pp_ipc_reap.ENV, "1")
    fence_on = _fences(save_segs._fence(staging.fence_submitted_work), 200)
    reps, pairs = 4000, 8
    base = _reaps(reps, pairs, None)
    pp_ipc_stamps.patch(pp_ipc)
    item59 = _reaps(reps, pairs, None)
    pp_ipc_reap.patch(pp_ipc)
    no_probe = _reaps(reps, pairs, None)
    probe = _Light()
    with_probe = _reaps(reps, pairs, probe)
    pp_ipc_reap._reset()
    n, r = 3000, 7
    frames59 = [_frames(n) for _ in range(r)]
    pp_ipc_reap.patch(pp_ipc)
    frames60 = [_frames(n) for _ in range(r)]
    tx, rx = _ends()
    destroys, size = 0, []
    for _ in range(480):
        _frame(tx, rx)
        line = pp_ipc_stamps.drain()
        destroys += sum(e["ev"] == "destroy" for e in line.get("pp_ipc", ()))
        size.append(len(json.dumps(line)))
    f59, f60 = statistics.median(frames59), statistics.median(frames60)
    out = {"reap_pairs": pairs, "reps": reps, "reap_ns_atom": base, "reap_ns_item59": item59,
           "reap_ns_item60_no_probe": no_probe, "reap_ns_item60_probe": with_probe,
           "us_per_pair_vs_item59_no_probe": round((no_probe - item59) / pairs / 1000, 3),
           "us_per_pair_vs_item59_probe": round((with_probe - item59) / pairs / 1000, 3),
           "frames": n, "frame_ns_item59": f59, "frame_ns_item60": f60,
           "us_per_frame_vs_item59": round((f60 - f59) / 1000, 3),
           "destroys_per_frame": round(destroys / 480, 3), "line_bytes_per_frame_mean": round(statistics.mean(size), 1),
           "fence_ns_item54": fence_off, "fence_ns_item60_split": fence_on,
           "us_per_fence_split": round((fence_on - fence_off) / 1000, 3)}
    dest = os.environ.get("PPIPC_REAP_BENCH_OUT")
    if dest:
        Path(dest).write_text(json.dumps(out, indent=1) + "\n")
    print(out)
    assert out["us_per_pair_vs_item59_probe"] < 100 and out["us_per_frame_vs_item59"] < 200
    assert out["us_per_fence_split"] < 100
