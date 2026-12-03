# SPDX-License-Identifier: MIT
"""Item 74 tests for calseg7's stamps: `atom.compass.parity.corestamps` (ATOM_STAMP_LOOKUP / _LOAD / _HEAD)
and `atom.compass.parity.headstamps` (COMPASS_PARITY_HEADSTAMPS). CPU only: ATOM's own classes run with
stand-in collaborators; device events, streams and the send path's torch calls are stand-ins.

- off: with every switch unset nothing is imported and no ATOM function changes;
- each replica is the function it copies plus lines marked ``# STAMP`` (and the one line each names as
  replaced), and its pin is the sha of the function in this tree;
- per group: the stamps a scripted run produces, in order, with their fields; the stamp file parses."""

import collections
import functools
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass.parity import corestamps as cst
from atom.compass.parity import headstamps as hst
from atom.distributed import pp_transport as pt
from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
from atom.kv_transfer.offload import chunked_scheduler as cs
from atom.kv_transfer.offload.mooncake_store import async_lookup as al
from atom.kv_transfer.offload.mooncake_store import scheduler as ms
from atom.model_engine import async_proc as ap
from atom.model_engine import early_load as el
from atom.model_engine import pp_engine_core as pe
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus

REPO = Path(cst.__file__).resolve().parents[3]
TOUCHED = (
    al.AsyncStoreLookup, ms._StoreLookup, ms.MooncakeStoreOffloadScheduler, ms.KVStoreOffloadScheduler,
    cs.ChunkedOffloadSchedulerBase, Scheduler, el.EarlyLoadState, ap.AsyncIOProcManager, ap.AsyncIOProc,
    pe.PPEngineCoreProc, pt.PPStageTransport,
)


@pytest.fixture
def clean(tmp_path, monkeypatch):
    """Every class the installs touch restored after the test, the modules' state reset, a stamp dir."""
    saved = [(cls, dict(vars(cls))) for cls in TOUCHED]
    monkeypatch.setenv(cst.DIR_ENV, str(tmp_path))
    yield tmp_path
    for cls, before in saved:
        for name in list(vars(cls)):
            if name not in before:
                delattr(cls, name)
        for name, value in before.items():
            if vars(cls).get(name) is not value and not name.startswith("__"):
                setattr(cls, name, value)
    cst._SINK, cst._INSTALLED = None, False
    cst.REPLICAS.clear()
    for d in (cst._SUBMIT_AT, cst._SEEN, cst._PASSES, cst._KEYS_SID, cst._ARMED, cst._GATE, cst._LIMIT):
        d.clear()
    cst._EL.update(out=None, stop=None, len=-1, first=None, beyond_at=0, idle=0, idle_at=0, counts=None, prune_at=0)
    cst._EARLY.clear()
    cst._DETACHED.clear()
    cst._TICK[0] = 0
    cst._HEAD.update(core=None, frame=0, launch=0, done=0, sent=0, steps=0, if0=0, l0=0)
    cst._HEAD["in"] = False
    cst._FOLD.update(hs_n=0, hs_ns=0, hs_at=0, calls={}, calls_at=0)
    cst._TK.update(loads=0, el=0, idle=0, idle_at=0)
    cst._T.__dict__.clear()
    hst.MODE.clear()
    hst._SYNCS.clear()
    hst._RPC.clear()
    hst._IDLE[:] = [0, 0]
    hst._COUNT.update(tasks=0, steps=0, steps_rpc=0, steps_syncs=0, syncs=0)
    hst._FIELDS.clear()
    hst._SPANS.clear()
    hst._PROBE[0] = None


def _install(monkeypatch, lookup=False, load=False, head=False, role="P"):
    monkeypatch.setattr(cst, "_ST_LOOKUP", lookup)
    monkeypatch.setattr(cst, "_ST_LOAD", load)
    monkeypatch.setattr(cst, "_ST_HEAD", head)
    monkeypatch.setattr(cst, "_role", lambda config: role)
    config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_rank=0, data_parallel_rank=0))
    return cst.install(config)


def _lines(directory):
    cst._SINK.flush()
    (path,) = Path(directory).glob("stamps.*.jsonl")
    return [json.loads(x) for x in path.read_text().splitlines()]


def _evs(lines, *names):
    return [x for x in lines if x["ev"] in names]


# -- off ------------------------------------------------------------------------------------------------

OFF_SCRIPT = r"""
import sys, os
from types import SimpleNamespace
for k in ("ATOM_STAMP_LOOKUP", "ATOM_STAMP_LOAD", "ATOM_STAMP_HEAD", "COMPASS_PARITY_HEADSTAMPS"):
    assert k not in os.environ, k
from atom.compass import run
from atom.kv_transfer.offload.mooncake_store import async_lookup as al, scheduler as ms
from atom.model_engine.scheduler import Scheduler
from atom.model_engine import async_proc as ap, pp_engine_core as pe
classes = (al.AsyncStoreLookup, ms._StoreLookup, ms.MooncakeStoreOffloadScheduler, Scheduler,
           ap.AsyncIOProcManager, ap.AsyncIOProc, pe.PPEngineCoreProc)
before = [dict(vars(c)) for c in classes]
with run.engine(SimpleNamespace()):
    pass
after = [dict(vars(c)) for c in classes]
assert all(a == b for a, b in zip(before, after)), "a class changed"
bad = [m for m in ("atom.compass.parity.corestamps", "atom.compass.parity.headstamps") if m in sys.modules]
assert not bad, bad
print("OFF OK")
"""


def test_off_installs_nothing():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ATOM_STAMP_", "COMPASS_PARITY_HEAD"))}
    env.pop("ATOM_COMPASS_PARITY_RECORD", None)
    env.pop("COMPASS_KEEP_COMPILED", None)
    env["PYTHONPATH"] = str(REPO)
    got = subprocess.run(
        [sys.executable, "-c", OFF_SCRIPT], env=env, cwd=REPO, capture_output=True, text=True, timeout=300
    )
    assert got.returncode == 0, got.stderr[-3000:]
    assert "OFF OK" in got.stdout


def test_off_guards_in_source():
    runner = (REPO / "atom/compass/parity/runner.py").read_text()
    i = runner.index('if os.environ.get("COMPASS_PARITY_HEADSTAMPS") == "1":')
    assert runner.index("from atom.compass.parity import headstamps") > i
    assert runner.count("headstamps") == 3  # the comment, the import and the call, all inside the guard
    run = (REPO / "atom/compass/run/__init__.py").read_text()
    assert run.count("corestamps") == 4  # the constant's comment, the docstring, the import and the call
    assert '_CORE_STAMPS = ("ATOM_STAMP_LOOKUP", "ATOM_STAMP_LOAD", "ATOM_STAMP_HEAD")' in run
    assert tuple(cst.ENVS) == ("ATOM_STAMP_LOOKUP", "ATOM_STAMP_LOAD", "ATOM_STAMP_HEAD")


def test_decode_side_installs_nothing(clean, monkeypatch):
    assert not _install(monkeypatch, lookup=True, load=True, head=True, role="D")
    assert not list(Path(clean).glob("stamps.*"))
    assert vars(Scheduler)["schedule"].__module__ == "atom.model_engine.scheduler"


# -- replicas -------------------------------------------------------------------------------------------

REPLICAS = [
    (cst._make_query(None), al.AsyncStoreLookup._query, cst.PIN_QUERY, None),
    (cst._make_renew(None), al.AsyncStoreLookup._renew, cst.PIN_RENEW, None),
    (cst._make_renew_keys(None, None), al.AsyncStoreLookup._renew_keys, cst.PIN_RENEW_KEYS, None),
    (cst._make_ensure_pin(None), ms.MooncakeStoreOffloadScheduler._ensure_lookup_pin, cst.PIN_ENSURE_PIN,
     cst.ENSURE_PIN_REPLACED),
    (cst._make_call_func(None, None, None), ap.AsyncIOProcManager.call_func, cst.PIN_CALL_FUNC, None),
    (hst._make_get_func(None, None), ap.AsyncIOProc.get_func, hst.PIN_GET_FUNC, hst.GET_FUNC_REPLACED),
    (hst._make_staged(None, None, None, None), mc.MooncakeConnector._execute_staged_transfer, hst.PIN_STAGED, None),
    (hst._make_slot(None, None, None), mc.MooncakeConnector._write_staging_slot, hst.PIN_SLOT, None),
]


@pytest.mark.parametrize("replica,original,pin,replaced", REPLICAS, ids=[r[1].__qualname__ for r in REPLICAS])
def test_replica_is_original_plus_stamps(replica, original, pin, replaced):
    assert cst.source_sha(original) == pin, "the tree's function is not the one the replica copies"
    ours = [x for x in textwrap.dedent(inspect.getsource(replica)).splitlines(keepends=True)
            if not x.rstrip().endswith("# STAMP")]
    theirs = inspect.getsource(original)
    if replaced is not None:
        assert theirs.count(replaced) == 1
        theirs = theirs.replace(replaced, "")
    assert "".join(ours) == textwrap.dedent(theirs)


def test_replica_refused_on_another_source(clean, monkeypatch):
    def _query(self, seq, sid):  # not ATOM's
        return None

    monkeypatch.setattr(al.AsyncStoreLookup, "_query", _query)
    assert not cst.install_replica(al.AsyncStoreLookup, "_query", cst.PIN_QUERY, lambda: None, al, "q")
    assert cst.REPLICAS["q"].startswith("refused: source sha")
    assert al.AsyncStoreLookup._query is _query


def test_rehome_resolves_names_in_the_module():
    made = cst.rehome(cst._make_query(lambda *a: None), al, "_query")
    assert made.__globals__ is vars(al)
    assert made.__name__ == "_query"


# -- group A --------------------------------------------------------------------------------------------


class _Client:
    def __init__(self, codes):
        self.codes, self.asked = codes, []

    def exists(self, asked):
        self.asked.append(len(asked))
        return [0] + [self.codes] * (len(asked) - 1)


def _store():
    store = object.__new__(ms._StoreLookup)
    pool = ms._PoolLookups(SimpleNamespace(master="m0"))
    pool.client = _Client(1)
    store._pools = [pool]
    return store


def _backend(store):
    """A Store lookup backend over `store`'s real ``_ask`` / ``_exists_on``."""

    class Backend:
        def lookup(self, seq, lookup_id=None):
            ms._StoreLookup.lookup(store, seq, lookup_id)
            return 64

        def renew(self, seq, start, end):
            return len([a for a in store._exists_on(store._pools, ["a", "b"]) if a])

        def renew_keys(self, keys):
            return sum(1 for c in store._ask(list(keys)) or () if c == 1)

        def close(self):
            pass

    return Backend()


def test_group_a_lookup_and_renewal(clean, monkeypatch):
    store = _store()

    def store_lookup(self, seq, lookup_id=None):  # ATOM's hashes the prompt; this asks three keys
        return self._ask(["k1", "k2", "k3"])

    monkeypatch.setattr(ms._StoreLookup, "lookup", store_lookup)
    assert _install(monkeypatch, lookup=True)
    assert set(cst.REPLICAS.values()) == {"ok"}, cst.REPLICAS
    lk = al.AsyncStoreLookup(_backend(store))
    seq = SimpleNamespace(id=7, num_prompt_tokens=300)
    assert lk.submit(seq, "7")
    lk.pending["7"].result(timeout=10)
    assert not lk.is_pending("7")
    lk.poll("7")  # seen once only
    assert lk.renew(seq, 0, 64) == 1
    tickets = []
    for _ in range(200):
        got = lk.renew_async("7", "i", lambda: ("x", "y"))
        tickets.append(got)
        if got != "pending":
            break
        time.sleep(0.01)
    assert tickets[-1] == "ready"
    sched = object.__new__(ms.MooncakeStoreOffloadScheduler)
    sched._lookup_client, sched._lookup_defer_since = lk, {}
    sched._perf_bump = lambda *a: None
    lk2 = al.AsyncStoreLookup(_backend(store))
    lk2.backend_slot = al._BackendSlot()
    with lk2.backend_slot.take():  # the query waits for the slot: in flight
        assert lk2.submit(SimpleNamespace(id=8, num_prompt_tokens=10), "8")
        sched._lookup_client = lk2
        s8 = SimpleNamespace(id=8)
        assert sched.lookup_pending(s8) and sched.lookup_pending(s8)
    lk2.pending["8"].result(timeout=10)
    assert not sched.lookup_pending(s8)
    sched._looked_up_at = {"9": cs.clock.now(time.monotonic)}
    s9 = SimpleNamespace(id=9)
    sched._lookup_results = {"9": (s9, 64)}
    sched._renew_before_load = lambda *a: "renewed"
    assert sched._ensure_lookup_pin(s9, "9", None) is True
    with cst._Path("admission"):
        assert lk.lookup(seq, "7") == 64
    lk.close()
    lk2.close()
    lines = _lines(clean)
    assert lines[0]["ev"] == "hdr" and lines[0]["groups"]["lookup"] and lines[0]["spec"] == cst.SPEC
    evs = [x["ev"] for x in lines if x.get("sid") == "7"]
    assert evs[:6] == ["lk_submit", "lk_start", "lk_rpc0", "lk_rpc1", "lk_answer", "lk_seen"], evs
    ans = [x for x in _evs(lines, "lk_answer") if x["sid"] == "7"][0]
    assert ans["hit"] == [1, 1, 1] and ans["cpu"] > 0  # this stand-in backend's lookup returns its _ask
    assert evs.count("lk_seen") == 1
    sub, start = _evs(lines, "lk_submit")[0], _evs(lines, "lk_start")[0]
    assert sub["tokens"] == 300 and sub["path"] == "other" and start["wait_ns"] >= 0 and start["cpu"] > 0
    rpc1 = [x for x in _evs(lines, "lk_rpc1") if x["sid"] == "7"][0]
    assert rpc1["present"] == 3 and rpc1["asked"] == 3
    assert [x["ev"] for x in lines if x["ev"].startswith("rn_") and x.get("how") != "async"][:5] == [
        "rn_submit", "rn_slot", "rn_rpc0", "rn_rpc1", "rn_end"]
    ends = _evs(lines, "rn_end")
    assert ends[0]["outcome"] == "ok" and ends[0]["held"] == 1 and ends[-1]["outcome"] == "ready"
    assert [x["via"] for x in _evs(lines, "rn_rpc0")] == ["exists_on", "ask"]
    passes = [x for x in lines if x.get("sid") == "8" and x["ev"] in ("lk_pass", "lk_clear")]
    assert [x["ev"] for x in passes] == ["lk_pass", "lk_pass", "lk_clear"] and passes[-1]["why"] == "answered"
    assert passes[1]["n"] == 2 and passes[1]["age_ns"] >= 0
    (fresh,) = _evs(lines, "rn_fresh")
    assert fresh["sid"] == "9" and fresh["age_ns"] >= 0
    (issue,) = _evs(lines, "lk_issue")
    assert issue["path"] == "admission" and issue["new"] is False and issue["hit"] == 64
    for x in lines[1:]:
        assert list(x)[:3] == ["ev", "mono", "tid"]


# -- group B --------------------------------------------------------------------------------------------


class _Seq:
    def __init__(self, i, ready=True, blocks=3):
        self.id, self.ready = i, ready
        self.status = SequenceStatus.WAITING
        self.multimodal_data, self.num_tokens, self.replay_kv_load = None, 4096, False
        self.block_table = list(range(blocks))
        self.offload_load_start_tokens = 0

    def __len__(self):
        return self.num_tokens


def _early_scheduler(seqs, running=0):
    s = object.__new__(Scheduler)
    s._early_load = el.EarlyLoadState()
    s.waiting = collections.deque(seqs)
    s.running = [object()] * running
    s._num_parked_remote_kv, s.max_num_seqs = 0, 64
    s.config = SimpleNamespace(offload_min_load_tokens=0)
    s.kv_connector = SimpleNamespace(
        supports_early_load=True, chunk_size=0, admission_ready=lambda q: True,
        lookup_would_defer=lambda q: False, lookup_ready=lambda q: q.ready,
    )
    s.block_manager = SimpleNamespace(
        kv=SimpleNamespace(num_usable_blocks=100000, num_used=100), hash_block_size=16,
        num_pool_blocks=lambda n: n // 16,
    )
    s._connector_flag = lambda name: True
    s._is_offload_prefill_resume = lambda q: False
    s._unschedulable_reason = lambda q: None
    probe = SimpleNamespace(num_cached_blocks=0)
    s._admission_probe = lambda q: (probe, None, False)
    s._query_connector_prefill_match = lambda q, skip=False: True
    s._reprobe_after_tier_answer = lambda q, p, t: p
    s._local_prefill_coalescing = False
    return s


def test_group_b_early_load_gate(clean, monkeypatch):
    def admit(self, seq, hbm_probe, needs_remote_load):  # ATOM's allocates and submits; this parks, 6 is taken back
        if seq.id == 6:
            return True  # ATOM's True for a request it took back: no load submitted
        self._early_load.note_submitted(seq)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        return True

    monkeypatch.setattr(Scheduler, "_early_load_admit", admit)
    monkeypatch.setattr(cst, "FLUSH_NS", 0)  # every tick a full pass (the requests past the scan walked each tick)
    monkeypatch.setattr(Scheduler, "_EARLY_LOAD_SCAN", 4)
    monkeypatch.setattr(Scheduler, "_EARLY_LOAD_PER_TICK", 1)
    assert _install(monkeypatch, load=True)
    seqs = [_Seq(1, ready=False), _Seq(3), _Seq(2), _Seq(4), _Seq(5), _Seq(6)]
    s = _early_scheduler(seqs)
    s._early_load.retry_at[3] = 10**6  # 3 waits for its retry tick
    assert s._early_load_tier_prefixes() == 1  # 2 parks; 4 is past the per-tick cap; 5, 6 past the scan
    assert s._early_load_tier_prefixes() == 1  # 4 parks; 2 is parked (no longer WAITING)
    s.running = [object()] * 63  # the last slot is the head's: the scan stops at its first candidate
    seqs[0].ready = True
    s.waiting.append(_Seq(7))
    assert s._early_load_tier_prefixes() == 0
    s.running = []
    monkeypatch.setattr(Scheduler, "_EARLY_LOAD_SCAN", 8)
    monkeypatch.setattr(Scheduler, "_EARLY_LOAD_PER_TICK", 8)
    s._early_load_tier_prefixes()  # tick 4: 1 parks, 5 parks, 6 is taken back (True, nothing submitted), 7 parks
    s._early_load.note_prefill(2)
    monkeypatch.setattr(cst, "FLUSH_NS", 10**9)
    s.block_manager.kv.num_used = 99_990  # tick 5: 6 is skipped for the watermark, retried 8 ticks on
    s._early_load_tier_prefixes()
    s._early_load_tier_prefixes()  # tick 6: 6 waits out its retry: folded into watermark, no el_gate
    s._early_load_tier_prefixes()  # tick 7: nothing moved: folded into el_tick_idle
    lines = _lines(clean)
    gates = [(x["sid"], x["tick"], x["reason"]) for x in _evs(lines, "el_gate")]
    assert gates == [
        ("1", 1, "lookup_not_ready"), ("3", 1, "retry_wait"), ("2", 1, "park"), ("4", 1, "tick_cap"),
        ("5", 1, "beyond_scan"), ("6", 1, "beyond_scan"),
        ("2", 2, "not_waiting"), ("4", 2, "park"),
        ("1", 3, "seq_slots"), ("3", 3, "not_reached:seq_slots"), ("2", 3, "not_reached:seq_slots"),
        ("4", 3, "not_reached:seq_slots"), ("7", 3, "beyond_scan"),
        ("1", 4, "park"), ("3", 4, "retry_wait"), ("2", 4, "not_waiting"), ("4", 4, "not_waiting"), ("5", 4, "park"),
        ("6", 4, "taken_back"), ("7", 4, "park"),
        ("1", 5, "not_waiting"), ("5", 5, "not_waiting"), ("6", 5, "watermark"), ("7", 5, "not_waiting"),
    ], gates
    ticks = _evs(lines, "el_tick")
    assert [t["tick"] for t in ticks] == [1, 2, 3, 4, 5, 6]  # tick 6's counts moved (retry_wait), tick 7 nothing
    assert ticks[5]["counts"]["retry_wait"] == 2
    (idle,) = _evs(lines, "el_tick_idle")
    assert idle["tick"] == 7 and idle["n"] == 1
    assert ticks[0]["counts"] == {"lookup_not_ready": 1, "retry_wait": 1, "park": 1, "tick_cap": 1, "beyond_scan": 2}
    assert ticks[0]["parked"] == 1 and ticks[0]["held"] == 3 and ticks[0]["running"] == 0 and ticks[0]["n"] == 4
    assert ticks[2]["running"] == 63 and ticks[2]["held"] == 6 and ticks[2]["entries"] == 2
    assert [x["sid"] for x in _evs(lines, "el_submit")] == ["2", "4", "1", "5", "7"]
    assert [x["sid"] for x in _evs(lines, "el_park")] == ["2", "4", "1", "5", "7"]  # 6 taken back: no el_park
    (pre,) = _evs(lines, "el_prefill")
    assert pre["sid"] == "2" and pre["wait_ns"] >= 0
    g = _evs(lines, "el_gate")[0]
    assert g["want"] == 256 and g["free"] == 99900


def test_group_b_arm_and_hand(clean, monkeypatch):
    def matched(self, seq):
        return (seq.tier, False)

    monkeypatch.setattr(cs.ChunkedOffloadSchedulerBase, "get_num_new_matched_tokens", matched)

    def build(self, seq, ls, load_operation, transfer_end):
        return "meta"

    monkeypatch.setattr(ms.KVStoreOffloadScheduler, "_build_load_request", build)
    assert _install(monkeypatch, load=True, lookup=True)
    sched = object.__new__(ms.MooncakeStoreOffloadScheduler)
    a = SimpleNamespace(id=1, tier=512, num_cached_tokens=64, offload_load_start_tokens=64)
    sched.get_num_new_matched_tokens(a)
    sched.get_num_new_matched_tokens(a)  # unchanged: one line
    cst._EARLY.add("1")
    assert sched._build_load_request(a, None, None, 576) == "meta"
    b = SimpleNamespace(id=2, tier=0, offload_load_start_tokens=0)
    sched.get_num_new_matched_tokens(b)
    sched._build_load_request(b, None, None, 128)
    lines = _lines(clean)
    (arm,) = _evs(lines, "ld_arm")
    assert (arm["sid"], arm["hbm_cached"], arm["tier_cached"]) == ("1", 64, 512)
    hands = _evs(lines, "ld_hand")
    assert [(h["sid"], h["tokens"], h["path"]) for h in hands] == [("1", 512, "early_park"), ("2", 128, "phase2_park")]


# -- group C --------------------------------------------------------------------------------------------


def _sched_for_ticks(batches):
    s = object.__new__(Scheduler)
    s.running, s.waiting = [], collections.deque()
    s._partial_prefill_count, s._decode_prefill_cap, s._idle_prefill_cap = 0, 0, 0
    s._prefill_duty = s._itl_risk = s.pd_admission = None
    s._schedule_tick = 0
    it = iter(batches)

    def _schedule():
        s._schedule_tick += 1
        return next(it)

    s._schedule = _schedule
    s._record_throughput = lambda **k: None
    return s


def test_group_c_ticks(clean, monkeypatch):
    monkeypatch.setattr("atom.model_engine.scheduler._prompt_tokens_of", lambda r: 0)
    assert _install(monkeypatch, head=True)
    batch = SimpleNamespace(req_ids=[1, 2], total_tokens_num=900, total_seqs_num_prefill=1)
    s = _sched_for_ticks([(batch, {}), None, None, (batch, {})])
    for _ in range(4):
        s.schedule()
    lines = _lines(clean)
    tks = _evs(lines, "tk")
    assert [t["tick"] for t in tks] == [1, 4] and tks[0]["tokens"] == 900 and tks[0]["reqs"] == 2
    assert tks[0]["t"][0] <= tks[0]["t"][1] and tks[0]["cpu"][0] <= tks[0]["cpu"][1]
    (idle,) = _evs(lines, "tk_idle")  # the first idle tick is a second past the epoch: written at once
    assert idle["n"] == 1


def test_group_c_call_func_and_frames(clean, monkeypatch):
    done = collections.deque()

    def recv_completion(self, timeout_ms=None):
        return done.popleft() if done else None

    def send_completion(self, req_ids, out=None):
        return None

    monkeypatch.setattr(pt.PPStageTransport, "recv_completion", recv_completion)
    monkeypatch.setattr(pt.PPStageTransport, "send_completion", send_completion)

    def head_step(self):  # ATOM's launches while under the cap, then collects
        while len(self._in_flight) < self.pp_max_inflight and self._todo:
            batch = self._todo.popleft()
            self.runner_mgr.call_func("forward", batch, wait_out=True)
            self.scheduler.mark_pp_inflight(batch)
            self._in_flight.append(batch)
        if not self._todo:
            self.runner_mgr.call_func("flush_pp_send", wait_out=True)
        self._collect_pp_completions(0)

    def collect(self, poll_ms):
        while self._in_flight:
            got = self.pp_transport.recv_completion(timeout_ms=poll_ms)
            if got is None:
                break
            self._in_flight.popleft()

    monkeypatch.setattr(pe.PPEngineCoreProc, "_pp_head_step", head_step)
    monkeypatch.setattr(pe.PPEngineCoreProc, "_collect_pp_completions", collect)
    monkeypatch.setattr(Scheduler, "mark_pp_inflight", lambda self, batch: None)
    assert _install(monkeypatch, head=True)
    assert cst.REPLICAS == {"AsyncIOProcManager.call_func": "ok"}
    mgr = object.__new__(ap.AsyncIOProcManager)
    mgr.label = "t"
    mgr._block_table_encoder = SimpleNamespace(encode_rpc=lambda name, args: args)
    sent = []
    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=sent.append)
    mgr.outputs_queue = SimpleNamespace(get=lambda: "out")
    core = object.__new__(pe.PPEngineCoreProc)
    core._in_flight, core.pp_max_inflight = collections.deque(), 2
    core.runner_mgr, core.scheduler = mgr, object.__new__(Scheduler)
    core.scheduler._schedule_tick = 5
    core.pp_transport = object.__new__(pt.PPStageTransport)
    core._todo = collections.deque(SimpleNamespace(req_ids=[i]) for i in range(3))
    done.extend([([0], None)])
    core._pp_head_step()  # launches 0, 1 (cap 2), receives 0
    done.extend([([1], None), ([2], None)])
    core._pp_head_step()  # launches 2, receives 1 and 2, flushes
    core._pp_head_step()  # nothing: folded
    core.pp_transport.send_completion([5, 6])
    assert [m[0] for m in sent] == ["forward", "forward", "forward", "flush_pp_send", "flush_pp_send"]
    lines = _lines(clean)
    assert [(x["frame"], x["func"]) for x in _evs(lines, "fr_call")] == [(1, "forward"), (2, "forward"), (3, "forward")]
    assert len(_evs(lines, "fr_reply")) == 3 and all(x["wait_ns"] >= 0 for x in _evs(lines, "fr_reply"))
    assert [(x["frame"], x["in_flight"], x["cap"], x["tick"]) for x in _evs(lines, "fr_launch")] == [
        (1, 1, 2, 5), (2, 2, 2, 5), (3, 2, 2, 5)]
    assert [(x["frame"], x["in_flight"]) for x in _evs(lines, "fr_done")] == [(1, 2), (2, 2), (3, 1)]
    hs = _evs(lines, "fr_hs")
    assert [(h["launched"], h["in_flight"], h["on_cap"], h["retired"]) for h in hs] == [(2, 2, True, 1), (1, 2, True, 2)]
    assert _evs(lines, "fr_calls")[0]["calls"] == {"flush_pp_send": 1}  # the second is folded into the next second
    (send,) = _evs(lines, "fr_send")
    assert send["n"] == 2


# -- the sink -------------------------------------------------------------------------------------------


def test_sink_buffers_and_flushes(tmp_path, monkeypatch):
    monkeypatch.setattr(cst, "FLUSH_LINES", 3)
    sink = cst.Sink(tmp_path / "s.jsonl", {"ev": "hdr"})
    now = sink._last
    for i in range(2):
        sink.put({"ev": "x", "mono": now + i})
    assert len((tmp_path / "s.jsonl").read_text().splitlines()) == 1
    sink.put({"ev": "x", "mono": now + 2})
    assert len((tmp_path / "s.jsonl").read_text().splitlines()) == 4
    sink.put({"ev": "x", "mono": now + 2 * cst.FLUSH_NS})
    assert len((tmp_path / "s.jsonl").read_text().splitlines()) == 5


# -- item 71's head phases (headstamps) -----------------------------------------------------------------


class _Ev:
    t = 0.0

    def __init__(self, stream):
        _Ev.t += 1.5
        self.at = _Ev.t

    def elapsed_time(self, other):
        return other.at - self.at


class _Stream:
    def __init__(self):
        self.calls = []

    def wait_event(self, e):
        self.calls.append("wait")

    def synchronize(self):
        self.calls.append("sync")


class _Host:
    def pin_memory(self):
        return self

    def to(self, device, non_blocking=False):
        return np.arange(8)


class _Credits:
    def __init__(self):
        self.n = 0

    def acquire(self, target, epoch, wait):
        self.n += 1
        return self.n - 1

    def release(self, *a):
        pass

    def quarantine(self, *a):
        pass


class _Buf:
    def __getitem__(self, s):
        return self

    def data_ptr(self):
        return 4096


class _StagingView:
    shape = (4, 1 << 20)
    device = SimpleNamespace(type="cuda")

    def __getitem__(self, i):
        return _Buf()


def test_head_phases_on_the_writes_line(clean, monkeypatch):
    import contextlib
    import types

    fake_torch = SimpleNamespace(
        from_numpy=lambda a: _Host(),
        cuda=SimpleNamespace(stream=lambda s: contextlib.nullcontext()),
    )
    monkeypatch.setattr(mc, "torch", fake_torch)
    monkeypatch.setattr(mc, "gather_units", lambda *a: None)
    monkeypatch.setattr(mc, "make_zmq_path", lambda *a: "tcp://x")
    monkeypatch.setattr(mc, "msgpack", SimpleNamespace(dumps=lambda d: b"m"))
    monkeypatch.setattr(mc, "TOKEN_UNITS", "tok")
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 2)
    staged = cst.rehome(hst._make_staged(hst._first, _Ev, hst._device_times, hst._mono), mc, "s")
    slot = cst.rehome(hst._make_slot(hst._first, _Ev, hst._mono), mc, "w")
    record = SimpleNamespace(serving=threading.local())
    stream = _Stream()
    readies = []
    c = SimpleNamespace(
        _kv_staging=_StagingView(), _send_worker_stream=lambda: stream, _landing_credits=_Credits(),
        pp_rank=0, _kv_staging_slots=SimpleNamespace(acquire=lambda: 0, release=lambda i: None),
        _passed_deadline=lambda *a: False, _kv_source_views=[np.zeros(4)], _rdma_chunk_units=1,
        _send_on_socket=lambda addr, parts: readies.append(parts[0]), _rdma_write=lambda *a, **k: True,
    )
    c._write_staging_slot = types.MethodType(slot, c)
    region = SimpleNamespace(gather=SimpleNamespace(unit_bytes=2, source_bytes=2), source_region=0)
    plan = SimpleNamespace(
        wire_layout="tok", source_units=np.arange(8), regions=[region],
        pack=lambda n: [[(0, 0, 2, 0)], [(0, 2, 4, 4)], [(0, 4, 6, 8)]],
        ready_items=lambda items, off: [], direct_descriptors=lambda *a: ([], [], []),
    )
    request = {"mla_landing": {"layout": "tok", "slot_bytes": 1 << 20, "epoch": 1, "base": 0},
               "notify_host": "h", "notify_port": 1}

    def execute_transfer(req):  # the writes record's serve: opens the line, ATOM's transfer runs inside
        line = record.serving.line = {"rdma": []}
        start = hst._mono()
        hst._block(lambda: None, record)
        types.MethodType(staged, c)(req, "t", plan, "r1", object())
        line["rdma"] = [[start, start + 5_000_000, 8], [start, start + 15_000_000, 8], [start, start + 30_000_000, 8]]
        line["t_serve_ns"] = [start, hst._mono()]
        record.serving.line = None
        return line

    hst._SUBMITTED[id(request)] = 123
    line = hst._serve(execute_transfer, request)
    assert line["t_submit_ns"] == 123
    a, b = line["t_pro_ns"]
    assert a <= b <= line["t_pin_ns"][0] <= line["t_pin_ns"][1] <= line["t_h2d_ns"][0]
    assert line["t_credit0_ns"][0] <= line["t_credit0_ns"][1] <= line["t_gather0_ns"][0]
    g = line["t_gather0_ns"]
    assert g[0] <= g[1] <= g[2] <= line["t_ready0_ns"][0] <= line["t_ready0_ns"][1]
    assert line["d_h2d_ms"] == 1.5 and line["d_gather0_ms"] == 1.5
    assert line["n_slots_head"] == 2
    assert "_g0" not in line and "t_pro_a" not in line
    assert readies == [mc.MSG_LANDING_READY] * 3
    assert stream.calls == ["wait", "sync", "sync", "sync", "sync"]  # no wait added
    hst._PROBE[0] = str(clean / "headstamps.dp0.tp0.1.probe.json")
    hst.MODE["tasks"] = "ok"
    hst._probe()
    probe = json.loads((clean / "headstamps.dp0.tp0.1.probe.json").read_text())
    assert probe["counts"]["tasks"] == 1 and probe["mode"] == {"tasks": "ok"}
    assert probe["fields"]["t_gather0_ns"] == 1 and probe["fields"]["d_h2d_ms"] == 1
    assert probe["serve_ms"][0] == 1 and probe["serve_ms"][1] >= 0


def test_syncs_and_rpc_on_the_step_line(clean, monkeypatch):
    calls = []

    class Ev:
        def synchronize(self):
            calls.append("e")

    monkeypatch.setattr(hst, "_MAIN", [threading.get_ident()])
    sync = hst._waited(Ev.synchronize, lambda a: "event")
    sync(Ev())
    t = threading.Thread(target=lambda: sync(Ev()))
    t.start()
    t.join()
    assert calls == ["e", "e"] and len(hst._SYNCS) == 1  # the other thread's wait is not stamped
    site, what, t0, t1 = hst._SYNCS[0]
    assert site.startswith("/") or "test_calseg7_stamps.py" in site
    assert what == "event" and t0 <= t1
    proc = object.__new__(ap.AsyncIOProc)
    msgs = collections.deque([("forward", 1), ("flush_pp_send",), ("process_kvconnector_output", 2)])
    proc.rpc_broadcast_mq = SimpleNamespace(dequeue=msgs.popleft)
    proc._block_table_decoder = SimpleNamespace(decode_rpc=lambda name, args: tuple(args))
    get_func = cst.rehome(hst._make_get_func(hst._rpc, hst._mono), ap, "get_func")
    assert get_func(proc) == ("forward", (1,))
    assert get_func(proc) == ("flush_pp_send", ())
    get_func(proc)
    hst.MODE["get_func"] = "ok"
    got = hst.drain()
    assert [r[0] for r in got["rpc"]] == ["forward", "process_kvconnector_output"]
    assert all(r[1] <= r[2] <= r[3] for r in got["rpc"])
    assert got["rpc_idle"][0] == 1 and got["syncs"][0][1] == "event" and got["hs_mode"] == {"get_func": "ok"}
    assert hst.drain() == {}


def test_headstamps_skip_a_consumer(monkeypatch):
    monkeypatch.setattr(hst, "_ON", True)
    hst.MODE.clear()
    runner = SimpleNamespace(_writes=SimpleNamespace(connector=SimpleNamespace(is_producer=False)))
    runner.allocate_kv_cache = lambda n: "ok"
    hst.install(runner)
    assert runner.allocate_kv_cache(3) == "ok"
    assert hst.MODE == {}


def test_probe_cadence_covers_the_pre_warm(clean, monkeypatch):
    """The probe is rewritten every 25 write tasks up to 2000, then at 6400 and 25600: at a pre-warm's end it
    lags by at most 24 tasks (calseg7a's gate read one written at 100 of 336)."""
    written = []
    monkeypatch.setattr(hst, "_probe", lambda: written.append(hst._COUNT["tasks"]))
    for n in range(1, 6501):
        line = {"rdma": [[0, 1, 8]], "t_serve_ns": [0, 2_000_000 + n]}
        hst._close({"sub": None, "line": line})
    assert written == list(range(25, 2001, 25)) + [6400]
    assert hst.task_probe_due(336 - 336 % 25) and 336 - 336 % 25 >= 0.9 * 336
    assert hst._COUNT["tasks"] == 6500 and len(hst._SPANS) == 6500
