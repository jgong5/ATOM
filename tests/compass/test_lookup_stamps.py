# SPDX-License-Identifier: MIT
"""COMPASS_LOOKUP_STAMPS=1 (S88 L7 c3loc): the Store shell's per-lookup / early-load timeline lines. Logging only: the wrapped ATOM
methods return what the originals return, and nothing is installed with the switch unset."""
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from atom.compass.kv import mooncake_store as ms
from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
from atom.model_engine.early_load import EarlyLoadState
from atom.model_engine.scheduler import Scheduler

LOG = "atom.compass.kv.mooncake_store"


def stamps(caplog):
    return [json.loads(r.getMessage().split("c3stamp ", 1)[1]) for r in caplog.records if "c3stamp" in r.getMessage()]


@pytest.fixture
def shell(monkeypatch):
    """A fake shell on the owner thread at clock 2.5, the module's wrappers restored after the test."""
    monkeypatch.setattr(ms, "_STAMP_SHELL", None)
    monkeypatch.setattr(ms, "_STAMP_SCHED", None)
    seen = []
    monkeypatch.setattr(Scheduler, "_early_load_tier_prefixes", lambda self: (seen.append(ms._STAMP_SCHED), 3)[1])
    for name in ("skip", "note_submitted", "note_prefill"):
        monkeypatch.setattr(EarlyLoadState, name, getattr(EarlyLoadState, name))
    answers = iter([True, True, False, False])
    monkeypatch.setattr(ChunkedOffloadSchedulerBase, "lookup_pending", lambda self, seq: next(answers))
    rt = SimpleNamespace(in_run=True, now=2.5, owner=threading.current_thread())
    return SimpleNamespace(_rt=rt, _lookup=SimpleNamespace(capacity=2))


def test_switch(monkeypatch):
    monkeypatch.delenv(ms.LOOKUP_STAMPS, raising=False)
    assert not ms.lookup_stamps_on()
    monkeypatch.setenv(ms.LOOKUP_STAMPS, "0")
    assert not ms.lookup_stamps_on()
    monkeypatch.setenv(ms.LOOKUP_STAMPS, "1")
    assert ms.lookup_stamps_on()


def test_no_shell_no_line(caplog):
    with caplog.at_level(logging.INFO, logger=LOG):
        ms._stamp("send", rid=1)
    assert ms._STAMP_SHELL is None and not stamps(caplog)


def test_passes_and_clear(shell, caplog):
    ms._install_stamps(shell)
    seq = SimpleNamespace(id=7)
    with caplog.at_level(logging.INFO, logger=LOG):
        out = [ChunkedOffloadSchedulerBase.lookup_pending(None, seq) for _ in range(4)]
    assert out == [True, True, False, False]  # the original's answers, unchanged
    assert [(s["ev"], s["sid"], s["t"]) for s in stamps(caplog)] == [("pass", "7", 2.5), ("pass", "7", 2.5), ("clear", "7", 2.5)]


def test_install_once(shell):
    ms._install_stamps(shell)
    wrapped = ChunkedOffloadSchedulerBase.lookup_pending
    ms._install_stamps(shell)
    assert ChunkedOffloadSchedulerBase.lookup_pending is wrapped


def test_early_load_gate_transitions(shell, caplog):
    ms._install_stamps(shell)
    st = EarlyLoadState()
    seq = SimpleNamespace(id=9, block_table=[1, 2])
    with caplog.at_level(logging.INFO, logger=LOG):
        st.skip(9, "lookup_not_ready")
        st.skip(9, "lookup_not_ready")
        st.skip(9, "max_frac")
        st.note_submitted(seq)
        st.note_prefill(9)
        st.note_prefill(9)  # no longer an entry: no line
    got = [(s["what"], s.get("reason")) for s in stamps(caplog)]
    assert got == [("skip", "lookup_not_ready"), ("skip", "max_frac"), ("submitted", None), ("prefill", None)]
    assert st.skips["lookup_not_ready"] == 1 and st.skips["max_frac"] == 1 and st.submitted == 1 and st.wait_n == 1


def test_first_seen_once_and_bounded(shell, caplog):
    ms._install_stamps(shell)
    with caplog.at_level(logging.INFO, logger=LOG):
        for sid in ("a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "a"):
            ms.StoreShell._stamp_first_seen(shell, sid, "poll")
    seen = [s["sid"] for s in stamps(caplog)]
    assert seen[:2] == ["a", "b"] and seen.count("a") == 2  # 'a' forgotten past 4 x capacity, seen again
    assert len(shell._stamp_seen) <= 4 * shell._lookup.capacity


def test_off_thread_has_no_clock(shell, caplog):
    ms._install_stamps(shell)
    shell._rt.owner = object()
    with caplog.at_level(logging.INFO, logger=LOG):
        ms._stamp("send", rid=3)
    assert stamps(caplog)[0]["t"] is None


class Seq:
    def __init__(self, sid, n):
        self.id, self.n, self.block_table = sid, n, [0] * (n // 16)

    def __len__(self):
        return self.n


def test_gate_inputs_on_skip_and_submit(shell, caplog, monkeypatch):
    ms._install_stamps(shell)
    seq = Seq(5, 320)
    bm = SimpleNamespace(kv=SimpleNamespace(num_used=70, num_usable_blocks=100), num_pool_blocks=lambda n: n // 16)
    monkeypatch.setattr(ms, "_STAMP_SCHED", SimpleNamespace(block_manager=bm, waiting=[Seq(4, 32), seq]))
    st = EarlyLoadState()
    with caplog.at_level(logging.INFO, logger=LOG):
        st.skip(5, "watermark")
        st.note_submitted(seq)
    a, b = stamps(caplog)
    assert (a["used"], a["total"], a["need"], a["held"]) == (70, 100, 20, 0)
    assert (b["used"], b["total"], b["need"], b["held"]) == (70, 100, 20, 0)  # stamped before the original adds the entry
    assert st.held_blocks() == 20 and st.submitted == 1


def test_no_gate_inputs_outside_the_sweep(shell, caplog):
    ms._install_stamps(shell)
    with caplog.at_level(logging.INFO, logger=LOG):
        EarlyLoadState().skip(6, "watermark")
    assert "used" not in stamps(caplog)[0]


def test_sweep_wrapper_notes_the_scheduler(shell):
    ms._install_stamps(shell)
    sched = SimpleNamespace(name="s")
    assert Scheduler._early_load_tier_prefixes(sched) == 3  # the original's return
    assert ms._STAMP_SCHED is None


def test_kvsplit_rate_and_fields(shell, caplog, monkeypatch):
    ms._install_stamps(shell)
    monkeypatch.setattr(shell, "_kvsplit_next", 0.0, raising=False)
    st = EarlyLoadState()
    st.note_submitted(Seq(1, 64))
    sched = SimpleNamespace(
        block_manager=SimpleNamespace(kv=SimpleNamespace(num_used=50, num_usable_blocks=100)), _early_load=st,
        running=[Seq(2, 160), Seq(3, 32)], waiting=[Seq(1, 64), SimpleNamespace(id=4, block_table=[])],
        deferred_free_blocks={5: Seq(5, 320)}, _num_parked_remote_kv=1,
    )
    with caplog.at_level(logging.INFO, logger=LOG):
        ms._kvsplit(sched)
        ms._kvsplit(sched)  # same clock: rate-limited
        shell._rt.now = 3.6
        ms._kvsplit(sched)
    got = [s for s in stamps(caplog) if s["ev"] == "kvsplit"]
    assert len(got) == 2 and got[1]["t"] == 3.6
    g = got[0]
    assert (g["used"], g["total"], g["held"], g["entries"]) == (50, 100, 4, 1)
    assert (g["running"], g["running_blk"], g["waiting"], g["waiting_holding"], g["waiting_blk"]) == (2, 12, 2, 1, 4)
    assert (g["parked"], g["deferred"], g["deferred_blk"]) == (1, 1, 20)


def test_kvsplit_after_the_sweep(shell, caplog, monkeypatch):
    ms._install_stamps(shell)
    monkeypatch.setattr(shell, "_kvsplit_next", 0.0, raising=False)
    sched = SimpleNamespace(
        block_manager=SimpleNamespace(kv=SimpleNamespace(num_used=1, num_usable_blocks=10)), _early_load=EarlyLoadState(),
        running=[], waiting=[], deferred_free_blocks={}, _num_parked_remote_kv=0,
    )
    with caplog.at_level(logging.INFO, logger=LOG):
        assert Scheduler._early_load_tier_prefixes(sched) == 3
    assert [s["ev"] for s in stamps(caplog)] == ["kvsplit"]


# --- step 9: a save's priced missing chunks (savepx) and the Store LP's presence at each put's take (storeput) ---------


def test_savepx_lists_the_priced_missing_a_window_and_changes_no_price(monkeypatch, caplog):
    from test_mooncake_store_stage_stream import _shell

    from atom.compass.kv import stage_stream
    from atom.kv_transfer.offload.mooncake_store.keys import chunk_keys

    monkeypatch.setattr(stage_stream, "drain", lambda: [])

    def run(stamped):
        fake, req, clock, done, sent, refused = _shell(world=1)
        keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
        fake._leases = {"r": (99.0, {key: "engine-P-pp0" for key in keys[:3]})}
        rt = SimpleNamespace(in_run=True, now=0.5, owner=threading.current_thread())
        monkeypatch.setattr(ms, "_STAMP_SHELL", SimpleNamespace(_rt=rt) if stamped else None)
        fake._stage_queue(0, "save", req, 0.25)
        clock.t = 5.0
        fake._stage_run_due()
        return sent

    with caplog.at_level(logging.INFO, logger=LOG):
        off = run(False)
        assert not stamps(caplog)
        on = run(True)
    assert on == off and on[0][0] == "put"  # the same put, start and end
    assert stamps(caplog) == [
        {"ev": "savepx", "t": 0.5, "rid": "r", "k": 0, "handoff": 0.25, "first": 0, "n": 8, "win": 2,
         "miss": [2, 2, 1, 0], "leased": True, "dl": 99.0}
    ]


def test_storeput_logs_presence_before_the_take_and_changes_nothing(monkeypatch, capfd):
    from test_mooncake_store_lp import XFER, _keys, _loop, _serve

    def run(stamped):
        if stamped:
            monkeypatch.setenv(ms.LOOKUP_STAMPS, "1")
        else:
            monkeypatch.delenv(ms.LOOKUP_STAMPS, raising=False)
        lp, rt = _loop()
        (k0, g0), (k1, g1) = _keys(0), _keys(1)
        _serve(lp, rt, [
            (1.0, XFER, ("put", k0, g0, 1.0, 2.0)),  # nothing held
            (1.5, XFER, ("put", k0 + k1, g0 + g1, 1.5, 3.0)),  # chunk 0 pending (unpublished), chunk 1 absent
            (2.5, XFER, ("put", k0, g0, 2.5, 3.5)),  # chunk 0 published at 2.0: held
        ])
        return lp.counts, lp.master.used, sorted((k, o.published) for k, o in lp.master.objects.items())

    off = run(False)
    assert "c3stamp" not in capfd.readouterr().err
    on = run(True)
    assert on == off
    lines = [json.loads(x.split("c3stamp ", 1)[1]) for x in capfd.readouterr().err.splitlines() if "c3stamp" in x]
    assert [(x["ev"], x["t"], x["start"], x["end"], x["by"], x["used"]) for x in lines] == [
        ("storeput", 1.0, 1.0, 2.0, [[0, 0, 1, 1, 0, [[0, 1]]], [1, 0, 1, 1, 0, [[0, 1]]]], [0.0]),
        ("storeput", 1.5, 1.5, 3.0, [[0, 0, 2, 1, 1, [[1, 1]]], [1, 0, 2, 1, 1, [[1, 1]]]], [0.01]),
        ("storeput", 2.5, 2.5, 3.5, [[0, 0, 1, 0, 0, []], [1, 0, 1, 0, 0, []]], [0.02]),
    ]
