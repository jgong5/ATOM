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

LOG = "atom.compass.kv.mooncake_store"


def stamps(caplog):
    return [json.loads(r.getMessage().split("c3stamp ", 1)[1]) for r in caplog.records if "c3stamp" in r.getMessage()]


@pytest.fixture
def shell(monkeypatch):
    """A fake shell on the owner thread at clock 2.5, the module's wrappers restored after the test."""
    monkeypatch.setattr(ms, "_STAMP_SHELL", None)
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
