# SPDX-License-Identifier: MIT
"""COMPASS_P_WAKE (wuhuikx/LLM-Booster#752 Cell B P, pbaddpf): for the requests a prefill DP member
pulls at its idle group's wake, the views before Phase 2 see a Store lookup in
flight while its reply arrived later than the probe's offset past the wake (the
member back from its idle point), and Phase 2's while it arrived later than its
own; until the member's next pull.
Unset by default; a params name that does not exist is refused, and a params
file is read from it; it needs the idle wake (the host laws' dp_wake_s) and the
Store's lookups. No device."""

import collections
import json
import os
from types import SimpleNamespace

import pytest

from atom.model_engine.engine_core import DPEngineCoreProc
from compass.core import runtime as clock
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import mooncake_store


class _Clock:
    def __init__(self):
        self.now, self.in_run, self.calls, self.idle_calls = 10.0, True, 0, 0
        self.asked = []

    def next_event(self, t):
        self.calls += 1
        self.asked.append(t)
        self.now = t
        return self.now


class _Queue:
    def __init__(self, items=()):
        self.items = list(items)

    def empty(self):
        return not self.items


class _Conn:
    def lookup_would_defer(self, seq):
        return False

    def lookup_pending(self, seq):
        return False


PARAMS = {"probe_s": 0.0, "phase2_s": 0.0005, "phase2_per_token_s": 1e-8}


@pytest.fixture
def answers(monkeypatch):
    kept = collections.OrderedDict()
    monkeypatch.setattr(mooncake_store, "_ANSWERED_AT", kept)
    return kept


def _member(monkeypatch, rt, group_busy, arrivals):
    """A member under `_wake_before_pull(0.002)` + `_p_wake_tick(PARAMS)`, its
    pull moving the next of `arrivals` (lists of (id, tokens)) into waiting."""
    busy, batches = iter(group_busy), iter(arrivals)
    sched = SimpleNamespace(waiting=collections.deque(), kv_connector=_Conn())

    def sync(self, local, shutdown=False, held=False):
        return (next(busy), shutdown, held)

    def pull(self):
        for sid, n in next(batches, []):
            sched.waiting.append(SimpleNamespace(id=sid, num_prompt_tokens=n))
        self.input_queue = _Queue()
        return False

    monkeypatch.setattr(DPEngineCoreProc, "_sync_dp_state", sync)
    monkeypatch.setattr(DPEngineCoreProc, "pull_and_process_input_queue", pull)
    monkeypatch.setattr(clock, "installed", lambda: rt)
    monkeypatch.setattr(mooncake_store, "record_answers", lambda: None)
    monkeypatch.setenv(compass_run.DP_WAKE_ASYM_ENV, "1")
    compass_run._wake_before_pull(0.002)
    compass_run._p_wake_tick(PARAMS)
    member = DPEngineCoreProc.__new__(DPEngineCoreProc)
    member.scheduler = sched
    return member, sched


def _seq(sid):
    return SimpleNamespace(id=sid)


@pytest.mark.parametrize(
    "value, on", [(None, False), ("", False), ("0", False), ("dsv41_cal1", True)]
)
def test_the_switch(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv(compass_run.P_WAKE_ENV, raising=False)
    else:
        monkeypatch.setenv(compass_run.P_WAKE_ENV, value)
    got = compass_run.p_wake()
    assert (got is not None) is on
    if on:
        assert set(got) == {"probe_s", "phase2_s", "phase2_per_token_s"}
    for bad in ("1", "dsv41_cal9"):
        monkeypatch.setenv(compass_run.P_WAKE_ENV, bad)
        with pytest.raises(ValueError, match=compass_run.P_WAKE_ENV):
            compass_run.p_wake()


def test_a_params_file_is_read_from_it(monkeypatch, tmp_path):
    """A file holding dsv41_cal1's params, as pwfit.py writes one, gives what the name gives; a path that holds no
    file, or a file without each param a non-negative number, is refused."""
    cal1 = compass_run.P_WAKE_PARAMS["dsv41_cal1"]
    path = tmp_path / "p_wake.json"
    path.write_text(json.dumps(cal1 | {"fit": {"chunk_tokens": 256}}))
    monkeypatch.setenv(compass_run.P_WAKE_ENV, str(path))
    assert compass_run.p_wake() == cal1
    monkeypatch.chdir(tmp_path)
    for value in ("p_wake.json", f".{os.sep}p_wake.json"):
        monkeypatch.setenv(compass_run.P_WAKE_ENV, value)
        assert compass_run.p_wake() == cal1
    bad = [cal1 | {"phase2_s": -1e-4}, cal1 | {"probe_s": "0"}, {"probe_s": 0.0}]
    bad.append(cal1 | {"probe_s": 10**400})
    for i, held in enumerate(bad):
        (tmp_path / f"bad{i}.json").write_text(json.dumps(held))
    for value in [str(tmp_path / f"bad{i}.json") for i in range(len(bad))] + [
        "no/such.json"
    ]:
        monkeypatch.setenv(compass_run.P_WAKE_ENV, value)
        with pytest.raises(ValueError, match=f"{compass_run.P_WAKE_ENV}=.*(_s |no )"):
            compass_run.p_wake()


def test_it_needs_the_idle_wake_and_the_store():
    compass_run._p_wake_needs(0.00134, True)
    for wake, store in ((0.0, True), (0.00134, False)):
        with pytest.raises(ValueError, match=compass_run.DP_WAKE):
            compass_run._p_wake_needs(wake, store)


def test_a_wake_s_request_answered_after_its_pull_is_in_flight_for_the_probe_only(
    monkeypatch, answers
):
    rt = _Clock()
    member, sched = _member(monkeypatch, rt, [False, True], [[(7, 32537)], []])
    member.input_queue = _Queue(["req"])
    member.pull_and_process_input_queue()  # woke at 10.0: waits 2 ms, pulls 7
    assert rt.now == pytest.approx(10.002)
    conn = sched.kv_connector
    answers["7"] = 10.0005  # past the probe (0), within Phase 2's 0.5 ms + 0.325 ms
    assert conn.lookup_would_defer(_seq(7)) is True
    assert conn.lookup_pending(_seq(7)) is False
    answers["7"] = 10.0009  # past Phase 2's offset too: deferred
    assert conn.lookup_pending(_seq(7)) is True
    answers["7"] = 9.9999  # before the wake: answered for every view
    assert (
        conn.lookup_would_defer(_seq(7)) is False
        and conn.lookup_pending(_seq(7)) is False
    )
    answers["8"] = 10.0005  # a request not pulled at this wake is untouched
    assert conn.lookup_would_defer(_seq(8)) is False
    del answers[
        "7"
    ]  # no reply kept (no lookup, or not in yet): the connector's own view
    assert conn.lookup_would_defer(_seq(7)) is False
    answers["7"] = 10.0005
    member._sync_dp_state(True)  # the next pull, the group busy, ends the wake's views
    member.pull_and_process_input_queue()
    assert conn.lookup_would_defer(_seq(7)) is False


def test_a_busy_group_s_pull_and_an_empty_one_touch_nothing(monkeypatch, answers):
    rt = _Clock()
    member, sched = _member(monkeypatch, rt, [True], [[(7, 100)], [(9, 100)]])
    member.input_queue = _Queue()  # asym: no input at the wake, pull first
    member.pull_and_process_input_queue()
    assert not getattr(sched.kv_connector, "compass_p_wake", False)
    member._sync_dp_state(True)
    member.input_queue = _Queue(["req"])
    member.pull_and_process_input_queue()  # busy group: pulled at once, no view
    answers["9"] = rt.now + 1.0
    assert sched.kv_connector.lookup_would_defer(_seq(9)) is False


def test_the_store_keeps_query_reply_arrivals_only_once_asked(monkeypatch):
    monkeypatch.setattr(mooncake_store, "_ANSWERED_AT", None)
    assert mooncake_store.answered_at("7") is None
    mooncake_store.record_answers()
    shell = mooncake_store.StoreShell.__new__(mooncake_store.StoreShell)
    shell._calls = {
        1: ("query", None, (object(), "7"), None, []),
        2: ("renew", None, (object(), 0, 256), None, []),
    }
    shell._lookup = SimpleNamespace(capacity=1)
    shell._note_answer((1, 0.0, 0.0, {}), 10.5)
    shell._note_answer((2, 0.0, 0.0, {}), 11.0)  # a renewal keeps nothing
    assert mooncake_store.answered_at("7") == 10.5
    shell._calls[3] = ("query", None, (object(), "8"), None, [])
    shell._calls[4] = ("query", None, (object(), "9"), None, [])
    shell._note_answer((3, 0.0, 0.0, {}), 12.0)
    shell._note_answer((4, 0.0, 0.0, {}), 13.0)  # bounded at 2 x capacity
    assert (
        mooncake_store.answered_at("7") is None
        and mooncake_store.answered_at("9") == 13.0
    )
    monkeypatch.setattr(mooncake_store, "_ANSWERED_AT", None)
