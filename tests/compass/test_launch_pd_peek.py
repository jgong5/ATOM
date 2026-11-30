# SPDX-License-Identifier: MIT
"""``COMPASS_LAUNCH_PD_PEEK=1`` (#3720 item 51, beside ``COMPASS_HOST_LAUNCH_PD=1``): item 41's launch term counts the
P->D calls of the write requests released to a serving stage and not yet taken (`connector.pd_calls_peek`, the
call-list part of item 45's 6033ccfef), handed to the runner as ``compass_pd_calls_launch``; ATOM's producer serves a
write request on arrival (``mooncake-write-listener`` -> the send executor), where a simulated later stage takes it
only at its forwards' returns and idle polls. The device term's ``compass_pd_calls`` is unchanged. Unset, nothing
changes."""

import pickle
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe
from atom.compass.runner import overrides
from atom.compass.runner.overrides import LAUNCH_PD, HostDeviceRecurrence

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}
SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=2)


def batch(output, calls=None, launch_calls=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    if calls is not None:
        b.compass_pd_calls = calls
    if launch_calls is not None:
        b.compass_pd_calls_launch = launch_calls
    return b


def one(b, launch_pd=TERM, stage=(1, 4)):
    rec = HostDeviceRecurrence(LAWS, (), lambda: 0.0, stage, launch_pd=launch_pd)
    rec.charge(b, 0.05, 0.0)
    return dict(rec.segments), rec.pd_calls


class FakeSock:
    """A socket whose messages are all released."""

    def __init__(self, msgs):
        self.q = [pickle.dumps(m) for m in msgs]

    def poll(self, timeout):
        return bool(self.q)

    def recv(self):
        return self.q.pop(0)


def stage_with(socks, jobs=(), calls=()):
    cls = connector.SimulatedKVConnectorScheduler
    st = SimpleNamespace(_calls=list(calls), _jobs=list(jobs), _queue=DeviceQueue(), _serve=SERVE, is_producer=True,
                         _socks=socks, _peeked={}, _dp_rank=0, _stage=1,
                         _transfer={1: SimpleNamespace(bytes_moved=lambda blocks: 4 * blocks)})
    st.pd_calls = lambda now: cls.pd_calls(st, now)
    return st


# -- the switch ---------------------------------------------------------------------


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.LAUNCH_PD_PEEK, raising=False)
    assert not connector.launch_pd_peek_on()
    monkeypatch.setenv(connector.LAUNCH_PD_PEEK, "1")
    assert connector.launch_pd_peek_on()
    monkeypatch.setenv(connector.LAUNCH_PD_PEEK, "0")
    assert not connector.launch_pd_peek_on()


def test_the_peek_is_refused_without_the_launch_term_and_changes_nothing_a_run_reads(monkeypatch):
    host = {"laws": LAWS, LAUNCH_PD: TERM}
    monkeypatch.delenv(overrides.LAUNCH_PD_ENV, raising=False)
    monkeypatch.delenv(connector.LAUNCH_PD_PEEK, raising=False)
    assert compass_run.host_launch_pd(host) is None
    monkeypatch.setenv(connector.LAUNCH_PD_PEEK, "1")
    with pytest.raises(ValueError, match="COMPASS_HOST_LAUNCH_PD"):
        compass_run.host_launch_pd(host)
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "1")
    assert compass_run.host_launch_pd(host) == TERM  # the term itself is as without the peek


# -- the term reads the launch list -------------------------------------------------


def test_the_term_counts_the_launch_list_when_handed_and_the_device_list_otherwise():
    seg, n = one(batch(False, calls=[], launch_calls=[(-1.0, 1.0), (-0.5, 2.0)]))
    assert n == 2 and seg["W_launch"] == pytest.approx(0.021 + 2 * 0.0066)
    seg, n = one(batch(False, calls=[(-1.0, 1.0)]))  # no peek handed: item 41's list, as before
    assert n == 1 and seg["W_launch"] == pytest.approx(0.021 + 0.0066)
    seg, n = one(batch(False, calls=[(-1.0, 1.0)], launch_calls=[]))  # an empty peek counts nothing
    assert n == 0 and seg["W_launch"] == pytest.approx(0.021)


def test_the_device_term_keeps_its_own_list():
    contend = {"coef_s": 0.001, "cap": 8, "centring": "median"}
    rec = HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pd=TERM, contend_pd=contend)
    rec.charge(batch(False, calls=[], launch_calls=[(-1.0, 10.0)] * 3), 0.05, 0.0)
    assert rec.pd_calls == 3 and rec.contend == (0, 0.0)


# -- the peek -------------------------------------------------------------------------


def test_the_peek_hands_a_released_untaken_request_s_calls_and_takes_nothing():
    cls = connector.SimulatedKVConnectorScheduler
    socks = {"A": FakeSock([(7, 4, 2.0, 0)]), "B": FakeSock([(8, None, 2.0, 0), (9, 3, 2.0, 0, True)])}
    st = stage_with(socks)
    assert cls.pd_calls(st, 2.5) == []  # untaken: item 41's list never saw it
    got = cls.pd_calls_peek(st, 2.5)
    lone = StageServe(SERVE, 2.0, 16).spans_ahead(2.5 + connector.PD_CALLS_AHEAD_S, DeviceQueue())
    assert sorted(got) == sorted(c for c in lone if c[1] > 2.5) and got
    assert st._jobs == [] and not any(s.q for s in socks.values())
    assert sorted(cls.pd_calls_peek(st, 2.5)) == sorted(got)  # a second peek hands the same
    assert sum(len(v) for v in st._peeked.values()) == 3


def test_a_request_of_another_rank_or_a_release_is_not_counted():
    cls = connector.SimulatedKVConnectorScheduler
    st = stage_with({"A": FakeSock([(1, 4, 2.0, 1), (2, "release", 2.0, 0)])})
    assert cls.pd_calls_peek(st, 2.5) == []


def test_a_take_after_a_peek_reads_each_pair_s_requests_in_the_order_sent():
    cls = connector.SimulatedKVConnectorScheduler
    socks = {"A": FakeSock([(1, 4, 1.0, 0), (2, 4, 1.5, 0)]), "B": FakeSock([(3, 4, 1.2, 0)])}
    st = stage_with(socks)
    cls.pd_calls_peek(st, 1.6)
    socks["A"].q.append(pickle.dumps((4, 4, 1.7, 0)))
    got = list(cls._write_requests(st))
    assert [(p, m[0]) for p, m in got] == [("A", 1), ("A", 2), ("A", 4), ("B", 3)]
    assert st._peeked == {} and list(cls._write_requests(st)) == []


def test_without_a_peek_the_requests_read_as_before():
    cls = connector.SimulatedKVConnectorScheduler
    st = stage_with({"A": FakeSock([(1, 4, 1.0, 0)]), "B": FakeSock([(3, 4, 1.2, 0)])})
    assert [(p, m[0]) for p, m in cls._write_requests(st)] == [("A", 1), ("B", 3)]


def test_the_peek_of_a_stage_serving_nothing_is_its_list_and_the_module_asks_each_stage():
    cls = connector.SimulatedKVConnectorScheduler
    st = stage_with({"A": FakeSock([(1, 4, 1.0, 0)])}, calls=[(0.0, 9.0)])
    st._serve = None
    assert cls.pd_calls_peek(st, 1.0) == [(0.0, 9.0)]
    assert st._socks["A"].q

    class Fake:
        def pd_calls_peek(self, now):
            return [(now, now + 1.0)]

    fake = Fake()
    connector._SERVING.add(fake)
    try:
        assert (7.0, 8.0) in connector.pd_calls_peek(7.0)
    finally:
        connector._SERVING.discard(fake)
