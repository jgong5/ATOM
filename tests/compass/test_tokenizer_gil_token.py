# SPDX-License-Identifier: MIT
"""``COMPASS_TOKENIZER_GIL_TOKEN_S``: under the tokenizer station's interpreter
lock (``COMPASS_TOKENIZER_GIL=1``), a station job's encode charges hold the
lock for that many seconds per encoded token, at most the charge itself; the
rest of the charge stays parallel. A lone job's time is unchanged. Unset, empty
or 0, every encode charge is as before. No device, no run."""

import math
from types import SimpleNamespace

import pytest

from atom.utils import clock, compass_loop
from atom.utils.compass_loop import GIL_TOKEN_ENV, Station, gil_token_s

RATE = {"fixed_s": 0.001, "tokens_per_s": 1000.0}  # 1 ms + 1 ms a token


class _Enc:
    def __init__(self, n):
        self.ids = list(range(n))


@pytest.fixture
def seen(monkeypatch):
    got = []
    monkeypatch.setattr(compass_loop, "charge", lambda d, gil=False: got.append((d, gil)))
    compass_loop._encoded.ids = 0
    return got


@pytest.fixture
def in_job(monkeypatch):
    """This thread inside a station job (`clock.job.cur` set)."""
    monkeypatch.setattr(clock.job, "cur", (None, 0), raising=False)
    yield
    clock.job.cur = None


@pytest.mark.parametrize("value", [None, "", "0"])
def test_off_an_encode_charge_holds_no_lock(monkeypatch, seen, in_job, value):
    if value is None:
        monkeypatch.delenv(GIL_TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(GIL_TOKEN_ENV, value)
    compass_loop.wrap_encode(lambda *a: [1] * 500, RATE)()
    compass_loop.wrap_encode_batch(lambda *a: [_Enc(300)], RATE, RATE)()
    assert seen == [(pytest.approx(0.501), False), (pytest.approx(0.301), False)]


def test_on_a_job_s_encode_charge_splits_its_tokens_share_into_the_lock(monkeypatch, seen, in_job):
    monkeypatch.setenv(GIL_TOKEN_ENV, "0.0002")  # 0.2 ms a token
    compass_loop.wrap_encode(lambda *a: [1] * 500, RATE)()
    # 501 ms in all: 100 ms of it (500 x 0.2 ms) under the lock.
    assert seen == [(pytest.approx(0.401), False), (pytest.approx(0.100), True)]
    seen.clear()
    compass_loop.wrap_encode_batch(lambda *a: [_Enc(100), _Enc(200)], RATE, RATE)()
    assert seen == [(pytest.approx(0.241), False), (pytest.approx(0.060), True)]
    assert compass_loop._encoded.ids == 300  # the segment tokenizer still counts them


def test_the_locked_share_is_at_most_the_charge(monkeypatch, seen, in_job):
    monkeypatch.setenv(GIL_TOKEN_ENV, "0.5")
    compass_loop.wrap_encode(lambda *a: [1] * 10, RATE)()
    assert seen == [(pytest.approx(0.011), True)]


def test_outside_a_station_job_the_charge_is_whole(monkeypatch, seen):
    # The event loop's own encode: under the lock every loop charge holds it.
    monkeypatch.setenv(GIL_TOKEN_ENV, "0.0002")
    clock.job.cur = None
    compass_loop.wrap_encode(lambda *a: [1] * 500, RATE)()
    assert seen == [(pytest.approx(0.501), False)]


def test_a_call_inside_wrap_encode_is_charged_once(monkeypatch, seen, in_job):
    monkeypatch.setenv(GIL_TOKEN_ENV, "0.0002")
    batch = compass_loop.wrap_encode_batch(lambda *a: [_Enc(500)], RATE, RATE)
    compass_loop.wrap_encode(lambda *a: batch()[0].ids, RATE)()
    assert seen == [(pytest.approx(0.401), False), (pytest.approx(0.100), True)]


@pytest.mark.parametrize("value", ["-1", "x", "nan", "inf"])
def test_a_bad_value_is_refused(monkeypatch, value):
    monkeypatch.setenv(GIL_TOKEN_ENV, value)
    with pytest.raises(ValueError, match=GIL_TOKEN_ENV):
        gil_token_s()


def test_a_lone_job_takes_as_long_and_contending_jobs_wait_for_the_lock():
    # Two jobs on two servers, each 1 s of encode charge of which 0.4 s is
    # locked (the split above): alone, a job ends at 1 s as unsplit; together,
    # the second's locked share waits for the first's.
    def place(station, jobs):
        ks = []
        for t, charges in jobs:
            k = station.enqueue(t)
            for d, gil in charges:
                station.charge(k, d, gil)
            ks.append(k)
        for k in ks:
            station.finish(k)
        return [station.completion(k) for k in ks]

    split = [(0.6, False), (0.4, True)]
    assert place(Station(2, gil=True), [(0.0, split)]) == [1.0]
    assert place(Station(2, gil=True), [(0.0, split), (0.0, split)]) == [1.0, 1.4]
    assert place(Station(2), [(0.0, split), (0.0, split)]) == [1.0, 1.0]
    assert math.isclose(place(Station(2, gil=True), [(0.0, [(1.0, False)])])[0], 1.0)
