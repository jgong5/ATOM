# SPDX-License-Identifier: MIT
"""``COMPASS_HTTP_ADMIT`` (wuhuikx/LLM-Booster#752): the prefill frontend's admit order.

The station's interpreter lock shared among the sections open at once
(`SharedLock`: work-conserving fluid processor sharing), the open jobs' result
timers following their completions as sections join, and the switch's
parameters and refusals. The HTTP head lag is tested with the uvloop intake in
test_compass_event_loop.py. No device, no run.
"""

import json
import random

import pytest

from atom.utils import compass_loop
from atom.utils.compass_loop import (
    ADMIT_ENV,
    GIL_ENV,
    GIL_SPREAD_ENV,
    INTAKE_UVLOOP_ENV,
    SharedLock,
    SimExecutor,
    Station,
    http_admit,
)
from compass.engines.atom.loop import admit_params_dir


def _place(station, jobs):
    """Submit `jobs`, each (submitted, own seconds, locked seconds), then finish
    them in order; their completions."""
    ks = []
    for t, own, locked in jobs:
        k = station.enqueue(t)
        station.charge(k, own)
        station.charge(k, locked, gil=True)
        ks.append(k)
    for k in ks:
        station.finish(k)
    return [station.completion(k) for k in ks]


def test_a_lone_section_takes_its_own_time():
    station = Station(2, gil=True, shared=True)
    assert _place(station, [(0.0, 1.0, 0.5)]) == [1.5]
    assert station.hold(2.0, 0.25) == 2.25


def test_sections_open_together_share_the_lock():
    # Both locked shares open at 0: each runs at half its rate, both end at 2.
    station = Station(4, gil=True, shared=True)
    assert _place(station, [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]) == pytest.approx(
        [2.0, 2.0]
    )
    # A share joining at 0.5 (after 0.5 s of own work): the first alone to 0.5,
    # then both at half rate; the later, smaller one ends first, the lock
    # never idles (work-conserving: 1.25 s of work ends at 1.25).
    station = Station(4, gil=True, shared=True)
    assert _place(station, [(0.0, 0.0, 1.0), (0.0, 0.5, 0.25)]) == pytest.approx(
        [1.25, 1.0]
    )


def test_the_loop_s_charge_shares_the_lock_and_moves_the_job_it_meets():
    station = Station(2, gil=True, shared=True)
    moved = []
    station.moved = moved.append
    assert _place(station, [(0.0, 0.0, 1.0)]) == [1.0]
    # The loop's 0.25 s from 0.5 runs at half rate beside the job: it ends at
    # 1.0, and the job, 0.25 s behind, at 1.25.
    assert station.hold(0.5, 0.25) == pytest.approx(1.0)
    assert moved == [{0: pytest.approx(1.25)}]
    assert station.completion(0) == pytest.approx(1.25)
    # Under the first-gap lock the loop waits for the whole section instead.
    gap = Station(2, gil=True)
    _place(gap, [(0.0, 0.0, 1.0)])
    assert gap.hold(0.5, 0.25) == 1.25


def test_a_job_with_no_locked_work_ignores_the_shared_lock():
    station = Station(1, gil=True, shared=True)
    assert _place(station, [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)]) == [1.0, 2.0]
    assert station.hold(0.0, 0.5) == 0.5


def test_the_shared_lock_is_work_conserving():
    # Random sections joining over time: while any is open the lock serves one
    # second a second, so the last ends at the busy period's work past its start.
    rng = random.Random(752)
    lock = SharedLock()
    t, total = 0.0, 0.0
    for i in range(40):
        w = rng.uniform(0.01, 0.2)
        lock.join(t, ("job", i), w)
        total += w
        t += rng.uniform(0.0, 0.005)  # below the work joined so far: never idle
    got = lock.project()
    assert len(got) == 40
    assert max(got.values()) == pytest.approx(total)
    lock.advance(max(got.values()))
    assert set(lock.done) == {("job", i) for i in range(40)}


def test_a_section_s_completion_is_unchanged_by_advancing_in_steps():
    a, b = SharedLock(), SharedLock()
    for lock in (a, b):
        lock.join(0.0, ("job", 0), 1.0)
        lock.join(0.3, ("job", 1), 0.4)
    for t in (0.1, 0.35, 0.7, 0.9, 2.0):
        a.advance(t)
    b.advance(2.0)
    assert a.done == pytest.approx(b.done)


def test_off_the_station_keeps_its_first_gap_lock():
    assert Station(2, gil=True).shared is None
    with pytest.raises(ValueError, match="shared lock"):
        Station(2, gil=False, shared=True)
    with pytest.raises(ValueError, match="shared lock"):
        Station(2, gil=True, spread=2, shared=True)


class _Loop:
    """Records call_at; each handle can be cancelled."""

    def __init__(self):
        self.calls = []

    def call_at(self, when, callback, *args):
        h = type(
            "H",
            (),
            {"cancelled": False, "cancel": lambda s: setattr(s, "cancelled", True)},
        )()
        self.calls.append((when, callback, args, h))
        return h


def test_a_job_s_result_timer_follows_its_completion_as_it_moves():
    loop = _Loop()
    ex = SimExecutor(loop)
    try:
        ex.station = Station(2, gil=True, shared=True)
        ex.timers = {}
        ex.station.moved = ex._moved
        _place(ex.station, [(0.0, 0.0, 1.0)])
        got = []
        ex._at(0, got.append, "done")
        assert loop.calls[-1][0] == 1.0
        first = loop.calls[-1][3]
        ex.station.hold(0.5, 0.25)  # moves job 0 to 1.25
        assert first.cancelled
        when, fire, args, _ = loop.calls[-1]
        assert when == pytest.approx(1.25)
        fire(*args)
        assert got == ["done"] and ex.timers == {}
        # A moved job whose result already fired is left alone.
        ex._moved({0: 9.0})
        assert len(loop.calls) == 2
    finally:
        ex.shutdown()


def _env(monkeypatch, admit, gil="1", uvloop="1", spread=None):
    for k, v in (
        (ADMIT_ENV, admit),
        (GIL_ENV, gil),
        (INTAKE_UVLOOP_ENV, uvloop),
        (GIL_SPREAD_ENV, spread),
    ):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)


@pytest.mark.parametrize("value", [None, "", "0"])
def test_unset_the_switch_is_off(monkeypatch, value):
    _env(monkeypatch, value, gil=None, uvloop=None)
    assert http_admit() is None


def test_the_shipped_parameters_are_cal_only_and_name_their_fit(monkeypatch):
    _env(monkeypatch, "dsv41_cal1")
    params = http_admit()
    assert params["head_s_per_byte"] == pytest.approx(6.0e-9)
    assert params["cal_only"] is True
    assert set(params["fit"]["inputs"]) == {
        "hi_c307",
        "hi_c256",
        "caladdps_c307",
        "cal_c64",
        "cal_c32",
    }


def test_a_params_file_by_path(monkeypatch, tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"head_s_per_byte": 1e-9}))
    _env(monkeypatch, str(path))
    assert http_admit()["head_s_per_byte"] == 1e-9


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"gil": "0"}, GIL_ENV),
        ({"gil": None}, GIL_ENV),
        ({"uvloop": "0"}, INTAKE_UVLOOP_ENV),
        ({"spread": "2"}, GIL_SPREAD_ENV),
    ],
)
def test_the_switch_refuses_what_it_cannot_act_on(monkeypatch, kw, match):
    _env(monkeypatch, "dsv41_cal1", **kw)
    with pytest.raises(ValueError, match=match):
        http_admit()


@pytest.mark.parametrize("head", [-1e-9, "x", None, float("nan")])
def test_a_bad_head_lag_is_refused(monkeypatch, tmp_path, head):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({} if head is None else {"head_s_per_byte": head}))
    _env(monkeypatch, str(path))
    with pytest.raises(ValueError, match="head_s_per_byte"):
        http_admit()


def test_a_missing_params_file_is_refused(monkeypatch):
    _env(monkeypatch, "no_such_params")
    with pytest.raises(ValueError, match="no parameters"):
        http_admit()


def test_the_executor_shares_its_station_s_lock_under_the_switch(monkeypatch):
    _env(monkeypatch, "dsv41_cal1")
    ex = SimExecutor(_Loop(), max_workers=4)
    try:
        ex.start_run()
        assert ex.station.shared is not None and ex.station.moved == ex._moved
    finally:
        ex.shutdown()
    _env(monkeypatch, None)
    ex = SimExecutor(_Loop(), max_workers=4)
    try:
        ex.start_run()
        assert ex.station.shared is None and not hasattr(ex, "timers")
    finally:
        ex.shutdown()
    assert admit_params_dir.name == "admit_params"


# The loop's work at a relayed JSON response (params with ``loop`` terms).


def test_the_shipped_cal2_parameters_add_the_loop_terms_and_keep_cal1(monkeypatch):
    _env(monkeypatch, "dsv41_cal2")
    two = http_admit()
    assert two["loop"]["response_s"] == pytest.approx(5.626e-4, rel=1e-3)
    assert two["loop"]["response_token_s"] == pytest.approx(6.595e-8, rel=1e-3)
    assert set(two["loop_fit"]["records"]) == {"cal", "hi", "caladdps", "addp"}
    _env(monkeypatch, "dsv41_cal1")
    one = http_admit()
    assert "loop" not in one and one["head_s_per_byte"] == two["head_s_per_byte"]


@pytest.mark.parametrize(
    "loop", [{"response_s": -1.0, "response_token_s": 0.0}, {"response_s": 0.0}, "x"]
)
def test_bad_loop_terms_are_refused(monkeypatch, tmp_path, loop):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"head_s_per_byte": 1e-9, "loop": loop}))
    _env(monkeypatch, str(path))
    with pytest.raises(ValueError, match="loop"):
        http_admit()


def test_a_response_s_prompt_token_ids_are_counted_where_the_api_server_puts_them():
    from atom.utils.compass_loop import _prompt_token_count

    assert (
        _prompt_token_count(json.dumps({"prompt_token_ids": [1, 2, 3]}).encode()) == 3
    )
    assert (
        _prompt_token_count(
            json.dumps({"choices": [{"prompt_token_ids": [1] * 5}]}).encode()
        )
        == 5
    )
    assert (
        _prompt_token_count(
            json.dumps({"outputs": [{"prompt_token_ids": []}]}).encode()
        )
        == 0
    )
    assert _prompt_token_count(b"not json") == 0
    assert _prompt_token_count(b"[1, 2]") == 0


def _relayed(monkeypatch, response_loop, relay=True):
    """Send one JSON response through `_stamping` with `response_loop` (one
    that carries kv_transfer_params, as prefill's relayed response, or with
    `relay` False one that does not, as a startup /v1/models answer); the
    loop charges it made and the messages sent."""
    import asyncio
    from types import SimpleNamespace

    from atom.utils.compass_loop import _stamping

    charged, sent, stamped, events = [], [], [], []

    def charge(d, gil=False):
        charged.append(d)
        events.append("charge")

    def stamp_send(ch, at=None):
        stamped.append(at)
        return 1.0, 7

    monkeypatch.setattr(compass_loop, "charge", charge)
    rt = SimpleNamespace(
        in_run=True,
        stamp_send=stamp_send,
        now=2.0,
        table=SimpleNamespace(lookahead=lambda ch: 0.5),
    )

    async def send(message):
        sent.append(message)
        events.append("send")

    out = _stamping(
        send, rt, "P->router:relay", None, [100], response_loop=response_loop
    )
    doc = {"prompt_token_ids": list(range(1000))}
    if relay:
        doc["kv_transfer_params"] = {}
    body = json.dumps(doc).encode()

    async def go():
        await out(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await out({"type": "http.response.body", "body": body, "more_body": False})

    asyncio.run(go())
    _relayed.stamped, _relayed.events = stamped, events
    return charged, sent


def test_a_relayed_json_response_charges_the_loop_its_tokens_under_the_loop_terms(
    monkeypatch,
):
    # Stamped that much later (now 2.0 + lookahead 0.5 + the build), sent, and
    # only then charged on the loop: the clock never waits on the router LP
    # that is reading this very response.
    cost = 5e-4 + 6e-8 * 1000
    charged, _ = _relayed(monkeypatch, (5e-4, 6e-8))
    assert charged == [pytest.approx(cost)]
    assert _relayed.stamped == [pytest.approx(2.0 + 0.5 + cost)]
    assert _relayed.events == ["send", "send", "charge"]


def test_without_loop_terms_a_relayed_response_charges_nothing(monkeypatch):
    charged, sent = _relayed(monkeypatch, None)
    assert charged == [] and len(sent) == 2
    assert _relayed.stamped == [None]  # stamped at the lookahead, as before


def test_a_relayed_response_is_sent_whole_before_its_build_is_charged(monkeypatch):
    # wuhuikx/LLM-Booster#752 IRS3 on loaded hosts: a response the socket did not take whole stays
    # in the transport's buffer, and a charge that waits for a grant blocks the
    # loop thread, whose next poll phase alone would send the rest; the router
    # LP, which gives that grant only once it has the response, waits on it
    # for good. Here the charge waits, in wall time, for the peer to hold the
    # whole response, as the clock would wait for the router LP: it does, the
    # response having left the transport before the charge.
    import asyncio
    import socket
    import threading
    from types import SimpleNamespace

    from atom.utils.compass_loop import _stamping

    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    got, whole, expect, tr = bytearray(), threading.Event(), [None], [None]

    def read():
        b.settimeout(30)
        try:
            while expect[0] is None or len(got) < expect[0]:
                chunk = b.recv(1 << 16)
                if not chunk:
                    break
                got.extend(chunk)
        except OSError:
            return
        whole.set()

    threading.Thread(target=read, daemon=True).start()
    held, charged = [], []

    def charge(d, gil=False):
        held.append(tr[0].get_write_buffer_size())
        charged.append(whole.wait(20))

    monkeypatch.setattr(compass_loop, "charge", charge)
    rt = SimpleNamespace(
        in_run=True,
        stamp_send=lambda ch, at=None: (1.0, 7),
        now=2.0,
        table=SimpleNamespace(lookahead=lambda ch: 0.5),
    )
    written = [0]

    async def send(message):
        data = (
            b"head"
            if message["type"] == "http.response.start"
            else message.get("body", b"")
        )
        if message["type"] == "http.response.body" and not message.get(
            "more_body", False
        ):
            expect[0] = written[0] + len(data)  # the whole response, its stamp included
        written[0] += len(data)
        tr[0].write(data)

    async def go():
        tr[0], _ = await asyncio.get_running_loop().create_connection(
            asyncio.Protocol, sock=a
        )
        out = _stamping(
            send, rt, "P->router:relay", None, [100], response_loop=(5e-4, 6e-8)
        )
        body = json.dumps(
            {"prompt_token_ids": list(range(400_000)), "kv_transfer_params": {}}
        ).encode()
        await out(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await out({"type": "http.response.body", "body": body, "more_body": False})

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(go())
    finally:
        if tr[0] is not None:
            tr[0].abort()
        loop.close()
        b.close()
    assert held == [0] and charged == [True] and len(got) == expect[0]


def test_with_nothing_unsent_the_flush_returns_at_once():
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        compass_loop._flush_writes(loop)
        compass_loop._flush_writes(object())  # no selector: nothing to send
    finally:
        loop.close()


def test_a_json_response_that_is_not_relayed_charges_nothing(monkeypatch):
    # Only a response it stamps (kv_transfer_params) is charged: an unstamped
    # answer served while the grant is out (worker registration, /v1/models)
    # may not advance the clock.
    charged, sent = _relayed(monkeypatch, (5e-4, 6e-8), relay=False)
    assert charged == [] and len(sent) == 2 and _relayed.stamped == []


# ---- COMPASS_LP_PLACE (wuhuikx/LLM-Booster#752 IRSW3): placements and frame timers only at deterministic loop points ----


@pytest.mark.parametrize(
    "value, mode", [(None, 0), ("", 0), ("0", 0), ("1", 1), ("2", 2)]
)
def test_the_lp_place_switch(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv(compass_loop.LP_PLACE_ENV, raising=False)
    else:
        monkeypatch.setenv(compass_loop.LP_PLACE_ENV, value)
    assert compass_loop.lp_place() == mode


@pytest.mark.parametrize("value", ["yes", "3", "-1"])
def test_a_bad_lp_place_value_is_refused(monkeypatch, value):
    monkeypatch.setenv(compass_loop.LP_PLACE_ENV, value)
    with pytest.raises(ValueError, match="COMPASS_LP_PLACE"):
        compass_loop.lp_place()


class _PostLoop:
    """A loop stand-in: `call_at` recorded in order; threads' posts kept for
    the test to run where the loop's iteration would."""

    def __init__(self):
        import queue

        self.calls, self.posts = [], queue.SimpleQueue()

    def time(self):
        return 0.0

    def call_at(self, when, callback, *args):
        from types import SimpleNamespace

        h = SimpleNamespace(cancelled=False)
        h.cancel = lambda: setattr(h, "cancelled", True)
        self.calls.append(
            (when, args[0] if callback.__name__ == "_fire" else callback.__name__, h)
        )
        return h

    def call_soon_threadsafe(self, callback, *args):
        self.posts.put((callback, args))

    def run_posts(self):
        while not self.posts.empty():
            callback, args = self.posts.get()
            callback(*args)

    def timers(self):
        return [(w, who) for w, who, h in self.calls if not h.cancelled]


def _until(cond, s=10.0):
    import time

    end = time.monotonic() + s
    while not cond():
        assert time.monotonic() < end, "a job thread did not end"
        time.sleep(0.001)


def loops_own_callback():
    """The loop's own work at the instant: a timer it sets, due with the jobs."""


def do_preprocess(ev, own):
    """A service job (by name) that ends when the test lets it, charged `own`."""
    ev.wait(10)
    compass_loop.charge(own)
    return own


def _race(monkeypatch, lp, job1_before_the_loop):
    """Two jobs submitted at one instant, both due at 0.3 on two servers, and
    a same-instant loop callback that sets its own timer at 0.3; job 1's thread
    ends before or after the loop takes that callback (the wall order). The
    timers in the order they were set."""
    import threading

    _env(monkeypatch, "dsv41_cal1")
    monkeypatch.setenv(compass_loop.LP_PLACE_ENV, "1" if lp else "0")
    loop = _PostLoop()
    ex = SimExecutor(loop, max_workers=2)
    try:
        ex.start_run()
        e0, e1 = threading.Event(), threading.Event()
        ex.submit(do_preprocess, e0, 0.3)
        ex.submit(do_preprocess, e1, 0.3)
        e0.set()
        _until(lambda: loop.posts.qsize() >= 1)
        if job1_before_the_loop:
            e1.set()
            _until(lambda: loop.posts.qsize() >= 2)
        loop.run_posts()  # the loop iteration that takes the threads' posts
        loop.call_at(0.3, loops_own_callback)  # the loop's own callback, same instant
        if not job1_before_the_loop:
            e1.set()
            _until(lambda: loop.posts.qsize() >= 1)
            loop.run_posts()
        ex.place_at_idle()  # the loop's idle point at this instant (nothing when off)
        loop.run_posts()
        return loop.timers()
    finally:
        ex.shutdown()


def test_job_results_are_set_in_one_order_whatever_the_wall_under_lp_place(monkeypatch):
    # wuhuikx/LLM-Booster#752 IRS hi c307 (g08 vs mi308-23, or one host at two loads): a job's
    # placement ran in whichever loop iteration took its thread's post, so its
    # result timer went before or after the same instant's other timers. Under
    # COMPASS_LP_PLACE the jobs are placed at the idle point only: one order.
    a = _race(monkeypatch, True, True)
    b = _race(monkeypatch, True, False)
    assert a == b == [(0.3, "loops_own_callback"), (0.3, 0), (0.3, 1)]


def test_without_lp_place_the_order_follows_the_wall(monkeypatch):
    # The race the switch removes, as it stands unset (byte-identical paths).
    a = _race(monkeypatch, False, True)
    b = _race(monkeypatch, False, False)
    assert a == [(0.3, 0), (0.3, 1), (0.3, "loops_own_callback")]
    assert b == [(0.3, 0), (0.3, "loops_own_callback"), (0.3, 1)]


def test_a_job_submitted_after_an_idle_point_placement_goes_at_the_next_one(
    monkeypatch,
):
    # A message taken at the same LP instant after an idle-point placement (a
    # request another LP released then) submits another job: whenever its
    # thread ends against the loop's own same-instant work, it is placed at
    # the next idle point, in job order.
    import threading

    def run(job1_before_the_loop):
        _env(monkeypatch, "dsv41_cal1")
        monkeypatch.setenv(compass_loop.LP_PLACE_ENV, "1")
        loop = _PostLoop()
        ex = SimExecutor(loop, max_workers=2)
        try:
            ex.start_run()
            e0, e1 = threading.Event(), threading.Event()
            e0.set()
            ex.submit(do_preprocess, e0, 0.3)
            _until(lambda: loop.posts.qsize() >= 1)
            loop.run_posts()
            ex.place_at_idle()  # the first idle point: job 0
            ex.submit(do_preprocess, e1, 0.3)  # the message's job, same instant
            if job1_before_the_loop:
                e1.set()
                _until(lambda: loop.posts.qsize() >= 1)
                loop.run_posts()
            loop.call_at(0.3, loops_own_callback)
            if not job1_before_the_loop:
                e1.set()
                _until(lambda: loop.posts.qsize() >= 1)
                loop.run_posts()
            ex.place_at_idle()  # the next idle point: job 1
            return loop.timers()
        finally:
            ex.shutdown()

    assert run(True) == run(False) == [(0.3, 0), (0.3, "loops_own_callback"), (0.3, 1)]


def test_frames_timers_are_set_in_one_order_whatever_the_wall_under_lp_place():
    # The output threads' frames (job_begin / job_end): under COMPASS_LP_PLACE
    # a frame's end is recorded and its timer set at the idle point, in
    # (completion, channel, seq) order, whichever thread ended first.
    import threading
    from types import SimpleNamespace

    from atom.utils.compass_loop import CompassEventLoop

    def run(order):
        fake = SimpleNamespace(
            detok=threading.local(),
            lp=True,
            frames=[],
            frames_lock=threading.Lock(),
            rt=SimpleNamespace(lock=threading.Lock(), taken_by={}),
            wakes=[],
            timed=[],
        )
        fake.executor = SimpleNamespace(
            note=lambda kind, c, taken: fake.timed.append((c, taken))
        )
        fake._wake_loop = lambda: fake.wakes.append(1)
        fake.call_at = lambda when, callback, *args: None
        fake._post = lambda due: None

        def frame(seq, cost):
            fake.rt.taken_by[threading.current_thread()] = ("P->D:relay", seq)
            CompassEventLoop.job_begin(fake, 1.0)
            compass_loop.charge(cost)
            CompassEventLoop.job_end(fake)

        for seq, cost in order:
            t = threading.Thread(target=frame, args=(seq, cost))
            t.start()
            t.join()
        assert (
            fake.timed == [] and len(fake.wakes) == 2
        )  # nothing timed before the idle point
        assert CompassEventLoop.drain_frames(fake) is True
        return fake.timed

    a = run([(7, 0.2), (3, 0.2)])
    b = run([(3, 0.2), (7, 0.2)])
    assert (
        a
        == b
        == [
            (pytest.approx(1.2), ("P->D:relay", 3)),
            (pytest.approx(1.2), ("P->D:relay", 7)),
        ]
    )


def test_a_trace_line_past_the_inf_grant_writes_inf(monkeypatch, tmp_path):
    # wuhuikx/LLM-Booster#752 IRSW3 w1c16 (g08, mi308-18): past the run's +inf grant a frontend's
    # teardown reached the idle point with COMPASS_STATION_TRACE=1; the trace
    # line's LP time is not finite (it raised OverflowError there, so that
    # frontend wrote no hand-in). Written as "inf"; a finite time as LP ns.
    from types import SimpleNamespace

    ex = SimExecutor(_PostLoop(), max_workers=1)
    try:
        ex.trace = open(  # noqa: SIM115 - closed below
            tmp_path / "station.trace", "a", buffering=1
        )
        monkeypatch.setattr(
            compass_loop.clock, "installed", lambda: SimpleNamespace(now=float("inf"))
        )
        ex.note("idle")
        monkeypatch.setattr(
            compass_loop.clock, "installed", lambda: SimpleNamespace(now=1.5)
        )
        ex.note("hold", 0.25, 1.75)
        ex.trace.close()
        assert (tmp_path / "station.trace").read_text().splitlines() == [
            "inf idle",
            "1500000000 hold 0.25 1.75",
        ]
    finally:
        ex.shutdown()
