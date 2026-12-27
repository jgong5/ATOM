# SPDX-License-Identifier: MIT
"""``serve_lead`` (D3.9 decisions 2 and 3): a serving prefill stage's least notice and its standing promise,
held as properties over random writes priced through every serving model the connector runs (#6216):

* **The least notice** (`transfer.serve_least_notice_s`, `transfer.least_notice_s` from a run file): no transfer's
  write-done leaves sooner than its write request's arrival plus it, whatever its sizes, arrival, device queue,
  send pool, workers, call law, NIC fluid and helper host.
* **A transfer's least end** (`StageServe.least_end`, `SerialServe.least_end`): never lowered as its calls are
  decided, and no later than its write-done.
* **The standing promise** (the connector's ``_standing_at``): at each clock call it falls only where the runtime
  lets it (to a request released since plus the least notice), and no write-done leaves before the promise told or,
  where lower, a request released since plus the least notice -- as `LPRuntime.stamp_send` checks a departure.
"""

import collections
import dataclasses
import functools
import json
import math
import pickle
import random
import threading
from types import SimpleNamespace

import pytest
from test_spec_schema import DOCUMENT

from compass.core import runfile as core_runfile
from compass.cost.kv_transfer import Scope, ServeModel
from compass.cost.spec import MachineSpec
from compass.engines.atom.kv import connector
from compass.engines.atom.kv.helper_host import HELPER_HOST, SIZES, HelperHost
from compass.engines.atom.kv.stage_stream import StageTimeline
from compass.engines.atom.kv.transfer import (
    CALL_LAW,
    CALL_LAW_KEY,
    CALL_NIC_PS,
    NOTICE_SLACK_S,
    CallLaw,
    DeviceQueue,
    NicPS,
    PSLaw,
    SendWorkers,
    SerialServe,
    StageServe,
    Wire,
    carried_call_law,
    first_done,
    least_notice_s,
    serve_least_notice_s,
    settle_ps,
    settle_serial,
)

INF = math.inf
CLS = connector.SimulatedKVConnectorScheduler
BINS = [[1, 1], [2, 3], [4, 7], [8, 64]]
#: How far a least end may move down between two readings: its float sums' rounding, far below `NOTICE_SLACK_S`.
ROUNDING = 1e-9
MODES = ("plain", "pool", "serial", "gap", "ps", "ps_hh")


# -- random serving models ---------------------------------------------------------------------------------------


def serve_model(rng: random.Random) -> ServeModel:
    return ServeModel(
        chunk_bytes=rng.choice((16, 32, 64)),
        call_bandwidth_bytes_per_s=rng.uniform(200.0, 2000.0),
        call_s=rng.uniform(0.0, 0.03),
        gather_s=rng.uniform(0.0, 0.03),
        gather_one_s=rng.uniform(0.0, 0.05),
        stagger_s=rng.uniform(0.0, 0.02),
        device_wait=rng.choice((0.0, rng.uniform(0.0, 1.0), 1.0)),
        writes=rng.randint(1, 4),
    )


def call_law(rng: random.Random) -> CallLaw:
    return CallLaw(
        gap_g0_s=rng.uniform(0.0, 0.01),
        gap_g1_s=rng.uniform(0.0, 0.005),
        gap_k_s=rng.uniform(0.5, 2.0),
        gap_c1_s=rng.uniform(0.0, 1.0),
        gap_c2_s=rng.uniform(0.0, 0.1),
        call_c0_s=rng.uniform(0.0, 0.01),
    )


def ps_law(rng: random.Random) -> PSLaw:
    solo = rng.uniform(200.0, 2000.0)
    return PSLaw(
        call_ps_c0_s=rng.uniform(0.0, 0.02),
        call_ps_solo_bytes_per_s=solo,
        call_ps_nic_bytes_per_s=solo * rng.uniform(0.5, 4.0),
        call_ps_get_weight=rng.uniform(0.0, 2.0),
        call_ps_put_weight=rng.uniform(0.0, 1.0),
        call_ps_issue_hold_s=rng.choice((0.0, rng.uniform(0.0, 0.005))),
    )


def helper_host(rng: random.Random, serve: ServeModel, law: CallLaw) -> HelperHost:
    """A helper-host law whose head excess reaches below the gather (a ready time before its ask)."""

    def table(lo, hi):
        return {s: [rng.uniform(lo, hi) for _ in BINS] for s in SIZES}

    doc = {
        "m_bins": BINS,
        "head_excess_s": table(-serve.gather_s - 0.02, 0.02),
        "tail_a_s": table(0.0, 0.01),
        "tail_b_s": table(0.0, 0.01),
        "gap_m_g0_s": rng.uniform(0.0, 0.005),
        "gap_m_g1_s": rng.uniform(0.0, 0.002),
    }
    if rng.random() < 0.25:  # the placebo control: every lookup at a fixed m
        doc["m_fixed"] = {
            "head": rng.uniform(1, 9),
            "tail": rng.uniform(1, 9),
            "gap": rng.uniform(1, 9),
        }
    base = {"gap_k_s": law.gap_k_s, "gap_c1_s": law.gap_c1_s, "gap_c2_s": law.gap_c2_s}
    return HelperHost(doc, base)


def timeline(rng: random.Random, t0: float, t1: float, n: int):
    """`n` forwards launched in order over ``[t0, t1]``, each ``(l0, l1, d0, d1)``, the device behind at times."""
    out, l0, end = [], t0, t0
    for _ in range(n):
        l0 += rng.uniform(0.0, 2 * (t1 - t0) / n)
        l1 = l0 + rng.uniform(0.0, 0.02)
        d0 = max(l0, end) + rng.uniform(0.0, 0.03)
        end = d0 + rng.uniform(0.0, 0.08)
        out.append((l0, l1, d0, end))
    return out


# -- a transfer's least end, job by job --------------------------------------------------------------------------


def _check_rising(job, seen: dict, law=None, nic=None) -> None:
    """Each job's least end is at least what it was (rounding aside); recorded in `seen`."""
    le = job.least_end(law, nic) if isinstance(job, SerialServe) else job.least_end(law)
    prev = seen.get(id(job), -INF)
    assert le >= prev - ROUNDING, f"a least end fell from {prev!r} to {le!r}"
    seen[id(job)] = max(prev, le)


def _write_done(job) -> float:
    return job.notice_at() if getattr(job, "hh", None) is not None else job.done


@pytest.mark.parametrize("seed", range(60))
def test_a_stage_serve_s_least_end_rises_to_its_end_and_its_end_follows_the_least_notice(
    seed,
):
    rng = random.Random(seed)
    serve = serve_model(rng)
    law = (
        call_law(rng) if rng.random() < 0.5 else None
    )  # StageServe under a gap: as SerialServe.decide adds it
    ln = serve_least_notice_s(serve)
    queue = DeviceQueue()
    for w in timeline(rng, 0.0, 3.0, 40):
        queue.add(*w)
    jobs = [
        StageServe(serve, rng.uniform(0.0, 2.0), rng.randint(1, 600)) for _ in range(8)
    ]
    seen: dict = {}
    t = 0.0
    while any(j.done is None for j in jobs):
        for j in jobs:
            _check_rising(j, seen, law)
        t += rng.uniform(0.0, 0.2)
        for j in jobs:
            if law is None:
                j.advance(t, queue)
            else:  # the gap's pricing, `SerialServe.decide`'s, on a plain job: each call at its ask
                for w in j.writes:
                    while w[1] > 0 and w[0] <= t:
                        e = w[0]
                        first = (
                            serve.gather_s + serve.gather_one_s / j.n if w[2] else 0.0
                        )
                        moved = min(float(serve.chunk_bytes), w[1])
                        w[0] = (
                            e
                            + first
                            + serve.call_s
                            + moved / serve.call_bandwidth_bytes_per_s
                        )
                        w[1] -= moved
                        w[0] += law.gap(rng.randint(1, 9)) if w[1] > 0 else 0.0
                        w[2] = False
                if j.done is None and all(w[1] <= 0 for w in j.writes):
                    j.done = max(w[0] for w in j.writes)
    for j in jobs:
        _check_rising(j, seen, law)
        assert j.done >= seen[id(j)] - ROUNDING
        assert max(j.done, j.arrival) >= j.arrival + ln


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("mode", ("serial", "gap", "ps", "ps_hh"))
def test_a_serial_job_s_least_end_rises_to_its_write_done(seed, mode):
    """`SerialServe` jobs decided by `advance`, `settle_serial` or `settle_ps` over random passes, some at a
    forward's horizon, with Store windows joining the fluid: each least end only rises, and the write-done lies at
    or past it and past its arrival plus the least notice."""
    rng = random.Random(1000 + seed)
    serve = serve_model(rng)
    law = call_law(rng) if mode != "serial" else None
    ps = ps_law(rng) if mode.startswith("ps") else None
    hh = helper_host(rng, serve, law) if mode == "ps_hh" else None
    ln = serve_least_notice_s(serve, ps, hh, law)
    tl = StageTimeline()
    for w in timeline(rng, 0.0, 3.0, 40):
        tl.add(*w)
    jobs = []
    worker = 0
    for a in sorted(rng.uniform(0.0, 2.0) for _ in range(8)):
        workers = [(worker + i) % 16 for i in range(serve.writes)]
        worker += serve.writes
        j = SerialServe(
            serve,
            a,
            rng.randint(1, 600),
            workers,
            connector.SERIAL_WORKERS,
            tl.launched,
        )
        if hh is not None:
            j.hh, j.hh_b = hh, [0.0] * len(j.writes)
        jobs.append(j)
    nic, spans = (NicPS(ps) if ps is not None else None), Wire()
    seen: dict = {}
    t = 0.0
    while any(j.done is None for j in jobs) and t < 1e4:
        live = [j for j in jobs if j.a <= t]  # a transfer joins once started
        for j in live:
            _check_rising(j, seen, law, nic)
        t += rng.uniform(0.0, 0.2) if t < 5.0 else 50.0
        if (
            nic is not None and rng.random() < 0.3
        ):  # a Store window on the NIC, maybe learned late
            s = t + rng.uniform(-0.1, 0.3)
            (nic.gets if rng.random() < 0.5 else nic.puts).add(
                s, s + rng.uniform(0.0, 0.3)
            )
        live = [j for j in jobs if j.a <= t]
        if nic is not None:
            settle_ps(live, t, False, law, True, nic, spans, 16)
        elif law is not None:
            horizon = (
                rng.random() < 0.3
            )  # at a forward's price: the calls asked before its return
            settle_serial(
                live, t + 0.1 if horizon else t, horizon, law, True, spans, 16
            )
        for j in live:
            j.advance(t, None)
    for j in jobs:
        assert j.done is not None
        _check_rising(j, seen, law, nic)
        assert _write_done(j) >= seen[id(j)] - ROUNDING
        assert max(_write_done(j), j.a) >= j.a + ln


# -- the standing promise, on a stage as the connector serves -----------------------------------------------------


class Frame:
    def __init__(self, body: bytes) -> None:
        self.bytes = body


class ReqSock:
    """A stage's end of one ``kv_write_req`` channel: what the runtime released (`buf`, as `WrappedSocket` holds
    it), taken in ``(arrival, seq)`` order."""

    def __init__(self, rt, ch: str) -> None:
        self.rt, self.ch, self.buf, self.seq = rt, ch, [], 0

    def release(self, said: tuple) -> None:
        self.buf.append((self.ch, said[2], self.seq, [Frame(pickle.dumps(said))]))
        self.rt.released.setdefault(self.ch, set()).add(self.seq)
        self.seq += 1

    def settle(self) -> None:
        pass

    def _ready(self) -> list:
        return sorted((f[1], f[2]) for f in self.buf if self.rt.is_released(f[0], f[2]))

    def poll(self, timeout=None) -> bool:
        return bool(self._ready())

    def recv(self) -> bytes:
        _, seq = self._ready()[0]
        k = next(i for i, f in enumerate(self.buf) if f[2] == seq)
        return self.buf.pop(k)[3][0].bytes


class DoneSock:
    """A stage's end of its ``kv_write_done`` channel: each notice's transfer and arrival."""

    def __init__(self) -> None:
        self.msgs: list = []

    def send(self, body, at=None) -> None:
        self.msgs.append((pickle.loads(body)[0], at))


class FakeRuntime:
    def __init__(self) -> None:
        self.now, self.lock, self.released = 0.0, threading.Lock(), {}

    def is_released(self, ch: str, seq: int) -> bool:
        return seq in self.released.get(ch, ())


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def serving_stage(
    mode: str,
    rng: random.Random,
    latency: float,
    serve=None,
    ps=None,
    hh=None,
    law=None,
):
    """A later stage (1 of 4) serving its writes as the connector's `__init__` leaves it under `mode`; the serving
    model, the call law, the NIC's law and the helper host's random where not given."""
    serve = serve or serve_model(rng)
    pool = mode != "plain"
    serial = mode in ("serial", "gap", "ps", "ps_hh")
    law = (law or call_law(rng)) if mode in ("gap", "ps", "ps_hh") else None
    ps = (ps or ps_law(rng)) if mode in ("ps", "ps_hh") else None
    hh = (hh or helper_host(rng, serve, law)) if mode == "ps_hh" else None
    rt = FakeRuntime()
    pair = ("engine-D", 0)
    st = Stage(
        is_producer=True,
        _jobs=[],
        _queue=DeviceQueue(),
        _tasks_ended=[],
        _done_socks={pair: DoneSock()},
        _socks={},
        _latency_s=latency,
        _stage=1,
        _pp_size=4,
        _serve=serve,
        _dp_rank=0,
        _aborted=set(),
        _released={},
        _due={},
        _snapshot=[],
        _extra={},
        _awaiting_send=set(),
        _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
        _rt=rt,
        _pool_waiting=collections.deque(),
        _pool_ends=[],
        _pool_floor=-INF,
        _pool_cap=16 if pool else None,
        _serial=SendWorkers(16) if serial else None,
        _serial_tl=StageTimeline(),
        _serial_l0=-INF,
        _call_law=law,
        _call_gap=law is not None,
        _wspans=Wire(),
        _call_said=False,
        _nic=NicPS(ps) if ps is not None else None,
        _hh=hh,
        _take_arrival=False,
        _notice=False,
        _least_notice=serve_least_notice_s(serve, ps, hh, law),
    )
    st._socks[pair] = ReqSock(rt, "engine-D->engine-P-pp1:kv_write_req")
    for name in (
        "_write_requests",
        "_take_write_requests",
        "_serve_take",
        "_serve_settle",
        "_drop_claim",
    ):
        setattr(st, name, functools.partial(getattr(CLS, name), st))
    return st, pair


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("mode", MODES)
def test_no_write_done_leaves_before_the_standing_promise_and_it_falls_only_to_a_request_released_since(
    mode, seed
):
    rng = random.Random(7919 * seed + MODES.index(mode))
    latency = rng.uniform(1e-4, 2e-3)
    st, pair = serving_stage(mode, rng, latency)
    ln, sock, done = st._least_notice, st._socks[pair], st._done_socks[pair]
    arrivals = {}
    requests = []
    for i in range(rng.randint(5, 25)):
        a = rng.uniform(0.0, 2.0)
        blocks = (
            rng.choice((None, "release")) if rng.random() < 0.1 else rng.randint(1, 600)
        )
        requests.append((a, (f"t{i}", blocks, a, 0)))
        if isinstance(blocks, int):
            arrivals[f"t{i}"] = a
    requests.sort(key=lambda r: r[0])
    forwards = timeline(rng, 0.0, 3.0, 30)
    told, since, sent = -INF, INF, 0

    def check_sends() -> None:
        nonlocal sent
        for tid, at in done.msgs[sent:]:
            departure = (
                at - latency
            )  # as the runtime reads it back (`LPRuntime.stamp_send`)
            assert departure >= min(told, since + ln), (tid, departure, told, since)
            assert departure >= arrivals[tid] + ln, (tid, departure, arrivals[tid])
        sent = len(done.msgs)

    t = 0.0
    for step in range(200):
        t = (
            t + rng.uniform(0.0, 0.05) if step < 160 else t + 1.0
        )  # then let every transfer end
        st._rt.now = t
        while requests and requests[0][0] <= t:  # the grant releases what arrived by it
            a, said = requests.pop(0)
            sock.release(said)
            since = min(since, a)
        while forwards and forwards[0][0] <= t:
            window = forwards.pop(0)
            if st._serial is not None:
                CLS._serial_add(st, window)
            else:
                st._queue.add(*window)
            if st._serial is not None and st._nic is None and rng.random() < 0.5:
                # at the forward's price: take, and decide the calls asked before its return
                st._take_write_requests()
                CLS._serve_settle(
                    st, t, t + (window[1] - window[0]) + (window[3] - window[2])
                )
                check_sends()
        if (
            rng.random() < 0.5
        ):  # the stage takes and decides now; else its requests wait, released
            st._take_write_requests()
            if st._jobs or st._pool_waiting:
                CLS._serve_settle(st, t)
            check_sends()
        p = CLS._standing_at(st, pair)  # the clock call's promise
        if p != told:
            assert p >= min(told, since + ln), (p, told, since)
            told, since = p, INF
    assert not st._jobs and not st._pool_waiting and not sock.buf
    assert {tid for tid, _ in done.msgs} == set(arrivals)
    assert CLS._standing_at(st, pair) == INF


# -- the least notice from a run file, and the stage's registration ----------------------------------------------

SERVE_FIELDS = {
    "serve_chunk_bytes": 8388608,
    "serve_call_bandwidth_bytes_per_s": 8.0e9,
    "serve_call_s": 3.0e-4,
    "serve_gather_s": 2.5e-3,
    "serve_gather_one_s": 9.0e-3,
    "serve_stagger_s": 1.4e-3,
    "serve_device_wait": 0.7,
}


def run_file(**fields) -> dict:
    machine = json.loads(json.dumps(DOCUMENT))
    machine["interconnect"]["inter_node"].update(fields)
    return {"machine": machine, "kv_link": "inter_node"}


def test_the_declared_least_notice_reads_the_run_file_alone_and_holds_under_every_mode(
    tmp_path, monkeypatch
):
    """`least_notice_s(run)`: the least over every mode, whichever switches the processes set (the helper host's head
    excess has no floor in the run file: 0), never above a mode's own; refused without a serving link.
    """
    run = run_file(**SERVE_FIELDS)
    for name in (CALL_NIC_PS, HELPER_HOST):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(
        CALL_LAW, str(tmp_path / "none.json")
    )  # no law file: the environment is not read
    assert least_notice_s(run) == 0.0
    serve = ServeModel.from_spec(
        MachineSpec.from_mapping(run["machine"]), Scope.INTER_NODE
    )
    rng = random.Random(11)
    for _ in range(50):
        ps, hh = ps_law(rng), helper_host(rng, serve, call_law(rng))
        assert least_notice_s(run) <= min(
            serve_least_notice_s(serve),
            serve_least_notice_s(serve, ps),
            serve_least_notice_s(serve, ps, hh),
        )
    with pytest.raises(ValueError, match="no serve_"):
        least_notice_s(run_file())
    with pytest.raises(ValueError, match="kv_link"):
        least_notice_s({"machine": run["machine"]})


def test_a_stage_s_own_least_notice_is_its_mode_s(tmp_path):
    """`serve_least_notice_s`, the connector's own, at one call (a slow call rate makes a second call dear): the
    link's gather and call; under the NIC's fluid its call's fixed part, not the link's call; under the helper host
    its least head and A at one call's size; 0 below 0. The laws as the connector loads them from the law file.
    """
    serve = ServeModel(8388608, 1e6, 3.0e-4, 2.5e-3, 0.0, 1.4e-3, 0.7)
    assert serve_least_notice_s(serve) == pytest.approx(
        2.5e-3 + 3.0e-4 - NOTICE_SLACK_S, abs=1e-15
    )
    law = {f.name: 1e-4 for f in dataclasses.fields(CallLaw)} | {
        "gap_k_s": 1.0,
        "call_ps_c0_s": 2.2e-4,
    }
    law |= {
        "call_ps_solo_bytes_per_s": 1e6,
        "call_ps_nic_bytes_per_s": 2.6e10,
        "call_ps_issue_hold_s": 1.5e-4,
    }
    law |= {"call_ps_get_weight": 1.5, "call_ps_put_weight": 0.5}
    head = {s: [0.004, -0.002, 0.001] for s in SIZES} | {"1": [0.004, 0.003, 0.009]}
    hh = {
        "m_bins": [[1, 2], [3, 5], [6, 64]],
        "head_excess_s": head,
        "gap_m_g0_s": 4e-4,
        "gap_m_g1_s": 3e-4,
    }
    hh |= {
        "tail_a_s": {s: [0.003, 0.002, 0.005] for s in SIZES},
        "tail_b_s": {s: [0.004] * 3 for s in SIZES},
    }
    path = tmp_path / "law.json"
    path.write_text(json.dumps({"law": law, "helper_host": hh}))
    ps, gap = PSLaw.load(str(path)), CallLaw.load(str(path))
    assert serve_least_notice_s(serve, ps, law=gap) == pytest.approx(
        2.5e-3 + 2.2e-4 - NOTICE_SLACK_S, abs=1e-15
    )
    assert serve_least_notice_s(
        serve, ps, HelperHost.load(str(path)), gap
    ) == pytest.approx(
        2.5e-3 + 0.003 + 2.2e-4 + 0.002 - NOTICE_SLACK_S,
        abs=1e-15,  # size 1's least head and A
    )
    hh["head_excess_s"] = {s: [-0.01] * 3 for s in SIZES}
    path.write_text(json.dumps({"law": law, "helper_host": hh}))
    assert (
        serve_least_notice_s(serve, ps, HelperHost.load(str(path)), gap) == 0.0
    )  # past its arrival, nothing more


def test_the_least_notice_is_the_least_over_a_write_s_calls():
    """A write of `n` calls gathers ``gather_one_s / n`` less and moves `n - 1` whole chunks more: on M3.1's CAL
    serve fields (8 MiB calls at 8 GB/s, gather 2.5 ms + 9 ms / n, a call 0.3 ms) one call takes 11.8 ms and three
    8.5 ms, the least; with a gap law each further call takes its gap too."""
    serve = ServeModel(8388608, 8.0e9, 3.0e-4, 2.5e-3, 9.0e-3, 1.4e-3, 0.7)
    more = 3.0e-4 + 8388608 / 8.0e9
    assert serve_least_notice_s(serve) == pytest.approx(
        2.5e-3 + 9.0e-3 / 3 + 3.0e-4 + 2 * more - NOTICE_SLACK_S
    )
    gap = CallLaw(1e-3, 0.0, 1.0, 0.0, 0.0, 0.0)  # 1 ms a gap: two calls now the least
    assert serve_least_notice_s(serve, law=gap) == pytest.approx(
        2.5e-3 + 9.0e-3 / 2 + 3.0e-4 + more + 1e-3 - NOTICE_SLACK_S
    )
    free = ServeModel(
        1, float("inf"), 0.0, 2.5e-3, 9.0e-3, 0.0, 0.0
    )  # calls cost nothing: the gather alone
    assert (
        serve_least_notice_s(free) == 2.5e-3 - NOTICE_SLACK_S
    )  # past the writes searched, their floor


def _registering_stage(least: float, lookahead: float = 1e-4):
    table = SimpleNamespace(
        standing=lambda ch: ch.endswith("kv_write_done#dp0.dp0"),
        opened_by=lambda ch: (("engine-D->engine-P-pp1:kv_write_req#dp0.dp0",), least),
        lookahead=lambda ch: lookahead,
    )
    rt = SimpleNamespace(table=table, standing_fns={}, me="engine-P-pp1")
    serve = ServeModel(8, 1e9, 3e-4, 2.5e-3, 0.0, 0.0, 0.5, writes=4)
    socks = {
        ("engine-D", 0): SimpleNamespace(
            ch="engine-P-pp1->engine-D:kv_write_done#dp0.dp0"
        ),
        ("engine-D", 1): SimpleNamespace(
            ch="engine-P-pp1->engine-D:kv_write_done#dp0.dp1"
        ),
    }
    return Stage(_rt=rt, _done_socks=socks, _serve=serve, _stage=1, _latency_s=1e-4), rt


def test_a_serving_stage_registers_a_standing_function_per_standing_channel_and_refuses_a_higher_least():
    own = serve_least_notice_s(
        ServeModel(8, 1e9, 3e-4, 2.5e-3, 0.0, 0.0, 0.5, writes=4)
    )
    st, rt = _registering_stage(own)
    CLS._standing_setup(st)
    assert list(rt.standing_fns) == ["engine-P-pp1->engine-D:kv_write_done#dp0.dp0"]
    assert st._least_notice == own
    st._jobs, st._pool_waiting, st._socks = [], (), {}
    assert (
        rt.standing_fns["engine-P-pp1->engine-D:kv_write_done#dp0.dp0"]() == INF
    )  # nothing open
    with pytest.raises(ValueError, match="least notice"):
        CLS._standing_setup(_registering_stage(own * 1.01)[0])
    with pytest.raises(ValueError, match="lookahead|carries a notice"):
        CLS._standing_setup(_registering_stage(own, lookahead=2e-4)[0])


def test_the_promise_reads_each_request_released_and_not_yet_taken():
    """A request released and not taken counts at its arrival plus the least notice; one read ahead of its release,
    a release of the head's blocks and a request with no write do not; taken, it keeps that term as its floor.
    """
    st, pair = serving_stage("ps_hh", random.Random(5), 1e-3)
    sock, rt = st._socks[pair], st._rt
    st._least_notice, rt.now = 0.5, 0.5
    sock.release(("t0", 100, 0.75, 0))
    sock.release(("t1", "release", 0.3, 0))
    sock.release(("t2", None, 0.4, 0))
    sock.buf.append(
        (sock.ch, 0.6, 99, [Frame(pickle.dumps(("t3", 100, 0.6, 0)))])
    )  # read ahead of its release
    assert CLS._standing_at(st, pair) == 0.75 + 0.5
    rt.now = 0.8
    st._take_write_requests()
    assert [f[2] for f in sock.buf] == [99] and st._jobs
    assert CLS._standing_at(st, pair) >= 0.75 + 0.5
    rt.now = 2.0  # the clock past every least end: no sooner than the clock
    assert CLS._standing_at(st, pair) >= (2.0 + 1e-3) - 1e-3


@pytest.mark.parametrize("mode", MODES)
def test_lone_transfers_on_an_idle_stage_reach_the_least_notice(mode):
    """The least notice is reached, so no term in it is too high nor any write it searches missed: one transfer of
    one write and `n` calls (n 1 to 6, the last of one byte), alone on an idle stage (no forward, no stagger, a free
    issue token, no gap, the helper host's head and A at m 1), each decided at its calls' asks or at the stop at its
    end (`NOTICE_AT_DONE`), leaves no sooner than its arrival plus its mode's least notice, and the earliest of them
    within the slack and its byte's time of it. The gather per call (30 ms over `n`) against each call's 4 ms (2 ms
    on the fluid) puts the least at three or four calls. Released and not yet taken, a request stands at exactly its
    arrival plus the least notice in the promise."""
    serve = ServeModel(64, 1e6, 0.004, 0.003, 0.03, 0.0, 0.0, writes=1)
    ps = PSLaw(0.002, 1e6, 1e6, 1.0, 1.0, 0.0)
    no_gap = CallLaw(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    doc = {"m_bins": BINS, "gap_m_g0_s": 0.0, "gap_m_g1_s": 0.0}
    doc |= {"head_excess_s": {s: [-0.001, 0.002, 0.003, 0.004] for s in SIZES}}
    doc |= {
        "tail_a_s": {s: [0.0005, 0.001, 0.001, 0.001] for s in SIZES},
        "tail_b_s": {s: [0.001] * 4 for s in SIZES},
    }
    hh = HelperHost(doc, {"gap_k_s": 1.0, "gap_c1_s": 0.0, "gap_c2_s": 0.0})
    a, lead = 1.0, []
    for n in range(1, 7):
        st, pair = serving_stage(
            mode, random.Random(0), 1e-3, serve=serve, ps=ps, hh=hh, law=no_gap
        )
        ln, sock, done = st._least_notice, st._socks[pair], st._done_socks[pair]
        st._rt.now = a
        sock.release(("t0", (n - 1) * 64 + 1, a, 0))
        assert CLS._standing_at(st, pair) == a + ln
        st._take_write_requests()
        while (
            not done.msgs
        ):  # decided at each call's ask, or on the fluid at the stop at its end
            jobs = [job for job, *_ in st._jobs]
            if st._nic is not None:
                t = first_done(
                    jobs, st._rt.now, st._call_law, True, st._wspans, 16, ps=st._nic
                )
            else:
                t = min(job.next_ask() for job in jobs)
            st._rt.now = max(st._rt.now, t)
            CLS._serve_settle(st, st._rt.now)
        ((_, at),) = done.msgs
        lead.append((at - 1e-3) - (a + ln))
    assert min(lead) >= 0.0
    assert min(lead) <= 1e-5, lead


# -- the call law carried in the run file (`kv_call_law`) --------------------------------------------------------


def k2p_like_law() -> dict:
    """A call law file's content: the gap law, the NIC's fair share and the helper host's tables."""
    law = {
        "gap_g0_s": 3.8e-4,
        "gap_g1_s": 2.7e-4,
        "gap_k_s": 2.08e-2,
        "gap_c1_s": 9.5e-4,
        "gap_c2_s": 8.9e-4,
    }
    law |= {
        "call_c0_s": 2.22e-4,
        "call_ps_c0_s": 2.2e-4,
        "call_ps_solo_bytes_per_s": 9e9,
    }
    law |= {
        "call_ps_nic_bytes_per_s": 3e10,
        "call_ps_get_weight": 1.5,
        "call_ps_put_weight": 0.5,
    }
    law |= {"call_ps_issue_hold_s": 1.5e-4}
    bins = [[1, 2], [3, 5], [6, 64]]
    head = {s: [0.004, -0.0015, 0.001] for s in SIZES} | {"1": [0.004, 0.003, 0.009]}
    tail = {s: [0.003, 0.0005, 0.005] for s in SIZES}
    hh = {
        "m_bins": bins,
        "head_excess_s": head,
        "tail_a_s": tail,
        "tail_b_s": {s: [0.004] * 3 for s in SIZES},
    }
    return {
        "law": law,
        "helper_host": hh | {"gap_m_g0_s": 4e-4, "gap_m_g1_s": 3e-4},
        "provenance": "test",
    }


def test_the_declared_least_notice_reads_the_law_the_run_file_carries(
    tmp_path, monkeypatch
):
    """With `CALL_LAW_KEY`, each law mode's least from the law's own terms, the least over every mode declared;
    each mode the law cannot build counts not; never above a stage's own on that law; the environment unread.
    """
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"law": {}}))
    monkeypatch.setenv(CALL_LAW, str(other))  # another law in the environment: not read
    doc = k2p_like_law()
    run = run_file(**SERVE_FIELDS) | {CALL_LAW_KEY: doc}
    serve = ServeModel.from_spec(
        MachineSpec.from_mapping(run["machine"]), Scope.INTER_NODE
    )
    path = tmp_path / "law.json"
    path.write_text(json.dumps(doc, indent=2))  # a stage's own file, the same law
    gap, ps, hh = (
        CallLaw.load(str(path)),
        PSLaw.load(str(path)),
        HelperHost.load(str(path)),
    )
    plain, gapped = serve_least_notice_s(serve), serve_least_notice_s(serve, law=gap)
    fluid, helped = serve_least_notice_s(serve, ps, law=gap), serve_least_notice_s(
        serve, ps, hh, gap
    )
    assert (
        least_notice_s(run) == min(plain, gapped, fluid, helped) == helped < fluid
    )  # a negative head excess
    without = {
        k: v for k, v in doc.items() if k != "helper_host"
    }  # the helper host cannot run on it
    assert least_notice_s(run | {CALL_LAW_KEY: without}) == min(plain, gapped, fluid)
    no_ps = {
        "law": {k: v for k, v in doc["law"].items() if not k.startswith("call_ps")}
    }
    assert (
        least_notice_s(run | {CALL_LAW_KEY: no_ps}) == plain
    )  # no fair share: the call gap at most
    assert (
        least_notice_s(run | {CALL_LAW_KEY: {"law": {}}}) == plain
    )  # no law mode runs
    assert (
        least_notice_s(run_file(**SERVE_FIELDS)) == 0.0
    )  # no key: the law modes' terms have no floor


def test_the_run_file_carries_the_law_its_prefill_instances_name(tmp_path, monkeypatch):
    """`carried_call_law`: the content of the law file each prefill instance names (this process's environment by
    default), parsed as the stages parse it; None where none names one; laws of different content refuse.
    """
    monkeypatch.delenv(CALL_LAW, raising=False)
    assert carried_call_law() is None
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps(k2p_like_law()))
    b.write_text(
        json.dumps(k2p_like_law(), indent=4)
    )  # the same law, written otherwise
    c.write_text(json.dumps({"law": {"gap_g0_s": 1.0}}))
    monkeypatch.setenv(CALL_LAW, str(a))
    assert carried_call_law() == k2p_like_law()

    def inst(name, path):
        return name, (lambda: {CALL_LAW: str(path)} if path else {})

    assert (
        carried_call_law(
            [inst("prefill0", a), inst("prefill1", b), inst("prefill2", None)]
        )
        == k2p_like_law()
    )
    with pytest.raises(ValueError, match="prefill0.*prefill1|prefill1.*prefill0"):
        carried_call_law([inst("prefill0", a), inst("prefill1", c)])


def test_a_serving_stage_under_a_law_mode_refuses_a_run_file_of_another_law(
    tmp_path, monkeypatch
):
    """`_standing_setup` under a law mode (the call law loaded): the run file must carry the stage's law, as its
    content, or the stage refuses by name; without a law mode it reads none."""
    own = serve_least_notice_s(
        ServeModel(8, 1e9, 3e-4, 2.5e-3, 0.0, 0.0, 0.5, writes=4)
    )
    path = tmp_path / "law.json"
    path.write_text(json.dumps(k2p_like_law()))
    monkeypatch.setenv(CALL_LAW, str(path))
    run_path = tmp_path / "run.json"
    monkeypatch.setenv(core_runfile.ENV, str(run_path))

    def setup(carried, law_mode=True):
        run_path.write_text(
            json.dumps(
                {"bound_s": 100.0}
                | ({} if carried is None else {CALL_LAW_KEY: carried})
            )
        )
        st, rt = _registering_stage(own)
        st._call_law = CallLaw.load(str(path)) if law_mode else None
        CLS._standing_setup(st)
        return rt

    assert list(
        setup(json.loads(json.dumps(k2p_like_law(), indent=2))).standing_fns
    )  # one law
    with pytest.raises(ValueError, match=f"carries no {CALL_LAW_KEY}"):
        setup(None)
    with pytest.raises(ValueError, match="two laws"):
        setup(k2p_like_law() | {"provenance": "another fit"})
    assert list(setup(None, law_mode=False).standing_fns)  # no law mode: no law read
