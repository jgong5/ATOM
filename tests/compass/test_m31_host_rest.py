# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""COMPASS_HOST_REST: a serving prefill stage's host work outside its launches,
priced by what its engine did for the frame (`kv.host_rest`).

The law is a file the tests write, beside `test_m31_contention`'s. The forwards
are priced by `test_parity_record`'s runner as that file's are, their launches and
the work after them run on its clock beside the serving scheduler's own writes;
the stage loop is `test_m31_pp`'s.
"""

import dataclasses
import functools
import itertools
import json
import math
import random
import weakref
from types import SimpleNamespace

import pytest
import test_m31_contention
from conftest import atom_config_double
from test_fit_steps import PLATFORM
from test_host_device_recurrence import streak  # noqa: F401
from test_kv_note_projection import reprojected
from test_kv_remote_prefill import L, Script
from test_m31_contention import (  # noqa: F401
    SERVE,
    Authority,
    called,
    launching,
    law_at,
)
from test_m31_kv_serve import ENVS, HOPS, doc, law_file
from test_m31_pp import DATA, L_DATA, LAWS, MODELS, PARTS, TERM, C, _fwd, _stage
from test_memory_readings import META_8B
from test_parity_record import BLOCK, _config, _Runner
from test_run_step_grid import deployment, publish, run_file

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.json_file import read_jsonl
from compass.cost.kv_transfer import TransferModel
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle
from compass.engines.atom.kv import connector, stage_stream, transfer
from compass.engines.atom.kv.contention import LAUNCH_RUN, SEED_ENV, Contention
from compass.engines.atom.kv.helper_host import HELPER_HOST
from compass.engines.atom.kv.host_rest import HOST_REST, HostRest, Work
from compass.engines.atom.run import QUEUE_ENV
from compass.engines.atom.runner import pp_send
from compass.engines.atom.runner.overrides import (
    ADMISSION_IN_E,
    COST_WINDOW_ENV,
    HostDeviceRecurrence,
)
from compass.engines.atom.runner.pp_send import PP_IPC
from compass.engines.atom.topology import prefill_decode_table
from compass.pricing.step.step_stub import Coefficients, StepStubBackend

INF = math.inf
HEAD = {
    "frame_s": 6e-4,
    "queue_s": 8e-5,
    "admitted_s": 2.5e-4,
    "new_s": 1.4e-7,
    "found_s": 3e-8,
    "load_s": 2e-3,
    "loaded_s": 2.9e-7,
    "save_s": 1.3e-3,
    "queue_cap": 16,
}


def document(stages=4, **law):
    """A law of `stages` stages, no two of its numbers alike, `law` over its
    fields; one given None is left out."""

    def table(middle, output):
        steps = [1 + i / 16 for i in range(stages)]
        return {
            "middle": [middle * x for x in steps],
            "output": [output * x for x in steps],
        }

    law = {
        "head": HEAD,
        "done_s": {"middle": 9e-4, "output": 4.7e-3},
        "loop_s": table(9e-4, 1.6e-3),
        "calls": 2,
        "pre_s": table(8e-4, 1e-3),
        "post_s": table(1.1e-3, 1.8e-3),
        "after_wait_s": 4.2e-4,
        **law,
    }
    return {"host_rest": {k: v for k, v in law.items() if v is not None}}


@pytest.fixture
def clean(monkeypatch):
    for env in (*ENVS, LAUNCH_RUN, SEED_ENV, HOST_REST, PP_IPC, QUEUE_ENV):
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


@pytest.fixture
def rest_at(tmp_path):
    """``rest_at(...)``: the file of `document`'s."""

    def write(*stages, **law):
        (tmp_path / "rest.json").write_text(json.dumps(document(*stages, **law)))
        return str(tmp_path / "rest.json")

    return write


# -- the file --------------------------------------------------------------------------

MALFORMED = {
    "a field missing": ({"pre_s": None}, "host_rest is .*, not an object of head, "),
    "a field unknown": (
        {"head": {**HEAD, "saved_s": 1e-8}},
        r"host_rest\.head is .*, not an object of frame_s, ",
    ),
    "a kind missing": ({"done_s": {"output": 0.1}}, r"done_s is .* of middle, output"),
    "negative": ({"calls": -1}, "calls, after_wait_s is .* negative"),
    "stages": ({"pre_s": {"middle": [1], "output": [1]}}, r"pre_s\.middle .* not 4 "),
    "a loop that output shortens": (
        {"loop_s": {"middle": [0, 2, 2, 2], "output": [0, 2, 1, 2]}},
        "loop_s is shorter after an output frame on stage 2",
    ),
}


@pytest.mark.parametrize("law, said", MALFORMED.values(), ids=list(MALFORMED))
def test_a_malformed_law_is_refused_by_the_field(rest_at, law, said):
    with pytest.raises(ValueError, match=said):
        HostRest.load(rest_at(**law), 2, 4)


# -- a frame's price -------------------------------------------------------------------


#: What the last stage's device drafts after each forward.
DRAFT_S = 0.02


def runner_of(law, rest, rank, now, defer=True):
    """The runner of stage `rank` of four, whose launches `law` prices and whose
    host's other work `rest`, or without them host laws; the last stage's host reads
    its own draft's ids unless it defers its output."""
    from atom.distributed import pp_comm

    sizes = dict.fromkeys(("prefill_context", "sequence"), 1) | {"pipeline": 4}
    r = _Runner(_config(**{f"{k}_parallel_size": n for k, n in sizes.items()}))
    r.config.parallel_config.pipeline_parallel_rank = rank
    device = Coefficients.constant(0.06, 0.0)
    device = dataclasses.replace(device, draft_step=DRAFT_S)
    r.compass_backend = StepStubBackend(device, stage_share=(1.0, 1.0))
    r._pp_output = lambda n: dict.fromkeys(pp_comm._PP_PROXY_KEYS)
    pool, admit = {**TERM, "cap": 16}, None if rest else ADMISSION_IN_E
    of = {"admit": admit, "defer": defer, "launch_pool": pool, "launch_run": law}
    of |= {"rest": rest, "price_ipc_holds": True}
    r.compass_host = HostDeviceRecurrence(LAWS, (), now, (rank, 4), **of)
    return r


STAGES = {
    "head": (0, True),
    "middle": (2, True),
    "last": (3, True),
    "last, its draft read": (3, False),
}


@pytest.mark.parametrize("rank, defer", STAGES.values(), ids=list(STAGES))
def test_a_frame_is_priced_as_one_whose_host_laws_state_its_pieces(
    clean, law_at, rest_at, streak, tmp_path, rank, defer  # noqa: F811
):
    """Its reply, its cost line and the state it leaves are those of a stage whose
    host laws are what its pieces come to; the last stage may be held after its
    launch, and an output frame waits there for its device between two of them. The
    line states each, and they sum to the charge."""
    clean.setenv(COST_WINDOW_ENV, "1")
    at, now, rng = document()["host_rest"], [0.0], random.Random(rank)
    law = Contention.load(law_at(), 1, 2)
    rest = HostRest.load(rest_at(), rank, 4)
    a = runner_of(law, rest, rank, lambda: now[0], defer)
    b = runner_of(None, None, rank, lambda: now[0], defer)
    prefills = [batch for batch in streak if batch.total_seqs_num_prefill]
    named, seen, wanted = set(), set(), []
    for n, batch in enumerate(3 * prefills):
        output = batch.produces_output()
        kind, last = "output" if output else "middle", rank == 3
        m, early = rng.choice((0, 0, 3, 20)), rng.uniform(0, 0.003) if rank else 0.0
        work = Work(rng.random() < 0.5, rng.choice((0.0, 3e-4, 1.0)))
        work.closed, queue = rng.uniform(0, 0.01), (-1, 7, 40)[n % 3]
        turn = 2 * (law.gap(m + 1) - law.gap(1)) if m else 0.0
        if rank:
            more = at["loop_s"]["output"][rank] - at["loop_s"]["middle"][rank]
            enter = {
                "loop": at["loop_s"]["middle"][rank],
                "turn": turn,
                "output": max(0.0, more * work.gave - work.idle),
            }
        else:
            work.loads, work.loaded, work.saves = rng.choice(((0, 0, 0), (3, 9000, 5)))
            work.asked = rng.choice((0.0, 0.004, 0.02))
            fresh = [i for i, r in enumerate(batch.req_ids) if r not in seen]
            seen.update(batch.req_ids)
            rows = zip(batch.req_ids, batch.num_cached_tokens)
            cached = [int(c) + BLOCK * (1 + r % 3) for r, c in rows]
            found = sum(cached[i] for i in fresh)
            held = BLOCK * sum(len(batch.block_tables[i]) for i in fresh)
            loads = 2e-3 * work.loads + 2.9e-7 * work.loaded
            enter = {
                "frame": 6e-4,
                "turn": turn,
                "queue": 8e-5 * min(16, max(0, queue)),
                "admitted": 2.5e-4 * len(fresh),
                "new": 1.4e-7 * (held - found),
                "found": 3e-8 * found,
                "loads": max(0.0, loads - work.asked),
                "saves": 1.3e-3 * work.saves,
            }
        pre = at["pre_s"][kind][rank] * (1 + 0.7 * m)
        launch, post = rng.uniform(0.01, 0.1), rng.uniform(0, 0.02)
        after_wait = 4.2e-4 if last and output else 0.0
        stamped = {"compass_arrived": queue + len(named)}  # the head's word of it
        if rank:
            came = now[0] + rng.uniform(0, 4e-3)
            stamped["compass_pp_host"] = now[0] - early, came
        else:
            stamped["num_cached_tokens"] = cached
        if last:  # the ring lets go of a tensor there, on an idle device
            ring = {"rx": [now[0] + rng.uniform(0, 0.1)], "retire": {"aux": 1}}
            stamped["compass_ipc_hold"] = ring
        if output:
            named.update(batch.req_ids)

        clean.setenv(parity.ENV, str(tmp_path / "a"))
        known = {"compass_launch_run": ((), (m, 0)), "compass_rest": work}
        out = a.forward(called(batch, **stamped, **known))
        draft = DRAFT_S if last else 0.0, not defer
        assert out.launch_rest == (output, a.compass_host.target_end, *draft)
        vars(out).update(a.compass_relaunch(launch, 5, post, after_wait))

        clean.setenv(parity.ENV, str(tmp_path / "b"))
        whole = {"E": sum(enter.values()), "W_pre": pre, "W_post": 0 if last else post}
        whole = {s: [x, 0, 0] for s, x in whole.items()}
        b.compass_host.laws = {k: v | whole for k, v in LAWS.items()}
        launches = {"W_launch": dict.fromkeys(LAWS, launch), "c1_s": 0.0, "c2_s": 0.0}
        b.compass_host.launch_pool = {**launches, "cap": 16}
        other = b.forward(called(batch, **stamped))
        start, end, *_ = other.device_window
        waited = start - (now[0] - early) - sum(enter.values()) - pre
        if last:  # after its launch the main thread works, beside its device
            holds = {site: until for _, until, site in b.compass_host.ipc_holds}
            held, left = holds.get("add_aux", end), now[0] + other.predicted_s
            left = max(left, held + post)
            waited += left - end - post
            other.predicted_s = left + after_wait - now[0]
        for name in ("predicted_s", "device_end", "device_window", "pp_send"):
            assert getattr(out, name) == pytest.approx(getattr(other, name)), name
        now[0] += out.predicted_s + (0.0 if last else out.pp_send[1])
        after = {"post": post, "after_wait": after_wait, "waited": waited}
        wanted.append((enter | after | {"before_call": -early}, work.closed, queue))
    files = (next((tmp_path / side).glob("*.cost.jsonl")) for side in "ab")
    said, whole = (read_jsonl(path)[1:] for path in files)
    assert len(said) == len(whole) == len(wanted)
    for line, other, (pieces, closed, queue) in zip(said, whole, wanted):
        assert line.pop("host_rest") == pytest.approx(pieces, abs=1e-12)
        told = line.pop("closed_s", None), line.pop("queue", None)
        assert told == ((None, None) if rank else (closed, queue))
        line.pop("launch_run")
        assert line.keys() == other.keys()
        assert line["W_post"] == pytest.approx(pieces["post"] + pieces["after_wait"])
        ran = line["W_pre"] + line["W_inputs"] + line["W_launch"]
        assert sum(pieces.values()) + ran == pytest.approx(line["charge_s"])
    a.forward(prefills[0])  # outside a run, its engine says nothing of it
    segments = a.compass_host.segments
    assert (segments["E"], segments["W_post"]) == (rest.enter, 0.0)


# -- the clock run through what follows a launch ---------------------------------------


@pytest.mark.parametrize("rank, defer", STAGES.values(), ids=list(STAGES))
def test_a_frame_leaves_where_its_work_ends_on_the_writes_as_decided(
    clean, law_at, rest_at, streak, rank, defer  # noqa: F811
):
    """The clock stands there, never past it, whatever its stops brought forward:
    on the last stage once the work after the launch is done, for an output frame
    also at its device's end and then after the work that follows, and a frame the
    ring holds leaves later yet; on one that sends on at the launch's end, where the
    frame leaves with the work beside it. A write's start, which would pause a launch,
    pauses none of that work. Each of its stops, and each note there, is one projected
    there."""
    law, slowed, read, stood = Contention.load(law_at(), 1, 2), 0, 0, []
    rest = HostRest.load(rest_at(), rank, 4)
    cls = connector.SimulatedKVConnectorScheduler
    next_stop, rest_run = cls._next_stop, connector._rest_run
    at_stop = cls._at_stop

    def beside(rt, stage, reply, t):  # a write starts in that work, known by then
        stage._wspans.add(t + 5e-4, t + 0.01)
        return rest_run(rt, stage, reply, t)

    def noted(self):
        want = reprojected(self, self._rt.now)
        assert connector.pd_note(self._rt.now)[1] == want

    def projected(self):
        at, self._stop_at = next_stop(self), None
        assert next_stop(self) == pytest.approx(at, abs=1e-9)
        stood.append(self._rt.now)
        noted(self)
        return at

    def stopped(self, now):
        at_stop(self, now)
        noted(self)

    def spied(law, now, **_):
        r = runner_of(law, rest, rank, now, defer)
        price, host = r.compass_relaunch, r.compass_host

        def relaunch(ran, steps, post, after_wait):
            nonlocal slowed, read
            t, output = host.window[0] + ran, host._held[2]

            def runs(at, work):
                state, cuts = st.contention_at, st.contention_cuts(at)
                return law.run(at, work, state, cuts, ())[0] - at

            assert post == pytest.approx(runs(t, rest.post[output]), abs=1e-9)
            slowed += post > 1.5 * rest.post[output]
            if not rest.last:
                assert (rt.now, after_wait) == (pytest.approx(t, abs=1e-12), 0.0)
                return price(ran, steps, post, after_wait)
            done, left = max(host.target_end, t), t + post
            tl = st._serial_tl  # what a write waiting for the device reads meanwhile
            device = t, done + DRAFT_S
            assert (tl._l1[-1], tl._d1[-1]) == pytest.approx(device, abs=1e-9)
            if output:
                done += DRAFT_S * (not defer)
                read += done > left
                left = max(left, done)
                at = next(x for x in reversed(stood) if x < left + 1e-9)
                assert at == pytest.approx(left, abs=1e-9)
                own = runs(left, rest.after_wait)
                assert after_wait == pytest.approx(own, abs=1e-9)
                left += own
            assert rt.now == pytest.approx(left, abs=1e-9)
            return price(ran, steps, post, after_wait)

        r.compass_relaunch = relaunch
        return r

    clean.setattr(connector, "_rest_run", beside)
    clean.setattr(cls, "_next_stop", projected)
    clean.setattr(cls, "_at_stop", stopped)
    clean.setattr(test_m31_contention, "priced_by", spied)
    pre = [batch for batch in streak if batch.total_seqs_num_prefill]
    for seed in range(8):
        rng = random.Random(seed)
        arrivals = {
            rng.uniform(0, 3.0): 4 * rng.choice((3, 9)) * 2**23 - rng.randrange(2**23)
            for _ in range(90)
        }
        st, rt, forward = launching(clean, law, arrivals)
        st._rest, st._nic.done, st._nic.done_new = rest, transfer.Wire(), []
        for _ in range(16):
            at, stamped = rt.now, {"compass_rest": Work(), "compass_arrived": 0}
            if rest.last:  # its frame came late, or sooner than it is needed
                came = at + rng.uniform(-0.01, 0.01)
                stamped["compass_pp_host"] = at - rng.uniform(0, 1e-3), came
            if held := rest.last and rng.random() < 0.3:  # by the ring, as is its draft
                stamped["compass_ipc_hold"] = {"rx": [at + 0.02], "retire": {"aux": 1}}
            reply = forward(called(rng.choice(pre), **stamped))
            ran_to, again = st.again
            late = held and at + again > ran_to
            assert late or at + again == pytest.approx(ran_to, abs=1e-9)
            if not rest.last:  # what `StageSends` charges once the frame is sent
                rt.advance_to(rt.now + reply.pp_send[1])
            rt.advance_to(rt.now + rng.uniform(0, 0.01))
    assert slowed > 9 and (read > 5) == rest.last


def test_a_write_that_leaves_the_lock_as_a_launch_ends_makes_no_frame_late(
    clean, law_at, rest_at, streak  # noqa: F811
):
    """A transfer arrives 10 us later each time, so that now and then a write of it
    posts a call in the launch's last 50 us. That brings the end forward, and the
    clock has not passed it."""
    law, rest, met = Contention.load(law_at(), 1, 2), HostRest.load(rest_at(), 1, 4), 0
    runner = functools.partial(runner_of, law, rest, 1)
    clean.setattr(test_m31_contention, "priced_by", lambda law, now, **_: runner(now))
    batch = next(batch for batch in streak if batch.total_seqs_num_prefill)
    for i in range(260):
        st, _, forward = launching(clean, law, {0.0244 + i * 1e-5: 36 * 2**23 - 5})
        st._rest = rest
        forward(called(batch, compass_rest=Work(), compass_arrived=0))  # called at 0
        end, leaves = st.again
        assert end == pytest.approx(leaves, abs=1e-12)
        cuts = [end - 5e-5, *st.contention_cuts(end - 5e-5)]
        contending = [st.contention_at(x)[0] for x in cuts if x < end]
        met += min(contending) < contending[0]
    assert met > 5


def test_a_frame_is_not_priced_again_where_the_run_ends_in_its_last_work(
    clean, law_at, rest_at, streak  # noqa: F811
):
    """As where it ends in the frame's launch."""
    law, rest = Contention.load(law_at(), 1, 2), HostRest.load(rest_at(), 3, 4)
    runner, rest_run = functools.partial(runner_of, law, rest, 3), connector._rest_run
    clean.setattr(test_m31_contention, "priced_by", lambda law, now, **_: runner(now))
    st, rt, forward = launching(clean, law, {})
    st._rest, st.again = rest, None

    def ended(*args):
        rt.conn.recv = lambda: (INF, {})
        return rest_run(*args)

    clean.setattr(connector, "_rest_run", ended)
    batch = next(batch for batch in streak if batch.total_seqs_num_prefill)
    with pytest.raises(RuntimeError, match="after the .inf grant"):  # its charge
        forward(called(batch, compass_rest=Work(), compass_arrived=0))
    assert rt.now == INF and st.again is None


# -- the stage's loop ------------------------------------------------------------------


def installed(monkeypatch, rt, call, rest, **engine):
    """An engine of two stages, `pp_send.install`ed on `rt` in a process whose
    serving stage has the law `rest`; `call` its worker manager's calls."""
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setattr(pp_send, "carrier_models", lambda spec: MODELS)
    monkeypatch.setattr(pp_send, "gloo_wake", lambda spec: None)
    monkeypatch.setattr(connector, "_SERVING", [SimpleNamespace(_rest=rest)])
    engine = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func=call),
        pp_size=2,
        has_pending_kv_work=lambda: False,
        **engine,
    )
    pp_send.install(engine, None)
    return engine


def test_the_head_works_on_what_it_takes_and_tells_its_worker(clean, rest_at):
    clean.setenv(PP_IPC, "1")
    rt, run, _, sends = _stage(0)
    rt.conn, thread = Authority({}), run.func
    done = [(0, "tokens"), (0, None), None, (1, None)]
    transport = SimpleNamespace(recv_completion=lambda timeout: done.pop(0))
    scheduler = SimpleNamespace(schedule=lambda: rt.advance_to(rt.now + 0.25))
    of = {"pp_rank": 0, "pp_transport": transport, "scheduler": scheduler}
    engine = installed(clean, rt, sends.call, HostRest.load(rest_at(2), 0, 2), **of)

    def spec(found, loaded):
        return SimpleNamespace(hbm_cached_tokens=found, lmcache_cached_tokens=loaded)

    loads = [spec(0, 1000), spec(8192, 9000)]
    requests = [SimpleNamespace(load_spec=x, save_spec=None) for x in loads]
    requests += [SimpleNamespace(load_spec=None, save_spec=1)] * 3
    first, second = _fwd(), _fwd()
    first.connector_meta_output = SimpleNamespace(requests=requests)
    got = [thread(transport.recv_completion, 0.1) for _ in range(3)]
    assert got == [(0, "tokens"), (0, None), None]
    assert rt.now == pytest.approx(4.7e-3 + 9e-4)
    thread(scheduler.schedule)
    called_at = rt.now
    for batch in (first, second):
        thread(engine.runner_mgr.call_func, "forward", batch)
    assert rt.now == called_at + 2 * C  # the frames wait for none of it again
    told = Work(False, INF, 2, 1808, 3, 0.25, pytest.approx(5.6e-3))
    assert first.compass_rest == told and second.compass_rest == Work(True, 0.0)
    at = rt.now
    rt.end_run()  # on no clock then
    assert thread(transport.recv_completion, 0.1) == (1, None) and rt.now == at


def test_a_later_stage_tells_its_worker_of_the_frame_before_and_how_long_it_stood(
    clean, rest_at
):
    clean.setenv(PP_IPC, "1")
    sent = {"t_send": 0.25, "t_ready": 0.25, "parts": PARTS, "ipc": (0.25, 0.25)}
    came, again = 0.25 + L_DATA, 0.75
    grants = [(came, {DATA: [(0, came)]}), (came + C, {}), (0.5, {})]
    grants += [(again, {DATA: [(1, again)]}), (again + C, {})]
    rt, run, _, sends = _stage(1, *grants, frames=[{"seq": n, **sent} for n in (0, 1)])
    law = HostRest.load(rest_at(2), 1, 2)
    transport = SimpleNamespace(recv_metadata=None)
    engine = installed(clean, rt, sends.call, law, pp_rank=1, pp_transport=transport)
    forward = functools.partial(run.func, engine.runner_mgr.call_func, "forward")
    first, second = _fwd(), _fwd()
    first.produces_output = lambda: False
    forward(first)
    run.func(rt.advance_to, 0.5)
    forward(second)  # its wait for the frame is no idle time
    assert first.compass_rest == Work()
    assert second.compass_rest == Work(False, pytest.approx(0.5 - came - C))


# -- the switch ------------------------------------------------------------------------


def test_a_stage_takes_the_law_with_the_switches_it_needs_and_is_refused_without(
    clean, law_at, rest_at, tmp_path  # noqa: F811
):
    """On the scheduler's own half, as an engine builds it."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    for name in (
        connector.SEND_POOL,
        connector.SERIAL_SLOTS,
        connector.HOST_LAUNCH_POOL,
        connector.NOTICE_AT_DONE,
        stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP,
        transfer.CALL_NIC_PS,
        HELPER_HOST,
    ):
        clean.setenv(name, "1")
    (tmp_path / "calls").mkdir()
    calls = law_file(tmp_path / "calls", helper_host=doc())
    clean.setenv(transfer.CALL_LAW, calls)
    clean.setattr(connector, "_SERVING", weakref.WeakSet())
    clean.setattr(connector, "_PRICE_HOOKED", [])
    clean.setattr(stage_stream, "PRICE_HOOKS", [])
    table = prefill_decode_table(**HOPS, prefill_pp=2, serve=True)
    needs, pair = {LAUNCH_RUN: law_at(), PP_IPC: "1", QUEUE_ENV: "1"}, itertools.count()

    def built(switches):
        address = f"inproc://rest-{next(pair)}"
        kv = {
            "kv_connector": "compass",
            "kv_role": "kv_producer",
            connector.TRANSFER_KEY: (TransferModel(L, 1.0, 4, serve=SERVE),) * 2,
            connector.WRITE_REQ_KEY: address,
            connector.WRITE_DONE_KEY: f"{address}-done",
        }
        config = atom_config_double(kv_transfer_config=kv, pipeline_parallel_size=2)
        rt = LPRuntime(LpId("engine-P-pp0"), table, Script())
        with clean.context() as m:
            m.setattr(clock, "_installed", rt)
            for name in switches:
                m.setenv(name, needs[name])
            return KVConnectorFactory.create_connector(config, role="scheduler")

    unset = built(needs)
    assert unset._rest is None and connector.host_rest_law() is None
    clean.setenv(HOST_REST, rest_at(2))
    head = built(needs)
    assert head._rest == connector.host_rest_law() == HostRest.load(rest_at(2), 0, 2)
    said = dict.fromkeys(needs, "1") | {LAUNCH_RUN: "<law file>"}
    for off in ([LAUNCH_RUN], [PP_IPC], [QUEUE_ENV], [*needs]):
        lacks = " and ".join(f"{name}={said[name]}" for name in off)
        with pytest.raises(ValueError, match=f"^{HOST_REST} .*: set {lacks}$"):
            built(needs.keys() - off)
    with pytest.raises(ValueError, match=f"{HOST_REST} is refused: .* no serving"):
        connector.refuse_unserved_switches()
    for idle in ({"is_producer": False}, {"is_producer": True, "_serve": None}):
        assert connector.host_rest_check(SimpleNamespace(**idle)) is None


def test_a_bundle_refuses_the_switch_it_would_not_carry(clean):
    clean.setenv(HOST_REST, "rest.json")
    with pytest.raises(ValueError, match=f"refuses the run switch {HOST_REST} set"):
        bundle._refuse_switches("export")


def test_a_run_s_runner_takes_the_law_where_it_prices_the_launches(
    clean, law_at, rest_at, tmp_path  # noqa: F811
):
    law = Contention.load(law_at(), 1, 2)
    assert compass_run.host_rest(law, (1, 2)) is None  # unset
    clean.setenv(HOST_REST, rest_at(2))
    rest = compass_run.host_rest(law, (1, 2))
    assert rest == HostRest.load(rest_at(2), 1, 2)
    assert compass_run.host_rest(None, (1, 2)) is None  # a decode engine
    with pytest.raises(ValueError, match="host entry's skip leaves out W_pre"):
        HostDeviceRecurrence(LAWS, ("W_pre",), lambda: 0.0, (1, 2), rest=rest)

    r = deployment(tmp_path)  # its engine has one stage
    publish(tmp_path, r)
    key = keyed_platform(Kind.HOST_LAWS, PLATFORM) | compass_run.host_key(r.config)
    run_file(tmp_path, clean, host={"key": key, "laws": LAWS})
    clean.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    (tmp_path / "now.bin").write_bytes(bytes(8))
    clean.setattr(compass_run, "host_launch_run", lambda *_: law)
    with pytest.raises(ValueError, match="a pipeline's stages; this engine has one"):
        compass_run.runner(r, META_8B)
