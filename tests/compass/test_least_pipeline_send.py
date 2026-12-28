# SPDX-License-Identifier: MIT
"""D3.9's least send (#6216, ``pipeline_lead``): `HostDeviceRecurrence.least_send_s`
bounds, from a pipeline stage's host laws alone, the seconds from a forward's
call to its pipeline send's stamp, and on a stage past the head from its
input's arrival; `least_pipeline_sends` reads each prefill stage's from the run
file, whether ``COMPASS_HOST_LAUNCH_POOL`` is on or off.

Each forward here is charged as a stage loop charges it: the recurrence's exit,
less ``W_post`` on a stage that sends on (`PipelineFrames._pp_send`), then the
engine loop's ``out_s`` (`clock.charge`), and its send is stamped no sooner
(`pp_send.StageSends`; the last stage reports after the return)."""

import math
import random
from types import SimpleNamespace

import pytest

from compass.cost.resolver import CostRefused
from compass.engines.atom.runner.overrides import (
    LAUNCH_POOL,
    HostDeviceRecurrence,
    least_pipeline_sends,
)

PP = 4
#: A send pool term as `compass.pricing.step.fit.launch_pool` writes it.
POOL = {
    "W_launch": {"prefill": 0.0208, "middle": 0.0213},
    "c1_s": 0.0023,
    "c2_s": 0.00083,
    "centring": "mean",
}
ADMIT = [0.0015, 4.6e-8, 4.8e-8]
QUEUE = "queue_sat8"


def _laws(k: int) -> dict:
    """Stage `k`'s laws: every kind stated, a negative but bounded ``E``
    constant on decode, ``W_recv`` past the head, a negative ``E_out``
    constant on stage 2's prefill, ``W_inputs`` on the head's decode."""
    recv = {"W_recv": [0.0004, 0.0, 0.0]} if k else {}
    laws = {
        "prefill": {
            "E": [0.002, 1e-8, 0.0],
            "W_pre": [0.001, 0.0, 1.5e-4],
            "W_launch": [0.0225, 2e-8, 1.6e-4],
            "W_post": [1e-4, 0.0, 4e-5],
            **recv,
        },
        "middle": {
            "E": [0.004, 0.0, 0.0],
            "W_pre": [0.0015, 0.0, 0.0],
            "W_launch": [0.0230, 0.0, 0.0],
            **recv,
        },
        "decode": {
            "E": [-0.0005, 0.0, 1e-5],
            "W_pre": [0.0008, 0.0, 1e-5],
            "W_launch": [0.0180, 0.0, 2e-5],
            "W_post": [5e-5, 0.0, 0.0],
            **recv,
        },
    }
    if k == 0:
        laws["decode"]["W_inputs"] = [0.0002, 0.0, 0.0]
    if k == 2:
        laws["prefill"]["E_out"] = [-0.0002, 0.0, 0.0]
        laws["middle"]["E_out"] = [0.0003, 0.0, 0.0]
        laws["decode"]["E_out"] = [0.0, 0.0, 1e-6]
    return laws


def _part(k: int) -> dict:
    part = {"laws": _laws(k)}
    if k == 0:  # the head admits and reads the engine queue
        part["admit"] = ADMIT
        part["columns"] = {"prefill": {"E": {QUEUE: -2e-4}}}
    if k == 2:
        part["skip"] = ["W_pre"]
    return part


def _run(entry: dict, **kw) -> dict:
    """A 1P1D run file whose prefill runs `PP` stages, `entry` its host entry."""
    decode = {"key": {"engine": {"data_parallel_size": 1}}, "laws": {"decode": {}}}
    return {
        "router_s": 0.001,
        "prefill_pipeline_parallel_size": PP,
        "host": [entry, decode],
        **kw,
    }


def _entry(parts, pool=POOL) -> dict:
    entry = {"key": {"engine": {"pipeline_parallel_size": PP}}, "stages": parts}
    if pool is not None:
        entry[LAUNCH_POOL] = pool
    return entry


def _recurrence(part: dict, k: int, clock: list, pool=None) -> HostDeviceRecurrence:
    """Stage `k`'s recurrence as `run.runner` builds it from `part`."""
    return HostDeviceRecurrence(
        part["laws"],
        part.get("skip", ()),
        lambda: clock[0],
        (k, PP),
        admit=part.get("admit", (0.0, 0.0, 0.0)),
        columns=part.get("columns"),
        launch_pool=None if pool is None else {**pool, "cap": 16},
    )


def _batch(rng: random.Random, kind: str, called: float, k: int):
    """A random forward of `kind` called at `called` on stage `k`, and its
    input's arrival past the head (no later than its metadata's)."""
    if kind == "decode":
        seqs = rng.randint(1, 256)
        tokens, prefill = seqs * rng.randint(1, 4), 0
    else:
        tokens = rng.randint(1, 16384)
        seqs = prefill = 1 if kind == "middle" else rng.randint(1, min(tokens, 64))
    b = SimpleNamespace(
        total_seqs_num_prefill=prefill, total_tokens_num=tokens, total_seqs_num=seqs
    )
    b.produces_output = lambda: kind != "middle"
    span = rng.uniform(0.0, 0.05)
    b.compass_pd_tasks = [(called - span, called + span, rng.randint(0, 20))]
    arrival = -math.inf
    if k:
        meta = called + rng.choice([0.0, rng.uniform(-0.05, 0.1)])
        arrival = meta - rng.uniform(0.0, 0.002)
        b.compass_pp_host = (called, meta)
        b.compass_pp_release = meta + rng.uniform(0.0, 0.01)
    else:
        b.compass_admitted = rng.choice(
            [(0, 0, 0), (rng.randint(1, 8), rng.randint(0, 9000), rng.randint(0, 9000))]
        )
        b.compass_launch = {QUEUE: min(rng.randint(0, 40), 8)}
    return b, arrival


def _sent(rec: HostDeviceRecurrence, now: float, charge: float) -> float:
    """The least stamp of the send of the forward `rec` just charged at `now`
    for `charge`: its return, less ``W_post`` on a stage that sends on, and the
    loop's ``out_s`` after it."""
    post = 0.0 if rec.last else rec.segments["W_post"]
    return now + charge - post + (rec.out_s or 0.0)


@pytest.mark.parametrize("pool", [None, POOL], ids=["switch_off", "switch_on"])
def test_no_forward_sends_sooner_than_its_stage_least_send(pool):
    parts = [_part(k) for k in range(PP)]
    declared = least_pipeline_sends(_run(_entry(parts)))
    assert len(declared) == PP and all(s > 0.015 for s in declared)
    rng = random.Random(6216)
    for k in range(PP):
        clock = [0.0]
        rec = _recurrence(parts[k], k, clock, pool)
        own = rec.least_send_s()
        assert own >= declared[k] > 0.0  # the declared one is the lesser setting's
        for _ in range(400):
            called = clock[0]
            b, arrival = _batch(
                rng, rng.choice(["prefill", "middle", "decode"]), called, k
            )
            charge = rec.charge(b, rng.uniform(0.0, 0.3), 0.0)
            assert charge >= 0.0
            sent = _sent(rec, called, charge)
            assert sent >= called + own - 1e-12
            assert sent >= arrival + own - 1e-12  # past the head: past its input too
            clock[0] = max(sent, called) + rng.choice([0.0, rng.uniform(0.0, 0.05)])


def test_the_declared_send_is_the_least_of_the_launch_pools_and_the_laws():
    # K2P's shape: each stage's W_launch on its laws above the pool's constants,
    # nothing received inside the launch (W_recv 0).
    law = {
        "prefill": {
            "E": [0.002, 0.0, 0.0],
            "W_pre": [0.001, 0.0, 0.0],
            "W_launch": [0.0225, 0.0, 0.0],
            "W_post": [1e-4, 0.0, 0.0],
        },
        "middle": {
            "E": [0.003, 0.0, 0.0],
            "W_pre": [0.0012, 0.0, 0.0],
            "W_launch": [0.0230, 0.0, 0.0],
        },
    }
    parts = [
        {
            "laws": {
                kind: {**v, **({"W_recv": [0.0, 0.0, 0.0]} if k else {})}
                for kind, v in law.items()
            },
            "admit": ADMIT,
        }
        for k in range(PP)
    ]
    abort = {"on_refusal": "abort"}
    # The head from its call, the rest from their input, the last's W_post after.
    pooled = (0.0238, 0.0208, 0.0208, 0.0209)
    assert least_pipeline_sends(_run(_entry(parts), **abort)) == pytest.approx(pooled)
    own = (0.0255, 0.0225, 0.0225, 0.0226)
    assert least_pipeline_sends(_run(_entry(parts, None), **abort)) == pytest.approx(
        own
    )
    # A malformed pool term: the switch on refuses it, so only the laws' launch runs.
    bad = {**POOL, "c1_s": -1.0}
    assert least_pipeline_sends(_run(_entry(parts, bad), **abort)) == pytest.approx(own)
    # Under on_refusal mark a decode forward, which these laws state nothing for,
    # is charged 0 host time and sends at its call.
    assert least_pipeline_sends(_run(_entry(parts))) == (0.0,) * PP


def test_a_kind_the_laws_lack_bounds_the_send_at_0_unless_its_refusal_ends_the_run():
    clock = [1.0]
    laws = {k: v for k, v in _laws(0).items() if k != "decode"}
    rec = HostDeviceRecurrence(laws, (), lambda: clock[0], (0, PP))
    assert rec.least_send_s() == 0.0
    assert rec.least_send_s(refused_end=True) > 0.02
    b, _ = _batch(random.Random(1), "decode", clock[0], 0)
    with pytest.raises(CostRefused, match="decode"):
        rec.charge(b, 0.01, 0.0)
    charge = rec.charge(b, 0.01, 0.0, refuse=False)  # on_refusal mark
    assert _sent(rec, clock[0], charge) == clock[0]


def test_a_negative_token_coefficient_leaves_the_bound_0():
    laws = {
        "prefill": {
            "E": [0.003, 0.0, 0.0],
            "W_pre": [0.002, -1e-6, 0.0],
            "W_launch": [0.020, 0.0, 0.0],
            "W_post": [1e-4, 0.0, 0.0],
        }
    }
    clock = [0.0]
    rec = HostDeviceRecurrence(laws, (), lambda: clock[0], (0, 2))
    assert rec.least_send_s(refused_end=True) == 0.0
    # Counting that W_pre as 0 would claim 23 ms; 20000 tokens send at 5 ms.
    b = SimpleNamespace(
        total_seqs_num_prefill=1, total_tokens_num=20000, total_seqs_num=1
    )
    b.produces_output = lambda: True
    sent = _sent(rec, clock[0], rec.charge(b, 0.1, 0.0))
    assert sent == pytest.approx(0.005)
    # Past the head its input bounds the launch's end too, but not the call.
    later = {"prefill": {**laws["prefill"], "W_recv": [0.0, 0.0, 0.0]}}
    stage = HostDeviceRecurrence(later, (), lambda: 0.0, (1, 2))
    assert stage.least_send_s(refused_end=True) == 0.0
    entry = {
        "key": {"engine": {"pipeline_parallel_size": 2}},
        "stages": [{"laws": laws}, {"laws": later}],
    }
    run = {"router_s": 0.001, "prefill_pipeline_parallel_size": 2, "host": entry}
    assert least_pipeline_sends({**run, "on_refusal": "abort"}) == (0.0, 0.0)


def test_what_bounds_nothing_declares_0():
    parts = [_part(k) for k in range(PP)]
    assert least_pipeline_sends(_run(_entry(parts), replay="/real")) == (0.0,) * PP
    assert (
        least_pipeline_sends({"router_s": 0.001, "prefill_pipeline_parallel_size": PP})
        == (0.0,) * PP
    )
    # Three stages' parts for four stages: its runner refuses it.
    assert least_pipeline_sends(_run(_entry(parts[:3]))) == (0.0,) * PP
    # Above one DP rank an idle group's dummy launches at once.
    idle = [{**p, "idle_group_period_s": 0.005} for p in parts]
    assert least_pipeline_sends(_run(_entry(idle))) != (0.0,) * PP
    wide = _run(_entry(idle), prefill_data_parallel_size=2)
    assert least_pipeline_sends(wide) == (0.0,) * PP
    assert least_pipeline_sends({"router_s": 0.001, "host": _entry(parts)}) == (0.0,)
    with pytest.raises(ValueError, match="no pipeline"):
        HostDeviceRecurrence(_laws(0), (), lambda: 0.0).least_send_s()


def test_the_declarations_import_no_torch():
    """The client builds the channel table too, in an environment with no torch
    (#6216's S+PD gate): the least send's and least notice's modules, and the
    topology that calls them, import none."""
    import subprocess
    import sys
    from pathlib import Path

    refuse = (
        "import importlib.abc, sys\n"
        "class Refuse(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'atom'):\n"
        "            raise ImportError(f'refused import of {name}')\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "import compass.engines.atom.runner.host_recurrence\n"
        "import compass.engines.atom.kv.transfer\n"
        "import compass.engines.atom.topology\n"
        "assert 'torch' not in sys.modules\n"
    )
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-c", refuse],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
