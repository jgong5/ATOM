# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's plugin at TP2 and DP2: each manager's constructor hook wires its
sockets to channels its LP holds in the adapter's topology, and a scheduler
past TP rank 0 installs no runtime.

SGLang is in no gate image, so the two modules the hooks read are stand-ins:
`get_parallel` with the rank's coordinates, and the controller's
`LoadBalanceMethod`.
"""

import enum
import sys
import types

import pytest

import compass.engines
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.engines.sglang import plugin

PORTS = types.SimpleNamespace(
    scheduler_input_ipc_name="ipc://request",
    detokenizer_ipc_name="ipc://output",
    tokenizer_ipc_name="ipc://reply",
)


class Balance(enum.Enum):
    ROUND_ROBIN = 1
    TOTAL_REQUESTS = 2


class Socket:
    def __init__(self):
        self.channels = None

    def _wrap(self, rt, channels):
        self.channels = set(channels)


@pytest.fixture
def sglang(monkeypatch):
    """The parallel context the hooks read, set per test."""
    parallel = types.SimpleNamespace(tp_rank=0, dp_rank=None, dp_size=1)
    modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.runtime_context": types.ModuleType("rc"),
        "sglang.srt.managers": types.ModuleType("managers"),
        "sglang.srt.managers.data_parallel_controller": types.ModuleType("dpc"),
    }
    modules["sglang.srt.runtime_context"].get_parallel = lambda: parallel
    modules["sglang.srt.managers.data_parallel_controller"].LoadBalanceMethod = Balance
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return parallel


@pytest.fixture
def runtimes(monkeypatch):
    """Each runtime a hook installs: its LP, socket kinds, and run start."""
    made = []

    def runtime(lp, endpoints, run):
        table, _ = compass.engines.topology(run)
        rt = types.SimpleNamespace(me=lp, table=table, endpoints=dict(endpoints))
        rt.started = False
        rt.start_run = lambda: setattr(rt, "started", True)
        made.append(rt)
        return rt

    monkeypatch.setattr(plugin, "_runtime", runtime)
    return made


def _run(dp: int) -> dict:
    return {"engine": "sglang", "data_parallel_size": dp}


def _construct(hook, manager):
    calls = []
    hook(lambda self, *a: calls.append(a), manager, None, PORTS)
    return calls


def _kinds(rt) -> dict[str, str]:
    """Each endpoint's kind, resolved to the LP's one channel of that kind."""
    return {kind: clock.channel_of(rt, kind) for kind in rt.endpoints.values()}


@pytest.mark.parametrize("dp", [1, 2])
def test_each_dp_rank_scheduler_installs_its_own_lp(sglang, runtimes, dp):
    hook = plugin._lp(_run(dp), plugin._scheduler)
    sglang.dp_size = dp
    for r in range(dp):
        sglang.dp_rank = r if dp > 1 else None
        assert _construct(hook, object()) == [(None, PORTS)]
    assert [rt.me for rt in runtimes] == [
        LpId("scheduler" if dp == 1 else f"scheduler-dp{r}") for r in range(dp)
    ]
    for r, rt in enumerate(runtimes):
        lp = rt.me.name
        assert rt.started
        assert _kinds(rt) == {
            f"request#dp{r}": f"{'frontend' if dp == 1 else 'controller'}->{lp}:request#dp{r}",
            f"output#dp{r}": f"{lp}->detokenizer:output#dp{r}",
            f"reply#dp{r}": f"{lp}->frontend:reply#dp{r}",
        }


def test_a_scheduler_past_tp_rank_0_joins_its_rank_0(sglang, runtimes):
    sglang.tp_rank = 1
    hook = plugin._lp(_run(1), plugin._scheduler)
    assert _construct(hook, object()) == [(None, PORTS)]
    assert runtimes == []


def test_a_server_dp_width_other_than_the_run_file_refuses(sglang, runtimes):
    sglang.dp_size = 2
    with pytest.raises(ValueError, match="data_parallel_size is 1"):
        _construct(plugin._lp(_run(1), plugin._scheduler), object())


def test_the_controller_hands_each_rank_its_own_channel(sglang, runtimes):
    controller = types.SimpleNamespace(
        load_balance_method=Balance.ROUND_ROBIN, workers=[Socket(), Socket()]
    )
    _construct(
        plugin._lp(_run(2), plugin._controller, plugin._controller_wired), controller
    )
    (rt,) = runtimes
    assert rt.me == LpId("controller") and rt.started
    assert _kinds(rt) == {"request": "frontend->controller:request"}
    assert [w.channels for w in controller.workers] == [
        {"controller->scheduler-dp0:request#dp0"},
        {"controller->scheduler-dp1:request#dp1"},
    ]


def test_the_controller_refuses_a_load_aware_balance(sglang, runtimes):
    controller = types.SimpleNamespace(
        load_balance_method=Balance.TOTAL_REQUESTS, workers=[Socket(), Socket()]
    )
    hook = plugin._lp(_run(2), plugin._controller, plugin._controller_wired)
    with pytest.raises(ValueError, match="round_robin"):
        _construct(hook, controller)


def test_the_detokenizer_takes_every_rank_s_outputs(sglang, runtimes):
    detokenizer = types.SimpleNamespace(recv_from_scheduler=Socket())
    _construct(
        plugin._lp(_run(2), plugin._detokenizer, plugin._detokenizer_wired),
        detokenizer,
    )
    (rt,) = runtimes
    assert _kinds(rt) == {"output": "detokenizer->frontend:output"}
    assert detokenizer.recv_from_scheduler.channels == {
        "scheduler-dp0->detokenizer:output#dp0",
        "scheduler-dp1->detokenizer:output#dp1",
    }
