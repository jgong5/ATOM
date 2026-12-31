# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's prefill-decode run without vLLM: the channel table of both sides, a
step's KV reads on the engine LP's clock and the notices they send, the
prefill's report of them, and what a run refuses. Times are in units of `U`,
the time the link takes to move a block, which is also its latency."""

import copy
import enum
import importlib.util
import json
import sys
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from test_vllm_runner import VLLM

import compass.engines
from compass.core import runfile
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.cost.artifacts.naming import RankCoords, Topology
from compass.engines.vllm import kv, plugin
from compass.engines.vllm.topology import engines

U = 2.0**-10
BLOCK = 1024
IPC = 2.0**-14
MACHINE = json.loads(
    (Path(__file__).parents[1] / "machines" / "mi355x-node1.json").read_text()
)
LINK = {
    "link_bandwidth_bytes_per_s": 2 * BLOCK / U,
    "derate": 0.5,
    "link_latency_s": U,
}
V1 = "vllm.distributed.kv_transfer.kv_connector.v1"


def _run(dp=1, kv_link="intra_node", link=(), **more):
    machine = copy.deepcopy(MACHINE)
    machine["interconnect"].setdefault(kv_link, {}).update(LINK | dict(link))
    return {
        "engine": "vllm",
        "machine": machine,
        "kv_link": kv_link,
        "ipc_s": IPC,
        "router_s": 2.0**-9,
        "router_in_s": 2.0**-11,
        "kv_write_req_s": IPC,
        "prefill_data_parallel_size": dp,
        "decode_data_parallel_size": dp,
        kv.ADDRESS: "tcp://127.0.0.1:6100",
    } | more


class _Rt:
    """An engine LP's clock, and the notices that arrive at it."""

    def __init__(self, run, me):
        self.now, self.in_run, self.me = 0.0, True, LpId(me)
        self.table, _ = compass.engines.topology(run)
        self.arrivals: list[tuple[float, str]] = []
        self.sends: list[tuple[str, str, float]] = []

    def advance_to(self, t):
        assert t >= self.now
        self.now = t

    def next_event(self, t):
        self.now = min([t, *(at for at, _ in self.arrivals if at > self.now)])


class _Sock:
    """A channel socket: sends are recorded, arrivals read once the clock is there."""

    def __init__(self, rt, raw, ch):
        self.rt, self.raw, self.ch = rt, raw, ch

    def send(self, data, at):
        self.rt.sends.append((data.decode(), self.ch.partition(":")[2], at - IPC))

    def poll(self, timeout):
        assert timeout == 0
        return any(at <= self.rt.now for at, _ in self.rt.arrivals)

    def recv(self):
        return self.rt.arrivals.pop(0)[1].encode()


class _Executor:
    """An executor whose steps' prices the test sets: at once where `inline`,
    else as it takes the step's output."""

    def __init__(self, inline):
        self.inline, self.empty = inline, NS(kv_connector_output=None)

    def execute_model(self, scheduler_output, non_block=False):
        self.units = scheduler_output.units
        if self.units:
            return None
        future = Future()
        future.set_result(self.empty)
        return future

    def sample_tokens(self, grammar_output, non_block=False):
        self.reply, output = Future(), NS(seconds=self.units * U, batch=[])
        if self.inline:
            self.reply.set_result(output)
        self.answer = lambda reply=self.reply: reply.done() or reply.set_result(output)
        return self.reply


class _Side:
    """One engine core of a prefill-decode run, its executor charged."""

    def __init__(self, monkeypatch, me, dp=1, tp=1, inline=False):
        run = _run(dp)
        self.zmq = MagicMock(PULL="pull", PUSH="push")
        monkeypatch.setattr(kv, "zmq", self.zmq)
        monkeypatch.setattr(clock, "WrappedSocket", _Sock)
        self.rt, self.executor = _Rt(run, me), _Executor(inline)
        self.mapped = {}
        self.transfers = kv.Transfers(
            self.rt,
            run,
            NS(
                connector_scheduler=NS(transfer_id_to_request_id=self.mapped),
                _kv_cache_config=NS(transfer_groups=(NS(page_size_bytes=BLOCK),)),
            ),
            NS(parallel_config=NS(tensor_parallel_size=tp)),
        )
        self.tp = tp
        plugin._charge(self.executor, self.rt, self.transfers, inline)

    def step(self, units, reads=(), ordered=False):
        """Dispatch a step of `units` with `reads`, each its transfer id to its
        prefill rank and blocks; a call that takes its output."""
        metadata = NS(
            reqs_to_recv={
                f"r-{t}": NS(
                    transfer_id=t, tp_size=self.tp, local_block_ids=([0] * blocks,)
                )
                for t, (_, blocks) in dict(reads).items()
            },
            producers={f"r-{t}": rank for t, (rank, _) in dict(reads).items()},
            order_reads_after_compute_stream=ordered,
        )
        out = self.executor.execute_model(
            NS(
                total_num_scheduled_tokens=units,
                units=units,
                kv_connector_metadata=metadata,
            ),
            non_block=True,
        )
        if units:
            out = self.executor.sample_tokens(None, non_block=True)
            answer = self.executor.answer
            return lambda: (answer(), out.result())[1]
        return out.result


@pytest.fixture
def side(monkeypatch):
    return lambda *args, **kwargs: _Side(monkeypatch, *args, **kwargs)


def test_a_steps_reads_run_together_and_the_step_starts_after_them(side):
    """At TP2: reads of 2 and 5 blocks hold the one link in turn, the second's
    latency is the last to pass, and the step runs from there."""
    d = side("engine-D", tp=2)
    first = d.step(4, {"a": (0, 2), "b": (0, 5)})
    assert d.rt.now == 0.0  # the engine core goes on; its workers wait
    second = d.step(1)
    first()
    assert d.rt.now == 12 * U
    second()
    assert d.rt.now == 13 * U
    assert d.rt.sends == [("a", "kv_read_done", 8 * U), ("b", "kv_read_done", 8 * U)]


def test_a_read_dispatched_during_anothers_starts_after_it(side):
    """At DP2: the second read is from the other prefill rank, on its own link,
    and still waits: the workers wait for a step's reads before the next step."""
    d = side("engine-dp0-D", dp=2)
    first = d.step(2, {"a": (0, 4)})
    d.rt.now = 1 * U
    second = d.step(2, {"b": (1, 3)})
    first()
    assert d.rt.now == 7 * U
    second()
    assert d.rt.now == 11 * U
    assert d.rt.sends == [
        ("a", "kv_read_done#dp0.dp0", 5 * U),
        ("b", "kv_read_done#dp0.dp1", 9 * U),
    ]


def test_at_tp1_the_reads_hold_the_engine_core(side):
    d = side("engine-D", inline=True)
    first = d.step(4)
    d.rt.now = 1 * U
    second = d.step(1, {"a": (0, 6)})
    assert d.rt.now == 8 * U
    first()
    second()
    assert d.rt.now == 9 * U


@pytest.mark.parametrize("inline", [False, True])
def test_reads_ordered_after_the_compute_stream_start_at_the_step_befores_end(
    side, inline
):
    d = side("engine-D", inline=inline)
    first = d.step(4)
    d.rt.now = 1 * U
    second = d.step(1, {"a": (0, 2)}, ordered=True)
    assert d.rt.now == (7 * U if inline else 1 * U)
    first()
    assert d.rt.sends == [("a", "kv_read_done", 7 * U)]
    second()
    assert d.rt.now == 8 * U


@pytest.mark.parametrize("ordered, notice, end", [(False, 9, 10), (True, 10, 11)])
@pytest.mark.parametrize("inline", [False, True])
def test_the_reads_of_a_deeper_queue_keep_its_order(side, inline, ordered, notice, end):
    """Ordered reads wait for each of the two steps ahead, 4 units, and what is
    dispatched behind them, a step with no tokens too, waits for them."""
    d = side("engine-D", inline=inline)
    outputs = [
        d.step(2),
        d.step(2),
        d.step(1, {"a": (0, 2)}, ordered=True),
        d.step(0, {"gone": (0, 0)}),
        d.step(1, {"b": (0, 1)}, ordered=ordered),
    ]
    for output in outputs:
        output()
    sends = [(name, at / U) for name, _, at in d.rt.sends]
    assert sends == [("a", 7), ("gone", 7), ("b", notice)]
    assert d.rt.now == end * U


def test_a_steps_reads_from_two_prefill_ranks_do_not_share_a_link(side):
    d = side("engine-dp0-D", dp=2)
    d.step(1, {"a": (0, 4), "b": (1, 3)})()
    assert d.rt.now == 6 * U  # the longer read's latency and 4 blocks, the step


def test_a_read_of_no_block_releases_as_its_steps_reads_start(side):
    d = side("engine-D")
    d.step(1, {"a": (0, 2)})()
    d.rt.now = 1 * U
    d.step(0, {"gone": (0, 0)})  # an aborted request's, in a step with no tokens
    d.step(1, {"b": (0, 1), "cached": (0, 0)})
    sends = [(name, at / U) for name, _, at in d.rt.sends]
    assert sends == [("a", 3), ("gone", 3), ("cached", 3), ("b", 5)]


def test_a_prefill_reports_a_send_with_the_first_step_ending_after_its_notice(side):
    p = side("engine-P")
    p.mapped |= {"a": "ra", "b": "rb"}
    p.rt.arrivals = [(3 * U, "a"), (5 * U, "b"), (5 * U, "early")]
    first = p.step(4)
    p.rt.now = 3 * U
    idle = p.step(0)
    assert first().kv_connector_output.finished_sending == {"ra"}
    assert idle() is p.executor.empty  # dispatched with a step running
    p.rt.now = 5 * U
    assert p.step(0)().kv_connector_output.finished_sending == {"rb"}
    assert p.executor.empty.kv_connector_output is None  # vLLM shares it
    p.mapped["early"] = "re"
    assert p.step(1)().kv_connector_output.finished_sending == {"re"}


def test_a_prefill_holding_only_sent_blocks_advances_to_the_notice(side, monkeypatch):
    p = side("engine-P")
    p.mapped["a"] = "ra"
    p.rt.arrivals = [(2.5e-3, "a")]
    monkeypatch.setattr(clock, "_installed", p.rt)
    core_time = plugin._CoreTime(NS(sleep=pytest.fail, monotonic=lambda: 7.0))
    for _ in range(4):
        if (out := p.step(0)()) is not p.executor.empty:
            break
        core_time.sleep(0.001)
    assert out.kv_connector_output.finished_sending == {"ra"} and p.rt.now == 2.5e-3
    assert core_time.monotonic() == 7.0
    p.rt.in_run, slept = False, []
    plugin._CoreTime(NS(sleep=slept.append)).sleep(0.001)
    assert slept == [0.001]


def test_each_rank_pair_has_its_own_port(side):
    def opened(s):
        raw = s.zmq.Context.instance.return_value.socket.return_value
        return [(c[0], c.args[0][-4:]) for c in raw.method_calls]

    assert opened(side("engine-dp1-P", dp=2)) == [("bind", "6101"), ("bind", "6103")]
    assert opened(side("engine-dp1-D", dp=2)) == [
        ("connect", "6102"),
        ("connect", "6103"),
    ]


def test_the_table_holds_both_sides_and_the_router():
    table, members = compass.engines.topology(_run(2))
    lps = {lp.name for lp in table.registry.ids()}
    per_side = ("frontend", "engine-dp0", "engine-dp1", "coordinator")
    assert lps == {"traffic", "router"} | {f"{n}-{s}" for n in per_side for s in "PD"}
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    assert {n for n in names if "kv_read_done" in n} == {
        f"engine-dp{d}-D->engine-dp{p}-P:kv_read_done#dp{d}.dp{p}"
        for d in (0, 1)
        for p in (0, 1)
    }
    assert {n for n in names if "traffic" in n} == {
        "traffic->router:http",
        "router->traffic:stream",
        "router->traffic:answer",
    }
    assert "coordinator-D->frontend-D:stats" in names and members is None
    assert table.declares(LpId("router"))
    # Two runs that differ in the port alone compare equal.
    assert kv.ADDRESS not in runfile.configuration(_run(2))


def test_the_decode_side_keeps_its_own_hops():
    own = {"ipc_s": 2.0**-13, "ipc_out_s": 2.0**-12, "stream_s": 2.0**-10}
    run = _run(ipc_out_s=2.0**-15, stream_s=2.0**-8, decode_hops=own)
    table, _ = compass.engines.topology(run)
    channels = {
        "frontend-P->engine-P:request#dp0": IPC,
        "engine-P->frontend-P:output#dp0": 2.0**-15,
        "frontend-D->engine-D:request#dp0": own["ipc_s"],
        "engine-D->frontend-D:output#dp0": own["ipc_out_s"],
        "router->traffic:stream": own["stream_s"]
        + run["router_s"]
        - run["router_in_s"],
    }
    assert {name: table.lookahead(name) for name in channels} == channels


def test_each_process_runs_its_sides_lp(monkeypatch):
    run = _run(2, decode_data_parallel_size=1)
    monkeypatch.setenv(kv.SIDE, "P")
    assert plugin._engine_lp(run, "EngineCore_DP1") == LpId("engine-dp1-P")
    monkeypatch.setenv(kv.SIDE, "D")
    assert plugin._engine_lp(run, "EngineCore") == LpId("engine-D")
    with pytest.raises(ValueError, match="serve at its DP width"):
        plugin._engine_lp(run, "EngineCore_DP1")


def _laws(*roles):
    """The two entries of a run file, one of each fitted under each of `roles`."""
    return {
        "step_linear": [{"vllm_key": {"kv_role": r}, "of": f"step {r}"} for r in roles],
        "host": [{"key": {"kv_role": r}, "of": f"host {r}"} for r in roles],
    }


@pytest.mark.parametrize("roles", [[*kv.ROLES], [*kv.ROLES][::-1]])
def test_each_side_takes_the_laws_fitted_under_its_role(monkeypatch, roles):
    for role, own in kv.ROLES.items():
        monkeypatch.setenv(kv.SIDE, own)
        run = _run(**_laws(*roles))
        kv.pick_laws(run)
        assert (run["step_linear"]["of"], run["host"]["of"]) == (
            f"step {role}",
            f"host {role}",
        )
        kv.pick_laws(run)  # the frontend's run, picked already
        assert run["host"]["of"] == f"host {role}"


@pytest.mark.parametrize(
    "side, roles",
    [
        ("P", ["kv_consumer"]),
        ("D", ["kv_producer"]),
        ("D", ["kv_producer", None]),
        ("P", ["kv_producer", "kv_producer"]),
        ("P", []),
    ],
)
def test_a_side_with_no_laws_of_its_own_is_refused_by_name(monkeypatch, side, roles):
    monkeypatch.setenv(kv.SIDE, side)
    for law, listed in _laws(*roles).items():
        with pytest.raises(ValueError, match=f"^{law}: side {side} .* under \\["):
            kv.pick_laws(_run(**{law: listed}))


def test_an_engine_core_takes_its_sides_laws(monkeypatch):
    core, made = NS(name="EngineCore"), []
    process = NS(parent_process=lambda: 1, current_process=lambda: core)
    monkeypatch.setenv(kv.SIDE, "D")
    monkeypatch.setattr(plugin, "multiprocessing", process)
    monkeypatch.setattr(plugin.hooks, "install", lambda modules: None)
    monkeypatch.setattr(kv, "install", lambda: None)
    monkeypatch.setattr(runfile, "spec", lambda: _run(**_laws(*kv.ROLES)))
    monkeypatch.setattr(plugin, "_engine", lambda run, lp: made.append((run, lp)))
    plugin.general()
    [(run, lp)] = made
    assert (run["host"]["of"], lp) == ("host kv_consumer", LpId("engine-D"))


@pytest.mark.parametrize(
    "run, match",
    [
        (_run(2) | {"prefill_pipeline_parallel_size": 2}, "states a pipeline"),
        ({"decode_data_parallel_size": 2}, "one with router_s"),
    ],
)
def test_a_table_with_no_such_side_is_refused(run, match):
    with pytest.raises(ValueError, match=match):
        compass.engines.topology({"engine": "vllm"} | run)


def _args(
    role="kv_producer",
    dp=1,
    connector=kv.CONNECTOR,
    path=None,
    mode="READ",
    offload=None,
):
    config = NS(
        kv_role=role, kv_connector=connector, kv_connector_module_path=path, mode=mode
    )
    return NS(
        kv_transfer_config=config, data_parallel_size=dp, kv_offloading_size=offload
    )


def test_a_server_takes_its_side_from_its_role(monkeypatch):
    monkeypatch.setenv(kv.SIDE, "")
    run = _run(2, decode_data_parallel_size=1)
    kv.serve_side(run, _args(dp=2))
    assert kv.side(run) == "P"
    kv.serve_side(run, _args("kv_consumer"))
    assert kv.side(run) == "D" and engines(run, "D") == ["engine-D"]


@pytest.mark.parametrize(
    "run, args, match",
    [
        (_run(), NS(kv_transfer_config=None, kv_offloading_size=None), "kv_role"),
        (_run(), _args("kv_both"), "kv_role"),
        (_run(), _args(connector="NixlConnector"), "kv_connector MoRIIO"),
        (_run(), _args(path="mine"), "no kv_connector_module_path"),
        (_run(2), _args(), "states 2: serve at its DP width"),
        ({}, _args(), "no router_s"),
        (_run(), _args(mode="WRITE"), "WRITE mode"),
        (_run(), _args(offload=1.0), "--kv-offloading-size"),
        (
            {},
            NS(kv_transfer_config=None, kv_offloading_size=0.0),
            "--kv-offloading-size",
        ),
    ],
)
def test_a_server_of_no_side_is_refused(run, args, match):
    with pytest.raises(ValueError, match=match):
        kv.serve_side(run, args)


@pytest.mark.parametrize(
    "flag, rust, match",
    [
        ({"grpc": True}, False, "^--grpc: "),
        ({}, True, "^VLLM_USE_RUST_FRONTEND is on: "),
        ({"headless": True}, False, "^--headless: "),
        (
            {"data_parallel_multi_port_external_lb": True},
            False,
            "^--data-parallel-multi-port-external-lb: ",
        ),
        ({"api_server_count": 0}, False, "^--api-server-count 0 "),
        ({"api_server_count": -1}, False, "^--api-server-count -1 "),
        (
            {"data_parallel_size": 2, "data_parallel_size_local": 1},
            False,
            "^--data-parallel-size-local 1 is below 2: ",
        ),
        ({"data_parallel_size_local": -1}, False, "^--data-parallel-size-local -1 "),
    ],
)
def test_a_server_the_adapter_does_not_hook_is_refused(monkeypatch, flag, rust, match):
    monkeypatch.setattr(sys.modules["vllm.envs"], "VLLM_USE_RUST_FRONTEND", rust)
    with pytest.raises(ValueError, match=match):
        kv.serve_side({}, NS(**flag, kv_transfer_config=None, kv_offloading_size=None))


def test_a_server_with_development_routes_is_refused(monkeypatch):
    monkeypatch.setattr(sys.modules["vllm.envs"], "VLLM_SERVER_DEV_MODE", True)
    with pytest.raises(ValueError, match="^VLLM_SERVER_DEV_MODE is on: "):
        kv.serve_side({}, NS(kv_transfer_config=None, kv_offloading_size=None))


def test_a_server_with_no_notice_address_is_refused():
    run = _run()
    del run[kv.ADDRESS]
    with pytest.raises(KeyError, match=kv.ADDRESS):
        kv.serve_side(run, _args())


@pytest.mark.parametrize("role", kv.ROLES)
@pytest.mark.parametrize(
    "address, served",
    [
        ("tcp://127.0.0.1:1", True),
        ("tcp://10.0.0.1:6100", True),
        ("tcp://0.0.0.0:6100", False),
        ("tcp://*:6100", False),
        ("tcp://lo:6100", False),
        ("tcp://decode:6100", False),
        ("tcp://[::1]:6100", False),
        ("tcp://10.0.0.1", False),
        ("tcp://10.0.0.1:", False),
        ("tcp://10.0.0.1:0", False),
    ],
)
def test_each_side_serves_a_notice_address_the_other_reaches(
    monkeypatch, role, address, served
):
    monkeypatch.setenv(kv.SIDE, "")
    run = _run(**{kv.ADDRESS: address})
    if served:
        kv.serve_side(run, _args(role))
        assert kv.side(run) == kv.ROLES[role]
    else:
        with pytest.raises(ValueError, match=f"^{kv.ADDRESS} is"):
            kv.serve_side(run, _args(role))


SERVE = {
    "serve_chunk_bytes": 1024,
    "serve_call_bandwidth_bytes_per_s": 1e9,
    "serve_call_s": 1e-6,
    "serve_gather_s": 1e-6,
    "serve_gather_one_s": 1e-6,
    "serve_stagger_s": 1e-6,
    "serve_device_wait": 0.5,
}


@pytest.mark.parametrize("link", [SERVE, {"nic_bandwidth_bytes_per_s": 1e9}])
def test_a_server_on_a_fitted_link_is_refused(link):
    with pytest.raises(ValueError, match="fitted to ATOM's transfers"):
        kv.serve_side(_run(kv_link="inter_node", link=link), _args())


def test_a_server_under_atoms_call_law_is_refused(monkeypatch):
    monkeypatch.setenv(kv.CALL_LAW, "gap")
    with pytest.raises(ValueError, match=kv.CALL_LAW):
        kv.serve_side(_run(), _args())


def test_unequal_tp_is_refused(side):
    d = side("engine-D", tp=2)
    d.tp = 1
    with pytest.raises(ValueError, match="equal TP widths"):
        d.step(1, {"a": (0, 1)})


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's modules, as far as `kv` reaches them."""

    class Base:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.role = role

    class MoRIIOConnector(Base):
        def __init__(self, vllm_config, role, kv_cache_config):
            super().__init__(vllm_config, role, kv_cache_config)
            assert role == Role.SCHEDULER, "the worker half opens MoRI-IO"
            self.connector_scheduler = NS(
                _req_kv_params={}, _reqs_need_recv={}, _deferred_send_deadlines={}
            )

        def request_finished(self, request, block_ids):
            return bool(block_ids), {"remote_dp_rank": 0} if block_ids else None

        request_finished_all_groups = request_finished

        def build_connector_meta(self, scheduler_output):
            self.connector_scheduler._reqs_need_recv.clear()
            return NS()

        def update_connector_output(self, connector_output):
            pass

    Role = enum.Enum("Role", "SCHEDULER WORKER")
    Mode = enum.Enum("Mode", "READ WRITE")
    factory = NS(KVConnectorFactory=NS(_registry={}))
    planted = {
        f"{V1}.base": NS(KVConnectorBase_V1=Base, KVConnectorRole=Role),
        f"{V1}.moriio.moriio_connector": NS(
            MoRIIOConnector=MoRIIOConnector, MoRIIOMode=Mode
        ),
        f"{V1}.moriio.moriio_common": NS(
            MoRIIOMode=Mode, get_moriio_mode=lambda config: Mode[config.mode]
        ),
        "vllm.distributed.kv_transfer.kv_connector.factory": factory,
        "vllm.envs": NS(VLLM_SERVER_DEV_MODE=False, VLLM_USE_RUST_FRONTEND=False),
        "vllm.v1.outputs": NS(
            KVConnectorOutput=lambda finished_sending: NS(**locals())
        ),
    }
    for name, module in planted.items():
        while name:
            if name in planted or name not in sys.modules:
                monkeypatch.setitem(sys.modules, name, module)
            name = name.rpartition(".")[0]
            module = ModuleType(name)
    monkeypatch.setattr(kv, "standin", kv.standin.__wrapped__)

    def connector(role="SCHEDULER", dp_rank=0):
        kv.install()
        made = factory.KVConnectorFactory._registry[kv.CONNECTOR]()
        config = NS(
            parallel_config=NS(data_parallel_index=dp_rank, data_parallel_rank=0),
        )
        return made(config, Role[role], None)

    return connector


@pytest.fixture(autouse=True)
def outputs(vllm):
    """`kv.reported` reads vLLM's output module."""


@pytest.mark.parametrize(
    "finished", ["request_finished", "request_finished_all_groups"]
)
def test_a_read_names_the_prefill_rank_that_holds_its_kv(vllm, finished):
    """vLLM's own ``remote_dp_rank`` is 0 at both ranks of a dense model."""
    held, params = getattr(vllm(dp_rank=1), finished)(None, [3])
    assert held and params["remote_dp_rank"] == 0
    assert getattr(vllm(), finished)(None, []) == (False, None)
    decode = vllm()
    own = decode.connector_scheduler
    own._reqs_need_recv |= {
        "allocated": (NS(kv_transfer_params=None), ()),
        "aborted": (NS(kv_transfer_params=params), ()),
    }
    own._req_kv_params["allocated"] = params
    metadata = decode.build_connector_meta(None)
    assert metadata.producers == {"allocated": 1, "aborted": 1}


def test_the_worker_half_is_nothing(vllm):
    worker = vllm("WORKER")
    assert worker.connector_worker is None and worker.connector_scheduler is None
    assert worker.mode.name == "READ"


def test_sent_blocks_are_freed_in_the_order_their_requests_finished(vllm):
    prefill = vllm()
    names = [f"request-{k}" for k in range(20)]
    prefill.connector_scheduler._deferred_send_deadlines |= dict.fromkeys(names)
    output = NS(finished_sending=set(names[5:]))
    prefill.update_connector_output(output)
    assert output.finished_sending == names[5:]


@pytest.fixture
def runner(monkeypatch):
    for name, module in VLLM.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.find_spec("compass.engines.vllm.runner")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_the_worker_reads_its_sides_member_and_builds_its_connector(
    runner, monkeypatch
):
    built = MagicMock()
    transfer = NS(kv_transfer_state=NS(ensure_kv_transfer_initialized=built))
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer", transfer)
    monkeypatch.setenv(kv.SIDE, "D")
    worker = runner.Worker()
    worker.run, worker.rank = _run(1, decode_data_parallel_size=2), 0
    worker.model, worker.cache_config = None, NS(kv_cache_memory_bytes=None)
    widths = NS(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        tensor_parallel_size=1,
        data_parallel_index=1,
    )
    worker.vllm_config = NS(parallel_config=widths)

    class Read(Exception):
        """The rank's readings are read."""

    def readings(run, vllm_config, coords, model):
        raise Read(coords)

    monkeypatch.setattr(runner.memory, "readings", readings)
    with pytest.raises(Read) as read:
        worker.determine_available_memory()
    assert read.value.args == (RankCoords(Topology(dp=2, tp=1), dp=1, tp=0),)
    worker.initialize_from_config("cache")
    built.assert_called_once_with(worker.vllm_config, "cache")
    assert worker.get_kv_connector_handshake_metadata() is None


def test_a_model_builds_where_its_attention_kernel_cannot_import(runner, monkeypatch):
    # Set, then removed, so that the undo drops the worker's own.
    monkeypatch.setitem(sys.modules, runner.UNIFIED_ATTENTION, None)
    monkeypatch.delitem(sys.modules, runner.UNIFIED_ATTENTION)

    class Built(Exception):
        """The model is built."""

    def initialize_model(vllm_config):
        from aiter.ops.triton.unified_attention import unified_attention  # noqa: F401

        raise Built

    monkeypatch.setattr(runner, "initialize_model", initialize_model)
    worker = runner.Worker()
    worker.vllm_config, worker.model_config = NS(), NS(dtype=None)
    with pytest.raises(Built):
        worker.load_model()
