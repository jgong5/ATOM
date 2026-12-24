# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's prefill-decode run: its LPs and channels, the hooks and refusals of
its plugin, and the KV transfer between a prefill and a decode scheduler, each
an `LPRuntime` on a real clock authority.

SGLang is in no gate image, so the modules `kv` imports are stand-ins; each
test drives the senders and receivers in the order SGLang v1.0.0's scheduler
does: the intake, the polls, then the idle point. The bookkeeping of
acknowledged aborts is copied from SGLang's `CommonKVManager`.
"""

import asyncio
import copy
import ctypes
import enum
import importlib
import json
import math
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from test_sglang_runner import runner  # noqa: F401 - a fixture
from torch import nn

from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock import NER, ClockAuthority, LpId
from compass.core.clock_transport import connect, serve
from compass.cost.kv_transfer import SERVE_FIELDS
from compass.engines.sglang import plugin, topology

ROOT = Path(__file__).resolve().parents[3]
MACHINE = json.loads((ROOT / "tests/compass/machines/mi355x-gpu40.json").read_text())
READINGS = ROOT / "scripts/compass/acceptance/roofline_nogpu/readings.json"
INF, ROOM, WAIT_S = math.inf, 7, 30.0
#: The time a KV message takes, and the LPs' other hops, exact in binary.
HOP = 2.0**-12
RUN = {
    "engine": "sglang",
    "machine": MACHINE,
    "kv_link": "intra_node",
    "admission_s": 0.25,
    "stream_s": 0.5,
    "ipc_s": 0.0625,
    "router_s": 2.0,
    "router_in_s": 0.5,
    "kv_write_req_s": HOP,
}
#: Two layers' K and V, and what a write of ten pages takes on the machine's
#: link: its latency, then its bytes at the rate the link attains.
ITEM_LENS, PAGES = [1 << 26] * 4, 10
LINK = MACHINE["interconnect"]["intra_node"]
WRITE_S = LINK["link_latency_s"] + sum(ITEM_LENS) * PAGES / (
    LINK["link_bandwidth_bytes_per_s"] * LINK["derate"]
)


class Poll:
    Failed, Bootstrapping, WaitingForInput, Transferring, Success = range(5)


class CommonKVManager:
    def register_deferred_abort_room(self, room):
        self._deferred_abort_generation += 1
        self._deferred_abort_ack_tracker[room] = NS(
            generation=self._deferred_abort_generation, prefill_ranks=set()
        )
        return self._deferred_abort_generation

    def note_abort_ack(self, room, prefill_rank, generation):
        state = self._deferred_abort_ack_tracker.get(room)
        if state is not None and state.generation == generation:
            state.prefill_ranks.add(prefill_rank)

    def is_abort_release_safe(self, room, required_acks):
        state = self._deferred_abort_ack_tracker.get(room)
        return len(state.prefill_ranks if state is not None else ()) >= required_acks

    def clear_deferred_abort_state(self, room):
        self._deferred_abort_ack_tracker.pop(room, None)


class KVTransferError(Exception):
    def __init__(self, room, reason, is_from_another_rank=False):
        super().__init__(reason)
        self.is_from_another_rank = is_from_another_rank


def _broadcast(data, rank, group, src=0):
    """`broadcast_pyobj` with the ranks taking turns, `src` first."""
    if rank == src:
        group[:] = [data]
    return group[0]


@pytest.fixture
def sgl(monkeypatch, tmp_path):
    """`kv` loaded over stand-ins for SGLang, with the parallel and the
    disaggregation context its modules read, set per test."""
    ctx = NS(
        parallel=NS(tp_rank=0, dp_rank=None, dp_size=1, load_balance_method=None),
        disagg=NS(disaggregation_mode="prefill", disaggregation_enable_kv_checksum=0),
        run=RUN | {"clock_endpoint": f"inproc:{tmp_path}"},
    )
    bases = ("Manager", "Sender", "Receiver", "BootstrapServer")
    srt, disagg = "sglang.srt.", "sglang.srt.disaggregation."
    modes = {"PREFILL": "prefill", "DECODE": "decode"}
    classes = "KVARGS MANAGER SENDER RECEIVER BOOTSTRAP_SERVER"
    release, health = NS(get=lambda: True), []
    ctx.health = health  # the values the health endpoint's flag is set to
    modules = {
        disagg + "base.conn": {f"BaseKV{b}": type(b, (), {}) for b in bases}
        | {
            "KVPoll": Poll,
            "KVTransferDestination": NS(DEVICE="device"),
            "KVTransferMetric": NS,
        },
        disagg
        + "common.conn": {
            "CommonKVManager": CommonKVManager,
            "KVTransferError": KVTransferError,
            "PrefillServerInfo": NS,
        },
        disagg + "mode": {"DisaggregationMode": enum.Enum("Mode", modes)},
        disagg
        + "utils": {
            "KVClassType": enum.Enum("KVClassType", classes),
            "TransferBackend": enum.Enum("TransferBackend", "MOONCAKE FAKE"),
        },
        srt
        + "environ": {
            "envs": NS(
                SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=release,
                SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=NS(set=health.append),
            )
        },
        srt
        + "runtime_context": {
            "get_disagg": lambda: ctx.disagg,
            "get_parallel": lambda: ctx.parallel,
            "get_device": lambda: NS(gpu_id=0),
        },
        srt + "utils": {"broadcast_pyobj": _broadcast},
    }
    for name, names in modules.items():
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in modules:
                monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    for name, names in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(names)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runfile, "spec", lambda: ctx.run)
    monkeypatch.setattr(clock, "_installed", None)
    ctx.kv = importlib.import_module("compass.engines.sglang.kv")
    yield ctx
    del sys.modules["compass.engines.sglang.kv"]
    del sys.modules["compass.engines.sglang"].kv


class Side:
    """The scheduler LP `lp` on its clock: a manager a TP rank, each over its
    own metadata buffers, four rows of a token pair and a bootstrap room."""

    def __init__(self, ctx, lp: str, mode: str, tp: int, endpoint: str):
        me, group = LpId(lp), []
        self.rt = clock.LPRuntime(me, topology.channel_table(ctx.run), None)
        self.rt.conn = connect(me, endpoint)
        self.log, self.managers, self.rows = [], [], []
        for rank in range(tp):
            clock.install(self.rt if rank == 0 else None)
            ctx.parallel.attn_tp_group = NS(
                world_size=tp, rank=rank, cpu_group=group, ranks=list(range(tp))
            )
            tokens, rooms = (ctypes.c_int32 * 8)(), (ctypes.c_int64 * 4)()
            self.rows.append((tokens, rooms))
            args = NS(
                kv_item_lens=ITEM_LENS,
                aux_data_ptrs=[ctypes.addressof(tokens), ctypes.addressof(rooms)],
                aux_item_lens=[8, 8],
                page_size=1,
                kv_cache_dtype_str="bfloat16",
            )
            self.managers.append(ctx.kv.Manager(args, _mode(mode), None))

    def row(self, rank: int, slot: int) -> tuple:
        tokens, rooms = self.rows[rank]
        return tokens[2 * slot], tokens[2 * slot + 1], rooms[slot]

    def times(self, status: int) -> list[float]:
        """When the ranks' least poll was `status`."""
        return [t for t, polled in self.log if polled == status]


def _mode(name):
    return sys.modules["sglang.srt.disaggregation.mode"].DisaggregationMode(name)


@pytest.fixture
def transfer(sgl, monkeypatch):
    """Runs a prefill and a decode scheduler to the run's end, every other LP
    idle. `prefill(side)` and `decode(side)` take each pass's part between the
    intake and the idle point; decode's returns when it next acts on its own."""
    servers = []

    def run(prefill, decode, *, tp=1, lps=("scheduler-P", "scheduler-D")):
        table = topology.channel_table(sgl.run)
        endpoint = sgl.run["clock_endpoint"]
        servers.append(serve(ClockAuthority(table), endpoint))
        others = [connect(lp, endpoint) for lp in table.registry if lp.name not in lps]
        for conn in others:
            conn.send((NER, INF, [], INF))
        d = Side(sgl, lps[1], "decode", tp, endpoint)
        p = Side(sgl, lps[0], "prefill", tp, endpoint)
        # Prefill is this process's scheduler, whose hooks are the plugin's.
        clock.install(p.rt)
        sgl.kv.manager = p.managers[0]
        errors = []

        def prefill_loop():
            while True:
                assert plugin._ingest(lambda self: ["requests"], None) == ["requests"]
                for mgr in p.managers[1:]:
                    mgr.settle()
                prefill(p)
                plugin._on_idle_pd(lambda self: None, None)

        def decode_loop():
            while d.rt.now < INF:
                for mgr in d.managers:
                    mgr.settle()
                d.rt.next_event(decode(d))

        def guarded(loop):
            try:
                loop()
            except Exception as e:  # noqa: BLE001 - raised below
                errors.append(e)

        threads = []
        for side, loop in ((p, prefill_loop), (d, decode_loop)):
            threads.append(threading.Thread(target=guarded, args=(loop,), daemon=True))
            side.rt.owner = threads[-1]
            side.rt.start_run()
        for thread in threads:
            thread.start()
        threads[1].join(5.0 if errors else WAIT_S)
        if errors:
            raise errors[0]
        assert not threads[1].is_alive(), "the run did not finish"
        return p, d

    yield run
    for server in servers:
        server.close()


def _send(side, pages=PAGES):
    """Prefill's part: a sender a rank, the metadata row at slot 1, and the
    pages in two chunks once decode's pages are in."""
    if not side.log:
        side.legs = [
            sys.modules["compass.engines.sglang.kv"].Sender(m, "addr", ROOM)
            for m in side.managers
        ]
        for (tokens, rooms), leg in zip(side.rows, side.legs):
            tokens[2], tokens[3], rooms[1] = 11, 12, ROOM
            leg.init(pages, 1)
    polled = min(leg.poll() for leg in side.legs)
    side.log.append((side.rt.now, polled))
    if polled == Poll.WaitingForInput:
        for leg in side.legs:
            assert leg.pop_decode_prefix_len() == 3
            leg.send(range(4))
            leg.send(range(4, pages))


def _receive(side, rank=0):
    """Decode's part: a receiver a rank, its metadata row slot 2."""
    if not side.log:
        side.legs = [
            sys.modules["compass.engines.sglang.kv"].Receiver(m, "addr", ROOM)
            for m in side.managers
        ]
        for leg in side.legs:
            leg.init(rank)
            leg.send_metadata(range(PAGES), aux_index=2, decode_prefix_len=3)
    side.log.append((side.rt.now, min(leg.poll() for leg in side.legs)))
    return INF


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("rank", [None, 1], ids=["dp1", "dp2"])
def test_decode_succeeds_at_the_priced_end_with_prefill_s_row(sgl, transfer, tp, rank):
    lps = ("scheduler-P", "scheduler-D")
    if rank is not None:
        sgl.run |= {"prefill_data_parallel_size": 2, "decode_data_parallel_size": 2}
        lps = ("scheduler-dp1-P", "scheduler-dp1-D")
    p, d = transfer(_send, lambda side: _receive(side, rank or 0), tp=tp, lps=lps)
    end = pytest.approx(HOP + WRITE_S, rel=1e-12)
    assert d.times(Poll.Success)[0] == end
    assert set(d.times(Poll.WaitingForInput)) == {0.0}
    for r in range(tp):
        assert [d.row(r, slot) for slot in range(4)] == [
            (0, 0, 0),
            (0, 0, 0),
            (11, 12, ROOM),
            (0, 0, 0),
        ]
    # Prefill's scheduler, idle with the write in flight, wakes at its end.
    assert p.times(Poll.Success)[0] == end
    metric = p.legs[0].get_transfer_metric()
    assert metric.transfer_latency_s == pytest.approx(WRITE_S)
    assert metric.transfer_total_bytes == sum(ITEM_LENS) * PAGES


def _abort_at(when, rank=0):
    """Decode's part where the request is aborted at `when`: its pages are free
    once SGLang's deferred release would free them, `side.freed`."""

    def step(side):
        _receive(side, rank)
        if side.rt.now >= when and not hasattr(side, "required"):
            for leg in side.legs:
                leg.abort()
            # `SGLangDecodeTransferQueue._required_abort_acks`
            side.required = [
                len(leg.bootstrap_infos) if leg.abort_notified else 0
                for leg in side.legs
            ]
        held = zip(side.managers, getattr(side, "required", [INF] * len(side.legs)))
        if not hasattr(side, "freed") and all(
            mgr.is_abort_release_safe(ROOM, n) for mgr, n in held
        ):
            side.freed = side.rt.now
            for mgr, leg in zip(side.managers, side.legs):
                mgr.clear_deferred_abort_state(ROOM)
                leg.clear()
        return INF if side.rt.now >= when else when

    return step


@pytest.mark.parametrize("tp", [1, 2])
def test_a_request_aborted_mid_write_frees_its_pages_at_the_priced_end(transfer, tp):
    p, d = transfer(_send, _abort_at(HOP + WRITE_S / 2), tp=tp)
    assert d.freed == pytest.approx(HOP + WRITE_S, rel=1e-12)
    assert not d.times(Poll.Success)
    assert [d.row(r, 2) for r in range(tp)] == [(0, 0, 0)] * tp
    with pytest.raises(KVTransferError, match="other side's abort") as raised:
        p.legs[0].failure_exception()
    assert raised.value.is_from_another_rank


def test_an_abort_before_the_write_frees_at_once_and_starts_no_write(transfer):
    def prefill(side):
        # Its forward would end after the abort: no pass sends before then.
        if side.rt.now < 4 * HOP:
            if not side.log:
                _send(side)
        else:
            side.legs[0].send(range(PAGES))
            side.log.append((side.rt.now, side.legs[0].poll()))

    p, d = transfer(prefill, _abort_at(8 * HOP))
    assert d.freed == 10 * HOP
    assert p.times(Poll.Failed) and not p.managers[0].ends


def _with(**fields):
    """A run whose KV link, between nodes, states `fields`."""
    machine = copy.deepcopy(MACHINE)
    machine["interconnect"]["inter_node"].update(fields)
    return {"machine": machine, "kv_link": "inter_node"}


@pytest.mark.parametrize(
    "run, disagg, env, match",
    [
        ({}, {"disaggregation_enable_kv_checksum": True}, {}, "enable-kv-checksum"),
        ({}, {}, {"COMPASS_KV_CALL_LAW": "law.json"}, "COMPASS_KV_CALL_LAW is set"),
        ({"kv_link": None}, {}, {}, "states no kv_link"),
        (
            _with(nic_bandwidth_bytes_per_s=1e10),
            {},
            {},
            "inter_node link states nic_bandwidth_bytes_per_s",
        ),
        (
            _with(**dict.fromkeys(SERVE_FIELDS, 1)),
            {},
            {},
            "inter_node link states serve_",
        ),
    ],
)
def test_the_manager_refuses_what_it_does_not_price(
    sgl, monkeypatch, run, disagg, env, match
):
    sgl.run = {k: v for k, v in (sgl.run | run).items() if v is not None}
    sgl.disagg.__dict__.update(disagg)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        sgl.kv.Manager(NS(kv_item_lens=ITEM_LENS), _mode("decode"), None)


def test_a_retraction_that_recomputes_at_prefill_is_refused(sgl):
    with pytest.raises(ValueError, match="asks prefill to compute it again"):
        sgl.kv.Manager.submit_prefill_recompute(None, "request")


def test_general_hands_sglang_the_stand_ins_and_its_own_fake_backend(sgl, monkeypatch):
    registered = {}
    registry = NS(
        HookRegistry=NS(
            register=lambda target, hook, hook_type: registered.setdefault(
                target, (hook, hook_type)
            )
        ),
        HookType=NS(AROUND="around", REPLACE="replace"),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", registry)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", NS(io_struct=NS()))
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    plugin.general()
    scheduler = "sglang.srt.managers.scheduler.Scheduler."
    assert registered[scheduler + "on_idle"] == (plugin._on_idle_pd, "around")
    assert registered[scheduler + "ingest_requests"] == (plugin._ingest, "around")
    get_kv_class, kind = registered["sglang.srt.disaggregation.utils.get_kv_class"]
    assert kind == "around"
    utils = sys.modules["sglang.srt.disaggregation.utils"]
    Backend, Class = utils.TransferBackend, utils.KVClassType
    got = {c.name: get_kv_class(lambda *a: a, Backend.MOONCAKE, c) for c in Class}
    assert got == {
        "KVARGS": (Backend.MOONCAKE, Class.KVARGS),
        "MANAGER": sgl.kv.Manager,
        "SENDER": sgl.kv.Sender,
        "RECEIVER": sgl.kv.Receiver,
        "BOOTSTRAP_SERVER": sgl.kv.BootstrapServer,
    }
    assert get_kv_class(lambda *a: a, Backend.FAKE, Class.SENDER) == (
        Backend.FAKE,
        Class.SENDER,
    )
    # What the router reads as it registers a server asks no scheduler.
    control = "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin."
    state, kind = registered[control + "get_internal_state"]
    assert kind == "replace" and asyncio.run(state(None)) == []
    assert sgl.health == [False]


def test_each_server_takes_the_lps_of_its_side(sgl):
    ports = NS(
        scheduler_input_ipc_name="request",
        detokenizer_ipc_name="output",
        tokenizer_ipc_name="reply",
    )
    sgl.run["prefill_data_parallel_size"] = 2
    sgl.parallel.dp_size, sgl.parallel.dp_rank = 2, 1
    sgl.parallel.load_balance_method = "follow_bootstrap_room"
    names = [
        wiring(sgl.run, ports)[0].name
        for wiring in (plugin._scheduler, plugin._detokenizer, plugin._controller)
    ]
    assert names == ["scheduler-dp1-P", "detokenizer-P", "controller-P"]
    sgl.disagg.disaggregation_mode = "decode"
    with pytest.raises(ValueError, match="DP 2 and the run file's decode_data_par"):
        plugin._scheduler(sgl.run, ports)
    with pytest.raises(ValueError, match="follow_bootstrap_room: under a Compass"):
        plugin._controller(sgl.run, ports)
    sgl.disagg.disaggregation_mode = "prefill"
    sgl.parallel.load_balance_method = "round_robin"
    with pytest.raises(ValueError, match="round_robin: .*by follow_bootstrap_room"):
        plugin._controller(sgl.run, ports)
    sgl.disagg.disaggregation_mode = "null"
    with pytest.raises(ValueError, match="mode null: the run file states router_s"):
        plugin._scheduler(sgl.run, ports)


def test_a_prefill_server_over_a_single_instance_s_run_file_is_refused(
    sgl, monkeypatch
):
    monkeypatch.setitem(
        sys.modules, "compass.engines.sglang.runner", NS(Worker=lambda **k: k)
    )
    scheduler = NS(server_args=None, nccl_port=1)
    plugin._init_tp_model_worker(scheduler)
    assert scheduler.tp_worker["gpu_id"] == 0
    del sgl.run["router_s"]
    with pytest.raises(ValueError, match="mode prefill: the run file states no router"):
        plugin._init_tp_model_worker(scheduler)


def test_the_table_has_both_servers_behind_the_router():
    table = topology.channel_table(RUN | {"prefill_data_parallel_size": 2})
    names = {c.name for lp in table.registry for c in table.channels_from(lp)}
    assert names == {
        "traffic->router:http",
        "router->frontend-P:http",
        "router->frontend-D:http",
        "router->traffic:stream",
        "router->traffic:answer",
        "frontend-P->router:relay",
        "frontend-P->router:answer",
        "frontend-P->controller-P:request",
        "controller-P->scheduler-dp0-P:request#dp0",
        "controller-P->scheduler-dp1-P:request#dp1",
        "scheduler-dp0-P->detokenizer-P:output#dp0",
        "scheduler-dp1-P->detokenizer-P:output#dp1",
        "scheduler-dp0-P->frontend-P:reply#dp0",
        "scheduler-dp1-P->frontend-P:reply#dp1",
        "detokenizer-P->frontend-P:output",
        "frontend-D->router:stream",
        "frontend-D->scheduler-D:request#dp0",
        "scheduler-D->detokenizer-D:output#dp0",
        "scheduler-D->frontend-D:reply#dp0",
        "detokenizer-D->frontend-D:output",
        "scheduler-D->scheduler-dp0-P:kv_write_req#dp0.dp0",
        "scheduler-D->scheduler-dp1-P:kv_write_req#dp0.dp1",
        "scheduler-dp0-P->scheduler-D:kv_write_done#dp0.dp0",
        "scheduler-dp1-P->scheduler-D:kv_write_done#dp1.dp0",
    }


@pytest.mark.parametrize(
    "more, match",
    [
        ({"router_in_s": None}, "no router_in_s"),
        ({"prefill_pipeline_parallel_size": 2}, "prefill_pipeline_parallel_size is 2"),
        ({"router_s": None, "decode_data_parallel_size": 2}, "decode_data.*no router"),
    ],
)
def test_the_table_refuses(more, match):
    run = {k: v for k, v in (RUN | more).items() if v is not None}
    with pytest.raises(ValueError, match=match):
        topology.channel_table(run)


def test_the_pool_states_the_page_bytes_and_heads_of_its_config(
    runner, monkeypatch  # noqa: F811 - the fixture
):
    single = NS(world_size=1, cpu_group=None)
    parallel = NS(dp_size=1, dp_rank=None, tp_size=1, tp_rank=0, world_group=single)
    monkeypatch.setattr(runner, "get_parallel", lambda: parallel)
    r = runner.Runner()
    r.run = {runner.READINGS: [json.loads(READINGS.read_text())]}
    r.machine = runner.MachineSpec.from_mapping(MACHINE)
    r.model, r.kv_cache_dtype = nn.Linear(8, 8, device="meta"), torch.bfloat16
    r.model_config = NS(
        context_len=64, head_dim=128, get_num_kv_heads=lambda tp_size: 8 // tp_size
    )
    r.layer_info = NS(end_layer=36)
    config = NS(max_total_num_tokens=100, max_running_requests=4)
    r.kv_cache_configurator = NS(_resolve_memory_pool_config=lambda before: config)
    r.init_kv_cache_configurator = r.init_ngram_embedding_manager = lambda *a: None
    r.alloc_memory_pool()
    pointers, lens, page_bytes = r.token_to_kv_pool.get_contiguous_buf_infos()
    assert r.token_to_kv_pool.head_num == 8
    # K and V of 36 layers: 8 heads of 128 two-byte values a token.
    assert page_bytes == [2048] * 72 and len(pointers) == 72
    assert lens == [101 * 2048] * 72
