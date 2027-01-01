# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's prefill-decode run: its LPs and channels, the hooks and refusals of
its plugin on a single instance too, and the KV transfer between a prefill and a decode scheduler, each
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
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch
from test_sglang_memory import entry, image, server_args  # noqa: F401 - a fixture
from test_sglang_runner import runner  # noqa: F401 - a fixture
from torch import nn

from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock import NER, ClockAuthority, LpId
from compass.core.clock_transport import connect, serve
from compass.core.loop import SEND_FLOOR_ENV
from compass.cost.artifacts import ArtifactRefusal
from compass.cost.kv_transfer import SERVE_FIELDS
from compass.engines.sglang import plugin, topology
from compass.engines.sglang.memory import IMAGE_ON

ROOT = Path(__file__).resolve().parents[3]
MACHINE, MI455 = (
    json.loads((ROOT / f"tests/compass/machines/{name}.json").read_text())
    for name in ("mi355x-node1", "mi455-b0")
)
READINGS = json.loads(
    (ROOT / "scripts/compass/acceptance/roofline_nogpu/readings.json").read_text()
)
INF, ROOM, WAIT_S = math.inf, 7, 30.0
#: A server's timeouts, whose defaults are equal.
BOOTSTRAP_S, WAITING_S = 300, 200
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


class Field(NS):
    """A stand-in for a variable of SGLang's registry."""

    def get(self):
        return type(self.default)(int(os.environ.get(self.name, self.default)))

    def _resolve_default(self):
        return self.default


#: Five of the registry's variables, at SGLang's defaults; the image sets the last two so.
REGISTRY = {
    name: Field(name=name, default=default)
    for name, default in {
        "SGLANG_USE_AITER": False,
        "SGLANG_USE_AITER_UNIFIED_ATTN": False,
        "SGLANG_ROPE_CACHE_ALIGN": 128,
        "SGLANG_DISAGGREGATION_QUEUE_SIZE": 4,
        "SGLANG_INT4_WEIGHT": False,
        "SGLANG_ROCM_DISABLE_LINEARQUANT": False,
    }.items()
}
#: SGLang's settings under which its prefill loop polls for a step's result.
POLLS = (
    "SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING",
    "SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING",
    "SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING",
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
        parallel=NS(
            tp_rank=0,
            tp_size=1,
            dp_rank=None,
            dp_size=1,
            nnodes=1,
            pp_size=1,
            dcp_size=1,
            attn_cp_size=1,
            moe_dense_tp_size=None,
            enable_layernorm_sp=False,
            attn_dp_size=1,
            attn_dp_enabled=False,
            load_balance_method=None,
        ),
        disagg=NS(
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_enable_kv_checksum=False,
            disaggregation_decode_allocation_policy="early",
            disaggregation_decode_polling_interval=1,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_retraction_backup=None,
        ),
        schedule=NS(scheduler_recv_interval=1),
        serving=NS(
            skip_server_warmup=True,
            tokenizer_worker_num=1,
            detokenizer_worker_num=1,
            grpc_port=None,
        ),
        spec=NS(speculative_algorithm=None),
        memory=NS(
            enable_hierarchical_cache=False,
            enable_lmcache=False,
            enable_flexkv=False,
            enable_hisparse=False,
            enable_unified_cache_external_linker=False,
        ),
        overlap=NS(enable_two_batch_overlap=False),
        lora=NS(enable_lora=None),
        comm=NS(enable_symm_mem=False),
        prefill_graph=NS(backend="disabled"),
        kernel=NS(
            attention_backend="triton",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            mla=False,
        ),
        run=RUN | {"clock_endpoint": f"inproc:{tmp_path}"},
    )
    bases = ("Manager", "Sender", "Receiver", "BootstrapServer")
    srt, disagg = "sglang.srt.", "sglang.srt.disaggregation."
    modes = {"PREFILL": "prefill", "DECODE": "decode"}
    classes = "KVARGS MANAGER SENDER RECEIVER BOOTSTRAP_SERVER"
    release, health = NS(get=lambda: True), []
    ctx.health = health  # the values the health endpoint's flag is set to
    ctx.use_zmq = []  # the values the load transport's flag is set to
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
        },
        srt
        + "arg_groups.model_override_base": {
            "use_mla_backend": lambda server_args: ctx.kernel.mla
        },
        srt
        + "environ": {
            "envs": type("Envs", (NS,), REGISTRY)(
                SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=release,
                SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=NS(get=lambda: BOOTSTRAP_S),
                SGLANG_DISAGGREGATION_WAITING_TIMEOUT=NS(get=lambda: WAITING_S),
                SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=NS(set=health.append),
                SGLANG_LOAD_SNAPSHOT_USE_ZMQ=NS(set=ctx.use_zmq.append),
                SGLANG_RUST_SERVER=NS(get=lambda: False),
                **{
                    name: NS(get=lambda name=name: os.environ.get(name) == "1")
                    for name in POLLS
                },
            )
        },
        srt
        + "runtime_context": {
            "attention_backends": lambda: (
                ctx.kernel.prefill_attention_backend or ctx.kernel.attention_backend,
                ctx.kernel.decode_attention_backend or ctx.kernel.attention_backend,
            ),
            "get_disagg": lambda: ctx.disagg,
            "get_exec": lambda: NS(
                overlap=ctx.overlap,
                graph=NS(cuda_graph_config=NS(prefill=ctx.prefill_graph)),
                comm=ctx.comm,
            ),
            "get_lora": lambda: ctx.lora,
            "get_memory": lambda: ctx.memory,
            "get_parallel": lambda: ctx.parallel,
            "get_schedule": lambda: ctx.schedule,
            "get_serving": lambda: ctx.serving,
            "get_spec": lambda: ctx.spec,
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
    for name in IMAGE_ON:
        monkeypatch.setenv(name, "1")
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
    """Runs a prefill scheduler and one or more decode schedulers to the run's
    end, every other LP idle. `intake(side)` is prefill's intake. `prefill(side)`
    and each `decode(side)` take a pass's part between the intake and the idle
    point; decode's returns when it next acts on its own."""
    servers = []

    def run(
        prefill,
        *decodes,
        tp=1,
        lps=("scheduler-P", "scheduler-D"),
        intake=lambda side: None,
    ):
        table = topology.channel_table(sgl.run)
        endpoint = sgl.run["clock_endpoint"]
        servers.append(serve(ClockAuthority(table), endpoint))
        others = [connect(lp, endpoint) for lp in table.registry if lp.name not in lps]
        for conn in others:
            conn.send((NER, INF, [], INF))
        ds = [Side(sgl, lp, "decode", tp, endpoint) for lp in lps[1:]]
        p = Side(sgl, lps[0], "prefill", tp, endpoint)
        # Prefill is this process's scheduler, whose hooks are the plugin's.
        clock.install(p.rt)
        sgl.kv.manager = p.managers[0]
        errors = []

        def ingest(_):
            intake(p)
            return ["requests"]

        def prefill_loop():
            while True:
                assert plugin._ingest(ingest, None) == ["requests"]
                for mgr in p.managers[1:]:
                    mgr.settle()
                prefill(p)
                plugin._on_idle_pd(lambda self: None, NS(prefill_delayer=None))

        def decode_loop(d, decode):
            while d.rt.now < INF:
                for mgr in d.managers:
                    mgr.settle()
                d.rt.next_event(decode(d))

        def guarded(loop, *args):
            try:
                loop(*args)
            except Exception as e:  # noqa: BLE001 - raised below
                errors.append(e)

        threads = []
        loops = [(p, prefill_loop)]
        loops += [
            (d, decode_loop, d, step) for d, step in zip(ds, decodes, strict=True)
        ]
        for side, *loop in loops:
            threads.append(threading.Thread(target=guarded, args=loop, daemon=True))
            side.rt.owner = threads[-1]
            side.rt.start_run()
        for thread in threads:
            thread.start()
        for thread in threads[1:]:
            thread.join(5.0 if errors else WAIT_S)
        if errors:
            raise errors[0]
        assert not any(t.is_alive() for t in threads[1:]), "the run did not finish"
        return p, *ds

    yield run
    for server in servers:
        server.close()


def _admit(side, pages=PAGES):
    """Prefill's intake of the request: a sender a rank, and the metadata row at
    slot 1."""
    if not hasattr(side, "legs"):
        side.legs = [
            sys.modules["compass.engines.sglang.kv"].Sender(m, "addr", ROOM)
            for m in side.managers
        ]
        for (tokens, rooms), leg in zip(side.rows, side.legs):
            tokens[2], tokens[3], rooms[1] = 11, 12, ROOM
            leg.init(pages, 1)


def _send(side, pages=PAGES):
    """Prefill's part: its request, unless the intake took it, and the pages in
    two chunks once decode's pages are in."""
    _admit(side, pages)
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
@pytest.mark.parametrize("dp", [(1, 1), (2, 2), (2, 1), (1, 2)], ids=str)
def test_decode_succeeds_at_the_priced_end_with_prefill_s_row(sgl, transfer, tp, dp):
    sgl.run |= dict(zip(topology.DP_WIDTHS.values(), dp, strict=True))
    lps = [topology.schedulers(sgl.run, side)[-1] for side in "PD"]
    p, d = transfer(_send, lambda side: _receive(side, dp[0] - 1), tp=tp, lps=lps)
    # SGLang's decode picks a request's prefill rank from this width.
    assert d.managers[0].try_ensure_parallel_info("addr")
    assert d.managers[0].prefill_info_table["addr"].dp_size == dp[0]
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


def test_a_pass_that_holds_a_prefill_does_not_wait(transfer):
    times = []

    def prefill(side):
        if not times:
            # SGLang's delayer has a state from a pass that held to the release.
            for state in ("held", "held", None):
                scheduler = NS(
                    prefill_delayer=NS(_curr_state=state),
                    tp_worker=NS(hold=lambda: None),
                )
                plugin._on_idle_pd(lambda self: None, scheduler)
                times.append(side.rt.now)
        _send(side)

    transfer(prefill, _receive)
    assert times == [0.0, 0.0, HOP]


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
    assert p.times(Poll.Failed)[0] == pytest.approx(2 * HOP + WRITE_S / 2, rel=1e-12)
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


def test_a_request_prefill_sees_after_its_pages_and_their_abort_stays_failed(transfer):
    def prefill(side):
        if side.rt.now > 2 * HOP:  # past the pages' arrival, at the abort's
            _send(side)

    p, d = transfer(prefill, _abort_at(4 * HOP))
    assert p.log[0] == (5 * HOP, Poll.Failed)
    assert d.freed == 6 * HOP and not p.managers[0].ends


def test_a_write_waits_for_its_decode_rank_s_link_alone(sgl, transfer):
    """Rooms 0 and 1 are decode rank 0's, room 2 decode rank 1's, and prefill
    sends all three at once."""

    def step(role, rooms):
        def part(side):
            if not side.log:
                side.legs = {
                    r: getattr(sgl.kv, role)(*side.managers, "", r) for r in rooms
                }
                for room, leg in side.legs.items():
                    leg.init(*((PAGES, room) if role == "Sender" else (0,)))
                    if role == "Receiver":
                        leg.send_metadata(range(PAGES), aux_index=room)
            for room, leg in side.legs.items():
                side.log.append((side.rt.now, (room, leg.poll())))
                if role == "Sender" and leg.poll() == Poll.WaitingForInput:
                    leg.send(range(PAGES))
            return INF

        return part

    sgl.run["decode_data_parallel_size"] = 2
    p, d0, d1 = transfer(
        step("Sender", range(3)),
        step("Receiver", (0, 1)),
        step("Receiver", (2,)),
        lps=("scheduler-P", "scheduler-dp0-D", "scheduler-dp1-D"),
    )
    one = HOP + WRITE_S
    two = one + WRITE_S - LINK["link_latency_s"]
    for room, side, end in ((0, d0, one), (1, d0, two), (2, d1, one)):
        for at in (side, p):
            assert at.times((room, Poll.Success))[0] == pytest.approx(end, rel=1e-12)


def _until_failed(step):
    """`step` until the ranks' least poll is ``Failed``: `side.failed` is then
    when, with each rank's own reason."""

    def part(side):
        if hasattr(side, "failed"):
            return INF
        step(side)
        if side.log[-1][1] == Poll.Failed:
            reasons = []
            for leg in side.legs:
                with pytest.raises(KVTransferError) as raised:
                    leg.failure_exception()
                reasons.append(str(raised.value))
            side.failed = side.rt.now, reasons
        return side.managers[0].next_end()

    return part


@pytest.mark.parametrize("tp", [1, 2])
def test_a_request_decode_never_asks_for_fails_at_the_bootstrap_timeout(transfer, tp):
    p, _ = transfer(_until_failed(_send), lambda side: INF, tp=tp)
    reason = f"Request {ROOM} timed out after 300.0s in KVPoll.Bootstrapping"
    assert p.failed == (BOOTSTRAP_S, [reason] * tp)
    assert not any(mgr.status or mgr.waits for mgr in p.managers)


def _abort_unasked(side):
    """Decode's part where the request is aborted before it asks for its pages."""
    if not side.log:
        side.legs = [
            sys.modules["compass.engines.sglang.kv"].Receiver(m, "addr", ROOM)
            for m in side.managers
        ]
        for leg in side.legs:
            leg.init(0)
            leg.ensure_abort_notified(force_arm=True)
    safe = all(m.is_abort_release_safe(ROOM, len(side.legs)) for m in side.managers)
    side.log.append((side.rt.now, safe))
    return INF


@pytest.mark.parametrize("tp", [1, 2])
def test_an_abort_before_its_pages_fails_the_request_prefill_has(transfer, tp):
    p, d = transfer(_until_failed(_send), _abort_unasked, tp=tp)
    assert p.log == [(0.0, Poll.Bootstrapping), (HOP, Poll.Failed)]
    assert p.failed == (HOP, ["Failed by the other side's abort"] * tp)
    assert d.times(True)[0] == 2 * HOP


@pytest.mark.parametrize("tp", [1, 2])
def test_an_abort_before_its_request_leaves_it_to_the_bootstrap_timeout(transfer, tp):
    fail = _until_failed(_send)

    def prefill(side):
        if side.rt.now >= HOP:  # the abort's arrival, taken before the request
            fail(side)

    p, d = transfer(prefill, _abort_unasked, tp=tp)
    assert p.log == [(HOP, Poll.Bootstrapping), (HOP + BOOTSTRAP_S, Poll.Failed)]
    reason = f"Request {ROOM} timed out after 300.0s in KVPoll.Bootstrapping"
    assert p.failed == (HOP + BOOTSTRAP_S, [reason] * tp)
    assert not any(mgr.status or mgr.waits for mgr in p.managers)
    assert d.times(True)[0] == 2 * HOP  # acknowledged as it came


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("timeout_s", [WAITING_S, -1])
def test_a_request_prefill_never_gets_fails_at_the_waiting_timeout(
    sgl, transfer, tp, timeout_s
):
    sgl.kv.envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT = NS(get=lambda: timeout_s)
    waited = max(timeout_s, 0)  # one below 0 has passed as the wait starts
    asked = 8.0  # the receivers are ready from 0, and ask for the pages now

    def receive(side):
        if not side.log:
            side.legs = [sgl.kv.Receiver(m, "addr", ROOM) for m in side.managers]
            for leg in side.legs:
                leg.init(0)
        side.log.append((side.rt.now, min(leg.poll() for leg in side.legs)))
        if side.rt.now == asked:
            for leg in side.legs:
                leg.send_metadata(range(PAGES), aux_index=2)
            side.log.append((side.rt.now, min(leg.poll() for leg in side.legs)))

    fail = _until_failed(receive)

    def decode(side):
        at = fail(side)
        if hasattr(side, "failed") and not hasattr(side, "freed"):
            assert all(leg.abort_notified for leg in side.legs)
            if all(m.is_abort_release_safe(ROOM, tp) for m in side.managers):
                side.freed = side.rt.now
        return at if side.rt.now >= asked else asked

    p, d = transfer(lambda side: None, decode, tp=tp)
    reason = f"Request {ROOM} timed out after {waited:.1f}s in KVPoll.WaitingForInput"
    assert d.failed == (asked + waited, [reason] * tp)
    # Prefill fails it too, and its acknowledgement lets decode free the pages.
    assert [mgr.status[ROOM] for mgr in p.managers] == [Poll.Failed] * tp
    assert d.freed == asked + waited + 2 * HOP


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("timeout_s", [0, -1])
@pytest.mark.parametrize(
    "name, waits_in", [("BOOTSTRAP", "Bootstrapping"), ("WAITING", "WaitingForInput")]
)
def test_a_step_does_not_save_a_request_whose_timeout_is_0_or_below(
    sgl, transfer, tp, timeout_s, name, waits_in
):
    get = NS(get=lambda: timeout_s)
    setattr(sgl.kv.envs, f"SGLANG_DISAGGREGATION_{name}_TIMEOUT", get)

    def busy(part):
        fail = _until_failed(part)

        def step(side):
            at = fail(side)
            if side.rt.now == 0:  # the other side comes while this step runs
                side.rt.advance_to(at := 2 * WRITE_S)
            return at

        return step

    parts = (busy(_send), _receive) if name == "BOOTSTRAP" else (_send, busy(_receive))
    side = transfer(*parts, tp=tp, intake=_admit)[name == "WAITING"]
    assert side.log == [(0.0, Poll.Failed)]
    reason = f"Request {ROOM} timed out after 0.0s in KVPoll.{waits_in}"
    assert side.failed == (0.0, [reason] * tp)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("timeout_s", [0, -1])
def test_a_bootstrap_timeout_of_0_or_below_sends_pages_asked_for_before_the_intake(
    sgl, transfer, tp, timeout_s
):
    sgl.kv.envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT = NS(get=lambda: timeout_s)
    step = 2 * HOP  # the pages reach prefill halfway through it

    def intake(side):
        if side.rt.now >= step:
            _admit(side)

    def prefill(side):
        if side.rt.now == 0:
            side.rt.advance_to(step)
        else:
            _send(side)

    p, d = transfer(prefill, _receive, tp=tp, intake=intake)
    assert p.log[0] == (step, Poll.WaitingForInput)
    assert d.times(Poll.Success)[0] == pytest.approx(step + WRITE_S, rel=1e-12)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("timeout_s", [0, -1])
@pytest.mark.parametrize(
    "step, ends",
    [(0.0, Poll.Failed), (2 * WRITE_S, Poll.Success)],
    ids=["idle", "busy"],
)
def test_a_decode_that_polls_before_it_asks_takes_a_write_its_step_covers(
    sgl, transfer, tp, timeout_s, step, ends
):
    """SGLang's order with its deferred preallocation on."""
    sgl.kv.envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT = NS(get=lambda: timeout_s)

    def receive(side):
        if not side.log:
            side.legs = [sgl.kv.Receiver(m, "addr", ROOM) for m in side.managers]
            for leg in side.legs:
                leg.init(0)
        side.log.append((side.rt.now, min(leg.poll() for leg in side.legs)))
        if len(side.log) == 1:
            for leg in side.legs:
                leg.send_metadata(range(PAGES), aux_index=2, decode_prefix_len=3)
            side.rt.advance_to(step)

    _, d = transfer(_send, _until_failed(receive), tp=tp)
    assert d.log[:2] == [(0.0, Poll.WaitingForInput), (step, ends)]


def test_a_request_decode_asks_for_as_it_times_out_is_sent(transfer):
    asks = BOOTSTRAP_S - HOP  # its pages reach prefill at the timeout

    def decode(side):
        return _receive(side) if side.rt.now >= asks else asks

    p, d = transfer(_send, decode)
    assert not p.times(Poll.Failed)
    assert p.times(Poll.WaitingForInput) == [BOOTSTRAP_S]
    assert d.times(Poll.Success) == [pytest.approx(BOOTSTRAP_S + WRITE_S, rel=1e-12)]


def _with(**fields):
    """A run whose KV link, between nodes, states `fields`."""
    machine = copy.deepcopy(MACHINE)
    machine["interconnect"]["inter_node"].update(fields)
    return {"machine": machine, "kv_link": "inter_node"}


def test_a_retraction_that_recomputes_at_prefill_is_refused(sgl):
    with pytest.raises(ValueError, match="asks prefill to compute it again"):
        sgl.kv.Manager.submit_prefill_recompute(None, "request")


@pytest.fixture
def registered(sgl, monkeypatch):
    """What `plugin.general` registers under `sgl.run`: a target's hook and type."""
    registered = {}
    registry = NS(
        HookRegistry=NS(
            register=lambda target, hook, hook_type: registered.setdefault(
                target, (hook, hook_type)
            ),
            apply_hooks=None,
        ),
        HookType=NS(AROUND="around", REPLACE="replace"),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", registry)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", NS(io_struct=NS()))
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    plugin.general()
    return registered


def _publish(registered, role="tokenizer"):
    hook, kind = registered["sglang.srt.runtime_context.publish"]
    assert kind == "around"
    p = sys.modules["sglang.srt.runtime_context"].get_parallel()
    args = server_args(dp_size=p.dp_size, tp_size=p.tp_size)
    return hook(lambda given, *, role: (given is args, role), args, role=role)


(MEMBER,) = READINGS["members"].values()
HELD = entry(server_args(), MEMBER)
PD = {"on_refusal": "abort", "step_roofline": True, "memory_readings": [HELD]}
SINGLE = PD | dict.fromkeys(("router_s", "router_in_s", "kv_write_req_s", "kv_link"))
DP2 = {
    "data_parallel_size": 2,
    "memory_readings": [entry(server_args(dp_size=2), MEMBER)],
}


def _taken_at(**fields):
    """A run file whose readings were taken at another key, of `fields`."""
    return {"memory_readings": [HELD | {"key": HELD["key"] | fields}]}


def _serve(sgl, run, server):
    """Set the run file's keys, one set to None left out, and the server's
    settings, each in the context that has it."""
    sgl.run.update(run)
    for key in [k for k, v in sgl.run.items() if v is None]:
        del sgl.run[key]
    for name, value in server.items():
        (context,) = [
            c
            for c in (
                sgl.parallel,
                sgl.disagg,
                sgl.schedule,
                sgl.serving,
                sgl.spec,
                sgl.memory,
                sgl.overlap,
                sgl.lora,
                sgl.comm,
                sgl.prefill_graph,
                sgl.kernel,
            )
            if hasattr(c, name)
        ]
        setattr(context, name, value)


def _laws(*modes):
    """The two entries of a run file, one of each fitted under each of `modes`."""
    of = [(m, {"disaggregation_mode": m}) for m in modes]
    return {
        "step_linear": [{"sglang_key": key, "of": f"step {m}"} for m, key in of],
        "host": [{"key": key, "of": f"host {m}"} for m, key in of],
    }


@pytest.mark.parametrize("modes", [["prefill", "decode"], ["decode", "prefill"]])
def test_each_server_takes_the_laws_fitted_under_its_mode(sgl, modes):
    for mode in modes:
        sgl.disagg.disaggregation_mode = mode
        run = sgl.run | _laws(*modes)
        plugin.pick_laws(run)
        assert run["step_linear"]["of"] == f"step {mode}"
        assert run["host"]["of"] == f"host {mode}"
        plugin.pick_laws(run)  # picked already
        assert run["host"]["of"] == f"host {mode}"


@pytest.mark.parametrize(
    "mode, modes",
    [
        ("prefill", ["decode"]),
        ("decode", ["prefill"]),
        ("decode", ["prefill", "null"]),
        ("prefill", ["prefill", "prefill"]),
        ("prefill", []),
    ],
)
def test_a_server_with_no_laws_of_its_own_is_refused_by_side(sgl, mode, modes):
    sgl.disagg.disaggregation_mode = mode
    for law, listed in _laws(*modes).items():
        side = plugin.SIDES[mode]
        with pytest.raises(ValueError, match=f"^{law}: side {side} .* under \\["):
            plugin.pick_laws(sgl.run | {law: listed})


LOADS = DP2 | {"load_balance_method": "total_requests"}


@pytest.mark.parametrize(
    "run, server, use_zmq",
    [
        (PD, {}, []),
        (PD, {"disaggregation_mode": "decode", "backend": "breakable"}, []),
        (PD, {"moe_dense_tp_size": 1}, []),
        (PD, {"enable_symm_mem": True}, []),
        (PD, {"disaggregation_decode_retraction_backup": "cpu_tensor"}, []),
        (PD | DP2, {"dp_size": 2, "load_balance_method": "follow_bootstrap_room"}, []),
        (
            PD | LOADS,
            {"dp_size": 2, "load_balance_method": "follow_bootstrap_room"},
            [False],
        ),
        (
            PD | LOADS,
            {
                "disaggregation_mode": "decode",
                "dp_size": 2,
                "load_balance_method": "total_requests",
            },
            [True],
        ),
        (SINGLE, {"disaggregation_mode": "null", "attention_backend": "aiter"}, []),
        (SINGLE, {"disaggregation_mode": "null"}, []),
        (
            SINGLE | DP2,
            {
                "disaggregation_mode": "null",
                "dp_size": 2,
                "load_balance_method": "round_robin",
            },
            [],
        ),
        (
            SINGLE | DP2 | {"load_balance_method": "total_tokens"},
            {
                "disaggregation_mode": "null",
                "dp_size": 2,
                "load_balance_method": "total_tokens",
            },
            [True],
        ),
    ],
)
def test_a_server_a_run_simulates_publishes(sgl, registered, run, server, use_zmq):
    _serve(sgl, run, server)
    assert sgl.use_zmq == []
    assert _publish(registered) == (True, "tokenizer")
    # The main process alone sets it: every other inherits its environment.
    assert _publish(registered, "scheduler") == (True, "scheduler")
    assert sgl.use_zmq == use_zmq


@pytest.mark.parametrize(
    "run, server, match",
    [
        ({}, {"disaggregation_mode": "null"}, "--disaggregation-mode null: .*router_s"),
        (SINGLE, {}, "--disaggregation-mode prefill: the run file states no router_s"),
        ({}, {"pp_size": 2}, "--pp-size 2:"),
        ({}, {"dcp_size": 2}, "--dcp-size 2:"),
        ({}, {"attn_cp_size": 2}, "--attn-cp-size 2:"),
        ({}, {"tp_size": 2, "moe_dense_tp_size": 1}, "--moe-dense-tp-size 1:"),
        ({}, {"tp_size": 2, "moe_dense_tp_size": 2}, "--moe-dense-tp-size 2:"),
        ({}, {"nnodes": 2}, "--nnodes 2:"),
        ({}, {"enable_layernorm_sp": True}, "--enable-layernorm-sp True:"),
        ({}, {"tokenizer_worker_num": 2}, "--tokenizer-worker-num 2:"),
        # Refused before the readings, which this run file has none of.
        (
            {"memory_readings": []},
            {"detokenizer_worker_num": 2},
            "--detokenizer-worker-num 2:",
        ),
        ({}, {"scheduler_recv_interval": 2}, "--scheduler-recv-interval 2:"),
        (
            {},
            {"disaggregation_decode_polling_interval": 2},
            "--disaggregation-decode-polling-interval 2:",
        ),
        ({}, {"attn_dp_size": 2, "attn_dp_enabled": True}, "--attn-dp-size 2:"),
        ({}, {"speculative_algorithm": "EAGLE"}, "--speculative-algorithm EAGLE:"),
        ({}, {"grpc_port": 50051}, "--grpc-port 50051:"),
        ({}, {"backend": "breakable"}, "--cuda-graph-backend-prefill breakable:"),
        (
            SINGLE,
            {"disaggregation_mode": "null", "backend": "full"},
            "--cuda-graph-backend-prefill full:",
        ),
        ({}, {"enable_two_batch_overlap": True}, "--enable-two-batch-overlap:"),
        ({"memory_readings": []}, {"enable_lora": True}, "--enable-lora:"),
        # Refused before the readings, whose refusal says to measure with the option.
        *(
            ({"memory_readings": []}, {name: value}, f"--{name.replace('_', '-')}:")
            for name, value in (
                ("enable_hierarchical_cache", True),
                ("enable_lmcache", True),
                ("enable_flexkv", True),
                ("enable_hisparse", True),
                ("enable_unified_cache_external_linker", True),
                ("disaggregation_decode_enable_offload_kvcache", True),
                ("disaggregation_decode_retraction_backup", "host_pool"),
            )
        ),
        ({}, {"attention_backend": "fa3"}, "backend fa3: .*--attention-backend triton"),
        ({}, {"tp_size": 2, "enable_symm_mem": True}, "--enable-symm-mem:"),
        ({}, {"dp_size": 2}, "--dp-size 2: .* prefill_data_parallel_size is 1"),
        (
            {"prefill_data_parallel_size": 2},
            {"dp_size": 2, "disaggregation_mode": "decode"},
            "--dp-size 2: .* decode_data_parallel_size is 1",
        ),
        (
            SINGLE | DP2,
            {"disaggregation_mode": "null"},
            "--dp-size 1: the run file's data_parallel_size is 2",
        ),
        (
            DP2,
            {"dp_size": 2, "load_balance_method": "round_robin"},
            "--load-balance-method round_robin: .*by follow_bootstrap_room",
        ),
        (
            DP2,
            {
                "dp_size": 2,
                "disaggregation_mode": "decode",
                "load_balance_method": "follow_bootstrap_room",
            },
            "--load-balance-method follow_bootstrap_room:",
        ),
        *(
            (
                DP2 | {"load_balance_method": stated},
                {
                    "dp_size": 2,
                    "disaggregation_mode": "decode",
                    "load_balance_method": method,
                },
                f"--load-balance-method {method}: .* is {stated},",
            )
            for stated, method in (
                ("round_robin", "total_requests"),
                ("total_requests", "round_robin"),
                ("total_requests", "total_tokens"),
            )
        ),
        (
            LOADS,
            {"dp_size": 2, "load_balance_method": "total_requests"},
            "--load-balance-method total_requests: .*by follow_bootstrap_room",
        ),
        *(
            (
                SINGLE | DP2,
                {
                    "dp_size": 2,
                    "disaggregation_mode": "null",
                    "load_balance_method": method,
                },
                f"--load-balance-method {method}:",
            )
            for method in ("total_requests", "total_tokens")
        ),
        (
            SINGLE | DP2 | {"load_balance_method": "total_tokens"},
            {
                "dp_size": 2,
                "disaggregation_mode": "null",
                "load_balance_method": "round_robin",
            },
            "--load-balance-method round_robin: .* is total_tokens",
        ),
        ({}, {"skip_server_warmup": False}, "with --skip-server-warmup"),
        ({"on_refusal": "mark"}, {}, "on_refusal abort"),
        ({"on_refusal": None}, {}, "on_refusal abort"),
        ({"step_linear": {}}, {}, "one of step_linear and host.laws without the"),
        ({"memory_readings": None}, {}, "the run file carries no readings"),
        ({}, {"tp_size": 2}, r"item 0 carries differ in tp\."),
        (_taken_at(model="sha256:0"), {}, r"item 0 carries differ in model\."),
        (_taken_at(ptl="enabled"), {}, r"item 0 carries differ in ptl\."),
        (
            {"memory_readings": [entry(server_args(dtype="float16"), MEMBER)]},
            {},
            r"item 0 carries differ in engine_config\.dtype\.",
        ),
        ({"memory_readings": [READINGS]}, {}, r"differ in .*engine_config\.engine"),
        *(
            (
                {},
                {"disaggregation_transfer_backend": name},
                f"--disaggregation-transfer-backend {name}:",
            )
            for name in ("fake", "nixl")
        ),
        ({}, {"disaggregation_enable_kv_checksum": True}, "-enable-kv-checksum"),
        *(
            (
                {},
                {
                    "disaggregation_mode": mode,
                    "disaggregation_decode_allocation_policy": "prefill_complete",
                },
                "--disaggregation-decode-allocation-policy prefill_complete:",
            )
            for mode in ("prefill", "decode")
        ),
        ({"kv_link": None}, {}, "states no kv_link"),
        (
            _with(nic_bandwidth_bytes_per_s=1e10),
            {},
            "inter_node link states nic_bandwidth_bytes_per_s",
        ),
        (
            _with(**dict.fromkeys(SERVE_FIELDS, 1)),
            {},
            "inter_node link states serve_",
        ),
    ],
)
def test_a_server_a_run_does_not_simulate_is_refused_by_name(
    sgl, registered, run, server, match
):
    _serve(sgl, PD | run, server)
    with pytest.raises((ValueError, ArtifactRefusal), match=match):
        _publish(registered)
    # The processes the main one would start next leave the refusal to it.
    assert _publish(registered, "scheduler") == (True, "scheduler")


@pytest.mark.parametrize(
    "mode, server, refused",
    [
        ("null", {"attention_backend": "aiter"}, True),
        # The flag of one phase overrides the common one.
        ("null", {"prefill_attention_backend": "aiter"}, True),
        ("null", {"decode_attention_backend": "aiter"}, True),
        ("prefill", {"prefill_attention_backend": "aiter"}, True),
        ("decode", {"decode_attention_backend": "aiter"}, True),
        ("null", {}, False),
        ("prefill", {"decode_attention_backend": "aiter"}, False),
        ("decode", {"prefill_attention_backend": "aiter"}, False),
        ("null", {"attention_backend": "aiter", "mla": True}, False),
    ],
)
def test_aiter_is_refused_on_a_gfx1250_before_the_readings_but_for_an_mla_model(
    sgl, registered, mode, server, refused
):
    run = SINGLE if mode == "null" else PD
    # The readings are another machine's, and refused next.
    _serve(sgl, run | {"machine": MI455}, {"disaggregation_mode": mode, **server})
    aiter = (
        "^attention backend aiter: .* --attention-backend triton, with aiter in neither "
        "--prefill-attention-backend nor --decode-attention-backend$"
    )
    with pytest.raises(
        (ValueError, ArtifactRefusal),
        match=aiter if refused else "differ in device, software_stack",
    ):
        _publish(registered)


@pytest.mark.parametrize(
    "name, value", [("COMPASS_KV_CALL_LAW", "law.json"), (SEND_FLOOR_ENV, "1")]
)
def test_a_switch_a_run_does_not_simulate_is_refused_by_name(
    sgl, registered, monkeypatch, name, value
):
    _serve(sgl, PD, {})
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"{name} is set"):
        _publish(registered)


@pytest.mark.parametrize(
    "name, value",
    [
        ("SGLANG_USE_AITER", "0"),
        ("SGLANG_USE_AITER", None),
        ("SGLANG_USE_AITER_UNIFIED_ATTN", "1"),
        ("SGLANG_ROPE_CACHE_ALIGN", "4096"),
        ("HSA_NO_SCRATCH_RECLAIM", None),
        ("SGLANG_DISAGGREGATION_QUEUE_SIZE", "1"),
        ("HIP_FORCE_DEV_KERNARG", None),
        ("HSA_ENABLE_IPC_MODE_LEGACY", "0"),
        # Outside SGLang's registry.
        ("SGLANG_USE_AITER_AR", "false"),
        ("AITER_ENABLE_FMHA_OPUS", "1"),
        ("ROCM_QUICK_REDUCE_DTYPE", "1"),
        ("QKV_VERSION", "EXPERIMENTAL"),
        ("HIP_LAUNCH_BLOCKING", "1"),
        ("AMD_SERIALIZE_KERNEL", "3"),
        ("HSA_ENABLE_SDMA", "0"),
        ("GPU_MAX_HW_QUEUES", "1"),
        ("GPU_PINNED_MIN_XFER_SIZE", "1"),
        ("ROC_GLOBAL_CU_MASK", "0x1"),
        ("DEBUG_CLR_MAX_BATCH_SIZE", "1"),
        ("DEBUG_HIP_GRAPH_BATCH_SIZE", "1"),
        ("DISABLE_DEFERRED_ALLOC", "1"),
        ("REMOTE_ALLOC", "1"),
        ("HIPRTC_COMPILE_OPTIONS_APPEND", "-O1"),
        ("HIPRTC_LINK_OPTIONS_APPEND", "-O1"),
        ("OPENCL_USE_NC_MEMORY_POLICY", "1"),
        ("LOADER_ENABLE_TRAMPOLINE", "1"),
        ("LOADER_OPTIONS_APPEND", "-substitute=0=a.co"),
    ],
)
def test_a_variable_off_the_image_s_is_refused_by_name(
    sgl, registered, monkeypatch, name, value
):
    _serve(sgl, PD, {})
    for allowed in {
        "SGLANG_ROPE_CACHE_ALIGN": "128",
        "AITER_FORCE_A8W4": "1",
        "AITER_GPU_ARCHS": "gfx950",
        "AITER_LOG_LEVEL": "WARNING",
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "60",
        # The image's, and what SGLang sets as it starts.
        "GPU_ARCH_LIST": "gfx942",
        "GPU_PINNED_MIN_XFER_SIZE": "4194304",
        "HIP_PATH": "/opt/rocm",
        "HIP_VISIBLE_DEVICES": "0",
        "AMD_LOG_LEVEL": "0",
        # Of no family: `GPU` ends at its underscore.
        "GPUS": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "REMOTE_URL": "x",
        "LOADER_ENABLE_LOGGING": "1",
        "OPENCL_USE_NC_MEMORY_POLICY_X": "1",
    }.items():
        monkeypatch.setenv(*allowed)
    _publish(registered)
    monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)
    start = {"GPU_PINNED_MIN_XFER_SIZE": "=4194304"} | dict.fromkeys(IMAGE_ON, "=1")
    start = f"start SGLang with {name}{start.get(name, ' unset')}$"
    with pytest.raises(ValueError, match=f"^{name}: not as .*{start}"):
        _publish(registered)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("name", POLLS)
def test_only_a_prefill_server_refuses_to_poll_while_a_step_runs(
    sgl, registered, monkeypatch, name, mode
):
    _serve(sgl, PD, {"disaggregation_mode": mode})
    monkeypatch.setenv(name, "1")
    if mode == "decode":  # it never reads the setting
        _publish(registered)
        return
    with pytest.raises(ValueError, match=f"{name} is on"):
        _publish(registered)


@pytest.mark.parametrize("run, mode", [(SINGLE, "null"), (PD, "prefill")])
def test_a_rust_server_is_refused_by_name(sgl, registered, run, mode):
    _serve(sgl, run, {"disaggregation_mode": mode})
    sgl.kv.envs.SGLANG_RUST_SERVER = NS(get=lambda: True)
    with pytest.raises(ValueError, match="SGLANG_RUST_SERVER is on"):
        _publish(registered)


@pytest.mark.parametrize("dp", [1, 2])
def test_stated_addresses_carry_the_kv_messages_between_two_hosts(sgl, transfer, dp):
    # Two loopback addresses drawn for this test stand for the hosts.
    net = "tcp://127.{}.{}".format(*os.urandom(2))
    addresses = {side: f"{net}.{i}:21763" for i, side in enumerate("PD", 1)}
    sgl.run["prefill_kv_address"] = addresses["P"]
    sgl.run["decode_kv_address"] = addresses["D"]
    sgl.run |= dict.fromkeys(topology.DP_WIDTHS.values(), dp)
    lps = [topology.schedulers(sgl.run, side)[-1] for side in "PD"]
    p, d = transfer(_send, lambda side: _receive(side, dp - 1), lps=lps)
    ranks = {s: [f"{a[:-1]}{3 + r}" for r in range(dp)] for s, a in addresses.items()}
    for side, own, other in ((p, "P", "D"), (d, "D", "P")):
        (mgr,) = side.managers
        assert mgr.inbox.raw.last_endpoint.decode() == ranks[own][-1]
        peers = {r: s.raw.last_endpoint.decode() for r, s in mgr.peers.items()}
        assert peers == dict(enumerate(ranks[other]))
    assert d.times(Poll.Success)[0] == pytest.approx(HOP + WRITE_S, rel=1e-12)
    assert d.row(0, 2) == (11, 12, ROOM)


@pytest.mark.parametrize(
    "prefill, decode, match",
    [
        ("tcp://10.0.0.1:6100", "tcp://10.0.0.2:6100", None),
        ("tcp://10.0.0.1:6100", None, "states prefill_kv_address alone"),
        (None, "tcp://10.0.0.2:6100", "states decode_kv_address alone"),
        ("tcp://10.0.0.1", "tcp://10.0.0.2:6100", "^prefill_kv_address is"),
        ("tcp://10.0.0.1:6100", "tcp://10.0.0.2:", "^decode_kv_address is"),
        ("tcp://10.0.0.1:0", "tcp://10.0.0.2:6100", "^prefill_kv_address is"),
        ("tcp://10.0.0.1:6100", "tcp://decode:6100", "^decode_kv_address is"),
        ("tcp://0.0.0.0:6100", "tcp://10.0.0.2:6100", "^prefill_kv_address is"),
    ],
)
def test_a_server_takes_both_kv_addresses_with_a_port_or_neither(
    sgl, registered, prefill, decode, match
):
    stated = dict(zip(sgl.kv.ADDRESSES.values(), (prefill, decode), strict=True))
    _serve(sgl, PD | stated, {})
    if match is None:
        _publish(registered)
    else:
        with pytest.raises(ValueError, match=match):
            _publish(registered)


def test_general_hands_sglang_the_stand_ins(sgl, registered):
    scheduler = "sglang.srt.managers.scheduler.Scheduler."
    assert registered[scheduler + "on_idle"] == (plugin._on_idle_pd, "around")
    assert registered[scheduler + "ingest_requests"] == (plugin._ingest, "around")
    get_kv_class, kind = registered["sglang.srt.disaggregation.utils.get_kv_class"]
    assert kind == "around"
    Class = sys.modules["sglang.srt.disaggregation.utils"].KVClassType
    got = {c.name: get_kv_class(lambda *a: a, "mooncake", c) for c in Class}
    assert got == {
        "KVARGS": ("mooncake", Class.KVARGS),
        "MANAGER": sgl.kv.Manager,
        "SENDER": sgl.kv.Sender,
        "RECEIVER": sgl.kv.Receiver,
        "BOOTSTRAP_SERVER": sgl.kv.BootstrapServer,
    }
    # What the router reads as it registers a server asks no scheduler.
    control = "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin."
    state, kind = registered[control + "get_internal_state"]
    assert kind == "replace" and asyncio.run(state(None)) == []
    assert sgl.health == [False]


def test_an_idle_pass_does_not_call_the_idle_sleeper(registered):
    slept = []
    scheduler = NS(idle_sleeper=NS(maybe_sleep=lambda: slept.append(True)))
    target = "sglang.srt.managers.scheduler.Scheduler.maybe_sleep_on_idle"
    sleep, kind = registered[target]
    assert (kind, sleep(scheduler), slept) == ("replace", None, [])


def test_each_server_takes_the_lps_of_its_side(sgl):
    ports = NS(
        scheduler_input_ipc_name="request",
        detokenizer_ipc_name="output",
        tokenizer_ipc_name="reply",
    )
    sgl.run["prefill_data_parallel_size"] = 2
    sgl.parallel.dp_size, sgl.parallel.dp_rank = 2, 1
    names = [
        wiring(sgl.run, ports)[0].name
        for wiring in (plugin._scheduler, plugin._detokenizer, plugin._controller)
    ]
    assert names == ["scheduler-dp1-P", "detokenizer-P", "controller-P"]


@pytest.mark.parametrize(
    "mode, loads", [("prefill", {}), ("decode", {"ipc://load": "load#dp1"})]
)
def test_only_a_decode_rank_names_its_load_channel(sgl, monkeypatch, mode, loads):
    snapshot = NS(_zmq_addr_for=lambda port_args: "ipc://load")
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.load_snapshot", snapshot)
    _serve(sgl, LOADS, {"disaggregation_mode": mode, "dp_size": 2})
    sgl.parallel.dp_rank = 1
    ports = NS(
        scheduler_input_ipc_name="request",
        detokenizer_ipc_name="output",
        tokenizer_ipc_name="reply",
    )
    _, endpoints = plugin._scheduler(sgl.run, ports)
    kinds = {name: f"{name}#dp1" for name in ("request", "output", "reply")}
    assert endpoints == kinds | loads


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
    # A token on its way to the client sends no request to prefill.
    request = "router->frontend-P:http"
    assert table.reacts("traffic->router:http", request)
    assert not table.reacts("frontend-D->router:stream", request)


@pytest.mark.parametrize("method", ["total_requests", "total_tokens"])
def test_only_the_decode_ranks_have_load_channels(method):
    widths = dict.fromkeys(topology.DP_WIDTHS.values(), 2)
    base = topology.channel_table(RUN | widths)
    table = topology.channel_table(RUN | widths | {"load_balance_method": method})
    names, others = (
        {c.name for lp in t.registry for c in t.channels_from(lp)}
        for t in (table, base)
    )
    loads = {f"scheduler-dp{r}-D->controller-D:load#dp{r}" for r in (0, 1)}
    assert names == others | loads
    assert {name for name in names if table.quiet(name)} == loads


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


@pytest.mark.parametrize("page, pages", [(1, 101), (8, 13)])
# K and V of 36 layers, 8 heads of 128 two-byte values a token; under MLA one
# buffer a layer, a latent of 256 and a rope of 32.
@pytest.mark.parametrize("mla, buffers, token", [(False, 72, 2048), (True, 36, 576)])
def test_the_pool_states_the_page_bytes_and_heads_of_its_config(
    runner, monkeypatch, page, pages, mla, buffers, token  # noqa: F811 - the fixture
):
    schedule = NS(page_size=page)
    monkeypatch.setattr(runner, "get_schedule", lambda: schedule, raising=False)
    single = NS(world_size=1, cpu_group=None)
    parallel = NS(dp_size=1, dp_rank=None, tp_size=1, tp_rank=0, world_group=single)
    monkeypatch.setattr(runner, "get_parallel", lambda: parallel)
    r = runner.Runner()
    r.server_args = server_args()
    r.run = {"machine": MACHINE, "memory_readings": [HELD]}
    r.machine = runner.MachineSpec.from_mapping(MACHINE)
    r.model, r.kv_cache_dtype = nn.Linear(8, 8, device="meta"), torch.bfloat16
    r.model_config = NS(
        context_len=64, head_dim=128, get_num_kv_heads=lambda tp_size: 8 // tp_size
    )
    r.use_mla_backend = mla
    if mla:
        r.model_config.kv_lora_rank, r.model_config.qk_rope_head_dim = 256, 32
    r.layer_info = NS(end_layer=36)
    config = NS(max_total_num_tokens=100, max_running_requests=4)
    pools = mock.Mock(_resolve_memory_pool_config=lambda before: config)
    r.kv_cache_configurator = pools
    r.init_kv_cache_configurator = r.init_ngram_embedding_manager = lambda *a: None
    r.alloc_memory_pool()
    pointers, lens, page_bytes = r.token_to_kv_pool.get_contiguous_buf_infos()
    assert r.token_to_kv_pool.head_num == 8
    assert page_bytes == [page * token] * buffers and len(pointers) == buffers
    assert lens == [pages * page * token] * buffers
    built = pools._build_token_to_kv_pool_allocator
    assert r.token_to_kv_pool_allocator is built.return_value
    assert built.call_args.kwargs["token_to_kv_pool"] is r.token_to_kv_pool
