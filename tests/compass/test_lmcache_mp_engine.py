# SPDX-License-Identifier: MIT
"""The engine side of `lmcache_mp` on a simulated run, against LP `lmcache`.

The CPU tests build ATOM's scheduler half the way an engine process does,
inside `compass_run.engine`, and drive it on the step loop against the
stand-in server, started in a process of its own as the frontend starts it,
and an authority served here. Each reply is checked against the step that
reports it, from times derived by hand from the station laws.

The last test starts a whole simulated run, as `test_vertical_slice` does, and
needs a driver and `ATOM_COMPASS_SLICE_MODEL`.
"""

import dataclasses
import json
import logging
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import test_vertical_slice
import torch
from test_lmcache_lp import (
    BANDWIDTH,
    BLOCK_BYTES,
    CHUNK,
    IPC,
    LATENCY_S,
    LOOKUP_S,
    OFFLOAD,
    REQUEST_S,
    TOKENS,
    _bound_port,
    _config,
    _run,
    lmcache_port,  # noqa: F401  the lmcache_port fixture
)
from test_pd_planned_block import publish
from test_vertical_slice import (
    CONSTANT,
    MODEL,
    NEEDS_A_RUN,
    TREE,
    WALL_S,
    Traffic,
    _run_file,
)

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadOperationId,
    SaveOperationId,
)
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    NativeStateTransfer,
    SaveSpec,
)
from atom.kv_transfer.offload.mp import native_state_worker, transfer
from atom.model_engine.engine_core import EngineCore
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.utils import envs, forward_context
from atom.utils.distributed import utils as dist_utils
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.clock_transport import connect, serve
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import WRITE_REQ_KEY, SimulatedKVConnector
from compass.engines.atom.kv.lmcache_mp import LMCacheMPShell
from compass.engines.atom.runner.overrides import NonAllocatingRunner, RunnerRefusal
from compass.tools.drive.gpu import smi_gpus
from tests.compass.held_ports import held_ports

STEP = 0.01  # the step loop's clock calls, one per step
#: A rank's recurrent-state image: its copy over the chunks moves a reply by
#: more than a step, so a server that prices it at 0 answers a step early.
IMAGE = 2**22
CHUNKS = len(TOKENS) // CHUNK
COMPASS = {"kv_connector": "compass", "kv_role": "kv_producer"}


@pytest.fixture
def factory(monkeypatch):
    """The connector factory's `lmcache_mp` and `multi` entries, as they were,
    after the test."""
    registry = KVConnectorFactory._registry
    for name in ("lmcache_mp", "multi"):
        monkeypatch.setitem(registry, name, registry[name])


def _kv(port) -> dict:
    """The connector's config, its chunk size the one LP lmcache runs at."""
    extra = {"lmcache.mp.host": "tcp://127.0.0.1", "lmcache.mp.port": int(port)}
    extra["lmcache.chunk_size"] = CHUNK
    return {**OFFLOAD, "kv_connector_extra_config": extra}


class Engine:
    """An engine process's scheduler half on the step loop, against LP lmcache
    and an authority served here; every other LP idles. With `pd`, the engine
    is the prefill side of a prefill-decode run, its connector a `multi` of
    `compass` and `lmcache_mp`. `blocks` is the block manager the shell binds,
    and `image` the state image its runner published beside a chunk's block.
    The first `busy` other LPs, the frontend first, hold the clock instead."""

    def __init__(
        self,
        tmp_path,
        monkeypatch,
        tp=1,
        pd=False,
        blocks=None,
        image=0,
        busy=0,
        **entry,
    ) -> None:
        monkeypatch.setattr(clock, "_installed", None)
        monkeypatch.setattr(dist_utils, "LP_OF_RANK", None)
        self.run = run = _run(tmp_path, **entry)
        if pd:
            run |= {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10}
            run["kv_link"] = "inter_node"
        table = compass_run.channel_table(run)
        self.served = serve(compass_run._RecordingAuthority(run), "tcp://127.0.0.1:0")
        run["clock_endpoint"] = self.served.endpoint
        (tmp_path / "run.json").write_text(json.dumps(run))
        monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
        started, real = [], subprocess.Popen
        monkeypatch.setattr(
            compass_run.subprocess,
            "Popen",
            lambda *a, **k: started.append((a, real(*a, **k))) or started[-1][1],
        )
        kv = _kv(0)  # the port the server binds, set once it has bound one
        # Each engine's plan, as its runner publishes it; a chunk is one block.
        engines = ["engine"]
        if pd:
            write = {WRITE_REQ_KEY: f"inproc://kv-write-req-{os.getpid()}"}
            kv = {"kv_connector": "multi", "connectors": [COMPASS | write, kv]}
            engines = ["engine-P", "engine-D"]
        for engine in engines:
            publish(run["out_dir"], engine, BLOCK_BYTES, image=image)
        self.chunk_bytes = BLOCK_BYTES
        self.config = _config(kv, tensor_parallel_size=tp, kv_cache_block_size=CHUNK)
        compass_run._launch_lmcache(self.config, run, compass_run._pd_side(self.config))
        (argv, *_), self.proc = started[0]
        assert argv[-1] == str(CHUNK)  # LP lmcache reads the rest from the plan
        lm = kv["connectors"][-1] if pd else kv
        lm["kv_connector_extra_config"]["lmcache.mp.port"] = _bound_port(self.proc)
        me = "engine-P" if pd else "engine"
        self.idle = [
            connect(lp, self.served.endpoint)
            for lp in table.registry.ids()
            if lp.name not in (me, "lmcache")
        ]
        for conn in self.idle[busy:]:
            conn.send(("NER", math.inf, [], math.inf))
        with compass_run.engine(self.config):
            self.shell = KVConnectorFactory.create_connector(self.config, "scheduler")
            self.shell.bind_block_manager(
                blocks or SimpleNamespace(paged_state_checkpoints=None)
            )
        self.rt = clock.installed()
        subs = getattr(self.shell, "_connectors", [self.shell])
        [self.lm] = [s for s in subs if isinstance(s, LMCacheMPShell)]
        # What the shell hands ATOM's scheduler half at each step, when anything,
        # and the native-state store completions apart.
        self.reported, self.native = [], []
        impl = self.lm._inner._impl
        real = impl.process_completions

        def spy(output):
            done = [*output.finished_saving, *output.finished_loading]
            if done or output.failed_loading:
                self.reported.append((self.rt.now, done, list(output.failed_loading)))
            self.native += [
                (self.rt.now, c.operation_id, c.succeeded)
                for c in output.connector_completions
                if c.channel == native_state_worker.NATIVE_STATE_MP_STORE_CHANNEL
            ]
            return real(output)

        monkeypatch.setattr(impl, "process_completions", spy)

    def build(self, *requests) -> None:
        meta = LMCacheOffloadMetadata()
        for request in requests:
            meta.add_request(request)
        self.lm._inner._impl.build_connector_meta = lambda: meta
        self.lm.build_connector_meta()

    def step(self) -> KVConnectorOutput:
        self.rt.advance_to(self.rt.now + STEP)
        return self.shell.process_completions(KVConnectorOutput())

    def finish(self) -> list:
        """Idle to the run's end; LP lmcache's refusals."""
        try:
            while self.rt.in_run:
                self.rt.next_event(math.inf)
            assert self.proc.wait(120) == 0
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.served.close()
        return json.loads(Path(self.run["out_dir"], "lp-lmcache.json").read_text())


def _save(req, generation=0):
    return LMCacheReqMeta(
        req,
        list(TOKENS),
        list(range(len(TOKENS) // CHUNK + 1)),
        save_spec=SaveSpec(skip_leading_tokens=0),
        save_operation=SaveOperationId(req, generation),
    )


def _at_step(t: float) -> float:
    """The first step at or after `t`."""
    return math.ceil(t / STEP - 1e-9) * STEP


def test_each_reply_is_reported_one_step_after_the_step_that_takes_it(
    tmp_path, monkeypatch, factory
):
    engine = Engine(tmp_path, monkeypatch)
    shell, rt = engine.shell, engine.rt
    assert isinstance(shell, LMCacheMPShell)
    # lmcache's chunk-size request went unstamped while the engine was built.
    assert shell._inner._impl.chunk_size == CHUNK
    copy = LATENCY_S + CHUNKS * engine.chunk_bytes / BANDWIDTH

    engine.build(_save("r0"))  # at 0
    stored = IPC + copy + IPC
    busy = []
    while rt.now < stored + 3 * STEP:
        engine.step()
        busy.append((rt.now, shell.has_pending_work()))
    # The engine keeps stepping from the send to the step that reports the
    # reply, though ATOM's scheduler half was handed no save to wait for.
    reported = _at_step(stored) + STEP
    assert [t for t, b in busy if b] == [t for t, _ in busy if t < reported - 1e-9]
    # A blocking lookup: LOOKUP, then QUERY_PREFETCH_STATUS, each a round trip
    # the step loop idles through.
    asked = rt.now
    assert shell._inner._impl._lookup_client.lookup(list(TOKENS), "r1") == 4 * CHUNK
    looked = asked + 2 * IPC + LOOKUP_S[0] + LOOKUP_S[1] * CHUNKS
    assert rt.now == pytest.approx(looked + 2 * IPC + REQUEST_S)
    # The same lookup sent ahead and consumed at once: its poll loop idles.
    client, asked = shell._inner._impl._lookup_client, rt.now
    assert client.submit(list(TOKENS), "r2")
    assert client.lookup(list(TOKENS), "r2") == 4 * CHUNK
    looked = asked + 2 * IPC + LOOKUP_S[0] + LOOKUP_S[1] * CHUNKS
    assert rt.now == pytest.approx(looked + 2 * IPC + REQUEST_S)
    load = LMCacheReqMeta(
        "r1",
        list(TOKENS),
        list(range(CHUNKS + 1)),
        load_spec=LoadSpec(0, CHUNKS * CHUNK, can_load=True),
        load_operation=LoadOperationId("r1", 0),
    )
    sent = rt.now
    engine.build(load)
    loaded = sent + IPC + copy + IPC
    while rt.now < loaded + 3 * STEP:
        engine.step()
    assert engine.finish() == {"refusals": []}

    print(f"\nstore reply at {stored!r}, retrieve reply at {loaded!r}")
    for row in engine.reported:
        print("reported", row)
    # Each is taken at the first step at or after its arrival, and reported at
    # the step after that one, as the engine's aggregation answers.
    assert engine.reported == [
        (pytest.approx(_at_step(stored) + STEP), [SaveOperationId("r0", 0)], []),
        (
            pytest.approx(sent + _at_step(loaded - sent) + STEP),
            [LoadOperationId("r1", 0)],
            [],
        ),
    ]


#: A block manager keeping PAGE checkpoints: ATOM's selector picks the
#: native-state scheduler for it, and the shell native-state ranks.
NATIVE_BLOCKS = SimpleNamespace(
    hash_block_size=CHUNK,
    paged_state_checkpoints=SimpleNamespace(
        store=SimpleNamespace(
            spec=PagedStateCheckpointSpec(IMAGE, IMAGE, "native", IMAGE)
        )
    ),
)


@pytest.mark.parametrize("sent_ahead", [False, True])
@pytest.mark.parametrize("answered", [False, True])
def test_a_stop_in_a_lookup_ends_the_step_with_the_reply_it_released(
    tmp_path, monkeypatch, factory, sent_ahead, answered
):
    engine = Engine(tmp_path, monkeypatch, busy=1, lookup_s=[0.0, 0.0])
    tier, rt, frontend = engine.shell._inner._impl, engine.rt, engine.idle[0]
    copy = LATENCY_S + CHUNKS * engine.chunk_bytes / BANDWIDTH
    asked = _at_step(IPC + copy + IPC) + 3 * STEP  # past the store of the prefix
    # The frontend holds the clock from here to the stop. The lookup's last reply
    # arrives two round trips and the server's time after `asked`: it is on its
    # way under the later hold, and not yet sent under the other.
    hold = asked + (2 * IPC + REQUEST_S if answered else 0.0)
    frontend.send(("TAR", hold, [], math.inf))
    engine.build(_save("r0"))
    while rt.now < asked - STEP / 2:
        engine.step()

    def stop():  # as a stopped frontend ends every LP's run
        frontend.recv()
        until = time.monotonic() + 30
        while answered and ("lmcache->engine:lookup#dp0", 1) not in rt.unreleased:
            assert time.monotonic() < until, "the server never sent its last reply"
            time.sleep(0.01)
        time.sleep(0.5)
        stopped.append(time.monotonic())
        frontend.send(("TAR", math.inf, [], math.inf))

    hits, stopped = [], []

    def schedule():
        seq = SimpleNamespace(
            id="r1",
            token_ids=TOKENS,
            num_prompt_tokens=len(TOKENS),
            num_cached_tokens=0,
        )
        hits.append(tier._fresh_tier_lookup(seq, "r1"))
        return MagicMock(req_ids=["r1"], connector_meta_output=None), {"r1": seq}

    said = {"refused_commands": [], "priced_steps": {}, "predicted_memory": {}}

    def call_func(name, *args, wait_out=False):
        assert name != "forward", f"a forward after the stop, on {hits}"
        return said[name]

    core = MagicMock(kv_transfer_enabled=False, step_hooks=[], pp_size=1)
    core.runner_mgr = SimpleNamespace(call_func=call_func)
    core.scheduler = MagicMock(schedule=schedule, engine_stats=None, kv_connector=None)
    with compass_run.engine_loop(core):
        if sent_ahead:
            assert tier._lookup_client.submit(list(TOKENS), "r1")
        threading.Thread(target=stop, daemon=True).start()
        EngineCore._process_engine_step_inner(core)
    # `CoreManager.close` kills an engine that takes longer.
    assert time.monotonic() - stopped[0] < envs.ATOM_SHUTDOWN_TIMEOUT_S
    assert [hit or 0 for hit in hits] == [CHUNKS * CHUNK if answered else 0]
    core.scheduler.metrics.record_forward.assert_not_called()
    record = Path(engine.run["out_dir"], compass_run.LP_FILE.format("engine"))
    hand_in = json.loads(record.read_text())
    assert hand_in["refusals"] == [] and compass_run.ENDED_MID_STEP in hand_in
    assert engine.finish() == {"refusals": []}


@pytest.mark.parametrize(
    "sent_ahead, thread",
    [(False, False), (True, False), (True, True)],
    ids=["asked-in-turn", "sent-ahead", "lookup-thread"],
)
def test_a_lookup_after_a_swallowed_clock_error_ends_with_that_error(
    tmp_path, monkeypatch, factory, sent_ahead, thread
):
    monkeypatch.setenv("OFFLOAD_MP_LOOKUP_THREAD", str(int(thread)))
    # The frontend holds the clock at 0, so only the close ends the first wait.
    engine = Engine(tmp_path, monkeypatch, busy=1, lookup_thread=thread)
    tier, rt, closed = engine.shell._inner._impl, engine.rt, []
    client = tier._lookup_client

    def close():
        closed.append(time.monotonic())
        engine.served.close()

    def hung(*_):  # not an `Exception`, which the lookup would swallow
        pytest.fail("a lookup still waits after its 20 s bound")

    closer = threading.Timer(0.5, close)
    previous = signal.signal(signal.SIGALRM, hung)
    signal.setitimer(signal.ITIMER_REAL, 20, 10)
    try:
        for sid in ("r1", "r2"):
            if thread:
                assert client.offer(sid, lambda: list(TOKENS))
            else:
                assert not sent_ahead or client.submit(list(TOKENS), sid)
        rt.advance_to(rt.now)  # its clock call makes the thread's pass
        assert client.driver_stats["sent"] == 2 * thread
        closer.start()
        lost = []
        for sid in ("r1", "r2"):
            seq = SimpleNamespace(
                id=sid,
                token_ids=TOKENS,
                num_prompt_tokens=len(TOKENS),
                num_cached_tokens=0,
            )
            assert tier._fresh_tier_lookup(seq, sid) is None
            lost.append(rt._lost)
        assert time.monotonic() - closed[0] < 1
        with pytest.raises(type(lost[0])) as raised:
            clock.idle(lambda: math.inf)
        assert raised.value is lost[0] is lost[1]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        engine.proc.kill()
        closer.join()


def test_a_native_state_rank_saves_on_its_channel_and_loads_with_its_restore(
    tmp_path, monkeypatch, factory, caplog
):
    caplog.set_level(logging.INFO, logger="compass")
    engine = Engine(tmp_path, monkeypatch, blocks=NATIVE_BLOCKS, image=IMAGE)
    shell, rt = engine.shell, engine.rt
    [rank] = shell._ranks
    assert isinstance(rank, native_state_worker.NativeStateLMCacheMPConnector)
    # One object group: each chunk's object carries the image too.
    copy = LATENCY_S + CHUNKS * (engine.chunk_bytes + IMAGE) / BANDWIDTH
    # A checkpoint image ends a chunk: its unit rides the last chunk's groups.
    tokens, end = list(TOKENS[: CHUNKS * CHUNK]), CHUNKS * CHUNK
    image = NativeStateTransfer(unit_ids=(CHUNKS,), boundary_tokens=end, prefix_hash=0)

    engine.build(
        LMCacheReqMeta(
            "r0",
            tokens,
            list(range(CHUNKS)),
            save_spec=SaveSpec(skip_leading_tokens=0),
            save_operation=SaveOperationId("r0", 0),
            native_state=image,
        )
    )  # at 0
    stored = IPC + copy + IPC
    while rt.now < stored + 3 * STEP:
        engine.step()
    assert shell._inner._impl._lookup_client.lookup(list(TOKENS), "r1") == end
    sent = rt.now
    engine.build(
        LMCacheReqMeta(
            "r1",
            tokens,
            list(range(CHUNKS)),
            load_spec=LoadSpec(0, end, can_load=True),
            load_operation=LoadOperationId("r1", 0),
            native_state=dataclasses.replace(image, destination_slot=0),
        )
    )
    loaded = sent + IPC + copy + IPC
    while rt.now < loaded + 3 * STEP:
        engine.step()
    assert engine.finish() == {"refusals": []}

    print(f"\nstore reply at {stored!r}, retrieve reply at {loaded!r}")
    print("native", engine.native, "\nreported", engine.reported)
    # The save on the native-state store channel, the load as loaded once
    # restored, each one step after the step that takes its reply.
    assert engine.native == [
        (pytest.approx(_at_step(stored) + STEP), SaveOperationId("r0", 0), True)
    ]
    assert engine.reported == [
        (
            pytest.approx(sent + _at_step(loaded - sent) + STEP),
            [LoadOperationId("r1", 0)],
            [],
        )
    ]
    # The shell's report names the native save it hands on.
    reports = [r.message for r in caplog.records if "reports at" in r.message]
    assert f"saved {[str(SaveOperationId('r0', 0))]}" in reports[0]


@pytest.mark.parametrize("tp, width", [(2, 1), (2, 2), (8, 1)])
def test_writer_ranks_store_on_one_channel_and_report_a_save_once_every_copy_ends(
    tmp_path, monkeypatch, factory, tp, width
):
    engine = Engine(tmp_path, monkeypatch, tp=tp, copy_width=width)
    rt = engine.rt
    copy = LATENCY_S + CHUNKS * engine.chunk_bytes / BANDWIDTH
    # Every TP rank writes its own shard, on its DP rank's one transfer channel.
    adapters = [(r._adapter.kind, r._adapter.worker_id) for r in engine.lm._ranks]
    assert adapters == [("transfer#dp0", k) for k in range(tp)]

    engine.build(_save("r0"))
    assert list(engine.lm._socks) == ["lmcache->engine:transfer#dp0"]
    # The copy servers take the ranks' stores `width` at a time.
    last = IPC + copy * math.ceil(tp / width) + IPC
    while rt.now < last + 3 * STEP:
        engine.step()
    assert engine.finish() == {"refusals": []}
    assert engine.reported == [
        (pytest.approx(_at_step(last) + STEP), [SaveOperationId("r0", 0)], [])
    ]


def test_a_multi_beside_the_prefill_connector_reports_its_writes_and_saves(
    tmp_path, monkeypatch, factory
):
    engine = Engine(tmp_path, monkeypatch, pd=True)
    rt = engine.rt
    assert rt.me == LpId("engine-P")
    [pd, _] = engine.shell._connectors
    copy = LATENCY_S + CHUNKS * engine.chunk_bytes / BANDWIDTH
    pd._due["w0"] = 0.0  # a write to decode, done at 0
    engine.build(_save("r0"))
    stored = IPC + copy + IPC
    sent = []
    while rt.now < stored + 3 * STEP:
        if (out := engine.step()).finished_sending:
            sent.append((rt.now, out.finished_sending))
    try:
        assert engine.finish() == {"refusals": []}
    finally:
        for sock in pd._socks.values():
            sock.raw.close(linger=0)
    # Both one call late: the write's end seen at the first step, the store's
    # reply taken at the first step at or after its arrival.
    assert sent == [(pytest.approx(2 * STEP), {"w0"})]
    assert engine.reported == [
        (pytest.approx(_at_step(stored) + STEP), [SaveOperationId("r0", 0)], [])
    ]


def test_a_released_reply_still_on_the_wire_is_waited_for(
    tmp_path, monkeypatch, factory
):
    engine = Engine(tmp_path, monkeypatch)
    rt = engine.rt
    copy = LATENCY_S + CHUNKS * engine.chunk_bytes / BANDWIDTH
    engine.build(_save("r0"))
    [(back, sock)] = engine.lm._socks.items()
    raw = sock.raw

    class OnTheWire:
        """The writer's socket, its released reply unread until it is polled."""

        polled, type = False, raw.type

        def get(self, option):
            if not self.polled and rt.released[back] - rt.arrived[back]:
                return 0
            return raw.get(option)

        def recv_multipart(self, flags=0, copy=True):
            return raw.recv_multipart(flags, copy)

        def poll(self, *args):
            self.polled = True
            return raw.poll(*args)

    sock.raw = OnTheWire()
    stored = IPC + copy + IPC
    while rt.now < stored + 3 * STEP:
        engine.step()
    assert engine.finish() == {"refusals": []}
    assert engine.reported == [
        (pytest.approx(_at_step(stored) + STEP), [SaveOperationId("r0", 0)], [])
    ]


def test_a_rank_dates_its_transfer_on_the_lp_clock(monkeypatch):
    monkeypatch.setattr(clock, "_installed", SimpleNamespace(read_clock=lambda: 7.0))
    assert transfer._PendingSave(None, None, 0, CHUNK).started_at == 7.0
    assert transfer._PendingLoad(None, None).started_at == 7.0
    assert native_state_worker._NativePending(None, None).started_at == 7.0


@pytest.mark.parametrize("url", ["grpc://h:5555", "grpc+unix:///tmp/lmcache.sock"])
def test_a_server_url_lmcache_reaches_over_grpc_is_refused_by_its_scheme(url):
    kv = {**OFFLOAD, "kv_connector_extra_config": {"lmcache.mp.server_urls": url}}
    with pytest.raises(ValueError, match=f"{re.escape(url)}.* over gRPC"):
        LMCacheMPShell(_config(kv))


@pytest.mark.parametrize(
    "kv",
    [OFFLOAD, {"kv_connector": "multi", "connectors": [COMPASS, OFFLOAD]}],
    ids=["lmcache_mp", "multi"],
)
def test_the_compass_runner_builds_lmcache_mp_as_a_worker_that_moves_nothing(
    kv, monkeypatch, factory
):
    built = []
    monkeypatch.setattr(
        forward_context,
        "set_kv_cache_data",
        lambda _, config, **k: built.append(
            KVConnectorFactory.create_connector(config, "worker")
        ),
    )
    runner = object.__new__(NonAllocatingRunner)
    runner.config = _config(kv)
    assert runner.allocate_kv_cache(100) is True
    [worker] = built
    halves = getattr(worker, "_connectors", [worker])
    assert [type(h) for h in halves] == [SimulatedKVConnector] * len(halves)
    assert worker.get_finished() in ((set(), set()), KVConnectorOutput())


def test_the_compass_runner_refuses_a_real_backend_beside_lmcache_mp(monkeypatch):
    monkeypatch.setattr(forward_context, "set_kv_cache_data", lambda *a, **k: None)
    runner = object.__new__(NonAllocatingRunner)
    multi = [{"kv_connector": "moriio", "kv_role": "kv_producer"}, OFFLOAD]
    runner.config = _config({"kv_connector": "multi", "connectors": multi})
    with pytest.raises(RunnerRefusal, match="kv_connector 'moriio' is a real"):
        runner.allocate_kv_cache(100)


# --- a whole run --------------------------------------------------------------

#: The machine the runs are priced on: an MI308X spec, which `on_cards` gives
#: the platform its memory readings are measured on.
MACHINE = TREE / "tests/compass/machines/mi308x-node2.json"
PROMPT = " ".join(f"word{k}" for k in range(200))  # a few lmcache chunks
#: The third client run's request comes this long after its start: the
#: eviction loop has emptied the server, and the session sweep has run.
LATE_S = 700.0
ATOM_ARGS = ["--model", MODEL, "--enforce-eager", "--max-model-len", "2048"]


class Delayed(Traffic):
    """The slice's traffic LP, sending `PROMPT` `after` seconds into its run,
    and scraping nothing."""

    def __init__(self, after, *args) -> None:
        super().__init__(*args)
        self.after = after

    def run(self) -> None:
        self.rt.start_run()
        until = self.rt.now + self.after
        while self.rt.now < until:
            self.rt.next_event(until)
        super().run()

    def _carry(self, method, path, body, tracestate, port) -> None:
        body = body and {**body, "prompt": PROMPT}
        super()._carry(method, path, body, tracestate, port)

    def _scrape(self) -> None:
        pass


def on_cards(gpu: str) -> dict:
    """`MACHINE` at the device, PTL state and stack `compass measure memory`
    reads on the GPUs `gpu` names, as rocm-smi numbers them."""
    from compass.cost.node import _device, _ptl, _stack

    gpus = tuple(int(g) for g in gpu.split(","))
    machine = json.loads(MACHINE.read_text())
    [(name, arch)] = {(card["name"], card["arch"]) for card in _device(gpus)}
    machine["device"] |= {"name": name, "arch": arch, "ptl": _ptl(gpus)}
    machine["device"]["software_pinned_to"] = _stack()
    return machine


def named_gpus() -> str:
    """The GPUs ``HIP_VISIBLE_DEVICES`` names, HIP's ordinals, as rocm-smi
    indexes them, which `compass measure memory --gpu` and `on_cards` take."""
    hip = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    return smi_gpus(tuple(int(k) for k in hip.split(",")))


def _machine(out: Path, gpu: str) -> Path:
    """`on_cards(gpu)` with a host link for the server's copies."""
    machine = on_cards(gpu)
    machine["interconnect"]["host_link"] = {
        "bandwidth_bytes_per_s": BANDWIDTH,
        "latency_s": LATENCY_S,
    }
    origins = machine["provenance"]["origins"]
    for field in ("bandwidth_bytes_per_s", "latency_s"):
        origins[f"interconnect.host_link.{field}"] = {"origin": "assumed"}
    (out / "machine.json").write_text(json.dumps(machine))
    return out / "machine.json"


@NEEDS_A_RUN
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="it measures memory on the GPUs HIP_VISIBLE_DEVICES names, which takes "
    "a driver",
)
def test_a_one_deployment_run_loads_a_stored_prefix_back(
    tmp_path, monkeypatch, lmcache_port  # noqa: F811
):
    """Three client runs of one prompt on a deployment that offloads to LP
    lmcache, its memory readings measured first on the GPU
    ``HIP_VISIBLE_DEVICES`` names: the first stores the prompt's chunks, the
    second loads them back, prefix caching being off, and the third, past the
    eviction loop and a session sweep, finds the server empty."""
    from compass.tools import cli

    monkeypatch.setattr(test_vertical_slice, "SCRAPE_S", math.inf)
    # The readings are keyed by the performance environment the server runs in.
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    gpu = named_gpus()
    machine = _machine(tmp_path, gpu)
    server_port = lmcache_port
    flags = ["--host", "127.0.0.1", "--port", str(server_port), "--chunk-size", "256"]
    flags += ["--l1-size-gb", "1", "--eviction-policy", "LRU"]
    flags += ["--eviction-trigger-watermark", "0"]  # every tick evicts
    extra = {"lmcache.mp.host": "tcp://127.0.0.1", "lmcache.mp.port": server_port}
    # And by the offload connector: the readings are taken offloading to a real
    # lmcache server beside the engine.
    monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache_mp")
    monkeypatch.setenv("ATOM_KV_OFFLOAD_EXTRA_CONFIG", json.dumps(extra))
    # Its HTTP server's own port too, or it takes lmcache's default, 8080.
    with held_ports(1) as [http_port]:
        beside = ["lmcache", "server", *flags, "--http-port", str(http_port)]
        cli.main(
            ["measure", "memory", "--gpu", gpu]
            + ["--beside", shlex.join(beside)]
            + ["--store", str(tmp_path / "store"), "--out", str(tmp_path / "measure")]
            + ["--", *ATOM_ARGS]
        )
    env = dict(
        os.environ,
        PYTHONPATH=str(TREE),
        OFFLOAD_MIN_LOAD_TOKENS="256",
        OFFLOAD_MIN_SAVE_TOKENS="256",
    )
    with held_ports(2) as (clock_port, port), open(tmp_path / "server.log", "w") as log:
        run_file = _run_file(
            tmp_path,
            clock_endpoint=f"tcp://127.0.0.1:{clock_port}",
            step_stub=CONSTANT,
            client_runs=3,
            bound_s=LATE_S + 60.0,
            machine=json.loads(machine.read_text()),
            lmcache={
                "server": flags,
                "lookup_s": list(LOOKUP_S),
                "request_s": REQUEST_S,
            },
        )
        server = subprocess.Popen(
            [sys.executable, "-m", "atom.entrypoints.openai.api_server", *ATOM_ARGS]
            + ["--host", "127.0.0.1", "--server-port", str(port)]
            + ["--no-enable_prefix_caching", "--compass-run", str(run_file)],
            cwd=TREE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        watchdog = threading.Timer(WALL_S, server.kill)
        watchdog.start()
        try:
            for after in (0.0, 0.0, LATE_S):
                run = json.loads(run_file.read_text())
                traffic = Delayed(after, run, port, server)
                traffic.run()
                assert traffic.events[-1][1] == "data: [DONE]"
            code = server.wait(timeout=120)
        finally:
            watchdog.cancel()
            if server.poll() is None:
                server.kill()
    text = (tmp_path / "server.log").read_text()
    assert code == 0, f"the server exited {code}:\n{text[-4000:]}"
    replies = re.findall(r"compass: lmcache_mp (\w+) of \S+:(\S+) (\w+): (.*)", text)
    reports = re.findall(r"compass: lmcache_mp reports at (.*)", text)
    print("", *(" ".join(r) for r in replies), *reports, sep="\n")
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    assert summary["coverage_report"] is False
    stores = [r for op, r, ok, _ in replies if op == "store" and ok == "succeeded"]
    loads = [(r, ok) for op, r, ok, _ in replies if op == "retrieve"]
    # The second request loads the first's stored prefix; the third finds the
    # server emptied by its eviction loop and loads nothing.
    assert len(set(stores)) >= 2 and len(loads) == 1 and loads[0][1] == "succeeded"
    [loaded] = [r for r in reports if "loaded []" not in r]
    assert "LoadOperationId" in loaded and loads[0][0] in loaded
    table = (tmp_path / compass_run.STEP_TABLE_FILE).read_text()
    ticks = {float(r.split()[2]) for r in table.splitlines()[1:] if r[:8] == "lmcache "}
    assert {1.0, 60.0, 660.0} <= ticks, "the eviction and session ticks ran"
