# SPDX-License-Identifier: MIT
"""Real-clock reads in ATOM's core: each one takes the LP clock or is listed by site."""

import asyncio
import importlib
import logging
import os
import time
from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry

import atom
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import ModelCard
from atom.entrypoints.openai.request_timing import (
    RequestTimingMiddleware,
    record_nonstream_first_token,
)
from atom.entrypoints.openai.serving_responses import (
    CodexToolContext,
    ResponsesRequest,
    ResponseStreamEmitter,
    build_responses_response,
)
from atom.entrypoints.openai.streaming_dispatch import StreamDeliveryTiming
from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
from atom.metrics.exporter import AtomMetricsExporter
from atom.metrics.scheduler import SchedulerMetrics
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.scheduler import PrefillScheduler, Scheduler
from compass.core import runtime as clock
from tests.compass.clock_source import (
    ALLOW_SITES,
    CORE_ROOTS,
    ClockSourceLint,
)

REPO = os.path.dirname(os.path.dirname(atom.__file__))


def _core_reads():
    lint = ClockSourceLint()
    for root in CORE_ROOTS:
        for path in lint.modules(os.path.join(REPO, root)):
            with open(path, encoding="utf-8") as handle:
                yield from lint.scan_source(handle.read(), path)


def _seeded(module, tmp_path, seed):
    with open(os.path.join(REPO, module), encoding="utf-8") as handle:
        source = handle.read() + seed
    target = tmp_path / module
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    return target, len(source.splitlines())


class _Runtime:
    def __init__(self, t):
        self.t = t

    def read_clock(self):
        return self.t


def _no_real_read():
    raise AssertionError("a simulated run read the machine clock")


@pytest.fixture
def lp_clock():
    runtime = _Runtime(7.25)
    clock.install(runtime)
    yield runtime
    clock.install(None)


class TestTheCoreGate:
    @pytest.mark.parametrize("root", CORE_ROOTS)
    def test_no_unlisted_real_read_is_left(self, root):
        """The set of reads still waiting for substitution is empty."""
        code, report = ClockSourceLint().check(os.path.join(REPO, root))
        assert code == 0, report

    def test_the_roots_are_every_package_but_the_excluded_ones(self):
        assert "atom/kv_transfer" in CORE_ROOTS and "atom/config.py" in CORE_ROOTS
        assert not {"compass", "atom/diffusion", "atom/plugin"} & set(CORE_ROOTS)

    @pytest.mark.parametrize(
        "module",
        [
            "atom/model_engine/model_runner.py",
            "atom/kv_transfer/offload/dense/connector.py",
        ],
    )
    def test_a_seeded_read_fails(self, module, tmp_path):
        """`model_runner.py` keeps `time.time` reads in other defs; a new def is not one of them."""
        target, line = _seeded(
            module, tmp_path, "\n\ndef _seeded():\n    return time.time()\n"
        )
        code, report = ClockSourceLint().check(str(tmp_path))
        assert code == 1
        assert report.splitlines()[:2] == [
            "clock-source lint: 1 real-clock read(s) on the simulated path:",
            f"  {target}:{line}  time.time  in _seeded",
        ]

    def test_a_read_in_a_listed_module_is_not_a_real_one(self, tmp_path, monkeypatch):
        """`scheduler.py`'s `time` is listed, so a new `time.time()` there reads the LP clock."""
        monkeypatch.syspath_prepend(str(tmp_path))
        _seeded(
            "atom/model_engine/scheduler.py",
            tmp_path,
            "\n\ndef _seeded():\n    return time.time()\n",
        )
        code, report = ClockSourceLint().check(str(tmp_path))
        assert code == 0, report

    def test_a_new_read_beside_a_kept_one_fails(self, tmp_path):
        """Same file, def and call as a kept site: the count is what tells them apart."""
        target, line = _seeded(
            "atom/model_engine/engine_core.py",
            tmp_path,
            "\n\ndef _process_engine_step():\n    return time.perf_counter()\n",
        )
        code, report = ClockSourceLint().check(str(tmp_path))
        assert code == 1
        assert f"  {target}:{line}  time.perf_counter  in _process_engine_step" in (
            report.splitlines()
        )

    def test_every_entry_is_a_kept_class_with_a_reason(self):
        for site, (kind, why, count) in ALLOW_SITES.items():
            assert kind in ("K8", "K9"), site
            assert why.strip() and count > 0, site

    def test_every_entry_keeps_a_read_at_the_tip(self):
        """An entry whose read moved or went away excuses nothing and still reads as a decision."""
        reads = list(_core_reads())
        for site in ALLOW_SITES:
            one = ClockSourceLint(sites={site: ("", "", 0)})
            assert any(one.site(read) is not None for read in reads), site


class TestASubstitutedReadTakesTheLpClock:
    def test_the_metrics_refresh_stamp(self, lp_clock):
        exporter = AtomMetricsExporter()
        exporter.update({})
        assert exporter.read()[2] == lp_clock.t

    def test_the_model_card_stamp(self, lp_clock):
        assert ModelCard(id="m").created == int(lp_clock.t)

    def test_the_request_ttft(self, lp_clock):
        """The middleware's start stamp and the first output's."""
        seen = []

        async def app(scope, receive, send):
            lp_clock.t = 9.75
            record_nonstream_first_token()

        middleware = RequestTimingMiddleware(app, lambda s, streaming: seen.append(s))
        scope = {"type": "http", "method": "POST", "path": "/v1/completions"}
        asyncio.run(middleware(scope, None, None))
        assert seen == [2.5]

    def test_the_responses_endpoint_created_at(self, lp_clock, monkeypatch):
        async def nonstream(generator, raw_request, request_id):
            return {"text": "hi", "num_tokens_input": 1, "num_tokens_output": 1}

        for name, value in {
            "engine": SimpleNamespace(
                config=SimpleNamespace(generation_config=None, max_model_len=4096),
                io_processor=SimpleNamespace(encode_prompt=lambda prompt: [1]),
            ),
            "tokenizer": SimpleNamespace(encode=lambda text: [1]),
            "apply_chat_template": lambda *args, **kwargs: "prompt",
            "generate_async": lambda *args, **kwargs: None,
            "_run_nonstream_with_disconnect": nonstream,
            "read_whole_blocks": lambda *args, **kwargs: [],
            "build_responses_response": lambda **kwargs: kwargs["created_at"],
        }.items():
            monkeypatch.setattr(api_server, name, value)

        class Request:
            async def json(self):
                return {"input": "hi"}

        assert asyncio.run(api_server.responses_create(Request())) == 7

    def test_the_responses_default_created_at(self, lp_clock):
        response = build_responses_response(
            "r", "m", [], context=CodexToolContext(), request=ResponsesRequest()
        )
        assert response["created_at"] == ResponseStreamEmitter("r", "m").created_at == 7

    def test_the_stream_delivery_intervals(self, lp_clock):
        """The interval's end, and the next interval's start after the observer ran."""
        seen = []
        timing = StreamDeliveryTiming()
        for t in (7.25, 7.5, 8.0):
            lp_clock.t = t
            timing.record(1, lambda interval, n: seen.append(interval))
        assert seen == [0.25, 0.5]

    def test_the_scheduler_metrics_stamps(self, lp_clock):
        """Receipt, the KV wait's start and end, the first forward and its label."""
        registry = CollectorRegistry()
        metrics = SchedulerMetrics(registry=registry, request_context_enabled=True)
        seq = SimpleNamespace(id=1, kv_transfer_params={"do_remote_prefill": True})
        SchedulerMetrics.enqueue(seq)
        metrics.start_kv_wait(seq)
        lp_clock.t = 8.0
        metrics.finish_kv_wait(1, succeeded=True)
        lp_clock.t = 9.0
        batch = SimpleNamespace(
            is_dummy_run=False,
            req_ids=[1],
            total_seqs_num_prefill=0,
            total_seqs_num_decode=1,
            context_lens=[5],
        )
        metrics.record_forward(batch, {1: seq})
        labels = {"dp_rank": "0", "engine_role": "default"}
        request = {**labels, "request_id": "1", "sequence_id": "1", "started_at": "9.0"}
        sample = registry.get_sample_value
        assert sample("atom:pd_kv_transfer_seconds_sum", labels) == 0.75
        assert sample("atom:request_queue_time_seconds_sum", labels) == 1.75
        assert sample("atom:decode_request_context_tokens", request) == 5

    @pytest.mark.parametrize("scheduler", [Scheduler, PrefillScheduler])
    def test_the_throughput_window(self, lp_clock, scheduler, caplog):
        """Its start, the scheduler's check that it is due, and its close."""
        stats = EngineStats(enable_log_stats=True, throughput_log_interval_s=10.0)
        counted = []
        owner = SimpleNamespace(
            engine_stats=stats,
            get_request_counts=lambda: counted.append(lp_clock.t) or (0, 0),
            _kv_usage=lambda: None,
            _dynamic_chunking_counts={},
        )
        lp_clock.t = 17.0
        scheduler._record_throughput(owner, 100)
        lp_clock.t = 17.25
        with caplog.at_level(logging.INFO, logger="atom"):
            scheduler._record_throughput(owner, 0)
        assert counted == [17.25]
        assert "Avg prompt throughput: 10.0 tokens/s" in caplog.text

    def test_the_offload_save_progress_stamps(self, lp_clock):
        """A save's progress stamps, and the abandon window read off them."""
        sched = object.__new__(ChunkedOffloadSchedulerBase)
        sched.save_abandon_timeout_s = lambda: 5.0
        seq = SimpleNamespace(id=7)
        sched._note_save_dispatch("7", seq, 16)
        lp_clock.t = 12.0
        assert not sched._save_retries_expired("7", seq)
        sched._save_stored("7", seq)
        lp_clock.t = 16.75
        assert not sched._save_retries_expired("7", seq)
        lp_clock.t = 17.0
        assert sched._save_retries_expired("7", seq)

    def test_the_real_clock_is_never_called(self, lp_clock):
        assert clock.now(_no_real_read) == lp_clock.t

    def test_a_real_run_reads_the_clock_it_passed(self):
        assert clock.now(lambda: 3.5) == 3.5


#: The modules whose `time` the clock hooks rebind to the time shim: every clock
#: read in them takes the LP clock.
ON_THE_TIME_SHIM = (
    "atom.distributed.kv_events",
    "atom.entrypoints.grpc.server",
    "atom.entrypoints.grpc.session",
    "atom.entrypoints.openai.api_server",
    "atom.entrypoints.openai.protocol",
    "atom.entrypoints.openai.request_timing",
    "atom.entrypoints.openai.serving_chat",
    "atom.entrypoints.openai.serving_completion",
    "atom.entrypoints.openai.serving_responses",
    "atom.entrypoints.openai.streaming_dispatch",
    "atom.kv_transfer.offload.mp.lookup",
    "atom.kv_transfer.offload.mp.native_state_worker",
    "atom.kv_transfer.offload.mp.scheduler",
    "atom.kv_transfer.offload.mp.transfer",
    "atom.metrics.exporter",
    "atom.metrics.scheduler",
    "atom.model_engine.engine_stats",
    "atom.model_engine.llm_engine",
    "atom.model_engine.pp_engine_core",
    "atom.model_engine.scheduler",
)
#: Modules whose `from time import monotonic` the clock hooks rebind to the
#: shim's `read_monotonic`.
ON_READ_MONOTONIC = (
    "atom.model_engine.block_manager",
    "atom.model_engine.block_pool",
    "atom.model_engine.page_unit_checkpoint",
)


@pytest.mark.parametrize("module", ON_THE_TIME_SHIM)
class TestTheTimeShim:
    def test_each_clock_read_takes_the_lp_clock(self, module, lp_clock):
        shim = importlib.import_module(module).time
        assert (shim.time(), shim.monotonic(), shim.perf_counter()) == (7.25,) * 3

    def test_with_no_runtime_each_name_is_the_standard_librarys(self, module):
        shim = importlib.import_module(module).time
        for name in ("time", "monotonic", "perf_counter", "sleep", "strftime"):
            assert getattr(shim, name) is getattr(time, name), name

    def test_sleep_is_never_swapped(self, module, lp_clock):
        assert importlib.import_module(module).time.sleep is time.sleep

    def test_the_ns_reads_take_the_lp_clock_and_cpu_time_stays_real(
        self, module, lp_clock
    ):
        shim = importlib.import_module(module).time
        reads = (shim.time_ns(), shim.monotonic_ns(), shim.perf_counter_ns())
        assert reads == (7_250_000_000,) * 3
        assert shim.process_time is time.process_time


@pytest.mark.parametrize("module", ON_READ_MONOTONIC)
class TestTheFromImportForm:
    def test_monotonic_takes_the_lp_clock(self, module, lp_clock):
        assert importlib.import_module(module).monotonic() == 7.25

    def test_with_no_runtime_it_calls_time_monotonic(self, module, monkeypatch):
        monkeypatch.setattr(time, "monotonic", lambda: 3.5)
        assert importlib.import_module(module).monotonic() == 3.5


def test_a_patched_shim_name_patches_time_and_its_undo_restores_the_lp_read(
    monkeypatch,
):
    """Tests patch `<module>.time.monotonic` as they did when it was `time`."""
    from atom.model_engine import scheduler

    monkeypatch.setattr(scheduler.time, "monotonic", lambda: 1.5)
    assert time.monotonic() == 1.5
    monkeypatch.undo()
    clock.install(_Runtime(7.25))
    try:
        assert scheduler.time.monotonic() == 7.25
    finally:
        clock.install(None)
