# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's clock modules: a real run's process entries leave every listed name
the standard library's or pyzmq's, the hooks a run installs rebind each one,
and the clock scan over ATOM's tree finds no read outside the lists."""

import asyncio
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import zmq
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from atom.observability import tracing
from compass.core import runtime, time_shim, zmq_shim
from compass.core.runfile import ENV
from compass.engines.atom.clock_modules import CLOCK_MODULES

ROOT = Path(__file__).resolve().parents[2]

#: What each listed name binds on a real run, and under a run's hooks.
REAL = {
    "time": time,
    "monotonic": time.monotonic,
    "perf_counter": time.perf_counter,
    "time_ns": time.time_ns,
    "zmq": zmq,
}
HOOKED = {
    "time": time_shim,
    "monotonic": time_shim.read_monotonic,
    "perf_counter": time_shim.read_perf_counter,
    "time_ns": time_shim.read_time_ns,
    "zmq": zmq_shim,
}

#: A real run's three process entries, then each listed name's binding.
REAL_RUN = f"""
import importlib, time, zmq
from compass.engines.atom import run
from compass.engines.atom.clock_modules import CLOCK_MODULES

run.frontend(None)
run.engine(None)
run.tokenizer(None, None)
real = {{"time": time, "monotonic": time.monotonic,
        "perf_counter": time.perf_counter, "time_ns": time.time_ns,
        "zmq": zmq}}
for module, names in CLOCK_MODULES.items():
    held = importlib.import_module(module)
    for name in names:
        assert getattr(held, name) is real[name], (module, name)
print("{len(CLOCK_MODULES)} modules real")
"""


def _python(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ATOM_COMPASS")}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def test_a_real_run_s_entries_leave_every_listed_name_as_imported():
    """No run file: the entries install nothing, so ATOM reads the clock and
    makes its sockets exactly as it would without Compass."""
    assert ENV.startswith("ATOM_COMPASS")
    done = _python("-c", REAL_RUN)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.splitlines()[-1] == f"{len(CLOCK_MODULES)} modules real"


def test_under_a_run_s_hooks_each_listed_name_takes_the_run_s():
    """This process installed the hooks as a run's entries do (`conftest.py`)."""
    for module, names in CLOCK_MODULES.items():
        held = importlib.import_module(module)
        for name in names:
            assert getattr(held, name) is HOOKED[name], (module, name)


def test_the_clock_scan_over_atom_s_tree_finds_no_unhooked_read():
    done = _python("-m", "compass.tools.clock_scan", "atom", "--adapter", "atom")
    assert done.returncode == 0, done.stdout[-3000:]
    assert done.stdout.splitlines()[-1] == "UNHOOKED_TIME_READS=0"


def test_under_a_run_s_hooks_a_request_s_span_times_read_the_lp_clock(monkeypatch):
    """`enqueue` stamps a traced sequence and `SequenceTiming.now` reads its
    span times, both on the LP clock."""
    monkeypatch.setattr(tracing, "_ENABLED", True)
    seq = SimpleNamespace(_atom_trace_carrier={"traceparent": "00"})
    runtime.install(SimpleNamespace(read_clock=lambda: 12.5))
    try:
        tracing.enqueue(seq)
        assert seq._atom_trace_timing.now() == 12_500_000_000
    finally:
        runtime.install(None)


def test_under_a_run_s_hooks_a_traced_request_s_spans_start_on_the_lp_clock(
    monkeypatch,
):
    """`TraceMiddleware` opens `atom.request` with no start time, so the SDK
    stamps it; `finish` opens the sequence's root span under it at receipt.
    Both start at the LP clock's 12.5 s."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_ENABLED", True)
    monkeypatch.setattr(tracing, "_cached_tracer", provider.get_tracer("atom"))
    monkeypatch.setattr(tracing, "_provider_pid", os.getpid())
    seq = SimpleNamespace(id=7, num_prompt_tokens=1)

    async def app(scope, receive, send):
        tracing.bind_sequences([seq])
        tracing.enqueue(seq)
        tracing.finish(seq, reason="stop")

    scope = {"type": "http", "method": "POST", "path": "/v1/completions"}
    runtime.install(SimpleNamespace(read_clock=lambda: 12.5))
    try:
        asyncio.run(tracing.TraceMiddleware(app)(scope, None, None))
    finally:
        runtime.install(None)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    request, root = spans["atom.request"], spans["engine.request"]
    assert root.parent.span_id == request.context.span_id
    assert request.start_time == root.start_time == 12_500_000_000
