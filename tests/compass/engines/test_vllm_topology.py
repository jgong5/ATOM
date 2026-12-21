# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's adapter: its topology, read through `compass.engines.topology` as
the authority reads it, served by L0's recording authority; its entry
points, which return at once without a run; and the reads its clock
hooks take onto a run's clock.

TP1 and TP2 declare the same LPs, since TP workers belong to their engine
core's LP; DP2 declares an engine LP per rank and the coordinator, each its
own LP, and a request through one rank runs to the finish.
"""

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from pkgutil import resolve_name
from types import ModuleType, SimpleNamespace

import pytest
import tomllib

import compass.engines
from compass.core import hooks, recording, runfile, runtime
from compass.core.clock import NER, TAR, LpId
from compass.engines.vllm.clock_modules import CLOCK_MODULES

ROOT = Path(__file__).resolve().parents[3]
INF = math.inf
HOPS = {"admission_s": 0.54e-3, "ipc_s": 2.0**-14, "stream_s": 2.0**-12}
SINGLE = {
    "traffic->frontend:http",
    "frontend->traffic:stream",
    "frontend->engine:request#dp0",
    "engine->frontend:output#dp0",
}


def _run(tmp_path: Path, **more) -> dict:
    run = {"engine": "vllm", "bound_s": 600.0, "out_dir": str(tmp_path)} | HOPS | more
    (tmp_path / "run.json").write_text(json.dumps(run))
    return run


def _names(table) -> set[str]:
    return {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}


@pytest.mark.parametrize("tp", [1, 2])
def test_tp_runs_declare_one_engine_lp(tmp_path, tp):
    table, members = compass.engines.topology(_run(tmp_path, tensor_parallel_size=tp))
    assert {lp.name for lp in table.registry.ids()} == {"traffic", "frontend", "engine"}
    assert _names(table) == SINGLE and members is None


def test_dp2_declares_each_rank_and_the_coordinator(tmp_path):
    table, members = compass.engines.topology(_run(tmp_path, data_parallel_size=2))
    assert members is None
    assert {lp.name for lp in table.registry.ids()} == {
        "traffic",
        "frontend",
        "engine-dp0",
        "engine-dp1",
        "coordinator",
    }
    assert _names(table) == {
        "traffic->frontend:http",
        "frontend->traffic:stream",
        "frontend->coordinator:subscribe",
        "coordinator->frontend:stats",
        *(f"frontend->engine-dp{r}:request#dp{r}" for r in (0, 1)),
        *(f"engine-dp{r}->frontend:output#dp{r}" for r in (0, 1)),
        *(f"engine-dp{r}->coordinator:stats#dp{r}" for r in (0, 1)),
    }


def test_a_dp2_request_runs_to_the_finish_under_the_recorder(tmp_path):
    run = _run(tmp_path, data_parallel_size=2, client_runs=1)
    ca = recording.RecordingAuthority(
        run, *compass.engines.topology(run), runfile.configuration(run)
    )
    traffic, frontend, engine = map(LpId, ("traffic", "frontend", "engine-dp1"))
    idle = [LpId(n) for n in ("engine-dp0", "engine-dp1", "coordinator")]
    ipc, step = HOPS["ipc_s"], 2.0**-9
    ca.on_bind(traffic)
    ca.on_request(traffic, NER, INF, [("traffic->frontend:http", 0, 1e-3)])
    for lp in idle:
        ca.on_request(lp, NER, INF, [])
    ca.on_request(frontend, NER, INF, [])
    r = 1e-3 + ipc
    ca.on_request(frontend, NER, INF, [("frontend->engine-dp1:request#dp1", 0, r)])
    ca.on_request(engine, TAR, r + step, [])
    ca.on_request(
        engine, NER, INF, [("engine-dp1->frontend:output#dp1", 0, r + step + ipc)]
    )
    end = r + step + ipc + HOPS["stream_s"]
    ca.on_request(frontend, NER, INF, [("frontend->traffic:stream", 0, end)])
    ca.on_request(traffic, NER, INF, [])
    assert ca.done.is_set()


def test_a_hop_under_twice_the_path_slack_refuses(tmp_path):
    with pytest.raises(ValueError, match="PATH_SLACK_S"):
        compass.engines.topology(_run(tmp_path, ipc_s=2.0**-30))


def test_the_table_loads_neither_vllm_nor_atom(tmp_path):
    code = (
        "import json, sys; from compass import engines; "
        "engines.topology(json.load(open(sys.argv[1]))); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('vllm', 'atom')))"
    )
    _run(tmp_path, data_parallel_size=2)
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "run.json")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


def test_every_entry_point_returns_at_once_without_a_run(monkeypatch):
    monkeypatch.delenv(runfile.ENV, raising=False)
    project = tomllib.loads((ROOT / "compass/pyproject.toml").read_text())["project"]
    groups = {k: v for k, v in project["entry-points"].items() if k.startswith("vllm.")}
    assert set(groups) == {"vllm.general_plugins", "vllm.platform_plugins"}
    finders = list(sys.meta_path)
    for group in groups.values():
        for target in group.values():
            assert resolve_name(target)() is None
    assert sys.meta_path == finders


def test_the_platform_entry_names_the_platform_under_a_run(tmp_path, monkeypatch):
    _run(tmp_path)
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    from compass.engines.vllm import plugin

    assert plugin.platform() == "compass.engines.vllm.plugin.Platform"


def test_under_a_run_kv_cache_metrics_reads_the_lp_clock(monkeypatch):
    """vLLM's KV block residency times read `time.monotonic_ns` through the
    module's `time` global (`kv_cache_metrics.BlockMetricsState`); vLLM is not
    installed here, so a module of that name stands in for it."""
    name = "vllm.v1.core.kv_cache_metrics"
    monkeypatch.setenv(runfile.ENV, "run.json")
    held = [f for f in sys.meta_path if not isinstance(f, hooks._PostImport)]
    monkeypatch.setattr(sys, "meta_path", held)
    module = ModuleType(name)
    module.time = time
    monkeypatch.setitem(sys.modules, name, module)
    hooks.install({name: CLOCK_MODULES[name]})
    runtime.install(SimpleNamespace(read_clock=lambda: 12.5))
    try:
        assert module.time.monotonic_ns() == 12_500_000_000
    finally:
        runtime.install(None)
