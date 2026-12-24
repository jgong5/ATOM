# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's adapter: its topology, read through `compass.engines.topology` as
the authority reads it, served by L0's recording authority, and its entry
point, which returns at once without a run.

TP1 and TP2 declare the same LPs, since a rank's TP schedulers belong to its
LP; DP2 declares a scheduler LP per rank and the DP controller, each its own
LP, and a request through one rank runs to the finish.
"""

import json
import math
import subprocess
import sys
from pathlib import Path
from pkgutil import resolve_name

import pytest
import tomllib

import compass.engines
from compass.core import recording, runfile
from compass.core.clock import NER, TAR, LpId
from compass.engines.sglang import plugin

ROOT = Path(__file__).resolve().parents[3]
INF = math.inf
HOPS = {"admission_s": 0.54e-3, "ipc_s": 2.0**-14, "stream_s": 2.0**-12}
BASE = {
    "traffic->frontend:http",
    "frontend->traffic:stream",
    "detokenizer->frontend:output",
}


def _run(tmp_path: Path, **more) -> dict:
    run = {"engine": "sglang", "bound_s": 600.0, "out_dir": str(tmp_path)} | HOPS | more
    (tmp_path / "run.json").write_text(json.dumps(run))
    return run


def _names(table) -> set[str]:
    return {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}


@pytest.mark.parametrize("tp", [1, 2])
def test_tp_runs_declare_one_scheduler_lp(tmp_path, tp):
    table, members = compass.engines.topology(_run(tmp_path, tensor_parallel_size=tp))
    assert members is None
    assert {lp.name for lp in table.registry.ids()} == {
        "traffic",
        "frontend",
        "detokenizer",
        "scheduler",
    }
    assert _names(table) == BASE | {
        "frontend->scheduler:request#dp0",
        "scheduler->detokenizer:output#dp0",
        "scheduler->frontend:reply#dp0",
    }


@pytest.mark.parametrize(
    "method", [None, "round_robin", "total_requests", "total_tokens"]
)
def test_dp2_declares_each_rank_and_the_controller(tmp_path, method):
    more = {} if method is None else {"load_balance_method": method}
    table, members = compass.engines.topology(
        _run(tmp_path, data_parallel_size=2, **more)
    )
    assert members is None
    assert {lp.name for lp in table.registry.ids()} == {
        "traffic",
        "frontend",
        "detokenizer",
        "scheduler-dp0",
        "scheduler-dp1",
        "controller",
    }
    loads = {f"scheduler-dp{r}->controller:load#dp{r}" for r in (0, 1)}
    if method not in ("total_requests", "total_tokens"):
        loads = set()
    assert {name for name in _names(table) if table.quiet(name)} == loads
    assert {table.channel(name).lookahead_s for name in loads} <= {HOPS["ipc_s"]}
    assert _names(table) == BASE | loads | {
        "frontend->controller:request",
        *(f"controller->scheduler-dp{r}:request#dp{r}" for r in (0, 1)),
        *(f"scheduler-dp{r}->detokenizer:output#dp{r}" for r in (0, 1)),
        *(f"scheduler-dp{r}->frontend:reply#dp{r}" for r in (0, 1)),
    }


@pytest.mark.parametrize(
    "more, match",
    [
        ({"load_balance_method": "shortest"}, "is shortest; .*only by round_robin, "),
        *(
            (
                {width: 1, "load_balance_method": method} | more,
                f"is {method}, and its {width} is 1: ",
            )
            for method in ("total_requests", "total_tokens")
            for width, more in (
                ("data_parallel_size", {}),
                ("decode_data_parallel_size", {"router_s": 1e-3}),
            )
        ),
    ],
)
def test_a_dispatch_method_no_channel_serves_is_refused(tmp_path, more, match):
    with pytest.raises(ValueError, match=match):
        compass.engines.topology(_run(tmp_path, **{"data_parallel_size": 2} | more))


@pytest.mark.parametrize("method", ["round_robin", "total_requests"])
def test_a_dp2_request_runs_to_the_finish_under_the_recorder(tmp_path, method):
    run = _run(
        tmp_path, data_parallel_size=2, client_runs=1, load_balance_method=method
    )
    ca = recording.RecordingAuthority(
        run, *compass.engines.topology(run), runfile.configuration(run)
    )
    traffic, frontend, controller, scheduler, detokenizer = map(
        LpId, ("traffic", "frontend", "controller", "scheduler-dp1", "detokenizer")
    )
    ipc, step = HOPS["ipc_s"], 2.0**-9
    ca.on_bind(traffic)
    ca.on_request(traffic, NER, INF, [("traffic->frontend:http", 0, 1e-3)])
    for lp in ("scheduler-dp0", "scheduler-dp1", "controller", "detokenizer"):
        ca.on_request(LpId(lp), NER, INF, [])
    ca.on_request(frontend, NER, INF, [])
    t = 1e-3 + ipc
    ca.on_request(frontend, NER, INF, [("frontend->controller:request", 0, t)])
    t += ipc
    ca.on_request(
        controller, NER, INF, [("controller->scheduler-dp1:request#dp1", 0, t)]
    )
    ca.on_request(scheduler, TAR, t + step, [])
    t += step + ipc
    sends = [("scheduler-dp1->detokenizer:output#dp1", 0, t)]
    load, arrival = "scheduler-dp1->controller:load#dp1", t
    if method == "total_requests":
        sends.append((load, 0, arrival))
    replies = ca.on_request(scheduler, NER, INF, sends)
    if method == "total_requests":
        granted = {lp: dict(released) for lp, _, released in replies}
        assert granted[controller][load] == [(0, arrival)]
        ca.on_request(controller, NER, INF, [])
    t += ipc
    ca.on_request(detokenizer, NER, INF, [("detokenizer->frontend:output", 0, t)])
    t += HOPS["stream_s"]
    ca.on_request(frontend, NER, INF, [("frontend->traffic:stream", 0, t)])
    ca.on_request(traffic, NER, INF, [])
    assert ca.done.is_set()


def test_a_hop_under_twice_the_path_slack_refuses(tmp_path):
    with pytest.raises(ValueError, match="PATH_SLACK_S"):
        compass.engines.topology(_run(tmp_path, ipc_s=2.0**-30))


def test_the_table_loads_neither_sglang_nor_atom(tmp_path):
    code = (
        "import json, sys; from compass import engines; "
        "engines.topology(json.load(open(sys.argv[1]))); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('sglang', 'atom')))"
    )
    _run(tmp_path, data_parallel_size=2)
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "run.json")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


def test_the_entry_point_returns_at_once_without_a_run(monkeypatch):
    monkeypatch.delenv(runfile.ENV, raising=False)
    project = tomllib.loads((ROOT / "compass/pyproject.toml").read_text())["project"]
    groups = {
        k: v for k, v in project["entry-points"].items() if k.startswith("sglang.")
    }
    assert groups == {
        "sglang.srt.plugins": {"compass": "compass.engines.sglang.plugin:general"},
        "sglang.srt.platforms": {"compass": "compass.engines.sglang.plugin:platform"},
    }
    finders = list(sys.meta_path)
    assert resolve_name(groups["sglang.srt.plugins"]["compass"])() is None
    assert resolve_name(groups["sglang.srt.platforms"]["compass"])() is None
    assert sys.meta_path == finders


def test_sglang_reads_platform_as_the_built_class(monkeypatch):
    monkeypatch.setattr(plugin, "_platform", lambda: "built")
    assert plugin.Platform == "built"
