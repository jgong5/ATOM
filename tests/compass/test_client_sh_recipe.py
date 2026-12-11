# SPDX-License-Identifier: MIT
"""``client.sh --recipe``: the DeepSeek-V4.1-Flash P/D recipe's AgentX client
(``recipes/DeepSeek-V4.1-Flash-PD.md``, every point's aiperf command), as
aiperf resolves the arguments client.sh hands it.

``client.sh`` runs against the stand-ins ``test_client_sh.py`` puts on
``PATH``; the arguments go through aiperf's own CLI parser and scenario lock.
Skips by name as ``test_harness_agentx_scenario.py`` does.
"""

import json
from importlib import metadata
from types import SimpleNamespace

import pytest


def _missing() -> str | None:
    try:
        metadata.version("compass-harness")
        import compass_harness  # noqa: F401  checks aiperf against its pinned source
    except metadata.PackageNotFoundError as e:
        return f"{e.name} is not installed"
    except RuntimeError as e:
        return str(e)
    return None


if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 56a0cf70 and compass-harness: {_why}",
        allow_module_level=True,
    )

from aiperf.plugin import plugins  # noqa: F401  plugin discovery, as in aiperf

# isort: split
from aiperf.cli import app
from aiperf.cli_runner import _make_benchmark_run
from aiperf.common.scenario import apply_scenario
from aiperf.config.flags.resolver import resolve_config
from aiperf.config.loader import build_benchmark_plan
from aiperf.orchestrator.orchestrator import resolve_run_seed
from test_client_sh import REAL, SIM, _client, _setup


def _resolved(tmp_path, mode: str, server=SIM) -> SimpleNamespace:
    """The aiperf argv and resolved run of ``client.sh MODE --concurrency 4``
    against SERVER."""
    out, env = _setup(tmp_path, server)
    done = _client(out, mode, "--concurrency", "4", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    argv, _, _ = json.loads((tmp_path / "seen.json").read_text())
    _, bound, _ = app.parse_args(argv[argv.index("profile") :], exit_on_error=False)
    plan = build_benchmark_plan(resolve_config(bound.arguments["cli_config"], None))
    run = _make_benchmark_run(
        plan.configs[0], random_seed=resolve_run_seed(plan, plan.variations[0])
    )
    apply_scenario(run)
    return SimpleNamespace(argv=argv, out=out, run=run)


@pytest.fixture(params=[SIM, REAL], ids=["simulated", "real"])
def recipe(tmp_path, request):
    return _resolved(tmp_path, "--recipe", request.param)


def test_recipe_sends_the_recipe_s_aiperf_flags(recipe):
    line = f" {' '.join(recipe.argv)} "
    for flag in (
        "--random-seed 42",
        "--benchmark-duration 3600",
        "--scenario inferencex-agentx-mvp",
        "--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75",
        "--warmup-requests-per-lane 10 --agentic-warmup-grace-period 1800",
        "--trace-idle-gap-cap-seconds 300",
        "--num-dataset-entries 4",
        "--failed-request-threshold 0.1",
        "--slice-duration 1.0",
        "--stats-interval 30",
        "--tokenizer-trust-remote-code",
        "--no-server-metrics",
        "--use-server-token-count",
    ):
        assert f" {flag} " in line
    assert " --apply-chat-template " not in line
    workload = json.loads((recipe.out / "artifacts/workload.json").read_text())
    assert (
        workload["aiperf_args"] == recipe.argv[recipe.argv.index("--endpoint-type") :]
    )
    # The recipe's runs recorded the scrape off, real or simulated.
    assert "--no-server-metrics" in workload["aiperf_args"]


def test_aiperf_resolves_recipe_arguments_as_the_recipe_s_command(recipe):
    cfg = recipe.run.cfg
    assert cfg.tokenizer.apply_chat_template is False
    assert cfg.tokenizer.trust_remote_code is True
    assert cfg.endpoint.extra == {"ignore_eos": True, "temperature": 1}
    dataset = cfg.get_default_dataset()
    assert (dataset.entries, dataset.random_seed) == (4, 42)
    profiling = cfg.get_profiling_phases()[0]
    assert profiling.failed_request_threshold == 0.1
    # The scenario's own system idle cap, which the recipe leaves to it.
    assert profiling.system_idle_gap_cap_seconds == 10.0
    assert cfg.artifacts.slice_duration == 1.0
    assert cfg.runtime.stats_interval == 30.0
    assert cfg.server_metrics.enabled is False


def test_recipe_refuses_a_trace_range_naming_itself(tmp_path):
    out, env = _setup(tmp_path, SIM)
    done = _client(out, "--recipe", "--traces", "0-3", "--concurrency", "4", env=env)
    assert done.returncode == 2, done.stdout + done.stderr
    assert done.stderr.startswith("client: --recipe takes every trace")


def test_agentx_keeps_its_arguments(tmp_path):
    """--agentx is unchanged: the chat template on, no recipe-only flag."""
    agentx = _resolved(tmp_path, "--agentx")
    line = f" {' '.join(agentx.argv)} "
    assert line.count(" --apply-chat-template ") == 1
    for flag in (
        "--num-dataset-entries",
        "--failed-request-threshold",
        "temperature:1",
    ):
        assert flag not in line
    assert agentx.run.cfg.tokenizer.apply_chat_template is True
