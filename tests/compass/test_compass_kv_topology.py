# SPDX-License-Identifier: MIT
"""A simulated run's connector moves NVFP4 pages and an own-dtype DSpark draft
(`atom.compass.run.kv_topology`), as Mooncake, which it stands in for, does:
registered from Compass's own startup, in a process that serves a run, before
ATOM builds the `Config` whose MiniMax-M3 checks read the topology; ATOM's
factory registration is left as it is (#3720)."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.compass import run
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory as F

ROOT = Path(__file__).resolve().parents[2]
SIM = SimpleNamespace(kv_transfer_config={"kv_connector": run.KV_CONNECTOR})
FLAGS = ("_moves_nvfp4_pages", "_moves_own_dtype_draft")
#: The ATOM modules that build or check a served engine's `Config`.
BUILDERS = (
    "atom/entrypoints/openai/api_server.py",
    "atom/model_engine/llm_engine.py",
    "atom/model_engine/engine_core.py",
)


def _fields() -> dict:
    """Every per-backend registration table's entry for the simulated connector."""
    return {
        k: v.get(run.KV_CONNECTOR)
        for k, v in vars(F).items()
        if isinstance(v, dict) and run.KV_CONNECTOR in v
    }


def test_a_process_serving_no_run_keeps_atoms_registration(monkeypatch):
    monkeypatch.delenv(run.ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["pytest"])
    before = _fields()
    run.kv_topology()
    assert _fields() == before
    assert not F.topology_moves_nvfp4_pages(SIM)
    assert run.KV_CONNECTOR not in F.nvfp4_page_connectors()


@pytest.mark.parametrize("how", ["frontend argv", "engine env"])
def test_a_process_serving_a_run_moves_the_pages_and_the_draft_and_nothing_else(
    monkeypatch, how
):
    if how == "frontend argv":
        monkeypatch.delenv(run.ENV, raising=False)
        monkeypatch.setattr(sys, "argv", ["api_server", "--compass-run", "run.json"])
    else:
        monkeypatch.setenv(run.ENV, "run.json")
        monkeypatch.setattr(sys, "argv", ["engine"])
    for name in FLAGS:  # put back as ATOM registered them
        table = getattr(F, name)
        monkeypatch.setitem(table, run.KV_CONNECTOR, table[run.KV_CONNECTOR])
    before = _fields()
    run.kv_topology()
    after = _fields()
    assert F.topology_moves_nvfp4_pages(SIM) and F.topology_moves_own_dtype_draft(SIM)
    assert sorted(k for k in after if after[k] != before[k]) == list(FLAGS)


@pytest.mark.parametrize("rel", BUILDERS)
def test_atom_imports_the_registration_before_it_builds_a_config(rel):
    # Each module imports `atom.compass.run` at its top level, so the
    # registration that import runs comes before any code of the module.
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    assert any(
        isinstance(n, ast.ImportFrom)
        and n.module == "atom.compass"
        and any(a.name == "run" for a in n.names)
        for n in tree.body
    )


def test_the_registration_runs_as_the_module_is_imported():
    tree = ast.parse((ROOT / "atom/compass/run/__init__.py").read_text(encoding="utf-8"))
    assert any(
        isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", None) == "kv_topology"
        for n in tree.body
    )


def test_minimax_m3_reads_the_registration_once_atom_s_engine_module_is_imported():
    # As the frontend starts: --compass-run on its command line, nothing of
    # Compass imported but by ATOM's own engine module; then MiniMax-M3's
    # config checks ask the topology a NVFP4 KV with a DSpark draft needs.
    code = (
        "import json\n"
        "from types import SimpleNamespace as S\n"
        "import atom.model_engine.llm_engine\n"
        "from atom.models.minimax_m3.config import draft_dtype_moves, nvfp4_pages_move\n"
        "c = S(kv_cache_dtype='nvfp4', kv_transfer_config={'kv_connector': 'compass'},"
        " speculative_config=S(method='dspark'))\n"
        "print(json.dumps([nvfp4_pages_move(c), draft_dtype_moves(c)]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, "--compass-run", "run.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env={k: v for k, v in os.environ.items() if k != run.ENV},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [True, True]
