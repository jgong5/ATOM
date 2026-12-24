# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated runner binds no EPLB runtime, so a DeepSeek-V4.1-Flash prefill
with --enable-eplb starts.

The recipe's P runs at DEP2 with 32 redundant experts. A simulated P refused
at its start: `ModelRunner.__init__` binds the EPLB manager to the runner,
which collects the model's EP MoE layers, and on the meta build it also took
the decoder layers that bounded replay builds without redundant experts. A
predicted step routes no token, so the runner's build makes that bind a no-op
for itself alone (`eplb_runtime_unbuilt`).
"""

import json
import os
import pathlib
import subprocess
import sys
from types import ModuleType

from test_runner_non_allocating import Runner, SomeModel

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"

#: V4.1-Flash as the recipe's P serves it with EPLB (DP2, each rank at TP 1,
#: EP2, 32 redundant experts), built on gfx950's meta device; then the
#: simulated runner builds its own model, as a server start does, and the bind
#: `ModelRunner.__init__` calls next is tried on it, ATOM's own on it, and the
#: runner module's on another owner of the same model.
DEP2_EPLB = """
import json, sys
from types import SimpleNamespace
root = sys.argv[1]
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp4",
        "--enable-dp-attention", "--enable-expert-parallel", "--enable-eplb",
        "--eplb-config", '{"num_redundant_experts": 32}']
config, tree = _build(root + "/model", 2, args, "gfx950", root)
import atom.model_engine.model_runner as model_runner
from compass.engines.atom.runner.overrides import NonAllocatingRunner
from atom.model_ops import eplb

runner = NonAllocatingRunner.__new__(NonAllocatingRunner)
runner.config = config
config.compilation_config.static_forward_context.clear()  # the same layers again
runner.model = runner._build_and_load_model(config, type(tree), None)
layers = eplb.collect_ep_moe_layers(runner.model, all_layers=True).values()

def bind(call, owner):
    try:
        return repr(call(owner))
    except RuntimeError as refused:
        return str(refused)

simulated = bind(model_runner.initialize_eplb_runtime, runner)
print(json.dumps({
    "layout": sorted({(int(m.global_num_experts), int(m.num_redundant_experts))
                      for m in layers}),
    "simulated": simulated,
    "live": eplb.get_live_expert_location_metadata() is not None,
    "atom": bind(eplb.initialize_eplb_runtime, runner),
    "other": bind(model_runner.initialize_eplb_runtime, SimpleNamespace(model=runner.model)),
}))
"""

REFUSED = "EPLB requires a uniform MoE layout across managed layers: layer_id=20"


def test_a_simulated_v41_flash_dep2_prefill_with_eplb_binds_no_runtime(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "ATOM_COMPASS_RUN"}
    done = subprocess.run(
        [sys.executable, "-c", DEP2_EPLB, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**env, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    bound = json.loads(done.stdout.splitlines()[-1])
    # The real P's layout: 416 experts, 32 of them redundant, on the layers
    # before the decoder; 384 and none on the decoder's.
    assert bound["layout"] == [[384, 0], [416, 32]]
    assert (bound["simulated"], bound["live"]) == ("None", False)
    # ATOM's own bind refuses this model, and any other owner still reaches it.
    assert bound["atom"].startswith(REFUSED)
    assert bound["other"] == bound["atom"]


def test_a_runner_s_builds_wrap_atom_s_bind_once_and_skip_only_that_runner(
    monkeypatch,
):
    """ATOM's runner module here is a stand-in whose bind answers what it was
    called with, as `initialize_eplb_runtime` returns the manager it bound."""
    module = ModuleType("atom.model_engine.model_runner")
    module.initialize_eplb_runtime = lambda owner: ("bound", owner)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    runner, atom_bind, other = Runner(), module.initialize_eplb_runtime, object()

    for _ in range(2):  # a second build wraps the bind no further
        runner._build_and_load_model(runner.config, SomeModel, None)

    assert module.initialize_eplb_runtime(runner) is None
    assert module.initialize_eplb_runtime(other) == ("bound", other)
    assert module.initialize_eplb_runtime.__wrapped__ is atom_bind
