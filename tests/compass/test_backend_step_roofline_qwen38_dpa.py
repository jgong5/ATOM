# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over Qwen3.8-Flash-Next under DP attention with expert
parallelism, as ATOM serves it at DEP2 (`-tp 2 --enable-dp-attention
--enable-expert-parallel`: two ranks, each at TP 1, the routed experts over
both).

Qwen3.8-Flash-Next's config is its FP8 checkpoint's
(`qwen3_8_flash_next_config.json`), cut to its first four layers (three GDN,
one QSA; the PLE on the second), built on meta with an fp8 KV cache, bf16
index keys and 64-token blocks on `tests/compass/machines/mi355x-gpu40.json`,
in a process of its own as a simulated run builds it, once at TP 1 and once at
DEP2. At DEP2 every module is classified, the routed experts sharded over the
group, and the layout ATOM keys its laws and readings by states DP attention
and expert parallelism. A DP2 decode prices QSA, GDN, the PLE layer, the
streams and the shared expert on the rank's own requests (`T_own`, `15`
D90), exactly as TP 1 prices them, and the experts on the group's MoE rows
(`T_moe`) with MoRI's exchange; a DP step that states no MoE rows is refused
by name.
"""

import json
import os
import pickle
import subprocess
import sys

import pytest
from test_run_modules_mtp import HERE, MI355X, TREE

from atom.compass.backends.resolver import CostRefused
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_roofline import UNCLASSIFIED
from atom.compass.run import NOW_ENV

CONFIG = HERE / "qwen3_8_flash_next_config.json"
LAYERS = 4
ARGS = ["--kv_cache_dtype", "fp8", "--index-cache-dtype", "bf16", "--block-size", "64"]
DEP2 = ["--enable-dp-attention", "--enable-expert-parallel"]
#: By build: the TP width ATOM is started at and its other arguments.
BUILDS = {"tp1": ("1", ARGS), "dep2": ("2", [*ARGS, *DEP2])}
#: Kinds whose modules span the DP group under DP attention: the routed
#: experts, and the LM head, which ATOM shards over the group's vocabulary.
GROUP_KINDS = ("moe", "lm_head")

#: Builds the model under argv's root on meta at argv's TP width and machine's
#: arch, as a simulated run builds it, walks it, installs the step roofline
#: alone through `run.runner` with the model's memory readings published, and
#: pickles the walk's modules, the installed backend and the layout of the
#: key its readings are published under.
BUILD = """
import json, os, pathlib, pickle, sys
from types import SimpleNamespace
root, machine = pathlib.Path(sys.argv[1]), json.loads(pathlib.Path(sys.argv[2]).read_text())
sys.path.insert(0, sys.argv[3])
tp, *atom_args = sys.argv[4:]
from atom.compass.validate.bound import _build
from atom.compass.capture import driverless
from atom.compass.runner.overrides import stacked_experts_unloaded_on_meta
arch = machine["device"]["arch"]
# As a simulated run's runner builds its tree: no stacked-expert loader on a
# meta expert map, once the model's module, which reads the arch, is loaded.
driverless.install(str(root), arch)
import atom.models.qwen4_exp
stacked_experts_unloaded_on_meta()
config, tree = _build(str(root / "model"), int(tp), atom_args, arch, str(root))
from atom.compass.run.memory import key_fields
from atom.compass.run.modules import walk
from atom.compass.runner.overrides import _installed_backend
modules = walk(tree)
from test_memory_readings import publish_readings
from atom.compass import run as compass_run
publish_readings(root / "store", config, document=machine)
run = {"bound_s": 600.0, "step_roofline": True, "machine": machine, "store": str(root / "store")}
(root / "run.json").write_text(json.dumps(run))
os.environ[compass_run.ENV] = str(root / "run.json")
runner = SimpleNamespace(config=config, rank=0, _tr_hybrid_active=lambda: False)
compass_run.runner(runner, tree)
key = key_fields(config)
layout = {k: v for k, v in key.items() if k not in ("model", "engine_config")}
built = {"modules": modules, "installed": _installed_backend(runner), "layout": layout}
(root / "built.pkl").write_bytes(pickle.dumps(built))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """By build, the walk's modules, the installed backend and the key's
    layout."""
    hf = json.loads(CONFIG.read_text())
    text = hf["text_config"]
    text["num_hidden_layers"] = LAYERS
    text["layer_types"] = text["layer_types"][:LAYERS]
    env = {k: v for k, v in os.environ.items() if k != NOW_ENV}

    def build(name):
        tp, args = BUILDS[name]
        root = tmp_path_factory.mktemp(name)
        (root / "model").mkdir()
        (root / "model" / "config.json").write_text(json.dumps(hf))
        done = subprocess.run(
            [sys.executable, "-c", BUILD, str(root), str(MI355X), str(HERE), tp] + args,
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**env, "PYTHONPATH": str(TREE)},
        )
        assert done.returncode == 0, done.stderr[-4000:]
        return pickle.loads((root / "built.pkl").read_bytes())

    return {name: build(name) for name in BUILDS}


def _local(modules):
    return [(m.name, m.kind, m.dims) for m in modules if m.kind not in GROUP_KINDS]


def test_dep2_classifies_every_module_and_shards_the_experts_over_the_group(built):
    tp1, dep2 = built["tp1"]["modules"], built["dep2"]["modules"]
    experts = json.loads(CONFIG.read_text())["text_config"]["num_experts"]

    assert [m.name for m in dep2 if m.kind == UNCLASSIFIED] == []
    # Everything but the experts and the LM head is a TP 1 rank's.
    assert _local(dep2) == _local(tp1)
    moe = [m for m in dep2 if m.kind == "moe"]
    assert len(moe) == LAYERS
    for m in moe:
        total, local, ranks, dp = m.dims[0], m.dims[1], m.dims[5], m.dims[6]
        assert (total, local, ranks, dp) == (experts, experts // 2, 2, 2)
    assert {m.dims[5:7] for m in tp1 if m.kind == "moe"} == {(1, 1)}


def test_dep2_keys_its_laws_by_dp_attention_and_expert_parallelism(built):
    tp1, dep2 = built["tp1"]["layout"], built["dep2"]["layout"]
    assert (dep2["enable_dp_attention"], dep2["enable_expert_parallel"]) == (
        True,
        True,
    )
    assert (tp1["enable_dp_attention"], tp1["enable_expert_parallel"]) == (
        False,
        False,
    )
    assert dep2 != tp1


def _decode(**group):
    """Eight requests a rank decoding at 4096 tokens of context."""
    return BatchView((RequestShape(1, 4096, True),) * 8, produces_output=True, **group)


def test_a_dp2_decode_prices_the_rank_s_own_modules_as_tp1_does(built):
    """`T_own` for QSA, GDN, PLE, the streams and the shared expert; the
    experts on the group's 16 rows with MoRI's exchange (`T_moe`)."""
    alone = built["tp1"]["installed"].price(_decode())
    group = built["dep2"]["installed"].price(_decode(moe_rows=16, moe_tokens=16))
    own = {t.name: t.seconds for t in alone.terms}
    dp = {t.name: t.seconds for t in group.terms}
    print(
        "\nQwen3.8-Flash-Next 4 layers on MI355X, 8 decodes a rank: TP1 "
        f"{alone.target_seconds:.9g} s, DEP2 {group.target_seconds:.9g} s; "
        + ", ".join(f"{n} {s * 1e6:.2f} us" for n, s in sorted(dp.items()))
    )
    spanned = {f"roofline.{kind}" for kind in GROUP_KINDS}
    assert dp.keys() == own.keys()
    for name in own.keys() - spanned:
        assert dp[name] == pytest.approx(own[name], rel=1e-12), name
    assert 0 < dp["roofline.moe"] != own["roofline.moe"]


def test_a_dp2_step_that_states_no_moe_rows_is_refused_by_name(built):
    with pytest.raises(CostRefused, match="a MoE over 2 data-parallel ranks"):
        built["dep2"]["installed"].price(_decode())
