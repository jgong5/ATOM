# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode Kimi-K3 Mono serves, priced by the kernels Mono runs it in: the
layers and widths ATOM's binders fold, one launch a kernel, and every other
step as its modules price alone.

The build owns its process because the driverless declarations are
process-global.
"""

import base64
import collections
import dataclasses
import functools
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import _module
from test_run_modules_kimi_k3 import CONFIG, CONFIGURED, VISION

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, _work
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import StepRooflineBackend

#: The online fp8 quantization the MLA folds need, over the experts' own format.
SKIP = "lm_head model.embed_tokens *conv1d* *.experts* *routed_expert_* *vision* *mm_*"
QUANT = {"global_quant_config": "ptpc_fp8", "exclude_layer": SKIP.split()}
#: The walk as built, with a fold off, with a seam of more blocks than K2 stages,
#: and where Mono's kernels do not import.
WALKS = """
import base64, dataclasses, os, pickle
from atom.models.kimi_k3.mono import folds
walks = {"folded": walk(tree)}
os.environ["ATOM_MONO_MLA_POST"] = "0"
walks["no post"] = walk(tree)
del os.environ["ATOM_MONO_MLA_POST"]
bind = folds.bind_mla_prep
folds.bind_mla_prep = lambda *a: dataclasses.replace(bind(*a), blocks=99)
walks["99 blocks"] = walk(tree)
sys.modules["atom.models.kimi_k3.mono.folds"] = None
walks["no import"] = walk(tree)
print(base64.b64encode(pickle.dumps(walks)).decode())
"""


@functools.cache
def _walks() -> dict:
    """Kimi-K3's first three layers at TP8, two KDA ones, the first with a dense
    MLP, then a full attention one, walked each way of `WALKS`."""
    linear = {**CONFIG["text_config"]["linear_attn_config"]}
    linear |= {"kda_layers": [1, 2], "full_attn_layers": [3]}
    text = {"num_hidden_layers": 3, "linear_attn_config": linear}
    config = {**CONFIG, "text_config": {**CONFIG["text_config"], **text}}
    script = mla.BUILD.replace(CONFIGURED, CONFIGURED + VISION)
    script = script.replace("dpa = dict(", f"dpa = dict(online_quant_config={QUANT}, ")
    script = script[: script.index("walked = ")] + WALKS
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "model").mkdir()
        (pathlib.Path(root) / "model" / "config.json").write_text(json.dumps(config))
        done = subprocess.run(
            [sys.executable, "-c", script, "tp8", root],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=mla.TREE,
            env={**os.environ, "PYTHONPATH": str(mla.TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return pickle.loads(base64.b64decode(done.stdout.splitlines()[-1]))


#: The modules a KDA layer's K1 runs, and a layer's K2, the MLA folds' apart.
SEAM = {"input_layernorm", "self_attention_res_norm", "self_attention_res_proj"}
K1 = {"self_attn" + s for s in ("", ".conv", ".in_proj", ".f_b_proj", ".o_norm")} | SEAM
K2 = {"self_attn.o_proj", "post_attention_layernorm", "mlp_res_norm", "mlp_res_proj"}
K2 |= {f"block_sparse_moe.routed_expert_{s}" for s in ("down_proj", "up_proj", "norm")}
K2 |= {f"block_sparse_moe.{s}" for s in ("gate", "experts")}
K2 |= {f"block_sparse_moe.shared_experts.{s}" for s in ("gate_up_proj", "down_proj")}
K2 |= {"block_sparse_moe.shared_experts.act_fn"}
PREP = SEAM | {"self_attn.fused_qkv_a_proj", "self_attn.q_b_proj"}
PREP |= {"self_attn.q_a_layernorm", "self_attn.kv_a_layernorm"}
UP, GATE, ATTENTION = {"self_attn.kv_b_proj"}, {"self_attn.g_proj"}, {"self_attn.attn"}


def _of(layer: int, names: set) -> set:
    return {f"{layer}.{name}" for name in names}


@pytest.mark.parametrize(
    "walk,rows,prep,post,up,alone",
    [
        ("folded", 16, PREP, UP | GATE, set(), ATTENTION),
        ("folded", 17, set(), set(), set(), ATTENTION | PREP | UP | GATE),
        ("no post", 16, PREP, set(), UP, ATTENTION | GATE),
        ("99 blocks", 16, set(), GATE, UP, ATTENTION | PREP),
    ],
)
def test_atoms_binders_place_each_module_in_its_kernel(
    walk, rows, prep, post, up, alone
):
    placed = collections.defaultdict(set)
    for m in _walks()[walk]:
        if m.layer > 0:
            kernel = next((name for most, name in m.mono if rows <= most), None)
            placed[kernel].add(m.name.split("layers.")[1])
    assert placed == {
        "mono_k1.1": _of(1, K1),
        "mono_k2.1": _of(1, K2) | _of(2, prep),
        "mono_k2.2": _of(2, K2 | post),
        None: _of(2, alone),
    } | ({"mla_up.2": _of(2, up)} if up else {})


def _bare(walked) -> list:
    return [dataclasses.replace(m, mono=()) for m in walked]


def _machine():
    return MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))


def _step(*rows) -> BatchView:
    return BatchView(tuple(RequestShape(*r) for r in rows), produces_output=True)


def test_a_decode_prices_each_kernel_as_one_launch_and_moves_no_work():
    walked, step = _walks()["folded"], _step((1, 1024, True))
    backend = StepRooflineBackend(_machine(), walked)
    cost = backend.price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    ran = [m for m in walked if m.mono and m.mono[0][1] == "mono_k1.1"]
    one = sum((_work(m, step, 1, 1) for m in ran), Work())
    one = dataclasses.replace(one, launches=0)

    assert len(ran) == len(K1)
    assert by_name["roofline.mono_k1"] == pytest.approx(_module(one, _machine()))
    assert "roofline.mono_k2" in by_name
    held = collections.Counter()
    for m, count in backend._kernels(step, 1)[0].items():
        held.update(m.parts or {m: count})
    assert held == backend.shapes
    bare = StepRooflineBackend(_machine(), _bare(walked)).price(step)
    assert cost.seconds < bare.seconds


@pytest.mark.parametrize(
    "walk,step",
    [
        ("folded", _step(*[(1, 1024, True)] * 65)),
        ("folded", _step((4, 1024, True), (3, 1024, True))),
        ("folded", _step((1024, 1024, False))),
        ("folded", _step((128, 128, False), (1, 1024, True))),
        ("no import", _step((1, 1024, True))),
    ],
    ids=["65 rows", "uneven", "prefill", "mixed", "no import"],
)
def test_a_step_mono_does_not_run_prices_its_modules_alone(walk, step):
    walked = _walks()[walk]
    cost = StepRooflineBackend(_machine(), walked).price(step)
    bare = StepRooflineBackend(_machine(), _bare(walked)).price(step)
    said = {"kernels do not import" in t.provenance.detail for t in cost.terms}

    assert [(t.name, t.seconds) for t in cost.terms] == [
        (t.name, t.seconds) for t in bare.terms
    ]
    assert said == {walk == "no import"}
