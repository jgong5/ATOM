# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4's DSpark under the step roofline.

DeepSeek-V4-Pro, cut to three layers, builds at TP8 and under DP attention
over 8 ranks on the meta device with the DSpark its checkpoint ships
(DeepSeek-V4-Pro-DSpark's three stages, block 5), every module classified:
the pass over the target's rows writes each stage's window from the first
stage's projection of the joined taps, and the block runs each stage as a
V4 block whose attention reads the block and the window before it. A verify
step prices that pass in the target's time and the block's attention and
reduction apart, each checked against a count by hand. The build owns its
process because the driverless declarations are process-global.
"""

import collections
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys

import pytest
from test_backend_step_roofline_v4 import _module

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, elementwise, gemm
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import CONTEXT, Module, StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
HERE = TREE / "tests" / "compass"
MI355X = HERE / "machines" / "mi355x-node1.json"
#: V4-Pro cut to three layers, with DeepSeek-V4-Pro-DSpark's DSpark fields:
#: three stages, which a meta build reads off the config, not the
#: checkpoint's index, each of compression ratio 0, tapping the three layers.
V4 = json.loads((HERE / "deepseek_v4_pro_config.json").read_text()) | {
    "num_hidden_layers": 3,
    "compress_ratios": [128, 128, 4, 0, 0, 0],
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [0, 1, 2],
    "dspark_markov_rank": 512,
    "dspark_num_layers": 3,
}

BUILD = """
import dataclasses, json, sys
root, dpa = sys.argv[1], sys.argv[2] == "1"
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "fp8", "--method", "dspark", "--num-speculative-tokens", "5"]
config, tree = _build(root + "/model", 8, args + ["--enable-dp-attention"] * dpa,
                      "gfx950", root)
from compass.engines.atom.run import modules as walker
walked = walker.walk(tree, walker.drafter(config))
print(json.dumps([dataclasses.asdict(m) for m in walked]))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """By build, TP8 or DP attention over 8 ranks, the walk's modules."""
    root = tmp_path_factory.mktemp("v4_dspark")

    def build(dpa):
        (root / str(dpa) / "model").mkdir(parents=True)
        (root / str(dpa) / "model" / "config.json").write_text(json.dumps(V4))
        done = subprocess.run(
            [sys.executable, "-c", BUILD, str(root / str(dpa)), str(int(dpa))],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE), "ATOM_MONO_ENABLE": "0"},
        )
        assert done.returncode == 0, done.stderr[-4000:]
        return [
            Module(**{k: tuple(v) if isinstance(v, list) else v for k, v in m.items()})
            for m in json.loads(done.stdout.splitlines()[-1])
        ]

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        tp8, dpa = pool.map(build, (False, True))
    return {"tp8": tp8, "dpa": dpa}


def _counted(modules, draft):
    return collections.Counter(
        (m.kind, m.dims, m.fmt, m.act, m.ranks) for m in modules if m.draft == draft
    )


def test_the_v4_pro_dspark_at_tp8_classifies_every_module(built):
    modules = built["tp8"]

    assert not [m.name for m in modules if m.kind == "unclassified"]
    # The pass over the target's rows: the first stage's main_proj over the
    # three joined taps and main_norm, then each stage's whole QKV A
    # projection, KV norm and rotation of its 64 rope dims, and the copies to
    # its window's two planes, 512 fp8 and 64 bf16 elements a row, the last
    # 128 + 5 rows of a request at most.
    assert _counted(modules, CONTEXT) == {
        ("gemm", (7168, 21504), "fp8", "fp8", 1): 1,
        ("norm", (7168,), "bf16", "bf16", 1): 1,
        ("gemm", (2048, 7168), "fp8", "fp8", 1): 3,
        ("norm", (512,), "bf16", "bf16", 1): 3,
        ("rotary", (64,), "bf16", "bf16", 1): 3,
        ("window_write", (512, 128 + 5), "bf16", "bf16", 1): 3,
        ("window_write", (64 * 2, 128 + 5), "bf16", "bf16", 1): 3,
    }
    draft = _counted(modules, 5)
    # The block of 5: each stage's two mixes, its attention over the block
    # and the window of 128 at fp8, 16 heads of 512 a rank, and its linears,
    # norms and experts as the target's.
    assert draft["mhc", (4, 7168), "bf16", "bf16", 1] == 6
    assert draft["block_attention", (16, 512, 128), "fp8", "bf16", 1] == 3
    assert not [k for k in draft if k[0] == "sparse_attention"]
    assert draft["gemm", (2048, 7168), "fp8", "fp8", 1] == 3
    assert draft["gemm", (8192, 1536), "fp8", "fp8", 1] == 3
    assert draft["gemm", (7168, 2048), "fp8", "fp8", 8] == 3
    assert draft["norm", (1536,), "bf16", "bf16", 1] == 3
    assert draft["norm", (512,), "bf16", "bf16", 1] == 3
    assert sum(n for k, n in draft.items() if k[0] == "moe") == 3
    # The last stage's reduction and norm on every block row, the target's
    # embedding and LM head, an eighth of the vocabulary a rank, the sampler
    # over the whole of it, and the confidence head.
    assert draft["hc_head", (4, 7168), "bf16", "bf16", 1] == 1
    assert draft["norm", (7168,), "bf16", "bf16", 1] == 1
    assert draft["embedding", (7168,), "bf16", "bf16", 8] == 1
    assert draft["lm_head", (16160, 7168), "bf16", "bf16", 8] == 1
    assert draft["markov", (129280, 512, 5), "bf16", "bf16", 1] == 1
    assert draft["gemm", (1, 7680), "bf16", "bf16", 1] == 1
    assert sum(draft.values()) == 48


def test_under_dp_attention_a_stage_attends_at_every_head_on_an_unsharded_head(
    built,
):
    modules = built["dpa"]
    draft = _counted(modules, 5)

    assert not [m.name for m in modules if m.kind == "unclassified"]
    assert draft["block_attention", (128, 512, 128), "fp8", "bf16", 1] == 3
    assert draft["lm_head", (129280, 7168), "bf16", "bf16", 1] == 1
    assert draft["embedding", (7168,), "bf16", "bf16", 1] == 1


def test_a_v4_prefill_writes_each_requests_last_rows_to_the_window(built):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    # 4096 rows of one request, of which 133 are kept, and all 100 of another.
    rows = RequestShape(4096, 4096, False), RequestShape(100, 100, False)
    cost = StepRooflineBackend(spec, built["tp8"]).price(
        BatchView(rows, produces_output=True)
    )
    [write] = [t.seconds for t in cost.terms if t.name.endswith("window_write")]
    # Each plane's copy, a launch of its own, reads and writes its row.
    planes = [Work({}, (133 + 100) * 2 * row) for row in (512, 64 * 2)]
    assert write == pytest.approx(3 * sum(_module(w, spec) for w in planes))


def test_a_v4_verify_step_prices_the_kv_pass_and_the_blocks_attention_by_hand(
    built,
):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    # One request verifying 5 drafts at 4096: the KV pass on its 6 rows, a
    # block of 5 after them.
    verify = BatchView((RequestShape(6, 4096, True),), produces_output=True)
    cost = StepRooflineBackend(spec, built["tp8"]).price(verify)
    target = {t.name: t.seconds for t in cost.terms}
    draft = {t.name: t.seconds for t in cost.draft_terms}

    def passes(*widths):
        return sum(_module(Work({}, elementwise(6 * w).bytes), spec) for w in widths)

    assert {n: s for n, s in target.items() if n.startswith("draft_kv ")} == (
        pytest.approx(
            {
                "draft_kv roofline.gemm": _module(
                    gemm(6, 7168, 21504, "fp8", "fp8"), spec
                )
                + 3 * _module(gemm(6, 2048, 7168, "fp8", "fp8"), spec),
                "draft_kv roofline.norm": passes(7168, 512, 512, 512),
                "draft_kv roofline.rotary": passes(64, 64, 64),
                "draft_kv roofline.window_write": 3
                * sum(_module(Work({}, 6 * 2 * row), spec) for row in (512, 64 * 2)),
            }
        )
    )
    # Each stage's 16 heads score the block's 5 queries against the window's
    # 128 keys and the block's 5, and sum as many values, at 512 in bf16; Q
    # read and O written, and the block's keys, in bf16, each window key once
    # in fp8.
    attention = Work(
        {"bf16": 4 * 16 * 512 * 5 * (128 + 5)}, 5 * 33 * 512 * 2 + 128 * 512
    )
    # The reduction reads the block's 4 residual copies of each row and
    # writes the row, by its fp32 gates over all of them.
    reduction = Work(
        {"bf16": 2 * 5 * 4 * 4 * 7168}, 5 * 5 * 7168 * 2 + 4 * 4 * 7168 * 4
    )
    assert draft["draft roofline.block_attention"] == pytest.approx(
        3 * _module(attention, spec)
    )
    assert draft["draft roofline.hc_head"] == pytest.approx(_module(reduction, spec))
    assert min(draft.values()) > 0
    print(
        "\nDeepSeek-V4-Pro TP8 DSpark 5, one 6-row verify at 4096: draft "
        + "; ".join(f"{n} {s * 1e6:.2f} us" for n, s in draft.items())
    )
