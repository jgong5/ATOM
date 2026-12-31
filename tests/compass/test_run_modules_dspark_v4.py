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
from test_backend_step_roofline_v4 import _module, machine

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
    # Its draft cannot sample, so the ratio rule asked for stays off.
    flags = {"ATOM_MONO_ENABLE": "0", "ATOM_SPEC_LOSSLESS_SAMPLING": "1"}

    def build(dpa, kv):
        home = root / f"{kv}-{dpa}"
        (home / "model").mkdir(parents=True)
        (home / "model" / "config.json").write_text(json.dumps(V4))
        script = BUILD.replace('"fp8"', f'"{kv}"')
        done = subprocess.run(
            [sys.executable, "-c", script, str(home), str(int(dpa))],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE), **flags},
        )
        assert done.returncode == 0, done.stderr[-4000:]
        return [
            Module(**{k: tuple(v) if isinstance(v, list) else v for k, v in m.items()})
            for m in json.loads(done.stdout.splitlines()[-1])
        ]

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        builds = pool.map(build, (False, True, False), ("fp8", "fp8", "bf16"))
    return dict(zip(("tp8", "dpa", "bf16"), builds))


def _counted(modules, draft):
    return collections.Counter(
        (m.kind, m.dims, m.fmt, m.act, m.ranks) for m in modules if m.draft == draft
    )


def test_the_v4_pro_dspark_at_tp8_classifies_every_module(built):
    modules = built["tp8"]

    assert not [m.name for m in modules if m.kind == "unclassified"]
    # The pass over the target's rows: the first stage's main_proj over the
    # three joined taps and main_norm, then each stage's whole QKV A
    # projection, KV norm and rotation of its 64 rope dims, its 512 bf16
    # values packed into two planes, and the copies to its window's, 512 fp8 and
    # 64 bf16 elements a row, the last 128 + 5 rows of a request at most.
    assert _counted(modules, CONTEXT) == {
        ("gemm", (7168, 21504), "fp8", "fp8", 1): 1,
        ("norm", (7168,), "bf16", "bf16", 1): 1,
        ("gemm", (2048, 7168), "fp8", "fp8", 1): 3,
        ("norm", (512,), "bf16", "bf16", 1): 3,
        ("rotary", (64,), "bf16", "bf16", 1): 3,
        ("hc_mix", (512, (512 + 64 * 2) // 2), "bf16", "bf16", 1): 3,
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
    assert draft["norm", (1536, 1536), "bf16", "bf16", 1] == 3  # Q, written fp8
    assert draft["norm", (512,), "bf16", "bf16", 1] == 3
    assert sum(n for k, n in draft.items() if k[0] == "moe") == 3
    assert draft["launch", (), "bf16", "bf16", 1] == 3  # each stage's top k
    # The last stage's reduction and norm on every block row, the target's
    # embedding and LM head, an eighth of the vocabulary a rank, the sampler
    # over the whole of it, and the confidence head.
    assert draft["hc_head", (4, 7168), "bf16", "bf16", 1] == 1
    assert draft["norm", (7168,), "bf16", "bf16", 1] == 1
    assert draft["embedding", (7168,), "bf16", "bf16", 8] == 1
    assert draft["lm_head", (16160, 7168), "bf16", "bf16", 8] == 1
    assert draft["markov", (129280, 512, 5), "bf16", "bf16", 1] == 1
    assert draft["gemm", (1, 7680), "bf16", "bf16", 1] == 1
    # Each stage's attention output, rotated back into the fp8 its `wo_a` reads.
    assert draft["hc_mix", (16 * 512, 16 * 512 // 2), "bf16", "bf16", 1] == 3
    # A list of the window's 128 slots and the block's 5 a row, an int32 each.
    assert draft["launch", (2 * (128 + 5), 4), "bf16", "bf16", 1] == 1
    assert sum(draft.values()) == 55


@pytest.mark.parametrize("kv", ["tp8", "bf16"])
def test_a_v4_block_writes_its_rows_index_lists_in_one_launch(built, kv):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    prompt = RequestShape(512, 1024, False)
    modules = [m for m in built[kv] if not m.name.endswith(".topk")]
    # 540 bytes a row of 5 a request: 2,700 lie under a launch's floor.
    for rows, produces, written in (
        ((RequestShape(6, 1024, True),) * 8, True, 21600),
        ((RequestShape(6, 1024, True),), True, 2700),
        ((prompt,), True, 2700),
        ((prompt,), False, 0),  # a chunk drafts nothing
    ):
        step = BatchView(rows, produces_output=produces)
        terms = StepRooflineBackend(spec, modules).price(step).draft_terms
        lists = sum(t.seconds for t in terms if t.name == "draft roofline.launch")
        want = _module(Work({}, written), spec) if written else 0
        assert lists == pytest.approx(want)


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
    spec = machine(1e18)  # bound by bytes
    writes = [m for m in built["tp8"] if m.kind == "window_write"]
    # 4096 rows of one request, of which 133 are kept, and all 100 of another.
    rows = RequestShape(4096, 4096, False), RequestShape(100, 100, False)
    cost = StepRooflineBackend(spec, writes).price(
        BatchView(rows, produces_output=True)
    )
    terms = {t.name: t.seconds for t in cost.terms}
    # The target's three layers keep the window's 128 of the first.
    for name, kept in ("draft_kv roofline", 133), ("roofline", 128):
        planes = [Work({}, (kept + 100) * 2 * row) for row in (512, 64 * 2)]
        assert terms[f"{name}.window_write"] == (
            pytest.approx(3 * sum(_module(w, spec) for w in planes))
        )


@pytest.mark.parametrize("kv, target, stage", [("tp8", 640, 640), ("bf16", 1024, 0)])
def test_a_v4_decodes_kv_norm_writes_the_window(built, kv, target, stage):
    # In its launch: both planes of a row at fp8, or its 512 bf16 values. A
    # DSpark stage writes no bf16 window from the block, and the pass over the
    # target's rows writes either apart.
    norms = {(m.draft, m.write) for m in built[kv] if m.name.endswith(".kv_norm")}
    assert norms == {(0, (target, 0)), (5, (stage, 0)), (CONTEXT, (0, 0))}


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

    def fp8(n, k):  # quantizes its input in a launch of its own, read bf16
        own = Work({}, 6 * k, launches=1)
        return _module(gemm(6, n, k, "fp8", "fp8") + own, spec)

    def passes(*widths):
        return sum(_module(Work({}, elementwise(6 * w).bytes), spec) for w in widths)

    assert {n: s for n, s in target.items() if n.startswith("draft_kv ")} == (
        pytest.approx(
            {
                "draft_kv roofline.gemm": fp8(7168, 21504) + 3 * fp8(2048, 7168),
                "draft_kv roofline.norm": passes(7168, 512, 512, 512),
                "draft_kv roofline.rotary": passes(64, 64, 64),
                "draft_kv roofline.hc_mix": 3
                * _module(Work({}, 6 * (512 * 2 + 512 + 64 * 2)), spec),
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
    # The block's window rows, 640 bytes each, in the KV norms' own launches,
    # and the Q norms' output in fp8.
    norms = [(1536, -1536)] * 3 + [(512, 640)] * 3 + [(7168, 0)]
    assert draft["draft roofline.norm"] == pytest.approx(
        sum(_module(Work({}, 5 * (n * 4 + kept)), spec) for n, kept in norms)
    )
    assert "draft roofline.window_write" not in draft
    assert draft["draft roofline.hc_head"] == pytest.approx(_module(reduction, spec))
    assert min(draft.values()) > 0
    print(
        "\nDeepSeek-V4-Pro TP8 DSpark 5, one 6-row verify at 4096: draft "
        + "; ".join(f"{n} {s * 1e6:.2f} us" for n, s in draft.items())
    )


def test_a_bf16_stage_passes_its_kv_through_fp8_once_a_pass(built):
    """`_fake_fp8_e4m3_inplace`, eager: a launch an operator, on the 448 values of a
    KV row that do not rotate, and a scale a block of 64 of them."""
    # A compiled step runs them eagerly too, none fused into another kernel.
    faked = [m for m in built["bf16"] if ".fake_fp8." in m.name]
    assert len(faked) == 2 * 3 * 13 and not any(m.eager for m in faked)
    kv, scale = 448 * 2, 7 * 2  # bytes in bf16; fp8 takes half
    copies = [kv + kv] * 3 + [kv + scale]  # abs, clamp, copy_; amax
    scales = [scale + scale] * 5  # clamp_min, div, log2, ceil, exp2
    casts = [kv + kv // 2] * 2 + [kv + scale + kv] * 2  # to fp8, back; div, mul
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    # One request verifying 5 drafts: its 6 rows, then a block of 5.
    verify = BatchView((RequestShape(6, 4096, True),), produces_output=True)
    # A prompt past the window's 128 rows passes every row through.
    prefill = BatchView((RequestShape(4096, 4096, False),), produces_output=True)

    def trips(build, step=verify):
        held = [m for m in built[build] if ".fake_fp8." in m.name or m.draft == CONTEXT]
        cost = StepRooflineBackend(spec, held).price(step)
        terms = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}
        return [terms.get(f"{n} roofline.hc_mix", 0) for n in ("draft_kv", "draft")]

    def stages(rows):
        launches = (Work({}, rows * b) for b in copies + scales + casts)
        return 3 * sum(_module(w, spec) for w in launches)

    assert trips("bf16") == pytest.approx([stages(6), stages(5)])
    assert trips("bf16", prefill) == pytest.approx([stages(4096), stages(5)])
    # Beside an fp8 window, the pack into its two planes alone.
    pack = 3 * _module(Work({}, 6 * (512 * 2 + 512 + 64 * 2)), spec)
    assert trips("tp8") == pytest.approx([pack, 0])


@pytest.mark.parametrize("build", ["tp8", "bf16"])
def test_a_v4_layer_rotates_its_output_back_and_a_bf16_stage_joins_its_window(
    built, build
):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    # Two requests, each verifying 5 drafts, then a block of 5 each.
    verify = BatchView((RequestShape(6, 4096, True),) * 2, produces_output=True)
    held = [
        m
        for m in built[build]
        if m.kind == "hc_mix" and m.draft != CONTEXT and ".fake_fp8." not in m.name
    ]
    cost = StepRooflineBackend(spec, held).price(verify)

    def launch(rows, width):
        return _module(Work({}, rows * width), spec)

    # 16 heads of 512, read in bf16 and written in the fp8 `wo_a` reads.
    target, stage = (launch(rows, 16 * 512 * 3) for rows in (2 * 6, 2 * 5))
    if build == "bf16":
        # Each request's window of 128 rows of 512 zeroed, then copied from the
        # ring, then read and written with the block's 5.
        row = 512 * 2
        stage += launch(2 * 128, row) + launch(2 * 128, 2 * row)
        stage += launch(2 * (128 + 5), 2 * row)
    assert [t.seconds for t in (*cost.terms, *cost.draft_terms)] == pytest.approx(
        [3 * target, 3 * stage]
    )
