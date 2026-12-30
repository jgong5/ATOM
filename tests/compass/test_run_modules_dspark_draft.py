# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A standalone DSpark draft under the step roofline: MiniMax-M3.1's.

Its block attention at each KV head over the block and the context before
it, the target's LM head on every row of its block, and its sampler over the
whole vocabulary those logits gather to are checked against a count by hand,
once memory-bound and once compute-bound. MiniMax-M3's config at TP4 under
its DSpark draft of 7 builds on the meta device with the draft, every module
classified; a verify step prices the draft's block apart and its KV pass over
the target's rows in the target's time; a P/D producer keeps that pass alone,
and a pipeline stage but the last builds no drafter. An MXFP8 draft's KV pass
is one GEMM and one cache write over its layers. A GQA draft's attention
multiplies in fp8 where ATOM casts Q to an fp8 pool. The build owns its
process because the driverless declarations are process-global.
"""

import collections
import dataclasses
import json
import os
import pathlib
import subprocess
import sys

import pytest
from test_backend_step_roofline_v4 import BOUND, _module, view
from test_run_modules_refused_modes import MXFP8

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, allgather, elementwise, gemm
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import (
    CONTEXT,
    Module,
    StepRooflineBackend,
)

TREE = pathlib.Path(__file__).resolve().parents[2]
MI355X = TREE / "tests" / "compass" / "machines" / "mi355x-node1.json"
#: MiniMax-M3's published text config at its widths, cut to two layers that
#: attend densely, each with a dense MLP. Its text config names no type and
#: loads as Mixtral's.
M3 = {
    "architectures": ["MiniMaxM3SparseForCausalLM"],
    "model_type": "mixtral",
    "hidden_size": 6144,
    "dense_intermediate_size": 12288,
    "intermediate_size": 3072,
    "num_attention_heads": 64,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_hidden_layers": 2,
    "moe_layer_freq": [0, 0],
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "hidden_act": "swigluoai",
    "swiglu_alpha": 1.702,
    "swiglu_limit": 7.0,
    "partial_rotary_factor": 0.5,
    "rope_theta": 5000000,
    "rms_norm_eps": 1e-6,
    "vocab_size": 200064,
    "max_position_embeddings": 1048576,
    "sparse_attention_config": {
        "sparse_index_dim": 128,
        "sparse_num_index_heads": 4,
        "sparse_topk_blocks": 16,
        "sparse_block_size": 128,
        "sparse_score_type": "max",
        "sparse_local_block": 1,
        "sparse_attention_freq": [0, 0],
    },
    "torch_dtype": "bfloat16",
}

#: A draft of block width 3: 4 heads of 8 over 2 KV heads, attending the
#: whole context and over a window of 5, in fp8; the target's LM head on a
#: vocabulary shard of 16 over 2 ranks; the sampler at rank 4 over the whole
#: vocabulary of 32; and its KV pass's projection of the target's rows.
WHOLE = Module("draft.attn", "block_attention", (4, 8, 0, 2), "fp8", draft=3)
WINDOW = Module("draft.attn", "block_attention", (4, 8, 5, 2), "fp8", draft=3)
#: The same read where ATOM casts Q to the pool's fp8.
CAST = dataclasses.replace(WHOLE, act="fp8")
DRAFTER = [
    Module("draft.head", "lm_head", (16, 8), ranks=2, draft=3),
    Module("draft.markov", "markov", (32, 4, 3), draft=3),
    Module("draft.kv", "gemm", (24, 8), draft=CONTEXT),
]
TARGET = Module("proj", "gemm", (8, 8))


def _sides(modules, step, spec):
    """The target's terms and the draft's, each by name."""
    cost = StepRooflineBackend(spec, modules).price(step)
    return [
        {t.name: t.seconds for t in terms} for terms in (cost.terms, cost.draft_terms)
    ]


def _attention(contexts, window, fmt):
    """The block attention by hand, one block of 3 for each context: 4 heads
    score each key at 8 and sum values at 8, in `fmt` over the fp8 cache; Q
    read and O written in bf16, and K and V of each attended key, the block's
    3 and the context's, read once at each of 2 KV heads in fp8."""
    held = [min(c, window) if window else c for c in contexts]
    keys = sum(3 * (h + 3) for h in held)
    q = 3 * len(contexts)
    return Work({fmt: 4 * 4 * 8 * keys}, q * 2 * 4 * 8 * 2 + (sum(held) + q) * 32)


@BOUND
def test_a_decode_drafts_a_block_at_each_kv_head_on_the_targets_head(spec):
    # Two decode rows of 2, at contexts 3 and 9: the target and the KV pass on
    # their 4 tokens, a block of 3 for each row, every row of it sampling.
    step = view((2, 3, True), (2, 9, True))
    for attention, window, fmt in (
        (WHOLE, 0, "bf16"),
        (WINDOW, 5, "bf16"),
        (CAST, 0, "fp8"),
    ):
        target, draft = _sides([TARGET, attention, *DRAFTER], step, spec)

        assert target == pytest.approx(
            {
                "roofline.gemm": _module(gemm(4, 8, 8), spec),
                "draft_kv roofline.gemm": _module(gemm(4, 24, 8), spec),
            }
        )
        # The LM head's 6 rows on the shard, the logits gathered over 2 ranks;
        # each position samples 2 rows over the table of 32 at rank 4.
        head = gemm(6, 16, 8) + allgather(2, 6 * 16 * 2 * 2)
        position = Work({"bf16": 2 * 2 * 32 * 4}, (32 * 4 + 2 * 32 + 2 * 4) * 2)
        assert draft == pytest.approx(
            {
                "draft roofline.block_attention": _module(
                    _attention([3, 9], window, fmt), spec
                ),
                "draft roofline.lm_head": _module(head, spec),
                "draft roofline.markov": _module(position + position + position, spec),
            }
        )


@BOUND
def test_a_middle_chunk_drafts_no_block_and_samples_on_no_head(spec):
    # It samples nothing: no block, and the KV pass over its 5 rows is the
    # draft's.
    middle = BatchView((RequestShape(5, 20, False),), produces_output=False)
    target, draft = _sides([TARGET, WHOLE, *DRAFTER], middle, spec)

    assert target == pytest.approx({"roofline.gemm": _module(gemm(5, 8, 8), spec)})
    assert draft == pytest.approx(
        {
            "draft roofline.block_attention": 0.0,
            "draft roofline.lm_head": 0.0,
            "draft roofline.markov": 0.0,
            "draft roofline.gemm": _module(gemm(5, 24, 8), spec),
        }
    )


#: The draft's config: M3.1-Flash's published DSpark draft cut to two layers
#: over M3's widths, tapping both target layers, with its confidence head.
DRAFT = {
    k: M3[k]
    for k in (
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "swiglu_alpha",
        "swiglu_limit",
        "partial_rotary_factor",
        "rope_theta",
        "rms_norm_eps",
        "vocab_size",
        "max_position_embeddings",
        "torch_dtype",
    )
} | {
    "architectures": ["DSparkMiniMaxDraftModel"],
    "model_type": "mixtral",
    "num_hidden_layers": 2,
    "dspark_target_layer_ids": [0, 1],
    "dspark_ffn_hidden_size": 3072,
    "mask_token_id": M3["vocab_size"] - 1,
    "dspark_markov_rank": 256,
    "enable_confidence_head": True,
}

BUILD = """
import json, sys
root = sys.argv[1]
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "fp8", "--method", "dspark", "--draft-model",
        root + "/draft", "--num-speculative-tokens", "7"]
config, tree = _build(root + "/model", 4, args, "gfx950", root)
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import StepRooflineBackend
from compass.engines.atom.run import modules as walker
from compass.cost.spec import MachineSpec
held = set(config.compilation_config.static_forward_context)
draft = walker.drafter(config)
kept = set(config.compilation_config.static_forward_context) == held
built = walker.walk(tree, draft)
spec = MachineSpec.from_mapping(json.loads(open(sys.argv[2]).read()))
roofline = StepRooflineBackend(spec, built)
verify = RequestShape(8, 4096, True)
steps = {
    "verify-1": BatchView((verify,), produces_output=True),
    "verify-16": BatchView((verify,) * 16, produces_output=True),
    "prefill": BatchView((RequestShape(4096, 4096, False),), produces_output=True),
    "middle": BatchView((RequestShape(4096, 4096, False),), produces_output=False),
}
priced = {}
for name, step in steps.items():
    cost = roofline.price(step)
    priced[name] = [{t.name: t.seconds for t in terms}
                    for terms in (cost.terms, cost.draft_terms)]
def listed(modules):
    return [[m.name, m.draft, m.kind, list(m.dims), m.fmt, m.ranks] for m in modules]
config.kv_transfer_config = {"kv_role": "kv_producer", "kv_connector": "mooncake"}
producer = walker.walk(tree, draft)
walker._last_stage = lambda: False
staged = walker.drafter(config) is None
print(json.dumps({"kept": kept, "modules": listed(built), "priced": priced,
                  "producer": listed(producer), "staged": staged}))
"""


#: The Kimi-K3 GQA DSpark draft RadixArk publishes, cut to one layer.
GQA = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "dflash_config": {"mask_token_id": 163824, "target_layer_ids": [0, 1]},
    "head_dim": 64,
    "hidden_size": 7168,
    "intermediate_size": 14336,
    "num_attention_heads": 64,
    "num_hidden_layers": 1,
    "num_key_value_heads": 16,
    "markov_rank": 256,
    "markov_head_type": "vanilla",
    "vocab_size": 163840,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-5,
    "torch_dtype": "bfloat16",
}
#: Its block attention's products' format, then with the sliding-window read of
#: Kimi-K3.1's draft in its read's place.
READS = """
import json, sys
root, gfx = sys.argv[1:]
from compass.engines.atom.run.modules import _build, drafter, walk
args = ["--kv_cache_dtype", "fp8", "--method", "dspark", "--draft-model",
        root + "/draft", "--num-speculative-tokens", "7"]
config, tree = _build(root + "/model", 4, args, gfx, root)
draft = drafter(config)
def acts():
    return [m.act for m in walk(tree, draft) if m.kind == "block_attention"]
found = acts()
from atom.model_ops.attentions.dspark_block_attn import DSparkGQAWindowBlockAttention
draft.layers[0].self_attn.block_attn = object.__new__(DSparkGQAWindowBlockAttention)
print(json.dumps(found + acts()))
"""


def _built(root, build, draft, *argv):
    for name, config in ("model", M3), ("draft", draft):
        (root / name).mkdir()
        (root / name / "config.json").write_text(json.dumps(config))
    done = subprocess.run(
        [sys.executable, "-c", build, str(root), *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE), "ATOM_MONO_ENABLE": "0"},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("m31_dspark")
    return _built(root, BUILD, DRAFT, str(MI355X))


@pytest.mark.parametrize("gfx, act", [("gfx950", "fp8"), ("gfx942", "bf16")])
def test_a_gqa_draft_multiplies_in_fp8_where_atom_casts_q_to_its_pool(
    gfx, act, tmp_path
):
    # The sliding-window read never casts Q.
    assert _built(tmp_path, READS, GQA, gfx) == [act, "bf16"]


@pytest.mark.parametrize("gfx", ["gfx950", "gfx942", "gfx1250"])
def test_the_m3_draft_multiplies_in_fp8_over_an_fp8_cache_on_every_arch(gfx, tmp_path):
    script = READS.split("from atom.model_ops")[0] + "print(json.dumps(found))"
    assert _built(tmp_path, script, DRAFT, gfx) == ["fp8", "fp8"]


def _counted(modules):
    return collections.Counter(
        (draft, kind, tuple(dims), fmt, ranks)
        for _, draft, kind, dims, fmt, ranks in modules
    )


def test_an_mxfp8_m31_draft_writes_every_layers_k_and_v_in_one_launch(tmp_path):
    fp8 = {**DRAFT, "quantization_config": MXFP8}
    built = _built(tmp_path, BUILD, fp8, str(MI355X))
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    context = {k: n for k, n in _counted(built["modules"]).items() if k[0] == CONTEXT}

    # Past `fc` and its norm, which writes the fp8 the next reads, one GEMM over
    # two layers' K and V rows, 256 a layer, and one launch that norms each
    # K, rotates and writes them.
    assert context == {
        (CONTEXT, "gemm", (1536, 12288), "bf16", 1): 1,
        (CONTEXT, "norm", (6144, 6144), "bf16", 1): 1,
        (CONTEXT, "gemm", (512, 6144), "fp8", 1): 1,
        (CONTEXT, "rotary", (2 * (64 + 128),), "bf16", 1): 1,
    }
    target, _ = built["priced"]["prefill"]
    kv = gemm(4096, 512, 6144, a="fp8", b="fp8")
    write = Work({}, elementwise(4096 * 384).bytes + 4096 * 512 * 3)
    assert target["draft_kv roofline.gemm"] == pytest.approx(
        _module(gemm(4096, 1536, 12288), spec) + _module(kv, spec)
    )
    assert target["draft_kv roofline.rotary"] == pytest.approx(_module(write, spec))
    # The block still runs each layer's whole projection, in fp8.
    assert _counted(built["modules"])[7, "gemm", (2304, 6144), "fp8", 1] == 2


def test_the_m31_dspark_draft_at_tp4_classifies_every_module(built):
    found = _counted(built["modules"])
    draft = collections.Counter({k: n for k, n in found.items() if k[0] == 7})
    context = collections.Counter({k: n for k, n in found.items() if k[0] == CONTEXT})

    assert built["kept"]
    assert not [m for m in built["modules"] if m[2] == "unclassified"]
    # The pass over the target's rows: fc over the two joined taps and its
    # norm, then each layer's QKV projection (16 heads and one KV head of 128
    # a rank), and one launch of its K norm and rotation. fc is column-parallel since upstream PR
    # 4300: a rank computes 6144 / 4 of its output columns, which
    # `context_fc_out` all-gathers outside any module.
    assert context == {
        (CONTEXT, "gemm", (1536, 12288), "bf16", 1): 1,
        (CONTEXT, "norm", (6144,), "bf16", 1): 1,
        (CONTEXT, "gemm", (2304, 6144), "bf16", 1): 2,
        (CONTEXT, "rotary", (64 + 128,), "bf16", 1): 2,
    }
    # The block of 7: each layer's attention over the whole context at its
    # one KV head, its QKV, output and MLP linears, the output and down
    # projections all-reduced over TP4, its two input norms, the one launch of
    # its Q and K norms and rotation, and SwiGLU; the
    # final norm; the target's embedding and LM head, a quarter of the
    # vocabulary a rank; the sampler over all of it; the confidence head.
    assert draft[7, "block_attention", (16, 128, 0, 1), "fp8", 1] == 2
    assert draft[7, "gemm", (2304, 6144), "bf16", 1] == 2
    assert draft[7, "gemm", (6144, 2048), "bf16", 4] == 2
    assert draft[7, "gemm", (1536, 6144), "bf16", 1] == 2
    assert draft[7, "gemm", (6144, 768), "bf16", 4] == 2
    assert draft[7, "act", (768,), "bf16", 1] == 2
    assert draft[7, "norm", (6144,), "bf16", 1] == 5
    assert draft[7, "rotary", (64 + 2 * 128,), "bf16", 1] == 2
    assert draft[7, "embedding", (6144,), "bf16", 4] == 1
    assert draft[7, "lm_head", (50016, 6144), "bf16", 4] == 1
    assert draft[7, "markov", (200064, 256, 7), "bf16", 1] == 1
    assert draft[7, "gemm", (1, 6400), "bf16", 1] == 1
    assert sum(draft.values()) == 23


def test_a_verify_step_prices_the_block_apart_and_the_kv_pass_in_the_targets_time(
    built,
):
    priced = built["priced"]
    target = {name: sum(terms[0].values()) for name, terms in priced.items()}
    draft = {name: sum(terms[1].values()) for name, terms in priced.items()}

    for terms, drafts in priced.values():
        assert all(n.startswith(("roofline.", "draft_kv roofline.")) for n in terms)
        assert drafts and all(n.startswith("draft roofline.") for n in drafts)
    for name in ("verify-1", "verify-16", "prefill"):
        kv = {n: s for n, s in priced[name][0].items() if n.startswith("draft_kv ")}
        assert set(kv) == {
            "draft_kv roofline.gemm",
            "draft_kv roofline.norm",
            "draft_kv roofline.rotary",
        }
        assert min(kv.values()) > 0
        blocks = priced[name][1]
        sampled = ("block_attention", "lm_head", "markov")
        assert min(blocks[f"draft roofline.{k}"] for k in sampled) > 0
    assert 0 < draft["verify-1"] < draft["verify-16"]
    # A middle chunk samples nothing: no block, and the KV pass is the draft's.
    middle = priced["middle"]
    assert not [n for n in middle[0] if n.startswith("draft_kv ")]
    assert {n for n, s in middle[1].items() if s} == {
        "draft roofline.gemm",
        "draft roofline.norm",
        "draft roofline.rotary",
    }
    assert target["middle"] < target["prefill"]


def test_the_m3_drafts_rotary_embedding_writes_k_and_v_on_both_passes(built):
    # Each layer norms, rotates 64 dims and writes K and V of 128 at the rank's
    # one KV head, read in bf16 and stored in fp8, in one launch: the target's 8
    # rows, their K normed alone, then the block's 7.
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    target, draft = built["priced"]["verify-1"]
    for terms, name, rows, normed in (target, "draft_kv", 8, 1), (draft, "draft", 7, 2):
        write = Work({}, rows * ((64 + normed * 128) * 4 + 2 * 128 * 3))
        assert terms[f"{name} roofline.rotary"] == pytest.approx(
            2 * _module(write, spec)
        )
        assert f"{name} roofline.kv_write" not in terms


@BOUND
def test_a_producers_kv_pass_is_the_targets_and_its_draft_stated_at_0_s(spec):
    # A producer's drafter holds its KV pass alone: a prefill that samples
    # prices it in the target's time and still states the draft, at 0 s.
    target, draft = _sides(
        [TARGET, DRAFTER[-1]],
        BatchView((RequestShape(5, 20, False),), produces_output=True),
        spec,
    )

    assert target == pytest.approx(
        {
            "roofline.gemm": _module(gemm(5, 8, 8), spec),
            "draft_kv roofline.gemm": _module(gemm(5, 24, 8), spec),
        }
    )
    assert draft == {"draft roofline.gemm": 0.0}


def test_a_producer_writes_the_drafts_kv_alone_and_a_stage_but_the_last_none(built):
    producer, served = _counted(built["producer"]), _counted(built["modules"])
    context = {k: n for k, n in served.items() if k[0] == CONTEXT}

    assert context and [k for k in served if k[0] > 0]
    assert not [k for k in producer if k[0] > 0]
    assert {k: n for k, n in producer.items() if k[0] == CONTEXT} == context
    assert built["staged"]
