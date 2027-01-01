# SPDX-License-Identifier: MIT
"""The published Qwen3.8-27B's meta build, walked at TP1 and TP2, classifies
every module, each at its rank's shapes.

The build is ATOM's own model class on the meta device, as the simulated
runner builds it, at a peerless group of the width; it owns its process
because the driverless declarations are process-global.
"""

import collections
import dataclasses
import json
import os
import pathlib
import subprocess
import sys

import pytest
import test_backend_step_roofline_mla as mla
from test_run_modules_minimax_m3 import M3, MXFP4

from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec import MachineSpec
from compass.cost.work import Module
from compass.pricing.roofline.step_roofline import StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = pathlib.Path(__file__).with_name("qwen3_5_27b_config.json")

BUILD = """
import inspect, json, pathlib, sys, torch
tp, root = int(sys.argv[1]), pathlib.Path(sys.argv[2])
gfx, kv, drafts = sys.argv[3], sys.argv[4], int(sys.argv[5])
from compass.engines.atom.capture import driverless
driverless.install(str(root), gfx)
from aiter.dist.parallel_state import GroupCoordinator
# ATOM fuses a Gemma norm with its all-reduce where aiter's method names this.
gemma = [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY) for n in sys.argv[6:]]
per_group = GroupCoordinator.fused_allreduce_rmsnorm_quant_per_group
per_group.__signature__ = inspect.Signature(gemma)
driverless.group(tp, 1)
from atom.config import Config, SpeculativeConfig, set_current_atom_config
config = Config(
    model=str(root / "model"),
    tensor_parallel_size=tp,
    load_dummy="empty",
    kv_cache_dtype=kv,
)
set_current_atom_config(config)
from atom.models.registry import support_model_arch_dict
from atom.utils import resolve_obj_by_qualname
from compass.engines.atom.runner.overrides import FactoriesOnMeta
from compass.engines.atom.run.modules import walk
model = support_model_arch_dict[config.hf_config.architectures[0]]
torch.set_default_dtype(config.torch_dtype)
with FactoriesOnMeta():
    tree = resolve_obj_by_qualname(model)(config)
if drafts:
    config.speculative_config = object.__new__(SpeculativeConfig)
    config.speculative_config.num_speculative_tokens = drafts
walked = walk(tree)
print(json.dumps([[m.act, *m.backends] for m in walked if m.kind == "attention"]))
print(json.dumps([[m.kind, m.dims, m.fmt, m.ranks, m.fused] for m in walked]))
"""


#: The products by format of each pass of the MTP drafter's attention on a decode
#: of two requests at its verify width.
DRAFTED = """
import json, sys
root, drafts = sys.argv[1], int(sys.argv[2])
from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec import MachineSpec
from compass.cost.work import _work
from compass.engines.atom.run.modules import _build, drafter, walk
from compass.pricing.roofline.step_roofline import StepRooflineBackend
args = ["--kv_cache_dtype", "fp8", "--method", "mtp"]
args += ["--num-speculative-tokens", sys.argv[2]]
config, tree = _build(root + "/model", 1, args, "gfx950", root)
walked = walk(tree, drafter(config))
[own] = [m for m in walked if m.kind == "attention" and m.passes]
spec = MachineSpec.from_mapping(json.loads(open(sys.argv[3]).read()))
step = BatchView((RequestShape(1 + drafts, 4096, True),) * 2)
passes = StepRooflineBackend(spec, [own])._serial(own, step, True)
print(json.dumps([_work(m, *at, n).flops_by_format for m, at, n, _ in passes]))
"""

#: The all-gather switch after a build, inside one that raises, and after it.
SWITCH = """
import json, os, sys
from compass.engines.atom.capture import driverless
from compass.engines.atom.run.modules import _build
root, seen = sys.argv[1], []
def group(*args):
    seen.append(os.environ["ATOM_USE_CUSTOM_ALL_GATHER"])
    raise ZeroDivisionError
for driverless.group in driverless.group, group:
    try:
        _build(root + "/model", 1, [], "gfx950", root)
    except ZeroDivisionError:
        pass
    seen.append(os.environ.get("ATOM_USE_CUSTOM_ALL_GATHER"))
print(json.dumps(seen))
"""


def _printed(tmp_path, *args, **env):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    lines = _ran([BUILD, args[0], str(tmp_path), *args[1:]], env)
    return [json.loads(line) for line in lines[-2:]]


def _ran(argv, env):
    done = subprocess.run(
        [sys.executable, "-c", *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE), **env},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.splitlines()


def _walked(tp, tmp_path, *gemma):
    formats, walked = _printed(tmp_path, str(tp), "gfx942", "bf16", "0", *gemma)
    assert {act for act, *_ in formats} == {"bf16"}
    return collections.Counter(
        (kind, tuple(dims), fmt, ranks, fused)
        for kind, dims, fmt, ranks, fused in walked
    )


@pytest.mark.parametrize(
    "gfx, drafts, env, formats",
    [
        ("gfx950", "3", {}, ("fp8", "fp8")),
        ("gfx942", "3", {}, ("bf16", "fp8")),
        # Past what the gluon kernel takes, a decode runs unified attention.
        ("gfx950", "4", {}, ("fp8", "bf16")),
        ("gfx950", "0", {"ATOM_AITER_FP8_PREFILL_ATTN": "0"}, ("bf16", "fp8")),
        ("gfx950", "0", {"ATOM_USE_UNIFIED_ATTN": "1"}, ("bf16", "bf16")),
        # No gluon decode there: unified attention, or FlyDSL's where asked for.
        ("gfx1250", "3", {}, ("bf16", "bf16")),
        ("gfx1250", "3", {"ATOM_PA_FLYDSL": "1"}, ("bf16", "fp8")),
        # Past one block of 16 tokens too.
        ("gfx1250", "16", {"ATOM_PA_FLYDSL": "1"}, ("bf16", "fp8")),
    ],
)
def test_an_fp8_cache_is_multiplied_in_the_format_of_the_kernel_dispatched(
    gfx, drafts, env, formats, tmp_path
):
    found = _printed(tmp_path, "1", gfx, "fp8", drafts, **env)[0]
    assert {tuple(m) for m in found} == {("fp8", *formats)}


@pytest.mark.parametrize("drafts, first", [("3", "fp8"), ("4", "bf16")])
def test_a_serial_drafters_first_pass_decodes_in_the_format_of_the_targets_query_length(
    drafts, first, tmp_path
):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    machine = str(CONFIG.with_name("machines") / "mi355x-node1.json")
    passes = json.loads(_ran([DRAFTED, str(tmp_path), drafts, machine], {})[-1])
    q = 1 + int(drafts)
    # Two requests, two products a key at each of 24 heads of 256.
    flops = 2 * 4 * 24 * 256
    keys = q * 4096 - q * (q - 1) // 2
    assert passes == [{first: flops * keys}, {"fp8": flops * 4096}]


@pytest.mark.parametrize("own", [None, "0", "1"])
def test_a_build_leaves_the_all_gather_switch_as_the_process_had_it(
    own, monkeypatch, tmp_path
):
    monkeypatch.delenv("ATOM_USE_CUSTOM_ALL_GATHER", raising=False)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    env = {"ATOM_USE_CUSTOM_ALL_GATHER": own} if own else {}
    assert json.loads(_ran([SWITCH, str(tmp_path)], env)[-1]) == [own, "0", own]


@pytest.mark.parametrize("tp, gemma", [(1, []), (2, []), (2, ["gemma_norm"])])
def test_the_27b_classifies_every_module_at_its_ranks_shapes(tp, gemma, tmp_path):
    text = json.loads(CONFIG.read_text())["text_config"]
    full = text["layer_types"].count("full_attention")
    linear = text["layer_types"].count("linear_attention")
    hidden, inter, layers = 5120, 17408, text["num_hidden_layers"]
    found = _walked(tp, tmp_path, *gemma)

    assert not [m for m in found if m[0] == "unclassified"]
    assert found[("attention", (24 // tp, 4 // tp, 256), "bf16", 1, False)] == full
    assert found[("rotary", (64,), "bf16", 1, False)] == full
    gdn = ("linear_attention", (48 // tp, 16 // tp, 128, 128), "bf16", 1, False)
    assert found[gdn] == linear
    assert found[("conv", (10240 // tp,), "bf16", 1, False)] == linear
    assert found[("act", (inter // tp,), "bf16", 1, False)] == layers
    # The sigmoid gate on the output of a full attention, and of no linear one.
    assert found[("act", (24 * 256 // tp,), "bf16", 1, False)] == full
    # The two row-parallel GEMMs of every layer, the only ones whose output is
    # the hidden width, reduce over the group where no norm does it for them; an
    # attention's and a linear attention's output projection share a shape.
    reduces = 1 if gemma else tp
    rows = {
        d: (n, r)
        for (k, d, _, r, _), n in found.items()
        if k == "gemm" and d[0] == hidden
    }
    assert rows == {
        (hidden, inter // tp): (layers, reduces),
        (hidden, 24 * 256 // tp): (full + linear, reduces),
    }
    assert found[("embedding", (hidden,), "bf16", tp, False)] == 1
    assert found[("lm_head", (248320 // tp, hidden), "bf16", tp, False)] == 1
    # Two norms a layer, the final norm, a q and k norm per attention, and
    # one gated norm per linear attention; where they fuse, each of those of
    # the hidden width but the first reduces its sub-layer's output.
    norms = collections.Counter()
    for (kind, _, _, ranks, fused), n in found.items():
        norms[ranks, fused] += n if kind == "norm" else 0
    fuse = 2 * layers if gemma else 0
    kept = 2 * layers + 1 + 2 * full + linear - fuse
    assert norms == collections.Counter({(1, False): kept, (tp, True): fuse})


MIMO = json.loads((TREE / "tests/compass/mimo_v2_flash_config.json").read_text())
QWEN3_NEXT = json.loads(CONFIG.with_name("qwen3_next_80b_a3b_config.json").read_text())
MIMO.pop("auto_map")
#: MiniMax-M2's published sizes, one layer of them.
M2 = {
    "architectures": ["MiniMaxM2ForCausalLM"],
    "model_type": "mixtral",
    "hidden_size": 3072,
    "intermediate_size": 1536,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rotary_dim": 64,
    "num_hidden_layers": 1,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "vocab_size": 200064,
    "use_qk_norm": True,
    "torch_dtype": "bfloat16",
}


@pytest.mark.parametrize(
    "config, gate",
    [
        (M2, ("model.layers.0.block_sparse_moe.gate", (256, 3072))),
        # Its first layer is dense.
        ({**MIMO, "num_hidden_layers": 2}, ("model.layers.1.mlp.gate", (256, 4096))),
    ],
    ids=["minimax-m2", "mimo-v2-flash"],
)
def test_a_replicated_router_gate_is_a_product_in_fp32(config, gate):
    walked = mla._build("tp4", config)
    assert not [m.name for m in walked if m.kind == "unclassified"]
    [found] = [m for m in walked if m.name.endswith(".gate")]
    facts = found.name, found.dims, found.kind, found.fmt, found.act, found.ranks
    assert facts == (*gate, "gemm", "fp32", "fp32", 1)


#: The passes of each launch that sums a shared expert, its bytes on 8 tokens, and the
#: modules priced inside its block; then again where the kernels that take one do.
SHARED = """
import sys
from compass.cost.shape import BatchView, RequestShape
from compass.cost.work import _work
from compass.engines.atom.run.modules import _build, drafter, walk
root, tp, *args = sys.argv[1:]
config, tree = _build(root + "/model", int(tp), args, "gfx950", root)
step = BatchView((RequestShape(8, 8, False),))
def show(mark):
    walked = walk(tree, drafter(config))
    for m in walked:
        block, _, end = m.name.rpartition(".")
        if end in ("shared_gate", "shared_sum"):
            held = [n.name.removeprefix(block + ".").split(".")[0] for n in walked
                    if n.draft == m.draft and n.name.startswith(block + ".")]
            print(mark, m.passes, _work(m, step, 8, 8).bytes, *sorted({*held} - {end}))
show("@")
def launches(flag=None):
    for m in tree.modules():
        if hasattr(getattr(m, "quant_method", None), flag or ""):
            setattr(m.quant_method, flag, True)
    return {m.kernels for m in walk(tree, drafter(config)) if m.kind == "moe"}
ran = walk(tree, drafter(config))
print("topk", *{sum(n.kernels for n in ran if n.name == m.name + ".topk") for m in ran
                if m.kind == "moe"})
print("kernels", *launches(), *launches("fp8_activations"), *launches("use_triton"))
for m in tree.modules():
    if hasattr(m, "_shared_in_expert"):
        object.__setattr__(m, "_shared_in_expert", m)
    if hasattr(m, "tp1_defer") and tp == "1":
        m.tp1_defer = True
    if hasattr(m, "tp_mega"):
        m.tp_mega = tp != "1"
show("taken")
"""


@pytest.mark.parametrize("apart", [True, False])
@pytest.mark.parametrize("config", ["qwen3_next_80b_a3b", "qwen3_5_35b_a3b_fp8"])
def test_a_shared_expert_run_apart_is_gated_and_summed_in_one_launch(
    config, apart, tmp_path
):
    held = json.loads(CONFIG.with_name(f"{config}_config.json").read_text())
    held.get("text_config", held).update(num_hidden_layers=2, layer_types=None)
    # Kept in bf16 beside fp4 experts, it runs outside their kernel.
    bf16 = ["*shared_expert*"] if apart else []
    held["quantization_config"] = {**MXFP4, "exclude": bf16}
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(held))
    args = ["4", "--method", "mtp", "--num-speculative-tokens", "1"]
    ran = _ran([SHARED, str(tmp_path), *args], {})
    found = [x for x in ran if x.startswith("@ ")]
    # Two bf16 values read and one written, over the hidden width of 2048: in each of
    # the target's layers, and in the drafter's one pass.
    moved = f"{8 * 2048 * 3 * 2} experts gate shared_expert"
    each = [f"@ 0 {moved}", f"@ 0 {moved}", f"@ 1 {moved}"]
    assert found == (each if apart else [])


V3, V4, GLM5 = (
    json.loads(CONFIG.with_name(f"{name}_config.json").read_text())
    for name in ("deepseek_v3", "deepseek_v4_flash", "glm5_3_flash")
)
V3.pop("auto_map")
V3.update(num_hidden_layers=2, first_k_dense_replace=0)
#: GLM-4.5's block, at DeepSeek-V3's sizes.
GLM4 = {**V3, "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe"}
GLM4.update(head_dim=128, partial_rotary_factor=0.5, attention_bias=True)
APART = {**MXFP4, "exclude": ["*shared_expert*", "*self_attn*"]}
BF16 = {**APART, "exclude": ["*.experts*", "*self_attn*"]}
#: A dense layer and two MoE ones.
M3_MOE = {**M3, "num_hidden_layers": 3, "moe_layer_freq": [0, 1, 1]}
M3_MOE.update(n_shared_experts=1, use_routing_bias=True, scoring_func="sigmoid")
M3_MOE["sparse_attention_config"] = {
    **M3["sparse_attention_config"],
    "sparse_attention_freq": [1, 1, 1],
}


@pytest.mark.parametrize(
    "config, args, hidden, sums, taken, launches",
    [
        ({**V3, "quantization_config": APART}, ["4"], 7168, 2, 2, "1 2 3"),
        ({**V3, "quantization_config": MXFP4}, ["4"], 7168, 0, 0, "1 2 3"),
        ({**GLM4, "quantization_config": APART}, ["4"], 7168, 2, 2, "1 2 3"),
        # A dense layer and an MoE one.
        ({**GLM5, "quantization_config": APART}, ["4"], 4096, 1, 1, "1 2 3"),
        ({**M3_MOE, "quantization_config": APART}, ["1"], 6144, 2, 0, "1 2 3"),
        ({**M3_MOE, "quantization_config": BF16}, ["4"], 6144, 2, 0, "3 3 3"),
        ({**V4, "num_hidden_layers": 2}, ["1"], 4096, 2, 0, "1 2 3"),
        # The all-reduce sums it.
        ({**V4, "num_hidden_layers": 2}, ["4"], 4096, 0, 0, "1 2 3"),
    ],
    ids=["v3", "v3-fused", "glm4", "glm5", "m3-tp1", "m3", "v4-tp1", "v4"],
)
def test_a_shared_expert_run_apart_is_summed_in_one_launch_where_no_kernel_takes_it(
    config, args, hidden, sums, taken, launches, tmp_path
):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(config))
    out = _ran([SHARED, str(tmp_path), *args], {})
    # As built, on fp8 rows and in Triton: one FLAT kernel; gate-up and down; a sort and
    # those two, as each time in bf16.
    assert f"kernels {launches}" in out
    # One more picks each row's experts, before every layer's: aiter's, or V4's own that
    # reads its first layers' from a table.
    assert "topk 1" in out
    ran = [x for x in out if x[:2] in ("@ ", "ta")]
    one = f"0 {8 * hidden * 3 * 2} experts gate shared_experts"
    assert ran == [f"@ {one}"] * sums + [f"taken {one}"] * taken


def _experts(mode, config):
    """`config`'s expert layers walked at `mode`, nothing beside them unclassified, and
    the kernels of those that walk on a gfx942."""
    script = mla.BUILD.replace("m.write]", "m.kernels]")
    script += """
from aiter.jit.utils import chip_info
chip_info.get_gfx = lambda: "gfx942"
print(json.dumps([walked, [m.kernels for m in walk(tree) if m.kind == "moe"]]))
"""
    walked, other = json.loads(mla._printed(script, mode, config))
    assert not [m[0] for m in walked if m[1] == "unclassified"]
    return [(tuple(m[2]), m[3], m[4], m[8]) for m in walked if m[1] == "moe"], other


def test_compressed_tensors_fp8_experts_run_on_fp8_activations():
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
    fmts = {
        "weights": {**fp8, "strategy": "channel", "dynamic": False},
        "input_activations": {**fp8, "strategy": "token", "dynamic": True},
    }
    quant = {"quant_method": "compressed-tensors", "format": "float-quantized"}
    quant["config_groups"] = {"group_0": {**fmts, "targets": ["Linear"]}}
    found, other = _experts("tp4", {**GLM4, "quantization_config": quant})
    # A quarter of each expert's 2048 on a rank, gate, up and down, and an fp32 scale
    # a row of each; the shared one is fused beside the 256 routed.
    held = 3 * 512 * 7168 + 4 * (2 * 512 + 7168)
    moe = (256, 256, 8, 512, 7168, 4, 1, 0, held, 1)
    # A sort, the input's quantization and the experts; on one row a gfx942's gate-up
    # and down need neither.
    assert found == [(moe, "fp8", "fp8", 3)] * 2
    assert other == [2, 2]


@pytest.mark.parametrize("tp, up_blocks", [(4, 66), (8, 36)])
def test_packed_2_bit_experts_run_in_fp8_and_hold_a_ranks_slice(tp, up_blocks):
    quant = {"quant_method": "iq2r", "iq2r_layout": "glm53-packed-v1"}
    quant["iq2r_modules"] = ["model.layers.1.mlp.*experts"]
    quant["base_quantization_config"] = V3["quantization_config"]
    glm53 = {**V3, "hidden_size": 6144, "quantization_config": quant}
    (block, packed), other = _experts(f"tp{tp}", glm53)
    # The codebooks, 4096 bytes each, are whole on each rank. Gate and up: 18 bits
    # each 8 weights, and a byte each 16 columns, in sixes. Down: 3584 bytes each
    # 96 of its 6144 outputs by 128 inputs, and a byte each 16 outputs.
    inter = 2048 // tp
    gate = 2 * inter * 6144 // 8 * 18 // 8 + 4096 + up_blocks + 3
    down = 6144 // 96 * inter // 128 * 3584 + 4096 + 6144 // 16 + 3
    moe = (256, 256, 8, inter, 6144, tp, 1, 0, gate + down, 1)
    # Route and quantize, gate and up, down: the shared expert is in each. One kernel
    # runs the first layer's, fp8 in blocks of 128.
    assert packed == (moe, "fp8", "fp8", 3)
    assert (block[3], other) == (1, [1])
    # Where bytes do not bind each launch is a floor; Mono's kernel is one launch.
    few = Module("", "moe", (*moe[:8], 1), "fp8", act="fp8", kernels=packed[3])
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    row = BatchView((RequestShape(1, 64, True),))
    alone, mono, one = (
        StepRooflineBackend(machine, [dataclasses.replace(few, **at)]).price(row).terms
        for at in ({}, {"mono": ((1, "mono_layer"),)}, {"kernels": 1})
    )
    floor = machine.value("device.kernel_floor_s")
    assert alone[0].seconds == pytest.approx(3 * floor)
    assert mono[0].seconds == one[0].seconds < 2 * floor
    # aiter's kernels run on no other arch than gfx950.
    script = mla.BUILD.replace('"gfx950"', '"gfx942"')
    others = json.loads(mla._printed(script, f"tp{tp}", glm53))
    experts = "FusedMoE at model.layers.1.mlp.experts"  # each class once
    assert [m[0] for m in others if m[1] == "unclassified"] == [experts]


#: Every norm that moves a residual, and how many bf16 values of it.
RESIDUALS = """
import sys
from compass.engines.atom.run.modules import _build, drafter, walk
root, *args = sys.argv[1:]
config, tree = _build(root + "/model", 1, args, "gfx950", root)
for layer in tree.model.layers[:-1]:
    if getattr(layer, "is_moe_layer", False) and hasattr(layer, "tp1_defer"):
        layer.tp1_defer = True
for m in walk(tree, drafter(config)):
    if m.residual:
        assert m.kind == "norm", m
        print("@", m.name, m.residual)
"""


@pytest.mark.parametrize(
    "config, args, adds",
    [
        # Neither layer 0's input norm, nor the drafter's block's, nor Q's and K's.
        (
            V3,
            ["--method", "mtp", "--num-speculative-tokens", "1"],
            {
                "model.layers.0.post_attention_layernorm": 2,
                "model.layers.1.input_layernorm": 2,
                "model.layers.1.post_attention_layernorm": 2,
                "model.norm": 2,
                "mtp_block.post_attention_layernorm": 2,
                "shared_head.norm": 2,
            },
        ),
        # A norm behind an MoE layer that hands its two experts' outputs on adds both.
        (
            M3_MOE,
            [],
            {
                "model.layers.0.post_attention_layernorm": 2,
                "model.layers.1.input_layernorm": 2,
                "model.layers.1.post_attention_layernorm": 2,
                "model.layers.2.input_layernorm": 3,
                "model.layers.2.post_attention_layernorm": 2,
                "model.norm": 2,
            },
        ),
        ({**V4, "num_hidden_layers": 2}, [], {}),
        # Nor does linear attention's, whose second value is a gate.
        (
            {**QWEN3_NEXT, "num_hidden_layers": 2},
            [],
            {
                "model.layers.0.post_attention_layernorm": 2,
                "model.layers.1.input_layernorm": 2,
                "model.layers.1.post_attention_layernorm": 2,
                "model.norm": 2,
            },
        ),
    ],
    ids=["v3-mtp", "m3", "v4", "qwen3-next"],
)
def test_a_norm_is_charged_a_residual_where_its_kernel_adds_one(
    config, args, adds, tmp_path
):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(config))
    ran = _ran([RESIDUALS, str(tmp_path), *args], {})
    found = [line.split()[1:] for line in ran if line.startswith("@ ")]
    drafted = ("mtp_block.", "shared_head.")
    named = {
        next((n[n.index(d) :] for d in drafted if d in n), n): int(v) for n, v in found
    }
    assert named == adds
