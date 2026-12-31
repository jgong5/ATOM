# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's DSpark drafts under the step roofline: its MLA one, then its
GQA ones, whose pass over the target's rows runs their K and V rows alone and,
where the draft attends a sliding window, the rows its ring keeps.

Kimi-K3, cut to a KDA layer and a full attention one, builds at TP8 on the
meta device under its published MLA draft, cut to two layers, at a draft of
7, every module classified: the draft's pass over the target's rows writes
each layer's latent from its whole A projection, its latent norm and
rotation, and its block attends through each layer's MLA attention. A verify
step prices that pass in the target's time, checked against a count by hand,
and the block apart. The build owns its process because the driverless
declarations are process-global.
"""

import collections
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from test_backend_step_roofline_v4 import _module, machine
from test_run_modules_kimi_k3 import CONFIG

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, elementwise, gemm
from compass.engines.atom.run.modules import _k3_taps
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import CONTEXT, Module, StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
MI355X = TREE / "tests" / "compass" / "machines" / "mi355x-node1.json"
#: Kimi-K3-DSpark's published config (Inferact/Kimi-K3-DSpark), cut to two
#: layers tapping the cut target's two.
DRAFT = {
    "architectures": ["K3DSparkModel"],
    "model_type": "k3_dspark",
    "hidden_size": 7168,
    "intermediate_size": 14336,
    "num_hidden_layers": 2,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "mla_use_nope": False,
    "mla_use_output_gate": False,
    "vocab_size": 163840,
    "rms_norm_eps": 1e-05,
    "max_position_embeddings": 1048576,
    "rope_theta": 50000.0,
    "num_target_layers": 2,
    "target_hidden_size": 7168,
    "target_num_hidden_layers": 2,
    "target_layer_ids": [0, 1],
    "mask_token_id": 163837,
    "markov_rank": 256,
    "enable_confidence_head": True,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "rope_parameters": {
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "rope_theta": 50000.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    },
}

#: Builds the target and its draft as `run.modules._build` does, with
#: the vision tower's config, as `test_run_modules_kimi_k3` builds it, and
#: the MLA planner's arch probe answered: Kimi-K3's 12 heads a rank at TP8
#: under a draft of 7 ask it as they build.
BUILD = """
import dataclasses, json, pathlib, sys
from types import SimpleNamespace
root = pathlib.Path(sys.argv[1])
from compass.engines.atom.capture import driverless
driverless.install(str(root), "gfx950")
driverless.answer_as("gfx950")
from compass.engines.atom.capture.forward import _config
args = ["--kv_cache_dtype", "fp8", "--method", "dspark", "--draft-model",
        str(root / "draft"), "--num-speculative-tokens", "7"]
config = _config(str(root / "model"), 8, args)
raw = json.loads((root / "model" / "config.json").read_text())
config.multimodal_config = SimpleNamespace(
    vision_config=SimpleNamespace(**raw["vision_config"])
)
driverless.group(config.tensor_parallel_size, config.parallel_config.data_parallel_size)
from atom.config import set_current_atom_config
set_current_atom_config(config)
import torch
from compass.engines.atom.runner.overrides import FactoriesOnMeta, process_weights_after_loading
from atom.models.registry import support_model_arch_dict
from atom.utils import resolve_obj_by_qualname
torch.set_default_dtype(config.torch_dtype)
with FactoriesOnMeta():
    model = support_model_arch_dict[config.hf_config.architectures[0]]
    tree = resolve_obj_by_qualname(model)(config)
    process_weights_after_loading(tree)
from compass.engines.atom.run import modules as walker
walked = walker.walk(tree, walker.drafter(config))
print(json.dumps([dataclasses.asdict(m) for m in walked]))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return _walked(tmp_path_factory.mktemp("k3_dspark"), DRAFT)


def _walked(root, draft, kda=(1,), mono="0"):
    """The walk's modules under `draft`, rebuilt from the build's process: KDA layers
    `kda` and a full attention one, Kimi-K3's mono decode on at `mono` "1"."""
    text, full = CONFIG["text_config"], len(kda) + 1
    cut = {"kda_layers": list(kda), "full_attn_layers": [full]}
    cut = {**text["linear_attn_config"], **cut}
    text = {**text, "num_hidden_layers": full, "linear_attn_config": cut}
    target = {**CONFIG, "text_config": text}
    for name, config in ("model", target), ("draft", draft):
        (root / name).mkdir()
        (root / name / "config.json").write_text(json.dumps(config))
    done = subprocess.run(
        [sys.executable, "-c", BUILD, str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE), "ATOM_MONO_ENABLE": mono},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(  # each object a module, those of `apart` too
        done.stdout.splitlines()[-1],
        object_hook=lambda m: Module(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in m.items()}
        ),
    )


def _counted(modules, draft):
    return collections.Counter(
        (m.kind, m.dims, m.fmt, m.ranks) for m in modules if m.draft == draft
    )


def test_the_k3_mla_draft_at_tp8_classifies_every_module(built):
    assert not [m.name for m in built if m.kind == "unclassified"]
    # The pass over the target's rows: context_proj over the two joined taps
    # and its norm, then each layer's whole A projection, latent norm and
    # rotation of its rope dims.
    assert _counted(built, CONTEXT) == {
        ("gemm", (7168, 14336), "bf16", 1): 1,
        ("norm", (7168,), "bf16", 1): 1,
        ("gemm", (2112, 7168), "bf16", 1): 2,
        ("norm", (512,), "bf16", 1): 2,
        ("rotary", (64,), "bf16", 1): 2,
    }
    # Of the block's norms its first layer's input adds no residual, nor do the target's.
    norms = "input_layernorm", "post_attention_layernorm"
    assert {m.name.partition(".")[2]: m.residual for m in built if m.residual} == {
        **{f"layers.{i}.{norm}": 2 for i in (0, 1) for norm in norms[i == 0 :]},
        "final_norm": 2,
    }
    # Whose launch stores the latent, 512 + 64 values a row at fp8.
    writes = [m.write for m in built if m.kind == "rotary" and m.draft == CONTEXT]
    assert writes == [(576, 576)] * 2
    # The block of 7: each layer as the target's MLA layer runs, 8 heads a
    # rank padded to the decode kernel's 16, over the fp8 cache; its output
    # and down projections all-reduced over TP8; the final norm; the
    # target's embedding and LM head, an eighth of the vocabulary a rank;
    # the sampler over all of it. The checkpoint's confidence head is not
    # loaded.
    assert _counted(built, 7) == {
        ("mla_attention", (8, 16, 512, 64, 128, 128), "fp8", 1): 2,
        ("mla_up", (8, 128, 128, 512), "bf16", 1): 2,
        ("gemm", (2112, 7168), "bf16", 1): 2,
        ("gemm", (1536, 1536), "bf16", 1): 2,
        ("gemm", (7168, 1024), "bf16", 8): 2,
        ("gemm", (3584, 7168), "bf16", 1): 2,
        ("gemm", (7168, 1792), "bf16", 8): 2,
        ("act", (1792,), "bf16", 1): 2,
        ("norm", (7168,), "bf16", 1): 5,
        ("norm", (1536,), "bf16", 1): 2,
        ("norm", (512,), "bf16", 1): 2,
        ("rotary", (64,), "bf16", 1): 2,
        ("embedding", (7168,), "bf16", 8): 1,
        ("lm_head", (20480, 7168), "bf16", 8): 1,
        ("markov", (163840, 256, 7), "bf16", 1): 1,
    }


#: RadixArk/Kimi-K3-DSpark's published config, cut to two GQA layers.
GQA = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "block_size": 7,
    "dflash_config": {"mask_token_id": 163824, "target_layer_ids": [0, 1]},
    "head_dim": 64,
    "hidden_size": 7168,
    "intermediate_size": 14336,
    "num_attention_heads": 64,
    "num_hidden_layers": 2,
    "num_key_value_heads": 16,
    "num_target_layers": 93,
    "markov_rank": 256,
    "markov_head_type": "vanilla",
    "vocab_size": 163840,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-05,
    "torch_dtype": "bfloat16",
    "rope_parameters": {**DRAFT["rope_parameters"], "rope_theta": 10000.0},
}


def test_a_k3_gqa_draft_launches_each_k_and_v_write_apart(tmp_path):
    modules = _walked(tmp_path, GQA)
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    verify = BatchView((RequestShape(8, 4096, True),), produces_output=True)
    cost = StepRooflineBackend(spec, modules).price(verify)
    terms = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}

    assert not [m.name for m in modules if m.kind == "unclassified"]
    # Each layer's pass over the target's rows multiplies its 256 K and V rows
    # alone, its block those and 512 of Q.
    for draft, rows in (CONTEXT, 256), (7, 768):
        assert _counted(modules, draft)["gemm", (rows, 7168), "bf16", 1] == 2
    # Each layer's K and V of 64 at a rank's 2 KV heads, read in bf16 and
    # stored in fp8, a launch each on the target's 8 rows and the block's 7;
    # its rotation holds none of them.
    for draft, name, rows in (CONTEXT, "draft_kv", 8), (7, "draft", 7):
        assert _counted(modules, draft)["kv_write", (8, 2, 64), "fp8", 1] == 2
        write = _module(Work({}, rows * 2 * 2 * 64 * 3), spec)
        assert terms[f"{name} roofline.kv_write"] == pytest.approx(2 * write)
        # K and then V clamped in bf16, a launch each, before the write.
        assert _counted(modules, draft)["hc_mix", (256, 256), "bf16", 1] == 2
        clamps = _module(Work({}, rows * 2 * 2 * 64 * 4, launches=1), spec)
        assert terms[f"{name} roofline.hc_mix"] == pytest.approx(2 * clamps)
    assert not [
        m.name for m in modules if m.kind == "rotary" and m.draft and any(m.write)
    ]


def test_the_k3_gqa_draft_runs_each_tapped_layers_mixture_once_more(built, tmp_path):
    # Its taps: the embedding, which has no mixture, and layers 0 and 1, whose
    # mixtures are the next layers', over one stored block each: layer 1's seam
    # runs in its K1, its tap in no mono kernel.
    tapped = {**GQA["dflash_config"], "target_layer_ids": [-1, 0, 1]}
    modules = _walked(tmp_path, {**GQA, "dflash_config": tapped}, (1, 2), "1")
    taps = [m for m in modules if m.name.endswith(", tapped")]
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    verify = BatchView((RequestShape(8, 1024, True),), produces_output=True)

    def seconds(walked):
        return StepRooflineBackend(spec, walked).price(verify).seconds

    seam = [m.mono for m in modules if m.mono and ".1.self_attention_res_" in m.name]
    assert [mono[0][1] for mono in seam] == ["mono_k1.1"] * 2
    assert [(m.kind, m.dims, m.layer, m.mono) for m in taps] == [
        (kind, dims, layer, ())
        for layer in (0, 1)
        for kind, dims in (("norm", (7168,)), ("gemm", (1, 7168)))
    ]
    assert seconds(modules) - seconds([m for m in modules if m not in taps]) == (
        pytest.approx(
            2 * _module(Work({}, elementwise(8 * 7168, reads=2).bytes), spec)
            + 2 * _module(gemm(8, 1, 7168), spec)
        )
    )
    # The MLA draft and Kimi-K3.1's (`KimiK3DSparkGQASWA`) read the running prefix.
    assert not [m for m in built if m.name.endswith(", tapped")]
    assert not _k3_taps(SimpleNamespace(target_aux_capture_spec=None), modules)


def test_a_k3_sliding_window_draft_writes_the_rows_its_ring_keeps(tmp_path):
    window = {"sliding_window": 2048, "use_sliding_window": True}
    swa = {**GQA, "architectures": ["K3DSparkGQASWAModel"], **window}
    modules = _walked(tmp_path, swa)
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    roofline = StepRooflineBackend(spec, modules)

    assert not [m.name for m in modules if m.kind == "unclassified"]
    assert _counted(modules, 7)["block_attention", (8, 64, 2048, 2), "fp8", 1] == 2
    assert [m.kernels for m in modules if m.kind == "pick_rows"] == [2]  # a tap each
    # The ring: the window of 2048, two drafts of 7 past the anchor and a read
    # page of 64 in slack, in whole pages, is 34 pages. A request's rows before
    # its last 2176 are not written; a checkpoint n tokens into its forward is
    # written the last 2176 of those n again.
    for prefills, saves, rows in (
        ([8192], (), 2176),
        ([8192, 100], (), 2276),
        ([2176], (), 2176),
        ([8192], ((0, 8192),), 2 * 2176),
        ([8192], ((0, 100),), 2176 + 100),
        ([8192], ((0, 4096), (0, 8192)), 3 * 2176),
        ([4096, 4096], ((0, 4096), (1, 4096)), 4 * 2176),
        ([2000], ((0, 2000),), 2 * 2000),
    ):
        chunks = tuple(RequestShape(n, 100_000 + n, False) for n in prefills)
        view = BatchView(chunks, produces_output=True, checkpoint_offsets=saves)
        cost = roofline.price(view)
        terms = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}
        kv_pass = {
            "gemm": [gemm(rows, 7168, 14336)] + [gemm(rows, 256, 7168)] * 2,
            "norm": [Work({}, elementwise(rows * w).bytes) for w in (7168, 64, 64)],
            "rotary": [Work({}, elementwise(rows * 64).bytes)] * 2,
            "kv_write": [Work({}, rows * 2 * 2 * 64 * 3)] * 2,
            # Those rows are copied out of each of the two taps in bf16, unless
            # they are the step's own.
            "pick_rows": [Work({}, rows * 2 * 7168 * 4, launches=1)]
            * (rows != sum(prefills)),
            # Each image's slot takes the ring whole first, its int32 tags too.
            "image_copy": [Work({}, len(saves) * 2 * 2176 * (2 * 2 * 2 * 64 + 4))]
            * bool(saves),
        }
        for kind, works in kv_pass.items():
            seconds = sum(_module(w, spec) for w in works)
            assert terms[f"draft_kv roofline.{kind}"] == pytest.approx(seconds)


def test_a_k3_prefill_runs_kda_again_before_an_image_inside_it(built):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    roofline = StepRooflineBackend(spec, built)

    def priced(*saves):
        rows = tuple(RequestShape(n, 100_000 + n, False) for n in (8192, 4096))
        view = BatchView(rows, produces_output=True, checkpoint_offsets=saves)
        return {t.name: t.seconds for t in roofline.price(view).terms}

    plain, state = priced(), 12 * 128 * 128 * 4
    assert not {"roofline.kda_gather", "roofline.image_copy"} & plain.keys()
    # The image at 4096 of the second request is its end, and of the first is not.
    for saves, runs in (
        (((1, 4096),), (8192, 4096)),
        (((0, 4096),), (8192, 4096, 4096)),
        (((0, 4096), (0, 2048), (1, 128)), (8192, 4096, 4096, 2048, 128)),
    ):
        # A token's q, k, v and gate, and beta a head, in bf16; the output too.
        tokens = sum(runs) * 12 * 2
        ran = tokens * (5 * 128 + 1) + 12 * 129 * 4 + 2 * len(runs) * state
        flops = sum(runs) * 12 * (6 * 128 * 128 + 10 * 128 * 32)
        found = {
            "kda": Work({"bf16": flops}, ran),
            "image_copy": Work({}, 2 * len(saves) * (state + 3 * 4608 * 2)),
        }
        if len(runs) > 2:  # six launches
            taken = tokens * (4 * 128 + 1) + len(runs) * state
            found["kda_gather"] = Work({}, 2 * taken, launches=5)
        found = {f"roofline.{k}": _module(w, spec) for k, w in found.items()}
        assert priced(*saves) == pytest.approx({**plain, **found})


def test_the_k3_mla_draft_unfused_launches_its_latent_write_apart(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ATOM_DSPARK_FUSED_CTX_KV", "0")
    context = [m for m in _walked(tmp_path, DRAFT) if m.draft == CONTEXT]
    spec = machine(1e18)  # bound by bytes
    verify = BatchView((RequestShape(8, 4096, True),), produces_output=True)
    terms = StepRooflineBackend(spec, context).price(verify).terms

    # Each layer's 512 + 64 values a row read in bf16 and stored in fp8.
    [write] = [t.seconds for t in terms if t.name.endswith("kv_write")]
    assert write == pytest.approx(2 * _module(Work({}, 8 * 576 * 3), spec))
    assert not any(m.write[0] for m in context)


def test_a_k3_verify_step_prices_the_kv_pass_by_hand_and_the_block_apart(built):
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    verify = BatchView((RequestShape(8, 4096, True),), produces_output=True)
    cost = StepRooflineBackend(spec, built).price(verify)
    target = {t.name: t.seconds for t in cost.terms}
    draft = {t.name: t.seconds for t in cost.draft_terms}

    def passes(*widths):
        return sum(_module(Work({}, elementwise(8 * w).bytes), spec) for w in widths)

    assert {n: s for n, s in target.items() if n.startswith("draft_kv ")} == (
        pytest.approx(
            {
                "draft_kv roofline.gemm": _module(gemm(8, 7168, 14336), spec)
                + 2 * _module(gemm(8, 2112, 7168), spec),
                "draft_kv roofline.norm": passes(7168, 512, 512),
                # Its latent of 512 + 64, in the rotation's launch, at fp8.
                "draft_kv roofline.rotary": 2
                * _module(Work({}, 8 * (64 * 4 + 512 + 64)), spec),
            }
        )
    )
    assert all(n.startswith("draft roofline.") for n in draft)
    assert min(draft.values()) > 0
    print(
        "\nKimi-K3 TP8 MLA DSpark 7, one 8-row verify at 4096: draft "
        + "; ".join(f"{n} {s * 1e6:.2f} us" for n, s in draft.items())
    )
