# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's walker and projection, without vLLM: Qwen3-8B's layer types as
fixture classes named as vLLM's are, on the meta device; scheduler outputs as
plain namespaces, priced by the step roofline; and the adapter, which imports
no vLLM module.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

import compass.engines
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import UNCLASSIFIED, Module
from compass.engines.vllm import project, walk
from compass.pricing.roofline.step_roofline import StepRooflineBackend

L = "vllm.model_executor.layers."
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTER, VOCAB = 4096, 32, 8, 128, 12288, 151936
MACHINE = MachineSpec.from_mapping(
    json.loads(
        (Path(__file__).parents[1] / "machines" / "mi355x-gpu40.json").read_text()
    )
)


def _cls(path: str, *bases: type) -> type:
    module, _, name = path.rpartition(".")
    return type(
        name, bases or (nn.Module,), {"__module__": module, "__qualname__": name}
    )


LinearBase = _cls(L + "linear.LinearBase")
QKV = _cls(L + "linear.QKVParallelLinear", LinearBase)
Merged = _cls(L + "linear.MergedColumnParallelLinear", LinearBase)
Row = _cls(L + "linear.RowParallelLinear", LinearBase)
Embedding = _cls(L + "vocab_parallel_embedding.VocabParallelEmbedding")
LMHead = _cls(L + "vocab_parallel_embedding.ParallelLMHead", Embedding)
RMSNorm = _cls(L + "layernorm.RMSNorm")
Rotary = _cls(L + "rotary_embedding.base.RotaryEmbedding")
Attention = _cls(L + "attention.attention.Attention")
SiluAndMul = _cls(L + "activation.SiluAndMul")
Logits = _cls(L + "logits_processor.LogitsProcessor")
QWEN3 = "vllm.model_executor.models.qwen3."
Qwen3Attention = _cls(QWEN3 + "Qwen3Attention")
Qwen3MLP = _cls(QWEN3 + "Qwen3MLP")
Qwen3DecoderLayer = _cls(QWEN3 + "Qwen3DecoderLayer")
Qwen3Model = _cls(QWEN3 + "Qwen3Model")
Qwen3ForCausalLM = _cls(QWEN3 + "Qwen3ForCausalLM")


def _with(cls: type, *shape: int, **attrs) -> nn.Module:
    m = cls()
    if shape:
        m.weight = nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"))
    m.__dict__.update(attrs)
    return m


def _layer() -> nn.Module:
    """Qwen3's decoder layer, its children in the order vLLM builds them."""
    attn = _with(Qwen3Attention, num_heads=HEADS, num_kv_heads=KV_HEADS)
    q = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    attn.qkv_proj = _with(QKV, q, HIDDEN, tp_size=1)
    attn.o_proj = _with(Row, HIDDEN, HEADS * HEAD_DIM, tp_size=1, reduce_results=True)
    attn.rotary_emb = _with(Rotary, rotary_dim=HEAD_DIM)
    attn.attn = _with(
        Attention,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_size=HEAD_DIM,
        kv_cache_torch_dtype=torch.bfloat16,
        sliding_window=None,
    )
    attn.q_norm = _with(RMSNorm, HEAD_DIM)
    attn.k_norm = _with(RMSNorm, HEAD_DIM)
    mlp = Qwen3MLP()
    mlp.gate_up_proj = _with(Merged, 2 * INTER, HIDDEN, tp_size=1)
    mlp.down_proj = _with(Row, HIDDEN, INTER, tp_size=1, reduce_results=True)
    mlp.act_fn = SiluAndMul()
    layer = Qwen3DecoderLayer()
    layer.self_attn, layer.mlp = attn, mlp
    layer.input_layernorm = _with(RMSNorm, HIDDEN)
    layer.post_attention_layernorm = _with(RMSNorm, HIDDEN)
    return layer


def _qwen3_8b(layers: int = 2) -> nn.Module:
    model = Qwen3Model()
    model.embed_tokens = _with(Embedding, VOCAB, HIDDEN, tp_size=1)
    model.layers = nn.ModuleList(_layer() for _ in range(layers))
    model.norm = _with(RMSNorm, HIDDEN)
    top = Qwen3ForCausalLM()
    top.model = model
    top.lm_head = _with(LMHead, VOCAB, HIDDEN, tp_size=1)
    top.logits_processor = Logits()
    return top


def _expected_layer(i: int) -> list[Module]:
    p = f"model.layers.{i}."
    return [
        Module(p + "self_attn.qkv_proj", "gemm", (6144, HIDDEN), "bf16", layer=i),
        Module(p + "self_attn.o_proj", "gemm", (HIDDEN, 4096), "bf16", layer=i),
        Module(p + "self_attn.rotary_emb", "rotary", (HEAD_DIM,), layer=i),
        Module(
            p + "self_attn.attn",
            "attention",
            (HEADS, KV_HEADS, HEAD_DIM),
            "bf16",
            layer=i,
        ),
        Module(p + "self_attn.q_norm", "norm", (HEADS * HEAD_DIM,), layer=i),
        Module(p + "self_attn.k_norm", "norm", (KV_HEADS * HEAD_DIM,), layer=i),
        Module(p + "mlp.gate_up_proj", "gemm", (2 * INTER, HIDDEN), "bf16", layer=i),
        Module(p + "mlp.down_proj", "gemm", (HIDDEN, INTER), "bf16", layer=i),
        Module(p + "mlp.act_fn", "act", (INTER,), layer=i),
        Module(p + "input_layernorm", "norm", (HIDDEN,), layer=i),
        Module(p + "post_attention_layernorm", "norm", (HIDDEN,), layer=i),
    ]


def test_qwen3_8b_walks_to_the_modules_the_roofline_prices():
    assert walk.walk(_qwen3_8b()) == [
        Module("model.embed_tokens", "embedding", (HIDDEN,)),
        *_expected_layer(0),
        *_expected_layer(1),
        Module("model.norm", "norm", (HIDDEN,)),
        Module("lm_head", "lm_head", (VOCAB, HIDDEN), "bf16"),
    ]


def test_a_row_linear_that_reduces_joins_its_tp_group():
    layer = _layer()
    layer.self_attn.o_proj.tp_size = 2
    layer.mlp.down_proj.reduce_results = False
    by_name = {m.name: m for m in walk.walk(layer)}
    assert by_name["self_attn.o_proj"].ranks == 2
    assert by_name["mlp.down_proj"].ranks == 1


def test_an_unmatched_leaf_is_one_unclassified_module_a_type():
    tree = _qwen3_8b(layers=1)
    Mystery = _cls("vllm.model_executor.layers.mystery.Mystery")
    tree.model.extra, tree.model.more = Mystery(), Mystery()
    tree.model.layers[0].self_attn.attn.sliding_window = 4096
    odd = [m for m in walk.walk(tree) if m.kind == UNCLASSIFIED]
    assert odd == [
        Module("Attention at model.layers.0.self_attn.attn", UNCLASSIFIED),
        Module("Mystery at model.extra", UNCLASSIFIED),
    ]


def _new(req_id, prompt, computed=0):
    return NS(
        req_id=req_id, prefill_token_ids=[0] * prompt, num_computed_tokens=computed
    )


def _so(new=(), cached=(), finished=(), **scheduled):
    return NS(
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=NS(
            req_ids=[r for r, _ in cached], num_computed_tokens=[c for _, c in cached]
        ),
        finished_req_ids=set(finished),
        num_scheduled_tokens=scheduled,
    )


def test_projection_keeps_prefill_lengths_across_steps():
    lens = {}
    # a: a chunked prefill of 10; b: a 3-token prompt with 1 cached.
    first = _so(new=[_new("a", 10), _new("b", 3, computed=1)], a=6, b=2)
    assert project.batch_view(first, lens) == BatchView(
        (RequestShape(6, 6, decode=False), RequestShape(2, 3, decode=False)),
        produces_output=True,
    )
    assert project.scheduled(first) == [("a", 6, 0), ("b", 2, 1)]
    second = _so(cached=[("a", 6), ("b", 3)], a=4, b=1)
    assert project.batch_view(second, lens).requests == (
        RequestShape(4, 10, decode=False),
        RequestShape(1, 4, decode=True),
    )
    third = _so(cached=[("a", 10)], finished=["b"], a=1)
    assert project.batch_view(third, lens).requests == (
        RequestShape(1, 11, decode=True),
    )
    assert lens == {"a": 10}


def test_a_chunk_short_of_its_prompt_produces_no_output():
    view = project.batch_view(_so(new=[_new("a", 10)], a=4), {})
    assert not view.produces_output


def _terms(roofline, view) -> dict[str, float]:
    return {t.name: t.seconds for t in roofline.price(view).terms}


def test_the_step_roofline_prices_the_projected_steps_and_refuses_unmatched():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b()))
    lens = {}
    prefill = _terms(
        roofline, project.batch_view(_so(new=[_new("a", 512)], a=512), lens)
    )
    kinds = ("embedding", "gemm", "rotary", "attention", "norm", "act", "lm_head")
    assert prefill.keys() == {f"roofline.{k}" for k in kinds}
    assert all(s > 0 for s in prefill.values())
    # A decode's attention reads the context the projection carried over.
    near = _terms(roofline, project.batch_view(_so(cached=[("a", 512)], a=1), lens))
    far = project.batch_view(_so(cached=[("a", 8192)], a=1), lens)
    assert near["roofline.attention"] < _terms(roofline, far)["roofline.attention"]
    # A chunk short of its prompt samples nothing, so runs no LM head.
    chunk = project.batch_view(_so(new=[_new("b", 1024)], b=512), lens)
    assert _terms(roofline, chunk).get("roofline.lm_head", 0) == 0
    tree = _qwen3_8b(layers=1)
    tree.model.extra = _cls("vllm.model_executor.layers.mystery.Mystery")()
    with pytest.raises(CostRefused, match="Mystery at model.extra"):
        StepRooflineBackend(MACHINE, walk.walk(tree)).price(far)


def test_the_adapter_is_complete_and_imports_no_vllm():
    code = (
        "import sys, compass.engines\n"
        "a = compass.engines.adapter('vllm')\n"
        "print(a.name, sorted(a.clock_modules) != [], a.features)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'vllm'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:2] == ["vllm True {}", "[]"]
    a = compass.engines.adapter("vllm")
    assert (a.walk, a.project) == (walk.walk, project.batch_view)
