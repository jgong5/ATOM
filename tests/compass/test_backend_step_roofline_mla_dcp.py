# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over dense MLA whose KV is sharded over a decode
context-parallel group, as Kimi-K3 runs it at TP8 DCP8: query replication,
the projection before the merge and the all-to-all merge. Any other DCP form
stays unclassified; and Kimi-K3's meta build at TP8 DCP8 classifies every
module, its MLA over the group and its TP reduces as without DCP. Under
`ATOM_USE_FLYDSL_FP8_PREFILL_ATTN`, as Kimi-K3's recipe runs it, a dense
MLA's prefill attention runs in FlyDSL's fp8 kernel, alone and over the
group, its chunked context gather writing fp8 where FlyDSL's gather serves
the layer.

Each price is checked against a count by hand, on a machine with no kernel
floor, once memory-bound and once compute-bound. The builds own their
processes because the driverless declarations are process-global.
"""

import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections import Counter
from types import SimpleNamespace

import pytest
import test_backend_step_roofline_dsa as dsa
import test_backend_step_roofline_mla as mla
import test_run_modules_kimi_k3 as k3
import torch
from test_backend_step_roofline_v4 import BOUND, _module, _price, view

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, all_to_all, allgather, gemm, grouped_gemm
from compass.engines.atom.run import modules
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

#: Heads, the decode kernel's padded heads, latent, rope, no-rope and value;
#: under a DCP group of 2, the 8 heads its decode kernel runs for the group's
#: 4 real ones.
DCP = mla.MLA + (8,)
#: Heads, no-rope and value widths, latent width, and the group of 2.
UP = (2, 6, 5, 8, 2)
#: A decode row's 1 and 2 query tokens over 10 and 7 entries: 23 causal pairs.
DECODE = [(1, 10, True), (2, 7, True)]
#: A prefill row of 4 new tokens over 6 cached ones: 34 causal pairs.
PREFILL = [(4, 10, False)]


@BOUND
def test_a_dcp_decode_runs_the_groups_heads_over_its_share_then_merges_by_hand(spec):
    attn = Module("attn", "mla_attention", DCP, "fp8", 2)
    up = Module("up", "mla_up", UP, "fp8", act="fp8")
    step = BatchView(tuple(RequestShape(*r) for r in DECODE))
    # Eight kernel heads score each of the rank's half of the 23 pairs at
    # 8 + 4 and sum values at 8: Q of 3 tokens at the 8 heads and half the
    # 17 entries at a byte, the latent output in bf16.
    kernel = Work({"fp8": 23 / 2 * 8 * (2 * 12 + 2 * 8)})
    kernel += Work({}, 3 * 8 * 12 + 17 / 2 * 12 + 3 * 8 * 8 * 2)
    # The group's 4 real heads of the 3 tokens, projected to 5 and the LSE in
    # two bf16 slots: read to pack them, but for the LSE the kernel wrote
    # inside the module, exchanged, then read and combined into the rank's 2
    # heads.
    sent = 3 * 4 * (5 + 2) * 2
    merge = Work({}, 3 * 4 * 5 * 2) + all_to_all(2, sent)
    merge += Work({}, sent + 3 * 2 * 5 * 2)
    # The absorbed products at the group's 4 heads, a weight a head.
    head = grouped_gemm(12, 8, 6, 4, "fp8", "fp8")
    head += grouped_gemm(12, 5, 8, 4, "fp8", "fp8")
    by_name = _price([attn, up], step, spec)

    assert sent == 168
    assert by_name["roofline.mla_attention"] == pytest.approx(
        _module(kernel + merge, spec)
    )
    assert by_name["roofline.mla_up"] == pytest.approx(_module(head, spec))


@BOUND
def test_a_dcp_prefill_gathers_the_cached_entries_over_the_group_by_hand(spec):
    attn = Module("attn", "mla_attention", DCP, "fp8", 2)
    up = Module("up", "mla_up", UP, "fp8", act="fp8", chunk=16384, rope=4)
    # Two heads, QK at 6 + 4 and PV at 5, in bf16, over the whole context, a new
    # K's rope of 4 read once a token, not a head.
    moved = ((4 + 10) * 2 * 15 - 4 * 4) * 2
    kernel = Work({"bf16": 34 * 2 * (2 * 10 + 2 * 5)}, moved)
    # This rank's 3 of the 6 cached entries read, then the 6 all-gathered over
    # the group, an entry 12 bytes.
    gather = Work({}, 3 * 12) + allgather(2, 6 * 12)
    # Under DCP the chunked path even below the chunk: the 4 new rows run the
    # linear, their latent of 8 read in bf16, the 6 cached ones the gathered
    # product, their rope of 4 read at a byte and written in bf16 to both heads.
    linear = gemm(4, 22, 8, "fp8", "fp8") + Work({}, 4 * 8)
    gathered = Work({"fp8": 2 * 6 * 22 * 8}, gemm(6, 22, 8, "fp8", "fp8").bytes)
    gathered += Work({}, 6 * 4 * (1 + 2 * 2))
    by_name = _price([attn, up], view(*PREFILL), spec)

    assert by_name["roofline.mla_attention"] == pytest.approx(
        _module(kernel + gather, spec)
    )
    assert by_name["roofline.mla_up"] == pytest.approx(_module(linear + gathered, spec))


@BOUND
def test_the_replicated_query_projection_runs_the_groups_heads_on_a_decode(spec):
    q = Module("q", "gemm", (16, 4), "fp8", act="fp8", qrep=2)
    decode = BatchView(tuple(RequestShape(*r) for r in DECODE))
    # A decode row's query at the group's 16 outputs, a prefill row's at this
    # rank's 8 (`_local_q_proj`).
    assert _price([q], decode, spec)["roofline.gemm"] == pytest.approx(
        _module(gemm(3, 16, 4, "fp8", "fp8"), spec)
    )
    assert _price([q], view(*PREFILL), spec)["roofline.gemm"] == pytest.approx(
        _module(gemm(4, 8, 4, "fp8", "fp8"), spec)
    )


@BOUND
def test_a_prefills_token_graph_projects_its_pads_and_gathers_none(spec):
    # 4 new rows over 6 cached in an 8-row graph, which holds both projections: the
    # query's at this rank's heads and the KV linear run on 8, off DCP too, where the
    # eager gather of the 10 entries stands in for the linear.
    q = Module("q", "gemm", (16, 4), "fp8", act="fp8", qrep=2)
    graph = dataclasses.replace(view(*PREFILL), graph_tokens=8)
    assert _price([q], graph, spec)["roofline.gemm"] == pytest.approx(
        _module(gemm(8, 8, 4, "fp8", "fp8"), spec)
    )
    linear = gemm(8, 22, 8, "fp8", "fp8") + Work({}, 8 * 8)
    for dims, gathered in (UP, 6), (UP[:4], 10):
        up = Module("up", "mla_up", dims, "fp8", act="fp8")
        moved = gemm(gathered, 22, 8, "fp8", "fp8").bytes
        work = linear + Work({"fp8": 2 * gathered * 22 * 8}, moved)
        assert _price([up], graph, spec)["roofline.mla_up"] == pytest.approx(
            _module(work, spec)
        )


#: Kimi-K3's MLA impl at TP8 DCP8 as its meta build reads it: 12 of the 96
#: heads a rank, padded to 16, the decode kernel running the group's 96.
K3_MLA = {
    "is_sparse_mla": False,
    "use_flydsl_fp8_prefill_attn": False,
    "dcp_world_size": 8,
    "qrep_enabled": True,
    "use_seg_mla": False,
    "pbm_enabled": True,
    "dcp_comm_backend": "a2a",
    "num_heads": 12,
    "padded_num_heads": 16,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128,
    "v_head_dim": 128,
    "dcp_kernel_num_heads": 96,
}


@pytest.mark.parametrize(
    "form",
    [
        {"dcp_comm_backend": "mailbox"},
        {"dcp_comm_backend": "ag_rs"},
        {"pbm_enabled": False},
        {"qrep_enabled": False},
        # The segmented layout gathers the query even with replication on.
        {"use_seg_mla": True},
    ],
    ids=["mailbox", "ag_rs", "no-pbm", "no-qrep", "seg"],
)
def test_another_dcp_form_stays_unclassified(form):
    assert modules._mla(SimpleNamespace(**K3_MLA), "attn", "fp8") == Module(
        "attn", "mla_attention", (12, 16, 512, 64, 128, 128, 96), "fp8", 8
    )
    assert modules._mla(SimpleNamespace(**K3_MLA | form), "attn", "fp8", True) is None


def test_an_mla_at_dcp_1_is_read_as_before():
    one = K3_MLA | {"dcp_world_size": 1, "qrep_enabled": False, "pbm_enabled": False}
    assert modules._mla(SimpleNamespace(**one), "attn", "fp8") == Module(
        "attn", "mla_attention", (12, 16, 512, 64, 128, 128), "fp8"
    )


#: `mla.BUILD` at TP8 DCP8 under the DCP sub-config `sys.argv[3]` names,
#: aiter's MLA planner's arch probe answered as a simulated run's is, the
#: vision tower's config set as `test_run_modules_kimi_k3` sets it, and each
#: module's `qrep` kept.
BUILD = (
    mla.BUILD.replace(
        'driverless.install(str(root), "gfx950")\n',
        'driverless.install(str(root), "gfx950")\ndriverless._mla_arch_as("gfx950")\n',
    )
    .replace(
        "dpa = dict(",
        "dcp = dict(decode_context_parallel_size=8, "
        "dcp_config=json.loads(sys.argv[3]))\ndpa = dict(",
    )
    .replace('kv_cache_dtype="fp8", **dpa)', 'kv_cache_dtype="fp8", **dpa, **dcp)')
    .replace(k3.CONFIGURED, k3.CONFIGURED + k3.VISION)
    .replace("m.fused, m.layer, m.write]", "m.fused, m.layer, m.qrep]")
)


@functools.cache
def _k3_dcp8(dcp_config: str) -> tuple:
    """The published Kimi-K3, walked in a process of its own at TP8 DCP8
    under `dcp_config`, a JSON object."""
    assert BUILD.count("**dcp)") == BUILD.count("m.qrep]") == 1
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "model").mkdir()
        (pathlib.Path(root) / "model" / "config.json").write_text(json.dumps(k3.CONFIG))
        done = subprocess.run(
            [sys.executable, "-c", BUILD, "tp8", root, dcp_config],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=mla.TREE,
            env={**os.environ, "PYTHONPATH": str(mla.TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return tuple(
        Module(n, k, tuple(d), f, r, x, a, layer, qrep=q)
        for n, k, d, f, a, r, x, layer, q in json.loads(done.stdout.splitlines()[-1])
    )


def test_kimi_k3_at_tp8_dcp8_classifies_every_module_its_mla_over_the_group():
    walked = _k3_dcp8("{}")
    found = {}
    for m in walked:
        if m.kind in ("mla_attention", "mla_up") or m.qrep:
            key = (m.name.rsplit(".", 1)[-1], m.kind, m.dims, m.fmt, m.ranks, m.qrep)
            found[key] = found.get(key, 0) + 1
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    terms = StepRooflineBackend(machine, walked).price(step).terms

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # Each of the 24 full attention layers: 12 of the 96 heads a rank, padded
    # to 16, over the fp8 latent cache, the decode kernel running the group's
    # 96; the absorbed products over the group of 8; the query projection at
    # the group's 96 heads of 192 on a decode row. The linears read bf16:
    # this build quantizes none of the attention's.
    assert found == {
        ("attn", "mla_attention", (12, 16, 512, 64, 128, 128, 96), "fp8", 8, 0): 24,
        ("kv_b_proj", "mla_up", (12, 128, 128, 512, 8), "bf16", 1, 0): 24,
        ("q_b_proj", "gemm", (96 * 192, 1536), "bf16", 1, 8): 24,
    }
    assert {"roofline.mla_attention", "roofline.mla_up"} <= {t.name for t in terms}
    # DCP leaves the TP reduces as they are: every layer's attention output,
    # the 92 MoE layers' in `kimi_k3_post_attention_forward`, and each MoE's
    # shared experts' output all-reduced over TP8.
    reduced = ("self_attn.o_proj", "shared_experts.down_proj")
    groups = Counter(
        (m.name.rsplit(".", 2)[-2], m.ranks) for m in walked if m.name.endswith(reduced)
    )
    assert groups == {("self_attn", 8): 93, ("shared_experts", 8): 92}


def test_kimi_k3_at_tp8_dcp8_without_the_projection_before_the_merge_is_refused():
    walked = _k3_dcp8('{"enable_project_before_merge": false}')
    refused = [m.name for m in walked if m.kind == "unclassified"]

    assert len(refused) == 1
    assert refused[0].startswith("Attention at language_model.model.layers.")
    assert refused[0].endswith(".self_attn.attn")


#: An fp8 prefill of 4 new tokens over 10, 6 of them cached, by the path ATOM
#: takes (`chunk`, the DCP group, the format the chunked gather writes): the
#: bytes of K and V, and the rows `kv_b_proj` runs as a linear and as a
#: gather, with the gather's output format. The one-pass path gathers the
#: whole context's K and V in bf16, 300 elements at 15 a head, whatever
#: FlyDSL's gather serves. The chunked path's new tokens' K and V are 120 in
#: bf16, their K's rope of 4 read once a token, not a head (16 fewer); the
#: cached ones' 180 are at a byte where the gather writes fp8. Under DCP the
#: path is chunked below the chunk too.
FP8 = {
    "one-pass": (16384, 1, "fp8", 300 * 2, (0, 10, "bf16")),
    "chunked": (4, 1, "fp8", (120 - 16) * 2 + 180, (4, 6, "fp8")),
    "chunked-bf16-gather": (4, 1, "bf16", (120 - 16 + 180) * 2, (4, 6, "bf16")),
    "dcp": (16384, 2, "fp8", (120 - 16) * 2 + 180, (4, 6, "fp8")),
    "dcp-bf16-gather": (16384, 2, "bf16", (120 - 16 + 180) * 2, (4, 6, "bf16")),
}


@BOUND
@pytest.mark.parametrize("path", FP8)
def test_an_fp8_prefill_reads_what_reaches_its_module_once_by_hand(spec, path):
    chunk, group, out, kv, (linear, gathered, wrote) = FP8[path]
    fp8 = {"act": "fp8", "chunk": chunk, "kv_out": out}
    attn = Module(
        "attn", "mla_attention", DCP if group > 1 else mla.MLA, "fp8", group, **fp8
    )
    up = Module("up", "mla_up", UP if group > 1 else UP[:4], "fp8", rope=4, **fp8)
    # Two heads over the 34 pairs, QK at 10 and PV at 5, in fp8: Q of the 4
    # tokens at 10 and O at 5, both in bf16. The fp8 copies stay inside.
    kernel = Work({"fp8": 34 * 2 * (2 * 10 + 2 * 5)}, 4 * 2 * (10 + 5) * 2 + kv)
    if group > 1:
        # This rank's 3 of the 6 cached entries read, the 6 all-gathered over
        # the group, as at bf16.
        kernel += Work({}, 3 * 12) + allgather(2, 6 * 12)
    # Each gathered row's rope of 4 read at a byte, and written to both heads.
    moved = gemm(gathered, 22, 8, "fp8", "fp8", wrote).bytes
    moved += gathered * 4 * (1 + 2 * {"fp8": 1, "bf16": 2}[wrote])
    product = Work({"fp8": 2 * gathered * 22 * 8}, moved)
    if linear:
        product += gemm(linear, 22, 8, "fp8", "fp8") + Work({}, linear * 8)
    by_name = _price([attn, up], view(*PREFILL), spec)

    assert by_name["roofline.mla_attention"] == pytest.approx(_module(kernel, spec))
    assert by_name["roofline.mla_up"] == pytest.approx(_module(product, spec))


@BOUND
def test_an_fp8_prefill_with_nothing_cached_reads_its_own_tokens_by_hand(spec):
    attn = Module("attn", "mla_attention", mla.MLA, "fp8", act="fp8", chunk=4)
    # 4 tokens over themselves, 10 pairs: Q's 80, O's 40 and K and V's 120
    # elements in bf16, K's rope of 4 read once a token.
    moved = (80 + 40 + 120 - 16) * 2
    kernel = Work({"fp8": 10 * 2 * (2 * 10 + 2 * 5)}, moved)
    priced = _price([attn], view((4, 4, False)), spec)["roofline.mla_attention"]

    assert priced == pytest.approx(_module(kernel, spec))


#: `K3_MLA` asking for FlyDSL's fp8 prefill attention.
K3_FP8 = K3_MLA | {
    "use_flydsl_fp8_prefill_attn": True,
    "rope_is_zero_pad": False,
    "dtype": torch.bfloat16,
}


@pytest.mark.parametrize(
    "form",
    [{"rope_is_zero_pad": True}, {"dtype": torch.float16}],
    ids=["nope-zero-pad", "fp16-query"],
)
def test_an_fp8_prefill_flydsl_does_not_serve_is_read_as_before(form):
    # ATOM falls back to bf16 for a NoPE model's zero pad and a query not in
    # bf16 (`_check_flydsl_fp8_mha`).
    impl = SimpleNamespace(**K3_FP8 | form)

    assert modules._mla(impl, "attn", "fp8") == Module(
        "attn", "mla_attention", (12, 16, 512, 64, 128, 128, 96), "fp8", 8
    )


def test_a_sparse_mla_under_the_fp8_prefill_stays_unclassified():
    glm = dsa.GLM53_MLA | {"use_flydsl_fp8_prefill_attn": True}

    assert modules._mla(SimpleNamespace(**glm), "attn", "fp8", dsa=True) is None


#: The online quantization Kimi-K3's recipe runs (`recipes/Agentic-Kimi-K3.md`),
#: which quantizes `kv_b_proj` to fp8 with a scale a row.
PTPC = {
    "global_quant_config": "ptpc_fp8",
    "exclude_layer": [
        "lm_head",
        "model.embed_tokens",
        "*self_attn.[qkv]_conv1d*",
        "*block_sparse_moe.experts*",
        "*block_sparse_moe.routed_expert_*",
        "*vision_tower*",
        "*mm_projector*",
    ],
}
#: `BUILD` with the online quantization `sys.argv[4]` names, each module's
#: `chunk` and `kv_out` kept.
FP8_BUILD = BUILD.replace(
    "**dpa, **dcp)", "**dpa, **dcp, online_quant_config=json.loads(sys.argv[4]))"
).replace("m.qrep]", "m.qrep, m.chunk, m.kv_out]")


@functools.cache
def _k3_fp8(quant: str) -> tuple:
    """The published Kimi-K3, walked in a process of its own at TP8 DCP8
    under `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN`, its online quantization `quant`,
    a JSON object or null."""
    assert FP8_BUILD.count("sys.argv[4]") == FP8_BUILD.count("m.kv_out]") == 1
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "model").mkdir()
        (pathlib.Path(root) / "model" / "config.json").write_text(json.dumps(k3.CONFIG))
        done = subprocess.run(
            [sys.executable, "-c", FP8_BUILD, "tp8", root, "{}", quant],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=mla.TREE,
            env={
                **os.environ,
                "PYTHONPATH": str(mla.TREE),
                "ATOM_USE_FLYDSL_FP8_PREFILL_ATTN": "1",
                "ATOM_USE_FLYDSL_GATHER_KV_B_PROJ": "1",
            },
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return tuple(
        Module(n, k, tuple(d), f, r, x, a, layer, qrep=q, chunk=c, kv_out=o)
        for n, k, d, f, a, r, x, layer, q, c, o in json.loads(
            done.stdout.splitlines()[-1]
        )
    )


@pytest.mark.parametrize(
    "quant, gathered",
    [(json.dumps(PTPC), "fp8"), ("null", "bf16")],
    ids=["ptpc-fp8", "unquantized"],
)
def test_kimi_k3_under_the_fp8_prefill_classifies_every_module(quant, gathered):
    walked = _k3_fp8(quant)
    found = {}
    for m in walked:
        if m.kind in ("mla_attention", "mla_up"):
            key = (m.name.rsplit(".", 1)[-1], m.kind, m.dims, m.fmt, m.act)
            key += (m.ranks, m.chunk, m.kv_out)
            found[key] = found.get(key, 0) + 1
    up = "fp8" if quant != "null" else "bf16"

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # FlyDSL's fp8 kernel serves each of the 24 full attention layers' 12
    # heads of 192 and 128 on gfx950, past the default chunk of 16384 cached
    # tokens; its gather writes fp8 over the fp8 latent cache only where the
    # recipe's online quantization gives `kv_b_proj` an fp8 weight, and an
    # unquantized one takes the Triton gather, in bf16.
    assert found == {
        ("attn", "mla_attention", (12, 16, 512, 64, 128, 128, 96), "fp8", "fp8")
        + (8, 16384, gathered): 24,
        ("kv_b_proj", "mla_up", (12, 128, 128, 512, 8), up, up)
        + (1, 16384, gathered): 24,
    }
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(4096, 20480, False),))
    terms = StepRooflineBackend(machine, walked).price(step).terms
    assert {"roofline.mla_attention", "roofline.mla_up"} <= {t.name for t in terms}
