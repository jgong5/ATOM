# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over DSA sparse MLA and its indexer, as GLM-5.3 runs
them, alone and over a decode context-parallel group: a decode, a prefill
past the top k on the latent kernel, its indexer's logits written and read
by a top k of its own, one within it dense, and under DCP a prefill's "kv"
and "q" transports, the "q" merge packed or head-major; the
sparse forms left unclassified and the "kv" transport's bound as ATOM
resolves it; GLM-5.3's meta build at TP4 DCP4, its "q" merge on the route
each absorb binds, and at PP4 TP1, every module classified; and Kimi-K3.1's
meta build at TP8 and TP8 DCP8, alone and under its MLA DSpark draft, and
at PP2 TP4, its DSA layer's indexer and sparse MLA classified and priced.

Each price is checked against a count by hand, on a machine with no kernel
floor, once memory-bound and once compute-bound. The builds own their
processes because the driverless declarations are process-global.
"""

import concurrent.futures
import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import test_backend_step_roofline_mla as mla
import test_run_modules_dspark_k3 as dspark_k3
import test_run_modules_kimi_k3 as k3
from test_backend_step_roofline_v4 import BOUND, _module, _price, view

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, all_to_all, allgather, grouped_gemm
from compass.engines.atom.run import modules
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

#: The top k each query attends.
TOP = 4
#: A decode row's 1 and 2 query tokens over 10 and 7 entries: 23 causal
#: pairs, of which each query attends at most 4, 12 in all.
DECODE = [(1, 10, True), (2, 7, True)]
#: A prefill row of 4 new tokens over 6 cached ones, past the top k: 34
#: causal pairs, 16 within each query's top k.
PREFILL = [(4, 10, False)]


def _modules(dcp=1, bound=(), past=0):
    """A sparse MLA layer of `mla.MLA`'s widths, top k `TOP`: its attention,
    under a DCP group the 8 heads its decode kernel runs, the 16 a "q"
    prefill pads them to and the rows `past` which its merge goes head-major;
    its up-projection; and its indexer of 2 heads of 8, at fp8, and its top
    k. `bound` is the "kv" transport's."""
    sparse = (TOP, *bound)
    dims = mla.MLA + ((8, 16, past) if dcp > 1 else ())
    up = (2, 6, 5, 8) + ((dcp,) if dcp > 1 else ())
    return [
        Module("attn", "mla_attention", dims, "fp8", dcp, sparse=sparse),
        Module("up", "mla_up", up, "fp8", act="fp8", sparse=sparse),
        Module("indexer", "dsa_index", (2, 8, TOP), "fp8", dcp),
        Module("indexer.topk", "dsa_topk", (TOP, dcp)),
    ]


def _absorbed(rows, into, out):
    """The two absorbed products over `rows` rows, into the latent width at
    `into` heads and out to the value width at `out`."""
    work = grouped_gemm(rows * into, 8, 6, into, "fp8", "fp8")
    return work + grouped_gemm(rows * out, 5, 8, out, "fp8", "fp8")


def _expect(spec, attn, up, index, topk=None):
    """The layer's terms by hand, its top k's where a prefill scores."""
    terms = {
        "roofline.mla_attention": pytest.approx(_module(attn, spec)),
        "roofline.mla_up": pytest.approx(_module(up, spec)),
        "roofline.dsa_index": pytest.approx(_module(index, spec)),
    }
    if topk is not None:
        terms["roofline.dsa_topk"] = pytest.approx(_module(topk, spec))
    return terms


@BOUND
def test_a_sparse_decode_attends_each_querys_top_k_by_hand(spec):
    # Four kernel heads score each of the 12 pairs at 8 + 4 and sum values at
    # 8: Q of 3 tokens and the 4 + 4 entries the requests select at a byte,
    # the latent output in bf16.
    attn = Work({"fp8": 12 * 4 * (2 * 12 + 2 * 8)})
    attn += Work({}, 3 * 4 * 12 + 8 * 12 + 3 * 4 * 8 * 2)
    # The indexer: each query's 2 heads of 8 read once, in bf16, each new key
    # read in bf16 and written at a byte; every query scores all 23 pairs,
    # reading the 9 + 5 keys already cached.
    index = Work({"fp8": 2 * 2 * 8 * 23}, 3 * 16 * 2 + 3 * (16 + 8) + 14 * 8)

    assert _price(_modules(), view(*DECODE), spec) == _expect(
        spec, attn, _absorbed(3, 2, 2), index
    )


@BOUND
def test_a_prefill_past_the_top_k_runs_the_latent_kernel_and_within_it_dense(spec):
    # Its 4 queries attend 4 keys each, the request selecting 4 entries: the
    # latent kernel at the 4 padded heads, as a decode's, absorbed alike.
    attn = Work({"fp8": 16 * 4 * 40}, 4 * 4 * 12 + 4 * 12 + 4 * 4 * 16)
    # The indexer scores all 34 pairs, reading the 6 cached keys and writing
    # each pair's logit in fp32; its top k reads them and writes the 4 rows' 4
    # selections, an int32 each.
    index = Work({"fp8": 2 * 2 * 8 * 34}, 4 * 16 * 2 + 4 * (16 + 8))
    index += Work({}, 6 * 8 + 34 * 4)
    topk = Work({}, (34 + 4 * 4) * 4)
    assert _price(_modules(), view(*PREFILL), spec) == _expect(
        spec, attn, _absorbed(4, 2, 2), index, topk
    )
    # Within the top k it runs as dense MLA, and the indexer writes alone.
    within = view((3, 4, False))
    dense = [dataclasses.replace(m, sparse=()) for m in _modules()[:2]]
    priced = _price(_modules(), within, spec)
    assert priced == _price(dense, within, spec) | {
        "roofline.dsa_index": pytest.approx(
            _module(Work({}, 3 * 16 * 2 + 3 * (16 + 8)), spec)
        )
    }


@BOUND
def test_a_sparse_dcp4_decode_runs_the_groups_heads_over_its_share_by_hand(spec):
    # The group's 8 kernel heads over this rank's quarter of the 12 pairs and
    # 8 entries, Q of 3 tokens at 8 heads, the latent output in bf16; then the
    # merge of the 2 real heads, as dense MLA's, the LSE it packs left inside.
    attn = Work({"fp8": 12 / 4 * 8 * 40})
    attn += Work({}, 3 * 8 * 12 + 8 / 4 * 12 + 3 * 8 * 8 * 2)
    sent = 3 * 2 * 4 * (5 + 2) * 2
    attn += Work({}, 3 * 2 * 4 * 5 * 2) + all_to_all(4, sent)
    attn += Work({}, sent + 3 * 2 * 5 * 2)
    # The indexer: every query read, a quarter of the keys written; its quarter
    # of the 23 pairs and 14 cached keys; then each row's 4 top-k scores
    # all-gathered from the 4 ranks in fp32.
    index = Work({"fp8": 2 * 2 * 8 * 23 / 4}, 3 * 16 * 2 + 3 / 4 * (16 + 8))
    index += Work({}, 14 / 4 * 8) + allgather(4, 4 * 3 * 4 * 4)
    priced = _price(_modules(4, (100, 0, 100)), view(*DECODE), spec)

    assert sent == 336
    assert priced == _expect(spec, attn, _absorbed(3, 8, 8), index)


@BOUND
@pytest.mark.parametrize(
    "transport,past",
    [("kv", 0), ("q", 0), ("q", 4), ("q", 3)],
    ids=["kv", "q-packed", "q-within-the-tail", "q-head-major"],
)
def test_a_sparse_dcp4_prefill_takes_the_kv_or_the_q_transport_by_hand(
    spec, transport, past
):
    # "kv" while the 10 context tokens are at most 2 + 2 a new token; at 1 a
    # new token, at most 6, "q".
    bound = (2, 2 if transport == "kv" else 1, 100)
    if transport == "kv":
        # This rank's 2.5 of the 10 entries read, the 10 all-gathered; the
        # kernel then at the rank's 4 padded heads, as at DCP 1, and the output
        # projected at its 2 heads.
        attn = Work({}, 10 / 4 * 12) + allgather(4, 10 * 12)
        attn += Work({"fp8": 16 * 4 * 40}, 4 * 4 * 12 + 4 * 12 + 4 * 4 * 16)
        out = 2
    else:
        # The rank's 2 heads of the 4 queries all-gathered at a byte; the
        # kernel at the 16 heads the group's 8 pad to, over this rank's
        # quarter of the 16 pairs and 4 entries; the output projected at the
        # group's 8 heads and merged as a decode's, packed, on the default
        # route or the bf16 absorb's tail of 4 rows; past a tail of 3, sent as
        # it lies.
        attn = allgather(4, 4 * 2 * 4 * 12)
        attn += Work({"fp8": 16 / 4 * 16 * 40})
        attn += Work({}, 4 * 16 * 12 + 4 / 4 * 12 + 4 * 16 * 8 * 2)
        sent = 4 * 2 * 4 * (5 + 2) * 2
        attn += all_to_all(4, sent) + Work({}, sent + 4 * 2 * 5 * 2)
        if past != 3:
            attn += Work({}, 4 * 2 * 4 * 5 * 2)
        out = 8
    # The indexer scores its quarter of the 34 pairs against all 10 keys but
    # the 1 of the 4 new ones it wrote; its quarter of the 6 cached keys read,
    # all 10 gathered; their logits written in fp32, and the 4 rows' selections
    # of 4 int32 all-gathered; its top k reads its quarter's logits and writes
    # its quarter of the selections.
    index = Work({"fp8": 2 * 2 * 8 * 34 / 4}, 4 * 16 * 2 + 4 / 4 * (16 + 8))
    index += Work({}, (10 - 1) * 8 + 6 / 4 * 8 + 34 / 4 * 4)
    index += allgather(4, 10 * 8) + allgather(4, 4 * 4 * 4)
    topk = Work({}, (34 + 4 * 4) / 4 * 4)
    priced = _price(_modules(4, bound, past), view(*PREFILL), spec)

    assert priced == _expect(spec, attn, _absorbed(4, 2, out), index, topk)


#: GLM-5.3's MLA impl at TP4 DCP4 as its meta build reads it: 16 of the 64
#: heads a rank, the decode kernel and a "q" prefill running the group's 64,
#: the default fp8 absorb's prefill merge, which packs.
GLM53_MLA = {
    "is_sparse_mla": True,
    "use_flydsl_fp8_prefill_attn": False,
    "use_triton_mla": False,
    "kv_shuffled": False,
    "dcp_prefill_qrep": False,
    "kv_cache_dtype": "fp8",
    "dcp_world_size": 4,
    "qrep_enabled": True,
    "use_seg_mla": False,
    "pbm_enabled": True,
    "dcp_comm_backend": "a2a",
    "num_heads": 16,
    "padded_num_heads": 16,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 192,
    "v_head_dim": 256,
    "dcp_kernel_num_heads": 64,
    "dcp_sparse_prefill_num_heads": 64,
    "topk_tokens": 2048,
    "_dcp_prefill_merge_out": SimpleNamespace(__name__="_dcp_project_merge_out"),
}
#: Its "kv" transport's bound under ATOM's defaults: "auto", 200K tokens of
#: context plus 52 a new token at 16 heads a rank, at most 2**20.
AUTO = (200 * 1024, 52, 1 << 20)


@pytest.mark.parametrize(
    "form",
    [{"use_triton_mla": True}, {"kv_shuffled": True}, {"dcp_prefill_qrep": True}],
    ids=["triton-decode", "shuffled-cache", "prefill-qrep"],
)
def test_a_sparse_form_not_priced_stays_unclassified(form):
    glm = SimpleNamespace(**GLM53_MLA)
    attention = Module(
        "attn",
        "mla_attention",
        (16, 16, 512, 64, 192, 256, 64, 64, 0),
        "fp8",
        4,
        sparse=(2048, *AUTO),
    )

    assert modules._mla(glm, "attn", "fp8", dsa=True) == attention
    form = SimpleNamespace(**GLM53_MLA | form)
    assert modules._mla(form, "attn", "fp8", dsa=True) is None
    # Outside a DSA attention priced here, any sparse MLA.
    assert modules._mla(glm, "attn", "fp8") is None
    # At DCP 1 a sparse MLA carries its top k alone, and a replicated
    # prefill query, which needs the group, changes nothing.
    one = SimpleNamespace(**GLM53_MLA | {"dcp_world_size": 1, "dcp_prefill_qrep": True})
    assert modules._mla(one, "attn", "fp8", dsa=True) == Module(
        "attn", "mla_attention", (16, 16, 512, 64, 192, 256), "fp8", sparse=(2048,)
    )


@pytest.mark.parametrize(
    "env,heads,kv,bound",
    [
        ({}, 16, "fp8", AUTO),
        ({}, 8, "fp8", (200 * 1024, 40, 1 << 20)),
        ({"ATOM_DCP_SPARSE_PREFILL": "q"}, 16, "fp8", (-1, 0, 0)),
        (
            {"ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS": "4096"},
            16,
            "fp8",
            AUTO[:2] + (4096,),
        ),
        ({"ATOM_DCP_SPARSE_PREFILL": "kv"}, 16, "fp8", (1 << 20, 0, 1 << 20)),
        ({}, 16, "bf16", (-1, 0, 0)),
        ({"ATOM_MLA_PAGE_SIZE": "64"}, 16, "fp8", (-1, 0, 0)),
    ],
    ids=["auto", "auto-8-heads", "q", "auto-capped", "kv", "bf16-cache", "page-64"],
)
def test_the_kv_transport_bound_is_the_builders(monkeypatch, env, heads, kv, bound):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    impl = SimpleNamespace(num_heads=heads, kv_cache_dtype=kv)

    assert modules._kv_bound(impl) == bound


#: GLM-5.3's config, `amd/GLM-5.3-MXFP4`'s less its quantization: every
#: linear reads bf16 here. Its first three layers and every fourth from the
#: seventh select their own top k, the rest reuse it; the first three are
#: dense, the rest MoE.
GLM53 = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "model_type": "glm_moe_dsa",
    "dtype": "bfloat16",
    "attention_bias": False,
    "first_k_dense_replace": 3,
    "head_dim": 192,
    "hidden_act": "silu",
    "hidden_size": 6144,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_share_for_mtp_iteration": True,
    "index_skip_topk_offset": 3,
    "index_topk": 2048,
    "index_topk_freq": 4,
    "index_topk_pattern": None,
    "indexer_rope_interleave": True,
    "indexer_types": ["full"] * 3
    + ["shared"] * 3
    + ["full", "shared", "shared", "shared"] * 18,
    "intermediate_size": 12288,
    "kv_lora_rank": 512,
    "max_position_embeddings": 1048576,
    "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
    "moe_intermediate_size": 2048,
    "moe_layer_freq": 1,
    "moe_router_dtype": "float32",
    "n_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 78,
    "num_key_value_heads": 64,
    "num_nextn_predict_layers": 1,
    "q_lora_rank": 2048,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-05,
    "rope_interleave": True,
    "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "v_head_dim": 256,
    "vocab_size": 154880,
}

#: Builds the model under argv's root at the ATOM arguments argv gives,
#: driverless with aiter's MLA planner answering gfx950 as a simulated run's
#: does, on a fake pipeline group standing at argv's stage, and prints the
#: modules the walk reads off it and its drafter, as a simulated run walks
#: them.
BUILD = """
import dataclasses, json, sys
root, rank, *atom_args = sys.argv[1:]
from compass.engines.atom.run.modules import _build, drafter, walk
config, tree = _build(root + "/model", 1, atom_args, "gfx950", root, int(rank))
print(json.dumps([dataclasses.asdict(m) for m in walk(tree, drafter(config))]))
"""
#: GLM-5.3's MTP3 at an fp8 KV cache, a prefill instance's under a pipeline.
MTP3 = ("--kv_cache_dtype", "fp8", "--method", "mtp", "--num-speculative-tokens", "3")
PRODUCER = (
    "--kv-transfer-config",
    '{"kv_role": "kv_producer", "kv_connector": "compass"}',
)


@functools.cache
def _glm53(*atom_args: str, env: tuple = ()) -> tuple:
    """GLM-5.3 walked at `atom_args` and the `env` pairs, a process of its own
    a pipeline stage."""
    return _stages(BUILD, {"model": GLM53}, atom_args, env)


def _module_of(held):
    """The module a `BUILD` printed as `held`, those it holds alike."""
    if isinstance(held, dict):
        return Module(**{k: _module_of(v) for k, v in held.items()})
    return tuple(map(_module_of, held)) if isinstance(held, list) else held


def _stages(build: str, configs: dict, atom_args, env=()) -> tuple:
    """The models of `configs`, each written to its name under a root, walked
    by `build` at `atom_args`, ``<root>`` in them that root, and the `env`
    pairs, a process and a root of its own a pipeline stage."""
    pp = int(atom_args[atom_args.index("-pp") + 1]) if "-pp" in atom_args else 1

    def stage(rank):
        with tempfile.TemporaryDirectory() as root:
            for name, config in configs.items():
                (pathlib.Path(root) / name).mkdir()
                (pathlib.Path(root) / name / "config.json").write_text(
                    json.dumps(config)
                )
            args = [a.replace("<root>", root) for a in atom_args]
            done = subprocess.run(
                [sys.executable, "-c", build, root, str(rank), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=900,
                cwd=mla.TREE,
                env={**os.environ, **dict(env), "PYTHONPATH": str(mla.TREE)},
            )
        assert done.returncode == 0, done.stderr[-4000:]
        return json.loads(done.stdout.splitlines()[-1])

    with concurrent.futures.ThreadPoolExecutor(pp) as pool:
        stages = list(pool.map(stage, range(pp)))
    return tuple(map(_module_of, stages))


def _counts(walked):
    found = {}
    for m in walked:
        if m.kind in ("mla_attention", "mla_up", "dsa_index") or m.qrep:
            key = (m.name.rsplit(".", 1)[-1], m.kind, m.dims, m.ranks, m.passes)
            key += (m.qrep, m.sparse)
            found[key] = found.get(key, 0) + 1
    return found


def test_glm_5_3_at_tp4_dcp4_classifies_every_module_its_dsa_over_the_group():
    (walked,) = _glm53("-tp", "4", "--decode-context-parallel-size", "4", *MTP3)
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    backend = StepRooflineBackend(machine, walked)
    decode = BatchView((RequestShape(4, 65536, True),) * 64, graph_rows=64)
    sparse = (2048, *AUTO)

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # Its fused key write (`use_qk_rope_cache_fusion`, on by default) norms and
    # rotates the indexer's keys: of its submodules, its linears alone price,
    # `wk_weights_proj` the MTP layer's, the target's folded into its
    # attention's projection; its top k runs a kernel of its own.
    held = {m.name.rsplit(".", 1)[-1] for m in walked if ".indexer." in m.name}
    assert held == {"wq_b", "wk_weights_proj", "topk"}
    # Each of the 78 layers' sparse MLA at 16 of the 64 heads a rank, the
    # group's 64 on the decode kernel and a "q" prefill; the 21 layers that
    # select their own top k run the indexer's 32 heads of 128 over the
    # group; and the MTP layer the same in each of its 3 passes, DCP sharing
    # no selection between them. The default fp8 absorb's "q" merge always
    # packs.
    attention = (16, 16, 512, 64, 192, 256, 64, 64, 0)
    assert _counts(walked) == {
        ("mla_attn", "mla_attention", attention, 4, 0, 0, sparse): 78,
        ("mla_attn", "mla_attention", attention, 4, 3, 0, sparse): 1,
        ("kv_b_proj", "mla_up", (16, 192, 256, 512, 4), 1, 0, 0, sparse): 78,
        ("kv_b_proj", "mla_up", (16, 192, 256, 512, 4), 1, 3, 0, sparse): 1,
        ("q_b_proj", "gemm", (64 * 256, 2048), 1, 0, 4, ()): 78,
        ("q_b_proj", "gemm", (64 * 256, 2048), 1, 3, 4, ()): 1,
        ("indexer", "dsa_index", (32, 128, 2048), 4, 0, 0, ()): 21,
        ("indexer", "dsa_index", (32, 128, 2048), 4, 3, 0, ()): 1,
    }
    # A decode step and prefills within the top k, past it under "kv" and
    # past the "kv" bound under "q" all price.
    for step in (
        decode,
        view((2048, 2048, False)),
        view((2048, 8192, False)),
        view((2048, 400_000, False)),
    ):
        names = {t.name for t in backend.price(step).terms}
        assert {"roofline.mla_attention", "roofline.dsa_index"} <= names


def test_glm_5_3_at_tp4_dcp4_under_the_bf16_absorb_packs_a_q_merge_to_32_rows():
    bf16 = (("ATOM_MLA_ABSORB_BF16", "1"),)
    dcp4 = ("-tp", "4", "--decode-context-parallel-size", "4")
    (walked,) = _glm53(*dcp4, *MTP3, env=bf16)

    # Its bf16 W_V binds the route that sends past 32 rows head-major, in each
    # of the 78 layers and the MTP layer.
    attention = [m.dims for m in walked if m.kind == "mla_attention"]
    assert attention == [(16, 16, 512, 64, 192, 256, 64, 64, 32)] * 79


def test_glm_5_3_at_pp4_tp1_classifies_every_module_on_every_stage():
    stages = _glm53("-pp", "4", *MTP3, *PRODUCER)
    own = [
        {m.layer for m in s if m.kind == "mla_attention" and not m.passes}
        for s in stages
    ]

    assert [m.name for s in stages for m in s if m.kind == "unclassified"] == []
    # The stages hold the 78 layers between them, each its own.
    assert sorted(layer for layers in own for layer in layers) == list(range(78))
    # At TP1 every MLA runs its 64 heads, sparse over its top k alone, and the
    # MTP layer's indexer runs in its first pass alone, the later two reusing
    # its selection.
    last = _counts(stages[-1])
    attention = ("mla_attn", "mla_attention", (64, 64, 512, 64, 192, 256), 1)
    assert last[attention + (3, 0, (2048,))] == 1
    assert last[("indexer", "dsa_index", (32, 128, 2048), 1, 1, 0, ())] == 1


#: Kimi-K3.1's DSA config (`dsa_config`), its indexer of 32 heads of 128 with
#: no rope, on the one full attention layer of the cut below.
K31_DSA = {
    "dsa_layers": [2],
    "index_topk": 2048,
    "index_num_heads": 32,
    "index_head_dim": 128,
    "index_rope_dim": 0,
    "index_k_norm_type": "layernorm",
    "indexer_use_fp8": False,
    "index_topk_freq": 1,
    "index_skip_topk_offset": 1,
}
#: Kimi-K3.1, the published Kimi-K3 with that DSA config as ATOM loads it, cut
#: to its first two layers, a KDA one then a DSA one.
K31 = {
    **k3.CONFIG,
    "text_config": k3.CONFIG["text_config"]
    | {
        "num_hidden_layers": 2,
        "linear_attn_config": k3.CONFIG["text_config"]["linear_attn_config"]
        | {"kda_layers": [1], "full_attn_layers": [2]},
        "dsa_config": K31_DSA,
    },
}
#: The caches `recipes/Kimi-K3.1.md` launches with: the latent KV in bf16, the
#: index keys in fp8.
K31_CACHES = ("--kv_cache_dtype", "bf16", "--index-cache-dtype", "fp8")
TP8 = ("-tp", "8")
DCP8 = ("-tp", "8", "--decode-context-parallel-size", "8")
#: Kimi-K3's MLA DSpark draft at 7 (`test_run_modules_dspark_k3.DRAFT`, two
#: layers tapping the cut's two), as the recipe runs it.
DSPARK = ("--method", "dspark", "--draft-model", "<root>/draft")
DSPARK += ("--num-speculative-tokens", "7")
#: `BUILD` with the vision tower's config, which ATOM reads through the
#: checkpoint's own configuration code, taken from config.json as
#: `test_run_modules_kimi_k3` takes it.
K31_BUILD = BUILD.replace(
    "config, tree = ",
    "import atom.config\n"
    "from types import SimpleNamespace\n"
    'raw = json.load(open(root + "/model/config.json"))\n'
    'vision = SimpleNamespace(**raw["vision_config"])\n'
    "put = atom.config.set_current_atom_config\n"
    "def put_vision(config):\n"
    "    config.multimodal_config = SimpleNamespace(vision_config=vision)\n"
    "    put(config)\n"
    "atom.config.set_current_atom_config = put_vision\n"
    "config, tree = ",
)
#: The DSA layer's attention in the cut.
K31_LAYER = "language_model.model.layers.1.self_attn"


@functools.cache
def _k31(*atom_args: str, env: tuple = ()) -> tuple:
    """`K31` walked at the recipe's caches and `atom_args`, a process of its
    own a pipeline stage, under Kimi-K3's MLA draft where they name it."""
    assert K31_BUILD.count("multimodal_config") == 1
    configs = {"model": K31, "draft": dspark_k3.DRAFT}
    return _stages(K31_BUILD, configs, (*K31_CACHES, *atom_args), env)


def _dsa_layer(walked) -> set:
    """The DSA layer's modules, each by its name in the layer, kind, dims,
    format, group, query replication and top k."""
    return {
        (m.name.removeprefix(K31_LAYER), m.kind, m.dims, m.fmt, m.ranks, m.qrep)
        + (m.sparse,)
        for m in walked
        if m.name.startswith(K31_LAYER)
    }


def _k31_common(tp: int) -> set:
    """What the DSA layer runs at `tp` outside its attention kernels and the
    projections around them, DCP or not: one replicated GEMM of q_a, kv_a,
    the index key and the index heads' weights (1536 + 512 + 64 + 128 + 32
    rows); the two latent norms; the gate's projection, its sigmoid and the
    output projection at the rank's heads, the last all-reduced over the TP
    group: by itself at TP4, and at TP8, where it leaves its partial sum to
    the MoE layer's row-shardable tail, by `kimi_k3_post_attention_forward`,
    DCP or not; the indexer's replicated `wq_b`, 32 heads of 128 from the
    q latent. The NoPE key write norms the index keys and the attention's
    NoPE rotary runs nothing."""
    heads = 96 // tp
    return {
        (".fused_qkv_a_proj", "gemm", (2272, 7168), "bf16", 1, 0, ()),
        (".q_a_layernorm", "norm", (1536,), "bf16", 1, 0, ()),
        (".kv_a_layernorm", "norm", (512,), "bf16", 1, 0, ()),
        (".g_proj", "gemm", (heads * 128, 7168), "bf16", 1, 0, ()),
        (".gate", "act", (heads * 128,), "bf16", 1, 0, ()),
        (".o_proj", "gemm", (7168, heads * 128), "bf16", tp, 0, ()),
        (".indexer.wq_b", "gemm", (32 * 128, 1536), "bf16", 1, 0, ()),
    }


def _priced(walked, drafted: bool):
    """`walked` prices a decode step, a prefill within the top k and one past
    it, each through its sparse MLA and its indexer; a verify step's draft,
    where `drafted`, through the draft's dense MLA."""
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    backend = StepRooflineBackend(machine, walked)
    decode = BatchView((RequestShape(1, 65536, True),) * 64, graph_rows=64)
    for step in (decode, view((2048, 2048, False)), view((2048, 8192, False))):
        names = {t.name for t in backend.price(step).terms}
        assert {"roofline.mla_attention", "roofline.dsa_index"} <= names
    if drafted:
        verify = BatchView((RequestShape(8, 4096, True),), produces_output=True)
        draft = {t.name: t.seconds for t in backend.price(verify).draft_terms}
        assert draft["draft roofline.mla_attention"] > 0


@pytest.mark.parametrize("drafted", [False, True], ids=["alone", "dspark"])
def test_kimi_k3_1_at_tp8_prices_its_dsa_layer(drafted):
    (walked,) = _k31(*TP8, *(DSPARK if drafted else ()))

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # Its 12 of the 96 heads a rank, padded to the decode kernel's 16, sparse
    # over the top 2048 of the bf16 latent cache, the up-projection too; the
    # q projection at the rank's heads; the indexer's 32 heads of 128 scored
    # at fp8 on every rank.
    assert _dsa_layer(walked) == _k31_common(8) | {
        (".q_b_proj", "gemm", (12 * 192, 1536), "bf16", 1, 0, ()),
        (".kv_b_proj", "mla_up", (12, 128, 128, 512), "bf16", 1, 0, (2048,)),
        (".indexer", "dsa_index", (32, 128, 2048), "fp8", 1, 0, ()),
        (".indexer.topk", "dsa_topk", (2048, 1), "bf16", 1, 0, ()),
        (".attn", "mla_attention", (12, 16, 512, 64, 128, 128), "bf16", 1, 0)
        + ((2048,),),
    }
    # The draft's MLA is dense, 8 of its 64 heads a rank.
    attends = {m.dims for m in walked if m.draft and m.kind == "mla_attention"}
    assert attends == ({(8, 16, 512, 64, 128, 128)} if drafted else set())
    _priced(walked, drafted)


@pytest.mark.parametrize("drafted", [False, True], ids=["alone", "dspark"])
def test_kimi_k3_1_at_tp8_dcp8_prices_its_dsa_layer_over_the_group(drafted):
    (walked,) = _k31(*DCP8, *(DSPARK if drafted else ()))

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # Over the group: the decode kernel runs the group's 96 heads, a "q"
    # prefill gathers them to 128, and the merge always packs (the default
    # fp8 absorb's route); a bf16 cache never takes the "kv" transport. The
    # absorbed products and a decode row's query at the group's heads; the
    # indexer's keys one in 8 a rank.
    sparse = (2048, -1, 0, 0)
    assert _dsa_layer(walked) == _k31_common(8) | {
        (".q_b_proj", "gemm", (96 * 192, 1536), "bf16", 1, 8, ()),
        (".kv_b_proj", "mla_up", (12, 128, 128, 512, 8), "bf16", 1, 0, sparse),
        (".indexer", "dsa_index", (32, 128, 2048), "fp8", 8, 0, ()),
        (".indexer.topk", "dsa_topk", (2048, 8), "bf16", 1, 0, ()),
        (".attn", "mla_attention", (12, 16, 512, 64, 128, 128, 96, 128, 0))
        + ("bf16", 8, 0, sparse),
    }
    attends = {
        (m.dims, m.ranks) for m in walked if m.draft and m.kind == "mla_attention"
    }
    assert attends == ({((8, 16, 512, 64, 128, 128, 64), 8)} if drafted else set())
    _priced(walked, drafted)


PROMPT = RequestShape(128, 128, False)


def test_a_decode_whose_indexers_run_in_the_shared_kernel_opens_in_a_floor():
    # Unquantized, as that kernel reads its operands.
    served, off = (
        StepRooflineBackend(_machine(), _glm53("-tp", "4", *MTP3, env=env)[0])
        for env in ((), (("ATOM_MONO_ENABLE", "0"),))
    )
    decode, verify = RequestShape(1, 1024, True), RequestShape(4, 1024, True)
    uneven, floor = RequestShape(3, 1024, True), _machine().value(
        "device.kernel_floor_s"
    )
    for rows, launches in (
        ((decode,), 1),
        ((verify,) * 16, 1),
        ((verify,) * 17, 0),
        ((verify, uneven), 0),
        ((PROMPT,), 0),
        ((PROMPT, decode), 0),
    ):
        step = BatchView(rows, produces_output=True)
        own, bare = (sum(t.seconds for t in b.price(step).terms) for b in (served, off))
        assert own - bare == pytest.approx(launches * floor, abs=1e-12)


def _dcp_drafted(drafter: str, *args, env=()):
    """GLM-5.3 under its serial drafter, or Kimi-K3.1 under its block one, over a
    decode context-parallel group."""
    if drafter == "serial":
        dcp = ("-tp", "4", "--decode-context-parallel-size", "4")
        return _glm53(*dcp, *MTP3, *args, env=env)[0]
    return _k31(*DCP8, *DSPARK, *args, env=env)[0]


def _draft_s(walked, row, rows: int, card="mi355x-node2", **stated) -> float:
    """The draft's seconds on a step of `rows` times `row`."""
    step = BatchView((row,) * rows, produces_output=True, **stated)
    cost = StepRooflineBackend(_machine(card), walked).price(step)
    return sum(t.seconds for t in cost.draft_terms)


def _machine(card="mi355x-node2") -> MachineSpec:
    path = mla.MI355X.with_name(f"{card}.json")
    return MachineSpec.from_mapping(json.loads(path.read_text()))


@pytest.mark.parametrize("drafter", ["serial", "block"])
@pytest.mark.parametrize(
    "args,env,rows",
    [
        (("--enforce-eager",), (), 1),
        ((), (("ATOM_DRAFT_CUDAGRAPH", "0"),), 1),
        (("--cudagraph-capture-sizes", "[1,2]"), (), 3),
    ],
    ids=["graphs-off", "draft-graphs-off", "past-the-ladder"],
)
def test_a_draft_pass_no_graph_holds_merges_in_two_kernels(drafter, args, env, rows):
    # A merge replayed from a graph takes one kernel, an eager one two. After a
    # prefill the first of the serial drafter's 3 passes is eager either way,
    # which leaves 2 merges of its one layer; the block drafter's one pass
    # merges in each of its 2 layers.
    built, graphs = _dcp_drafted(drafter, *args, env=env), _dcp_drafted(drafter)
    more = _draft_s(built, PROMPT, rows) - _draft_s(graphs, PROMPT, rows)
    assert more == pytest.approx(2 * _machine().value("device.kernel_floor_s"))
    if rows > 1:  # on the ladder it replays
        assert _draft_s(built, PROMPT, 2) == _draft_s(graphs, PROMPT, 2)
    if "--enforce-eager" not in args:  # the target replays still
        target = [
            [m for m in w if not m.draft and not m.passes] for w in (built, graphs)
        ]
        assert target[0] == target[1]


@pytest.mark.parametrize("drafter", ["serial", "block"])
def test_an_eager_decodes_draft_is_priced_as_a_captured_ones(drafter):
    # ATOM looks a draft's graph up by its padded batch alone: 9 requests pad to 16.
    row, bs = RequestShape(8, 128, True), 16 if drafter == "serial" else None
    eager, captured = (
        _draft_s(_dcp_drafted(drafter), row, 9, draft_bs=bs, **{pad: 16})
        for pad in ("target_bs", "graph_rows")
    )
    assert eager == captured


@pytest.mark.parametrize(
    "card,row,padded",
    [
        ("mi355x-node2", PROMPT, {"target_bs": 48}),
        ("mi455-b0", RequestShape(8, 128, True), {"graph_rows": 48}),
    ],
    ids=["prefill", "captured decode"],
)
def test_a_block_drafts_merge_takes_two_kernels_where_its_padded_batch_does(
    card, row, padded
):
    # The mailbox holds 256 rows, 36 blocks of 7; 33 requests pad to 48.
    walked = _dcp_drafted("block")
    more = _draft_s(walked, row, 33, card, **padded) - _draft_s(walked, row, 33, card)
    assert more == pytest.approx(2 * _machine(card).value("device.kernel_floor_s"))


def test_a_block_draft_past_the_mailbox_merges_in_two_kernels_on_the_ladder():
    # The default ladder captures 64 requests; their 448 rows pass the mailbox's 256.
    seconds = _draft_s(_dcp_drafted("block"), PROMPT, 64)
    assert seconds == pytest.approx(259.12e-6, abs=5e-9)


def test_kimi_k3_1_at_pp2_tp4_prices_its_dsa_layer_on_its_stage():
    stages = _k31("-pp", "2", "-tp", "4")

    assert [m.name for s in stages for m in s if m.kind == "unclassified"] == []
    # The first stage holds the KDA layer, the second the DSA layer: 24 of
    # the 96 heads a rank, padded to the decode kernel's 32, sparse over the
    # top 2048; the indexer whole on every rank.
    assert not _dsa_layer(stages[0])
    assert _dsa_layer(stages[1]) == _k31_common(4) | {
        (".q_b_proj", "gemm", (24 * 192, 1536), "bf16", 1, 0, ()),
        (".kv_b_proj", "mla_up", (24, 128, 128, 512), "bf16", 1, 0, (2048,)),
        (".indexer", "dsa_index", (32, 128, 2048), "fp8", 1, 0, ()),
        (".indexer.topk", "dsa_topk", (2048, 1), "bf16", 1, 0, ()),
        (".attn", "mla_attention", (24, 32, 512, 64, 128, 128), "bf16", 1, 0)
        + ((2048,),),
    }
    _priced(stages[1], drafted=False)
