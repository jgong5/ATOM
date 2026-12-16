# SPDX-License-Identifier: MIT
"""GLM-5.3-Flash's meta build under the step roofline (#4186, #3984).

`validate.bound._build` remaps the quantization config's layer names before it
builds, as ATOM's runner does, so GLM-5.3-Flash's KDA in-projection fusion
builds on the meta device; `walk` then classifies every module of its target
and of its MTP drafter (`Glm5NextMTP`, a serial drafter): each layer's two
hyper-connection mixes, V4's, its norms inside them; its DSA layer's sparse
MLA over the top `index_topk` keys, its k-pool indexer and the fp32 router
gate; its dense FFN's SwiGLU. The drafter's indexer runs in its first pass
alone, its selection shared with the later passes
(`index_share_for_mtp_iteration`).

GLM-5.3-Flash's config is its checkpoint's (`glm5_3_flash_config.json`), cut
to two layers (a KDA one with the dense FFN, a DSA one with the MoE; its MTP
layer then layer 2) and its quantization excludes to theirs. It is built at
TP 4, fp8 KV, MTP3, on `tests/compass/machines/mi355x-gpu40.json`, in a
process of its own, as `test_run_modules_mtp` builds its models; and at TP 4
DCP 4 with MTP3, its DSA layer and its drafter's then over the group, the
drafter's indexer in every pass (`EagleProposer` shares no selection under
DCP).
"""

import json
import os
import pickle
import subprocess
import sys

import pytest
from test_backend_step_roofline_v4 import _module
from test_run_modules_mtp import BUILD, HERE, MI355X, TREE, later, verify

from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_roofline import UNCLASSIFIED, StepRooflineBackend
from atom.compass.backends.work import Work, allgather, price
from atom.compass.run import NOW_ENV
from atom.compass.spec import MachineSpec

CONFIG = HERE / "glm5_3_flash_config.json"
MACHINE = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
TP, DRAFTS = 4, 3
DSA = "model.layers.1.self_attn"
DRAFT_INDEXER = "drafter.model.layers.2.mtp_block.self_attn.indexer"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The drafter's class name, whether ATOM's forward context kept its
    names, the walk's modules and the installed backend."""
    root = tmp_path_factory.mktemp("glm5-next")
    (root / "model").mkdir()
    (root / "model" / "config.json").write_text(CONFIG.read_text())
    args = ["--kv_cache_dtype", "fp8", "--method", "mtp"]
    args += ["--num-speculative-tokens", str(DRAFTS)]
    argv = [str(root), str(MI355X), str(HERE), str(TP), *args]
    env = {k: v for k, v in os.environ.items() if k != NOW_ENV}
    done = subprocess.run(
        [sys.executable, "-c", BUILD, *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**env, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return pickle.loads((root / "built.pkl").read_bytes())


def _of(modules, prefix: str, passes: int = 0) -> dict:
    """The modules under `prefix` of the given passes, by name less it."""
    return {
        m.name.removeprefix(prefix): (m.kind, m.dims, m.fmt)
        for m in modules
        if m.name.startswith(prefix) and m.passes == passes
    }


def test_every_module_is_classified_and_the_drafter_laid_out_one_pass_a_draft(built):
    modules = built["modules"]
    drafted = [m for m in modules if m.passes]

    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == []
    assert (built["drafter"], built["kept"]) == ("Glm5NextMTP", True)
    assert type(built["installed"]) is StepRooflineBackend
    # Its indexer and the linears and norm feeding it run in the first pass
    # alone; every other drafter module in each of the 3.
    first = {m.name for m in drafted if m.passes == 1}
    assert first and all(n.startswith(DRAFT_INDEXER) for n in first)
    assert {m.passes for m in drafted if m.name not in first} == {DRAFTS}
    assert {"embedding", "lm_head", "mla_attention", "moe"} <= {m.kind for m in drafted}


def test_each_layer_mixes_its_residual_copies_twice_its_norms_inside(built):
    modules = built["modules"]
    for layer in (0, 1):
        name = f"model.layers.{layer}"
        mixes = [(m.kind, m.dims) for m in modules if m.name == name]
        held = [
            m
            for m in modules
            if m.name.startswith(name + ".") and "layernorm" in m.name
        ]
        assert mixes == [("mhc", (4, 4096))] * 2
        assert [m.name for m in held if m.kind == "norm"] == (
            [f"{name}.self_attn.q_a_layernorm", f"{name}.self_attn.kv_a_layernorm"]
            if layer
            else []
        )
    # The dense FFN's clamped SwiGLU, at its down-projection's 12288 / 4.
    assert _of(modules, "model.layers.0.mlp")[""] == ("act", (3072,), "bf16")


def test_the_dsa_layer_is_sparse_mla_over_the_top_k_with_a_k_pool_indexer(built):
    layer = _of(built["modules"], DSA)
    gate = next(m for m in built["modules"] if m.name == "model.layers.1.mlp.gate")

    # 16 of the 64 heads a rank, the latent 512 and its 64 zero rope lanes,
    # no-rope and value 256, each query on its top 2048, the KV at fp8.
    assert layer[".mla_attn"] == ("mla_attention", (16, 16, 512, 64, 256, 256), "fp8")
    assert layer[".kv_b_proj"] == ("mla_up", (16, 256, 256, 512), "bf16")
    sparse = {m.name: m.sparse for m in built["modules"] if m.kind.startswith("mla")}
    assert sparse[f"{DSA}.mla_attn"] == sparse[f"{DSA}.kv_b_proj"] == (2048,)
    # 32 index heads of 128, a pooled key a 4 tokens, scoring past the top
    # 2048; the query rotated and written in fp8; the key norm a pass over
    # the index head.
    assert layer[".indexer"] == ("kpool_index", (32, 128, 4, 2048), "fp8")
    assert layer[".indexer.fwht"] == ("rotary", (4096, 4096), "bf16")
    assert layer[".indexer.k_norm"] == ("norm", (128,), "bf16")
    assert {".indexer.k_cache", ".rotary_emb"}.isdisjoint(layer)
    # The router over 288 experts in fp32.
    assert (gate.kind, gate.dims, gate.fmt, gate.act) == (
        "gemm",
        (288, 4096),
        "fp32",
        "fp32",
    )


def _sparse_attention(rows) -> Work:
    """The DSA layer's latent kernel over `rows`, by hand: 16 heads score each
    query's top 2048 keys at 512 + 64 and sum values at 512; Q and each
    request's top 2048 entries at fp8, the latent output in bf16."""
    keys = sum(
        min(x, 2048)
        for r in rows
        for x in range(r.context_tokens - r.query_tokens + 1, r.context_tokens + 1)
    )
    read = sum(min(r.context_tokens, 2048) for r in rows)
    q = sum(r.query_tokens for r in rows)
    moved = (q * 16 + read) * 576 + q * 16 * 512 * 2
    return Work({"fp8": 2 * 16 * (576 + 512) * keys}, moved)


def _kpool(rows) -> Work:
    """The k-pool indexer over `rows`, by hand: 32 heads of 128 score each
    query against the pooled keys before it, a key a 4 tokens, at fp8; each
    token's fp8 query and bf16 key and gate read, each request's pooled keys
    read and the pools the step completes written, at fp8."""
    scored = sum(
        x // 4
        for r in rows
        for x in range(r.context_tokens - r.query_tokens + 1, r.context_tokens + 1)
    )
    q = sum(r.query_tokens for r in rows)
    pools = sum(r.context_tokens // 4 for r in rows)
    made = sum(
        r.context_tokens // 4 - (r.context_tokens - r.query_tokens) // 4 for r in rows
    )
    moved = pools * 128 + q * (32 * 128 + 2 * 128 * 2) + made * 128
    return Work({"fp8": 2 * 32 * 128 * scored}, moved)


def test_a_prefill_past_the_top_k_and_a_verify_step_price_with_their_draft(built):
    """The named result: GLM-5.3-Flash MTP3 at TP 4 on MI355X. A prefill
    chunk of 4096 tokens after 2048 cached runs its DSA layer sparse, each
    query on its top 2048 keys; the drafter's first pass runs the indexer
    over the same rows, its two later passes none. A decode verifying 3
    drafts of 4 requests prices its drafter's indexer once too."""
    installed = built["installed"]
    chunk = BatchView((RequestShape(4096, 6144, False),), produces_output=True)
    cost = installed.price(chunk)
    target = {t.name: t.seconds for t in cost.terms}
    drafts = {t.name: t.seconds for t in cost.draft_terms}
    print(
        f"\nGLM-5.3-Flash (2 layers) MTP3 TP4 on MI355X, a 4096-token chunk at "
        f"6144: target {cost.target_seconds * 1e3:.4f} ms, draft "
        f"{cost.draft_seconds * 1e3:.4f} ms; "
        + ", ".join(f"{n} {s * 1e6:.2f} us" for n, s in sorted(target.items()))
    )
    assert target["roofline.mla_attention"] == pytest.approx(
        price(_sparse_attention(chunk.requests), MACHINE), rel=1e-12
    )
    assert target["roofline.kpool_index"] == pytest.approx(
        price(_kpool(chunk.requests), MACHINE), rel=1e-12
    )
    assert drafts["draft roofline.kpool_index"] == target["roofline.kpool_index"]

    step = verify(DRAFTS)
    cost = installed.price(step)
    target = {t.name: t.seconds for t in cost.terms}
    drafts = {t.name: t.seconds for t in cost.draft_terms}
    assert drafts["draft roofline.kpool_index"] == pytest.approx(
        price(_kpool(step.requests), MACHINE), rel=1e-12
    )
    assert drafts["draft roofline.kpool_index"] == target["roofline.kpool_index"]
    assert all(s > 0 for s in drafts.values())


@pytest.fixture(scope="module")
def built_dcp4(tmp_path_factory):
    """GLM-5.3-Flash's walk at TP 4 DCP 4, fp8 KV, MTP3, in a process of its
    own."""
    root = tmp_path_factory.mktemp("glm5-next-dcp4")
    (root / "model").mkdir()
    (root / "model" / "config.json").write_text(CONFIG.read_text())
    args = ["--kv_cache_dtype", "fp8", "--decode-context-parallel-size", "4"]
    args += ["--method", "mtp", "--num-speculative-tokens", str(DRAFTS)]
    env = {k: v for k, v in os.environ.items() if k != NOW_ENV}
    done = subprocess.run(
        [sys.executable, "-c", BUILD, str(root), str(MI355X), str(HERE), str(TP)]
        + args,
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**env, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return pickle.loads((root / "built.pkl").read_bytes())


def test_at_dcp4_the_dsa_layer_runs_over_the_group_its_query_gathered(built_dcp4):
    """Its sparse MLA at 16 of the 64 heads a rank, the group's 64 on the
    decode kernel and a "q" prefill, its decode all-gathering the query (its
    wrapped q_b_proj is not QREP-widened), its up-projection absorbing at the
    group's width; its k-pool indexer's pooled keys sharded over the group.
    Every module is classified, and a decode and a long prefill price both."""
    modules = built_dcp4["modules"]
    by_name = {m.name: m for m in modules}
    attn, up = by_name[f"{DSA}.mla_attn"], by_name[f"{DSA}.kv_b_proj"]
    index = by_name[f"{DSA}.indexer"]

    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == []
    assert (attn.kind, attn.dims, attn.ranks, attn.gathers) == (
        "mla_attention",
        (16, 16, 512, 64, 256, 256, 64, 64, 0),
        4,
        True,
    )
    assert (up.kind, up.dims, up.gathers) == ("mla_up", (16, 256, 256, 512, 4), True)
    assert attn.sparse == up.sparse and attn.sparse[0] == 2048
    assert (index.kind, index.dims, index.ranks) == (
        "kpool_index",
        (32, 128, 4, 2048),
        4,
    )
    backend = StepRooflineBackend(MACHINE, modules)
    decode = BatchView((RequestShape(1, 65536, True),) * 8, capture_rung=8)
    prefill = BatchView((RequestShape(4096, 8192, False),))
    for step in (decode, prefill):
        names = {t.name for t in backend.price(step).terms}
        assert {"roofline.mla_attention", "roofline.kpool_index"} <= names


def _kpool_dcp4(rows) -> Work:
    """The k-pool indexer over decode `rows` at DCP 4, by hand: each rank
    scores its quarter of every query's pools at 32 heads of 128 in fp8,
    reads every query whole and its quarter of each request's pooled keys,
    each token's bf16 key and gate, writes its quarter of the pools the step
    completes; the group all-gathers each query's local top 512 candidates,
    an fp32 score and an int32 id each."""
    scored = sum(
        x // 4
        for r in rows
        for x in range(r.context_tokens - r.query_tokens + 1, r.context_tokens + 1)
    )
    q = sum(r.query_tokens for r in rows)
    pools = sum(r.context_tokens // 4 for r in rows)
    made = sum(
        r.context_tokens // 4 - (r.context_tokens - r.query_tokens) // 4 for r in rows
    )
    moved = q * 2 * 128 * 2 + made / 4 * 128 + q * 32 * 128 + pools / 4 * 128
    work = Work({"fp8": 2 * 32 * 128 * scored / 4}, moved)
    return work + allgather(4, 4 * q * 512 * 8)


def test_at_dcp4_the_drafter_runs_its_indexer_in_every_pass_over_the_group(
    built_dcp4,
):
    """The named result: GLM-5.3-Flash MTP3 at TP 4 DCP 4 on MI355X. Under DCP
    `EagleProposer` shares no selection between passes, so the drafter's
    k-pool indexer runs in each of its 3 passes, its pooled keys sharded over
    its MLA's group as the target's are, its MLA over the group its query
    gathered. A decode verifying 3 drafts of 4 requests prices the target's
    indexer over the 16 verify rows, each scoring its own share of its pools
    and exchanging its candidates; the drafter's first pass the same rows,
    its 2 later passes a row a request."""
    modules = built_dcp4["modules"]
    drafted = {m.name: m for m in modules if m.passes}
    index = drafted[DRAFT_INDEXER]
    attn = drafted["drafter.model.layers.2.mtp_block.self_attn.mla_attn"]

    assert built_dcp4["drafter"] == "Glm5NextMTP"
    assert (index.kind, index.dims, index.ranks, index.passes) == (
        "kpool_index",
        (32, 128, 4, 2048),
        4,
        DRAFTS,
    )
    assert {m.passes for m in drafted.values()} == {DRAFTS}
    assert (attn.ranks, attn.gathers) == (4, True)

    step = verify(DRAFTS)
    cost = built_dcp4["installed"].price(step)
    target = {t.name: t.seconds for t in cost.terms}
    drafts = {t.name: t.seconds for t in cost.draft_terms}
    first = _module(_kpool_dcp4(step.requests), MACHINE)
    later_pass = _module(_kpool_dcp4(later(step)), MACHINE)
    print(
        f"\nGLM-5.3-Flash (2 layers) MTP3 TP4 DCP4 on MI355X, verifying 3 drafts "
        f"of 4 requests: k-pool indexer {target['roofline.kpool_index'] * 1e6:.2f}"
        f" us, the drafter's {drafts['draft roofline.kpool_index'] * 1e6:.2f} us"
    )
    assert target["roofline.kpool_index"] == pytest.approx(first, rel=1e-12)
    assert drafts["draft roofline.kpool_index"] == pytest.approx(
        first + (DRAFTS - 1) * later_pass, rel=1e-12
    )
