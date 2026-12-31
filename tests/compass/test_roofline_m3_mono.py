# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode MiniMax-M3 Mono serves, priced by the kernels Mono runs it in, and every
other step as its modules price alone. The build owns its process, the driverless
declarations being process-global."""

import collections
import dataclasses
import functools
import json
import os
from unittest.mock import patch

import pytest
import test_roofline_glm52_mono as glm52
import test_runner_size_record as size
from installed_run import _installed
from test_backend_step_roofline_mla import MI355X
from test_backend_step_roofline_v4 import view
from test_roofline_kimi_mono_launches import _machine, _step, expert, moves, reached
from test_run_modules_minimax_m3 import M3, VISION

from compass.cost.work import Work, _work, all_to_all
from compass.engines.atom.run import KV_BLOCKS_FACTOR, modules
from compass.engines.atom.runner import overrides
from compass.pricing.roofline.step_roofline import StepRooflineBackend

#: The published stack cut to its three dense layers and two sparse ones, and
#: M3.1's, whose dense MLPs follow sparse attention.
SPARSE = M3["sparse_attention_config"]
M3 = {**M3, "num_hidden_layers": 5, "moe_layer_freq": [0, 0, 0, 1, 1]}
M3 |= {"n_shared_experts": 1, "use_routing_bias": True, "scoring_func": "sigmoid"}
M3 |= {"routed_scaling_factor": 2.0}
M31 = {**M3, "architectures": ["MiniMaxM3SparseForConditionalGeneration"]}
M3["sparse_attention_config"] = {**SPARSE, "sparse_attention_freq": [0, 0, 0, 1, 1]}
ALL = {"use_sparse_attention": True, "sparse_attention_freq": [1] * 5}
M31["sparse_attention_config"] = {**SPARSE, **ALL}
#: Sets `VISION` on the config `_build` makes.
SEES = f"""
from compass.engines.atom.capture import forward
made = forward._config
def _config(*args):
    config = made(*args)
    exec({VISION!r})
    return config
forward._config = _config
"""
REUSE = '{"use_index_cache": true, "index_topk_freq": 4}'
NVFP4 = "nvfp4", "--index-cache-dtype", "nvfp4", "--block-size", "128"
#: Each deployment's config, whether its indexer is context parallel, and its KV cache
#: format and ATOM arguments: three Mono serves, one its binder refuses and one its
#: config check does.
DEPLOYED = {
    "m3": (M3, "0", "fp8", "--block-size", "128", "--hf-overrides", REUSE),
    "m31": (M31, "1", "fp8", "--block-size", "128"),
    "m31 nvfp4": (M31, "0", *NVFP4),
    "m31 nvfp4 cp": (M31, "1", *NVFP4),
    "m3 block 64": (M3, "0", "fp8", "--block-size", "64"),
}


@functools.cache
def _walks(name: str) -> list:
    """The walk as ATOM serves it, and with mono off."""
    config, cp, *args = DEPLOYED[name]
    args = ["-tp", "4", "--kv_cache_dtype", *args]
    own = ["*lm_head", "*embed_tokens*", "*vision*", "*multi_modal*", "*patch_merge*"]
    skip = [*own, "*self_attn.*", "*block_sparse_moe.gate*", "*layers.[012].*"]
    sees = SEES if config is M31 else ""
    envs = {"ATOM_M3_INDEXER_CP": cp}
    with patch.object(glm52, "WALKS", sees + glm52.WALKS), patch.dict(os.environ, envs):
        off = ({"ATOM_MONO_ENABLE": "0"},)
        return glm52.walks(config, skip, [*own, "*block_sparse_moe"], *args, envs=off)


PRE = {"input_layernorm", "self_attn.qkv_proj", "self_attn.rotary_emb"}
PRE |= {"self_attn.attn.kv_write"}
POST = {"self_attn.o_proj", "post_attention_layernorm"}
MLP = {"mlp", "mlp.gate_up_proj", "mlp.down_proj"}
MOE = {f"block_sparse_moe.{s}" for s in ("gate", "experts.topk", "experts")}
ATTN = {"self_attn.attn"}
DENSE = {"mono_pre": PRE, None: ATTN, "mono_post": POST | MLP}
WHOLE = {"mono_layer": PRE - {"self_attn.attn.kv_write"} | ATTN | POST | MOE}


def _kernels(walked) -> dict:
    ran = collections.defaultdict(list)
    for m in walked:
        if m.layer >= 0:
            ran[m.layer, m.mono[0][1] if m.mono else None].append(m)
    return ran


def test_a_dense_layer_is_two_kernels_about_its_attention_and_a_sparse_one_a_kernel():
    for name, dense in ("m3", DENSE), ("m31", None):
        placed = collections.defaultdict(dict)
        for (n, kernel), held in _kernels(_walks(name)[0]).items():
            kind = kernel and kernel.removesuffix(f".{n}")
            placed[n][kind] = {m.name.partition(f"layers.{n}.")[2] for m in held}
            assert not kernel or {m.mono for m in held} == {((12, kernel),)}
        assert [placed[n] for n in (3, 4)] == [WHOLE, WHOLE]
        assert all(
            placed[n] == dense if dense else {*placed[n]} == {None} for n in range(3)
        )


@pytest.mark.parametrize("name", ["m3", "m31", "m31 nvfp4"])
@pytest.mark.parametrize("rows, context", [(1, 1024), (12, 1024), (2, 70000)])
def test_a_served_decode_prices_each_kernel_as_one_launch(name, rows, context):
    step, price = _step(*[(1, context, True)] * rows), collections.Counter()
    for (_, kernel), held in _kernels(_walks(name)[0]).items():
        if kernel:
            held = [dataclasses.replace(m, dims=m.mono_dims or m.dims) for m in held]
            held = [dataclasses.replace(m, quantized=()) for m in held]
            alone = {"ranks": 1, "fused": False}  # on rows summed before it
            held = [dataclasses.replace(m, **alone) if m.again else m for m in held]
            term = f"roofline.{kernel.split('.')[0]}"
            price[term] += glm52.launched(held, step, kernel)
    own = {k: s for k, s in _seconds(_walks(name)[0], step).items() if ".mono_" in k}
    assert own == pytest.approx(dict(price))


@pytest.mark.parametrize("rows", [1, 12])
def test_a_kernel_moves_its_weights_its_kv_and_the_row_it_takes_and_hands_on(rows):
    """No row one of its modules writes for the next. A layer reads the last one's output
    and the residual, and writes both. A sparse layer's 1024 tokens of context are all
    attended, so it scores no index key, and stores one a row."""
    walked, step, hidden = _walks("m3")[0], _step(*[(1, 1024, True)] * rows), 6144
    qkv, o_proj, router = 18 * 128 * hidden, hidden * 2048, 128 * hidden * 2
    new, row = rows * 2 * 128, rows * hidden * 2
    experts = (reached(128, 4, rows) + 1) * expert(768, hidden)
    index = 2 * 128 * hidden + rows * 128  # its query's and key's columns, its key
    # The new K and V are of the 1024 read.
    moved = qkv + index + o_proj + router + experts + 1024 * new + 4 * row
    moves(walked, "mono_layer.3", step, moved)
    moves(walked, "mono_layer.4", step, moved - index)  # another's selection
    moves(walked, "mono_pre.1", step, qkv + new + 3 * row)
    moves(walked, "mono_post.1", step, o_proj + 3 * 3072 * hidden + 3 * row)


def test_a_kernel_reads_its_ranks_rows_and_the_index_keys_it_scores():
    at = {
        (name, m.layer, m.name.rpartition(".")[2]): dataclasses.replace(
            m, dims=m.mono_dims or m.dims, mono_dims=()
        )
        for name in ("m3", "m31")
        for m in _walks(name)[0]
        if m.mono
    }
    # Q's 16 heads, K and V, then on a layer that selects an index query head and the
    # index key, this rank's query head alone of M3.1's four.
    qkv = {key[:2]: m.dims[0] for key, m in at.items() if key[2] == "qkv_proj"}
    selects = ("m3", 3), ("m31", 3), ("m31", 4)
    assert qkv == dict.fromkeys(selects, 20 * 128) | {
        ("m3", n): 18 * 128 for n in (0, 1, 2, 4)
    }
    # 16 blocks are all attended. Of more, every key but the newest block's is scored,
    # past 512 blocks over four ranks, which exchange 16 8-byte entries a head.
    for name, layer in *selects, ("m3", 4):
        m = at[name, layer, "attn"]
        bare = dataclasses.replace(m, dims=(*m.dims[:5], 0, 128))
        for context, blocks in (2048, 0), (2049, 16), (65536, 511), (65537, 512):
            step, work = view((1, context, True)), Work()
            if blocks and (name, layer) in selects:
                cp = 4 if name == "m31" and blocks == 512 else 1
                keys = blocks * 128 / cp
                work = Work({"bf16": 2 * cp * 128 * keys}, (keys + 2 * cp) * 128)
                work += all_to_all(cp, cp * 16 * 8) if cp > 1 else Work()
            assert _work(m, step, 1, 1) == _work(bare, step, 1, 1) + work


def _seconds(walked, step) -> dict:
    terms = StepRooflineBackend(_machine(), walked).price(step).terms
    return {t.name: t.seconds for t in terms}


@pytest.mark.parametrize("name", ["m3", "m31"])
def test_the_final_norm_reduces_no_rows_the_last_layers_kernel_reduced(name):
    walks = _walks(name)
    (served,), (norm,) = (
        [m for m in w if m.name.endswith("model.norm")] for w in walks
    )
    alone = dataclasses.replace(norm, ranks=1, fused=False)
    for rows, runs, opened in (12, alone, 1.458), (13, norm, 0):
        step = _step(*[(1, 1024, True)] * rows)
        price = _seconds([served], step)
        # The launch that opens a step Mono serves, a floor.
        opening = price.pop("roofline.launch", 0)
        assert opening * 1e6 == pytest.approx(opened, abs=0.001)
        assert price == _seconds([runs], step)
        assert _seconds([alone], step) != _seconds([norm], step)


def test_a_step_or_a_deployment_mono_does_not_serve_prices_its_modules_alone():
    decode, prefill = (1, 1024, True), (512, 1024, False)
    for name in DEPLOYED:
        served, off = _walks(name)
        assert off == [dataclasses.replace(m, **glm52.NATIVE) for m in served]
        assert (served == off) == (name in ("m31 nvfp4 cp", "m3 block 64"))
        for rows in (
            [decode] * 13,
            [prefill],
            [decode, prefill],
            [decode, (2, 1024, True)],
        ):
            assert _seconds(served, _step(*rows)) == _seconds(off, _step(*rows))


@pytest.mark.parametrize("name", ["m31", "m31 nvfp4"])
@pytest.mark.parametrize("rows", [1, 12])
def test_m31s_last_dense_output_is_summed_and_copied_by_launches_of_their_own(
    name, rows
):
    walked, step = _walks(name)[0], _step(*[(1, 1024, True)] * rows)
    assert not [m for m in _walks("m3")[0] if m.again]
    (norm,) = [m for m in walked if m.again]
    assert norm.name.endswith("layers.3.input_layernorm")
    summed, copied = norm.apart
    # One pass each over the bf16 rows, the sum over the four ranks.
    assert [_work(m, step, rows, rows).bytes for m in norm.apart] == [
        2 * 2 * 6144 * rows
    ] * 2
    assert (summed.ranks, copied.ranks) == (4, 1)
    lone = [m for m in walked if m.kind == "norm" and not m.mono]
    alone = [*lone, *(m for m in walked if m.name.endswith("model.norm"))]
    launches = [_seconds([m], step)["roofline.norm"] for m in (*alone, summed, copied)]
    assert _seconds(walked, step)["roofline.norm"] == pytest.approx(sum(launches))


@pytest.mark.parametrize("name, most", [("m3", 262144), ("m31 nvfp4", 233016)])
def test_a_pool_mono_refuses_prices_atoms_own_modules(
    monkeypatch, tmp_path, name, most
):
    """Through the runner: a pool sized by the run's factor, then the one the engine
    allocates, `most` the blocks at which a layer's K, or its page of K and V, fills
    4 GiB."""
    (served, off), step, seen = _walks(name), _step((1, 1024, True)), []

    def priced(runner):
        cost = runner.compass_backend.price(step)
        by = {t.name: t.seconds for t in cost.terms}
        machine = runner.compass_backend.machine
        for walked in served, off:
            terms = StepRooflineBackend(machine, walked).price(step).terms
            if by == {t.name: t.seconds for t in terms}:
                return walked is served

    monkeypatch.setattr(modules, "walk", lambda tree, drafted: served)
    monkeypatch.setattr(
        overrides,
        "write_size_record",
        lambda runner, reply: seen.append(priced(runner)),
    )
    for blocks in most, most + 1:
        factor = blocks / size.REPLY["num_kvcache_blocks"]
        run = {"step_stub": None, "step_roofline": True, KV_BLOCKS_FACTOR: factor}
        run["machine"] = json.loads(MI355X.read_text())
        made = _installed(monkeypatch, tmp_path, eager=True, **run)
        made.config.kv_cache_dtype = DEPLOYED[name][2]
        made.config.disagg_is_decode = False
        made.config.hf_config.architectures = DEPLOYED[name][0]["architectures"]
        runner = object.__new__(size.Sized)
        runner.__dict__ = vars(made)
        assert priced(runner)  # no pool yet
        assert runner.get_num_blocks()["num_kvcache_blocks"] == blocks
        runner.allocate_kv_cache(blocks)
        assert priced(runner) == (blocks == most)
        runner.allocate_kv_cache(most)
        assert priced(runner)
    assert seen == [True, False]
