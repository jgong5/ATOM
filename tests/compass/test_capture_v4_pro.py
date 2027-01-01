# SPDX-License-Identifier: MIT
"""`compass trace ops` on DeepSeek-V4-Pro with no device: one rank of the
nightly DPA-TP8 deployment at EP off and EP8, and TP8 without DP attention,
decode and prefill.

Under DP every peer runs this rank's shape, so what the MoE sees is eight
ranks' rows.
"""

import functools
import hashlib
import importlib
import inspect
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor, wait

import pytest
from child_stderr import last_line
from test_capture_ir import MAIN, _decoder, _ops

from compass.cost.artifacts import ArtifactStore, Kind, Topology

TREE = pathlib.Path(__file__).resolve().parents[2]
# `deepseek-ai/DeepSeek-V4-Pro` at revision
# b5968e9190ef611bbf34a7229255be88a0e937c1, its config.json byte for byte.
CONFIG = pathlib.Path(__file__).with_name("deepseek_v4_pro_config.json")
CONFIG_SHA256 = "5fe4568daee51c208cb8a79538eaeda090ae011ade1dee2c386aa95f569c810e"
LAYERS = json.loads(CONFIG.read_text())["num_hidden_layers"]
SHAPES = "--width 1 --width 2 --prefill 512 1 --prefill 512 2"
DPA_TP8 = " -- --kv_cache_dtype fp8 --enable-dp-attention"
EP8 = " --enable-expert-parallel"
#: A P/D prefill side's transfer config, as a 1P1D cell's prefill record states it.
PRODUCER = ' --kv-transfer-config {"kv_role":"kv_producer","kv_connector":"mooncake"}'
DP = 8
MOE = "atom.model_ops.moe"
MORI = "mori.ops.dispatch_combine:EpDispatchCombineOp"
V4 = "atom.model_ops.v4_kernels."
#: The fp8 KV cache's decode attention: aiter's routed operator, which its
#: `mla_decode_fwd_v4_nm` calls from ROCm/aiter PR 9206 on.
DECODE = "aiter_routed.mla_decode_fwd_v4_nm.default"
PS_DECODE = "aiter.mla_decode_v4_ps_asm.default"
INDEXER = "aiter.indexer_score_topk.default"
QKN = "aiter._fused_qk_norm_rope_group_quant_kernel.default"
QKN_BF16 = "aiter.ops.flydsl.kernels.qk_norm_rope_quant:flydsl_qk_norm_rope_quant"
#: The indexer's query rotation and quantization under an fp8 indexer cache.
FP8_QUERY = "aiter._rope_rotate_activation_fp8quant.default"
#: The bf16 KV cache's decode leaf, a Triton launch lifted to its function.
BF16_DECODE = (
    "atom.model_ops.v4_kernels.paged_decode:_sparse_attn_v4_paged_decode_triton"
)
#: The bf16 KV cache's prefill attention, V4.1's sparse attention's operator.
BF16_PREFILL = "aiter.pa_sparse_prefill_opus.default"
#: The attention's core kernel, one a layer, by phase.
CORE = {"decode": DECODE, "prefill": "aiter.pa_sparse_prefill_fp8_opus.default"}

_CAPTURES: dict = {}


def trace(root, argv, env=None):
    """`trace ops --tp 8 --arch gfx950` over `argv`, run in a process of its own
    on a model directory holding V4-Pro's config.json and a shard that holds
    no tensor: ATOM reads its header, and nothing may load a tensor. `env`
    adds to the process's environment."""
    assert hashlib.sha256(CONFIG.read_bytes()).hexdigest() == CONFIG_SHA256
    (root / "model").mkdir()
    (root / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    shard = root / "model" / "model-00001-of-00001.safetensors"
    shard.write_bytes(struct.pack("<Q", 2) + b"{}")
    command = ["trace", "ops", "--model", str(root / "model"), "--tp", "8"]
    command += ["--arch", "gfx950", "--store", str(root / "store"), *argv.split()]
    return subprocess.run(
        [
            sys.executable,
            "-c",
            MAIN,
            *command,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        cwd=TREE,
        env={**os.environ, **(env or {}), "PYTHONPATH": str(TREE)},
    )


def capture(tmp_path_factory, argv, env=None):
    """`trace` over `argv` under `env`: each shape's published graph and
    declarations, by shape."""
    key = argv, *sorted((env or {}).items())
    if key in _CAPTURES:
        return _CAPTURES[key]
    root = tmp_path_factory.mktemp("v4pro")
    done = trace(root, argv, env)
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert tokens, f"rc {done.returncode}\n{done.stderr[-4000:]}"
    store = ArtifactStore(str(root / "store"))
    rank = next(iter(Topology().ranks()))
    graphs = {}
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph, declared = (
            json.loads(entry.read_member(stem, rank, "json"))
            for stem in ("graph", "declared")
        )
        graphs[graph["shape"]] = graph, declared
    _CAPTURES[key] = graphs
    return graphs


#: The bf16 KV cache under DP attention, at decode width 2.
BF16 = "--width 2 -- --kv_cache_dtype bf16 --enable-dp-attention"
#: A P/D prefill side's decode and prefill.
PRODUCED = "--width 2 --prefill 512 2" + DPA_TP8 + PRODUCER
#: TP8 without DP attention.
TP8 = "--width 2 --prefill 512 1 -- --kv_cache_dtype fp8"
#: A prefill that ATOM splits into two micro-batches under --enable-tbo.
TBO = "--prefill 512 1 --prefill 8192 1" + DPA_TP8 + EP8 + " --enable-tbo"


@pytest.fixture(scope="module", autouse=True)
def traces(tmp_path_factory):
    """Every trace this file's cases read, each its own process, all started at
    once, so each case's `capture` finds its graphs held: by argv, the future of
    each. A capture that fails is not held, and the case that reads it traces it
    again and fails on its own output."""
    tmp_path_factory.getbasetemp()  # created once, before the threads mktemp
    argvs = (SHAPES + DPA_TP8, SHAPES + DPA_TP8 + EP8, BF16, PRODUCED, TP8)
    with ThreadPoolExecutor(len(argvs) + 1) as pool:
        futures = {TBO: pool.submit(trace, tmp_path_factory.mktemp("tbo"), TBO)}
        futures |= {a: pool.submit(capture, tmp_path_factory, a) for a in argvs}
        wait(futures.values())
        yield futures


def _pars(region):
    """Every `Par` the step runs, repeats expanded, each as its branches' op names."""
    if "par" in region:
        return [[[op["op"] for op in _ops(b)] for b in region["par"]]]
    if "repeat" in region:
        return _pars(region["repeat"]) * region["count"]
    return [par for item in region.get("seq", []) for par in _pars(item)]


def _rows(op):
    """The rows an exchange takes in and gives back; a gather of routed rows
    sends several tensors, its hidden states first."""
    sent = next(
        v[0] if isinstance(v, list) else v
        for v in op["args"].values()
        if isinstance(v, dict)
        and "shape" in v
        or isinstance(v, list)
        and v
        and isinstance(v[0], dict)
        and "shape" in v[0]
    )
    return sent["shape"][0], op["out"][0][0]


@pytest.mark.parametrize("ep", [False, True], ids=["ep_off", "ep8"])
@pytest.mark.parametrize(
    "shape, tokens",
    [("decode B=2", 2), ("prefill T=512 B=1", 512), ("prefill T=512 B=2", 512)],
)
def test_each_layer_runs_its_shared_expert_beside_the_moe_on_every_rank_s_rows(
    shape, tokens, ep, tmp_path_factory
):
    graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8 + (EP8 if ep else ""))[shape]

    widths = f"tp=1 dp={DP}" + (f" ep={DP}" if ep else "")
    assert graph["structure"].endswith(f" {widths} {shape.split()[0]} eager")
    # Every layer's shared expert runs on a side stream beside its routed MoE.
    pars = _pars(graph["region"])
    assert len(pars) == LAYERS
    for routed, shared in pars:
        assert "aiter.fused_moe_.default" in routed
        assert "aiter.silu_and_mul.default" in shared
    layers = _decoder(graph)
    assert len(layers) == LAYERS
    for layer in layers:
        names = [op["op"] for op in layer]
        # The attention runs its body: its kernels are the layer's own leaves.
        assert "aiter.v4_attention_with_output.default" not in names
        assert names.count(CORE[shape.split()[0]]) == 1
        assert names.count("aiter.fused_moe_.default") == 1
        exchanged = [op for op in layer if op["kind"] == "declared"]
        if ep:
            assert [op["op"] for op in exchanged] == [
                f"{MORI}.dispatch",
                f"{MORI}.combine",
            ]
            # Each names MORI's method, and its slots are that method's parameters
            # and the EP width its handle was built for.
            for op in exchanged:
                module, _, qualname = op["op"].partition(":")
                fn = functools.reduce(
                    getattr, qualname.split("."), importlib.import_module(module)
                )
                params = set(inspect.signature(fn).parameters)
                assert set(op["args"]) <= params | {"num_ep_ranks"}
        else:
            assert {op["op"].split(":")[0] for op in exchanged} == {MOE}
        # In: this rank's rows. Out of the dispatch or gather: every rank's.
        assert _rows(exchanged[0]) == (tokens, DP * tokens)


def test_the_moe_leaf_holds_its_weights_as_atom_marked_them_preshuffled(
    tmp_path_factory,
):
    # aiter's fused_moe_ picks its kernel by `is_shuffled` on w1 and w2, which
    # ATOM sets after loading; a replay needs the mark as well as the shape.
    graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8)["decode B=2"]

    moes = [
        op for op in _ops(graph["region"]) if op["op"] == "aiter.fused_moe_.default"
    ]

    assert len(moes) == LAYERS
    for op in moes:
        marks = [op["args"][w].get("is_shuffled") for w in ("w1", "w2")]
        assert marks == [True, True]


def test_a_dp_decode_at_width_1_gathers_one_row_from_each_rank(tmp_path_factory):
    graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8)["decode B=1"]

    rows = {
        (op["op"], *_rows(op))
        for layer in _decoder(graph)
        for op in layer
        if op["kind"] == "declared"
    }
    assert rows == {
        (f"{MOE}:all_gatherv", 1, DP),
        (f"{MOE}:reduce_scatter_with_unpadding", DP, 1),
    }


def test_a_prefill_s_head_takes_each_sequence_s_last_token(tmp_path_factory):
    graphs = capture(tmp_path_factory, SHAPES + DPA_TP8)
    for seqs in (1, 2):
        graph, _ = graphs[f"prefill T=512 B={seqs}"]
        gemms = [
            op
            for op in _ops(graph["region"])
            if op["op"] == "aiter.gemm_a16w16.default"
        ]
        # Each layer's router and attention take every token; the head, after
        # them, one per sequence.
        taken = [op["args"]["A"]["shape"][0] for op in gemms]
        assert len(taken) > LAYERS
        assert taken == [512] * (len(taken) - 1) + [seqs]


def test_a_lifted_function_holds_a_mapping_and_a_host_object(tmp_path_factory):
    graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8)["decode B=2"]

    [write] = [
        op
        for op in _ops(graph["region"])
        if op["op"].endswith("paged_decode_indices:write_v4_paged_decode_indices")
    ]
    assert write["kind"] == "opaque_leaf"
    # Each object as pickle reduces it: its class and its attributes.
    geometry = write["args"]["geometry"]
    assert geometry["object"].endswith(":UnifiedPoolGeometry")
    classes = dict(geometry["state"])["classes"]
    assert classes["object"] == "builtins:dict"
    assert all(c["object"].endswith(":ClassLayout") for _, c in classes["state"])
    rows = write["args"]["dest_rows"]
    assert rows["object"] == "builtins:dict"
    assert all(isinstance(k, int) and "shape" in t for k, t in rows["state"])


def test_the_attention_s_leaves_are_the_functions_that_launch_its_kernels(
    tmp_path_factory,
):
    graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8)["decode B=2"]

    ops = _ops(graph["region"])
    names = {op["op"] for op in ops}
    flydsl = "aiter.ops.flydsl.kernels.fused_compress_attn"
    assert {
        f"{flydsl}:flydsl_fused_compress_attn",
        f"{flydsl}_hca:flydsl_hca_compress_attn",
    } <= names
    assert V4 + "fused_compress:fused_compress_attn" not in names
    # The asm kernel the decode leaf dispatches beside its Triton reduce is
    # folded into it.
    assert "aiter.mla_decode_v4_asm.default" not in names
    for op in ops:
        if op["op"] == DECODE:
            assert op["kind"] == "opaque_leaf"
            # As ATOM's caller passed it, trimmed to the step's rows.
            assert op["args"]["split_indptr"]["shape"] == [2 + 1]


def test_the_decode_indexer_qk_norm_and_prefill_attention_leaves_alone_state_their_layer_s_geometry(
    tmp_path_factory,
):
    config = json.loads(CONFIG.read_text())
    graphs = capture(tmp_path_factory, SHAPES + DPA_TP8)

    for graph, _ in graphs.values():
        stating = {op["op"] for op in _ops(graph["region"]) if "stated" in op}
        assert stating <= {DECODE, PS_DECODE, INDEXER, QKN, CORE["prefill"]}
    layers = _decoder(graphs["decode B=2"][0])
    for layer, ratio in zip(layers, config["compress_ratios"], strict=False):
        top = config["index_topk"] if ratio == 4 else None
        window = config["sliding_window"]
        geometry = {"window_size": window, "compress_ratio": ratio, "index_topk": top}
        stated = {op["op"]: op["stated"] for op in layer if "stated" in op}
        assert stated.keys() & {DECODE, PS_DECODE}
        assert stated == {
            **{kind: geometry for kind in stated.keys() - {INDEXER, QKN}},
            QKN: {"compress_ratio": ratio},
            **({INDEXER: {"compress_ratio": 4}} if ratio == 4 else {}),
        }
    # A prefill writes no window rows here, and states its ratio all the same.
    prefill = _decoder(graphs["prefill T=512 B=2"][0])
    for layer, ratio in zip(prefill, config["compress_ratios"], strict=False):
        stated = [op["stated"] for op in layer if op["op"] == QKN]
        assert stated == [{"compress_ratio": ratio}]


def test_the_bf16_cache_s_qk_norm_states_its_ratio_beside_the_rows_it_writes(
    tmp_path_factory,
):
    config = json.loads(CONFIG.read_text())
    graphs = capture(tmp_path_factory, BF16)

    layers = _decoder(graphs["decode B=2"][0])
    for layer, ratio in zip(layers, config["compress_ratios"], strict=False):
        [qkn] = [op for op in layer if op["op"] == QKN_BF16]
        assert qkn["stated"] == {"compress_ratio": ratio}
        for slot in ("swa_dest_rows", "batch_id_per_token"):
            assert qkn["args"][slot]["role"] == "metadata"


def test_a_mooncake_producer_traces_its_steps_with_its_indexer_cache_in_fp8(
    tmp_path_factory,
):
    # A Mooncake connector would register the fake KV pool, which has no
    # address. P/D pins the indexer cache to fp8, where gfx950 takes fp4.
    config = json.loads(CONFIG.read_text())
    graphs = capture(tmp_path_factory, PRODUCED)

    assert graphs.keys() == {"decode B=2", "prefill T=512 B=2"}
    indexed = [int(ratio == 4) for ratio in config["compress_ratios"][:LAYERS]]
    for graph, _ in graphs.values():
        layers = [[op["op"] for op in layer] for layer in _decoder(graph)]
        assert [names.count(FP8_QUERY) for names in layers] == indexed


def test_the_prefill_attention_states_the_ratio_of_the_lists_it_is_passed(
    tmp_path_factory,
):
    # Each layer's prefill attention reads the prefix index list and indptr of
    # its layer's compress class, which `measure ops` binds by that ratio.
    config = json.loads(CONFIG.read_text())
    graphs = capture(tmp_path_factory, PRODUCED)

    layers = _decoder(graphs["prefill T=512 B=2"][0])
    assert len(layers) == LAYERS
    for layer, ratio in zip(layers, config["compress_ratios"], strict=False):
        [core] = [op for op in layer if op["op"] == CORE["prefill"]]
        assert core["stated"] == {
            "window_size": config["sliding_window"],
            "compress_ratio": ratio,
            "index_topk": config["index_topk"] if ratio == 4 else None,
        }


def test_tp8_without_dp_attention_reduces_in_each_layer_and_declares_nothing(
    tmp_path_factory,
):
    graphs = capture(tmp_path_factory, TP8)

    for shape in ("decode B=2", "prefill T=512 B=1"):
        graph, _ = graphs[shape]
        assert graph["structure"].endswith(f" tp=8 {shape.split()[0]} eager")
        layers = _decoder(graph)
        assert len(layers) == LAYERS
        for layer in layers:
            names = [op["op"] for op in layer]
            # The attention's output projection and the MoE each reduce, the
            # MoE's with its shared expert's add folded in (upstream #3020).
            assert names.count("aiter.all_reduce_.default") == 1
            assert names.count("aiter.all_reduce_add_.default") == 1
            assert not [op for op in layer if op["kind"] == "declared"]


def test_a_step_split_into_two_micro_batches_is_refused_by_name(traces):
    # ATOM splits a prefill under --enable-tbo from 8192 tokens on, its default.
    done = traces[TBO].result()

    captured = re.findall(r"^captured (.*) in ", done.stdout, re.MULTILINE)
    # A prefill shape is captured twice: as a middle chunk, then a final one.
    assert captured == ["prefill T=512 B=1"] * 2, done.stderr[-4000:]
    assert done.returncode != 0
    assert "prefill T=8192 B=1 runs two micro-batches under --enable-tbo" in last_line(
        done.stderr
    )


def test_a_prefill_at_pcp_2_is_refused_by_name_before_any_trace(tmp_path):
    # Its split prefill gathers the keys on the PCP group's device
    # communicator, which the capture declines.
    done = trace(tmp_path, "--prefill 512 1 -- --kv_cache_dtype fp8 -pcp 2")

    assert done.returncode != 0
    assert "prefill T=512 B=1 at prefill context-parallel width 2" in last_line(
        done.stderr
    )
    assert "captured" not in done.stdout


def test_the_attention_body_runs_as_a_real_step_then_the_batch_is_dummy_again(
    monkeypatch,
):
    import torch

    from atom.utils.forward_context import Context, get_forward_context
    from compass.engines.atom.capture.forward import _v4_attention

    # The model imports aiter, which needs a device arch: it is stood in for,
    # and so is the op it registers.
    monkeypatch.setattr(torch.ops.aiter, "v4_attention_with_output", None, False)
    context = Context(positions=None, is_dummy_run=True)
    monkeypatch.setattr(get_forward_context(), "context", context)
    indexer = types.SimpleNamespace(index_topk=512)
    layers = {
        "returns": types.SimpleNamespace(
            window_size=64, compress_ratio=4, indexer=indexer
        ),
        "raises": types.SimpleNamespace(
            window_size=64, compress_ratio=128, indexer=None
        ),
    }
    recorder = types.SimpleNamespace(contexts=layers, stated={})
    seen = []

    def attention(x, positions, layer_name):
        stated = {kind: dict(values) for kind, values in recorder.stated.items()}
        seen.append((context.is_dummy_run, stated))
        if layer_name == "raises":
            raise RuntimeError(layer_name)

    v4 = types.SimpleNamespace(v4_attention_with_output=attention)
    with _v4_attention(v4, recorder=recorder):
        torch.ops.aiter.v4_attention_with_output(None, None, "returns")
        assert context.is_dummy_run and recorder.stated == {}
        with pytest.raises(RuntimeError):
            torch.ops.aiter.v4_attention_with_output(None, None, "raises")
        assert context.is_dummy_run and recorder.stated == {}

    def stated(ratio, top):
        geometry = {"window_size": 64, "compress_ratio": ratio, "index_topk": top}
        ratio = {"compress_ratio": ratio}
        nm, asm = "aiter.mla:mla_decode_fwd_v4_nm", "aiter.mla_decode_v4_asm.default"
        whole = (nm, DECODE, asm, BF16_DECODE, PS_DECODE, BF16_PREFILL)
        whole += CORE["prefill"], "aiter.mla_sparse_prefill_fp8_asm.default"
        whole += (
            "aiter.ops.triton.attention.pa_decode_sparse:pa_decode_sparse",
            "aiter.ops.triton.attention.pa_prefill_sparse:pa_prefill_sparse",
            V4 + "paged_2src:_sparse_attn_v4_paged_2src_triton",
        )
        ratios = dict.fromkeys((INDEXER, QKN, QKN_BF16), ratio)
        return {**dict.fromkeys(whole, geometry), **ratios}

    assert seen == [(False, stated(4, 512)), (False, stated(128, None))]
