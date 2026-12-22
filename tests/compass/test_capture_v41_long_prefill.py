# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1-Flash's prefills of 2048 tokens or more at gfx950, under
Cell A v2's arguments, with no device.

There aiter's tuned rows give V4.1's attention output projection its 4-wave
MXFP8 GEMM with the output's quant fused in, which writes the output and its
scales into their one storage by rebinding a tensor onto it (`set_`), and,
once the GEMM's tiles outnumber gfx950's CUs, first shuffles the input's
scales in a Triton launch of their own. `compass trace ops` publishes every
graph of each such shape: the projection one leaf, the function that launches
the GEMM, which takes its kernel's variant as `**` items, each held as a slot,
and the rebinding left out as the alias it is. `compass measure ops`,
rehearsed off the card (`v41_ops_rehearsal.py`), calls that function with
those items up to its launch.
"""

import json
import re
import shutil

import pytest
from test_bench_ops_v41_rehearsal import HARNESS, _run
from test_capture_ir import _ops
from test_capture_v41_flash import TEXT, traced
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from atom.compass.artifacts import ArtifactStore, Kind, Topology

#: Cell A v2's engine arguments past the model and TP, as its reals ran: all
#: but the server's tool-call parser, which `trace ops` refuses.
CELL_A = (
    "--trust-remote-code --enable-dp-attention --moe-backend standard"
    " --all2all-backend high-throughput --kv_cache_dtype fp8"
    " --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64"
    " --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536"
    " --enable_prefix_caching --block-size 16"
    " --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL"
    " --cudagraph-capture-sizes [1,2,4,8,16,24,32,48,64] --method dspark"
    ' --num-speculative-tokens 5 --dspark-config {"confidence_schedule":false}'
    " --spec-decode-acceptance-length 3.51"
)
#: Each prefill's tokens, and whether the 4-wave GEMM reads its input's scales
#: as they are: its tiles, 32 columns of them by T / 256 rows, fit gfx950's 256
#: CUs at 2048 tokens, and past that the scales are shuffled first.
PREFILLS = {2048: True, 8192: False, 32768: False}
SHAPES = " ".join(f"--prefill {t} 1" for t in PREFILLS)
#: The graphs a traced prefill publishes under a drafter: a middle chunk's
#: and a final one's, each its target's and its drafter's, the final one's
#: draft-KV pass too.
PARTS = {
    "prefill eager no output",
    "prefill eager no output draft",
    "prefill eager",
    "prefill eager draft kv",
    "prefill eager draft",
}
GEMM = "aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave"
LAUNCH, SHUFFLE = f"{GEMM}:_launch", f"{GEMM}:_shuffled_scale"
#: `compile_mxfp8_4wave_gemm`'s variant, which `_launch` takes as `**` items.
VARIANT = {"batch", "n_per_batch", "a_scale_rowmajor", "fuse_quant", "b_scale_32x32"}
REBIND = "aten.set_.source_Storage_storage_offset"


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    """The prefills traced in a process of their own: its finished process and
    the root it ran under."""
    [(done, root)] = traced(tmp_path_factory, (f"{SHAPES} -- {CELL_A}", "gfx950", ""))
    assert done.returncode == 0, done.stderr[-4000:]
    return done, root


@pytest.fixture(scope="module")
def graphs(trace):
    """Each published graph and its declarations, by its shape and part."""
    done, root = trace
    store, rank = ArtifactStore(str(root / "store")), Topology().ranks()[0]
    held = {}
    for token in re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE):
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph, declared = (
            json.loads(entry.read_member(stem, rank, "json"))
            for stem in ("graph", "declared")
        )
        part = graph["structure"].rsplit(" dp=4 ", 1)[1]
        held[graph["shape"], part] = graph, declared
    return held


def _target(graphs, tokens):
    """The target graphs of the prefill of `tokens`: a middle chunk's and a
    final one's, each with its declarations."""
    shape = f"prefill T={tokens} B=1"
    return [
        graphs[shape, part] for part in ("prefill eager no output", "prefill eager")
    ]


def test_each_long_prefill_publishes_its_five_graphs(graphs):
    assert set(graphs) == {(f"prefill T={t} B=1", p) for t in PREFILLS for p in PARTS}


@pytest.mark.parametrize("tokens", PREFILLS)
def test_the_projection_is_the_4_wave_launch_its_scales_shuffled_past_the_cus(
    tokens, graphs
):
    for graph, _ in _target(graphs, tokens):
        names = [op["op"] for op in _ops(graph["region"])]
        gemm = [name for name in names if name.startswith(f"{GEMM}:")]
        launches = gemm.count(LAUNCH)
        assert launches, names
        # each launch after its own shuffle, or after none
        pair = [SHUFFLE, LAUNCH] if not PREFILLS[tokens] else [LAUNCH]
        assert gemm == pair * launches


@pytest.mark.parametrize("tokens", PREFILLS)
def test_the_4_wave_launch_holds_its_variant_items_as_slots_writing_in_place(
    tokens, graphs
):
    heads, dim = TEXT["num_attention_heads"], TEXT["head_dim"]
    groups, rank = TEXT["o_groups"], TEXT["o_lora_rank"]
    out = tokens * groups * rank  # the output's fp8 codes, then its e8m0 scales
    for graph, declared in _target(graphs, tokens):
        ops = _ops(graph["region"])
        launches = [op for op in ops if op["op"] == LAUNCH]
        for op in launches:
            args = op["args"]
            assert "variant" not in args and VARIANT <= set(args)
            assert (args["m"], args["k"]) == (tokens, heads * dim // groups)
            assert (args["batch"], args["n_per_batch"]) == (groups, rank)
            assert args["n_tot"] == groups * rank
            assert args["fuse_quant"] is True
            assert args["a_scale_rowmajor"] is PREFILLS[tokens]
            assert args["c"]["shape"] == [out + out // 32]
            assert args["c"]["role"] == "activation"
        # written in place: no copy of the output's codes or scales out of
        # a scratch buffer
        copied = {
            tuple(op["args"]["src"]["shape"])
            for op in ops
            if op["op"] == "aten.copy_.default"
            and op["args"]["src"]["dtype"] == "torch.uint8"
        }
        assert not copied & {(out,), (out // 32,)}
        # one rebinding a launch, each left out of the graph
        aliases = [o for o in declared["left_out"] if o["why"] == "alias"]
        assert [o["op"] for o in aliases] == [REBIND] * len(launches)


@pytest.mark.parametrize("tokens", PREFILLS)
def test_the_rebinding_is_left_out_as_an_alias_holding_its_storage_s_bytes(
    tokens, graphs
):
    out = tokens * TEXT["o_groups"] * TEXT["o_lora_rank"]
    # the bytes of the output's codes and scales, which the projection made
    held = {"shape": [out + out // 32], "dtype": "torch.uint8", "stride": [1]}
    held["role"] = "activation"
    for (shape, _), (graph, declared) in graphs.items():
        if shape != f"prefill T={tokens} B=1":
            continue
        assert REBIND not in {op["op"] for op in _ops(graph["region"])}
        for op in declared["left_out"]:
            if op["op"] == REBIND:
                assert op["why"] == "alias"
                assert op["args"]["source"] == held


@pytest.fixture(scope="module")
def rehearsed(trace, model_dir):  # noqa: F811
    """`measure ops` rehearsed off the card on the traced prefills, a leaf of
    each kind: its record of each leaf (`v41_ops_rehearsal.py`)."""
    _, root = trace
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(model_dir / name, root / "model" / name)
    atom = ["--model", root / "model", "-tp", "4", *CELL_A.split()]
    atom += ["--enforce-eager", "--level", "0"]
    return _run(
        HARNESS,
        root / "rehearsal.json",
        "--kinds",
        "--arch",
        "gfx950",
        *SHAPES.split(),
        *("--context", "8192", "--llc-mib", "256", "--store", root / "store"),
        "--",
        *atom,
    )


def test_measure_ops_calls_the_4_wave_launch_with_its_variant_items(rehearsed):
    """Before the items were slots, measure ops passed the variant as one dict,
    which the lazy compile's cache key cannot hash."""
    reached = {}
    for r in rehearsed:
        if r["op"] in (LAUNCH, SHUFFLE):
            assert r["verdict"] == "reaches launch", (r["shape"], r["op"], r["why"])
            assert r["kernels"], (r["shape"], r["op"])
            reached.setdefault(r["op"], set()).add(r["shape"])

    shapes = {f"prefill T={t} B=1" for t in PREFILLS}
    shuffled = {
        f"prefill T={t} B=1" for t, rowmajor in PREFILLS.items() if not rowmajor
    }
    assert reached == {LAUNCH: shapes, SHUFFLE: shuffled}
