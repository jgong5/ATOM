# SPDX-License-Identifier: MIT
"""`compass trace ops` on DeepSeek-V4.1-Flash with no device: one rank of TP4,
with and without whole-expert EP4, decode and prefill at gfx1250; and decode
at gfx950, where its indexer's FP8 scorer launches a compiled Triton kernel
directly, and where with expert parallelism off V4.1's mono decode binds and
builds its width as its deployment does; and decode at both where its attention
runs one of DeepSeek-V4's Triton operators.

V4.1's attention, Engram and the step's staging run their bodies on a real
step's batch, so their kernels are leaves; its sparse attention states its
layer's window, compression ratio and top k, and its indexer's scorer the
ratio and the candidates it scores among.
"""

import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from child_stderr import last_line
from test_capture_ir import MAIN, _decoder, _ops

from atom.utils import envs
from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.engines.atom.capture.forward import (
    V41_ATTENTION,
    V41_OPENED,
    V41_SCORERS,
    V41_TRITON_ATTENTION,
)

TREE = pathlib.Path(__file__).resolve().parents[2]
# `deepseek-ai/DeepSeek-V4.1-Flash` at the revision its `reference_manifest.json`
# names, its config.json byte for byte.
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"
CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
TEXT = json.loads(CONFIG.read_text())["text_config"]
LAYERS = TEXT["num_hidden_layers"]
RATIOS = TEXT["compress_ratios"]
SHAPES = "--width 16 --prefill 512 1"
ARGS = " -- --kv_cache_dtype bf16 --index-cache-dtype fp8"
EP4 = " --enable-expert-parallel"
TP = 4
MOE = "aiter.fused_moe_.default"
#: gfx950's FP8 scorer: aiter's function that launches its compiled kernel.
COMPILED = "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits"
#: V4.1's index top-k at a decode of 16 rows: aiter's routed operator, which
#: picks its kernel itself, where aiter registers it as one; else as aiter
#: launches it by arch: FlyDSL's one-block kernel, and on gfx950 its multi-CTA
#: one.
ROUTED_TOPK = "aiter_routed.top_k_per_row_decode.default"
TOPKS = {
    "gfx1250": "aiter.ops.flydsl.topk.topk_per_row:flydsl_radix_topk_one_block",
    "gfx950": "aiter.ops.flydsl.topk.topk_per_row:flydsl_top_k_per_row_decode",
}
#: A decode V4.1's mono decode serves: gfx950, expert parallelism off.
MONO = "--width 16" + ARGS
#: Two such decodes and a prefill, which mono never serves.
MONOS = "--width 16 --width 8 --prefill 512 1" + ARGS
#: Each run before a capture: the mono runtime's bind check refuses, its bind
#: fails, its build or its kernel list fails, or a built kernel needs scratch.
BIND = (
    "from atom.mono.runtime import consensus\n"
    "agreed = consensus.bind_agreed\n"
    "def bind():\n"
    "    raise {}('an injected bind {}')\n"
    "consensus.bind_agreed = lambda _, group: agreed(bind, group)\n"
)
BIND_REFUSAL = BIND.format("consensus.MonoUnsupported", "refusal")
BIND_FAILURE = BIND.format("RuntimeError", "failure")
BUILD_FAILURE = (
    "from atom.mono.runtime import compile as built\n"
    "def compile_kernels(kernels):\n"
    "    raise RuntimeError('an injected build failure')\n"
    "built.compile_kernels = compile_kernels\n"
)
KERNELS = (
    "from atom.mono.runtime import step_kernels\n"
    "init = step_kernels.StepKernels.__init__\n"
    "def kernels(step):\n"
    "    raise RuntimeError('an injected kernel-list failure')\n"
    "def builds(s, _, g, w, c):\n"
    "    init(s, kernels, g, w, c)\n"
    "step_kernels.StepKernels.__init__ = builds\n"
)
SCRATCH = (
    "from atom.mono.runtime import compile as built\n"
    "built.scratch_bytes = lambda launcher: 64\n"
)

#: Each setup whose decode attends through an operator of DeepSeek-V4's, and
#: that operator: a bf16 cache with V4.1's own kernel switched off, and an fp4
#: one; then V4.1's own over an fp8 cache at gfx942, whose MoE and GEMM run
#: Triton's kernels; then the first beside a DSpark drafter.
ENV = "import os\nos.environ.update(ATOM_MONO_ENABLE='0', {}='{}')\n"
FORCED = ENV.format("ATOM_FORCE_ATTN_TRITON", 1)
OFF = ENV.format("ATOM_DSV41_A8W4_ATTN", "off")
FP4 = "--width 16 -- --kv_cache_dtype fp4 --index-cache-dtype fp8"
GFX942 = ENV.format("ATOM_USE_TRITON_MOE", 1) + ENV.format("ATOM_USE_TRITON_GEMM", 1)
PA, V4 = "aiter.ops.triton.attention", "atom.model_ops.v4_kernels"
TRITONS = {
    f"{PA}.pa_prefill_sparse:pa_prefill_sparse": (MONO, "gfx1250", FORCED),
    f"{V4}.paged_2src:_sparse_attn_v4_paged_2src_triton": (MONO, "gfx950", FORCED),
    f"{PA}.pa_decode_sparse:pa_decode_sparse": (FP4, "gfx1250", ""),
    f"{V4}.paged_decode:_sparse_attn_v4_paged_decode_triton": (FP4, "gfx950", OFF),
    V41_TRITON_ATTENTION: ("--width 16 -- --kv_cache_dtype fp8", "gfx942", GFX942),
}
UNPACKS = "--prefill 512 1 -- --kv_cache_dtype fp8", "gfx942", GFX942
DSPARK = " --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3"
DRAFTED = MONO + DSPARK, "gfx1250", FORCED

_CAPTURES: dict = {}
_TRACED: dict = {}


def trace(root, argv, arch, prelude=""):
    """`trace ops --tp 4 --arch <arch>` over `argv`, in a process of its own
    that runs `prelude` first, on a model directory holding V4.1-Flash's
    config.json and a shard that holds no tensor: ATOM reads its header, and
    nothing may load a tensor."""
    assert hashlib.sha256(CONFIG.read_bytes()).hexdigest() == CONFIG_SHA256
    (root / "model").mkdir()
    (root / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    shard = root / "model" / "model-00001-of-00001.safetensors"
    shard.write_bytes(struct.pack("<Q", 2) + b"{}")
    command = ["trace", "ops", "--model", str(root / "model"), "--tp", str(TP)]
    command += ["--arch", arch, "--store", str(root / "store"), *argv.split()]
    return subprocess.run(
        [sys.executable, "-c", prelude + MAIN, *command],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )


def traced(tmp_path_factory, *keys):
    """`trace` over each of `keys`, its arguments, arch and prelude, that has
    not run yet, all at once, since each takes its process's whole seconds:
    each key's finished process and the root it ran under."""
    todo = [key for key in keys if key not in _TRACED]
    roots = [tmp_path_factory.mktemp("v41") for _ in todo]
    with ThreadPoolExecutor(max(len(todo), 1)) as pool:
        done = pool.map(lambda key, root: trace(root, *key), todo, roots)
        _TRACED.update(zip(todo, zip(done, roots)))
    return [_TRACED[key] for key in keys]


#: Each `trace` this file's cases read: its arguments, arch and prelude.
TRACES = [
    (SHAPES + ARGS, "gfx1250", ""),
    (SHAPES + ARGS + EP4, "gfx1250", ""),
    ("--width 16" + ARGS + EP4, "gfx950", ""),
    *((MONO, "gfx950", p) for p in ("", BIND_FAILURE, BUILD_FAILURE, KERNELS)),
    *((MONOS, "gfx950", p) for p in (BIND_REFUSAL, SCRATCH)),
    *TRITONS.values(),
    UNPACKS,
    DRAFTED,
]


@pytest.fixture(scope="module", autouse=True)
def _trace_all(tmp_path_factory):
    """`TRACES`, at once, before this file's first case."""
    traced(tmp_path_factory, *TRACES)


def capture(tmp_path_factory, argv, arch="gfx1250", prelude=""):
    """`trace` over `argv` at `arch` after `prelude`: each shape's published
    graph and declarations, by shape, a prefill's final chunk."""
    if (argv, arch, prelude) in _CAPTURES:
        return _CAPTURES[argv, arch, prelude]
    [(done, root)] = traced(tmp_path_factory, (argv, arch, prelude))
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert (
        done.returncode == 0 and tokens
    ), f"rc {done.returncode}\n{done.stderr[-4000:]}"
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
    _CAPTURES[argv, arch, prelude] = graphs
    return graphs


def geometry(layer):
    """What layer `layer`'s sparse attention states."""
    ratio = RATIOS[layer]
    top = TEXT["index_topk"] if ratio else None
    return {
        "window_size": TEXT["sliding_window"],
        "compress_ratio": ratio,
        "index_topk": top,
    }


def scored(layer):
    """What layer `layer`'s indexer scorer states: past the candidate source,
    its candidates."""
    cap = TEXT["candidate_topk_blocks"] * TEXT["candidate_block_size"]
    past = layer > TEXT["candidate_source_layer_id"]
    return {"compress_ratio": RATIOS[layer], "index_candidates": cap if past else None}


@pytest.mark.parametrize(
    "attend, setup",
    [(V41_ATTENTION, (SHAPES + ARGS + ep, "gfx1250", "")) for ep in ("", EP4)]
    + list(TRITONS.items()),
    ids=["ep_off", "ep4", "bf16_gfx1250", "bf16_gfx950", "fp4_gfx1250", "fp4_gfx950"]
    + ["fp8_gfx942"],
)
def test_each_decode_layer_attends_through_its_own_leaves_stating_its_geometry(
    attend, setup, tmp_path_factory
):
    graph, _ = capture(tmp_path_factory, *setup)["decode B=16"]

    widths = f"tp={TP}" + (f" ep={TP}" if EP4 in setup[0] else "")
    assert graph["structure"].endswith(f" {widths} decode eager")
    names = {op["op"] for op in _ops(graph["region"])}
    # The guarded ops ran their bodies: none is a leaf of its own.
    assert not names & {f"aiter.{name}.default" for name in V41_OPENED}
    layers = _decoder(graph)
    assert len(layers) == LAYERS
    for index, layer in enumerate(layers):
        attention = [op for op in layer if op["op"] == attend]
        assert [op["stated"] for op in attention] == [geometry(index)]
        scorers = [op for op in layer if op["op"] in V41_SCORERS]
        if index in TEXT["index_source_layer_ids"]:
            assert [op["stated"] for op in scorers] == [scored(index)]
        else:
            assert not scorers


def test_a_prefill_that_unpacks_the_rows_a_selection_names_is_refused_by_name(
    tmp_path_factory,
):
    # Its buffer is as long as the distinct pool rows the top-k's values name.
    [(done, _)] = traced(tmp_path_factory, UNPACKS)

    assert done.returncode and "published" not in done.stdout
    refusal = last_line(done.stderr)
    assert refusal.startswith("compass trace ops: prefill T=512 B=1: ATOM's attention")
    assert "how many they are only a run's values tell" in refusal
    assert "--kv_cache_dtype bf16" in refusal


def test_a_dspark_draft_s_triton_attention_states_its_window_alone(tmp_path_factory):
    graph, _ = capture(tmp_path_factory, *DRAFTED)["decode B=16"]

    attend = next(iter(TRITONS))
    attention = [op for op in _ops(graph["region"]) if op["op"] == attend]
    assert graph["structure"].endswith(" draft") and attention
    for op in attention:
        assert op["stated"] == geometry(0) | {"compress_ratio": 0, "index_topk": None}


@pytest.mark.parametrize("ep", [False, True], ids=["ep_off", "ep4"])
def test_a_prefill_attends_every_layer_and_its_tail_through_their_own_leaves(
    ep, tmp_path_factory
):
    graph, _ = capture(tmp_path_factory, SHAPES + ARGS + (EP4 if ep else ""))[
        "prefill T=512 B=1"
    ]

    ops = _ops(graph["region"])
    attention = [op for op in ops if op["op"] == V41_ATTENTION]
    # The first decoder layers on every row, the rest on the replayed tail.
    assert len(attention) == LAYERS
    assert min(op["args"]["q"]["shape"][0] for op in attention) < 512
    assert all(
        op["stated"]["window_size"] == TEXT["sliding_window"] for op in attention
    )
    # The tail is gathered by one launch of every tensor it takes.
    gathers = [op for op in ops if op["op"].endswith("gather:gather_rows")]
    assert gathers and all(len(op["args"]["tensors"]) > 1 for op in gathers)


def test_under_ep4_a_rank_holds_a_quarter_of_the_experts_whole(tmp_path_factory):
    experts = TEXT["n_routed_experts"]
    held = {}
    for ep in ("", EP4):
        graph, _ = capture(tmp_path_factory, SHAPES + ARGS + ep)["decode B=16"]
        moes = [op for op in _ops(graph["region"]) if op["op"] == MOE]
        assert len(moes) == LAYERS
        held[ep] = {op["args"]["w1"]["shape"][0] for op in moes}

    assert held == {"": {experts}, EP4: {experts // TP}}


def test_gfx950_s_fp8_scorer_lifts_its_compiled_kernel_launch_to_its_function(
    tmp_path_factory,
):
    graph, _ = capture(tmp_path_factory, "--width 16" + ARGS + EP4, "gfx950")[
        "decode B=16"
    ]

    scorers = [op for op in _ops(graph["region"]) if op["op"] == COMPILED]
    assert len(scorers) == len(TEXT["index_source_layer_ids"])
    for op in scorers:
        # Its arguments at call entry: the query, the plane and the weights.
        assert op["args"]["q_fp8"]["shape"][0] == 16
        assert op["args"]["q_fp8"]["dtype"] == "torch.float8_e4m3fn"
        assert {"kv_cache", "weights", "out_logits"} <= set(op["args"])


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950"])
def test_each_decode_layer_s_index_top_k_states_its_layer_s_ratio(
    arch, tmp_path_factory
):
    # gfx950's decode under EP4, which V4.1's mono decode does not serve
    argv = SHAPES + ARGS if arch == "gfx1250" else "--width 16" + ARGS + EP4
    graph, _ = capture(tmp_path_factory, argv, arch)["decode B=16"]

    for index, layer in enumerate(_decoder(graph)):
        topks = (TOPKS[arch], ROUTED_TOPK)
        stated = [op.get("stated") for op in layer if op["op"] in topks]
        assert stated == [{"compress_ratio": RATIOS[index]}] * len(stated), index
        assert bool(stated) == (index in TEXT["index_source_layer_ids"]), index


def test_gfx950_s_mono_decode_binds_builds_its_width_and_meets_its_kernels(
    tmp_path_factory,
):
    [(done, _)] = traced(tmp_path_factory, (MONO, "gfx950", ""))

    log = done.stdout + done.stderr
    # The width's kernels compiled for the declared arch, as the deployment's.
    assert re.search(r"V4\.1 mono: \d+ width-16 kernels compiled at gfx950,", log), log
    # The step ran mono, not the original path: refused by name where it first
    # calls a launch of the mono step whose contract a graph cannot hold, its
    # peer embedding's (only the mono runner binds one) or a mono kernel's.
    refusal = last_line(done.stderr)
    assert done.returncode and "published" not in done.stdout, refusal
    mono = r"atom\.(model_ops\.peer_embedding|(mono|models\.deepseek_v41\.mono)\.[\w.]+):\w"
    assert re.match(rf"compass trace ops: {mono}", refusal), refusal


@pytest.mark.parametrize(
    "prelude, refusal",
    [
        (
            BIND_FAILURE,
            "V4.1 mono decode failed to bind: RuntimeError: an injected bind failure",
        ),
        (
            BUILD_FAILURE,
            (
                "V4.1 mono declined its width-16 kernels: "
                "RuntimeError('an injected build failure')"
            ),
        ),
        (
            KERNELS,
            (
                "V4.1 mono declined its width-16 kernels: "
                "RuntimeError('an injected kernel-list failure')"
            ),
        ),
    ],
    ids=["bind", "build", "kernels"],
)
def test_a_mono_failure_the_capture_makes_stops_it_by_name(
    prelude, refusal, tmp_path_factory
):
    [(done, _)] = traced(tmp_path_factory, (MONO, "gfx950", prelude))

    assert done.returncode and "published" not in done.stdout
    assert last_line(done.stderr) == f"compass trace ops: {refusal}"


@pytest.mark.parametrize(
    "prelude, declined",
    [
        (
            BIND_REFUSAL,
            lambda w: ("V4.1 mono decode", None, "an injected bind refusal"),
        ),
        (SCRATCH, lambda w: ("V4.1 mono", w, "a kernel needs 64 B of scratch a lane")),
    ],
    ids=["bind_check", "scratch"],
)
def test_a_mono_refusal_the_deployment_makes_too_is_declared_by_the_graphs_it_turns_away(
    prelude, declined, tmp_path_factory
):
    graphs = capture(tmp_path_factory, MONOS, "gfx950", prelude)

    assert len(graphs) == 3
    for shape, (graph, declared) in graphs.items():
        # Each the original path; a prefill is never mono's, so it declares none.
        ops = _ops(graph["region"])
        assert not [op for op in ops if ".mono." in op["op"]]
        assert len([op for op in ops if op["op"] == V41_ATTENTION]) == LAYERS
        width = int(shape.split("B=")[1]) if shape.startswith("decode") else None
        why = [dict(zip(("runner", "width", "why"), declined(width)))]
        assert declared.get("mono") == (why if width else None), shape


#: Engram's UVA gather: its leaf, and the gather it calls, the runner's own.
UVA = "atom.model_ops.engram.device.uva:UvaGather.__call__"
GATHER = "runner.attn_metadata_builder.engram.host.lookup.overlap.gather"
#: Engram's hashing, of a step's lookbacks and every layer's row ids.
SNAPSHOT = "atom.model_ops.engram.device.hashing:engram_snapshot"


@pytest.mark.parametrize(
    "shape, rows, programs",
    [
        ("prefill T=512 B=1", 512, envs.ATOM_ENGRAM_UVA_SIDE_PROGRAMS),
        ("decode B=16", 16, 0),
    ],
    ids=["prefill", "decode"],
)
def test_engram_s_staging_gathers_every_layer_s_rows_in_line_through_the_runner_s_gather(
    shape, rows, programs, tmp_path_factory
):
    """ATOM's staging runs on the capture's stand-in preparer: its hashing and
    one UVA gather of both Engram layers' rows of this rank's heads, which a
    prefill forks with its side stream's cap of programs, on the compute
    stream ahead of the layers, its gather named by its path from the runner."""
    graph, _ = capture(tmp_path_factory, SHAPES + ARGS)[shape]

    ops = _ops(graph["region"])
    assert [op["op"] for op in ops].count(SNAPSHOT) == 1
    [gather] = [op for op in ops if op["op"] == UVA]
    assert gather in graph["region"]["seq"]  # no Par holds it, nor a layer
    args, layers = gather["args"], len(TEXT["engram_layer_ids"])
    heads = (TEXT["engram_max_ngram_size"] - 1) * TEXT["engram_n_heads"]
    assert args["self"] == {"module": GATHER}
    assert args["ids"]["shape"] == [layers, rows, heads]
    assert args["out"]["shape"] == [layers, rows, heads // TP, TEXT["engram_head_dim"]]
    held = {k: args[k] for k in ("head_start", "local_heads", "total_heads")}
    assert held == {"head_start": 0, "local_heads": heads // TP, "total_heads": heads}
    assert args["max_programs"] == programs
