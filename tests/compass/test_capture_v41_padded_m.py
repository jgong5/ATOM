# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter's padded-M query in a capture on gfx950.

Under the capture's fake mode aiter's `get_padded_m` answers what
`module_gemm_common`'s `getPaddedM` answers on the host, so DeepSeek-V4.1's
`wo_a` lookup at a row count with no tuned row of its own walks to the row a
card's walk reaches: `trace ops --tp 2 --arch gfx950` traces a prefill of 124
rows past `wo_a`, its fused BMM at the 128-row tuned kernel.
"""

import json
import os
import pathlib
import re
import struct
import subprocess
import sys

import pytest
from test_capture_ir import MAIN, _ops

from compass.cost.artifacts import ArtifactStore, Kind, Topology

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"
#: V4.1-Flash's `wo_a` at TP2: groups, N and K of its fused MXFP8 BMM.
GROUPS, N, K = 4, 1024, 4096
#: Rows a V4.1 capture runs `wo_a` at: none of 20, 24 and 124 has a tuned row.
ROWS = (1, 20, 24, 124, 128)
#: `test_bench_ops_drafter.py`'s trace run b's engine arguments, undrafted.
CELL = (
    "--kv_cache_dtype bf16 --index-cache-dtype fp8 --block-size 16"
    " --max-num-seqs 128 --max-num-batched-tokens 16384"
    " --attn-prefill-chunk-size 16384 --enable_prefix_caching"
    " --state-checkpoint-interval-tokens 8192 --long-prefill-token-threshold 8192"
)
#: gfx950's fused-quant MXFP8 BMM: the function that launches its kernel.
BMM = "aiter.ops.flydsl.batched_gemm_a8w8_gfx950:_launch"

LOOKUPS = f"""
import ctypes, json, pathlib, sys
from compass.engines.atom.capture import driverless
driverless.install(sys.argv[1], "gfx950")
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from aiter.jit.core import get_user_jit_dir
from aiter.ops.gemm_op_common import get_padded_m
from aiter.ops.opus.policy import lookup_mxscale_bmm_config

so = pathlib.Path(get_user_jit_dir()) / "module_gemm_common.so"
host = ctypes.CDLL(str(so)).getPaddedM
out = {{"host": {{}}, "capture": {{}}, "kernel": {{}}}}
with driverless.driverless_mode(ShapeEnv()):
    for m in {ROWS}:
        out["host"][m] = [host(m, {N}, {K}, gl) for gl in (0, 1)]
        out["capture"][m] = [get_padded_m(m, {N}, {K}, gl) for gl in (0, 1)]
        row = lookup_mxscale_bmm_config(
            {GROUPS}, m, {N}, {K}, w_scale_block="32x32", bpreshuffle=True
        )
        out["kernel"][m] = row and row["kernelName"]
print(json.dumps(out))
"""


def _run(argv, timeout):
    return subprocess.run(
        [sys.executable, *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE), "AITER_LOG_LEVEL": "WARNING"},
    )


@pytest.fixture(scope="module")
def lookups(tmp_path_factory):
    """Per row count, getPaddedM's host answers at levels 0 and 1, the
    capture's, and the kernel `wo_a`'s lookup picks under its fake mode."""
    done = _run(["-c", LOOKUPS, str(tmp_path_factory.mktemp("declared"))], 900)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads(done.stdout.splitlines()[-1])
    return {key: {int(m): v for m, v in by.items()} for key, by in out.items()}


def test_get_padded_m_answers_the_host_s_get_padded_m_in_a_capture(lookups):
    assert lookups["capture"] == lookups["host"]
    assert lookups["capture"][124] == [128, 128]


def test_wo_a_s_lookup_walks_a_row_count_without_a_row_to_the_padded_one(lookups):
    kernel = lookups["kernel"]
    assert kernel[124] is not None and kernel[124] == kernel[128]
    assert kernel[20] is not None and kernel[20] == kernel[24]


@pytest.fixture(scope="module")
def graphs(tmp_path_factory):
    """`trace ops --tp 2 --arch gfx950` over prefills of 124 and 128 rows:
    each shape's final chunk's graph, by its rows."""
    root = tmp_path_factory.mktemp("v41")
    (root / "model").mkdir()
    (root / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    shard = root / "model" / "model-00001-of-00001.safetensors"
    shard.write_bytes(struct.pack("<Q", 2) + b"{}")
    command = ["trace", "ops", "--model", str(root / "model"), "--tp", "2"]
    command += ["--arch", "gfx950", "--store", str(root / "store")]
    command += ["--prefill", "124", "1", "--prefill", "128", "1", "--", *CELL.split()]
    done = _run(["-c", MAIN, *command], 1800)
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert done.returncode == 0 and tokens, done.stderr[-4000:]
    store = ArtifactStore(str(root / "store"))
    rank = next(iter(Topology().ranks()))
    graphs = {}
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        if not graph["structure"].endswith(" no output"):
            graphs[int(re.search(r"T=(\d+)", graph["shape"])[1])] = graph
    return graphs


def test_a_prefill_of_124_rows_runs_wo_a_at_the_128_row_kernel(graphs):
    """Each fused BMM at the step's rows takes the launch arguments of the
    128-row step's: its tuned row's tile."""
    launched = {
        rows: {
            json.dumps(op["args"]["constexprs"])
            for op in _ops(graph["region"])
            if op["op"] == BMM and op["args"]["m"] == rows
        }
        for rows, graph in graphs.items()
    }
    assert sorted(launched) == [124, 128]
    assert len(launched[128]) == 1 and launched[124] == launched[128]
