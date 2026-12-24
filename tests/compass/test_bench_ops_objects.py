# SPDX-License-Identifier: MIT
"""`compass measure ops` calls a leaf that takes an object, as the capture
recorded it: a runner attribute by name, any other object as pickle reduces it.
"""

import importlib
import json
import os
import pathlib
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from test_bench_ops import _graph, _leaf, _Runner, _t
from test_capture_v4_pro import DPA_TP8, SHAPES, capture

from atom.utils import forward_context as fctx
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import driverless
from compass.engines.atom.capture.forward import decode, prefill
from compass.pricing.op import ir
from compass.pricing.op.ir.nodes import Reduced

I32 = "torch.int32"
V4 = "atom.model_ops.v4_kernels."
#: The variable naming the file of the leaf a test's own process calls.
FOUND = "COMPASS_TEST_FOUND"


#: The test again in a process that declares gfx950 before aiter loads, as
#: Compass's runs declare theirs (`on_arch`): upstream's blockscale
#: quantization reads aiter's fp8 dtype at import, uint8 with no device.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx950", "-m", "pytest")


def test_a_runner_attribute_is_the_runner_s_own_and_an_object_is_rebuilt():
    runner = _Runner()
    runner.pool = object()
    rows = _t([2, 8], "metadata", dtype=I32)
    held = Reduced(
        "types:SimpleNamespace",
        (("rows", rows), ("role", Reduced("compass.pricing.op.ir.nodes:Role", "kv"))),
    )
    leaf = _leaf(
        "aten.nowhere.default",
        ("pool", ir.ModuleRef("runner.pool")),
        ("held", held),
        ("by_ratio", Reduced("builtins:dict", ((4, rows),))),
    )
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])
    [(sig, (op, instances))] = stub.leaves.items()
    stub._prepare((3, 0))

    kwargs, _ = stub._copy(op, sig, instances, 0)

    assert kwargs["pool"] is runner.pool
    assert type(kwargs["held"]) is types.SimpleNamespace
    assert kwargs["held"].role is ir.Role.KV
    # An object's tensor is a view of live metadata, as any other argument's.
    assert set(kwargs["held"].rows.flatten().tolist()) == {3}
    assert set(kwargs["by_ratio"]) == {4}
    assert set(kwargs["by_ratio"][4].flatten().tolist()) == {3}


#: DeepSeek-V4.1's Engram UVA gather: its leaf, and the gather it calls, as
#: the capture names it.
UVA = "atom.model_ops.engram.device.uva:UvaGather.__call__"
GATHER = "runner.attn_metadata_builder.engram.host.lookup.overlap.gather"


def test_engram_s_uva_gather_reads_each_copy_s_own_rows_of_the_runner_s_shards():
    """The gather the leaf calls is the runner's own, over the shards it holds;
    its row ids, metadata no buffer of the step holds, are drawn within each
    layer's shard, a copy's own draw at every call, and the rows it writes,
    a view of its staging's own buffer, are built at their own layout."""
    runner = _Runner()
    # layer 0's shard holds rows [10, 20), layer 1's [100, 105)
    gather = SimpleNamespace(_shards=[(None, None, 10, 20), (None, None, 100, 105)])
    held = gather
    for name in reversed(GATHER.split(".")[2:]):
        held = SimpleNamespace(**{name: held})
    runner.attn_metadata_builder = held
    leaf = _leaf(
        UVA,
        ("self", ir.ModuleRef(GATHER)),
        ("ids", _t([2, 3, 4], "metadata", stride=[64, 4, 1], dtype="torch.int64")),
        ("out", _t([2, 3, 1, 8], "metadata", dtype="torch.bfloat16")),
        ("head_start", 0),
        ("local_heads", 1),
        ("total_heads", 4),
    )
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])
    [(sig, (op, instances))] = stub.leaves.items()
    stub._prepare((3, 0))

    first, again, other = (stub._copy(op, sig, instances, c)[0] for c in (0, 0, 1))

    assert first["self"] is gather
    ids = first["ids"]
    assert (ids.shape, ids.stride()) == ((2, 3, 4), (64, 4, 1))
    assert 10 <= ids[0].min() and ids[0].max() < 20
    assert 100 <= ids[1].min() and ids[1].max() < 105
    assert torch.equal(again["ids"], ids) and not torch.equal(other["ids"], ids)
    out = first["out"]
    assert (out.shape, out.stride(), out.dtype) == (
        (2, 3, 1, 8),
        (24, 8, 8, 1),
        torch.bfloat16,
    )


class _Kernel:
    """A Triton kernel that records each launch's grid and keyword arguments
    and runs nothing."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append((grid, kwargs))


@pytest.mark.parametrize(
    "shape, context, leaf",
    [
        (decode(2), 1024, "paged_decode_indices:write_v4_paged_decode_indices"),
        (prefill(512, 2), None, "paged_prefill_indices:write_v4_paged_prefill_indices"),
    ],
    ids=["decode", "prefill"],
)
def test_v4_pro_s_index_writing_leaves_rebuild_their_arguments_and_launch(
    shape, context, leaf, monkeypatch, request, tmp_path, tmp_path_factory
):
    found = tmp_path / "found.json"
    if "COMPASS_ARCH_DECLARED" not in os.environ:
        # The leaves import aiter, which needs an arch declared: once per
        # process, so in a process of its own, on the leaf this one captured.
        graph, _ = capture(tmp_path_factory, SHAPES + DPA_TP8)[str(shape)]
        leaves = ops.leaves(graph["region"]).items()
        found.write_text(
            json.dumps({s: v for s, v in leaves if v[0]["op"] == V4 + leaf})
        )
        env = {**os.environ, "COMPASS_ARCH_DECLARED": "1", FOUND: str(found)}
        done = subprocess.run(
            [sys.executable, *ON_ARCH, "-q", "-p", "no:cacheprovider"]
            + [f"{__file__}::{request.node.name}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        return
    driverless.install(str(tmp_path), "gfx950")
    found = json.loads(pathlib.Path(os.environ[FOUND]).read_text())
    [(op, _)] = found.values()
    module, function = leaf.split(":")
    kernel = _Kernel()
    name = f"_v4_{function.removeprefix('write_v4_')}_kernel"
    monkeypatch.setattr(importlib.import_module(V4 + module), name, kernel)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})

    def call(stub, op, sig, instances, n):
        kwargs, _ = stub._copy(op, sig, instances, 0)
        ops._function(op["op"])(**kwargs)
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    runner = _Runner()
    runner.forward_vars["indices"] = torch.zeros(1 << 23, dtype=torch.int32)
    for kind in ("swa", "csa", "hca"):  # the decode indptrs ATOM passes
        runner.forward_vars[f"kv_indptr_{kind}"] = torch.zeros(9, dtype=torch.int32)
    # and its state slots and destination rows
    for name in (
        "meta_state_slot_out",
        "swa_dest_dense",
        "swa_dest_csa",
        "swa_dest_hca",
    ):
        runner.forward_vars[f"v4_{name}"] = torch.zeros(1 << 16, dtype=torch.int32)
    # and a prefill's, which its builder makes for the step
    for name in ("batch_id_per_q_token", "state_slot_out", "num_cached_tokens"):
        runner.forward_vars[name] = torch.zeros(1 << 10, dtype=torch.int32)
    for kind in ("extend", "prefix_swa", "prefix_csa", "prefix_hca"):
        for part, n in (("indptr", 1 << 10), ("indices", 1 << 20)):
            runner.forward_vars[f"kv_{part}_{kind}"] = torch.zeros(n, dtype=torch.int32)
    runner.positions = torch.zeros(1 << 14, dtype=torch.int64)
    placed = SimpleNamespace(block_size=16, batch=lambda view, block, slot: (1, slot))

    [record] = ops.Stub(runner, 10_000).point(placed, shape, context, found)

    assert "refused" not in record, record["refused"]
    # The rebuilt geometry gives the kernel the contract's envelope stride.
    [(grid, launched)] = kernel.launches
    assert grid == (op["args"]["T"],)
    rows = launched.get("HCA_ENVELOPE_ROWS", launched.get("ENVELOPE_ROWS"))
    assert rows == dict(op["args"]["geometry"]["state"])["envelope_rows"]
