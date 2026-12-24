# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's DSpark window read over its FP8 pool under `compass measure
ops`: it takes its drafter's stage layers and the step's state slots as ATOM's
window read passes them, its rings, their pointers and its layers' ids the
bench cache's own, and reads its stages' ring rows at its slots, both planes
a row; a drafted capture's read binds so in `measure ops` rehearsed off the
card.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import torch
from test_bench_ops import _graph, _leaf, _Runner, _t
from test_capture_v41_draft_kv_tail import DECODE, traced  # noqa: F401  the fixture
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from atom.utils import forward_context as fctx
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import driverless

#: The window read.
READ = "atom.model_ops.attentions.deepseek_v41.planes:gather_windows"
#: The bench cache, where the read's rings, their pointers and its layers' ids are.
CACHE = "attn_metadata_builder.cache"


def _read(runner, source):
    """`runner` over V4.1's FP8 pool of 3 layers, a ring of 5 rows of 33 bytes
    a layer, and the leaves of a window read of 2 stages' rings at 2 state
    slots, each layer's source captured `source` bytes long."""
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    geometry = V41PoolGeometry(
        3, ((0, 1),), 32, 4, 32, 32, kv_dtype="fp8", speculative_tokens=1
    )
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.model.append(torch.nn.Module())
    runner.model[-1].spec = LayerAttentionSpec(0, 0, AttentionMode.FULL)
    sources = tuple(_t([source], "kv", dtype="torch.uint8") for _ in range(3))
    args = ("sources", sources), ("ptrs", _t([3, 2], "kv", dtype="torch.int64"))
    args += (("layer_ids", _t([3], "kv", dtype="torch.int64")),)
    args += (("layers", _t([2, 1, 1], "activation", dtype="torch.int64")),)
    args += ("slots", _t([2], "metadata", dtype="torch.int32")), ("ring", 5)
    leaf = _leaf(READ, *args, ("dim", 32))
    return geometry, ops.leaves(_graph(leaf, layers=1)["region"])


#: The test again in a process that declares gfx1250 before aiter loads, as
#: Compass's runs declare theirs (`on_arch`): upstream's blockscale
#: quantization reads aiter's fp8 dtype at import, uint8 with no device.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx1250", "-m", "pytest")


def test_the_drafter_s_window_read_takes_its_stage_layers_rows_at_the_step_s_slots(
    monkeypatch, request, tmp_path
):
    # the drafter's stages read layers 2 and 1, a decode's 2 rows in state
    # slots 3 and 1 of 4: 20 ring rows, as the cache's own read reads them
    if "COMPASS_ARCH_DECLARED" not in os.environ:
        # V4.1's cache imports aiter, which needs an arch declared: once per
        # process, so in a process of its own.
        done = subprocess.run(
            [sys.executable, *ON_ARCH, "-q", "-p", "no:cacheprovider"]
            + [f"{__file__}::{request.node.name}"],
            env={**os.environ, "COMPASS_ARCH_DECLARED": "1"},
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        return
    driverless.install(str(tmp_path), "gfx1250")
    from atom.model_ops.attentions.deepseek_v41 import cache as v41

    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner, slots = _Runner(), torch.tensor([3, 1], dtype=torch.int32)
    stages = torch.tensor([2, 1])
    geometry, found = _read(runner, 1)
    cache = v41.PagedAttentionCache(geometry, 2, 4, "cpu")
    prepare = runner.prepare_model
    runner.drafter = SimpleNamespace(model=torch.nn.Module())
    runner.drafter.model._context_layer_ids = lambda device: stages

    def prepare_model(batch):
        out = prepare(batch)
        md = fctx._forward_context.attn_metadata
        vars(md).update(cache=cache, state_slot_out=slots)
        return out

    runner.prepare_model, stub = prepare_model, ops.Stub(runner, 10_000)
    stub.leaves = found
    stub._prepare((0, 0))
    # what the cache's own read passes its gather, and the rows it reads
    passed, gather = {}, v41.gather_windows

    def spy(*args):
        passed.update(zip(("sources", "ptrs", "layer_ids", "layers", "slots"), args))
        return gather(*args)

    monkeypatch.setattr(v41, "gather_windows", spy)
    read = cache.read_windows(stages, slots)
    rows, dim = read.shape[:-1].numel(), read.shape[-1]

    [(sig, (op, instances))] = found.items()
    [(_, bound)] = stub.placed
    assert {p: name for (s, p), (name, _) in bound.items() if s == sig} == {
        "layers": "read_windows.layers",
        "slots": "read_windows.slots",
    }
    for path in ("layers", "slots"):
        assert torch.equal(bound[sig, path][1], passed[path]), path
    assert bound[sig, "layers"][1].flatten().tolist() == [2, 1]
    assert bound[sig, "slots"][1].tolist() == [3, 1]
    # its rings, a source a layer, their pointers and its layers' ids: the
    # cache's own, by name, as `point` binds a KV argument
    own = {f"sources.{i}": s for i, s in enumerate(passed["sources"])}
    own |= {p: passed[p] for p in ("ptrs", "layer_ids")}
    held = ops._bound(CACHE, cache, set(), torch.device("cpu"))
    for path, spec in ops._specs(op["args"]):
        if spec["role"] == "kv":
            name, view = ops._kv(spec, path, ops._named(op, path, spec, held) or held)
            assert name == f"{CACHE}.window_{path}"
            assert view.data_ptr() == own[path].data_ptr(), path
    # each row the read reads on both planes: its FP8 values and their scale
    plan = stub._plan(op, instances, {}, 2, 2, None, sig, True)
    assert rows == 20 and plan[3] == [0, rows * (dim + dim // 32)]


def test_the_drafter_s_window_read_reads_its_stages_ring_rows_at_its_slots():
    # 2 stages' rings of 5 rows of 33 bytes at 2 state slots, read through its
    # pointers, from sources captured 999 bytes long, on 2 blocks
    runner = _Runner()
    _, found = _read(runner, 999)
    [(sig, (op, instances))] = found.items()
    plan = ops.Stub(runner, 10_000)._plan(op, instances, {}, 2, 2, None, sig, True)
    assert plan[3] == [0, 2 * 2 * 5 * 33]


def test_measure_ops_binds_a_drafted_decode_s_window_read_by_name(
    traced,  # noqa: F811
):
    """`measure ops` rehearsed off the card on a drafted decode's leaves
    binds the window read's stage layers and slots as ATOM's read passes
    them, and its rings, their pointers and its layers' ids to the bench
    cache's own, each source its own layer's; the leaf reaches its launch."""
    _, got = traced
    [read] = [r for r in got if r["op"] == READ and r["shape"] == DECODE]

    bound = read["bound"]
    sources = [p for p in bound if p.startswith("sources.")]
    assert sources and {p: bound[p] for p in sources} == {
        p: f"{CACHE}.window_{p}" for p in sources
    }
    assert {p: bound.get(p) for p in ("layers", "slots", "ptrs", "layer_ids")} == {
        "layers": "read_windows.layers",
        "slots": "read_windows.slots",
        "ptrs": f"{CACHE}.window_ptrs",
        "layer_ids": f"{CACHE}.window_layer_ids",
    }
    assert read["identity"]["slots"] == "cache.current_step.slots+0"
    assert read["verdict"] == "reaches launch", read["why"]
