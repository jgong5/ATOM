# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's FP8 attention on a KV pool as large as the real's, under
`compass measure ops`.

ATOM passes the attention each ratio's pool and the layer's window ring whole
(`PagedAttentionCache.main_view`, `ring_view`), and aiter widens the kernel's
KV offsets where a plane's rows times their stride pass 4 GiB
(`kv_offsets_fit_u32`), as a real's pool of 445,661 blocks does. A point
viewed the planes at the rows the capture's small pool gave them, and timed
the narrow-offset twin where the real ran the wide one. A point now takes the
planes whole, and under `--plan` the runner's pool is as large as its records'.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import _graph, _Runner, _t
from test_bench_ops_plan import _bench, _plan, _records, bench  # noqa: F401
from test_bench_ops_ranks import _atom_runner, _AtomRunner, _dpa_config

from atom.utils import forward_context as fctx
from compass.engines.atom.bench import ops, ranks
from compass.engines.atom.capture.forward import decode
from compass.pricing.op import ir

DIM = 512
#: The rows a ratio's pool and the window ring hold here, and those the
#: capture's pool gave each.
POOL, CAPTURED = 4096, 256


def _planes(rows):
    """A plane of `rows` FP8 rows as DeepSeek-V4.1's cache allocates one, its
    data then its scales (`planes.split_source`), typed as its FP8 attention
    reads them (`fp8_attention._split`)."""
    source = torch.zeros(rows * (DIM + DIM // 32), dtype=torch.uint8)
    cut = rows * DIM
    return (
        source[:cut].view(rows, DIM).view(torch.float8_e4m3fn),
        source[cut:].view(rows, DIM // 32).view(torch.float8_e8m0fnu),
    )


def test_v41_fp8_attention_reads_each_plane_at_every_row_the_pool_holds(monkeypatch):
    """Before, each KV slot took a view at the capture's 256 rows."""
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    runner = _Runner()
    runner.kv_held = {f"{ops._PLANES}.{at}": _planes(POOL) for at in (1, "ring")}
    held = ops._held(runner, {})

    def kv(name):  # the slot as the capture's pool sized it
        t = held[name]
        return _t([CAPTURED, *t.shape[1:]], "kv", [*t.stride()], str(t.dtype))

    slots = {
        "unified_kv": f"{ops._PLANES}.1.0",
        "unified_kv_scale": f"{ops._PLANES}.1.1",
        "kv": f"{ops._PLANES}.ring.0",
        "kv_scale": f"{ops._PLANES}.ring.1",
    }
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    for attention in ops._FP8_ATTENTIONS:
        args = tuple((slot, kv(name)) for slot, name in slots.items())
        stated = (("compress_ratio", 1),)
        op = ir.Op(attention, "opaque_leaf", args, (), stated=stated)
        found = ops.leaves(_graph(op, layers=1)["region"])
        stub = ops.Stub(runner, 10_000)
        stub.point(placed, decode(2), 20, found)
        [sig] = found
        for slot, name in slots.items():
            bound, view = stub.kv[sig, slot]
            assert bound == name, (attention, slot)
            assert view.shape == held[name].shape, (attention, slot)
            assert view.data_ptr() == held[name].data_ptr()


def test_a_plan_s_measuring_processes_ask_for_its_records_pool(
    bench, tmp_path, monkeypatch  # noqa: F811  the fixture
):
    """Before, each sized its own pool, as ATOM does on the measuring device."""
    monkeypatch.delenv(ops.POOL, raising=False)
    pools = []

    def child(fn, config, todo, llc):
        pools.append(os.environ.get(ops.POOL))
        return _bench(fn, config, todo, llc)

    monkeypatch.setattr(ops, "_child", child)
    rows = [[1, 3000, True], [1, 3000, True]]
    record = _records(tmp_path / "plan", (rows, 2))
    # each DP rank's engine, as a real's record states it
    for rank, blocks in enumerate((443_755, 445_661)):
        engine = Path(record, "steps", f"dp{rank}.engine.json")
        engine.write_text(json.dumps({"num_kvcache_blocks": blocks}))
    _plan(bench, tmp_path, record)
    assert pools and set(pools) == {"445661"}


def test_the_runner_takes_the_pool_its_plan_names_within_its_room(monkeypatch):
    """Before, it allocated the 64 blocks ATOM sized on the device whatever
    `POOL` named, and allocated a pool past them too."""
    _atom_runner(monkeypatch)  # ATOM's count on this device: 64 blocks

    def built(pool):
        monkeypatch.setenv(ops.POOL, str(pool))
        config = _dpa_config(2)
        ranks.layout(config)
        config.parallel_config._managed_distributed_store = True
        return ops._runner(config, 0)

    runner = built(48)
    assert _AtomRunner.built[-1].num_kvcache_blocks == 48
    assert runner.kv_cache.numel() == 48  # the blocks `allocate_kv_cache` got
    with pytest.raises(ValueError, match="ran on 445661 KV blocks.*holds 64"):
        built(445_661)
