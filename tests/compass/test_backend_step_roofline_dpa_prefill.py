# SPDX-License-Identifier: MIT
"""The step roofline over a data-parallel MoE prefill: the group's gather of
each row in its routed-rows wire with its top-k weights and ids, and a
prefill that replays its decoder under DP attention, a middle chunk running
none of it and a finishing rank's MoE gathering its own tail.

Each is checked against a count by hand, on a machine with no kernel floor,
once memory-bound and once compute-bound. DeepSeek-V4.1-Flash, built as Cell
A v2 serves it (`-tp 4 --enable-dp-attention`, DSpark 5) on gfx950's meta
device in a process of its own, prices a prefill step that real run recorded
below its measured device time on MI355X.
"""

import dataclasses
import json
import os
import pathlib
import subprocess
import sys

import pytest
from test_backend_step_roofline_v4 import BOUND, EP_OFF, LINK, view

from compass.cost.spec import MachineSpec
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"
MI355X = TREE / "tests" / "compass" / "machines" / "mi355x-gpu40.json"
#: An MoE over a DP group of 2, every expert on each rank, its rows sent fp8.
GATHERED = Module("experts", "moe", EP_OFF, "fp4", ranks=2, wire=("fp8", "bf16"))


def _moe(modules, step, spec):
    cost = StepRooflineBackend(spec, modules).price(step)
    return {t.name: t for t in cost.terms}["roofline.moe"]


@BOUND
def test_a_dp_gather_sends_each_row_in_its_wire_with_its_top_k(spec):
    rows = 10
    step = view((3, 3, False), moe_routed_rows=rows)
    # Each row's 32 elements at a byte and its two top-k weights and ids in
    # fp32, not its 8 router logits; the bf16 output scattered back. Two
    # ranks: a rank sends half of either, over one link.
    gather = rows * (32 * 1 + 2 * 2 * 4) / 2 / LINK
    scatter = rows * 32 * 2 / 2 / LINK
    moe = _moe([GATHERED], step, spec)
    assert moe.by_bound["comm.transfer"] == pytest.approx(gather + scatter)


#: Layer 0's MoE before the decoder, layer 1's replayed on a finishing
#: request's last 4 rows.
ENCODER = dataclasses.replace(GATHERED, name="layers.0.experts", layer=0)
DECODER = dataclasses.replace(GATHERED, name="layers.1.experts", layer=1, replay=4)


@BOUND
def test_a_dp_prefill_replays_its_decoder_as_one_rank_does(spec):
    one = (RequestShape(10, 10, False),)
    middle = BatchView(one, produces_output=False, moe_routed_rows=20)
    finishing = BatchView(one, produces_output=True, moe_routed_rows=20)
    # A middle chunk runs no decoder, whatever its peers run.
    assert _moe([ENCODER, DECODER], middle, spec).seconds == pytest.approx(
        _moe([ENCODER], middle, spec).seconds
    )
    # A finishing rank's decoder MoE runs its 4-row tail, gathering it alone.
    tail = BatchView((RequestShape(4, 4, False),), moe_routed_rows=4)
    both = _moe([ENCODER, DECODER], finishing, spec).seconds
    assert both == pytest.approx(
        _moe([ENCODER], finishing, spec).seconds
        + _moe([dataclasses.replace(DECODER, replay=0)], tail, spec).seconds
    )


#: V4.1-Flash as Cell A v2 serves it, four ranks at TP 1 over one MoE group of
#: four, built on gfx950's meta device; its walk as JSON.
CELL_A = """
import dataclasses, json, sys
root = sys.argv[1]
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp8",
        "--enable-dp-attention", "--moe-backend", "standard",
        "--method", "dspark", "--num-speculative-tokens", "5"]
config, tree = _build(root + "/model", 4, args, "gfx950", root)
from compass.engines.atom.run.modules import drafter, walk
modules = walk(tree, drafter(config))
print(json.dumps([dataclasses.asdict(m) for m in modules]))
"""


def test_cell_a_v2_c128s_recorded_middle_chunk_prices_below_its_device_time(
    tmp_path,
):
    """Cell A v2 c128 real1, dp1 step 3: one 32768-token chunk of a
    55296-token prompt, sampling nothing, its MoE gathering the group's
    131072 rows, measured 703.6 ms of device time on MI355X. At its stack's
    readings the step roofline priced it at 866.7 ms, 454.5 ms of it the
    gather and scatter of all 40 MoE layers; ATOM runs only the encoder's 20
    on such a chunk."""
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    done = subprocess.run(
        [sys.executable, "-c", CELL_A, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    fields = json.loads(done.stdout.splitlines()[-1])
    modules = [
        Module(**{k: tuple(v) if isinstance(v, list) else v for k, v in m.items()})
        for m in fields
    ]
    target = [m for m in modules if m.kind == "moe" and not (m.draft or m.passes)]
    dims = target[0].dims
    experts, local, k, _, hidden, _, dp = dims[:7]
    shared = dims[9] if len(dims) > 9 else 0
    assert {(m.dims, m.wire) for m in target} == {(dims, ("fp8", "bf16"))}
    assert (experts, local, k, hidden, dp) == (384, 384, 6, 5120, 4)
    encoder = [m for m in target if not m.replay]
    assert len(target) == 40 and len(encoder) == 20

    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    step = BatchView(
        (RequestShape(32768, 55296, False),),
        produces_output=False,
        moe_routed_rows=131072,
        moe_tokens=131072,
        group_prefills=True,
    )
    cost = StepRooflineBackend(spec, modules).price(step)
    moe = {t.name: t for t in cost.terms}["roofline.moe"]
    # Each encoder layer gathers every row at a byte an element with its
    # top-k weights and ids in fp32, and scatters the bf16 output back: a
    # rank sends three quarters of either over its three links.
    link = 3 * spec.value("interconnect.intra_node.link_bandwidth_bytes_per_s")
    link *= spec.value("interconnect.intra_node.derate")
    row = hidden * 1 + 2 * (k + shared) * 4 + hidden * 2
    exchange = len(encoder) * 0.75 * 131072 * row / link
    assert moe.by_bound["comm.transfer"] == pytest.approx(exchange)
    print(
        f"\nCell A v2 c128 dp1 step 3: priced {cost.target_seconds * 1e3:.1f} ms,"
        f" exchange {exchange * 1e3:.1f} ms; measured 703.6 ms"
    )
    assert exchange < cost.target_seconds < 0.7036
