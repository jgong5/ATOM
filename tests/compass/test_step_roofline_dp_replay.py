# SPDX-License-Identifier: MIT
"""The step roofline's decoder replay under data-parallel attention: a rank
that finishes a prompt runs the decoder on its tail, its MoE gathering those
rows; one that finishes none, a dummy forward or not, runs it on a tail of
padding beside a peer that finishes one or decodes, and else none of it.
Checked by hand on a two-rank group at EP2 over MoRI, and on
DeepSeek-V4.1-Flash at DEP2 over MoRI on MI355X, priced at the committed
readings, below a step its real record measured.
"""

import json
import os
import pathlib
import subprocess
import sys
from math import comb

import pytest
from test_backend_step_roofline_v4 import BOUND, EP2, LINK, _module, _price
from test_backend_step_roofline_v41 import CONFIG

from compass.cost.work import Module, Work, activated_experts, gemm, max_rank_load
from compass.pricing import BatchView, RequestShape

TREE = pathlib.Path(__file__).resolve().parents[2]
#: Layer 0 before the decoder; layer 1 replayed on its last 4 rows, its
#: routed experts at EP2 over two data-parallel ranks, sent at fp4 and back
#: at fp8; layer 2 on the last row.
LAYERS = [
    Module("layers.0.proj", "gemm", (8, 8), layer=0),
    Module("layers.1.proj", "gemm", (8, 16), layer=1, replay=4),
    Module(
        "layers.1.experts",
        "moe",
        EP2,
        "fp4",
        ranks=2,
        act="fp8",
        wire=("fp4", "fp8"),
        layer=1,
        replay=4,
    ),
    Module("layers.2.proj", "gemm", (8, 32), layer=2, replay=1),
]


def _dp_prefill(output: bool) -> BatchView:
    # This rank's 10-token prefill, the group's gather carrying 20 rows.
    rows = (RequestShape(10, 10, False),)
    return BatchView(rows, moe_routed_rows=20, moe_tokens=20, produces_output=output)


@BOUND
def test_a_dp_rank_replays_its_decoder_on_its_finishing_tail(spec):
    # The tail's 4 rows through layer 1, its experts gathering those 4: the
    # busiest rank's share, half the experts read, each token sent once to
    # each rank holding one of its two experts.
    load = max_rank_load(4, 2, 8, 2)
    hit = activated_experts(8, 2, 4)
    row = 32 * (0.5 + 2) + 16
    experts = Work({"fp8": 2 * load * (64 + 32) * 32}, hit / 2 * 1632 + load / 2 * row)
    sent = 4 * 32 * 2 * (1 - comb(4, 2) / comb(8, 2))
    exchange = 2e-6 + sent * 0.5 / 2 / LINK + 2e-6 + sent / 2 / LINK
    gemms = (
        _module(gemm(10, 8, 8), spec)
        + _module(gemm(4, 8, 16), spec)
        + _module(gemm(1, 8, 32), spec)
    )

    assert _price(LAYERS, _dp_prefill(output=True), spec) == pytest.approx(
        {"roofline.gemm": gemms, "roofline.moe": _module(experts, spec) + exchange}
    )


@BOUND
def test_a_dp_rank_that_finishes_no_prompt_runs_no_decoder(spec):
    # A middle chunk stops at the encoder, a peer's gather notwithstanding.
    assert _price(LAYERS, _dp_prefill(output=False), spec) == {
        "roofline.gemm": _module(gemm(10, 8, 8), spec)
    }


def _dp_dummy(finishing: bool) -> BatchView:
    # A dummy forward's one row beside a peer's 10-token prefill, which
    # finishes its prompt or not.
    return BatchView(
        (RequestShape(1, 1, False),),
        moe_routed_rows=10,
        moe_tokens=10,
        produces_output=True,  # as ATOM's worker states a dummy's
        dp_dummy=True,
        empty_dummies=True,
        group_prefills=True,
        group_tail=finishing,
    )


@BOUND
def test_a_dp_dummy_replays_its_decoder_on_padding_beside_a_finishing_peer(spec):
    # ATOM runs the decoder on every rank of the group, to join its
    # collectives: the dummy's own tail is 4 rows of padding through layer 1
    # and 1 through layer 2. Padding routes to no expert, so the dummy sends
    # and gets back nothing, each hop its latency alone, and its experts take
    # the peer's one real row at least: 2 of the 8 experts, one a rank, and the
    # busier rank's share of the row's two routes.
    load = max_rank_load(1, 2, 8, 2)
    row = 32 * (0.5 + 2) + 16
    experts = Work({"fp8": 2 * load * (64 + 32) * 32}, 1632 + load / 2 * row)
    gemms = (
        _module(gemm(1, 8, 8), spec)
        + _module(gemm(4, 8, 16), spec)
        + _module(gemm(1, 8, 32), spec)
    )

    assert _price(LAYERS, _dp_dummy(finishing=True), spec) == pytest.approx(
        {"roofline.gemm": gemms, "roofline.moe": _module(experts, spec) + 2e-6 + 2e-6}
    )


@BOUND
def test_a_dp_dummy_whose_peer_finishes_no_prompt_runs_no_decoder(spec):
    assert _price(LAYERS, _dp_dummy(finishing=False), spec) == {
        "roofline.gemm": _module(gemm(1, 8, 8), spec)
    }


#: dp0 step 231010 of int1p1d_c307_r4's prefill record (1P1D c=307, pit2
#: MI355X, 2026-11-30, ATOM 5c40f2c86): each rank's one 32768-token chunk
#: finishing no prompt, the gather 65536 rows, its target 650.934937 ms
#: (`d_target_ns`).
RECORDED_S = 0.650934937
#: V4.1-Flash as that record served it (`-tp 2 --enable-dp-attention
#: --enable-expert-parallel --all2all-backend high-throughput`: two ranks at
#: TP 1, EP2 over MoRI), built on gfx950's meta device and priced at MI355X's
#: committed readings, its step's terms by bound as JSON.
DEP2 = """
import json, sys
root = sys.argv[1]
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp8",
        "--enable-dp-attention", "--enable-expert-parallel",
        "--all2all-backend", "high-throughput"]
config, tree = _build(root + "/model", 2, args, "gfx950", root)
from compass.cost.artifacts import ArtifactStore
from compass.cost.spec.fit_device import compose
from compass.engines.atom.run.modules import walk
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import StepRooflineBackend
spec = compose("mi355x", ArtifactStore(root + "/store"), "disabled")
step = BatchView((RequestShape(32768, 32768, False),), moe_routed_rows=65536,
                 moe_tokens=65536, produces_output=False, group_prefills=True)
cost = StepRooflineBackend(spec, walk(tree)).price(step)
moe = [m.dims[:8] for m in walk(tree) if m.kind == "moe"]
print(json.dumps({"dp": config.parallel_config.data_parallel_size, "moe": moe,
                  "terms": {t.name: [t.seconds, t.by_bound] for t in cost.terms}}))
"""


def test_a_v41_flash_dep2_middle_chunk_prices_below_its_recorded_step(tmp_path):
    """A named result: V4.1-Flash at DEP2 over MoRI on MI355X, a 32768-token
    chunk on each rank that finishes no prompt. ATOM runs the encoder and
    layer 20's compression alone, and the step roofline priced its decoder's
    layers on every row as well, 1.10 times the recorded step; priced as ATOM
    runs it, its MoRI exchange at the probed link rate, it is below."""
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    (tmp_path / "store").mkdir()
    done = subprocess.run(
        [sys.executable, "-c", DEP2, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    built = json.loads(done.stdout.splitlines()[-1])
    terms = built["terms"]
    # 384 experts, 192 a rank, top 6, over two ranks of TP 1 attention.
    assert built["dp"] == 2
    assert {tuple(d) for d in built["moe"]} == {(384, 192, 6, 2304, 5120, 2, 2, 0)}
    # The exchange is priced, at the link rate.
    assert terms["roofline.moe"][1]["comm.transfer"] > 0
    assert sum(seconds for seconds, _ in terms.values()) < RECORDED_S
