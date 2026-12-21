# SPDX-License-Identifier: MIT
"""The committed sized spaces, expanded: each one `pd` candidate, its shape
pair as ATOM's parser reads each side's arguments, one point at its
concurrency with no counts, and no SLO but the sized default; and the refusal
space, whose prefill side the step roofline cannot price, refused by the
check before any start."""

import json
import os
import shlex
from pathlib import Path

import pytest
from test_advice_check import starts, stubbed  # noqa: F401  the fixture

from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser
from compass.engines.atom.advice import check
from compass.tools.advice.space import expand

SPACES = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "spaces"
#: A side's layout, as ATOM's parser reads its arguments.
LAYOUT = ("tensor_parallel_size", "pipeline_parallel_size")
LAYOUT += ("enable_dp_attention", "enable_expert_parallel")
REFUSED = "minimax-m3-sized-no-step-price-mi355x.json"
#: Each sized space: its candidate, its prefill and decode layouts, and its
#: concurrency.
SIZED = {
    "glm-5.3-flash-sized-c128-mi355x-pit2.json": (
        "p_tp4_d_tp4",
        ((4, 1, False, False), (4, 1, False, False)),
        128,
    ),
    "minimax-m3.1-flash-sized-c128-mi355x-pit2.json": (
        "p_pp4_d_tp4_cp",
        ((1, 4, False, False), (4, 1, False, False)),
        128,
    ),
    "kimi-k3-sized-c128-mi355x-pit2.json": (
        "p_tp8_dcp8_d_tp8_dcp8",
        ((8, 1, False, False), (8, 1, False, False)),
        128,
    ),
    REFUSED: ("p_dep4_d_dpa4", ((4, 1, True, True), (4, 1, True, False)), 128),
}
#: The line `compass run --check` prints for the refusal space's prefill side.
LEFT = (
    "the step roofline refuses each step it is asked for, leaving these modules "
    "unclassified: FusedMoE at language_model.model.layers.3.block_sparse_moe.experts"
)


def layout(args: list) -> tuple:
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))
    read = parser.parse_known_args(args)[0]
    return tuple(getattr(read, field) for field in LAYOUT)


@pytest.mark.parametrize("name", SIZED)
def test_each_sized_space_is_one_pd_shape_pair_at_its_concurrency_with_no_slo(name):
    candidate, layouts, concurrency = SIZED[name]

    expansion = expand(SPACES / name)

    (one,) = expansion["candidates"]
    sides = [layout(one["instances"][side]["args"]) for side in ("prefill", "decode")]
    assert (one["name"], one["deployment"], tuple(sides)) == (candidate, "pd", layouts)
    assert [(p["name"], p["counts"]) for p in expansion["points"]] == [
        (f"{candidate}-c{concurrency}", None)
    ]
    assert (expansion["slo"], expansion["backend"]) == (
        {"max_ttft_p90_s": 5},
        "step_roofline",
    )


def test_kimi_k3_s_space_starts_each_side_at_dcp8_with_its_lmcache_offload_entry():
    (one,) = expand(SPACES / "kimi-k3-sized-c128-mi355x-pit2.json")["candidates"]

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))
    sides = [one["instances"][side]["args"] for side in ("prefill", "decode")]
    dcp = [parser.parse_known_args(a)[0].decode_context_parallel_size for a in sides]
    assert dcp == [8, 8]
    assert one["lmcache_offload"] == (
        "/share_nfs/xingjche/roof4/kimi/lmcache_offload_k3cellA_c128fit.json"
    )


def test_the_refusal_space_is_refused_naming_its_prefill_side_before_any_start(
    tmp_path, stubbed  # noqa: F811
):
    if not (model := os.environ.get("ATOM_COMPASS_M3_MODEL")):
        pytest.skip("the refusal space's model is ATOM_COMPASS_M3_MODEL's")
    given = json.loads((SPACES / REFUSED).read_text())
    given |= {"model": model, "store": str(tmp_path / "store")}
    (tmp_path / "space.json").write_text(json.dumps(given))
    expansion, out = expand(tmp_path / "space.json"), tmp_path / "out"
    out.mkdir()

    found = check.states(expansion, check.check(expansion, out), out)

    (one,) = expansion["candidates"]
    args = shlex.join(one["instances"]["prefill"]["args"])
    assert found[one["name"]]["state"] == "refused"
    assert found[one["name"]]["why"] == [f"prefill side {args}: no step price: {LEFT}"]
    assert starts(tmp_path) == []
