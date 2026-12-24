# SPDX-License-Identifier: MIT
"""The case's two spaces in `scripts/compass/spaces`: MiniMax-M3.1-Flash's
budget space at c = 64 alone, 12 GPUs on 2 nodes, TTFT p90 at most 5 s, one
priced by step linear laws (``backend`` left out) and the other by the step
roofline. They differ in ``backend`` alone, since ``compass advice
--roofline`` refuses a step-roofline search whose expansion differs from the
space's in anything else; and each, its Store entries replaced by temporary
entries of the same worlds, gives each pair the entry of its prefill
layout's world, at worlds 1, 2 and 4, and none at a world it names none at.

The recipe's settings, alike in both files: the Store's capacity, in each
entry ``common.mooncake_store`` names (``capacity_bytes``); chunked transfer,
``enable_chunked_transfer`` in ``common.env.PREFILL_KV_EXTRA``, and early
handoff, ``ATOM_PD_EARLY_HANDOFF`` in ``common.prefill.env``; the prefill's
``--max-num-seqs``, in ``common.prefill.args``; the window,
``workload.duration_s``; and the Store's past-lease switch,
``COMPASS_STORE_PAST_LEASE_GET`` in ``common.prefill.env``, which the prefill
engine's Store client reads.
"""

import json

import pytest
from test_advice_space_store import entries
from test_advice_template_budget import SPACES

from compass.engines.atom.kv.mooncake_store_server import PAST_LEASE_GET
from compass.tools.advice import space

STEP_LINEAR = SPACES / "minimax-m31-case-c64-mi355x-pit2.json"
STEP_ROOFLINE = SPACES / "minimax-m31-case-c64-roofline-mi355x-pit2.json"


def test_the_two_spaces_differ_in_backend_alone():
    linear = json.loads(STEP_LINEAR.read_text())
    roofline = json.loads(STEP_ROOFLINE.read_text())

    assert "backend" not in linear
    assert roofline.pop("backend") == "step_roofline"
    assert linear == roofline


@pytest.mark.parametrize("path", [STEP_LINEAR, STEP_ROOFLINE], ids=lambda p: p.name)
def test_each_pair_holds_its_prefill_world_s_store_entry(tmp_path, path):
    given = json.loads(path.read_text())
    stores = entries(tmp_path, [int(w) for w in given["common"]["mooncake_store"]])
    given["common"]["mooncake_store"] = stores
    at = tmp_path / path.name
    at.write_text(json.dumps(given))

    expansion = space.expand(at)
    laid = expansion["layouts"]
    searchable = {
        side: {(one["name"], one["mtp"]) for one in laid[side]}
        for side in space.PD_SIDES
    }
    candidates, points = space.pairs(expansion, searchable)

    assert expansion["budget"] == {"gpus": 12, "nodes": 2, "count_per_node": 8}
    assert expansion["slo"] == {"max_ttft_p90_s": 5}
    assert expansion["calibration_config"] == "m31"
    assert {point["concurrency"] for point in points} == {64}
    # Each point's prefill instance runs under the Store's past-lease switch.
    prefills = [point["instances"]["prefill"] for point in points]
    assert {one["env"].get(PAST_LEASE_GET) for one in prefills} == {"1"}
    # The Store's writer ranks of a prefill: 1 under attention DP, else TP,
    # times PP.
    world = {
        one["name"]: (1 if one["values"]["dp_attention"] else one["values"]["tp"])
        * one["values"]["pp"]
        for one in laid["prefill"]
    }
    held = {}
    for candidate in candidates:
        at_world = world[candidate["values"]["prefill"]]
        entry = candidate.get("mooncake_store")
        assert entry == stores.get(str(at_world)), candidate["name"]
        held.setdefault(at_world, set()).add(entry)
    assert sorted(stores) == ["1", "2", "4"]
    # No entry at world 8: its pairs name none, and their start refuses.
    assert held == {int(w): {e} for w, e in stores.items()} | {8: {None}}
