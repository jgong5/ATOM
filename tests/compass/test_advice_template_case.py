# SPDX-License-Identifier: MIT
"""The case's two spaces in `scripts/compass/spaces`: MiniMax-M3.1-Flash's
budget space at c = 64 alone, 12 GPUs on 2 nodes, TTFT p90 at most 5 s, one
priced by step linear laws (``backend`` left out) and the other by the step
roofline. They differ in ``backend`` alone, since ``compass advice
--roofline`` refuses a step-roofline search whose expansion differs from the
space's in anything else; and each, its Store entries replaced by a
temporary entry a key, gives each pair of a prefill layout it keys by name
that layout's entry (the layouts of one chunk form name one path), every other
pair the entry of its prefill layout's world, at worlds 1, 2 and 4, and none
at a world it names none at.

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
from pathlib import Path

import pytest
from test_advice_space_store import entries, entry
from test_advice_template_budget import SPACES

from compass.engines.atom.kv.mooncake_store_server import PAST_LEASE_GET
from compass.tools.advice import space

STEP_LINEAR = SPACES / "minimax-m31-case-c64-mi355x-pit2.json"
STEP_ROOFLINE = SPACES / "minimax-m31-case-c64-roofline-mi355x-pit2.json"
#: The prefill layouts whose chunks their world's entry does not state, by
#: chunk form: the layouts of one form name one entry.
FORMS = [
    ["TEP1.PP2", "TP1.PP2"],
    ["TEP2.PP2", "TP2.PP2"],
    ["TEP4", "TEP4.ICP", "TP4", "TP4.ICP"],
]


def test_the_two_spaces_differ_in_backend_alone():
    linear = json.loads(STEP_LINEAR.read_text())
    roofline = json.loads(STEP_ROOFLINE.read_text())

    assert "backend" not in linear
    assert roofline.pop("backend") == "step_roofline"
    assert linear == roofline


def expanded(tmp_path, given: dict, stores: dict) -> dict:
    """The space `given`, its Store entries `stores`, expanded."""
    given["common"]["mooncake_store"] = stores
    at = tmp_path / "space.json"
    at.write_text(json.dumps(given))
    return space.expand(at)


@pytest.mark.parametrize("path", [STEP_LINEAR, STEP_ROOFLINE], ids=lambda p: p.name)
def test_each_pair_holds_its_prefill_layout_s_store_entry_else_its_world_s(
    tmp_path, path
):
    given = json.loads(path.read_text())
    named = given["common"]["mooncake_store"]
    layouts = [key for key in named if not key.isdigit()]
    forms = {}
    for key in layouts:
        forms.setdefault(named[key], []).append(key)
    assert sorted(sorted(form) for form in forms.values()) == FORMS
    stores = entries(tmp_path, [int(w) for w in named if w.isdigit()])
    assert sorted(stores) == ["1", "2", "4"]
    # The Store's writer ranks of a prefill: 1 under attention DP, else TP,
    # times PP.
    world = {
        one["name"]: (1 if one["values"]["dp_attention"] else one["values"]["tp"])
        * one["values"]["pp"]
        for one in expanded(tmp_path, given, stores)["layouts"]["prefill"]
    }
    # A temporary entry a layout key, at its layout's world.
    stores |= {key: entry(tmp_path, key, world[key]) for key in layouts}

    expansion = expanded(tmp_path, given, stores)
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
    held = {}
    for candidate in candidates:
        prefill = candidate["values"]["prefill"]
        key = prefill if prefill in layouts else world[prefill]
        held.setdefault(key, set()).add(candidate.get("mooncake_store"))
    for key, paths in held.items():
        print(f"{key}: {sorted(Path(p).name if p else 'none' for p in paths)}")
    # Each keyed layout's pairs hold its own entry, every other pair its
    # world's; no entry at world 3, or 5 to 8: those pairs name none, and
    # their start refuses.
    assert held == {key: {stores[key]} for key in layouts} | {
        int(w): {stores[w]} for w in ("1", "2", "4")
    } | {world: {None} for world in (3, 5, 6, 7, 8)}
