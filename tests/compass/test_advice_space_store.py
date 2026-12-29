# SPDX-License-Identifier: MIT
"""A budget space's Mooncake Store entry a prefill world or layout
(`space.expand`, `space.pairs`): each pair holds the entry of its prefill
layout, else of its world, or none where the space names neither; a key its
entry's ``world`` is not, a key naming no generated prefill layout, a
relative path, and the object outside a budget space are refused by name.

The space is the case's, MiniMax-M3.1-Flash's 12-GPU budget space in
`scripts/compass/spaces`, on the suite's platform (`budget_space`), its
entries temporary files at worlds 1, 2 and 4 and at prefill layouts."""

import json

import pytest
from test_advice_check_layouts import budget_space
from test_advice_mooncake_store import a_space, expand
from test_advice_template_budget import SPACES

from compass.tools.advice import space

CASE = json.loads((SPACES / "minimax-m31-budget-mi355x-pit2.json").read_text())
#: Prefill layouts of the case, each with its Store world as ATOM's Store
#: check counts its writer ranks: 1 under attention DP, else TP, times PP.
WORLDS = {
    "DEP2": 1,
    "TP2": 2,
    "TP1.PP2": 2,
    "DP4.PP2": 2,
    "TEP2.PCP2": 2,
    "TP1.PP4": 4,
    "TP4": 4,
    "TP4.DCP2.ICP": 4,
    "DEP2.PP4": 4,
    "TP8": 8,
}


def entries(tmp_path, worlds) -> dict:
    """An entry file stating each of `worlds`, by its world."""
    held = {}
    for world in worlds:
        path = tmp_path / f"store-w{world}.json"
        path.write_text(json.dumps({"world": world}))
        held[str(world)] = str(path)
    return held


def entry(tmp_path, layout: str, world: int) -> str:
    """An entry file stating `world`, for prefill layout `layout`."""
    path = tmp_path / f"store-{layout}.json"
    path.write_text(json.dumps({"world": world}))
    return str(path)


def case(tmp_path, store, *rules) -> dict:
    """The case's budget space, its ``common.mooncake_store`` `store` and
    `rules` after its ``layouts`` rules, expanded."""
    common = CASE["common"] | {"mooncake_store": store}
    held = [*CASE["layouts"], *rules]
    budget_space(tmp_path, budget=CASE["budget"], common=common, layouts=held)
    return space.expand(tmp_path / "space.json")


def paired(expansion: dict, prefills=WORLDS) -> dict:
    """The pairs of each prefill layout of `prefills` with decode TP4, by
    their prefill's name."""
    searchable = {
        "prefill": {(name, True) for name in prefills},
        "decode": {("TP4", True)},
    }
    candidates, _ = space.pairs(expansion, searchable)
    return {c["values"]["prefill"]: c for c in candidates}


def test_each_pair_holds_its_prefill_world_s_entry_and_none_where_none_is_named(
    tmp_path,
):
    stores = entries(tmp_path, (1, 2, 4))

    held = paired(case(tmp_path, stores))

    assert sorted(held) == sorted(WORLDS)
    for prefill, world in WORLDS.items():
        entry = held[prefill].get("mooncake_store")
        print(f"{held[prefill]['name']}: world {world}, {entry}")
        assert entry == stores.get(str(world)), prefill
    # No entry at world 8: the pair names none, and its start refuses.
    assert "mooncake_store" not in held["TP8"]


def test_each_pair_holds_its_prefill_layout_s_entry_else_its_world_s_else_none(
    tmp_path,
):
    named = {"TP1.PP2": entry(tmp_path, "TP1.PP2", 2), "TP4": entry(tmp_path, "TP4", 4)}
    stores = entries(tmp_path, (1, 2, 4)) | named

    held = paired(case(tmp_path, stores))

    for prefill, world in WORLDS.items():
        given = held[prefill].get("mooncake_store")
        print(f"{held[prefill]['name']}: world {world}, {given}")
        assert given == named.get(prefill, stores.get(str(world))), prefill
    # Beside TP1.PP2 and TP4, their worlds' other layouts hold the world's.
    assert held["TP2"]["mooncake_store"] == stores["2"]
    assert held["TP1.PP4"]["mooncake_store"] == stores["4"]
    assert "mooncake_store" not in held["TP8"]


def test_a_pipeline_of_3_stages_takes_its_rule_s_layer_split_and_its_world_s_entry(
    tmp_path,
):
    stores = entries(tmp_path, (3, 4))
    # The case's own rule splits 4 stages.
    three, four = (
        {"VLLM_PP_LAYER_PARTITION": split} for split in ("20,21,19", "16,16,16,12")
    )
    rule = {"when": {"side": "prefill", "pp": 3}, "env": three}

    held = paired(case(tmp_path, stores, rule), ("TP1.PP3", "DEP2.PP3", "TP1.PP4"))

    for prefill, world, given in (
        ("TP1.PP3", "3", three),
        ("DEP2.PP3", "3", three),
        ("TP1.PP4", "4", four),
    ):
        assert held[prefill]["mooncake_store"] == stores[world], prefill
        env = held[prefill]["instances"]["prefill"]["env"]
        assert {k: v for k, v in env.items() if k in three} == given, prefill


def test_a_layout_key_its_entry_s_world_is_not_is_refused_by_name(tmp_path):
    wrong = entry(tmp_path, "TP4", 2)

    with pytest.raises(ValueError) as refused:
        case(tmp_path, {"TP4": wrong})

    assert (
        f"common.mooncake_store.TP4: {wrong} is an entry of world 2, not 4, TP4's "
        "Store world"
    ) in str(refused.value)


@pytest.mark.parametrize("key", ["TP4.PP4", "TP4.PP1"], ids=["over-a-node", "unnamed"])
def test_a_key_naming_no_generated_prefill_layout_is_refused_by_name(tmp_path, key):
    with pytest.raises(ValueError) as refused:
        case(tmp_path, {key: entry(tmp_path, key, 4)})

    assert (
        f"common.mooncake_store: {key!r} takes a prefill world, from 1, or a prefill "
        "layout's name within the budget"
    ) in str(refused.value)


def test_one_path_is_every_pair_s_entry_as_before(tmp_path):
    (one,) = entries(tmp_path, (4,)).values()

    held = paired(case(tmp_path, one))

    assert {c["mooncake_store"] for c in held.values()} == {one}


def test_a_key_its_entry_s_world_is_not_is_refused_by_name(tmp_path):
    stores = entries(tmp_path, (1, 4))

    with pytest.raises(ValueError) as refused:
        case(tmp_path, {"1": stores["1"], "2": stores["4"]})

    assert f"common.mooncake_store.2: {stores['4']} is an entry of world 4, not 2" in (
        str(refused.value)
    )


@pytest.mark.parametrize(
    "store, named",
    [
        (
            {"2": "store-w2.json"},
            "common.mooncake_store.2 takes its entry file's absolute path",
        ),
        ({"02": "/a.json"}, "common.mooncake_store: '02' takes a prefill world"),
        ({}, "common.mooncake_store names no prefill world's entry"),
    ],
    ids=["relative", "not-a-world", "none"],
)
def test_a_malformed_entry_a_world_is_refused_by_name(tmp_path, store, named):
    with pytest.raises(ValueError) as refused:
        case(tmp_path, store)

    assert named in str(refused.value)


def test_an_entry_a_world_outside_a_budget_space_is_refused_by_name(tmp_path):
    given = a_space(entries(tmp_path, (4,)))

    with pytest.raises(ValueError) as refused:
        expand(tmp_path, given)

    assert (
        "dimensions.kv.on.mooncake_store takes its entry file's absolute path: only "
        "a budget space's common takes an entry a prefill world"
    ) in str(refused.value)
