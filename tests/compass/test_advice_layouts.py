# SPDX-License-Identifier: MIT
"""A budget space's layouts: each side's generated within one node and the
budget less one, in ATOM's own words; their names; the rules setting the
recipe's words by layout; the placement of a deployment on the budget's
nodes; and what a budget space refuses by name."""

import json

import pytest

from compass.tools.advice import layouts, space
from compass.tools.advice.layouts import Layout

#: The device whose datasheet the spaces name: eight GPUs a node.
DEVICE = "mi355x"


def _layout(side="decode", tp=1, pp=1, pcp=1, dcp=1, **flags) -> Layout:
    given = {"dp_attention": False, "ep": False, "indexer_cp": False, "mtp": False}
    given |= flags
    return Layout(
        side,
        tp,
        given["dp_attention"],
        given["ep"],
        pp,
        pcp,
        dcp,
        *[given[k] for k in ("indexer_cp", "mtp")],
    )


def budgeted(tmp_path, **fields) -> dict:
    """The expansion of a budget space with `fields` over its defaults."""
    given = {
        "model": "/m",
        "machine": {"device": DEVICE, "ptl": "disabled"},
        "store": "/s",
        "workload": {"traces": "/t.jsonl", "select": "agentx", "concurrency": [8]},
        "budget": {"gpus": 3, "nodes": 1},
        "common": {"basis": "a recipe", "args": {"--max-num-seqs": 64}},
    } | fields
    (tmp_path / "space.json").write_text(json.dumps(given))
    return space.expand(tmp_path / "space.json")


def test_a_decode_side_takes_every_width_combination_up_to_its_gpus():
    names = [one.name for one in layouts.generate("decode", 2, speculative=False)]

    kinds, icp = layouts.KINDS.values(), ("", ".ICP")
    assert names == [
        f"{kind}1{pp}{i}" for kind in kinds for pp in ("", ".PP2") for i in icp
    ] + [f"{kind}2{dcp}{i}" for kind in kinds for dcp in ("", ".DCP2") for i in icp]


@pytest.mark.parametrize("speculative", [True, False])
def test_each_layout_once_tp_and_pcp_1_2_4_or_8_pp_1_to_8_with_the_recipe_s_mtp(
    speculative,
):
    held = layouts.generate("prefill", 8, speculative)

    for field in ("tp", "pcp", "dcp"):
        assert {getattr(one, field) for one in held} == {1, 2, 4, 8}, field
    assert {one.pp for one in held} == set(range(1, 9))
    assert all(one.gpus <= 8 and one.tp % one.dcp == 0 for one in held)
    assert len({one.name for one in held}) == len(held)
    assert {one.mtp for one in held} == {speculative}
    assert {one.pcp for one in layouts.generate("decode", 8, speculative)} == {1}
    # Within 7 GPUs, no width of 8, and none but PP's between.
    seven = layouts.generate("decode", 7, speculative)
    assert {one.tp for one in seven} == {1, 2, 4}
    assert {(one.tp, one.pp) for one in seven if one.gpus in (3, 5, 6, 7)} == {
        (1, 3),
        (1, 5),
        (1, 6),
        (2, 3),
        (1, 7),
    }


def test_a_layout_is_named_by_its_widths_and_a_pair_by_its_sides():
    assert _layout(tp=4, dp_attention=True, ep=True).name == "DEP4"
    assert _layout(tp=8).name == "TP8"
    assert _layout(tp=2, dp_attention=True).name == "DP2"
    assert _layout(tp=2, ep=True).name == "TEP2"
    assert _layout("prefill", tp=1, pp=4).name == "TP1.PP4"
    assert _layout("prefill", tp=2, pp=2, pcp=2, dcp=2).name == "TP2.PP2.PCP2.DCP2"
    assert _layout(tp=4, indexer_cp=True).name == "TP4.ICP"
    p, d = _layout("prefill", tp=1, pp=4, mtp=True), _layout(tp=4, mtp=True)
    assert layouts.pair(p, d, speculative=True) == "TP1.PP4-TP4-mtp"
    off = p._replace(mtp=False), d._replace(mtp=False)
    assert layouts.pair(*off, speculative=True) == "TP1.PP4-TP4-nomtp"
    assert layouts.pair(*off, speculative=False) == "TP1.PP4-TP4"


def test_a_layout_s_words_are_atom_s_each_off_its_default_but_tp():
    assert _layout(tp=1).args == {"--tensor-parallel-size": 1}
    assert _layout(
        "prefill", 2, pp=2, pcp=2, dcp=2, dp_attention=True, ep=True
    ).args == {
        "--tensor-parallel-size": 2,
        "--enable-dp-attention": True,
        "--enable-expert-parallel": True,
        "--pipeline-parallel-size": 2,
        "--prefill-context-parallel-size": 2,
        "--decode-context-parallel-size": 2,
    }
    assert _layout(tp=4, indexer_cp=True).env == {"ATOM_M3_INDEXER_CP": "1"}
    assert _layout(tp=4).env == {}


@pytest.mark.parametrize(
    "deployment, gpus, placed",
    [
        # TP6 + TP6 + TP4: 16 GPUs by count, not two nodes of 8.
        ((6, 2, 4, 1), 16, None),
        # P DEP4 + D DEP8 on two nodes.
        ((4, 1, 8, 1), 12, [["D"], ["P"]]),
        # TP6 + TP6 within 12 GPUs, one a node.
        ((6, 1, 6, 1), 12, [["P"], ["D"]]),
        # Within the nodes but past the budget's GPUs.
        ((4, 2, 4, 1), 11, None),
        # Widest first: the decode's 4 and a prefill's 2 share a node.
        ((2, 4, 4, 1), 12, [["D", "P", "P"], ["P", "P"]]),
    ],
)
def test_a_deployment_is_placed_widest_first_each_instance_within_a_node(
    deployment, gpus, placed
):
    prefill, x, decode, y = deployment
    assert layouts.place(prefill, x, decode, y, 2, 8, gpus) == placed


def test_placement_backtracks_where_widest_first_on_the_first_free_node_fails():
    # Two P3 and four D2 on two nodes of 7: first fit puts both P3 on node 0
    # and leaves a D2 over; the search places one P3 and two D2 on each.
    assert layouts.place(3, 2, 2, 4, 2, 7, 14) == [["P", "D", "D"], ["P", "D", "D"]]
    assert layouts.place(3, 2, 2, 5, 2, 7, 16) is None


def test_a_placement_that_fits_by_count_alone_is_refused_without_retrying_dead_ends():
    # 64 of 64 GPUs, but a D5 and a P2 leave a GPU of their node over. Each dead
    # end tried again would take minutes.
    assert layouts.place(2, 27, 5, 2, 8, 8, 64) is None
    assert layouts.place(2, 19, 5, 5, 8, 8, 64) is None
    assert layouts.place(2, 17, 5, 5, 8, 8, 64) == [["D", "P"]] * 5 + [["P"] * 4] * 3


def test_a_rule_names_its_side_and_the_values_it_matches():
    when = {"side": "decode", "tp": 8, "dp_attention": False}
    assert layouts.matches(when, _layout(tp=8))
    assert not layouts.matches(when, _layout(tp=8, dp_attention=True))
    assert not layouts.matches(when, _layout("prefill", tp=8))


def test_a_budget_space_expands_each_side_s_layouts_and_no_candidate(tmp_path):
    rules = [
        {"when": {"side": "decode", "tp": 2}, "args": {"--max-num-seqs": 32}},
        {"when": {"side": "prefill", "mtp": True}, "args": {"--method": "dspark"}},
        {"when": {"side": "decode", "mtp": True}, "args": {"--method": "dspark"}},
        {"when": {"side": "decode", "indexer_cp": True}, "env": {"X": "1"}},
    ]
    expansion = budgeted(tmp_path, layouts=rules)

    assert expansion["candidates"] == [] and expansion["points"] == []
    assert expansion["budget"] == {"gpus": 3, "nodes": 1, "count_per_node": 8}
    assert expansion["slo"] == {"max_ttft_p90_s": 5}
    assert expansion["speculative"] is True
    assert expansion["rule"] == layouts.ACROSS.format(2, 3)
    assert {o["mtp"] for o in expansion["layouts"]["decode"]} == {True}
    named = {o["name"]: o for o in expansion["layouts"]["decode"]}
    tp2 = named["TP2.ICP"]["instance"]
    # common's words, then each rule's over them, then the layout's own.
    assert tp2["args"] == [
        "--model",
        "/m",
        "--max-num-seqs",
        "32",
        "--method",
        "dspark",
        "--tensor-parallel-size",
        "2",
    ]
    assert tp2["env"] == {"X": "1", "ATOM_M3_INDEXER_CP": "1"}
    assert named["TP1"]["instance"]["args"] == [
        "--model",
        "/m",
        "--max-num-seqs",
        "64",
        "--method",
        "dspark",
        "--tensor-parallel-size",
        "1",
    ]
    assert max(o["gpus"] for o in expansion["layouts"]["prefill"]) == 2
    assert expansion["pd"]["basis"] == "a recipe"


def test_a_budget_s_pairs_are_pd_candidates_their_1p1d_within_the_budget(tmp_path):
    rules = [
        {"when": {"side": s, "mtp": True}, "args": {"--x": 1}} for s in space.PD_SIDES
    ]
    expansion = budgeted(tmp_path, layouts=rules, budget={"gpus": 3, "nodes": 2})
    searchable = {
        "prefill": {("TP1", True), ("TP2", True)},
        "decode": {("TP1", True), ("TP2", True)},
    }

    candidates, points = space.pairs(expansion, searchable)

    # TP2 + TP2 passes 3 GPUs.
    assert [c["name"] for c in candidates] == [
        "TP1-TP1-mtp",
        "TP1-TP2-mtp",
        "TP2-TP1-mtp",
    ]
    one = candidates[1]
    assert one["deployment"] == "pd" and one["values"] == {
        "prefill": "TP1",
        "decode": "TP2",
    }
    assert one["instances"]["decode"]["args"][-2:] == ["--tensor-parallel-size", "2"]
    assert [p["name"] for p in points][:2] == ["TP1-TP1-mtp-c8", "TP1-TP2-mtp-c8"]
    assert all(p["counts"] is None for p in points)


@pytest.mark.parametrize(
    "fields, refused",
    [
        ({"dimensions": {"a": {"b": {}}}}, "dimensions in a budget space"),
        ({"exclude": []}, "exclude in a budget space"),
        (
            {"common": {"basis": "r", "deployment": "pd"}},
            "common.deployment in a budget space",
        ),
        (
            {"common": {"basis": "r", "decode": {"per_concurrency": {"--x": 1}}}},
            "common.decode.per_concurrency in a budget space",
        ),
        ({"common": {"basis": "r", "topology": "t.json"}}, "common.topology in"),
        (
            {"workload": {"traces": "/t", "select": "0-9", "concurrency": [8]}},
            "workload.select is 0-9",
        ),
        ({"budget": {"gpus": 17, "nodes": 2}}, "17 GPUs on 2 nodes, which hold 16"),
        (
            {"common": {"basis": "r", "args": {"--enable-dp-attention": True}}},
            "common: --enable-dp-attention is the layouts'",
        ),
        (
            {
                "common": {
                    "basis": "r",
                    "prefill": {"args": {"--data_parallel_size": 2}},
                }
            },
            "common.prefill: --data_parallel_size is the layouts'",
        ),
        (
            {
                "layouts": [
                    {"when": {"side": "decode"}, "env": {"ATOM_M3_INDEXER_CP": "1"}}
                ]
            },
            "layouts[0]: ATOM_M3_INDEXER_CP is the layouts'",
        ),
        (
            {"layouts": [{"when": {"side": "both"}}]},
            "layouts[0].when.side takes prefill or decode",
        ),
        (
            {"layouts": [{"when": {"side": "decode", "tp": True}}]},
            "layouts[0].when.tp takes a positive integer",
        ),
        (
            {"layouts": [{"when": {"side": "decode", "width": 2}}]},
            "layouts[0].when: unknown field 'width'",
        ),
    ],
)
def test_a_budget_space_refuses_what_it_does_not_hold_by_name(
    tmp_path, fields, refused
):
    with pytest.raises(
        ValueError, match=refused.replace("[", r"\[").replace("]", r"\]")
    ):
        budgeted(tmp_path, **fields)


def test_two_rules_matching_a_layout_that_set_a_word_apart_are_refused_naming_both(
    tmp_path,
):
    rules = [
        {"when": {"side": "decode", "tp": 2}, "args": {"--max-num-seqs": 32}},
        {
            "when": {"side": "decode", "dp_attention": True},
            "args": {"--max-num-seqs": 16},
        },
    ]

    with pytest.raises(ValueError) as refused:
        budgeted(tmp_path, layouts=rules)

    assert str(refused.value).endswith(
        "decode layout DP2: --max-num-seqs 32 in layouts[0], but --max-num-seqs 16 "
        "in layouts[1]"
    )
