# SPDX-License-Identifier: MIT
"""A budget cell on stated inputs: each pair's deployments placed on the
budget's nodes and judged by `Search.row`, the levels, each round from
stated outcomes, the frontier where nothing is stable, at most 12 points,
and why each other deployment was not simulated; no answer anywhere.

Each pair's rows are stated, as `Search.row` caches them: a row's checks are
its ratios, and its request rate makes its estimated throughput per GPU the
stated one, the lanes' mean ISL plus OSL being one token.
"""

import json
import math
import re

import pytest
from test_advice_size import _inputs, _side

from compass.tools.advice import replay, size

#: Two nodes of eight GPUs, twelve in all.
BUDGET = {"gpus": 12, "nodes": 2, "count_per_node": 8}
#: Scenario 20's rows at c = 256 within 12 GPUs, each pair's deployments:
#: their checks (load, working set, slots, KV) and K tokens a second a GPU.
SCENARIO_20 = {
    "DEP2-DEP4-mtp": {
        (1, 1): ((0.76, 0.16, 0.14, 0.02), 272.4),
        (2, 1): ((0.38, 0.12, 0.14, 0.02), 204.3),
        (1, 2): ((0.84, 0.16, 0.05, 0.01), 180.2),
        (3, 1): ((0.25, 0.10, 0.14, 0.02), 163.4),
        (2, 2): ((0.42, 0.12, 0.05, 0.01), 150.2),
        (4, 1): ((0.19, 0.08, 0.14, 0.02), 136.2),
    },
    "DEP4-DEP4-mtp": {
        (1, 1): ((0.37, 0.07, 0.14, 0.02), 204.3),
        (1, 2): ((0.41, 0.07, 0.05, 0.01), 150.2),
        (2, 1): ((0.19, 0.05, 0.14, 0.02), 136.2),
    },
    "DEP2-DEP8-mtp": {
        (1, 1): ((0.88, 0.16, 0.04, 0.01), 189.6),
        (2, 1): ((0.44, 0.12, 0.04, 0.01), 158.0),
    },
    "DEP2-TP8-mtp": {
        (1, 1): ((0.85, 0.16, 0.73, 0.09), 183.2),
        (2, 1): ((0.43, 0.12, 0.73, 0.09), 152.7),
    },
    "DEP4-DEP8-mtp": {(1, 1): ((0.43, 0.07, 0.04, 0.01), 158.0)},
    "DEP4-TP8-mtp": {(1, 1): ((0.42, 0.07, 0.73, 0.09), 152.7)},
}
CHECKS = ("prefill load", "prefill working set", "decode slots", "decode KV")


def _lanes(concurrency: int) -> replay.Lanes:
    return replay.Lanes(0, concurrency, (), 10.0, 0.5, 0.5, 0.5)


def _width(name: str) -> int:
    """A layout's GPUs by its name: its widths multiplied."""
    return math.prod(int(n) for n in re.findall(r"\d+", name))


def _cell(stated: dict, concurrency: int = 256, budget=BUDGET) -> size.Cell:
    """A cell over `stated`, each pair's rows: ``{(x, y): (checks, K a
    GPU)}``, each check's ratio in `CHECKS`' order or a mapping of them; a
    pair named ``<prefill>-<decode>[-...]``, each side's GPUs its name's."""
    searches, sides = {}, {}
    for pair, rows in stated.items():
        p, d = pair.split("-")[:2]
        gpus = _width(p), _width(d)
        given = _inputs(
            _lanes(concurrency),
            prefill=_side(gpus=gpus[0]),
            decode=_side(gpus=gpus[1]),
        )
        search = size.Search(given)
        for (x, y), (checks, tput) in rows.items():
            ratios = checks if isinstance(checks, dict) else dict(zip(CHECKS, checks))
            g = x * gpus[0] + y * gpus[1]
            binds = max(ratios, key=ratios.get)
            search.rows[(x, y)] = size.Row(x, y, g, 0.5, tput * 1e3 * g, ratios, binds)
        searches[pair], sides[pair] = search, {"prefill": p, "decode": d}
    return size.Cell(searches, sides, budget)


def _keys(taken) -> list:
    return [(t.pair, t.deployment) for t in taken]


def _plain(record: dict) -> dict:
    return json.loads(json.dumps(record))


def test_scenario_20_walks_up_the_levels_to_the_first_meeting_point():
    cell = _cell(SCENARIO_20)

    assert cell.levels == [6, 8, 10, 12]
    first = cell.plan()
    assert _keys(first) == [("DEP2-DEP4-mtp", (1, 1))]
    assert first[0].why == "level 6, N*"
    # It misses: level 8, equal in estimated throughput, the furthest below
    # its bounds first.
    missed = {("DEP2-DEP4-mtp", (1, 1)): (False, 111111.0)}
    second = cell.plan(missed)
    assert _keys(second) == [("DEP4-DEP4-mtp", (1, 1)), ("DEP2-DEP4-mtp", (2, 1))]
    assert {t.why for t in second} == {"level 8"}
    # 2P1D alone meets: its bracket, 1P1D, ran; nothing more.
    outcomes = missed | {
        ("DEP4-DEP4-mtp", (1, 1)): (False, 222222.0),
        ("DEP2-DEP4-mtp", (2, 1)): (True, 333333.0),
    }
    assert cell.plan(outcomes) == ()
    assert len(cell.planned()) == 3

    record = _plain(cell.record(outcomes))
    assert record["levels"] == [6, 8, 10, 12]
    assert record["rounds"] == [
        [["DEP2-DEP4-mtp-1p1d-c256", "level 6, N*"]],
        [
            ["DEP4-DEP4-mtp-1p1d-c256", "level 8"],
            ["DEP2-DEP4-mtp-2p1d-c256", "level 8"],
        ],
    ]
    one = record["simulated"][0]
    assert one["point"] == "DEP2-DEP4-mtp-1p1d-c256"
    assert one["layouts"] == {"prefill": "DEP2", "decode": "DEP4"}
    assert one["counts"] == {"prefill": 1, "decode": 1}
    assert (one["gpus"], one["placement"]) == (6, [["D", "P"], []])
    assert one["binds"] == "prefill load" and one["ratios"]["prefill load"] == 0.76
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    assert len(left) == 15 - 3
    assert set(left.values()) == {"a smaller level's point meeting the SLO"}
    assert record["none_meets"] is False
    # No metric and no mark: the outcomes stay in the rows.
    text = json.dumps(record)
    assert not [v for v in ("111111", "222222", "333333", "slo_", "TTFT") if v in text]
    assert set(json.dumps(record).lower().split()).isdisjoint(
        {"answer", "recommended", "recommendation", "runner-up"}
    )


def test_while_none_meets_each_round_takes_the_next_level_up_to_none_left():
    cell = _cell(SCENARIO_20)
    outcomes = {}
    while taken := cell.plan(outcomes):
        outcomes |= {k: (False, 100e3) for k in _keys(taken)}

    assert [r[0].why for r in cell.rounds] == [
        "level 6, N*",
        "level 8",
        "level 10",
        "level 12",
    ]
    # Levels 10 and 12 hold four and eight stable deployments: three of each run.
    assert [len(r) for r in cell.rounds] == [1, 2, 3, 3]
    record = _plain(cell.record(outcomes))
    assert record["none_meets"] is True
    whys = [r["why"] for r in record["not_simulated"]]
    assert whys == ["a place after the three at its level"] * (1 + 5)


#: One pair whose 12-GPU deployments alone are stable.
TWELVE = {
    "DEP2-DEP4-mtp": {
        (1, 1): ((1.50, 0.1, 0.1, 0.1), 200.0),
        (2, 1): ((1.20, 0.1, 0.1, 0.1), 190.0),
        (1, 2): ((1.10, 0.1, 0.1, 0.1), 180.0),
        (3, 1): ((1.05, 0.1, 0.1, 0.1), 170.0),
        (2, 2): ((0.50, 0.1, 0.1, 0.1), 150.0),
        (4, 1): ((0.40, 0.1, 0.1, 0.1), 140.0),
    }
}


@pytest.mark.parametrize("bracket_tput, then", [(200e3, ()), (400e3, ((1, 1),))])
def test_a_bracket_point_meeting_becomes_the_pivot_only_with_more_throughput(
    bracket_tput, then
):
    cell = _cell(TWELVE)
    pair = "DEP2-DEP4-mtp"
    assert cell.levels == [12]
    assert _keys(cell.plan()) == [(pair, (2, 2)), (pair, (4, 1))]
    outcomes = {(pair, (2, 2)): (True, 300e3), (pair, (4, 1)): (False, 1.0)}
    bracket = cell.plan(outcomes)
    assert _keys(bracket) == [(pair, (1, 2)), (pair, (2, 1))]
    assert {t.why for t in bracket} == {"the bracket of DEP2-DEP4-mtp-2p2d-c256"}
    outcomes |= {(pair, (1, 2)): (False, 1.0), (pair, (2, 1)): (True, bracket_tput)}

    # Less throughput per GPU leaves 2P2D the pivot, its bracket run: nothing
    # more. More makes 2P1D the pivot, which brings its own bracket.
    assert _keys(cell.plan(outcomes)) == [(pair, d) for d in then]
    record = _plain(cell.record(outcomes))
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    if not then:
        assert left[f"{pair}-1p1d-c256"] == "unstable: prefill load 1.50"


def test_of_two_meeting_points_of_equal_throughput_the_first_simulated_pivots():
    cell = _cell(SCENARIO_20)
    outcomes = {}
    for _ in range(3):
        outcomes |= {k: (False, 1.0) for k in _keys(cell.plan(outcomes))}
    level12 = _keys(cell.plan(outcomes))
    first, second = level12[0], level12[1]
    outcomes |= {k: (False, 1.0) for k in level12}
    outcomes |= {first: (True, 160e3), second: (True, 160e3)}

    assert cell.pivot(outcomes) == first
    taken = cell.plan(outcomes)
    assert {t.why for t in taken} <= {f"the bracket of {cell.named(first)}"}


def test_scenario_22_with_nothing_stable_takes_the_frontier_s_three_nearest():
    m31 = {
        "TP1.PP4-TP4.ICP-mtp": {
            (1, 1): ({"prefill load": 14.79}, 199.4),
            (2, 1): ({"prefill load": 3.40}, 140.0),
            (1, 2): ({"prefill load": 16.42}, 147.6),
        },
        "TP1.PP4-DEP4-mtp": {
            (1, 1): ({"prefill load": 14.87}, 200.4),
            (2, 1): ({"prefill load": 3.41}, 141.0),
            (1, 2): ({"prefill load": 16.26}, 146.2),
        },
    }
    cell = _cell(m31)

    assert cell.levels == []
    taken = cell.plan()
    assert _keys(taken) == [
        ("TP1.PP4-TP4.ICP-mtp", (2, 1)),
        ("TP1.PP4-DEP4-mtp", (2, 1)),
        ("TP1.PP4-TP4.ICP-mtp", (1, 1)),
    ]
    assert {t.why for t in taken} == {"the frontier"}
    outcomes = {k: (False, 1.0) for k in _keys(taken)}
    assert cell.plan(outcomes) == ()
    record = _plain(cell.record(outcomes))
    assert record["none_meets"] is True
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    assert left == {
        "TP1.PP4-DEP4-mtp-1p1d-c256": "a place after the frontier's three",
        "TP1.PP4-TP4.ICP-mtp-1p2d-c256": (
            "beaten by TP1.PP4-TP4.ICP-mtp-1p1d-c256, on the frontier"
        ),
        "TP1.PP4-DEP4-mtp-1p2d-c256": (
            "beaten by TP1.PP4-TP4.ICP-mtp-1p1d-c256, on the frontier"
        ),
    }
    assert record["simulated"][0]["placement"] == [["P", "P"], ["D"]]


def test_deepseek_s_c1024_on_12_gpus_takes_the_frontier_s_three():
    c1024 = {
        "DEP2-DEP4-mtp": {
            (1, 1): ({"prefill load": 2.20}, 791.8),
            (2, 1): ({"prefill load": 1.10}, 593.8),
            (3, 1): ({"decode slots": 1.03}, 475.1),
            (4, 1): ({"decode slots": 1.03}, 395.9),
            (1, 2): ({"prefill load": 2.30}, 400.0),
            (2, 2): ({"prefill load": 1.20}, 380.0),
        },
        "DEP4-DEP4-mtp": {
            (1, 1): ({"prefill load": 1.08}, 593.8),
            (2, 1): ({"decode slots": 1.03}, 395.9),
            (1, 2): ({"prefill load": 1.30}, 476.7),
        },
        "DEP4-DEP8-mtp": {(1, 1): ({"prefill load": 1.45}, 529.7)},
    }

    cell = _cell(c1024, concurrency=1024)

    assert cell.levels == []
    assert _keys(cell.plan()) == [
        ("DEP2-DEP4-mtp", (3, 1)),
        ("DEP4-DEP4-mtp", (1, 1)),
        ("DEP2-DEP4-mtp", (1, 1)),
    ]
    left = {r["point"]: r["why"] for r in _plain(cell.record({}))["not_simulated"]}
    on = "beaten by {}, on the frontier"
    assert left["DEP4-DEP4-mtp-2p1d-c1024"] == on.format("DEP2-DEP4-mtp-3p1d-c1024")
    assert left["DEP2-DEP4-mtp-2p1d-c1024"] == on.format("DEP4-DEP4-mtp-1p1d-c1024")
    assert left["DEP4-DEP8-mtp-1p1d-c1024"] == on.format("DEP4-DEP4-mtp-1p1d-c1024")


def test_a_cell_plans_at_most_12_points_and_none_twice():
    # At c = 1, one deployment a pair: three pairs at each of five GPU
    # counts, each stable, none meeting. Four rounds of three, then the cut.
    pairs = {
        f"TP1-TP{g - 1}-{k}": {(1, 1): ((0.1, 0.1, 0.1, 0.1), 100.0 - k)}
        for g in (2, 3, 4, 5, 6)
        for k in range(3)
    }
    cell = _cell(
        pairs, concurrency=1, budget={"gpus": 40, "nodes": 5, "count_per_node": 8}
    )

    outcomes, planned = {}, []
    while taken := cell.plan(outcomes):
        planned += _keys(taken)
        outcomes |= {k: (False, 1.0) for k in _keys(taken)}

    assert cell.levels == [2, 3, 4, 5, 6]
    assert len(planned) == size.CELL_POINTS == len(set(planned))
    assert [len(r) for r in cell.rounds] == [3, 3, 3, 3]
    left = {
        r["point"]: r["why"] for r in _plain(cell.record(outcomes))["not_simulated"]
    }
    assert left == {f"TP1-TP5-{k}-1p1d-c1": "the 12-point cut" for k in range(3)}


def test_an_outcome_of_a_deployment_never_planned_is_refused():
    cell = _cell(SCENARIO_20)
    cell.plan()

    with pytest.raises(ValueError, match="each outcome names a planned deployment"):
        cell.plan({("DEP4-DEP4-mtp", (1, 1)): (True, 1.0)})
