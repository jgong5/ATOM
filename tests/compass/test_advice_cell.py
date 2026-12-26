# SPDX-License-Identifier: MIT
"""A budget cell on stated inputs: each pair's deployments placed on the
budget's nodes and judged by `Search.row`, the levels, the walk from stated
outcomes, the estimate's three, then a level a round, the sides not yet taken
first, climbing at the ceiling's pace while none meets and descending from
the least meeting level once one does, skipping a level or a deployment only
by a bound or past the stability margin, the frontier where none is within
it, at most 12 points, why each other deployment was not simulated and, at
the ceiling, each open one by its bound and each level's counts; no answer
anywhere.

Each pair's rows are stated, as `Search.row` caches them: a row's checks are
its ratios, and its request rate makes its estimated throughput per GPU the
stated one. Each test states its margins and its lanes, whose mean ISL plus
OSL is one token and whose closed-loop bound is a stated total over the GPUs.
Every margin and every simulated point but the roofline's states one client,
`AIPERF`.
"""

import json
import math
import re

import pytest
from test_advice_size import _inputs, _side

from compass.tools.advice import bounds, replay, size

#: Two nodes of eight GPUs, twelve in all.
BUDGET = {"gpus": 12, "nodes": 2, "count_per_node": 8}
#: The aiperf version the margins and the points state.
AIPERF = "0.16.0"
#: DeepSeek-V4.1-Flash's rows at c = 256 within 12 GPUs, each pair's deployments:
#: their checks (load, working set, slots, KV) and K tokens a second a GPU.
DSV41_C256 = {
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


def _lanes(concurrency: int, loop: float = 1e12) -> replay.Lanes:
    """Lanes at `concurrency` of one token's ISL plus OSL whose closed-loop
    bound is `loop` tokens a second over the GPUs."""
    return replay.Lanes(0, concurrency, (), concurrency / loop, 0.5, 0.5, 0.5)


def _margins(closed=0.0, estimate=0.0, stability=0.0, client=AIPERF) -> dict:
    """The margins a test states, each of `client`, the roofline's 0, of
    none."""
    given = {
        "closed-loop": (closed, client),
        "estimate": (estimate, client),
        "stability": (stability, client),
        "roofline": (0.0, None),
    }
    return {
        k: bounds.Margin(v, "stated", "a test", "a test", c)
        for k, (v, c) in given.items()
    }


def _width(name: str) -> int:
    """A layout's GPUs by its name: its widths multiplied."""
    return math.prod(int(n) for n in re.findall(r"\d+", name))


def _cell(stated: dict, lanes, budget=BUDGET, *, margins: dict) -> size.Cell:
    """A cell over `stated`, each pair's rows: ``{(x, y): (checks, K a
    GPU)}``, each check's ratio in `CHECKS`' order or a mapping of them; a
    pair named ``<prefill>-<decode>[-...]``, each side's GPUs its name's;
    the replay's `lanes` and the `margins` in force."""
    searches, sides = {}, {}
    for pair, rows in stated.items():
        p, d = pair.split("-")[:2]
        gpus = _width(p), _width(d)
        given = _inputs(lanes, prefill=_side(gpus=gpus[0]), decode=_side(gpus=gpus[1]))
        search = size.Search(given)
        for (x, y), (checks, tput) in rows.items():
            ratios = checks if isinstance(checks, dict) else dict(zip(CHECKS, checks))
            g = x * gpus[0] + y * gpus[1]
            binds = max(ratios, key=ratios.get)
            rate = tput * 1e3 * g / (lanes.isl + lanes.osl)
            search.rows[(x, y)] = size.Row(x, y, g, 0.5, rate, ratios, binds)
        searches[pair], sides[pair] = search, {"prefill": p, "decode": d}
    return size.Cell(searches, sides, budget, margins)


def _keys(taken) -> list:
    return [(t.pair, t.deployment) for t in taken]


def _plain(record: dict) -> dict:
    return json.loads(json.dumps(record))


def test_walks_the_estimate_s_order_and_skips_only_by_a_bound():
    # B1 is 2.4M tokens a second over the GPUs: 200K a GPU at 12.
    cell = _cell(DSV41_C256, _lanes(256, 2.4e6), margins=_margins(estimate=0.1))

    assert cell.levels == [6, 8, 10, 12]
    first = cell.plan()
    # The highest estimates first, across levels; level 8's tie to the one
    # furthest below its bounds.
    assert _keys(first) == [
        ("DEP2-DEP4-mtp", (1, 1)),
        ("DEP4-DEP4-mtp", (1, 1)),
        ("DEP2-DEP4-mtp", (2, 1)),
    ]
    assert [t.why for t in first] == [
        "level 6, N*, the estimate's three",
        "level 8, the estimate's three",
        "level 8, the estimate's three",
    ]
    # 2P1D alone meets: B* 204,321. Level 12's B1, 200,000, is below it, and
    # of level 10 only DEP2-DEP8's 1P1D bounds above it, 189.6K x 1.1. Below
    # level 8 none is open: the estimate's order takes it.
    outcomes = {
        ("DEP2-DEP4-mtp", (1, 1)): (False, 111111.0, AIPERF),
        ("DEP4-DEP4-mtp", (1, 1)): (False, 222222.0, AIPERF),
        ("DEP2-DEP4-mtp", (2, 1)): (True, 204321.0, AIPERF),
    }
    second = cell.plan(outcomes)
    assert _keys(second) == [("DEP2-DEP8-mtp", (1, 1))]
    assert second[0].why == "level 10, the estimate's order"
    outcomes[("DEP2-DEP8-mtp", (1, 1))] = (False, 150000.0, AIPERF)
    assert cell.plan(outcomes) == ()

    record = _plain(cell.record(outcomes))
    assert record["levels"] == [6, 8, 10, 12]
    assert record["rounds"][1] == [
        ["DEP2-DEP8-mtp-1p1d-c256", "level 10, the estimate's order"]
    ]
    one = record["simulated"][0]
    assert one["point"] == "DEP2-DEP4-mtp-1p1d-c256"
    assert one["layouts"] == {"prefill": "DEP2", "decode": "DEP4"}
    assert one["counts"] == {"prefill": 1, "decode": 1}
    assert (one["gpus"], one["placement"]) == (6, [["D", "P"], []])
    assert one["binds"] == "prefill load" and one["ratios"]["prefill load"] == 0.76
    best = "DEP2-DEP4-mtp-2p1d-c256"
    assert (record["best"], record["none_meets"]) == (best, False)
    (level,) = record["skipped_levels"]
    assert level == {
        "gpus": 12,
        "C": 256,
        "Z": 256 / 2.4e6,
        "ISL": 0.5,
        "OSL": 0.5,
        "margin": 0.0,
        "bound": pytest.approx(200e3),
        "best": best,
        "unproven": False,
    }
    left = {r["point"]: r for r in record["not_simulated"]}
    assert len(left) == 15 - 4
    at12 = [r for r in left.values() if r["gpus"] == 12]
    assert len(at12) == 8 and {r["why"] for r in at12} == {
        f"level 12's closed-loop bound 200,000 at most B*, {best}'s"
    }
    tp8 = left["DEP2-TP8-mtp-1p1d-c256"]
    assert tp8["why"] == (
        f"its bound 201,520 at most B*, {best}'s: closed-loop 240,000,"
        " estimate 201,520"
    )
    assert tp8["bounds"] == pytest.approx({"closed-loop": 240e3, "estimate": 201520})
    assert not tp8["unproven"] and record["violations"] == []
    assert record["ceiling"] is None
    assert record["margins"]["estimate"]["value"] == 0.1
    # No metric and no mark: the outcomes stay in the rows.
    text = json.dumps(record)
    assert not [
        v for v in ("111111", "222222", "204321", "150000", "slo_", "TTFT") if v in text
    ]
    assert set(json.dumps(record).lower().split()).isdisjoint(
        {"answer", "recommended", "recommendation", "runner-up"}
    )


def test_while_none_meets_a_round_climbs_a_level_at_the_ceiling_s_pace():
    cell = _cell(DSV41_C256, _lanes(256), margins=_margins())
    outcomes = {}
    while taken := cell.plan(outcomes):
        outcomes |= {k: (False, 100e3, AIPERF) for k in _keys(taken)}

    # After the estimate's three, two open levels above level 8 and three
    # rounds left: level 10, then level 12 with two rounds left, its untried
    # sides first; then the largest open level, 12 again.
    climb = "the climb: 2 open levels above level 8, 3 rounds left"
    assert [[t.why for t in r] for r in cell.rounds] == [
        [
            "level 6, N*, the estimate's three",
            "level 8, the estimate's three",
            "level 8, the estimate's three",
        ],
        [f"level 10, {climb}, tries D {d}" for d in ("DEP8 x1", "TP8 x1", "DEP4 x2")],
        [
            f"level 12, the climb: 1 open level above level 10, 2 rounds left{t}"
            for t in (", tries P DEP4 x2", ", tries P DEP2 x4", "")
        ],
        ["level 12, the climb: none open above level 12, the largest open"] * 3,
    ]
    record = _plain(cell.record(outcomes))
    assert record["none_meets"] is True
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    ceiling = "open at the 12-point ceiling, not proven: its bound"
    assert left == {
        "DEP2-DEP4-mtp-3p1d-c256": f"{ceiling} 163,400",
        "DEP4-DEP4-mtp-1p2d-c256": f"{ceiling} 150,200",
        "DEP2-DEP4-mtp-2p2d-c256": f"{ceiling} 150,200",
    }
    # The ceiling: each open deployment by its bound, highest first, then each
    # level's simulated points, how many met and how many are open.
    assert record["ceiling"] == {
        "points": 12,
        "open": [
            {"point": p, "gpus": g, "bound": pytest.approx(b)}
            for p, g, b in (
                ("DEP2-DEP4-mtp-3p1d-c256", 10, 163400),
                ("DEP4-DEP4-mtp-1p2d-c256", 12, 150200),
                ("DEP2-DEP4-mtp-2p2d-c256", 12, 150200),
            )
        ],
        "levels": [
            {"gpus": 6, "simulated": 1, "met": 0, "open": 0, "bounds": None},
            {"gpus": 8, "simulated": 2, "met": 0, "open": 0, "bounds": None},
            {
                "gpus": 10,
                "simulated": 3,
                "met": 0,
                "open": 1,
                "bounds": pytest.approx([163400, 163400]),
            },
            {
                "gpus": 12,
                "simulated": 6,
                "met": 0,
                "open": 2,
                "bounds": pytest.approx([150200, 150200]),
            },
        ],
    }


#: #5032's MiniMax-M3.1-Flash cell at c = 64 within 8 GPUs on one node, as the
#: tip judges it: each pair holding a deployment within 1 + s, every deployment
#: the budget places, its binding check and K tokens a second a GPU, without
#: the pairs with a one-GPU side, which cannot hold the lanes' longest prompt.
#: One P TP1.PP4 or TEP1.PP4 instance binds on the prefill working set.
ONE_NODE = {"gpus": 8, "nodes": 1, "count_per_node": 8}
TP1, TEP1 = {"prefill working set": 0.7849}, {"prefill working set": 0.7888}
M31_C64 = {
    "TP1.PP4-DEP2-mtp": {(1, 1): (TP1, 61.6784), (1, 2): (TP1, 48.4074)},
    "TEP1.PP4-DEP2-mtp": {(1, 1): (TEP1, 61.6775), (1, 2): (TEP1, 48.4067)},
    "TP1.PP4-DP2-mtp": {(1, 1): (TP1, 61.5954), (1, 2): (TP1, 48.3740)},
    "TEP1.PP4-DP2-mtp": {(1, 1): (TEP1, 61.5946), (1, 2): (TEP1, 48.3733)},
    "TP1.PP4-TEP2-mtp": {(1, 1): (TP1, 60.2143), (1, 2): (TP1, 48.3755)},
    "TEP1.PP4-TEP2-mtp": {(1, 1): (TEP1, 60.2136), (1, 2): (TEP1, 48.3749)},
    "TP1.PP4-TP2-mtp": {(1, 1): (TP1, 60.2036), (1, 2): (TP1, 48.3713)},
    "TEP1.PP4-TP2-mtp": {(1, 1): (TEP1, 60.2028), (1, 2): (TEP1, 48.3706)},
    "TP1.PP4-TEP4.ICP-mtp": {(1, 1): (TP1, 52.8511)},
    "TEP1.PP4-TEP4.ICP-mtp": {(1, 1): (TEP1, 52.8503)},
    "TP1.PP4-TP4.ICP-mtp": {(1, 1): (TP1, 52.8419)},
    "TEP1.PP4-TP4.ICP-mtp": {(1, 1): (TEP1, 52.8411)},
    "TP1.PP4-TEP4-mtp": {(1, 1): (TP1, 52.4490)},
    "TEP1.PP4-TEP4-mtp": {(1, 1): (TEP1, 52.4482)},
    "TP1.PP4-TP4-mtp": {(1, 1): (TP1, 52.4390)},
    "TEP1.PP4-TP4-mtp": {(1, 1): (TEP1, 52.4382)},
    "TP1.PP4-DEP4-mtp": {(1, 1): (TP1, 52.1494)},
    "TEP1.PP4-DEP4-mtp": {(1, 1): (TEP1, 52.1486)},
    "TP1.PP4-DP4-mtp": {(1, 1): (TP1, 52.0408)},
    "TEP1.PP4-DP4-mtp": {(1, 1): (TEP1, 52.0400)},
}
#: The margins #5032 searched under.
M5032 = _margins(closed=0.048, estimate=0.213, stability=0.19)
#: The outcomes on record at 8 GPUs, #5518's first: TTFT p90 at most 5 s with
#: no refusal, and tokens a second a GPU. P TP1.PP4 + D TEP4 met at 4.34 s,
#: D TP4 missed at 12.78 s.
M5032_C64_OUTCOMES = {
    ("TP1.PP4-DEP2-mtp", (1, 1)): (False, 63510.5, AIPERF),
    ("TEP1.PP4-DEP2-mtp", (1, 1)): (False, 63555.5, AIPERF),
    ("TP1.PP4-DP2-mtp", (1, 1)): (False, 62089.3, AIPERF),
    ("TEP1.PP4-DP2-mtp", (1, 1)): (False, 61726.2, AIPERF),
    ("TP1.PP4-TEP2-mtp", (1, 1)): (False, 56058.6, AIPERF),
    ("TEP1.PP4-TEP2-mtp", (1, 1)): (False, 56240.3, AIPERF),
    ("TP1.PP4-TP2-mtp", (1, 1)): (False, 56018.6, AIPERF),
    ("TEP1.PP4-TP2-mtp", (1, 1)): (False, 56116.8, AIPERF),
    ("TP1.PP4-TEP4.ICP-mtp", (1, 1)): (False, 58199.8, AIPERF),
    ("TEP1.PP4-TEP4.ICP-mtp", (1, 1)): (False, 58416.0, AIPERF),
    ("TP1.PP4-TP4.ICP-mtp", (1, 1)): (False, 59618.1, AIPERF),
    ("TP1.PP4-TEP4-mtp", (1, 1)): (True, 59745.6, AIPERF),
    ("TP1.PP4-TP4-mtp", (1, 1)): (False, 56533.2, AIPERF),
    ("TP1.PP4-DEP4-mtp", (1, 1)): (True, 59016.8, AIPERF),
    ("TP1.PP4-TEP2-mtp", (1, 2)): (True, 56970.0, AIPERF),
}


def _m31_walked(outcomes: dict) -> tuple:
    """`M31_C64`'s cell under #5032's margins walked to its end on `outcomes`,
    a deployment not in them missing: the cell and the outcomes it took."""
    cell = _cell(M31_C64, _lanes(64, 490_645.0), ONE_NODE, margins=M5032)
    took = {}
    while taken := cell.plan(took):
        took |= {k: outcomes.get(k, (False, None, AIPERF)) for k in _keys(taken)}
    return cell, took


def test_on_5032_s_8_gpu_cell_the_climb_meets_at_the_6th_point_then_descends():
    # Round 1, the estimate's three at level 6, misses; round 2 climbs to
    # level 8, the one open level above, its decode sides not yet taken
    # first: P TP1.PP4 + D TEP4 1P1D, the 6th point, meets. Rounds 3 and 4 go
    # down to level 6, its untried sides first; level 6 spent, round 5 takes
    # the estimate's order to the ceiling.
    cell, outcomes = _m31_walked(M5032_C64_OUTCOMES)

    assert cell.levels == [6, 8]
    pairs = [
        "TP1.PP4-DEP2",
        "TEP1.PP4-DEP2",
        "TP1.PP4-DP2",
        "TP1.PP4-TEP4.ICP",
        "TP1.PP4-TP4.ICP",
        "TP1.PP4-TEP4",
        "TP1.PP4-TEP2",
        "TP1.PP4-TP2",
        "TEP1.PP4-DP2",
        "TEP1.PP4-TEP2",
        "TEP1.PP4-TP2",
        "TEP1.PP4-TEP4.ICP",
    ]
    assert cell.planned() == [(f"{p}-mtp", (1, 1)) for p in pairs]
    climb = "level 8, the climb: 1 open level above level 6, 3 rounds left, tries D"
    descent = "level 6, N*, the descent below level 8, the least meeting"
    assert [[t.why for t in r] for r in cell.rounds] == [
        ["level 6, N*, the estimate's three"] * 3,
        [f"{climb} {d} x1" for d in ("TEP4.ICP", "TP4.ICP", "TEP4")],
        [f"{descent}, tries D TEP2 x1", f"{descent}, tries D TP2 x1", descent],
        [descent] * 2,
        ["level 8, the estimate's order"],
    ]
    record = _plain(cell.record(outcomes))
    assert record["best"] == "TP1.PP4-TEP4-mtp-1p1d-c64"
    assert cell.planned().index(("TP1.PP4-TEP4-mtp", (1, 1))) == 5
    # B* 59,746 closes level 8's 1P2D, their bounds at most 58,718; its other
    # 1P1D stay open at the ceiling, bounded 63,125 to 64,096, not proven.
    ceiling = record["ceiling"]
    assert [o["point"] for o in ceiling["open"]] == [
        f"{p}-mtp-1p1d-c64"
        for p in (
            "TEP1.PP4-TP4.ICP",
            "TEP1.PP4-TEP4",
            "TP1.PP4-TP4",
            "TEP1.PP4-TP4",
            "TP1.PP4-DEP4",
            "TEP1.PP4-DEP4",
            "TP1.PP4-DP4",
            "TEP1.PP4-DP4",
        )
    ]
    assert ceiling["levels"] == [
        {"gpus": 6, "simulated": 8, "met": 0, "open": 0, "bounds": None},
        {
            "gpus": 8,
            "simulated": 4,
            "met": 1,
            "open": 8,
            "bounds": [
                pytest.approx(52_040.0 * 1.213),
                pytest.approx(52_841.1 * 1.213),
            ],
        },
    ]
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    assert all(w.startswith(("open at the 12", "its bound")) for w in left.values())
    assert cell.plan(outcomes) == ()


@pytest.mark.parametrize(
    "missed, then, why",
    [
        (
            0,
            ("TEP1.PP4-DP2", "TP1.PP4-TEP2", "TEP1.PP4-TEP2"),
            ["level 6, N*, the estimate's order"] * 3,
        ),
        (
            1,
            ("TP1.PP4-TEP2", "TP1.PP4-TP2", "TEP1.PP4-DP2"),
            [
                f"level 6, N*, the descent below level 8, the least meeting{t}"
                for t in (", tries D TEP2 x1", ", tries D TP2 x1", "")
            ],
        ),
    ],
)
def test_once_a_point_meets_the_walk_descends_from_the_least_meeting_level(
    missed, then, why
):
    # The first point of round 1, at level 6, or of round 2 at level 8 after
    # round 1 missed, meets. Meeting first at the least level, the walk takes
    # the estimate's order, as before; meeting at level 8, it goes down to
    # level 6, its sides not yet taken first.
    cell = _cell(M31_C64, _lanes(64, 490_645.0), ONE_NODE, margins=M5032)
    outcomes = {}
    for _ in range(missed):
        outcomes |= {k: (False, 50e3, AIPERF) for k in _keys(cell.plan(outcomes))}
    taken = _keys(cell.plan(outcomes))
    outcomes |= {k: (k == taken[0], 50e3, AIPERF) for k in taken}

    after = cell.plan(outcomes)
    assert _keys(after) == [(f"{pair}-mtp", (1, 1)) for pair in then]
    assert [t.why for t in after] == why


#: At c = 1, three pairs at each level from 2 to 8 GPUs, one deployment a pair,
#: each stable, the estimate falling as the level rises: the estimate's three
#: are level 2's.
LEVELS_2_TO_8 = {
    f"TP1-TP{g - 1}-{k}": {(1, 1): ((0.1, 0.1, 0.1, 0.1), 100.0 - 10 * g - k)}
    for g in range(2, 9)
    for k in range(3)
}


def _levels_walked(meets) -> size.Cell:
    """`LEVELS_2_TO_8`'s cell on one node walked to its end, a deployment
    meeting the SLO where `meets` holds for its GPUs."""
    cell = _cell(LEVELS_2_TO_8, _lanes(1), ONE_NODE, margins=_margins())
    outcomes = {}
    while taken := cell.plan(outcomes):
        outcomes |= {k: (meets(cell.row(k).gpus), 1.0, AIPERF) for k in _keys(taken)}
    return cell


def _levels(cell: size.Cell) -> list:
    """Each round's levels."""
    return [{cell.row(k).gpus for k in _keys(r)} for r in cell.rounds]


def test_while_none_meets_the_climb_skips_levels_so_the_largest_comes_within_12():
    # Six open levels above level 2 and three rounds left: each round climbs
    # two levels, so level 8 comes with the last; 3, 5 and 7 are skipped.
    cell = _levels_walked(lambda gpus: False)

    assert cell.levels == [2, 3, 4, 5, 6, 7, 8]
    assert _levels(cell) == [{2}, {4}, {6}, {8}]
    assert len(cell.planned()) == size.CELL_POINTS
    assert [r[0].why for r in cell.rounds[1:]] == [
        "level 4, the climb: 6 open levels above level 2, 3 rounds left, tries D TP3 x1",
        "level 6, the climb: 4 open levels above level 4, 2 rounds left, tries D TP5 x1",
        "level 8, the climb: 2 open levels above level 6, 1 round left, tries D TP7 x1",
    ]


def test_once_a_point_meets_the_descent_takes_the_greatest_open_level_below_it():
    # The climb meets at level 6, with levels 3 and 5 open below it: the
    # descent takes level 5, the greater, with the last round.
    cell = _levels_walked(lambda gpus: gpus == 6)

    assert _levels(cell) == [{2}, {4}, {6}, {5}]
    assert [t.why for t in cell.rounds[3]] == [
        "level 5, the descent below level 6, the least meeting, tries D TP4 x1",
        "level 5, the descent below level 6, the least meeting",
        "level 5, the descent below level 6, the least meeting",
    ]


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


@pytest.mark.parametrize(
    "s, levels, walked",
    [(0.0, [12], [(2, 2), (4, 1)]), (0.25, [8, 10, 12], [(2, 1), (1, 2), (3, 1)])],
)
def test_a_deployment_called_unstable_is_walked_within_1_plus_s_alone(
    s, levels, walked
):
    cell = _cell(TWELVE, _lanes(256), margins=_margins(stability=s))
    pair = "DEP2-DEP4-mtp"

    assert cell.levels == levels
    assert _keys(cell.plan()) == [(pair, d) for d in walked]
    left = {r["point"]: r["why"] for r in _plain(cell.record({}))["not_simulated"]}
    past = {
        f"{pair}-{x}p{y}d-c256": f"past 1 + s, {1 + s:.2f}: prefill load {ratio:.2f}"
        for (x, y), ((ratio, *_), _) in TWELVE[pair].items()
        if ratio > 1 + s
    }
    assert {p: w for p, w in left.items() if w.startswith("past")} == past
    assert len(left) == len(TWELVE[pair]) - len(walked)


def test_of_two_meeting_points_of_equal_throughput_the_first_simulated_is_b_star():
    cell = _cell(DSV41_C256, _lanes(256), margins=_margins())
    outcomes = {k: (False, 1.0, AIPERF) for k in _keys(cell.plan())}
    second = _keys(cell.plan(outcomes))
    first, other = second[0], second[1]
    outcomes |= {k: (False, 1.0, AIPERF) for k in second}
    outcomes |= {first: (True, 160e3, AIPERF), other: (True, 160e3, AIPERF)}

    assert cell.best(outcomes) == first
    # B* 160K leaves open DEP2-DEP4's 3P1D alone, at 163.4K.
    assert _keys(cell.plan(outcomes)) == [("DEP2-DEP4-mtp", (3, 1))]
    assert _plain(cell.record(outcomes))["best"] == cell.named(first)


def test_with_nothing_stable_round_1_takes_the_frontier_s_three_nearest():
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
    cell = _cell(m31, _lanes(256), margins=_margins())

    assert cell.levels == []
    taken = cell.plan()
    assert _keys(taken) == [
        ("TP1.PP4-TP4.ICP-mtp", (2, 1)),
        ("TP1.PP4-DEP4-mtp", (2, 1)),
        ("TP1.PP4-TP4.ICP-mtp", (1, 1)),
    ]
    assert {t.why for t in taken} == {"the frontier"}
    outcomes = {k: (False, 1.0, AIPERF) for k in _keys(taken)}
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

    cell = _cell(c1024, _lanes(1024), margins=_margins())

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


#: One pair whose deployments are each past 1 + s at s = 0, each on the
#: frontier: the larger, the nearer to stable and the lower in throughput.
UNSTABLE = {
    "DEP2-DEP4-mtp": {
        (1, 1): ({"prefill load": 1.50}, 200.0),
        (2, 1): ({"prefill load": 1.40}, 190.0),
        (1, 2): ({"prefill load": 1.30}, 180.0),
        (3, 1): ({"prefill load": 1.20}, 170.0),
        (2, 2): ({"prefill load": 1.05}, 150.0),
        (4, 1): ({"prefill load": 1.02}, 140.0),
    }
}


@pytest.mark.parametrize("bracket_tput, then", [(200e3, ()), (400e3, ((1, 1),))])
def test_a_frontier_point_meeting_brings_its_bracket_and_a_bracket_point_with_more_throughput_its_own(
    bracket_tput, then
):
    cell = _cell(UNSTABLE, _lanes(256), margins=_margins())
    pair = "DEP2-DEP4-mtp"

    assert cell.levels == []
    first = cell.plan()
    assert _keys(first) == [(pair, (4, 1)), (pair, (2, 2)), (pair, (3, 1))]
    outcomes = {(pair, d): (False, 1.0, AIPERF) for d in ((4, 1), (3, 1))}
    outcomes[(pair, (2, 2))] = (True, 300e3, AIPERF)
    bracket = cell.plan(outcomes)
    assert _keys(bracket) == [(pair, (1, 2)), (pair, (2, 1))]
    assert {t.why for t in bracket} == {"the bracket of DEP2-DEP4-mtp-2p2d-c256"}
    outcomes |= {
        (pair, (1, 2)): (False, 1.0, AIPERF),
        (pair, (2, 1)): (True, bracket_tput, AIPERF),
    }

    # Less throughput per GPU leaves 2P2D B*'s point, its bracket run: nothing
    # more. More makes 2P1D B*'s point, which brings its own bracket.
    assert _keys(cell.plan(outcomes)) == [(pair, d) for d in then]
    left = {
        r["point"]: r["why"] for r in _plain(cell.record(outcomes))["not_simulated"]
    }
    if not then:
        assert left == {f"{pair}-1p1d-c256": "a place after the frontier's three"}


def test_a_frontier_cell_s_brackets_stop_at_the_12_point_cut():
    # At c = 6, one pair of 1-GPU sides: each deployment past 1 + s, the
    # larger nearer to stable, so each is on the frontier. Each round's last
    # point meets with more throughput than any before and brings its bracket.
    rows = {
        (x, y): ({"prefill load": 1 + 1 / (x + y)}, 100 / (x + y))
        for x in range(1, 7)
        for y in range(1, 7)
    }
    cell = _cell({"TP1-TP1": rows}, _lanes(6), margins=_margins())

    outcomes, taken = {}, cell.plan()
    while taken:
        keys = _keys(taken)
        outcomes |= {k: (k == keys[-1], len(outcomes) + 1.0) for k in keys}
        taken = cell.plan(outcomes)

    assert cell.levels == []
    assert [len(r) for r in cell.rounds] == [3, 2, 2, 2, 2, 1]
    assert [r[0].why for r in cell.rounds[1:]] == [
        f"the bracket of TP1-TP1-6p{y}d-c6" for y in (5, 4, 3, 2, 1)
    ]
    planned = cell.planned()
    assert len(planned) == size.CELL_POINTS == len(set(planned))
    left = {
        r["point"]: r["why"] for r in _plain(cell.record(outcomes))["not_simulated"]
    }
    # 5P1D met last: its bracket, 4P1D, is cut.
    assert left["TP1-TP1-4p1d-c6"] == "the 12-point cut"
    assert set(left.values()) == {
        "the 12-point cut",
        "a place after the frontier's three",
    }


def test_a_cell_plans_at_most_12_points_and_none_twice():
    # At c = 1, one deployment a pair: three pairs at each of five GPU
    # counts, each stable, none meeting. The estimate's three at levels 2 to
    # 4, then levels 5 and 6 whole, then the largest open level, 4, then 3,
    # its one point to the ceiling, naming the three left open, with no bound
    # below c = 64.
    pairs = {
        f"TP1-TP{g - 1}-{k}": {(1, 1): ((0.1, 0.1, 0.1, 0.1), 100.0 - k)}
        for g in (2, 3, 4, 5, 6)
        for k in range(3)
    }
    cell = _cell(
        pairs,
        _lanes(1),
        budget={"gpus": 40, "nodes": 5, "count_per_node": 8},
        margins=_margins(),
    )

    outcomes, planned = {}, []
    while taken := cell.plan(outcomes):
        planned += _keys(taken)
        outcomes |= {k: (False, 1.0, AIPERF) for k in _keys(taken)}

    assert cell.levels == [2, 3, 4, 5, 6]
    assert len(planned) == size.CELL_POINTS == len(set(planned))
    assert [len(r) for r in cell.rounds] == [3, 3, 3, 2, 1]
    assert [{cell.row(k).gpus for k in _keys(r)} for r in cell.rounds] == [
        {2, 3, 4},
        {5},
        {6},
        {4},
        {3},
    ]
    record = _plain(cell.record(outcomes))
    left = {r["point"]: r["why"] for r in record["not_simulated"]}
    assert left == {
        p: "open at the 12-point ceiling, not proven: no bound below c = 64"
        for p in ("TP1-TP1-1-1p1d-c1", "TP1-TP1-2-1p1d-c1", "TP1-TP2-2-1p1d-c1")
    }
    # No bound below c = 64: each open deployment at the ceiling with its
    # estimate, highest first.
    assert [(o["point"], o["estimate"]) for o in record["ceiling"]["open"]] == [
        ("TP1-TP1-1-1p1d-c1", pytest.approx(99e3)),
        ("TP1-TP1-2-1p1d-c1", pytest.approx(98e3)),
        ("TP1-TP2-2-1p1d-c1", pytest.approx(98e3)),
    ]
    assert cell.plan(outcomes) == ()


def test_an_outcome_of_a_deployment_never_planned_is_refused():
    cell = _cell(DSV41_C256, _lanes(256), margins=_margins())
    cell.plan()

    with pytest.raises(ValueError, match="each outcome names a planned deployment"):
        cell.plan({("DEP4-DEP4-mtp", (2, 1)): (True, 1.0, AIPERF)})
