# SPDX-License-Identifier: MIT
"""The bounds a budget cell skips by, on MiniMax-M3.1-Flash's cell at c = 64
within 12 GPUs on 2 nodes, its rows carried as fixture rows (`M31_C64`): at
B* 59,505 the closed-loop bound skips levels 9 to 12, the estimate's bound
level 8's 1P2D and its 1P4D at ratio 1.18, and twenty stay open, more than
the 12-point ceiling, which lists each by its bound and each level's
counts; a deployment at ratio 1.20 is past 1 + s; a level-6
point meeting at 75,000 ends the walk after its first plan; a point above
its bound marks the skips resting on that bound unproven. One concurrency
lower, at c = 63, neither bound skips anything: the walk takes the
estimate's order to the ceiling, and the cell's lines say so, each
deployment open there with its estimate.

`M31_C64` is #5032's 12-GPU search's output at 589b8cea1, its c = 64 cell
rebuilt at d6fb8e3c8 as `compass advice` builds it (`__main__._searches`,
`size.Cell`): each pair's placed deployments, instances a side, binding check
(`CHECK`), its ratio and the estimated throughput per GPU; `LANES` the
replay's lanes at c = 64, seed 42. Each test states its margins.
"""

import pytest
from test_advice_cell import AIPERF, BUDGET, _cell, _keys, _margins, _plain

from compass.tools.advice import bounds, replay, results

#: The replay of the case's traces at c = 64: Z, ISL and OSL.
LANES = replay.Lanes(42, 64, (), 18.474, 140594.2, 1032.1, 205158.0)
#: The margins the case states: the grid's m31_M5_c64 and #5159's A1.
CASE = _margins(closed=0.048, estimate=0.213, stability=0.19)
#: Each binding check by its letter in `M31_C64`.
CHECK = {
    "L": "prefill load",
    "W": "prefill working set",
    "S": "decode slots",
    "K": "decode KV",
    "A": "decode admission",
}
#: Each pair, then each deployment: ``<x>P<y>D:<check>:<ratio>:<tok/s/GPU>``.
M31_C64 = """
TEP1.PP4-DEP1-mtp 1P1D:K:6.1805:62796.8 1P2D:K:2.9102:54021.8 1P3D:K:1.7697:48362.9 1P4D:K:1.1798:44394.7 1P5D:K:0.8293:41254.9 1P6D:W:0.7888:38704.4 1P7D:W:0.7888:36426.4 1P8D:W:0.7888:34251.7 2P1D:K:6.1951:34962.6 2P2D:K:2.9180:32481.8 2P3D:K:1.7753:30839.9 2P4D:K:1.1842:29657.8
TEP1.PP4-DEP2-mtp 1P1D:W:0.7888:61677.5 1P2D:W:0.7888:48406.7 1P3D:W:0.7888:40538.3 1P4D:W:0.7888:34972.0 2P1D:K:0.5003:37099.4 2P2D:W:0.3964:32352.6
TEP1.PP4-DEP4-mtp 1P1D:W:0.7888:52148.6 1P2D:W:0.7888:35825.1 2P1D:W:0.3964:34865.8
TEP1.PP4-DEP8-mtp 1P1D:W:0.7888:36627.8
TEP1.PP4-DP1-mtp 1P1D:K:7.4778:62796.8 1P2D:K:3.5211:54021.8 1P3D:K:2.1411:48362.9 1P4D:K:1.4275:44394.7 1P5D:K:1.0034:41254.9 1P6D:W:0.7888:38704.4 1P7D:W:0.7888:36426.4 1P8D:W:0.7888:34251.7 2P1D:K:7.4955:34962.6 2P2D:K:3.5305:32481.8 2P3D:K:2.1480:30839.9 2P4D:K:1.4328:29657.8
TEP1.PP4-DP2-mtp 1P1D:W:0.7888:61594.6 1P2D:W:0.7888:48373.3 1P3D:W:0.7888:40516.7 1P4D:W:0.7888:34961.6 2P1D:K:0.5107:37049.2 2P2D:W:0.3964:32330.1
TEP1.PP4-DP4-mtp 1P1D:W:0.7888:52040.0 1P2D:W:0.7888:35797.5 2P1D:W:0.3964:34792.7
TEP1.PP4-DP8-mtp 1P1D:W:0.7888:36032.3
TEP1.PP4-TEP1-mtp 1P1D:K:7.4619:62796.8 1P2D:K:3.5136:54021.8 1P3D:K:2.1366:48362.9 1P4D:K:1.4244:44394.7 1P5D:K:1.0013:41254.9 1P6D:W:0.7888:38704.4 1P7D:W:0.7888:36426.4 1P8D:W:0.7888:34251.7 2P1D:K:7.4795:34962.6 2P2D:K:3.5230:32481.8 2P3D:K:2.1434:30839.9 2P4D:K:1.4298:29657.8
TEP1.PP4-TEP2-mtp 1P1D:W:0.7888:60213.6 1P2D:W:0.7888:48374.9 1P3D:W:0.7888:40966.0 1P4D:W:0.7888:35579.5 2P1D:K:0.5174:36212.5 2P2D:W:0.3964:32327.5
TEP1.PP4-TEP4-mtp 1P1D:W:0.7888:52448.2 1P2D:W:0.7888:36903.0 2P1D:W:0.3964:35063.1
TEP1.PP4-TEP4.ICP-mtp 1P1D:W:0.7888:52850.3 1P2D:W:0.7888:36998.7 2P1D:W:0.3964:35333.5
TEP1.PP4-TEP8-mtp 1P1D:W:0.7888:37768.6
TEP1.PP4-TP1-mtp 1P1D:K:7.4639:62796.8 1P2D:K:3.5145:54021.8 1P3D:K:2.1372:48362.9 1P4D:K:1.4248:44394.7 1P5D:K:1.0015:41254.9 1P6D:W:0.7888:38704.4 1P7D:W:0.7888:36426.4 1P8D:W:0.7888:34251.7 2P1D:K:7.4815:34962.6 2P2D:K:3.5239:32481.8 2P3D:K:2.1440:30839.9 2P4D:K:1.4302:29657.8
TEP1.PP4-TP2-mtp 1P1D:W:0.7888:60202.8 1P2D:W:0.7888:48370.6 1P3D:W:0.7888:40963.6 1P4D:W:0.7888:35578.2 2P1D:K:0.5215:36206.1 2P2D:W:0.3964:32324.7
TEP1.PP4-TP4-mtp 1P1D:W:0.7888:52438.2 1P2D:W:0.7888:36899.7 2P1D:W:0.3964:35056.7
TEP1.PP4-TP4.ICP-mtp 1P1D:W:0.7888:52841.1 1P2D:W:0.7888:36995.7 2P1D:W:0.3964:35327.3
TEP1.PP4-TP8-mtp 1P1D:W:0.7888:37002.1
TEP2.PP2-TEP2-mtp 1P1D:L:1.7298:59678.4 1P2D:L:1.8524:47931.7 1P3D:L:1.9603:40578.3 1P4D:L:2.0427:35236.7 2P1D:K:0.5154:36112.4 2P2D:W:0.3793:32235.4
TEP2.PP2-TP2-mtp 1P1D:L:1.7295:59668.0 1P2D:L:1.8523:47927.6 1P3D:L:1.9602:40576.0 1P4D:L:2.0426:35235.3 2P1D:K:0.5195:36106.0 2P2D:W:0.3793:32232.6
TEP4-TEP4-mtp 1P1D:L:1.9096:51933.6 1P2D:L:2.0148:36530.8 2P1D:W:0.3613:34961.5
TEP4-TEP4.ICP-mtp 1P1D:L:1.9237:52319.1 1P2D:L:2.0198:36620.7 2P1D:W:0.3613:35229.4
TEP4-TEP8-mtp 1P1D:L:2.0604:37357.4
TEP4-TP4-mtp 1P1D:L:1.9092:51923.9 1P2D:L:2.0146:36527.7 2P1D:W:0.3613:34954.8
TEP4-TP4.ICP-mtp 1P1D:L:1.9234:52310.3 1P2D:L:2.0196:36617.8 2P1D:W:0.3613:35223.2
TEP4-TP8-mtp 1P1D:L:2.0193:36612.2
TEP4.ICP-TEP4-mtp 1P1D:L:1.9200:51929.6 1P2D:L:2.0258:36527.9 2P1D:W:0.3614:34960.6
TEP4.ICP-TEP4.ICP-mtp 1P1D:L:1.9343:52315.0 1P2D:L:2.0308:36617.8 2P1D:W:0.3614:35228.5
TEP4.ICP-TEP8-mtp 1P1D:L:2.0717:37354.2
TEP4.ICP-TP4-mtp 1P1D:L:1.9197:51919.9 1P2D:L:2.0257:36524.8 2P1D:W:0.3614:34954.0
TEP4.ICP-TP4.ICP-mtp 1P1D:L:1.9339:52306.1 1P2D:L:2.0307:36614.9 2P1D:W:0.3614:35222.4
TEP4.ICP-TP8-mtp 1P1D:L:2.0303:36609.1
TP1.PP4-DEP1-mtp 1P1D:K:6.1805:62797.6 1P2D:K:2.9102:54022.4 1P3D:K:1.7697:48363.4 1P4D:K:1.1799:44395.2 1P5D:K:0.8293:41255.4 1P6D:W:0.7849:38704.8 1P7D:W:0.7849:36426.8 1P8D:W:0.7849:34252.2 2P1D:K:6.1952:34963.1 2P2D:K:2.9180:32482.3 2P3D:K:1.7754:30840.3 2P4D:K:1.1843:29658.1
TP1.PP4-DEP2-mtp 1P1D:W:0.7849:61678.4 1P2D:W:0.7849:48407.4 1P3D:W:0.7849:40538.8 1P4D:W:0.7849:34972.5 2P1D:K:0.5003:37100.0 2P2D:W:0.3944:32353.1
TP1.PP4-DEP4-mtp 1P1D:W:0.7849:52149.4 1P2D:W:0.7849:35825.7 2P1D:W:0.3944:34866.5
TP1.PP4-DEP8-mtp 1P1D:W:0.7849:36628.5
TP1.PP4-DP1-mtp 1P1D:K:7.4779:62797.6 1P2D:K:3.5211:54022.4 1P3D:K:2.1412:48363.4 1P4D:K:1.4275:44395.2 1P5D:K:1.0034:41255.4 1P6D:W:0.7849:38704.8 1P7D:W:0.7849:36426.8 1P8D:W:0.7849:34252.2 2P1D:K:7.4956:34963.1 2P2D:K:3.5305:32482.3 2P3D:K:2.1480:30840.3 2P4D:K:1.4329:29658.1
TP1.PP4-DP2-mtp 1P1D:W:0.7849:61595.4 1P2D:W:0.7849:48374.0 1P3D:W:0.7849:40517.2 1P4D:W:0.7849:34962.1 2P1D:K:0.5107:37049.8 2P2D:W:0.3944:32330.6
TP1.PP4-DP4-mtp 1P1D:W:0.7849:52040.8 1P2D:W:0.7849:35798.1 2P1D:W:0.3944:34793.3
TP1.PP4-DP8-mtp 1P1D:W:0.7849:36032.9
TP1.PP4-TEP1-mtp 1P1D:K:7.4620:62797.6 1P2D:K:3.5136:54022.4 1P3D:K:2.1366:48363.4 1P4D:K:1.4245:44395.2 1P5D:K:1.0013:41255.4 1P6D:W:0.7849:38704.8 1P7D:W:0.7849:36426.8 1P8D:W:0.7849:34252.2 2P1D:K:7.4796:34963.1 2P2D:K:3.5230:32482.3 2P3D:K:2.1434:30840.3 2P4D:K:1.4298:29658.1
TP1.PP4-TEP2-mtp 1P1D:W:0.7849:60214.3 1P2D:W:0.7849:48375.5 1P3D:W:0.7849:40966.5 1P4D:W:0.7849:35580.0 2P1D:K:0.5174:36213.1 2P2D:W:0.3944:32328.0
TP1.PP4-TEP4-mtp 1P1D:W:0.7849:52449.0 1P2D:W:0.7849:36903.5 2P1D:W:0.3944:35063.7
TP1.PP4-TEP4.ICP-mtp 1P1D:W:0.7849:52851.1 1P2D:W:0.7849:36999.3 2P1D:W:0.3944:35334.1
TP1.PP4-TEP8-mtp 1P1D:W:0.7849:37769.2
TP1.PP4-TP1-mtp 1P1D:K:7.4640:62797.6 1P2D:K:3.5146:54022.4 1P3D:K:2.1372:48363.4 1P4D:K:1.4249:44395.2 1P5D:K:1.0016:41255.4 1P6D:W:0.7849:38704.8 1P7D:W:0.7849:36426.8 1P8D:W:0.7849:34252.2 2P1D:K:7.4816:34963.1 2P2D:K:3.5240:32482.3 2P3D:K:2.1440:30840.3 2P4D:K:1.4302:29658.1
TP1.PP4-TP2-mtp 1P1D:W:0.7849:60203.6 1P2D:W:0.7849:48371.3 1P3D:W:0.7849:40964.2 1P4D:W:0.7849:35578.8 2P1D:K:0.5215:36206.6 2P2D:W:0.3944:32325.1
TP1.PP4-TP4-mtp 1P1D:W:0.7849:52439.0 1P2D:W:0.7849:36900.3 2P1D:W:0.3944:35057.3
TP1.PP4-TP4.ICP-mtp 1P1D:W:0.7849:52841.9 1P2D:W:0.7849:36996.3 2P1D:W:0.3944:35327.9
TP1.PP4-TP8-mtp 1P1D:W:0.7849:37002.6
TP2.PP2-TEP2-mtp 1P1D:L:1.7367:59675.4 1P2D:L:1.8598:47929.3 1P3D:L:1.9681:40576.1 1P4D:L:2.0508:35234.9 2P1D:K:0.5154:36111.9 2P2D:W:0.3805:32235.0
TP2.PP2-TP2-mtp 1P1D:L:1.7363:59665.0 1P2D:L:1.8596:47925.2 1P3D:L:1.9679:40573.9 1P4D:L:2.0507:35233.4 2P1D:K:0.5195:36105.5 2P2D:W:0.3805:32232.2
TP4-TEP4-mtp 1P1D:L:1.9292:51926.1 1P2D:L:2.0355:36525.3 2P1D:W:0.3625:34959.8
TP4-TEP4.ICP-mtp 1P1D:L:1.9435:52311.4 1P2D:L:2.0405:36615.2 2P1D:W:0.3625:35227.6
TP4-TEP8-mtp 1P1D:L:2.0816:37351.4
TP4-TP4-mtp 1P1D:L:1.9288:51916.4 1P2D:L:2.0354:36522.3 2P1D:W:0.3625:34953.1
TP4-TP4.ICP-mtp 1P1D:L:1.9432:52302.5 1P2D:L:2.0404:36612.3 2P1D:W:0.3625:35221.5
TP4-TP8-mtp 1P1D:L:2.0400:36606.5
TP4.ICP-TEP4-mtp 1P1D:L:1.9393:51922.2 1P2D:L:2.0462:36522.5 2P1D:W:0.3625:34959.0
TP4.ICP-TEP4.ICP-mtp 1P1D:L:1.9537:52307.4 1P2D:L:2.0512:36612.4 2P1D:W:0.3625:35226.8
TP4.ICP-TEP8-mtp 1P1D:L:2.0924:37348.3
TP4.ICP-TP4-mtp 1P1D:L:1.9389:51912.6 1P2D:L:2.0460:36519.5 2P1D:W:0.3625:34952.3
TP4.ICP-TP4.ICP-mtp 1P1D:L:1.9534:52298.5 1P2D:L:2.0510:36609.4 2P1D:W:0.3625:35220.7
TP4.ICP-TP8-mtp 1P1D:L:2.0507:36603.6
"""


def _rows() -> dict:
    """`M31_C64` as `_cell` takes it."""
    stated = {}
    for line in M31_C64.strip().splitlines():
        pair, *rows = line.split()
        held = stated[pair] = {}
        for row in rows:
            counts, check, ratio, tput = row.split(":")
            x, y = map(int, counts.removesuffix("D").split("P"))
            held[(x, y)] = ({CHECK[check]: float(ratio)}, float(tput) / 1e3)
    return stated


def _walked(meets_at: float, margins: dict = CASE, lanes=LANES, client=AIPERF):
    """The case's cell under `margins` and `lanes`, its first round's third
    point meeting the SLO at `meets_at`, each other point missing at 50,000 a
    GPU, each run by `client`, walked to its end: the cell, its outcomes and
    its rounds after the first."""
    cell = _cell(_rows(), lanes, BUDGET, margins=margins)
    first = _keys(cell.plan())
    outcomes = {k: (False, 50e3, client) for k in first} | {
        first[2]: (True, meets_at, client)
    }
    later = []
    while taken := cell.plan(outcomes):
        later.append(taken)
        outcomes |= {k: (False, 50e3, client) for k in _keys(taken)}
    return cell, outcomes, later


def test_the_closed_loop_bound_and_a_deployment_s_bounds_under_stated_margins():
    assert bounds.closed_loop(LANES, 12) == pytest.approx(40_887, abs=1)
    assert bounds.closed_loop(LANES, 6, 0.048) == pytest.approx(85_699, abs=1)
    held = bounds.bound(LANES, 8, 44_395.2, 1.18, CASE)
    assert held == pytest.approx((64_274, 53_851, 1.18), abs=1)
    assert held.least == held.estimate
    assert bounds.within(1.19, CASE) and not bounds.within(1.20, CASE)
    roofline = CASE | {"roofline": CASE["roofline"]._replace(value=0.2)}
    mu, itl = bounds.lowered(1e5, [0.01, 0.02], roofline)
    assert (mu, itl) == pytest.approx((1.25e5, [0.008, 0.016]))


def test_at_b_star_59505_b1_skips_levels_9_to_12_b3_level_8_s_1p2d_and_1p4d(
    tmp_path,
):
    cell, outcomes, later = _walked(59_505.0)

    assert cell.levels == [6, 8, 9, 10, 11, 12]
    # Twenty open at B*: level 6's eight and level 8's twelve 1P1D. B* meets
    # at level 6, the least, so the walk takes the estimate's order, twelve,
    # three a round, then stops at the ceiling.
    assert [len(r) for r in [cell.rounds[0], *later]] == [3, 3, 3, 3]
    assert {t.why.split(", ")[-1] for r in later for t in r} == {"the estimate's order"}
    assert len(cell.planned()) == 12 and cell.plan(outcomes) == ()
    record = _plain(cell.record(outcomes))
    best = "TP1.PP4-DP2-mtp-1p1d-c64"
    assert record["best"] == best and record["ceiling"]["points"] == 12
    skipped = {r["gpus"]: r for r in record["skipped_levels"]}
    assert sorted(skipped) == [9, 10, 11, 12]
    assert skipped[9] == {
        "gpus": 9,
        "C": 64,
        "Z": 18.474,
        "ISL": 140594.2,
        "OSL": 1032.1,
        "margin": 0.048,
        "bound": pytest.approx(57_133, abs=1),
        "best": best,
        "unproven": False,
    }
    left = record["not_simulated"]
    why = {r["point"]: r["why"] for r in left}
    ceiling = "open at the 12-point ceiling, not proven: its bound "
    opened = [r for r in left if why[r["point"]].startswith(ceiling)]
    shown = record["simulated"] + opened
    assert len(shown) == 20
    assert {(r["gpus"], r["counts"]["decode"]) for r in shown} == {(6, 1), (8, 1)}
    by_b3 = [r for r in left if why[r["point"]].startswith("its bound")]
    assert sorted((r["counts"]["decode"], r["layouts"]["decode"]) for r in by_b3) == [
        (2, d) for d in ("DEP2", "DEP2", "DP2", "DP2", "TEP2", "TEP2", "TP2", "TP2")
    ] + [(4, "DEP1"), (4, "DEP1")]
    assert all(r["gpus"] == 8 and r["bounds"]["estimate"] <= 59_505 for r in by_b3)
    at_118 = [r for r in by_b3 if r["counts"]["decode"] == 4]
    assert {round(r["ratios"]["decode KV"], 2) for r in at_118} == {1.18}
    by_b1 = [r for r in left if why[r["point"]].startswith("level ")]
    assert {r["gpus"] for r in by_b1} == {9, 10, 11, 12}
    past = [r for r in left if why[r["point"]].startswith("past 1 + s, 1.19: ")]
    assert len(opened) + len(by_b3) + len(by_b1) + len(past) == len(left)
    assert {5, 7} <= {r["gpus"] for r in past}
    assert not [r for r in left if r["gpus"] in (5, 7) and r not in past]
    assert record["violations"] == []
    assert record["margins"]["stability"]["value"] == 0.19
    # The ceiling's lines: level 8's eight 1P1D open, highest bound first,
    # then each level's counts.
    said = _said(cell, outcomes, tmp_path)
    at = said.index(
        "the walk stopped at the 12-point ceiling: each open deployment is not proven"
    )
    assert said[at + 1] == f"  8 open, each bound above B*, {best}'s, highest first:"
    listed = said[at + 2 : at + 10]
    assert listed[0] == "    TP1.PP4-TEP4-mtp-1p1d-c64, level 8: 63,621"
    assert listed[-1] == "    TEP1.PP4-DP4-mtp-1p1d-c64, level 8: 63,125"
    assert {p.split(",")[0].strip() for p in listed} == {
        r["point"] for r in opened if r["gpus"] == 8
    }
    assert said[at + 10 : at + 16] == [
        "  level 6: 8 simulated, 1 met, none open",
        "  level 8: 4 simulated, none met, 8 open, bounds 63,125 to 63,621",
        *(f"  level {g}: none simulated, none open" for g in (9, 10, 11, 12)),
    ]


def test_a_deployment_at_ratio_1_20_is_skipped_past_1_plus_s():
    rows = _rows()
    rows["TP1.PP4-DEP1-mtp"][(1, 4)] = ({"decode KV": 1.20}, 44.3952)
    cell = _cell(rows, LANES, BUDGET, margins=CASE)

    (held,) = [
        r
        for r in _plain(cell.record({}))["not_simulated"]
        if r["point"] == "TP1.PP4-DEP1-mtp-1p4d-c64"
    ]
    assert held["why"] == "past 1 + s, 1.19: decode KV 1.20"
    assert "bounds" not in held


@pytest.mark.parametrize(
    "meets_at, estimate, passed, unproven",
    [
        (75_000.0, 0.213, {"estimate"}, {6}),
        (90_000.0, 0.213, {"closed-loop", "estimate"}, {6, 8, 9, 10, 11, 12}),
        # Past its closed-loop bound alone: each skip its estimate's bound
        # also makes stands.
        (86_000.0, 0.5, {"closed-loop"}, {6}),
    ],
)
def test_a_level_6_point_meeting_at_75000_ends_the_walk_and_a_bound_passed_marks_its_skips(
    meets_at, estimate, passed, unproven
):
    margins = CASE | {"estimate": CASE["estimate"]._replace(value=estimate)}
    cell, outcomes, later = _walked(meets_at, margins)

    # B* at 75,000 passes level 8's B1 x 1.048, 64,274, and every bound left
    # at level 6, at most 74,714: the walk ends after its first plan.
    assert later == [] and len(cell.planned()) == 3
    record = _plain(cell.record(outcomes))
    point = "TP1.PP4-DP2-mtp-1p1d-c64"
    violated = {v["bound"]: v for v in record["violations"]}
    assert set(violated) == passed and {v["point"] for v in violated.values()} == {
        point
    }
    if "estimate" in passed:
        held = violated["estimate"]
        assert held["value"] == pytest.approx(61_595.4 * 1.213, abs=1)
        assert held["ratio"] == pytest.approx(meets_at / (61_595.4 * 1.213))
    # A skip is unproven where a point passed each of its bounds at most B*.
    skips = [r for r in record["not_simulated"] if "unproven" in r]
    assert skips and all(r["unproven"] == (r["gpus"] in unproven) for r in skips)
    assert all(r["why"].endswith(", unproven") == r["unproven"] for r in skips)
    assert all(
        r["unproven"] == ("closed-loop" in passed) for r in record["skipped_levels"]
    )


def _said(cell, outcomes: dict, out) -> list[str]:
    """The cell's lines (`results.cells`) into `out`, each simulated point's
    row its outcome in `outcomes`, its other metrics unstated."""
    rows = [
        dict.fromkeys(results.METRICS)
        | {
            "point": cell.named(k),
            "slo_met": met,
            "slo_mark": "met" if met else "missed",
            "refusal": None,
            "throughput per GPU": got,
            "client": client,
        }
        for k, (met, got, client) in outcomes.items()
    ]
    return results.cells({cell.concurrency: cell}, {"rows": rows}, out)


@pytest.mark.parametrize("concurrency", [64, 63])
def test_at_c_64_both_bounds_skip_and_below_it_neither(tmp_path, concurrency):
    lanes = LANES._replace(concurrency=concurrency)
    cell, outcomes, later = _walked(75_000.0, lanes=lanes)

    record = _plain(cell.record(outcomes))
    left = {r["point"]: r for r in record["not_simulated"]}
    whys = {r["why"] for r in left.values() if not r["why"].startswith("past 1 + s")}
    said = _said(cell, outcomes, tmp_path)
    cut = (
        "below c = 64, the least concurrency their margins were measured at,"
        " neither the closed-loop nor the estimate's bound skips anything"
    )
    if concurrency == 64:
        # B* at 75,000 passes level 8's B1 and up, 64,274, and level 6's
        # estimate's bounds, at most 74,714: the walk ends after round 1.
        assert later == [] and len(cell.planned()) == 3 and record["bounded"]
        assert [r["gpus"] for r in record["skipped_levels"]] == [8, 9, 10, 11, 12]
        assert {w.split(" ")[0] for w in whys} == {"level", "its"}
        assert [v["bound"] for v in record["violations"]] == ["estimate"]
        assert cut not in said
        return
    # Neither bound skips: the walk takes the estimate's order to the ceiling,
    # and the point past its estimate's bound marks nothing.
    assert [len(r) for r in [cell.rounds[0], *later]] == [3, 3, 3, 3]
    assert len(cell.planned()) == 12 and not record["bounded"]
    assert record["skipped_levels"] == record["violations"] == []
    assert whys == {"open at the 12-point ceiling, not proven: no bound below c = 64"}
    held = left["TP1.PP4-DEP4-mtp-1p1d-c63"]
    assert "bounds" not in held and held["estimate"] == pytest.approx(52_149.4)
    assert said[6] == cut
    assert any(line.endswith("; estimated 52,149 a GPU") for line in said)
    at = said.index(
        "the walk stopped at the 12-point ceiling: each open deployment is not proven"
    )
    # Each deployment within 1 + s not simulated is open, by its estimate.
    assert said[at + 1] == (
        "  140 open, no bound below c = 64, each with its estimate, highest first:"
    )
    assert said[at + 2] == "    TP1.PP4-TEP4-mtp-1p1d-c63, level 8: 52,449"
    assert said[at + 142 : at + 145] == [
        "  level 6: 8 simulated, 1 met, none open",
        "  level 8: 4 simulated, none met, 18 open, estimates 44,395 to 52,449",
        "  level 9: none simulated, 8 open, estimates 41,255 to 41,255",
    ]


@pytest.mark.parametrize("concurrency, state", [(64, "bounded out"), (63, "open")])
def test_a_layout_lacking_a_law_is_bounded_out_at_c_64_and_open_below_it(
    concurrency, state
):
    # D DEP4's highest bound, its 1P1D's estimate's, 63,257, is below B*.
    cell = _cell(_rows(), LANES._replace(concurrency=concurrency), margins=CASE)
    pair = "TP1.PP4-DEP4-mtp"
    states = {pair: {"state": "missing a law", "why": [], "made_by": ["calibrate"]}}
    lack = results.Lacking(cell, {}, {pair: {"decode": "DEP4"}}, states, BUDGET)

    (one,) = results._unlaid(lack, "TP1.PP4-DP2-mtp-1p1d-c64", 75_000.0)

    assert one["state"] == state
    assert one["point"] == f"{pair}-1p1d-c{concurrency}"
    assert ("bound" in one) is (concurrency == 64)
    if concurrency == 63:
        assert results._unlaid_lines([one])[1] == (
            f"  decode DEP4: open, no bound below c = 64, at {one['point']}; its"
            f" pair {pair}, missing a law:"
        )


#: Why neither bound skips at c = 64 where the points ran another client than
#: the margins' `AIPERF`, or the first point states none.
UNBOUND = {
    "0.12.0": f"under aiperf 0.12.0, the margins' {AIPERF}",
    None: f"with TP1.PP4-DEP2-mtp-1p1d-c64 stating no aiperf version, the margins'"
    f" {AIPERF}",
}


@pytest.mark.parametrize("client", list(UNBOUND), ids=["aiperf 0.12.0", "none"])
def test_a_cell_whose_points_ran_another_client_or_state_none_skips_nothing(
    tmp_path, client
):
    cell, outcomes, later = _walked(75_000.0, client=client)

    # As below c = 64: the walk takes the estimate's order to the ceiling, and
    # B* past its estimate's bound marks nothing.
    unbound = UNBOUND[client]
    record = _plain(cell.record(outcomes))
    assert [len(r) for r in [cell.rounds[0], *later]] == [3, 3, 3, 3]
    assert not record["bounded"] and record["unbound"] == unbound
    assert record["skipped_levels"] == record["violations"] == []
    whys = {r["why"] for r in record["not_simulated"]}
    opened = f"open at the 12-point ceiling, not proven: no bound {unbound}"
    assert {w for w in whys if not w.startswith("past 1 + s")} == {opened}
    said = _said(cell, outcomes, tmp_path)
    assert said[1:7] == [
        "the margins in force:",
        *(
            f"  {k} {m.value:g}: worst stated, a test; a test; client aiperf {AIPERF}"
            for k, m in CASE.items()
            if k != "roofline"
        ),
        "  roofline 0: worst stated, a test; a test; no client",
        (
            f"no bound {unbound}: neither the closed-loop nor the estimate's bound"
            " skips anything"
        ),
    ]
    at = said.index(
        "the walk stopped at the 12-point ceiling: each open deployment is not proven"
    )
    assert said[at + 1] == (
        f"  140 open, no bound {unbound}, each with its estimate, highest first:"
    )


def test_a_layout_lacking_a_law_is_open_where_the_cell_s_points_ran_another_client():
    # At c = 64 under the margins' client D DEP4 is bounded out at B* 75,000.
    cell = _cell(_rows(), LANES, margins=CASE)
    pair, best = "TP1.PP4-DEP4-mtp", ("TP1.PP4-DP2-mtp", (1, 1))
    states = {pair: {"state": "missing a law", "why": [], "made_by": ["calibrate"]}}
    lack = results.Lacking(cell, {}, {pair: {"decode": "DEP4"}}, states, BUDGET)

    (one,) = results._unlaid(
        lack, cell.named(best), 75_000.0, {best: (True, 75_000.0, "0.12.0")}
    )

    assert (one["state"], one["point"]) == ("open", f"{pair}-1p1d-c64")
    assert "bound" not in one
    assert results._unlaid_lines([one])[1] == (
        f"  decode DEP4: open, no bound {UNBOUND['0.12.0']}, at {one['point']}; its"
        f" pair {pair}, missing a law:"
    )
