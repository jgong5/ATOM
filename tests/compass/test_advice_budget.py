# SPDX-License-Identifier: MIT
"""`compass advice` on a budget space: phase one's layouts, each pair of the
searchable ones started once as a `pd` candidate, and each concurrency's
cell simulated in rounds across the pairs, at most 12 points; the cell's
record in ``sizing.json``, holding no metric, and its lines, joined with the
result rows, the last naming the points meeting the SLO with the most
throughput per GPU, or that none meets it; no answer, recommendation or
runner-up; and an SLO-only rerun.

The resolution is `test_advice_check_layouts`' (TP alone), the starts and
the simulation `test_advice_sizing`'s: each start under the probe leaves its
ranks' size records, and each point's TTFT p90 is its shape's multiple of
`TTFT` (`SCALES`). The budget is 3 GPUs on one node, so each layout takes at
most 2, and TP1 and TP2 have readings: three pairs, TP2 with TP2 past it.
"""

import json

import pytest
import test_advice_sizing
from test_advice_cell import _margins
from test_advice_check import starts, stubbed  # noqa: F401  (a fixture)
from test_advice_check_layouts import (  # noqa: F401  (resolving is a fixture)
    budget_space,
    resolving,
    tp_alone,
)
from test_advice_results import TTFT
from test_advice_roofline import walked  # noqa: F401  (a fixture)
from test_advice_sizing import C, sizing  # noqa: F401  (a fixture)
from test_memory_readings import publish_readings

from atom.compass import cli
from compass.engines.atom.advice import check
from compass.engines.atom.runner.overrides import SIZE_PROBE
from compass.tools.advice import __main__ as advice
from compass.tools.advice import bounds, results, simulate

#: The words no budget search prints.
PICKS = ("answer", "recommend", "runner-up")


@pytest.fixture
def budgeted(tmp_path, monkeypatch, stubbed, resolving, sizing):  # noqa: F811
    """`sizing`'s starts and simulation over `resolving`'s layouts, TP1's and
    TP2's readings published, the margins in force stated."""
    monkeypatch.setattr(bounds, "MARGINS", _margins())
    for tp in ("1", "2"):
        publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", tp]))
    return sizing


def advise(tmp_path, slo: float, *flags) -> dict:
    """`compass advice` on the budget space at concurrency `C`, TTFT p90 at
    most `slo` times `TTFT`, into ``out``; the results it writes."""
    budget_space(
        tmp_path,
        slo={"max_ttft_p90_s": slo * TTFT},
        workload={
            "traces": str(tmp_path / "traces.jsonl"),
            "select": "agentx",
            "concurrency": [C],
        },
    )
    cli.main(["advice", str(tmp_path / "space.json"), str(tmp_path / "out"), *flags])
    return json.loads((tmp_path / "out" / results.RESULTS).read_text())


def most(rows: dict, *named: str) -> str:
    """The cell's last line naming `named`, each a 3-GPU deployment of the
    pair TP1-TP1, its row in `rows`."""
    tied = ", tied" if len(named) > 1 else ""
    return f"the most throughput per GPU meeting the SLO{tied}: " + "; ".join(
        f"{p}: {p.split('-')[2].upper()} P TP1 + D TP1, 3 of 3 GPUs, throughput per "
        f"GPU {results._shown(rows[p], 'throughput per GPU')} tok/s/GPU, p90 TTFT "
        f"{results._shown(rows[p], 'p90 TTFT')} s"
        for p in named
    )


def cell_lines(printed: str) -> list[str]:
    """The cell's lines, from ``cell c8 ...`` to the SLO's line."""
    said = printed.splitlines()
    first = next(
        k for k, line in enumerate(said) if line.startswith(f"cell c{C} within")
    )
    last = next(k for k in range(first, len(said)) if said[k].startswith("SLO: "))
    return said[first:last]


def test_a_budget_space_starts_each_pair_once_and_walks_its_cell_in_rounds(
    tmp_path, budgeted, resolving, capsys  # noqa: F811
):
    out = tmp_path / "out"

    held = advise(tmp_path, slo=2.5)

    # Phase one's searchable layouts paired within the budget, each started once.
    listed = json.loads((out / check.LAYOUTS).read_text())
    assert listed["pairs"] == {
        pair: {"state": "searchable", "why": []}
        for pair in ("TP1-TP1", "TP1-TP2", "TP2-TP1")
    }
    priced = [s for s in starts(tmp_path) if SIZE_PROBE in s["env"]]
    assert len(priced) == 3
    # Each layout resolved once and classified once, phase two included.
    generated = sum(len(laid) for laid in listed["sides"].values())
    assert len(resolving.resolved) == generated
    searchable = [
        o
        for laid in listed["sides"].values()
        for o in laid
        if o["state"] == "searchable"
    ]
    assert len(resolving.walked.calls) == len(searchable) == 4
    # The cell: the walk's first round, the three highest estimates. 2P1D
    # meets, its throughput per GPU past level 3's closed-loop bound, which
    # skips the level: the walk ends there.
    record = json.loads((out / results.SIZING).read_text())[f"c{C}"]
    assert record["levels"] == [2, 3]
    assert record["rounds"] == [
        [
            ["TP1-TP1-1p1d-c8", "level 2, N*"],
            ["TP1-TP1-2p1d-c8", "level 3"],
            ["TP1-TP1-1p2d-c8", "level 3"],
        ]
    ]
    assert record["best"] == "TP1-TP1-2p1d-c8"
    assert [s["gpus"] for s in record["skipped_levels"]] == [2, 3]
    assert {r["why"].split(" at most ")[0] for r in record["not_simulated"]} == {
        f"level 3's closed-loop bound {record['skipped_levels'][1]['bound']:,.0f}"
    }
    ran = [p for r in record["rounds"] for p, _ in r]
    # A budget space lists no point of its own: each round's points run apart.
    assert [r for r in budgeted["ran"] if r] == [
        [p for p, _ in r] for r in record["rounds"]
    ]
    assert len(ran) <= 12 and len(ran) == len(set(ran))
    assert [r["point"] for r in held["rows"]] == ran
    assert [one["point"] for one in record["simulated"]] == ran
    assert record["simulated"][0]["placement"] == [["P", "D"]]
    assert record["simulated"][0]["layouts"] == {"prefill": "TP1", "decode": "TP1"}
    assert set(record["pairs"]) == {"TP1-TP1", "TP1-TP2", "TP2-TP1"}
    left = {r["point"] for r in record["not_simulated"]}
    assert left | set(ran) == {
        "TP1-TP1-1p1d-c8",
        "TP1-TP1-2p1d-c8",
        "TP1-TP1-1p2d-c8",
        "TP1-TP2-1p1d-c8",
        "TP2-TP1-1p1d-c8",
    }
    assert all(r["why"] for r in record["not_simulated"])
    # sizing.json holds no metric and no mark.
    text = json.dumps(record)
    assert not [m for m in [*results.METRICS, "slo_mark", "slo_met"] if m in text]
    # The lines: each simulated deployment of the budget with its checks,
    # its row's metrics and SLO mark; each pair's inputs with their sources.
    said = cell_lines(capsys.readouterr().out)
    assert said[0] == f"cell c{C} within 3 GPUs on 1 nodes: levels 2, 3"
    assert "pair TP1-TP2:" in said
    assert any(
        line.startswith("    prefill kv: ") and "size records" in line for line in said
    )
    first = said.index("simulated, in the order the rounds ran them:") + 1
    assert said[first].startswith(
        "  TP1-TP1-1p1d-c8: 1P1D P TP1 + D TP1, 2 of 3 GPUs, node 0: P, D; "
    )
    assert said[first].endswith(" binds")
    assert said[first + 1].startswith("    throughput per GPU ")
    assert " SLO mark p90 TTFT " in said[first + 1]
    words = "\n".join(said).lower()
    assert not [w for w in PICKS if w in words]
    marks = {r["point"]: r["slo_mark"] for r in held["rows"]}
    assert marks["TP1-TP1-1p1d-c8"] != "met"
    # The last line: 2P1D, the one point meeting the SLO.
    assert [p for p, m in marks.items() if m == "met"] == ["TP1-TP1-2p1d-c8"]
    assert said[-1] == most({r["point"]: r for r in held["rows"]}, "TP1-TP1-2p1d-c8")


def test_a_cell_s_last_line_names_every_point_tied_at_the_most_throughput_per_gpu(
    tmp_path, budgeted, monkeypatch, capsys
):
    # 1P2D runs as 2P1D does: both meet the SLO, at one throughput per GPU.
    scales = test_advice_sizing.SCALES | {"1p2d": test_advice_sizing.SCALES["2p1d"]}
    monkeypatch.setattr(test_advice_sizing, "SCALES", scales)

    held = advise(tmp_path, slo=2.5)

    rows = {r["point"]: r for r in held["rows"]}
    tied = [p for p, r in rows.items() if r["slo_mark"] == "met"]
    assert sorted(tied) == ["TP1-TP1-1p2d-c8", "TP1-TP1-2p1d-c8"]
    assert len({rows[p]["throughput per GPU"] for p in tied}) == 1
    said = cell_lines(capsys.readouterr().out)
    assert said[-1] == most(rows, *tied)
    assert not [w for w in PICKS if w in "\n".join(said).lower()]


def test_a_cell_with_nothing_stable_says_none_meets_and_names_its_lowest_ttft(
    tmp_path, budgeted, monkeypatch, capsys
):
    # A hundred blocks a rank: each cache's sessions far past what it holds.
    rank = test_advice_sizing.rank
    monkeypatch.setattr(
        test_advice_sizing, "rank", lambda *a, **k: rank(*a, **k | {"blocks": 100})
    )

    held = advise(tmp_path, slo=0.5)

    record = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    assert record["levels"] == [] and record["none_meets"] is True
    (frontier,) = record["rounds"]
    assert {why for _, why in frontier} == {"the frontier"} and len(frontier) <= 3
    said = cell_lines(capsys.readouterr().out)
    assert (
        said[0] == f"cell c{C} within 3 GPUs on 1 nodes: no level, no deployment stable"
    )
    ttft = {r["point"]: r["p90 TTFT"] for r in held["rows"]}
    low = min(ttft, key=ttft.get)
    assert said[-1] == (
        "no simulated point meets the SLO: the lowest TTFT p90 with no refusal, "
        f"{results._shown({'p90 TTFT': ttft[low]}, 'p90 TTFT')} s, is {low}'s"
    )
    assert not [w for w in PICKS if w in "\n".join(said).lower()]


def test_an_slo_only_rerun_starts_no_pair_and_simulates_only_what_its_rounds_add(
    tmp_path, budgeted, resolving, capsys  # noqa: F811
):
    # None meets: the walk takes every deployment, in two rounds.
    advise(tmp_path, slo=0.5)
    started, ran, resolved = (
        len(starts(tmp_path)),
        len(budgeted["ran"]),
        len(resolving.resolved),
    )
    before = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    assert [len(r) for r in before["rounds"]] == [3, 2]
    capsys.readouterr()

    held = advise(tmp_path, slo=100.0)

    printed = capsys.readouterr().out
    assert "nothing checked, each cell's rounds planned again" in printed
    assert len(starts(tmp_path)) == started and len(resolving.resolved) == resolved
    record = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    # Now the first round's points meet: 2P1D's B* skips level 3 and the walk
    # stops there, nothing more run.
    assert record["rounds"] == before["rounds"][:1]
    assert [r for r in budgeted["ran"][ran:] if r] == []
    assert [r["slo_mark"] for r in held["rows"]] == ["met"] * 3
    said = cell_lines(printed)
    assert "SLO mark met" in "\n".join(said)
    assert said[-1].startswith(
        "the most throughput per GPU meeting the SLO: TP1-TP1-2p1d-c8: 2P1D P TP1 + "
        "D TP1, 3 of 3 GPUs, throughput per GPU "
    )


def test_layouts_alone_writes_phase_one_and_starts_nothing(tmp_path, budgeted):
    budget_space(tmp_path)
    cli.main(
        ["advice", str(tmp_path / "space.json"), str(tmp_path / "out"), "--layouts"]
    )

    out = tmp_path / "out"
    assert (out / check.LAYOUTS).is_file()
    assert starts(tmp_path) == [] and budgeted["ran"] == []
    for name in (
        advice.CANDIDATES,
        simulate.SIMULATED,
        results.RESULTS,
        results.SIZING,
    ):
        assert not (out / name).exists()
