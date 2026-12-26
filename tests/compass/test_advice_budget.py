# SPDX-License-Identifier: MIT
"""`compass advice` on a budget space: phase one's layouts, each pair of the
searchable ones started once as a `pd` candidate, and each concurrency's
cell simulated in rounds across the pairs, at most 12 points; the cell's
record in ``sizing.json``, holding no metric, and its lines, joined with the
result rows, the last naming the points meeting the SLO with the most
throughput per GPU, or that none meets it; no answer, recommendation or
runner-up; and an SLO-only rerun. Under step linear laws with ``--roofline``,
the same space's search on the step roofline in ``roof``, each pair with a
side lacking a law gets its side pair's command and no start, and each such
layout is bounded from that search's starts: open, bounded out, past 1 + s
or, with no start, without a bound.

The resolution is `test_advice_check_layouts`' (TP alone), the starts and
the simulation `test_advice_sizing`'s: each start under the probe leaves its
ranks' size records, and each point's TTFT p90 is its shape's multiple of
`TTFT` (`SCALES`). The budget is 3 GPUs on one node, so each layout takes at
most 2, and TP1 and TP2 have readings: three pairs, TP2 with TP2 past it.
"""

import json
import shutil
from types import SimpleNamespace

import pytest
import test_advice_sizing
from test_advice_calibrating import _config
from test_advice_cell import AIPERF, BUDGET, _cell, _lanes, _margins
from test_advice_check import starts, stubbed  # noqa: F401  (a fixture)
from test_advice_check_layouts import (  # noqa: F401  (resolving is a fixture)
    budget_space,
    resolving,
    tp_alone,
)
from test_advice_results import TTFT
from test_advice_reuse import stored
from test_advice_roofline import walked  # noqa: F401  (a fixture)
from test_advice_size_inputs import rank, rows
from test_advice_sizing import C, sizing  # noqa: F401  (a fixture)
from test_memory_readings import publish_readings

from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.engines.atom.drive import lacking
from compass.engines.atom.runner.overrides import SIZE_PROBE
from compass.tools import cli
from compass.tools.advice import __main__ as advice
from compass.tools.advice import bounds, results, simulate, size, space

#: The words no budget search prints.
PICKS = ("answer", "recommend", "runner-up")


@pytest.fixture
def budgeted(tmp_path, monkeypatch, stubbed, resolving, sizing):  # noqa: F811
    """`sizing`'s starts and simulation over `resolving`'s layouts, TP1's and
    TP2's readings published, the margins in force stated, the bounds
    skipping from `C` up."""
    monkeypatch.setattr(bounds, "MARGINS", _margins())
    monkeypatch.setattr(bounds, "BOUNDED_FROM", C)
    for tp in ("1", "2"):
        publish_readings(tmp_path / "store", tp_alone(stubbed.config, ["-tp", tp]))
    return sizing


def spaced(tmp_path, slo: float, **fields) -> None:
    """The budget space at concurrency `C`, TTFT p90 at most `slo` times
    `TTFT`, with `fields`, in ``space.json``."""
    budget_space(
        tmp_path,
        slo={"max_ttft_p90_s": slo * TTFT},
        workload={
            "traces": str(tmp_path / "traces.jsonl"),
            "select": "agentx",
            "concurrency": [C],
        },
        **fields,
    )


def advise(tmp_path, slo: float, *flags, out="out", **fields) -> dict:
    """`compass advice` on the `spaced` budget space into `out`; the results
    it writes."""
    spaced(tmp_path, slo, **fields)
    cli.main(["advice", str(tmp_path / "space.json"), str(tmp_path / out), *flags])
    return json.loads((tmp_path / out / results.RESULTS).read_text())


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
            ["TP1-TP1-1p1d-c8", "level 2, N*, the estimate's three"],
            ["TP1-TP1-2p1d-c8", "level 3, the estimate's three"],
            ["TP1-TP1-1p2d-c8", "level 3, the estimate's three"],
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
    # Each deployment skipped by a bound with its estimate, the bound's input.
    skipped = said[said.index("not simulated, each with why:") + 1 : -1]
    assert len(skipped) == 2 and all(" a GPU" in line for line in skipped)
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
    assert said[0] == (
        f"cell c{C} within 3 GPUs on 1 nodes: no level, none within 1 + s, 1.00"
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


#: A decode rank's price of its first row under the probe, as a multiple of
#: the fixture's rows: 6 s, which the replay's 8 output tokens take to about
#: its 50 s idle, so the estimate falls below the closed-loop bound.
SLOW = 600


def law(tmp_path, config) -> None:
    """TP1's law in the store, resolved from `config`, its prefill side's host
    laws holding a relay: under step linear laws TP1 is searchable on each
    side, and TP2 lacks a law."""
    tp1 = tp_alone(config, ["-tp", "1"])
    stored(tmp_path, SimpleNamespace(config=tp1), relay=True)


def started(monkeypatch, pair: str, refused: str | None = None, **record) -> None:
    """Each start of `pair`'s point under the probe refused with `refused`,
    or leaving its decode rank's size record priced `SLOW` times the
    fixture's, with `record`'s fields over the fixture's."""
    start = check._started

    def starting(command, env, at):
        said = start(command, env, at)
        if SIZE_PROBE not in env or at.name != f"{pair}-c{C}":
            return said
        if refused:
            return refused
        (decode,) = at.glob("now-engine-D-*.size.json")
        wide = {"blocks": 10**7, "max_num_seqs": 64} | record
        decode.write_text(json.dumps(rank("D", rows(SLOW), **wide)))
        return said

    monkeypatch.setattr(check, "_started", starting)


def bounded(tmp_path, slo: float, capsys) -> list[str]:
    """The budget space searched on the step roofline into ``roof``, then
    under step linear laws into ``out`` with ``--roofline roof``, the side
    pairs' calibration config stated; the second search's cell lines."""
    config = _config(tmp_path)
    advise(tmp_path, slo, out="roof", calibration_config=config)
    capsys.readouterr()
    # The size records each start under the probe leaves are written anew.
    shutil.rmtree(tmp_path / "records")
    roofline = ("--roofline", str(tmp_path / "roof"))
    linear = compass_run.STEP_LINEAR
    advise(tmp_path, slo, *roofline, backend=linear, calibration_config=config)
    return cell_lines(capsys.readouterr().out)


def unlaid(tmp_path) -> list[dict]:
    """Each layout lacking a law in the cell's record, as `results.cells`
    orders them."""
    return json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"][
        "lacking"
    ]


def shown(said: list[str]) -> list[str]:
    """The lines of the layouts lacking a law, after their heading, before
    the cell's last line."""
    first = said.index(
        "each layout lacking a law, at step roofline prices lowered by its margin:"
    )
    return said[first + 1 : -1]


@pytest.mark.parametrize("lawful", [False, True], ids=["no law", "TP1's law"])
def test_with_roofline_each_layout_lacking_a_law_is_open_by_bound_or_bounded_out(
    tmp_path, budgeted, stubbed, monkeypatch, capsys, lawful  # noqa: F811
):
    """With no law, no pair is walked and each layout is open, the highest
    bound first; with TP1's, B* is TP1-TP1's 2P1D, and of TP2's layouts the
    prefill's bound passes it, the decode's, at a decode six times as slow,
    does not. At a roofline margin of 0.5 each pair's step prices are half
    the step roofline search's."""
    margins = _margins(closed=10.0, estimate=2.0)
    margins["roofline"] = margins["roofline"]._replace(value=0.5)
    monkeypatch.setattr(bounds, "MARGINS", margins)
    started(monkeypatch, "TP1-TP2")
    if lawful:
        law(tmp_path, stubbed.config)

    said = bounded(tmp_path, 2.5, capsys)

    laid = unlaid(tmp_path)
    held = json.loads((tmp_path / "out" / results.RESULTS).read_text())
    rows = {r["point"]: r for r in held["rows"]}
    if lawful:
        star = rows["TP1-TP1-2p1d-c8"]["throughput per GPU"]
        assert [(o["side"], o["layout"], o["state"]) for o in laid] == [
            ("prefill", "TP2", "open"),
            ("decode", "TP2", "bounded out"),
        ]
        assert laid[0]["bound"] > star >= laid[1]["bound"]
        assert said[0] == f"cell c{C} within 3 GPUs on 1 nodes: levels 2, 3"
        assert said[-1] == most(rows, "TP1-TP1-2p1d-c8")
    else:
        assert {o["state"] for o in laid} == {"open"}
        assert {(o["side"], o["layout"]) for o in laid} == {
            (side, tp) for side in ("prefill", "decode") for tp in ("TP1", "TP2")
        }
        assert said[0] == f"cell c{C} within 3 GPUs on 1 nodes: no pair searchable"
        assert (
            said[-1] == "no simulated point meets the SLO, and none ran with no refusal"
        )
    opened = [o for o in laid if o["state"] == "open"]
    assert [o["bound"] for o in opened] == sorted(
        (o["bound"] for o in opened), reverse=True
    )
    # Each open layout's line: its highest bound and the deployment holding
    # it, then its pair's side pair calibration command, starting none.
    lines = shown(said)
    for one in opened:
        at = lines.index(
            f"  {one['side']} {one['layout']}: open, highest bound {one['bound']:,.0f}"
            f" at {one['point']} (closed-loop {one['closed-loop']:,.0f}, estimate"
            f" {one['estimate']:,.0f}); its pair {one['pair']}, missing a law:"
        )
        assert str(lacking.PAIR_CALIBRATE) in lines[at + 1]
    left = tmp_path / "out" / check.STARTS
    assert not [p for p in ("TP1-TP2", "TP2-TP1") if (left / f"{p}-c{C}").exists()]
    # Each pair bounded at the step roofline search's own inputs of it, its
    # prices lowered by the margin: mu_P over 0.5, each ITL(b) times 0.5.
    lowered = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    roof = json.loads((tmp_path / "roof" / results.SIZING).read_text())[f"c{C}"]
    assert set(lowered["lacking_pairs"]) == {"TP1-TP2", "TP2-TP1"} | (
        set() if lawful else {"TP1-TP1"}
    )
    for pair, one in lowered["lacking_pairs"].items():
        given, was = one["inputs"], roof["pairs"][pair]["inputs"]
        assert given["mu"]["value"] == pytest.approx(2 * was["mu"]["value"])
        half = [0.5 * t for t in was["itl"]["value"]]
        assert given["itl"]["value"] == pytest.approx(half)
    if lawful:
        (out,) = [o for o in laid if o["state"] == "bounded out"]
        assert lines[-1] == (
            f"  decode TP2: bounded out, highest bound {out['bound']:,.0f} at "
            f"TP1-TP2-1p1d-c8 (closed-loop {out['closed-loop']:,.0f}, estimate "
            f"{out['estimate']:,.0f}), at most B*, TP1-TP1-2p1d-c8's"
        )


def test_with_roofline_a_layout_past_1_plus_s_or_with_no_start_is_not_bounded_out(
    tmp_path, budgeted, stubbed, monkeypatch, capsys  # noqa: F811
):
    """TP1's law, the margins 0. B* skips levels 2 and 3, each printed with its
    inputs, and passes both its own bounds. TP1-TP2's decode holds 1,000
    blocks, so its one deployment is past 1 + s; the step-roofline search's
    start of TP2-TP1 is refused, so the prefill TP2 has no bound."""
    started(monkeypatch, "TP1-TP2", blocks=1000)
    started(monkeypatch, "TP2-TP1", refused="a start refused")
    law(tmp_path, stubbed.config)

    said = bounded(tmp_path, 2.5, capsys)

    assert said[1:6] == ["the margins in force:"] + [
        f"  {k} 0: worst stated, a test; a test; "
        + (f"client aiperf {AIPERF}" if k != "roofline" else "no client")
        for k in bounds.MARGINS
    ]
    best = "TP1-TP1-2p1d-c8"
    held = json.loads((tmp_path / "out" / results.RESULTS).read_text())
    star = results._shown(
        {r["point"]: r for r in held["rows"]}[best], "throughput per GPU"
    )
    record = json.loads((tmp_path / "out" / results.SIZING).read_text())[f"c{C}"]
    assert f"B*: {best}'s throughput per GPU, {star} tok/s/GPU" in said
    for g, bound in ((2, "1,769"), (3, "1,179")):
        assert (
            f"level {g}'s deployments not simulated skipped: C 8, Z 50 s, ISL 22,104,"
            f" OSL 8, G {g}, margin 0: its closed-loop bound C x (ISL + OSL) / (Z x"
            f" G) x (1 + margin), {bound}, at most B*, {best}'s, unproven"
        ) in said
    for name in ("closed-loop", "estimate"):
        (v,) = [
            v for v in record["violations"] if (v["point"], v["bound"]) == (best, name)
        ]
        assert (
            f"{best} passed its {name} bound: throughput per GPU {star} over "
            f"{v['value']:,.0f}, {size.above(v['ratio'], 1.0)} times"
        ) in said
    (past,) = [o for o in record["lacking"] if o["state"] == "past 1 + s"]
    assert past["ratio"] > 1
    refused = f"the step-roofline search's start of TP2-TP1-c{C}: refused"
    ratio = f"{past['binds']} {size.above(past['ratio'], 1.0)} at {past['point']}"
    assert shown(said) == [
        "  prefill TP2: no bound",
        f"    pair TP2-TP1: {refused}: a start refused",
        f"  decode TP2: past 1 + s, 1.00: its least binding ratio {ratio}",
    ]
    assert past["point"] == f"TP1-TP2-1p1d-c{C}"


def test_a_roofline_search_of_another_space_or_head_or_on_the_roofline_is_refused(
    tmp_path, budgeted
):
    """A step-roofline search's OUT holding the budget space's expansion, as
    `compass advice` writes it, its phase one at another head."""
    roof = tmp_path / "roof"
    roof.mkdir()
    spaced(tmp_path, 2.5)
    head = {"commit": "0" * 40, "ref": "origin/a", "atom": "0" * 64}
    held = {
        advice.CANDIDATES: space.expand(tmp_path / "space.json"),
        check.STATES: {},
        check.LAYOUTS: {"head": head, "sides": {}},
    }
    for name, one in held.items():
        (roof / name).write_text(json.dumps(one))
    roofline = ("--roofline", str(roof))
    linear = compass_run.STEP_LINEAR

    with pytest.raises(SystemExit, match="is priced by the step roofline itself"):
        advise(tmp_path, 2.5, *roofline)
    with pytest.raises(SystemExit, match="its expansion differs from .* in slo, not"):
        advise(tmp_path, 1.0, *roofline, backend=linear)
    with pytest.raises(
        SystemExit,
        match=f"its layouts.json states head {'0' * 40}, this search's c0ffee",
    ):
        advise(tmp_path, 2.5, *roofline, backend=linear)
    assert not (tmp_path / "out" / advice.CANDIDATES).exists()


def test_a_pair_with_no_start_keeps_its_layout_from_being_bounded_out():
    """D DEP8 in two pairs: DEP4-DEP8's one deployment bounded at 158K a GPU,
    and DEP2-DEP8, which the step roofline search did not start."""
    cell = _cell(
        {"DEP4-DEP8": {(1, 1): ((0.43, 0.07, 0.04, 0.01), 158.0)}},
        _lanes(256, 2.4e6),
        margins=_margins(),
    )
    both = {"DEP4-DEP8": {"decode": "DEP8"}, "DEP2-DEP8": {"decode": "DEP8"}}
    states = {p: {"state": "missing a law", "why": [], "made_by": ["c"]} for p in both}
    unstarted = {"DEP2-DEP8": "its start: refused"}

    def state(sides: dict, star: float) -> str:
        lack = results.Lacking(cell, unstarted, sides, states, BUDGET)
        (one,) = results._unlaid(lack, "DEP4-DEP8-1p1d-c256", star)
        return one["state"]

    # Above B* the bounded pair opens the layout; at most B*, the pair with
    # no start keeps it from being bounded out.
    assert state(both, 100e3) == "open"
    assert state(both, 250e3) == "no bound"
    assert state({"DEP4-DEP8": both["DEP4-DEP8"]}, 250e3) == "bounded out"


def test_a_ratio_past_its_bar_prints_with_the_decimals_that_show_it():
    assert size.above(1.192, 1.19) == "1.192"
    assert size.above(1.20, 1.19) == "1.20"
    assert size.above(1.0004, 1.0) == "1.0004"
