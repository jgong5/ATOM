# SPDX-License-Identifier: MIT
"""`python -m compass.tools.advice.margins` over `test_advice_budget`'s
step-stub budget search and a sizing backtest's record of
`test_advice_size_backtest`'s grid: each point's simulated throughput per GPU
over its estimate and over its level's closed-loop bound B1, its binding
check and ratio and its SLO mark, or why it has none; the stability margin,
the largest binding ratio less 1 among the points meeting the SLO, and the
worst of each ratio less 1, each with its point, output and concurrency.

A backtest point's throughput per GPU is written into its summary after the
backtest ran, a stated multiple of the estimate its record holds. Each test
states its margins.
"""

import json

import pytest
from test_advice_budget import advise, budgeted  # noqa: F401  (a fixture)
from test_advice_cell import _margins
from test_advice_check import stubbed  # noqa: F401  (a fixture)
from test_advice_check_layouts import resolving  # noqa: F401  (a fixture)
from test_advice_roofline import walked  # noqa: F401  (a fixture)
from test_advice_size_backtest import _grid, _inputs, _row
from test_advice_sizing import sizing  # noqa: F401  (a fixture)

from compass.engines.atom.advice import size_inputs
from compass.tools.advice import bounds, margins, results, size


def _backtested(root, monkeypatch, points: dict):
    """The backtest's record and summaries of `points`, ``{tag: (summary
    row, mu_P, throughput over estimate)}``, each a 1P1D shape pair of its
    own, its inputs `_inputs` at its mu_P; each summary's throughput per GPU
    then set to its multiple of the estimate. Its record's path, the
    summaries and each estimate and B1, by tag."""
    with monkeypatch.context() as m:
        m.setattr(size_inputs, "start", lambda *a: None)
        m.setattr(size_inputs, "inputs", lambda *a: _inputs(points[a[2]["name"]][1]))
        summaries, _ = _grid(root, *((row, [], 1) for row, _, _ in points.values()))
        listed = root / "points.json"
        listed.write_text(json.dumps({"M": {tag: [tag] for tag in points}}))
        words = ["--backtest", str(summaries), "--points", str(listed)]
        size.main([*words, "--store", "/s", "/task", "--out", str(root / "out")])
    record = root / "out" / "backtest.json"
    stated = {}
    for entry in json.loads(record.read_text()):
        if "refused" in entry:
            continue
        (row,) = entry["rows"]
        z, isl, osl = (entry["inputs"][k]["value"] for k in ("Z", "ISL", "OSL"))
        estimate = row["rate"] * (isl + osl) / row["gpus"]
        loop = entry["concurrency"] * (isl + osl) / (z * row["gpus"])
        stated[entry["tag"]] = estimate, loop
    rows = (summaries / "g.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in rows]
    for r in rows:
        r["y"] = points[r["tag"]][2] * stated.get(r["tag"], (1.0,))[0]
    (summaries / "g.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return record, summaries, stated


def _margined(tmp_path, *words) -> dict:
    """`margins.main` on `words`, its JSON written into ``margins.json``."""
    margins.main([*words, "--out", str(tmp_path / "margins.json")])
    return json.loads((tmp_path / "margins.json").read_text())


def test_each_point_is_held_to_its_estimate_and_its_b1_and_each_margin_names_its_point(
    tmp_path, budgeted, monkeypatch, capsys  # noqa: F811
):
    # The budget search under `budgeted`'s stated margins, all 0.
    advise(tmp_path, slo=2.5)
    out = (tmp_path / "out").resolve()
    record, summaries, stated = _backtested(
        tmp_path / "bt",
        monkeypatch,
        {
            # Called unstable at prefill load past 9, it meets the SLO.
            "m_1p_c8": (_row("m_1p_c8", gpus=6), 10.0, 0.5),
            "m_miss_c8": (_row("m_miss_c8", gpus=6, ttft_s=9.0), 10.0, 3.0),
            "m_7_gpus_c8": (_row("m_7_gpus_c8", gpus=7), 10.0, 1.0),
        },
    )
    capsys.readouterr()

    held = _margined(
        tmp_path,
        "--budget",
        str(out),
        "--backtest",
        str(record),
        "--summaries",
        str(summaries),
    )

    said = capsys.readouterr().out.splitlines()
    points = {p["point"]: p for p in held["points"]}
    # The budget's points, in its rounds' order, each against its estimate and
    # its level's B1 as the search's own record states them.
    cell = json.loads((out / results.SIZING).read_text())["c8"]
    rows = {
        r["point"]: r for r in json.loads((out / results.RESULTS).read_text())["rows"]
    }
    pair = cell["pairs"]["TP1-TP1"]
    tokens = pair["inputs"]["ISL"]["value"] + pair["inputs"]["OSL"]["value"]
    judged = {r["deployment"]: r for r in pair["rows"]}
    loops = {s["gpus"]: s["bound"] for s in cell["skipped_levels"]}
    assert [p["point"] for p in held["points"][:3]] == [
        s["point"] for s in cell["simulated"]
    ]
    for one in cell["simulated"]:
        p, row = points[one["point"]], rows[one["point"]]
        r = judged["{}P{}D".format(*one["counts"].values())]
        assert p["output"] == str(out) and p["concurrency"] == 8
        assert (p["binds"], p["ratio"]) == (one["binds"], one["ratios"][one["binds"]])
        assert p["slo_mark"] == row["slo_mark"]
        assert p["over_estimate"] == pytest.approx(
            row["throughput per GPU"] / (r["rate"] * tokens / r["gpus"])
        )
        assert p["over_closed_loop"] == pytest.approx(
            row["throughput per GPU"] / loops[r["gpus"]]
        )
    assert points["TP1-TP1-2p1d-c8"]["deployment"] == "2P1D P TP1 + D TP1"
    # The backtest's points, each at its stated multiple of its estimate.
    for tag, multiple in (("m_1p_c8", 0.5), ("m_miss_c8", 3.0)):
        estimate, loop = stated[tag]
        assert points[tag]["over_estimate"] == pytest.approx(multiple)
        assert points[tag]["over_closed_loop"] == pytest.approx(
            multiple * estimate / loop
        )
    assert points["m_1p_c8"]["binds"] == "prefill load"
    assert (points["m_1p_c8"]["slo_mark"], points["m_miss_c8"]["slo_mark"]) == (
        "met",
        "p90 TTFT 9.000 s over 5 s",
    )
    # A point the backtest refused: why, and no ratio.
    refused = points["m_7_gpus_c8"]
    assert refused["refusal"] == "m_7_gpus_c8 ran 7 GPUs; its sides count 6"
    assert refused["over_estimate"] is refused["ratio"] is None
    line = next(line for line in said if line.startswith("m_7_gpus_c8 "))
    assert line.endswith(f"; in no margin: {refused['refusal']}")
    # The stability margin: m_1p_c8, the largest binding ratio meeting the
    # SLO; within it, m_miss_c8 runs the most over its estimate; the budget's
    # 2P1D the most over its B1.
    at = {"output": str(record), "concurrency": 8}
    ratio = points["m_1p_c8"]["ratio"]
    assert points["m_miss_c8"]["ratio"] <= ratio
    assert held["margins"]["stability"] == at | {
        "point": "m_1p_c8",
        "ratio": ratio,
        "value": ratio - 1,
    }
    assert held["margins"]["estimate"] == pytest.approx(
        at | {"point": "m_miss_c8", "ratio": 3.0, "value": 2.0, "s": ratio - 1}
    )
    top = points["TP1-TP1-2p1d-c8"]["over_closed_loop"]
    assert top > max(p["over_closed_loop"] or 0 for p in held["points"][3:])
    assert held["margins"]["closed-loop"] == {
        "output": str(out),
        "concurrency": 8,
        "point": "TP1-TP1-2p1d-c8",
        "ratio": top,
        "value": top - 1,
    }
    assert said[-3].startswith(f"the stability margin {ratio - 1:.3f}: ")
    assert said[-3].endswith(f", m_1p_c8 ({record}), c8")
    assert said[-1].endswith(f", TP1-TP1-2p1d-c8 ({out}), c8")


@pytest.mark.parametrize(("stability", "worst"), [(0.0, "m_1p_c8"), (30.0, "m_far_c8")])
def test_the_estimate_s_margin_counts_the_points_within_the_larger_stability_margin(
    tmp_path, monkeypatch, stability, worst
):
    monkeypatch.setattr(bounds, "MARGINS", _margins(stability=stability))
    # Each point at c = 8, the bounds' margins counted from there up.
    monkeypatch.setattr(bounds, "BOUNDED_FROM", 8)
    record, summaries, _ = _backtested(
        tmp_path,
        monkeypatch,
        {
            "m_1p_c8": (_row("m_1p_c8", gpus=6), 10.0, 2.0),
            # A slower prefill, its binding ratio past m_1p_c8's.
            "m_far_c8": (_row("m_far_c8", gpus=6, ttft_s=9.0), 5.0, 4.0),
            # Stable, it meets the SLO below its estimate.
            "m_fast_c8": (_row("m_fast_c8", gpus=6), 1e9, 0.5),
        },
    )

    held = _margined(tmp_path, "--backtest", str(record), "--summaries", str(summaries))

    points = {p["point"]: p for p in held["points"]}
    near, far = points["m_1p_c8"]["ratio"], points["m_far_c8"]["ratio"]
    assert points["m_fast_c8"]["ratio"] < 1 < near < far < 1 + 30.0
    # m_1p_c8 sets the stability margin whatever is stated; s is the larger,
    # and m_far_c8 counts only within 1 + s.
    assert held["margins"]["stability"]["point"] == "m_1p_c8"
    s = held["margins"]["estimate"]["s"]
    assert s == max(near - 1, stability)
    assert (far <= 1 + s) is (worst == "m_far_c8")
    assert held["margins"]["estimate"]["point"] == worst
    assert held["margins"]["estimate"]["value"] == pytest.approx(
        {"m_1p_c8": 1.0, "m_far_c8": 3.0}[worst]
    )


def _point(name: str, concurrency: int, ratio: float, over: float) -> dict:
    """A point meeting the SLO at `concurrency`, its binding ratio `ratio`,
    `over` times both its estimate and its B1."""
    at = {"point": name, "output": "a test", "concurrency": concurrency}
    rated = {"throughput": over, "over_estimate": over, "over_closed_loop": over}
    return at | rated | {"ratio": ratio, "met": True, "refusal": None}


def test_the_estimate_s_and_the_closed_loop_margins_count_the_points_at_c_64_and_up():
    # c = 1 and c = 63 run past both bounds, as the replay's c = 1 lanes do;
    # c = 63 holds the largest binding ratio meeting the SLO.
    points = [
        _point("p_c1", 1, 0.5, 11.0),
        _point("p_c63", 63, 1.1, 1.5),
        _point("p_c64", 64, 0.8, 1.2),
        _point("p_c128", 128, 0.9, 1.1),
    ]

    held = margins.margins(points, 0.19)

    assert held["stability"]["point"] == "p_c63"
    assert held["stability"]["value"] == pytest.approx(0.1)
    for name in ("estimate", "closed-loop"):
        assert held[name]["point"] == "p_c64"
        assert held[name]["value"] == pytest.approx(0.2)
    said = margins.lines([], held)
    assert said[1] == (
        "the estimate's margin 0.200: the worst simulated over estimated throughput"
        " within 1 + s at c >= 64, s 0.190, 1.200, p_c64 (a test), c64"
    )
    assert said[2].startswith("the closed-loop margin 0.200: the worst simulated")
    assert said[2].endswith(" over B1 at c >= 64, 1.200, p_c64 (a test), c64")
