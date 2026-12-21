# SPDX-License-Identifier: MIT
"""Cost accuracy: a known law priced on a record whose device windows it wrote.

Each record is the JSON lines a real runner writes, each step's device busy
time (`d_busy_ns`) the law's price, times a stretch where one is planted. It
is read by `records.read` and priced by `StepLinearBackend.price`.
"""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
from test_backend_step_linear_fit import _fit, traced
from test_backend_step_linear_fit import _record as _fit_record
from test_backend_step_linear_fit import _steps as _fit_steps
from test_op_graph import g
from test_work import SPEC

from atom.compass.backends import (
    CostTerm,
    Granularity,
    Method,
    Provenance,
    StepGrid,
    StepGridBackend,
)
from atom.compass.backends.op_graph import LISTED, OpGraphBackend
from atom.compass.backends.resolver import CostSource
from atom.compass.backends.step_grid_residual import Residual
from atom.compass.backends.step_roofline import StepFallbackBackend
from atom.compass.drive.aiter_jit import BUILDS
from atom.compass.validate.cost import _text, cost_accuracy, declined_text, main
from compass.pricing.step.step_labels import digest

# Prefill hull: tokens 100-1000, Sum N_Q^2 1e4-1e6, Sum N_Q (N_KV - N_Q) 0-1e7.
BOX = [[-1, 0, 0, 100], [1, 0, 0, -1000], [0, -1, 0, 1e4], [0, 1, 0, -1e6]]
LAW = {
    "provenance": "planted",
    "prefill": {
        "coefficients": {
            "step": 0.02,
            "tokens": 1e-4,
            "query_square": 1e-8,
            "query_cached": 1e-9,
        },
        "hull": {"facets": BOX + [[0, 0, -1, 0], [0, 0, 1, -1e7]]},
        "held_out": {"hull": {"facets": BOX + [[0, 0, -1, 0], [0, 0, 1, -1e7]]}},
    },
    "decode": {
        "1": {
            "coefficients": {"step": 0.02, "context": 1e-7, "graph_padding": 0.0},
            "hull": {"equal": {"graph_padding": 0}, "facets": [[-1, 100], [1, -1e5]]},
            "held_out": {
                "hull": {
                    "equal": {"graph_padding": 0},
                    "facets": [[-1, 100], [1, -1e5]],
                }
            },
        }
    },
}


def _price(rows):
    if rows[0][2]:
        return 0.02 + 1e-7 * sum(n for _, n, _ in rows)
    return sum(1e-4 * q + 1e-8 * q * q + 1e-9 * q * (n - q) for q, n, _ in rows) + 0.02


def _steps():
    """Ten prefill chunks of one request, then ten decode steps of it."""
    out = [
        ([(q, q + 900 * i, False)], None) for i, q in enumerate(range(100, 1000, 90))
    ]
    return out + [([(1, 2000 + 5000 * i, True)], 1) for i in range(10)]


def _record(directory, steps, stretch=None, idle_after=(), rank=0, group=None):
    """Write `steps` as rank `rank`'s record. A step in `idle_after` shares no request with the next.
    With `group`, every rank's steps, a step runs for the most any rank's batch costs.
    A step whose rows are None is a dummy forward, as ATOM records one.
    """
    directory.mkdir(exist_ok=True)
    stretch = stretch or {}
    t, lines, owner = 0, [], 0
    for i, (rows, rung) in enumerate(steps):
        if i - 1 in idle_after:
            owner += 1
        at = [g[i][0] for g in group or [steps] if i < len(g) and g[i][0]]
        dummy = rows is None
        busy = round(max(map(_price, at)) * stretch.get(i, 1.0) * 1e9)
        lines.append(
            {
                "step": i,
                "dp_rank": rank,
                "moe_rows": sum(q for r in at for q, _, _ in r),
                "is_dummy_run": dummy,
                "produces_output": True,
                "batch": [] if dummy else [[owner, q, n] for q, n, _ in rows],
                "named": [],
                "rows": [[1, 1, True]] if dummy else [list(r) for r in rows],
                "rung": rung,
                "t_enter_ns": t,
                "t_launch_ns": [t, t],
                "t_recv_ns": [t, t],
                "d_busy_ns": busy,
                "t_exit_ns": t,
            }
        )
        t += busy
    (directory / f"dp{rank}.jsonl").write_text(
        "".join(json.dumps(traced(x)) + "\n" for x in lines)
    )
    return directory


def test_the_step_that_moves_the_total_is_held_out_and_the_spread_reported(tmp_path):
    # Step 4 ran in a fifth of its price: it moves the total most, and step 9 is longest.
    record = _record(tmp_path / "steps", _steps(), stretch={4: 0.2})
    report = cost_accuracy(record, LAW)

    assert report["cut"] == {
        "exposed": 0,
        "mixed": 0,
        "unsplit": 0,
        "untraced": 0,
        "traced": 0,
        "paced": 0,
    }
    assert report["unvalidated"] == {} and report["refused"] == {}
    prefill = report["validated"]["prefill"]
    assert prefill["steps"] == 10
    assert prefill["on_totals"] > 0.05
    assert prefill["held_out_step"] == 4
    assert prefill["held_out"] == pytest.approx(0.0, abs=1e-9)
    assert prefill["median"] == pytest.approx(0.0, abs=1e-9)
    low = prefill["bands"]["prefill tokens 0-512"]
    assert low["steps"] == 5 and low["within_10pct"] == 0.8
    assert low["p90"] > 0.2 and low["p50"] == pytest.approx(0.0, abs=1e-9)
    assert prefill["bands"]["prefill tokens 512-2048"]["within_10pct"] == 1.0
    decode = report["validated"]["decode"]
    assert decode["steps"] == 10 and set(decode["bands"]) == {"decode rung 1"}
    assert decode["real_s"] == pytest.approx(decode["priced_s"], rel=1e-9)

    # Two under-priced steps after one at its price, so neither leads: step 5
    # is short by the most seconds, step 1 by the largest ratio.
    record = _record(tmp_path / "under", _steps(), stretch={1: 2.2, 5: 1.8})
    assert cost_accuracy(record, LAW)["validated"]["prefill"]["held_out_step"] == 5


def test_unvalidated_and_refused_steps_are_reported_apart(tmp_path):
    steps = _steps()
    wide = ([(5000, 5000, False)], None)  # tokens beyond the hull's 1000
    rung2 = ([(1, 3000, True), (1, 4000, True)], 2)  # no vector for rung 2
    steps[3:3] = [wide]
    steps[14:14] = [rung2]
    record = _record(tmp_path / "steps", steps, stretch={3: 2.0})
    report = cost_accuracy(record, LAW)

    assert report["cut"] == {
        "exposed": 0,
        "mixed": 0,
        "unsplit": 0,
        "untraced": 0,
        "traced": 0,
        "paced": 0,
    }
    (unvalidated,) = report["unvalidated"].values()
    assert unvalidated["steps"] == 1
    assert unvalidated["real_s"] == pytest.approx(2 * _price(wide[0]), rel=1e-9)
    assert unvalidated["on_totals"] == pytest.approx(-0.5, rel=1e-9)
    assert unvalidated["bands"]["prefill tokens 2048-8192"]["within_10pct"] == 0.0
    fitted = report["validated"]["prefill"]
    assert fitted["steps"] == 10
    assert fitted["on_totals"] == pytest.approx(0.0, abs=1e-9)
    assert report["refused"] == {
        "decode rung 2": {
            "steps": 1,
            "real_s": pytest.approx(_price(rung2[0])),
            "reasons": {"step-linear: no decode vector for rung 2": 1},
        }
    }


def test_the_command_prints_the_report(tmp_path, capsys):
    record = _record(tmp_path / "steps", _steps(), stretch={4: 0.2})
    law = tmp_path / "law.json"
    law.write_text(json.dumps(LAW))
    main([str(record), str(law)])

    out = capsys.readouterr().out
    assert "holding out step 4 " in out and "law planted" in out


def test_the_command_prints_a_refused_row_s_reasons(tmp_path, capsys):
    # A law with no decode vector refuses the record's ten decode steps.
    record = _record(tmp_path / "steps", _steps())
    law = tmp_path / "law.json"
    law.write_text(json.dumps({**LAW, "decode": {}}))
    main([str(record), str(law)])

    (line,) = [x for x in capsys.readouterr().out.splitlines() if "refused" in x]
    assert line.startswith("refused decode rung 1: 10 steps, real ")
    assert line.endswith('; reasons {"step-linear: no decode vector for rung 1": 10}')


def test_a_one_off_slow_step_is_named_warm_mid_record_and_enters_no_total(
    tmp_path, capsys
):
    # Step 5 ran at 40 times its price, a first touch; step 6 at 4 times is scatter.
    steps = _steps()
    record = _record(tmp_path / "steps", steps, stretch={5: 40.0, 6: 4.0})
    report = cost_accuracy(record, LAW)

    assert report["warm"] == [
        {
            "step": 5,
            "band": "prefill tokens 512-2048",
            "real_s": pytest.approx(40 * _price(steps[5][0]), rel=1e-6),
            "priced_s": pytest.approx(_price(steps[5][0]), rel=1e-9),
        }
    ]
    prefill = report["validated"]["prefill"]
    assert prefill["steps"] == 9 and prefill["held_out_step"] == 6
    assert prefill["held_out"] == pytest.approx(0.0, abs=1e-9)
    assert report["unvalidated"] == {}

    law = tmp_path / "law.json"
    law.write_text(json.dumps(LAW))
    main([str(record), str(law)])
    assert "warm step 5 (prefill tokens 512-2048)" in capsys.readouterr().out


def test_a_leading_slow_step_under_the_factor_is_warm_and_mid_record_is_not(tmp_path):
    # At twice their price: prefill steps 0 and 1 lead the record, step 10
    # leads the decode steps; step 4 ran after prefill steps at their price.
    steps = _steps()
    stretch = {0: 2.0, 1: 2.0, 4: 2.0, 10: 2.0}
    report = cost_accuracy(_record(tmp_path / "steps", steps, stretch), LAW)

    assert [w["step"] for w in report["warm"]] == [0, 1, 10]
    assert report["warm"][0]["real_s"] == pytest.approx(
        2 * _price(steps[0][0]), rel=1e-6
    )
    prefill, decode = report["validated"]["prefill"], report["validated"]["decode"]
    assert prefill["steps"] == 8 and prefill["held_out_step"] == 4
    assert prefill["held_out"] == pytest.approx(0.0, abs=1e-9)
    assert decode["steps"] == 9
    assert decode["real_s"] == pytest.approx(decode["priced_s"], rel=1e-9)

    # A leading step that ran in half its price is fast, not warm: it stays in the totals.
    report = cost_accuracy(_record(tmp_path / "fast", steps, {10: 0.5}), LAW)
    assert report["warm"] == []
    assert report["validated"]["decode"]["steps"] == 10


def test_a_leading_slow_step_is_judged_by_the_law_s_scatter_not_the_record_s(
    tmp_path,
):
    # Prefill scatters by 25% after step 0, which ran at 1.5 times its price.
    # Against this record's own scatter step 0 is ordinary; against the narrow
    # scatter the law was fitted on, it leads slow.
    stretch = {i: (1.25, 0.75)[i % 2] for i in range(1, 10)} | {0: 1.5}
    record = _record(tmp_path / "steps", _steps(), stretch)
    assert cost_accuracy(record, LAW)["warm"] == []

    law = json.loads(json.dumps(LAW))
    law["prefill"]["fit"] = {"centre": 0.0, "mad": 0.01}
    assert [w["step"] for w in cost_accuracy(record, law)["warm"]] == [0]


def test_a_record_the_law_prices_low_throughout_leads_no_warm_step(tmp_path):
    # Every decode step ran 8% over its price, the law fitted on a 1% scatter:
    # against the fit's centre each one leads slow, against this record's own
    # median none does. Only a stretch slower than the rest still leads warm.
    steps = _steps()
    law = json.loads(json.dumps(LAW))
    for vector in law["decode"].values():
        vector["fit"] = {"centre": 0.0, "mad": 0.01}
    decodes = [i for i, (rows, _) in enumerate(steps) if rows[0][2]]
    record = _record(tmp_path / "steps", steps, dict.fromkeys(decodes, 1.08))
    report = cost_accuracy(record, law)

    assert report["warm"] == []
    graded = report["graded"]["decode"]
    assert graded["steps"] == len(decodes)
    assert graded["on_totals"] == pytest.approx(1 / 1.08 - 1, rel=1e-6)

    lead = dict.fromkeys(decodes, 1.08) | {decodes[0]: 1.3}
    record = _record(tmp_path / "lead", steps, lead)
    assert [w["step"] for w in cost_accuracy(record, law)["warm"]] == decodes[:1]


def _fitted_on(record, law):
    """`law` as a fit on some of `record`'s steps writes it: its ``runs`` names
    the record, its decode vectors fitted on a 1% scatter about 0."""
    law = json.loads(json.dumps(law))
    law["runs"] = [digest(record / "dp0.jsonl")]
    for vector in law["decode"].values():
        vector["fit"] = {"centre": 0.0, "mad": 0.01}
    return law


def test_a_vector_priced_low_on_every_step_held_out_of_its_fit_is_graded(tmp_path):
    # A law fitted on some of this record's steps, graded on its decode steps,
    # each of which ran 1 / 0.6 times its price. Read as fitted on (its `runs`
    # names the record), each one leads slow about the fit's centre, and the
    # rung is set aside as warm and counted; held out (`fitted` False), about
    # their own median none is, and the rung is graded.
    steps = _steps()
    decodes = [i for i, (rows, _) in enumerate(steps) if rows[0][2]]
    record = _record(tmp_path / "steps", steps, dict.fromkeys(decodes, 1 / 0.6))
    law = _fitted_on(record, LAW)

    read = cost_accuracy(record, law, set(decodes))
    assert [w["step"] for w in read["warm"]] == decodes
    assert read["set_aside"]["graded"] == {"decode": len(decodes)}
    report = cost_accuracy(record, law, set(decodes), fitted=False)
    assert report["warm"] == [] and report["set_aside"] == {}
    graded = report["graded"]["decode"]
    assert (graded["steps"], graded["set_aside"]) == (len(decodes), 0)
    assert graded["on_totals"] == pytest.approx(-0.4, rel=1e-6)


def test_steps_held_out_of_a_fit_on_their_record_lead_warm_about_their_median(
    tmp_path,
):
    # The same, but the first decode step 1.3 times slower again, a warm-up,
    # and the fifth at its price. Read as fitted on (its `runs` names the
    # record), the four before the fifth lead slow; held out (`fitted` False),
    # about their own median, only the warm-up does.
    steps = _steps()
    decodes = [i for i, (rows, _) in enumerate(steps) if rows[0][2]]
    stretch = dict.fromkeys(decodes, 1 / 0.6) | {decodes[0]: 1.3 / 0.6, decodes[4]: 1}
    record = _record(tmp_path / "steps", steps, stretch)
    law = _fitted_on(record, LAW)

    read = cost_accuracy(record, law, set(decodes))
    assert [w["step"] for w in read["warm"]] == decodes[:4]
    held = cost_accuracy(record, law, set(decodes), fitted=False)
    assert [w["step"] for w in held["warm"]] == decodes[:1]
    graded = held["graded"]["decode"]
    assert (graded["steps"], graded["set_aside"]) == (9, 1)
    assert held["set_aside"] == {
        group: {"decode": 1} for group in ("graded", "priced", "validated")
    }


@pytest.mark.parametrize("planted", ["a first touch", "slow throughout"])
def test_a_record_its_law_was_fitted_on_leads_warm_where_the_fit_named_it(
    tmp_path, planted
):
    # A law fitted on two records, graded on the second, which its `runs`
    # names. Rung 4 is reached once, at 1.5 times its price on that first
    # touch, or runs at 1.3 times its price on every step: the grade sets aside
    # as warm exactly the steps the fit named warm there.
    rng = np.random.default_rng(12)
    narrow = {i: 1 + rng.uniform(-0.01, 0.01) for i in range(400)}
    steps = _fit_steps(13, n=120)
    if planted == "a first touch":
        first = next(i for i, s in enumerate(steps) if s[1] == 4)
        steps = [s for i, s in enumerate(steps) if s[1] != 4 or i == first]
        stretch = {next(i for i, s in enumerate(steps) if s[1] == 4): 1.5}
    else:
        stretch = {i: 1.3 for i, s in enumerate(steps) if s[1] == 4}
    (tmp_path / "few").mkdir()
    law = _fit(
        [
            _fit_record(tmp_path / "narrow.jsonl", _fit_steps(12, n=400), narrow),
            _fit_record(tmp_path / "few" / "dp0.jsonl", steps, stretch),
        ]
    )

    named = sorted(w["step"] for w in cost_accuracy(tmp_path / "few", law)["warm"])
    assert named == sorted(law["warm_steps"][1]) == sorted(stretch)


def test_each_graded_kind_prints_its_steps_graded_of_its_total(tmp_path):
    # Prefill steps 0 and 1 lead slow; every decode step ran 6 times its price.
    stretch = {0: 2.0, 1: 2.0} | {i: 6.0 for i in range(10, 20)}
    report = cost_accuracy(_record(tmp_path / "steps", _steps(), stretch), LAW)
    lines = _text(report).splitlines()

    assert report["graded"]["prefill"]["set_aside"] == 2
    assert "decode" not in report["graded"]
    assert report["set_aside"]["graded"] == {"prefill": 2, "decode": 10}
    assert "  graded 8 of 10 steps, 2 set aside as warm" in lines
    at = lines.index(next(x for x in lines if x.startswith("decode  0 steps")))
    assert lines[at + 1 : at + 3] == [
        "  on totals              -",
        "  graded 0 of 10 steps, 10 set aside as warm",
    ]


def _grid(wrapped):
    """`_steps()`'s step grid, bare or the first backend of a fallback."""
    from test_validate_step_grid import _bundle  # it imports this module

    member = _bundle(_steps())
    grid = StepGridBackend(StepGrid(member["grid"]), Residual(member["residual"]), "b")
    if not wrapped:
        return grid
    roofline = SimpleNamespace(granularity=Granularity.STEP, describe=lambda: "stub")
    return StepFallbackBackend(grid, roofline)


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "under a fallback"])
def test_a_step_grid_grades_a_slow_leading_stretch_its_own_scatter_would_drop(
    tmp_path, wrapped
):
    # Decode steps 10 to 13 ran 3% slow, the next six at their price: the stretch
    # leads slow by the record's own exact scatter, which no grid fit names warm.
    steps = _steps()
    record = _record(tmp_path / "steps", steps, {i: 1.03 for i in range(10, 14)})
    report = cost_accuracy(record, _grid(wrapped))

    assert report["warm"] == []
    priced = sum(_price(rows) for rows, _ in steps[10:])
    real = priced + 0.03 * sum(_price(rows) for rows, _ in steps[10:14])
    graded = report["graded"]["decode"]
    assert graded["steps"] == 10
    assert graded["on_totals"] == pytest.approx(priced / real - 1, rel=1e-6)

    # A step-linear law recording no `fit.mad` drops the same stretch.
    law = cost_accuracy(record, LAW)
    assert [w["step"] for w in law["warm"]] == [10, 11, 12, 13]


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "under a fallback"])
def test_a_step_grid_step_above_the_warm_factor_is_named_warm_leading_or_not(
    tmp_path, wrapped
):
    steps = _steps()
    record = _record(tmp_path / "steps", steps, {10: 6.0, 15: 6.0})
    report = cost_accuracy(record, _grid(wrapped))

    assert [w["step"] for w in report["warm"]] == [10, 15]
    assert report["warm"][0]["real_s"] == pytest.approx(6 * _price(steps[10][0]))
    assert report["graded"]["decode"]["steps"] == 8
    assert report["graded"]["decode"]["on_totals"] == pytest.approx(0.0, abs=1e-9)


def test_a_law_without_held_out_errors_reports_every_priced_step_unvalidated(tmp_path):
    record = _record(tmp_path / "steps", _steps())
    bare = json.loads(json.dumps(LAW))
    for vector in (bare["prefill"], bare["decode"]["1"]):
        del vector["held_out"]
    report = cost_accuracy(record, bare)

    assert report["validated"] == {}
    assert {k: v["steps"] for k, v in report["unvalidated"].items()} == {
        "prefill": 10,
        "decode": 10,
    }


def test_the_report_labels_the_record_and_never_reads_the_table_beside_it(tmp_path):
    record = _record(tmp_path / "steps", _steps(), stretch={4: 0.2})
    report = cost_accuracy(record, LAW)

    (record / "dp0.cost.jsonl").write_text('{"version": 1}\nnot a row\n')
    assert cost_accuracy(record, LAW) == report


def _bigger(rows):
    """`rows` with more to price: longer prefill chunks, longer decode contexts."""
    return [(1, n + 1000, d) if d else (q + 50, n + 50, d) for q, n, d in rows]


def _two_ranks():
    """Rank 1 has the bigger batch on even steps, rank 0 on odd ones."""
    small = _steps()
    big = [(_bigger(rows), rung) for rows, rung in small]
    return [
        [(big, small)[i % 2 == 0][i] for i in range(20)],
        [(small, big)[i % 2 == 0][i] for i in range(20)],
    ]


def test_a_group_step_prices_as_its_slowest_rank_against_the_group_s_time(tmp_path):
    ranks = _two_ranks()
    for r, steps in enumerate(ranks):
        _record(tmp_path / "steps", steps, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "steps", LAW)

    assert report["cut"] == {
        "exposed": 0,
        "mixed": 0,
        "unsplit": 0,
        "untraced": 0,
        "traced": 0,
        "paced": 0,
        "ranks": 0,
    }
    assert report["warm"] == [] and report["refused"] == {}
    for kind in ("prefill", "decode"):
        s = report["validated"][kind]
        assert s["steps"] == 10
        assert s["on_totals"] == pytest.approx(0.0, abs=1e-9)
        assert s["median"] == pytest.approx(0.0, abs=1e-9)
    # Every step ran for the slower rank's price, which neither rank alone matches.
    slowest = sum(max(_price(a[0]), _price(b[0])) for a, b in zip(*ranks))
    total = sum(report["validated"][k]["real_s"] for k in ("prefill", "decode"))
    assert total == pytest.approx(slowest, rel=1e-9)
    assert all(total > sum(_price(rows) for rows, _ in s) for s in ranks)


def test_each_rank_s_error_is_split_out_naming_its_card(tmp_path):
    # Rank 1's card runs 2% over the law: every step it is the slowest rank
    # of, the even ones, both ranks wait the longer time.
    ranks = _two_ranks()
    slow = {i: 1.02 for i in range(0, 20, 2)}
    for r, steps in enumerate(ranks):
        _record(tmp_path / "steps", steps, stretch=slow, rank=r, group=ranks)
    # Two GPUs a rank, as a DP record at TP 2 runs.
    gpus = [{"index": i, "bus": f"0000:{i:02x}:00.0"} for i in (3, 4, 11, 12)]
    (tmp_path / "run.json").write_text(json.dumps({"device": gpus}))
    report = cost_accuracy(tmp_path / "steps", LAW)

    for kind in ("prefill", "decode"):
        rank0, rank1 = report["ranks"][kind].values()
        assert rank0 == {
            "buses": ["0000:03:00.0", "0000:04:00.0"],
            "steps": 5,
            "on_totals": pytest.approx(0.0, abs=1e-9),
            "median": pytest.approx(0.0, abs=1e-9),
        }
        assert rank1 == {
            "buses": ["0000:0b:00.0", "0000:0c:00.0"],
            "steps": 5,
            "on_totals": pytest.approx(1 / 1.02 - 1, abs=1e-6),
            "median": pytest.approx(1 / 1.02 - 1, abs=1e-6),
        }
        assert list(report["ranks"][kind]) == [0, 1]
    assert "  dp1 | 0000:0b:00.0, 0000:0c:00.0 | 5 | -1.96% | -1.96%" in _text(report)

    # A run.json that names no bus, as one written before it named any.
    (tmp_path / "run.json").write_text(json.dumps({"device": [{"index": 3}] * 2}))
    report = cost_accuracy(tmp_path / "steps", LAW)
    assert report["ranks"]["decode"][1]["buses"] is None
    assert "  dp1 | unrecorded | 5 |" in _text(report)

    # One rank: no split.
    _record(tmp_path / "alone", _steps(), stretch=slow)
    assert cost_accuracy(tmp_path / "alone", LAW)["ranks"] == {}


def test_a_group_step_is_validated_by_the_rank_it_is_priced_as(tmp_path):
    # Step 10's cheaper rank 1 lies below the held-out hull; rank 0 prices it.
    ranks = _two_ranks()
    ranks[1][10] = ([(1, 50, True)], 1)
    for r, steps in enumerate(ranks):
        _record(tmp_path / "cheaper", steps, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "cheaper", LAW)
    assert report["unvalidated"] == {}
    assert report["validated"]["decode"]["steps"] == 10

    # Now rank 1 prices step 10, above the hull.
    ranks[1][10] = ([(1, 200_000, True)], 1)
    for r, steps in enumerate(ranks):
        _record(tmp_path / "costlier", steps, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "costlier", LAW)
    assert report["unvalidated"]["decode"]["steps"] == 1

    # A law blind to padding prices both ranks of step 10 the same; the step
    # is validated as rank 1, of more padding, outside the hull at padding 0.
    law = json.loads(json.dumps(LAW))
    law["decode"]["2"] = law["decode"]["1"]
    ranks[0][10] = ([(1, 3000, True), (1, 3000, True)], 2)
    ranks[1][10] = ([(1, 1000, True), (1, 5000, True)], 2)
    for r, steps in enumerate(ranks):
        _record(tmp_path / "tie", steps, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "tie", law)
    assert report["unvalidated"]["decode"]["steps"] == 1


def test_a_group_step_is_counted_extrapolated_by_the_rank_it_is_priced_as(tmp_path):
    # Step 10's cheaper rank 1 lies below the fitted hull; rank 0 prices it.
    ranks = _two_ranks()
    ranks[1][10] = ([(1, 50, True)], 1)
    for r, steps in enumerate(ranks):
        _record(tmp_path / "cheaper", steps, rank=r, group=ranks)
    assert cost_accuracy(tmp_path / "cheaper", LAW)["extrapolated"] == 0

    # Now rank 1 prices step 10, above the hull.
    ranks[1][10] = ([(1, 200_000, True)], 1)
    for r, steps in enumerate(ranks):
        _record(tmp_path / "costlier", steps, rank=r, group=ranks)
    assert cost_accuracy(tmp_path / "costlier", LAW)["extrapolated"] == 1


def test_ranks_differing_by_more_than_a_trailing_step_refuse_naming_their_lengths(
    tmp_path,
):
    ranks = _two_ranks()
    stopped = [ranks[0], ranks[1][:-1]]  # rank 1's last step was in flight
    for r, steps in enumerate(stopped):
        _record(tmp_path / "stopped", steps, rank=r, group=stopped)
    report = cost_accuracy(tmp_path / "stopped", LAW)
    assert report["cut"]["ranks"] == 1
    assert report["validated"]["decode"]["steps"] == 9

    apart = [ranks[0], ranks[1][:-2]]
    for r, steps in enumerate(apart):
        _record(tmp_path / "apart", steps, rank=r, group=apart)
    with pytest.raises(ValueError, match=r"'dp0.jsonl': 20, 'dp1.jsonl': 18"):
        cost_accuracy(tmp_path / "apart", LAW)


def test_a_peer_s_dummy_forward_is_priced_0_s_and_its_step_graded(tmp_path):
    # Rank 1 runs dummies beside rank 0's prefill chunks (eager, no rung) and
    # its first five decode steps (replaying rung 1), then decodes beside it.
    steps = _steps()
    ranks = [steps, [(None, None)] * 10 + [(None, 1)] * 5 + steps[15:]]
    for r, s in enumerate(ranks):
        _record(tmp_path / "steps", s, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "steps", LAW)

    assert report["cut"] == {
        "exposed": 0,
        "mixed": 0,
        "unsplit": 0,
        "untraced": 0,
        "traced": 0,
        "paced": 0,
        "ranks": 0,
    }
    assert report["unvalidated"] == {} and report["refused"] == {}
    for kind in ("prefill", "decode"):
        s = report["validated"][kind]
        assert s["steps"] == 10
        assert s["real_s"] == pytest.approx(s["priced_s"], rel=1e-6)
    prefill = sum(_price(rows) for rows, _ in steps[:10])
    assert report["validated"]["prefill"]["priced_s"] == pytest.approx(prefill)

    # Rank 1 ran dummies, and its last step was in flight: that step is cut.
    stopped = [ranks[0], ranks[1][:-1]]
    for r, s in enumerate(stopped):
        _record(tmp_path / "stopped", s, rank=r, group=stopped)
    assert cost_accuracy(tmp_path / "stopped", LAW)["cut"]["ranks"] == 1


def test_a_rank_that_ran_only_dummy_forwards_adds_no_step(tmp_path):
    # Rank 2, which no request reached, runs a dummy beside each of the other
    # ranks' steps: the record grades as theirs alone does.
    served, idle = _two_ranks(), [(None, None)] * 10 + [(None, 1)] * 10
    for r, steps in enumerate(served):
        _record(tmp_path / "alone", steps, rank=r, group=served)
    ranks = [*served, idle]
    for r, steps in enumerate(ranks):
        _record(tmp_path / "steps", steps, rank=r, group=ranks)
    report = cost_accuracy(tmp_path / "steps", LAW)

    alone = cost_accuracy(tmp_path / "alone", LAW)
    assert report == {**alone, "record": str(tmp_path / "steps")}
    assert report["cut"]["ranks"] == 0
    assert report["validated"]["decode"]["steps"] == 10

    # Its last step was in flight: that step is cut, as beside a rank that served.
    stopped = [*served, idle[:-1]]
    for r, steps in enumerate(stopped):
        _record(tmp_path / "stopped", steps, rank=r, group=stopped)
    report = cost_accuracy(tmp_path / "stopped", LAW)
    assert report["cut"]["ranks"] == 1
    assert report["validated"]["decode"]["steps"] == 9

    # No rank ran a forward: the record refuses.
    (tmp_path / "idle").mkdir()
    for r in range(2):
        dummies = (tmp_path / "steps/dp2.jsonl").read_text()
        (tmp_path / f"idle/dp{r}.jsonl").write_text(dummies)
    with pytest.raises(ValueError, match="ranks ran only DP's dummy forwards"):
        cost_accuracy(tmp_path / "idle", LAW)


def test_a_group_step_is_banded_by_its_costliest_rank_not_rank_0(tmp_path):
    # Rank 1, the costliest on its 9.95e6 of history, runs 500 tokens; rank 0
    # runs 515 and rank 2, the last, 520 tokens, both cheaper and in band 512-2048.
    ranks = [_steps(), _steps(), _steps()]
    for r, (q, n) in enumerate([(515, 515), (500, 20400), (520, 520)]):
        ranks[r][:10] = [([(q, n, False)], None)] * 10
    for r, steps in enumerate(ranks):
        _record(tmp_path / "steps", steps, rank=r, group=ranks)

    report = cost_accuracy(tmp_path / "steps", LAW)
    prefill = report["validated"]["prefill"]["bands"]
    assert {band: b["steps"] for band, b in prefill.items()} == {
        "prefill tokens 0-512": 10
    }

    # A law with no prefill vector refuses them, banded by the rank of most tokens,
    # not rank 0, once the costliest is rank 0.
    ranks[:2] = ranks[1::-1]
    for r, steps in enumerate(ranks):
        _record(tmp_path / "swapped", steps, rank=r, group=ranks)
    report = cost_accuracy(
        tmp_path / "swapped", {k: v for k, v in LAW.items() if k != "prefill"}
    )
    assert {band: r["steps"] for band, r in report["refused"].items()} == {
        "prefill tokens 512-2048": 10
    }


def test_the_command_refuses_a_record_whose_server_built_an_aiter_module(
    tmp_path, capsys
):
    """Its run.json beside it as `record` writes one: without the entry the
    record prices as before."""
    record = _record(tmp_path / "steps", _steps(), stretch={4: 0.2})
    law = tmp_path / "law.json"
    law.write_text(json.dumps(LAW))
    (tmp_path / "run.json").write_text(json.dumps({"profiled": False}))
    main([str(record), str(law)])
    assert "holding out step 4 " in capsys.readouterr().out

    (tmp_path / "run.json").write_text(json.dumps({BUILDS: ["mha_varlen_fwd"]}))
    named = f"{record} is not costed: its server ran a JIT compile of ['mha_varlen_fwd'] while"
    with pytest.raises(ValueError, match=re.escape(named)):
        main([str(record), str(law)])


@pytest.mark.parametrize("spelling", [".", "../elsewhere/link"])
def test_the_command_refuses_the_record_named_from_inside_it_or_by_a_link(
    tmp_path, monkeypatch, spelling
):
    """Its run.json is found beside the directory `spelling` resolves to, run
    from inside the record."""
    record = _record(tmp_path / "steps", _steps())
    (tmp_path / "run.json").write_text(json.dumps({BUILDS: ["mha_varlen_fwd"]}))
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/link").symlink_to(record)
    law = tmp_path / "law.json"
    law.write_text(json.dumps(LAW))
    monkeypatch.chdir(record)

    named = (
        f"{spelling} is not costed: its server ran a JIT compile of ['mha_varlen_fwd']"
    )
    with pytest.raises(ValueError, match=re.escape(named)):
        main([spelling, str(law)])


# Decode step i reads N_KV = 2000 + 5000 i: a hull to 10000 leaves steps 2 to 9 past it.
PAST = 10000


class _Listed(CostSource):
    """A price list answering a decode GEMM at its step's price, by the method
    `method` gives for the step's context."""

    name = LISTED

    def __init__(self, method):
        self.method = method

    def price(self, request):
        context = request[1][4]
        how = self.method(context)
        said = Provenance(how, note="stated" if how is Method.DECLARED else "")
        return CostTerm(f"op.{request[0]['op']}", 0.02 + 1e-7 * context, said)


def _op_graph(method):
    """One GEMM per decode step, listed by `method`; no prefill graph."""
    graph = lambda phase, *_: g(1, 64, 64) if phase == "decode" else None
    return OpGraphBackend(SPEC, graph, kv="bf16", price_list=_Listed(method))


def _past_hull(kind):
    """`kind`'s backend, validated on decode steps to context `PAST` only."""
    if kind == "step-linear":
        law = json.loads(json.dumps(LAW))
        vector = law["decode"]["1"]
        vector["hull"]["facets"] = [[-1, 100], [1, -PAST]]
        vector["held_out"]["hull"]["facets"] = [[-1, 100], [1, -PAST]]
        return law
    if kind == "step-grid":
        from test_validate_step_grid import _bundle  # it imports this module

        member = _bundle(_steps())
        hull = {"facets": [[0, 1, 0, -PAST / 2**20]]}
        member["residual"]["kinds"]["decode"]["hull"] = hull
        grid, residual = StepGrid(member["grid"]), Residual(member["residual"])
        return StepGridBackend(grid, residual, "b")
    return _op_graph(lambda c: Method.MEASURED if c < PAST else Method.ESTIMATED)


@pytest.mark.parametrize("kind", ["step-linear", "step-grid", "op-graph"])
def test_an_unvalidated_step_moves_the_graded_error_at_every_backend(tmp_path, kind):
    # The last decode step, past the hull, ran at twice its price.
    steps = _steps()
    report = cost_accuracy(
        _record(tmp_path / "steps", steps, {19: 2.0}), _past_hull(kind)
    )

    validated, graded = report["validated"]["decode"], report["graded"]["decode"]
    assert (validated["steps"], report["unvalidated"]["decode"]["steps"]) == (2, 8)
    assert validated["on_totals"] == pytest.approx(0.0, abs=1e-9)
    priced = sum(_price(rows) for rows, _ in steps[10:])
    real = priced + _price(steps[19][0])
    assert graded["steps"] == 10
    assert graded["on_totals"] == pytest.approx(priced / real - 1, rel=1e-6)
    assert report["declared"] == {}


def test_a_step_with_a_declared_term_enters_no_graded_figure(tmp_path):
    stated = _op_graph(lambda c: Method.MEASURED if c < PAST else Method.DECLARED)
    report = cost_accuracy(_record(tmp_path / "steps", _steps(), {19: 2.0}), stated)

    graded = report["graded"]["decode"]
    assert graded["steps"] == 2
    assert graded["on_totals"] == pytest.approx(0.0, abs=1e-9)
    assert report["declared"]["decode"]["steps"] == 8
    assert report["validated"]["decode"]["steps"] == 2
    assert report["unvalidated"] == {}


def test_one_validated_and_one_out_of_hull_step_grade_together(tmp_path):
    # A prefill chunk inside the hull at its price, one past it at twice its price.
    inside, wide = ([(500, 500, False)], None), ([(5000, 5000, False)], None)
    record = _record(tmp_path / "steps", [inside, wide], {1: 2.0})
    report = cost_accuracy(record, LAW)

    assert report["validated"]["prefill"]["on_totals"] == pytest.approx(0.0, abs=1e-9)
    a, b = _price(inside[0]), _price(wide[0])
    graded = report["graded"]["prefill"]
    assert graded["steps"] == 2
    assert graded["on_totals"] == pytest.approx((a + b) / (a + 2 * b) - 1, rel=1e-6)


def test_the_command_prints_the_steps_its_law_extrapolated(tmp_path, capsys):
    # Decode steps 2 to 9 lie past the hull's context of `PAST`.
    law = tmp_path / "law.json"
    law.write_text(json.dumps(_past_hull("step-linear")))
    main([str(_record(tmp_path / "steps", _steps())), str(law)])
    assert "extrapolated: 8 steps" in capsys.readouterr().out.splitlines()


def test_the_command_s_text_names_each_fallback_row(tmp_path):
    """A law prices every step itself; a step grid falls to the step roofline
    below it for the one decode step it holds no measurement of."""
    from test_validate_step_grid import _below, _bundle  # it imports this module

    report = cost_accuracy(
        _record(tmp_path / "steps", _steps()), _below(_bundle(_steps(), missing={15}))
    )
    (row,) = report["fallback"].values()
    line = f"fallback decode rung 1: {declined_text(row)}"
    assert line in _text(report).splitlines()


def _filled_law():
    """`LAW` with rung 2 filled from rung 1, as `compass fit steps` fills a
    captured rung no record reached."""
    from atom.compass.backends.step_linear_fit import fill_rungs

    law = json.loads(json.dumps(LAW))
    fill_rungs(law, [1, 2])
    return law


def _at_rung_2(n, start=0):
    """`n` decode steps of two requests, at rung 2."""
    return [
        ([(1, 3000 + 5000 * i, True), (1, 4000 + 5000 * i, True)], 2)
        for i in range(start, start + n)
    ]


def test_every_priced_step_is_graded_again_with_the_filled_rungs_named(tmp_path):
    # Ten rung-1 steps at their price, four at filled rung 2 at 1.5 times theirs
    # (#3796): the graded total leaves the four out, the priced one holds them.
    steps = _steps() + _at_rung_2(4)
    stretch = {i: 1.5 for i in range(20, 24)}
    report = cost_accuracy(_record(tmp_path / "steps", steps, stretch), _filled_law())

    graded, declared = report["graded"]["decode"], report["declared"]["decode"]
    every = report["priced"]["decode"]
    assert (graded["steps"], declared["steps"], every["steps"]) == (10, 4, 14)
    assert graded["on_totals"] == pytest.approx(0.0, abs=1e-9)
    assert every["real_s"] == pytest.approx(graded["real_s"] + declared["real_s"])
    assert every["priced_s"] == pytest.approx(graded["priced_s"] + declared["priced_s"])
    assert every["on_totals"] == pytest.approx(
        every["priced_s"] / every["real_s"] - 1, rel=1e-9
    )
    assert every["on_totals"] < -0.05 and set(every["bands"]) == {
        "decode rung 1",
        "decode rung 2",
    }
    assert report["priced"]["prefill"] == report["graded"]["prefill"]
    filled = report["filled"]
    assert set(filled) == {"decode"} and filled["decode"]["rungs"] == [2]
    assert filled["decode"]["steps"] == 4
    assert filled["decode"]["real_s"] == pytest.approx(declared["real_s"])
    assert filled["decode"]["share"] == pytest.approx(
        declared["real_s"] / every["real_s"]
    )


def test_the_priced_total_prints_on_the_line_after_the_graded_one(tmp_path):
    steps = _steps() + _at_rung_2(4)
    stretch = {i: 1.5 for i in range(20, 24)}
    report = cost_accuracy(_record(tmp_path / "steps", steps, stretch), _filled_law())
    lines = _text(report).splitlines()

    # What `grep 'on totals' | head` reads: per kind, graded then priced, all.
    totals = [x for x in lines if "on totals" in x][:4]
    every, graded = report["priced"], report["graded"]
    assert totals == [
        f"  on totals              {graded['prefill']['on_totals']:+.2%}",
        (
            f"  priced, all on totals  {every['prefill']['on_totals']:+.2%}  (10 steps,"
            f" real {every['prefill']['real_s']:.2f} s, priced"
            f" {every['prefill']['priced_s']:.2f} s)"
        ),
        f"  on totals              {graded['decode']['on_totals']:+.2%}",
        (
            f"  priced, all on totals  {every['decode']['on_totals']:+.2%}  (14 steps,"
            f" real {every['decode']['real_s']:.2f} s, priced"
            f" {every['decode']['priced_s']:.2f} s)"
        ),
    ]
    filled = report["filled"]["decode"]
    header = next(x for x in lines if x.startswith("decode  10 steps"))
    assert header.endswith(
        f"; 4 steps / {filled['real_s']:.2f} s ({filled['share']:.0%}) on filled rungs 2"
    )
    assert "priced, all: graded and declared together" in lines
    assert "declared, apart" in lines


def test_a_kind_priced_only_on_filled_rungs_still_prints_its_priced_total(tmp_path):
    steps = [s for s in _steps() if s[1] is None] + _at_rung_2(5)
    report = cost_accuracy(_record(tmp_path / "steps", steps), _filled_law())
    lines = _text(report).splitlines()

    assert "decode" not in report["graded"]
    assert report["priced"]["decode"]["steps"] == 5
    at = lines.index(next(x for x in lines if x.startswith("decode  0 steps")))
    assert lines[at].endswith("(100%) on filled rungs 2")
    assert lines[at + 1] == "  on totals              -"
    assert lines[at + 2].startswith("  priced, all on totals  +0.00%  (5 steps,")


def test_a_law_with_no_filled_rung_names_none_and_prices_all_as_graded(tmp_path):
    report = cost_accuracy(_record(tmp_path / "steps", _steps()), LAW)

    assert report["filled"] == {} and report["declared"] == {}
    assert report["priced"] == report["graded"]
    header = next(x for x in _text(report).splitlines() if x.startswith("decode "))
    assert header.endswith(" s") and "filled" not in header
