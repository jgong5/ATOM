# SPDX-License-Identifier: MIT
"""The step linear fit: step records written from a known law, and the law it
gives back.

Each record is the JSON lines a real runner writes, each step's device busy
time (`d_busy_ns`) the known law's price. The fitted law is read by
`StepLinearLaw` and priced by `StepLinearBackend.price`.
"""

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from compass.cost.artifacts import Kind, keyed_platform, machine_platform
from compass.cost.spec import MachineSpec
from compass.pricing import (
    BatchView,
    CostRefused,
    Method,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from compass.pricing.step.step_labels import BUILDS, label
from compass.pricing.step.step_linear import (
    EAGER_DUMMY,
    EXTRAPOLATED,
    graph_contexts,
    slot,
)
from compass.pricing.step.step_linear_fit import (
    WARM_FACTOR,
    _fit_form,
    _solve,
    fill_rungs,
    filled_rungs,
    filled_share,
    filled_warning,
    fit,
    fit_host,
    held_out,
    label_records,
    main,
    mark_held_out,
)
from compass.tools.validate.cost import cost_accuracy

PREFILL = {"step": 0.02, "tokens": 6e-5, "query_square": 2e-10, "query_cached": 3e-10}
DECODE = {
    "eager": {"step": 0.03, "context": 2e-7, "graph_padding": 0.0},
    "2": {"step": 0.021, "context": 1e-7, "graph_padding": 4e-8},
    "4": {"step": 0.022, "context": 1.2e-7, "graph_padding": 3e-8},
}


def platform_arg(document: dict) -> tuple[str, str]:
    """`--platform` for the platform the machine spec `document` states."""
    platform = machine_platform(MachineSpec.from_mapping(document))
    kinds = (Kind.STEP_LINEAR_LAW, Kind.HOST_LAWS)
    return "--platform", json.dumps(
        {k.value: keyed_platform(k, platform) for k in kinds}
    )


#: A committed machine spec's platform, which keys the laws the command writes here.
SPEC = platform_arg(
    json.loads(
        (
            Path(__file__).parents[2] / "tests/compass/machines/mi308x-node2.json"
        ).read_text()
    )
)


def _price(rows, rung, history=0.0):
    view = BatchView(tuple(RequestShape(*r) for r in rows), graph_rows=rung)
    if view.prefill:
        c = PREFILL
        q = np.array([r[0] for r in rows])
        n = np.array([r[1] for r in rows])
        return (
            c["step"]
            + c["tokens"] * q.sum()
            + c["query_square"] * (q * q).sum()
            + c["query_cached"] * (q * (n - q)).sum()
            + history * (n - q).sum()
        )
    c = DECODE["eager" if rung is None else str(rung)]
    return (
        c["step"]
        + c["context"] * sum(r[1] for r in rows)
        + c["graph_padding"] * view.graph_padding
    )


def _steps(seed, n=240, cached=True, history=0.0):
    """Alternating prefill and decode steps of a random shape, each with its price."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 2:
            rung = (None, 2, 4)[i % 3]
            width = 1 if rung is None else int(rng.integers(1, rung + 1))
            rows = [(1, int(rng.integers(1, 60000)), True) for _ in range(width)]
        else:
            rung = None
            rows = []
            for _ in range(int(rng.integers(1, 4))):
                q = int(rng.integers(16, 8192))
                rows.append(
                    (q, q + (int(rng.integers(0, 60000)) if cached else 0), False)
                )
        out.append((rows, rung, _price(rows, rung, history)))
    return out


#: The engine config a test record ran under: one rank.
ENGINE = {"data_parallel_size": 1}


def _engine_file(record, engine=ENGINE):
    """Write `engine` as the engine file beside `record`."""
    record.with_suffix(".engine.json").write_text(json.dumps(engine))


def traced(line: dict) -> dict:
    """`line` with a trace run's busy time per pass, its windows', on a prefill:
    the label a prefill fits by."""
    if "d_busy_ns" not in line or all(r[2] for r in line["rows"]):
        return line
    busy = {"b_target_ns": line.get("d_target_ns", line["d_busy_ns"])}
    if "d_target_ns" in line:
        busy["b_draft_ns"] = line["d_busy_ns"] - line["d_target_ns"]
    for key in ("d_propose_ns", "d_draft_kv_ns"):
        if key in line:
            busy["b" + key[1:]] = line[key]
    return {**line, **busy}


def _record(path, steps, stretch=None):
    """Write `steps` as a real record whose device busy time is each step's price.

    The host's token copy wait ends as the device finishes, so no step is
    launch-exposed.
    """
    stretch = stretch or {}
    t, lines = 0, []
    for i, (rows, rung, seconds) in enumerate(steps):
        busy = round(seconds * stretch.get(i, 1.0) * 1e9)
        ids = [0] + [10_000 + i * 10 + j for j in range(len(rows) - 1)]
        lines.append(
            {
                "step": i,
                "dp_rank": 0,
                "is_dummy_run": False,
                "produces_output": True,
                "batch": [[r, q, n] for r, (q, n, _) in zip(ids, rows)],
                "named": [],
                "rows": [list(r) for r in rows],
                "rung": rung,
                "t_enter_ns": t,
                "t_launch_ns": [t, t],
                "t_recv_ns": [t, t],
                "d_busy_ns": busy,
                "t_exit_ns": t,
            }
        )
        t += busy
    path.write_text("".join(json.dumps(traced(line)) + "\n" for line in lines))
    _engine_file(path)
    return path


def _view(rows, rung=None):
    return BatchView(tuple(RequestShape(*r) for r in rows), graph_rows=rung)


def _fit(records, form="base", dp=1):
    """The law `fit` gives on `records`, labelled as the command labels them."""
    return fit(label_records(records, dp)[0], {"form": form, "dp": dp})[0]


def test_the_fit_recovers_its_law_and_drops_planted_outliers_by_name(tmp_path):
    steps = _steps(0)
    outliers = {10: 3.0, 11: 0.2, 40: 2.5, 77: 4.0}
    law = _fit([_record(tmp_path / "dp0.jsonl", steps, stretch=outliers)])

    assert law["prefill"]["fit"]["dropped"] + sum(
        v["fit"]["dropped"] for v in law["decode"].values()
    ) == len(outliers)
    got = law["prefill"]["coefficients"]
    assert got == pytest.approx(PREFILL, rel=1e-6)
    for rung, coefficients in DECODE.items():
        expected = {k: v for k, v in coefficients.items() if rung != "eager" or v}
        assert {
            k: v
            for k, v in law["decode"][rung]["coefficients"].items()
            if k in expected
        } == pytest.approx(expected, rel=1e-6)

    backend = StepLinearBackend(StepLinearLaw(law))
    for i, (rows, rung, seconds) in enumerate(steps[:-1]):
        if i in outliers:
            continue
        cost = backend.price(_view(rows, rung))
        assert cost.seconds == pytest.approx(seconds, rel=1e-6)
        assert {t.provenance.method for t in cost.terms} == {Method.ESTIMATED}
    far = backend.price(_view([(1, 10**6, True), (1, 10**6, True)], 2))
    assert {t.provenance.method for t in far.terms} == {Method.ESTIMATED}
    assert {t.provenance.source for t in far.terms} == {"step-linear-extrapolated"}


def test_a_feature_with_no_variance_returns_zero_named(tmp_path):
    law = _fit([_record(tmp_path / "dp0.jsonl", _steps(1, cached=False))])

    prefill = law["prefill"]
    assert prefill["fit"]["zero"] == ["query_cached"]
    assert prefill["coefficients"]["query_cached"] == 0.0
    assert prefill["hull"]["equal"] == {"query_cached": 0}
    eager = law["decode"]["eager"]
    assert eager["fit"]["zero"] == ["graph_padding"]
    for vector in [prefill, *law["decode"].values()]:
        assert set(vector["fit"]) == {
            "samples",
            "warm",
            "dropped",
            "condition",
            "centre",
            "mad",
            "zero",
        }
        assert vector["fit"]["samples"] > 0 and vector["fit"]["condition"] >= 1.0
    cost = StepLinearBackend(StepLinearLaw(law)).price(_view([(100, 100, False)]))
    assert cost.terms[-1].seconds == 0.0


def test_warm_steps_are_not_fitted(tmp_path):
    steps = _steps(2)
    # Two leading compiles; a later compile (step 90) is warm too; a later step
    # at four times its price (step 120) is dropped, not warm.
    stretch = {0: 40.0, 1: 30.0, 90: 20.0, 120: 4.0}
    record = _record(tmp_path / "dp0.jsonl", steps, stretch)
    law = _fit([record])
    assert law["warm_steps"] == [[0, 90, 1]]
    assert law["cut"]["warm"] == 3 and law["cut"]["warm_s"] == pytest.approx(
        40 * steps[0][2] + 30 * steps[1][2] + 20 * steps[90][2], rel=1e-6
    )
    assert (law["prefill"]["fit"]["warm"], law["prefill"]["fit"]["dropped"]) == (2, 1)
    assert law["decode"]["2"]["fit"]["warm"] == 1
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)


def test_a_step_a_whole_group_pause_held_is_warm_however_long_its_price(tmp_path):
    # validate.stalls' pauses (#3778) add seconds to a step, not a factor: on
    # a prefill priced at a second or more, a 4 s pause is under WARM_FACTOR
    # times its price, and is warm all the same, as on a decode.
    steps = _steps(2)
    prefill = next(i for i in range(130, 240, 2) if steps[i][2] >= 1.0)
    decode = 101
    pause = {i: (steps[i][2] + 4.0) / steps[i][2] for i in (prefill, decode)}
    assert pause[prefill] < WARM_FACTOR
    (tmp_path / "steps").mkdir()
    law = _fit([_record(tmp_path / "steps" / "dp0.jsonl", steps, pause)])

    assert sorted(law["warm_steps"][0]) == sorted(pause)
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)
    named = [w["step"] for w in cost_accuracy(tmp_path / "steps", law)["warm"]]
    assert sorted(named) == sorted(pause)


def test_three_forms_are_scored_on_a_record_held_out_of_their_fit(tmp_path):
    # Prefill pays a history term the base form cannot see.
    records = [
        _record(tmp_path / f"dp0-{s}.jsonl", _steps(s, history=2e-7)) for s in (3, 4, 5)
    ]
    samples = label_records(records)[0]
    scores = {f: held_out(samples, {"form": f}) for f in ("base", "history", "shared")}

    history = np.abs(
        np.concatenate([e for b, e in scores["history"].items() if "prefill" in b])
    )
    plain = np.abs(
        np.concatenate([e for b, e in scores["base"].items() if "prefill" in b])
    )
    assert history.max() < 1e-6 < np.median(plain)
    assert {b for b in scores["base"]} == {b for b in scores["shared"]}
    assert (
        "decode rung 2" in scores["base"]
        and "prefill tokens 2048-8192" in scores["base"]
    )

    shared = _fit(records, "shared")
    slopes = {v["coefficients"]["context"] for v in shared["decode"].values()}
    assert len(slopes) == 1
    StepLinearBackend(StepLinearLaw(shared)).price(_view([(1, 900, True)], 2))
    rows, _, seconds = _steps(3, history=2e-7)[4]
    cost = StepLinearBackend(StepLinearLaw(_fit(records, "history"))).price(_view(rows))
    assert cost.seconds == pytest.approx(seconds, rel=1e-6)
    assert cost.terms[-1].name == "prefill.history"


def test_a_shared_decode_context_slope_is_opt_in_and_leaves_the_draft_and_prefill(
    tmp_path,
):
    # COMPASS_FIT_DECODE_SHARED_CONTEXT=1: one context slope for every decode
    # rung, an intercept each, no graph_padding; prefill as fitted without it.
    records = [_record(tmp_path / "dp0.jsonl", _steps(0))]
    base = _fit(records, "history")
    labelled = label_records(records, 1)[0]
    on = fit(labelled, {"form": "history", "decode_shared_context": True})[0]
    assert len({v["coefficients"]["context"] for v in on["decode"].values()}) == 1
    assert {v["coefficients"]["graph_padding"] for v in on["decode"].values()} == {0.0}
    assert on["prefill"]["coefficients"] == base["prefill"]["coefficients"]
    assert set(on["decode"]) == set(base["decode"])
    assert "decode context shared" in on["provenance"]
    StepLinearBackend(StepLinearLaw(on)).price(_view([(1, 900, True)], 2))
    with pytest.raises(ValueError, match="already shares"):
        fit(labelled, {"form": "shared", "decode_shared_context": True})
    from compass.pricing.step.step_linear_fit import env_options

    assert env_options({"COMPASS_FIT_DECODE_SHARED_CONTEXT": "1"}) == {
        "decode_shared_context": True
    }
    assert env_options({"COMPASS_FIT_DECODE_SHARED_CONTEXT": "0"}) == {}


def test_decode_rows_are_opt_in_beside_the_shared_context_slope(tmp_path):
    # COMPASS_FIT_DECODE_ROWS=1 (with the shared context slope): a rung whose
    # rows vary also fits its own moe_tokens column; a rung of one row count,
    # and the context slope's sharing, as without it.
    from compass.pricing.step.step_linear_fit import _row_rungs, env_options

    assert _row_rungs(["1", "2", "4", "8", "16", "eager"]) == ["4", "8", "16"]
    records = [_record(tmp_path / "dp0.jsonl", _steps(0))]
    labelled = label_records(records, 1)[0]
    opts = {"form": "history", "decode_shared_context": True, "moe_routing": (16, 2)}
    shared = fit(labelled, opts)[0]
    on = fit(labelled, {**opts, "decode_rows": True})[0]
    assert set(on["decode"]) == set(shared["decode"])
    assert len({v["coefficients"]["context"] for v in on["decode"].values()}) == 1
    wide = set(
        _row_rungs(
            sorted(on["decode"], key=lambda k: (k.isdigit(), k.isdigit() and int(k)))
        )
    )
    for k, v in on["decode"].items():
        assert ("moe_tokens" in v["coefficients"]) == (k in wide)
    assert on["prefill"]["coefficients"] == shared["prefill"]["coefficients"]
    assert "rows (moe_tokens) per rung" in on["provenance"]
    with pytest.raises(ValueError, match="set decode_shared_context"):
        fit(labelled, {"form": "history", "decode_rows": True})
    with pytest.raises(ValueError, match="under moe_routing only"):
        fit(
            labelled,
            {"form": "history", "decode_shared_context": True, "decode_rows": True},
        )
    assert env_options({"COMPASS_FIT_DECODE_ROWS": "1"}) == {"decode_rows": True}
    assert env_options({"COMPASS_FIT_DECODE_ROWS": "0"}) == {}


def test_a_rung_a_mad_pass_drops_entirely_gets_coefficient_zero():
    # `shared` gives each rung its own intercept column (named `step@...`).
    # Rung B's two rows share a context feature but carry labels no single
    # non-negative intercept reconciles with rung A's tight fit, so a MAD
    # pass drops both: rung B's column is then all zero among kept rows.
    names = ["context", "step@A", "step@B"]
    rng = np.random.default_rng(1)
    context_a = rng.uniform(1, 2, 60)
    y_a = 0.02 * context_a + 0.03 + rng.normal(0, 1e-5, 60)
    x_a = np.column_stack([context_a, np.ones(60), np.zeros(60)])
    x_b = np.column_stack([[1.5, 1.5], [0, 0], [1, 1]])
    y_b = np.array([3.0, 30.0])

    solved = _solve(np.vstack([x_a, x_b]), np.concatenate([y_a, y_b]), names)

    assert not solved["keep"][-2:].any()
    assert solved["coef"][2] == 0.0
    assert np.isfinite(solved["coef"]).all()


def test_a_fit_at_the_pass_limit_ends_there_with_the_vector_it_reached(monkeypatch):
    """Each step's label is the max of two ranks' prices under (1, 2, 3), one
    label doubled. Unlimited, the passes settle at that law at the 11th and a
    MAD round drops the doubled step. Limited to one pass, the first round
    ends at the limit: the fit keeps the vector that pass reached, its `F`
    the one recorded and below the start's, and runs no MAD round."""
    from scipy.optimize import nnls

    from compass.pricing.step import step_linear_fit

    rng = np.random.default_rng(0)
    x = np.ones((60, 2, 3))
    x[..., 1] = rng.uniform(0, 1, (60, 2))
    x[..., 2] = rng.uniform(0, 1, (60, 2))
    y = (x @ [1.0, 2.0, 3.0]).max(axis=1)
    y[7] *= 2.0
    real = np.ones((60, 2), dtype=bool)
    names = ["step", "context", "graph_padding"]

    def cost(c):
        return float((((x @ c).max(axis=1) / y - 1) ** 2).sum())

    settled = _fit_form(x, real, y, names)
    passes = settled["passes"]
    assert (passes["start"], passes["count"], passes["stop"]) == (
        "all_rows",
        11,
        "settled",
    )
    assert settled["coef"] == pytest.approx([1.0, 2.0, 3.0], rel=1e-9)
    assert np.flatnonzero(~settled["keep"]).tolist() == [7]

    monkeypatch.setattr(step_linear_fit, "FIT_PASSES", 1)
    limited = _fit_form(x, real, y, names)
    passes = limited["passes"]
    assert (passes["start"], passes["count"], passes["stop"]) == (
        "all_rows",
        1,
        "limit",
    )
    assert limited["keep"].all()
    assert passes["F"] == pytest.approx(cost(limited["coef"]), rel=1e-9)
    start = nnls((x / y[:, None, None]).reshape(-1, 3), np.ones(120))[0]
    assert passes["F"] < cost(start)
    assert limited["coef"] != pytest.approx([1.0, 2.0, 3.0], rel=1e-3)


def test_the_command_writes_a_law_a_run_file_can_carry(tmp_path, capsys):
    records = [str(_record(tmp_path / f"dp0-{s}.jsonl", _steps(s))) for s in (6, 7)]
    main([*records, "--out", str(tmp_path / "law.json"), *SPEC])

    law = StepLinearLaw(json.loads((tmp_path / "law.json").read_text()))
    assert "2 real records" in law.fitted_on
    out = capsys.readouterr().out
    for form in ("base", "history", "shared"):
        assert f"held out, form {form}" in out


def test_a_rung_too_thin_to_fit_is_named_and_its_steps_refused(tmp_path):
    steps = _steps(8)
    fours = [i for i, s in enumerate(steps) if s[1] == 4][2:]
    steps = [s for i, s in enumerate(steps) if i not in fours]
    law = _fit([_record(tmp_path / "dp0.jsonl", steps)])

    assert law["unfitted"] == {"4": "2 steps for 3 coefficients"}
    assert "4" not in law["decode"]
    with pytest.raises(CostRefused, match="no decode vector for rung 4"):
        StepLinearBackend(StepLinearLaw(law)).price(_view([(1, 900, True)], 4))


def test_a_captured_rung_no_record_reached_is_filled_declared_and_outside_its_hull(
    tmp_path,
):
    # Rungs 2 and 4 fitted, 1, 3 and 8 captured: 3 interpolates them coefficient
    # by coefficient; 8, past the widest, copies rung 4's vector and 1, past the
    # narrowest, rung 2's (#3796). Each prices as declared, never inside a hull,
    # as no step at it was fitted.
    law = _fit([_record(tmp_path / "dp0.jsonl", _steps(9))])
    filled = fill_rungs(law, [1, 2, 3, 4, 8])

    assert set(filled) == {"1", "3", "8"} and law["filled"] == filled
    assert "interpolated in the rung between rungs 2 and 4" in filled["3"]
    assert filled["8"].endswith("rung 4's vector, the widest fitted rung")
    assert filled["1"].endswith("rung 2's vector, the narrowest fitted rung")
    one, two, four = (law["decode"][r]["coefficients"] for r in ("1", "2", "4"))
    three, eight = (law["decode"][r]["coefficients"] for r in ("3", "8"))
    for f in three:
        assert three[f] == pytest.approx((two[f] + four[f]) / 2)
    assert eight == four and one == two
    assert law["decode"]["8"]["filled"] == {"from": [4, 4], "weight": 0.0}
    assert (
        law["filled_rungs"] == filled_rungs(law) == {"decode": [1, 3, 8], "draft": []}
    )
    terms = StepLinearBackend(StepLinearLaw(law)).price(_view([(1, 900, True)], 3))
    assert {t.provenance.method for t in terms.terms} == {Method.DECLARED}
    assert {t.provenance.source for t in terms.terms} == {EXTRAPOLATED}
    assert not any(t.provenance.validated for t in terms.terms)
    assert fill_rungs(law, [1, 2, 3, 4, 8]) == {} and law["filled"] == filled


def test_a_rung_past_the_fitted_ones_is_priced_by_the_widest_fitted_vector(
    tmp_path,
):
    # Rung 4's coefficients three times rung 2's: a line through them, weight 3
    # on rung 4 at rung 8, prices rung 8 at seven times rung 2's coefficients
    # (#3796: rung 64 from rungs 24 and 32 priced the real steps there +56%).
    # The copy prices a rung-8 step by rung 4's vector, its padding to 8 rows
    # aside.
    law = _fit([_record(tmp_path / "dp0.jsonl", _steps(9))])
    law["decode"]["4"]["coefficients"] = {
        f: 3 * v for f, v in law["decode"]["2"]["coefficients"].items()
    }
    line = {f: 7 * v for f, v in law["decode"]["2"]["coefficients"].items()}
    fill_rungs(law, [2, 4, 8])
    assert law["decode"]["8"]["coefficients"] == law["decode"]["4"]["coefficients"]
    backend = StepLinearBackend(StepLinearLaw(law))
    rows = [(1, 900, True)] * 4
    at8 = backend.price(_view(rows, 8)).target_seconds
    at4 = backend.price(_view(rows, 4)).target_seconds
    old = json.loads(json.dumps(law))
    old["decode"]["8"]["coefficients"] = line
    was = StepLinearBackend(StepLinearLaw(old)).price(_view(rows, 8)).target_seconds
    assert at4 <= at8 < 1.05 * at4 and was > 2 * at8


def test_the_filled_rungs_a_target_record_ran_at_are_named_with_their_share():
    law = {
        "decode": {},
        "filled": {
            "40": "rung 40 filled",
            "64": "rung 64 filled",
            "draft 64": "rung 64 filled",
        },
    }
    assert filled_rungs(law) == {"decode": [40, 64], "draft": [64]}
    share = filled_share(law, {"16": 10, "32": 30, "64": 60})
    assert share == {"steps": 60, "share": 0.6, "rungs": [64]}
    assert filled_share(law, {}) == {"steps": 0, "share": 0.0, "rungs": []}
    assert filled_share({"decode": {}}, {"64": 5})["share"] == 0.0
    warning = filled_warning(law)
    assert warning.startswith(
        "WARNING: no record reached decode rungs 40, 64; draft rungs 64:"
    )
    assert filled_warning({"decode": {}}) is None


def test_the_outlier_scale_is_read_over_every_step_so_it_does_not_shrink(tmp_path):
    # Half the prefill steps scatter by 1%, half by 15%. A scale read over the
    # kept steps alone shrinks each pass toward the 1% half and drops 40%.
    steps = _steps(9, n=400)
    rng = np.random.default_rng(9)
    noise = {
        i: 1 + rng.uniform(-0.15, 0.15) if i % 4 else 1 + rng.uniform(-0.01, 0.01)
        for i in range(400)
    }
    law = _fit([_record(tmp_path / "dp0.jsonl", steps, stretch=noise)])

    fitted = law["prefill"]["fit"]
    assert (
        fitted["dropped"] + fitted["warm"] < (fitted["samples"] + fitted["dropped"]) / 3
    )


@pytest.mark.parametrize("kept", [3, 0])
def test_a_law_with_prefill_too_thin_to_fit_loads_and_refuses_prefill(tmp_path, kept):
    steps = _steps(10)
    prefill = [i for i, s in enumerate(steps) if s[1] is None and not s[0][0][2]]
    steps = [s for i, s in enumerate(steps) if i not in prefill[kept:]]
    law = _fit([_record(tmp_path / "dp0.jsonl", steps)])

    why = f"{kept} steps for 4 coefficients"
    why = why if kept else "no prefill step carries a trace run's busy time"
    assert law["unfitted"] == {"prefill": why}
    backend = StepLinearBackend(StepLinearLaw(law))
    with pytest.raises(CostRefused, match="no prefill vector"):
        backend.price(_view([(100, 100, False)]))
    assert backend.price(_view([(1, 900, True)], 2)).seconds > 0


def test_a_step_mixing_prefill_and_decode_is_cut_not_fitted(tmp_path):
    steps = _steps(11)
    steps[20] = ([(100, 100, False), (1, 900, True)], None, 1.0)
    got = label(_record(tmp_path / "dp0.jsonl", steps))[0]

    assert [(s.step, s.cut) for s in got if s.cut] == [(20, "mixed")]
    law = _fit([tmp_path / "dp0.jsonl"])
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)


def test_the_cost_report_names_the_leading_warm_steps_the_law_names(tmp_path):
    # One record scatters by 1%, the other by 25% after a first step at 1.5
    # times its price. The pooled scatter is narrow, so the fit names that step
    # warm though the wide record's own scatter would not.
    rng = np.random.default_rng(12)
    narrow = {i: 1 + rng.uniform(-0.01, 0.01) for i in range(400)}
    wide = {i: 1 + rng.uniform(-0.25, 0.25) for i in range(240)} | {0: 1.5}
    (tmp_path / "wide").mkdir()
    records = [
        _record(tmp_path / "narrow.jsonl", _steps(12, n=400), stretch=narrow),
        _record(tmp_path / "wide" / "dp0.jsonl", _steps(13), stretch=wide),
    ]
    law = _fit(records)

    assert 0 in law["warm_steps"][1]
    named = [w["step"] for w in cost_accuracy(tmp_path / "wide", law)["warm"]]
    assert sorted(named) == sorted(law["warm_steps"][1])


def test_an_8192_token_prefill_is_priced_in_the_open_top_band(tmp_path):
    law = _fit([_record(tmp_path / "dp0-fit.jsonl", _steps(14))])
    top = ([(8192, 8192, False)], None)
    decode = [s for s in _steps(15) if s[0][0][2]]
    (tmp_path / "steps").mkdir()
    _record(tmp_path / "steps" / "dp0.jsonl", [*decode, (*top, _price(*top))])
    # A law with no held-out errors validates no step.
    prefill = cost_accuracy(tmp_path / "steps", law)["unvalidated"]["prefill"]

    assert prefill["steps"] == 1
    assert list(prefill["bands"]) == ["prefill tokens 8192+"]


# Host laws, ns-exact on (1, tokens, seqs). Decode's seqs equal its tokens, so
# its law is written on tokens alone, as the fit returns it.
HOST = {
    "decode": {
        "E": [2e-4, 3e-6, 0.0],
        "W_pre": [3e-4, 5e-6, 0.0],
        "W_launch": [1e-4, 2e-6, 0.0],
        "W_post": [1.5e-4, 4e-6, 0.0],
    },
    # A prefill row past the first is a request the forward admits: what they
    # add to `E` is `HOST_ADMIT`'s, its intercept once.
    "prefill": {
        "E": [4e-4, 2e-8, 0.0],
        "W_pre": [6e-4, 1e-7, 8e-5],
        "W_launch": [2e-4, 3e-8, 2e-5],
        "W_post": [3e-4, 1e-9, 6e-5],
    },
    "middle": {
        "E": [5e-4, 3e-8, 0.0],
        "W_pre": [7e-4, 9e-8, 7e-5],
        "W_launch": [2.5e-4, 2e-8, 3e-5],
    },
}
#: A forward's `E` if it admits requests, per prompt token past the hit and in it.
HOST_ADMIT = [3e-4, 2e-8, 1e-9]
KEY = {"host_cpu": "test cpu", "atom": "0" * 64, "model": None, "engine": {}}
IDLE_NS = 10**9
#: Device work between forwards, which a decode's label takes and a prefill's does not.
GAP_NS = 40_000
#: An output forward's sampler launch, after the model's and before its token read.
SAMPLE_NS = 20_000


def _timed_record(path, steps, idle_after=(), key=KEY, gap=0, scale=None):
    """`steps` as a real record with device windows and host stamps.

    Each forward runs the host laws' segments and its price on the device, by
    the recurrence: a device that reaches a forward before its launch ends
    waits for it, which stretches the window. An output forward launches its
    sampler for `SAMPLE_NS` after the model, then waits for its token read.
    Every fourth step's prefill is a middle chunk, and `gap` ns of device work
    runs between forwards; `scale` multiplies a step's host segment, keyed
    `(step, segment)`. Returns the record and its launch-exposed steps.
    """
    t, device_end, output_end, owner, lines, exposed = 0, None, None, 0, [], []
    for i, (rows, rung, seconds) in enumerate(steps):
        if i - 1 in idle_after:
            owner += 1
            t += IDLE_NS
        ids = [owner] + [10_000 + i * 10 + j for j in range(len(rows) - 1)]
        prefill, output = not rows[0][2], bool(rows[0][2] or i % 4)
        kind = "decode" if not prefill else "prefill" if output else "middle"
        x = (1, sum(r[0] for r in rows), len(rows))
        ns = {k: round(float(np.dot(c, x)) * 1e9) for k, c in HOST[kind].items()}
        # Its rows past the first are requests it admits, each its only prefill row.
        new = [(q, n - q) for q, n, d in rows[1:] if not d]
        a = (len(new), sum(u for u, _ in new), sum(c for _, c in new))
        ns["E"] += round(float(np.dot(HOST_ADMIT, (min(a[0], 1), *a[1:]))) * 1e9)
        ns = {k: round(v * (scale or {}).get((i, k), 1)) for k, v in ns.items()}
        enter = t + ns["E"]
        g0 = enter + ns["W_pre"] // 2
        g1 = g0 + 1000
        l0 = g1 + ns["W_pre"] - ns["W_pre"] // 2
        r0 = l0 + ns["W_launch"]
        l1 = r0 - SAMPLE_NS * output  # the sampler launches after the model
        start = l0 if device_end is None else max(device_end + gap, l0)
        busy = round(seconds * 1e9) + max(0, l1 - start)
        if start < l1:
            exposed.append(i)
        line = {
            "step": i,
            "dp_rank": 0,
            "is_dummy_run": False,
            "produces_output": output,
            "batch": [[r, q, n] for r, (q, n, _) in zip(ids, rows)],
            "named": [],
            "rows": [list(r) for r in rows],
            "rung": rung,
            "t_enter_ns": enter,
            "t_gate_ns": [g0, g1],
            "t_launch_ns": [l0, l1],
            "d_busy_ns": busy,
        }
        if device_end is not None:
            line["d_gap_ns"] = start - device_end
        device_end = start + busy
        t = r0
        if output:
            r1 = r0 if output_end is None else max(r0, output_end)
            line["t_recv_ns"] = [r0, r1]
            t = r1 + ns["W_post"]
            output_end = device_end
        line["t_exit_ns"] = t
        lines.append(line)
    path.write_text("".join(json.dumps(traced(line)) + "\n" for line in lines))
    if key is not None:
        path.with_suffix(".key.json").write_text(json.dumps(key))
    _engine_file(path, ENGINE | (key or {}).get("engine", {}))
    return path, exposed


def test_device_busy_time_and_host_laws_are_recovered_from_a_timed_record(tmp_path):
    steps = _steps(14, n=400)
    record, exposed = _timed_record(
        tmp_path / "dp0.jsonl", steps, {60, 201}, gap=GAP_NS
    )

    # The first forward and the two after idle find the device waiting on them:
    # the decode is cut, the prefills keep the wait in their label.
    assert exposed == [0, 61, 202]
    got = label(record)[0]
    assert [(s.step, s.cut) for s in got if s.cut] == [(61, "exposed")]
    labelled = {s.step: s.device_s for s in got}
    assert labelled[61] is None and labelled[202] > steps[202][2]
    assert labelled[62] == pytest.approx(steps[62][2], rel=1e-6)
    assert labelled[63] == pytest.approx(steps[63][2] + GAP_NS * 1e-9, rel=1e-6)

    law = _fit([record])
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-5)
    decode = dict(DECODE["2"], step=DECODE["2"]["step"] + GAP_NS * 1e-9)
    assert law["decode"]["2"]["coefficients"] == pytest.approx(decode, rel=1e-5)

    host, report = fit_host(label_records([record])[0])
    assert host["key"] == KEY
    assert report["cut"] == {"idle": 2}
    assert report["unfitted"] == {}
    assert report["decode.E"]["zero"] == ["seqs"]
    assert set(host["laws"]["middle"]) == {"E", "W_pre", "W_launch"}
    for kind, segments in HOST.items():
        for segment, c in segments.items():
            got = host["laws"][kind][segment]
            assert got == pytest.approx(c, rel=1e-4, abs=1e-12), f"{kind}.{segment}"
    assert host["admit"] == pytest.approx(HOST_ADMIT, rel=1e-4, abs=1e-12)


def test_a_prefill_pass_is_labelled_by_a_trace_run_s_busy_time_alone(tmp_path):
    """On this MTP record a prefill step without busy lines is cut untraced,
    and the fit names the prefill vector unfitted. In a trace run, whose run
    directory holds its traces, the busy lines label each prefill pass, each
    decode is cut as traced and no step has host labels, and its `steps`
    directory copied alone labels the same; without its busy lines it
    refuses."""
    (tmp_path / "steps").mkdir()
    record, _ = _timed_record(tmp_path / "steps" / "dp0.jsonl", _steps(14, n=40))
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    for s in lines:
        for k in [k for k in s if k[:2] == "b_"]:
            del s[k]
        s["d_target_ns"], s["d_propose_ns"] = s["d_busy_ns"] // 2, s["d_busy_ns"] // 8
    record.write_text("".join(json.dumps(s) + "\n" for s in lines))
    prefill = {s["step"] for s in lines if not s["rows"][0][2]}

    got = label(record)[0]
    assert {s.cut for s in got if s.step in prefill} == {"untraced"}
    assert all(s.host for s in got)
    why = "no prefill step carries a trace run's busy time"
    assert _fit([record])["unfitted"]["prefill"] == why

    busy = {n: (1000 + n, 200 + n, 50 + n) for n in prefill}
    record.with_suffix(".busy.jsonl").write_text(
        "".join(
            json.dumps(
                {"step": n, "b_target_ns": t, "b_draft_ns": d, "b_propose_ns": p}
            )
            + "\n"
            for n, (t, d, p) in busy.items()
        )
    )
    (tmp_path / "trace").mkdir()
    got = label(record)[0]
    assert all(s.host == {} for s in got)
    assert {s.cut for s in got if s.step not in prefill} == {"traced"}
    for s in (s for s in got if s.step in prefill):
        t, d, p = (x * 1e-9 for x in busy[s.step])
        assert (s.cut, s.device_s, s.draft_s) == (None, t, d)
        assert s.propose_s == (p if s.view.produces_output else None)
    copied = tmp_path / "copied" / "steps"
    shutil.copytree(record.parent, copied)
    assert label(copied / record.name)[0] == got
    record.with_suffix(".busy.jsonl").unlink()
    with pytest.raises(ValueError, match="trace run's record with no dp0.busy.jsonl"):
        label(record)


def test_a_launch_a_first_use_compile_stalls_is_named_and_left_out_with_the_next(
    tmp_path,
):
    """Ten output prefills' launches stall on a compile, each 20 times its law
    but 106's twice, and the decode after each enters 0.9% late, inside the MAD floor,
    as its period takes up the stall. Decode 251's launch runs 6 times its law,
    decode 151's 3 times: a decode's launch counts as a compile only past
    `WARM_FACTOR`, a prefill's whenever the fit drops it above its law.
    Decode 151's launch stays in its law, which drops no sample."""
    jit = list(range(102, 142, 4))
    scale = {(n, "W_launch"): 20 for n in jit} | {(n + 1, "E"): 1.009 for n in jit}
    scale |= {(106, "W_launch"): 2, (151, "W_launch"): 3, (251, "W_launch"): 6}
    record, _ = _timed_record(tmp_path / "dp0.jsonl", _steps(14, n=400), scale=scale)

    host, report = fit_host(label_records([record])[0])
    assert list(report["jit_steps"].values()) == [sorted(jit + [251])]
    for kind, segments in HOST.items():
        for segment, c in segments.items():
            if (kind, segment) == ("decode", "W_launch"):
                continue
            got = host["laws"][kind][segment]
            assert got == pytest.approx(c, rel=1e-4, abs=1e-12), f"{kind}.{segment}"
    assert report["decode.W_launch"]["dropped"] == 0
    assert host["laws"]["decode"]["W_launch"][0] > HOST["decode"]["W_launch"][0]


def test_records_under_two_host_keys_are_refused(tmp_path):
    other = dict(KEY, host_cpu="another cpu")
    a = _timed_record(tmp_path / "a.jsonl", _steps(15))[0]
    b = _timed_record(tmp_path / "b.jsonl", _steps(16), key=other)[0]
    c = _timed_record(tmp_path / "c.jsonl", _steps(17), key=None)[0]

    for pair in ([a, b], [a, c]):
        with pytest.raises(ValueError, match="2 host keys"):
            fit_host(label_records(pair)[0])
    main([str(c), "--out", str(tmp_path / "law.json"), *SPEC])
    assert "host" not in json.loads((tmp_path / "law.json").read_text())


def test_a_record_without_device_windows_is_refused_by_the_fit_and_the_cost_check(
    tmp_path,
):
    (tmp_path / "steps").mkdir()
    record = _record(tmp_path / "steps" / "dp0.jsonl", _steps(18))
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    record.write_text(
        "".join(
            json.dumps({k: v for k, v in x.items() if k != "d_busy_ns"}) + "\n"
            for x in lines
        )
    )

    with pytest.raises(ValueError, match="has no device windows"):
        _fit([record])
    with pytest.raises(ValueError, match="has no device windows"):
        cost_accuracy(tmp_path / "steps", {"provenance": "planted", "decode": {}})


def test_the_command_writes_host_laws_a_run_file_takes_and_scores_them_held_out(
    tmp_path, capsys
):
    records = [
        str(_timed_record(tmp_path / f"dp0-{s}.jsonl", _steps(s))[0]) for s in (19, 20)
    ]
    main([*records, "--out", str(tmp_path / "law.json"), *SPEC])

    law = json.loads((tmp_path / "law.json").read_text())
    StepLinearLaw(law)
    assert set(law["host"]) == {"key", "laws", "admit"}
    assert {len(c) for s in law["host"]["laws"].values() for c in s.values()} == {3}
    out = capsys.readouterr().out
    assert "held out, host laws" in out and "host decode W_post | " in out


def test_the_host_key_reads_atom_outside_compass_and_the_real_runner_writes_it(
    tmp_path, monkeypatch
):
    from test_parity_record import ENV, _config, _drive, _Runner

    import atom
    from compass.engines.atom.run import host_key

    tree, sim = tmp_path / "atom", tmp_path / "compass" / "sim.py"
    tree.mkdir()
    sim.parent.mkdir()
    (tree / "engine.py").write_text("a = 1\n")
    sim.write_text("b = 1\n")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text('{"hidden_size": 8}')
    monkeypatch.setattr(atom, "__file__", str(tree / "__init__.py"))
    config = SimpleNamespace(
        model=str(tmp_path / "model"),
        enforce_eager=True,
        kv_cache_block_size=16,
        kv_cache_dtype="bf16",
        quant_config=SimpleNamespace(compute_hash=lambda: "q"),
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    key = host_key(config)
    assert key["host_cpu"] and key["model"].startswith("sha256:")
    assert key["engine"]["kv_cache_block_size"] == 16
    sim.write_text("b = 2\n")
    assert host_key(config) == key
    (tree / "engine.py").write_text("a = 2\n")
    assert host_key(config)["atom"] != key["atom"]

    batches = _drive(tmp_path / "source", monkeypatch, {0: [0]})[0][0]
    monkeypatch.setenv(ENV, str(tmp_path / "out"))
    runner = _Runner(_config())
    runner.host_key = key
    runner.forward(batches[0])
    assert json.loads((tmp_path / "out" / "dp0.key.json").read_text()) == key


def test_the_host_key_leaves_out_what_only_a_simulated_run_reaches(
    tmp_path, monkeypatch
):
    import shutil
    from pathlib import Path

    import atom
    from compass.engines.atom.run import host_key

    src, tree = Path(atom.__file__).parent, tmp_path / "atom"
    (tree / "model_engine").mkdir(parents=True)
    (tmp_path / "compass/core").mkdir(parents=True)
    for name in ("time_shim", "zmq_shim"):
        shutil.copy(
            src / f"../compass/core/{name}.py", tree / f"../compass/core/{name}.py"
        )
    shutil.copy(src / "model_engine/scheduler.py", tree / "model_engine/scheduler.py")
    monkeypatch.setattr(atom, "__file__", str(tree / "__init__.py"))
    config = SimpleNamespace(
        model=str(tmp_path / "model"),
        enforce_eager=True,
        kv_cache_block_size=16,
        kv_cache_dtype="bf16",
        quant_config=SimpleNamespace(compute_hash=lambda: "q"),
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    key = host_key(config)["atom"]

    def edited(name, old, new):
        text = (src / name).read_text()
        assert old in text
        (tree / name).write_text(text.replace(old, new, 1))
        try:
            return host_key(config)["atom"]
        finally:
            shutil.copy(src / name, tree / name)

    body = "\n    edited = 1\n"
    core = "../compass/core/"
    socket = "class _Socket:\n"
    assert edited(core + "zmq_shim.py", socket, socket[:-1] + body) == key
    aio = "class _AsyncSocket(_Socket):\n"
    assert edited(core + "zmq_shim.py", aio, aio[:-1] + body) == key
    read_time = "def read_time() -> float:\n"
    assert edited(core + "time_shim.py", read_time, read_time[:-1] + body) == key
    read_ns = "def read_monotonic_ns() -> int:\n"
    assert edited(core + "time_shim.py", read_ns, read_ns[:-1] + body) == key
    assert edited(core + "zmq_shim.py", "def __getattr__", "def _getattr") != key
    assert edited(core + "time_shim.py", "def read_monotonic", "def _read") != key
    assert edited("model_engine/scheduler.py", "\n", "\nedited = 1\n") != key


def test_the_host_key_hashes_clock_code_by_whether_a_real_run_reaches_it(
    tmp_path, monkeypatch
):
    import shutil
    from pathlib import Path

    import atom
    from compass.core import runtime
    from compass.engines.atom.run import host_key

    src, tree = Path(runtime.__file__), tmp_path / "atom"
    moved = tmp_path / "compass/core/runtime.py"
    tree.mkdir()
    moved.parent.mkdir(parents=True)
    shutil.copy(src, moved)
    monkeypatch.setattr(atom, "__file__", str(tree / "__init__.py"))
    config = SimpleNamespace(
        model=str(tmp_path / "model"),
        enforce_eager=True,
        kv_cache_block_size=16,
        kv_cache_dtype="bf16",
        quant_config=SimpleNamespace(compute_hash=lambda: "q"),
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    text = src.read_text()

    def key(old="", new=""):
        assert old in text
        moved.write_text(text.replace(old, new, 1))
        return host_key(config)["atom"]

    base = key()
    assert key("in COLLECTIVES:", "in COLLECTIVES[:1]:") == base
    assert key('"all_gather all_gather_into', '"all_gather_into') == base
    assert key("#: The `torch.distributed` collectives", "\n\n#: The ones") == base
    assert key("return True\n\n\ndef settle", "return False\n\n\ndef settle") == base
    assert key("REPLY_WAIT_S = 10.0", "REPLY_WAIT_S = 20.0") == base
    assert key('STEP = "step"', 'STEP = "steps"') == base
    assert key(" or (reply.predicted_s,)", "") != base
    assert key('_installed: "LPRuntime | None" = None', "_installed = None") != base
    assert key("\ndef now(", "\nedited = 1\ndef now(") != base
    assert key("rt.notify(STEP)", "rt.notify(STEP)\n        rt.notify(STEP)") != base


def test_the_host_key_leaves_out_a_listed_files_module_docstring(tmp_path, monkeypatch):
    import atom
    from compass.engines.atom.run import host_key

    tree = tmp_path / "atom"
    (tree / "utils").mkdir(parents=True)
    monkeypatch.setattr(atom, "__file__", str(tree / "__init__.py"))
    config = SimpleNamespace(
        model=str(tmp_path / "model"),
        enforce_eager=True,
        kv_cache_block_size=16,
        kv_cache_dtype="bf16",
        quant_config=SimpleNamespace(compute_hash=lambda: "q"),
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
    )

    (tmp_path / "compass/core").mkdir(parents=True)
    shim = "../compass/core/zmq_shim.py"

    def key(name, doc, now=0):
        body = f"class _Socket:\n    x = 1\n\ndef now():\n    return {now}\n"
        (tree / name).write_text(f'"""{doc}"""\n\n{body}')
        try:
            return host_key(config)["atom"]
        finally:
            (tree / name).unlink()

    base = key(shim, "One.")
    assert key(shim, "One,\nthen\ntwo.") == base
    assert key(shim, "One.", now=1) != base
    assert key("utils/other.py", "One.") != key("utils/other.py", "Two.")


def test_a_run_refuses_host_laws_fitted_under_another_key(tmp_path, monkeypatch):
    from test_memory_readings import DOCUMENT, META_8B
    from test_run_step_grid import deployment, publish, run_file

    from compass.cost.artifacts import Kind, keyed_platform, machine_platform
    from compass.cost.spec import MachineSpec
    from compass.engines.atom import run as compass_run

    laws = {"decode": {"E": [1e-4, 0.0, 0.0]}}
    spec = machine_platform(MachineSpec.from_mapping(DOCUMENT))
    cases = (("same", {}), ("other", {"model": "sha256:" + "f" * 64}), ("none", None))
    for name, other in cases:
        (tmp_path / name).mkdir()
        r = deployment(tmp_path / name)
        publish(tmp_path / name, r)
        key = compass_run.host_key(r.config) | keyed_platform(Kind.HOST_LAWS, spec)
        host = {"laws": laws}
        if other is not None:
            host["key"] = dict(key, **other)
        run = run_file(tmp_path / name, monkeypatch, host=host)
        monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / name / "now.bin"))
        compass_run._PublishedClock(
            compass_run.ENGINE, compass_run.channel_table(run), None
        )
        if other == {}:
            compass_run.runner(r, META_8B)
            assert r.compass_host.laws == laws
        else:
            differ = list(other or key)
            with pytest.raises(ValueError, match=re.escape(f"another {differ}")):
                compass_run.runner(r, META_8B)


SLOT = {"step": 0.02, "context": 1e-8, "graph_padding": 5e-9, "slot": 7.5e-8}


def _slot_steps(seed, n, k=4, uniform=False, faint=False):
    """Rung-8 decode steps whose cost reads their rows in order: the largest summed
    context of the rows `i = r (mod k)`, padding left out, at four times `SLOT`'s.

    Every step is wider than 4 rows, so its order moves `slot(k)`. With
    `uniform`, every row of a step holds one context and a step is 1 to 8 rows
    wide: no order moves `slot(k)`, and the rung's three features cannot
    express it. With `faint`, the `slot` term carries 12% of its weight and
    each step's seconds a 3% scatter: the column cuts the MAD by under a tenth.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        width = int(rng.integers(1 if uniform else 5, 9))
        context = rng.integers(1000, 60000, size=width)
        if uniform:
            context[:] = context[0]
        rows = [(1, int(c), True) for c in context]
        view = _view(rows, 8)
        modded = max(int(context[r::k].sum()) for r in range(min(k, width)))
        seconds = (
            SLOT["step"]
            + SLOT["context"] * int(context.sum())
            + SLOT["graph_padding"] * view.graph_padding
            + 4 * SLOT["slot"] * (0.12 if faint else 1.0) * modded
        )
        if faint:
            seconds *= rng.normal(1.0, 0.03)
        out.append((rows, 8, seconds))
    return out


def test_a_rung_whose_cost_follows_row_order_adopts_slot_and_prices_the_order(
    tmp_path,
):
    records = [
        _record(tmp_path / f"dp0-{s}.jsonl", _slot_steps(s, 150)) for s in (20, 21)
    ]
    law = _fit(records)

    vector = law["decode"]["8"]
    assert vector["slot"] == 4
    assert vector["coefficients"] == pytest.approx(SLOT, rel=1e-4, abs=1e-12)
    evidence = vector["fit"]["slot"]
    assert (
        evidence["shuffled_mad"] > 0.9 * evidence["mad_without"] > vector["fit"]["mad"]
    )
    assert set(evidence["held_out_p50"]) == {"0", "1"}

    # The records' own cost leaves the padding out; the law counts it at a context of 1.
    backend = StepLinearBackend(StepLinearLaw(law))
    recorded = [step for s in (20, 21) for step in _slot_steps(s, 150)]
    assert {len(rows) for rows, _, _ in recorded} == {5, 6, 7, 8}
    for rows, rung, seconds in recorded:
        price = backend.price(_view(rows, rung)).seconds
        assert price == pytest.approx(seconds, rel=7e-5)
    # The cost's own coefficients, not refitted, on the graphs their rows fill.
    stated = {**vector, "coefficients": SLOT}
    own = StepLinearBackend(StepLinearLaw({**law, "decode": {"8": stated}}))
    for rows, rung, seconds in recorded:
        if len(rows) == rung:
            price = own.price(_view(rows, rung)).seconds
            assert price == pytest.approx(seconds, rel=1e-9)

    # One multiset of rows in two orders: rows 0 and 4 share a residue mod 4.
    rows = [(1, c, True) for c in (50000, 1000, 1000, 1000, 50000, 1000)]
    apart = rows[:3] + rows[4:5] + rows[3:4] + rows[5:]
    together = backend.price(_view(rows, 8))
    assert together.terms[-1].name == "decode.slot"
    assert together.seconds - backend.price(_view(apart, 8)).seconds == (
        pytest.approx(SLOT["slot"] * 4 * 49000, rel=1e-3)
    )


@pytest.mark.parametrize(
    "weights, k, by_hand",
    [
        ([3, 1, 4, 1, 5, 9, 2, 6], 1, 31),
        ([3, 1, 4, 1, 5, 9, 2, 6], 2, 2 * 17),
        ([3, 1, 4, 1, 5, 9, 2, 6], 4, 4 * 10),
        ([3, 1, 4, 1, 5, 9, 2, 6], 6, 2 * 17),  # g = 2
        ([3, 1, 4, 1, 5, 9], 4, 2 * 12),  # g = 2
        ([3, 1, 4, 1, 5, 9, 2, 6], 16, 8 * 9),  # past the rows, which divide it
        ([3, 1, 4, 1, 5, 9], 16, 2 * 12),  # past the rows, g = 2
    ],
)
def test_slot_is_g_times_the_largest_sum_over_every_gth_row(weights, k, by_hand):
    assert slot(weights, k) == by_hand


def test_a_graph_s_padding_rows_count_last_at_a_context_of_one(tmp_path):
    law = _fit(
        [_record(tmp_path / f"dp0-{s}.jsonl", _slot_steps(s, 150)) for s in (20, 21)]
    )
    rows = [(1, c, True) for c in (10, 60, 10, 10, 10)]

    term = StepLinearBackend(StepLinearLaw(law)).price(_view(rows, 8)).terms[-1]

    # Rows 1 and 5, a context of 60 and a padding row, times 4.
    assert term.seconds == law["decode"]["8"]["coefficients"]["slot"] * 244
    assert graph_contexts([50, 10, 60], 5) == [50, 10, 60, 1, 1]
    assert graph_contexts([50, 10, 60], None) == [50, 10, 60]


def test_a_law_holding_rowmod_is_refused_by_name():
    columns = ("step", "context", "graph_padding", "rowmod")
    spec = {"coefficients": dict.fromkeys(columns, 1.0), "rowmod": 4, "hull": {}}
    with pytest.raises(ValueError, match="decode rung 8 vector .*'rowmod'"):
        StepLinearLaw({"provenance": "an old fit", "decode": {"8": spec}})


@pytest.mark.parametrize(
    "steps, k, uniform, faint",
    [
        ((150, 99), 4, False, False),
        ((150, 150), 4, True, False),
        ((150, 150), 2, False, False),
        ((150, 150), 4, False, True),
    ],
    ids=[
        "a cell under 100 steps",
        "an order shuffling cannot move",
        "a held-out cell priced worse",
        "a column cutting the MAD by under a tenth",
    ],
)
def test_a_rung_keeps_its_law_unless_every_cell_and_the_order_support_slot(
    tmp_path, steps, k, uniform, faint
):
    # The second record's cost follows rows mod `k`, the first's mod 4.
    records = [
        _record(
            tmp_path / "dp0-20.jsonl", _slot_steps(20, steps[0], 4, uniform, faint)
        ),
        _record(
            tmp_path / "dp0-21.jsonl", _slot_steps(21, steps[1], k, uniform, faint)
        ),
    ]
    law = _fit(records)

    assert "slot" not in law["decode"]["8"]
    assert set(law["decode"]["8"]["coefficients"]) == {
        "step",
        "context",
        "graph_padding",
    }


def _validated(backend, rows, rung=None):
    """Whether every term of the step is validated; one answer per step."""
    flags = {t.provenance.validated for t in backend.price(_view(rows, rung)).terms}
    assert len(flags) == 1
    return flags.pop()


def test_the_command_writes_held_out_errors_and_validates_only_inside_their_hull(
    tmp_path,
):
    records = [str(_record(tmp_path / f"dp0-{s}.jsonl", _steps(s))) for s in (6, 7)]
    main([*records, "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    bands = written["decode"]["2"]["held_out"]["bands"]
    assert set(bands) == {"decode rung 2"}
    assert bands["decode rung 2"]["steps"] == sum(
        rung == 2 for s in (6, 7) for _, rung, _ in _steps(s)
    )
    assert abs(bands["decode rung 2"]["p50"]) < 1e-6
    assert written["prefill"]["held_out"]["bands"]
    backend = StepLinearBackend(StepLinearLaw(written))
    # Every step of both records was priced held out, so every one is inside.
    for s in (6, 7):
        for rows, rung, _ in _steps(s):
            assert _validated(backend, rows, rung)
    assert not _validated(backend, [(1, 10**6, True), (1, 10**6, True)], 2)
    assert not _validated(backend, [(9000, 9000, False)])


def test_a_rung_only_one_record_holds_gets_no_held_out_errors(tmp_path):
    no_fours = [s for s in _steps(7) if s[1] != 4]
    records = [
        str(_record(tmp_path / "dp0-6.jsonl", _steps(6))),
        str(_record(tmp_path / "dp0-7.jsonl", no_fours)),
    ]
    main([*records, "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    assert "held_out" in written["decode"]["2"]
    assert "held_out" not in written["decode"]["4"]
    backend = StepLinearBackend(StepLinearLaw(written))
    fours = [rows for rows, rung, _ in _steps(6) if rung == 4]
    assert not any(_validated(backend, rows, 4) for rows in fours)


def test_a_shape_only_a_dropped_outlier_reached_prices_extrapolated_and_validated(
    tmp_path,
):
    # Two rows past every recorded context, three times slower than the law:
    # the fit drops it, the law fitted on the other record prices it.
    far = [(1, 150_000, True), (1, 150_000, True)]
    steps = _steps(6)
    steps.insert(101, (far, 2, _price(far, 2)))
    records = [
        str(_record(tmp_path / "dp0-6.jsonl", steps, stretch={101: 3.0})),
        str(_record(tmp_path / "dp0-7.jsonl", _steps(7))),
    ]
    main([*records, "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    assert written["decode"]["2"]["fit"]["dropped"] == 1
    cost = StepLinearBackend(StepLinearLaw(written)).price(_view(far, 2))
    assert {t.provenance.source for t in cost.terms} == {"step-linear-extrapolated"}
    assert {t.provenance.validated for t in cost.terms} == {True}


def test_a_law_without_held_out_errors_prices_every_term_unvalidated(tmp_path):
    record = str(_record(tmp_path / "dp0-6.jsonl", _steps(6)))
    main([record, "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    assert "held_out" not in json.dumps(written)
    backend = StepLinearBackend(StepLinearLaw(written))
    assert not any(_validated(backend, rows, rung) for rows, rung, _ in _steps(6))


def test_a_slot_rung_is_validated_on_its_slot_coordinate_too(tmp_path):
    records = [
        _record(tmp_path / f"dp0-{s}.jsonl", _slot_steps(s, 150)) for s in (20, 21)
    ]
    samples = label_records(records)[0]
    law, report = fit(samples)
    mark_held_out(law, report, samples)
    backend = StepLinearBackend(StepLinearLaw(law))

    assert law["decode"]["8"]["slot"] == 4
    assert all(_validated(backend, rows, 8) for rows, _, _ in _slot_steps(20, 150))
    # Five rows the records' contexts span, ordered so one class mod 4 holds 98%
    # of their context, which no recorded order came near.
    lopsided = [(1, c, True) for c in (60000, 1000, 1000, 1000, 60000)]
    assert backend.price(_view(lopsided, 8)).terms[-1].name == "decode.slot"
    assert not _validated(backend, lopsided, 8)


@pytest.mark.parametrize(
    "engines, named",
    [
        (
            [ENGINE | {"kv_cache_dtype": "bf16"}, ENGINE | {"kv_cache_dtype": "fp8"}],
            "two engine configs, differing in ['kv_cache_dtype']",
        ),
        (
            [ENGINE, {"kv_cache_dtype": "bf16"}],
            "differing in ['data_parallel_size', 'kv_cache_dtype']",
        ),
        ([{"kv_cache_dtype": "bf16"}] * 2, "states no data_parallel_size"),
        ([ENGINE, None], "dp0-7.jsonl has no dp0-7.engine.json"),
    ],
    ids=["two configs", "one without the width", "predating the width", "no file"],
)
def test_the_command_refuses_records_without_one_engine_config_naming_the_field(
    tmp_path, engines, named
):
    records = []
    for seed, engine in zip((6, 7), engines):
        records.append(_record(tmp_path / f"dp0-{seed}.jsonl", _steps(seed)))
        if engine is None:
            records[-1].with_suffix(".engine.json").unlink()
        else:
            _engine_file(records[-1], engine)
    with pytest.raises(ValueError, match=re.escape(named)):
        main([*map(str, records), "--out", str(tmp_path / "law.json"), *SPEC])
    assert not (tmp_path / "law.json").exists()


DCP2 = {"decode_context_parallel_size": 2, "dcp_config": {"interleave_size": 1}}


@pytest.mark.parametrize("stated", [False, True], ids=["beside", "--engine"])
def test_a_record_at_decode_context_parallel_width_fits_a_law_keyed_by_it(
    tmp_path, stated
):
    record = _record(tmp_path / "dp0.jsonl", _steps(6))
    _engine_file(record, ENGINE | DCP2)
    (tmp_path / "engine.json").write_text(json.dumps(ENGINE | DCP2))
    engine = ["--engine", str(tmp_path / "engine.json")] if stated else []
    main([str(record), "--out", str(tmp_path / "law.json"), *SPEC, *engine])

    law = json.loads((tmp_path / "law.json").read_text())
    assert law["engine_config"] == ENGINE | DCP2
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)


def test_the_command_refuses_an_engine_file_omitting_the_records_decode_width(
    tmp_path,
):
    record = _record(tmp_path / "dp0.jsonl", _steps(6))
    _engine_file(record, ENGINE | DCP2)
    (tmp_path / "engine.json").write_text(json.dumps(ENGINE))
    with pytest.raises(ValueError, match="contradicts") as refused:
        main(
            [str(record), "--out", str(tmp_path / "law.json"), *SPEC]
            + ["--engine", str(tmp_path / "engine.json")]
        )
    assert "decode_context_parallel_size" in str(refused.value)
    assert not (tmp_path / "law.json").exists()


PCP2 = {"prefill_context_parallel_size": 2, "env": {"ATOM_PCP_MOE_MERGE": "0"}}


@pytest.mark.parametrize("stated", [False, True], ids=["beside", "--engine"])
def test_a_record_at_prefill_context_parallel_width_fits_a_law_keyed_by_it(
    tmp_path, stated
):
    record = _record(tmp_path / "dp0.jsonl", _steps(6))
    _engine_file(record, ENGINE | PCP2)
    (tmp_path / "engine.json").write_text(json.dumps(ENGINE | PCP2))
    engine = ["--engine", str(tmp_path / "engine.json")] if stated else []
    main([str(record), "--out", str(tmp_path / "law.json"), *SPEC, *engine])

    law = json.loads((tmp_path / "law.json").read_text())
    assert law["engine_config"] == ENGINE | PCP2
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)


@pytest.mark.parametrize(
    "spelling",
    ["{out}/steps/dp0.jsonl", "dp0.jsonl", "{tmp}/elsewhere/link/dp0.jsonl"],
    ids=["its path", "from inside it", "by a link"],
)
def test_the_command_refuses_a_record_whose_server_built_an_aiter_module(
    tmp_path, monkeypatch, spelling
):
    """Its run.json is the one beside the steps directory its path resolves
    into: naming a build, nothing is written; without it the record fits."""
    steps = tmp_path / "out/steps"
    steps.mkdir(parents=True)
    _record(steps / "dp0.jsonl", _steps(6))
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/link").symlink_to(steps)
    monkeypatch.chdir(steps)
    record = spelling.format(out=tmp_path / "out", tmp=tmp_path)
    args = [record, "--out", str(tmp_path / "law.json"), *SPEC]

    (tmp_path / "out/run.json").write_text(json.dumps({BUILDS: ["mha_varlen_fwd"]}))
    named = f"{record} is not fitted: its server ran a JIT compile of ['mha_varlen_fwd'] while"
    with pytest.raises(ValueError, match=re.escape(named)):
        main(args)
    assert not (steps / "dp0.cost.jsonl").exists()
    assert not (tmp_path / "law.json").exists()

    (tmp_path / "out/run.json").write_text(json.dumps({"profiled": False}))
    main(args)
    assert (tmp_path / "law.json").exists()


def test_a_dp_law_is_held_out_run_by_run_and_validates_each_steps_costliest_rank(
    tmp_path, monkeypatch
):
    import test_step_linear_dp as dp

    monkeypatch.setattr(dp, "DP", 2)
    runs = {seed: dp._groups(seed, n=120) for seed in (0, 1)}
    records = []
    for seed, groups in runs.items():
        (tmp_path / str(seed)).mkdir()
        records += dp._records(tmp_path / str(seed), groups)
    for path in records:
        _engine_file(path, {"data_parallel_size": 2, "enable_dp_attention": True})
    main([*map(str, records), "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    decode = written["decode"]["4"]["held_out"]["bands"]["decode rung 4"]
    assert decode["steps"] == 120
    assert max(abs(decode["p10"]), abs(decode["p90"])) < 1e-6
    prefill = written["prefill"]["held_out"]["bands"]
    assert sum(b["steps"] for b in prefill.values()) == 120
    backend = StepLinearBackend(StepLinearLaw(written), 2)
    # Rank `i % 2` is step i's costliest by construction.
    views = [vs[i % 2] for groups in runs.values() for i, (vs, _) in enumerate(groups)]
    assert all(
        {t.provenance.validated for t in backend.price(v).terms} == {True}
        for v in views
    )
    far = BatchView((RequestShape(1, 10**6, True),) * 4, graph_rows=4)
    assert not any(t.provenance.validated for t in backend.price(far).terms)
    # The cheaper ranks' rows reach this shape; no step's costliest rank does.
    cheap = BatchView((RequestShape(1, 10_000, True),) * 3, graph_rows=4)
    assert not any(t.provenance.validated for t in backend.price(cheap).terms)


def test_a_dp_law_blind_to_context_hulls_each_step_by_its_rank_of_most_context(
    tmp_path, monkeypatch
):
    import test_step_linear_dp as dp

    monkeypatch.setattr(dp, "DP", 2)

    def step(context):
        return BatchView((RequestShape(1, context, True),) * 2, graph_rows=2)

    records = []
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        # Every step costs the same; the rank of most context alternates.
        span = [(60_000, 80_000), (1, 20_000)]
        groups = [
            ([step(int(rng.integers(*span[r != i % 2]))) for r in range(2)], 0.03)
            for i in range(120)
        ]
        (tmp_path / str(seed)).mkdir()
        records += dp._records(tmp_path / str(seed), groups)
    for path in records:
        _engine_file(path, {"data_parallel_size": 2, "enable_dp_attention": True})
    main([*map(str, records), "--out", str(tmp_path / "law.json"), *SPEC])
    written = json.loads((tmp_path / "law.json").read_text())

    assert written["decode"]["2"]["coefficients"]["context"] == 0.0
    backend = StepLinearBackend(StepLinearLaw(written), 2)
    for context, validated in ((70_000, True), (10_000, False)):
        terms = backend.price(step(context)).terms
        assert {t.provenance.validated for t in terms} == {validated}


def test_a_dp_step_a_peer_ran_as_a_dummy_is_fitted_on_the_ranks_that_ran_it(tmp_path):
    import test_step_linear_dp as dp

    groups = dp._groups(0, n=120)
    records = dp._records(tmp_path, groups)
    # Rank 2 runs a dummy on every third step it is not the slowest on.
    dummied = [i for i in range(0, 120, 3) if i % dp.DP != 2]
    lines = [json.loads(line) for line in records[2].read_text().splitlines()]
    for i in dummied:
        lines[i].update(is_dummy_run=True, batch=[], rows=[[1, 1, True]])
    records[2].write_text("".join(json.dumps(line) + "\n" for line in lines))
    law_ = _fit(records, dp=dp.DP)

    assert law_["cut"]["ranks"] == 0
    fitted = [law_["prefill"], law_["decode"]["4"]]
    assert sum(v["fit"]["samples"] for v in fitted) == 120
    # The dummies ran eagerly (the record states no buckets) and their steps'
    # times carry nothing of theirs, so the dummy columns come out nil.
    prefill = dict(fitted[0]["coefficients"])
    eager = {f: prefill.pop(f) for f in EAGER_DUMMY}
    assert eager == pytest.approx(dict.fromkeys(EAGER_DUMMY, 0.0), abs=1e-9)
    assert prefill == pytest.approx(dp.PREFILL, rel=1e-6)
    assert fitted[1]["coefficients"] == pytest.approx(dp.DECODE, rel=1e-6)


def test_a_routed_dp_law_is_held_out_with_each_step_s_dummy_forwards(tmp_path):
    """Three DP runs whose idle ranks run dummy forwards: each run, held out of
    a fit on the other two, is priced with its steps' dummies reaching one
    token's experts, so the held-out errors are nil, and each step's costliest
    rank lies inside their hull."""
    import test_step_linear_moe_column as moe

    runs = [
        moe._dummy_records(tmp_path / f"run{s}", moe._dummy_groups(s, 120))
        for s in (0, 1, 2)
    ]
    law, samples, options = moe._routed([r for run in runs for r in run])
    report = {"held_out": {}}
    mark_held_out(law, report, samples, options)

    vector = law["decode"][str(moe.RUNG)]
    band = vector["held_out"]["bands"][f"decode rung {moe.RUNG}"]
    assert band["steps"] == 360
    assert max(abs(band["p10"]), abs(band["p90"])) < 1e-6
    assert len(report["held_out"]) == 3
    backend = StepLinearBackend(StepLinearLaw(law), moe.DP)
    views = [vs[0] for vs, _ in moe._dummy_groups(0, 120)]  # rank 0 always works
    validated = {t.provenance.validated for v in views for t in backend.price(v).terms}
    assert validated == {True}
