# SPDX-License-Identifier: MIT
"""The op-level spike's `grade.py --scatter` (#5075): c128's 1800 s TTFT p90
by the owner's ruling of 2026-12-28, (a) with a bound on the scatter. It
passes where the simulations' mean lies within 10% of the reals' and each
simulation lies between the lowest real less 10% and the highest plus 10%;
run by run, the same figures do not pass."""

import importlib.util
import json
from pathlib import Path

import pytest

from compass.tools.validate import runs

GRADE = Path(__file__).resolve().parents[2] / "spike/dsv41_op_level/grade.py"
#: The ruling's provisional figures, first 1795 s (ms): four reals from 7,950
#: to 9,351, mean 8,631; three simulations, mean 8,459.
REALS = [7950.0, 8500.0, 8723.0, 9351.0]
SIMS = [7449.0, 8855.0, 9073.0]


def _grade():
    spec = importlib.util.spec_from_file_location("grade", GRADE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ruling_s_figures_pass_the_scatter_bound_and_not_run_by_run():
    got = _grade().scatter_bound(REALS, SIMS)

    assert got["verdict"] == "pass"
    assert got["mean_error"] == pytest.approx(8459.0 / 8631.0 - 1.0, abs=1e-4)
    assert got["band"] == pytest.approx((7155.0, 10286.1))
    # run by run, each simulation against each real: none passes
    verdicts = {runs._grade("end to end", REALS, s)["verdict"] for s in SIMS}
    assert not verdicts & {"inside the real spread", "within target"}


@pytest.mark.parametrize(
    "sims, why",
    [
        ([7100.0, 8855.0, 9073.0], "a simulation below the band"),
        ([7449.0, 10300.0, 9073.0], "a simulation above the band"),
        ([9600.0, 9700.0, 9800.0], "the mean past 10%"),
    ],
)
def test_the_scatter_bound_fails_on_either_line(sims, why):
    assert _grade().scatter_bound(REALS, sims)["verdict"] == "fail", why


def _run(path: Path, ttfts: list[tuple[float, float]]) -> Path:
    """A run directory whose profiling requests start `s` seconds in, each
    with TTFT `ms`, for (s, ms) in `ttfts`."""
    (path / "artifacts").mkdir(parents=True)
    lines = [
        {
            "metadata": {
                "benchmark_phase": "profiling",
                "request_start_ns": int(s * 1e9),
            },
            "metrics": {"time_to_first_token": {"value": ms}},
        }
        for s, ms in ttfts
    ]
    text = "".join(json.dumps(x) + "\n" for x in lines)
    (path / "artifacts/profile_export.jsonl").write_text(text)
    return path


def test_a_3600_s_real_is_read_over_the_same_window_as_an_1800_s_one(tmp_path):
    # its requests past the window, slower, do not count
    within = [(s, 100.0 + s) for s in range(0, 1795, 5)]
    run = _run(tmp_path / "real6", within + [(s, 9000.0) for s in range(1800, 3600, 5)])

    assert _grade().ttft_p90_within(run, 1795) == pytest.approx(
        _grade().p90([ms for _, ms in within])
    )
