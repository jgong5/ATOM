# SPDX-License-Identifier: MIT
"""``COMPASS_INTAKE_HULL_EXTRAP=<factor>``: a bounded, flagged extrapolation of
the ``http_intake`` term past its hull's top.

A body above the bytes the term was fitted over, ``bytes``' ``hi``, and at most
the factor times ``hi``, is charged the term, ``fixed_s + bytes x per_byte_s``,
as a body inside is, and the frontend hands it in under ``extrapolated_intakes``
(frontend, body bytes, hull, overshoot %), not as a refusal; a body past the
factor, or below ``lo``, is refused as before. Unset, or with every body inside
the hull, nothing changes: the same charges, the same hand-in, byte for byte.
The bursts are `test_compass_event_loop`'s, on its co-hosted authority.
"""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest
from test_compass_event_loop import _burst, run  # noqa: F401

from compass.engines.atom import run as compass_run

INTAKE = {"fixed_s": 2e-3, "per_byte_s": 1e-6, "idle_s": 2e-3, "bytes": [500, 2000]}
REFUSED = (
    "http:intake of a {}-byte body, outside the 500 to 2000 bytes its "
    "http_intake was fitted on"
)


@pytest.fixture
def notes(monkeypatch):
    """This frontend's extrapolated intakes, empty at the start of each test."""
    got = []
    monkeypatch.setattr(compass_run, "_extrapolated_intakes", got)
    return got


def _run_file(monkeypatch, tmp_path, factor=None) -> None:
    """A run file whose host entry states `INTAKE`, and the switch at `factor`,
    or unset for None."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 600.0, "host": {"http_intake": INTAKE}}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    if factor is None:
        monkeypatch.delenv(compass_run.INTAKE_EXTRAP_ENV, raising=False)
    else:
        monkeypatch.setenv(compass_run.INTAKE_EXTRAP_ENV, factor)


def _served(run, monkeypatch, sizes):  # noqa: F811
    """The burst of `sizes`' bodies: when each reached the app, the refusals
    then named, and the frontend's LP name."""
    entered, named, lp = [], [], []

    async def app(scope, receive, send):
        loop = asyncio.get_running_loop()
        entered.append(loop.time())
        named.append(list(loop.rt.refusals))
        lp.append(loop.rt.me.name)

    arrival = _burst(run, monkeypatch, len(sizes), app, sizes)
    return arrival, entered, named[-1], lp[0]


def test_a_body_past_the_top_within_the_factor_is_charged_and_flagged_not_refused(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    # Hull top 2000 x 1.6 = 3200: the 3000-byte body is priced by the term,
    # the 3500-byte one is refused as before.
    _run_file(monkeypatch, tmp_path, "1.6")
    arrival, entered, refused, lp = _served(
        run, monkeypatch, {0: 1000, 1: 3000, 2: 3500}
    )
    first = arrival + 2e-3 + 1000 * 1e-6
    second = first + 2e-3 + 3000 * 1e-6
    assert entered == pytest.approx([first, second, second])
    assert refused == [REFUSED.format(3500)]
    assert len(notes) == 1
    note = notes[0]
    assert note["at"] == pytest.approx(first)
    assert note["charged_s"] == pytest.approx(2e-3 + 3000 * 1e-6)
    assert {k: v for k, v in note.items() if k not in ("at", "charged_s")} == {
        "frontend": lp,
        "bytes": 3000,
        "hull": [500, 2000],
        "overshoot_pct": 50.0,
        "factor": 1.6,
    }


def test_the_top_times_the_factor_is_the_last_body_priced(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    _run_file(monkeypatch, tmp_path, "1.5")
    _, _, refused, _ = _served(run, monkeypatch, {0: 3000, 1: 3001})
    assert [n["bytes"] for n in notes] == [3000]
    assert refused == [REFUSED.format(3001)]


def test_a_body_below_the_hull_is_refused_under_the_switch_too(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    _run_file(monkeypatch, tmp_path, "1.10")
    arrival, entered, refused, _ = _served(run, monkeypatch, {0: 100, 1: 1000})
    # The 100-byte body is charged nothing; the 1000-byte one then its term.
    assert entered == pytest.approx([arrival, arrival + 2e-3 + 1000 * 1e-6])
    assert refused == [REFUSED.format(100)]
    assert notes == []


@pytest.mark.parametrize("factor", [None, "1.10"], ids=["unset", "set"])
def test_inside_the_hull_the_switch_changes_nothing(
    run, monkeypatch, tmp_path, notes, factor  # noqa: F811
):
    _run_file(monkeypatch, tmp_path, factor)
    arrival, entered, refused, _ = _served(run, monkeypatch, {0: 1000, 1: 2000})
    first = arrival + 2e-3 + 1000 * 1e-6
    assert entered == pytest.approx([first, first + 2e-3 + 2000 * 1e-6])
    assert refused == [] and notes == []


def test_unset_a_body_past_the_top_is_refused_as_before(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    _run_file(monkeypatch, tmp_path, None)
    arrival, entered, refused, _ = _served(run, monkeypatch, {0: 1000, 1: 2001})
    first = arrival + 2e-3 + 1000 * 1e-6
    assert entered == pytest.approx([first, first])
    assert refused == [REFUSED.format(2001)] and notes == []


@pytest.mark.parametrize("value", ["0.99", "0", "-1.1", "abc", "inf", "nan", "1,10"])
def test_the_switch_takes_a_finite_factor_of_at_least_one(monkeypatch, tmp_path, value):
    _run_file(monkeypatch, tmp_path, value)
    with pytest.raises(ValueError, match="COMPASS_INTAKE_HULL_EXTRAP="):
        compass_run.http_intake_extrap()


def test_the_switch_reads_unset_or_empty_as_off_and_is_off_on_a_real_run(
    monkeypatch, tmp_path
):
    _run_file(monkeypatch, tmp_path, None)
    assert compass_run.http_intake_extrap() is None
    _run_file(monkeypatch, tmp_path, "")
    assert compass_run.http_intake_extrap() is None
    _run_file(monkeypatch, tmp_path, "1.10")
    assert compass_run.http_intake_extrap() == 1.1
    _run_file(monkeypatch, tmp_path, "1")
    assert compass_run.http_intake_extrap() == 1.0
    monkeypatch.delenv(compass_run.ENV)
    assert compass_run.http_intake_extrap() is None


def _frontend(name="frontend-D"):
    """A frontend runtime as `_frontend_hand_in` reads it, refusing nothing."""
    loop = SimpleNamespace(executor=SimpleNamespace(refusals=[]))
    return SimpleNamespace(loop=loop, refusals=[], me=SimpleNamespace(name=name))


def test_the_hand_in_lists_the_extrapolated_intakes_and_only_when_there_are(
    tmp_path, notes
):
    run = {"out_dir": str(tmp_path)}  # noqa: F811
    lp = tmp_path / compass_run.LP_FILE.format("frontend-D")
    compass_run._frontend_hand_in(run, _frontend(), stopped="SIGTERM")
    # None extrapolated: the hand-in as before, byte for byte.
    assert lp.read_text() == json.dumps({"refusals": [], "stopped": "SIGTERM"})
    compass_run.intake_extrapolated(
        "frontend-D", 7620839, (1545, 7598664), 1.1, 12.5, 0.0975
    )
    compass_run._frontend_hand_in(run, _frontend())
    got = json.loads(lp.read_text())
    assert got == {
        "refusals": [],
        compass_run.EXTRAPOLATED_INTAKES: [
            {
                "frontend": "frontend-D",
                "bytes": 7620839,
                "hull": [1545, 7598664],
                "overshoot_pct": 0.2918,
                "factor": 1.1,
                "at": 12.5,
                "charged_s": 0.0975,
            }
        ],
    }


def _summary(tmp_path, monkeypatch, **frontend):
    run = {"admission_s": 0.54e-3, "ipc_s": 2.0**-10, "stream_s": 2.0**-9}  # noqa: F811
    run.update(bound_s=100.0, client_runs=None, out_dir=str(tmp_path))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    authority = compass_run._RecordingAuthority(run)
    authority.starts, authority.finished = [0.0], 10.0
    compass_run._hand_in(run, "engine", [], priced={"steps": 1, "seconds": 0.25})
    compass_run._hand_in(run, "frontend", [], **frontend)
    compass_run._write_summary(run, authority, ended=True)
    return json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())


def test_the_summary_counts_them_apart_from_the_refusals(monkeypatch, tmp_path):
    def note(nbytes, hi):
        return {
            "frontend": "frontend",
            "bytes": nbytes,
            "hull": [1, hi],
            "overshoot_pct": round(100.0 * (nbytes / hi - 1.0), 4),
            "factor": 1.1,
            "at": 1.0,
            "charged_s": 1e-3,
        }

    notes = [note(3422900, 3412712), note(7687766, 7598664)]
    summary = _summary(tmp_path, monkeypatch, extrapolated_intakes=notes)
    assert summary[compass_run.EXTRAPOLATED_INTAKES] == {
        "count": 2,
        "max_overshoot_pct": notes[1]["overshoot_pct"],
        "by_frontend": {"frontend": 2},
    }
    assert summary["coverage_report"] is False
    assert summary["schedule"]["refusals"]["reasons"] == []
    assert 1.17 < notes[1]["overshoot_pct"] < 1.18 and math.isfinite(
        notes[0]["overshoot_pct"]
    )


def test_with_none_the_summary_holds_no_such_key(monkeypatch, tmp_path):
    assert compass_run.EXTRAPOLATED_INTAKES not in _summary(tmp_path, monkeypatch)
