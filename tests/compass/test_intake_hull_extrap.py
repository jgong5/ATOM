# SPDX-License-Identifier: MIT
"""An ``http_intake`` body outside the bytes the term was fitted over, above
``bytes``' ``hi`` or below its ``lo``, is charged the term, ``fixed_s + bytes x
per_byte_s``, as a body inside is, on the turn's intake and on the uvloop
read's, and the frontend hands it in under ``extrapolated_intakes`` (frontend,
body bytes, hull, how far past the top or under the bottom), not as a refusal,
so the run is no coverage report on its account. A body inside is charged as
before and listed nowhere. ``COMPASS_INTAKE_HULL_EXTRAP``, which a side pair
entry written before may still set, changes nothing. The bursts are
`test_compass_event_loop`'s, on its co-hosted authority.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from test_compass_event_loop import _burst, run  # noqa: F401

from atom.entrypoints.openai import api_server
from compass.core.loop import INTAKE_ORDER_ENV, INTAKE_UVLOOP_ENV, HttpChannel
from compass.engines.atom import run as compass_run

INTAKE = {"fixed_s": 2e-3, "per_byte_s": 1e-6, "idle_s": 2e-3, "bytes": [500, 2000]}
#: The switch the frontend no longer reads.
REMOVED = "COMPASS_INTAKE_HULL_EXTRAP"
#: #5579's MiniMax-M3.1-Flash P TP1.PP2 + D TP4.ICP pair's intake terms, its host
#: laws 6b5d475e224f (prefill) and 553ccb82d852 (decode).
PAIR_5579 = {
    "prefill": {
        "fixed_s": 0.0014309077009957102,
        "per_byte_s": 4.129136986763732e-09,
        "idle_s": 0.0014309077009957102,
        "bytes": [1052, 3045316],
    },
    "decode": {
        "fixed_s": 0.00047390298289091173,
        "per_byte_s": 1.4176155694925289e-08,
        "idle_s": 0.0018180312848518141,
        "bytes": [3341, 6765830],
    },
}


@pytest.fixture
def notes(monkeypatch):
    """This frontend's extrapolated intakes, empty at the start of each test."""
    got = []
    monkeypatch.setattr(compass_run, "_extrapolated_intakes", got)
    return got


def _run_file(monkeypatch, tmp_path, intake=INTAKE, switch=None) -> None:
    """A run file whose host entry states `intake`, and the removed switch at
    `switch`, or unset for None."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 600.0, "host": {"http_intake": intake}}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    if switch is None:
        monkeypatch.delenv(REMOVED, raising=False)
    else:
        monkeypatch.setenv(REMOVED, switch)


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


@pytest.mark.parametrize("switch", [None, "1.10", "0.5"])
def test_a_body_above_and_one_below_the_hull_are_charged_and_listed_not_refused(
    run, monkeypatch, tmp_path, notes, switch  # noqa: F811
):
    # Smallest body first: 100 bytes under the hull's 500, 1000 inside, 3000
    # past its 2000. The removed switch, at dsv41.json's old factor or at a
    # value it refused, changes nothing.
    _run_file(monkeypatch, tmp_path, switch=switch)
    arrival, entered, refused, lp = _served(
        run, monkeypatch, {0: 3000, 1: 100, 2: 1000}
    )
    below, inside, above = (2e-3 + n * 1e-6 for n in (100, 1000, 3000))
    first = arrival + below
    assert entered == pytest.approx([first, first + inside, first + inside + above])
    assert refused == []
    assert [n.pop("at") for n in notes] == pytest.approx([arrival, first + inside])
    assert [n.pop("charged_s") for n in notes] == pytest.approx([below, above])
    assert notes == [
        {"frontend": lp, "bytes": 100, "hull": [500, 2000], "undershoot_pct": 80.0},
        {"frontend": lp, "bytes": 3000, "hull": [500, 2000], "overshoot_pct": 50.0},
    ]


def test_the_uvloop_read_charges_and_lists_a_body_outside_the_hull_once(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    # Read as sent in one poll phase: request 0's 100 bytes, then request 1's
    # first 256000 of 600000 bytes; request 0 goes on at its end, request 1
    # once its two later reads are in. Each is listed once, at its first read,
    # with its whole charge.
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    _run_file(monkeypatch, tmp_path)
    sizes, entered = [100, 600000], []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        entered.append((seq, asyncio.get_running_loop().time()))

    arrival = _burst(run, monkeypatch, 2, app, sizes)
    t1 = arrival + (2e-3 + 100 * 1e-6) + (2e-3 + 256000 * 1e-6)
    assert [seq for seq, _ in entered] == [0, 1]
    assert [t for _, t in entered] == pytest.approx([t1, t1 + 344000 * 1e-6])
    assert run.rt.refusals == [] and [n["bytes"] for n in notes] == sizes
    assert [n["at"] for n in notes] == pytest.approx([arrival, arrival + 2.1e-3])
    assert [n["charged_s"] for n in notes] == pytest.approx([2.1e-3, 2e-3 + 0.6])


def test_a_body_inside_the_hull_is_charged_as_before_and_listed_nowhere(
    run, monkeypatch, tmp_path, notes  # noqa: F811
):
    _run_file(monkeypatch, tmp_path)
    arrival, entered, refused, _ = _served(run, monkeypatch, {0: 500, 1: 2000})
    first = arrival + 2e-3 + 500 * 1e-6
    assert entered == pytest.approx([first, first + 2e-3 + 2000 * 1e-6])
    assert refused == [] and notes == []


@pytest.mark.parametrize(
    "side, sizes", [("prefill", (741, 3382304)), ("decode", (7511256,))]
)
def test_5579_s_bodies_outside_its_laws_are_charged_their_terms(
    run, monkeypatch, tmp_path, notes, side, sizes  # noqa: F811
):
    # The first body finds the loop idle (idle_s), the next one a burst's
    # (fixed_s).
    term = PAIR_5579[side]
    _run_file(monkeypatch, tmp_path, term)
    _, _, refused, _ = _served(run, monkeypatch, dict(enumerate(sizes)))
    fixed = [term["idle_s"]] + [term["fixed_s"]] * (len(sizes) - 1)
    charged = [f + n * term["per_byte_s"] for f, n in zip(fixed, sizes)]
    assert [n["bytes"] for n in notes] == list(sizes)
    assert [n["charged_s"] for n in notes] == pytest.approx(charged)
    summary = _summary(tmp_path, monkeypatch, refused, extrapolated_intakes=notes)
    print(f"\n  {side} charged {dict(zip(sizes, charged))}")
    print(f"  coverage_report {summary['coverage_report']}")
    print(f"  extrapolated_intakes {summary[compass_run.EXTRAPOLATED_INTAKES]}")
    assert summary["coverage_report"] is False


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
    extrapolated = compass_run.intake_extrapolated
    extrapolated("frontend-D", 7620839, (1545, 7598664), 12.5, 0.0975)
    extrapolated("frontend-D", 2813, (3341, 6765830), 13.0, 1.8e-3)
    compass_run._frontend_hand_in(run, _frontend())
    above = {"frontend": "frontend-D", "bytes": 7620839, "hull": [1545, 7598664]}
    below = {"frontend": "frontend-D", "bytes": 2813, "hull": [3341, 6765830]}
    assert json.loads(lp.read_text()) == {
        "refusals": [],
        compass_run.EXTRAPOLATED_INTAKES: [
            above | {"overshoot_pct": 0.2918, "at": 12.5, "charged_s": 0.0975},
            below | {"undershoot_pct": 15.8037, "at": 13.0, "charged_s": 1.8e-3},
        ],
    }


def _summary(tmp_path, monkeypatch, refused=(), **frontend):
    run = {"admission_s": 0.54e-3, "ipc_s": 2.0**-10, "stream_s": 2.0**-9}  # noqa: F811
    run.update(bound_s=100.0, client_runs=None, out_dir=str(tmp_path))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    authority = compass_run._RecordingAuthority(run)
    authority.starts, authority.finished = [0.0], 10.0
    compass_run._hand_in(run, "engine", [], priced={"steps": 1, "seconds": 0.25})
    compass_run._hand_in(run, "frontend", list(refused), **frontend)
    compass_run._write_summary(run, authority, ended=True)
    return json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())


#: Bodies past their hull's top, and under its bottom: (bytes, lo, hi).
ABOVE = [(3422900, 1052, 3412712), (7687766, 1052, 7598664)]
BELOW = [(741, 1052, 3045316), (2813, 3341, 6765830)]


@pytest.mark.parametrize(
    "bodies, over", [(ABOVE + BELOW, 1.1726), (BELOW, None)], ids=["both", "below"]
)
def test_the_summary_counts_them_apart_from_the_refusals(
    monkeypatch, tmp_path, notes, bodies, over
):
    for nbytes, lo, hi in bodies:
        compass_run.intake_extrapolated("frontend", nbytes, (lo, hi), 1.0, 1e-3)
    summary = _summary(tmp_path, monkeypatch, extrapolated_intakes=notes)
    assert summary[compass_run.EXTRAPOLATED_INTAKES] == {
        "count": len(bodies),
        "max_overshoot_pct": over,
        "max_undershoot_pct": 29.5627,
        "by_frontend": {"frontend": len(bodies)},
    }
    assert summary["coverage_report"] is False
    assert summary["schedule"]["refusals"]["reasons"] == []


def test_with_none_the_summary_holds_no_such_key(monkeypatch, tmp_path):
    assert compass_run.EXTRAPOLATED_INTAKES not in _summary(tmp_path, monkeypatch)
