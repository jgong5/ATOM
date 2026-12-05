# SPDX-License-Identifier: MIT
"""A device pause on a fixed grid of the engine's clock, under
``COMPASS_PERIODIC_PAUSE=PERIOD:SECONDS[:PHASE[:FROM]]``
(`runner.overrides.periodic_pause`): ROCm/ATOM's D TP8 Mono stops its device
for ~0.2-0.34 s once every 10.24 s (recipes/DeepSeek-V4.1-Flash-PD.md c1 note;
the c32 CAL records A12, A12H, BP12), which no step law prices. Each tick
charges what is left of its pause to the first step at or after it, every
rank alike, so a DP group's MAX holds it once; a tick that an idle gap
outlasts charges nothing. Unset, a run charges none.

No device.
"""

from types import SimpleNamespace

import pytest
from test_dp_step_max import dp2, prefill, runner  # noqa: F401  the dp2 fixture

from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_stub import StepStubBackend
from atom.compass.runner import overrides
from atom.compass.runner.overrides import (
    PERIODIC_PAUSE,
    HostDeviceRecurrence,
    PeriodicPause,
)


def _view():
    return BatchView((RequestShape(1, 9000, True),))


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _charges(monkeypatch, spec, times):
    """The pause each of a rank's steps, entered at `times` on the engine
    clock, charges under `spec`."""
    monkeypatch.setenv(PERIODIC_PAUSE, spec)
    clock, r = _Clock(), SimpleNamespace()
    host = SimpleNamespace(now=clock)
    out = []
    for t in times:
        clock.t = t
        out.append(overrides.periodic_pause(r, _view(), host))
    return out


def test_unset_or_empty_charges_nothing(monkeypatch):
    monkeypatch.delenv(PERIODIC_PAUSE, raising=False)
    assert overrides.periodic_pause_spec() is None
    host = SimpleNamespace(now=lambda: 50.0)
    assert overrides.periodic_pause(SimpleNamespace(), _view(), host) == 0.0
    monkeypatch.setenv(PERIODIC_PAUSE, " ")
    assert overrides.periodic_pause(SimpleNamespace(), _view(), host) == 0.0


@pytest.mark.parametrize(
    "value",
    [
        "10.24",
        "a:b",
        "10:0.3:1:2:3",
        "0:0.1",
        "10:0",
        "10:-0.1",
        "10:10",
        "10:0.3:-1",
        "10:0.3:0:-5",
        "inf:0.3",
        "10:nan",
    ],
)
def test_a_malformed_switch_stops_the_run(value):
    with pytest.raises(ValueError, match=PERIODIC_PAUSE):
        overrides.periodic_pause_spec(value)


def test_the_switch_reads_period_pause_phase_and_start():
    assert overrides.periodic_pause_spec("10.24:0.25") == PeriodicPause(10.24, 0.25)
    assert overrides.periodic_pause_spec("10:0.3:2:100") == PeriodicPause(
        10.0, 0.3, 2.0, 100.0
    )


def test_each_tick_charges_what_is_left_of_its_pause_once(monkeypatch):
    # Ticks 1, 11, 21, 31 s after the first forward (entered at 100 s), 0.3 s each.
    got = _charges(
        monkeypatch,
        "10:0.3:1",
        [100.0, 100.5, 101.0, 101.1, 105.0, 111.2, 121.5, 131.0, 131.05],
    )
    # 1.0: tick 1 whole; 1.1: taken; 11.2: 0.1 of tick 11 left; 21.5: tick
    # 21's pause ended at 21.3, inside an idle gap; 31.0: whole; 31.05: taken.
    assert got == pytest.approx([0, 0, 0.3, 0, 0, 0.1, 0, 0.3, 0])


def test_ticks_before_the_start_charge_nothing_and_due_ticks_add(monkeypatch):
    got = _charges(monkeypatch, "1:0.5:0:3", [0.0, 2.9, 3.2, 3.2, 10.0])
    # Ticks 0-2 fall before FROM 3; tick 3 leaves 0.3 s at 3.2; at 10.0 of
    # ticks 4-10 only tick 10's pause is still running, all of it.
    assert got == pytest.approx([0, 0, 0.3, 0, 0.5])


def test_no_clock_or_no_view_charges_nothing(monkeypatch):
    monkeypatch.setenv(PERIODIC_PAUSE, "1:0.5")
    assert overrides.periodic_pause(SimpleNamespace(), _view(), SimpleNamespace()) == 0.0
    clock = SimpleNamespace(now=lambda: 0.0)
    assert overrides.periodic_pause(SimpleNamespace(), None, clock) == 0.0


def _steps(run, monkeypatch, spec, n=4):
    """`n` prefill steps of a two-rank group, rank 0 of 40 tokens and rank 1 of
    8, on a clock at 0 s; each rank's device end after each."""
    if spec is None:
        monkeypatch.delenv(PERIODIC_PAUSE, raising=False)
    else:
        monkeypatch.setenv(PERIODIC_PAUSE, spec)
    backend = StepStubBackend()
    ranks = [runner(backend, dp_size=2, dp_rank=r) for r in range(2)]
    for r in ranks:
        r.compass_host = HostDeviceRecurrence({}, (), lambda: 0.0)

    def steps(r, tokens):
        def go():
            ends = []
            for _ in range(n):
                r.forward(prefill(tokens))
                ends.append(vars(r)["_device_end"])
            return ends

        return go

    return run(steps(ranks[0], 40), steps(ranks[1], 8))


def test_a_tick_holds_the_dp_group_once_in_its_device_time(dp2, monkeypatch):  # noqa: F811
    plain = _steps(dp2, monkeypatch, None)
    assert plain[0] == plain[1]
    # Phase 0: the tick at the first forward; the clock stays there, so no other.
    held = _steps(dp2, monkeypatch, "10.24:0.25")
    assert held[0] == held[1] == pytest.approx([e + 0.25 for e in plain[0]])
    assert _steps(dp2, monkeypatch, "10.24:0.25") == held
    # Ticks from FROM 5 s on: none reached on a clock at 0.
    assert _steps(dp2, monkeypatch, "10.24:0.25:0:5") == plain
