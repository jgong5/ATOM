# SPDX-License-Identifier: MIT
"""``COMPASS_COST_WINDOW=1`` (#3720, item 27): each cost line also states its
forward's launch and device run, `HostDeviceRecurrence.window`; unset, the
lines are as before.

Batches and the recording runner are `test_host_device_recurrence`'s.
"""

import random

import pytest
from test_host_device_recurrence import cost_lines, streak  # noqa: F401

from atom.compass.runner.overrides import (
    COST_WINDOW_ENV,
    FORWARD_KINDS,
    HOST_SEGMENTS,
)


def _laws():
    rng = random.Random(27)
    return {
        k: {s: [rng.uniform(0, 1e-2), rng.uniform(0, 1e-5), 0] for s in HOST_SEGMENTS}
        for k in FORWARD_KINDS
    }


def test_unset_or_not_1_the_lines_state_no_window(streak, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv(COST_WINDOW_ENV, raising=False)
    lines, _ = cost_lines(streak, tmp_path / "a", monkeypatch, _laws())
    assert lines and all("window" not in line for line in lines)
    monkeypatch.setenv(COST_WINDOW_ENV, "0")
    zero, _ = cost_lines(streak, tmp_path / "b", monkeypatch, _laws())
    assert zero == lines


def test_under_the_switch_each_line_is_as_before_plus_its_forwards_window(
    streak, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.delenv(COST_WINDOW_ENV, raising=False)
    off, charged_off = cost_lines(streak, tmp_path / "off", monkeypatch, _laws())
    monkeypatch.setenv(COST_WINDOW_ENV, "1")
    on, charged_on = cost_lines(streak, tmp_path / "on", monkeypatch, _laws())
    assert charged_on == charged_off
    assert [{k: v for k, v in line.items() if k != "window"} for line in on] == off
    clock = 0.0
    for line, charge in zip(on, charged_on):
        l0, l1, d0, d1 = line["window"]
        # The launch runs W_launch from its start; the device runs device_s
        # (a stub with no draft) and ends no earlier than the launch; the
        # forward enters at t_s, the clock the charges before it moved.
        assert line["t_s"] == clock <= l0 <= l1 <= d1
        assert l1 - l0 == pytest.approx(line["W_launch"], abs=1e-12)
        assert d1 - d0 == pytest.approx(line["device_s"], abs=1e-12) or d1 == l1
        assert d0 >= line["t_s"]
        clock += charge


def test_without_a_host_recurrence_no_window_is_stated(streak, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv(COST_WINDOW_ENV, "1")
    lines, _ = cost_lines(streak[:5], tmp_path, monkeypatch)
    assert lines and all("window" not in line for line in lines)
