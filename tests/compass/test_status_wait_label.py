# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An output forward's MTP status wait after its launch leaves its `W_launch`
label on a line without `blocked_ns`: it waits for the previous output
forward, whose target end a run's exit waits for after the launch, so
the label would charge it twice (#4682)."""

import json

from test_launch_wait import DECODE, PREFILL
from test_launch_wait import _line as launch_line
from test_mtp_status_copy import LAUNCHES, _late_prefills
from test_parity_recurrence import MS

from atom.compass.backends import step_labels
from atom.compass.backends.step_labels import _segments, label


def test_a_late_status_wait_leaves_the_output_prefill_s_launch_label(tmp_path):
    """Each late prefill's label is its launch's host work, up to its wait,
    and none after it: its token read follows the wait at once."""
    steps = _late_prefills(LAUNCHES)
    path = tmp_path / "dp0.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in steps))
    labelled = {s.step: s.host["W_launch"] for s in label(path)[0]}
    waited = {
        n: (steps[n]["t_mtp_ns"][1] - steps[n]["t_mtp_ns"][0]) * 1e-9 for n in LAUNCHES
    }
    assert any(w > 1e-3 for w in waited.values())
    for n, late in LAUNCHES.items():
        assert abs(labelled[n] - (late + 0.002) * 1e-3) < 1e-9


def _late(**extra):
    """An output forward's line: a 40 ms launch, its status wait from 341 to
    342 ms, its token read at 343."""
    return {
        "t_enter_ns": 0,
        "t_launch_ns": (301 * MS, 341 * MS),
        "t_mtp_ns": (341 * MS + 1, 342 * MS),
        "t_recv_ns": (343 * MS, 343 * MS),
        "t_exit_ns": 345 * MS,
        **extra,
    }


def test_a_line_with_blocked_calls_and_a_middle_chunk_keep_the_wait_in_their_label():
    assert _segments(_late(), True)["W_launch"] == 41 * MS + 1
    # The blocking-call tool already took the wait out of a line stating it.
    blocked = _late(blocked_ns={"hipEventSynchronize": MS})
    assert _segments(blocked, True)["W_launch"] == 41 * MS
    # A middle chunk's exit waits for no output: its label keeps the wait.
    assert _segments(_late(), False)["W_launch"] == 42 * MS


def test_with_the_launch_wait_switch_a_status_wait_is_taken_once():
    """A decode leaving the device at 10 ms, then an output prefill whose
    launch runs from 1 ms and whose status wait runs from 5 to 9 ms, inside
    the span `launch_waits` takes: together they take the 9 ms once."""
    prev = launch_line(0, DECODE, True, (0, 0.2), (0, 10), None)
    s = launch_line(1, PREFILL, True, (1, 191), (10, 195), 10)
    s |= {"t_enter_ns": 0, "t_mtp_ns": [5 * MS, 9 * MS], "t_recv_ns": [191 * MS] * 2}
    s["t_exit_ns"] = 192 * MS
    waits = step_labels.launch_waits([prev, s])[0]
    label_taken = 190 * MS - _segments(s, True)["W_launch"]
    assert waits == {1: ("prefill", 5 * MS)}
    assert label_taken + waits[1][1] == 9 * MS
