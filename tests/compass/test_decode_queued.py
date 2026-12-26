# SPDX-License-Identifier: MIT
"""COMPASS_DECODE_QUEUED: a host fit's decode device gap per rung, and a run's MTP decode queueing it."""

from types import SimpleNamespace

import pytest

from compass.engines.atom.runner.overrides import HostDeviceRecurrence
from compass.pricing.step import step_labels


def _line(step, rows, gap, rung, target=True, dummy=False):
    s = {
        "step": step,
        "rows": rows,
        "d_gap_ns": gap,
        "rung": rung,
        "is_dummy_run": dummy,
    }
    if target:
        s["d_target_ns"] = 10_000_000
    return s


def test_decode_queued_medians_steady_decodes_per_rung():
    lines = [_line(0, [[64, 64, False]], 9_000_000, None)]
    lines += [_line(1 + i, [[4, 100 + i, True]], 130_000 + i, 1) for i in range(25)]
    lines += [_line(30, [[64, 64, False]], 5_000_000, None)]
    lines += [
        _line(31, [[4, 9, True]], 7_000_000, 1)
    ]  # first decode after a prefill: left out
    lines += [
        _line(40 + i, [[4, 9, True]] * 2, 140_000, 2) for i in range(5)
    ]  # too few
    q = step_labels.decode_queued([[lines]])
    assert set(q) == {"1"}
    assert q["1"] == pytest.approx(
        130_012.5e-9
    )  # steps 2-25: the first follows a prefill


def test_decode_queued_skips_dummies_and_non_mtp_lines():
    lines = [
        _line(i, [[4, 9, True]], 130_000, 1, target=i % 2 == 0, dummy=i % 3 == 0)
        for i in range(200)
    ]
    q = step_labels.decode_queued([[lines]])
    assert q == {} or q["1"] == pytest.approx(130e-6)


def test_switch_parses(monkeypatch):
    monkeypatch.delenv(step_labels.DECODE_QUEUED_ENV, raising=False)
    assert not step_labels.decode_queued_on()
    monkeypatch.setenv(step_labels.DECODE_QUEUED_ENV, "1")
    assert step_labels.decode_queued_on()
    monkeypatch.setenv(step_labels.DECODE_QUEUED_ENV, "yes")
    with pytest.raises(ValueError):
        step_labels.decode_queued_on()


def test_recurrence_holds_rung_map_and_queued_work_delays_target():
    now = [0.0]
    off = HostDeviceRecurrence({}, (), lambda: now[0], mtp=True)
    on = HostDeviceRecurrence({}, (), lambda: now[0], mtp=True, queued={"1": 0.5e-3})
    assert off.queued == {} and on.queued == {1: 0.5e-3}
    batch = SimpleNamespace(
        total_tokens_num=4,
        total_seqs_num=1,
        total_seqs_num_prefill=0,
        produces_output=lambda: True,
    )
    off.ends.append(1.0)
    on.ends.append(1.0)
    off.device_end(batch, 0.01, 0.0)
    batch.compass_queued_s = on.queued[1]
    on.device_end(batch, 0.01, 0.0)
    assert on.target_end - off.target_end == pytest.approx(0.5e-3)


def test_check_host_takes_and_refuses_decode_queued():
    from compass.engines.atom.run import _check_host

    _check_host(
        "x", {"laws": {}, step_labels.DECODE_QUEUED: {"1": 1.3e-4, "64": 3.1e-4}}
    )
    for bad in ({"1": -1.0}, {"r1": 1e-4}, [1e-4]):
        with pytest.raises(ValueError):
            _check_host("x", {"laws": {}, step_labels.DECODE_QUEUED: bad})


POOL = {"W_launch": {"prefill": 0.0}, "c1_s": 0.0, "c2_s": 0.0}


@pytest.mark.parametrize(
    "field, value",
    [
        ("launch_pool", POOL | {"c1_s": 10**400}),
        ("launch_pool", POOL | {"W_launch": {"prefill": 10**400}}),
        ("laws", {"decode": {"W_pre": [0.0, -(10**400), 0.0]}}),
        ("admit", [0.0, 0.0, 10**400]),
        (step_labels.DECODE_QUEUED, {"1": 10**400}),
    ],
)
def test_check_host_names_the_field_of_an_integer_too_large(field, value):
    from compass.engines.atom.run import _check_host

    for host in ({field: value}, {"stages": [{field: value}]}):
        with pytest.raises(ValueError, match=f"x: host's {field} is .* too large"):
            _check_host("x", host)
