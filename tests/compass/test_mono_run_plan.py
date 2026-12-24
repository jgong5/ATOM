# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated run against a host entry recorded under DeepSeek-V4.1's mono
decode: it routes by its own plan with the record's refused widths, and is
refused where the record was routed otherwise (`run._mono_plan`,
`features.with_recorded`): mono on in one and off in the other, or a
width or the poll spacing apart.
"""

from types import SimpleNamespace

import pytest
from test_mono_route import DEP8, _recorded

from compass.engines.atom import run as compass_run
from compass.engines.atom.features import GRAPHS
from compass.engines.atom.run import mono_plan

MACHINE = SimpleNamespace(value=lambda name: {"device.arch": "gfx950"}[name])


def _run(recorded):
    graphs = {"architecture": mono_plan.ARCHITECTURE, "mono": recorded}
    return {"host": {"key": {"engine": {GRAPHS: graphs}}}}


def test_a_run_takes_the_widths_its_host_entry_recorded_refused(monkeypatch):
    monkeypatch.setattr(mono_plan, "plan_of", lambda config, arch: DEP8)
    run = _run(_recorded(DEP8, target__refused=[42]))
    plan = compass_run._mono_plan(run, object(), MACHINE)
    assert plan["target"]["refused"] == [42]
    assert compass_run._mono_plan({"host": {}}, object(), MACHINE) == DEP8
    unkeyed = {"host": {"key": {"engine": {GRAPHS: {"architecture": "x"}}}}}
    assert compass_run._mono_plan(unkeyed, object(), MACHINE) == DEP8


@pytest.mark.parametrize(
    "here, recorded, match",
    [
        (DEP8, _recorded(DEP8, target__max_rows=36), "target.max_rows"),
        (DEP8, _recorded(DEP8, draft__max_requests=8), "draft.max_requests"),
        (DEP8, {**_recorded(DEP8), "poll_sleep_units": 4}, "poll_sleep_units"),
        (
            None,
            _recorded(DEP8),
            "mono decode on, and this run's deployment routes none",
        ),
        (DEP8, _recorded(DEP8, target__on=False), "mono decode off"),
        (
            None,
            _recorded(DEP8, target__on=False),
            "mono decode on, and this run's deployment routes none",
        ),
    ],
)
def test_a_run_routed_otherwise_than_its_host_entry_is_refused(
    monkeypatch, here, recorded, match
):
    monkeypatch.setattr(mono_plan, "plan_of", lambda config, arch: here)
    with pytest.raises(ValueError, match=match):
        compass_run._mono_plan(_run(recorded), object(), MACHINE)
