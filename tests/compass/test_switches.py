# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How compass reads an opt-in switch: on at 1, off unset, empty or 0, any
other value refused by name (`compass.core.switches`)."""

import re

import pytest

from compass.core.switches import switch_on
from compass.engines.atom.kv import fabric


@pytest.mark.parametrize(
    "value, on", [(None, False), ("", False), ("0", False), ("1", True)]
)
def test_a_switch_is_on_at_1_and_off_unset_empty_or_0(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("COMPASS_A_SWITCH", raising=False)
    else:
        monkeypatch.setenv("COMPASS_A_SWITCH", value)
    assert switch_on("COMPASS_A_SWITCH") is on
    environ = {} if value is None else {"COMPASS_A_SWITCH": value}
    assert switch_on("COMPASS_A_SWITCH", environ) is on


@pytest.mark.parametrize("value", ["true", "on", "yes", "2", " 1", "off"])
def test_any_other_value_is_refused_by_name(value):
    refused = re.escape(f"COMPASS_A_SWITCH={value!r} is refused")
    with pytest.raises(ValueError, match=refused):
        switch_on("COMPASS_A_SWITCH", {"COMPASS_A_SWITCH": value})


def test_the_fabric_reads_its_switches_the_same_way_and_refuses_as_the_fabric():
    assert fabric.switch_on(fabric.NIC_ENV, {fabric.NIC_ENV: "1"}) is True
    assert fabric.switch_on(fabric.NIC_ENV, {}) is False
    refused = "COMPASS_NIC_MODEL='yes' is refused"
    with pytest.raises(fabric.FabricRefusal, match=refused):
        fabric.switch_on(fabric.NIC_ENV, {fabric.NIC_ENV: "yes"})
