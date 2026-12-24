# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A bundle export or replay refuses the DeepSeek-V4.1 Cell B and Cell C run
switches as it refuses the tip's (`run.RUN_SWITCHES`): no artifact records
their values, so a bundle would replay without them. No device."""

import pytest

from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle

SWITCHES = (
    "COMPASS_HTTP_INTAKE_UVLOOP",
    "COMPASS_HTTP_ADMIT",
    "COMPASS_LP_PLACE",
    "COMPASS_P_WAKE",
    "COMPASS_NIC_MODEL",
    "COMPASS_STORE_OWNER_MODEL",
    "COMPASS_ROUTER_QUEUE",
    "COMPASS_COPY_CONTENTION",
)


@pytest.mark.parametrize("name", SWITCHES)
def test_a_bundle_refuses_a_cell_b_or_c_run_switch(monkeypatch, name):
    for switch in compass_run.RUN_SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    bundle._refuse_switches("export")  # none set
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=f"export refuses the run switch {name} set"):
        bundle._refuse_switches("export")
