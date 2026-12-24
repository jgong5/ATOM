# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass fit host` on a pipeline's stages fits each stage's laws apart
(`fit.host._staged`). The kind-block fit, the launch waits, the launch stalls,
the engine-queue column and the MTP decode gap each fit one host entry, so a
pipeline's records under any of their switches refuse, naming the switches,
before any law is fitted; unset, the same records fit as before."""

import pytest
from test_fit_host import _pipeline, clients, fit

from compass.pricing.step.fit.host_blocks import KIND_BLOCKS_ENV
from compass.pricing.step.step_labels import DECODE_QUEUED_ENV, STALL_ENV, WAIT_ENV
from compass.pricing.step.step_linear_fit import HOST_QUEUE_ENV

SWITCHES = {
    "kind blocks": (KIND_BLOCKS_ENV, "1"),
    "launch waits": (WAIT_ENV, "1"),
    "launch stalls": (STALL_ENV, "1"),
    "queue column": (HOST_QUEUE_ENV, "4:prefill.E"),
    "decode gap": (DECODE_QUEUED_ENV, "1"),
}


@pytest.mark.parametrize("switch", SWITCHES.values(), ids=SWITCHES.keys())
def test_a_pipeline_s_records_refuse_a_switch_that_fits_one_entry(
    tmp_path, monkeypatch, switch
):
    a = _pipeline(tmp_path / "a")
    monkeypatch.setenv(*switch)

    with pytest.raises(SystemExit, match="a pipeline's stages, fitted apart"):
        fit(tmp_path, "fit host", a, *clients(a))
    assert not (tmp_path / "store").exists() or not any(
        (tmp_path / "store").rglob("params*")
    )


def test_a_pipeline_s_records_with_none_of_them_fit_each_stage(tmp_path, monkeypatch):
    for name, _ in SWITCHES.values():
        monkeypatch.delenv(name, raising=False)
    a = _pipeline(tmp_path / "a")

    fit(tmp_path, "fit host", a, *clients(a))
    assert any((tmp_path / "store").rglob("params*"))
