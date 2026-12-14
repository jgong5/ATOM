# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_FIT_COPY_CONTENTION`` fits one prefill vector's copy contention;
`compass fit steps` fits a pipeline's law a part per stage, so it refuses the
switch on records of more than one stage, before fitting any part. The
records are `test_fit_steps`' pipeline's; no device."""

import pytest
from test_fit_steps import LINEAR, clients, fit, pipeline

from atom.compass.backends import copy_contention


def test_copy_contention_refuses_a_pipeline_s_records(tmp_path, monkeypatch):
    a, b = pipeline(tmp_path / "a", 19), pipeline(tmp_path / "b", 20)
    monkeypatch.setenv(copy_contention.FIT_ENV, "load")
    with pytest.raises(SystemExit, match="2-stage pipeline's law holds one per"):
        fit(tmp_path, "fit steps", *LINEAR, a, b, *clients(a, b))
    assert not (tmp_path / "store" / "step_linear_law").exists()
