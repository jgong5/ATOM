# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The op plugins and the step accuracy read `Module`, the work helpers and
`StepFallbackBackend` from `compass.cost`, so importing them loads no part of
the roofline; the roofline's module still names the very same objects."""

import subprocess
import sys

from compass.cost import fallback, work
from compass.pricing.roofline import step_roofline

PLUGINS = (
    "compass.pricing.op.op_graph",
    "compass.pricing.op.op_work",
    "compass.pricing.op.capture",
    "compass.pricing.step.accuracy",
)


def test_the_plugins_load_no_roofline():
    probe = (
        f"import importlib, sys\nfor name in {PLUGINS!r}:\n"
        "    importlib.import_module(name)\n"
        "print(sorted(m for m in sys.modules if m.startswith('compass.pricing.roofline')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_the_roofline_names_the_moved_objects():
    assert step_roofline.StepFallbackBackend is fallback.StepFallbackBackend
    for name in ("Module", "UNCLASSIFIED", "CONTEXT", "_block_keys", "_work"):
        assert getattr(step_roofline, name) is getattr(work, name), name
    for name in ("micro_batches", "overlap", "routing_rows", "_reads"):
        assert getattr(step_roofline, name) is getattr(work, name), name
