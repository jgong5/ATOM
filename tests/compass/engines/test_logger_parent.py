# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whose handler the `compass` logger's lines reach, each case in a process of its own."""

import subprocess
import sys

import pytest

LOADED = """
import logging, sys
import compass.engines.{engine}
from compass.pricing import StepLinearLaw

parent = logging.getLogger("compass").parent
hull = dict(equal=dict(), facets=[[0.0, 0.0, -1.0]])
rows = dict(step=0.5, rows=0.1, context=0.0)
vector = dict(coefficients=rows, hull=hull, long_context=False)
StepLinearLaw(dict(provenance="by hand", decode=dict(eager=vector)))
assert "compass.engines.atom" in sys.modules  # what the law reads its routes from
assert logging.getLogger("compass").parent is parent
print(parent.name)
"""
ATOM = """
import logging
import compass.engines.atom.run

print(logging.getLogger("compass").parent.name)
"""


def _printed(script: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_step_law_leaves_the_compass_loggers_parent(engine):
    assert _printed(LOADED.format(engine=engine)) == engine


def test_a_process_of_an_atom_run_logs_under_atom():
    assert _printed(ATOM) == "atom"
