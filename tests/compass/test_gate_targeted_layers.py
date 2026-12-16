# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`gate_targeted.sh` runs `tests/compass/test_layers.py` for a change under
`compass/` or to the root `pyproject.toml`, though the change edits no test
file, and for no other change.

Each case runs the real script over `test_gate_targeted.py`'s throwaway tree,
with a passing stand-in for the contracts' test, on a changed-file list.
"""

import pytest
from test_gate_targeted import _changed, _run, _tree

LAYERS = "tests/compass/test_layers.py"


@pytest.fixture
def tree(tmp_path):
    root = _tree(tmp_path / "ATOM")
    (root / LAYERS).parent.mkdir(parents=True, exist_ok=True)
    (root / LAYERS).write_text("def test_layers():\n    pass\n")
    return root


@pytest.mark.parametrize(
    "changed",
    [
        ("compass/cost/shape.py",),
        ("pyproject.toml",),
        ("compass/pricing/op/op_work.py", LAYERS),
    ],
)
def test_a_change_to_the_package_or_its_contracts_runs_the_contracts_test(
    tree, changed
):
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, *changed))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "select: 1 file(s) (COMPASS_CHANGED_FILES), 1 run here" in out.stdout
    assert f"        {LAYERS}" in out.stdout.splitlines(), out.stdout
    assert "1 passed" in out.stdout, out.stdout


@pytest.mark.parametrize(
    "changed",
    [
        "compass_harness/compass_harness/transport.py",
        "atom/compass/design/20_engine_neutral_refactor.md",
        "scripts/compass/pyproject.toml",
    ],
)
def test_another_change_runs_no_contracts_test(tree, changed):
    out = _run(tree, COMPASS_CHANGED_FILES=_changed(tree, changed))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "select: none (COMPASS_CHANGED_FILES)" in out.stdout
