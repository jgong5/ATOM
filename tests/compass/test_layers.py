# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The import contracts of the layered `compass` package hold: `lint-imports`,
run from the repository root on the root `pyproject.toml`'s contracts, exits 0.

An import a contract forbids, and not on its `ignore_imports` list, breaks it;
so does a listed import the tree no longer makes.
"""

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_every_import_contract_is_kept():
    out = subprocess.run(
        ["lint-imports", "--no-cache", "--no-logo"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stdout + out.stderr
