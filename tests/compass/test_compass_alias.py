# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.compass`, the old name of the moved `compass` package."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import atom.compass
import compass
from atom.compass.moved import MOVED
from compass.cost.spec import fit_device
from compass.pricing.step import step_linear
from compass.tools.drive import router_seed

ROOT = Path(__file__).resolve().parents[2]


def test_an_old_name_reaches_the_moved_module():
    """`import`, `from ... import`, `importlib`, `mock.patch` and `python -m`
    on old names give the moved module objects and run the moved code."""
    import atom.compass.backends.step_linear as by_import
    from atom.compass.backends import step_linear as from_package
    from atom.compass.fit import device

    assert atom.compass is compass
    assert by_import is from_package is step_linear
    assert device is fit_device
    assert importlib.import_module("atom.compass.drive.router_seed") is router_seed

    backend = step_linear.StepLinearBackend
    with mock.patch("atom.compass.backends.step_linear.StepLinearBackend", "patched"):
        assert step_linear.StepLinearBackend == "patched"
    assert step_linear.StepLinearBackend is backend

    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.update(COMPASS_ROUTER_SEED_FROM_ORDER="1", COMPASS_HARNESS_SEND_ORDER_SEED="7")
    run = subprocess.run(
        [sys.executable, "-m", "atom.compass.drive.router_seed", "42"],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(run.stdout) == router_seed.router_seed(42, env) != 42


def test_every_old_name_names_a_moved_file():
    """Each entry of the alias's table names a module file under `compass/`."""
    for old, new in MOVED.items():
        path = ROOT.joinpath(*new.split("."))
        assert (
            path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()
        ), old


def test_no_old_name_hides_a_module_of_its_own():
    """An old module asked for under its old package's new name, as `from
    atom.compass.drive import gpu` asks for `compass.tools.drive.gpu`, is never
    a module file there: the finder would hand out the old one in its place."""
    [names] = [f.names for f in sys.meta_path if type(f).__name__ == "_Finder"]
    for name, new in names.items():
        if name.startswith("compass.") and name != new:
            path = ROOT.joinpath(*name.split("."))
            assert not path.with_suffix(".py").is_file(), (name, new)
