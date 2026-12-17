# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A law's key names the extensions ATOM's model runners load (`atom.extensions`).

``ATOM_EXTENSIONS`` moves what a step runs (an extension's kernels replace
production's launches behind ATOM's hooks), so `step_grid.keyed_env` states the
variable where it names any, and `step_grid.keyed` states each extension it loads
by name, distribution, version and the digest of its sources (`extensions`): a
development tree installed in place keeps its version while its code moves.
Without the variable neither is stated, so keys of servers that load none do not
move.
"""

import pytest
from test_run_step_grid import deployment

from compass.engines.atom.run import step_grid

GROUP = "atom.extensions"


def _install(root, dist, package, name, version="0.1", body="def load():\n    pass\n"):
    """A distribution `dist` in `root`, a directory on sys.path: its package
    `package` and an entry point `name` in ATOM's group naming its ``load``."""
    (root / package).mkdir(parents=True, exist_ok=True)
    (root / package / "__init__.py").write_text(body)
    (root / package / "kernels.py").write_text("WIDTH = 8\n")
    info = root / f"{dist.replace('-', '_')}-{version}.dist-info"  # the wheel spelling
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n"
    )
    (info / "entry_points.txt").write_text(f"[{GROUP}]\n{name} = {package}:load\n")
    (info / "top_level.txt").write_text(f"{package}\n")
    (info / "RECORD").write_text(
        f"{package}/__init__.py,,\n{package}/kernels.py,,\n{info.name}/RECORD,,\n"
    )
    return root / package


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv(step_grid.EXTENSIONS_ENV, raising=False)
    return tmp_path


def test_no_variable_keys_nothing(site):
    _install(site, "m31f-fake", "m31f_fake_pkg", "m31f_fake")
    assert step_grid.extensions() == []
    assert step_grid.EXTENSIONS_ENV not in step_grid.keyed_env()


def test_a_named_extension_is_keyed_by_its_code(site, monkeypatch):
    package = _install(site, "m31f-fake", "m31f_fake_pkg", "m31f_fake")
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, " m31f_fake ")
    (held,) = step_grid.extensions()
    assert held["name"] == "m31f_fake"
    assert (held["distribution"], held["version"]) == ("m31f-fake", "0.1")
    assert held["sources"].startswith("sha256:") and len(held["sources"]) == 23
    assert step_grid.keyed_env()[step_grid.EXTENSIONS_ENV] == "m31f_fake"
    # The same version with other code is another key.
    (package / "kernels.py").write_text("WIDTH = 16\n")
    (moved,) = step_grid.extensions()
    assert moved["version"] == held["version"]
    assert moved["sources"] != held["sources"]
    # Bytecode is not code.
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "kernels.cpython-312.pyc").write_bytes(b"\0")
    assert step_grid.extensions() == [moved]


def test_the_law_key_moves_with_the_extension_and_its_code(site, monkeypatch):
    package = _install(site, "m31f-fake", "m31f_fake_pkg", "m31f_fake")
    (site / "model").mkdir()
    config = deployment(site / "model").config
    plain = step_grid.keyed(config)
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, "m31f_fake")
    loaded, held = step_grid.keyed(config), step_grid.extensions()
    (package / "kernels.py").write_text("WIDTH = 16\n")
    moved = step_grid.keyed(config)
    assert step_grid.EXTENSIONS not in plain
    # Loading an extension adds the variable and the extension, nothing else.
    assert loaded == plain | {
        step_grid.EXTENSIONS: held,
        "env": plain["env"] | {step_grid.EXTENSIONS_ENV: "m31f_fake"},
    }
    # Another revision of its code is another key.
    assert moved != loaded
    assert moved == loaded | {step_grid.EXTENSIONS: step_grid.extensions()}


def test_every_installed_one_follows_the_named_ones(site, monkeypatch):
    _install(site, "ext-a", "ext_a_pkg", "ext_a")
    _install(site, "ext-b", "ext_b_pkg", "ext_b")
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, "ext_b,*")
    names = [e["name"] for e in step_grid.extensions()]
    assert names[0] == "ext_b" and "ext_a" in names and names.count("ext_b") == 1


def test_a_name_no_package_provides_refuses_as_atom_does(site, monkeypatch):
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, "m31f_absent")
    with pytest.raises(ValueError, match="m31f_absent"):
        step_grid.extensions()


def test_a_name_two_packages_provide_apart_refuses(site, monkeypatch):
    _install(site, "ext-c", "ext_c_pkg", "twice")
    _install(site / "other", "ext-d", "ext_d_pkg", "twice")
    monkeypatch.syspath_prepend(str(site / "other"))
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, "twice")
    with pytest.raises(ValueError, match="several packages"):
        step_grid.extensions()


def test_a_package_that_does_not_import_refuses(site, monkeypatch):
    info = site / "ghost-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: ghost\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text(
        f"[{GROUP}]\nghost = ghost_pkg_absent:load\n"
    )
    monkeypatch.setenv(step_grid.EXTENSIONS_ENV, "ghost")
    with pytest.raises(ValueError, match="does not import"):
        step_grid.extensions()
