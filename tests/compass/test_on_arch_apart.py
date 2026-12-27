# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What `on_arch_apart.handed_on` tells its caller of a run in a child process."""

import pytest
from on_arch_apart import handed_on

LONG_LOG = """
def teardown_module():
    print('a log line\\n' * 1000)
    assert [6 * 7] == [41]
"""
LATE_COUNT = """
atexit.register(print, '3 passed in 0.52s')
def test_it(): pytest.skip('no such card')
"""
SKIP_AFTER_PASS = """
@pytest.fixture
def card():
    yield
    pytest.skip('no such card')
def test_it(card): pass
"""


def _run(tmp_path, source: str) -> bool:
    file = tmp_path / "test_child.py"
    file.write_text("import atexit, os, pytest\ndef test_first(): pass\n" + source)
    return handed_on(str(file), "gfx950")


def test_a_passing_child_passes_whatever_it_prints(tmp_path, monkeypatch):
    monkeypatch.setenv("PY_COLORS", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-v -s")
    source = "@pytest.mark.xfail\ndef test_known(): assert False\n"
    source += "@pytest.mark.xfail\ndef test_fixed(): pass\n"
    assert _run(tmp_path, source + "def test_it(): print('1 row skipped')\n")


@pytest.mark.parametrize(
    "source, said",
    [
        (LONG_LOG, "At index 0 diff: 42 != 41"),
        (LATE_COUNT, "no such card"),
        (SKIP_AFTER_PASS, "no such card"),
        ("def test_it(): pytest.exit('stopped', returncode=0)", "stopped"),
        ("def test_it(): os._exit(0)", "exit 0"),
    ],
    ids=["error", "skip", "skip in teardown", "pytest.exit", "os._exit"],
)
def test_a_child_that_did_not_pass_fails_its_parent(tmp_path, source, said):
    with pytest.raises(AssertionError, match=said):
        _run(tmp_path, source)
