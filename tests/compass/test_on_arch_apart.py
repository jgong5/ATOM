# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What `on_arch_apart.handed_on` tells its caller of a run in a child process."""

import pytest
from on_arch_apart import handed_on


def _run(tmp_path, source: str) -> bool:
    file = tmp_path / "test_child.py"
    file.write_text(source)
    return handed_on(str(file), "gfx950")


def test_a_failed_assertion_keeps_its_text_after_a_long_log(tmp_path):
    source = "def test_it():\n    print('a log line\\n' * 1000)\n    assert [6 * 7] == [41]\n"
    with pytest.raises(AssertionError, match="At index 0 diff: 42 != 41"):
        _run(tmp_path, source)


@pytest.mark.parametrize(
    "name, value",
    [("PY_COLORS", "1"), ("FORCE_COLOR", "1")]
    + [("PYTEST_ADDOPTS", option) for option in ("-q", "-v", "--color=yes")],
)
def test_a_passing_test_may_print_skipped(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    source = "def test_it(capsys):\n    with capsys.disabled():\n        print('1 row skipped')\n"
    assert _run(tmp_path, source)


def test_a_skip_beside_a_pass_fails_with_its_reason(tmp_path):
    source = "import pytest\n\ndef test_it():\n    pass\n\n"
    source += "def test_other():\n    pytest.skip('no such card')\n"
    with pytest.raises(AssertionError, match="no such card"):
        _run(tmp_path, source)


def test_a_printed_count_does_not_hide_a_skip(tmp_path):
    source = "import pytest\n\ndef test_it(capsys):\n    with capsys.disabled():\n"
    source += "        print('3 passed in 0.52s')\n    pytest.skip('no such card')\n"
    with pytest.raises(AssertionError, match="no such card"):
        _run(tmp_path, source)


def test_a_teardown_error_after_a_pass_fails(tmp_path):
    source = "def test_it():\n    pass\n\ndef teardown_module():\n    assert not 'torn down'\n"
    with pytest.raises(AssertionError, match="1 passed, 1 error"):
        _run(tmp_path, source)


def test_a_child_that_ends_before_its_count_fails(tmp_path):
    with pytest.raises(AssertionError, match="exit 0"):
        _run(tmp_path, "import os\n\ndef test_it():\n    os._exit(0)\n")
