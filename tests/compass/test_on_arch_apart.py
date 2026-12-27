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


def test_a_passing_test_may_print_skipped(tmp_path):
    source = "def test_it(capsys):\n    with capsys.disabled():\n        print('1 row skipped')\n"
    assert _run(tmp_path, source)


def test_a_skip_beside_a_pass_fails_with_its_reason(tmp_path):
    source = "import pytest\n\ndef test_it():\n    pass\n\n"
    source += "def test_other():\n    pytest.skip('no such card')\n"
    with pytest.raises(AssertionError, match="no such card"):
        _run(tmp_path, source)
