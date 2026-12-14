# SPDX-License-Identifier: MIT
"""`_lib.sh`'s `compass_pytest_counts`, which `gate_gpu.sh` and
`regen_gpu_gate_baseline.sh` read their counts with, finds pytest's summary
line past the leak report nanobind prints as a process that loaded Triton's
bindings (Triton 3.9 on) exits: some 30 lines, where it reads the last 20.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from child_stderr import LEAK_REPORT

REPO = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

SUMMARY = "1 failed, 540 passed, 74 skipped, 2 errors in 704.69s (0:11:44)"
#: As pytest's process printed it in a CPU gate shard on nightly_202612080903.
REPORT = [
    "nanobind: leaked 4 instances!",
    *(
        f' - leaked instance 0x7226318{i:05x} of type "triton._C.libtriton.ir.attribute"'
        for i in range(4)
    ),
    "nanobind: leaked 64 types!",
    *(f' - leaked type "triton._C.libtriton.ir.type{i}"' for i in range(10)),
    " - ... skipped remainder",
    "nanobind: leaked 529 functions!",
    *(f' - leaked function "create_op{i}"' for i in range(10)),
    " - ... skipped remainder",
    "nanobind: this is likely caused by a reference counting issue in the binding code.",
    "See https://nanobind.readthedocs.io/en/latest/refleaks.html",
]


def _counts(tmp_path, lines):
    log = tmp_path / "log"
    log.write_text("\n".join(lines) + "\n")
    script = (
        '. scripts/compass/_lib.sh; compass_pytest_counts "$1"; '
        'printf "%s|%s|%s|%s" "$SUMMARY" "$PASSED" "$FAILED" "$ERRORS"'
    )
    done = subprocess.run(
        [BASH, "-c", script, "_", str(log)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.split("|")


@pytest.mark.parametrize("after", [[], REPORT], ids=["alone", "nanobind"])
def test_the_counts_are_the_summary_line_s(tmp_path, after):
    assert len(REPORT) > 20
    lines = ["." * 72 + " [100%]", SUMMARY, *after]
    assert _counts(tmp_path, lines) == [SUMMARY, "540", "1", "2"]


def test_the_shell_and_the_tests_leave_out_the_same_lines():
    shell = subprocess.run(
        [BASH, "-c", '. scripts/compass/_lib.sh; printf %s "$COMPASS_NANOBIND_REPORT"'],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    as_python = re.compile(shell.replace("[[:space:]]", r"\s"))
    for line in [*REPORT, SUMMARY, "compass trace ops: refused", " - a list item"]:
        assert bool(as_python.match(line)) == bool(LEAK_REPORT.match(line)), line
