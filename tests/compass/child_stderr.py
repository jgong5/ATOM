# SPDX-License-Identifier: MIT
"""A child process's stderr without what Triton's bindings print as it exits.

Triton (3.9 on) builds its bindings with nanobind, whose leak check reports
the instances, types and functions still alive when the interpreter finishes,
after everything the child printed: ``nanobind: leaked ...`` lines, their
`` - leaked ...`` items, and a closing pointer to nanobind's documentation. A
capture that stops names what stopped it on its own last line, the last one
before that report.
"""

import re

#: A line of nanobind's exit-time leak report; `scripts/compass/_lib.sh`'s
#: COMPASS_NANOBIND_REPORT is the same alternation.
LEAK_REPORT = re.compile(
    r"nanobind: |\s*- (leaked |\.\.\. skipped remainder)"
    r"|See https://nanobind\.readthedocs\.io/"
)


def lines(stderr: str) -> list[str]:
    """`stderr`'s lines, nanobind's leak report left out."""
    return [line for line in stderr.strip().splitlines() if not LEAK_REPORT.match(line)]


def last_line(stderr: str) -> str:
    """The last line the child printed to `stderr` itself; "" if none."""
    kept = lines(stderr)
    return kept[-1] if kept else ""
