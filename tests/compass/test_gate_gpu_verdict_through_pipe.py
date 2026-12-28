# SPDX-License-Identifier: MIT
"""`gate_gpu.sh`'s verdict has to survive being piped, and say why.

A pipeline's status is its last command's, so `gate_gpu.sh | tail -6` hands the
caller tail's 0 whatever the gate exited. What the script controls is its last
line: the verdict, which has to carry the reason, because every reason goes to
stderr and the after-run pre-flight readout sits just above the verdict on
stdout. `2>/dev/null | tail -6` keeps only that readout and the verdict.

Each case runs the real script over a throwaway tree: a stub pre-flight, a
generated suite whose passes and failures match the script's own baseline
constants, and one change that sends the run down a single exit. Nothing here
reaches a GPU or its driver.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GATE = "scripts/compass/gate_gpu.sh"
# The gate reads the pair of the GPU target torch names for the first card.
PAIR = "scripts/compass/gpu_gate_baselines/gfx950"
KNOWN_TXT = f"{PAIR}/gpu_gate_known_failures.txt"
# The pair's tests of this tree outside tests/compass: a throwaway tree has none
# but what a case lists.
TREE_TXT = f"{PAIR}/gpu_gate_tree_tests.txt"
BASELINE = REPO / PAIR / "gpu_gate_baseline.env"
BASH = shutil.which("bash")
BASE = dict(re.findall(r"^(BASE_\w+)=(\S+)$", BASELINE.read_text(), re.MULTILINE))
KNOWN = [
    f"tests/test_suite.py::test_known[{i}]" for i in range(int(BASE["BASE_FAILED"]))
]
# The tests the pair's skip lines left out run in a tree that holds none of
# their files, so the gate expects them to pass too.
EXPECT = (
    int(BASE["BASE_PASSED"])
    - int(BASE["BASE_COMPASS_TESTS"])
    + int(BASE.get("BASE_LEFT_OUT", 0))
)

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def _suite(passing, extra="", known="    assert False\n"):
    return (
        "import pytest\n\n\n"
        f"@pytest.mark.parametrize('i', range({passing}))\n"
        "def test_ok(i):\n    pass\n\n\n"
        f"@pytest.mark.parametrize('i', range({len(KNOWN)}))\n"
        "def test_known(i):\n" + known + extra
    )


# A known failure that, before it fails, logs an ERROR record, as test_tbo.py's
# `[TBO] ubatch 0 crashed`, and prints a line in a summary line's form. Both
# open a line with ERROR; neither is an erroring test (#4609).
LOGGED = (
    "    import logging\n"
    "    logging.getLogger('atom').error('[TBO] ubatch %d crashed', i)\n"
    "    print(f'ERROR tests/test_suite.py::test_known[{i}] - printed')\n"
    "    assert False\n"
)
# A test whose fixture raises, after logging at ERROR: one erroring test.
BROKEN = (
    "\n\n@pytest.fixture\ndef broken():\n"
    "    import logging\n"
    "    logging.getLogger('atom').error('no device')\n"
    "    raise RuntimeError('no device')\n\n\n"
    "def test_errs(broken):\n    pass\n"
)
# Two tests outside tests/compass that the pair's baseline lacks, and the list
# naming them.
TREE = "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n"
LISTED = "# a comment\ntests/test_tree.py::test_a\ntests/test_tree.py::test_b\n"


def _torch(arch="gfx950"):
    """A stub torch: its version, the card name in $GPU_NAME, its GPU target."""
    return (
        "import os, types\n__version__ = 1\nclass version:\n    hip = 1\n"
        "class cuda:\n"
        "    get_device_name = staticmethod(lambda i: os.environ['GPU_NAME'])\n"
        "    get_device_properties = staticmethod(\n"
        f"        lambda i: types.SimpleNamespace(gcnArchName='{arch}:sramecc+:xnack-'))\n"
    )


def _preflight(rc):
    return f"#!/bin/sh\nprintf 'pre-flight %s\\n' 1 2 3 4 5 6\nexit {rc}\n"


# id: (exit status, text the verdict must carry, files changed, gate arguments)
CASES = {
    "passed": (
        0,
        "",
        {"tests/test_suite.py": _suite(EXPECT)},
        "",
    ),
    "new-failure": (
        1,
        "first tests/test_suite.py::test_new; 2 more",
        {"tests/test_suite.py": _suite(1, "\n\ndef test_new():\n    assert False\n")},
        "",
    ),
    "pass-count": (
        1,
        f"-- {EXPECT + 1} passed, expected {EXPECT}",
        {"tests/test_suite.py": _suite(EXPECT + 1)},
        "",
    ),
    "logged-error": (0, "", {"tests/test_suite.py": _suite(EXPECT, known=LOGGED)}, ""),
    "fixture-error": (
        1,
        "-- 1 collection/teardown error(s)",
        {"tests/test_suite.py": _suite(EXPECT, BROKEN)},
        "",
    ),
    "tree-listed": (
        0,
        "",
        {"tests/test_suite.py": _suite(EXPECT), "tests/test_tree.py": TREE, TREE_TXT: LISTED},
        "",
    ),
    "tree-unlisted": (
        1,
        f"-- {EXPECT + 2} passed, expected {EXPECT + 1}",
        {
            "tests/test_suite.py": _suite(EXPECT),
            "tests/test_tree.py": TREE,
            TREE_TXT: LISTED.replace("tests/test_tree.py::test_b\n", ""),
        },
        "",
    ),
    "tree-fails": (
        1,
        "first tests/test_tree.py::test_b; 2 more",
        {
            "tests/test_suite.py": _suite(EXPECT),
            "tests/test_tree.py": TREE.replace("b():\n    pass", "b():\n    assert False"),
            TREE_TXT: LISTED,
        },
        "",
    ),
    "tree-gone": (
        93,
        "gpu_gate_tree_tests.txt names tests/test_gone.py::test_a,",
        {TREE_TXT: "tests/test_gone.py::test_a\n"},
        "",
    ),
    "tree-compass": (
        93,
        "names tests/compass/test_c.py::test_c,",
        {
            "tests/compass/test_c.py": "def test_c():\n    pass\n",
            TREE_TXT: "tests/compass/test_c.py::test_c\n",
        },
        "",
    ),
    "tree-twice": (
        93,
        "names a test twice",
        {"tests/test_tree.py": TREE, TREE_TXT: LISTED + "tests/test_tree.py::test_a\n"},
        "",
    ),
    "no-fail-lines": (1, "0 FAILED line(s) were printed; 2 more", {}, " --no-summary"),
    "no-summary": (1, "no usable pytest summary", {"tests/test_suite.py": ""}, ""),
    "interrupted": (
        1,
        "pytest rc=2",
        {
            "tests/test_suite.py": (
                "def test_a():\n    pass\n\n\ndef test_b():\n    raise KeyboardInterrupt\n"
            )
        },
        "",
    ),
    "known-missing": (
        93,
        "known-failures list is missing",
        {KNOWN_TXT: None},
        "",
    ),
    "known-disagrees": (
        93,
        "BASE_FAILED disagrees",
        {KNOWN_TXT: ""},
        "",
    ),
    "compass-failure": (
        1,
        "first tests/compass/test_c.py::test_c; 2 more",
        {
            "tests/compass/test_c.py": "def test_c():\n    assert False\n",
            "scripts/compass/gpu_gate_driver_run.txt": "tests/compass/test_c.py\n",
        },
        "",
    ),
    "no-pair": (
        93,
        "no baseline for gfx000",
        {"torch/__init__.py": _torch("gfx000")},
        "",
    ),
    "target-unread": (
        93,
        "torch reads no GPU target for card",
        {"torch/__init__.py": "__version__ = 1\nclass version:\n    hip = 1\n"},
        "",
    ),
    "r-flag": (95, "refused a -r argument", {}, " -rE"),
    "preflight": (
        91,
        "pre-flight failed",
        {"scripts/compass/preflight.sh": _preflight(1)},
        "",
    ),
    "atom": (
        91,
        "atom does not import",
        {"atom/__init__.py": "raise ImportError\n"},
        "",
    ),
    "other-checkout": (99, "could not be resolved", {}, ""),
}


def _tree(root, case):
    # Another gate shard may be writing bytecode into __pycache__ as this copies.
    shutil.copytree(
        REPO / "scripts" / "compass",
        root / "scripts" / "compass",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    files = {
        "scripts/compass/preflight.sh": _preflight(0),
        KNOWN_TXT: "\n".join(KNOWN) + "\n",
        TREE_TXT: "",
        "atom/__init__.py": "",
        # The probes read only torch's version and card; a real import costs 1.6 s.
        "torch/__init__.py": _torch(),
        "tests/test_suite.py": _suite(1),
        **CASES[case][2],
    }
    for rel, text in files.items():
        path = root / rel
        path.unlink(missing_ok=True)
        if text is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    (root / "scripts" / "compass" / "preflight.sh").chmod(0o755)
    return root


def _run(tmp_path, case, pipe, session=False):
    root = _tree(tmp_path / "ATOM", case)
    cwd = _tree(tmp_path / "other", case) if case == "other-checkout" else root
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMPASS_")}
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path)
    command = f"exec {root / GATE}{CASES[case][3]} {pipe}"
    return subprocess.run(
        [BASH, "-c", command],
        cwd=cwd,
        env=env,
        start_new_session=session,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _expected(case):
    rc, why = CASES[case][:2]
    return f"GATE_GPU_RC={rc} " + ("PASSED" if rc == 0 else "NOT PASSED -- "), why


@pytest.mark.parametrize("case", list(CASES))
def test_the_verdict_key_is_printed_exactly_once_and_last(tmp_path, case):
    out = _run(tmp_path, case, "2>&1")
    lines = out.stdout.splitlines()
    assert out.returncode == CASES[case][0], out.stdout
    assert [line for line in lines if "GATE_GPU_RC=" in line] == lines[-1:], lines
    head, why = _expected(case)
    assert lines[-1].startswith(head) and why in lines[-1], lines[-1]
    # A reason cut at its first line can end on a colon that promises the rest.
    assert not lines[-1].endswith(":"), lines[-1]
    if CASES[case][0] == 0:
        assert lines[-1] == head, lines[-1]


# A test that signals the gate, which leads its session, or the gate's group.
SENDS = """import os, signal, time
def test_first():
    pass
def test_sends():
    open({pid!r}, "w").write(str(os.getpid()))
    time.sleep(1)
    os.{kill}(os.getsid(0), signal.SIGTERM)
    time.sleep(1)
"""


@pytest.mark.parametrize(
    "kill, sender",
    [
        ("killpg", "tests/compass/test_c.py"),
        ("kill", "tests/compass/test_c.py"),
        ("kill", "tests/test_suite.py"),
    ],
)
def test_a_sigterm_ends_the_gate_on_its_verdict_with_nothing_left(
    tmp_path, monkeypatch, kill, sender
):
    pid, started = tmp_path / "pid", tmp_path / "started"
    files = {
        "scripts/compass/gpu_gate_driver_run.txt": "tests/compass/test_c.py\n",
        "tests/compass/test_c.py": "def test_c():\n    pass\n",
        "tests/test_suite.py": f"open({str(started)!r}, 'w').close()\n",
        sender: SENDS.format(pid=str(pid), kill=kill),
    }
    monkeypatch.setitem(CASES, "stopped", (143, "stopped by a SIGTERM", files, ""))
    out = _run(tmp_path, "stopped", "", session=True)
    lines = out.stdout.splitlines()
    head, why = _expected("stopped")
    assert out.returncode == 143, out.stdout
    assert [line for line in lines if "GATE_GPU_RC=" in line] == lines[-1:], lines
    assert lines[-1].startswith(head) and why in lines[-1], lines[-1]
    assert not started.exists(), out.stdout
    assert not Path("/proc", pid.read_text()).exists(), out.stdout


def test_an_erroring_test_is_named_by_the_summary_alone(tmp_path):
    out = _run(tmp_path, "fixture-error", "2>&1")
    named = out.stdout.split("erroring node-id(s):\n")[1].splitlines()
    assert named[0] == "  tests/test_suite.py::test_errs", named[:2]
    assert not named[1].startswith("  "), named[:2]
    assert "ERROR line(s) were printed" not in out.stdout, out.stdout[-3000:]


@pytest.mark.parametrize(
    "pipe", ["", "| tail -6", "2>&1 | tail -6", "2>/dev/null | tail -6"]
)
@pytest.mark.parametrize("case", ["new-failure", "known-disagrees"])
def test_a_piped_run_still_reads_as_not_passed_and_says_why(tmp_path, case, pipe):
    out = _run(tmp_path, case, pipe)
    # Unpiped is the control: the status every piped run loses to tail.
    assert out.returncode == (0 if pipe else CASES[case][0]), out.stdout
    kept = out.stdout.splitlines()
    head, why = _expected(case)
    assert (
        kept and kept[-1].startswith(head) and why in kept[-1]
    ), f"`{pipe or 'unpiped'}` ends without a reason on the verdict: {kept!r}"
