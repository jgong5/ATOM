# SPDX-License-Identifier: MIT
"""`gate_cpu.sh` runs tests/compass as COMPASS_GATE_SHARDS pytest processes
the rest of tests/ as COMPASS_GATE_REST_SHARDS more and tests/compile_only as
COMPASS_GATE_COMPILE_SHARDS more, each set packed by cpu_gate_durations.txt:
every file once, its failures still fail the gate.

Each case runs the real script over the throwaway tree of
``test_gate_cpu_verdict_through_pipe.py`` plus a tests/compass whose tests
record the process that ran them and its basetemp. `test_c0.py` plants a
module that `test_c3.py` and the root `test_ok.py` import, as tests/compass's
aiter stub leaves engine modules imported for the files collected after it.
The stamped diff touches a GPU trigger, so a green run exits 98 after pytest.
Nothing needs a driver.
"""

import re
import time
import xml.etree.ElementTree as ET

import pytest
from test_gate_cpu_verdict_through_pipe import _run, _tree

TEST = """import os, pathlib, sys
{head}
def test_{name}(tmp_path):
    p = pathlib.Path({ran!r}) / ("{name}." + str(os.getpid()))
    p.write_text(str(tmp_path.parent))
    assert {ok}
"""
# A setup error whose id holds a space, as DSpark's `[decode B=16]` cases do.
SETUP_ERROR = """import pytest
@pytest.fixture(params=["decode B=16"])
def step(request):
    raise RuntimeError(request.param)
def test_{name}(step):
    pass
"""
COMPASS = ["test_c0", "test_c1", "test_c2", "test_c3", "deep/test_c4"]
HEADS = {
    "c0": "sys.modules['planted'] = sys",
    "c3": "import planted",
    "ok": "import planted",
}


def _gate(
    tmp_path,
    shards,
    failing=(),
    erroring=(),
    excluded=(),
    args="",
    rest=(),
    rest_shards=None,
    table=None,
    alone=(),
    compile=(),
    compile_shards=None,
):
    root = _tree(tmp_path / "ATOM", stamped=True)
    ran = root / "ran"
    ran.mkdir()
    (root / "tests" / "compass" / "deep").mkdir(parents=True)
    tests = {"test_ok.py": "ok"}
    tests |= {f"compass/{name}.py": name for name in COMPASS + list(excluded)}
    tests |= {f"{name}.py": name for name in [*rest, *alone]}
    tests |= {f"compile_only/{name}.py": name for name in compile}
    for path, name in tests.items():
        (root / "tests" / path).parent.mkdir(parents=True, exist_ok=True)
        name = name.split("/")[-1].removeprefix("test_")
        head = HEADS.get(name, "")
        test = SETUP_ERROR if name in erroring else TEST
        ok = (
            "'planted' not in sys.modules"
            if f"test_{name}" in alone
            else name not in failing
        )
        test = test.format(name=name, head=head, ok=ok, ran=str(ran))
        (root / "tests" / path).write_text(test)
    (root / "scripts" / "compass" / "cpu_gate_exclude.txt").write_text(
        "".join(f"tests/compass/{name}.py\n" for name in excluded)
    )
    (root / "scripts" / "compass" / "cpu_gate_alone.txt").write_text(
        "".join(f"tests/{name}.py\n" for name in alone)
    )
    if table is not None:
        (root / "scripts" / "compass" / "cpu_gate_durations.txt").write_text(table)
    env = f"COMPASS_GATE_SHARDS={shards}"
    if rest_shards is not None:
        env += f" COMPASS_GATE_REST_SHARDS={rest_shards}"
    if compile_shards is not None:
        env += f" COMPASS_GATE_COMPILE_SHARDS={compile_shards}"
    out = _run(root, f"{env} {{gate}} {args}")
    pids = {}
    for marker in ran.iterdir():
        name, pid = marker.name.split(".")
        pids.setdefault(name, []).append(pid)
    return out, pids


@pytest.mark.parametrize("shards", [0, 1, 2, 8])
def test_every_file_runs_once_with_compass_in_its_own_processes(tmp_path, shards):
    out, pids = _gate(tmp_path, shards, excluded=["test_x"])
    assert out.returncode == 98, out.stdout + out.stderr
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert sorted(pids) == ["c0", "c1", "c2", "c3", "c4", "ok"], pids
    assert all(len(p) == 1 for p in pids.values()), pids
    compass = {p[0] for name, p in pids.items() if name != "ok"}
    if shards:
        assert len(compass) == min(shards, len(COMPASS)), pids
        assert pids["ok"][0] not in compass, pids
    else:
        assert compass == set(pids["ok"]), pids


def test_a_file_listed_alone_runs_in_a_process_that_collects_it_alone(tmp_path):
    """`test_lone.py` fails in a process that has collected `test_c0.py`, which
    plants a module. Listed in cpu_gate_alone.txt, it runs once, in a process of
    its own, and passes."""
    out, pids = _gate(tmp_path, 2, alone=["test_lone"])
    assert out.returncode == 98, out.stdout + out.stderr
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert "== tests/test_lone.py, alone: rc=0" in out.stdout, out.stdout
    assert sorted(pids) == ["c0", "c1", "c2", "c3", "c4", "lone", "ok"], pids
    assert all(len(p) == 1 for p in pids.values()), pids
    others = {p[0] for name, p in pids.items() if name != "lone"}
    assert pids["lone"][0] not in others, pids


def test_a_failing_compass_test_fails_the_gate_by_name(tmp_path):
    out, pids = _gate(tmp_path, 2, failing=["c3"])
    assert out.returncode == 1, out.stdout + out.stderr
    assert "pytest: rc=1" in out.stdout, out.stdout
    assert "FAILED tests/compass/test_c3.py::test_c3" in out.stdout, out.stdout
    assert out.stdout.splitlines()[-1].startswith("GATE_CPU_RC=1 NOT PASSED")
    assert len(pids) == 6, pids


def test_a_compass_test_that_errors_at_setup_fails_the_gate_by_name(tmp_path):
    out, pids = _gate(tmp_path, 2, failing=["c1"], erroring=["c3"])
    assert out.returncode == 1, out.stdout + out.stderr
    named = [
        line.split(" - ")[0]
        for line in out.stdout.splitlines()
        if line.startswith(("FAILED ", "ERROR "))
    ]
    assert sorted(named) == [
        "ERROR tests/compass/test_c3.py::test_c3[decode B=16]",
        "FAILED tests/compass/test_c1.py::test_c1",
    ], out.stdout
    last = out.stdout.splitlines()[-1]
    assert last.endswith("the FAILED and ERROR lines above name the tests"), last
    assert sorted(pids) == ["c0", "c1", "c2", "c4", "ok"], pids


@pytest.mark.parametrize("flag", ["-rE", "-r E"])
def test_a_caller_s_r_is_refused(tmp_path, flag):
    out, pids = _gate(tmp_path, 2, args=flag)
    assert out.returncode == 95, out.stdout + out.stderr
    assert "refused a -r argument" in out.stdout.splitlines()[-1]
    assert pids == {}


def test_a_shard_count_that_is_not_a_number_is_refused(tmp_path):
    out, pids = _gate(tmp_path, "four")
    assert out.returncode == 95, out.stdout + out.stderr
    assert "COMPASS_GATE_SHARDS=four is not a count" in out.stdout.splitlines()[-1]
    assert pids == {}


@pytest.mark.parametrize("form", ["--junitxml={}", "--junit-xml {}"])
def test_each_process_writes_its_own_junit_and_basetemp(tmp_path, form):
    junit = tmp_path / "junit.xml"
    args = form.format(junit) + f" --basetemp={tmp_path / 'bt'}"
    out, pids = _gate(tmp_path, 2, args=args)
    assert out.returncode == 98, out.stdout + out.stderr
    files = sorted(tmp_path.glob("junit.xml*"))
    assert [f.name for f in files] == [
        "junit.xml",
        "junit.xml.shard1",
        "junit.xml.shard2",
    ]
    cases = [c.get("name") for f in files for c in ET.parse(f).iter("testcase")]
    assert sorted(cases) == ["test_" + name for name in sorted(pids)], cases
    ran = tmp_path / "ATOM" / "ran"
    temps = {m.name.split(".")[1]: m.read_text() for m in ran.iterdir()}
    assert len(set(temps.values())) == len(temps) == 3, temps


def test_a_gate_where_no_process_ran_a_test_fails(tmp_path):
    out, pids = _gate(tmp_path, 2, args="-k no_such_test")
    assert out.returncode == 5, out.stdout + out.stderr
    assert "pytest: rc=5" in out.stdout, out.stdout
    assert out.stdout.splitlines()[-1].startswith("GATE_CPU_RC=5 NOT PASSED")
    assert pids == {}


REST = ["test_r1", "test_r2", "sub/test_r3"]


@pytest.mark.parametrize("rest_shards", [None, 1, 2, 4])
def test_every_rest_file_runs_once_apart_from_every_compass_file(tmp_path, rest_shards):
    out, pids = _gate(tmp_path, 2, rest=REST, rest_shards=rest_shards)
    assert out.returncode == 98, out.stdout + out.stderr
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert sorted(pids) == ["c0", "c1", "c2", "c3", "c4", "ok", "r1", "r2", "r3"]
    assert all(len(p) == 1 for p in pids.values()), pids
    rest = {pids[name][0] for name in ("ok", "r1", "r2", "r3")}
    compass = {pids[f"c{k}"][0] for k in range(5)}
    assert not rest & compass, pids
    assert len(rest) == min(rest_shards or 4, 4), pids


def test_processes_are_packed_by_the_duration_table(tmp_path):
    # Round-robin would put c0 beside c2 and c4, and ok beside r2.
    table = "# seconds\n100.0 tests/compass/test_c0.py\n50.0 tests/test_ok.py\n"
    short = [f"compass/{name}" for name in COMPASS[1:]] + REST
    table += "".join(f"1.0 tests/{name}.py\n" for name in short)
    out, pids = _gate(tmp_path, 2, rest=REST, rest_shards=2, table=table)
    assert out.returncode == 98, out.stdout + out.stderr
    by_pid = {}
    for name, (pid,) in pids.items():
        by_pid.setdefault(pid, set()).add(name)
    groups = sorted(map(sorted, by_pid.values()))
    assert groups == [["c0"], ["c1", "c2", "c3", "c4"], ["ok"], ["r1", "r2", "r3"]]


def test_unlisted_files_are_dealt_evenly(tmp_path):
    # At 0 s each, all three unlisted files would join the one process that
    # holds neither c0 nor c1.
    table = "30.0 tests/compass/test_c0.py\n30.0 tests/compass/test_c1.py\n"
    out, pids = _gate(tmp_path, 3, table=table)
    assert out.returncode == 98, out.stdout + out.stderr
    assert sorted(pids) == ["c0", "c1", "c2", "c3", "c4", "ok"], pids
    assert all(len(p) == 1 for p in pids.values()), pids
    compass = [p[0] for name, p in pids.items() if name != "ok"]
    assert sorted(map(compass.count, set(compass))) == [1, 2, 2], pids


def test_an_unlisted_file_is_priced_at_the_mean_of_its_suite(tmp_path):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "table.txt").write_text(
        "10.0 tests/compass/test_a.py\n"
        "20.0 tests/compass/test_b.py::test_1\n30.0 tests/compass/test_b.py::test_2\n"
        "7.0 tests/compile_only/test_k.py\n1.0 tests/test_r.py\n2.0 tests/sub/test_r.py\n"
    )
    new = [f"tests/{d}test_new.py" for d in ("compass/", "compile_only/", "")]
    price = "python scripts/compass/gate_units.py price table.txt"
    out = _run(root, f"{price} {' '.join(new)}")
    assert out.returncode == 0, out.stdout + out.stderr
    seconds = [line.split() for line in out.stdout.splitlines()]
    assert seconds == [[s, f] for s, f in zip(("30.0", "7.0", "1.5"), new)]


@pytest.mark.parametrize("count", ["0", "four"])
def test_a_rest_shard_count_that_is_not_a_count_is_refused(tmp_path, count):
    out, pids = _gate(tmp_path, 2, rest_shards=count)
    assert out.returncode == 95, out.stdout + out.stderr
    last = out.stdout.splitlines()[-1]
    assert f"COMPASS_GATE_REST_SHARDS={count} is not a count" in last
    assert pids == {}


def test_regen_writes_each_test_file_s_seconds_from_a_green_run(tmp_path):
    root = _tree(tmp_path / "ATOM", stamped=True)
    slow = "import time\ndef test_slow():\n    time.sleep(0.3)\n"
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "compass" / "test_slow.py").write_text(slow)
    out = _run(root, "scripts/compass/regen_cpu_gate_durations.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    table = (root / "scripts" / "compass" / "cpu_gate_durations.txt").read_text()
    rows = [line.split() for line in table.splitlines() if not line.startswith("#")]
    # Load can take a phase of the empty test past the 5 ms pytest reports from.
    rows = [r for r in rows if r[1] != "tests/test_ok.py" or float(r[0]) >= 0.3]
    assert [path for _, path in rows] == ["tests/compass/test_slow.py"], table
    assert float(rows[0][0]) >= 0.3, table


def test_each_process_has_a_temp_root_of_its_own_outside_pytests_numbering(
    tmp_path,
):
    out, _ = _gate(tmp_path, 2, rest=REST, rest_shards=2, alone=["test_lone"])
    assert out.returncode == 98, out.stdout + out.stderr
    ran = tmp_path / "ATOM" / "ran"
    temps = {m.name.split(".")[1]: m.read_text() for m in ran.iterdir()}
    assert len(temps) == len(set(temps.values())) == 5, temps
    assert not any("pytest-of-" in t for t in temps.values()), temps


#: The table splits tests/compass/test_s.py: test_f beside test_foo, which a
#: --deselect of test_f also drops, then test_g and test_h each alone.
SPLIT = [["f", "foo"], ["g"], ["h"]]
SPLIT_TABLE = "".join(
    "9.0 " + " ".join(f"tests/compass/test_s.py::test_{n}" for n in group) + "\n"
    for group in SPLIT
)


def _split(root, new=()):
    """test_s.py, the table that splits it, and two short compass files."""
    ran = root / "ran"
    ran.mkdir()
    names = [n for group in SPLIT for n in group] + list(new)
    (root / "tests" / "compass").mkdir(parents=True, exist_ok=True)
    for path, tests in [("test_s", names), ("test_t1", ["t1"]), ("test_t2", ["t2"])]:
        text = "".join(
            TEST.format(name=n, head="", ok=True, ran=str(ran)) for n in tests
        )
        (root / "tests" / "compass" / f"{path}.py").write_text(text)
    (root / "scripts" / "compass" / "cpu_gate_durations.txt").write_text(
        SPLIT_TABLE + "".join(f"1.0 tests/compass/test_t{k}.py\n" for k in (1, 2))
    )
    return ran, names


def _dealt(ran, names):
    pids = {}
    for marker in ran.iterdir():
        name, pid = marker.name.split(".")
        pids.setdefault(name, []).append(pid)
    assert all(len(p) == 1 for p in pids.values()), pids
    return {pids[n][0] for n in names}, pids


@pytest.mark.parametrize("new", [(), ("g2",)])
def test_a_file_the_table_splits_runs_each_test_once(tmp_path, new):
    """Dealt by its groups, test_s.py runs them in three processes; once it
    defines test_g2, a test the table does not name, it is dealt whole."""
    root = _tree(tmp_path / "ATOM", stamped=True)
    ran, names = _split(root, new)
    out = _run(root, "COMPASS_GATE_SHARDS=3 {gate}")
    assert out.returncode == 98, out.stdout + out.stderr
    procs, pids = _dealt(ran, names)
    assert sorted(pids) == sorted(names + ["t1", "t2"]), pids
    assert len(procs) == (1 if new else 3), pids
    assert pids["f"] == pids["foo"], pids


@pytest.mark.parametrize(
    "bound, whole",
    [
        ("test_z = test_g\n", True),
        ("from test_t1 import test_t1\n", True),
        ("if True:\n    from test_t1 import test_t1\n", True),
        ("import test_t1\n", False),
    ],
    ids=["assigned", "imported", "in a block", "a module"],
)
def test_a_split_file_that_binds_an_unpriced_test_is_priced_whole(
    tmp_path, bound, whole
):
    root = _tree(tmp_path / "ATOM", stamped=True)
    _split(root)
    with open(root / "tests" / "compass" / "test_s.py", "a") as f:
        f.write(bound)
    price = "python scripts/compass/gate_units.py price"
    table = "scripts/compass/cpu_gate_durations.txt"
    out = _run(root, f"{price} {table} tests/compass/test_s.py")
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout == ("27.0 tests/compass/test_s.py\n" if whole else SPLIT_TABLE)


@pytest.mark.parametrize(
    "files, jobs, count", [("s t1 t2", 3, 3), ("s", 36, 3), ("s", 2, 2)]
)
def test_gate_targeted_runs_a_split_file_s_tests_once(tmp_path, files, jobs, count):
    """In as many processes as COMPASS_GATE_JOBS, and at most as the units: the
    groups of test_s.py's tests and test_t1.py. test_t2.py runs alone, in one more,
    and every process writes a report of its own."""
    from test_gate_targeted import _changed
    from test_gate_targeted import _run as _targeted
    from test_gate_targeted import _tree as _targeted_tree

    root = _targeted_tree(tmp_path / "ATOM")
    ran, names = _split(root)
    alone = root / "scripts" / "compass" / "cpu_gate_alone.txt"
    alone.write_text("tests/compass/test_t2.py\n")
    lst = _changed(root, *(f"tests/compass/test_{n}.py" for n in files.split()))
    out = _targeted(
        root,
        f"--junitxml={tmp_path / 'own.xml'}",
        COMPASS_CHANGED_FILES=lst,
        COMPASS_GATE_JOBS=str(jobs),
    )
    assert out.returncode == 0, out.stdout + out.stderr
    procs, pids = _dealt(ran, names)
    assert sorted(pids) == sorted(names + files.split()[1:]), pids
    assert len(procs) == count and pids["f"] == pids["foo"], pids
    reports = list(tmp_path.glob("own.xml*"))
    cases = [c.get("name") for x in reports for c in ET.parse(x).iter("testcase")]
    assert len(reports) == count + ("t2" in files), reports
    assert sorted(cases) == sorted(f"test_{n}" for n in pids), cases


def test_a_compass_file_over_a_quarter_of_a_process_s_share_is_split(tmp_path):
    """3200 s over 32 processes: test_s.py's 40 s are over a quarter of the 100 s
    share and under all of it, test_t.py's 20 s under both."""
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "tests" / "compass").mkdir()
    log = "3140.00s call tests/compass/test_long.py::test_long\n"
    for name, seconds in (("s", 20), ("t", 10)):
        path = f"tests/compass/test_{name}.py"
        (root / path).write_text("def test_g():\n    pass\ndef test_h():\n    pass\n")
        for t in "gh":
            log += f"{seconds}.00s call {path}::test_{t}\n"
            log += f"gate_units: uses {path}::test_{t}\n"
    (root / "log").write_text(log)
    out = _run(root, "python scripts/compass/gate_units.py table log 32 3")
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines() == [
        "3140.0 tests/compass/test_long.py",
        "20.0 tests/compass/test_s.py::test_g",
        "20.0 tests/compass/test_s.py::test_h",
        "20.0 tests/compass/test_t.py",
    ]


def test_regen_prices_each_group_of_a_split_file_s_tests(tmp_path):
    """test_a and test_b share a module fixture, test_c and test_d one imported
    from another module, test_foo's id starts with test_f's: each pair is one
    row, its seconds the sum of its tests'. A cheap autouse module fixture from
    tests/conftest.py, which every test shares, joins none."""
    root = _tree(tmp_path / "ATOM", stamped=True)
    text = (
        "import time, pytest\n"
        "from fixtures_s import imported  # noqa: F401\n"
        "@pytest.fixture(scope='module')\ndef shared():\n    time.sleep(0.2)\n"
        "@pytest.fixture\ndef uses(shared):\n    pass\n"
        "def test_a(shared):\n    pass\ndef test_b(uses):\n    time.sleep(0.1)\n"
        "def test_c(imported):\n    pass\ndef test_d(imported):\n    pass\n"
        "def test_f():\n    pass\ndef test_foo():\n    pass\n"
        "def test_g():\n    time.sleep(0.2)\n"
    )
    fixture = "import time, pytest\n@pytest.fixture(scope='module')\ndef {}():\n{}"
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "compass" / "test_s.py").write_text(text)
    (root / "tests" / "compass" / "fixtures_s.py").write_text(
        fixture.format("imported", "    time.sleep(0.2)\n")
    )
    (root / "tests" / "conftest.py").write_text(
        fixture.format("cheap", "    time.sleep(0.01)\n").replace(
            "'module'", "'module', autouse=True"
        )
    )
    start = time.perf_counter()
    out = _run(root, "scripts/compass/regen_cpu_gate_durations.sh")
    elapsed = time.perf_counter() - start
    assert out.returncode == 0, out.stdout + out.stderr
    table = (root / "scripts" / "compass" / "cpu_gate_durations.txt").read_text()
    rows = {
        " ".join(u.split("::")[1] for u in units): float(s)
        for s, *units in (line.split() for line in table.splitlines())
        if s != "#" and "::" in units[0]
    }
    cheap = re.search(r"setup (\S+) \S+/test_s.py::test_a tests::cheap", out.stdout)
    assert float(cheap[1]) < elapsed, cheap[0]
    if float(cheap[1]) >= 0.05:  # load made it a fixture worth sharing
        assert not rows, table
        return
    assert sorted(rows) == [
        "test_a test_b",
        "test_c test_d",
        "test_f test_foo",
        "test_g",
    ], table
    assert rows["test_a test_b"] >= 0.3 and rows["test_g"] >= 0.2, table


def test_regen_groups_the_tests_that_fetch_one_fixture_as_they_run(tmp_path):
    """test_a and test_b name their module fixture only in getfixturevalue;
    test_z, bound by assignment, is a test of its own."""
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "compass" / "test_s.py").write_text(
        "import time, pytest\n"
        "@pytest.fixture(scope='module')\ndef shared():\n    time.sleep(0.2)\n"
        "def test_a(request):\n    request.getfixturevalue('shared')\n"
        "def test_b(request):\n    request.getfixturevalue('shared')\n"
        "def test_g():\n    time.sleep(0.2)\n"
        "test_z = test_g\n"
    )
    out = _run(root, "scripts/compass/regen_cpu_gate_durations.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    table = (root / "scripts" / "compass" / "cpu_gate_durations.txt").read_text()
    rows = [line.split()[1:] for line in table.splitlines() if line[0].isdigit()]
    groups = [" ".join(u.split("::")[1] for u in r) for r in rows if "::" in r[0]]
    assert sorted(groups) == ["test_a test_b", "test_g", "test_z"], table


COMPILE = ["test_k1", "test_k2", "test_k3", "sub/test_k4"]


@pytest.mark.parametrize("compile_shards", [None, 1, 2, 3])
def test_every_compile_only_file_runs_once_in_processes_of_its_own(
    tmp_path, compile_shards
):
    out, pids = _gate(tmp_path, 2, compile=COMPILE, compile_shards=compile_shards)
    assert out.returncode == 98, out.stdout + out.stderr
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert all(len(p) == 1 for p in pids.values()), pids
    assert len(pids) == 10, pids
    compile = {pids[f"k{n}"][0] for n in range(1, 5)}
    others = {p[0] for name, p in pids.items() if not name.startswith("k")}
    assert len(others) == 3 and not compile & others, pids
    assert len(compile) == (compile_shards or 3), pids


def test_a_compile_only_file_the_table_splits_runs_its_tests_apart(tmp_path):
    """Two groups of one file, priced over the share of a process, as
    test_kimi_k3_mono_k1_lean.py's two tests are."""
    table = "".join(
        f"900.0 tests/compile_only/test_s.py::test_{n}\n" for n in ("a", "b")
    )
    table += "1.0 tests/compile_only/test_t.py\n"
    root = _tree(tmp_path / "ATOM", stamped=True)
    ran = root / "ran"
    ran.mkdir()
    (root / "tests" / "compile_only").mkdir()
    (root / "tests" / "compile_only" / "test_s.py").write_text(
        "".join(TEST.format(name=n, head="", ok=True, ran=str(ran)) for n in "ab")
    )
    (root / "tests" / "compile_only" / "test_t.py").write_text(
        TEST.format(name="t", head="", ok=True, ran=str(ran))
    )
    (root / "scripts" / "compass" / "cpu_gate_durations.txt").write_text(table)
    out = _run(root, "COMPASS_GATE_COMPILE_SHARDS=2 {gate}")
    assert out.returncode == 98, out.stdout + out.stderr
    procs, pids = _dealt(ran, ["a", "b"])
    assert sorted(pids) == ["a", "b", "t"] and len(procs) == 2, pids


def test_a_compile_only_pack_gate_units_cannot_price_fails_the_gate(tmp_path):
    root = _tree(tmp_path / "ATOM", stamped=True)
    ran = root / "ran"
    ran.mkdir()
    (root / "tests" / "compile_only").mkdir()
    for n in "st":
        (root / "tests" / "compile_only" / f"test_{n}.py").write_text(
            TEST.format(name=n, head="", ok=True, ran=str(ran))
        )
    (root / "scripts" / "compass" / "gate_units.py").write_text("raise SystemExit(3)\n")
    out = _run(root, "COMPASS_GATE_SHARDS=0 COMPASS_GATE_COMPILE_SHARDS=2 {gate}")
    assert out.returncode == 94, out.stdout + out.stderr
    last = out.stdout.splitlines()[-1]
    assert "gate_units.py could not price tests/compile_only" in last, last
    assert not list(ran.iterdir())


def test_each_compile_only_process_writes_its_own_junit(tmp_path):
    junit = tmp_path / "junit.xml"
    out, _ = _gate(tmp_path, 2, compile=COMPILE, args=f"--junitxml={junit}")
    assert out.returncode == 98, out.stdout + out.stderr
    files = sorted(tmp_path.glob("junit.xml.compile*"))
    assert [f.name for f in files] == [f"junit.xml.compile{k}" for k in (1, 2, 3)]
    cases = [c.get("name") for f in files for c in ET.parse(f).iter("testcase")]
    assert sorted(cases) == [f"test_k{n}" for n in range(1, 5)], cases


def test_a_failing_compile_only_test_fails_the_gate_by_name(tmp_path):
    out, pids = _gate(tmp_path, 2, compile=COMPILE, failing=["k2"])
    assert out.returncode == 1, out.stdout + out.stderr
    assert "FAILED tests/compile_only/test_k2.py::test_k2" in out.stdout, out.stdout
    assert out.stdout.splitlines()[-1].startswith("GATE_CPU_RC=1 NOT PASSED")
    assert len(pids) == 10, pids


@pytest.mark.parametrize("count", ["0", "three"])
def test_a_compile_shard_count_that_is_not_a_count_is_refused(tmp_path, count):
    out, pids = _gate(tmp_path, 2, compile=COMPILE, compile_shards=count)
    assert out.returncode == 95, out.stdout + out.stderr
    last = out.stdout.splitlines()[-1]
    assert f"COMPASS_GATE_COMPILE_SHARDS={count} is not a count" in last
    assert pids == {}


def test_regen_prices_each_group_of_a_slow_compile_only_file(tmp_path):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "tests" / "compile_only").mkdir()
    (root / "tests" / "compile_only" / "test_lean.py").write_text(
        "import time\ndef test_k4():\n    time.sleep(0.3)\n"
        "def test_lean():\n    time.sleep(0.2)\n"
    )
    (root / "tests" / "compile_only" / "test_fast.py").write_text(
        "def test_fast():\n    pass\n"
    )
    out = _run(root, "scripts/compass/regen_cpu_gate_durations.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    table = (root / "scripts" / "compass" / "cpu_gate_durations.txt").read_text()
    rows = [line.split()[1] for line in table.splitlines() if line[0].isdigit()]
    assert "tests/compile_only/test_lean.py::test_k4" in rows, table
    assert "tests/compile_only/test_lean.py::test_lean" in rows, table


def test_a_pack_gate_units_cannot_price_fails_the_gate(tmp_path):
    """Unpriced, test_s.py's tests would each run in every process."""
    root = _tree(tmp_path / "ATOM", stamped=True)
    ran, _ = _split(root)
    (root / "scripts" / "compass" / "gate_units.py").write_text("raise SystemExit(3)\n")
    out = _run(root, "COMPASS_GATE_SHARDS=3 {gate}")
    assert out.returncode == 94, out.stdout + out.stderr
    last = out.stdout.splitlines()[-1]
    assert "gate_units.py could not price tests/compass" in last, last
    assert not list(ran.iterdir())


def test_gate_targeted_fails_on_a_pack_gate_units_cannot_price(tmp_path):
    from test_gate_targeted import _changed
    from test_gate_targeted import _run as _targeted
    from test_gate_targeted import _tree as _targeted_tree

    root = _targeted_tree(tmp_path / "ATOM")
    ran, _ = _split(root)
    (root / "scripts" / "compass" / "gate_units.py").write_text("raise SystemExit(3)\n")
    files = [f"tests/compass/test_{n}.py" for n in ("s", "t1", "t2")]
    lst = _changed(root, *files)
    out = _targeted(root, COMPASS_CHANGED_FILES=lst, COMPASS_GATE_JOBS="3")
    assert out.returncode == 94, out.stdout + out.stderr
    last = out.stdout.splitlines()[-1]
    assert "gate_units.py could not price the selected files" in last, last
    assert not list(ran.iterdir())
