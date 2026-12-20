# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`python -m compass.tools.clock_scan`: over a fixture tree with one read of
each kind, it prints exactly the reads `compass.core.hooks.install` leaves on
the real clock, and their count."""

import contextlib
import importlib
import sys
import time
from types import SimpleNamespace

import pytest

from compass.core import hooks, runtime
from compass.core.runfile import ENV
from compass.tools import clock_scan

#: A listed module: the reads in the defs named in HOOKED take the run's clock
#: once its `time`, `monotonic` and `now` are rebound; every other read stays
#: on the machine's.
HOOKED_MODULE = """\
import datetime
import functools
import time
import time as wall
from time import monotonic, perf_counter

STARTED = time.time()
now = time.perf_counter
later = time.monotonic


class Window:
    clock = time.monotonic

    def __init__(self):
        self._clock = time.time
        self._mono = monotonic

    def read(self):
        return self._clock()

    def mono(self):
        return self._mono()


class Box:
    def __init__(self):
        from time import monotonic

        self._c = monotonic

    def read(self):
        return self._c()


class Listing:
    time = datetime
    xs = [time.monotonic() for _ in range(2)]


def step(wall_clock=time.monotonic):
    return wall_clock()


TICK = functools.partial(time.monotonic)


def module_attribute():
    return time.time()


def from_import():
    return monotonic()


def unlisted_name():
    return perf_counter()


def listed_alias():
    return now()


def alias_at_import():
    return later()


def other_clock():
    return time.time_ns()


def second_import():
    return wall.monotonic()


def local_import():
    import time

    return time.monotonic()


def nested_datetime():
    def inner():
        from datetime import datetime

        return datetime

    return datetime.datetime.now(), inner


def class_import():
    class A:
        import time

        t0 = time.monotonic()

    return A.t0


def class_from_import():
    class B:
        from time import monotonic

        t0 = monotonic()

    return B.t0


def class_default():
    class C:
        from time import monotonic

        def m(self, c=monotonic):
            return c()

    return C().m()


def parameter(time):
    return time.monotonic()  # a parameter


def for_target(modules):
    for time in modules:
        return time.monotonic()  # a for target


def with_target(context):
    with context as time:
        return time.monotonic()  # a with target


def assigned(module):
    time = module
    return time.monotonic()  # an assignment


def lambda_parameter(module):
    return (lambda time: time.monotonic())(module)


def except_target(error):
    try:
        raise error
    except Exception as time:
        return time.monotonic()  # an except target


def walrus(module):
    (time := module)
    return time.monotonic()  # a walrus


def comprehension_target(modules):
    started = time.time()
    return [time.monotonic() for time in modules], started


def two_lambdas():
    return (lambda time: time.perf_counter()), (lambda: time.monotonic())
"""
LISTED = {"scanned.hooked": ("time", "monotonic", "now")}
HOOKED = {"mono", "module_attribute", "from_import", "listed_alias"}

#: An unlisted module: one read the adapter keeps by site, the others not.
PLAIN_MODULE = """\
import time


def f():
    return time.monotonic()


def g():
    return time.time()


def nested_import():
    def inner():
        import numpy as time

        return time

    return time.monotonic(), inner


def first(module):
    c = module.clock
    return c


def second():
    c = time.monotonic
    return c()


class Info:
    def __init__(self):
        self._clock = time.get_clock_info


class Clock:
    def __init__(self):
        self._clock = time.monotonic

    def read(self):
        return self._clock()


def twice():
    clock = time.get_clock_info
    clock = time.monotonic
    return clock()
"""
ALLOW_FILES = {"scanned/kept.py": "a tool's provenance stamp, outside any run"}
ALLOW_SITES = {("scanned/plain.py", "g", "time.time"): ("a kept read", 1)}

#: The unhooked reads, as (module, the line's text, call, scope).
UNHOOKED = [
    ("hooked", "STARTED = time.time()", "time.time", "<module>"),
    ("hooked", "    clock = time.monotonic", "time.monotonic", "Window"),
    ("hooked", "        return self._clock()", "time.time", "read"),
    ("hooked", "        return self._c()", "time.monotonic", "read"),
    (
        "hooked",
        "    xs = [time.monotonic() for _ in range(2)]",
        "time.monotonic",
        "Listing",
    ),
    ("hooked", "def step(wall_clock=time.monotonic):", "time.monotonic", "step"),
    (
        "hooked",
        "TICK = functools.partial(time.monotonic)",
        "time.monotonic",
        "<module>",
    ),
    ("hooked", "    return perf_counter()", "time.perf_counter", "unlisted_name"),
    ("hooked", "    return later()", "time.monotonic", "alias_at_import"),
    ("hooked", "    return time.time_ns()", "time.time_ns", "other_clock"),
    ("hooked", "    return wall.monotonic()", "time.monotonic", "second_import"),
    ("hooked", "    return time.monotonic()", "time.monotonic", "local_import"),
    (
        "hooked",
        "    return datetime.datetime.now(), inner",
        "datetime.datetime.now",
        "nested_datetime",
    ),
    ("hooked", "        t0 = time.monotonic()", "time.monotonic", "A"),
    ("hooked", "        t0 = monotonic()", "time.monotonic", "B"),
    ("hooked", "        def m(self, c=monotonic):", "time.monotonic", "m"),
    (
        "hooked",
        "    return time.monotonic()  # a parameter",
        "time.monotonic",
        "parameter",
    ),
    (
        "hooked",
        "        return time.monotonic()  # a for target",
        "time.monotonic",
        "for_target",
    ),
    (
        "hooked",
        "        return time.monotonic()  # a with target",
        "time.monotonic",
        "with_target",
    ),
    (
        "hooked",
        "    return time.monotonic()  # an assignment",
        "time.monotonic",
        "assigned",
    ),
    (
        "hooked",
        "    return (lambda time: time.monotonic())(module)",
        "time.monotonic",
        "lambda_parameter",
    ),
    (
        "hooked",
        "        return time.monotonic()  # an except target",
        "time.monotonic",
        "except_target",
    ),
    ("hooked", "    return time.monotonic()  # a walrus", "time.monotonic", "walrus"),
    (
        "hooked",
        "    return [time.monotonic() for time in modules], started",
        "time.monotonic",
        "comprehension_target",
    ),
    (
        "hooked",
        "    return (lambda time: time.perf_counter()), (lambda: time.monotonic())",
        "time.perf_counter",
        "two_lambdas",
    ),
    ("plain", "    return time.monotonic()", "time.monotonic", "f"),
    ("plain", "    return time.monotonic(), inner", "time.monotonic", "nested_import"),
    ("plain", "    return c()", "time.monotonic", "second"),
    ("plain", "        return self._clock()", "time.monotonic", "read"),
    ("plain", "    return clock()", "time.monotonic", "twice"),
]
LP_NOW = 42.0


@pytest.fixture
def tree(tmp_path):
    package = tmp_path / "scanned"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "hooked.py").write_text(HOOKED_MODULE)
    (package / "plain.py").write_text(PLAIN_MODULE)
    (package / "kept.py").write_text("import time\n\nSTAMP = time.time()\n")
    return package


@pytest.fixture
def adapter(monkeypatch):
    """`--adapter fixture` names these lists."""
    declared = SimpleNamespace(
        CLOCK_MODULES=LISTED, ALLOW_FILES=ALLOW_FILES, ALLOW_SITES=ALLOW_SITES
    )
    monkeypatch.setitem(sys.modules, "compass.engines.fixture.clock_modules", declared)


def _line(text: str, line: str) -> int:
    return text.splitlines().index(line) + 1


def test_the_scan_prints_exactly_the_unhooked_reads_and_their_count(
    tree, adapter, capsys
):
    assert clock_scan.main([str(tree), "--adapter", "fixture"]) == 1
    sources = {"hooked": HOOKED_MODULE, "plain": PLAIN_MODULE}
    reads = [
        f"  {tree / f'{module}.py'}:{_line(sources[module], line)}  {call}  in {scope}"
        for module, line, call, scope in UNHOOKED
    ]
    printed = capsys.readouterr().out.splitlines()
    assert (
        printed[0]
        == f"clock-source lint: {len(UNHOOKED)} real-clock read(s) on the simulated path:"
    )
    assert printed[1 : 1 + len(reads)] == reads
    assert printed[-1] == f"UNHOOKED_TIME_READS={len(UNHOOKED)}"


class _ClockError(Exception):
    """An error carrying the real `time.monotonic`, caught `as time`."""

    monotonic = staticmethod(time.monotonic)


#: Each read of the listed module, by the line holding it, and how a test
#: takes it from the imported module, a `Window` built before the run's
#: clock is installed and a `Box` built after. A def whose own name `time`
#: shadows the listed one is handed the real clock through it.
READS = {
    "read": ("        return self._clock()", lambda m, w: w.read()),
    "mono": ("        return self._mono()", lambda m, w: w.mono()),
    "box": ("        return self._c()", lambda m, w: m.Box().read()),
    "class_comprehension": (
        "    xs = [time.monotonic() for _ in range(2)]",
        lambda m, w: m.Listing.xs[0],
    ),
    "nested_datetime": (
        "    return datetime.datetime.now(), inner",
        lambda m, w: m.nested_datetime()[0],
    ),
    "class": ("    clock = time.monotonic", lambda m, w: m.Window.clock()),
    "step": ("def step(wall_clock=time.monotonic):", lambda m, w: m.step()),
    "tick": ("TICK = functools.partial(time.monotonic)", lambda m, w: m.TICK()),
    "started": ("STARTED = time.time()", lambda m, w: m.STARTED),
    "class_default": (
        "        def m(self, c=monotonic):",
        lambda m, w: m.class_default(),
    ),
    "comprehension_target": (
        "    return [time.monotonic() for time in modules], started",
        lambda m, w: m.comprehension_target([time])[0][0],
    ),
    **{
        name: (line, lambda m, w, name=name, given=given: getattr(m, name)(given))
        for name, line, given in (
            ("parameter", "    return time.monotonic()  # a parameter", time),
            ("for_target", "        return time.monotonic()  # a for target", [time]),
            (
                "with_target",
                "        return time.monotonic()  # a with target",
                contextlib.nullcontext(time),
            ),
            ("assigned", "    return time.monotonic()  # an assignment", time),
            (
                "lambda_parameter",
                "    return (lambda time: time.monotonic())(module)",
                time,
            ),
            (
                "except_target",
                "        return time.monotonic()  # an except target",
                _ClockError(),
            ),
            ("walrus", "    return time.monotonic()  # a walrus", time),
        )
    },
    **{
        name: (line, lambda m, w, name=name: getattr(m, name)())
        for name, line in (
            ("module_attribute", "    return time.time()"),
            ("from_import", "    return monotonic()"),
            ("unlisted_name", "    return perf_counter()"),
            ("listed_alias", "    return now()"),
            ("alias_at_import", "    return later()"),
            ("second_import", "    return wall.monotonic()"),
            ("local_import", "    return time.monotonic()"),
            ("class_import", "        t0 = time.monotonic()"),
            ("class_from_import", "        t0 = monotonic()"),
        )
    },
}


def test_the_installer_hooks_the_reads_the_scan_passes_and_no_other(tree, monkeypatch):
    """The fixture module imported under a run after `install`: the reads the
    scan does not report read the LP clock, every one it reports does not, a
    `Window` built before the runtime is installed included."""
    reported = {
        read.line
        for read in clock_scan.ClockScan(LISTED).scan_source(
            HOOKED_MODULE, str(tree / "hooked.py")
        )
    }
    passed = {
        name
        for name, (line, _) in READS.items()
        if _line(HOOKED_MODULE, line) not in reported
    }
    monkeypatch.setenv(ENV, "run.json")
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.syspath_prepend(str(tree.parent))
    hooks.install(LISTED)
    module = importlib.import_module("scanned.hooked")
    window = module.Window()
    runtime.install(SimpleNamespace(read_clock=lambda: LP_NOW))
    try:
        on_lp_clock = {
            name for name, (_, read) in READS.items() if read(module, window) == LP_NOW
        }
        with pytest.raises(AttributeError):
            module.other_clock()
    finally:
        runtime.install(None)
        sys.modules.pop("scanned.hooked", None)
        sys.modules.pop("scanned", None)
    assert on_lp_clock == passed == HOOKED


def test_a_tree_with_only_hooked_reads_prints_zero(tmp_path, adapter, capsys):
    package = tmp_path / "scanned"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "hooked.py").write_text(
        "import time\n\n\ndef f():\n    return time.time()\n"
    )
    assert clock_scan.main([str(package), "--adapter", "fixture"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "clock-source lint: clean over 2 module(s), 0 file(s) allow-listed",
        "REFUSED_TIME_READS=0",
        "UNHOOKED_TIME_READS=0",
    ]


def test_a_tree_holding_no_module_prints_no_count(tmp_path, adapter, capsys):
    assert clock_scan.main([str(tmp_path), "--adapter", "fixture"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"clock-source lint: no module under {tmp_path}, nothing checked"
    ]


def _bound_twice(length: int) -> str:
    """`v{i} = v{i-1}.a` and `v{i} = v{i-1}.b` for each i up to `length`."""
    return "".join(f"v{i} = v{i-1}.a\nv{i} = v{i-1}.b\n" for i in range(1, length + 1))


def _crossed(length: int, indent: str = "") -> str:
    """`a{i}` and `b{i}` each bound to `a{i-1}` and to `b{i-1}`, for each i up
    to `length`: every path expands its own run of distinct names."""
    return "".join(
        f"{indent}{name}{i} = {source}{i-1}\n"
        for i in range(1, length + 1)
        for name in "ab"
        for source in "ab"
    )


@pytest.mark.parametrize(
    "source, found",
    [
        (_bound_twice(18) + "v18()\n", []),
        (
            _bound_twice(18)
            + "def f(time):\n    time = v18\n    return time.monotonic()\n",
            ["time.monotonic"],
        ),
        (_crossed(18) + "a18()\n", []),
        ("def f():\n" + _crossed(18, "    ") + "    return a18()\n", []),
    ],
    ids=["no_clock", "clock_spelled", "crossed", "crossed_in_a_def"],
)
def test_a_chain_of_names_each_bound_twice_scans_in_under_a_second(source, found):
    """Its paths double at each name, so the scan must follow them where they
    meet; a parameter named `time` keeps the clock it spells to the chain's end."""
    started = time.perf_counter()
    reads = clock_scan.ClockScan().scan_source(source, "chain.py")
    assert time.perf_counter() - started < 1.0
    assert [read.call for read in reads] == found


@pytest.mark.parametrize(
    "listed, source, line",
    [
        (
            "x",
            (
                "import time\nx = time\n"
                "def f():\n    z = y\n    z = x\n    y = time\n    z.monotonic()\n"
            ),
            7,
        ),
        (
            "time",
            (
                "import time\n"
                "def f(self):\n    z = self\n    z = time\n"
                "    self.monotonic = time.monotonic\n    z.monotonic()\n"
            ),
            6,
        ),
    ],
    ids=["through_a_listed_name", "through_an_attribute_alias"],
)
def test_paths_that_meet_with_different_verdicts_are_both_followed(
    tmp_path, listed, source, line
):
    """Both of `z`'s paths reach the import `time` with the same name left to
    resolve; one is hooked on the way (through the listed `x`, or at the call)
    and the other is not (through the local `y`, or the alias `self.monotonic`
    taken beforehand), so the read counts."""
    scan = clock_scan.ClockScan(modules={"m": (listed,)})
    reads = scan.scan_source(source, str(tmp_path / "m.py"))
    assert [(read.line, read.call) for read in reads] == [(line, "time.monotonic")]


#: A listed module with one read of a clock the shim lacks off the `time` the
#: hook rebinds; the read at import and the one off `wall` keep the real module.
REFUSING_MODULE = """\
import time
import time as wall

STAMP = time.time_ns()


def refused():
    return time.time_ns()


def kept():
    return wall.time_ns()
"""


@pytest.mark.parametrize(
    "files, sites, unhooked, first",
    [
        ({}, {}, 3, "clock-source lint: 3 real-clock read(s) on the simulated path:"),
        (
            {},
            {("scanned/hooked.py", "refused", "time.time_ns"): ("kept real", 1)},
            2,
            "clock-source lint: 2 real-clock read(s) on the simulated path:",
        ),
        (
            {"scanned/hooked.py": "kept real"},
            {},
            0,
            "clock-source lint: no unhooked read over 2 module(s), 1 file(s) allow-listed",
        ),
    ],
    ids=["no_entry", "allow_listed_site", "allow_listed_file"],
)
def test_a_listed_module_s_read_the_shim_lacks_is_refused(
    tmp_path, monkeypatch, capsys, files, sites, unhooked, first
):
    package = tmp_path / "scanned"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "hooked.py").write_text(REFUSING_MODULE)
    declared = SimpleNamespace(
        CLOCK_MODULES={"scanned.hooked": ("time",)},
        ALLOW_FILES=files,
        ALLOW_SITES=sites,
    )
    monkeypatch.setitem(sys.modules, "compass.engines.fixture.clock_modules", declared)
    assert clock_scan.main([str(package), "--adapter", "fixture"]) == 1
    line = _line(REFUSING_MODULE, "    return time.time_ns()")
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == first
    assert printed[-4] == f"  {package / 'hooked.py'}:{line}  time.time_ns  in refused"
    assert printed[-2:] == ["REFUSED_TIME_READS=1", f"UNHOOKED_TIME_READS={unhooked}"]


@pytest.mark.parametrize(
    "source, refused",
    [
        (
            (
                "import time\n\n\nclass C:\n    def __init__(self):\n"
                "        self.c = time.perf_counter_ns\n"
            ),
            [(6, "time.perf_counter_ns")],
        ),
        (
            "import time\n\n\ndef f():\n    t = time\n    return t.monotonic_ns()\n",
            [(6, "time.monotonic_ns")],
        ),
        ("import time\n\nt = time\n\n\ndef f():\n    return t.time_ns()\n", []),
        ("from time import time_ns\n\n\ndef f():\n    return time_ns()\n", []),
    ],
    ids=["alias_in_a_def", "module_alias_in_a_def", "alias_at_import", "from_import"],
)
def test_a_read_off_the_rebound_time_is_refused_and_no_other(tmp_path, source, refused):
    """An alias taken in a def is taken off the shim; one taken at import, and
    a name imported from `time`, keep the real module."""
    scan = clock_scan.ClockScan(modules={"m": ("time",)})
    reads = scan.reads(source, str(tmp_path / "m.py"))[1]
    assert [(read.line, read.call) for read in reads] == refused


@pytest.mark.parametrize("cwd", ["parent", "package"])
def test_a_module_is_named_from_the_scanned_root_alone(
    tree, adapter, capsys, monkeypatch, cwd
):
    """The working directory is on `sys.path` as a CLI run has it; run from
    inside the package it would name `hooked`, which no list holds."""
    monkeypatch.syspath_prepend("")
    monkeypatch.chdir(tree.parent if cwd == "parent" else tree)
    assert clock_scan.main([str(tree), "--adapter", "fixture"]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == f"UNHOOKED_TIME_READS={len(UNHOOKED)}"


def test_a_namespace_portion_in_a_package_is_named_under_it(tmp_path):
    """Scanned alone, a directory with no `__init__.py` inside a package, as
    `atom/entrypoints` is, names its modules under the package."""
    portion = tmp_path / "scanned" / "inner"
    portion.mkdir(parents=True)
    (portion.parent / "__init__.py").write_text("")
    (portion / "hooked.py").write_text(REFUSING_MODULE)
    scan = clock_scan.ClockScan(modules={"scanned.inner.hooked": ("time",)})
    assert len(scan.scan(str(portion))[1]) == 1
