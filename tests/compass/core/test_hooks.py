# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.hooks.install`: a listed module's clock reads, `zmq` and loop
factory take the simulated run's, now, right after its import or while it runs
as ``__main__``, and nothing else changes; the shims live in `compass.core`."""

import importlib
import os
import runpy
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import zmq

from compass.core import hooks, runtime, time_shim, zmq_shim
from compass.core.loop import CompassEventLoop
from compass.core.runfile import ENV

ROOT = Path(__file__).resolve().parents[3]
CLOCK = "import time\nfrom time import monotonic, perf_counter\nfrom time import time as wall\n"
LP_NOW = 42.0


@pytest.fixture
def modules(tmp_path, monkeypatch):
    """Write and import throwaway modules; the meta path and `sys.modules` are
    restored after the test, and the test starts with no post-import finder,
    whatever one the session installed."""
    held = [f for f in sys.meta_path if not isinstance(f, hooks._PostImport)]
    monkeypatch.setattr(sys, "meta_path", held)
    monkeypatch.syspath_prepend(str(tmp_path))
    made = []

    def write(name, text):
        (tmp_path / f"{name}.py").write_text(text)
        made.append(name)
        importlib.invalidate_caches()

    yield write
    for name in made:
        sys.modules.pop(name, None)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setenv(ENV, "run.json")


@pytest.fixture
def lp_clock():
    runtime.install(SimpleNamespace(read_clock=lambda: LP_NOW))
    yield
    runtime.install(None)


def test_a_listed_module_reads_the_lp_clock_under_a_run(modules, run):
    modules("hooked_now", CLOCK)
    module = importlib.import_module("hooked_now")
    hooks.install({"hooked_now": ("time", "monotonic", "perf_counter", "wall")})

    assert module.time is time_shim
    assert (module.monotonic, module.perf_counter, module.wall) == (
        time_shim.read_monotonic,
        time_shim.read_perf_counter,
        time_shim.read_time,
    )
    runtime.install(SimpleNamespace(read_clock=lambda: LP_NOW))
    try:
        reads = [module.monotonic(), module.perf_counter(), module.wall()]
        assert reads + [module.time.monotonic(), module.time.time()] == [LP_NOW] * 5
    finally:
        runtime.install(None)
    assert abs(module.monotonic() - time.monotonic()) < 1
    assert abs(module.wall() - time.time()) < 1


def test_a_listed_module_run_as_main_reads_the_lp_clock(modules, run, lp_clock):
    """A listed module run as the program, as ``python -m`` starts a server,
    is ``__main__`` and not the module its name imports: the hooks it installs
    rebind its own globals, which its running code reads."""
    modules(
        "served_main",
        CLOCK
        + "from compass.core import hooks\n"
        + 'hooks.install({"served_main": ("time", "monotonic")})\n'
        + "READ = (time.time(), monotonic())\n",
    )
    ran = runpy.run_module("served_main", run_name="__main__", alter_sys=True)

    assert (ran["time"], ran["monotonic"]) == (time_shim, time_shim.read_monotonic)
    assert ran["READ"] == (LP_NOW, LP_NOW)
    assert "served_main" not in sys.modules


def test_an_unlisted_module_run_as_main_keeps_the_real_clock(modules, run, lp_clock):
    modules(
        "unlisted_main",
        CLOCK
        + "from compass.core import hooks\n"
        + 'hooks.install({"served_main": ("time",)})\n'
        + "READ = time.time()\n",
    )
    ran = runpy.run_module("unlisted_main", run_name="__main__", alter_sys=True)

    assert ran["time"] is time
    assert abs(ran["READ"] - time.time()) < 60


def test_without_a_run_install_changes_nothing(modules, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    modules("unhooked_now", CLOCK)
    module = importlib.import_module("unhooked_now")
    finders = list(sys.meta_path)
    hooks.install({"unhooked_now": ("time", "monotonic")})

    assert (module.time, module.monotonic) == (time, time.monotonic)
    assert sys.meta_path == finders


def test_a_module_imported_after_install_is_hooked_and_an_unlisted_one_is_not(
    modules, run, lp_clock
):
    modules("hooked_late", CLOCK)
    modules("unlisted_late", CLOCK)
    hooks.install({"hooked_late": ("monotonic",)})
    listed = importlib.import_module("hooked_late")
    unlisted = importlib.import_module("unlisted_late")

    assert listed.monotonic() == LP_NOW
    assert listed.time is time
    assert (unlisted.time, unlisted.monotonic) == (time, time.monotonic)
    assert unlisted.monotonic() != LP_NOW


def test_zmq_and_the_loop_factory_are_rebound(modules, run):
    modules(
        "hooked_io",
        "import zmq\nfrom asyncio import SelectorEventLoop, new_event_loop\n",
    )
    hooks.install({"hooked_io": ("zmq", "new_event_loop", "SelectorEventLoop")})
    module = importlib.import_module("hooked_io")

    assert module.zmq is zmq_shim
    assert module.new_event_loop is module.SelectorEventLoop is CompassEventLoop
    assert (zmq_shim.Context, zmq_shim.Poller) == (zmq.Context, zmq.Poller)


def test_installing_twice_keeps_the_hooks(modules, run):
    modules("hooked_twice", CLOCK + "import zmq\n")
    names = ("time", "monotonic", "zmq")
    hooks.install({"hooked_twice": names})
    module = importlib.import_module("hooked_twice")
    hooks.install({"hooked_twice": names})

    assert (module.time, module.monotonic, module.zmq) == (
        time_shim,
        time_shim.read_monotonic,
        zmq_shim,
    )


def test_installing_twice_before_the_import_hooks_both_calls_names(modules, run):
    modules("hooked_before", CLOCK + "import zmq\n")
    hooks.install({"hooked_before": ("time", "monotonic")})
    hooks.install({"hooked_before": ("monotonic", "zmq")})
    module = importlib.import_module("hooked_before")

    assert (module.time, module.monotonic, module.zmq) == (
        time_shim,
        time_shim.read_monotonic,
        zmq_shim,
    )
    assert module.perf_counter is time.perf_counter


@pytest.mark.parametrize("name", ["x", "absent"])
def test_a_listed_name_install_cannot_hook_refuses(modules, run, name):
    modules("hooked_other", "x = 1\n")
    hooks.install({"hooked_other": (name,)})

    with pytest.raises(ValueError, match=f"hooked_other.{name} binds"):
        importlib.import_module("hooked_other")


def test_sys_modules_time_is_never_replaced(modules, run, lp_clock):
    held = sys.modules["time"], time.monotonic, time.time, time.perf_counter
    modules("hooked_global", CLOCK)
    hooks.install({"hooked_global": ("time", "monotonic", "perf_counter", "wall")})
    importlib.import_module("hooked_global")

    assert (sys.modules["time"], time.monotonic, time.time, time.perf_counter) == held
    assert time.monotonic() != LP_NOW


def test_the_hooks_and_shims_load_no_atom_module():
    script = textwrap.dedent("""
        import sys

        import compass.core.hooks, compass.core.time_shim, compass.core.zmq_shim

        compass.core.hooks._hooks()
        print(sorted(name for name in sys.modules if name.partition(".")[0] == "atom"))
        """)
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "[]"
