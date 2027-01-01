# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The frontend's event loop calls the engine under simulation only through
the parts its adapter registers (`compass_loop.register`): all of them at
once, a part nobody registered stopping the loop by name, and the loop
running with ATOM's engine modules out of reach."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from compass.core import loop as compass_loop
from compass.engines.atom import loop as atom_loop

ROOT = Path(__file__).resolve().parents[3]


def test_a_part_nobody_registered_stops_the_loop_by_name(monkeypatch):
    monkeypatch.setattr(compass_loop, "_parts", {})
    with pytest.raises(LookupError, match="part 'intake_terms' is not registered"):
        compass_loop.HttpChannel(None, None)


@pytest.mark.parametrize("names", [compass_loop.PARTS[1:], (*compass_loop.PARTS, "x")])
def test_the_parts_are_registered_all_at_once_and_no_other(monkeypatch, names):
    monkeypatch.setattr(compass_loop, "_parts", {})
    with pytest.raises(ValueError, match="the event loop calls the parts"):
        compass_loop.register(**dict.fromkeys(names, print))
    assert compass_loop._parts == {}


def test_atom_registers_a_part_of_its_own_for_each_the_loop_calls(monkeypatch):
    monkeypatch.setattr(compass_loop, "_parts", {})
    atom_loop.register()
    for name in compass_loop.PARTS:
        assert compass_loop.part(name) is getattr(atom_loop, name)


def test_the_loop_runs_on_registered_parts_with_atom_s_engine_out_of_reach():
    """A frontend's loop and HTTP channel are made in a process where
    importing `compass.engines` or `atom.model_engine` fails: they call the
    parts registered, and nothing else of the engine."""
    script = textwrap.dedent("""
        import math, sys
        from types import SimpleNamespace

        class OutOfReach:
            def find_spec(self, name, path=None, target=None):
                if name.startswith(("compass.engines", "atom.model_engine")):
                    raise ImportError(name)

        sys.meta_path.insert(0, OutOfReach())
        from compass.core import runtime as clock, loop as compass_loop
        from compass.core.clock import ChannelTable, LpId, LpRegistry

        called = []

        def stub(name, value=None):
            return lambda *a: called.append(name) or value

        parts = {n: stub(n) for n in compass_loop.PARTS}
        terms = compass_loop.IntakeTerms(*[None] * 7, knot=False)
        parts["intake_terms"] = stub("intake_terms", terms)
        parts["server_keep_alive"] = stub("server_keep_alive", 5.0)
        compass_loop.register(**parts)
        me = LpId("frontend")
        registry = LpRegistry()
        registry.register(me)
        conn = SimpleNamespace(send=lambda *a: None, recv=lambda: None)
        clock._installed = clock.LPRuntime(me, ChannelTable(registry), conn)
        loop = compass_loop.CompassEventLoop()
        compass_loop.HttpChannel(None, None)
        loop.rt.now = math.inf
        loop.close()
        print(called)
        """)
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), compass_loop.SEND_FLOOR_ENV: "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[-2] == str(
        ["fast_paths", "settle_at_send", "intake_terms", "server_keep_alive"]
    )
