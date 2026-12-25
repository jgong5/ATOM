#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The units the CPU gates deal their test files in, priced by cpu_gate_durations.txt.

  gate_units.py price TABLE FILE...   "<seconds> <unit>..." for each unit of each FILE
  gate_units.py table LOG SHARDS COMPILE_SHARDS
                                      the table's rows from a gate run's --durations=0 log
  pytest -p scripts.compass.gate_units   prints the fixture lines table reads

A unit is a test file, or a node id `<file>::<name>` of one of its top-level
tests. The table splits a tests/compass file whose seconds exceed a quarter of
its share of tests/compass over SHARDS processes, or a tests/compile_only file
over its share of tests/compile_only over COMPILE_SHARDS, into the groups of its
tests that must share a process, when there are two or more and every test the run timed
is one the file binds at its top level. A group holds the tests that share a fixture
instance only the file's tests can request (module or class scope, or a wider
one the file defines) whose setup took at least 0.05 s in the run, the least
the table's one decimal shows, and those whose names start with another's,
since pytest's --deselect matches node-id prefixes. A group's row lists its
units after its seconds. price deals a split file whole again once it binds a
test, by def, class, assignment or from-import, that the table does not name,
and gives a file the table does not list the mean seconds of the listed files of
its suite: tests/compass, tests/compile_only or the rest of tests/.
"""

import ast
import collections
import re
import statistics
import sys
import time

import pytest

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_PRICED = 0.05
_SUITES = ("tests/compass/", "tests/compile_only/")
_SETUPS = []
_USES = []


def _bound(node):
    """The names node's statements bind in its scope, but for `import m`'s: a
    module is no test."""
    for d in ast.iter_child_nodes(node):
        if isinstance(d, _DEFS):
            yield d.name
        elif isinstance(d, ast.ImportFrom):
            yield from (a.asname or a.name for a in d.names)
        elif isinstance(d, ast.Name) and isinstance(d.ctx, ast.Store):
            yield d.id
        else:
            yield from _bound(d)


def _tests(tree):
    """The names a module binds at its top level that pytest may collect as tests."""
    return {n for n in _bound(tree) if n.startswith(("test", "Test"))}


def _suite(path):
    """path's suite of _SUITES, or None for the rest of tests/."""
    return next((s for s in _SUITES if path.startswith(s)), None)


def _unit(nodeid):
    return "::".join(nodeid.split("[")[0].split("::")[:2])


def _own(fixturedef, unit):
    """fixturedef's key when its instance serves only the tests of unit's file."""
    path = unit.split("::")[0]
    if fixturedef.scope in ("module", "class") or (
        fixturedef.scope != "function" and fixturedef.baseid.split("::")[0] == path
    ):
        return f"{fixturedef.baseid}::{fixturedef.argname}"
    return None


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    start = time.perf_counter()
    try:
        return (yield)
    finally:
        unit = _unit(request._pyfuncitem.nodeid)
        if key := _own(fixturedef, unit):
            _SETUPS.append(f"{time.perf_counter() - start:.3f} {unit} {key}")


def pytest_runtest_teardown(item):
    # By now the request also holds what the test fetched with getfixturevalue.
    unit = _unit(item.nodeid)
    defs = item._request._arg2fixturedefs.values()
    keys = {_own(d[-1], unit) for d in defs if d}
    _USES.append(" ".join([unit, *sorted(filter(None, keys))]))


def pytest_terminal_summary(terminalreporter):
    for line in _SETUPS:
        terminalreporter.write_line(f"gate_units: setup {line}")
    for line in _USES:
        terminalreporter.write_line(f"gate_units: uses {line}")


def _groups(path, names, uses, cost):
    """names, a module's tests, as the groups that must run in one process."""
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n

    owner = {}
    for n in sorted(names):
        for key in uses.get(f"{path}::{n}", ()):
            if cost[path, key] >= _PRICED:
                parent[root(n)] = root(owner.setdefault(key, n))
        for m in names:
            if m != n and m.startswith(n):
                parent[root(m)] = root(n)
    groups = collections.defaultdict(list)
    for n in sorted(names):
        groups[root(n)].append(n)
    return list(groups.values())


def _parse(path):
    try:
        with open(path) as f:
            return ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return None


def price(table, *files):
    listed, split = collections.Counter(), collections.defaultdict(list)
    try:
        with open(table) as f:
            rows = [
                r for r in map(str.split, f) if len(r) > 1 and not r[0].startswith("#")
            ]
    except OSError:
        rows = []
    for r in rows:
        path = r[1].split("::")[0]
        listed[path] += float(r[0])
        if "::" in r[1]:
            split[path].append(r)
    suites = collections.defaultdict(list)
    for path, s in listed.items():
        suites[_suite(path)].append(s)
    for path in files:
        groups = split.get(path, [])
        tree = _parse(path) if groups else None
        if tree and _tests(tree) <= {
            u.split("::", 1)[1] for r in groups for u in r[1:]
        }:
            for r in groups:
                print(*r)
        elif path in listed:
            print(listed[path], path)
        else:
            print(statistics.mean(suites[_suite(path)] or [0]), path)


def table(log, shards, compile_shards):
    secs = collections.defaultdict(collections.Counter)
    uses, cost = {}, collections.Counter()
    with open(log, errors="replace") as f:
        for line in f:
            if line.startswith("gate_units: setup "):
                s, unit, key = line.split()[2:]
                k = unit.split("::")[0], key
                cost[k] = max(cost[k], float(s))
            elif line.startswith("gate_units: uses "):
                unit, *keys = line.split()[2:]
                uses.setdefault(unit, set()).update(keys)
            elif m := re.match(
                r"\s*([0-9.]+)s\s+(?:setup|call|teardown)\s+([^\s:]+)::([^\s:\[]+)",
                line,
            ):
                secs[m[2]][m[3]] += float(m[1])
    procs = dict(zip(_SUITES, (int(shards), int(compile_shards))))
    bound = {
        s: sum(sum(c.values()) for p, c in secs.items() if p.startswith(s)) / n
        for s, n in procs.items()
    }
    # gate_targeted.sh can select one file, and then no other fills its processes.
    bound["tests/compass/"] /= 4
    for path, c in sorted(secs.items()):
        suite = _suite(path)
        tree = _parse(path) if suite and sum(c.values()) > bound[suite] else None
        names = _tests(tree) if tree else set()
        groups = []
        if names and c.keys() <= names:
            if missing := {f"{path}::{n}" for n in c} - uses.keys():
                sys.exit(f"gate_units: no fixture line for {min(missing)}")
            groups = _groups(path, names, uses, cost)
        if len(groups) < 2:
            print(f"{sum(c.values()):.1f} {path}")
            continue
        for g in groups:
            print(f"{sum(c[n] for n in g):.1f}", *(f"{path}::{n}" for n in g))


if __name__ == "__main__":
    {"price": price, "table": table}[sys.argv[1]](*sys.argv[2:])
