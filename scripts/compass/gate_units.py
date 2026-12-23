#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The units the CPU gates deal their test files in, priced by cpu_gate_durations.txt.

  gate_units.py price TABLE FILE...   "<seconds> <unit>..." for each unit of each FILE
  gate_units.py table LOG SHARDS COMPILE_SHARDS
                                      the table's rows from a gate run's --durations=0 log

A unit is a test file, or a node id `<file>::<name>` of one of its top-level
tests. The table splits a tests/compass file whose seconds exceed its share of
tests/compass over SHARDS processes, or a tests/compile_only file over its share
of tests/compile_only over COMPILE_SHARDS, into the groups of its tests that
must share a process, when there are two or more and every test the run timed
is one the file defines at its top level. A group holds the tests that request a
fixture of wider than function scope the file defines, and those whose names
start with another's, since pytest's --deselect matches node-id prefixes. A
group's row lists its units after its seconds. price deals a split file whole
again once it defines a test the table does not name.
"""

import ast
import collections
import re
import sys

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _tests(tree):
    """The names of a module's top-level tests, as pytest collects them."""
    return {
        d.name
        for d in tree.body
        if isinstance(d, _DEFS)
        and d.name.startswith("Test" if isinstance(d, ast.ClassDef) else "test")
    }


def _wide(d):
    """Whether the fixture d is defined with a scope wider than function, autouse or not."""
    for dec in d.decorator_list:
        call = dec if isinstance(dec, ast.Call) else None
        if ast.unparse(call.func if call else dec) in ("fixture", "pytest.fixture"):
            kw = {k.arg: k.value for k in call.keywords} if call else {}
            scope = kw.get("scope")
            auto = (
                isinstance(kw.get("autouse"), ast.Constant)
                and kw["autouse"].value is True
            )
            return (
                scope is not None
                and not (isinstance(scope, ast.Constant) and scope.value == "function"),
                auto,
            )
    return None


def _requests(d):
    """The fixture names a function, or a class's methods, take as arguments."""
    fns = (
        [f for f in d.body if isinstance(f, _DEFS[:2])]
        if isinstance(d, ast.ClassDef)
        else [d]
    )
    return {a.arg for f in fns for a in f.args.args + f.args.kwonlyargs}


# shortcut: a fixture from conftest.py or another module, or one named only by a
# usefixtures mark, groups nothing; read pytest's fixture graph once such a
# fixture's cost is split across processes.
def _groups(tree, names):
    """names, a module's tests, as the groups that must run in one process."""
    defs = {d.name: d for d in tree.body if isinstance(d, _DEFS)}
    fixtures = {
        n: w
        for n, d in defs.items()
        if not isinstance(d, ast.ClassDef) and (w := _wide(d))
    }
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n

    autouse = {f for f, (_, auto) in fixtures.items() if auto}
    owner = {}
    for n in sorted(names):
        todo, seen = list(_requests(defs[n]) | autouse), set()
        while todo:
            f = todo.pop()
            if f in fixtures and f not in seen:
                seen.add(f)
                todo += _requests(defs[f])
        for f in seen:
            if fixtures[f][0]:
                parent[root(n)] = root(owner.setdefault(f, n))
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
    whole, split = {}, collections.defaultdict(list)
    try:
        with open(table) as f:
            rows = [
                r for r in map(str.split, f) if len(r) > 1 and not r[0].startswith("#")
            ]
    except OSError:
        rows = []
    for r in rows:
        if "::" in r[1]:
            split[r[1].split("::")[0]].append(r)
        else:
            whole[r[1]] = r[0]
    for path in files:
        groups = split.get(path, [])
        tree = _parse(path) if groups else None
        if tree and _tests(tree) <= {
            u.split("::", 1)[1] for r in groups for u in r[1:]
        }:
            for r in groups:
                print(*r)
        else:
            print(whole.get(path, sum(float(r[0]) for r in groups)), path)


def table(log, shards, compile_shards):
    secs = collections.defaultdict(collections.Counter)
    with open(log, errors="replace") as f:
        for line in f:
            m = re.match(
                r"\s*([0-9.]+)s\s+(?:setup|call|teardown)\s+([^\s:]+)::([^\s:\[]+)",
                line,
            )
            if m:
                secs[m[2]][m[3]] += float(m[1])
    procs = {"tests/compass/": int(shards), "tests/compile_only/": int(compile_shards)}
    share = {
        s: sum(sum(c.values()) for p, c in secs.items() if p.startswith(s)) / n
        for s, n in procs.items()
    }
    for path, c in sorted(secs.items()):
        suite = next((s for s in procs if path.startswith(s)), None)
        tree = _parse(path) if suite and sum(c.values()) > share[suite] else None
        names = _tests(tree) if tree else set()
        groups = _groups(tree, names) if names and c.keys() <= names else []
        if len(groups) < 2:
            print(f"{sum(c.values()):.1f} {path}")
            continue
        for g in groups:
            print(f"{sum(c[n] for n in g):.1f}", *(f"{path}::{n}" for n in g))


if __name__ == "__main__":
    {"price": price, "table": table}[sys.argv[1]](*sys.argv[2:])
