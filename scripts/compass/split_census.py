#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each top-level definition of the ATOM adapter's tool modules, by the part it
belongs to and where that part lives.

    python3 scripts/compass/split_census.py [--root TREE] [MODULE ...]

A tool module is one under a subpackage of `compass/engines/atom/` that
`compass/tools/` also has (`drive`, `parity`, ...); every other module of the
adapter is fixed in it. MODULE limits the print to the tool modules under it,
as `drive` or `drive/gpu`. The census is computed from the tree it runs on
(`--root`, by default this script's own tree), read with `ast` alone.

A definition is a top-level function, class or name assignment. It is
ATOM-bound when it imports `atom` (the four `atom.utils` clock shims aside),
reads a name bound from `atom` or from a fixed adapter module, or reads an
ATOM-bound definition. A read is a bare name, or an attribute chain off an
imported module; an import a module only re-exports is followed.

Its readers are the package's code that reads it: a definition, a module's
other top-level code, a module's ``if __name__ == "__main__":`` block (on the
ATOM side when it reads anything ATOM-bound), and the CLI, whose `importlib`
dispatch reads the `main` of each module `COMMANDS` names. Tests and scripts are
not readers.

Each tool module's definitions fall in three parts:

- ``stay``, in its module: an ATOM-bound one, and one free of ATOM whose readers,
  at least one, are all on the ATOM side (an ATOM-bound definition, a fixed
  adapter module, another staying one, or top-level code of a module that keeps
  a part here). A module keeping name assignments alone sends them below.
- ``below``, under the adapter: a leaving one the ATOM side or the core, cost or
  pricing layers read, or one such a definition reads. `BELOW` names its home.
- ``tools``: every other one, to the same path under `compass/tools/`.

It prints each module's line, then one line per definition: its part, its
lines, its names and its home.
"""

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

#: The `atom` modules that are the core layer's clock shims.
SHIMS = ("clock", "compass_loop", "time_shim", "zmq_shim")
ADAPTER = "compass.engines.atom"
LOW = ("compass.core", "compass.cost", "compass.pricing")
RECORDS = "compass/cost/records.py"
NODE = "compass/cost/node.py"
#: The home of each tool module's definitions that leave below the adapter; a
#: ``module:name`` entry places that one definition.
BELOW = {
    "advice/check": RECORDS,
    "advice/check:Command": NODE,
    "advice/check:START_S": NODE,
    "advice/check:launched": NODE,
    "advice/size_inputs": "compass/cost/refusal.py",
    "bench/measure": RECORDS,
    "bench/ops": "compass/pricing/op/exchange.py",
    "bench/ops:_child": NODE,
    "drive/aiter_jit": NODE,
    "drive/aiter_jit:builds_since": "compass/pricing/step/step_labels.py",
    "drive/bundle": RECORDS,
    "drive/clock_pair": RECORDS,
    "drive/gpu": NODE,
    "drive/identity": NODE,
    "drive/jit_cache": NODE,
    "drive/lacking": RECORDS,
    "drive/reuse": "compass/pricing/step/accuracy.py",
    "drive/serve": NODE,
    "drive/serve:RUN_FILE": RECORDS,
    "drive/serve:RUN_JSON": RECORDS,
    "parity/__init__": RECORDS,
    "parity/blocked": NODE,
    "parity/client_run": RECORDS,
    "report/extrapolation": "compass/cost/extrapolation.py",
    "report/split": RECORDS,
}


def is_atom(name):
    if name != "atom" and not name.startswith("atom."):
        return False
    shim = any(name.startswith(f"atom.utils.{s}") for s in SHIMS)
    return not shim and not name.startswith("atom.compass")


class Module:
    def __init__(self, name, path):
        self.name, self.path = name, path
        self.package = path.name == "__init__.py"
        self.tree = ast.parse(path.read_text())
        self.items = []  # (names, node, lines)
        self.defs = {}  # name -> item index
        self.rebound = []  # (item index, index of its name's earlier binding)
        self.code = []  # other top-level statements
        self.main = None
        imports = []
        for node in self.tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(node)
            elif isinstance(node, ast.If) and _is_main(node.test):
                self.main = node
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                self._item([node.name], node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                names = [
                    n.id
                    for t in targets
                    for n in ast.walk(t)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                ]
                self._item(names, node) if names else self.code.append(node)
            else:
                if isinstance(node, (ast.Try, ast.If)):
                    imports += [
                        s
                        for s in ast.walk(node)
                        if isinstance(s, (ast.Import, ast.ImportFrom))
                    ]
                self.code.append(node)
        self.binds = self.bindings(imports)

    def _item(self, names, node):
        first = min(
            [node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]
        )
        for name in names:
            if name in self.defs:
                self.rebound.append((len(self.items), self.defs[name]))
            self.defs[name] = len(self.items)
        self.items.append((names, node, node.end_lineno - first + 1))

    def absolute(self, node):
        if not node.level:
            return node.module
        parts = self.name.split(".")[
            : len(self.name.split(".")) - node.level + self.package
        ]
        return ".".join(parts + ([node.module] if node.module else []))

    def bindings(self, imports):
        """Each name the imports bind: ("mod", module) or ("attr", module, name)."""
        out = {}
        for node in imports:
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        out[a.asname] = ("mod", a.name)
                    else:
                        out[a.name.split(".")[0]] = ("mod", a.name.split(".")[0])
            else:
                source = self.absolute(node)
                for a in node.names:
                    out[a.asname or a.name] = ("attr", source, a.name)
        return out


def _is_main(test):
    return isinstance(test, ast.Compare) and any(
        isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(test)
    )


def _chain(node):
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return [node.id, *names[::-1]] if isinstance(node, ast.Name) else None


class Census:
    def __init__(self, root):
        self.root = root
        self.mods = {}
        for path in sorted((root / "compass").rglob("*.py")):
            name = ".".join(path.relative_to(root).with_suffix("").parts)
            name = name.removesuffix(".__init__")
            self.mods[name] = Module(name, path)
        tools = {p.name for p in (root / "compass/tools").iterdir() if p.is_dir()}
        self.tool = {
            m
            for m in self.mods
            if m.startswith(ADAPTER + ".") and m.split(".")[3] in tools
        }
        self.reads = {}  # (module, index) -> (direct, {(module, index)})
        for m, mod in self.mods.items():
            for i, (_, node, _) in enumerate(mod.items):
                self.reads[m, i] = self._reads(m, node, own=i)
            # Code between two bindings of a name reads the earlier, and a read
            # resolves to the later: the later reads the earlier, so both go together.
            for later, earlier in mod.rebound:
                self.reads[m, later][1].add((m, earlier))
        self.readers = defaultdict(set)
        self.mains = {}  # module -> (direct, deps) of its __main__ block
        for key, (_, deps) in self.reads.items():
            for d in deps:
                self.readers[d].add(key)
        for m, mod in self.mods.items():
            for node in mod.code:
                for d in self._reads(m, node)[1]:
                    self.readers[d].add((m, "code"))
            if mod.main:
                direct, deps = self._reads(m, mod.main)
                self.mains[m] = (direct, deps)
                for d in deps:
                    self.readers[d].add((m, "main"))
        for m in self._commands():
            if m in self.mods and "main" in self.mods[m].defs:
                self.readers[m, self.mods[m].defs["main"]].add(("cli", "dispatch"))
        self._classify()

    def _commands(self):
        """The modules the CLI's `COMMANDS` names, by their names in `compass`."""
        alias = {}
        moved = self.root / "atom/compass/moved.py"
        if moved.exists():
            for node in ast.parse(moved.read_text()).body:
                if isinstance(node, ast.Assign) and node.targets[0].id == "MOVED":
                    alias = ast.literal_eval(node.value)
        cli = self.mods.get("compass.tools.cli")
        for node in cli.tree.body if cli else ():
            if (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "COMMANDS"
            ):
                for value in ast.literal_eval(node.value).values():
                    yield alias.get(value[0], value[0]).removesuffix(".__main__")

    def fixed(self, m):
        return (m == ADAPTER or m.startswith(ADAPTER + ".")) and m not in self.tool

    def _resolve(self, m, names, local):
        """Where a read of the chain `names` in module `m` lands: ("atom",),
        ("fixed",), ("def", module, index), or None."""
        b = local.get(names[0]) or self.mods[m].binds.get(names[0])
        if b is None:
            index = self.mods[m].defs.get(names[0])
            return None if index is None else ("def", m, index)
        mod, rest = (b[1], names[1:]) if b[0] == "mod" else (b[1], [b[2], *names[1:]])
        seen = set()
        while True:
            if mod.split(".")[0] == "atom":
                return ("atom",) if is_atom(".".join([mod, *rest])) else None
            if mod not in self.mods:
                return None
            # A tool module under the adapter package is not the package.
            if rest and f"{mod}.{rest[0]}" in self.mods:
                mod, rest = f"{mod}.{rest[0]}", rest[1:]
                continue
            if self.fixed(mod):
                return ("fixed",)
            if not rest:
                return None
            target = self.mods[mod]
            if rest[0] in target.defs:
                return ("def", mod, target.defs[rest[0]])
            b = target.binds.get(rest[0])
            if b is None or (mod, rest[0]) in seen:
                return None
            seen.add((mod, rest[0]))
            mod, rest = (b[1], rest[1:]) if b[0] == "mod" else (b[1], [b[2], *rest[1:]])

    def _reads(self, m, node, own=None):
        """(whether `node` reads ATOM directly, the definitions it reads)."""
        imports = [
            s for s in ast.walk(node) if isinstance(s, (ast.Import, ast.ImportFrom))
        ]
        local = self.mods[m].bindings(imports)
        direct = any(
            (
                is_atom(a.name)
                if isinstance(s, ast.Import)
                else is_atom(f"{self.mods[m].absolute(s)}.{a.name}")
            )
            for s in imports
            for a in s.names
        )
        # Names a function binds itself shadow the module's.
        stored = {
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
        } | {
            a.arg
            for n in ast.walk(node)
            if isinstance(n, ast.arguments)
            for a in ast.walk(n)
            if isinstance(a, ast.arg)
        }
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stored = set()
        deps, inner = set(), set()
        for s in ast.walk(node):
            if id(s) in inner:
                continue
            if isinstance(s, ast.Attribute):
                names = _chain(s)
                v = s.value
                while isinstance(v, ast.Attribute):
                    inner.add(id(v))
                    v = v.value
                inner.add(id(v))
            elif isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load):
                names = [s.id]
            else:
                continue
            if not names or names[0] in stored and names[0] not in local:
                continue
            hit = self._resolve(m, names, local)
            if hit and hit[0] in ("atom", "fixed"):
                direct = True
            elif hit and hit[1:] != (m, own):
                deps.add(hit[1:])
        return direct, deps

    def _classify(self):
        keys = [k for k in self.reads if k[0] in self.tool]
        self.bound = {k for k in keys if self.reads[k][0]}
        grew = True
        while grew:
            grew = False
            for k in keys:
                if k not in self.bound and self.reads[k][1] & self.bound:
                    self.bound.add(k)
                    grew = True
        free = [k for k in keys if k not in self.bound]
        self.stay = {k for k in free if self.readers[k]}
        while True:
            keep = set(self.bound) | self.stay
            parts = {m for m, _ in keep}
            # A module keeping name assignments alone sends them below.
            parts = {
                m
                for m in parts
                if any(
                    not isinstance(
                        self.mods[m].items[i][1], (ast.Assign, ast.AnnAssign)
                    )
                    for mm, i in keep
                    if mm == m
                )
                or any((m, i) in self.bound for i in range(len(self.mods[m].items)))
            }
            left = {
                k
                for k in self.stay
                if k[0] not in parts
                or any(self._side(r, parts) != "atom" for r in self.readers[k])
            }
            if not left:
                break
            self.stay -= left
        self.parts = parts
        leaving = [k for k in free if k not in self.stay]
        self.below = {
            k
            for k in leaving
            if any(self._side(r, parts) in ("atom", "low") for r in self.readers[k])
        }
        grew = True
        while grew:
            grew = False
            for k in leaving:
                if k not in self.below and self.readers[k] & self.below:
                    self.below.add(k)
                    grew = True

    def _side(self, reader, parts):
        m, what = reader
        if m == "cli":
            return "tools"
        if m.startswith(LOW):
            return "low"
        if self.fixed(m):
            return "atom"
        if m not in self.tool:
            return "tools"
        if what == "code":
            return "atom" if m in parts else "tools"
        if what == "main":
            direct, deps = self.mains[m]
            return "atom" if direct or deps & self.bound else "tools"
        return "atom" if reader in self.bound or reader in self.stay else "tools"

    def rows(self, m):
        rel = self.mods[m].path.relative_to(self.root / "compass/engines/atom")
        key = rel.with_suffix("").as_posix()
        for i, (names, _, lines) in enumerate(self.mods[m].items):
            if (m, i) in self.bound or (m, i) in self.stay:
                part, home = "stay", self.mods[m].path.relative_to(self.root).as_posix()
            elif (m, i) in self.below:
                part = "below"
                named = [BELOW[f"{key}:{n}"] for n in names if f"{key}:{n}" in BELOW]
                home = named[0] if named else BELOW.get(key, "no home named")
            else:
                part, home = "tools", f"compass/tools/{rel.as_posix()}"
            yield part, lines, names, home


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument(
        "module", nargs="*", help="limit the print to the tool modules under it"
    )
    args = p.parse_args(argv)
    census = Census(args.root)
    prefixes = [f"{ADAPTER}.{m.replace('/', '.')}" for m in args.module]
    totals = defaultdict(int)
    for m in sorted(census.tool):
        if prefixes and not any(m == q or m.startswith(q + ".") for q in prefixes):
            continue
        rows = list(census.rows(m))
        sums = defaultdict(int)
        for part, lines, _, _ in rows:
            sums[part] += lines
            totals[part] += lines
        rel = census.mods[m].path.relative_to(args.root / "compass/engines/atom")
        print(
            f"{rel.as_posix()}: "
            + ", ".join(f"{p} {sums[p]}" for p in ("stay", "below", "tools"))
        )
        for part, lines, names, home in rows:
            print(f"  {part:5} {lines:4} {','.join(names)} {home}")
    print("total: " + ", ".join(f"{p} {totals[p]}" for p in ("stay", "below", "tools")))


if __name__ == "__main__":
    sys.exit(main())
