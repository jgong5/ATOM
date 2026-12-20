#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rename fields of `compass.cost.shape.BatchView`, leaving no alias.

    python3 scripts/compass/rename_batchview.py OLD=NEW [OLD=NEW ...]

Run from any directory of a tree. Each OLD must be a field of `BatchView` and
each NEW must not be. In every Python file under `compass/` and
`tests/compass/` and in `scripts/compass/*.py` it renames

1. the field's definition in `BatchView`, its name in backticks in the
   class's docstring, and the string naming it in `object.__setattr__(self,
   "OLD", ...)` in the class's methods;
2. every attribute use, `view.OLD`;
3. every keyword `OLD=...` in a call of `BatchView`, of `dataclasses.replace`
   or of a module-level function of those files, called by its name, that
   hands its keywords on to one of these: its `**kwargs` as `**kwargs`, or its
   parameter OLD as `OLD=OLD`; such a parameter that a call passes by keyword
   is renamed with its uses;
4. every string `"OLD"` in a comparison with `fields(BatchView)`, which
   names the fields;
5. every `BatchView.OLD` in a string or comment.

A string key and a keyword of any other call stay: a step record keeps its
`"OLD"`, `dict(line, OLD=...)` too. So does any other local name and other
prose. Code that hands a record's keys to `BatchView` as its keywords by name
(`**{k: line[k] for k in ...}`) breaks; write those keywords out first.
Each rewritten file `black` left alone before is formatted with `black` from
`PATH` (the MoE row rename was made with black 26.5.1). It prints each
rewritten file with the number of names it renamed there.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHAPE = ROOT / "compass" / "cost" / "shape.py"


def batch_view(tree: ast.Module) -> ast.ClassDef:
    return next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchView"
    )


def fields_of(tree: ast.Module) -> dict[str, ast.Name]:
    """`BatchView`'s fields, each by the name node of its definition."""
    return {
        s.target.id: s.target
        for s in batch_view(tree).body
        if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
    }


#: The calls whose keywords are `BatchView`'s fields, by the name they call.
VIEWS = {"BatchView", "replace", "dataclasses.replace"}


def callee(call: ast.Call) -> str | None:
    """The name a call calls by, `f` of `f(...)` and `x.f` of `x.f(...)`."""
    f = call.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f"{f.value.id}.{f.attr}"
    return f.id if isinstance(f, ast.Name) else None


def functions(tree: ast.Module):
    """The module's own functions, none of a class or of another function."""
    return [
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def passed(function, takers: set[str], renames: dict[str, str]) -> set[str]:
    """The parameters of `function` it hands on to a call of `takers` as their
    own keywords: its `**kwargs` as `**kwargs`, an OLD parameter as `OLD=OLD`."""
    a = function.args
    params = {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
    out = set()
    for call in ast.walk(function):
        if isinstance(call, ast.Call) and callee(call) in takers:
            for k in call.keywords:
                name = k.value.id if isinstance(k.value, ast.Name) else None
                splat = k.arg is None and a.kwarg and name == a.kwarg.arg
                if splat or (k.arg in renames and name == k.arg and name in params):
                    out.add(name)
    return out


def takers_of(trees, renames: dict[str, str]) -> set[str]:
    """`VIEWS` and the name of each function of the trees that hands its
    keywords on to one of them."""
    takers = set(VIEWS)
    while True:
        more = {
            f.name
            for tree in trees
            for f in functions(tree)
            if f.name not in takers and passed(f, takers, renames)
        }
        if not more:
            return takers
        takers |= more


def operands(compare: ast.Compare) -> list[ast.expr]:
    return [compare.left, *compare.comparators]


def names_fields(node: ast.expr) -> bool:
    """Whether `node` reads `fields(BatchView)`, the fields' names among them."""
    return any(
        isinstance(n, ast.Call)
        and callee(n) in ("fields", "dataclasses.fields")
        and [ast.unparse(a) for a in n.args] == ["BatchView"]
        for n in ast.walk(node)
    )


def keyed_of(trees, renames: dict[str, str]) -> set[tuple[str, str]]:
    """(name called, OLD) of each call of the trees that passes OLD by keyword."""
    return {
        (callee(n), k.arg)
        for tree in trees
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        for k in n.keywords
        if k.arg in renames
    }


def spots(tree, lines, renames, takers, keyed, shape):
    """(line, byte column, old name) of each name the source renames."""
    olds = b"|".join(re.escape(o.encode()) for o in renames)
    qualified = re.compile(rb"\bBatchView\.(" + olds + rb")\b")
    for row, line in enumerate(lines, 1):
        for m in qualified.finditer(line):
            yield row, m.start(1), m[1].decode()
    if shape:
        doc = batch_view(tree).body[0]
        ticked = re.compile(rb"`(" + olds + rb")`")
        for row in range(doc.lineno, doc.end_lineno + 1):
            for m in ticked.finditer(lines[row - 1]):
                yield row, m.start(1), m[1].decode()
        for name, node in fields_of(tree).items():
            if name in renames:
                yield node.lineno, node.col_offset, name
        for n in ast.walk(batch_view(tree)):
            if isinstance(n, ast.Call) and callee(n) == "object.__setattr__":
                s = n.args[1]
                if isinstance(s, ast.Constant) and s.value in renames:
                    yield s.lineno, s.col_offset + 1, s.value
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in renames:
            yield node.end_lineno, node.end_col_offset - len(node.attr), node.attr
        elif isinstance(node, ast.Call) and callee(node) in takers:
            for k in node.keywords:
                if k.arg in renames:
                    yield k.lineno, k.col_offset, k.arg
        elif isinstance(node, ast.Compare) and any(map(names_fields, operands(node))):
            for side in operands(node):
                for n in ast.walk(side):
                    if isinstance(n, ast.Constant) and n.value in renames:
                        yield n.lineno, n.col_offset + 1, n.value
    for f in functions(tree):
        # A parameter no call names keeps its name: pytest's parametrize may.
        for old in passed(f, takers, renames) & {o for n, o in keyed if n == f.name}:
            p = next(p for p in ast.walk(f.args) if getattr(p, "arg", None) == old)
            yield p.lineno, p.col_offset, old
            for n in ast.walk(f):
                if isinstance(n, ast.Name) and n.id == old:
                    yield n.lineno, n.col_offset, old


def rename(source, tree, renames, takers, keyed, shape) -> tuple[bytes, int]:
    """`source` with its uses of `renames`' old names renamed, and how many."""
    lines = source.splitlines(keepends=True)
    found = sorted(set(spots(tree, lines, renames, takers, keyed, shape)), reverse=True)
    for row, col, old in found:
        line = lines[row - 1]
        if line[col : col + len(old)] != old.encode():
            raise SystemExit(f"line {row}: no {old!r} at byte {col}")
        lines[row - 1] = line[:col] + renames[old].encode() + line[col + len(old) :]
    return b"".join(lines), len(found)


def files():
    yield from sorted((ROOT / "compass").rglob("*.py"))
    # Only Compass's tests read views; ATOM's own keep model names (Kimi's `kda`).
    yield from sorted((ROOT / "tests" / "compass").rglob("*.py"))
    yield from sorted((ROOT / "scripts" / "compass").glob("*.py"))


def formatted(path: Path) -> bool:
    check = ["black", "--check", "--quiet", str(path)]
    return subprocess.run(check, check=False).returncode == 0


def main(argv: list[str]) -> None:
    if not argv or not all(a.count("=") == 1 for a in argv):
        raise SystemExit(__doc__)
    renames = dict(a.split("=") for a in argv)
    have = fields_of(ast.parse(SHAPE.read_bytes()))
    for old, new in renames.items():
        if old not in have or new in have or not new.isidentifier():
            raise SystemExit(
                f"{old}={new}: {old} must be a field of BatchView, {new} a new name"
            )
    sources = {path: path.read_bytes() for path in files()}
    trees = {path: ast.parse(source) for path, source in sources.items()}
    takers = takers_of(trees.values(), renames)
    keyed = keyed_of(trees.values(), renames)
    for path, source in sources.items():
        try:
            text, count = rename(
                source, trees[path], renames, takers, keyed, path == SHAPE
            )
        except SystemExit as e:
            raise SystemExit(f"{path.relative_to(ROOT)}: {e}") from None
        if text == source:
            continue
        clean = formatted(path)
        path.write_bytes(text)
        if clean:
            subprocess.run(["black", "--quiet", str(path)], check=True)
        print(f"{path.relative_to(ROOT)}\t{count}")


if __name__ == "__main__":
    main(sys.argv[1:])
