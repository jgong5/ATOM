# SPDX-License-Identifier: MIT
"""atom_digest of an atom/ package dir and the COMPASS_ONLY files beside it (../compass/core/runtime.py),
replicating compass.engines.atom.run.atom_digest without importing atom.
Usage: python3 digest.py ATOM_PKG_DIR RUN_INIT_PY   (RUN_INIT_PY: the compass run/__init__.py whose COMPASS_ONLY to use)
"""

import ast
import hashlib
import sys
from pathlib import Path

root, init = Path(sys.argv[1]), Path(sys.argv[2])
tree = ast.parse(init.read_text())
ns = {}
for node in tree.body:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if getattr(tgt, "id", None) == "COMPASS_ONLY":
            ns["COMPASS_ONLY"] = eval(compile(ast.Expression(node.value), "x", "eval"))
CO = ns["COMPASS_ONLY"]


def text(path, rel):
    if rel == Path("_version.py"):
        return None
    skip = next((v for k, v in CO.items() if rel.is_relative_to(k)), ())
    if skip is None:
        return None
    lines = path.read_bytes().splitlines(keepends=True)
    t = ast.parse(b"".join(lines)) if skip else None
    doc = t.body[0] if t and ast.get_docstring(t) is not None else None
    body = t.body if t else []
    for prev, node in reversed(list(zip([None, *body], body))):
        named = (node, *getattr(node, "targets", ()))
        names = {getattr(n, "name", getattr(n, "id", None)) for n in named}
        if node is doc or names & skip:
            del lines[prev.end_lineno if prev else 0 : node.end_lineno]
    return b"".join(lines)


d = hashlib.sha256()
inside = [p.relative_to(root) for p in sorted(root.rglob("*.py"))]
for r in [*inside, *(Path(k) for k in CO if k.startswith("../"))]:
    p = root / r
    if p.is_file() and (b := text(p, r)) is not None:
        d.update(f"{r}\0".encode() + b)
print(d.hexdigest())
