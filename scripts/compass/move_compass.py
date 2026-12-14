#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Move `atom/compass` into the layered top-level `compass` package.

    python3 scripts/compass/move_compass.py

Run once, from the root of a clean git tree that still has `atom/compass`. It

1. derives the move table from the tree: each file of `atom/compass` but
   `design/` and `.gitignore` gets its layer's path under `compass/`;
2. moves every file with `git mv`, and adds an `__init__.py` holding only the
   license header to each new package directory that lacks one;
3. rewrites, inside the moved package only, every import of a moved module to
   its new name, and keeps each module's logger name;
4. rewrites every repository path naming a moved file or directory, in every
   tracked text file but the design documents, `STAND_INS` and this script,
   by the same table: a path string (`atom/compass/run/__init__.py`), a path
   joined from literals (`"atom" / "compass" / "devices"`), and a path
   anchored on a module's own file (`Path(__file__).parents[3] / "scripts"`),
   re-anchored on the file's new place;
5. sorts the imports of each rewritten Python file with `ruff` and formats
   with `black` each one `black` left alone before, both from `PATH` (the
   move was made with ruff 0.16.7 and black 26.5.1);
6. writes the table the `atom.compass` alias reads, `atom/compass/moved.py`.

It prints the table's tool modules that went to the ATOM adapter. Tests,
scripts and the ATOM runtime keep their `atom.compass` imports: the alias
resolves them.
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import PurePosixPath as P

OLD = "atom/compass"
NEW = "compass"
KEEP = {f"{OLD}/.gitignore"}  # it names the design documents' renders
#: Tests that lay out a stand-in tree at the old paths, for the scripts they run
#: to import by the old names: their paths stay.
STAND_INS = {
    f"tests/compass/{name}.py"
    for name in (
        *("test_calib_capture", "test_calibrate", "test_calibrate_bundle"),
        "test_gate_gpu_driver_run",
        *("test_pair_calibrate", "test_pair_fit", "test_regen_gpu_gate_baseline"),
        "test_smoke_cell",
    )
}
HEADER = (
    "# SPDX-License-Identifier: MIT\n"
    "# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.\n"
    "# Copyright (c) 2026 ATOM Project Contributors\n"
)
#: `atom` modules that become the core layer's; importing them does not tie a
#: tool module to ATOM.
CORE_ATOM = {
    "atom.utils.clock",
    "atom.utils.compass_loop",
    "atom.utils.time_shim",
    "atom.utils.zmq_shim",
}
TOOL_PACKAGES = ("advice", "bench", "detect", "drive", "parity", "report", "validate")
ADAPTER = "engines/atom"
COST = ("base", "cost", "shape", "provenance", "resolver", "geometry", "work", "hull")
STEP = (
    *("step_stub", "step_linear", "step_linear_fit", "step_linear_plan"),
    *("step_grid", "step_grid_fit", "step_grid_plan", "step_grid_residual"),
    *("step_labels", "accuracy", "copy_contention"),
)
#: Files under `atom/compass` and their homes under `compass/`, by prefix; the
#: tool modules are placed by `place_tools`. A file no rule names stops the move.
RULES = [
    ("clock/", "core/clock/"),
    ("clock_transport/", "core/clock_transport/"),
    ("carriers.py", "core/carriers.py"),
    ("switches.py", "core/switches.py"),
    *((f"backends/{m}.py", f"cost/{m}.py") for m in (*COST, "json_file")),
    *((f"{d}/", f"cost/{d}/") for d in ("spec", "memory", "artifacts")),
    *((f"{d}/", f"cost/{d}/") for d in ("devices", "networks")),
    ("fit/device.py", "cost/spec/fit_device.py"),
    ("backends/step_roofline.py", "pricing/roofline/step_roofline.py"),
    *((f"backends/{m}.py", f"pricing/step/{m}.py") for m in STEP),
    ("fit/ops.py", "pricing/op/fit/ops.py"),
    ("fit/", "pricing/step/fit/"),
    ("calib/", "pricing/step/calib/"),
    ("ingress.py", "pricing/step/ingress.py"),
    *((f"backends/{m}.py", f"pricing/op/{m}.py") for m in ("op_graph", "op_work")),
    ("backends/flydsl_signature.py", "pricing/op/flydsl_signature.py"),
    ("ir/", "pricing/op/ir/"),
    *(
        (f"capture/{m}.py", f"{ADAPTER}/capture/{m}.py")
        for m in ("driverless", "forward")
    ),
    ("capture/", "pricing/op/capture/"),
    ("backends/__init__.py", "pricing/__init__.py"),
    *((f"backends/{m}.py", f"{ADAPTER}/{m}.py") for m in ("launch_features", "mono")),
    *((f"{d}/", f"{ADAPTER}/{d}/") for d in ("run", "runner", "kv", "admit_params")),
    ("cli.py", "tools/cli.py"),
    ("__init__.py", "__init__.py"),
]
#: Modules anchored on the package directory itself for what sat beside them
#: there, and where that went: `spec/layers.py` reads `devices/` and
#: `networks/`, which moved with it into `cost/`. Any other module anchored on
#: the package directory gets `compass/`.
ROOTED = {f"{OLD}/spec/layers.py": f"{NEW}/cost"}
ANCHOR = re.compile(
    r"(?P<head>(?:pathlib\.)?Path\(__file__\)(?:\.resolve\(\))?)"
    r"(?P<up>\.parents\[(?P<n>\d+)\]|(?:\.parent)+)"
    r"(?P<tail>(?:\s*/\s*(?P<q>[\"'])[^\"'\n{}]+(?P=q))*)"
)
JOINED = re.compile(
    r"(?P<q>[\"'])atom(?P=q)\s*/\s*(?P=q)compass(?P=q)"
    r"(?P<tail>(?:\s*/\s*(?P=q)[^\"'\n{}]+(?P=q))*)"
)
SEGMENT = re.compile(r"[\"']([^\"'\n{}]+)[\"']")
PATH = re.compile(r"(?<![\w.-])atom/compass(?![\w-])(?:/[\w.-]+)*/?")


def git(*args):
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def module_of(path):
    """The dotted name of the Python file `path`, a package by its `__init__`."""
    parts = list(P(path).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def package_of(path):
    """The package a relative import in the Python file `path` starts from."""
    module = module_of(path)
    return module if path.endswith("__init__.py") else module.rpartition(".")[0]


def imports(path, modules):
    """Whether the file `path` imports `atom` outside Compass and its core
    modules, and the old Compass modules it imports, by file."""
    tree = ast.parse(read(path), path)
    atom, deps = False, set()

    def reach(name):
        nonlocal atom
        if name == "atom.compass" or name.startswith("atom.compass."):
            deps.add(modules[name])
        elif (name == "atom" or name.startswith("atom.")) and not any(
            name == c or name.startswith(c + ".") for c in CORE_ATOM
        ):
            atom = True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                reach(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = relative(node, package_of(path)) if node.level else node.module
            for alias in node.names:
                full = f"{base}.{alias.name}"
                reach(full if full in modules or full in CORE_ATOM else base)
    return atom, deps


def table(files):
    """`{old path: new path}` for every moved file, and the tool modules sent to
    the ATOM adapter."""
    moved = {}
    for f in files:
        rel = f[len(OLD) + 1 :]
        if rel.split("/")[0] in TOOL_PACKAGES:
            continue
        new = next(
            (
                n + rel[len(o) :]
                for o, n in RULES
                if rel == o or (o.endswith("/") and rel.startswith(o))
            ),
            None,
        )
        if new is None:
            sys.exit(f"move_compass: no rule places {f}")
        moved[f] = f"{NEW}/{new}"
    tools = [f for f in files if f[len(OLD) + 1 :].split("/")[0] in TOOL_PACKAGES]
    for f in tools:
        if len(P(f).parts) != 4:
            sys.exit(f"move_compass: {f} is nested deeper than its tool package")
    adapter = place_tools(files, moved, tools)
    for f in tools:
        if f.endswith(".py"):
            layer = ADAPTER if f in adapter else "tools"
        else:  # a data file goes with its package's __init__
            layer = ADAPTER if str(P(f).parent / "__init__.py") in adapter else "tools"
        moved[f] = f"{NEW}/{layer}/{f[len(OLD) + 1 :]}"
    return moved, sorted(f for f in adapter if f.endswith(".py"))


def place_tools(files, moved, tools):
    """The tool modules that go to the ATOM adapter: each that imports `atom`,
    and, to a fixpoint, each that a module going there imports; never `cli.py`."""
    py = [f for f in files if f.endswith(".py")]
    modules = {module_of(f): f for f in py}
    reads = {f: imports(f, modules) for f in py}
    adapter = {f for f in py if moved.get(f, "").startswith(f"{NEW}/{ADAPTER}/")}
    adapter |= {f for f in tools if f.endswith(".py") and reads[f][0]}
    while True:
        more = {
            d for f in adapter for d in reads[f][1] if d in tools and d not in adapter
        }
        if not more:
            return {f for f in adapter if f in tools}
        adapter |= more


def dotted(moved):
    """`{old module: new module}` for every moved Python file."""
    return {
        module_of(o): module_of(n)
        for o, n in sorted(moved.items())
        if o.endswith(".py") and o != f"{OLD}/__init__.py"
    }


def relative(node, package):
    """The absolute module a relative `from` import in `package` names."""
    parts = package.split(".")
    return ".".join(
        [*parts[: len(parts) - node.level + 1], *filter(None, [node.module])]
    )


def rewrite_imports(path, was, names, modules):
    """Rewrite each import of an old Compass module in the moved file `path`
    (once `was`) to the new name; a relative one that still reaches the same
    modules stays as written."""
    text = read(path)
    package, here = package_of(was), package_of(path)
    edits = []
    for node in ast.walk(ast.parse(text, path)):
        if isinstance(node, ast.Import) and any(
            a.name.startswith("atom.compass") for a in node.names
        ):
            if any(
                a.asname is None and a.name.startswith("atom.compass")
                for a in node.names
            ):
                sys.exit(
                    f"move_compass: {path}:{node.lineno} binds `atom` by a plain import"
                )
            edits.append((node, None))
        elif isinstance(node, ast.ImportFrom) and node.level:
            edits.append((node, relative(node, package)))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "atom.compass"
        ):
            edits.append((node, node.module))
    starts = [0]
    for line in text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    out = text
    for node, module in sorted(
        edits, key=lambda e: (e[0].lineno, e[0].col_offset), reverse=True
    ):
        a = starts[node.lineno - 1] + node.col_offset
        b = starts[node.end_lineno - 1] + node.end_col_offset
        new = statement(
            node,
            module,
            out[a:b],
            names,
            modules,
            path,
            relative(node, here) if node.level else None,
        )
        out = out[:a] + new + out[b:]
    # A module's logger keeps its old name, under ATOM's `atom` logger.
    out = out.replace("getLogger(__name__)", f'getLogger("{module_of(was)}")')
    if out != text:
        with open(path, "w", encoding="utf-8") as f:
            f.write(out)


def renamed(old, names):
    return "compass" if old == "atom.compass" else names[old]


def statement(node, module, src, names, modules, path, stays):
    """The import statement `src` (the node `node`, from `module` when a
    `from` import) under the new names; `stays` is the module a relative
    import names from its new place."""
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.name.startswith("atom.compass"):
                src = re.sub(
                    rf"\b{re.escape(a.name)}\b", renamed(a.name, names), src, count=1
                )
        return src
    groups = {}
    for a in node.names:
        full = f"{module}.{a.name}"
        if full in modules:
            parent, _, leaf = renamed(full, names).rpartition(".")
            bound = a.asname or (a.name if leaf != a.name else None)
            groups.setdefault(parent, []).append(
                leaf + (f" as {bound}" if bound else "")
            )
        else:
            groups.setdefault(renamed(module, names), []).append(
                a.name + (f" as {a.asname}" if a.asname else "")
            )
    same = [n.name + (f" as {n.asname}" if n.asname else "") for n in node.names]
    if len(groups) == 1 and next(iter(groups.values())) == same:
        if node.level:
            if next(iter(groups)) == stays:
                return src
        else:
            return re.sub(rf"\b{re.escape(module)}\b", next(iter(groups)), src, count=1)
    if "#" in src:
        sys.exit(
            f"move_compass: {path}:{node.lineno} splits an import that holds a comment"
        )
    indent = " " * node.col_offset
    out = []
    for target, items in groups.items():
        line = f"from {target} import {', '.join(items)}"
        if len(indent) + len(line) > 88:
            body = "".join(f"{indent}    {i},\n" for i in items)
            line = f"from {target} import (\n{body}{indent})"
        out.append(line)
    return f"\n{indent}".join(out)


def new_dir(old, moved):
    """Where the old directory `old` (under `atom/compass`) went: its package's
    new directory, else the one new directory all its files went to."""
    if old == OLD:
        return NEW
    if f"{old}/__init__.py" in moved:
        return str(P(moved[f"{old}/__init__.py"]).parent)
    homes = {str(P(n).parent) for o, n in moved.items() if str(P(o).parent) == old}
    if len(homes) != 1:
        return None
    return homes.pop()


def map_path(path, moved, dirs):
    """The new path for the repository path `path`, or None when it stays."""
    if path != OLD and not path.startswith(OLD + "/"):
        return None
    if path == f"{OLD}/design" or path.startswith(f"{OLD}/design/") or path in KEEP:
        return None
    if path in moved:
        return moved[path]
    parts = P(path).parts
    for k in range(len(parts), 1, -1):
        head = str(P(*parts[:k]))
        if head in dirs:
            return str(P(dirs[head], *parts[k:]))
    return None


def rewrite_paths(text, moved, dirs):
    """`text` with every repository path to a moved file or directory rewritten."""

    def plain(m):
        raw = m.group(0)
        core = raw.rstrip("./")
        new = map_path(core, moved, dirs)
        return raw if new is None else new + raw[len(core) :]

    def joined(m):
        q = m.group("q")
        segs = ["atom", "compass", *SEGMENT.findall(m.group("tail"))]
        new = map_path("/".join(segs), moved, dirs)
        if new is None:
            return m.group(0)
        return " / ".join(f"{q}{s}{q}" for s in P(new).parts)

    return JOINED.sub(joined, PATH.sub(plain, text))


def rewrite_anchors(text, was, here, moved, dirs):
    """`text` with each path anchored on `Path(__file__)` re-anchored: the file
    moved from `was` to `here`, and the path it names may have moved too."""

    def anchor(m):
        up = int(m.group("n")) + 1 if m.group("n") else m.group("up").count(".parent")
        if up > len(P(was).parents):
            return m.group(0)  # above the repository root
        segs = SEGMENT.findall(m.group("tail"))
        base = P(was).parents[up - 1]
        target = str(P(base, *"/".join(segs).split("/"))) if segs else str(base)
        target = os.path.normpath(target)
        if target == OLD and was in ROOTED:
            new = ROOTED[was]
        else:
            new = map_path(target, moved, dirs) or target
        if was == here and new == target:
            return m.group(0)
        home = P(here).parent
        tail = "/".join(segs)
        same = tail and (new == tail or new.endswith("/" + tail))
        prefix = P(new[: -len(tail)].rstrip("/") or ".") if same else None
        if prefix in [home, *home.parents]:
            keep, rest = prefix, m.group("tail")
        else:
            common = P(os.path.commonpath([str(home), new])) if new != "." else P(".")
            keep = common
            q = m.group("q") or '"'
            rel = (
                P(os.path.relpath(new, str(common))).parts if new != str(common) else ()
            )
            rest = "".join(f" / {q}{s}{q}" for s in rel)
        n = len(home.parts) - len(keep.parts) if str(keep) != "." else len(home.parts)
        return f"{m.group('head')}.parents[{n}]{rest}"

    return ANCHOR.sub(anchor, text)


def lint(files):
    """The Python files of `files` whose imports ruff would sort, and those
    black would reformat."""
    py = [f for f in files if f.endswith(".py")]
    ruff = ["ruff", "check", "--select", "I", "--output-format", "concise", *py]
    sort = subprocess.run(ruff, capture_output=True, text=True, check=False)
    form = subprocess.run(
        ["black", "--check", *py], capture_output=True, text=True, check=False
    )
    return (
        {line.split(":")[0] for line in sort.stdout.splitlines() if " I001 " in line},
        set(re.findall(r"^would reformat (.+)$", form.stderr, re.MULTILINE)),
    )


def tidy(tracked, changed, moved, unclean):
    """Sort the imports (ruff) of each rewritten Python file, of each one whose
    imports were sorted before the move, and of each one naming `atom.compass`
    (an old name no longer on disk sorts elsewhere); format (black) each
    rewritten one black left alone before. The move then adds no lint finding."""
    unsorted, unformatted = unclean
    back = {n: o for o, n in moved.items()}
    py = [f for f in changed if f.endswith(".py")]
    news = (moved.get(f, f) for f in tracked if f.endswith(".py"))
    were = [
        f for f in news if back.get(f, f) not in unsorted or "atom.compass" in read(f)
    ]
    sort = sorted({*py, *were})
    subprocess.run(
        ["ruff", "check", "--select", "I", "--fix", "--quiet", *sort], check=True
    )
    if black := [f for f in py if back.get(f, f) not in unformatted]:
        subprocess.run(["black", "--quiet", *black], check=True)


def main():
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("move_compass: the tree has uncommitted changes")
    files = [
        f
        for f in git("ls-files", OLD).splitlines()
        if not f.startswith(f"{OLD}/design/") and f not in KEEP
    ]
    if f"{OLD}/__init__.py" not in files:
        sys.exit(f"move_compass: no {OLD}/__init__.py; has the move already run?")
    # ruff sorts an import by whether its module is on disk, so the tree it
    # sorts against must be the one a checkout of the result gives.
    held = {f for f in git("ls-files", OLD).splitlines()}
    for at, _, names in os.walk(OLD):
        stray = [f"{at}/{n}" for n in names if f"{at}/{n}" not in held]
        if stray and not at.startswith(f"{OLD}/design"):
            sys.exit(f"move_compass: {stray[0]} is not tracked; move it out first")
    moved, adapter = table(files)
    names = dotted(moved)
    modules = {module_of(f) for f in files if f.endswith(".py")}
    olddirs = {str(p) for f in files for p in P(f).parents if str(p).startswith(OLD)}
    dirs = {d: n for d in sorted(olddirs) if (n := new_dir(d, moved))}

    # The paths outside the package, read before any file moves.
    me = os.path.relpath(os.path.abspath(__file__))
    tracked = [
        f
        for f in git("ls-files").splitlines()
        if f != me
        and not f.startswith(f"{OLD}/design/")
        and f not in STAND_INS
        and os.path.isfile(f)
        and not os.path.islink(f)
    ]

    unclean = lint(tracked)

    for old, new in sorted(moved.items()):
        os.makedirs(os.path.dirname(new), exist_ok=True)
        git("mv", old, new)
    for at, _, _ in os.walk(OLD, topdown=False):
        if not os.listdir(at):
            os.rmdir(at)  # emptied by the move
    for d in sorted(
        {str(p) for n in moved.values() if n.endswith(".py") for p in P(n).parents}
    ):
        if d.startswith(NEW) and not os.path.exists(f"{d}/__init__.py"):
            with open(f"{d}/__init__.py", "w", encoding="utf-8") as f:
                f.write(HEADER)
            git("add", f"{d}/__init__.py")

    for old, new in sorted(moved.items()):
        if new.endswith(".py"):
            rewrite_imports(new, old, names, modules)

    back = {n: o for o, n in moved.items()}
    for f in sorted(moved.get(t, t) for t in tracked):
        try:
            text = read(f)
        except UnicodeDecodeError:
            continue
        out = rewrite_paths(text, moved, dirs)
        if f.endswith(".py"):
            out = rewrite_anchors(out, back.get(f, f), f, moved, dirs)
        if out != text:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(out)
    tidy(tracked, git("diff", "--name-only").splitlines(), moved, unclean)

    with open(f"{OLD}/moved.py", "w", encoding="utf-8") as f:
        f.write(HEADER)
        f.write(
            '"""Each old module name under `atom.compass`, and its name under `compass`.\n\n'
        )
        f.write('Written by scripts/compass/move_compass.py."""\n\nMOVED = {\n')
        f.writelines(f'    "{o}": "{n}",\n' for o, n in names.items())
        f.write("}\n")
    git("add", "-u")
    git("add", f"{OLD}/moved.py")
    print("\n".join(f[len(OLD) + 1 :] for f in adapter))


if __name__ == "__main__":
    main()
