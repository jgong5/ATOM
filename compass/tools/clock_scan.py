# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A static scan of an engine's source for reads of a real clock that a
simulated run does not hook.

    python -m compass.tools.clock_scan TREE --adapter NAME

Time on the simulated path comes from the run's own clock. A call to the
machine's clock returns real seconds, and real seconds put into a record of
modelled ones are not visibly different from the modelled ones -- the number
has the right magnitude, the table still adds up, and the only sign of trouble
is that two timestamps on one timeline disagree by a margin nobody is looking
for. So this is a static check: the read is a failure on the day it is written,
not on the day a number taken off it is argued about.

**What the adapter declares.** `compass.engines.<NAME>.clock_modules` holds
`CLOCK_MODULES`, each module whose globals `compass.core.hooks.install` rebinds
under a run, with the names it rebinds; `ALLOW_FILES`, file -> the reason its
reads stay real; and `ALLOW_SITES`, (file, innermost def, call) -> a tuple
whose last field is how many such reads the def holds. The scan prints each
read that is unhooked and on neither list, then `UNHOOKED_TIME_READS=<n>`, and
exits 1 when `n` is not 0 or `TREE` holds no module.

**Which reads the installer reaches.** A read is hooked when its module is
listed, it reads `time.time`, `time.monotonic` or `time.perf_counter` (the
shim's three), it runs only when a def is called, and the chain of names it is
called through reaches a listed name before an alias bound at import. A listed
module hands out whichever clock is current when the attribute is read, so a
clock read off it counts only when it is read at the call. Anything else is
unhooked: the other clocks, which the shim does not expose; a read that runs
at import, before the post-import hook rebinds; an alias such as
`now = time.monotonic` at module level, which keeps the real clock unless
`now` itself is listed; a name imported inside a def or a class body in one, which is local
and never rebound, and any alias taken off it; a clock read off a listed module into
an alias inside a def (`self._clock = time.time` in `__init__`), which keeps
the real clock when the def ran before the run's clock was installed; and the
clock bound as a value where the installer cannot reach it -- a parameter
default (`def step(clock=time.monotonic)`), a class attribute and the callable
of a `functools.partial`.

Reads are found by parsing rather than by matching text, because the forms that
matter are not all spelled the same. `from time import monotonic` followed by a
bare `monotonic()` is the same read as `time.monotonic()`, and a text search for
the second does not find the first. Imports and the aliases assigned from them
are resolved to the name they came from, and the call target is compared against
that -- so `now = time.monotonic` followed by `now()` is found as well.

**What this scan does not see.** Naming the blind spots is part of the check,
because a check whose limits are unstated gets read as a guarantee:

* a read reached through a string -- `getattr(time, "perf_counter")()`, or
  `importlib.import_module("time")` -- because the name is not in the syntax;
* `from time import *`, because the names it binds are in the module it imports
  and not in this one's text;
* a name bound to the result of a call rather than to a name, since only a
  dotted name on the right of an assignment is followed;
* scope: a name bound anywhere in the file is treated as bound everywhere in
  it, so a local alias in one function is resolved in another;
* a clock handed around as a value other than the three forms above: a walrus,
  a tuple unpacking, a dict entry read back by subscript, an argument to any
  other call;
* a def a listed module calls at import, whose reads run before the hook;
* a module under no `sys.path` entry is named from its path, up through the
  directories holding an `__init__.py`, so one in a namespace package is
  named from below it, matches no listed name, and its reads all count as
  unhooked.

The list is what has been tried against it, not an enumeration of what Python
allows.

**The allow-list is part of the check, not an escape from it.** A read that is
meant to stay real gets an entry naming its file, or its site, and the reason,
so the list is reviewable, and adding to it is a decision somebody writes down
rather than a silence.
"""

import argparse
import ast
import importlib
import os
import sys
from collections import Counter
from dataclasses import dataclass

#: The calls that return real seconds: the wall, monotonic and performance
#: clocks, the process and thread CPU clocks, and `datetime.datetime`'s current
#: time however it is asked for. CPU seconds are real seconds too: a step
#: charged its own CPU time has machine time in it all the same. The `_ns` forms
#: are the same machine clocks in different units, and a number divided by a
#: billion after the fact is not distinguishable from one taken in seconds, so
#: they are listed beside them rather than under them.
#:
#: **What is left out, and why.** An asyncio timer, `loop.time()` included, runs
#: on the event loop's clock, which a simulated run replaces. `time.sleep` waits
#: and reads nothing. `time.localtime`, `time.gmtime`, `time.ctime`,
#: `time.strftime` and `datetime.date.today` read the machine clock and hand
#: back a calendar date or a string, which no record adds up as seconds without
#: a conversion call a reviewer sees. `os.times` and `resource.getrusage` read
#: CPU seconds and have not been tried. A call through a time shim resolves to
#: the shim and not to `time`, so a module that imports the shim as `time`
#: reads the simulated clock at every clock call: the shim exposes no real read.
#:
#: **Every entry is the fully qualified name, because the comparison is exact.**
#: A tail match would hand the whole list to any receiver whose attribute
#: happens to be spelled the same -- `self.time.monotonic()`, `row.datetime.now()`,
#: a `time` imported from somewhere that is not the standard library. The
#: `datetime` entries are written out to `datetime.datetime` for the same
#: reason; `from datetime import datetime` resolves to exactly that, so the
#: short spelling costs nothing and the long one cannot be reached by accident.
CLOCK_READS = (
    "time.time",
    "time.time_ns",
    "time.monotonic",
    "time.monotonic_ns",
    "time.perf_counter",
    "time.perf_counter_ns",
    "time.clock_gettime",
    "time.clock_gettime_ns",
    "time.process_time",
    "time.process_time_ns",
    "time.thread_time",
    "time.thread_time_ns",
    "datetime.datetime.now",
    "datetime.datetime.utcnow",
    "datetime.datetime.today",
)

#: The reads `compass.core.time_shim` takes onto the run's clock.
HOOKED_READS = ("time.time", "time.monotonic", "time.perf_counter")


def _names(path: str, entry: str) -> bool:
    """Does `entry` name `path`? Whole path segments only, from any root."""
    posix = path.replace(os.sep, "/")
    return posix == entry or posix.endswith("/" + entry)


@dataclass(frozen=True)
class ClockRead:
    """One real-clock read: where it is, what it reads, and inside what."""

    path: str
    line: int
    call: str
    scope: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}  {self.call}  in {self.scope}"


class ClockScan:
    """Parses an engine's source and reports every unhooked real-clock read."""

    def __init__(self, modules=None, allow_list=None, sites=None) -> None:
        self.hooked = dict(modules or {})
        self.allow_list = dict(allow_list or {})
        self.sites = dict(sites or {})

    def allowed(self, path: str) -> str | None:
        """The recorded reason this file may read a real clock, if it may.

        The match is on whole path segments. A suffix on the text alone would
        hand the exemption to any directory whose name happens to end in the
        first segment of an entry, which is a file nobody reviewed.
        """
        for entry in sorted(self.allow_list):
            if _names(path, entry):
                return self.allow_list[entry]
        return None

    def site(self, read: ClockRead) -> tuple[str, str, str] | None:
        """The entry naming this read's site, if one does."""
        for path, scope, call in self.sites:
            if (scope, call) == (read.scope, read.call) and _names(read.path, path):
                return path, scope, call
        return None

    def scan_source(self, source: str, path: str) -> tuple[ClockRead, ...]:
        """Every unhooked real-clock read in one module's text, in line order.

        A read counts when its resolved name is exactly an entry in the list.
        Matching a tail instead would accuse any receiver whose attribute is
        spelled like a module.
        """
        if self.allowed(path) is not None:
            return ()
        tree = ast.parse(source, filename=path)
        deferred = _deferred(tree)
        in_def = _imported_in_defs(tree)
        origins, imported, at_import = _origins(tree, deferred, in_def)
        listed = set(self.hooked.get(_module_name(path), ())) if self.hooked else set()

        def resolve(node):
            local = in_def.get(id(node), {})
            return _resolve(_dotted(node), origins | local, imported | set(local))

        spans = scopes(tree)
        found = []
        for node, called in _clock_values(tree, resolve):
            call, chain = resolve(node)
            if call not in CLOCK_READS:
                continue
            if (
                call in HOOKED_READS
                and id(node) in deferred
                and _hooked(
                    chain, listed - set(in_def.get(id(node), {})), at_import, called
                )
            ):
                continue
            found.append(
                ClockRead(path, node.lineno, call, scope_at(spans, node.lineno))
            )
        return tuple(sorted(found, key=lambda read: (read.path, read.line, read.call)))

    @staticmethod
    def modules(root: str) -> tuple[str, ...]:
        """Every module under `root`, in a fixed order on every machine."""
        if os.path.isfile(root):
            return (root,)
        found = []
        for directory, subdirectories, names in os.walk(root):
            subdirectories[:] = sorted(
                name for name in subdirectories if name != "__pycache__"
            )
            found.extend(
                os.path.join(directory, name)
                for name in sorted(names)
                if name.endswith(".py")
            )
        return tuple(found)

    def report(self, reads, scanned: int, allow_listed: int = 0, kept: int = 0) -> str:
        """What the check prints. Clean is a line; dirty is the list and the fix.

        `allow_listed` is how many of the files in this scan were passed over,
        and `kept` how many reads a site entry kept real, not how long either
        list is. The line reads as a statement about the scan, so it has to be
        one: a tree containing none of the listed files is a tree where nothing
        was exempted.
        """
        if not reads:
            by_site = f", {kept} read(s) kept real by site" if kept else ""
            return (
                f"clock-source lint: clean over {scanned} module(s), "
                f"{allow_listed} file(s) allow-listed{by_site}"
            )
        lines = [
            f"clock-source lint: {len(reads)} real-clock read(s) on the simulated path:"
        ]
        lines.extend(f"  {read}" for read in reads)
        lines.append(
            "A run charges simulated seconds for the work it models. A real read "
            "puts machine seconds into the same record, and the mixture is reported "
            "as one modelled number. Take the time from the run's clock, list the "
            "module with the name that binds the clock, or allow-list the read with "
            "the reason it stays real."
        )
        return "\n".join(lines)

    def scan(self, root: str) -> tuple[list[ClockRead] | None, str]:
        """The unhooked reads under `root` no entry keeps, beside the report.

        A root holding no module gives None: a scan of nothing has checked
        nothing, and a mistyped path would otherwise read as clean.
        """
        modules = self.modules(root)
        if not modules:
            return None, f"clock-source lint: no module under {root}, nothing checked"
        reads = []
        for path in modules:
            with open(path, encoding="utf-8") as handle:
                reads.extend(self.scan_source(handle.read(), path))
        allow_listed = sum(1 for path in modules if self.allowed(path) is not None)
        unlisted = unkept(reads, self.sites, self.site)
        kept = len(reads) - len(unlisted)
        return unlisted, self.report(unlisted, len(modules), allow_listed, kept)

    def check(self, root: str) -> tuple[int, str]:
        """Scan `root` and return an exit code beside the report. Non-zero fails CI."""
        reads, report = self.scan(root)
        return (1 if reads is None or reads else 0), report


def unkept(reads, sites, site) -> list:
    """The reads no entry keeps.

    `site(read)` names a read's entry, and the entry's last field is how many
    reads it keeps. A site holding any other number keeps none, so a new read
    beside a kept one is reported together with them.
    """
    keys = [site(read) for read in reads]
    held = Counter(keys)
    return [
        read
        for read, key in zip(reads, keys)
        if key is None or held[key] != sites[key][-1]
    ]


def _module_name(path: str) -> str:
    """`path`'s dotted module name: its path below the innermost `sys.path`
    entry holding it, as an import names it, namespace packages included;
    under none, up through the packages that hold it."""
    path = os.path.abspath(path)
    roots = [os.path.abspath(entry or os.curdir) for entry in sys.path]
    held = [root for root in roots if path.startswith(os.path.join(root, ""))]
    if held:
        parts = os.path.relpath(path, max(held, key=len)).split(os.sep)
        parts[-1] = parts[-1].removesuffix(".py")
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
    directory, name = os.path.split(path)
    parts = [] if name == "__init__.py" else [name.removesuffix(".py")]
    while os.path.isfile(os.path.join(directory, "__init__.py")):
        directory, package = os.path.split(directory)
        parts.append(package)
    return ".".join(reversed(parts))


def _deferred(tree) -> set[int]:
    """The ids of the nodes that run only when the def or lambda holding them
    is called; a parameter default and a decorator run where the def does."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
        elif isinstance(node, ast.Lambda):
            body = [node.body]
        else:
            continue
        for statement in body:
            found.update(id(inner) for inner in ast.walk(statement))
    return found


def _clock_values(tree, resolve):
    """The expressions that may stand for a clock read: every call's target,
    and the clock bound as a value where it is kept -- a parameter default, a
    class attribute and the callable of a `functools.partial` -- each beside
    whether it is called where it stands."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node.func, True
            if node.args and resolve(node.func)[0] == "functools.partial":
                yield node.args[0], False
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            values = node.args.defaults + node.args.kw_defaults
            yield from ((value, False) for value in values if value is not None)
        elif isinstance(node, ast.ClassDef):
            for statement in node.body:
                if (
                    isinstance(statement, (ast.Assign, ast.AnnAssign))
                    and statement.value
                ):
                    yield statement.value, False


def _dotted(node) -> str | None:
    """`a.b.c` for an attribute or name chain, or None for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _origins(tree, deferred, in_def) -> tuple[dict[str, str], set[str], set[str]]:
    """Local name -> the dotted name it stands for: imports outside every def,
    and aliases of them, an alias of a name its def imports taken as what
    that import stands for;
    the local names whose origin is an import; and the aliases bound at import,
    outside every def.

    An alias is an assignment whose right-hand side is a dotted name, and it is
    recorded whole -- `self._clock = time.perf_counter` binds `self._clock`, not
    `self` -- so that the call it enables resolves the same way an import does.
    The first binding a name gets is the one kept: a name assigned twice says
    two things, and the check is not an interpreter.

    A relative import keeps its leading dots, so a sibling module that happens
    to be called `time` resolves to `.time` and never to the standard library.
    """
    origins: dict[str, str] = {}
    imported: set[str] = set()
    at_import: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name, origin in _bindings(node) if id(node) not in deferred else ():
                if name not in origins:
                    origins[name] = origin
                    imported.add(name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            source = _dotted(node.value)
            if source is None:
                continue
            local = in_def.get(id(node), {})
            head, dot, rest = source.partition(".")
            if head in local:
                source = local[head] + dot + rest
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                name = _dotted(target)
                if name is not None and name != source:
                    if name not in origins and head in local:
                        imported.add(name)
                    origins.setdefault(name, source)
                    if id(node) not in deferred:
                        at_import.add(name)
    return origins, imported, at_import


def _bindings(node):
    """(local name, the dotted name it stands for) for each name an import binds."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name.split(".")[0], alias.name
    else:
        package = "." * node.level + (f"{node.module}." if node.module else "")
        for alias in node.names:
            yield alias.asname or alias.name, package + alias.name


def _imported_in_defs(tree) -> dict[int, dict[str, str]]:
    """Node id -> the names imported by the defs and class bodies whose scope
    holds it, with what each stands for. Such a name is local, and `install`
    never rebinds it. A def's names come from its own body, not from the defs
    and classes in it, and reach the defs it holds by closure; a class body's
    reach only its own statements, not its methods."""
    found: dict[int, dict[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            inside = list(_own_nodes(node.body))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inside = [inner for statement in node.body for inner in ast.walk(statement)]
        else:
            continue
        names = {}
        for inner in _own_nodes(node.body):
            if isinstance(inner, (ast.Import, ast.ImportFrom)):
                for name, origin in _bindings(inner):
                    names.setdefault(name, origin)
        for inner in inside if names else ():
            # `ast.walk` reaches an outer scope first, so an inner one's import wins.
            found[id(inner)] = found.get(id(inner), {}) | names
    return found


def _own_nodes(statements):
    """The nodes of `statements` outside the defs and classes they hold."""
    stack = list(statements)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def _hooked(chain, listed: set[str], at_import: set[str], called: bool) -> bool:
    """Does the installer reach a read through `chain`, what `_resolve` returns?

    The first listed name must come before any alias bound at import. A listed
    name standing for the clock itself is rebound to a shim read that takes
    the run's clock on each call. A listed module hands out whichever clock is
    current when an attribute is read off it, so its clock is the run's only
    when that read happens at the call itself: not through an alias bound
    beforehand (`self._clock = time.time`, run before the runtime is
    installed), and not where the value is kept rather than called.
    """
    taken = False
    for name, whole in chain:
        if name in listed:
            return whole or (called and not taken)
        if name in at_import:
            return False
        taken = taken or whole
    return False


def _resolve(
    call: str | None, origins: dict[str, str], imported: set[str]
) -> tuple[str | None, tuple[tuple[str, bool], ...]]:
    """Rewrite a call's head through the imports and aliases that introduced it,
    beside the names it was rewritten through, in order, each with whether the
    whole name was rewritten rather than its head.

    An alias can stand on an alias, and `ast.walk` does not visit the bindings
    in the order they were written, so the chain is followed rather than
    stepped once. Each name is expanded at most once along a chain: a name can
    legitimately stand for one that contains it -- `from datetime import
    datetime` binds `datetime` to `datetime.datetime` -- and expanding that a
    second time would grow the name instead of resolving it.

    A name an import binds is the end of the chain: what it stands for is a
    module's own name, not a local one. `import time as wall` beside
    `from compass.core import time_shim as time` makes `wall.monotonic` the
    standard library's read, not the shim's.
    """
    if call is None:
        return None, ()
    expanded: list[str] = []
    whole: list[bool] = []
    while True:
        origin = origins.get(call)
        if origin is not None:
            if call in expanded:
                return call, tuple(zip(expanded, whole))
            expanded.append(call)
            whole.append(True)
            final = call in imported
        else:
            head, _, rest = call.partition(".")
            head_origin = origins.get(head)
            if head_origin is None or head in expanded:
                return call, tuple(zip(expanded, whole))
            expanded.append(head)
            whole.append(False)
            origin = f"{head_origin}.{rest}" if rest else head_origin
            final = head in imported
        if origin == call or final:
            return origin, tuple(zip(expanded, whole))
        call = origin


def scopes(tree) -> tuple[tuple[int, int, str], ...]:
    """Every def and class as (first line, last line, name), outermost first."""
    return tuple(
        (node.lineno, node.end_lineno or node.lineno, node.name)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def scope_at(spans, line: int) -> str:
    """The innermost def or class containing `line`, or module level.

    `spans` is what `scopes` returns for the module holding `line`.
    """
    inner = [span for span in spans if span[0] <= line <= span[1]]
    return max(inner)[2] if inner else "<module>"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m compass.tools.clock_scan",
        description="Report the real-clock reads in TREE that a simulated run "
        "does not hook, against the adapter's clock modules and allow-lists.",
    )
    parser.add_argument("tree", help="the engine's source tree, or one module")
    parser.add_argument("--adapter", required=True, help="compass.engines.<NAME>")
    args = parser.parse_args(argv)
    declared = importlib.import_module(f"compass.engines.{args.adapter}.clock_modules")
    reads, report = ClockScan(
        declared.CLOCK_MODULES, declared.ALLOW_FILES, declared.ALLOW_SITES
    ).scan(args.tree)
    print(report)
    if reads is None:
        return 1
    print(f"UNHOOKED_TIME_READS={len(reads)}")
    return 1 if reads else 0


if __name__ == "__main__":
    sys.exit(main())
