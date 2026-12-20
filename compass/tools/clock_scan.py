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
read that is unhooked and on neither list, then each refused read (below),
`REFUSED_TIME_READS=<m>` and `UNHOOKED_TIME_READS=<n>`, and exits 1 when `m` or
`n` is not 0 or `TREE` holds no module.

**Which reads the installer refuses.** A listed module's `time` is
`compass.core.time_shim` under a run, which has only the clocks it hooks. A
read of another clock off it -- `time.time_ns`, `time.perf_counter_ns` --
reached the way a hooked read is, raises AttributeError under a run, whatever
either list says; such a read is refused, and counted apart. One reached
through an alias taken in a def counts too: the alias is taken off the shim.

**How a module is named.** From the scanned root alone, never `sys.path` or the
working directory: its path below the directory holding the outermost directory
with an `__init__.py` at or above `TREE`, namespace portions between included,
or below `TREE` itself when there is none.

**Which reads the installer reaches.** A read is hooked when its module is
listed, it reads `time.time`, `time.monotonic` or `time.perf_counter` (the
shim's three), it runs only when a def is called, and the chain of names it is
called through reaches a listed name before an alias bound at import. A listed
name counts only where it resolves to the module's own global, the one
`install` rebinds. A listed module hands out whichever clock is current when
the attribute is read, so a clock read off it counts only when it is read at
the call. Anything else is unhooked: the other clocks, which the shim does not
expose; a read that runs at import, before the post-import hook rebinds; an
alias such as `now = time.monotonic` at module level, which keeps the real
clock unless `now` itself is listed; a name a def, a lambda, a class body or a
comprehension binds for itself -- an import, a parameter, an assignment, a
`for`, `with`, `except ... as` or walrus target -- which is local and never
rebound, even when it shadows a listed name, and any alias taken off it; a
clock read off a listed module into an alias inside a def
(`self._clock = time.time` in `__init__`), which keeps the real clock when the
def ran before the run's clock was installed; and the clock bound as a value
where the installer cannot reach it -- a parameter default
(`def step(clock=time.monotonic)`), a class attribute and the callable of a
`functools.partial`.

Reads are found by parsing rather than by matching text, because the forms that
matter are not all spelled the same. `from time import monotonic` followed by a
bare `monotonic()` is the same read as `time.monotonic()`, and a text search for
the second does not find the first. Imports and the aliases assigned from them
are resolved to the name they came from, and the call target is compared against
that -- so `now = time.monotonic` followed by `now()` is found as well. A
chain that reaches no import stands for a value the scan cannot trace, and the
read keeps any clock spelling it had on the way: `time = x` then
`time.monotonic()` counts, as a parameter named `time` does. Each
name is resolved in the scope that binds it where it is read, as the standard
library's `symtable` scopes it, so an alias in one def is not taken for a name
another def binds; a parameter default and a decorator resolve in the scope
around their def. An attribute alias is keyed by its spelling over the file,
since no scope binds an attribute. A name or attribute bound more than once is
followed through every binding, and the read counts when any of them reaches
an unhooked clock.

**What this scan does not see.** Naming the blind spots is part of the check,
because a check whose limits are unstated gets read as a guarantee:

* a read reached through a string -- `getattr(time, "perf_counter")()`, or
  `importlib.import_module("time")` -- because the name is not in the syntax;
* `from time import *`, because the names it binds are in the module it imports
  and not in this one's text;
* a name bound to the result of a call rather than to a name, since only a
  dotted name on the right of an assignment is followed;
* a clock handed around as a value other than the three forms above: a walrus,
  a tuple unpacking, a dict entry read back by subscript, an argument to any
  other call;
* a def a listed module calls at import, whose reads run before the hook;
* a scan rooted inside a namespace package that no regular package holds
  names its modules from below it, so they match no listed name, and their
  reads all count as unhooked; an `__init__.py` above the project, in turn,
  names them from above it.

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
import symtable
import sys
from collections import Counter
from dataclasses import dataclass

from compass.core import time_shim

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

#: The `time` reads `compass.core.time_shim` has no name for.
REFUSED_READS = tuple(
    call
    for call in CLOCK_READS
    if call.startswith("time.") and not hasattr(time_shim, call.removeprefix("time."))
)

#: The names a call is resolved toward: the clocks, and the callable whose first
#: argument is a clock kept as a value.
_WANTED = (*CLOCK_READS, "functools.partial")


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
        return self.reads(source, path)[0]

    def reads(self, source: str, path: str, root: str | None = None) -> tuple:
        """One module's unhooked reads, as `scan_source` gives them, and its
        refused reads, each in line order. The module is named from `root`,
        the scanned root, by default the module itself."""
        hooked_names = self.hooked.get(_module_name(path, root or path), ())
        allowed = self.allowed(path) is not None
        if allowed and not hooked_names:
            return (), ()
        tree = ast.parse(source, filename=path)
        names = _Scopes(tree, source, path)
        deferred = _deferred(tree)
        origins = _origins(tree, deferred, names.binding)
        module = names.module.get_id()
        listed = {(module, name) for name in hooked_names}
        spelled = [name for scope, name in origins if scope is None]
        longest = max(name.count(".") + 1 for name in (*_WANTED, *spelled))
        cycles = _cycles(origins, names.binding)

        def resolve(node):
            return _resolve(
                _dotted(node), node, origins, names.binding, longest, listed, cycles
            )

        spans = scopes(tree)
        refused = []
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Attribute)
                and f"time.{node.attr}" in REFUSED_READS
                and id(node) in deferred
            ):
                continue
            # The attribute read itself, called or not, raises off the shim.
            for call, hooked in resolve(node):
                if call in REFUSED_READS and hooked[1]:
                    scope = scope_at(spans, node.lineno)
                    refused.append(ClockRead(path, node.lineno, call, scope))
                    break
        refused.sort(key=lambda read: read.line)
        if allowed:
            return (), tuple(refused)
        found = []
        for node, called in _clock_values(tree, resolve):
            for call, hooked in resolve(node):
                if call not in CLOCK_READS or (
                    call in HOOKED_READS and id(node) in deferred and hooked[called]
                ):
                    continue
                scope = scope_at(spans, node.lineno)
                found.append(ClockRead(path, node.lineno, call, scope))
                break
        found.sort(key=lambda read: (read.path, read.line, read.call))
        return tuple(found), tuple(refused)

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

    def report(
        self,
        reads,
        scanned: int,
        allow_listed: int = 0,
        kept: int = 0,
        refused: int = 0,
    ) -> str:
        """What the check prints. Clean is a line; dirty is the list and the fix.

        `allow_listed` is how many of the files in this scan were passed over,
        and `kept` how many reads a site entry kept real, not how long either
        list is. The line reads as a statement about the scan, so it has to be
        one: a tree containing none of the listed files is a tree where nothing
        was exempted, and one with `refused` reads is not clean.
        """
        if not reads:
            by_site = f", {kept} read(s) kept real by site" if kept else ""
            verdict = "no unhooked read" if refused else "clean"
            return (
                f"clock-source lint: {verdict} over {scanned} module(s), "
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

    def scan(self, root: str) -> tuple[list[ClockRead] | None, list[ClockRead], str]:
        """The unhooked reads under `root` no entry keeps and the refused
        reads, beside the report.

        A root holding no module gives None: a scan of nothing has checked
        nothing, and a mistyped path would otherwise read as clean.
        """
        modules = self.modules(root)
        if not modules:
            return (
                None,
                [],
                f"clock-source lint: no module under {root}, nothing checked",
            )
        reads, refused = [], []
        for path in modules:
            with open(path, encoding="utf-8") as handle:
                unhooked, refusals = self.reads(handle.read(), path, root)
            reads.extend(unhooked)
            refused.extend(refusals)
        allow_listed = sum(1 for path in modules if self.allowed(path) is not None)
        unlisted = unkept(reads, self.sites, self.site)
        kept = len(reads) - len(unlisted)
        report = self.report(unlisted, len(modules), allow_listed, kept, len(refused))
        if refused:
            lines = [
                report,
                (
                    f"clock-source lint: {len(refused)} read(s) of a clock "
                    "compass.core.time_shim does not have, off a `time` it replaces:"
                ),
            ]
            lines.extend(f"  {read}" for read in refused)
            lines.append(
                "Each raises AttributeError under a run. Read it off a `time` the "
                "hook does not rebind, or do not list the module's `time`."
            )
            report = "\n".join(lines)
        return unlisted, refused, report

    def check(self, root: str) -> tuple[int, str]:
        """Scan `root` and return an exit code beside the report. Non-zero fails CI."""
        reads, refused, report = self.scan(root)
        return (1 if reads is None or reads or refused else 0), report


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


def _module_name(path: str, root: str) -> str:
    """`path`'s dotted module name: its path below the directory holding the
    outermost directory with an `__init__.py` at or above `root` (a module or
    a directory), or below `root`'s directory when there is none. A namespace
    portion inside a package, such as `atom/entrypoints`, is named under it."""
    base = directory = os.path.abspath(
        root if os.path.isdir(root) else os.path.dirname(root)
    )
    while directory != os.path.dirname(directory):
        if os.path.isfile(os.path.join(directory, "__init__.py")):
            base = os.path.dirname(directory)
        directory = os.path.dirname(directory)
    parts = os.path.relpath(os.path.abspath(path), base).split(os.sep)
    parts[-1] = parts[-1].removesuffix(".py")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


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
            partial = any(call == "functools.partial" for call, _ in resolve(node.func))
            if node.args and partial:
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


def _origins(tree, deferred, binding) -> dict:
    """Each key -> every binding it gets, as (the dotted name it stands for,
    the node whose scope that name is read in, whether an import made it,
    whether it is an alias bound at import, outside every def). A key is
    (scope, name), the scope being what `binding` returns for the name where
    it is bound.

    An alias is an assignment whose right-hand side is a dotted name, and it is
    recorded whole -- `self._clock = time.perf_counter` binds `self._clock`, not
    `self` -- so that the call it enables resolves the same way an import does.
    An attribute is not a name any scope binds, so its scope is None: it is
    keyed by its spelling over the whole file. A key bound more than once --
    one attribute in two classes, a name assigned twice -- keeps every binding,
    and a read through it is followed down each.

    A relative import keeps its leading dots, so a sibling module that happens
    to be called `time` resolves to `.time` and never to the standard library.
    """
    origins: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name, origin in _bindings(node):
                key = (binding(node, name), name)
                origins.setdefault(key, []).append((origin, node, True, False))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            source = _dotted(node.value)
            if source is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                name = _dotted(target)
                if name is None or name == source:
                    continue
                key = (None, name) if "." in name else (binding(node, name), name)
                early = id(node) not in deferred
                origins.setdefault(key, []).append((source, node, False, early))
    return origins


def _bindings(node):
    """(local name, the dotted name it stands for) for each name an import binds."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name.split(".")[0], alias.name
    else:
        package = "." * node.level + (f"{node.module}." if node.module else "")
        for alias in node.names:
            yield alias.asname or alias.name, package + alias.name


#: The name `symtable` gives the table of each scope the source does not name.
_TABLE_NAMES = {
    ast.Lambda: "lambda",
    ast.GeneratorExp: "genexpr",
    ast.ListComp: "listcomp",
    ast.SetComp: "setcomp",
    ast.DictComp: "dictcomp",
}

#: The binding of a name local to a comprehension `symtable` folded into the
#: table holding it.
_COMPREHENSION = "comprehension"


class _Scopes:
    """Where each name a module's nodes read is bound, as `symtable` scopes it.

    Each table is paired with the node that opens it -- a def, a class, a
    lambda or a comprehension -- by its name and line, and, among the tables
    alike in both, by the order `symtable` makes them: the parts that run where
    the node stands (defaults, decorators, bases, a comprehension's first
    iterable) before the node's own body. A table or node left unpaired is an
    error, not a guess. Python 3.12 folds a list, set or dict comprehension
    into the table holding it, so such a comprehension's targets are taken
    from the tree: a name one binds is local to it, not to that table. Folded
    into a class body, its other names resolve around the class, as a def's
    there do.
    """

    def __init__(self, tree, source: str, path: str) -> None:
        self.module = symtable.symtable(source, path, "exec")
        #: id(node) -> its table, and the names comprehensions around it bind.
        self.at: dict = {}
        #: table id -> the same pair for where a name free in the table resolves.
        self.enclosing: dict = {}
        #: table id -> (name, line) -> its child tables not yet paired.
        unpaired = {self.module.get_id(): _children(self.module)}
        # `table` holds the child tables to pair; `scope` is where names resolve.
        stack = [(tree, self.module, (self.module, frozenset()), False)]
        while stack:
            node, table, scope, opened = stack.pop()
            parts = _parts(node)
            if not opened:
                # A scope's own table opens after the parts it runs where it stands.
                self.at[id(node)] = scope
                then = [] if parts is None else [(node, table, scope, True)]
                now = ast.iter_child_nodes(node) if parts is None else parts[0]
                stack.extend(then + [(part, table, scope, False) for part in now][::-1])
                continue
            name = getattr(node, "name", None) or _TABLE_NAMES[type(node)]
            tables = unpaired[table.get_id()].get((name, node.lineno))
            if tables:
                child = tables.pop(0)
                self.enclosing[child.get_id()] = self._past_class(scope)
                unpaired[child.get_id()] = _children(child)
                table, scope = child, (child, frozenset())
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
                outer, inlined = self._past_class(scope)
                scope = outer, inlined | {
                    target.id
                    for generator in node.generators
                    for target in ast.walk(generator.target)
                    if isinstance(target, ast.Name)
                }
            else:
                raise ValueError(f"{path}:{node.lineno}: no symbol table for {name}")
            stack.extend((part, table, scope, False) for part in reversed(parts[1]))
        left = [
            key for tables in unpaired.values() for key, rest in tables.items() if rest
        ]
        if left:
            raise ValueError(f"{path}: no node for the symbol tables of {left}")

    def _past_class(self, scope):
        """Where a scope nested in `scope` resolves the names it does not bind:
        `scope` itself, or, for a class body, the scope around the class."""
        table, inlined = scope
        if table.get_type() != "class":
            return scope
        outer, around = self.enclosing[table.get_id()]
        return outer, around | inlined

    def binding(self, node, name: str):
        """The scope binding `name` where `node` reads it: a table's id, or
        `_COMPREHENSION` for a target of a comprehension folded into its table.

        A name a scope assigns, imports or takes as a parameter is bound there;
        a free one in the nearest def around it, past class bodies; any other
        at module scope.
        """
        table, inlined = self.at[id(node)]
        while name not in inlined and table.get_type() != "module":
            if name in table.get_identifiers():
                symbol = table.lookup(name)
                if symbol.is_global():
                    break
                if not symbol.is_free():
                    return table.get_id()
            table, inlined = self.enclosing[table.get_id()]
        return _COMPREHENSION if name in inlined else self.module.get_id()


def _parts(node):
    """The nodes a scope evaluates where it stands, and those it evaluates in
    its own table, each in the order `symtable` visits them; None for a node
    that opens no scope."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        params = (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs)
        outside = [*args.defaults, *args.kw_defaults, *node.decorator_list]
        outside += getattr(node, "type_params", [])
        outside += [param.annotation for param in (*params, args.kwarg) if param]
        return [part for part in outside + [node.returns] if part], node.body
    if isinstance(node, ast.Lambda):
        outside = [*node.args.defaults, *node.args.kw_defaults]
        return [part for part in outside if part is not None], [node.body]
    if isinstance(node, ast.ClassDef):
        outside = [*node.decorator_list, *getattr(node, "type_params", ())]
        return outside + [*node.bases, *node.keywords], node.body
    if isinstance(node, tuple(_TABLE_NAMES)):
        first, *rest = node.generators
        last = [node.value, node.key] if isinstance(node, ast.DictComp) else [node.elt]
        return [first.iter], [first.target, *first.ifs, *rest, *last]
    return None


def _children(table) -> dict:
    """(name, line) -> the def, class, lambda and comprehension tables directly
    in `table`, in the order `symtable` made them. A table of another kind --
    the type parameters of a generic def -- is looked through."""
    found: dict = {}
    for child in table.get_children():
        if child.get_type() in ("function", "class"):
            found.setdefault((child.get_name(), child.get_lineno()), []).append(child)
        else:
            for line, tables in _children(child).items():
                found.setdefault(line, []).extend(tables)
    return found


def _hooked(hooked, taken: bool, key, whole: bool, early: bool, listed: set):
    """Does the installer reach a read through one more binding of a path?

    `hooked` is the verdict once a binding has decided it, as (if the clock is
    kept, if it is called), else None; `taken` is whether an undecided path
    has rewritten a whole name. Returns both past the binding of `key`, `whole`
    when it rewrote the whole name rather than its head, `early` when it is an
    alias bound at import.

    The first listed binding must come before any alias bound at import. A
    listed name standing for the clock itself is rebound to a shim read that
    takes the run's clock on each call. A listed module hands out whichever
    clock is current when an attribute is read off it, so its clock is the
    run's only when that read happens at the call itself: not through an alias
    bound beforehand (`self._clock = time.time`, run before the runtime is
    installed), and not where the value is kept rather than called.
    """
    if hooked is not None:
        return hooked, False
    if key in listed:
        return (whole, whole or not taken), False
    if early:
        return (False, False), False
    return None, taken or whole


def _cycles(origins: dict, binding) -> dict:
    """Each key -> the keys of its strongly connected component (Tarjan's
    algorithm) in a graph holding every lookup a path through it can make
    next, and maybe more: a key looked up again later on a path shares its
    component with every key expanded since."""
    under: dict = {}  # a dotted prefix -> the attribute aliases spelled from it
    for scope, name in origins:
        if scope is None:
            parts = name.split(".")
            for n in range(1, len(parts) + 1):
                under.setdefault(".".join(parts[:n]), []).append((scope, name))
    edges = {}
    for key, bound in origins.items():
        found = []
        for origin, at, imported, _ in bound:
            if not imported:
                head = origin.partition(".")[0]
                found += [(binding(at, head), head), *under.get(origin, ())]
        edges[key] = [next_key for next_key in found if next_key in origins]
    index: dict = {}
    low: dict = {}
    depth: dict = {}  # a key -> where it sits on `stack`
    stack: list = []
    work: list = []
    component: dict = {}

    def visit(key):
        index[key] = low[key] = len(index)
        depth[key] = len(stack)
        stack.append(key)
        work.append((key, iter(edges[key])))

    for root in edges:
        if root in index:
            continue
        visit(root)
        while work:
            key, rest = work[-1]
            for next_key in rest:
                if next_key not in index:
                    visit(next_key)
                    break
                # Visited and in no component yet: still on `stack`.
                if next_key not in component:
                    low[key] = min(low[key], index[next_key])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[key])
                if low[key] == index[key]:
                    members = stack[depth[key] :]
                    del stack[depth[key] :]
                    group = frozenset(members)
                    for member in members:
                        component[member] = group
    return component


def _resolve(
    call: str | None, node, origins: dict, binding, longest: int, listed, cycles
):
    """Each name in `_WANTED` a call's head can be rewritten to through the
    imports and aliases that introduced it, beside whether the installer
    reaches the read, as (if the clock is kept, if it is called): `_hooked`
    over the bindings it was rewritten through, in order. A key bound more
    than once is followed down each of its bindings.

    Paths that meet in one state are followed once, so a chain of names each
    bound more than once costs its length, not a power of it. A state is all
    the rest of a path can read: the key it stands at, what `_hooked` holds so
    far, the keys already expanded that the path can look up again (those in
    the key's component of `cycles`), the first clock spelled on the way, and
    the name being resolved while it has at most `longest` parts. `longest`
    is the most parts of any wanted name or attribute alias in the file; a
    longer name matches neither, and nothing it is rewritten to is shorter, so
    the path can yield only the clock it spelled.

    Each name is looked up where it is read: the call's at `node`, and an
    alias's source at the assignment that bound it. An alias can stand on an
    alias, and `ast.walk` does not visit the bindings in the order they were
    written, so the chain is followed rather than stepped once. Each key is
    expanded at most once along a chain: a name can legitimately stand for one
    that contains it -- `from datetime import datetime` binds `datetime` to
    `datetime.datetime` -- and expanding that a second time would grow the name
    instead of resolving it.

    A binding an import made is the end of the chain: what it stands for is a
    module's own name, not a local one. `import time as wall` beside
    `from compass.core import time_shim as time` makes `wall.monotonic` the
    standard library's read, not the shim's.

    A chain that ends anywhere else -- a parameter, a target, a name no import
    binds -- stands for a value the scan cannot trace, so the read keeps the
    first spelling on the way that names a clock: `time = x` then
    `time.monotonic()` is read as spelled, as a parameter named `time` is.
    """
    if call is None:
        return
    paths = [(call, node, None, frozenset(), None, False)]
    seen = set()
    while paths:
        call, node, clock, expanded, hooked, taken = paths.pop()
        if clock is None and call in CLOCK_READS:
            clock = call
        head, _, rest = call.partition(".")
        key = (None, call)
        if not rest or key not in origins:
            key = (binding(node, head), head)
        if key not in origins or key in expanded:
            if (clock or call) in _WANTED:
                yield clock or call, hooked or (False, False)
            continue
        expanded &= cycles[key]
        short = call if call.count(".") < longest else None
        state = (key, short, clock, expanded, hooked, taken)
        if state in seen:
            continue
        seen.add(state)
        expanded |= {key}
        for origin, at, imported, early in origins[key]:
            whole = key[0] is None or not rest
            step = _hooked(hooked, taken, key, whole, early, listed)
            if key[0] is not None and rest:
                origin = f"{origin}.{rest}"
            if origin == call or imported:
                if origin in _WANTED:
                    yield origin, step[0] or (False, False)
            else:
                paths.append((origin, at, clock, expanded, *step))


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
    reads, refused, report = ClockScan(
        declared.CLOCK_MODULES, declared.ALLOW_FILES, declared.ALLOW_SITES
    ).scan(args.tree)
    print(report)
    if reads is None:
        return 1
    print(f"REFUSED_TIME_READS={len(refused)}")
    print(f"UNHOOKED_TIME_READS={len(reads)}")
    return 1 if reads or refused else 0


if __name__ == "__main__":
    sys.exit(main())
