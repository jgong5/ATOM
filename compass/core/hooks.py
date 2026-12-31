# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The clock hooks a simulated run installs into an engine's modules.

An engine's adapter declares the modules whose clock reads, sockets and event
loop take the simulated run's, each with the names of its globals that bind
them. `install` rebinds each such global by what it is bound to:

- the `time` module: `compass.core.time_shim`;
- `time.time`, `time.monotonic`, `time.perf_counter` and their `_ns` forms
  (as `from time import monotonic` binds them): the shim's reader for each,
  `time_shim.READERS`;
- the `datetime` module and its `datetime` class (as `from datetime import
  datetime` binds it): `compass.core.datetime_shim` and its `datetime`;
- the `zmq` module: `compass.core.zmq_shim`;
- an asyncio loop factory (`asyncio.new_event_loop`, `uvloop.new_event_loop`
  or an event loop class): `compass.core.loop.CompassEventLoop`.

Each shim takes the standard library's or pyzmq's own while no LP runtime is
installed. Only the listed modules' globals change: `sys.modules["time"]`,
`sys.modules["datetime"]` and every other module keep the real clock.

A listed module run as the program (``python -m``, or `runpy` with
``run_name="__main__"``) is ``__main__``: a module apart from the one an import
by its name makes, whose globals its running code reads. `install` rebinds
``__main__`` too, as it does the module of that name: a server started with
``python -m`` on a listed module would otherwise read the wall clock.
"""

import asyncio
import datetime
import os
import sys
import time
from collections.abc import Mapping

from compass.core.runfile import ENV


def install(modules: Mapping[str, tuple[str, ...]]) -> None:
    """Rebind, in each module `modules` names, the globals it lists: now in a
    module already imported or run as ``__main__``, else right after the
    module's import. Without a run (`ENV` unset) it does nothing. A listed
    name the module does not bind, or binds to anything but a clock, `zmq` or
    a loop factory, refuses."""
    if not os.environ.get(ENV):
        return
    finder = next((f for f in sys.meta_path if isinstance(f, _PostImport)), None)
    if finder is None:
        finder = _PostImport()
        sys.meta_path.insert(0, finder)
    for name, names in modules.items():
        held = finder.modules.get(name, ())
        finder.modules[name] = held + tuple(n for n in names if n not in held)
    for name, names in modules.items():
        for module in modules_running(name):
            _rebind(module, names)


def modules_running(name: str) -> list:
    """The modules running `name`'s code in this process, each once:
    ``__main__`` when the program was started on it, then the module an
    import by that name made."""
    found = {}
    main = sys.modules.get("__main__")
    if getattr(getattr(main, "__spec__", None), "name", None) == name:
        found[id(main)] = main
    if name in sys.modules:
        found[id(sys.modules[name])] = sys.modules[name]
    return list(found.values())


def _rebind(module, names: tuple[str, ...]) -> None:
    hooks = _hooks()
    for name in names:
        held = vars(module).get(name)
        if isinstance(held, type) and issubclass(held, asyncio.AbstractEventLoop):
            held = asyncio.new_event_loop
        if id(held) not in hooks:
            raise ValueError(
                f"{module.__name__}.{name} binds {held!r}: install hooks the time "
                "module, its time, monotonic and perf_counter and their _ns "
                "forms, the datetime module and its datetime class, the zmq "
                "module and an asyncio loop factory"
            )
        setattr(module, name, hooks[id(held)])


def _hooks() -> dict[int, object]:
    """What each hooked object is rebound to, by its id: a shim's or the loop's
    own maps to itself, so a module installed twice keeps its hooks."""
    import zmq

    from compass.core import datetime_shim, time_shim, zmq_shim
    from compass.core.loop import CompassEventLoop

    hooks = {
        time: time_shim,
        **{getattr(time, name): read for name, read in time_shim.READERS.items()},
        datetime: datetime_shim,
        datetime.datetime: datetime_shim.datetime,
        zmq: zmq_shim,
        asyncio.new_event_loop: CompassEventLoop,
    }
    uvloop = sys.modules.get("uvloop")
    if uvloop is not None:
        hooks[uvloop.new_event_loop] = CompassEventLoop
    return {id(k): v for k, v in hooks.items()} | {id(v): v for v in hooks.values()}


class _PostImport:
    """The one meta path finder that rebinds a listed module's names right
    after its import, through the loader the rest of `sys.meta_path` finds for
    it. Each `install` merges its names into this one: two such finders would
    each ask the other and recurse."""

    def __init__(self) -> None:
        self.modules: dict[str, tuple[str, ...]] = {}

    def find_spec(self, name, path, target=None):
        names = self.modules.get(name)
        if names is None:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            if finder is self or find is None:
                continue
            spec = find(name, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _Rebinding(spec.loader, names)
                return spec
        return None


class _Rebinding:
    """A module's own loader, rebinding its listed names once it has run."""

    def __init__(self, loader, names: tuple[str, ...]) -> None:
        self.loader, self.names = loader, names

    def __getattr__(self, name: str):
        return getattr(self.loader, name)

    def exec_module(self, module) -> None:
        self.loader.exec_module(module)
        _rebind(module, self.names)
