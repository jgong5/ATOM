# SPDX-License-Identifier: MIT
"""`time` for the modules whose clock reads all take the simulated clock.

Every name is the standard library's own, looked up on each read, except the
wall, monotonic and performance clocks: while an LP runtime is installed,
`time`, `monotonic` and `perf_counter` read its clock (`runtime.served_clock`:
past the run's end, its last finite clock plus the wall seconds since), their
`_ns` forms read it in integer nanoseconds, and `clock_gettime` and
`clock_gettime_ns` read it for a wall or monotonic clock id. `ctime`,
`localtime`, `gmtime`, `asctime` and `strftime` take it as the current time when
given no time, and convert a time they are given as `time` does. The CPU clocks
(`process_time`, `thread_time`, their `_ns` forms and the CPU-time clock ids)
stay real: host CPU time is not modelled. A clock id that is neither raises
ValueError under a runtime. While none is installed, each name is the standard
library's function itself.

Import the module (`from compass.core import time_shim as time`): a name
imported from it is whichever function was current at import. A module that
had `from time import monotonic` imports `read_monotonic as monotonic`, which
picks on each call; `READERS` holds such a reader for each clock a
`from time import` binds that takes the LP clock. Setting or deleting a name
sets or deletes it on `time`, as it did when the importing module's `time` was
`time` itself.
"""

import sys
import time as _time
from types import ModuleType

from compass.core import runtime as clock

_NS = 1_000_000_000

#: The clock ids read on the LP clock, and the CPU-time ones kept real, of those
#: this platform's `time` names.
_LP_CLOCKS = frozenset(
    getattr(_time, name)
    for name in (
        "CLOCK_REALTIME",
        "CLOCK_MONOTONIC",
        "CLOCK_MONOTONIC_RAW",
        "CLOCK_BOOTTIME",
        "CLOCK_TAI",
    )
    if hasattr(_time, name)
)
_CPU_CLOCKS = frozenset(
    getattr(_time, name)
    for name in ("CLOCK_PROCESS_CPUTIME_ID", "CLOCK_THREAD_CPUTIME_ID")
    if hasattr(_time, name)
)


class _TimeShim(ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return getattr(_time, name)

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(_time, name, value)

    def __delattr__(self, name: str) -> None:
        if name.startswith("__"):
            super().__delattr__(name)
        else:
            delattr(_time, name)


def _ns(rt):
    return lambda: round(clock.served_clock(rt) * _NS)


def _clock_gettime(rt, real: str, ns: bool):
    def read(clk_id: int):
        if clk_id in _CPU_CLOCKS:
            return getattr(_time, real)(clk_id)
        if clk_id not in _LP_CLOCKS:
            raise ValueError(
                f"time.{real}({clk_id}): the clock id is neither a wall or "
                "monotonic clock nor a CPU-time one"
            )
        now = clock.served_clock(rt)
        return round(now * _NS) if ns else now

    return read


#: Each name read on the LP clock -> what it is under a runtime `rt`.
_LP_READS = {
    **dict.fromkeys(
        ("time", "monotonic", "perf_counter"),
        lambda rt: lambda: clock.served_clock(rt),
    ),
    **dict.fromkeys(("time_ns", "monotonic_ns", "perf_counter_ns"), _ns),
    "clock_gettime": lambda rt: _clock_gettime(rt, "clock_gettime", ns=False),
    "clock_gettime_ns": lambda rt: _clock_gettime(rt, "clock_gettime_ns", ns=True),
}


def _simulated(name: str, on_lp) -> property:
    # A property, not `__getattr__`: a read on a real run costs no failed lookup.
    def read(self):
        rt = clock.installed()
        return getattr(_time, name) if rt is None else on_lp(rt)

    return property(read)


for _name, _on_lp in _LP_READS.items():
    setattr(_TimeShim, _name, _simulated(_name, _on_lp))


def _calendar(name: str, before: int, takes_tuple: bool):
    def on_lp(rt):
        def read(*args):
            real, given = getattr(_time, name), args[before:]
            # `asctime` and `strftime` refuse None, which the others take as now.
            if given and (takes_tuple or given != (None,)):
                return real(*args)
            now = clock.served_clock(rt)
            return real(*args[:before], _time.localtime(now) if takes_tuple else now)

        return read

    return on_lp


def _hook_calendar() -> dict[str, tuple[int, bool]]:
    reads = {
        **dict.fromkeys(("ctime", "localtime", "gmtime"), (0, False)),
        "asctime": (0, True),
        "strftime": (1, True),
    }
    for name, form in reads.items():
        setattr(_TimeShim, name, _simulated(name, _calendar(name, *form)))
    return reads


#: Each calendar read on the LP clock when given no time -> how many arguments
#: come before its time, and whether that time is a `struct_time`. Apart from
#: `_LP_READS`, whose source keys every host law: no real run reaches these, and
#: an entry there would make every law stale.
CALENDAR_READS = _hook_calendar()


def _now_ns(real) -> int:
    rt = clock.installed()
    return real() if rt is None else round(clock.served_clock(rt) * _NS)


def read_time() -> float:
    """`time.time()`, or the LP clock while a runtime is installed."""
    return clock.now(_time.time)


def read_monotonic() -> float:
    """`time.monotonic()`, or the LP clock while a runtime is installed."""
    return clock.now(_time.monotonic)


def read_perf_counter() -> float:
    """`time.perf_counter()`, or the LP clock while a runtime is installed."""
    return clock.now(_time.perf_counter)


def read_time_ns() -> int:
    """`time.time_ns()`, or the LP clock in nanoseconds while a runtime is installed."""
    return _now_ns(_time.time_ns)


def read_monotonic_ns() -> int:
    """`time.monotonic_ns()`, or the LP clock in nanoseconds while a runtime is installed."""
    return _now_ns(_time.monotonic_ns)


def read_perf_counter_ns() -> int:
    """`time.perf_counter_ns()`, or the LP clock in nanoseconds while a runtime is installed."""
    return _now_ns(_time.perf_counter_ns)


#: `time`'s name -> the reader that stands for it where `from time import` bound it.
READERS = {
    "time": read_time,
    "monotonic": read_monotonic,
    "perf_counter": read_perf_counter,
    "time_ns": read_time_ns,
    "monotonic_ns": read_monotonic_ns,
    "perf_counter_ns": read_perf_counter_ns,
}

sys.modules[__name__].__class__ = _TimeShim
