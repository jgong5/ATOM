# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`datetime` for the modules whose current-time reads take the simulated clock.

This module stands for the `datetime` module (`import datetime`), and its
`datetime` for the `datetime.datetime` class (`from datetime import datetime`).
While an LP runtime is installed, `datetime.now(tz)` is the time at the LP clock
(`time_shim.read_time`) in `tz`, `today()` the local time there, and `utcnow()`
the naive UTC time there; while none is, each is the standard library's own.

Every other name is the standard library's, looked up on each read. The class
stand-in hands every other attribute read and every call to `datetime.datetime`,
and answers `isinstance` and `issubclass` for it, so a value built or returned
through it is a standard `datetime.datetime`.
"""

import datetime as _datetime

from compass.core import runtime as _clock
from compass.core import time_shim as _time_shim

_real = _datetime.datetime


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_datetime, name)


class _Forwarding(type):
    """The class stand-in's type: what the stand-in does not define is
    `datetime.datetime`'s."""

    def __getattr__(cls, name: str):
        return getattr(_real, name)

    def __call__(cls, *args, **kwargs):
        return _real(*args, **kwargs)

    def __instancecheck__(cls, value) -> bool:
        return isinstance(value, _real)

    def __subclasscheck__(cls, sub) -> bool:
        return issubclass(sub, _real)


def _read(real, tz, *args):
    # A real run calls the standard read itself, passed in as `time_shim` passes its clocks.
    if _clock.installed() is None:
        return real(*args)
    return _real.fromtimestamp(_time_shim.read_time(), tz)


class datetime(metaclass=_Forwarding):
    @staticmethod
    def now(tz=None):
        return _read(_real.now, tz, tz)

    @staticmethod
    def today():
        return _read(_real.today, None)

    @staticmethod
    def utcnow():
        return _read(_real.utcnow, _datetime.timezone.utc).replace(tzinfo=None)
