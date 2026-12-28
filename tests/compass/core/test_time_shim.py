# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.time_shim`: under a runtime the wall, monotonic and
performance clocks read the LP clock, the nanosecond forms and `clock_gettime`
included, as do the calendar reads given no time, and the CPU clocks stay real;
without one every name is `time`'s."""

import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from compass.core import hooks, runtime, time_shim
from compass.core.runfile import ENV

LP_NOW = 12.5
LP_NS = 12_500_000_000
NS_READS = ("time_ns", "monotonic_ns", "perf_counter_ns")
#: Each calendar read -> the arguments before its time, and a time as it takes one.
CALENDAR = {
    **dict.fromkeys(("ctime", "localtime", "gmtime"), ((), float)),
    "asctime": ((), time.localtime),
    "strftime": (("%Y-%m-%d %H:%M:%S",), time.localtime),
}


@pytest.fixture
def lp_clock(monkeypatch):
    """The LP clock at `LP_NOW`, in a zone where local time is not UTC."""
    with monkeypatch.context() as zone:
        zone.setenv("TZ", "Asia/Shanghai")
        time.tzset()
        runtime.install(SimpleNamespace(read_clock=lambda: LP_NOW))
        yield
        runtime.install(None)
    time.tzset()


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_the_nanosecond_reads_take_the_lp_clock(lp_clock):
    assert time_shim.monotonic_ns() == LP_NS
    assert [getattr(time_shim, name)() for name in NS_READS] == [LP_NS] * 3
    readers = [time_shim.READERS[name]() for name in NS_READS]
    assert readers == [LP_NS] * 3
    assert all(type(read) is int for read in readers)
    assert time_shim.READERS["monotonic"]() == LP_NOW


@pytest.mark.parametrize("clk_id", ["CLOCK_MONOTONIC", "CLOCK_REALTIME"])
def test_clock_gettime_takes_the_lp_clock_for_a_wall_or_monotonic_id(lp_clock, clk_id):
    clock = getattr(time, clk_id)
    assert time_shim.clock_gettime(clock) == LP_NOW
    assert time_shim.clock_gettime_ns(clock) == LP_NS


@pytest.mark.parametrize("name", CALENDAR)
def test_a_calendar_read_takes_the_lp_clock_only_when_given_no_time(lp_clock, name):
    before, of = CALENDAR[name]
    read, real = getattr(time_shim, name), getattr(time, name)
    assert read(*before) == real(*before, of(LP_NOW))
    assert read(*before, of(10**9)) == real(*before, of(10**9))
    if of is float:
        assert read(None) == real(LP_NOW)
    else:
        with pytest.raises(TypeError):
            read(*before, None)


def test_the_cpu_clocks_stay_real(lp_clock):
    before = time_shim.process_time_ns()
    thread = time_shim.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    _spin(0.05)
    assert time_shim.process_time_ns() - before > 10_000_000
    assert time_shim.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID) > thread
    assert time_shim.thread_time() != LP_NOW


def test_an_id_neither_wall_monotonic_nor_cpu_refuses(lp_clock):
    with pytest.raises(ValueError, match="clock_gettime"):
        time_shim.clock_gettime(-12345)


def test_without_a_runtime_every_name_is_the_standard_library_s():
    for name in (
        *("time", "monotonic", "perf_counter", *NS_READS),
        *("clock_gettime", "clock_gettime_ns", "process_time_ns", "thread_time"),
        *CALENDAR,
    ):
        assert getattr(time_shim, name) is getattr(time, name)
    assert abs(time_shim.READERS["monotonic_ns"]() - time.monotonic_ns()) < 10**9


def test_install_rebinds_a_listed_nanosecond_read(monkeypatch):
    monkeypatch.setenv(ENV, "run.json")
    held = [f for f in sys.meta_path if not isinstance(f, hooks._PostImport)]
    monkeypatch.setattr(sys, "meta_path", held)
    module = ModuleType("ns_reads")
    for name in NS_READS:
        setattr(module, name, getattr(time, name))
    monkeypatch.setitem(sys.modules, "ns_reads", module)
    hooks.install({"ns_reads": NS_READS})

    assert [getattr(module, name) for name in NS_READS] == [
        time_shim.READERS[name] for name in NS_READS
    ]
