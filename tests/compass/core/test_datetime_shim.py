# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.datetime_shim` through `compass.core.hooks.install`: a listed
`datetime`, the module or the class, reads the LP clock under a runtime and the
real one without, and everything else it exposes is the standard library's."""

import datetime
import importlib
import sys
from types import SimpleNamespace

import pytest

from compass.core import datetime_shim, hooks, runtime, time_shim
from compass.core.runfile import ENV

LP_NOW = 12.5
UTC = datetime.timezone.utc
CLASS_FORM = "from datetime import datetime, timezone\n"
MODULE_FORM = "import datetime\n"


@pytest.fixture
def listed(tmp_path, monkeypatch):
    """Import a throwaway module listed with `datetime` under a run, `install`
    called before its import or after it."""
    monkeypatch.setenv(ENV, "run.json")
    held = [f for f in sys.meta_path if not isinstance(f, hooks._PostImport)]
    monkeypatch.setattr(sys, "meta_path", held)
    monkeypatch.syspath_prepend(str(tmp_path))
    made = []

    def load(name, text, install_first=True):
        (tmp_path / f"{name}.py").write_text(text)
        importlib.invalidate_caches()
        made.append(name)
        if install_first:
            hooks.install({name: ("datetime",)})
        module = importlib.import_module(name)
        if not install_first:
            hooks.install({name: ("datetime",)})
        return module

    yield load
    for name in made:
        sys.modules.pop(name, None)


@pytest.fixture
def lp_clock():
    runtime.install(SimpleNamespace(read_clock=lambda: LP_NOW))
    yield
    runtime.install(None)


def test_the_class_form_reads_the_lp_clock_and_stands_for_the_class(listed, lp_clock):
    module = listed("dt_class", CLASS_FORM)

    assert module.datetime is datetime_shim.datetime
    stamp = module.datetime.now(module.timezone.utc).isoformat()
    assert stamp == "1970-01-01T00:00:12.500000+00:00"
    assert isinstance(datetime.datetime(2026, 1, 1, tzinfo=UTC), module.datetime)
    assert issubclass(datetime.datetime, module.datetime)
    assert not isinstance(datetime.date(2026, 1, 1), module.datetime)


@pytest.mark.parametrize("install_first", [True, False])
def test_the_module_form_reads_the_lp_clock(listed, lp_clock, install_first):
    module = listed("dt_module", MODULE_FORM, install_first)

    assert module.datetime is datetime_shim
    assert sys.modules["datetime"] is datetime
    now = module.datetime.datetime
    assert now.now(UTC).timestamp() == LP_NOW
    assert now.today().timestamp() == LP_NOW
    assert now.utcnow().tzinfo is None
    assert now.utcnow().replace(tzinfo=UTC).timestamp() == LP_NOW
    assert datetime.datetime.now(UTC).year > 1970


def test_each_read_takes_the_time_shim_s_wall_clock(lp_clock, monkeypatch):
    # The shim's own dict: setting an attribute on it sets it on `time`.
    monkeypatch.setitem(vars(time_shim), "read_time", lambda: 60.0)
    shim = datetime_shim.datetime

    assert shim.now(UTC).timestamp() == 60.0
    assert shim.today().timestamp() == 60.0
    assert shim.utcnow().replace(tzinfo=UTC).timestamp() == 60.0


def test_values_built_through_the_stand_ins_are_standard(lp_clock):
    shim = datetime_shim.datetime
    built = (
        shim(2026, 1, 1),
        shim.now(),
        shim.fromisoformat("2026-01-01T00:00:00"),
        shim.fromtimestamp(0),
        shim.strptime("2026", "%Y"),
        shim.combine(datetime.date(2026, 1, 1), datetime.time()),
    )

    assert all(type(value) is datetime.datetime for value in built)
    for name in ("min", "max", "resolution"):
        assert getattr(shim, name) == getattr(datetime.datetime, name)
    for name in ("date", "time", "timedelta", "timezone", "tzinfo", "MINYEAR"):
        assert getattr(datetime_shim, name) is getattr(datetime, name)


def test_without_a_runtime_the_reads_are_real():
    shim = datetime_shim.datetime
    real = datetime.datetime.now(UTC).timestamp()

    assert abs(shim.now(UTC).timestamp() - real) < 5
    assert abs(shim.today().timestamp() - real) < 5
