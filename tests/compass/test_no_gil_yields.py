# SPDX-License-Identifier: MIT
"""A simulated engine's loop does not yield the GIL; under `GIL_YIELD_CHECK_ENV`,
or outside a run, it yields as ATOM's does.

The yield is ATOM's `EngineCore._postprocess`'s, after a step's outputs. Both
modules' `yield_gil` start as a stand-in that counts its calls, whatever an
earlier test's engine left there, and are put back after.
"""

import queue
from types import SimpleNamespace

import pytest
from installed_run import _run_file
from test_dp_member_step_end import collectives  # noqa: F401
from test_dp_slice import _deployment

from atom.model_engine import engine_core, pp_engine_core
from atom.model_engine.engine_core import EngineCore
from atom.utils.distributed import utils
from compass.core import clock_transport
from compass.core import runtime as clock
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run


@pytest.fixture
def yields(monkeypatch):
    calls = []

    def yield_gil():
        calls.append(1)

    for module in (engine_core, pp_engine_core):
        monkeypatch.setattr(module, "yield_gil", yield_gil)
    return calls


@pytest.mark.parametrize(
    "simulated, check, yielded", [(True, "", 0), (True, "1", 1), (False, "", 1)]
)
def test_only_a_simulated_engine_s_loop_without_the_check_does_not_yield(
    simulated, check, yielded, yields, monkeypatch, tmp_path, collectives  # noqa: F811
):
    for name in (compass_run.ENV, parity.ENV, compass_run.KEEP_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(compass_run.GIL_YIELD_CHECK_ENV, check)
    if simulated:
        monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path)))
        for module, name in [(compass_run, "_member"), (clock, "_installed")]:
            monkeypatch.setattr(module, name, None)
        monkeypatch.setattr(utils, "LP_OF_RANK", None, raising=False)
        monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    with compass_run.engine(_deployment()):
        pass
    engine = SimpleNamespace(
        _report_backlog=False,
        stream_output_queue=queue.Queue(),
        scheduler=SimpleNamespace(postprocess=lambda *a, **k: []),
    )
    EngineCore._postprocess(engine, [], None, None)
    assert len(yields) == yielded
    assert pp_engine_core.yield_gil is engine_core.yield_gil


def test_a_check_other_than_0_or_1_is_refused(yields, monkeypatch):
    monkeypatch.setenv(compass_run.GIL_YIELD_CHECK_ENV, "yes")
    with pytest.raises(ValueError, match="COMPASS_GIL_YIELD_CHECK='yes' is refused"):
        compass_run._no_gil_yields()
    engine_core.yield_gil()
    assert yields == [1] and pp_engine_core.yield_gil is engine_core.yield_gil
