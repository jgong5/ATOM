# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A send floor (``COMPASS_SEND_FLOOR=1``) on a simulated frontend's loop holds
a trigger released to it unsettled, and its floor at its clock, until the
request the trigger carries reaches its engine through an engine manager's
``add_request``. Off, nothing settles there; any value but 0 or 1 is refused."""

import math
from types import SimpleNamespace

import pytest

from atom.model_engine import engine_core_mgr
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.loop import SEND_FLOOR_ENV, CompassEventLoop
from compass.core.runtime import LPRuntime
from compass.engines.atom.topology import single_engine_table

TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
FRONTEND = LpId("frontend")
#: The engine managers whose own ``add_request`` sends a request to its engine.
MANAGERS = (engine_core_mgr.CoreManager, engine_core_mgr.DisaggCoreManager)
TRIGGER = ("traffic->frontend:http", 0)


@pytest.fixture
def make_loop(monkeypatch):
    """Make a frontend's loop on its own runtime, once the test has set the
    switch; each engine manager's ``add_request`` is a stand-in that records
    its send, and the managers' own are back after the test."""
    sent, made = [], []
    for cls in MANAGERS:

        def add_request(self, seqs, name=cls.__name__):
            sent.append(name)
            return len(seqs)

        monkeypatch.setattr(cls, "add_request", add_request)
    conn = SimpleNamespace(send=lambda *a: None, recv=lambda: None)
    rt = LPRuntime(FRONTEND, TABLE, conn)
    monkeypatch.setattr(clock, "_installed", rt)

    def make():
        made.append(CompassEventLoop())
        return made[-1], sent

    yield make
    for loop in made:
        loop.rt.now = math.inf  # a runtime leaves its loop at the +inf grant
        loop.close()


def _send_with_trigger(loop) -> None:
    """Send a request through every engine manager in the task its released
    trigger, `TRIGGER`, belongs to."""
    loop.unsettled.add(TRIGGER)
    token = compass_loop._TRIGGER.set(TRIGGER)
    try:
        for cls in MANAGERS:
            assert cls.add_request(object(), ["seq"]) == 1
    finally:
        compass_loop._TRIGGER.reset(token)


def test_a_send_floor_settles_a_trigger_once_its_request_reaches_the_engine(
    monkeypatch, make_loop
):
    monkeypatch.setenv(SEND_FLOOR_ENV, "1")
    loop, sent = make_loop()
    loop.unsettled.add(TRIGGER)
    assert loop.send_floor() == loop.rt.now
    _send_with_trigger(loop)
    assert sent == [cls.__name__ for cls in MANAGERS]
    assert TRIGGER not in loop.unsettled and loop.send_floor() > loop.rt.now


@pytest.mark.parametrize("value", [None, "0", ""])
def test_without_a_send_floor_the_engine_send_settles_nothing(
    monkeypatch, make_loop, value
):
    if value is None:
        monkeypatch.delenv(SEND_FLOOR_ENV, raising=False)
    else:
        monkeypatch.setenv(SEND_FLOOR_ENV, value)
    loop, sent = make_loop()
    _send_with_trigger(loop)
    assert sent == [cls.__name__ for cls in MANAGERS] and TRIGGER in loop.unsettled


@pytest.mark.parametrize("value", ["true", "2", "off"])
def test_a_send_floor_set_to_anything_but_0_or_1_is_refused(
    monkeypatch, make_loop, value
):
    monkeypatch.setenv(SEND_FLOOR_ENV, value)
    with pytest.raises(ValueError, match=f"{SEND_FLOOR_ENV}={value!r} is refused"):
        make_loop()
