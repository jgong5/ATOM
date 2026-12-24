# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A send floor stated while a trigger sent ahead of the frontend is unreached.

Under wide local grants a TAR's grant sends what lies below its ceiling ahead,
an HTTP request into the frontend among it. The frontend walks the request
only when a later step reaches its arrival, so a TAR it asks past the ceiling
before then states its floor without it: its earliest timer, as if no request
were on its way. The floor in force is no later than the request's arrival:
the engine is held to the frontend's own clock, and the request the frontend
sends its engine once it reaches the trigger is no send under the floor. A
message sent ahead on a channel that is no trigger, an engine's output, leaves
the floor as stated.
"""

import pytest

from compass.core.clock import TAR, ClockAuthority, LpId
from compass.core.clock.authority import PATH_SLACK_S
from compass.engines.atom.topology import single_engine_table

TRAFFIC, FRONTEND, ENGINE = LpId("traffic"), LpId("frontend"), LpId("engine")
HTTP, REQ = "traffic->frontend:http", "frontend->engine:request#dp0"
OUT = "engine->frontend:output#dp0"
IPC = 0.001
TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=IPC, stream_s=0.002)
#: The frontend's TAR past its ceiling, and the floor it states there.
TARGET, FLOOR = 1.5, 5.0


def _engine_lbts(ca) -> float:
    (row,) = [row for row in ca.lp_table() if row.lp == ENGINE]
    return min(term for _, term in row.row)


def _floor_stated_with(channel):
    """A message on `channel` arrives at the frontend at 0.3; the frontend's
    TAR(0.1) grant sends it ahead. The frontend then asks TAR(`TARGET`), past
    its ceiling and before it reached the message, stating `FLOOR`, and is
    granted it once the engine waits in TAR(3.0). Returns the authority."""
    ca = ClockAuthority(TABLE, ceilings=True, wide_ceilings=True)
    traffic_log = [(HTTP, 0, 0.3)] if channel == HTTP else []
    engine_log = [(OUT, 0, 0.3)] if channel == OUT else []
    ca.on_request(TRAFFIC, TAR, 2.0, traffic_log)
    ca.on_request(ENGINE, TAR, 1.0, engine_log)
    [(_, _, first)] = ca.on_request(FRONTEND, TAR, 0.1, [])
    assert first[channel] == [(0, 0.3)] and 0.3 < first.ceiling < TARGET
    ca.on_request(FRONTEND, TAR, TARGET, [], floor=FLOOR)
    granted = ca.on_request(ENGINE, TAR, 3.0, [])
    assert [(lp, g) for lp, g, _ in granted] == [(FRONTEND, TARGET)]
    return ca


def test_a_trigger_sent_ahead_and_unreached_caps_the_floor_the_frontend_states():
    ca = _floor_stated_with(HTTP)
    # The engine is held to the frontend's clock, not lifted to the floor.
    assert _engine_lbts(ca) == pytest.approx(TARGET + IPC - PATH_SLACK_S)
    # The frontend reached the request with its grant and hands it to its
    # engine at its clock: no send under the floor.
    ca.on_request(FRONTEND, TAR, TARGET + 0.1, [(REQ, 0, TARGET + IPC)])


def test_a_message_sent_ahead_on_no_trigger_leaves_the_floor_as_stated():
    ca = _floor_stated_with(OUT)
    assert _engine_lbts(ca) > TARGET + 2 * IPC
