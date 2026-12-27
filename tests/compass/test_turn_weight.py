# SPDX-License-Identifier: MIT
"""``COMPASS_HTTP_TURN_SIZE_WEIGHT`` (atom.utils.compass_loop): how much a body's size weighs in the order of the turns."""
import asyncio

import pytest
from test_compass_event_loop import *  # noqa: F401,F403  (its fixtures and helpers)
from test_compass_event_loop import _burst, _intake_run_file, api_server
from atom.utils import compass_loop


@pytest.mark.parametrize(
    "weight, order",
    [(None, [1, 3, 0, 2]), ("", [1, 3, 0, 2]), ("1", [1, 3, 0, 2]), ("0", [0, 1, 3, 2]), ("2", [1, 3, 0, 2]), ("0.1", [1, 0, 3, 2])],
)
def test_the_weight_orders_the_turns_and_charges_nothing(run, monkeypatch, tmp_path, weight, order):
    # One instant; bodies of 3000, 1000, 2000 and 1500 bytes. A jitter is a body's extra bytes and weighs with it: request 2
    # counts as 3800. The weight scales every body alike, so within one instant any weight > 0 keeps the order of the sizes ...
    sizes, jit = [3000, 1000, 2000, 1500], {0: 0.0, 1: 0.0, 2: 1800.0, 3: 0.0}
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    if weight is None:
        monkeypatch.delenv(compass_loop.TURN_WEIGHT_ENV, raising=False)
    else:
        monkeypatch.setenv(compass_loop.TURN_WEIGHT_ENV, weight)
    if weight in ("0.1", "0"):
        order = [1, 3, 0, 2] if weight == "0.1" else [0, 1, 2, 3]  # ... and at 0 the sizes order nothing: seq order
    entered = []

    async def app(scope, receive, send):
        entered.append((api_server._tracestate_stamp(scope)[1], asyncio.get_running_loop().time()))

    arrival = _burst(run, monkeypatch, 4, app, sizes, jitters=jit)
    at, t = [], arrival
    for seq in order:
        t += fixed + per_byte * sizes[seq]
        at.append(t)
    assert [seq for seq, _ in entered] == order
    assert [t for _, t in entered] == pytest.approx(at)  # each is charged its own body, whatever the weight


def test_two_arrivals_the_weight_lets_the_later_small_body_pass(monkeypatch, tmp_path):
    # Request a: at 0 s, 5000 bytes. Request b: 3 ms later, 1000 bytes. Ready at weight 1: a 7 ms, b 6 ms (b first); at 0.5: a 4.5, b 5.5
    # (a first). The rule itself, on `HttpChannel._ready`.
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-6))

    class Reading:
        def __init__(self, n):
            self.n = n

        def cancelled(self):
            return False

        def exception(self):
            return None

        def result(self):
            return [{"type": "http.request", "body": b"x" * self.n}]

    def ready(weight, arrival, n):
        if weight is None:
            monkeypatch.delenv(compass_loop.TURN_WEIGHT_ENV, raising=False)
        else:
            monkeypatch.setenv(compass_loop.TURN_WEIGHT_ENV, weight)
        ch = compass_loop.HttpChannel(None, None)
        loop = asyncio.new_event_loop()
        try:
            f = loop.create_future()
            ch._ready(f, arrival, 0.0, 0.0, Reading(n))
            return f.result()
        finally:
            loop.close()

    assert ready(None, 0.0, 5000) == ready("1", 0.0, 5000) == 0.0 + 0.0 + 2e-3 + 1e-6 * (5000 + 0.0)
    assert ready("1", 0.0, 5000) > ready("1", 3e-3, 1000)
    assert ready("0.5", 0.0, 5000) < ready("0.5", 3e-3, 1000)
    assert ready("2", 0.0, 5000) == pytest.approx(2e-3 + 2 * 5e-3)


@pytest.mark.parametrize("raw", ["-1", "nan", "inf", "two"])
def test_a_weight_that_is_no_factor_is_refused(monkeypatch, raw):
    monkeypatch.setenv(compass_loop.TURN_WEIGHT_ENV, raw)
    with pytest.raises(ValueError, match=compass_loop.TURN_WEIGHT_ENV):
        compass_loop.turn_size_weight()
