# SPDX-License-Identifier: MIT
"""A prefill-decode run's ``relay`` term: a prefill response's time from
prefill's server to decode's app call through the router, beyond ``router_s``.

On w1 (pit2-p03-g08, #3720) P's last prefill step end to D's engine taking the
request in is p50 24 ms: the response carrying the prompt's token ids through
the router (~1.5 ms + 8-12 ns per byte of decode's request) and decode's API
server taking that body in (`http_intake`, ~1.2 ms + 12 ns/B). The term is
fitted by `step_linear_fit.fit_relay`; here it is read off the run file and
written on the relayed response as its service time, which decode's API
server loop charges (`tests/compass/test_compass_event_loop.py`), while the
relay send arrives at the channel's lookahead.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from compass.core.carriers import RELAY_SERVICE, relay_carried
from compass.core.loop import RELAY_LATENCY_ENV, _stamping, relay_latency
from compass.engines.atom import run as compass_run

TERM = {"fixed_s": 1.5e-3, "per_byte_s": 1e-6, "bytes": [100, 10**7]}
RELAY = "frontend-P->router:relay"


def write(tmp_path, monkeypatch, **run):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 1.0, **run}))
    monkeypatch.setenv(compass_run.ENV, str(path))


@pytest.mark.parametrize(
    "term",
    [
        {"fixed_s": 1e-3},
        {"fixed_s": -1e-3, "per_byte_s": 1e-8},
        {"fixed_s": 1e-3, "per_byte_s": 1e-8, "bytes": [10, 1]},
        {"fixed_s": 1e-3, "per_byte_s": 1e-8, "idle_s": 1e-3},
        {"fixed_s": 1e-3, "per_byte_s": 1e-8, "knot_bytes": 100},
        {"fixed_s": 1e-3, "per_byte_s": 1e-8, "per_byte_hi_s": 1e-9},
        {"fixed_s": 1e-3, "per_byte_s": 1e-8, "knot_bytes": 0, "per_byte_hi_s": 1e-9},
    ],
)
def test_a_relay_term_the_frontend_would_misread_is_refused(
    tmp_path, monkeypatch, term
):
    write(tmp_path, monkeypatch, router_s=2e-3, host={"relay": term})
    with pytest.raises(ValueError, match="host's relay is"):
        compass_run.spec()


def test_a_prefill_decode_run_reads_its_prefill_entry_s_relay_with_router_s(
    tmp_path, monkeypatch
):
    write(tmp_path, monkeypatch, router_s=2e-3, host={"relay": TERM})
    assert compass_run.relay() == (1.5e-3, 1e-6, 2e-3)
    write(tmp_path, monkeypatch, router_s=2e-3, host={})
    assert compass_run.relay() is None
    # A run that is not prefill-decode relays nothing.
    write(tmp_path, monkeypatch, host={"relay": TERM})
    assert compass_run.relay() is None
    monkeypatch.delenv(compass_run.ENV)
    assert compass_run.relay() is None


def stamped(body: bytes, relay, request=0, relay_b=None):
    """The arrival `_stamping` asks for a JSON response `body` sent on the
    relay, None for the channel's lookahead, and the body it sends, for a
    request of `request` bytes, the LP at 2 s and the lookahead 1 ms."""
    asked, sent = [], []
    lookahead = 1e-3

    def stamp_send(ch, at=None):
        asked.append(at)
        return (2.0 + lookahead if at is None else at), 0

    rt = SimpleNamespace(
        now=2.0,
        table=SimpleNamespace(lookahead=lambda ch: lookahead),
        stamp_send=stamp_send,
    )

    async def send(message):
        sent.append(message)

    async def go():
        relayed = _stamping(send, rt, RELAY, relay, [request], relay_b)
        head = [(b"content-type", b"application/json")]
        await relayed({"type": "http.response.start", "status": 200, "headers": head})
        await relayed({"type": "http.response.body", "body": body})

    asyncio.run(go())
    assert b'"compass"' in sent[-1]["body"]
    return asked[0], sent[-1]["body"]


def test_a_relayed_response_carries_its_relay_time_past_router_s_as_its_service():
    """Decode's request carries the client's request and the response's token
    ids: the relay takes the time of both bodies' bytes. It is written on the
    response for decode's loop to charge; the send itself arrives at the
    channel's lookahead, so relays in flight together queue on that loop."""
    ids = list(range(100_000, 101_000))
    body = json.dumps({"kv_transfer_params": {"x": 1}, "prompt_token_ids": ids})
    body = body.encode()
    took = 1.5e-3 + (4000 + len(body)) * 1e-6
    at, sent = stamped(body, (1.5e-3, 1e-6, 2e-3), 4000)
    assert at is None
    assert relay_carried(sent)[1] == pytest.approx(took - 2e-3)
    assert json.loads(sent)["kv_transfer_params"]["x"] == 1
    # Shorter than router_s, or no term: no service, and the body as before.
    for relay in ((1e-4, 1e-9, 2e-3), None):
        at, sent = stamped(body, relay)
        assert at is None and relay_carried(sent)[1] == 0.0
        assert RELAY_SERVICE.encode() not in sent


def test_a_relay_term_with_a_knot_prices_the_bytes_above_it_at_its_own_rate(
    tmp_path, monkeypatch
):
    """``knot_bytes`` and ``per_byte_hi_s`` (both or neither) make the bytes
    part piecewise-linear: ``per_byte_s`` a byte up to the knot, then
    ``per_byte_hi_s``; a term without them prices every byte at ``per_byte_s``."""
    write(tmp_path, monkeypatch, router_s=2e-3, host={"relay": TERM})
    plain = compass_run.relay_bytes()
    assert plain(9000) == 9000 * 1e-6
    term = {**TERM, "knot_bytes": 5000, "per_byte_hi_s": 2e-7}
    write(tmp_path, monkeypatch, router_s=2e-3, host={"relay": term})
    assert compass_run.relay() == (1.5e-3, 1e-6, 2e-3)
    knotted = compass_run.relay_bytes()
    assert knotted(4000) == pytest.approx(4000 * 1e-6)
    assert knotted(9000) == pytest.approx(5000 * 1e-6 + 4000 * 2e-7)
    body = json.dumps(
        {
            "kv_transfer_params": {"x": 1},
            "prompt_token_ids": list(range(100_000, 101_000)),
        }
    )
    body = body.encode()
    n = 4000 + len(body)
    at, sent = stamped(body, compass_run.relay(), 4000, knotted)
    took = 1.5e-3 + 5000 * 1e-6 + (n - 5000) * 2e-7
    assert at is None and relay_carried(sent)[1] == pytest.approx(took - 2e-3)
    # No relay, no bytes part.
    write(tmp_path, monkeypatch, host={"relay": term})
    assert compass_run.relay_bytes() is None


def test_under_relay_latency_the_relay_time_past_router_s_delays_its_arrival(
    monkeypatch,
):
    """COMPASS_RELAY_LATENCY=1: the relay's time past ``router_s`` is its
    latency. The send arrives that much after the channel's lookahead and
    carries no service time, so decode's loop takes it in at its own intake
    alone, and relays in flight together overlap that time (CAL pb64: decode's
    app calls ~0.9 ms apart, its ``http_intake`` gap, not 2.4 ms)."""
    monkeypatch.setenv(RELAY_LATENCY_ENV, "1")
    ids = list(range(100_000, 101_000))
    body = json.dumps({"kv_transfer_params": {"x": 1}, "prompt_token_ids": ids})
    body = body.encode()
    took = 1.5e-3 + (4000 + len(body)) * 1e-6
    at, sent = stamped(body, (1.5e-3, 1e-6, 2e-3), 4000)
    # The LP at 2 s, the channel's lookahead 1 ms, then the relay's time.
    assert at == pytest.approx(2.0 + 1e-3 + (took - 2e-3))
    assert relay_carried(sent)[1] == 0.0 and RELAY_SERVICE.encode() not in sent
    assert json.loads(sent)["kv_transfer_params"]["x"] == 1
    # Shorter than router_s, or no term: the channel's lookahead alone.
    for relay in ((1e-4, 1e-9, 2e-3), None):
        at, sent = stamped(body, relay)
        assert at is None and relay_carried(sent)[1] == 0.0


@pytest.mark.parametrize("value", [None, "", "0"])
def test_relay_latency_off_writes_the_service_as_before(monkeypatch, value):
    """Unset, empty or 0: off, and the relayed response carries its service
    time, its send arriving at the channel's lookahead (the switch's
    off-identity)."""
    if value is None:
        monkeypatch.delenv(RELAY_LATENCY_ENV, raising=False)
    else:
        monkeypatch.setenv(RELAY_LATENCY_ENV, value)
    assert relay_latency() is False
    body = json.dumps({"kv_transfer_params": {"x": 1}}).encode()
    at, sent = stamped(body, (1.5e-3, 1e-6, 2e-3), 4000)
    assert at is None
    assert relay_carried(sent)[1] == pytest.approx(
        1.5e-3 + (4000 + len(body)) * 1e-6 - 2e-3
    )


def test_a_relay_latency_value_other_than_0_1_or_fixed_is_refused(monkeypatch):
    monkeypatch.setenv(RELAY_LATENCY_ENV, "yes")
    with pytest.raises(ValueError, match="it takes 0, 1 or fixed"):
        relay_latency()
    monkeypatch.setenv(RELAY_LATENCY_ENV, "1")
    assert relay_latency() is True
    monkeypatch.setenv(RELAY_LATENCY_ENV, "fixed")
    assert relay_latency() == "fixed"


def test_under_relay_latency_fixed_only_the_fixed_part_is_latency(monkeypatch):
    """COMPASS_RELAY_LATENCY=fixed: the relay's fixed part past ``router_s``
    delays the send's arrival; its per-byte part stays the service decode's
    loop charges (uvicorn takes the relayed body in on that loop as it
    arrives). A lone relay's time is unchanged."""
    monkeypatch.setenv(RELAY_LATENCY_ENV, "fixed")
    ids = list(range(100_000, 101_000))
    body = json.dumps({"kv_transfer_params": {"x": 1}, "prompt_token_ids": ids})
    body = body.encode()
    at, sent = stamped(body, (3e-3, 1e-6, 2e-3), 4000)
    assert at == pytest.approx(2.0 + 1e-3 + (3e-3 - 2e-3))
    assert relay_carried(sent)[1] == pytest.approx((4000 + len(body)) * 1e-6)
    # A fixed part below router_s delays nothing; the bytes still serve.
    at, sent = stamped(body, (1.5e-3, 1e-6, 2e-3), 4000)
    assert at is None
    assert relay_carried(sent)[1] == pytest.approx(
        1.5e-3 + (4000 + len(body)) * 1e-6 - 2e-3
    )


def early(lines, target, relay=None, request=0):
    """The stamps `_stamping` asks for and the bodies it sends for an
    early-handoff answer of NDJSON `lines`, its relay reaching LP `target`,
    under the relay term `relay` for a request of `request` bytes."""
    asked, sent = [], []

    def stamp_send(ch, at=None):
        asked.append(ch)
        return 2.001, len(asked) - 1

    rt = SimpleNamespace(
        now=2.0,
        table=SimpleNamespace(
            lookahead=lambda ch: 1e-3,
            channel=lambda ch: SimpleNamespace(target=SimpleNamespace(name=target)),
        ),
        stamp_send=stamp_send,
    )

    async def send(message):
        sent.append(message)

    async def go():
        relayed = _stamping(send, rt, RELAY, relay, [request])
        head = [
            (b"content-type", b"application/x-ndjson"),
            (b"x-atom-pd-early-handoff", b"1"),
        ]
        await relayed({"type": "http.response.start", "status": 200, "headers": head})
        for line in lines:
            await relayed(
                {"type": "http.response.body", "body": line, "more_body": True}
            )
        await relayed({"type": "http.response.body", "body": b"", "more_body": False})

    asyncio.run(go())
    return asked, [m["body"] for m in sent[1:]]


def test_an_early_handoff_stamps_its_answer_and_for_the_router_lp_its_end():
    """Line 1, prefill's answer, is stamped as a relayed response is; line 2,
    prefill's end, gets a stamp of its own where the relay reaches LP router,
    which holds it, and leaves as it is where it goes to decode's frontend."""
    answer = json.dumps({"kv_transfer_params": {"transfer_id": "early-1"}})
    done = {"atom_pd_prefill_done": {"ok": True, "finish_reason": "length"}}
    lines = [answer.encode() + b"\n", json.dumps(done).encode() + b"\n"]
    asked, (first, second, last) = early(lines, "router")
    assert asked == [RELAY, RELAY] and last == b""
    assert first.endswith(b"\n") and second.endswith(b"\n")
    assert json.loads(first)["kv_transfer_params"] == {
        "transfer_id": "early-1",
        "compass": "a:2.001;s:0",
    }
    assert json.loads(second) == {
        **done,
        "kv_transfer_params": {"compass": "a:2.001;s:1"},
    }
    asked, (first, second, _) = early(lines, "frontend-D")
    assert asked == [RELAY] and second == lines[1]


def test_an_early_answer_takes_the_relay_term_as_a_json_response_does():
    """Line 1 is the relayed response: its relay's time past ``router_s``,
    over the request's bytes and its own, is its service as a JSON answer's."""
    answer = json.dumps({"kv_transfer_params": {"transfer_id": "early-1"}}).encode()
    relay = (1.5e-3, 1e-6, 2e-3)
    _, (first, _) = early([answer + b"\n"], "router", relay, 4000)
    _, whole = stamped(answer, relay, 4000)
    service = relay_carried(first.rstrip(b"\n"))[1]
    assert (
        service
        == relay_carried(whole)[1]
        == pytest.approx(1.5e-3 + (4000 + len(answer)) * 1e-6 - 2e-3)
    )
