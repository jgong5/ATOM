# SPDX-License-Identifier: MIT
"""COMPASS_ROUTER_QUEUE's run-file entry (`compass.tools.drive.router_queue`,
wuhuikx/LLM-Booster#752): frozen from the switch with bench 3's servers and CPU terms, refused
where there is no router LP to queue in, and under a chunked transfer. The queue
itself is the router LP's (`atom/mesh/src/compass_router.rs`, its `queue_tests`)."""

import pytest

from compass.tools.drive import router_queue


def test_the_router_queue_entry_is_frozen_from_the_switch():
    run = {"router_s": 0.0015, "router_in_s": 9e-6}
    assert router_queue.build_entry(run, {}) is None
    assert router_queue.build_entry(run, {"COMPASS_ROUTER_QUEUE": "0"}) is None
    e = router_queue.build_entry(run, {"COMPASS_ROUTER_QUEUE": "1"})
    assert e["workers"] == 32 and e["mode"] == "wait" and e["router_s"] == 0.0015
    assert e["request_s"][1] + e["relay_s"][1] == pytest.approx(19.2e-9)
    assert e["request_s"][0] + e["relay_s"][0] == pytest.approx(0.36e-3)
    assert e["prepare"] == {"servers": 32, "queue": 320, "s": [0.241e-3, 2.984e-9]}
    r = router_queue.build_entry(
        run, {"COMPASS_ROUTER_QUEUE": "1", "COMPASS_ROUTER_QUEUE_MODE": "replace"}
    )
    assert r["mode"] == "replace"


def test_the_router_queue_refuses_a_chunked_transfer():
    """Under a chunked transfer the router sends decode its copy itself, with
    no relay, so the queue would hold none of the relay's CPU: refused by name."""
    from compass.engines.atom import run as compass_run

    run = {"router_s": 0.0015, "router_in_s": 9e-6, compass_run.KV_CHUNKED: True}
    assert router_queue.build_entry(run, {}) is None
    with pytest.raises(ValueError, match=r"chunked transfer \(kv_chunked\)"):
        router_queue.build_entry(run, {"COMPASS_ROUTER_QUEUE": "1"})


def test_the_router_queue_needs_a_router_lp():
    with pytest.raises(ValueError, match="has none"):
        router_queue.build_entry({"router_s": 0.0015}, {"COMPASS_ROUTER_QUEUE": "1"})
    with pytest.raises(ValueError, match="wait or replace"):
        router_queue.build_entry(
            {"router_s": 0.0015, "router_in_s": 9e-6},
            {"COMPASS_ROUTER_QUEUE": "1", "COMPASS_ROUTER_QUEUE_MODE": "fifo"},
        )
