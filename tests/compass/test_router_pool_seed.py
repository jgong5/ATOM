# SPDX-License-Identifier: MIT
"""COMPASS_ROUTER_POOL_SEED=auto: a point simulated alone starts with the router
pool its record's earlier traffic left (`router_pool_seed`)."""

import gzip
import json

import pytest

from atom.utils import compass_loop
from atom.utils.compass_loop import (
    ROUTER_POOL_SEED_ENV,
    ROUTER_POOL_SEED_POINT_ENV,
    ROUTER_POOL_SEED_RECORD_ENV,
    HttpChannel,
    RouterPool,
    router_pool_seed,
    router_pool_seed_spec,
)


def _segment(root, name, sends, ttft_ms=100.0):
    """A segment's client export: requests sent at `sends` (s on the client's
    monotonic clock), each with the time to first token `ttft_ms`."""
    art = root / name / "artifacts"
    art.mkdir(parents=True)
    with (
        open(art / "profile_export.jsonl", "w") as f,
        gzip.open(art / "profile_export_raw.jsonl.gz", "wt") as g,
    ):
        for i, t in enumerate(sends):
            md = {
                "conversation_id": f"{name}-{i}",
                "turn_index": 0,
                "benchmark_phase": "profiling",
                "request_start_ns": 0,
                "request_end_ns": 0,
            }
            f.write(
                json.dumps(
                    {
                        "metadata": md,
                        "metrics": {"time_to_first_token": {"value": ttft_ms}},
                    }
                )
                + "\n"
            )
            g.write(json.dumps({"metadata": md, "start_perf_ns": int(t * 1e9)}) + "\n")


@pytest.mark.parametrize("gap, want", [(49.8, 80), (50.1, 0)])
def test_the_seed_holds_the_last_segment_s_connections_while_idle_up_to_50_s(
    tmp_path, gap, want
):
    # Segment a: 80 requests at once, each busy 0.1 s; segment b's first send
    # `gap` s after a's connections went idle (cal b48: 49.8 s after b40, its 80
    # connections still pooled; b40 50.1 s after sp: none).
    _segment(tmp_path, "a", [10.0] * 80)
    _segment(tmp_path, "b", [10.1 + gap] * 96)
    seed = router_pool_seed(tmp_path, "b")
    assert len(seed) == want
    assert all(rel == pytest.approx(-gap) for rel, _ in seed)
    assert sorted(c for _, c in seed) == sorted(range(-80, 0))[:want] or want == 0


def test_the_seed_replays_reuse_last_first_and_the_idle_cap(tmp_path):
    # a: 3 at once (connections -1..-3); a2: 1 request 1 s later reuses the one
    # idled last; b: 2 s later. The cap of 2 idle keeps the first two returned.
    _segment(tmp_path, "a", [0.0, 0.0, 0.0])
    _segment(tmp_path, "a2", [1.0])
    _segment(tmp_path, "b", [3.0])
    assert len(router_pool_seed(tmp_path, "b")) == 3
    assert len(router_pool_seed(tmp_path, "b", max_idle=2)) == 2
    assert router_pool_seed(tmp_path, "a") == []
    with pytest.raises(ValueError, match="no segment"):
        router_pool_seed(tmp_path, "zz")


def test_a_seeded_pool_gives_the_seeded_connections_first(tmp_path, monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV

    _segment(tmp_path, "a", [10.0] * 3)
    _segment(tmp_path, "b", [40.0] * 5)
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.delenv(ROUTER_POOL_ENV, raising=False)
    monkeypatch.setenv(ROUTER_POOL_SEED_ENV, "auto")
    monkeypatch.setenv(ROUTER_POOL_SEED_RECORD_ENV, str(tmp_path))
    monkeypatch.setenv(ROUTER_POOL_SEED_POINT_ENV, "b")
    channel = HttpChannel(lambda *a: None, lambda scope: None)
    marks = [channel._connection(5.0, ("ch", i)) for i in range(5)]
    assert marks == [False, False, False, True, True]


def test_the_router_pool_seeds_at_its_first_take(monkeypatch):
    pool = RouterPool(50.0)
    pool.seed([(-49.0, -2), (-10.0, -1)], 100.0)
    assert pool.idle == [(51.0, -2), (90.0, -1)]
    assert pool.take(100.0) == (False, -1) and pool.take(100.0) == (False, -2)
    assert pool.take(100.0) == (True, 0)


@pytest.mark.parametrize(
    "env, ok",
    [
        ({}, None),
        ({ROUTER_POOL_SEED_ENV: "0"}, None),
        ({ROUTER_POOL_SEED_ENV: "auto"}, "refuse"),
        ({ROUTER_POOL_SEED_ENV: "yes"}, "refuse"),
    ],
)
def test_the_seed_switch(monkeypatch, env, ok):
    for k in (
        ROUTER_POOL_SEED_ENV,
        ROUTER_POOL_SEED_RECORD_ENV,
        ROUTER_POOL_SEED_POINT_ENV,
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    if ok == "refuse":
        with pytest.raises(ValueError, match=ROUTER_POOL_SEED_ENV):
            router_pool_seed_spec()
    else:
        assert router_pool_seed_spec() is None


def test_off_the_channel_seeds_nothing(monkeypatch):
    monkeypatch.delenv(ROUTER_POOL_SEED_ENV, raising=False)
    channel = HttpChannel(lambda *a: None, lambda scope: None)
    pool = RouterPool(50.0)
    channel._seed(pool, 0.0)
    assert pool.idle == [] and compass_loop.router_pool_seed_spec() is None
