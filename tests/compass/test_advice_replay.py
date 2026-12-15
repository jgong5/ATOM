# SPDX-License-Identifier: MIT
"""The AgentX replay: a traces file's context chains, the lanes `client.sh
--agentx` sends them on, and the prefix caches the router's policy places the
lanes' sessions on."""

import itertools
import json
import subprocess
import sys

import pytest
from test_client_sh import SIM, TREE, _client, _setup

from compass.tools.advice import replay
from compass.tools.advice.replay import BLOCK, WARMUP


def _traces(tmp_path, *traces):
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in traces))
    return replay.chains(path)


def _one_chain(idle, n=600):
    """A trace whose request k extends one chain to k + 1 blocks, each answered
    in 1 s and followed by `idle` seconds."""
    rows = [
        {"t": k * (1 + idle), "in": BLOCK * (k + 1), "out": 8, "api_time": 1}
        | {"hash_ids": list(range(k + 1))}
        for k in range(n)
    ]
    return {"id": f"i{idle}", "block_size": BLOCK, "requests": rows}


def test_the_lanes_follow_client_sh_agentx_flags(tmp_path):
    out, env = _setup(tmp_path, SIM)
    done = _client(out, "--agentx", "--concurrency", "3", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    argv = json.loads((tmp_path / "seen.json").read_text())[0]
    flags = {
        "--trajectory-start-min-ratio": replay.START_MIN,
        "--trajectory-start-max-ratio": replay.START_MAX,
        "--trace-idle-gap-cap-seconds": replay.IDLE_CAP_S,
        "--warmup-requests-per-lane": WARMUP,
        "--benchmark-duration": replay.DURATION_S,
    }
    assert {f: float(argv[argv.index(f) + 1]) for f in flags} == flags


def test_a_request_extends_the_chain_its_prompt_starts_with_or_branches(tmp_path):
    sub = {"t": 7, "in": 192, "out": 1, "hash_ids": [1, 9, 9]}
    rows = [
        {"t": 0, "in": 128, "out": 1, "hash_ids": [1, 2], "api_time": 2},
        {"t": 5, "in": 192, "out": 1, "hash_ids": [1, 2, 3]},
        {"type": "subagent", "requests": [sub]},
        {"t": 9, "in": 64, "out": 1, "hash_ids": [7]},
        {"t": 9.5, "type": "tool"},
    ]
    (got,) = _traces(tmp_path, {"id": "a", "block_size": BLOCK, "requests": rows})
    assert [(r.t, r.chain, r.parent, r.shared) for r in got] == [
        (0, 0, -1, 0),
        (5, 0, 0, 2),
        (7, 2, 0, 1),
        (9, 3, -1, 0),
    ]
    assert (got[0].end, got[1].blocks) == (2, 3)


@pytest.mark.parametrize(
    "trace, refusal",
    [
        ({"block_size": BLOCK, "requests": [{"t": 0, "in": 1, "out": 1}]}, "hash_ids"),
        ({"block_size": 16, "requests": []}, "block_size 16"),
    ],
)
def test_a_trace_the_replay_cannot_chain_is_refused_by_name(tmp_path, trace, refusal):
    with pytest.raises(ValueError, match=rf"traces.jsonl: trace t has .*{refusal}"):
        _traces(tmp_path, {"id": "t"} | trace)


def test_one_seed_gives_one_replay_whose_lanes_warm_then_count(tmp_path):
    traces = _traces(tmp_path, _one_chain(2, n=3), _one_chain(3, n=5))
    lanes = replay.lanes(traces, 4, seed=1)
    assert lanes == replay.lanes(traces, 4, seed=1) != replay.lanes(traces, 4, seed=2)
    firsts, recycled = [], []
    for lane in range(4):
        mine = [e for e in lanes.events if e.lane == lane]
        assert not any(e.counted for e in mine[:WARMUP])
        assert any(e.counted for e in mine)
        firsts.append(mine[0].request.isl)
        recycled += [
            b.request.t
            for a, b in itertools.pairwise(mine)
            if b.trajectory != a.trajectory
        ]
    assert recycled and set(recycled) == {0}
    assert lanes.prompt == sum(firsts) / 4


@pytest.mark.parametrize("idle, z", [(50, 50), (1000, replay.IDLE_CAP_S)])
def test_z_is_the_mean_idle_each_cut_to_the_cap(tmp_path, idle, z):
    lanes = replay.lanes(_traces(tmp_path, _one_chain(idle)), 2)
    span = 599 * (1 + idle) + 1
    for lane in range(2):
        first = next(e for e in lanes.events if e.lane == lane).request
        assert replay.START_MIN * span <= first.t <= replay.START_MAX * span + 1 + idle
    assert (lanes.idle, lanes.osl) == (z, 8)


@pytest.mark.parametrize(
    "policy, threshold, concurrency, sessions",
    [
        ("cache_aware", 0.3, 4, [2, 2]),
        ("cache_aware", 0.3, 7, [1, 2, 2, 2]),
        ("cache_aware", 1, 4, [4, 4]),
        ("random", 0, 4, [4, 4]),
    ],
)
def test_the_policy_keeps_a_session_on_one_cache_or_spreads_it(
    tmp_path, policy, threshold, concurrency, sessions
):
    lanes = replay.lanes(_traces(tmp_path, _one_chain(50)), concurrency)
    caches = replay.caches(lanes, [1e9] * len(sessions), policy, threshold)
    assert [c.sessions for c in caches] == sessions
    assert sum(c.requests for c in caches) == sum(e.counted for e in lanes.events)
    # A session kept on one cache finds its whole chain but the newest block.
    kept = all(c.hits == c.tokens - BLOCK * c.requests for c in caches)
    assert kept == (policy == "cache_aware" and threshold < 1)


def test_an_lru_evicts_a_chain_s_tail_and_hits_the_prefix_it_keeps(tmp_path):
    lanes = replay.lanes(_traces(tmp_path, _one_chain(50)), 1)
    (kept,) = replay.caches(lanes, [2 * BLOCK], "cache_aware", 0.3)
    (none,) = replay.caches(lanes, [0], "round_robin", 0)
    assert (kept.hits, none.hits) == (2 * BLOCK * kept.requests, 0)
    assert kept.hit == kept.hits / kept.tokens < 0.1


@pytest.mark.parametrize(
    "policy", ["dp_sticky", "power_of_two", "prefix_hash", "agentic"]
)
def test_a_policy_the_replay_cannot_place_is_refused_by_name(tmp_path, policy):
    lanes = replay.lanes(_traces(tmp_path, _one_chain(5)), 1)
    with pytest.raises(ValueError, match=f"router policy {policy}: "):
        replay.caches(lanes, [1e9], policy, 0.3)


def test_the_replay_imports_nothing_of_atom_or_its_adapter():
    probe = (
        "import sys, compass.tools.advice.replay; print([m for m in sys.modules"
        " if m.split('.')[0] == 'atom' or m.startswith('compass.engines')])"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=TREE,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.stdout.strip() == "[]", done.stderr
