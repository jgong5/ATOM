# SPDX-License-Identifier: MIT
"""The router LP's worker order a deployment hands it (`compass_run.router_order`).

Each instance draws its server port at random (`serve._held_ports`), and the
router lists the workers its order names first, in that order, then the rest
by base URL and DP rank (atomesh's `worker_registry::fixed_order`, held by its
`compass_worker_order_test.rs`). A run file with no ``worker_order`` names
none, so which of two decode deployments is the router's first follows the
ports they drew: about half of 1P2D runs swap ``decode0`` and ``decode1``.
Under ``COMPASS_WORKER_ORDER_INDEX=1`` a side the run file leaves out is listed
in deploy instance order, then DP rank, and a port is only the router's
tie-break among workers no order names.
"""

import random

import pytest

from atom.compass import run as compass_run
from atom.compass.drive import serve

ONE_P_TWO_D = {"router_s": 1e-3, "decode_instances": 2}


def _router(listed: list, workers: list) -> list:
    """atomesh's order: the listed (URL, rank) pairs first, as listed, then the
    rest by URL, then rank."""
    at = {tuple(w): k for k, w in enumerate(listed)}
    return sorted(workers, key=lambda w: (at.get(tuple(w), len(listed)), w[0], w[1]))


def _draw(rng, run: dict) -> dict:
    """Each side's instance URLs, in instance order, on ports drawn as an
    instance draws its own: distinct, at random from `serve.SERVE_PORTS`."""
    n = {"P": run.get("prefill_instances", 1), "D": run.get("decode_instances", 1)}
    ports = iter(rng.sample(serve.SERVE_PORTS, n["P"] + n["D"]))
    return {s: [f"http://127.0.0.1:{next(ports)}" for _ in range(n[s])] for s in n}


def _decodes_first_to_last(run: dict, urls: dict) -> list:
    """The decode instances' indexes, in the router's order of their workers."""
    workers = [[u, r] for s in urls for u in urls[s] for r in range(compass_run._dp(run, s))]
    order = _router(compass_run.router_order(run, urls), workers)
    return [urls["D"].index(u) for u, r in order if u in urls["D"] and r == 0]


@pytest.fixture
def by_index(monkeypatch):
    monkeypatch.setenv(compass_run.WORKER_ORDER_INDEX_ENV, "1")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv(compass_run.WORKER_ORDER_INDEX_ENV, raising=False)


def test_off_the_router_s_first_decode_follows_the_ports_the_instances_drew(off):
    rng = random.Random(3720)
    seen = {}
    for _ in range(200):
        urls = _draw(rng, ONE_P_TWO_D)
        assert compass_run.router_order(ONE_P_TWO_D, urls) == []
        first = tuple(_decodes_first_to_last(ONE_P_TWO_D, urls))
        port = [int(u.rsplit(":", 1)[1]) for u in urls["D"]]
        assert first == ((0, 1) if port[0] < port[1] else (1, 0))
        seen[first] = seen.get(first, 0) + 1
    assert set(seen) == {(0, 1), (1, 0)}  # relabelled, run to run


def test_by_index_shuffled_port_draws_give_the_same_decode_order(by_index):
    rng = random.Random(3720)
    for _ in range(200):
        urls = _draw(rng, ONE_P_TWO_D)
        assert compass_run.router_order(ONE_P_TWO_D, urls) == [
            [urls["P"][0], 0],
            [urls["D"][0], 0],
            [urls["D"][1], 0],
        ]
        assert _decodes_first_to_last(ONE_P_TWO_D, urls) == [0, 1]


def test_by_index_each_instance_lists_its_dp_ranks_in_order(by_index):
    run = ONE_P_TWO_D | {"prefill_instances": 2, "decode_data_parallel_size": 2}
    urls = {"P": ["http://p:3", "http://p:1"], "D": ["http://d:9", "http://d:2"]}
    assert compass_run.router_order(run, urls) == [
        ["http://p:3", 0], ["http://p:1", 0],
        ["http://d:9", 0], ["http://d:9", 1], ["http://d:2", 0], ["http://d:2", 1],
    ]  # fmt: skip


@pytest.mark.parametrize("switch", ["off", "by_index"])
def test_a_run_file_s_worker_order_is_kept_and_by_index_fills_only_the_side_it_leaves_out(
    request, switch
):
    request.getfixturevalue(switch)
    run = ONE_P_TWO_D | {"worker_order": {"D": [[1, 0], [0, 0]]}}
    urls = {"P": ["http://p:5"], "D": ["http://d:7", "http://d:8"]}
    named = [["http://d:8", 0], ["http://d:7", 0]]
    rest = [["http://p:5", 0]] if switch == "by_index" else []
    assert compass_run.router_order(run, urls) == named + rest


def test_off_the_order_is_the_one_deploy_sh_built_before_the_switch(off):
    # deploy.sh's own expression before `router_order`, on the same inputs.
    rng = random.Random(7)
    for run in (
        ONE_P_TWO_D,
        ONE_P_TWO_D | {"worker_order": {"D": [[1, 0], [0, 0]]}},
        ONE_P_TWO_D | {"prefill_instances": 2, "worker_order": {"P": [[1, 0], [0, 0]]}},
    ):
        urls = _draw(rng, run)
        order = compass_run.worker_order(run)
        assert compass_run.router_order(run, urls) == [
            [urls[s][k], r] for s in order for k, r in order[s]
        ]
