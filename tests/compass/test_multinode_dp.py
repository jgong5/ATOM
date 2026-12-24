# SPDX-License-Identifier: MIT
"""A simulated run of a multi-node data-parallel group, on a standalone authority.

Two process trees on one host stand in for two nodes: each runs ATOM's API
server at ``-tp 2 --enable-dp-attention --data-parallel-size 2
--data-parallel-size-local 1``, so each owns two of the four DP ranks. The
coordinator, global rank 0's, is the one frontend LP. The worker node runs no
frontend LP, and its engines join the engine LP as members ``dp2`` and ``dp3``
over TCP. Every process names the authority with ``--compass-clock-endpoint``.
Each node's server starts under `compass.engines.atom.drive.on_arch`, as
`test_vertical_slice.server_command` starts one.

The run tests skip as `test_vertical_slice`'s do; the rest run anywhere.
"""

import copy
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from capabilities import ROOFLINE, ROOFLINE_MACHINE, capability, cost_overrides
from test_dp_slice import DP_MACHINE, MAX_TOKENS, Requests, _deployment
from test_vertical_slice import (
    CONSTANT,
    MODEL,
    NEEDS_A_RUN,
    TREE,
    WALL_S,
    _run_file,
    publish_entry_on_arch,
    server_command,
)

from atom.config import ParallelConfig
from atom.model_engine.engine_core_mgr import CoreManager
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.cost.records import read
from compass.engines.atom import run as compass_run
from compass.engines.atom.detect.scenario import check_run
from compass.engines.atom.runner import COMPASS_RUNNER_QUALNAME
from tests.compass.held_ports import held_ports

DP = 4
#: The slice's machine.
MACHINE = copy.deepcopy(DP_MACHINE)


def _ports():
    """The clock, DP master, DP base and two server ports, held with the
    master's engine sockets, 100 above it."""
    return held_ports(5, lambda p: range(p[1] + 100, p[1] + 100 + 3 * DP))


def _wait_listening(endpoint: str, alive) -> None:
    """Until the authority at `endpoint` accepts, while `alive()` holds."""
    deadline = time.monotonic() + WALL_S
    while True:
        try:
            socket.create_connection(
                ("127.0.0.1", int(endpoint.rpartition(":")[2]))
            ).close()
            return
        except ConnectionRefusedError:
            assert alive(), "the authority exited before it listened"
            assert time.monotonic() < deadline, f"no authority in {WALL_S} s"
            time.sleep(0.05)


def run_two_trees(out: Path, seed: str, backend=CONSTANT, machine=MACHINE) -> dict:
    """One run: the authority, then each node's API server, each its own tree,
    priced by `backend` on `machine` (`cost_overrides`)."""
    out.mkdir()
    with _ports() as (clock_port, master_port, base_port, *ports):
        endpoint = f"tcp://127.0.0.1:{clock_port}"
        run_file = _run_file(
            out,
            clock_endpoint=endpoint,
            data_parallel_size=DP,
            **cost_overrides(backend, machine),
        )
        env = dict(
            os.environ,
            PYTHONHASHSEED=seed,
            PYTHONPATH=str(TREE),
            AITER_LOG_LEVEL="WARNING",
            ATOM_COMPASS_PARITY_RECORD=str(out / "parity"),
        )
        clock_flag = ["--compass-clock-endpoint", endpoint]
        common = [
            *("--model", MODEL, "--host", "127.0.0.1", "-tp", "2"),
            *("--enable-dp-attention", "--enforce-eager", "--max-model-len", "2048"),
            *("--data-parallel-size", "2", "--data-parallel-size-local", "1"),
            *("--data-parallel-master-port", str(master_port)),
            *("--data-parallel-base-port", str(base_port)),
            *clock_flag,
        ]
        publish_entry_on_arch(out / "store", machine, common, env)
        procs = []

        def start(name, argv):
            with open(out / f"{name}.log", "w") as log:
                procs.append(
                    subprocess.Popen(
                        argv,
                        cwd=TREE,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            return procs[-1]

        compass = ["--compass-run", str(run_file), *clock_flag]
        authority = start(
            "authority", [sys.executable, "-m", "compass.engines.atom.run", *compass]
        )
        watchdog = threading.Timer(WALL_S, lambda: [p.kill() for p in procs])
        watchdog.start()
        try:
            _wait_listening(endpoint, lambda: authority.poll() is None)
            for node, port in enumerate(ports):
                rank = ["--data-parallel-rank", str(node), "--server-port", str(port)]
                start(f"node{node}", server_command([*common, *rank], run_file))
            traffic = Requests(json.loads(run_file.read_text()), ports[0], procs[1])
            traffic.run()
            codes = [p.wait(timeout=120) for p in procs]
        finally:
            watchdog.cancel()
            for p in procs:
                if p.poll() is None:
                    p.kill()
    logs = {f.name: f.read_text()[-3000:] for f in sorted(out.glob("*.log"))}
    assert codes == [0, 0, 0], f"exit codes {codes}:\n{logs}"
    return {
        "out": out,
        "events": traffic.events,
        "handed_in": sorted(f.name for f in out.glob(compass_run.LP_FILE.format("*"))),
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("multinode_dp")
    return [run_two_trees(root / f"seed{seed}", seed) for seed in ("1", "2")]


@NEEDS_A_RUN
@capability("multinode_dp")
def test_two_trees_of_two_ranks_meet_every_scenario_check(runs):
    run = runs[0]
    print(f"\n{(run['out'] / compass_run.STEP_TABLE_FILE).read_text()}")
    failed = check_run(
        [r["out"] for r in runs],
        MAX_TOKENS,
        [line for _, line in run["events"]],
        {"engine": run["out"] / "parity"},
    )
    assert not failed, "\n".join(failed)
    assert run["handed_in"] == sorted(
        compass_run.LP_FILE.format(n)
        for n in ["frontend"] + [f"engine.dp{r}" for r in range(DP)]
    )
    # The worker node's ranks served requests too.
    steps = read(run["out"] / "parity")
    assert all(any(s["batch"] for s in steps[rank]) for rank in (2, 3))


@pytest.fixture(scope="module")
def roofline_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("multinode_dp_roofline")
    return [
        run_two_trees(root / f"seed{seed}", seed, ROOFLINE, ROOFLINE_MACHINE)
        for seed in ("1", "2")
    ]


@NEEDS_A_RUN
@capability("multinode_dp", 1)
def test_two_trees_of_two_ranks_meet_every_scenario_check_under_the_step_roofline(
    roofline_runs,
):
    """The level-0 case's checks but two. The engine's hand-computed
    timeline, `check_run`'s records, which it computes only for a constant
    step stub, from that stub's prefill and decode costs. And that the worker
    node's ranks served requests: the rank a request lands on follows the
    in-flight load when it arrives, which turns on when earlier requests
    finish, and so on the step cost."""
    run = roofline_runs[0]
    summary = json.loads((run["out"] / compass_run.SUMMARY_FILE).read_text())
    print(f"\n{summary['schedule']['seconds_by_method']}")
    failed = check_run(
        [r["out"] for r in roofline_runs],
        MAX_TOKENS,
        [line for _, line in run["events"]],
    )
    assert not failed, "\n".join(failed)
    assert run["handed_in"] == sorted(
        compass_run.LP_FILE.format(n)
        for n in ["frontend"] + [f"engine.dp{r}" for r in range(DP)]
    )


# --- without a run ------------------------------------------------------------


def _node(rank: int):
    """One node's slice of a two-node group: one DP rank each, here at TP 1."""
    deployment = _deployment(dp=2)
    deployment.parallel_config = ParallelConfig(
        data_parallel_size=2, data_parallel_size_local=1, data_parallel_rank=rank
    )
    deployment.fake_eplb = False
    return deployment


@pytest.fixture
def standalone(monkeypatch, tmp_path):
    """A two-rank run file whose clock endpoint, on a held port, each node names."""
    with held_ports(1) as [port]:
        endpoint = f"tcp://127.0.0.1:{port}"
        run = _run_file(tmp_path, clock_endpoint=endpoint, data_parallel_size=2)
        monkeypatch.setenv(compass_run.ENV, str(run))
        monkeypatch.setenv(compass_run.CLOCK_ENV, endpoint)
        monkeypatch.setattr(clock, "_installed", None)
        monkeypatch.setattr(compass_run, "_authority", None)
        monkeypatch.setattr(
            CoreManager,
            "broadcast_utility_command_sync",
            CoreManager.broadcast_utility_command_sync,
        )
        yield endpoint


def test_each_node_joins_the_authority_and_only_the_coordinator_is_a_frontend(
    standalone, tmp_path
):
    serving = threading.Thread(
        target=compass_run.authority, args=(standalone,), daemon=True
    )
    serving.start()
    _wait_listening(standalone, serving.is_alive)

    worker = _node(1)
    with compass_run.frontend(worker):
        assert clock.installed() is None
    assert clock.installed() is None and compass_run._authority is None
    assert worker.runner_qualname == COMPASS_RUNNER_QUALNAME

    with compass_run.frontend(_node(0)):
        assert clock.installed().me == LpId("frontend")
    assert clock.installed().in_run
    assert compass_run._authority is None


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("named", [None, "tcp://127.0.0.1:1"])
def test_a_node_that_finds_no_authority_in_the_out_dir_is_refused(
    standalone, tmp_path, rank, named
):
    if named is not None:
        (tmp_path / compass_run.AUTHORITY_FILE).write_text(named)
    with pytest.raises(ValueError, match="names no authority at tcp://"):
        compass_run.frontend(_node(rank))
    assert clock.installed() is None
