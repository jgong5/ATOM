# SPDX-License-Identifier: MIT
"""Two prefill and two decode deployments behind the router LP (2P2D).

Each deployment is its own frontend and engine LP pair, the router chooses
among them on its own clock, and decode sends each write request to the
prefill deployment the relayed engine id names.

Without a run: the channel table and the refusals; the connector's choice of
deployment; atomesh, built from this tree, between scripted frontends as in
`test_router_lp_acceptance`, twice, under two hash seeds and random host delays.
With the inputs `test_pd_slice`'s runs take, `pd_sim.sh` runs 2P2D at TP1 under
a constant stub, twice, and `check_run` holds the runs to the scenario checks
and each engine LP's rows to the timeline the stub implies. With
`ATOM_COMPASS_DSPARK_MODEL` and atomesh, it runs cell X (#4311), the C1228
recipe's DeepSeek-V4.1-Flash sides, Store and router (`RECIPE`, --dp-aware),
at 2P2D and DP 2 the same way. No run needs a driver.
"""

import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from capabilities import ROOFLINE, ROOFLINE_MACHINE, capability, cost_overrides
from test_dp_slice import DP_MACHINE, MAX_TOKENS
from test_kv_remote_prefill import Script, connector
from test_kv_simulated_connector import PEAKS, geometry, model_for  # noqa: F401
from test_pd_dp import RouterLpRequests
from test_pd_sim_router_args import RECIPE
from test_pd_slice import NEEDS_A_PD_RUN, PD, publish_pd_entries
from test_router_lp_acceptance import (
    WALL_S,
    DelayedTraffic,
    Frontend,
    _idle,
    _launch,
    atomesh,  # noqa: F401
)
from test_spec_scenario import STUB
from test_vertical_slice import (
    CONSTANT,
    DOCUMENT,
    MODEL,
    TREE,
    _retry,
    _run_file,
    publish_entry,
)

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.detect.scenario import check_run
from compass.engines.atom.kv import mooncake_store_server as store
from compass.engines.atom.parity.traffic import bodies
from compass.engines.atom.topology import prefill_decode_table
from tests.compass.held_ports import held_ports

XPYD = {"prefill_instances": 2, "decode_instances": 2}
ROUTER_IN_S = 2.0**-14


def _table(prefill=2, decode=2, **kw):
    return prefill_decode_table(
        admission_s=0.54e-3,
        ipc_s=ROUTER_IN_S,
        stream_s=PD["router_s"],
        router_s=PD["router_s"],
        kv_write_req_s=PD["kv_write_req_s"],
        prefill=prefill,
        decode=decode,
        **kw,
    )


def test_each_deployment_is_a_frontend_and_engine_lp_with_its_own_channels():
    table = _table(router_in_s=ROUTER_IN_S)
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    assert sorted(lp.name for lp in table.registry.ids()) == sorted(
        ["traffic", "router"]
        + [f"{r}-{s}{k}" for r in ("frontend", "engine") for s in "PD" for k in (0, 1)]
    )
    assert {"traffic->router:http", "router->traffic:stream"} <= names
    for k in (0, 1):
        assert {
            f"router->frontend-P{k}:http",
            f"frontend-P{k}->router:relay",
            f"router->frontend-D{k}:relay",
            f"frontend-D{k}->router:stream",
        } <= names
    assert sorted(n for n in names if ":kv_write_req" in n) == [
        f"engine-D{d}->engine-P{p}:kv_write_req" for d in (0, 1) for p in (0, 1)
    ]


def test_one_deployment_per_side_keeps_its_names():
    table = _table(1, 1, router_in_s=ROUTER_IN_S)
    assert {lp.name for lp in table.registry.ids()} == {
        "traffic",
        "router",
        "frontend-P",
        "engine-P",
        "frontend-D",
        "engine-D",
    }


def test_several_deployments_without_the_router_lp_are_refused_by_name():
    with pytest.raises(ValueError, match="2 prefill and 1 decode .* set router_in_s"):
        _table(2, 1)


def _server(run: dict, role: str, **kv):
    kv = {"kv_connector": "compass", "kv_role": role} | kv
    return SimpleNamespace(kv_transfer_config=kv)


def test_a_server_runs_as_the_deployment_its_index_names():
    name = compass_run._pd_name
    assert name(_server(XPYD, "kv_producer", compass_instance=1), XPYD) == "P1"
    assert name(_server(XPYD, "kv_consumer", compass_instance=0), XPYD) == "D0"
    assert name(_server({}, "kv_producer"), {}) == "P"
    for kv in ({}, {"compass_instance": 2}, {"compass_instance": "1"}):
        with pytest.raises(ValueError, match="compass_instance is .* declares 2"):
            name(_server(XPYD, "kv_producer", **kv), XPYD)


@pytest.mark.parametrize(
    "instances, role, index, record",
    [
        (XPYD, "kv_producer", 1, "prefill1"),
        (XPYD, "kv_consumer", 0, "decode0"),
        ({"prefill_instances": 2}, "kv_consumer", None, "decode"),
        ({}, "kv_producer", None, "prefill"),
    ],
)
def test_a_replay_reads_the_record_of_its_own_deployment(
    tmp_path, monkeypatch, instances, role, index, record
):
    path = _run_file(tmp_path, replay=str(tmp_path), **instances)
    monkeypatch.setenv(compass_run.ENV, str(path))

    class Read(Exception):
        pass

    def host(directory, dp_rank, stage):
        raise Read(directory, dp_rank)

    monkeypatch.setattr("compass.engines.atom.parity.replay.ReplayHost", host)
    kv = {"kv_connector": "compass", "kv_role": role}
    if index is not None:
        kv["compass_instance"] = index
    config = SimpleNamespace(
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_rank=1, pipeline_parallel_rank=0),
        kv_transfer_config=kv,
    )
    with pytest.raises(Read) as read:
        compass_run.runner(SimpleNamespace(config=config), None)
    assert read.value.args == (tmp_path / record, 1)


def test_a_worker_order_lists_each_deployment_rank_once_and_names_no_configuration():
    run = XPYD | {"prefill_data_parallel_size": 2, "clock_endpoint": "tcp://x"}
    order = {"P": [[1, 0], [0, 0], [1, 1], [0, 1]], "D": [[1, 0], [0, 0]]}
    assert compass_run.worker_order(run | {"worker_order": order}) == order
    assert compass_run.worker_order(run) == {
        "P": [[0, 0], [0, 1], [1, 0], [1, 1]],
        "D": [[0, 0], [1, 0]],
    }
    assert compass_run.configuration(run | {"worker_order": order}) == XPYD | {
        "prefill_data_parallel_size": 2
    }
    for bad in ({"P": order["P"][:3]}, {"D": [[0, 0], [0, 0]]}, {"X": [[0, 0]]}):
        with pytest.raises(ValueError, match="list each of its deployments"):
            compass_run.worker_order(run | {"worker_order": bad})


def test_a_side_the_run_file_does_not_order_is_listed_by_instance_then_rank():
    """The router LP lists the side a recorded order leaves out by instance and
    DP rank, not by its workers' URLs, whose ports deploy.sh draws afresh in
    each run: two runs of one deployment place alike."""
    run = XPYD | {"prefill_data_parallel_size": 2, "decode_data_parallel_size": 4}
    prefill = [[1, 0], [0, 0], [1, 1], [0, 1]]
    assert compass_run.worker_order(run | {"worker_order": {"P": prefill}}) == {
        "P": prefill,
        "D": [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]],
    }


# --- the connector -----------------------------------------------------------


def test_decode_sends_the_write_request_to_the_prefill_deployment_that_served_it(
    geometry, monkeypatch  # noqa: F811
):
    """Prefill deployment 1 finishes a request; its relayed blob reaches decode
    deployment 0, whose write request goes to deployment 1 only."""
    table = _table(router_in_s=ROUTER_IN_S)
    model = model_for(geometry, PEAKS[0])
    address = f"inproc://kv-write-req-{uuid.uuid4().hex}:5000"

    def half(lp, role):
        rt = LPRuntime(LpId(lp), table, Script())
        rt.start_run()
        return rt, connector(rt, monkeypatch, model, kv_role=role, address=address)

    (_, p0), (rt_p1, p1) = half("engine-P0", "kv_producer"), half(
        "engine-P1", "kv_producer"
    )
    rt_d, d = half("engine-D0", "kv_consumer")
    seq = SimpleNamespace(
        id=9,
        kv_transfer_params={"do_remote_decode": True},
        block_table=[0, 1],
        output_tokens=[7],
    )
    p1.request_finished(seq)
    blob = seq.kv_transfer_params_output
    assert blob["remote_engine_id"] == "compass-simulated-p1"
    assert blob["remote_host"] == "compass-simulated-p1.invalid"
    d.update_state_after_alloc(
        SimpleNamespace(
            id=9,
            kv_transfer_params=blob,
            block_table=[0, 1],
            has_per_req_cache=False,
            num_cached_tokens=0,
        )
    )
    d.device_done(None)  # the admission step's forward returns, its device done
    channel, seq_no, arrival = rt_d.send_log[-1]
    assert channel == "engine-D0->engine-P1:kv_write_req"
    rt_p1.conn.grants.append((1.0, {channel: [(seq_no, arrival)]}))
    rt_p1.advance_to(1.0)
    p1.process_completions(KVConnectorOutput())
    assert p1.process_completions(KVConnectorOutput()).finished_sending == {9}
    assert not p0._socks[("engine-D0", 0)].raw.poll(0)


# --- atomesh between scripted frontends ---------------------------------------

#: Eight requests at one arrival, two tokens each, placed one at a time: all
#: are in prefill at once, so each side's least-load choice walks its workers
#: in the order the router sorts them, base URL then DP rank, and starts again.
#: Both deployments of a side then send the router messages of one seq at one
#: arrival, which it holds at once.
WORKLOAD = [(0.0, 2)] * 8
#: Request k's (deployment, DP rank) on each side.
PLACED = [((k % 4) // 2, k % 2) for k in range(8)]


class InstanceFrontend(Frontend):
    """`Frontend` as LP `lp`, serving on `http`, which nothing serves yet."""

    def __init__(self, run: dict, side: str, delay, lp: str, http) -> None:
        self.run, self.side, self.delay, self.lp = run, side, delay, LpId(lp)
        self.model = "m"  # the model discovery answers, which its traffic names
        self.cv = threading.Condition()
        self.bodies, self.replies, self.ranks, self.errors = {}, {}, {}, []
        self.http, self.url = http, f"http://127.0.0.1:{http.server_port}"
        http.RequestHandlerClass = self._handler()
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.owner = threading.Thread(target=self._own, daemon=True)
        self.owner.start()


def run_scripted_xpyd(binary: Path, out: Path, hash_seed: str, delay) -> list:
    """One run in `out`; each request's (prefill, decode) (deployment, rank)."""
    out.mkdir()
    with held_ports(3) as (clock_port, router_port, metrics_port):
        run_file = _run_file(
            out,
            clock_endpoint=f"tcp://127.0.0.1:{clock_port}",
            data_parallel_size=2,
            step_stub=CONSTANT,
            router_in_s=ROUTER_IN_S,
            **XPYD,
            **PD,
        )
        run = json.loads(run_file.read_text())
        table = compass_run.channel_table(run)
        lookaheads = {
            c.name: table.lookahead(c.name)
            for c in table.channels_from(compass_run.ROUTER)
        }
        endpoint = run["clock_endpoint"]
        errors, procs, frontends = [], [], {}
        try:
            procs.append(
                authority := _launch(
                    out,
                    "authority",
                    [sys.executable, "-m", "compass.engines.atom.run", "--compass-run"]
                    + [str(run_file), "--compass-clock-endpoint", endpoint],
                    PYTHONHASHSEED=hash_seed,
                    PYTHONPATH=str(TREE),
                )
            )
            host, port = endpoint.removeprefix("tcp://").rsplit(":", 1)
            _retry(
                "clock",
                authority,
                lambda: socket.create_connection((host, port)).close(),
            )
            # Deployment k of a side serves on that side's k-th URL in sorted order,
            # the order the router takes its workers in.
            for side in "PD":
                servers = sorted(
                    (ThreadingHTTPServer(("127.0.0.1", 0), None) for _ in range(2)),
                    key=lambda s: f"http://127.0.0.1:{s.server_port}",
                )
                for k, http in enumerate(servers):
                    lp = f"frontend-{side}{k}"
                    frontends[lp] = InstanceFrontend(run, side, delay, lp, http)
            idle = [
                threading.Thread(
                    target=_idle, args=(run, f"engine-{s}{k}", f"dp{r}", errors)
                )
                for s in "PD"
                for k in range(2)
                for r in range(2)
            ]
            for t in idle:
                t.daemon = True
                t.start()
            urls = [
                arg
                for lp, f in frontends.items()
                for arg in ("--prefill" if "-P" in lp else "--decode", f.url)
            ]
            procs.append(
                router := _launch(
                    out,
                    "router",
                    [str(binary), "launch", "--host", "127.0.0.1", "--port"]
                    + [str(router_port), "--pd-disaggregation", *urls]
                    + ["--policy", "dp_sticky", "--dp-aware", "--backend", "atom"]
                    + ["--disable-health-check", "--disable-circuit-breaker"]
                    + ["--disable-retries", "--prometheus-port", str(metrics_port)]
                    + ["--log-level", "info"],
                    ATOM_COMPASS_CLOCK_ENDPOINT=endpoint,
                    ATOM_COMPASS_SEED="20260707",
                    ATOM_COMPASS_ROUTER_LOOKAHEADS=json.dumps(lookaheads),
                    ATOM_COMPASS_ROUTER_WORKERS=json.dumps(
                        {f.url: lp for lp, f in frontends.items()}
                    ),
                )
            )
            deadline = time.monotonic() + WALL_S
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{router_port}/v1/models")
                    break
                except OSError:
                    assert router.poll() is None, (out / "router.log").read_text()
                    assert time.monotonic() < deadline, f"no router in {WALL_S} s"
                    time.sleep(0.5)
            bodies = [
                {
                    "model": "m",
                    "prompt": f"request {i}",
                    "max_tokens": n,
                    "stream": True,
                }
                for i, (_, n) in enumerate(WORKLOAD)
            ]
            offsets = [t for t, _ in WORKLOAD]

            def drive() -> None:
                try:
                    DelayedTraffic(run, router_port, bodies, offsets, delay=delay).run()
                except BaseException as e:  # noqa: BLE001 - the test raises it
                    errors.append(e)

            # A message the router sends to the wrong frontend never arrives, and
            # the LPs wait for it: one wall deadline bounds them all.
            lps = [threading.Thread(target=drive, daemon=True)]
            lps[0].start()
            lps += [*idle, *(f.owner for f in frontends.values())]
            deadline = time.monotonic() + WALL_S
            for t in lps:
                t.join(max(0.0, deadline - time.monotonic()))
            stuck = [t.name for t in lps if t.is_alive()]
            assert not stuck, f"still running after {WALL_S} s: {stuck}"
            assert authority.wait(WALL_S) == 0, (out / "authority.log").read_text()
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for f in frontends.values():
                f.http.shutdown()
    errors += [e for f in frontends.values() for e in f.errors]
    if errors:
        raise errors[0]
    placed = {}
    for lp, f in frontends.items():
        for request, rank in f.ranks.items():
            placed.setdefault(request, {})[lp[len("frontend-")]] = (int(lp[-1]), rank)
    return [(placed[i]["P"], placed[i]["D"]) for i in range(len(WORKLOAD))]


@pytest.fixture(scope="module")
def scripted_runs(atomesh, tmp_path_factory):  # noqa: F811
    root = tmp_path_factory.mktemp("xpyd_scripted")
    wall = random.Random(2)
    delays = {"1": lambda: 0.0, "2": lambda: wall.uniform(0.0, 0.02)}
    return {
        root / f"seed{s}": run_scripted_xpyd(atomesh, root / f"seed{s}", s, delay)
        for s, delay in delays.items()
    }


@capability("router_lp")
def test_2p2d_through_atomesh_meets_every_scenario_check(scripted_runs):
    failed = check_run(list(scripted_runs))
    assert not failed, "\n".join(failed)


def test_each_request_takes_the_least_load_deployment_and_rank_under_any_delay(
    scripted_runs,
):
    want = [(p, p) for p in PLACED]
    print("\n(prefill, decode) (deployment, rank) per request:", scripted_runs)
    assert list(scripted_runs.values()) == [want, want]


# --- pd_sim.sh at 2P2D --------------------------------------------------------

#: Each port name pd_sim.sh reads, by its offset in a block of held ports; a
#: server k of a side takes its port plus k and its DP port plus 16k.
OFFSETS = {
    "CLOCK_PORT": 0,
    "ROUTER_PORT": 1,
    "PROMETHEUS_PORT": 2,
    "PREFILL_PORT": 3,
    "DECODE_PORT": 5,
    "KV_WRITE_REQ_PORT": 7,
    "PREFILL_DP_PORT": 11,
    "DECODE_DP_PORT": 12,
}
#: At DP 2 the write requests take 2 * 2 * 2 * 2 = 16 ports from
#: KV_WRITE_REQ_PORT, and each server's DP port leaves its ranks room.
DP2_OFFSETS = OFFSETS | {"PREFILL_DP_PORT": 32, "DECODE_DP_PORT": 40}


def run_xpyd(
    out: Path,
    seed: str,
    offsets=OFFSETS,
    run: dict | None = None,
    cell=None,
    publish=publish_entry,
    requests: list[dict] | None = None,
) -> dict:
    """One 2P2D run under `pd_sim.sh`, round robin on each side, under a
    constant stub, or with the run file keys `run` and the environment `cell`
    over those, its readings published by `publish`. The router LP takes
    `MAX_TOKENS`'s requests at once, or the first of `requests`, then the rest
    at once after it (`test_cell_p_scenario.RouterLpWorkload`)."""
    out.mkdir()
    run, cell = run or {}, cell or {}
    with held_ports(1, lambda q: range(q[0] + 1, q[0] + 72)) as [base]:
        ports = {name: base + k for name, k in offsets.items()}
        run_file = _run_file(
            out,
            clock_endpoint=f"tcp://127.0.0.1:{ports['CLOCK_PORT']}",
            **{"step_stub": CONSTANT, **XPYD, **PD, **run},
        )
        env = (
            dict(
                os.environ,
                PYTHONHASHSEED=seed,
                PYTHONPATH=str(TREE),
                AITER_LOG_LEVEL="WARNING",
                ATOM_COMPASS_PARITY_RECORD=str(out / "parity"),
                MODEL=MODEL,
                ROUTER_POLICY="round_robin",
                **{name: str(port) for name, port in ports.items()},
            )
            | cell
        )
        publish_pd_entries(out / "store", run.get("machine", DOCUMENT), env, publish)
        log = out / "pd_sim.log"
        with open(log, "w") as f:
            sim = subprocess.Popen(
                ["bash", str(TREE / "scripts/compass/pd_sim.sh"), str(run_file)],
                cwd=TREE,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        watchdog = threading.Timer(WALL_S * 2, os.killpg, (sim.pid, signal.SIGKILL))
        watchdog.start()
        try:
            deadline = time.monotonic() + WALL_S * 2
            while "pd_sim: ready" not in log.read_text():
                assert sim.poll() is None, f"pd_sim.sh exited:\n{log.read_text()}"
                assert time.monotonic() < deadline, "no router in time"
                time.sleep(0.5)
            run = json.loads(run_file.read_text())
            if requests is None:
                traffic = RouterLpRequests(run, ports["ROUTER_PORT"], sim)
            else:
                # test_cell_p_scenario imports this module: read once both have loaded.
                from test_cell_p_scenario import RouterLpWorkload

                traffic = RouterLpWorkload(requests, run, ports["ROUTER_PORT"], sim)
            traffic.run()
            code = sim.wait(timeout=120)
        finally:
            watchdog.cancel()
            if sim.poll() is None:
                os.killpg(sim.pid, signal.SIGKILL)
    assert code == 0, f"pd_sim.sh exited {code}:\n{log.read_text()[-4000:]}"
    sent = MAX_TOKENS if requests is None else [r["max_tokens"] for r in requests]
    return {
        "out": out,
        "table": (out / compass_run.STEP_TABLE_FILE).read_text(),
        "events": traffic.events,
        "sent": list(sent),
    }


@pytest.fixture(scope="module")
def xpyd_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("xpyd")
    return [run_xpyd(root / f"seed{s}", s) for s in ("1", "2")]


def _every_check_with_requests_on_every_deployment(runs, timeline=True) -> list[str]:
    """Both seeds' `runs` meet every scenario check, the hand-computed timeline
    only with `timeline`, which only a constant stub's run has, each request's
    KV moving once, every deployment of each side taking one; the transfers'
    channels."""
    run = runs[0]
    rows = [r.split() for r in run["table"].splitlines()[1:]]
    channels = [r[4] for r in rows if r[3] == "release" and ":kv_write_req" in r[4]]
    pairs = Counter(c.partition(":")[0] for c in channels)
    print(
        "\nKV transfers per decode->prefill engine pair:", dict(sorted(pairs.items()))
    )
    parity = run["out"] / "parity"
    records = {
        f"engine-{s}{k}": parity / f"{n}{k}"
        for s, n in (("P", "prefill"), ("D", "decode"))
        for k in (0, 1)
    }
    failed = check_run(
        [r["out"] for r in runs],
        run["sent"],
        [line for _, line in run["events"]],
        records if timeline else None,
    )
    assert not failed, "\n".join(failed)
    assert sum(pairs.values()) == len(run["sent"])
    ends = [p.split("->") for p in pairs]
    assert {d for d, _ in ends} == {"engine-D0", "engine-D1"}
    assert {p for _, p in ends} == {"engine-P0", "engine-P1"}
    return channels


@NEEDS_A_PD_RUN
@capability("pd_xpyd")
def test_2p2d_meets_every_scenario_check_with_requests_on_every_deployment(
    xpyd_runs,
):
    _every_check_with_requests_on_every_deployment(xpyd_runs)


@pytest.fixture(scope="module")
def xpyd_roofline_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("xpyd_roofline")
    run = cost_overrides(ROOFLINE, ROOFLINE_MACHINE)
    return [run_xpyd(root / f"seed{s}", s, run=run) for s in ("1", "2")]


@NEEDS_A_PD_RUN
@capability("pd_xpyd", 1)
def test_2p2d_meets_every_scenario_check_under_the_step_roofline(xpyd_roofline_runs):
    """The level-0 case's checks but one: the hand-computed timelines, which
    `check_run` computes only for a constant step stub. Round robin places
    each request by its order, whatever the step cost."""
    summary = json.loads(
        (xpyd_roofline_runs[0]["out"] / compass_run.SUMMARY_FILE).read_text()
    )
    print(f"\n{summary['schedule']['seconds_by_method']}")
    _every_check_with_requests_on_every_deployment(xpyd_roofline_runs, timeline=False)


# --- cell X: the C1228 recipe at 2P2D, DP 2 -----------------------------------

#: DeepSeek-V4.1-Flash's config and tokenizer, as `test_spec_scenario` takes it.
DSV41 = os.environ.get("ATOM_COMPASS_DSPARK_MODEL")
NEEDS_A_RECIPE_RUN = pytest.mark.skipif(
    not (DSV41 and shutil.which("atomesh")),
    reason="a run needs ATOM_COMPASS_DSPARK_MODEL and atomesh on PATH",
)
#: The prompt's sends: once, then, after it, once for each prefill rank.
SENDS = 5


@pytest.fixture(scope="module")
def recipe_runs(tmp_path_factory):
    """Cell X (#4311) at 2P2D: each deployment on the flags, switches and Store
    its registration on #4309 states, as `test_cell_p_scenario` serves its
    sides, behind the recipe's router, under a stub that prices a draft. The
    cell is 4P8D (#4311's Ruling of 2026-12-12): two deployments a side, its
    prefills at TP 2 and DP 2, its decodes at TP 4 and DP 4. Here the decodes
    run at TP 2 and DP 2, and the Store keeps cell P's 393.5 GiB, where the
    cell mounts 787 GiB. A gfx950 machine: each server starts under on_arch."""
    # test_cell_p_scenario imports this module: read once both have loaded.
    import test_cell_p_scenario as cell

    decode = cell.DECODE_ARGS.replace("-tp 4", "-tp 2")
    assert decode != cell.DECODE_ARGS, f"the decode is not at TP 4: {decode}"
    root = tmp_path_factory.mktemp("xpyd_recipe")
    run = {"data_parallel_size": 2, "machine": DP_MACHINE, "step_stub": STUB}
    run[store.ENTRY] = cell.ENTRY
    sides = cell.SWITCHES | {
        "MODEL": DSV41,
        "PREFILL_ARGS": cell.PREFILL_ARGS,
        "DECODE_ARGS": decode,
        "PREFILL_ENV": " ".join(f"{k}={v}" for k, v in cell.PREFILL_ENV.items()),
        "ROUTER_ARGS": f"{RECIPE} --dp-aware --model-path {DSV41}",
    }
    requests = bodies(DSV41, 1, cell.PROMPT_WORDS) * SENDS
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ATOM_DISABLE_MORI_EP", raising=False)  # the recipe runs MoRI
        return [
            run_xpyd(
                root / f"seed{s}", s, DP2_OFFSETS, run, sides, cell._publish, requests
            )
            for s in ("1", "2")
        ]


@NEEDS_A_RECIPE_RUN
@capability("pd_xpyd")
@capability("ep_dp")
@capability("dspark")
@capability("mooncake_store")
@capability("router_cache_aware")
def test_cell_x_at_2p2d_meets_every_scenario_check_both_prefills_loading_the_store(
    recipe_runs,
):
    """The recipe's router chooses each request's deployment and DP rank on
    the run's clock: both seeds' runs meet every scenario check with requests
    on every deployment and both ranks of each side, and the router ran on
    the recipe's flags, its wall-clock bounds a year, refusing no request.
    Ranks of both prefill deployments load the prompt from the Store."""
    channels = _every_check_with_requests_on_every_deployment(recipe_runs)
    ranks = [c.rpartition("#")[2].split(".") for c in channels]
    assert {d for d, _ in ranks} == {p for _, p in ranks} == {"dp0", "dp1"}
    for run in recipe_runs:
        log = (run["out"] / "pd_sim.log").read_text()
        [said] = [x for x in log.splitlines() if x.startswith("pd_sim: router ")]
        print(f"\n{run['out'].name}: {said}")
        assert all(word in said.split() for word in [*RECIPE.split(), "--dp-aware"])
        router = (run["out"] / "router.log").read_text()
        assert "prepare_timeout" not in router and "prepare_queue_timeout" not in router
        summary = json.loads((run["out"] / compass_run.SUMMARY_FILE).read_text())
        offload = {lp: c["connector"] for lp, c in summary["offload"].items()}
        print(json.dumps(offload))
        loaded = {
            lp.partition(".")[0] for lp, c in offload.items() if c["loaded_tokens"]
        }
        assert loaded == {"engine-P0", "engine-P1"}, offload
