# SPDX-License-Identifier: MIT
"""One request across a simulated prefill-decode deployment, through atomesh.

`scripts/compass/pd_sim.sh` starts the run: the standalone clock authority, a
prefill and a decode API server on the simulated KV connector, and atomesh in
PD mode between them. The traffic LP is the vertical slice's `Traffic`, in
this process: it sends through the router and scrapes the prefill server,
since the router serves no metrics. The run is made twice with different
`PYTHONHASHSEED`, under a constant stub with each side's step record on, and
`check_run` holds the two to the scenario checks.

The run tests skip as the vertical slice's do, and without `atomesh` on PATH.
Two runs whose side fails at start skip only as the vertical slice's do:
`pd_sim.sh` ends each before it would start the router, naming the side.
With `ATOM_COMPASS_PD_DECODE_EXEC` set, such as ``docker exec <container>``,
the decode server runs through it, in a second container on this node.

Without a run: a frontend answers a request from outside the run while its
grant is out, both ends of the relay stamp, the standalone authority, an idle
decode engine that a finished transfer leaves with a request to run, and each
side's readings entry published on its machine's arch.
"""

import asyncio
import contextlib
import http.client
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from aiter_stub import stubbed_aiter
from capabilities import ROOFLINE, ROOFLINE_MACHINE, capability, cost_overrides
from conftest import atom_config_double
from starlette.responses import JSONResponse
from test_vertical_slice import (
    CONSTANT,
    DOCUMENT,
    MAX_TOKENS,
    MODEL,
    NEEDS_A_RUN,
    TREE,
    WALL_S,
    Traffic,
    _run_file,
    publish_entry_on_arch,
)

from compass.core import clock_transport
from compass.core import runtime as clock
from compass.core.clock import NER, ClockAuthority, LpId
from compass.core.loop import HttpChannel
from compass.core.runtime import LPRuntime
from compass.cost.artifacts import Kind
from compass.cost.artifacts.store import ENTRY_FILE
from compass.engines.atom import run as compass_run
from compass.engines.atom.detect.scenario import check_run
from compass.engines.atom.run import mono_plan
from compass.engines.atom.topology import prefill_decode_table, single_engine_table
from tests.compass.held_ports import held_ports

NEEDS_A_PD_RUN = pytest.mark.skipif(
    not (MODEL and shutil.which("atomesh")),
    reason="a run needs ATOM_COMPASS_SLICE_MODEL, as the vertical slice does, and "
    "atomesh on PATH",
)

LPS = ["engine-D", "engine-P", "frontend-D", "frontend-P", "traffic"]
RELAY = "frontend-P->frontend-D:relay"
KV_WRITE_REQ = "engine-D->engine-P:kv_write_req"
STREAM = "frontend-D->traffic:stream"
#: The prefill-decode keys over `_run_file`'s; the stream is decode's hop.
PD = {
    "router_s": 2.0**-12,
    "kv_write_req_s": 2.0**-10,
    "kv_link": "intra_node",
    "decode_hops": {"stream_s": 2.0**-12},
}
PORTS = (
    "CLOCK_PORT",
    "PREFILL_PORT",
    "DECODE_PORT",
    "ROUTER_PORT",
    "KV_WRITE_REQ_PORT",
    "PROMETHEUS_PORT",
)
INF = math.inf


class PdTraffic(Traffic):
    http, stream = "traffic->frontend-P:http", STREAM


def publish_pd_entries(store, machine, env, publish=publish_entry_on_arch) -> None:
    """`publish`, by default on `machine`'s arch as `pd_sim.sh` starts each side,
    for each side the script starts under `env`, on its ``MODEL``, its server
    flags composed as the script composes them."""
    flags = env.get("SERVER_ARGS", "--enforce-eager --max-model-len 2048").split()
    for side, role in (("PREFILL", "kv_producer"), ("DECODE", "kv_consumer")):
        kv = json.dumps({"kv_role": role, "kv_connector": "compass"})
        model = env.get("MODEL", MODEL)
        argv = ["--model", model, *flags, *env.get(f"{side}_ARGS", "").split()]
        publish(store, machine, [*argv, "--kv-transfer-config", kv], env)


def start_pd(out: Path, ports: dict, seed: str, backend, machine, **sides):
    """`pd_sim.sh` started on a run file in `out`, priced by `backend` on
    `machine` (`cost_overrides`), its sides' variables (`PREFILL_ARGS`,
    `DECODE_ARGS`, ...) set to `sides`; its run file and process, the leader of
    a session holding every process it starts, its output in ``pd_sim.log``."""
    endpoint = f"tcp://127.0.0.1:{ports['CLOCK_PORT']}"
    run_file = _run_file(
        out, clock_endpoint=endpoint, **cost_overrides(backend, machine), **PD
    )
    env = dict(
        os.environ,
        PYTHONHASHSEED=seed,
        PYTHONPATH=str(TREE),
        AITER_LOG_LEVEL="WARNING",
        ATOM_COMPASS_PARITY_RECORD=str(out / "parity"),
        MODEL=MODEL,
        DECODE_EXEC=os.environ.get("ATOM_COMPASS_PD_DECODE_EXEC", ""),
        **{name: str(port) for name, port in ports.items()},
        **sides,
    )
    publish_pd_entries(out / "store", machine, env)
    with open(out / "pd_sim.log", "w") as f:
        sim = subprocess.Popen(
            ["bash", str(TREE / "scripts/compass/pd_sim.sh"), str(run_file)],
            cwd=TREE,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return run_file, sim


def run_pd(out: Path, seed: str, backend=CONSTANT, machine=DOCUMENT) -> dict:
    """One run under `pd_sim.sh`, priced by `backend` on `machine`
    (`cost_overrides`); its step table and request times."""
    out.mkdir()
    with held_ports(len(PORTS)) as drawn:
        ports = dict(zip(PORTS, drawn))
        run_file, sim = start_pd(out, ports, seed, backend, machine)
        log = out / "pd_sim.log"
        # A run that hangs ends here, with every process pd_sim.sh started.
        watchdog = threading.Timer(WALL_S, os.killpg, (sim.pid, signal.SIGKILL))
        watchdog.start()
        try:
            deadline = time.monotonic() + WALL_S
            while "pd_sim: ready" not in log.read_text():
                assert sim.poll() is None, f"pd_sim.sh exited:\n{log.read_text()}"
                assert (
                    time.monotonic() < deadline
                ), f"no router in {WALL_S} wall seconds"
                time.sleep(0.5)
            traffic = PdTraffic(
                json.loads(run_file.read_text()),
                ports["ROUTER_PORT"],
                sim,
                scrape_port=ports["PREFILL_PORT"],
            )
            traffic.run()
            code = sim.wait(timeout=120)
        finally:
            watchdog.cancel()
            if sim.poll() is None:
                os.killpg(sim.pid, signal.SIGKILL)
    assert code == 0, f"pd_sim.sh exited {code}:\n{log.read_text()[-4000:]}"
    return {
        "out": out,
        "table": (out / compass_run.STEP_TABLE_FILE).read_text(),
        "summary": json.loads((out / compass_run.SUMMARY_FILE).read_text()),
        "handed_in": sorted(f.name for f in out.glob(compass_run.LP_FILE.format("*"))),
        "request": (traffic.sent, traffic.events[0][0], traffic.events[-1][0]),
        "events": traffic.events,
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("pd")
    return [run_pd(root / f"seed{seed}", seed) for seed in ("1", "2")]


def _rows(table: str, kind: str, channel: str) -> list[list[str]]:
    """The step table's rows of `kind` on `channel`, each split into its fields."""
    rows = (r.split() for r in table.splitlines()[1:])
    return [r for r in rows if r[3] == kind and r[4] == channel]


@NEEDS_A_PD_RUN
def test_one_request_crosses_atomesh_to_prefill_and_decode(runs):
    run = runs[0]
    arrive, first_token, leave = run["request"]
    (relay,) = _rows(run["table"], "release", RELAY)
    (write_req,) = _rows(run["table"], "release", KV_WRITE_REQ)
    print(
        f"\nrequest 0: arrive {arrive!r} relayed {relay[2]} write request "
        f"{write_req[2]} first token {first_token!r} leave {leave!r}"
    )
    print(run["table"])
    assert arrive < float(relay[2]) < float(write_req[2]) < first_token <= leave
    # Every event reached the traffic LP with its stamp, through the router.
    assert len(_rows(run["table"], "release", STREAM)) == len(run["events"])


@NEEDS_A_PD_RUN
@capability("pd_1p1d")
def test_one_request_meets_every_scenario_check(runs):
    run = runs[0]
    parity = run["out"] / "parity"
    failed = check_run(
        [r["out"] for r in runs],
        [MAX_TOKENS],
        [line for _, line in run["events"]],
        {"engine-P": parity / "prefill", "engine-D": parity / "decode"},
    )
    assert not failed, "\n".join(failed)
    assert run["handed_in"] == [compass_run.LP_FILE.format(lp) for lp in LPS[:-1]]
    assert 0 < run["summary"]["cost"]["wall_seconds"]


@pytest.fixture(scope="module")
def roofline_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("pd_roofline")
    return [
        run_pd(root / f"seed{seed}", seed, ROOFLINE, ROOFLINE_MACHINE)
        for seed in ("1", "2")
    ]


@NEEDS_A_PD_RUN
@capability("pd_1p1d", 1)
def test_one_request_meets_every_scenario_check_under_the_step_roofline(
    roofline_runs,
):
    """The level-0 case's checks but one: the hand-computed timelines of
    engine-P and engine-D, `check_run`'s records, which it computes only for
    a constant step stub, from that stub's prefill and decode costs."""
    run = roofline_runs[0]
    print(f"\n{run['summary']['schedule']['seconds_by_method']}\n{run['table']}")
    failed = check_run(
        [r["out"] for r in roofline_runs],
        [MAX_TOKENS],
        [line for _, line in run["events"]],
    )
    assert not failed, "\n".join(failed)
    assert run["handed_in"] == [compass_run.LP_FILE.format(lp) for lp in LPS[:-1]]
    assert 0 < run["summary"]["cost"]["wall_seconds"]


#: A side that fails at start, by how: decode at DP 2 in a run of width 1, which
#: its frontend refuses, so its server exits; and decode planning a KV block of
#: 32 tokens to prefill's 16, which both engines' KV connectors refuse, so each
#: server waits on for its engine.
FAILS_AT_START = {
    "server": ({"DECODE_ARGS": "--data-parallel-size 2"}, "data-parallel ranks"),
    "engine": ({"DECODE_ARGS": "--block-size 32"}, "plans a KV block"),
}
#: The wall seconds within which `pd_sim.sh` ends such a run, half the watchdog:
#: a server that failed is read once a second, while the run would otherwise
#: wait for the watchdog.
FAILED_START_S = WALL_S / 2


@NEEDS_A_RUN
@pytest.mark.parametrize("sides, refusal", FAILS_AT_START.values(), ids=FAILS_AT_START)
def test_pd_sim_ends_a_run_whose_side_fails_at_start_naming_the_side(
    tmp_path, sides, refusal
):
    """`pd_sim.sh` exits 1 within `FAILED_START_S`, naming a side whose log
    holds the refusal."""
    with held_ports(len(PORTS)) as drawn:
        _, sim = start_pd(
            tmp_path, dict(zip(PORTS, drawn)), "1", CONSTANT, DOCUMENT, **sides
        )
        start = time.monotonic()
        try:
            code = sim.wait(FAILED_START_S)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            took = time.monotonic() - start
            with contextlib.suppress(ProcessLookupError):
                os.killpg(sim.pid, signal.SIGKILL)
    log = (tmp_path / "pd_sim.log").read_text()
    print(f"\npd_sim.sh exited {code} after {took:.1f} s:\n{log}")
    assert code == 1, f"pd_sim.sh exited {code} after {took:.1f} s"
    [side] = [line.split()[1] for line in log.splitlines() if "failed at start" in line]
    assert refusal in (tmp_path / f"{side}.log").read_text()


# --- without a run ------------------------------------------------------------

TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)


def test_a_frontend_answers_a_request_from_outside_the_run_while_its_grant_is_out(
    monkeypatch,
):
    """A router registering its workers asks them over HTTP, unstamped, before
    any traffic, so before any frontend can be granted time."""
    authority = clock_transport.serve(ClockAuthority(TABLE), "tcp://127.0.0.1:0")
    # Kept referenced: a dropped connection closes its socket, ending the run.
    engine = clock_transport.connect(LpId("engine"), authority.endpoint)
    engine.send((NER, INF, [], INF))
    rt = LPRuntime(
        LpId("frontend"),
        TABLE,
        clock_transport.connect(LpId("frontend"), authority.endpoint),
    )
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    server = uvicorn.Server(
        uvicorn.Config(
            HttpChannel(JSONResponse({"status": "ok"}), lambda scope: None),
            host="127.0.0.1",
            port=0,
            loop="compass.core.loop:CompassEventLoop",
            lifespan="off",
            log_level="warning",
        )
    )
    got = {}

    def router():
        try:
            deadline = time.monotonic() + 10
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/health")
            got["body"], got["now"] = conn.getresponse().read(), rt.now
            conn.close()
        finally:
            # Traffic joins and waits too, which finishes the run.
            traffic = clock_transport.connect(LpId("traffic"), authority.endpoint)
            traffic.send((NER, INF, [], INF))
            got["traffic"] = traffic

    thread = threading.Thread(target=router, daemon=True)
    thread.start()
    try:
        server.run()  # the finish ends it with nothing pending
    finally:
        thread.join(30)
        authority.close()
    assert got.get("body") == b'{"status":"ok"}'
    assert got["now"] == 0.0
    assert rt.now == INF


def _frontend(monkeypatch, lp: str) -> LPRuntime:
    table = prefill_decode_table(
        admission_s=0.54e-3,
        ipc_s=0.001,
        stream_s=0.002,
        router_s=PD["router_s"],
        kv_write_req_s=PD["kv_write_req_s"],
    )
    rt = LPRuntime(LpId(lp), table, None)
    monkeypatch.setattr(clock, "_installed", rt)
    return rt


async def _replay(body: bytes):
    return {"type": "http.request", "body": body, "more_body": False}


def _call(app, body: bytes = b"") -> list[dict]:
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/", "headers": []}
    asyncio.run(
        HttpChannel(app, lambda scope: None)(scope, lambda: _replay(body), send)
    )
    return sent


@pytest.mark.parametrize(
    "doc, stamped",
    [
        ({"kv_transfer_params": {"transfer_id": 3}}, True),
        ({"kv_transfer_params": None}, False),
        ({"status": "ok"}, False),
    ],
)
def test_a_prefill_response_with_transfer_params_is_stamped_for_the_relay(
    monkeypatch, doc, stamped
):
    rt = _frontend(monkeypatch, "frontend-P")
    start, body = _call(JSONResponse(doc))
    got = json.loads(body["body"])
    lookahead = PD["router_s"]
    if stamped:
        assert got["kv_transfer_params"]["compass"] == f"a:{lookahead!r};s:0"
        assert rt.send_log == [(RELAY, 0, lookahead)]
    else:
        assert got == doc and rt.send_log == []
    assert (b"content-length", str(len(body["body"])).encode()) in start["headers"]


def test_a_decode_request_takes_its_stamp_from_its_transfer_params(monkeypatch):
    _frontend(monkeypatch, "frontend-D")
    seen = []

    async def app(scope, receive, send):
        seen.append((await receive())["body"])
        await JSONResponse({})(scope, receive, send)

    plain = json.dumps({"kv_transfer_params": {"transfer_id": 3}}).encode()
    _call(app, plain)
    assert seen == [plain]
    stamped = json.dumps({"kv_transfer_params": {"compass": "a:0.5;s:0"}}).encode()
    # Off a CompassEventLoop, a stamped request is refused: the stamp was read.
    with pytest.raises(TypeError, match="a stamped request is received"):
        _call(app, stamped)


def test_a_prefill_decode_frontend_joins_the_standalone_authority(
    tmp_path, monkeypatch
):
    run = _run_file(tmp_path, **PD)
    authority = clock_transport.serve(
        ClockAuthority(compass_run.channel_table(json.loads(run.read_text()))),
        "tcp://127.0.0.1:0",
    )
    monkeypatch.setenv(compass_run.ENV, str(run))
    monkeypatch.setenv(compass_run.CLOCK_ENV, authority.endpoint)
    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setattr(compass_run, "_authority", None)
    config = atom_config_double(
        kv_transfer_config={"kv_connector": "compass", "kv_role": "kv_consumer"},
        runner_qualname=compass_run.ATOM_RUNNER,
    )
    try:
        with compass_run.frontend(config):
            assert clock.installed().me == LpId("frontend-D")
        assert clock.installed().in_run
        assert compass_run._authority is None
    finally:
        authority.close()


def test_the_standalone_authority_writes_the_step_table_at_the_finish_and_the_summary_once_every_server_lp_handed_in(
    tmp_path, monkeypatch
):
    run = _run_file(tmp_path, **PD)
    # What a previous run into the same out_dir left there.
    for name in [compass_run.LP_FILE.format(lp) for lp in LPS[:-1]] + [
        compass_run.STEP_TABLE_FILE,
        compass_run.SUMMARY_FILE,
    ]:
        (tmp_path / name).write_text('["command:from the last run"]')
    monkeypatch.setenv(compass_run.ENV, str(run))
    monkeypatch.setattr(compass_run, "_authority", None)
    with held_ports(1) as [port]:
        endpoint = f"tcp://127.0.0.1:{port}"
        serving = threading.Thread(
            target=compass_run.authority, args=(endpoint,), daemon=True
        )
        serving.start()
        deadline, conns = time.monotonic() + 10, []
        for lp in LPS:
            while True:
                try:
                    conns.append(clock_transport.connect(LpId(lp), endpoint))
                    break
                except ConnectionRefusedError:
                    assert time.monotonic() < deadline, "no authority in 10 seconds"
                    time.sleep(0.05)
    for conn in conns:
        conn.send((NER, INF, [], INF))
    assert [conn.recv()[0] for conn in conns] == [INF] * len(LPS)
    table_file = tmp_path / compass_run.STEP_TABLE_FILE
    while not table_file.exists():
        assert time.monotonic() < deadline + 10, "no step table in 10 seconds"
        time.sleep(0.05)
    rows = table_file.read_text().splitlines()[1:]
    assert sorted(r.split()[0] for r in rows) == LPS
    assert all(r.split()[2] == "inf" for r in rows)
    for conn in conns:
        conn.close()

    # Each server process hands in one refusal of each kind it holds.
    table = compass_run.channel_table(json.loads(run.read_text()))
    expected = []
    for lp in LPS[:-1]:
        rt = LPRuntime(LpId(lp), table, None)
        rt.now = INF
        rt.refusals.append(f"clock:advance_to on {lp}")
        monkeypatch.setattr(clock, "_installed", rt)
        if lp.startswith("engine"):
            refused = [f"command:reset on {lp}"]
            worker = SimpleNamespace(
                call_func=lambda name, wait_out, r=refused: (
                    r if name == "refused_commands" else {}
                )
            )
            compass_run.engine_done(SimpleNamespace(runner_mgr=worker))
        else:
            assert not (tmp_path / compass_run.SUMMARY_FILE).exists()
            refused = [f"executor:detok on {lp}"]
            rt.loop = SimpleNamespace(executor=SimpleNamespace(refusals=refused))
            assert compass_run.frontend_done(SimpleNamespace(close=lambda: None))
        expected += [[refused[0], 1], [rt.refusals[0], 1]]
    serving.join(10)
    assert not serving.is_alive()
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    print("refusals:", json.dumps(summary["schedule"]["refusals"]))
    assert summary["schedule"]["refusals"]["reasons"] == sorted(expected)
    assert summary["coverage_report"] is True


def test_a_summary_missing_a_server_lps_refusals_names_it_though_the_last_run_left_one(
    tmp_path, monkeypatch
):
    run = json.loads(_run_file(tmp_path, **PD).read_text())
    monkeypatch.setattr(compass_run, "HAND_IN_WAIT_S", 0.2)
    (tmp_path / compass_run.LP_FILE.format("engine-D")).write_text('{"refusals": []}')
    authority = compass_run._RecordingAuthority(run)
    (tmp_path / compass_run.LP_FILE.format("engine-P")).write_text('{"refusals": []}')
    with pytest.raises(TimeoutError, match="no lp-engine-D.json, lp-fr"):
        compass_run._write_summary(run, authority)


def test_an_idle_engine_runs_at_once_a_request_a_finished_transfer_left_ready(
    monkeypatch,
):
    """Decode's idle pass polls its transfers after `schedule()`, so the request
    a finished transfer leaves ready runs on the next pass, with no time between."""
    with stubbed_aiter():
        from atom.model_engine.engine_core import KV_IDLE_DRAIN_INTERVAL_S, EngineCore
    rt = LPRuntime(LpId("engine"), TABLE, None)
    rt.now = 2.0
    monkeypatch.setattr(clock, "_installed", rt)
    engine = EngineCore.__new__(EngineCore)
    engine.kv_transfer_enabled = True
    connector = SimpleNamespace(has_pending_work=lambda: True)
    engine.scheduler = SimpleNamespace(
        waiting=[SimpleNamespace(id=7)],
        finished_recving_kv_req_ids=[],
        failed_recving_kv_req_ids=[],
        deferred_free_blocks={},
        kv_connector=connector,
    )
    assert engine._idle_deadline() == 2.0 + KV_IDLE_DRAIN_INTERVAL_S
    connector.has_pending_work = lambda: False
    engine.scheduler.finished_recving_kv_req_ids.append(8)  # no such request waits
    assert engine._idle_deadline() == INF
    engine.scheduler.finished_recving_kv_req_ids.append(7)
    assert engine._idle_deadline() == 2.0


def test_behind_the_router_lp_the_summary_waits_for_no_hand_in_from_it(
    tmp_path, monkeypatch
):
    """The router LP prices no work, so the summary's writer waits only for the
    four server LPs' refusals."""
    run = json.loads(_run_file(tmp_path, **PD, router_in_s=2.0**-14).read_text())
    assert LpId("router") in compass_run.channel_table(run).registry.ids()
    monkeypatch.setattr(compass_run, "HAND_IN_WAIT_S", 1.0)
    for lp in LPS[:-1]:
        (tmp_path / compass_run.LP_FILE.format(lp)).write_text('{"refusals": []}')
    assert sorted(compass_run._read_hand_ins(run, tmp_path, True)) == LPS[:-1]


#: DeepSeek-V4.1-Flash's config.json, whose key reads the device arch its config
#: was resolved for (`mono_plan.arch_of`).
V41_CONFIG = TREE / "tests/models/deepseek_v41/fixtures/config.json"


def test_each_side_of_a_v41_deployment_publishes_its_entry_on_the_machine_s_arch(
    tmp_path, monkeypatch
):
    """`publish_pd_entries` resolves each side's key in a process declaring the
    arch of its machine, as `pd_sim.sh` starts the side, so a V4.1 deployment
    publishes from a process declaring none, as a CPU gate's pytest is."""

    def undeclared(config):
        raise ValueError("this process declares no device arch")

    monkeypatch.setattr(mono_plan, "arch_of", undeclared)
    model = tmp_path / "dsv41"
    model.mkdir()
    shutil.copy(V41_CONFIG, model / "config.json")
    env = dict(
        os.environ,
        MODEL=str(model),
        SERVER_ARGS="--trust-remote-code --enforce-eager --max-model-len 2048",
        PREFILL_ARGS="-tp 2",
        DECODE_ARGS="-tp 4",
    )
    publish_pd_entries(tmp_path / "store", DOCUMENT, env)
    entries = (tmp_path / "store" / Kind.MEMORY_READINGS.value).glob(f"*/{ENTRY_FILE}")
    assert sorted(json.loads(e.read_text())["key"]["tp"] for e in entries) == [2, 4]
