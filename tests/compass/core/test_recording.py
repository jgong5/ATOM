# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""L0's recording authority, under ATOM's subclass and on its own.

A fixture run of two client runs is scripted against the recorder over
traffic, frontend and engine: a request through all three and its stream, then
a second request that a frontend's stop ends before the engine takes it.
`recording_step_table_client_run_0.txt` and `recording_step_table_end.txt`
hold the step tables the run module's `_RecordingAuthority` wrote at the first
client run's end and at the end, before the recorder moved to L0.
`python -m compass.tools.authority` serves L0's recorder over the adapter's
topology and writes the step table at the finish.
"""

import contextlib
import json
import math
import socket
import threading
import time
import uuid
from pathlib import Path

import pytest

import compass.engines
from compass.core import clock_transport, recording, runfile
from compass.core.clock import NER, TAR, LpId
from compass.core.clock_transport.stream import _SERVED, _SocketSlot
from compass.core.step_table import CONFIGURATION_PREFIX
from compass.engines.atom import run as compass_run
from compass.tools import authority as authority_tool
from tests.compass.held_ports import held_ports

HERE = Path(__file__).resolve().parent
INF = math.inf
TRAFFIC, FRONTEND, ENGINE = map(LpId, ("traffic", "frontend", "engine"))
HTTP, REQUEST = "traffic->frontend:http", "frontend->engine:request#dp0"
OUTPUT, STREAM = "engine->frontend:output#dp0", "frontend->traffic:stream"
P, D = 2.0**-9, 2.0**-11  # a prefill's and a decode's forward


def _run(out: Path, **more) -> dict:
    run = {"bound_s": 600.0, "admission_s": 0.54e-3, "ipc_s": 2.0**-14}
    run |= {"stream_s": 2.0**-12, "out_dir": str(out), "client_runs": 2} | more
    (out / "run.json").write_text(json.dumps(run))
    return run


def _script(ca, run: dict) -> str:
    """Run the fixture against `ca`; the step table written at the first
    client run's end."""
    ipc = run["ipc_s"]
    ca.on_bind(TRAFFIC)
    ca.on_request(TRAFFIC, NER, INF, [(HTTP, 0, 1.6e-3)])
    ca.on_request(ENGINE, NER, INF, [])
    ca.on_request(FRONTEND, NER, INF, [])
    r = 1.6e-3 + ipc
    ca.on_request(FRONTEND, NER, INF, [(REQUEST, 0, r)])
    for t in (r, r + P, r + P + D):
        ca.on_request(ENGINE, TAR, t, [])
    ca.on_request(ENGINE, NER, INF, [(OUTPUT, 0, r + P + D + ipc)])
    end = r + P + D + ipc + run["stream_s"]
    ca.on_request(FRONTEND, NER, INF, [(STREAM, 0, end)])
    ca.on_request(TRAFFIC, NER, INF, [])  # the stream taken: the client run ends
    first = (Path(run["out_dir"]) / recording.STEP_TABLE_FILE).read_text()
    ca.on_request(ENGINE, NER, INF, [])
    ca.on_request(FRONTEND, NER, INF, [])
    ca.on_bind(TRAFFIC)
    ca.on_request(TRAFFIC, NER, INF, [(HTTP, 1, end + 1e-3)])
    ca.on_request(FRONTEND, TAR, INF, [(REQUEST, 1, end + 1e-3 + ipc)])  # a stop
    assert ca.stopped and ca.done.is_set(), "the scripted run did not finish"
    return first


@pytest.mark.parametrize("engine", ["atom", "l0"])
def test_the_recorder_writes_the_step_table_it_wrote_before_it_moved(
    tmp_path, monkeypatch, engine
):
    monkeypatch.setattr(compass_run, "_write_client_run", lambda *_: None)
    run = _run(tmp_path)
    if engine == "atom":
        ca = compass_run._RecordingAuthority(run)
    else:
        table = compass.engines.topology(run)
        ca = recording.RecordingAuthority(run, *table, runfile.configuration(run))
    first = _script(ca, run)
    ca.write_at_end(True)
    end = (tmp_path / recording.STEP_TABLE_FILE).read_text()
    assert first == (HERE / "recording_step_table_client_run_0.txt").read_text()
    assert end == (HERE / "recording_step_table_end.txt").read_text()


def test_the_authority_tool_serves_l0s_recorder_until_the_finish(tmp_path, monkeypatch):
    endpoint = f"inproc:{uuid.uuid4().hex}"
    run = _run(tmp_path, client_runs=1, clock_endpoint=endpoint)
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    argv = ["--compass-run", str(tmp_path / "run.json")]
    argv += ["--compass-clock-endpoint", endpoint]
    serving = threading.Thread(target=authority_tool.main, args=(argv,), daemon=True)
    serving.start()
    deadline, conns = time.monotonic() + 10, []
    for lp in (TRAFFIC, FRONTEND, ENGINE):
        while True:
            try:
                conns.append(clock_transport.connect(lp, endpoint))
                break
            except KeyError:
                assert time.monotonic() < deadline, "no authority in 10 seconds"
                time.sleep(0.05)
    for conn in conns:
        conn.send((NER, INF, [], INF))
    assert [conn.recv()[0] for conn in conns] == [INF] * 3
    serving.join(10)
    assert not serving.is_alive(), "the authority did not return at the finish"
    assert (tmp_path / recording.AUTHORITY_FILE).read_text() == endpoint
    rows = (tmp_path / recording.STEP_TABLE_FILE).read_text().splitlines()
    header = json.dumps(runfile.configuration(run), sort_keys=True)
    assert rows[0] == CONFIGURATION_PREFIX + header
    assert sorted(r.split()[0] for r in rows[1:]) == ["engine", "frontend", "traffic"]
    assert not (tmp_path / compass_run.SUMMARY_FILE).exists()


@pytest.mark.parametrize("select", [False, True])
@pytest.mark.parametrize("taken", [True, False])
def test_serve_returns_once_the_last_replies_are_sent_or_their_time_is_up(
    tmp_path, monkeypatch, select, taken
):
    """The finish's replies held on their way to the sockets: `serve` writes the
    step table meanwhile, and returns after they are `taken`, and also where one
    never is."""
    run = _run(tmp_path, client_runs=1, **{runfile.SELECT_SERVE: select})
    table = compass.engines.topology(run)
    ca = recording.RecordingAuthority(run, *table, runfile.configuration(run))
    put, take, sent = _SocketSlot.put, threading.Event(), []

    def held(slot, frame):
        last = ca.done.is_set() and frame is not None
        if last:
            assert take.wait(30)
        put(slot, frame)
        if last:
            sent.append(slot)

    monkeypatch.setattr(_SocketSlot, "put", held)
    if not taken:
        monkeypatch.setattr(recording, "LAST_REPLIES_S", 0.2)
    with held_ports(1) as [port], contextlib.ExitStack() as after:
        endpoint = f"tcp://127.0.0.1:{port}"
        # Last first, pass or fail: end its server, then listen on its port again.
        after.callback(lambda: socket.create_server(("127.0.0.1", port)).close())
        after.callback(lambda: endpoint in _SERVED and _SERVED[endpoint].close())
        serving = threading.Thread(
            target=recording.serve, args=(ca, endpoint), daemon=True
        )
        serving.start()
        deadline, conns = time.monotonic() + 10, []
        for lp in (TRAFFIC, FRONTEND, ENGINE):
            while True:
                try:
                    conns.append(clock_transport.connect(lp, endpoint))
                    break
                except OSError:
                    assert time.monotonic() < deadline, "no authority in 10 seconds"
                    time.sleep(0.05)
        try:
            for conn in conns:
                conn.send((NER, INF, [], INF))
            assert ca.done.wait(10)
            serving.join(1 if taken else 10)
            deadline = time.monotonic() + 5  # short of LAST_REPLIES_S
            while not (tmp_path / recording.STEP_TABLE_FILE).exists():
                assert time.monotonic() < deadline, "no step table before the replies"
                time.sleep(0.05)
            assert serving.is_alive() == taken and not sent
        finally:
            take.set()
        serving.join(10)
        assert not serving.is_alive()
        if taken:
            assert len(sent) == 3, "serve returned before the last reply was sent"
        assert [conn.recv()[0] for conn in conns] == [INF] * 3
        for conn in conns:
            conn.close()
