# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A SIGTERM stops a simulated 1P1D while its one request streams.

`pd_sim.sh` starts the deployment, atomesh its LP `router`. As `deploy.sh`
stops one, the signal goes to the prefill server, then the decode server, and
to the router once the run has ended. The stop cuts decode's stream, which is
no failure of decode's: the router exits 0 and ends the run on nothing.
"""

import contextlib
import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from test_pd_slice import NEEDS_A_PD_RUN, PORTS, PdTraffic, start_pd
from test_vertical_slice import CONSTANT, DOCUMENT, WALL_S, UnansweredRequests

from tests.compass.held_ports import held_ports

ROUTER_ARGS = (
    "--policy round_robin --dp-aware --backend atom --disable-health-check "
    "--disable-circuit-breaker --disable-retries --log-level info"
)
#: The router binary, whose exit status `pd_sim.sh` does not keep: it goes to
#: ``router.rc``. The first `wait` ends at the SIGTERM, the second at the exit.
ROUTER = """\
#!/usr/bin/env bash
[[ $1 == launch ]] || exec atomesh "$@"
trap 'kill -TERM $!' TERM
atomesh "$@" &
wait $!
wait $!
echo $? >"${0%/*}/rc.part"
mv "${0%/*}/rc.part" "${0%/*}/router.rc"
"""


class StoppingTraffic(PdTraffic):
    """Sends the two servers a SIGTERM once a few events have streamed."""

    http, stream = "traffic->router:http", "router->traffic:stream"
    stopped = False

    def _take(self):
        super()._take()
        if len(self.events) > 3 and not self.stopped:
            self.stopped = True
            # `pd_sim.sh`'s children, in the order it started them.
            pid = self.server.pid
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text()
            _authority, prefill, decode, _router = map(int, children.split())
            os.kill(prefill, signal.SIGTERM)
            os.kill(decode, signal.SIGTERM)


@NEEDS_A_PD_RUN
def test_a_sigterm_during_a_stream_blames_no_decode(tmp_path, monkeypatch):
    monkeypatch.setattr("test_vertical_slice.MAX_TOKENS", 1500)  # far past the stop
    atomesh = tmp_path / "atomesh"
    atomesh.write_text(ROUTER)
    atomesh.chmod(0o755)
    start = time.monotonic()
    log, status = tmp_path / "pd_sim.log", tmp_path / "router.rc"

    def until(done):
        while not done():
            assert time.monotonic() - start < WALL_S, log.read_text()
            time.sleep(0.1)

    with held_ports(len(PORTS)) as drawn:
        ports = dict(zip(PORTS, drawn))
        sides = {"ATOMESH": str(atomesh), "ROUTER_ARGS": ROUTER_ARGS}
        run_file, sim = start_pd(tmp_path, ports, "1", CONSTANT, DOCUMENT, **sides)
        watchdog = threading.Timer(WALL_S, os.killpg, (sim.pid, signal.SIGKILL))
        watchdog.start()
        try:
            until(lambda: "pd_sim: ready" in log.read_text() or sim.poll() is not None)
            assert sim.poll() is None, log.read_text()
            run = json.loads(run_file.read_text())
            traffic = StoppingTraffic(
                run, ports["ROUTER_PORT"], sim, scrape_port=ports["PREFILL_PORT"]
            )
            with pytest.raises(UnansweredRequests):
                traffic.run()
            code = sim.wait(WALL_S)
            until(status.exists)
        finally:
            watchdog.cancel()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(sim.pid, signal.SIGKILL)
            sim.wait()
    said = (tmp_path / "router.log").read_text()
    print(f"\n{time.monotonic() - start:.1f} s, {len(traffic.events)} events")
    print(f"pd_sim.sh exited {code}, the router {status.read_text()}")
    print("\n".join(said.splitlines()[-8:]))
    assert (code, int(status.read_text())) == (0, 0), log.read_text()
    assert ", after a stop" in said, said  # the stop did cut decode's stream
    assert "ending the run" not in said, said
