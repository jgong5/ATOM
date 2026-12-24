# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiperf's proxy threads have ended by the time its proxy manager's stop returns.

aiperf's own manager closes each proxy's sockets under the thread still using
them, which can kill the process, so the case runs in its own interpreter.
Skips by name as ``test_harness_traffic_lp.py`` does.
"""

import subprocess
import sys

import pytest
from test_harness_traffic_lp import _missing

if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 56a0cf70 and compass-harness: {_why}",
        allow_module_level=True,
    )

# compass_harness comes before the system controller, as plugin discovery loads
# it in a run: a module already loaded is not rebound.
STOP = """
import asyncio, os, tempfile, types
import compass_harness, zmq
ended, proxy = [], zmq.proxy_steerable
def recorded(*sockets, **named):
    try:
        ended.append(proxy(*sockets, **named))
    except BaseException as error:
        ended.append(repr(error))
zmq.proxy_steerable = recorded
from aiperf.config.comm.ipc import ZMQIPCConfig
from aiperf.controller.system_controller import ProxyManager
async def main():
    # A socket path is short, so not under a long TMPDIR.
    with tempfile.TemporaryDirectory(dir="/tmp", ignore_cleanup_errors=True) as path:
        cfg = types.SimpleNamespace(comm_config=ZMQIPCConfig(path=path))
        manager = ProxyManager(run=types.SimpleNamespace(cfg=cfg))
        await manager.initialize_and_start()
        await asyncio.sleep(0.3)
        await manager.stop()
        print(ended, flush=True)
    os._exit(0)  # a thread left running would hold the exit
asyncio.run(main())
"""


def test_each_proxy_thread_has_returned_when_the_stop_returns():
    done = subprocess.run(
        [sys.executable, "-c", STOP],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, "[0, 0, 0]\n"), done.stderr
