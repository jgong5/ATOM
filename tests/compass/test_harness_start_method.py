# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""compass-harness starts aiperf's services by fork, whatever the default.

Under forkserver, the default from Python 3.14, a service's parent is the fork
server, and aiperf's parent-death check exits it. Each case runs in its own
interpreter, which sets forkserver before importing compass_harness. Skips by
name as ``test_harness_traffic_lp.py`` does.
"""

import subprocess
import sys

import pytest
from test_harness_traffic_lp import _missing

if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 7e1332c4 and compass-harness: {_why}",
        allow_module_level=True,
    )

FORKSERVER = """
import multiprocessing as mp, os
mp.set_start_method("forkserver")
import compass_harness
"""


def _run(code: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", FORKSERVER + code],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_a_service_started_after_the_cli_s_setting_passes_the_parent_death_check():
    assert _run("""
from aiperf.cli_runner._single_run import _configure_multiprocessing_start_method
from aiperf.common.bootstrap import _install_parent_death_signal
_configure_multiprocessing_start_method(False)
service = mp.Process(target=_install_parent_death_signal, args=(os.getpid(),))
service.start()
service.join()
print(mp.get_start_method(), service.exitcode)
""") == ["fork", "0"]


def test_importing_compass_harness_keeps_the_start_method():
    assert _run("import aiperf.cli_runner\nprint(mp.get_start_method())") == [
        "forkserver"
    ]
