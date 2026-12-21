# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A spawned process that made a lookup's lazy-trace process exits when it
raises, as a DP rank's runner does on a lazy trace that failed.

Its exit joins its non-daemon children before its threads' exit hooks run,
the one that stops an executor's worker among them, so the trace process,
idle, must be stopped first.
"""

import multiprocessing
import os
from multiprocessing.connection import wait

from compass.engines.atom import run

#: Wall seconds the process has to exit once it has raised.
EXIT_S = 30


def _raise_with_a_trace_process(conn):
    """Make a trace process, say so once its worker runs, and raise."""
    tracing = run._trace_process()
    conn.send(tracing.submit(os.getpid).result())
    raise RuntimeError("a lazy trace of prefill T=1 B=1 failed")


def test_a_process_that_raises_with_a_trace_process_exits():
    spawn = multiprocessing.get_context("spawn")
    receive, send = spawn.Pipe(duplex=False)
    runner = spawn.Process(target=_raise_with_a_trace_process, args=(send,))
    runner.start()
    try:
        ready = wait([receive, runner.sentinel], timeout=300)
        assert receive in ready, f"no trace process ran ({runner.exitcode})"
        runner.join(EXIT_S)
        # None: still up, joining its trace process.
        assert runner.exitcode == 1, f"exit code {runner.exitcode} after {EXIT_S} s"
    finally:
        runner.kill()  # its trace process dies with it (enable_orphan_reaping)
