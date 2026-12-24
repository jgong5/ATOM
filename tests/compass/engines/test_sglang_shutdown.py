# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's shutdown under a run: once the HTTP server returns, after the
run's end, the subprocess watchdog it was passed stops before
`launch_server.py` kills the schedulers, so their killed exits trigger no
SIGQUIT. A server passed no watchdog is refused before it runs.
"""

from types import SimpleNamespace

import pytest

from compass.engines.sglang import plugin


class Watchdog:
    def __init__(self):
        self.running = True

    def stop(self):
        self.running = False


def test_the_watchdog_stops_once_the_server_returns():
    watchdog, serving = Watchdog(), []

    # SGLang v1.0.0's parameters; it sets no attribute of the tokenizer manager.
    def server(
        server_args,
        tokenizer_manager,
        template_manager,
        port_args,
        scheduler_infos,
        subprocess_watchdog,
        execute_warmup_func=None,
        launch_callback=None,
        reserved_socket=None,
    ):
        serving.append((subprocess_watchdog.running, scheduler_infos, reserved_socket))

    manager = SimpleNamespace(_subprocess_watchdog=None)
    plugin._serve(
        server, "args", manager, None, None, "infos", watchdog, reserved_socket="socket"
    )
    assert serving == [(True, "infos", "socket")]
    assert not watchdog.running


def test_a_server_passed_no_watchdog_is_refused():
    served = []

    def without(server_args):
        served.append(server_args)

    def optional(server_args, subprocess_watchdog=None):
        served.append(server_args)

    for server, args in ((without, ()), (optional, ()), (optional, (None,))):
        with pytest.raises(ValueError, match="subprocess_watchdog"):
            plugin._serve(server, "args", *args)
    assert not served
