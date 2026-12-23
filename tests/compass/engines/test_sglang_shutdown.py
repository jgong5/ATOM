# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's shutdown under a run: once the HTTP server returns, after the
run's end, the subprocess watchdog stops before `launch_server.py` kills the
schedulers, so their killed exits trigger no SIGQUIT.
"""

from types import SimpleNamespace

from compass.engines.sglang import plugin


class Watchdog:
    def __init__(self):
        self.running = True

    def stop(self):
        self.running = False


def test_the_watchdog_stops_once_the_server_returns():
    manager = SimpleNamespace(_subprocess_watchdog=Watchdog())
    serving = []

    def server(server_args, tokenizer_manager, *args, **kwargs):
        serving.append((tokenizer_manager._subprocess_watchdog.running, args, kwargs))

    plugin._serve(server, "args", manager, "infos", reserved_socket=None)
    assert serving == [(True, ("infos",), {"reserved_socket": None})]
    assert not manager._subprocess_watchdog.running


def test_a_server_without_a_watchdog_returns():
    plugin._serve(lambda *a: None, "args", SimpleNamespace(_subprocess_watchdog=None))
