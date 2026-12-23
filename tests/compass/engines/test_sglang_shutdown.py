# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's shutdown under a run: once the HTTP server returns, after the
run's end, the subprocess watchdog stops before `launch_server.py` kills the
schedulers, so their killed exits trigger no SIGQUIT.

SGLang is in no gate image, so the hook registry `plugin.general` registers
with is a stand-in that records each hook.
"""

import json
import sys
from types import SimpleNamespace

from compass.core import hooks, runfile
from compass.engines.sglang import plugin

SERVE = "sglang.srt.entrypoints.http_server._setup_and_run_http_server"


class Watchdog:
    def __init__(self):
        self.running = True

    def stop(self):
        self.running = False


def _registered(monkeypatch, tmp_path) -> dict:
    """Each (target, hook type) `plugin.general` registers under a run, to its hook."""
    registered = {}
    hook_registry = SimpleNamespace(
        HookRegistry=SimpleNamespace(
            register=lambda target, hook, hook_type: registered.setdefault(
                (target, hook_type), hook
            )
        ),
        HookType=SimpleNamespace(BEFORE="before", AROUND="around", REPLACE="replace"),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", hook_registry)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers", SimpleNamespace(io_struct=SimpleNamespace())
    )
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps({"engine": "sglang", "bound_s": 600.0, "out_dir": str(tmp_path)})
    )
    monkeypatch.setenv(runfile.ENV, str(run))
    plugin.general()
    return registered


def test_the_watchdog_stops_once_the_server_returns(monkeypatch, tmp_path):
    serve = _registered(monkeypatch, tmp_path)[(SERVE, "around")]
    manager = SimpleNamespace(_subprocess_watchdog=Watchdog())
    serving = []

    def server(server_args, tokenizer_manager, *args, **kwargs):
        serving.append((tokenizer_manager._subprocess_watchdog.running, args, kwargs))

    serve(server, "args", manager, "infos", reserved_socket=None)
    assert serving == [(True, ("infos",), {"reserved_socket": None})]
    assert not manager._subprocess_watchdog.running


def test_a_server_without_a_watchdog_returns(monkeypatch, tmp_path):
    serve = _registered(monkeypatch, tmp_path)[(SERVE, "around")]
    serve(lambda *a: None, "args", SimpleNamespace(_subprocess_watchdog=None))
