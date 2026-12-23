# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's plugin and simulated worker under a run, without SGLang: the hook
targets `plugin.general` registers, each with its hook type; the refusals of
`runner.Runner.initialize`; and the step `runner.Worker` charges on its LP's
clock.

SGLang is in no gate image, so the modules `runner` imports are stand-ins whose
every name is a class that keeps its keyword arguments, and `runner` is loaded
over them as a module no other test sees.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.engines.sglang import plugin, project

M = "sglang.srt.managers."
CONTROLLER = M + "data_parallel_controller.DataParallelController."
#: Each hook `general` registers under a run: its target and hook type.
REGISTERED = [
    (CONTROLLER + "__init__", "before"),
    (CONTROLLER + "__init__", "around"),
    (CONTROLLER + "event_loop", "replace"),
    (M + "io_struct.sock_recv", "replace"),
    ("sglang.srt.entrypoints.http_server._freeze_gc_after_server_warmup", "replace"),
    ("sglang.srt.entrypoints.http_server._setup_and_run_http_server", "around"),
    ("sglang.srt.distributed.bootstrap._bind_threads_if_cpu", "replace"),
    (M + "scheduler.Scheduler.__init__", "around"),
    (M + "scheduler.Scheduler.init_tp_model_worker", "replace"),
    (M + "scheduler.Scheduler.on_idle", "around"),
    (M + "detokenizer_manager.DetokenizerManager.__init__", "around"),
    (M + "tokenizer_manager.TokenizerManager.__init__", "around"),
]
#: The registrations whose hook is a function of the plugin's, by name.
NAMED = {
    (CONTROLLER + "__init__", "before"): "check_dispatch",
    (CONTROLLER + "event_loop", "replace"): "_controller_loop",
    (M + "io_struct.sock_recv", "replace"): "_sock_recv",
    (
        M + "scheduler.Scheduler.init_tp_model_worker",
        "replace",
    ): "_init_tp_model_worker",
    (M + "scheduler.Scheduler.on_idle", "around"): "_on_idle",
    (
        "sglang.srt.entrypoints.http_server._setup_and_run_http_server",
        "around",
    ): "_serve",
}
#: The SGLang modules `runner` imports.
SGLANG = (
    "sglang.srt.configs.load_config",
    "sglang.srt.layers.logits_processor",
    "sglang.srt.managers.tp_worker",
    "sglang.srt.managers.utils",
    "sglang.srt.mem_cache.allocator",
    "sglang.srt.mem_cache.kv_cache_configurator",
    "sglang.srt.mem_cache.memory_pool",
    "sglang.srt.model_executor.model_runner",
    "sglang.srt.model_executor.model_runner_components.layer_setup",
    "sglang.srt.model_executor.model_runner_components.load_model_utils",
    "sglang.srt.model_loader.loader",
    "sglang.srt.model_loader.utils",
    "sglang.srt.runtime_context",
)
MACHINE = json.loads(
    (Path(__file__).parents[1] / "machines" / "mi355x-gpu40.json").read_text()
)


def test_general_registers_each_target_with_its_hook_type(monkeypatch, tmp_path):
    registered = []
    hook_registry = NS(
        HookRegistry=NS(
            register=lambda target, hook, hook_type: registered.append(
                (target, hook, hook_type)
            )
        ),
        HookType=NS(BEFORE="before", AROUND="around", REPLACE="replace"),
    )
    io_struct = NS(_USE_PICKLE_IPC=True)
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", hook_registry)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", NS(io_struct=io_struct))
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    run = {"engine": "sglang", "bound_s": 600.0}
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    plugin.general()
    assert sorted((t, k) for t, _, k in registered) == sorted(REGISTERED)
    by_key = {(t, k): h for t, h, k in registered}
    assert {key: by_key[key] for key in NAMED} == {
        key: getattr(plugin, name) for key, name in NAMED.items()
    }
    assert io_struct._USE_PICKLE_IPC is False


def _stand_in(name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def attr(attr_name: str) -> type:
        if attr_name.startswith("__"):
            raise AttributeError(attr_name)
        cls = type(attr_name, (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        setattr(module, attr_name, cls)
        return cls

    module.__getattr__ = attr
    return module


@pytest.fixture
def runner(monkeypatch):
    """`compass.engines.sglang.runner`, loaded over stand-ins for SGLang."""
    parents = set()
    for name in SGLANG:
        parts = name.split(".")
        for parent in (".".join(parts[:i]) for i in range(1, len(parts))):
            if parent not in parents:
                parents.add(parent)
                monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        monkeypatch.setitem(sys.modules, name, _stand_in(name))
    spec = importlib.util.find_spec("compass.engines.sglang.runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Mystery = type("Mystery", (nn.Module,), {"__module__": "fixture.layers"})


def _initialize(
    runner, monkeypatch, *, run=None, rt=True, tp_rank=0, drafter=False, **parallel
):
    """`Runner.initialize` on a run that passes every refusal but the layer
    match, with `run`'s keys and the server's `parallel` coordinates over it; a
    key `run` sets to None is left out of the run file."""
    base = {"on_refusal": "abort", "step_roofline": True, "machine": MACHINE}
    spec = (
        None
        if run is None
        else {k: v for k, v in (base | run).items() if v is not None}
    )
    monkeypatch.setattr(runfile, "spec", lambda: spec)
    monkeypatch.setattr(clock, "installed", lambda: object() if rt else None)
    p = NS(**({"tp_rank": tp_rank, "pp_size": 1, "attn_dp_enabled": False} | parallel))
    monkeypatch.setattr(runner, "get_parallel", lambda: p)
    r = runner.Runner()
    r.spec_algorithm = NS(is_none=lambda: not drafter)
    r.init_memory_saver_adapter = lambda: None
    r.load_model = lambda: setattr(r, "model", nn.Sequential(Mystery()))
    r.model_config = NS(num_hidden_layers=1, num_attention_layers=1)
    r.configure_kv_cache_dtype = lambda: setattr(r, "kv_cache_dtype", torch.bfloat16)
    r.initialize()


@pytest.mark.parametrize(
    "case, error, match",
    [
        ({}, RuntimeError, "set ATOM_COMPASS_RUN"),
        ({"run": {}, "rt": False}, RuntimeError, "general plugin installed"),
        ({"run": {}, "tp_rank": 1}, RuntimeError, "general plugin installed"),
        ({"run": {}, "pp_size": 2}, ValueError, "PP 2,"),
        ({"run": {}, "attn_dp_enabled": True}, ValueError, "DP attention True"),
        ({"run": {}, "drafter": True}, ValueError, "no drafter"),
        ({"run": {"on_refusal": "mark"}}, ValueError, "on_refusal abort"),
        ({"run": {"on_refusal": None}}, ValueError, "on_refusal abort"),
        ({"run": {"step_linear": {}}}, ValueError, "prices them by the step roofline"),
        ({"run": {}}, ValueError, "matches no layer of class Mystery at 0"),
    ],
)
def test_the_runner_refuses_what_it_does_not_simulate(
    runner, monkeypatch, case, error, match
):
    with pytest.raises(error, match=match):
        _initialize(runner, monkeypatch, **case)


def test_a_rank_past_tp_rank_0_holds_no_clock(runner, monkeypatch):
    with pytest.raises(ValueError, match="matches no layer"):
        _initialize(runner, monkeypatch, run={}, rt=False, tp_rank=1)


@pytest.mark.parametrize("on_lp", [True, False])
def test_a_step_charges_its_price_on_its_lp_clock(runner, on_lp):
    advanced, viewed = [], []
    rt = NS(now=2.0, advance_to=advanced.append) if on_lp else None
    backend = NS(price=lambda view: viewed.append(view) or NS(seconds=0.25))
    worker = runner.Worker()
    worker.model_runner = NS(rt=rt, backend=backend)
    batch = NS(
        forward_mode=NS(is_decode=lambda: True), seq_lens_cpu=[5, 9], reqs=[1, 2]
    )
    out = worker.forward_batch_generation(batch)
    assert out.next_token_ids.tolist() == [0, 0]
    # A rank with no clock is past TP rank 0: its rank 0 prices and charges.
    if on_lp:
        assert advanced == [2.25]
        assert viewed == [project.batch_view(batch)]
    else:
        assert advanced == viewed == []
