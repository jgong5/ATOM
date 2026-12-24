# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run file, and the worker's runner that `run.runner` installs from it."""

import dataclasses
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch
from test_memory_readings import (
    CAPTURE_SIZES,
    CONFIG_JSON,
    DOCUMENT,
    GPU_MEMORY_UTILIZATION,
    MAX_NUM_BATCHED_TOKENS,
    META_8B,
    READINGS,
    with_readings,
)
from transformers import PretrainedConfig

from compass.engines.atom import run as compass_run
from compass.engines.atom.run.step_grid import keyed
from compass.pricing.step.step_stub import Coefficients


def _run_file(out: Path, **overrides) -> Path:
    """`out`'s run file with `overrides`. Its default clock endpoint is
    in-process and takes no port; a run whose authority another process serves
    names one on a held port."""
    run = {
        "clock_endpoint": f"inproc:{uuid.uuid4().hex}",
        "bound_s": 600.0,
        "admission_s": 0.54e-3,
        "ipc_s": 2.0**-14,
        "stream_s": 2.0**-12,
        "step_stub": dataclasses.asdict(Coefficients()),
        "machine": DOCUMENT,
        "store": str(out / "store"),
        "out_dir": str(out),
    } | overrides
    if run["step_stub"] is None:  # the step roofline alone (`cost_overrides`)
        del run["step_stub"]
    (out / "run.json").write_text(json.dumps(run))
    return out / "run.json"


def _installed(
    monkeypatch,
    tmp_path,
    *,
    eager,
    piecewise=False,
    dp=1,
    dpa=False,
    ep=False,
    sizes=None,
    readings=READINGS[1],
    **run,
):
    """A worker's runner after `run.runner` installed its readings, the entry
    holding `readings`."""
    path = _run_file(tmp_path, **run)
    monkeypatch.setenv(compass_run.ENV, str(path))
    (tmp_path / "config.json").write_text(CONFIG_JSON.read_text())
    hf = PretrainedConfig.from_dict(json.loads(CONFIG_JSON.read_text())["text_config"])
    runner = SimpleNamespace(
        config=SimpleNamespace(
            model=str(tmp_path),
            hf_config=hf,
            tensor_parallel_size=1,
            enable_dp_attention=dpa,
            enable_expert_parallel=ep,
            parallel_config=SimpleNamespace(
                data_parallel_size=dp, data_parallel_rank=0
            ),
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=256,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            torch_dtype=torch.bfloat16,
            enforce_eager=eager,
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=list(sizes or CAPTURE_SIZES)
            ),
            capture_sizes=list(sizes or CAPTURE_SIZES),
            kv_transfer_config={},
        ),
        _tr_hybrid_active=lambda: piecewise,
    )
    machine = run.get("machine", DOCUMENT)
    with_readings(runner, tmp_path / "store", readings, machine)
    # A law that states no engine config was fitted under this deployment's.
    written = json.loads(path.read_text())
    for law in compass_run.entries(written, compass_run.STEP_LINEAR):
        law.setdefault("engine_config", keyed(runner.config))
    path.write_text(json.dumps(written))
    compass_run.runner(runner, META_8B)
    return runner
