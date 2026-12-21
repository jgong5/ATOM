# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run's lazy traces with ATOM's GPU forward timer on, as a simulated
server's start turns it on (`drive.run.timer_env`).

The lazy-trace process inherits the server's environment, and the runner it
builds at its first trace steps every later one. A step under a drafter is no
dummy run, so ATOM's timer would time it on a capture's events, which have no
elapsed time: polled at the next forward, they would end the run. A capture's
runner times nothing.
"""

import dataclasses
import json
import os
import pathlib

from compass.cost.artifacts import Kind
from compass.cost.artifacts.store import ENTRY_FILE
from compass.engines.atom import run
from compass.engines.atom.drive.run import DEVICE_TIMER, timer_env
from compass.engines.atom.capture.forward import decode

#: Qwen3.5-35B-A3B-FP8, traced under its MTP drafter.
CONFIG = pathlib.Path(__file__).with_name("qwen3_5_35b_a3b_fp8_config.json")
MTP1 = "--method", "mtp", "--num-speculative-tokens", "1"


def _counted_clean() -> None:
    """In the lazy-trace process: this checkout's source roots counted clean,
    as `test_capture_ir.MAIN` counts them, so its traces publish."""
    from compass.cost.artifacts import provenance

    for name in ("git_tree_root", "git_described_root"):
        resolve = getattr(provenance, name)
        setattr(
            provenance,
            name,
            lambda *a, _resolve=resolve, **k: dataclasses.replace(
                _resolve(*a, **k), dirty=0
            ),
        )


def test_a_lazy_trace_process_publishes_two_shapes_with_the_server_s_timer_on(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(DEVICE_TIMER, raising=False)
    for name, value in timer_env(os.environ).items():
        monkeypatch.setenv(name, value)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    args, store = ["--model", str(tmp_path / "model"), *MTP1], tmp_path / "store"
    shapes = decode(1), decode(2)
    tracing = run._trace_process()
    try:
        tracing.submit(_counted_clean).result()
        for shape in shapes:
            traced = tracing.submit(run._trace, str(store), args, "gfx942", shape)
            assert traced.result() == {}
    finally:
        tracing.shutdown()

    entries = (store / Kind.OP_GRAPH.value).glob(f"[!.]*/{ENTRY_FILE}")
    published = [json.loads(path.read_bytes())["key"]["shape"] for path in entries]
    # Each shape's target graph and its drafter's.
    assert sorted(published) == sorted(2 * [str(shape) for shape in shapes])
