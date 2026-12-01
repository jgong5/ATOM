# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash's prefill under `--kv_cache_dtype fp8`, with no device.

`planes.prefill_window` copies each request's window ring, ahead of the
step's rows, into the staging buffer the step reserved, which the FP8
attention reads as its extend source. It takes the forward's `BatchStep`,
whose `request_*` fields are numpy arrays that no graph holds, and passes
the fields its kernel reads to a launcher, which is the leaf (the ruling on
#2446, extended by the ruling on #4125). Compass off, `_stage_window`
launches with the arguments it launched with before; `compass trace ops`
traces TP4's prefill at gfx950 and gfx1250, each layer's staging one leaf.
"""

import json
import os
import re
import subprocess
import sys

import pytest
import torch
from test_capture_ir import _ops
from test_capture_packed_window import _geometry, _host_step, _OnDevice, _same
from test_capture_v41_flash import TEXT, traced

from atom.compass.artifacts import ArtifactStore, Kind, Topology
from atom.compass.capture import driverless

ARGS = "--prefill 512 1 -- --kv_cache_dtype fp8"
ARCHES = ["gfx950", "gfx1250"]
PLANES = "atom.model_ops.attentions.deepseek_v41.planes"
#: The function that took the step, and its launcher.
PREFILL_WINDOW, STAGE = f"{PLANES}:prefill_window", f"{PLANES}:_launch_stage_window"
FP8 = "aiter.mla_sparse_prefill_v41.default"


def _own_process(request):
    """Run the calling test again in a process of its own, with an arch
    declared there: importing the staging imports aiter, which needs one,
    once per process. True in the parent, which then has nothing left to
    do."""
    if "COMPASS_ARCH_DECLARED" in os.environ:
        return False
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        + [f"{__file__}::{request.node.name}"],
        env={**os.environ, "COMPASS_ARCH_DECLARED": "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-4000:]
    return True


def test_compass_off_the_window_staging_launches_with_its_steps_fields(
    request, tmp_path, monkeypatch
):
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    import triton
    from triton.runtime.jit import JITFunction

    from atom.model_ops.attentions.deepseek_v41 import planes
    from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan

    launched = []

    def run(kernel, *args, grid, warmup, **kwargs):
        launched.append((kernel, grid, args, kwargs))

    monkeypatch.setattr(JITFunction, "run", run)
    geometry = _geometry()
    ring, dim = geometry.ring_slots, geometry.head_dim
    # A prefill of three requests run at a width of 12 rows over 4 requests,
    # its staging reserved wider than the step: 4 rings, then the 12 rows.
    spans = (
        RequestSpan(0, 0, 0, 5, 2),
        RequestSpan(1, 130, 5, 1, 0),
        RequestSpan(2, 7, 6, 3, 1),
    )
    step = _host_step(spans, is_prefill=True, running_bs=4, running_tokens=12)
    rows = 4 * ring + 12
    staging = torch.empty(rows * (dim + dim // 32) + 64, dtype=torch.uint8)
    step.prefill_window_staging = staging.as_subclass(_OnDevice)
    history = tuple(
        torch.empty(4 * ring, width, dtype=torch.uint8).as_subclass(_OnDevice)
        for width in (dim, dim // 32)
    )

    source, tail = planes.prefill_window(history, step, ring)

    # Each field read off the step, in the kernel's order, over every request.
    expected = (*history, *source, step.slots, step.cu_seqlens_q, ring, dim)
    [(kernel, grid, args, kwargs)] = launched
    assert kernel is planes._stage_window
    assert grid == (triton.cdiv(ring, 16), 4) and not kwargs
    assert len(args) == len(expected)
    for slot, (arg, want) in enumerate(zip(args, expected)):
        assert _same(arg, want), (slot, arg, want)
    # the rings, then the rows, on a data plane and then a scale plane
    start = staging.data_ptr()
    assert [p.data_ptr() - start for p in source] == [0, rows * dim]
    assert [p.data_ptr() - start for p in tail] == [
        4 * ring * dim,
        rows * dim + 4 * ring * (dim // 32),
    ]


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    """The prefill traced at each of `ARCHES`, at once: by arch, its finished
    process and the root it ran under."""
    keys = [(ARGS, arch, "") for arch in ARCHES]
    return dict(zip(ARCHES, traced(tmp_path_factory, *keys)))


def _graphs(done, root) -> list:
    """Each graph `done` published under `root`."""
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert done.returncode == 0 and tokens, done.stderr[-4000:]
    store, rank = ArtifactStore(str(root / "store")), Topology().ranks()[0]
    return [
        json.loads(
            store.read(store.key_from_token(Kind.OP_GRAPH, token)).read_member(
                "graph", rank, "json"
            )
        )
        for token in tokens
    ]


@pytest.mark.parametrize("arch", ARCHES)
def test_each_layer_s_window_staging_is_a_leaf_holding_no_step(arch, traces):
    """Before the launcher, the trace exited 1: `prefill_window` has no
    contract a graph can hold, an ndarray in it."""
    graphs = _graphs(*traces[arch])

    roles = dict.fromkeys(("data", "scale"), "kv")
    roles |= dict.fromkeys(
        ("output", "output_scale", "slots", "cu_seqlens_q"), "metadata"
    )
    for graph in graphs:
        leaves = _ops(graph["region"])
        assert PREFILL_WINDOW not in {op["op"] for op in leaves}
        stages = [op for op in leaves if op["op"] == STAGE]
        attention = [op for op in leaves if op["op"] == FP8]
        assert stages and len(stages) == len(attention)
        for stage, attend in zip(stages, attention):
            args = stage["args"]
            assert all(type(v) is int or "shape" in v for v in args.values()), args
            assert {s: args[s]["role"] for s in roles} == roles
            assert (args["ring"], args["dim"]) == (
                TEXT["sliding_window"],
                TEXT["head_dim"],
            )
            # it stages the planes its layer's attention reads
            assert [args[s]["shape"] for s in ("output", "output_scale")] == [
                attend["args"][s]["shape"] for s in ("kv", "kv_scale")
            ]
