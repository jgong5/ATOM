# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash's prefill under `--kv_cache_dtype fp8`, with no device.

`planes.prefill_window` copies each request's window ring, ahead of the
step's rows, into the staging buffer the step reserved, which the FP8
attention reads as its extend source. It takes the forward's `BatchStep`,
whose `request_*` fields are numpy arrays that no graph holds, and passes
the fields its kernel reads to a launcher, which is the leaf (the ruling on
#2446, extended by the ruling on #4125). Compass off, `_stage_window`
launches with the arguments it launched with before; `compass trace ops`
traces TP4's prefill at gfx950 and gfx1250, each layer's staging one leaf;
and `compass measure ops`, rehearsed off the card (`v41_ops_rehearsal.py`),
binds the staging's planes by name, where `prefill_window` splits them, to
that leaf, to the attention, and to the launches that write the step's own
rows past the rings.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from test_bench_ops_v41_rehearsal import HARNESS, _run
from test_capture_ir import _ops
from test_capture_packed_window import _geometry, _host_step, _OnDevice, _same
from test_capture_v41_flash import TEXT, traced
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import driverless

ARGS = "--prefill 512 1 -- --kv_cache_dtype fp8"
ARCHES = ["gfx950", "gfx1250"]
PLANES = "atom.model_ops.attentions.deepseek_v41.planes"
#: The function that took the step, and its launcher.
PREFILL_WINDOW, STAGE = f"{PLANES}:prefill_window", f"{PLANES}:_launch_stage_window"
ROPE_WINDOW = "atom.model_ops.deepseek_v41.rope_window"
#: Each arch's FP8 attention and the launch that writes its KV rows' RoPE:
#: gfx950's attention fused with its query's RoPE and quant and its output's
#: cast and its RoPE in its query's RMSNorm's launch (upstream PR 2903),
#: gfx1250's neither.
FP8 = {
    "gfx950": "aiter._fused_norm_rope_attn_rope_cast_fwd.default",
    "gfx1250": "aiter.mla_sparse_prefill_v41.default",
}
ROPE = {
    "gfx950": f"{ROPE_WINDOW}:_launch_norm_rope_window",
    "gfx1250": f"{ROPE_WINDOW}:_launch_rope_window",
}


def _staged(arch) -> dict:
    """Each leaf at `arch` that takes the staging's data and scale planes, by
    those slots and the part of the staging they are: the planes whole, raw
    as the staging launch writes them or typed as the attention reads them,
    or the step's own rows past the rings, which RoPE and the window write
    fill."""
    return {
        STAGE: (("output", "output_scale"), "planes"),
        FP8[arch]: (("kv", "kv_scale"), "kv"),
        ROPE[arch]: (("values", "scales"), "tail"),
        f"{PLANES}:_launch_write_planes": (("values", "scales"), "tail"),
    }


#: The test again in a process that declares gfx950 before aiter loads, as
#: Compass's runs declare theirs (`on_arch`): upstream's blockscale
#: quantization reads aiter's fp8 dtype at import, uint8 with no device.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx950", "-m", "pytest")


def _own_process(request):
    """Run the calling test again in a process of its own, with an arch
    declared there: importing the staging imports aiter, which needs one,
    once per process. True in the parent, which then has nothing left to
    do."""
    if "COMPASS_ARCH_DECLARED" in os.environ:
        return False
    done = subprocess.run(
        [sys.executable, *ON_ARCH, "-q", "-p", "no:cacheprovider"]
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
        attention = [op for op in leaves if op["op"] == FP8[arch]]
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


@pytest.fixture(scope="module")
def rehearsed(traces, model_dir):  # noqa: F811
    """`measure ops` rehearsed off the card on each arch's traced prefill, at
    once: by arch, its record of each leaf (`v41_ops_rehearsal.py`)."""
    jobs = {}
    for arch, (done, root) in traces.items():
        assert done.returncode == 0, done.stderr[-4000:]
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(model_dir / name, root / "model" / name)
        atom = ["--model", root / "model", "-tp", "4", "--enforce-eager"]
        atom += ["--level", "0", *ARGS.split()[4:]]
        jobs[arch] = (HARNESS, root / "rehearsal.json", "--arch", arch)
        jobs[arch] += (*ARGS.split()[:3], "--llc-mib", "512")
        jobs[arch] += ("--store", root / "store", "--", *atom)
    with ThreadPoolExecutor(len(jobs)) as pool:
        return dict(zip(jobs, pool.map(lambda job: _run(*job), jobs.values())))


@pytest.mark.parametrize("arch", ARCHES)
def test_measure_ops_binds_the_staging_planes_where_prefill_window_splits_them(
    arch, rehearsed
):
    """Each slot that takes the staging binds the plane of the step's own
    staging that ATOM passes it, by name: the scales `rows * dim` bytes on,
    and the step's own rows past its one request's ring. Before, the staging
    launch's scales bound the staging's start and the attention refused."""
    ring, dim, checked = TEXT["sliding_window"], TEXT["head_dim"], set()
    staged = _staged(arch)
    for r in rehearsed[arch]:
        slots, part = staged.get(r["op"], ((), None))
        specs = dict(ops._specs(json.loads(r["leaf"])["args"]))
        if not slots or specs.get(slots[0], {}).get("role") != "metadata":
            continue  # a decode's ring, or a RoPE of queries alone
        shape = specs[slots[0]]["shape"]
        rows = shape[0] if part != "tail" else ring + shape[-2]
        past = ring * dim if part == "tail" else 0
        offsets = past, rows * dim + past // 32
        for i, (slot, offset) in enumerate(zip(slots, offsets)):
            why = r["op"], slot, r["bound"], r["why"]
            # gfx950's fused attention takes its scales raw, uint8, from
            # ROCm/aiter PR 9115 on: the plane as the staging launch writes it
            plane = "planes" if (r["op"], i) == (FP8["gfx950"], 1) else part
            assert r["bound"][slot] == f"step.prefill_window_staging.{plane}.{i}", why
            name, _, at = r["identity"][slot].rpartition("+")
            assert name.endswith(".prefill_window_staging") and int(at) == offset, why
        if r["op"] == FP8[arch]:
            assert r["verdict"] == "reaches launch", r["why"]
        checked.add(r["op"])

    assert checked == set(staged)
