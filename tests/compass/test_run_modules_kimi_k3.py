# SPDX-License-Identifier: MIT
"""Kimi-K3's meta build: every module classified, its KDA layer priced as
ATOM runs it, and a step priced by the step roofline alone, the KDA
recurrence by hand; at TP8 and TP4 each layer's attention and shared
experts' partial sums all-reduced wherever the layer reduces them, the
reduce an MoE layer's attention hands its decoder at TP8 by hand; and at
TP8 the row-sharded MoE tail of a long forward that replays no graph on a
rank's share of the rows, the routed experts' output reduce-scattered to it,
by hand; and the prefill token-graph buckets a server records, as the
validate walk reads them.

The build owns its process because the driverless declarations are
process-global.
"""

import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import _module

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.step_roofline import Module, StepRooflineBackend
from atom.compass.backends.work import (
    Work,
    allreduce,
    bounds,
    gemm,
    reduce_scatter,
)
from atom.compass.spec import MachineSpec

#: The published Kimi-K3 config (`kimi_k3_config.json`).
CONFIG = json.loads(pathlib.Path(__file__).with_name("kimi_k3_config.json").read_text())
CONFIGURED = "set_current_atom_config(config)\n"
#: The vision tower's config, which ATOM reads through the checkpoint's own
#: configuration code, taken from config.json, as `test_pd_kda_slot.py` takes it.
VISION = """
from types import SimpleNamespace
raw = json.loads((root / "model" / "config.json").read_text())
config.multimodal_config = SimpleNamespace(
    vision_config=SimpleNamespace(**raw["vision_config"])
)
"""
ATTENTION = "language_model.model.layers.0.self_attn"


@functools.cache
def _k3(mode: str = "tp8", kda: tuple = (1,)) -> tuple:
    """Kimi-K3 cut to its KDA layers `kda` (one-based) then a full attention
    one, built at `mode` with its vision tower: by default its first two
    layers, a KDA one with the dense MLP, then an MoE one."""
    assert mla.BUILD.count(CONFIGURED) == 1
    built = mla.BUILD.replace(CONFIGURED, CONFIGURED + VISION)
    text, full = CONFIG["text_config"], len(kda) + 1
    cut = {"kda_layers": list(kda), "full_attn_layers": [full]}
    cut = {**text["linear_attn_config"], **cut}
    text = {**text, "num_hidden_layers": full, "linear_attn_config": cut}
    saved, mla.BUILD = mla.BUILD, built
    try:
        return mla._build(mode, {**CONFIG, "text_config": text})
    finally:
        mla.BUILD = saved


def test_every_module_is_classified_and_the_kda_layer_is_priced_as_atom_runs_it():
    walked = _k3()
    layer = {
        (m.name.removeprefix(ATTENTION), m.kind, m.dims, m.fmt, m.ranks)
        for m in walked
        if m.name.startswith(ATTENTION)
    }

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # 12 of the 96 heads of 128 a rank, the state in fp32: no speculative
    # decoding, so no ReplaySSM. One convolution over q, k and v; one
    # in-projection of q, k, v, the output gate, beta and the forget gate's
    # first factor; the norm over each token's 12 heads.
    assert layer == {
        ("", "kda", (12, 128, 0), "fp32", 1),
        (".conv", "conv", (3 * 1536,), "bf16", 1),
        (".in_proj", "gemm", (4 * 1536 + 12 + 128, 7168), "bf16", 1),
        (".f_b_proj", "gemm", (1536, 128), "bf16", 1),
        (".o_norm", "gated_norm", (1536,), "bf16", 1),
        (".o_proj", "gemm", (7168, 1536), "bf16", 8),
    }
    # SiTU before the dense MLP's padded 4224 and the shared experts' 768.
    assert sorted(m.dims for m in walked if m.kind == "act") == [(768,), (4224,)]
    tower = ("vision_tower", "mm_projector")
    assert not [m for m in walked if m.name.startswith(tower)]


def test_a_decode_step_prices_the_kda_recurrence_by_hand():
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, capture_rung=64)
    cost = StepRooflineBackend(machine, _k3()).price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    print(f"\n{by_name}")
    # 64 tokens read q, k, the gate and v at 12 x 128 and beta at 12, and
    # write o, in bf16; A_log and dt_bias once in fp32; each row reads its
    # 12 x 128 x 128 fp32 state and writes it back. Three products a token
    # and head.
    state = 12 * 128 * 128 * 4
    moved = 64 * 12 * (5 * 128 + 1) * 2 + 12 * 129 * 4 + 2 * 64 * state
    recurrence = Work({"bf16": 6 * 64 * 12 * 128 * 128}, moved)

    assert moved == 101_654_064
    assert by_name["roofline.kda"] == pytest.approx(_module(recurrence, machine))
    assert {"roofline.conv", "roofline.gated_norm", "roofline.act"} <= set(by_name)


#: The linears whose partial sums the layers reduce, by layer and name.
REDUCED = ("self_attn.o_proj", "mlp.down_proj", "shared_experts.down_proj")


def _reduces(walked) -> dict:
    """Each of `REDUCED`'s linears' all-reduce group, by layer and name."""
    return {
        (m.layer, m.name.split(f"layers.{m.layer}.", 1)[1]): m.ranks
        for m in walked
        if m.name.endswith(REDUCED)
    }


@pytest.mark.parametrize("tp", [8, 4])
def test_each_layer_all_reduces_its_attention_and_shared_experts_output(tp):
    walked = _k3(f"tp{tp}", kda=(1, 2))

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # The KDA layer with the dense MLP reduces its attention output in
    # `o_proj` and its MLP's in `down_proj`. At TP8 an MoE layer, KDA or MLA,
    # hands its attention's partial sum to `kimi_k3_post_attention_forward`,
    # which all-reduces it; at TP4 `o_proj` reduces it itself. The latent
    # MoE's shared experts' partial sum is all-reduced after them at either.
    moe = {"self_attn.o_proj": tp, "block_sparse_moe.shared_experts.down_proj": tp}
    assert _reduces(walked) == {
        (0, "self_attn.o_proj"): tp,
        (0, "mlp.down_proj"): tp,
    } | {(layer, name): r for layer in (1, 2) for name, r in moe.items()}


def test_a_decode_step_prices_the_handed_off_reduce_by_hand():
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, capture_rung=64)
    (o_proj,) = [m for m in _k3() if m.name.endswith("layers.1.self_attn.o_proj")]
    priced = StepRooflineBackend(machine, [o_proj]).price(step).terms
    # The MLA layer's 12 heads of 128 projected to 7168, then the 64 rows'
    # 7168 bf16 elements all-reduced over TP8.
    work = gemm(64, 7168, 12 * 128) + allreduce(8, 64 * 7168 * 2)

    assert [t.seconds for t in priced] == [pytest.approx(_module(work, machine))]


#: `_k3`'s build, each module's `shards` kept.
TAIL_BUILD = mla.BUILD.replace(CONFIGURED, CONFIGURED + VISION).replace(
    "m.fused, m.layer]", "m.fused, m.layer, m.shards]"
)
#: What an MoE layer's row-sharded tail at TP8 runs on a rank's share of the
#: rows, by name: its residual mix, under the layer's names and its `AttnRes`
#: site's, the routed norm and up projection, and the routed experts, whose
#: output it reduce-scatters there.
TAIL = (
    "mlp_attn_res.proj",
    "mlp_attn_res.norm",
    "mlp_attn_res.out_norm",
    "mlp_res_proj",
    "mlp_res_norm",
    "post_attention_layernorm",
    "block_sparse_moe.routed_expert_norm",
    "block_sparse_moe.routed_expert_up_proj",
    "block_sparse_moe.experts",
)
_TEXT = CONFIG["text_config"]
_CUT = {"kda_layers": [1, 2], "full_attn_layers": [3]}
#: Kimi-K3 cut to two KDA layers then a full attention one.
TAIL_CONFIG = {
    **CONFIG,
    "text_config": {
        **_TEXT,
        "num_hidden_layers": 3,
        "linear_attn_config": {**_TEXT["linear_attn_config"], **_CUT},
    },
}


@functools.cache
def _k3_tail(mode: str) -> tuple:
    """Kimi-K3 cut to two KDA layers then a full attention one, as `_k3`
    builds it at `mode`, each module's `shards` kept: a KDA layer with the
    dense MLP, then two MoE layers."""
    assert TAIL_BUILD.count("m.shards]") == 1
    with tempfile.TemporaryDirectory() as root:
        model = pathlib.Path(root) / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(TAIL_CONFIG))
        done = subprocess.run(
            [sys.executable, "-c", TAIL_BUILD, mode, root],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=mla.TREE,
            env={**os.environ, "PYTHONPATH": str(mla.TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return tuple(
        Module(n, k, tuple(d), f, r, x, a, layer, shards=tuple(s))
        for n, k, d, f, a, r, x, layer, s in json.loads(done.stdout.splitlines()[-1])
    )


@pytest.mark.parametrize("tp", [8, 4])
def test_an_moe_layers_row_sharded_tail_runs_on_a_ranks_share_at_tp8(tp):
    """`KimiDecoderLayer.post_attention_forward` row-shards an MoE layer's
    tail at TP8 from 4096 rows on (`takes_row_tail`, past the dual-stream
    threshold of 1024); at TP4 no layer does, nor the dense one."""
    walked = _k3_tail(f"tp{tp}")
    sharded = {
        (m.layer, m.name.split(f"layers.{m.layer}.", 1)[1]): m.shards
        for m in walked
        if m.shards
    }
    tail = {(layer, name): (8, 4096) for layer in (1, 2) for name in TAIL}

    assert not [m.name for m in walked if m.kind == "unclassified"]
    assert sharded == (tail if tp == 8 else {})


#: ATOM's default `ATOM_TOKEN_GRAPH_SIZES`: the prefill token-graph buckets a
#: Kimi-K3 run at DP 1 records under a batch budget of 7168 or more.
BUCKETS = (256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168)


@pytest.mark.parametrize(
    "rows,step,buckets",
    [
        (1024, BatchView((RequestShape(8192, 8192, False),)), BUCKETS),
        (1024, BatchView((RequestShape(8190, 8190, False),)), BUCKETS),
        (512, BatchView((RequestShape(4096, 4096, False),)), ()),
        (
            512,
            BatchView((RequestShape(4096, 4096, False),), group_needs_eager=True),
            BUCKETS,
        ),
        (0, BatchView((RequestShape(4096, 4096, False),)), BUCKETS),
        (0, BatchView((RequestShape(7168, 7168, False),)), BUCKETS),
        (0, BatchView((RequestShape(4095, 4095, False),)), ()),
        (0, BatchView((RequestShape(8, 4096, True),) * 512, capture_rung=512), ()),
    ],
    ids=[
        "8192",
        "8190-padded",
        "4096-eager",
        "4096-refused-a-graph",
        "4096-token-graph",
        "7168-token-graph",
        "below-4096",
        "decode-graph",
    ],
)
def test_a_long_prefill_prices_the_row_sharded_tail_by_hand(rows, step, buckets):
    """On a forward of 4096 rows or more that replays no graph, past the
    largest of the run's prefill token-graph buckets or refused a graph by
    its attention backend, the routed up projection runs on a rank's eighth
    of the rows, every rank's padded alike, and the routed experts
    reduce-scatter their 3584-wide output in place of the all-reduce; on any
    other step, a token graph's or a decode rung's recording among them,
    every row and the all-reduce."""
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    walked = _k3_tail("tp8")
    tokens = sum(r.query_tokens for r in step.requests)

    def price(name, shards=None):
        (m,) = [m for m in walked if m.name.endswith(f"layers.1.{name}")]
        m = m if shards is None else dataclasses.replace(m, shards=shards)
        backend = StepRooflineBackend(machine, [m], buckets=buckets)
        return m, sum(t.seconds for t in backend.price(step).terms)

    up, priced = price("block_sparse_moe.routed_expert_up_proj")
    work = gemm(rows or tokens, *up.dims[:2], up.act, up.fmt)
    assert priced == pytest.approx(_module(work, machine), rel=1e-12)

    def comm(work):
        return bounds(work, machine)["comm"]

    _, moe = price("block_sparse_moe.experts")
    _, whole = price("block_sparse_moe.experts", shards=())
    if rows:
        scattered = reduce_scatter(8, rows * 8 * 3584 * 2)
        whole += comm(scattered) - comm(allreduce(8, tokens * 3584 * 2))
    assert moe == pytest.approx(whole, rel=1e-12)


#: `validate.bound.walked` of a server's arguments, the vision tower's config
#: given as `VISION` gives it: the buckets, then the first MoE layer's routed
#: up projection.
WALKED = """
import dataclasses, json, pathlib, sys
from types import SimpleNamespace
from compass.engines.atom.capture import forward
from compass.engines.atom.validate import bound
root = pathlib.Path(sys.argv[1])
raw = json.loads((root / "config.json").read_text())
made = forward._config
def _config(*args, **kwargs):
    config = made(*args, **kwargs)
    vision = SimpleNamespace(**raw["vision_config"])
    config.multimodal_config = SimpleNamespace(vision_config=vision)
    return config
forward._config = _config
modules, buckets = bound.walked(["--model", str(root), *sys.argv[2:]], "gfx950", 0, True)
(up,) = [m for m in modules if m.name.endswith("layers.1.block_sparse_moe.routed_expert_up_proj")]
print(json.dumps([buckets, dataclasses.asdict(up)]))
"""


@pytest.mark.parametrize("eager", [False, True], ids=["graphs", "eager"])
def test_the_validate_walk_gives_the_roofline_the_buckets_a_server_records(eager):
    """`validate.bound.walked`, whose modules `validate.bound` and `compass
    validate` price a server's steps on, reads the prefill token-graph
    buckets a Kimi-K3 server at TP8 and DP 1 records off its built model:
    ATOM's default, none where it runs eagerly. A 4096-row prefill's routed
    up projection then runs every row under the token graph, a rank's eighth
    eagerly."""
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "config.json").write_text(json.dumps(TAIL_CONFIG))
        args = ["-tp", "8", "--kv-cache-dtype", "fp8"] + ["--enforce-eager"] * eager
        done = subprocess.run(
            [sys.executable, "-c", WALKED, root, *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=mla.TREE,
            env={**os.environ, "PYTHONPATH": str(mla.TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    buckets, fields = json.loads(done.stdout.splitlines()[-1])
    up = Module(**{k: tuple(v) if type(v) is list else v for k, v in fields.items()})
    step = BatchView((RequestShape(4096, 4096, False),))
    priced = StepRooflineBackend(machine, [up], buckets=buckets).price(step)
    work = gemm(512 if eager else 4096, *up.dims[:2], up.act, up.fmt)

    assert tuple(buckets) == (() if eager else BUCKETS)
    assert sum(t.seconds for t in priced.terms) == pytest.approx(
        _module(work, machine), rel=1e-12
    )
