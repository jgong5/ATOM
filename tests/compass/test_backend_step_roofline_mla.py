# SPDX-License-Identifier: MIT
"""The step roofline over MLA: the absorbed decode, the prefill over each
request's up-projected context, and the routed experts beside a fused shared
expert, dealt out to the ranks under expert parallelism; DeepSeek-V3's meta
build at TP8, at TP8 with EP8 and under DP attention; and an attention layer
with a sliding window, refused by name.

Each price is checked against a count by hand, on a machine with no kernel
floor, once memory-bound and once compute-bound. The builds own their
processes because the driverless declarations are process-global.
"""

import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
from test_backend_step_roofline_v4 import BOUND, EP_OFF, LINK, _module, _price, view

from atom.distributed.dcp_utils import mla_cache_dtype
from compass.cost.spec import MachineSpec
from compass.cost.work import (
    Work,
    _work,
    activated_experts,
    bounds,
    gemm,
    max_rank_load,
)
from compass.engines.atom.run.modules import _mla_paths, _splits_rows
from compass.engines.atom.runner.overrides import FactoriesOnMeta
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = pathlib.Path(__file__).with_name("deepseek_v3_config.json")
MI355X = TREE / "tests" / "compass" / "machines" / "mi355x-node2.json"
#: Heads, the decode kernel's padded heads, latent, rope, no-rope and value.
MLA = (2, 4, 8, 4, 6, 5)
#: The same over two DCP ranks: the group's heads, a "q" prefill's, and its tail.
DCP = {"dims": (*MLA, 4, 4, 16), "ranks": 2}


def _causal_pairs(rows):
    """Each query attends every key up to its own position."""
    return sum(p for q, kv, _ in rows for p in range(kv - q + 1, kv + 1))


@BOUND
def test_an_absorbed_decode_step_by_hand(spec):
    attn = Module("attn", "mla_attention", MLA, "fp8")
    up = Module("up", "mla_up", (2, 6, 5, 8), "fp8", act="fp8")
    rows = [(1, 10, True), (2, 7, True)]
    step = BatchView(tuple(RequestShape(*r) for r in rows), graph_rows=4)
    # Four kernel heads score each pair at 8 + 4 and sum values at 8: Q of 3
    # tokens and the 10 + 7 entries at a byte, the latent output in bf16.
    pairs = _causal_pairs(rows)
    moved = 3 * 4 * 12 + 17 * 12 + 3 * 4 * 8 * 2
    kernel = Work({"fp8": pairs * 4 * (2 * 12 + 2 * 8)}, moved)
    # The graph's 4 rows of 2 tokens: 7 rows, one 6-to-8 and one 8-to-5 GEMM
    # a head.
    head = gemm(7, 8, 6, "fp8", "fp8") + gemm(7, 5, 8, "fp8", "fp8")
    by_name = _price([attn, up], step, spec)

    assert pairs == 23
    assert by_name["roofline.mla_attention"] == pytest.approx(_module(kernel, spec))
    assert by_name["roofline.mla_up"] == pytest.approx(_module(head + head, spec))


@BOUND
def test_a_prefill_step_up_projects_each_context_by_hand(spec):
    attn = Module("attn", "mla_attention", MLA, "fp8")
    up = Module("up", "mla_up", (2, 6, 5, 8), "fp8", act="fp8", rope=4)
    rows = [(4, 4, False), (3, 9, False)]
    # Two heads, QK at 6 + 4 and PV at 5, in bf16: Q and O of 7 tokens, K and
    # V of the 4 + 9 context tokens, cached ones included.
    pairs = _causal_pairs(rows)
    moved = (7 * 2 * (10 + 5) + 13 * 2 * (10 + 5)) * 2
    kernel = Work({"bf16": pairs * 2 * (2 * 10 + 2 * 5)}, moved)
    by_name = _price([attn, up], view(*rows), spec)

    assert pairs == 34
    assert by_name["roofline.mla_attention"] == pytest.approx(_module(kernel, spec))
    # One gather of the 13 rows: beside the product, each row's rope of 4 read
    # at a byte and written in bf16 to both heads' K.
    product = gemm(13, 22, 8, "fp8", "fp8")
    rope = Work({}, 13 * 4 * (1 + 2 * 2))
    assert by_name["roofline.mla_up"] == pytest.approx(_module(product + rope, spec))
    # A zero rope pad is sliced off: QK at 6, and no rope gathered.
    kernel = Work({"bf16": pairs * 2 * (2 * 6 + 2 * 5)}, (7 + 13) * 2 * (6 + 5) * 2)
    padded = [dataclasses.replace(m, zero_rope=True) for m in (attn, up)]
    padded = _price(padded, view(*rows), spec)
    assert padded["roofline.mla_attention"] == pytest.approx(_module(kernel, spec))
    assert padded["roofline.mla_up"] == pytest.approx(_module(product, spec))


@BOUND
@pytest.mark.parametrize(
    "held,fields,joined",
    [(3, {}, 7), (9, {"chunk": 4}, 7), (9, {}, 0), (3, {"zero_rope": True}, 0)],
    ids=["uncached", "chunked", "one-pass", "zero-rope"],
)
def test_a_bf16_prefill_reads_a_joined_rope_once_a_token_by_hand(
    spec, held, fields, joined
):
    attn = Module("attn", "mla_attention", MLA, "fp8", **fields)
    rows, qk = [(4, 4, False), (3, held, False)], 6 if "zero_rope" in fields else 10
    # Each head reads its own no-rope K; the rope K of 4 is one for both heads
    # until the module joins them, but where a gather has written the join.
    moved = (7 + 4 + held) * 2 * (qk + 5) * 2 - joined * 4 * 2
    kernel = Work({"bf16": _causal_pairs(rows) * 2 * (2 * qk + 2 * 5)}, moved)
    priced = _price([attn], view(*rows), spec)["roofline.mla_attention"]

    assert priced == pytest.approx(_module(kernel, spec))


@BOUND
def test_a_fused_shared_expert_takes_every_row_the_experts_run_by_hand(spec):
    group = Module("experts", "moe", EP_OFF + (1,), "fp4", ranks=2)
    deferred = Module("experts", "moe", EP_OFF[:6] + (1, 0, 816, 1), "fp4")
    # The gathered 10 rows each reach 2 routed experts and the shared one,
    # with three top-k ids and weights a row, which the gather carries with
    # each row's bf16 hidden state.
    hit = activated_experts(8, 2, 10) + 1
    experts = Work({"bf16": 2 * 30 * (32 + 16) * 32}, hit * 816 + 10 * (128 + 24))
    gather = 2e-6 + 10 * (32 * 2 + 3 * 2 * 4) / 2 / LINK
    scatter = 2e-6 + 10 * 32 * 2 / 2 / LINK
    step = view((3, 3, False), moe_routed_rows=10)
    assert _price([group], step, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec) + gather + scatter
    )
    # One data-parallel rank whose block leaves the reduce to the next norm:
    # of its graph's 8 rows, its 3 decode tokens alone reach 2 routed experts
    # each and the shared one, a pad row none, and no all-reduce.
    hit = activated_experts(8, 2, 3) + 1
    experts = Work({"bf16": 2 * 9 * (32 + 16) * 32}, hit * 816 + 3 * (128 + 24))
    one = BatchView((RequestShape(1, 4, True),) * 3, graph_rows=8)
    assert _price([deferred], one, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec)
    )


@BOUND
def test_a_fused_shared_expert_under_ep_takes_a_dealt_share_of_rows_by_hand(spec):
    # Two EP ranks of one data-parallel rank, 4 of the 8 experts each and the
    # shared one on both; the next norm reduces the output.
    ep2 = Module("experts", "moe", (8, 4, 2, 32, 32, 2, 1, 0, 1632, 1), "fp4")
    one = BatchView((RequestShape(1, 4, True),) * 5)
    # The busiest rank's routed rows and, of the 5 rows dealt round robin,
    # 3; it reads the experts its rows reach and the shared one, and three
    # top-k ids and weights a routed row.
    load = max_rank_load(5, 2, 8, 2)
    hit = activated_experts(8, 2, 5) / 2 + 1
    experts = Work({"bf16": 2 * (load + 3) * (64 + 32) * 32}, hit * 1632)
    experts += Work({}, load / 2 * (32 * 4 + 24))
    assert _price([ep2], one, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec)
    )


def test_a_meta_tensor_moved_to_the_gpu_stays_on_meta_and_not_to_the_host():
    with FactoriesOnMeta():
        scale = torch.tensor(1.0)
        moved = [scale.to(0), scale.to("cuda", non_blocking=True)]
        moved += [scale.to(device=torch.device("cuda", 0), dtype=torch.float16)]
        with pytest.raises(NotImplementedError, match="meta tensor"):
            scale.to("cpu")

    assert [(t.device.type, t.dtype) for t in moved] == [
        ("meta", torch.float32),
        ("meta", torch.float32),
        ("meta", torch.float16),
    ]


BUILD = """
import json, pathlib, sys, torch
mode, root = sys.argv[1], pathlib.Path(sys.argv[2])
from compass.engines.atom.capture import driverless
driverless.install(str(root), "gfx950")
tp = int(mode[2]) if mode.startswith("tp") else 1
driverless.group(tp, 1)
from atom.config import Config, set_current_atom_config
dpa = dict(enable_expert_parallel="ep8" in mode)
if not mode.startswith("tp"):
    dpa.update(enable_dp_attention=True, dp_logical_size=8)
config = Config(model=str(root / "model"), tensor_parallel_size=tp, load_dummy="empty",
                kv_cache_dtype="fp8", **dpa)
set_current_atom_config(config)
from atom.models.registry import support_model_arch_dict
from atom.utils import resolve_obj_by_qualname
from compass.engines.atom.runner.overrides import FactoriesOnMeta, process_weights_after_loading
from compass.engines.atom.run.modules import walk
model = support_model_arch_dict[config.hf_config.architectures[0]]
torch.set_default_dtype(config.torch_dtype)
with FactoriesOnMeta():
    tree = resolve_obj_by_qualname(model)(config)
    process_weights_after_loading(tree)
if mode.endswith("a2a"):
    # The layout an all-to-all builds a fused shared expert into.
    import dataclasses
    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
    for m in tree.modules():
        if hasattr(m, "expert_layout"):
            m.expert_layout = dataclasses.replace(
                m.expert_layout, mode=SharedExpertMode.LOCAL_REPLICA
            )
walked = [[m.name, m.kind, list(m.dims), m.fmt, m.act, m.ranks, m.fused, m.layer, m.write]
          for m in walk(tree)]
print(json.dumps(walked))
"""


def _printed(script: str, mode: str, config: dict) -> str:
    """The last line `script`, a form of `BUILD`, prints in a process of its own
    for `config` at `mode`."""
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "model").mkdir()
        (pathlib.Path(root) / "model" / "config.json").write_text(json.dumps(config))
        done = subprocess.run(
            [sys.executable, "-c", script, mode, root],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.splitlines()[-1]


def _build(mode: str, config: dict) -> tuple:
    """`config`'s model walked in a process of its own at `mode`: `tp<N>`,
    `tp8ep8` with expert parallelism, and with an all-to-all's expert layout
    `tp8ep8a2a`, or DP attention over 8 ranks, `dpa` or, with expert
    parallelism, `ep8`."""
    script = BUILD.replace("m.write]", "m.write, m.backends, m.rope]")
    return tuple(
        Module(
            *(n, k, tuple(d), f, r, x, a, layer),
            write=tuple(w),
            backends=tuple(b),
            rope=rope,
        )
        for n, k, d, f, a, r, x, layer, w, b, rope in json.loads(
            _printed(script, mode, config)
        )
    )


@functools.cache
def _v3(mode: str) -> tuple:
    return _build(mode, json.loads(CONFIG.read_text()))


def _counts(modules):
    found = {}
    for m in modules:
        key = (m.kind, m.dims, m.fmt, m.act, m.ranks)
        found[key] = found.get(key, 0) + 1
    return found


@pytest.mark.parametrize("mode", ["tp8", "dpa"])
def test_the_v3_build_classifies_every_module(mode):
    found = _counts(_v3(mode))
    heads, dp = (16, 1) if mode == "tp8" else (128, 8)

    assert not [m for m in found if m[0] == "unclassified"]
    # Each layer's MLA at its rank's heads over the fp8 latent cache, and its
    # up-projection, the fp8 block-scaled kv_b_proj, priced as one.
    attn = ("mla_attention", (heads, heads, 512, 64, 128, 128), "fp8", "bf16", 1)
    assert found[attn] == 61
    assert found[("mla_up", (heads, 128, 128, 512), "fp8", "fp8", 1)] == 61
    # Its gather copies the rope the attention reads.
    assert {m.rope for m in _v3(mode) if m.kind == "mla_up"} == {64}
    assert not [m for m in found if m[0] == "gemm" and m[1][1] == 512]
    # The fp8 experts read fp8 activations, the shared expert fused beside the
    # 256 routed ones, an eighth of each expert's 2048 on a rank: its fp8
    # weights and an fp32 scale per 128 by 128 block. At TP8 the next norm
    # all-reduces their output.
    held = 3 * 256 * 7168 + 4 * 56 * (2 * 256 // 128 + 256 // 128)
    moe = (256, 256, 8, 256, 7168, 8, dp, 0, held, 1)
    assert found[("moe", moe, "fp8", "fp8", 8 if dp > 1 else 1)] == 58


def test_the_v3_ep8_build_refuses_its_fused_shared_expert_by_name():
    walked = _v3("ep8")

    assert [m.name for m in walked if m.kind == "unclassified"] == [
        "FusedMoE at model.layers.3.mlp.experts"
    ]
    assert sum(m.kind == "mla_attention" for m in walked) == 61


#: DeepSeek-V3's MoE at TP8 with EP8: 32 of the 256 experts a rank, each at
#: its full 2048, fp8 weights and an fp32 scale per 128 by 128 block, and the
#: shared expert fused beside them; the next norm all-reduces their output.
V3_EP8 = (256, 32, 8, 2048, 7168, 8, 1, 0, 3 * 2048 * 7168 + 4 * 16 * 56 * 3, 1)


def test_the_v3_tp8_ep8_build_classifies_every_module():
    found = _counts(_v3("tp8ep8"))

    assert not [m for m in found if m[0] == "unclassified"]
    assert found[("moe", V3_EP8, "fp8", "fp8", 1)] == 58


def test_the_v3_build_refuses_a_fused_shared_expert_under_an_all_to_all():
    config = {**json.loads(CONFIG.read_text()), "num_hidden_layers": 4}
    walked = _build("tp8ep8a2a", config)

    assert [m.name for m in walked if m.kind == "unclassified"] == [
        "FusedMoE at model.layers.3.mlp.experts"
    ]


def test_the_v3_tp8_ep8_decode_step_at_batch_64_and_context_4096_by_hand():
    machine = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    cost = StepRooflineBackend(machine, _v3("tp8ep8")).price(step)
    moe = {t.name: t.seconds for t in cost.terms}["roofline.moe"]
    # The busiest rank's routed rows, and 8 of the 64 rows dealt round robin
    # through the shared expert; each row from 7168 to 4096 and 2048 to 7168.
    load = max_rank_load(64, 8, 256, 8)
    picks = load + 64 // 8
    # The experts its rows reach and the shared one, read whole, and a routed
    # row's bf16 input and output, with nine top-k ids and weights.
    reached = activated_experts(256, 8, 64) / 8 + 1
    held = V3_EP8[8]
    flops = 2 * picks * (4096 + 2048) * 7168
    experts = Work({"fp8": flops}, reached * held + load / 8 * (7168 * 4 + 72))

    assert load == pytest.approx(74.66, abs=0.01)
    assert reached == pytest.approx(28.81, abs=0.01)
    assert experts.bytes == pytest.approx(1.269e9, rel=1e-3)
    assert moe == pytest.approx(58 * _module(experts, machine))


def test_the_v3_tp8_decode_step_at_batch_64_and_context_4096_by_hand():
    machine = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    cost = StepRooflineBackend(machine, _v3("tp8")).price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    # 16 heads, each of 64 queries scoring 4096 keys at 512 + 64 and summing
    # values at 512, at fp8; every request's 4096 entries of 576 bytes read
    # once, Q at 576 bytes a head, the output at 1024.
    attention = Work(
        {"fp8": 64 * 4096 * 16 * (2 * 576 + 2 * 512)},
        64 * 4096 * 576 + 64 * 16 * 576 + 64 * 16 * 1024,
    )
    # Per head, 64 rows from 128 to 512 and 512 to 128 against fp8 weights.
    head = gemm(64, 512, 128, "fp8", "fp8") + gemm(64, 128, 512, "fp8", "fp8")
    up = Work({"fp8": 16 * head.flops_by_format["fp8"]}, 16 * head.bytes, launches=1)

    assert attention.flops_by_format["fp8"] == pytest.approx(9.127e9, rel=1e-3)
    assert attention.bytes == pytest.approx(152.6e6, rel=1e-3)
    assert by_name["roofline.mla_attention"] == pytest.approx(
        61 * _module(attention, machine)
    )
    assert by_name["roofline.mla_up"] == pytest.approx(61 * _module(up, machine))
    # The grouped top k of each of the 58 expert layers, a launch of its own.
    picks = 58 * machine.value("device.kernel_floor_s")
    assert by_name["roofline.launch"] == pytest.approx(picks)


@pytest.mark.parametrize(
    "fields,row,kernels",
    [
        ({}, (1, 64, True), (2, 2)),
        (DCP, (1, 64, True), (4, 2)),  # merged by `a2a`
        ({**DCP, "mailbox": 8}, (1, 64, True), (4, 2)),  # eager: `a2a`
        ({**DCP, "mailbox": 8}, (1, 64, True, 8), (3, 2)),
        ({**DCP, "mailbox": 8}, (1, 64, True, 9), (4, 2)),
        ({**DCP, "mailbox": 8, "passes": 1}, (1, 64, True), (4, 2)),
        # The linear quantizes its own input, but at a bf16 weight.
        ({}, (32, 32, False), (3, 2)),
        ({"weight": "bf16"}, (32, 32, False), (3, 1)),
        ({"act": "fp8"}, (32, 32, False), (3, 2)),  # 640 elements quantized
        ({"act": "fp8"}, (512, 512, False), (4, 2)),
        ({}, (32, 96, False), (2, 1)),
        ({"act": "fp8"}, (32, 1032, False), (4, 1)),
        ({"act": "fp8", "chunk": 160, "kv_out": "fp8"}, (32, 432, False), (9, 5)),
        ({"act": "fp8", "chunk": 40, "kv_out": "bf16"}, (32, 132, False), (15, 5)),
        (DCP, (32, 32, False), (3, 2)),
        ({"chunk": 40}, (32, 132, False), (9, 5)),
        ({"zero_rope": True}, (32, 32, False), (2, 2)),
        ({"zero_rope": True, "chunk": 40}, (32, 132, False), (8, 5)),
        ({**DCP, "chunk": 64}, (32, 96, False), (6, 3)),
        # Runs of 32 // 8 * 8 = 32 and 8 cached tokens on each of the two ranks.
        ({**DCP, "chunk": 64, "block": 8}, (32, 232, False), (15, 6)),
        ({**DCP, "chunk": 8, "block": 8}, (32, 96, False), (15, 6)),
        # Over 32, 32, 32, 200 and 0 cached, a chunk is 128 // (4 * 2) = 16 a rank of
        # each request, and the longest holds 13 blocks of 8 a rank: 7 chunks.
        (
            {**DCP, "chunk": 128, "block": 8},
            (32, (64, 64, 64, 232, 32), False),
            (24, 9),
        ),
        ({"sparse": (64,)}, (32, 96, False), (2, 2)),
        ({"sparse": (64,), "fmt": "bf16"}, (32, 96, False), (1, 2)),
        ({**DCP, "sparse": (64, 0, 9, 999)}, (32, 96, False), (3, 2)),  # "kv"
        ({**DCP, "sparse": (64, 0, 0, 0)}, (32, 96, False), (3, 2)),  # "q"
        ({**DCP, "sparse": (64, 0, 0, 0)}, (8, 96, False), (4, 2)),  # packed
        # Its split rows reduced.
        (
            {**DCP, "sparse": (64, 0, 0, 0), "splits_rows": True},
            (32, 96, False),
            (4, 2),
        ),
        (
            {**DCP, "dims": (*MLA, 4, 4, 0), "sparse": (64, 0, 0, 0)},  # always packed
            (32, 96, False),
            (4, 2),
        ),
    ],
)
def test_each_kernel_atom_launches_is_charged_one_floor(fields, row, kernels):
    machine = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    floor, dcp = machine.value("device.kernel_floor_s"), fields.get("ranks", 1)
    fields = {"fmt": "fp8", "dims": MLA, **fields}
    weight = fields.pop("weight", "fp8")
    shared = ("chunk", "block", "kv_out", "sparse")
    shared = {k: fields[k] for k in shared if k in fields}
    up = Module("up", "mla_up", (2, 6, 5, 8, dcp), weight, act=weight, **shared)
    (new, held, decode), (graph_rows, *_) = row[:3], (*row[3:], None)
    held = held if isinstance(held, tuple) else (held,)
    step = BatchView(
        tuple(RequestShape(new, n, decode) for n in held), graph_rows=graph_rows
    )
    tokens = new * len(held) * (graph_rows or 1)
    for module, count in zip(
        (Module("attn", "mla_attention", **fields), up), kernels, strict=True
    ):
        launched = bounds(_work(module, step, tokens, 0), machine)["floor"]
        assert launched == pytest.approx(count * floor)


@pytest.mark.parametrize("drafter,passes", [({"passes": 3}, 2), ({"draft": 4}, 1)])
@pytest.mark.parametrize(
    "row,stated,replayed",
    [
        ((1, 64, True), {}, 1),  # the target runs eagerly
        ((1, 64, True), {"graph_rows": 1}, 1),
        ((64, 64, False), {}, 1),
        ((1, 64, True), {"target_bs": 9, "draft_bs": 9}, 0),  # past the mailbox
    ],
)
def test_a_drafter_merges_in_one_kernel_on_a_replayed_pass_alone(
    drafter, passes, row, stated, replayed
):
    # A serial drafter's first pass is never captured; its two later ones, and a
    # block drafter's one, are wherever their own padded batch was captured, on an
    # eager decode too.
    machine = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    step = BatchView((RequestShape(*row),), produces_output=True, **stated)

    def price(mailbox):
        fields = {"fmt": "fp8", "mailbox": mailbox, **DCP, **drafter}
        m = Module("attn", "mla_attention", **fields)
        return StepRooflineBackend(machine, (m,)).price(step).seconds

    saved = replayed * passes * machine.value("device.kernel_floor_s")
    assert price(0) - price(8) == pytest.approx(saved)


@pytest.mark.parametrize(
    "backend,eager,rows",
    [("mailbox", False, 128), ("mailbox", True, 0), ("a2a", False, 0)],
)
def test_an_mla_module_states_what_its_launches_are_counted_from(
    monkeypatch, backend, eager, rows
):
    config = SimpleNamespace(
        attn_prefill_chunk_size=16384,
        kv_cache_block_size=64,
        dcp_config=SimpleNamespace(comm_backend=backend),
        enforce_eager=eager,
    )
    monkeypatch.setattr("atom.config.get_current_atom_config", lambda: config)
    # The meta build's own backend: it maps no peer memory, on any card.
    impl = SimpleNamespace(num_heads=16, v_head_dim=128, rope_is_zero_pad=True)
    impl.dcp_world_size, impl.dcp_comm_backend, impl.is_sparse_mla = 8, "a2a", True
    impl.dcp_sparse_prefill_nonps = impl.dcp_sparse_prefill_persistent = False
    assert _mla_paths(impl) == {
        "chunk": 16384,
        "block": 64,
        "zero_rope": True,
        "mailbox": rows,
        "splits_rows": True,
    }


@pytest.mark.parametrize(
    "dcp,cache,settled,splits",
    [
        (4, "fp8", "", True),  # no work plan: several KV splits
        (4, "bf16", "", True),
        (1, "fp8", "", False),
        (4, "fp8", "nonps", False),  # the fp8 kernel, at one split
        (4, "fp8", "persistent", True),
        (4, "bf16", "persistent", False),
        (4, "fp8", "persistent plan_native", False),
    ],
)
def test_a_sparse_prefill_splits_rows_where_atom_reduces_them(
    monkeypatch, dcp, cache, settled, splits
):
    # ATOM's module needs aiter, and aiter a driver.
    mla = SimpleNamespace(
        mla_cache_dtype=mla_cache_dtype,
        sparse_prefill_rows_whole=lambda q, kv: q == kv == torch.bfloat16,
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.attention_mla", mla)
    impl = SimpleNamespace(is_sparse_mla=True, dcp_world_size=dcp, kv_cache_dtype=cache)
    for name in ("nonps", "persistent", "plan_native"):
        setattr(impl, f"dcp_sparse_prefill_{name}", name in settled.split())
    assert _splits_rows(impl) == splits


#: A dense model whose second layer attends a sliding window.
WINDOWED = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_hidden_layers": 2,
    "layer_types": ["full_attention", "sliding_attention"],
    "sliding_window": 128,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000,
    "torch_dtype": "bfloat16",
}


@pytest.mark.parametrize("unified,whole", [("0", 1), ("1", 0)])
def test_a_windowed_attention_layer_carries_its_window_and_prices_every_step(
    monkeypatch, unified, whole
):
    # Its prefill reads only its window's keys through unified attention.
    monkeypatch.setenv("ATOM_USE_UNIFIED_ATTN", unified)
    modules = _build("tp1", WINDOWED)
    attention = [(m.layer, m.dims) for m in modules if m.kind == "attention"]

    assert attention == [(0, (4, 2, 64)), (1, (4, 2, 64, 128, whole))]
    assert not [m for m in modules if m.kind == "unclassified"]
    cost = StepRooflineBackend(
        MachineSpec.from_mapping(json.loads(MI355X.read_text())), modules
    ).price(view((1, 64, True)))
    assert cost.seconds > 0
