# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode DeepSeek-V4.1 Mono serves, priced by the kernels Mono runs it in, and
every other step as its modules price alone. The build owns its process, the
driverless declarations being process-global."""

import base64
import collections
import dataclasses
import functools
import itertools
import json
import os
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v41 import CONFIG
from test_roofline_glm52_mono import NATIVE
from test_roofline_kimi_mono_launches import (
    _held,
    _machine,
    _step,
    expert,
    kernel_seconds,
    moves,
    one_kernel,
    reached,
)

from compass.cost.registry import build_backend
from compass.cost.work import CONTEXT, _work
from compass.engines.atom.run import deployment
from compass.pricing import CostRefused
from compass.pricing.roofline.step_roofline import StepRooflineBackend, _drafter_group

#: The model walked as ATOM serves it, with mono off, and with no kernel to import.
WALKS = """
import base64, json, os, pickle, sys
(tp, arch, *args), root = json.loads(sys.argv[1]), sys.argv[2]
from compass.engines.atom.run.modules import _build, drafter, walk
config, tree = _build(root + "/model", tp, args, arch, root)
draft = drafter(config) if "--method" in args else None
walks = [walk(tree, draft)]
os.environ["ATOM_MONO_ENABLE"] = "0"
walks.append(walk(tree, draft))
del os.environ["ATOM_MONO_ENABLE"]
import atom.models.deepseek_v41.mono as mono
vars(mono).pop("runner", None)
sys.modules["atom.models.deepseek_v41.mono.runner"] = None
walks.append(walk(tree, draft))
print(base64.b64encode(pickle.dumps(walks)).decode())
"""
DP = 8, "gfx950", "--enable-dp-attention"
DSPARK = "--method", "dspark", "--num-speculative-tokens", "5"
DEPLOYED = {
    "tp8": (8, "gfx950", *DSPARK, "--spec-decode-acceptance-length", "1"),
    "fp4": (8, "gfx950", "--index-cache-dtype=fp4", "--index-cache-layout=mfma"),
    "tp4": (4, "gfx950"),
    "tp2": (2, "gfx950"),
    "dp8": DP,
    "ep8": (*DP, "--enable-expert-parallel", "--moe-backend=mega"),
}
DEPLOYED["dp8 draft"] = (*DP, *DEPLOYED["tp8"][2:])
DEPLOYED["fp8 pool"] = (*DEPLOYED["tp8"], "--kv-cache-dtype=fp8")
FP8_DRAFT = '--dspark-config={"draft_kv_dtype":"fp8"}'
DEPLOYED["fp8 draft"] = (*DEPLOYED["fp8 pool"], FP8_DRAFT)
DEPLOYED["dp8 fp8 pool"] = (*DEPLOYED["dp8 draft"], "--kv-cache-dtype=fp8")
DEPLOYED["dp8 fp4"] = (*DP, *DEPLOYED["fp4"][2:])
DEPLOYED["dp4 fp4"] = (4, *DEPLOYED["dp8 fp4"][1:])  # Mono serves its indexer alone
DEPLOYED["tp2 fp4"] = (2, *DEPLOYED["fp8 pool"][1:], *DEPLOYED["fp4"][2:])
DEPLOYED["sampled"] = (8, "gfx950", *DSPARK)  # its block draws from its q
DEPLOYED["fp4 sampled"] = (*DEPLOYED["fp4"], *DSPARK)  # hi serves it unsampled
DEPLOYED["hi"] = DEPLOYED["hi off"] = (*DEPLOYED["tp8"], *DEPLOYED["fp4"][2:])
DEPLOYED["hi 256 experts"] = DEPLOYED["hi"]
# RapidServe's prefill side arms no ratio rule.
DEPLOYED["sampled rapidserve"] = (*DEPLOYED["sampled"], "--enable-rapidserve")
DEPLOYED["hi sampled rapidserve"] = (*DEPLOYED["hi"], "--enable-rapidserve")
DEPLOYED["hi tp2"] = (2, *DEPLOYED["hi"][1:])
DEPLOYED["dp8 fp4 draft"] = (*DEPLOYED["dp8 fp4"], *DSPARK)
DEPLOYED["dp8 fp4 256 experts"] = DEPLOYED["dp8 fp4"]
DEPLOYED["unfused"] = DEPLOYED["refused"] = DEPLOYED["tp8"]
DEPLOYED["unwritten"] = DEPLOYED["refused fp8"] = DEPLOYED["fp8 pool"]
#: One norm of the draft's last stage in a dtype ATOM's `bind_layer` refuses.
REFUSED = WALKS.replace("walks =", "draft.mtp[-1].ffn_norm.float()\nwalks =")
#: And the norm of its context, which `MonoDraftContext` refuses.
UNWRITTEN = WALKS.replace("walks =", "draft.mtp[0].main_norm.float()\nwalks =")


@functools.cache
def _walks(name: str) -> list:
    config = json.loads(CONFIG.read_text())
    if name.endswith("256 experts"):  # whose order Mono's kernels refuse
        config["text_config"]["n_routed_experts"] = 256
    script = {"refused": REFUSED, "unwritten": UNWRITTEN}.get(name.split()[0], WALKS)
    sampler = {"ATOM_SPEC_LOSSLESS_SAMPLING": str(int("sampled" in name))}
    sampler["ATOM_DSPARK_FUSED_MARKOV_SAMPLE"] = str(int(name != "unfused"))
    sampler["ATOM_DSV41_MONO_HI"] = "0" if name == "hi off" else "auto"
    with patch.dict(os.environ, sampler):
        printed = mla._printed(script, json.dumps(DEPLOYED[name]), config)
    return pickle.loads(base64.b64decode(printed))


def _decode(rows: int, group: int | None = None):
    """`rows` decodes, over a data-parallel group whose ranks run `group` rows."""
    step = _step(*[(1, 1024, True)] * rows)
    return dataclasses.replace(step, moe_routed_rows=group, moe_tokens=group)


def _at(m, rows: int):
    return next((name for most, name in m.mono if rows <= most), None)


K1 = {"seam 0", "attn.qk_norm", "attn.rotary_emb", "attn.index_lists"}
K1 |= {f"attn.{s}" for s in ("window_write", "wqkv_a", "wq_b")}
SCORER = {"attn.indexer.wq_b", "attn.indexer.weights_proj"}
MOE = {"gate", "experts", "shared_experts", "shared_sum"}
MOE |= {"shared_experts.gate_up_proj", "shared_experts.w2"}
K2 = {"attn", "attn.wo_a", "attn.wo_b", "attn.wo_inverse_rope", "seam 1"}
K2 |= {f"ffn.{s}" for s in MOE}
PACK, ENGRAM = {"attn.compressor.wkv_gate", "attn.indexer"}, {"engram.wkv"}
MEGA = {f"ffn.{s}" for s in MOE}  # the whole MoE, apart on MegaMoE's wide steps
SPLIT = {"mono_k1.2": K1 | SCORER, "mono_k2.2": K2}


@pytest.mark.parametrize(
    "name,rows,layer,kernels",
    [
        ("tp8", 1, 1, {"mono_layer.1": K1 | K2, "mono_engram.1": ENGRAM}),
        ("tp8", 1, 2, SPLIT | {None: PACK}),
        ("tp8", 1, 7, {"mono_layer.3": K1 | K2}),
        ("tp8", 48, 7, {"mono_layer.7": K1 | K2}),
        ("tp8", 48, 1, {"mono_layer.1": K1 | K2, None: ENGRAM}),
        ("fp4", 24, 2, {"mono_layer.2": K1 | K2 | SCORER | PACK}),
        ("fp4", 25, 2, SPLIT | {"mono_compress.2": PACK}),
        ("dp8", 12, 1, {"mono_k1.1": K1, "mono_k2.1": K2, None: ENGRAM}),
        ("dp8", 13, 1, {None: K1 | K2 | ENGRAM}),
        ("ep8", 36, 1, {"mono_layer.1": K1 | K2, None: ENGRAM}),
        ("hi", 48, 1, {"mono_layer.1": K1 | K2, "mono_engram": ENGRAM}),
        ("hi", 48, 2, {"mono_layer.2": K1 | K2 | SCORER | PACK}),
        ("ep8", 37, 1, {"mono_layer.1": K1 | K2 - MEGA, None: ENGRAM | MEGA}),
    ],
)
def test_atoms_plan_places_each_module_in_its_kernel(name, rows, layer, kernels):
    placed, seams = collections.defaultdict(set), itertools.count()
    for m in _walks(name)[0]:
        if m.layer == layer and not m.draft:
            part = m.name.removeprefix(f"layers.{layer}.")
            part = f"seam {next(seams)}" if m.kind == "mhc" else part
            placed[_at(m, rows)].add(part)
    held = set().union(*placed.values())  # of a kernel, what its layer walks
    assert placed == {at: parts & held for at, parts in kernels.items()}


@pytest.mark.parametrize(
    "name,rows,group",
    [("tp8", 1, None), ("tp8", 48, None), ("fp4", 1, None), ("dp8", 12, 96)],
)
def test_a_served_decode_prices_each_kernel_as_one_launch(name, rows, group):
    step, walked = _decode(rows, group), _walks(name)[0]
    ran, price = collections.defaultdict(list), collections.Counter()
    for m in walked:
        if not m.draft and (kernel := _at(m, rows)) not in (None, m.kind):
            m = dataclasses.replace(m, dims=m.mono_dims or m.dims, quantized=())
            ran[kernel].append(m)
    for kernel, held in ran.items():
        one = one_kernel(kernel, held, step)
        price[f"roofline.{kernel.split('.')[0]}"] += kernel_seconds(one)
    terms = StepRooflineBackend(_machine(), walked).price(step).terms
    own = {t.name: t.seconds for t in terms if ".mono_" in t.name}
    assert own == pytest.approx(dict(price))


WIDE = 5120  # the hidden size
_beside = functools.partial(
    dataclasses.replace, group_prefills=True, moe_routed_rows=1536
)
PEER = _beside(_decode(13))


def _opens(m, *kinds) -> tuple:
    """What ATOM launches beside `m`'s kernel, of the draft or of `kinds`."""
    return m.apart if m.draft else tuple(a for a in m.apart if a.kind in kinds)


COLUMNS, TAPS = {(WIDE, 8): 1}, {(3 * WIDE, 1): 1}
ROWS = {(4 * WIDE, 8): 1, (WIDE // 2, 1): 1, (WIDE, 1): 4}


@pytest.mark.parametrize(
    "name,rows,launched,us",
    [
        ("unwritten", 8, COLUMNS | TAPS, 3.468),
        ("tp8", 8, COLUMNS | TAPS, 3.468),
        ("tp8", 39, COLUMNS | TAPS, 3.732),
        ("tp8", 40, ROWS, 13.162),
        ("tp8", 41, COLUMNS | TAPS, 3.758),
        ("tp8", 48, ROWS, 13.899),
        ("tp8", 49, {}, 0),
        ("fp8 pool", 8, COLUMNS, 1.714),  # one launch writes the draft's context
        ("fp8 pool", 40, ROWS, 13.162),  # the taps too, which that launch reads
        ("fp4", 48, {(WIDE, 8): 1, (WIDE, 1): 1}, 3.742),  # no taps, so no stack
        ("tp4", 11, {(WIDE, 4): 1}, None),
        ("tp4", 12, {(WIDE, 4): 1, (WIDE, 1): 1}, None),
        ("tp2", 12, {(WIDE, 2): 1}, None),
        ("tp2", 13, {}, 0),
        ("dp8", 12, {}, 0),
    ],
)
def test_a_served_decode_ends_in_the_gathers_atom_launches(name, rows, launched, us):
    """The rows of a token-parallel step, hidden state and any taps stacked, gathered at
    once and copied out one by one, or the hidden state's columns of a sharded one,
    whose taps may take a launch more."""
    walked, step = _walks(name)[0], _decode(rows, 8 * rows if name == "dp8" else None)
    without = [
        dataclasses.replace(m, apart=_opens(m, "launch", "embedding")) for m in walked
    ]
    ran, bare = (
        collections.Counter(dict(_held(StepRooflineBackend(_machine(), w), step, rows)))
        for w in (walked, without)
    )
    assert not bare - ran
    added = {(m.dims[0], m.ranks): count for m, count in (ran - bare).items()}
    assert added == launched
    assert all((m.kind == "hc_mix") == (m.ranks == 1) for m in ran - bare)
    more = sum(_seconds(walked, step).values()) - sum(_seconds(without, step).values())
    assert us is None or more * 1e6 == pytest.approx(us, abs=0.001)


UNLIKE = _step((5, 1024, True), *[(6, 1024, True)] * 8)
FIVES = _step(*[(5, 1024, True)] * 33)
LONGER = _step(*[(5, 1024, True)] * 32)
LONGER = dataclasses.replace(LONGER, decode_tokens=192, moe_routed_rows=1536)


@pytest.mark.parametrize(
    "name,step,us",
    [
        ("tp8", _decode(8), 2.915),
        ("tp8", _decode(49), 0),
        ("tp2", _decode(13), 2.915),
        ("fp4", _decode(24), 3.030),
        ("dp8", _decode(12, 96), 2.915),
        ("dp8", _decode(13, 104), 0),
        ("tp8", _step((512, 1024, False)), 0),
        ("tp8", _step((1, 1024, True), (3, 1024, True)), 2.915),
        # The indexer alone: 9,760, 16,352, 9,472, 8,608 and 8,224 bytes.
        ("fp4", _decode(49), 1.572),
        ("fp4", _decode(128), 1.573),
        ("fp4", _decode(129), 0),  # ATOM pads it to 256, and a plan holds 255 requests
        ("fp4", _step((512, 1024, False)), 0),
        # The rows ATOM built before the first step, of its capture sizes by 1 + 5 tokens:
        # 64 decodes are not among them, nor 128, whose 192 rows only a verify runs.
        ("hi off", _decode(49), 0),
        ("hi off", _step(*[(6, 1024, True)] * 8), 3.030),  # Mono's layers wait too
        ("hi off", _step(*[(6, 1024, True)] * 9), 1.572),  # 16 verifies' 96 rows
        ("hi off", _step(*[(6, 1024, True)] * 43), 1.572),
        ("hi off", dataclasses.replace(UNLIKE, target_bs=16), 1.572),  # 96 rows too
        ("hi off", _step(*[(6, 1024, True)] * 64), 1.597),  # 20,480 bytes
        ("hi off", _step(*[(6, 1024, True)] * 65), 0),
        ("hi 256 experts", _decode(48), 0),  # no layer of Mono's, its indexer past them
        ("hi 256 experts", _step(*[(6, 1024, True)] * 9), 1.572),
        ("hi", _decode(49), 0),
        ("tp2 fp4", _decode(40), 1.572),
        ("dp8 fp4", _decode(13, 104), 1.572),
        # Beside a rank that prefills a step is not padded: 16 rows were built, 13 not.
        ("dp8 fp4", PEER, 0),
        ("dp8 fp4", _beside(_decode(16)), 1.572),
        # Where the batch's 32 rows are no width of a verify's, its own 24 are.
        ("dp8 fp4 draft", _beside(_decode(18), draft_group_bs=18), 1.572),
        ("dp8 fp4 draft", _beside(_decode(16), draft_group_bs=16), 0),
        ("dp8 fp4 draft", _beside(FIVES, draft_group_bs=33), 1.572),
        ("dp8 fp4", _beside(_decode(129)), 1.572),  # its batch's 256 are too many
        # The most rows it is built for: 192, on a deployment that drafts.
        ("dp8 fp4 draft", _beside(_decode(192), draft_group_bs=192), 1.572),
        ("dp8 fp4 draft", _beside(_decode(193), draft_group_bs=193), 0),
        # A checkpoint Mono's layers refuse still leaves them its padded rows to 12.
        ("dp8 fp4 256 experts", _decode(9, 72), 1.572),
        ("dp8 fp4 256 experts", _decode(8, 64), 0),
        # 16 rows, no width of a verify's.
        ("dp8 fp4 draft", dataclasses.replace(_decode(13, 104), draft_group_bs=13), 0),
        ("dp8 fp4", _decode(193, 8 * 193), 0),
        ("dp4 fp4", _decode(1, 4), 1.572),
        # 192 rows, a peer's 32 verifies of six.
        ("dp8 fp4 draft", dataclasses.replace(LONGER, draft_group_bs=32), 1.572),
    ],
)
def test_a_decode_opens_in_the_launches_atom_writes_its_state_in(name, step, us):
    """One that every kernel of a layer waits at, a floor, and one that writes the step's
    metadata, for those kernels or for the indexer alone: 12 bytes read and 20 written a
    row, and for each compression ratio whose full layers score an fp4 index, 4,096 bytes
    of tasks. The indexer alone runs a row count it built, of a batch padded to one of
    ATOM's capture sizes."""
    walked = _walks(name)[0]

    def closed(m):
        apart = _opens(m, "embedding", "norm", "hc_mix")
        return dataclasses.replace(m, apart=apart, other=m.other and closed(m.other))

    without = list(map(closed, walked))
    more = sum(_seconds(walked, step).values()) - sum(_seconds(without, step).values())
    assert more * 1e6 == pytest.approx(us, abs=0.001)


LAST, TAP, BLOCK = "layers.39.streams", ".tap", "drafter.streams"
STATE = "drafter.state"
WINDOWS, LISTS, SOURCES = "drafter.windows", "drafter.lists", "drafter.src_lists"
PROMPT = _step((512, 1024, False))
CHUNK = dataclasses.replace(PROMPT, produces_output=False)  # of a longer prompt
PASS = dataclasses.replace(_decode(1, 8), draft_group_bs=1)  # over a DP group
# A rank with no request, on padding beside one that finishes a prompt.
IDLE = dataclasses.replace(CHUNK, dp_dummy=True, group_dummies=7, group_tail=True)
IDLE = dataclasses.replace(IDLE, moe_routed_rows=512, moe_tokens=512)
# One decode beside a rank with no request.
BESIDE = dataclasses.replace(_decode(1, 8), draft_group_bs=1, group_dummies=1)
_dummy = functools.partial(dataclasses.replace, dp_dummy=True)
VERIFY = _step((6, 1024, True))
DRAWN = dataclasses.replace(VERIFY, draws=True)  # at a temperature
MIXED = dataclasses.replace(_step((6, 1024, True), (2, 1024, True)), draws=True)
DP_VERIFY = dataclasses.replace(VERIFY, moe_routed_rows=48, moe_tokens=48)
DP_VERIFY = dataclasses.replace(DP_VERIFY, draft_group_bs=1)
DP_PROMPT = dataclasses.replace(PROMPT, moe_routed_rows=512, moe_tokens=512)
PADDED = dataclasses.replace(_decode(5, 64), graph_rows=8)


@pytest.mark.parametrize(
    "name,part,step,us,off",
    [
        ("tp8", LAST, _decode(8), 0, 1.754),
        ("tp8", LAST, _decode(48), 1.999, 1.999),
        ("tp2", LAST, _decode(12), 0, 1.778),
        ("tp2", LAST, _decode(13), 1.783, 1.783),
        ("dp8", LAST, _decode(12, 96), 1.778, 1.778),
        ("tp8", LAST, PROMPT, 1.707, 1.707),  # its last row alone
        # Three taps, each a launch where no kernel of a layer writes it.
        ("tp8", TAP, _decode(8), 0, 5.262),
        ("tp8", TAP, _decode(48), 0, 5.996),
        ("tp8", TAP, _decode(49), 6.013, 6.013),
        ("tp8", TAP, PROMPT, 7.951, 7.951),  # the 128 rows of its replay
        ("tp8", TAP, CHUNK, 0, 0),
        ("dp8 draft", TAP, IDLE, 0, 0),
        ("dp8 draft", TAP, BESIDE, 0, 5.121),
        ("dp8 draft", TAP, _dummy(BESIDE), 0, 0),
        ("dp8 draft", TAP, _dummy(_decode(13, 104), draft_group_bs=13), 0, 0),
        ("tp2", TAP, _decode(8), 0, 0),  # no draft
        # The head reduces the block's rows, five a request, where it gathers them.
        ("tp8", BLOCK, _decode(8), 0, 1.954),
        ("sampled", BLOCK, _decode(8), 1.785, 1.954),  # a gather of their columns
        ("unfused", BLOCK, _decode(8), 1.785, 1.954),
        ("tp8", BLOCK, _decode(9), 1.982, 1.982),
        ("dp8 draft", BLOCK, PASS, 1.722, 1.722),
        # A block's first state: a request's anchor read, and of each of its five rows
        # written the four streams and pre-mix, or one stream from the peers' shards. Mono
        # opens a pass in two floors more, 2.915: a clear, and what writes its rows'
        # positions and key ranges, 140 bytes a request.
        ("tp8", STATE, _decode(1), 4.622, 1.714),
        ("tp8", STATE, _decode(8), 4.669, 1.879),
        ("tp8", STATE, _decode(9), 1.904, 1.904),
        ("tp8", STATE, PROMPT, 4.622, 1.714),
        ("tp8", STATE, CHUNK, 0, 0),
        ("fp8 pool", STATE, _decode(8), 4.669, 1.879),
        ("dp8 draft", STATE, PASS, 4.629, 1.714),
        ("dp8 draft", STATE, IDLE, 0, 0),
        # The three windows of 133 slots a bf16 draft decodes, 528 bytes a slot read and
        # 1,024 written. Mono's kernels read the pool, and so can an attention in the
        # pool's own format: no launch.
        ("fp8 pool", WINDOWS, _decode(8), 0, 2.223),
        ("fp8 pool", WINDOWS, _decode(9), 2.314, 2.314),
        ("fp8 pool", WINDOWS, PROMPT, 0, 1.768),
        ("fp8 pool", WINDOWS, CHUNK, 0, 0),
        ("tp8", WINDOWS, _decode(9), 0, 0),
        ("fp8 draft", WINDOWS, _decode(8), 0, 0),
        ("dp8 fp8 pool", WINDOWS, PASS, 0, 1.768),
        ("dp8 fp8 pool", WINDOWS, IDLE, 0, 0),
        # The positions of its rows and 138 indices each, 2,808 bytes a request with its
        # anchor, but at TP1 in the first state's launch; and an fp8 draft's own lists.
        ("tp8", LISTS, _decode(8), 0, 1.608),
        ("tp8", LISTS, _decode(48), 1.713, 1.713),
        ("fp8 draft", LISTS, _decode(48), 1.458, 1.458),
        ("dp8 draft", LISTS, PASS, 0, 0),
        ("tp8", SOURCES, _decode(48), 0, 0),
        ("fp8 draft", SOURCES, _decode(8), 1.458, 1.458),
        # What accepts a verify's drafts: 16 bytes a row.
        ("tp8", "accept", VERIFY, 1.458, 1.458),
        ("hi", "accept", VERIFY, 1.458, 1.458),
        ("hi", "accept", _step((5, 1024, True)), 1.458, 1.458),
        ("sampled", "accept", _step((6, 1024, True), (1, 1024, True)), 1.458, 1.458),
        ("hi off", "accept", _step(*[(6, 1024, True)] * 64), 1.569, 1.569),
        ("hi off", "accept", _decode(8), 0, 0),
        ("hi off", "accept", PROMPT, 0, 0),
        ("dp8 draft", "accept", DP_VERIFY, 1.458, 1.458),
        ("dp8 draft", "accept", _dummy(DP_VERIFY), 0, 0),
        # By the probability ratio, 258,560 bytes a row: the rows its drafts are held to,
        # then a row a request.
        ("sampled", "ratio_stats", DRAWN, 1.831, 1.831),
        ("sampled", "ratio_draw", DRAWN, 1.714, 1.714),
        ("sampled", "ratio_stats", MIXED, 1.861, 1.861),
        ("sampled", "ratio_draw", MIXED, 1.759, 1.759),
        ("sampled", "accept", DRAWN, 1.458, 1.458),
        ("sampled", "ratio_stats", VERIFY, 0, 0),
        ("sampled", "ratio_draw", dataclasses.replace(_decode(8), draws=True), 0, 0),
        ("tp8", "ratio_stats", DRAWN, 0, 0),
        # The sampler, of a rank that holds the whole vocabulary: 258,560 bytes read of
        # each real row, and an id written.
        ("tp8", "sampler", _decode(8), 0, 0),
        ("dp8", "sampler", _decode(12, 96), 2.013, 2.013),
        ("dp8", "sampler", PADDED, 1.831, 1.831),
        ("dp8", "sampler", DP_PROMPT, 1.714, 1.714),
        ("dp8 draft", "sampler", IDLE, 0, 0),
        ("dp8 draft", "sampler", _dummy(BESIDE), 0, 0),
    ],
)
def test_a_launch_beside_the_layers_is_charged_once_where_atom_launches_it(
    name, part, step, us, off
):
    for walked, price in zip(_walks(name), (us, off)):
        kept = [m for m in walked if not m.name.endswith(part)]
        more = sum(_seconds(walked, step).values()) - sum(_seconds(kept, step).values())
        assert more * 1e6 == pytest.approx(price, abs=0.001)


@pytest.mark.parametrize(
    "name,mhc,ranks,experts,engram",
    [
        ("tp8", (4, 5120 // 8), 1, 288, (25600 // 8, 6144)),
        ("dp8", (), 8, 288, ()),
        ("ep8", (), 8, None, ()),
    ],
)
def test_a_kernel_reads_what_its_rank_holds(name, mhc, ranks, experts, engram):
    """The experts' 2304 columns over eight ranks, without those that pad each share's
    tile; the shared expert's alike, on the rows of every data-parallel rank.
    No kernel builds an index list, or reads one."""
    held = [m for m in _walks(name)[0] if m.layer == 1]
    own = {m.name.removeprefix("layers.1."): m for m in held}
    moe, shared = own["ffn.experts"], "ffn.shared_experts"
    assert [m.mono_dims for m in held if m.kind == "mhc"] == [mhc] * 2
    assert own[f"{shared}.gate_up_proj"].mono_dims == (576, 5120, ranks)
    assert own[f"{shared}.w2"].mono_dims == (5120, 288, ranks)
    assert own["engram.wkv"].mono_dims == engram
    share = moe.mono_dims and (moe.mono_dims[3], moe.mono_dims[8] / moe.dims[8])
    assert share == (experts and (experts, experts / moe.dims[3]) or ())
    built = [m for m in _walks(name)[0] if m.name.endswith("index_lists")]
    assert {m.mono_dims for m in built} == {(0,)}
    assert own["attn"].mono_dims == own["attn"].dims[:8]


def _seconds(walked, step) -> dict:
    cost = StepRooflineBackend(_machine(), walked).price(step)
    return {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}


def test_only_a_launch_of_its_own_quantizes_a_modules_input():
    walked, step = _walks("tp8")[0], _decode(48)
    inside = [m for m in walked if m.quantized and not m.saves and _at(m, 48)]
    alone = [m for m in walked if m.quantized and not (_at(m, 48) or m.draft)]
    assert {m.name.rpartition(".")[2] for m in inside} == {"gate_up_proj"}
    assert {m.name for m in alone} == {f"layers.{n}.engram.wkv" for n in (1, 14)}
    for held, same in (inside, True), (alone, False):
        bare = [dataclasses.replace(m, quantized=()) for m in held]
        bare += [m for m in walked if m not in held]
        assert (_seconds(bare, step) == pytest.approx(_seconds(walked, step))) == same
    # One the kernel runs again: its own launch quantizes, the kernel's run does not.
    own = dataclasses.replace(inside[0], mono=(), mono_dims=())
    run = dataclasses.replace(own, mono=inside[0].mono, quantized=())
    twice = dataclasses.replace(own, mono=run.mono, again=own.dims)
    assert _seconds([twice], step) == _seconds([own], step) | _seconds([run], step)


def test_a_step_mono_does_not_serve_prices_its_modules_alone():
    served, off, unread = _walks("fp4")
    assert off == [dataclasses.replace(m, **NATIVE) for m in served]
    prefill, decode = (512, 1024, False), (1, 1024, True)
    uneven = _step(decode, (3, 1024, True))
    peer = dataclasses.replace(_decode(1), group_prefills=True)
    for step in _decode(256), _step(prefill), _step(prefill, decode), peer:
        assert _seconds(served, step) == _seconds(off, step)
    # But for the launch its indexer opens in.
    own, bare = _seconds(served, _decode(49)), _seconds(off, _decode(49))
    more = own.pop("roofline.launch") - bare.pop("roofline.launch")
    assert more * 1e6 == pytest.approx(1.572, abs=0.001) and own == bare
    cost = StepRooflineBackend(_machine(), served)  # one backend, both steps
    alone, fused = (cost.price(s).terms for s in (peer, _decode(1)))
    assert not any(".mono_" in t.name for t in alone)
    assert any(".mono_" in t.name for t in fused)
    for step in _decode(1), uneven:  # any split it serves
        assert "roofline.mono_layer" in _seconds(served, step)
        assert _seconds(unread, step) == _seconds(off, step)
    for step, said in (_decode(48), True), (uneven, True), (_decode(49), False):
        terms = StepRooflineBackend(_machine(), unread).price(step).terms
        assert said == all("do not import" in t.provenance.detail for t in terms)

    served, off, _ = _walks("dp8")
    assert _seconds(served, _decode(13, 104)) == _seconds(off, _decode(13, 104))
    with pytest.raises(CostRefused, match="8 data-parallel ranks, and no moe_rows"):
        _seconds(served, _decode(1))


HEAD = {"streams", "head", "markov", "mtp.2.norm", "mtp.2.confidence_head.proj"}


def _drafts(name: str) -> list:
    return [m for m in _walks(name)[0] if m.draft > 0]


@pytest.mark.parametrize(
    "name,requests,k1,k2,head",
    [
        ("tp8", 8, "mono_layer", "mono_layer", "mono_head"),
        ("tp8", 9, None, None, None),
        ("dp8 draft", 2, "mono_k1", "mono_k2", None),
        ("dp8 draft", 3, None, None, None),
        ("fp8 pool", 8, "mono_layer", "mono_layer", "mono_head"),
        ("fp8 draft", 1, None, None, None),
        ("sampled", 8, "mono_layer", "mono_layer", None),
        ("fp4 sampled", 8, "mono_layer", "mono_layer", None),
        ("sampled rapidserve", 8, "mono_layer", "mono_layer", "mono_head"),
        ("unfused", 8, "mono_layer", "mono_layer", None),
        ("refused", 1, None, None, None),
    ],
)
def test_atoms_draft_plan_places_a_drafts_modules(name, requests, k1, k2, head):
    seams, stages = collections.Counter(), collections.defaultdict(set)
    for m in _drafts(name):
        part, kernel = m.name.removeprefix("drafter."), head
        if part == "state":  # a launch of its own, which two more open the pass with
            kernel = k1 and "hc_mix"
        elif part in ("windows", "lists", "src_lists"):
            kernel = k1 and f"{k1}.mtp.0"
        elif part not in HEAD:
            _, stage, part = f"{part}.".split(".", 2)
            part = f"seam {seams[stage]}" if m.kind == "mhc" else part.rstrip(".")
            seams[stage] += m.kind == "mhc"
            kernel = (
                k1 if part in K1 else k2
            ) and f"{k1 if part in K1 else k2}.mtp.{stage}"
            stages[stage].add(part)
        elif part == "streams" and name in ("sampled", "fp4 sampled", "unfused"):
            kernel = "mono_layer.mtp.2"  # which hands its columns to their gather
        assert _at(m, requests * m.draft) == kernel, m.name
    assert len(stages) == 3 and all(p <= K1 | K2 for p in stages.values())


@pytest.mark.parametrize("name,requests", [("tp8", 8), ("dp8 draft", 2)])
def test_a_served_draft_pass_prices_each_kernel_as_one_launch(name, requests):
    dp, rows = 8 if name[0] == "d" else 1, requests * 5
    block = _step(*[(5, 1029, True)] * requests)
    routed = dict.fromkeys(("moe_routed_rows", "moe_tokens"), dp * rows)
    block = dataclasses.replace(block, **routed) if dp > 1 else block
    ran, price = collections.defaultdict(list), collections.Counter()
    for m in _drafts(name):
        if (kernel := _at(m, rows)) and kernel != m.kind:
            m = dataclasses.replace(m, dims=m.mono_dims or m.dims, quantized=())
            ran[kernel].append(m)
    for kernel, held in ran.items():
        one = one_kernel(kernel, held, block)
        price[f"draft roofline.{kernel.split('.')[0]}"] += kernel_seconds(one)
    step = _decode(requests, dp * requests if dp > 1 else None)
    step = dataclasses.replace(step, draft_group_bs=requests if dp > 1 else None)
    own = {k: s for k, s in _seconds(_walks(name)[0], step).items() if "draft r" in k}
    assert {k: s for k, s in own.items() if ".mono_" in k} == pytest.approx(dict(price))
    apart = {"draft roofline.hc_mix", "draft roofline.launch"}  # what precedes them
    assert dp > 1 or own.keys() - price.keys() == apart


def test_a_kernel_moves_its_weights_its_kv_and_the_streams_it_takes_and_hands_on():
    """No row one of its modules writes for the next, nor one of the five layers one
    kernel runs. The compressor hands on no hidden row, nor the draft's head, which
    reads a row of its table beside each."""
    (tp8, *_), (fp4, *_), hidden = _walks("tp8"), _walks("fp4"), 5120
    seam, streams = 24 * 4 * 640 * 4, 2 * 4 * 640 * 2
    k1 = seam + 1792 * hidden + 4096 * 1280
    scorer = 4096 * 1280 + 2 * 32 * hidden
    k2 = seam + 1024 * 4096 + hidden * 1024 + 3 * 288 * hidden
    moe = 2 * 384 * hidden + 6 * expert(288, hidden, pad=3)
    entry = 512 * 2  # a window of 128 read and its new row stored, 512 pooled entries
    pool, index = 512 * entry, 512 * 128
    one = _decode(1)
    k1 += entry
    k2 += 128 * entry
    both = k1 + k2 - entry  # one kernel holds the row it stores
    moves(tp8, "mono_k1.2", one, k1 + scorer + streams)
    moves(tp8, "mono_k2.2", one, k2 + moe + pool + index + streams)
    moves(tp8, "mono_layer.0", one, both + moe + streams)
    moves(tp8, "mono_layer.3", one, 5 * (both + moe + pool) + streams)
    # Each row's new pooled entry gets an index key of 128 fp4 columns.
    packs = 1024 * hidden * 2 + 128 * 512 * 2
    whole = both + moe + pool + index / 2 + scorer + packs + 64
    moves(fp4, "mono_layer.2", one, whole + streams)
    moves(fp4, "mono_compress.2", _decode(48), packs + 48 * (64 + hidden * 2))
    draft = 2 * 128 * hidden + reached(128, 3, 5) * expert(288, hidden, pad=3)
    moves(tp8, "mono_layer.mtp.0", one, k1 - entry + k2 + draft + 5 * streams)
    head = 16160 * (hidden + 256) * 2 + (hidden + 256) * 2
    moves(tp8, "mono_head", one, head + 5 * (hidden + 256) * 2)
    # The rank's columns of the three taps' projection, whose rows are read once, a pad
    # one too, and the three stages' K and V, which no pad row stores.
    held, taps, kv = 640 * 3 * hidden + 3 * 512 * hidden, 3 * hidden * 2, 3 * 512
    fp8, padded = _walks("fp8 pool")[0], dataclasses.replace(_decode(5), graph_rows=8)
    moves(fp8, "mono_context", one, held + taps + kv)
    moves(fp8, "mono_context", padded, held + 8 * taps + 5 * kv)


def test_a_draft_kernel_reads_what_its_rank_holds():
    """The experts' and the shared expert's 2304 columns over eight ranks without their
    pads, the streams' columns, and by the head one table and no logits: each weight
    once, the hidden rows read and normed, the bias rows, a confidence a row."""
    own = {m.name.removeprefix("drafter."): m for m in _drafts("tp8")}
    assert own["mtp.1"].mono_dims == own["mtp.1.attn_hc"].mono_dims == (4, 640)
    assert own["mtp.1.ffn.experts"].mono_dims[3] == 288
    assert own["mtp.1.ffn.shared_experts.w2"].mono_dims == (5120, 288, 1)
    vocab, hidden, rank, block = 129280 // 8, 5120, 256, _step((5, 1029, True))
    held = [own[n] for n in ("head", "markov")]
    held = [dataclasses.replace(m, dims=m.mono_dims or m.dims) for m in held]
    moved = sum(_work(m, block, 5, 5).bytes for m in held)
    assert moved == 2 * (vocab + 5) * (hidden + rank)


WRITE = {"context_kv", "context_tail", "mtp.0.main_proj", "mtp.0.main_norm"}


@pytest.mark.parametrize(
    "name,most,columns",
    [
        ("fp8 pool", 48, 640),
        ("fp8 draft", 48, 640),  # whose passes no kernel runs
        ("dp8 fp8 pool", 12, 5120),
        ("tp2 fp4", 39, 2560),  # Mono leaves it wider steps
        ("refused fp8", 48, 640),  # whose passes alone no kernel runs
        ("unwritten", None, None),
        ("tp8", None, None),
    ],
)
def test_one_kernel_writes_the_drafts_context_into_fp8_windows(name, most, columns):
    wrote = {m.name: m for m in _walks(name)[0] if m.draft == CONTEXT}
    assert wrote.keys() - {"drafter.window_write"} == {f"drafter.{n}" for n in WRITE}
    placed = ((most, "mono_context"),) if most else ()
    assert {m.mono for m in wrote.values()} == {placed}
    held = wrote["drafter.mtp.0.main_proj"]
    assert (held.mono_dims or held.dims)[0] == (columns or 5120)


def test_only_a_decode_mono_serves_writes_the_context_in_one_launch():
    served, kv = _walks("fp8 pool")[0], "draft_kv roofline."
    bare = [dataclasses.replace(m, **NATIVE) if m.draft < 0 else m for m in served]
    prefill = dataclasses.replace(_step((512, 1024, False)), produces_output=True)
    peer = dataclasses.replace(_decode(1), group_prefills=True)
    for step in _decode(49), prefill, peer:
        assert _seconds(served, step) == _seconds(bare, step)
        assert f"{kv}gemm" in _seconds(served, step)
    for step in _decode(1), _decode(48), _step((6, 1024, True), (3, 1024, True)):
        now, was = _seconds(served, step), _seconds(bare, step)
        one = now.pop(f"{kv}mono_context")
        assert 0 < one < sum(was.pop(f"{kv}{k}") for k in ("gemm", "norm", "rotary"))
        assert now == was
    cost = StepRooflineBackend(_machine(), served)  # one backend, the same requests
    plain, verify = (_step(*[(n, 1024, True)] * 10) for n in (1, 6))
    for step, one in (plain, True), (verify, False):
        assert (f"{kv}mono_context" in {t.name for t in cost.price(step).terms}) == one


@pytest.mark.parametrize(
    "name,rows,graph,us",
    [
        ("tp8", 5, 8, 23.991),  # 24.045 on 8 rows
        ("fp8 pool", 49, 64, 20.051),  # more rows than Mono serves
        ("fp8 pool", 5, 8, 4.247),  # Mono's kernel, 4.233 on 5 rows
    ],
)
def test_a_padded_decodes_context_write_projects_its_pads_in_monos_kernel_alone(
    name, rows, graph, us
):
    walked, step = _walks(name)[0], dataclasses.replace(_decode(rows), graph_rows=graph)
    wrote = [s for k, s in _seconds(walked, step).items() if k.startswith("draft_kv")]
    assert sum(wrote) * 1e6 == pytest.approx(us, abs=0.001)


@pytest.mark.parametrize("name,us", [("dp8 fp8 pool", 14.566), ("dp8 draft", 23.760)])
def test_a_dummy_decode_writes_no_context_and_one_beside_a_dummy_does(name, us):
    walked = _walks(name)[0]
    was, now = _seconds(walked, BESIDE), _seconds(walked, _dummy(BESIDE))
    wrote = [was.pop(k) for k in list(was) if k.startswith("draft_kv")]
    assert sum(wrote) * 1e6 == pytest.approx(us, abs=0.001)
    assert not any(now.pop(k) for k in list(now) if k.startswith("draft_kv"))
    assert was.pop("roofline.sampler")  # its request's row
    assert now == was  # the target and the draft passes


def test_only_a_draft_pass_mono_serves_moves():
    served = _walks("tp8")[0]
    bare = [dataclasses.replace(m, **NATIVE) if m.draft > 0 else m for m in served]
    prefill = dataclasses.replace(_step((512, 1024, False)), produces_output=True)
    for step in _decode(1), _step((6, 1024, True)), prefill:
        now, was = _seconds(served, step), _seconds(bare, step)
        assert {k: s for k, s in now.items() if "draft r" not in k} == {
            k: s for k, s in was.items() if "draft r" not in k
        }
        assert now["draft roofline.mono_head"] and "draft roofline.moe" not in now


def test_the_hi_path_launches_a_verify_once_a_layer_and_a_draft_once_a_stage():
    walked = _walks("hi")[0]
    assert _walks("hi sampled rapidserve")[0] == walked
    for requests in 1, 5, 8:
        step = _step(*[(6, 1024, True)] * requests)
        ran = _held(StepRooflineBackend(_machine(), walked), step, 6 * requests)
        kinds = collections.Counter()
        for m, count in ran:
            if m.kind != "replay_launch":  # a prefill's alone
                kinds[m.kind] += count
        assert kinds == {
            "embedding": 1,
            "mono_engram": 1,
            "mono_layer": 40,
            "mono_head": 1,
            "launch": 2,  # what opens the verify, and what accepts its drafts
        }
    names = {_at(m, 5 * 8) for m in walked if m.draft > 0}  # None: its first state
    assert names == {None, "mono_head", *(f"mono_layer.mtp.{n}" for n in range(3))}


@pytest.mark.parametrize("tp", [8, 2])
def test_a_hi_launch_moves_what_its_rank_reads_and_writes(tp):
    """Every weight, KV entry and row once: both Engrams' in one launch, and the head
    no logits. Past 32,768 keys the ranks share a request's, but where the pool of
    candidates is capped. The draft's streams are whole."""
    walked, hidden, rows = _walks("hi" if tp == 8 else "hi tp2")[0], 5120, 6
    heads, inter, step = 4096 * 8 // tp, 2304 // tp, _step((rows, 1024, True))
    entry, pool, pad = 1024, 512 * 1024, {8: 3, 2: 4}[tp]
    dense = (1792 + 3 * inter) * hidden + heads * 1280 + heads * 1024
    dense += hidden * heads // 4 + 128 * entry  # the window holds the rows it stores
    seams, streams = 2 * 24 * 4 * hidden * 4, 2 * 4 * hidden * 2
    layer = dense + (seams + rows * streams) / tp + 2 * 384 * hidden
    layer += reached(384, 6, rows) * expert(inter, hidden, pad)
    scorer = 4096 * 1280 + 2 * 32 * hidden + pool
    pooled = scorer + 2 * 1024 * hidden + 2 * 128 * 512  # and what packs new entries
    moves(walked, "mono_layer.0", step, layer)
    moves(walked, "mono_layer.3", step, layer + pool)
    moves(walked, "mono_layer.2", step, layer + pooled + (512 + 3) * 64)
    moves(walked, "mono_layer.24", step, layer + scorer + 1024 * 64)
    for context, ranks in (65537, 1), (65538, tp):
        long, keys = _step((rows, context, True)), context // 2 * 64
        moves(walked, "mono_layer.2", long, layer + pooled + keys / ranks + 3 * 64)
        moves(walked, "mono_layer.24", long, layer + scorer + 16384 * 64)
    vocab, ids = 129280 // tp, 6144
    moves(walked, "mono_engram", step, (2 * 25600 // tp + rows * 3 * 2) * ids)
    drafts = [m for m in walked if m.draft > 0]  # whose head has the target's name
    target = [m for m in walked if m not in drafts]
    moves(target, "mono_head", step, 2 * (vocab + rows) * hidden)
    taps, own = 3 * hidden, 3 * 512
    held = hidden // tp * taps + own * hidden
    moves(walked, "mono_context", step, held + rows * 2 * (taps + own))
    stage = dense + seams + 5 * streams + 2 * 128 * hidden
    stage += reached(128, 3, 5) * expert(inter, hidden, pad)
    moves(walked, "mono_layer.mtp.0", step, stage)
    moves(drafts, "mono_head", step, 2 * (vocab + 5) * (hidden + 256))


def _apart(prices: dict) -> tuple[dict, dict]:
    """`prices` but the draft's passes, and those."""
    drafts = {k: s for k, s in prices.items() if "draft r" in k}
    return {k: s for k, s in prices.items() if k not in drafts}, drafts


def test_a_decode_the_hi_path_leaves_runs_in_ordinary_mono():
    """Where Mono's plan serves it, by its rows; the draft's pass, for as many requests,
    is the hi path's after either."""
    (served, off, unread), ordinary = _walks("hi"), _walks("hi off")[0]
    assert off == [dataclasses.replace(m, **NATIVE) for m in served]
    assert all(m.mono for m in served if m.other)
    query, five = (6, 1024, True), (5, 1024, True)
    ragged = _step(five, (4, 1024, True))
    prefill = _step((512, 1024, False))
    for step in _step(five), _decode(1), _decode(6), _decode(48), ragged:
        target, drafts = _apart(_seconds(served, step))
        assert target == _apart(_seconds(ordinary, step))[0]
        verify = _step(*[query] * len(step.requests))
        assert drafts == _apart(_seconds(served, verify))[1]
    for step in _step(*[query] * 9), _decode(49), prefill:
        assert _apart(_seconds(served, step))[0] == _apart(_seconds(off, step))[0]
    for step, said in (_step(query), True), (_decode(1), True), (_decode(49), False):
        assert _seconds(unread, step) == _seconds(off, step)
        terms = StepRooflineBackend(_machine(), unread).price(step).terms
        assert said == any("do not import" in t.provenance.detail for t in terms)
    kinds = collections.Counter()
    for m, count in _held(StepRooflineBackend(_machine(), served), _decode(1), 1):
        kinds[m.kind] += count
    # Four runs of layers 3-7, 9-13, 15-19 and 21-23, three of 25-27, 29-31 and 33-35,
    # and thirteen layers alone: those that select or tap, and 0 and 1.
    assert (kinds["mono_layer"], kinds["mono_engram"]) == (20, 2)
    # Ordinary Mono opens a target step in a floor and its metadata launch, 1.572 us for
    # 4,096 bytes of each of its two ratios, a draft pass in two floors, and accepts a
    # verify's drafts in one. The hi path opens a verify and accepts its drafts in a floor
    # each.
    for walked, step, us in (
        (served, _step(query), [821.935 + 2 * 1.4575, 64.991]),
        (ordinary, _step(query), [830.268 + 3.030 + 1.4575, 63.273 + 2 * 1.4575]),
        (served, _decode(1), [402.738 + 3.030, 64.991]),
        (served, _step(five), [747.663 + 3.030 + 1.4575, 64.991]),
    ):
        cost = StepRooflineBackend(_machine(), walked).price(step)
        both = [sum(t.seconds for t in part) for part in (cost.terms, cost.draft_terms)]
        assert [s * 1e6 for s in both] == pytest.approx(us, abs=0.001)


def test_a_hi_deployment_leaves_ordinary_mono_the_widths_of_the_standalone_indexer():
    for name, mono in ("hi tp2", True), ("tp2 fp4", False):
        own = _apart(_seconds(_walks(name)[0], _decode(40)))[0]
        assert any("roofline.mono_k" in k for k in own) == mono


def test_ordinary_mono_splits_a_long_requests_index_keys_over_the_ranks():
    """At the layers that compress two tokens into an entry, where a share's tree has a
    level less or the step 16 rows. A token-parallel step's ranks split its rows."""
    walked, every = _walks("hi off")[0], {32769, 65536, 65537, 131072, 131073}
    held = [m for m in walked if m.mono_dims[10:] and any(m.mono_dims[10])]
    assert [m.layer for m in held] == [2, 8, 14]
    d, levels = held[0].mono_dims, {32769, 65536, 131073}
    for rows, split in (1, levels), (15, levels), (16, every), (47, every), (48, set()):
        for keys in {32768} | every:
            step, own = _step((rows, 2 * keys, True)), []
            for dims in d[:8], d:
                m = dataclasses.replace(held[0], dims=dims)
                own.append(_work(m, step, rows, rows).bytes)
            assert own[0] - own[1] == (keys * 64 * 7 / 8 if keys in split else 0)
    cost = StepRooflineBackend(_machine(), walked).price(_step((6, 100000, True)))
    # 836.467 less seven eighths of 50,000 keys of 64 bytes at each of three layers.
    assert sum(t.seconds for t in cost.terms) * 1e6 == pytest.approx(
        832.091 + 3.030 + 1.4575, abs=0.002
    )


@pytest.mark.parametrize(
    "rows, query, graph, padded, split, us",
    [
        # 16 rows split 100,000 keys, 12 alone do not: at each of three layers a rank
        # reads 67.2 MB less, 10.609 us of the bandwidth curve between 222.9 and 290.1.
        (12, 1, 16, True, 7 / 8, 1416.914 - 3 * 10.609),
        (3, 4, 4, True, 7 / 8, 1323.803),
        # 33 rows split them, but 48 are divided over the ranks instead: 6 requests' keys
        # each, so of 3063.724 us of all 33's, a rank reads 172.8 MB less at each of three
        # layers, 345.6 MB at layer 20 and 28.3 MB at each that scores 16,384 candidates.
        (33, 1, 48, True, 27 / 33, 2912.821),
        # Mono has no kernel of 64 rows; the real rows are priced in one all the same.
        (41, 1, 64, False, 0, 3473.060),
    ],
)
def test_a_graphs_pad_rows_count_where_its_index_keys_split(
    rows, query, graph, padded, split, us
):
    """As in ATOM's `write_step_meta`, which writes the shares over every row it runs."""
    walked = _walks("hi off")[0]
    step = _step(*[(query, 200000, True)] * rows)
    step = dataclasses.replace(step, graph_rows=graph)
    held = next(m for m in walked if m.mono_dims[10:])
    d = held.mono_dims
    whole, own = (
        _work(dataclasses.replace(held, dims=dims), step, 0, 0).bytes
        for dims in (d[:8], d)
    )
    assert whole - own == pytest.approx(split * rows * 100000 * 64)
    cost = StepRooflineBackend(_machine(), walked, padded=padded).price(step)
    assert sum(t.seconds for t in cost.terms) * 1e6 == pytest.approx(us, abs=0.002)


@pytest.mark.parametrize("name,key", [("hi off", 64), ("tp8", 128)])
@pytest.mark.parametrize(
    "queries,contexts,graph,ran,held",
    [
        ((1,) * 40, (100000,) * 40, None, None, slice(5)),
        ((6,) * 8, (100000,) * 8, None, None, slice(1)),
        ((1,) * 33, (100000,) * 33, 40, None, slice(5)),  # the pads are the last ranks'
        ((1,) * 33, (100000,) * 33, 48, None, slice(6)),
        ((4,) * 10, (100000,) * 10, None, None, slice(2)),  # five rows, of two requests
        ((5,) * 7 + (6,), (100000,) * 8, 8, None, slice(2)),  # and the next's first
        ((1,) * 40, range(2000, 82000, 2000), None, None, slice(35, 40)),
        ((6,) + (2,) * 17, (100000,) * 18, 32, 48, slice(3)),  # six rows, of three
    ],
)
def test_a_token_parallel_decodes_rank_reads_the_index_keys_of_its_rows(
    name, key, queries, contexts, graph, ran, held
):
    """At every layer that selects, those over another's candidates too; the price is the
    rank's that reads the most."""
    step = _step(*[(q, c, True) for q, c in zip(queries, contexts)])
    step = dataclasses.replace(step, graph_rows=graph, decode_tokens=ran)
    layers = []
    for m in _walks(name)[0]:
        if m.kind == "sparse_attention" and m.mono_dims[8:]:
            layers.append(m.layer)
            d, own = m.mono_dims, []
            for dims in d[:8], d:
                one = dataclasses.replace(m, dims=dims)
                own.append(_work(one, step, sum(queries), sum(queries)).bytes)
            keys = [min(c // d[3], d[7] or c) * key for c in contexts]
            assert own[0] - own[1] == sum(keys) - sum(keys[held])
    assert layers == [2, 8, 14, 20, 24, 28, 32, 36]


@pytest.mark.parametrize("name,us", [("hi off", 3262.961), ("tp4", 6063.970)])
def test_a_token_parallel_decodes_price_leaves_out_other_ranks_index_keys(name, us):
    """Of 3372.080 us, 35 requests' keys of 64 bytes: 112 MB at each of layers 2, 8 and
    14, 224 MB at layer 20 and 36.7 MB at each that scores 16,384 candidates.
    Of 6248.833 us at TP4, 30 requests' of 128 bytes: 192, 384 and 62.9 MB."""
    step = _step(*[(1, 100000, True)] * 40)
    cost = StepRooflineBackend(_machine(), _walks(name)[0]).price(step)
    target = sum(t.seconds for t in cost.terms) * 1e6
    assert target == pytest.approx(us, abs=0.001)


def _ran(name: str, step, **run) -> tuple[dict, float]:
    """The prices of `step` as the ATOM deployment `name` runs it under the run file
    `run`, and the target's seconds, in us."""
    parallel = SimpleNamespace(data_parallel_size=8 if name[0] == "d" else 1)
    config = SimpleNamespace(tensor_parallel_size=1, parallel_config=parallel)
    run["step_roofline"] = True
    made = deployment(run, config, _machine())
    made = dataclasses.replace(made, modules=_walks(name)[0])
    cost = build_backend(run, made).price(step)
    prices = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}
    return prices, sum(t.seconds for t in cost.terms) * 1e6


def _verify(context: int, *queries: int):
    return _step(*[(n, context, True) for n in queries])


@pytest.mark.parametrize(
    "name,context,us",
    [
        ("hi", 1024, 1303.325),
        ("hi", 200000, 1305.807),
        ("hi tp2", 100000, 4669.061),
    ],
)
def test_the_hi_path_runs_a_verify_short_at_its_end_alone_whole(name, context, us):
    """Its program computes six rows a request, a pad row on its request's context."""
    padded = dataclasses.replace(_verify(context, 6, 5), decode_tokens=12)
    prices, target = _ran(name, padded)
    assert target == pytest.approx(us + 2 * 1.4575, abs=0.002)
    whole = _step((6, context, True), (6, context + 1, True))
    assert prices == _ran(name, whole)[0]
    # ATOM refuses one short before its end, which stays at its own rows.
    refused = _verify(context, 5, 6)
    assert _ran(name, refused)[0] == _seconds(_walks(name)[0], refused)


@pytest.mark.parametrize(
    "queries,bs,context,us",
    [
        # As on the graph of 48 rows, and as a graph's keys split by its pad rows too.
        # 2881.565 with every row's index keys, of which a rank's six rows read 6 in 33.
        ((1,) * 33, 48, 1024, 2879.795),
        ((1,) * 12, 16, 200000, 1416.914 - 3 * 10.609),
        ((4,) * 3, 4, 200000, 1323.803),
        # 1557.192 at 15 rows, which split no keys: 16 read 22.4 MB less at each of three
        # layers, 3.58 us, and the pad row takes 0.63 us, most of it in the head.
        ((4, 4, 4, 3), None, 200000, 1547.083),
    ],
)
def test_an_eager_decode_runs_its_batch_at_its_longest_query(queries, bs, context, us):
    step = dataclasses.replace(_verify(context, *queries), target_bs=bs)
    assert _ran("hi off", step)[1] == pytest.approx(us, abs=0.002)
    own = _seconds(_walks("hi off")[0], _verify(context, *queries))
    assert _ran("hi off", step, padding="none")[0] == own


def test_no_other_step_runs_a_pad_row():
    six, prompt = (6, 1024, True), (512, 1024, False)
    pads = functools.partial(dataclasses.replace, target_bs=8)
    peer = functools.partial(
        pads, group_prefills=True, moe_routed_rows=96, draft_group_bs=2
    )
    for name, step, run in (
        ("hi", _step(prompt), pads),
        ("hi", _step(prompt, six), pads),
        ("dp8 draft", _step(six, (5, 1024, True)), peer),
    ):
        bare = run(step, target_bs=None)
        assert _ran(name, run(step))[0] == _seconds(_walks(name)[0], bare)


NINE = (6,) + (2,) * 8  # 22 rows, of a batch of 16
#: What a decode of many tokens a request prices apart from as many decodes: the window
#: and keys its rows share, and the launches of its metadata and its drafts' verdict.
SHARED = "sparse_attention", "index_keys", "launch", "accept"
BY_REQUEST = {f"roofline.{k}" for k in SHARED}


@pytest.mark.parametrize("width", ["target_bs", "graph_rows"])
@pytest.mark.parametrize(
    "name,queries,bs,ran,us,off",
    [
        # At its own five rows 4069.549 and 6310.255: a peer's verify is of six.
        ("dp8 fp4 draft", (5,), 1, 6, 4071.328, 6314.525),
        # At 16 of its longest 4250.238, past Mono's 48 rows.
        ("hi off", NINE, 16, 24, 2069.641, 3837.875),
        ("hi off", (6, 5), 2, 12, 1233.516, 2732.227),  # on a graph 11 rows' 1232.899
    ],
)
def test_a_decode_runs_the_rows_its_view_states(name, queries, bs, ran, us, off, width):
    """As many decodes of a token on a graph of those rows, in all but what is a
    request's."""
    (served, alone, _), step = _walks(name), _verify(1024, *queries)
    ones = dataclasses.replace(_verify(1024, *[1] * sum(queries)), graph_rows=ran)
    if name[0] == "d":  # seven peers' verifies of six
        group = {"moe_routed_rows": 48, "moe_tokens": 47, "draft_group_bs": 1}
        step, ones = (dataclasses.replace(s, **group) for s in (step, ones))
    padded = dataclasses.replace(step, decode_tokens=ran, **{width: bs})
    for walked, price in (served, us), (alone, off):
        cost = StepRooflineBackend(_machine(), walked).price(padded)
        target = sum(t.seconds for t in cost.terms) * 1e6
        assert target == pytest.approx(price, abs=0.002)
    rows, like = (
        {k: s for k, s in _apart(_seconds(alone, s))[0].items() if k not in BY_REQUEST}
        for s in (padded, ones)
    )
    assert rows == pytest.approx(like)
    bare = _ran(name, padded, padding="none")[0]
    assert _apart(bare)[0] == _apart(_seconds(served, step))[0]


@pytest.mark.parametrize(
    "query,tokens,bs,ran,blocks",
    [
        (5, 47, 1, None, 9),  # an older record's line
        (5, 47, 1, 6, 8),  # seven peers' verifies of six
        (2, 44, 4, None, 22),
        (2, 44, 4, 24, 8),
    ],
)
def test_a_groups_draft_blocks_are_counted_at_its_longest_verify(
    query, tokens, bs, ran, blocks
):
    step = dataclasses.replace(_verify(1024, query), moe_tokens=tokens)
    step = dataclasses.replace(step, draft_group_bs=bs, decode_tokens=ran)
    assert _drafter_group(step, step.requests, 8, 5).moe_tokens == 5 * blocks
