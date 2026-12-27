# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's mono decode launches from module-level launchers
(`atom.models.deepseek_v41.mono.launch`), each taking its build key and the
fields its kernel reads, never the forward's `BatchStep`, cache or RoPE.

Compass off, every caller of the runner's argument builders packs the ints it
packed before the launchers, on CPU stand-ins at distinct addresses: the
target's `forward` at P's DEPA2, at TP8 on the FP4 index cache (the run
kernel, the compressor and the Engram gate) and at TP4 under
`ATOM_MONO_CHECK` (the split K2), its `write_context`, and the DSpark draft's
`backbone` (no step, its own RoPE positions). Each launcher dispatches no
torch operator and makes one launch. `compass trace ops` then publishes P's
DEPA2 decode at every width its mono plan names, its mono launches the
launchers' leaves; a width whose builds the build gate refuses, as the
deployment's gate does, takes the original path.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_capture_ir import _ops
from test_capture_mono_step_launches import _trace
from test_capture_v41_draft_ctx_dummy import P_ARGS
from test_capture_v41_flash import CONFIG
from torch.utils._python_dispatch import TorchDispatchMode

from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.engines.atom.capture import driverless

MONO = "atom.models.deepseek_v41.mono"
LAUNCH = f"{MONO}.launch"
#: The build key types the launchers launch: K1's, the layer kernel's, K2's,
#: the draft context write's, the compressor's and the Engram gate's.
LIFTED = (
    "AttnPreBuild", "LayerBuild", "LayerPostBuild", "DraftCtxBuild",
    "CompressBuild", "EngramBuild",
)  # fmt: skip
#: Each deployment the callers run at (`build_plan.Deploy`'s fields past the
#: fixture's pool, context and drafter) and the width its step runs at: P's
#: DEPA2; TP8 on the FP4 index cache, at a width whose compressing layers its
#: layer kernel runs (the run kernel among them) and at one that runs some
#: apart; TP4 under `ATOM_MONO_CHECK` on a BF16 pool.
DEPLOYS = {
    "depa2": ({"tp": 1, "dp": 2, "ep_on": True, "kv_fp8": True}, 8),
    "tp8_fp4": ({"tp": 8, "kv_fp8": True, "index_fp4": True}, 12),
    "tp8_fp4_wide": ({"tp": 8, "kv_fp8": True, "index_fp4": True}, 32),
    "tp4_check": ({"tp": 4, "check": True}, 4),
}
#: Each deployment's launches, every one's launcher and the ints it packed in
#: launch order (`_packed`), as a digest (`_digest`): recorded by this harness
#: on the tree before the launchers, 5f6b64a0de.
PACKED = {
    "depa2": "2052d5257a896c7551239169e79b067b6609f57f9bdbab352017a441062f66f9",
    "tp8_fp4": "9fef07ea622fcab204f9ddff6fb14a3d21d0a7d2b090ba62999f61267efb3f68",
    "tp8_fp4_wide": "93bd103d9f8674eacca42665b4fd03e6365fd3df9ff2348f946094e9ae1e4c60",
    "tp4_check": "ad1919f65df7bacb7b3211946f50906eface48aeb65b3aec24d987254387d708",
}
MAX_MODEL_LEN = 65536
#: The current stream every launch is handed.
STREAM = "the current stream"
#: The test again in a process that declares gfx950 before aiter loads.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx950", "-m", "pytest")


def _own_process(request):
    """Run the calling test again in a process of its own, with an arch
    declared there: the mono runner imports aiter, which needs one, once per
    process. True in the parent, which then has nothing left to do."""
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
    assert done.returncode == 0, done.stdout[-8000:]
    return True


def _tag(key) -> str:
    """A build key as a launcher stand-in: its type and its fields' digest."""
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:12]
    return f"{type(key).__name__}:{digest}"


class _Launchers(dict):
    """A step's launchers: every build it names, each its key's tag."""

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return _tag(key)


class _Named:
    """CPU stand-ins by name, each of its own storage, and the name of an
    address inside one."""

    def __init__(self):
        self.held = {}

    def __call__(self, name, *shape, dtype=torch.uint8):
        if name not in self.held:
            self.held[name] = torch.zeros(shape or (16,), dtype=dtype)
        return self.held[name]

    def hold(self, name, tensor):
        """``tensor`` a stand-in by ``name``: a buffer a launch allocated."""
        self.held[name] = tensor

    def lazy(self, prefix, *shape, dtype=torch.uint8):
        """A mapping whose item k is the stand-in `<prefix>[k]`."""
        named = self

        class Lazy(dict):
            def __missing__(self, key):
                return named(f"{prefix}[{key}]", *shape, dtype=dtype)

        return Lazy()

    def name_of(self, value):
        """`value`'s stand-in's name, `<name>+<offset>` inside one; any other
        value itself. An address no stand-in holds is refused: it would make
        the record depend on where the allocator put it."""
        if type(value) is not int:
            return value
        for name, t in self.held.items():
            at = t.data_ptr()
            if at <= value < at + t.untyped_storage().nbytes():
                return name if value == at else f"{name}+{value - at}"
        assert value < 1 << 32, f"{value:#x} is an address no stand-in holds"
        return value


def _mods():
    from atom.config import get_hf_config
    from atom.model_ops.deepseek_v41 import mhc
    from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
    from atom.models.deepseek_v41.mono import (
        build_plan,
        compress_launch,
        draft_ctx_launch,
        draft_runner,
        engram_launch,
        runner,
    )
    from atom.models.deepseek_v41.mono.kernels import dims
    from atom.models.deepseek_v41.mono.kernels import layer_run as lr
    from atom.models.deepseek_v41.mono.kernels import moe as k2b
    from atom.mono.dsa_indexer import plan as ip
    from atom.mono.runtime import kernels
    from atom.mono.runtime.aux_taps import AuxTaps

    return SimpleNamespace(
        bp=build_plan, runner=runner, draft_runner=draft_runner, mhc=mhc,
        comp=compress_launch, ctx=draft_ctx_launch, engram=engram_launch,
        dims=dims, lr=lr, k2b=k2b, ip=ip, kernels=kernels, AuxTaps=AuxTaps,
        fp4_mfma=FP4_MFMA, config=get_hf_config(str(CONFIG.parent)),
    )  # fmt: skip


def _patched(m, monkeypatch, named, records):
    """Every launch recorded, by the module that made it, as (its launcher,
    the ints it packed, each a stand-in's name where it is one's address);
    what a step runs besides its launches, a stand-in."""
    for name, module in list(sys.modules.items()):
        if name.startswith(MONO) and "_run_compiled" in vars(module):

            def run(launcher, *args, at=name):
                *packed, stream = args
                assert stream == STREAM, stream
                records.append((at, launcher, [named.name_of(v) for v in packed]))

            monkeypatch.setattr(module, "_run_compiled", run)
    monkeypatch.setattr(m.kernels, "launcher", _tag)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: STREAM)
    monkeypatch.setattr(m.runner, "write_step_meta", lambda *a: None)
    monkeypatch.setattr(m.draft_runner, "write_draft_step_meta", lambda *a: None)
    for check in (
        "check_front", "check_index_score", "check_selection", "check_post",
        "check_moe", "decode_keys",
    ):  # fmt: skip
        monkeypatch.setattr(m.runner, check, lambda *a: None)
    rows = m.ip.TOPK_BLOCKS
    monkeypatch.setattr(
        m.runner,
        "candidate_block_table",
        lambda *a, **k: (named("cand.table", 64, rows, dtype=torch.int32),
                         named("cand.bound")),
    )  # fmt: skip
    # an Engram layer the launch does not serve settles on the original path
    monkeypatch.setattr(m.mhc, "expand_residual", lambda pending, res, *a: res)
    count = iter(range(1 << 20))
    for module in (m.comp, m.ctx, m.engram):
        monkeypatch.setattr(
            module,
            "uncached_bytes",
            lambda n, dev, at=module.__name__: named(f"{at}#{next(count)}", n),
        )


def _deploy(m, case):
    fields, _ = DEPLOYS[case]
    index = {"index_layout": m.fp4_mfma} if fields.get("index_fp4") else {}
    return m.bp.Deploy(
        max_model_len=MAX_MODEL_LEN,
        aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size, **index, **fields,
    )  # fmt: skip


class _Cache(SimpleNamespace):
    """A cache stand-in: the draft context write holds the caches it
    checked in a weak set, by identity."""

    __hash__ = object.__hash__


def _cache(m, deploy, named, rows):
    """A stand-in of the step's V41 cache: the engine's pool layout
    (`build_v41_pool_geometry`), each view and table its own stand-in."""
    geometry = m.bp.build_v41_pool_geometry(
        m.config, deploy.block_size, kv_dtype="fp8" if deploy.kv_fp8 else "bf16",
        speculative_tokens=deploy.num_speculative_tokens,
        index_fp4=deploy.index_fp4, index_layout=deploy.index_layout,
    )  # fmt: skip
    head = m.dims.HEAD_DIM
    units = SimpleNamespace(
        layout=deploy.index_layout,
        values=named("cache.index_values"),
        scales=named("cache.index_scales"),
    )
    ring = geometry.compress_ring_slots

    def compressed_rows(owner, ratio):
        per_page = geometry.rows_per_page(ratio)
        pages = named(f"cache.pages[{owner}]", 2, per_page, head)
        scale = named(f"cache.page_scales[{owner}]", 2, per_page, head // 32)
        return pages, scale, "planar_fp8" if deploy.kv_fp8 else "none"

    def compress_state(owner):
        return tuple(
            named(f"cache.{n}[{owner}]", 2, ring, head, dtype=torch.float32)
            for n in ("compress_kv", "compress_score")
        )

    return _Cache(
        packed=False, kv_fp8=deploy.kv_fp8, geometry=geometry, num_pages=64,
        num_slots=4, pool=named("cache.pool"),
        ring_view=lambda layer: (named(f"cache.ring[{layer}]"),
                                 named(f"cache.ring_scale[{layer}]")),
        main_view=lambda owner: (named(f"cache.main[{owner}]", 3, 16),
                                 named(f"cache.main_scale[{owner}]")),
        rope_positions=lambda step: step.positions,
        index_units={owner: units for owner in range(64)},
        unit_tiles=lambda step, ratio: named(
            f"cache.unit_tiles[{ratio}]", rows, 8, dtype=torch.int32
        ),
        window_target=lambda layers, step: (
            named("cache.window_ptrs"), torch.tensor(layers),
            geometry.ring_slots, None,
        ),
        compress_state=compress_state, compressed_rows=compressed_rows,
    )  # fmt: skip


def _step(named, rows, plan):
    i32 = torch.int32
    plans = SimpleNamespace(
        compress_plan_gpu=named("step.compress_plan", rows, 4, dtype=i32),
        write_plan_gpu=named("step.write_plan", rows, 4, dtype=i32),
    )
    return SimpleNamespace(
        block_tables=named("step.block_tables", rows, plan.table_cols, dtype=i32),
        batch_ids=named("step.batch_ids", rows, dtype=i32),
        positions=named("step.positions", rows, dtype=torch.int64),
        slots=named("step.slots", rows, dtype=i32),
        cu_seqlens_q=named("step.cu_seqlens_q", rows + 1, dtype=i32),
        swa_cached_until=named("step.swa_cached_until", rows, dtype=i32),
        visible=named.lazy("step.visible"), plans={1: plans, 2: plans},
        requests=[None], max_q_len=1, replay=None,
    )  # fmt: skip


def _rope(named, prefix):
    return SimpleNamespace(
        cos_cache=named(f"{prefix}.cos", 64, 32, dtype=torch.bfloat16),
        sin_cache=named(f"{prefix}.sin", 64, 32, dtype=torch.bfloat16),
    )


def _blocks(m, named, specs):
    """Each layer's stand-in: its attention's indexer (FULL / REINDEX layers)
    and sink, its Engram (the config's Engram layers) and its FFN."""
    blocks = []
    for spec in specs:
        lid = spec.layer_id
        engram = SimpleNamespace(
            layer_id=lid,
            wkv=SimpleNamespace(
                weight=named(f"L{lid}.engram.wkv"),
                weight_scale=named(f"L{lid}.engram.wkv_scale"),
            ),
            q_weight=named(f"L{lid}.engram.q"),
            k_weight=named(f"L{lid}.engram.k"),
        )
        blocks.append(
            SimpleNamespace(
                attn=SimpleNamespace(
                    spec=spec, attn_sink=named(f"L{lid}.attn_sink"),
                    indexer=object() if spec.mode in m.bp.FEEDS_INDEX else None,
                    _compress_batch=lambda *a: None,
                ),
                engram=engram if lid in m.config.engram_layer_ids else None,
                engram_forward=lambda res, *a, at=lid: named(f"L{at}.engram_out"),
            )
        )  # fmt: skip
    return blocks


def _runner(m, cls, plan, named, config, selecting=()):
    """A runner of ``cls`` holding stand-ins of every buffer and weight its
    launches read, at ``plan``: its row buffers at the widest step, which
    ``_use_rows`` narrows to a step's rows; ``selecting`` the layers that
    select."""
    me = object.__new__(cls)
    s, hc, h = plan.max_rows, config.hc_mult, config.hidden_size
    bf, f32 = torch.bfloat16, torch.float32
    me.plan, me.check, me.debug = plan, plan.check, plan.debug
    me.tp, me.dp, me.ep, me.moe_tp = plan.tp, plan.dp, plan.ep, plan.moe_tp
    me.rank, me.numa_word, me.timelines = 1, 3, {}
    me.peers = SimpleNamespace(kernel_args=lambda: {"sym": 7, "peers": 8, "rank": 1})
    for name in ("res_embed", "res_attn", "res_ffn", "res_pair"):
        setattr(me, name, named(f"me.{name}", 1, s, hc, h, dtype=bf))
    for name in ("gates_attn", "gates_ffn", "gates_pair"):
        setattr(me, name, tuple(
            named(f"me.{name}.{part}", 1, s, *shape, dtype=f32)
            for part, shape in (("pre", (hc,)), ("post", (hc,)), ("comb", (hc, hc)))
        ))  # fmt: skip
    me.pre_init = named("me.pre_init", 1, s, hc, dtype=f32)
    me.ffn_normed = named("me.ffn_normed", 1, s * plan.dp, h, dtype=bf)
    me.ffn_out = named("me.ffn_out", 1, s, h, dtype=bf)
    me.isel, me.irow = ({lid: named(f"me.{name}[{lid}]", s) for lid in selecting}
                        for name in ("isel", "irow"))  # fmt: skip
    for name, dim in m.runner._ROW_BUFFERS:
        if not hasattr(me, name):
            setattr(me, name, named(f"me.{name}", *(1,) * dim, s))
    for name in ("ixsel", "kvrow", "hidden_out"):
        setattr(me, name, named(f"me.{name}"))
    me.walk_plans = named.lazy("me.walk_plans")
    me.bounds, me.candidate_table = {}, None
    me.scratch = named("me.scratch", plan.scratch_bytes)
    me.queue_words = named("me.queue_words", m.k2b.QUEUE_BYTES)
    me.kernels = {width: _Launchers() for width in range(1, s + 1)}
    me.mailboxes = SimpleNamespace(begin_step=lambda *a: None)
    me._step_clear = lambda rows: ((), ())
    me._full = {name: getattr(me, name) for name, _ in m.runner._ROW_BUFFERS}
    me._run_spans, me._engram_hosted = {}, set()
    me.embed_peer = None
    return me


def _target(m, case, named, records, patch):
    """The target's step at ``case``'s deployment and width, its
    ``write_context`` after it."""
    deploy, (_, rows) = _deploy(m, case), DEPLOYS[case]
    config = m.config
    plan = m.bp.of_target_config(config, deploy).with_scratch_placed()
    specs = m.bp.build_attention_topology(config)[: config.num_hidden_layers]
    blocks = _blocks(m, named, specs)
    selecting = [b.attn.spec.layer_id for b in blocks if b.attn.indexer]
    me = _runner(m, m.runner.V41MonoDecodeRunner, plan, named, config, selecting)
    hidden = config.hidden_size
    taps = tuple(named(f"tap{k}", plan.max_rows, hidden, dtype=torch.bfloat16)
                 for k in range(len(deploy.aux_ids)))  # fmt: skip
    me.aux = m.AuxTaps(deploy.aux_ids, taps)
    me.selecting = selecting
    me.layers = [named.lazy(f"L{spec.layer_id}") for spec in specs]

    def run_table(rows_args):
        vals = [int(a[n]) for a in rows_args for n in m.lr.RUN_ARG_NAMES]
        records.append(("run table", "", [named.name_of(v) for v in vals]))
        return named("me.run_table")

    me._run_table = run_table
    me._collapsed = lambda launchers, rows, state, call: named(
        "hidden", 1, rows, hidden, dtype=torch.bfloat16
    )
    me.compressor = me.engram = me.draft_ctx = me.lm_head = None
    if not plan.check:
        me.compressor = _compressor(m, plan, named)
        me.engram = _engram(m, plan, blocks, named)
        me.draft_ctx = _draft_ctx(m, plan, named, config)
    me.plan = me._with_optional_keys(plan)
    me.model = SimpleNamespace(
        topology=specs, layers=blocks, config=config,
        embed=lambda ids: named("embedding", rows, hidden, dtype=torch.bfloat16),
        begin_forward=lambda *a: None, end_forward=lambda *a: None,
        global_rope=_rope(named, "global_rope"),
        window_rope=_rope(named, "window_rope"),
    )  # fmt: skip
    cache, step = _cache(m, deploy, named, rows), _step(named, rows, plan)
    width, bf = m.engram.eg.WIDTH, torch.bfloat16
    metadata = SimpleNamespace(
        cache=cache, step=step, image_mask=None,
        engram_embeddings={
            lid: named(f"engram.emb[{lid}]", rows, width, dtype=bf)
            for lid in config.engram_layer_ids
        },
    )  # fmt: skip
    context = SimpleNamespace(attn_metadata=metadata)
    patch.setattr(m.runner, "get_forward_context", lambda: context)
    me.forward(named("input_ids", rows, dtype=torch.int64), step.positions)
    positions = named("positions", rows, dtype=torch.int64)
    me.write_context([t[:rows] for t in taps], positions, cache, step)


def _compressor(m, plan, named):
    """The compressing layers bound for the launch at ``plan``'s epsilons."""
    eps = dict(plan.compress_eps)
    layers = {
        shape.layer_id: m.comp.CompressWeights(
            ratio=shape.compress_ratio, wkv=named(f"L{shape.layer_id}.c.wkv"),
            ape=named(f"L{shape.layer_id}.c.ape"),
            norm_w=named(f"L{shape.layer_id}.c.norm"),
            wk=named(f"L{shape.layer_id}.c.wk"),
            k_norm_w=named(f"L{shape.layer_id}.c.k_norm"),
            eps=eps[shape.compress_ratio][0], k_eps=eps[shape.compress_ratio][1],
        )
        for shape in plan.layers
        if shape.compress_ratio
    }  # fmt: skip
    if not layers:
        return None
    comp = m.comp.MonoCompressor(layers, plan.max_rows, plan.kv_fp8,
                                 plan.table_cols, "cpu")  # fmt: skip
    for name in ("latent", "keys", "tl"):
        named.hold(f"compressor.{name}", getattr(comp, name))
    return comp


def _engram(m, plan, blocks, named):
    if plan.engram_eps is None:
        return None
    served = {b.attn.spec.layer_id: b for b in blocks if b.engram is not None}
    engram = m.engram.MonoEngram(served, plan.engram_eps, plan.tp, plan.max_rows, "cpu")
    named.hold("engram.out", engram.out)
    return engram


def _draft_ctx(m, plan, named, config):
    """The DSpark draft's context write bound for the launch."""
    if plan.draft_ctx_eps is None:
        return None
    mnorm_eps, kv_eps = plan.draft_ctx_eps
    first = config.num_hidden_layers
    layers = [
        SimpleNamespace(
            spec=SimpleNamespace(layer_id=first + k),
            kv_norm=SimpleNamespace(weight=named(f"D{k}.kv_norm"), eps=kv_eps),
            wkv_shard=SimpleNamespace(weight=named(f"D{k}.wkv"),
                                      weight_scale=named(f"D{k}.wkv_scale")),
        )
        for k in range(config.num_nextn_predict_layers)
    ]  # fmt: skip
    stage0 = SimpleNamespace(
        main_proj=SimpleNamespace(weight=named("D.main_proj"),
                                  weight_scale=named("D.main_proj_scale")),
        main_norm=SimpleNamespace(weight=named("D.main_norm"), eps=mnorm_eps),
    )  # fmt: skip
    draft = SimpleNamespace(
        mtp=[stage0], context_layers=layers, rope=_rope(named, "draft_rope")
    )
    return m.ctx.MonoDraftContext(draft, plan.tp, plan.max_rows, "cpu")


def _draft(m, case, named, records, patch):
    """The DSpark draft's backbone at ``case``'s deployment, one block a
    request of the target's width."""
    deploy, (_, rows) = _deploy(m, case), DEPLOYS[case]
    config = m.config
    plan = m.bp.of_draft_config(config, deploy).with_scratch_placed()
    width = plan.block_rows
    requests = max(1, rows // width)
    specs = m.bp.build_attention_topology(config)[config.num_hidden_layers :]
    blocks = _blocks(m, named, specs)
    me = _runner(m, m.draft_runner.DraftMonoRunner, plan, named, config)
    me.width, me.heads = width, None
    me.aux, me.selecting = m.AuxTaps((), ()), []
    me.layers = [named.lazy(f"D{spec.layer_id}") for spec in specs]
    me.positions = named("draft.positions", plan.max_rows, dtype=torch.int64)
    me.compressor = me.engram = me.draft_ctx = me.lm_head = None
    me.plan = me._with_optional_keys(plan)
    hidden, hc = config.hidden_size, config.hc_mult
    me.model = SimpleNamespace(
        mtp=blocks, config=config, rope=_rope(named, "draft_rope"),
        embed=lambda ids: named("draft.anchor_embedding"),
        _noise_embedding=lambda: named("draft.noise_embedding"),
    )  # fmt: skip
    state = (
        named("draft.residual", requests, width, hc, hidden, dtype=torch.bfloat16),
        named("draft.pre_mix", requests, width, hc, dtype=torch.float32),
    )
    patch.setattr(m.draft_runner, "build_block_state", lambda *a: state)
    cache = _cache(m, deploy, named, requests * width)
    metadata = SimpleNamespace(cache=cache, state_slot_out=named("draft.slots"))
    context = SimpleNamespace(attn_metadata=metadata)
    patch.setattr(m.draft_runner, "get_forward_context", lambda: context)
    anchors = named("draft.anchor_ids", requests, dtype=torch.int32)
    me.backbone(anchors, named("draft.anchor_positions"), named("draft.scheduled"))


def _packed(monkeypatch):
    """Every launch of each deployment's target step, its context write and
    its draft's backbone, by deployment: (the module that launched it, its
    launcher, the ints it packed, each named by the stand-in it addresses)."""
    m = _mods()
    out = {}
    for case in DEPLOYS:
        named, records = _Named(), []
        with monkeypatch.context() as patch:
            _patched(m, patch, named, records)
            _target(m, case, named, records, patch)
            _draft(m, case, named, records, patch)
        out[case] = records
    return out


def _digest(records) -> str:
    """The launches' launchers and ints, in order: not the module that made
    each."""
    packed = [[launcher, ints] for _, launcher, ints in records]
    return hashlib.sha256(json.dumps(packed).encode()).hexdigest()


def test_every_caller_packs_what_it_packed_before_the_launchers(
    request, tmp_path, monkeypatch
):
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    packed = _packed(monkeypatch)

    got = {case: _digest(records) for case, records in packed.items()}
    # on a mismatch, each deployment's digest, then its launches
    assert got == PACKED, json.dumps([got, packed])[:20000]


def test_the_callers_launch_through_the_launchers(request, tmp_path, monkeypatch):
    """Before the launchers, `_front`, `_layer` and `_layer_post` launched
    their builds themselves, and the side launches from their own modules,
    each taking the step, the cache or the RoPE."""
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    packed = _packed(monkeypatch)

    kinds = {}
    for module, launcher, _ in (r for records in packed.values() for r in records):
        kind = launcher.split(":")[0]
        kinds.setdefault(kind, set()).add(module)
    lifted = {kind: kinds.get(kind) for kind in LIFTED}
    assert lifted == {kind: {LAUNCH} for kind in LIFTED}, kinds


def test_each_launcher_dispatches_no_operator_and_launches_once(
    request, tmp_path, monkeypatch
):
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    from atom.models.deepseek_v41.mono import launch
    from atom.models.deepseek_v41.mono.kernels import (
        attn_pre,
        compress,
        draft_ctx,
        engram,
        layer,
        layer_post,
    )
    from atom.mono.runtime import kernels

    abis = {
        "launch_k1": attn_pre.ABI, "launch_layer": layer.ABI,
        "launch_k2": layer_post.ABI, "launch_draft_ctx": draft_ctx.ABI,
        "launch_compress": compress.ABI, "launch_engram": engram.ABI,
    }  # fmt: skip
    launched = []
    monkeypatch.setattr(
        launch, "_run_compiled", lambda launcher, *a: launched.append((launcher, a))
    )
    monkeypatch.setattr(kernels, "launcher", lambda key: ("launcher", key))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: STREAM)

    class Dispatched(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(str(func))
            return func(*args, **(kwargs or {}))

    for name, abi in abis.items():
        # every other argument a tensor, the rest ints
        args = {n: torch.zeros(2) if k % 2 else k for k, n in enumerate(abi.names)}
        launched.clear()
        with Dispatched() as mode:
            getattr(launch, name)(f"{name} key", **args)
        want = [v.data_ptr() if k % 2 else v for k, v in enumerate(args.values())]
        assert mode.ops == [], (name, mode.ops)
        assert launched == [(("launcher", f"{name} key"), (*want, STREAM))], name


# -- compass trace ops of P's DEPA2 mono decode --------------------------------

#: Each width P's mono plan serves at DEPA2: its capture sizes up to the
#: plan's widest step (`config.MAX_ROWS`); a wider one runs the original path.
WIDTHS = (1, 2, 4, 8, 16, 24, 32, 40, 48)
#: A width whose builds the build gate refused, as the deployment's gate does:
#: its steps take the original path.
GATED = re.compile(r"V4\.1 mono: build gate: .*: step (\d+) takes the original path")


def _traced(tmp_path_factory, widths):
    """P's DEPA2 decode traced at every one of `widths` with mono on: `widths`,
    each published graph's mono leaves by (its shape, its part: the target's,
    the draft's, the draft's KV), and the run."""
    root = tmp_path_factory.mktemp("depa2")
    flags = " ".join(f"--width {w}" for w in widths)
    done = _trace(root, 2, f"{flags} -- {P_ARGS}")
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    store, rank = ArtifactStore(str(root / "store")), Topology().ranks()[0]
    leaves = {}
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        part = graph["structure"].rsplit(" decode eager", 1)[1].strip()
        ops = (op["op"] for op in _ops(graph["region"]))
        leaves[graph["shape"], part] = {op for op in ops if op.startswith(MONO)}
    return widths, leaves, done


# Each half of WIDTHS has its own fixture and test: the CPU gate keeps the tests
# of one fixture in one process, and all the widths take as long as a whole one.
@pytest.fixture(scope="module")
def narrow_traced(tmp_path_factory):
    return _traced(tmp_path_factory, WIDTHS[:5])


@pytest.fixture(scope="module")
def wide_traced(tmp_path_factory):
    return _traced(tmp_path_factory, WIDTHS[5:])


def _publishes_at_every_width_its_plan_serves(traced):
    """Before the launchers, the first width stopped at
    `V41MonoDecodeRunner._layer`, which no contract holds: it takes the step,
    the cache and the RoPE."""
    widths, leaves, done = traced
    log = done.stdout + done.stderr

    assert "V4.1 mono decode on" in log, log[-4000:]
    assert done.returncode == 0, done.stderr[-4000:]
    shapes = {f"decode B={w} V=0" for w in widths}
    assert {shape for shape, _ in leaves} == shapes, sorted(leaves)
    gated = {f"decode B={w} V=0" for w in GATED.findall(log)}
    served = shapes - gated
    layers = {f"{LAUNCH}:{name}" for name in ("launch_k1", "launch_layer", "launch_k2")}
    for (shape, part), mono in leaves.items():
        assert not {op for op in mono if ".runner:" in op}, (shape, part, mono)
        if part == "":  # the target's step
            assert bool(mono & layers) == (shape in served), (shape, mono)
        if part == "draft kv":
            launched = mono == {f"{LAUNCH}:launch_draft_ctx"}
            assert launched == (shape in served), (shape, mono)
    assert served, gated


def test_p_s_depa2_mono_decode_publishes_at_every_narrow_width(narrow_traced):
    _publishes_at_every_width_its_plan_serves(narrow_traced)


def test_p_s_depa2_mono_decode_publishes_at_every_wide_width(wide_traced):
    _publishes_at_every_width_its_plan_serves(wide_traced)
