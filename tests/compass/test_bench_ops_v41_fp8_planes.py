# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's FP8 KV planes as ATOM passes them raw, uint8, under
`compass measure ops`.

Under `--kv_cache_dtype fp8` the paged cache splits each ratio's pool and each
layer's window ring into a data and a scale plane, flat uint8 sources
(`PagedAttentionCache.main_view`, `ring_view`). Its FP8 attention reads them
typed (`fp8_attention._split`), which `measure ops` held since #4120; the
launches that copy, write and compress into them, and the views that type
them, take them raw: the prefill's window staging and window write and a
decode's RoPE take the ring's, the compressor the ratio's pool paged
(`compressed_rows`). `measure ops` holds those beside the typed planes and
binds the launches' slots by name (`ops.V41_NAMES`); the staging and the window
write, which take no activation, read a ring a request and write a row a
token. Rehearsed off the card (`v41_ops_rehearsal.py`) at gfx950 and gfx1250,
each leaf of a prefill and a decode reaches its launch, but the cursors' copy
to the host, which `measure ops` refuses by name. At gfx942 a decode attends
through ATOM's own operator, which takes both planes raw.
"""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from test_bench_ops import _Runner
from test_bench_ops_v41_rehearsal import HARNESS, unexplained
from test_capture_mi455_cells import TREE
from test_capture_packed_window import _geometry, _same
from test_capture_v41_flash import RATIOS, traced
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from compass.engines.atom.bench import ops
from compass.engines.atom.capture import driverless
from compass.engines.atom.capture.forward import V41_TRITON_ATTENTION

ARCHES = ["gfx950", "gfx1250"]
ATOM = "--kv_cache_dtype fp8"
#: The shapes rehearsed, each with the point `measure ops` takes it at.
SHAPES = {"prefill": "--prefill 512 1", "decode": "--width 16 --context 2048"}
#: gfx950's decode runs V4.1's mono decode unless it is switched off, whose
#: trace refuses by design at any KV dtype (#2560: `PeerEmbedding` has no
#: contract), so its decode is traced and rehearsed on the path every other
#: arch takes.
ENV = {
    "gfx950": {"ATOM_MONO_ENABLE": "0"},
    "gfx1250": {},
    "gfx942": {"ATOM_USE_TRITON_MOE": "1", "ATOM_USE_TRITON_GEMM": "1"},
}
#: Each rehearsal; a gfx942 prefill does not trace.
REHEARSED = [*((a, s) for a in ARCHES for s in SHAPES), ("gfx942", "decode")]
PLANES = "atom.model_ops.attentions.deepseek_v41.planes"
STAGE, WRITE = f"{PLANES}:_launch_stage_window", f"{PLANES}:_launch_write_planes"
ROPE = "atom.model_ops.deepseek_v41.rope_window:_launch_rope_window"
#: gfx950's decode RoPE since upstream PR 2903: in its query's RMSNorm's
#: launch, beside its fused attention.
NORM_ROPE = "atom.model_ops.deepseek_v41.rope_window:_launch_norm_rope_window"
ROPES = {"gfx950": NORM_ROPE, "gfx1250": ROPE}
FUSED = "atom.model_ops.v4_kernels.fused_compress:_launch_fused_compress"
RING = "attn_metadata_builder.cache.ring_view"
ROWS = "attn_metadata_builder.cache.compressed_rows"
#: Each launch that takes a raw plane, by its data and scale slots and the
#: buffer that binds them: the ring, or its ratio's pool paged.
RAW = {
    STAGE: (("data", "scale"), RING),
    WRITE: (("data", "scale"), RING),
    ROPE: (("pool.0", "pool.1"), RING),
    NORM_ROPE: (("pool.0", "pool.1"), RING),
    FUSED: (("kv_cache", "cache_scale"), ROWS + ".{ratio}"),
}
#: Each arch's FP8 attention: gfx950's fused with its query's RoPE and quant
#: and its output's cast (upstream PR 2903), gfx1250's not.
ATTENTIONS = {
    "gfx950": "aiter._fused_norm_rope_attn_rope_cast_fwd.default",
    "gfx1250": "aiter.mla_sparse_prefill_v41.default",
}
#: The cache's planes and the tables it fills each ratio's row pointers into.
PLANES_OF = "attn_metadata_builder.cache.planes"
#: Where each arch's FP8 attention takes its pool's scales: typed, or raw,
#: uint8, as gfx950's fused one takes them from ROCm/aiter PR 9115 on.
SCALES_OF = {"gfx950": "attn_metadata_builder.cache.main_view", "gfx1250": PLANES_OF}
TABLES = "attn_metadata_builder.cache.indptr_buffers"


#: The test again in a process that declares gfx950 before aiter loads, as
#: Compass's runs declare theirs (`on_arch`): upstream's blockscale
#: quantization reads aiter's fp8 dtype at import, uint8 with no device.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx950", "-m", "pytest")


def _own_process(request):
    """Run the calling test again in a process of its own, with an arch
    declared there: V4.1's cache imports aiter, which needs one, once per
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
    assert done.returncode == 0, done.stdout[-4000:]
    return True


def _spec(t, rows=None) -> dict:
    """`t` as a graph states a KV argument, `rows` along its first dim."""
    shape = [rows or t.shape[0], *t.shape[1:]]
    return {
        "shape": shape,
        "dtype": str(t.dtype),
        "stride": [*t.stride()],
        "role": "kv",
    }


def test_the_fp8_cache_s_raw_planes_are_held_and_bind_the_launches_by_name(
    request, tmp_path
):
    """Before, no buffer held the raw planes: the staging's `data` found only
    a typed plane of its layout and refused, and the compressor's paged
    `kv_cache` found none."""
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache

    geometry = _geometry()
    cache = PagedAttentionCache(geometry, 3, 4, "cpu")
    device = torch.device("cpu")
    held = ops._bound("attn_metadata_builder.cache", cache, set(), device)
    ring = cache.ring_view(len(cache.window_sources) - 1)
    for i, plane in enumerate(ring):  # the typed ring views the same bytes
        raw, typed = held[f"{RING}.{i}"], held[f"{ops._PLANES}.ring.{i}"]
        assert raw.dtype == torch.uint8 and _same(raw, plane)
        assert (raw.data_ptr(), raw.shape) == (typed.data_ptr(), typed.shape)
    # each ratio's pool, its last owner's, as the typed planes hold it
    for ratio, owner in {r: o for o, r in geometry.owners}.items():
        paged = cache.compressed_rows(owner, ratio)[:2]
        for i, (rows, whole) in enumerate(zip(paged, cache.main_view(owner))):
            assert _same(held[f"{ROWS}.{ratio}.{i}"], rows)
            assert _same(
                held[f"attn_metadata_builder.cache.main_view.{ratio}.{i}"], whole
            )

    # each launch's slots as a capture of 2 pages states them, ATOM's pool 3
    known = {
        ("rows_per_page", geometry.rows_per_page(r)): r for _, r in geometry.owners
    }
    ratio = geometry.owners[-1][1]
    paged = cache.compressed_rows(geometry.owners[-1][0], ratio)[:2]
    planes = dict(zip(("data", "scale"), map(_spec, ring)))
    launches = {
        STAGE: planes | {"ring": geometry.ring_slots},
        WRITE: planes,
        ROPE: {"pool": [*planes.values()]},
        NORM_ROPE: {"pool": [*planes.values()]},
        FUSED: {s: _spec(p, 2) for s, p in zip(("kv_cache", "cache_scale"), paged)},
    }
    launches[FUSED]["ratio"] = ratio
    for name, args in launches.items():
        op, (slots, at) = {"op": name, "args": args}, RAW[name]
        specs = dict(ops._specs(args))
        for i, slot in enumerate(slots):
            live = ops._named(op, slot, specs[slot], held, known) or held
            bound, view = ops._kv(specs[slot], slot, live)
            assert bound == f"{at.format(ratio=ratio)}.{i}", (name, slot, bound)
            assert view.data_ptr() == live[bound].data_ptr()


def test_a_ring_launch_reads_its_rings_whole_or_writes_a_row_a_token():
    """The staging, which takes no activation, copies each request's ring
    whole, whatever its rows; the window write writes a row a token of its
    pass, a ring a request at most, its values the FP8 staging's or, under
    FP4, a `[1, T, dim]` activation, whose first dim counts no row. Before,
    the raw ring was no ring to `_plan`, and a ring's reach came from a first
    activation."""
    held = {f"{RING}.{i}": torch.empty(8, 1) for i in (0, 1)}
    state = ops._state(_Runner(), held)
    assert state == dict.fromkeys(held, True)  # rings, as the typed one is

    ring, dim, requests = 128, 512, 2
    stub = ops.Stub(_Runner(), 1000)
    stub.ring, stub.state = ring, state
    for i, slot in enumerate(("data", "scale")):
        stub.kv["leaf", slot] = f"{RING}.{i}", None

    def t(role, *shape, dtype="torch.int32"):
        stride = [*torch.empty(shape).stride()]
        return {"shape": [*shape], "stride": stride, "role": role, "dtype": dtype}

    # the ring planes of 4 state slots, 2 requests' of which a point holds
    widths = ("data", dim), ("scale", dim // 32)
    planes = {s: t("kv", 4 * ring, w, dtype="torch.uint8") for s, w in widths}
    entry = dim + dim // 32
    for tokens, written in ((96, 96), (512, requests * ring)):
        stage = planes | {"slots": t("metadata", 2), "cu_seqlens_q": t("metadata", 3)}
        stage |= {"output": t("metadata", requests * ring + tokens, dim)}
        stage |= {"ring": ring, "dim": dim}
        write = planes | {"positions": t("metadata", tokens), "dim": dim}
        write |= {"window": {"object": "WindowParams", "state": []}}
        typed = ("values", dim, "float8_e4m3fn"), (
            "scales",
            dim // 32,
            "float8_e8m0fnu",
        )
        fp4 = write | {
            s: t("activation", 1, tokens, w, dtype=f"torch.{d}") for s, w, d in typed
        }
        for name, args, rows in (
            (STAGE, stage, requests * ring),
            (WRITE, write, written),
            (WRITE, fp4, written),
        ):
            op = {"op": name, "args": args}
            plan = stub._plan(op, [{}], {}, 4, requests, tokens, "leaf")
            assert plan[3] == [0, rows * entry], (name, tokens)


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory, model_dir):  # noqa: F811
    """Each of `REHEARSED` traced and `measure ops` rehearsed off the card on
    it, at once: by arch and shape, its record of each leaf
    (`v41_ops_rehearsal.py`)."""
    prelude = {
        arch: "".join(f"import os; os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
        for arch, env in ENV.items()
    }
    shapes = {a: {s: SHAPES[s] for b, s in REHEARSED if a == b} for a in ENV}
    keys = [
        (" ".join(p.split(" --context")[0] for p in points.values()) + f" -- {ATOM}",)
        + (arch, prelude[arch])
        for arch, points in shapes.items()
    ]
    jobs = {}
    for arch, (done, root) in zip(shapes, traced(tmp_path_factory, *keys)):
        assert done.returncode == 0, done.stderr[-4000:]
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(model_dir / name, root / "model" / name)
        atom = ["--model", root / "model", "-tp", "4", "--enforce-eager"]
        atom += ["--level", "0", *ATOM.split()]
        for shape, point in shapes[arch].items():
            out = root / f"{shape}.json"
            argv = [HARNESS, out, "--arch", arch, *point.split(), "--llc-mib", "512"]
            jobs[arch, shape] = out, argv + ["--store", root / "store", "--", *atom]

    def run(arch, out, argv):
        done = subprocess.run(
            [sys.executable, *map(str, argv)],
            check=False,
            capture_output=True,
            text=True,
            timeout=1800,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE), **ENV[arch]},
        )
        assert done.returncode == 0, done.stderr[-4000:]
        return json.loads(out.read_text())

    with ThreadPoolExecutor(len(jobs)) as pool:
        got = pool.map(lambda k: run(k[0], *jobs[k]), jobs)
        return dict(zip(jobs, got))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("arch", ARCHES)
def test_every_leaf_on_a_raw_plane_reaches_its_launch(arch, shape, rehearsed):
    """Before, 16 of a prefill's 17 refused leaves and 15 of a decode's 16
    refused on a raw plane: the staging, the window write, the decode's RoPE,
    the compressor and the views that type the planes. Now only Engram's
    hashing and the views of its preparer's buffers refuse (`unexplained`), and
    each launch's raw slots bind the ring, or the ratio's pool paged, by
    name: gfx950's decode RoPE too, in its query's RMSNorm's launch, which
    held the step and refused every arch's trace before it passed its
    launcher the step's fields."""
    records = rehearsed[arch, shape]
    refused = [r for r in records if r["verdict"] != "reaches launch"]
    assert refused and not unexplained(refused), unexplained(refused)

    checked = set()
    for r in records:
        if r["op"] not in RAW:
            continue
        slots, at = RAW[r["op"]]
        args = json.loads(r["leaf"])["args"]
        if not all(
            dict(ops._specs(args)).get(s, {}).get("role") == "kv" for s in slots
        ):
            continue  # a RoPE of a prefill, which writes the staging
        at = at.format(ratio=args.get("ratio"))
        assert [r["bound"][s] for s in slots] == [f"{at}.0", f"{at}.1"], r
        checked.add(r["op"])
    decode = {FUSED, ROPES[arch]}
    assert checked == (decode if shape == "decode" else {FUSED, STAGE, WRITE})


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("arch", ARCHES)
def test_each_layer_s_fp8_attention_binds_its_ratio_s_pool_and_row_pointers(
    arch, shape, rehearsed
):
    """Each layer's FP8 attention, gfx950's fused one included, states its
    layer's geometry and binds its ratio's pool planes and the two row
    pointer tables its index build fills by name, or, a replayed prefill's
    last layer's queries, the tables its index build gathers at them. Before,
    gfx950's fused one stated none and bound by layout alone: every layer's
    pool ratio 0's planes, and both its row pointers ratio 0's first table."""
    ratios, kinds, attention = set(), set(), ATTENTIONS[arch]
    for r in rehearsed[arch, shape]:
        if r["op"] != attention:
            continue
        leaf = json.loads(r["leaf"])
        ratio = leaf["stated"]["compress_ratio"]
        role = dict(ops._specs(leaf["args"]))["kv_indptr_prefix"]["role"]
        gathered = role == "activation"
        tables = (
            [f"attention_indices.{ratio}.{i}" for i in (1, 3)]
            if gathered
            else [f"{TABLES}.{ratio}.{i}" for i in (0, 1)]
        )
        names = {
            "unified_kv": f"{PLANES_OF}.{ratio}.0",
            "unified_kv_scale": f"{SCALES_OF[arch]}.{ratio}.1",
            **dict(zip(("kv_indptr_prefix", "kv_indptr_extend"), tables)),
        }
        assert r["verdict"] == "reaches launch", r["why"]
        assert {s: r["bound"][s] for s in names} == names, r
        ratios.add(ratio)
        kinds.add(gathered)
    assert ratios == set(RATIOS)
    assert kinds == ({False, True} if shape == "prefill" else {False})


def test_gfx942_s_own_attention_binds_its_ratio_s_planes_lists_and_row_pointers(
    rehearsed,
):
    """Before, it stated no geometry: a ratio's pool planes bound the window
    ring and both row pointers ratio 0's first table, each by size alone."""
    cache, ratios = "attn_metadata_builder.cache", set()
    for r in rehearsed["gfx942", "decode"]:
        if r["op"] != V41_TRITON_ATTENTION:
            continue
        ratio = json.loads(r["leaf"])["stated"]["compress_ratio"]
        assert r["verdict"] == "reaches launch", r["why"]
        assert r["bound"] == {
            **{f"pool.{i}": f"{cache}.main_view.{ratio}.{i}" for i in (0, 1)},
            **{f"kv.{i}": f"{RING}.{i}" for i in (0, 1)},
            "kv_indices_prefix": f"attention_indices.{ratio}.0",
            "kv_indptr_prefix": f"{TABLES}.{ratio}.0",
            "kv_indices_extend": f"attention_indices.{ratio}.2",
            "kv_indptr_extend": f"{TABLES}.{ratio}.1",
        }
        ratios.add(ratio)
    assert ratios == set(RATIOS)
