# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A forward's FlyDSL first compiles: the ``flydsl_signature`` key of a host entry's `step_labels.STALLS` (#3720).

aiter builds a FlyDSL kernel the first time a process meets its compile-time configuration and keeps what it built in
that process's memory only (`kernels_common.run_cached`'s `_compiled_cache`, `tensor_shim._run_compiled`'s compiled
callable): each pipeline stage process builds its own, a server start empties the set, and the same forwards stall on
every start. Which configuration a forward selects is aiter's own decision, a function of the forward's shape and the
device alone, with no benchmark: this module asks aiter, on any host, with the device's readings stated
(`Selector`: the arch and its CU count). A host without the device answers as the device would: aiter's tuned-CSV
lookup takes the arch and CU count as arguments, its `getPaddedM` is called through its own library, and the
places that read the device, the gfx950 GEMM's LDS check (`get_rocm_arch`) and the index scorer's CU count
(`_cu_count`), read the stated values while a lookup runs (`_stated`), and only then.

The families of `FAMILIES`, MiniMax-M3's on MI355X, as a running P's in-process stack samples show them compiling
(P PP4 x TP1, eager): every forward the replay below names compiles in every stage process, and none it does not
name does.

- ``a16w16``: the MoE router GEMM (`ReplicatedLinear` hidden -> experts, bf16 in and out, no bias), the only
  ``torch.ops.aiter.gemm_a16w16`` in P's graphs, at M = the forward's tokens. aiter's tuned-CSV lookup
  (`tuned_gemm.get_GEMM_A16W16_config`: the row at M, else at M padded by `getPaddedM` at granularity 0, then 1, over
  the bf16 CSV merged from ``configs/`` and ``configs/model_configs/``, the merge a P whose env leaves
  ``AITER_CONFIG_GEMM_BF16`` unset reads) names a kernel. A FlyDSL row's compile key is its
  `GemmA16W16Gfx950Param.__cache_signature__()`: tile, stages, waves, split-K or not, dtypes and layout, not M, N, K
  or split-K's count, so two rows of one tile share a build. Any other row (skinny, asm, hipBLASLt) builds nothing.
- ``index_score_prefill``: the NVFP4 index scorer (`score_prefill_flydsl_nvfp4`, ``k_round`` e4m3), whose launcher is
  built once per geometry (`_get`): `geometry(max_query_len, rows, index heads, ceil(max_seq_len / page), xwide=True)`
  and the score plane's ``contig_k`` (the plane is packed, so its block axis is aligned when ``max_block`` is a
  multiple of the geometry's ``pages_per_wave``), named by `kernel_name`.

ATOM's start-up warmup (`ModelRunner._warmup_model`), which a simulated runner skips, runs the router GEMM at its
token count (`Selector.warm_tokens`) before any request, and no index scorer (it runs before the KV cache exists):
`warmed` is the set a server's first forward finds built. A simulated point that a record ran after other points (its
pre-warm, earlier graded points) found more built: a seed file (`SEED_ENV`, `seed`) states what those points' forwards
built, by this selection over the record's own forwards before the point's first send, and a run starts from it.
Other FlyDSL families (the sparse attention prefill's tiles,
the MXFP4 MoE's stage kernels at 512 tokens and up, the per-row top-k) also compile at first use, mostly in a point's
pre-warm; they are not named here, so a run does not charge them.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import importlib.util
import json
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

#: The families `signatures` names, in a host entry's per-family ``first_s`` order.
FAMILIES = ("a16w16", "index_score_prefill")
#: The variable the real prefill's environment leaves unset, so that aiter merges its per-model bf16 GEMM tables; a
#: process that sets it reads another table, which `Selector.check` refuses.
BF16_CONFIG_ENV = "AITER_CONFIG_GEMM_BF16"
#: The variable naming a seed file (`seed`): the builds a simulated P's processes start with, besides `warmed`.
SEED_ENV = "COMPASS_FIRST_COMPILE_SEED"
#: A seed file's format.
SEED_VERSION = 1
#: The CU count of each stated device arch, from its datasheet (MI355X: 256 compute units), which aiter's tuned rows
#: for it name (``gfx950,256,...``).
DATASHEET_CUS = {"gfx950": 256}


@dataclasses.dataclass(frozen=True)
class Selector:
    """What `signatures` asks aiter under: the device arch and CU count (`DATASHEET_CUS`), aiter's revision as
    ``git describe`` names it, the router GEMM's ``(experts, hidden)``, the index scorer's heads and page, and the
    warmup's router-GEMM token count."""

    gfx: str
    cu_num: int
    aiter: str
    router: tuple[int, int]
    index_heads: int
    index_page: int
    warm_tokens: int

    def as_entry(self) -> dict:
        """The selector as a host entry's ``selector``."""
        return {**dataclasses.asdict(self), "router": list(self.router)}

    @classmethod
    def of_entry(cls, value: dict) -> "Selector":
        """A host entry's ``selector``; anything but exactly its fields refuses."""
        names = {f.name for f in dataclasses.fields(cls)}
        if not isinstance(value, dict) or set(value) != names:
            raise ValueError(f"a flydsl_signature selector states exactly {sorted(names)}, got {value!r}")
        return cls(**{**value, "router": tuple(value["router"])})

    def check(self) -> None:
        """Refuse this process when aiter would not answer as the recorded P did: another aiter revision, or a bf16
        tuned table named by `BF16_CONFIG_ENV`."""
        if os.environ.get(BF16_CONFIG_ENV):
            raise ValueError(
                f"{BF16_CONFIG_ENV} is set, so aiter reads another bf16 GEMM table than the one the recorded P read "
                "(its env leaves it unset, merging the per-model tables); unset it to price first compiles"
            )
        if (got := aiter_revision()) != self.aiter:
            raise ValueError(
                f"the host entry's first compiles were selected by aiter {self.aiter}, and this process imports aiter "
                f"{got}, whose tables or kernels may select others; refit them under this aiter"
            )


#: ATOM's start-up warmup line in a record's server.log (`ModelRunner._warmup_model`, warmup_max_tokens under
#: max_model_len): its sequences and their length.
_WARMUP_RE = re.compile(r"Using (\d+) seq\(s\) with length (\d+) for warmup")


def of_records(records: Iterable) -> Selector:
    """The selector the P records `records` (record directories) ran under, the same for each: the arch their
    run.json names and its `DATASHEET_CUS`, this process's aiter (refused unless the records name its commit), the
    model's router GEMM ``(num_local_experts, hidden_size)`` and its index heads per TP rank and page
    (``sparse_attention_config``) from the model's config.json, and the warmup's tokens from the server.log line
    ATOM writes. A record whose model has no NVFP4 index cache (``--index-cache-dtype nvfp4``) refuses."""
    got = {}  # the selectors, in the records' order
    revision = aiter_revision()
    for record in records:
        record = Path(record)
        run = json.loads((record / "run.json").read_text())
        argv = run["argv"]
        arch = sorted({d["arch"] for d in run["device"]})
        stack = run.get("stack", {}).get("aiter", "")
        if len(arch) != 1 or (gfx := arch[0]) not in DATASHEET_CUS:
            raise ValueError(f"{record}: devices {run['device']!r}, none with a stated CU count ({DATASHEET_CUS})")
        if not stack or f"g{stack}" not in revision:
            raise ValueError(f"{record}: its server ran aiter {stack!r}, and this process imports aiter {revision}")
        if "--index-cache-dtype" not in argv or argv[argv.index("--index-cache-dtype") + 1] != "nvfp4":
            raise ValueError(f"{record}: no NVFP4 index cache, whose scorer the index family names")
        model = json.loads((Path(argv[argv.index("--model") + 1]) / "config.json").read_text())
        text = model.get("text_config", model)
        sparse = text["sparse_attention_config"]
        tp = run["host_key"]["engine"]["tensor_parallel_size"]
        log = (record / "server.log").read_text(errors="replace")
        if (warm := _WARMUP_RE.search(log)) is None:
            raise ValueError(f"{record}/server.log states no warmup batch ({_WARMUP_RE.pattern})")
        got.setdefault(
            Selector(
                gfx,
                DATASHEET_CUS[gfx],
                revision,
                (int(text["num_local_experts"]), int(text["hidden_size"])),
                int(sparse["sparse_num_index_heads"]) // int(tp),
                int(sparse["sparse_block_size"]),
                int(warm.group(1)) * int(warm.group(2)),
            ),
            record,
        )
    if len(got) != 1:
        raise ValueError(f"the records ran under {len(got)} selectors, not one: {[str(s) for s in got]}")
    return next(iter(got))


def aiter_revision() -> str:
    """aiter's revision as a fit's provenance names it: ``git describe --tags --always --dirty`` in the directory aiter
    imports from (`artifacts.provenance.git_described_root` at `module_root("aiter")`, which this package may not
    import: `test_backend_interface`). Only the top-level module is resolved, which executes none of aiter."""
    try:
        found = importlib.util.find_spec("aiter")
    except (ImportError, ValueError):
        found = None
    if found is None or not found.origin:
        raise ValueError("aiter resolves to no file on this interpreter's path, so its revision is unknown")
    done = subprocess.run(
        ["git", "-C", os.path.dirname(found.origin), "describe", "--tags", "--always", "--dirty"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if done.returncode or not (version := done.stdout.strip()):
        raise ValueError(f"`git describe` could not name aiter's checkout: {done.stderr.strip() or 'no output'}")
    return version


@functools.lru_cache(maxsize=1)
def _padded_m():
    """aiter's own `getPaddedM`, called through its library (`module_gemm_common`), which its torch-guarded wrapper
    reaches only after allocating a tensor on a device to choose a dispatch device."""
    import aiter.tuned_gemm as tg

    lib = ctypes.CDLL(os.path.join(os.path.dirname(tg.__file__), "jit", "module_gemm_common.so"))
    fn = lib.getPaddedM
    fn.restype, fn.argtypes = ctypes.c_int, [ctypes.c_int] * 4
    return lambda m, n, k, gl: int(fn(m, n, k, gl))


@contextlib.contextmanager
def _stated(selector: Selector):
    """aiter's device reads answered from `selector` while the block runs, then restored."""
    import aiter.tuned_gemm as tg
    from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as g950
    from aiter.ops.flydsl.kernels import minimax_m3_index_score_prefill as isp

    saved = [(tg, "get_padded_m"), (g950, "get_rocm_arch"), (isp, "_cu_count")]
    # aiter from ROCm/aiter PR 9564 on asks its asm module whether its kernel table holds an asm row's kernel
    # on the running arch, through a tensor on a device. A deployment's aiter is built for its own arch, where
    # the tuned table's asm rows were tuned: they are held.
    held = hasattr(tg, "gemm_a16w16_asm_has_kernel")
    if held:
        saved.append((tg, "gemm_a16w16_asm_has_kernel"))
    before = [getattr(m, n) for m, n in saved]
    tg.get_padded_m = _padded_m()
    g950.get_rocm_arch = lambda: selector.gfx
    isp._cu_count = lambda device=None: selector.cu_num
    if held:
        tg.gemm_a16w16_asm_has_kernel = lambda n, bpreshuffle, add_bias: 1
    try:
        yield tg, g950, isp
    finally:
        for (m, n), v in zip(saved, before):
            setattr(m, n, v)


@functools.lru_cache(maxsize=None)
def router_signature(selector: Selector, m: int) -> str | None:
    """The router GEMM's compile key at `m` tokens, or None where aiter picks no FlyDSL kernel."""
    from aiter.ops.flydsl.gemm_kernels import get_flydsl_hgemm_kernel_params

    n, k = selector.router
    bf16 = "torch.bfloat16"
    with _stated(selector) as (tg, g950, _):
        config = tg.get_GEMM_A16W16_config(m, n, k, False, bf16, bf16, False, False, selector.gfx, selector.cu_num)
        if config.get("libtype") != "flydsl":
            return None
        p = get_flydsl_hgemm_kernel_params(config["kernelName"])
        if p["policy"] not in ("ft", "ht", "hti"):
            # Another FlyDSL dispatcher (skinny, band, TDM), each built per name.
            return f"{p['policy']}:{config['kernelName']}"
        # `gemm_kernels.flydsl_hgemm`'s user_kwargs over `gemm_a16w16_gfx950.gemm_a16w16`'s defaults, NT layout.
        kwargs = {
            "block_m": 256, "block_n": 256, "block_k": 64, "stages": 2, "split_k": 1, "m_waves": 2, "n_waves": 4,
            "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": True,
        }
        names = ("block_m", "block_n", "block_k", "stages", "split_k", "m_waves", "n_waves", "k_waves", "group_m",
                 "k_stagger", "b_non_temporal")
        kwargs.update({x: p[x] for x in names})
        kwargs.update(
            bpreshuffle=False,
            use_half_tile_interleaved=p["use_half_tile_interleaved"],
            a_is_transposed=False,
            b_is_transposed=True,
            in_dtype_id=g950.GEMM_A16W16_DTYPE_BF16,
            out_dtype_id=g950.GEMM_A16W16_DTYPE_BF16,
            has_bias=False,
        )
        param = g950.make_gemm_a16w16_param_and_validate(m, n, k, kwargs)
    if param is None:
        raise ValueError(
            f"aiter's tuned row {config['kernelName']} for the router GEMM at M {m} does not build on "
            f"{selector.gfx}, which the recorded P ran"
        )
    return str(param.__cache_signature__())


@functools.lru_cache(maxsize=None)
def index_signature(selector: Selector, max_query_len: int, rows: int, max_seq_len: int) -> str:
    """The NVFP4 index scorer's launcher name for a prefill of these bounds."""
    with _stated(selector) as (_, _, isp):
        max_block = -(-max_seq_len // selector.index_page)
        g = isp.geometry(max_query_len, rows, selector.index_heads, max_block, None, xwide=True)
        g = {**g, "contig_k": int(max_block % g["pages_per_wave"] == 0)}
        return isp.kernel_name(g, False, False, "e4m3")


def signatures(selector: Selector, requests: Iterable) -> tuple[tuple[str, str], ...]:
    """Every ``(family, signature)`` a forward of `requests` (`shape.RequestShape`s) builds on first meeting it;
    none for a forward with no prefill request."""
    prefill = [r for r in requests if not r.decode]
    if not prefill:
        return ()
    out = []
    if (a := router_signature(selector, sum(r.query_tokens for r in requests))) is not None:
        out.append(("a16w16", a))
    q = max(r.query_tokens for r in prefill)
    out.append(("index_score_prefill", index_signature(selector, q, len(prefill), max(r.context_tokens for r in prefill))))
    return tuple(out)


def warmed(selector: Selector) -> frozenset[tuple[str, str]]:
    """What ATOM's start-up warmup built before a server's first forward: the router GEMM at its token count."""
    a = router_signature(selector, selector.warm_tokens)
    return frozenset() if a is None else frozenset({("a16w16", a)})


def seed(selector: Selector, lines: Iterable[dict], before_ns: int) -> frozenset[tuple[str, str]]:
    """What a P stage process had built when a point starting at `before_ns` (its first send, on the record's
    clock) began: `warmed`, then every build of the record's own prefill forwards (`lines`, its first stage's step
    record, in order, no dummy runs) that entered before it."""
    from compass.cost.shape import RequestShape

    built = set(warmed(selector))
    for s in lines:
        rows = s.get("rows") or ()
        if s.get("is_dummy_run") or s["t_enter_ns"] >= before_ns or all(r[2] for r in rows):
            continue
        built.update(signatures(selector, [RequestShape(q, c, bool(d)) for q, c, d in rows]))
    return frozenset(built)


def seed_document(selector: Selector, built: Iterable, record: str, point: str, before: list[str]) -> dict:
    """A seed file's content: its format, the selector it was selected under, the record and the point it seeds,
    the points before it whose forwards built it, and the builds, sorted."""
    return {
        "version": SEED_VERSION,
        "selector": selector.as_entry(),
        "record": str(record),
        "point": point,
        "before": list(before),
        "built": sorted([list(x) for x in built]),
    }


def read_seed(path: str, selector: Selector) -> frozenset[tuple[str, str]]:
    """The builds the seed file at `path` states; refused unless it is one, selected under `selector`."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{SEED_ENV}={path}: not a readable seed file: {e}") from None
    if not isinstance(doc, dict) or doc.get("version") != SEED_VERSION or not isinstance(doc.get("built"), list):
        raise ValueError(f"{SEED_ENV}={path}: not a version {SEED_VERSION} seed file")
    if Selector.of_entry(doc.get("selector")) != selector:
        raise ValueError(
            f"{SEED_ENV}={path}: selected under {doc.get('selector')}, and the host entry's first compiles under "
            f"{selector.as_entry()}; build the seed under the entry's selector"
        )
    out = set()
    for x in doc["built"]:
        if not (isinstance(x, list) and len(x) == 2 and x[0] in FAMILIES and isinstance(x[1], str)):
            raise ValueError(f"{SEED_ENV}={path}: {x!r} is not a (family, signature) of {FAMILIES}")
        out.add((x[0], x[1]))
    return frozenset(out)


def main(argv=None) -> int:
    """``python -m atom.compass.backends.flydsl_signature seed RUN_DIR POINT --out FILE``: the seed of the record
    run RUN_DIR (its real P's log under RUN_DIR/real/prefill and
    RUN_DIR/<point>/artifacts/profile_export_raw.jsonl.gz) for its point POINT, from every point that sent before it."""
    import argparse
    import gzip

    from compass.cost.json_file import read_jsonl

    ap = argparse.ArgumentParser(prog="flydsl_signature")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("seed")
    sp.add_argument("run_dir")
    sp.add_argument("point")
    sp.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    first = {}
    for d in sorted(run.iterdir()):
        f = d / "artifacts" / "profile_export_raw.jsonl.gz"
        if not f.is_file():
            continue
        with gzip.open(f, "rt") as fh:
            sends = [x["start_perf_ns"] for x in map(json.loads, fh) if x.get("start_perf_ns")]
        if sends:
            first[d.name] = min(sends)
    if a.point not in first:
        raise SystemExit(f"{run}: no point {a.point} with sends (points: {sorted(first)})")
    before = sorted((p for p in first if first[p] < first[a.point]), key=first.get)
    record = run / "real" / "prefill"
    selector = of_records([record])
    lines = read_jsonl(record / "steps" / "dp0.jsonl")
    built = seed(selector, lines, first[a.point])
    doc = seed_document(selector, built, str(record), a.point, before)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    extra = len(built - warmed(selector))
    print(f"seed {a.out}: {len(built)} builds ({extra} past the warmup) before {a.point}, from {before}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
