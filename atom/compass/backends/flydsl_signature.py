"""A forward's FlyDSL first compiles: the ``flydsl_signature`` key of a host entry's `step_labels.STALLS` (#3720).

aiter builds a FlyDSL kernel the first time a process meets its compile-time configuration and keeps what it built in
that process's memory only (`kernels_common.run_cached`'s `_compiled_cache`, `tensor_shim._run_compiled`'s compiled
callable): each pipeline stage process builds its own, a server start empties the set, and the same forwards stall on
every start. Which configuration a forward selects is aiter's own decision, a function of the forward's shape and the
device alone, with no benchmark: this module asks aiter, on any host, with the device's two readings stated
(`Selector`: the arch and its CU count). A host without the device answers as the device would: aiter's tuned-CSV
lookup takes the arch and CU count as arguments, its `getPaddedM` is called through its own library, and the two
places that read the device, the gfx950 GEMM's LDS check (`get_rocm_arch`) and the index scorer's CU count
(`_cu_count`), read the stated values while a lookup runs (`_stated`), and only then.

Two families, MiniMax-M3's on MI355X, as cellb_diag2's in-process stack samples show them compiling (P PP4 x TP1,
eager): every forward the replay below names compiles in every stage process, and none it does not name does.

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
`warmed` is the set a server's first forward finds built. Other FlyDSL families (the sparse attention prefill's tiles,
the MXFP4 MoE's stage kernels at 512 tokens and up, the per-row top-k) also compile at first use, mostly in a point's
pre-warm; they are not named here, so a run does not charge them.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

#: The families `signatures` names, in a host entry's per-family ``first_s`` order.
FAMILIES = ("a16w16", "index_score_prefill")
#: The variable whose value the real P's env leaves unset (the recipe's p_env.sh unsets it, so aiter merges its
#: per-model bf16 CSVs); a process that sets it reads another table, which `Selector.check` refuses.
BF16_CONFIG_ENV = "AITER_CONFIG_GEMM_BF16"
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
        """A host entry's ``selector``; anything but its seven fields refuses."""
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
    got = set()
    revision = aiter_revision()
    for record in records:
        record = Path(record)
        run = json.loads((record / "run.json").read_text())
        argv = run["argv"]
        arch = {d["arch"] for d in run["device"]}
        stack = run.get("stack", {}).get("aiter", "")
        if len(arch) != 1 or (gfx := arch.pop()) not in DATASHEET_CUS:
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
        got.add(
            Selector(
                gfx,
                DATASHEET_CUS[gfx],
                revision,
                (int(text["num_local_experts"]), int(text["hidden_size"])),
                int(sparse["sparse_num_index_heads"]) // int(tp),
                int(sparse["sparse_block_size"]),
                int(warm.group(1)) * int(warm.group(2)),
            )
        )
    if len(got) != 1:
        raise ValueError(f"the records ran under {len(got)} selectors, not one: {sorted(map(str, got))}")
    return got.pop()


def aiter_revision() -> str:
    """aiter's revision as a fit's provenance names it (`provenance.roots_for`, ``git describe``)."""
    from atom.compass.artifacts.provenance import roots_for

    return roots_for({"aiter": "aiter"})[0].revision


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
    """aiter's three device reads answered from `selector` while the block runs, then restored."""
    import aiter.tuned_gemm as tg
    from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as g950
    from aiter.ops.flydsl.kernels import minimax_m3_index_score_prefill as isp

    saved = [(tg, "get_padded_m"), (g950, "get_rocm_arch"), (isp, "_cu_count")]
    before = [getattr(m, n) for m, n in saved]
    tg.get_padded_m = _padded_m()
    g950.get_rocm_arch = lambda: selector.gfx
    isp._cu_count = lambda device=None: selector.cu_num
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
