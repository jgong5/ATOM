# SPDX-License-Identifier: MIT
"""The step grid in a run: its bundle loaded from the artifact store by key, and
checked against the resolved ATOM config before the first step.

The run file's ``step_grid`` is the store's root and the bundle's key fields:

    {"store": <root directory>, "model": ..., "engine_config": ..., "grid": ...,
     "source_root": ..., "device": ..., "software_stack": ..., "ptl": ...,
     "torch": ...}

A bundle prices a TP group's whole step, so a run reads one member at any
width, ``params.dp0of1.pp0of1.pcp0of1.tp0of1.json``, the one `compass fit
steps` publishes beside its report:

    {"grid": <a StepGrid mapping>, "residual": <a Residual mapping>,
     "bounds": {"max_num_seqs": n, "max_num_batched_tokens": n,
                "max_model_len": n},
     "draft_residual": <a Residual mapping>}     # under a drafter

A grid that states a draft width prices each step's drafter too, read for its
points' drafter values with `draft_residual`.

The grid states its timing scope (`scope`) and what its points hold
(`value`); `step_grid_fit.bundle`, which writes a bundle, also writes the grid
definition and the residual's sources, which loading does not read.

Its publisher states the readings `conditions` takes. The engine-config reading
is `keyed`, as JSON: the ladder the runner replays (none under
``enforce_eager``), the KV block size and dtype, the quantization with its
layer names as the model's runner remaps them (`quantization`), the TP and
DP widths, above one pipeline stage the stages and each one's layer span
(`PP_LAYERS`), DP attention, expert parallelism, TBO, the MoE backend, the
all-to-all backend, EPLB, DeepSeek-V4.1 decoder SWA bounded replay, the
Ulysses SP width and the compilation level when off ATOM's default, the index
cache's dtype where ATOM resolved it apart from the KV cache's, whether mori
imports where it does not,
MiniMax-M3's indexer-only context parallelism when on, the decode
context-parallel width above one with its sub-config's knobs, the prefill
context-parallel width above one, the model config's
``--hf-overrides`` when it states any, the performance environment, each
variable of `READ_OFF_DEFAULT` in it when ATOM reads it off its default too,
each of MiniMax-M3.1's amd-kernels switches (`KERNEL_SWITCHES`) set off ATOM's
default, each aiter tuned-table variable (`TABLES`) by its file's content,
torch's allocator's variables, above one rank RCCL's settings (`RCCL`), aiter's of
its collectives (`COLLECTIVES`) and ``disable_custom_all_reduce``,
and, under speculation, its method and draft width, and the digest of the
draft's config.json where it is not the target's.

`load` builds the backend through `compass.pricing.build_backend`
(`step_grid_load.load`, which lists what loading refuses), its deployment
read off the resolved config (`run.deployment`). A decode corner past the KV
pool the grid records is extrapolated at lookup, and any other unmeasured
corner refuses there, so neither needs a check; the run composes the step
roofline below the backend for the steps it refuses. The residual's recipe
reads no chunk size, so none is keyed.
"""

import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import pickle
import pwd
import sys
import tempfile
from collections.abc import Mapping
from types import FunctionType, SimpleNamespace

from atom.benchmarks.results.metadata import performance_env
from compass.cost.artifacts import Conditions, machine_platform
from compass.cost.artifacts.provenance import readings
from compass.cost.measure import CHOOSING, SIZING, sizing_env
from compass.engines import IDLE_ENV, environment
from compass.engines.atom.features import KEY as MONO
from compass.engines.atom.run.mono_plan import keyed_entry
from compass.engines.atom.runner.overrides import schedulable_ladder
from compass.pricing.step.step_grid import StepGridBackend
from compass.pricing.step.step_grid_plan import (  # noqa: F401
    BOUNDS,
    SCOPE,
    at_ladder,
    keyed_of,
)

#: Engine fields keyed only off their default, so keys written before they
#: were read do not move: ATOM's, or for a field in `DERIVED` the config's own
#: value of the field it names there. None, a field left unresolved, is default.
OFF_DEFAULT = (
    "moe_backend",
    "moe_all2all_backend",
    "eplb_enable",
    "enable_decoder_swa_bounded_replay",
    "index_cache_dtype",
    "sequence_parallel_size",
)
#: The index cache takes the KV cache's dtype unless ATOM resolves it apart.
DERIVED = {"index_cache_dtype": "kv_cache_dtype"}
#: `compilation_config.level`, keyed only off the default of ATOM's ``--level``
#: (`EngineArgs.level`): from 1, Inductor fuses the torch ops between custom ops.
LEVEL = "level"
#: ATOM's prefill token buckets, an environment variable `keyed` the same way.
BUCKETS = "ATOM_TOKEN_GRAPH_SIZES"
#: ATOM's environment variables keyed only where ATOM reads them off their
#: default: `BUCKETS`, vocabulary-embedding replication (GLM-5.2's and an EAGLE3
#: draft's whole embedding, with no all-reduce after it), and the three that
#: decide, with the all-to-all backend and whether mori imports (`MORI`), whether
#: a MoE fuses its shared expert into aiter's top-k table (`model_ops/topK.py`):
#: two under MoRI expert parallelism, and one for an MXFP8 shared expert beside MXFP4
#: routed ones; DeepSeek-V4's and V4.1's FP4 index scorer on gfx950, from
#: which ATOM resolves the index cache's layout (`Config.index_cache_layout`);
#: the switch that splits a MoE's experts over the prefill context-parallel
#: group too, on by default, off running each rank's MoE whole on its share of
#: the tokens (`moe.py::FusedMoEParallelConfig.make`); and MiniMax-M3's
#: sequence-parallel prefill (`minimax_m3/sp_prefill.py`), which runs a long
#: prefill's layers on each TP rank's share of its tokens, its two all-reduces
#: an all-to-all and a reduce-scatter with all-gathers, with the knobs that
#: pick the steps it runs and their MoE path.
READ_OFF_DEFAULT = (
    BUCKETS,
    "ATOM_REPLICATE_VOCAB_EMBED",
    "ATOM_FUSE_SHARED_EXPERT",
    "ATOM_DISABLE_MORI_EP",
    "ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4",
    "ATOM_V4_UNIFIED_MQA",
    "ATOM_PCP_MOE_MERGE",
    "ATOM_M3_SP_PREFILL",
    "ATOM_M3_SP_MIN_TOKENS",
    "ATOM_M3_SP_MIN_UBATCH_TOKENS",
    "ATOM_M3_SP_FLYDSL_MOE",
    "ATOM_M3_SP_MEGA_MOE_TBO",
)
#: ATOM's default and parser of a switch ATOM reads as ``== "1"``.
_FLAG = ("0", lambda value: value == "1")
#: MiniMax-M3.1's amd-kernels decode stack (ganyi's C17; the 1P2D AgentX
#: recipe's ``env/d_env*.sh``): each switch changes a kernel, a GEMM path, the
#: draft or verify head, or the prefix cache's eviction order, and ATOM reads
#: most where it imports the kernel, outside `atom.utils.envs`. Each is keyed by
#: its value only where ATOM reads it off its default, so keys of servers that
#: set none, or set one at its default, do not move: its default and parser,
#: as ATOM's reader states them (``ak_kernels.py``, ``p1_front.py``,
#: ``ak_gemm.py``, ``ak_moe.py``, ``dspark.py``, ``dspark_draft.py``,
#: ``minimax_m3/model.py``, ``utils/envs.py``).
KERNEL_SWITCHES = {
    # MoE through amd-kernels (a4w4 at every row count) and its tiling; the row range it takes (others keep
    # aiter's MoE) and, with every row there, its one routed w13 copy (`ak_moe.py`)
    "ATOM_M3_AK_MOE": _FLAG,
    "ATOM_M3_AK_MOE_MIN": ("1", int),
    "ATOM_M3_AK_MOE_MAX": ("87381", int),
    "ATOM_M3_AK_MOE_SHARE_W13": ("1", lambda value: value == "1"),
    "ATOM_P1_MOE_TILES": _FLAG,
    "ATOM_P1_MOE_IDROWS": _FLAG,
    "ATOM_P1_MBF_ASM": _FLAG,
    "ATOM_P1_MBF_BACK": _FLAG,
    # verify and draft lm_head on amd-kernels, and its ring
    "ATOM_DG_LMHEAD_AK": _FLAG,
    "ATOM_P1_LMHEAD_RING": _FLAG,
    # decode indexer and attention
    "ATOM_M3_AK_DECODE": _FLAG,
    "ATOM_P1_INDEXER_SPLIT4": _FLAG,
    "ATOM_P1_INDEXER_SPLIT4_WIDE": _FLAG,
    "ATOM_P1_INDEXER_SPLIT4_MIN8": ("8", int),
    "ATOM_P1_K2_SCORER": ("", str),
    "ATOM_M3_AK_INSERT": _FLAG,
    "ATOM_M3_AK_DECODE_QOUT": _FLAG,
    "ATOM_P1_AK_WIDE": _FLAG,
    "ATOM_P1_L2_D2": _FLAG,
    "ATOM_M3_FUSED_DECODE": _FLAG,
    # layer front, all-reduce and MXFP8 GEMMs
    "ATOM_AK_MXFP8_GEMM": _FLAG,
    "ATOM_P1_FRONT_QKV_CHAIN": _FLAG,
    "ATOM_P1_AR_QKV_CODES": _FLAG,
    "ATOM_P1_L4_PULLQ": _FLAG,
    "ATOM_MINIMAX_AK_AR_NORM": _FLAG,
    # DSpark draft and verify head
    "ATOM_M3_DRAFT_AK_AR_NORM": _FLAG,
    "ATOM_M3_DRAFT_FUSED_CTX_ROPE": _FLAG,
    "ATOM_M3_DRAFT_MARKOV_WIDE": _FLAG,
    "ATOM_M3_DRAFT_POS_MAJOR": _FLAG,
    "ATOM_P1_DRAFT_MARKOV_PERSIST": _FLAG,
    "ATOM_P1_DRAFT_FC_AK": _FLAG,
    "ATOM_P1_FAST_CONCAT": _FLAG,
    "ATOM_P1_DSPARK_AUX_NEXT": ("0", lambda value: int(value or 0)),
    "ATOM_M3_VERIFY_HEAD_CHUNK_TUNED": _FLAG,
    # a finished request's generated blocks evicted first
    "ATOM_P1_PREFIX_DEMOTE_DECODE": _FLAG,
}
#: aiter's tuned-table variables: each names a file that replaces aiter's own
#: table (and its model_configs/ merge) for an op. Keyed where set, by the
#: file's content, ``sha256:`` and the first 16 hex digits of its digest, since
#: its path moves with the tree or job that holds it; a path no file answers is
#: keyed as it stands.
TABLES = "AITER_CONFIG_"
#: aiter's variables of its collectives, by prefix: which kernel and transport each
#: takes, up to what size. Keyed above one rank as set, at aiter's default too: on
#: gfx1250 a maximum stated at its default is not as one unset.
COLLECTIVES = ("AITER_CUSTOM_", "AITER_AR_")
#: Whether mori, the all-to-all ATOM selects by default, imports: keyed only
#: where it does not, so keys written where it imports do not move.
MORI = "mori_imports"
#: The quantization config's lists of layer names, which its runner remaps.
LAYERS = ("layer_pattern_specs", "exclude_layers")
LAYERS += tuple(f"online_{name}" for name in LAYERS)
#: The arch `remapped` declares: what it reads is a class constant on any arch.
REMAP_ARCH = "gfx950"
#: The digest of a drafter's config.json, keyed only where it is not the
#: target's, which every key already holds as its model's.
DRAFT = "draft_model"
#: Each pipeline stage's ``[start, end)`` span of the model's layers, keyed above
#: one stage: ``VLLM_PP_LAYER_PARTITION`` moves it, and an override naming the
#: default split leaves it where it was.
PP_LAYERS = "pp_layers"
#: The decode context-parallel width, keyed only above one, so keys written at
#: width one do not move: a step linear law fitted on a DCP record states it in
#: its engine config, and a run at another width refuses that law by name.
DCP = "decode_context_parallel_size"
#: The prefill context-parallel width, keyed only above one, so keys written at
#: width one do not move: a step linear law fitted on a PCP record states it in
#: its engine config, and a run at another width refuses that law by name.
PCP = "prefill_context_parallel_size"
#: Beside it, the DCP sub-config's knobs that change its kernels and collectives
#: at one width, as ATOM resolved them (`DCPConfig`, its defaults for a config
#: holding none; query replication is turned off where it cannot run).
DCP_CONFIG = "dcp_config"
DCP_KNOBS = (
    "interleave_size",
    "enable_query_replication",
    "enable_project_before_merge",
    "comm_backend",
)


def keyed(config, ladder: bool = True) -> dict:
    """The conditions a bundle is measured under, as the resolved config holds them,
    `OFF_DEFAULT` and `LEVEL` only off their default, `MORI` only where mori does
    not import, MiniMax-M3's indexer-only context parallelism only when on,
    `DCP` with `DCP_CONFIG` and `PCP` only above one,
    `disable_custom_all_reduce` only above one rank, the model config's
    overrides only when it states some, and the performance environment of this
    process less the client's and the device selection (`keyed_env`), and under
    speculation its method and draft width, and `DRAFT` (`_draft`); the ladder
    only with `ladder`. Above one pipeline stage it states the stages and `PP_LAYERS`,
    each stage's layer span as ATOM's `get_pp_indices` gives it; at one stage,
    neither. Where DeepSeek-V4.1's mono decode serves the deployment, `MONO`
    states what its plans read beyond this key, its poll spacing among them
    (`mono_plan.keyed_entry`); else nothing."""
    from atom.config import Config, DCPConfig
    from atom.model_engine.arg_utils import EngineArgs

    spec = getattr(config, "speculative_config", None)
    drafts = {"speculative": [spec.method, spec.num_speculative_tokens]} if spec else {}
    drafts |= _draft(config, spec) if spec else {}
    if (pp := getattr(config, "pipeline_parallel_size", 1)) > 1:
        from atom.models.utils import get_pp_indices

        layers = config.hf_config.num_hidden_layers
        drafts["pipeline_parallel_size"] = pp
        drafts[PP_LAYERS] = [list(get_pp_indices(layers, k, pp)) for k in range(pp)]
    if ladder:
        drafts["ladder"] = [] if config.enforce_eager else schedulable_ladder(config)
    if importlib.util.find_spec("mori") is None:
        drafts[MORI] = False
    for name in OFF_DEFAULT:
        default = Config.__dataclass_fields__[name].default
        if name in DERIVED:
            default = getattr(config, DERIVED[name])
        if (value := getattr(config, name, None)) not in (None, default):
            drafts[name] = value
    compilation = getattr(config, "compilation_config", None)
    if getattr(compilation, LEVEL, None) not in (None, EngineArgs.level):
        drafts[LEVEL] = compilation.level
    if getattr(getattr(config, "dcp_config", None), "indexer_dcp_only", False):
        drafts["indexer_dcp_only"] = True
    if (dcp := getattr(config, DCP, 1)) > 1:
        drafts[DCP] = dcp
        knobs = getattr(config, DCP_CONFIG, None) or DCPConfig()
        drafts[DCP_CONFIG] = {k: getattr(knobs, k) for k in DCP_KNOBS}
    if (pcp := getattr(config, PCP, 1)) > 1:
        drafts[PCP] = pcp
    tp, dp = config.tensor_parallel_size, config.parallel_config.data_parallel_size
    if max(tp, dp, pp, pcp) > 1 and getattr(config, "disable_custom_all_reduce", False):
        drafts["disable_custom_all_reduce"] = True
    # ATOM applies them to the model config after it reads config.json.
    if overrides := getattr(config, "hf_overrides", None):
        drafts["hf_overrides"] = overrides
    # DeepSeek-V4.1's mono decode where it serves: what its plans read.
    if (mono := keyed_entry(config)) is not None:
        drafts[MONO] = mono
    drafts |= {
        "kv_cache_block_size": config.kv_cache_block_size,
        "kv_cache_dtype": config.kv_cache_dtype,
        "quantization": quantization(config),
        "tensor_parallel_size": config.tensor_parallel_size,
        "data_parallel_size": config.parallel_config.data_parallel_size,
        "enable_dp_attention": config.enable_dp_attention,
        "enable_expert_parallel": config.enable_expert_parallel,
        "enable_tbo": config.enable_tbo,
        "enable_tbo_decode": config.enable_tbo_decode,
    }
    return drafts | {"env": keyed_env(drafts)}


def _draft(config, spec) -> dict:
    """`DRAFT` as the drafter `spec` reads it: the digest of its checkpoint's
    config.json, the target's when it names none, as ATOM loads it, stated only
    where that is not the target's config.json."""
    from compass.cost.records import _file_digest

    draft, target = (
        _file_digest(model, "config.json")
        for model in (getattr(spec, "model", None) or config.model, config.model)
    )
    return {DRAFT: draft} if draft != target else {}


#: The quant config attribute `pin_quantization` holds its hash on.
PINNED = "compass_quantization"


def pin_quantization(config) -> None:
    """Hold `quantization(config)` on `config`'s quant config, once, as its
    runner's target build leaves it, under a speculative config: ATOM builds
    the drafter next, and a serial MTP drafter (`DeepSeekMTP`, `MiMoV2MTP`)
    appends excludes to the target's quant config in place where its checkpoint
    ships no scale for them, which the unbuilt config, as `--check` and the
    store key it, never holds. Without one no drafter builds."""
    if getattr(config, "speculative_config", None) is None:
        return
    held = config.quant_config
    if getattr(held, PINNED, None) is None:
        setattr(held, PINNED, quantization(config))


def quantization(config) -> str:
    """The hash of `config`'s quantization config as its runner holds it, its
    layer names remapped to the model's modules as `ModelRunner.__init__` remaps
    them before it builds: by `remapped` where the runner has not, and as it is
    where the packed modules the remap leaves on it say it has, since a second
    remap can rename a name again. A config naming no layer, or with no remap,
    has none to apply. Both reach the remap pickled by `_ByName`. Once a
    runner's build pinned it (`pin_quantization`), the pinned hash."""
    held = config.quant_config
    if (pinned := getattr(held, PINNED, None)) is not None:
        return pinned
    if (
        hasattr(held, "remap_layer_name")
        and not hasattr(held, "packed_modules_mapping")
        and any(getattr(held, name) for name in LAYERS)
    ):
        out = io.BytesIO()
        _ByName(out).dump((held, config.hf_config))
        return remapped(out.getvalue())
    return held.compute_hash()


class _ByName(pickle.Pickler):
    """Pickles a class its module no longer binds as the class its module now
    binds by that name. A tokenizer load runs a remote-code config module again
    where it was imported by name, as `drive.run._config` imports it unpickling
    its child's config, so the config holds a class pickle refuses; the remap's
    own process reads either class by its name."""

    def reducer_override(self, obj):
        if isinstance(obj, type):
            name = obj.__qualname__
            now = getattr(sys.modules.get(obj.__module__), name, obj)
            if isinstance(now, type) and now is not obj and now.__qualname__ == name:
                from atom.utils import resolve_obj_by_qualname

                return resolve_obj_by_qualname, (f"{obj.__module__}.{name}",)
        return NotImplemented


@functools.cache
def remapped(pickled: bytes) -> str:
    """The hash of the quantization config `pickled` with its model's config,
    remapped as `ModelRunner.__init__` remaps it, in a process of its own: the
    model class's module imports aiter, whose probes need a device, here
    `REMAP_ARCH`, and a class may hold its packed modules in a property."""
    from compass.cost.node import _child

    return _child(_remapped, pickled)


def _remapped(pickled: bytes) -> str:
    from compass.engines.atom.capture import driverless

    with tempfile.TemporaryDirectory(prefix="compass-remap-") as tmpdir:
        driverless.install(tmpdir, REMAP_ARCH)  # before anything imports aiter
        quant, hf_config = pickle.loads(pickled)
        from atom.models.registry import support_model_arch_dict
        from atom.utils import resolve_obj_by_qualname

        arch = hf_config.architectures[0]
        cls = resolve_obj_by_qualname(support_model_arch_dict[arch])
    names = ("packed_modules_mapping", "quant_exclude_name_mapping")
    quant.remap_layer_name(hf_config, **{n: getattr(cls, n, {}) for n in names})
    return quant.compute_hash()


#: RCCL's variables `keyed_env` states: `sizing_env`'s less torch's allocator's.
RCCL = tuple(n for n in (*SIZING, *CHOOSING) if not n.startswith("PYTORCH_"))


def account_home() -> str | None:
    """Where RCCL looks for the user's configuration file: `userHomeDir` of RCCL
    2.27's misc/param.cc, which does not read HOME."""
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        return None


def keyed_env(engine: Mapping = {}) -> dict:
    """This process's performance environment as `keyed` states it: less the
    client's variables and the device selection, each of `READ_OFF_DEFAULT` in
    it only where ATOM reads it off its default, each of `KERNEL_SWITCHES` only
    where set off its default (`_switches`), each `TABLES` variable by its
    file's content (`_tables`), torch's allocator's as `sizing_env` states them,
    HIP's and HSA's that `environment` of `compass.engines` gives, and where `engine`,
    one rank wide where it states no width, has more, each of `RCCL` as `sizing_env`
    states it and of `COLLECTIVES` set and not empty."""
    held = performance_env() | _off_default() | _switches() | _tables()
    widths = "tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", PCP
    ranks = math.prod(engine.get(width, 1) for width in widths)
    held |= sizing_env(ranks, account_home(), CHOOSING)
    # ATOM starts its workers with this at 0. And some of its images set the one left
    # out, which changes only how a process opens the memory another shares.
    own = {"HSA_USERPTR_FOR_PAGED_MEM": "0"}
    hip = environment(own, f"{IDLE_ENV} HSA_ENABLE_IPC_MODE_LEGACY")
    held |= {name: os.environ[name] for name in hip if name in os.environ}
    if ranks > 1:
        held |= {k: v for k, v in os.environ.items() if v and k.startswith(COLLECTIVES)}
    return {
        k: v
        for k, v in sorted(held.items())
        if not (k.startswith("AIPERF_") or k.endswith("_VISIBLE_DEVICES"))
    }


def _switches() -> dict:
    """Each of `KERNEL_SWITCHES` as this process sets it where its parser reads
    it apart from its default; a value the parser refuses, which ATOM refuses
    too, as set."""
    held = {}
    for name, (default, read) in KERNEL_SWITCHES.items():
        if (value := os.environ.get(name)) is None:
            continue
        try:
            off = read(value) != read(default)
        except ValueError:
            off = True
        if off:
            held[name] = value
    return held


def _tables() -> dict:
    """Each `TABLES` variable this process sets, by its file's content."""
    held = {}
    for name, path in os.environ.items():
        if not (name.startswith(TABLES) and path):
            continue
        try:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            held[name] = path
            continue
        held[name] = f"sha256:{digest[:16]}"
    return held


def _off_default() -> dict:
    """Each of `READ_OFF_DEFAULT` as this process sets it where ATOM reads it off
    its default: ATOM states each default only inside its reader, run here unset."""
    from atom.utils import envs

    unset = SimpleNamespace(getenv=lambda _, default=None: default)
    readers = {name: envs.environment_variables[name] for name in READ_OFF_DEFAULT}
    return {
        name: os.environ[name]
        for name, read in readers.items()
        if read() != FunctionType(read.__code__, read.__globals__ | {"os": unset})()
    }


def differ(there: dict, here: dict, where: str) -> list[str]:
    """Each field of two `keyed` engine configs that differs, with `there`'s
    value as `where` states it and `here`'s, a field both state as a mapping by
    each of its entries, so a performance variable by its own name."""
    named = []
    for name in {**there, **here}:
        a, b = there.get(name), here.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            named += differ(
                *({f"{name} {k}": v for k, v in c.items()} for c in (a, b)), where
            )
        elif a != b:
            named.append(f"{name} {a!r} in {where} and {b!r} here")
    return named


def conditions(config, machine, engine: dict | None = None) -> Conditions:
    """This run's readings: `readings` of this process's ATOM source, the
    served config.json and `keyed`, or `engine` in its place."""
    from compass.cost.records import _file_digest
    from compass.engines.atom.run import atom_source

    return readings(
        machine_platform(machine),
        atom_src=atom_source(),
        model=_file_digest(config.model, "config.json"),
        engine_config=json.dumps(engine or keyed(config), sort_keys=True),
    )


def load(spec: Mapping, config, machine) -> tuple[StepGridBackend, dict]:
    """The backend the bundle at the run file's key prices with, and the
    bundle's key and digest for the run summary; or a refusal naming what
    differs (`step_grid_load.load`)."""
    from compass.engines.atom import run as compass_run
    from compass.pricing import build_backend

    run = {"step_grid": spec}
    grid = build_backend(run, compass_run.deployment(run, config, machine)).first
    return grid, grid.recorded
