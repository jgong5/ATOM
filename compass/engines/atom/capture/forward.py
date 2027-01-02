# SPDX-License-Identifier: MIT
"""Steps of a model, traced with no device into `ir.Graph`s, one per `Shape`.

ATOM's `ModelRunner` runs its own step through the model's own classes under
`TorchDispatchMode` over `FakeTensorMode` at one concrete shape: a decode
width, or a prefill of T tokens over B sequences. One runner steps through
every shape of a capture, as it steps through a run. A decode shape is traced
twice, its rows holding each of `CONTEXTS` tokens: an integer argument that
differs between the two is affine in the context (`ir.Affine`), or the shape
is refused by operator and slot.

Each leaf carries its contract: its arguments by schema slot, a tensor as its
shape, dtype, stride, role, the `is_shuffled` mark ATOM sets on a
preshuffled weight, and its device when ATOM holds it on the host (a copy's
host-staged source), pinned or not. A tensor's role is where its storage came from:
the model's parameters, buffers and tensor attributes are weights, what
`allocate_kv_cache` allocated is KV, what the model's forward and the sampler
after it allocated is an activation, and anything else (the runner's buffers,
what its input preparation allocated) is metadata. A storage a tensor is
rebound onto (`set_`) is held as its bytes; the rebinding runs nothing, so it is
left out of the graph. A functional collective's group is the aiter coordinator
it belongs to (`_coordinator`).

A raw Triton or FlyDSL launch lifts to the function that issues it
(`_Recorder`): one leaf, that function by its module and name, its parameters at
call entry as the arguments (a `**` parameter's items each one of its own), with
whatever else the call ran folded in. An
argument that is an attribute of the runner is a `ModuleRef` `runner.<attr>`;
a NamedTuple is held as its class and fields, and any other object as pickle
reduces it (`ir.nodes.Reduced`); one pickle cannot reduce that an attribute of
the runner holds (a drafter's `DraftGraph` pass) is a `ModuleRef`
`runner.<attr>.<name>`, and anything else is refused by its type.

The engine is ATOM's own `Config` for ATOM's engine arguments, on a declared
device of one arch. Under DP the capture runs one rank, and its peers the rest of
the rows the group's MoE gathers (`peers`).

Under a drafter a decode row verifies the drafter's tokens, a real step's
batch so the rejection sampler runs, and a step that samples is cut where ATOM
records `forward_done_event`: the target's work before it, the drafter's after
it (its passes, the shared embedding and LM head among them), each its own
graph. A middle chunk, which samples nothing, is a real step's batch too, so
ATOM runs its draft-KV pass, and is cut where that pass starts; under DP
ATOM runs the drafter's propose in its place, cut where that starts. A block
drafter runs its draft-KV pass between the target's forward and its sampling,
before `forward_done_event` on a step that samples: that pass is cut at both
its ends into a third graph.
A decode of fewer rows than its width ran padded to that rung: its rows run
the drafter's first pass, which takes the target's tokens unpadded, and the
step continues at the rung past the cut; only its drafter's graph is kept. A
shape's `width` is the batch a step that replays no graph pads to past its
rows, as `ForwardMode.decide` settles it from a ladder of that one width: a
decode's model runs at it from its inputs, a prefill's drafter's later passes
at it (its LM head at its requests' last tokens, as ATOM's since upstream
b7b5ec3f2), and each samples its rows. Under a drafter in DP
a middle chunk runs those later passes at it too: only its drafter's graph is
kept. A decode's drafter is kept from its own shape, at its rows."""

import contextlib
import copyreg
import dataclasses
import enum
import functools
import gc
import importlib
import importlib.util
import inspect
import json
import logging
import os
import pathlib
import re
import sys
import types
from unittest.mock import patch

import numpy
import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakIdKeyDictionary

import atom
from compass.engines.atom.capture import driverless
from compass.pricing.op import ir
from compass.pricing.op.capture import (  # noqa: F401  decode re-exported
    Shape,
    decode,
    files_of,
    peers,
    prefill,
)
from compass.pricing.op.capture.graph import (
    LAYER,
    Fork,
    Join,
    Traced,
    _json,
    build,
    to_json,
)
from compass.pricing.op.ir.nodes import Reduced
from compass.pricing.op.op_graph import KV

#: The fewest KV blocks a capture allocates; a shape that needs more gets more.
KV_BLOCKS = 64
#: The two contexts a decode shape is traced at, each row holding that many
#: tokens. An integer argument that differs between them is affine in the
#: context or refused; 997 apart, a prime, so a count rounded to blocks or
#: divided moves by less than the context and is refused. Each row holds a
#: token before its new one: a request's first forward starts its state over.
CONTEXTS = (2, 999)
#: Torch's own namespaces; an operator in any other hides its kernels.
TORCH_NAMESPACES = ("aten", "prim", "prims", "_c10d_functional", "c10d")
#: ATOM's H2D publication copies the runner's host-staged inputs to the device:
#: input preparation, not the step's device work, so its copies are left out.
H2D = "atom/utils/h2d.py"
#: Operators that ask a fake tensor where it is and run nothing on a device.
UNDISPATCHED = ("profiler.", "prim.device")
#: The operators that rebind a tensor onto a storage's bytes, as aiter's
#: 4-wave MXFP8 GEMM does to write its output and scales in place: an alias,
#: which runs nothing on a device.
REBINDS = "aten.set_.source_Storage"
#: DeepSeek-V4's attention leaves: decode over the fp8 KV cache, as aiter's routed
#: operator from ROCm/aiter PR 9206 on, its asm kernel where that launches alone
#: (a drafter's later pass), the bf16 ones and the persistent kernel; the fp8
#: cache's prefill and gfx1250's for it; the bf16 cache's Triton prefills; and
#: its indexer's score and top-k.
V4_ATTENTIONS = (
    "aiter.mla:mla_decode_fwd_v4_nm",
    "aiter_routed.mla_decode_fwd_v4_nm.default",
    "aiter.mla_decode_v4_asm.default",
    "atom.model_ops.v4_kernels.paged_decode:_sparse_attn_v4_paged_decode_triton",
    "aiter.ops.triton.attention.pa_decode_sparse:pa_decode_sparse",
    "aiter.mla_decode_v4_ps_asm.default",
    "aiter.pa_sparse_prefill_fp8_opus.default",
    "aiter.mla_sparse_prefill_fp8_asm.default",
    "aiter.ops.triton.attention.pa_prefill_sparse:pa_prefill_sparse",
    "atom.model_ops.v4_kernels.paged_2src:_sparse_attn_v4_paged_2src_triton",
)
V4_INDEXER = "aiter.indexer_score_topk.default"
#: DeepSeek-V4's fused QK-norm and RoPE, the fp8 KV cache's and the bf16 one's,
#: which write a decode's window rows.
V4_QKNS = (
    "aiter._fused_qk_norm_rope_group_quant_kernel.default",
    "aiter.ops.flydsl.kernels.qk_norm_rope_quant:flydsl_qk_norm_rope_quant",
)
#: DeepSeek-V4.1's guarded ops a capture runs the bodies of: attention,
#: Engram and the step's staging hold kernels of their own.
V41_OPENED = (
    "v41_attention",
    "v41_engram",
    "v41_begin_forward",
    "v41_end_forward",
    "v41_record_tbo_expert_output",
)
#: DeepSeek-V4.1's sparse attention, which is also DeepSeek-V4's prefill one over
#: the bf16 KV cache; over its FP8 pool the second, gfx950's fused with its
#: query's RoPE and quant and its output's cast the third, and its indexer's
#: scorers, gfx1250's and gfx950's.
V41_ATTENTION = "aiter.pa_sparse_prefill_opus.default"
V41_FP8_ATTENTION = "aiter.mla_sparse_prefill_v41.default"
V41_FUSED_ATTENTION = "aiter._fused_norm_rope_attn_rope_cast_fwd.default"
V41_SCORERS = (
    (
        "aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx1250:"
        "flydsl_fp8_paged_mqa_logits_gfx1250"
    ),
    "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
)
#: DeepSeek-V4.1's top-k, as aiter's decode top-k launches it: FlyDSL's
#: multi-CTA kernel where the arch's gates take the call's width and rows
#: (gfx950's), else FlyDSL's one-block kernel, else, on logits narrower than
#: k, its HIP kernel.
V41_TOPKS = (
    "aiter.ops.flydsl.topk.topk_per_row:flydsl_top_k_per_row_decode",
    "aiter.ops.flydsl.topk.topk_per_row:flydsl_radix_topk_one_block",
    "aiter._top_k_per_row_decode.default",
    # aiter's routed operator, which picks its kernel itself: what V4.1's
    # scorer calls since upstream b7b5ec3f2
    "aiter_routed.top_k_per_row_decode.default",
)
#: DeepSeek-V4.1's RoPE, which its index keys take at their ratio's compress
#: plan's positions: with no drafter both ratios' plans hold as many rows.
V41_ROPE = "aiter.rope_cached_positions_fwd_impl.default"
#: Where a drafter's step ends its target's work: ATOM records `forward_done_event`.
CUT = "forward_done_event"
#: aiter's fused-MoE leaves, as its op and as ATOM's wrapper of it.
FUSED_MOES = ("aiter.fused_moe_.default", "aiter.rocm_aiter_fused_moe.default")

_ROOT = pathlib.Path(atom.__file__).resolve().parent.parent
_IS_ATOM: dict = {}
logger = logging.getLogger(__name__)
#: The path of each data file this process opened to read since its first
#: capture began (`watch_reads`); None before that.
_READ: set | None = None
#: Python's own files, which count as run when imported, not when read: ATOM's
#: source reading, a traceback or `inspect` reads them without running them.
_PYTHON = (".py", ".pyc")


def watch_reads() -> set:
    """The absolute path of each file but Python's own (`_PYTHON`) this process
    opens to read from its first call on, as the `open` audit event names it
    (`_opened`). An audit hook cannot be removed, so one serves the process."""
    global _READ
    if _READ is None:
        _READ = set()
        sys.addaudithook(_opened)
    return _READ


def _opened(event, args):
    """A file opened to read by name, in an `open` audit event: its path is
    `watch_reads`'s. A hook that raises fails the open, so an event of another
    form is passed over."""
    if event != "open" or len(args) != 3:
        return
    path, mode, flags = args
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    if (
        mode is None
        and isinstance(flags, int)
        and flags & os.O_ACCMODE == os.O_RDONLY
        or (isinstance(mode, str) and not set(mode) & set("wax+"))
    ):
        try:
            if not (path := os.fsdecode(path)).endswith(_PYTHON):
                _READ.add(os.path.abspath(path))
        except (OSError, ValueError):
            pass


def symbolic_shape(shape: Shape) -> str:
    """The shape the graph of the DP prefill `shape` that holds G
    (`Tracer.symbolic`) is keyed by: its tokens, sequences and width, at any G."""
    return f"{shape._replace(gathered=None)} G={ir.G}"


class PerG(Exception):
    """A DP prefill whose graph cannot hold G (`Tracer.symbolic`), and why:
    each of its G is traced as it is."""


#: G as a condition of a graph's guards names it.
_G = sympy.Symbol(ir.G.name, integer=True, positive=True)


@functools.cache
def _condition(text: str):
    """A guard's `text` as a sympy condition in `_G`, torch's own functions
    (`FloorDiv`, `Mod`) read by name."""
    from torch.utils._sympy import functions

    names = {name: getattr(functions, name) for name in functions.__all__}
    return sympy.sympify(text, locals={**names, ir.G.name: _G})


def admits(guards, g: int) -> bool:
    """Whether every guard of `guards`, each a condition in G, holds at `g`."""
    return all(_condition(text).subs(_G, g) is sympy.true for text in guards)


def _guards(env, symbol) -> tuple[str, ...]:
    """The guards a symbolic trace installed on its `symbol` in the shape
    env `env`, each a condition in G as text, which `admits` reads back true
    at the symbol's hint; refused (`PerG`) where the trace fixed the symbol
    to a value instead, or a guard does not read back."""
    raw, hint = symbol.node._expr, symbol.node.hint
    if raw in env.replacements:
        raise PerG(f"the trace fixed G={hint} at {env.replacements[raw]}")
    texts = tuple(
        dict.fromkeys(
            str(guard.expr.xreplace({raw: _G}))
            for guard in env.guards
            if raw in guard.expr.free_symbols
        )
    )
    for text in texts:
        try:
            held = admits((text,), hint)
        except (SyntaxError, TypeError, ValueError, sympy.SympifyError):
            held = False
        if not held:
            raise PerG(f"its guard {text} does not read back true at G={hint}")
    return texts


def _differ(a, b, op=None, path=()) -> str:
    """Where two graphs' JSON first differ: the op and its slot, and each
    one's value there."""
    if isinstance(a, dict) and isinstance(b, dict):
        if "op" in a:
            op, path = a["op"], ()
        items = [(k, a.get(k), b.get(k)) for k in dict.fromkeys([*a, *b])]
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        items = [(k, x, y) for k, (x, y) in enumerate(zip(a, b))]
    else:
        where = "/".join(map(str, path))
        return (
            f"{op or 'the graph'} at {where or 'its root'}: {a!r:.60} against {b!r:.60}"
        )
    k, x, y = next(item for item in items if item[1] != item[2])
    return _differ(x, y, op, (*path, k))


def device_arch() -> str:
    """The visible device's arch, its target features dropped."""
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def graph_engine(config) -> dict:
    """The engine config an `op_graph` of `config` is keyed by: the one a step
    law is keyed by (`run.step_grid.keyed`) less its ladder and compilation
    level, since every trace runs eager at level 0 and serves a run at any
    level."""
    from compass.engines.atom.run.step_grid import LEVEL, keyed

    engine = keyed(config, ladder=False)
    engine.pop(LEVEL, None)
    return engine


def structure(
    config,
    phase: str,
    eager: bool | None = None,
    device: str | None = None,
    output: bool = True,
    draft: bool = False,
    env: dict | None = None,
    micro_batch: bool = False,
) -> str:
    """The structure an `op_graph` of `config` at a `phase` step is keyed by: the
    architecture, the config.json digest, the arch of `device`, else
    `device_arch()`, its engine config (`graph_engine`), which names every
    variable that picks a kernel and a drafter's method and width, its
    performance environment `env` when given, as an engine file states one,
    else this process's, the TP width, the prefill context-parallel width above
    one, the DP width and the EP group's when they are set, the phase and the mode,
    `config`'s unless `eager` names it, ``no output`` unless the step produces
    output (`output`), and ``draft`` for the drafter's part of the step
    (`draft`), ``draft kv`` for a block drafter's draft-KV pass on a step that
    samples (`draft` is `KV`). ``micro-batch`` follows the mode for a
    two-batch-overlap micro-batch (`micro_batch`), which ATOM runs otherwise
    than a whole step of its shape."""
    from compass.cost.records import _file_digest

    digest = _file_digest(config.model, "config.json")
    engine = graph_engine(config)
    if env is not None:
        engine["env"] = env
    engine = json.dumps(engine, sort_keys=True, separators=(",", ":"))
    mode = "eager" if (config.enforce_eager if eager is None else eager) else "graph"
    arch, device = config.hf_config.architectures[0], device or device_arch()
    tp, dp = config.tensor_parallel_size, config.parallel_config.data_parallel_size
    pcp = getattr(config, "prefill_context_parallel_size", 1)
    widths = f"tp={tp}" + (f" pcp={pcp}" if pcp > 1 else "")
    widths += f" dp={dp}" if dp > 1 else ""
    widths += f" ep={tp * dp}" if config.enable_expert_parallel else ""
    key = f"{arch} {device} {digest} {engine} {widths} {phase} {mode}"
    key = f"{key} micro-batch" if micro_batch else key
    key = key if output else f"{key} no output"
    key = f"{key} draft" if draft else key
    return f"{key} {KV}" if draft == KV else key


def _engine(text: str):
    """A structure's `text` before its engine config, the config, and the text
    after; None for a structure that states none."""
    head = " ".join(text.split(" ", 3)[:3])
    try:
        engine, end = json.JSONDecoder().raw_decode(text, len(head) + 1)
    except ValueError:
        return None
    return isinstance(engine, dict) and (head, engine, text[end:])


def missed(store, key, card=None) -> str:
    """For an `op_graph` `key` `store` holds no entry at, each field in which
    a graph it holds at the key's shape and otherwise the key's structure
    differs, as text: the ATOM source or torch it was traced under, or each
    file or property of one keyed by its files that reads otherwise (`changed`), then
    each engine field (`step_grid.differ`); "" when it holds none."""
    from compass.cost.artifacts import Key
    from compass.cost.artifacts.store import ENTRY_FILE
    from compass.engines.atom.run import traced_source
    from compass.engines.atom.run.step_grid import differ
    from compass.pricing.op.capture import DEVICE, FILES, changed

    head, here, tail = _engine(key.values["structure"])
    named = []
    for path in sorted((store.root / key.kind.value).glob(f"[!.]*/{ENTRY_FILE}")):
        there = json.loads(path.read_bytes())["key"]
        if there.get("shape") == key.values["shape"]:
            at = _engine(there.get("structure", ""))
            if at and (at[0], at[2]) == (head, tail):
                files = str(there.get("source_root")).startswith(f"{FILES}-")
                fields = [
                    f"{name} {there.get(name)!r} in the graph and {value!r} here"
                    for name, value in key.fields
                    if name not in ("structure", "shape")
                    and there.get(name) != value
                    and not (files and name == "source_root")
                ]
                moved = files and changed(
                    store, Key.of(key.kind, **there), traced_source(), card
                )
                for what, own in (("files", False), ("device properties", True)):
                    held = [m for m in moved or () if m.startswith(DEVICE + "/") is own]
                    if held:
                        more = f" and {len(held) - 5} more" * (len(held) > 5)
                        fields.append(f"{what} {', '.join(held[:5])}{more}")
                if engine := differ(at[1], here, "the graph"):
                    fields.append(f"engine config: {', '.join(engine)}")
                named.append(", ".join(fields))
    return "".join(
        f"; a graph the store holds at this shape and structure differs in {n}"
        for n in named
    )


def _atom_frames():
    """The ATOM frames on the stack, innermost first, Compass's own excluded."""
    frames, frame = [], sys._getframe(1)
    while frame:
        name = frame.f_code.co_filename
        if name not in _IS_ATOM:
            path = pathlib.Path(name)
            _IS_ATOM[name] = path.is_relative_to(
                _ROOT / "atom"
            ) and not path.is_relative_to(_ROOT / "compass")
        if _IS_ATOM[name]:
            frames.append(frame)
        frame = frame.f_back
    return frames


def _where(frame) -> str:
    code = frame.f_code
    return _site(code.co_filename, code.co_qualname, frame.f_lineno)


# Keyed on strings: equal code objects from two files compare and hash equal.
@functools.cache
def _site(filename, qualname, line) -> str:
    path = pathlib.Path(filename)
    path = path.relative_to(_ROOT) if path.is_relative_to(_ROOT) else path
    return f"{path}:{line} in {qualname}"


def _storage(tensor) -> StorageWeakRef:
    return StorageWeakRef(tensor.untyped_storage())


def _concrete(shape) -> tuple:
    """`shape`, each symbolic size a check has bound to one value as that int."""

    def bound(dim):
        if not isinstance(dim, torch.SymInt):
            return dim
        held = dim.node.shape_env.bound_sympy(dim.node.expr)
        return int(held.lower) if held.is_singleton() else dim

    return tuple(map(bound, shape))


def _params(code) -> tuple[str, ...]:
    """A function's parameters, by name, as its code object lists them."""
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & inspect.CO_VARARGS)
    count += bool(code.co_flags & inspect.CO_VARKEYWORDS)
    return code.co_varnames[:count]


def _function(name: str):
    """The function a lifted leaf names, `module:qualname`."""
    module, qualname = name.split(":")
    fn = importlib.import_module(module)
    for attr in qualname.split("."):
        fn = getattr(fn, attr)
    return fn


def _call(fn, values):
    """`fn` called with each parameter's value in `values`, by name; a `*`
    parameter's spread, and a `**` one's items, the values no parameter
    names."""
    args, kwargs = [], {}
    params = inspect.signature(fn).parameters
    for param in params.values():
        if param.kind is param.VAR_KEYWORD:
            kwargs |= {k: v for k, v in values.items() if k not in params}
        elif param.kind is param.VAR_POSITIONAL:
            args.extend(values[param.name])
        elif param.kind is param.KEYWORD_ONLY:
            kwargs[param.name] = values[param.name]
        else:
            args.append(values[param.name])
    return fn(*args, **kwargs)


def _rebuilt(value, live):
    """An argument value as a call takes it: a `Reduced` object rebuilt (an
    enum member from its value, a dict from its items, any other object from
    its class and state), tuples item by item, and `Tensor`, `ContextRef` and
    `Symbol` values through `live`."""
    if isinstance(value, tuple):
        return tuple(_rebuilt(item, live) for item in value)
    if isinstance(value, (ir.Tensor, ir.ContextRef, ir.Symbol)):
        return live(value)
    if not isinstance(value, Reduced):
        return value
    return rebuild_object(value.cls, _rebuilt(value.state, live))


def rebuild_object(cls: str, state):
    """The object pickle reduced to class `cls`, `module:qualname`, and `state`:
    an enum member from its value, a dict from its (key, value) pairs, a
    NamedTuple from its (field, value) pairs, any other object from its
    (attribute, value) pairs."""
    cls = _function(cls)
    if issubclass(cls, enum.Enum):
        return cls(state)
    state = dict(state)
    if cls is dict:
        return state
    if _pytree.is_namedtuple_class(cls):
        return cls(**state)
    obj = cls.__new__(cls)
    if setstate := getattr(obj, "__setstate__", None):
        setstate(state)
    else:
        obj.__dict__.update(state)
    return obj


def referenced(runner, key: str):
    """What a `ModuleRef` key names on `runner`: an attribute of the runner
    itself, `runner.<attr>`, or of one, `runner.<attr>.<name>`, a module of
    its model by path, or an attribute of one, `<module path>.<name>`."""
    if key.startswith("runner."):
        held = runner
        for attr in key.split(".")[1:]:
            held = getattr(held, attr)
        return held
    try:
        return runner.model.get_submodule(key)
    except AttributeError:  # not a module: an attribute of one
        path, _, name = key.rpartition(".")
        return getattr(runner.model.get_submodule(path), name)


def _addressable(frame) -> bool:
    """Whether the function `frame` runs is the one its `module:qualname` names
    (through `functools.wraps`), so a replay can call it again: a closure, a
    lambda or a function a decorator hides is not."""
    code = frame.f_code
    if "<" in code.co_qualname:
        return False
    try:
        fn = _function(f"{frame.f_globals['__name__']}:{code.co_qualname}")
        fn = inspect.unwrap(getattr(fn, "__func__", fn))
    except (AttributeError, ImportError, KeyError, ValueError):
        return False
    return getattr(fn, "__code__", None) is code


class _Recorder(TorchDispatchMode):
    """Every dispatched operator and launched kernel, as `ir.Op`, by layer.

    What is not ATOM's work at the traced shape goes to `left_out`, with why.
    `creating` is the role a storage allocated now takes; `roles` holds every
    role given so far. `stated` is what an op of each kind recorded now
    states beside its arguments (`ir.Op.stated`), by its name, and `latent`
    what an MLA attention's or its indexer's does, by its layer's key (`_latent`).

    A raw Triton or FlyDSL launch lifts to the function that issues it: past
    the kernel languages' own frames, closures and generic launchers (the
    kernel is one of the frame's arguments or an attribute of its `self`), the
    first function its `module:qualname` names. An untraced step finds these
    functions (`launchers`); in a traced step each call of one that launches
    a kernel or dispatches an operator outside torch's is a leaf, its
    arguments taken at entry, what it runs inside (another launching function,
    an operator) folded into it. It is called again, rebuilt from its contract
    under the fake mode, to check it launches those kernels and dispatches
    those operators again. A launch in a traced step outside every such call
    is refused, and so is a leaf that raises after it launched, or is still
    open when the step ends; one that raises having launched nothing gives
    back what it ran.

    In a symbolic trace `symbol` is G, the rows the step's MoE gathers, a
    `SymInt` the peers' stand-ins give out (`rows`): each size that is G
    itself is held as `ir.G`, and any other symbolic size is refused.
    """

    def __init__(self, contexts, fake_mode=None):
        super().__init__()
        self.contexts, self.modules, self.roles = contexts, {}, {}
        self.creating, self.on, self.fake_mode = None, False, fake_mode
        self.stated, self.runner, self.replayed = {}, None, set()
        self.latent = {}
        self.launchers, self.languages = set(), ()
        self.replaying = None  # the kernels a replay launched, while one runs
        self.counted = None  # what a size the step's data sets counts, if stated
        self.lands = False  # whether a device value read on the host reads zeros
        self.declined = []  # the mono refusals this shape's steps met (`_mono`)
        self.pins, self.twins = {}, WeakIdKeyDictionary()  # ATOM pinned (`pin`)
        self.symbol = None  # G in a symbolic trace, else None
        self.start()

    def rows(self, height):
        """`height` rows, G where they are its hint in a symbolic trace."""
        held = self.symbol is not None and height == self.symbol.node.hint
        return self.symbol if held else height

    def _dims(self, dims) -> tuple:
        """`dims`, each that is G itself `ir.G`, each another check bound to
        one value that int (`_concrete`)."""
        return tuple(map(self._dim, _concrete(dims)))

    def _dim(self, dim):
        g = self.symbol
        held = g is not None and isinstance(dim, torch.SymInt)
        return ir.G if held and dim.node.expr == g.node.expr else dim

    def start(self):
        self.layer, self.items, self.left_out = None, [], []
        self.leaf = None  # the frame of the leaf call in progress
        self.forked = {}  # each side stream's earliest fork no join answered, its tick

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.leaf is not None and exc[0] is None:
            raise ValueError(
                f"{self.items[-1][1].name} is still open when the step ends: "
                "a call that neither returned nor raised has no end to fold to"
            )

    def cut(self, mark=CUT):
        """ATOM records `forward_done_event`: the target's work ends here, and
        what follows is the drafter's; or a block drafter's draft-KV pass
        starts or ends here (`KV`)."""
        if self.on:
            self.items.append((None, mark))

    @contextlib.contextmanager
    def quiet(self):
        """Record nothing inside: a stand-in's own work is not ATOM's."""
        on, self.on = self.on, False
        try:
            yield
        finally:
            self.on = on

    def pin(self, tensor):
        """`tensor`, a host tensor ATOM asked to pin, held pinned with its views;
        a real one's fake twin too, which the fake mode computes on, kept as
        long as it is."""
        if not isinstance(tensor, FakeTensor) and self.fake_mode is not None:
            self.twins[tensor] = self.pin(self._fake(tensor))
        self.pins[_storage(tensor)] = _storage(tensor)
        return tensor

    def pinned(self, tensor) -> bool:
        held = self.pins.get(_storage(tensor))
        return held is not None and not held.expired()

    def _fake(self, tensor):
        if not isinstance(tensor, FakeTensor):  # at its sizes, none symbolic
            return self.fake_mode.from_tensor(tensor, static_shapes=True)
        tensor.constant = None
        return tensor

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if device is not None and torch.device(device).type != "cpu":
            # A host array headed for the device, real or a fake holding its
            # values, is faked without them first, or the fake mode would copy
            # the values onto a device that is not there.
            args = _pytree.tree_map_only(torch.Tensor, self._fake, args)
        out = func(*args, **kwargs)
        leaves = _pytree.tree_leaves((args, kwargs))
        ins = [t for t in leaves if isinstance(t, torch.Tensor)]
        outs = [t for t in _pytree.tree_leaves(out) if isinstance(t, torch.Tensor)]
        if self.counted is not None:
            for dim in (d for t in outs for d in _concrete(t.shape)):
                if isinstance(dim, torch.SymInt):
                    torch._check(dim == self.counted)
        if kwargs.get("pin_memory"):
            outs = [self.pin(t) for t in outs]
        if self.creating is not None:
            read = set(map(_storage, ins))
            for storage in map(_storage, outs):
                if storage not in read:
                    self.roles[storage] = self.creating
        name = str(func)
        torch_own = name.split(".")[0] in TORCH_NAMESPACES
        if not torch_own and not name.startswith(UNDISPATCHED):
            if self.replaying is not None:
                self.replaying.append(name)
            elif self.on and self.leaf is not None:
                self.kernels.append(name)
        if self.on and not name.startswith(UNDISPATCHED):
            kind = ir.NodeKind.CAPTURED if torch_own else ir.NodeKind.OPAQUE_LEAF
            stack = _atom_frames()
            why = "h2d" if stack and _where(stack[0]).startswith(H2D) else None
            if ins + outs and all(t.device.type == "cpu" for t in ins + outs):
                why = "host"  # host arithmetic on host tensors runs no kernel
            if name.startswith(REBINDS):
                why = "alias"  # a tensor rebound onto a storage's bytes: no kernel
            if driverless.standing_in[0] and not name.startswith("_c10d_functional."):
                why = "stand-in"
            slots = {a.name: v for a, v in zip(func._schema.arguments, args)}
            slots |= kwargs
            if name.startswith("_c10d_functional.") and "group_name" in slots:
                slots["group_name"] = _coordinator(slots["group_name"])
            self.add(name, kind, slots, outs, why)
        return out

    def add(self, name, kind, slots, outs, why):
        if self.leaf is not None:  # part of the leaf call in progress
            self.inner.append(lambda: self.add(name, kind, slots, outs, why))
            return
        op = self._op(name, kind, slots, [self._dims(t.shape) for t in outs])
        if why:
            self.left_out.append((why, op))
        else:
            self.items.append((self.layer, op))

    def launch(self, name, *held):
        """A raw Triton or FlyDSL launch of `name`, whose kernel objects are
        `held`: found in an untraced step, part of a leaf call in a traced one."""
        if self.replaying is not None:
            self.replaying.append(name)
        elif self.on and self.leaf is not None:
            self.kernels.append(name)
        else:
            frame = self._lift({id(k) for k in held})
            if self.on:
                where = f"lifts to {_where(frame)}" if frame else "lifts to nothing"
                raise ValueError(
                    f"{name} {where}, which launched nothing in the untraced "
                    "step: no call entry took its arguments"
                )
            if frame and frame.f_code not in self.launchers:
                self.launchers.add(frame.f_code)
                events = sys.monitoring.events
                sys.monitoring.set_local_events(
                    self.tool, frame.f_code, events.PY_START | events.PY_RETURN
                )

    def _lift(self, held):
        """The frame of the function a launch of the kernel objects `held`
        lifts to, or None."""
        frame = sys._getframe(1)
        while frame is not None:
            local = frame.f_locals
            if frame.f_code.co_filename.startswith(self.languages):
                if "self" in local:  # a wrapper of the kernel: an autotuner
                    held.add(id(local["self"]))
            elif frame.f_code.co_filename != __file__ and _addressable(frame):
                values = [local.get(p) for p in _params(frame.f_code)]
                owner = getattr(values[0], "__dict__", {}) if values else {}
                if not any(id(v) in held for v in [*values, *owner.values()]):
                    return frame
            frame = frame.f_back
        return None

    def enter(self, code, offset):
        """A launching function's call begins: a leaf, unless one is open."""
        if not self.on or self.leaf is not None:
            return
        frame = sys._getframe(1)
        name = f"{frame.f_globals['__name__']}:{code.co_qualname}"
        params = _params(code)
        slots = {p: frame.f_locals[p] for p in params}
        if code.co_flags & inspect.CO_VARKEYWORDS:  # its `**` items, each a slot
            slots |= slots.pop(params[-1])
        self.items.append(
            (self.layer, self._op(name, ir.NodeKind.OPAQUE_LEAF, slots, ()))
        )
        self.leaf, self.kernels, self.inner = frame, [], []

    def leave(self, code, offset, value):
        """A launching function's call ends: its leaf holds what ran inside,
        or, when it launched nothing, gives it back."""
        if self.leaf is sys._getframe(1):
            self._close()

    def unwind(self, code, offset, exc):
        """A launching function's call raises: refused once it launched, as no
        replay can check a call cut short; else it gives back what it ran."""
        if self.leaf is not sys._getframe(1):
            return
        if self.kernels:
            raise ValueError(
                f"{self.items[-1][1].name} raised {exc!r} after it launched "
                f"{self.kernels}: a call cut short has no contract to replay"
            )
        self._close()

    def _close(self):
        self.leaf, op = None, self.items[-1][1]
        if not self.kernels:
            self.items.pop()
            for each in self.inner:
                each()
        elif op not in self.replayed:
            self.replayed.add(op)
            if (again := self._replay(op)) != self.kernels:
                raise ValueError(
                    f"{op.name}, called again from its contract, launches {again}, "
                    f"not {self.kernels}"
                )

    def _replay(self, op):
        """The kernels `op` launches, called again on fresh fakes of its
        tensors and its other arguments rebuilt."""
        on, creating, self.on, self.creating = self.on, self.creating, False, None
        self.replaying = []
        try:
            kwargs = {slot: _rebuilt(value, self._live) for slot, value in op.args}
            for slot, value in kwargs.items():  # a dtype is held as its text
                held = isinstance(value, str) and value.startswith("torch.")
                held = held and getattr(torch, value[6:], None)
                kwargs[slot] = held if isinstance(held, torch.dtype) else value
            _call(_function(op.name), kwargs)
            return self.replaying
        except Exception as exc:  # noqa: BLE001 - refused with what stopped it
            raise ValueError(
                f"{op.name} does not rebuild from its contract: {exc!r}"
            ) from None
        finally:
            self.on, self.creating, self.replaying = on, creating, None

    def _live(self, value):
        if isinstance(value, ir.Symbol):
            return self.symbol
        if isinstance(value, ir.Tensor):
            dtype = getattr(torch, value.dtype.removeprefix("torch."))
            shape, stride = (
                [self._live(d) if d is ir.G else d for d in s]
                for s in (value.shape, value.stride)
            )
            device = "cpu" if value.host else "cuda"
            return torch.empty_strided(shape, stride, dtype=dtype, device=device)
        if isinstance(value, ir.ContextRef) and LAYER in value.index_names:
            value = value.bind(**{LAYER: self.layer})
        if not isinstance(value, ir.ModuleRef):
            return value.key
        return referenced(self.runner, value.key)

    def wait(self, waiter, waited, at=None, now=None):
        """A side stream waiting on the main one forks; the reverse joins,
        unless it waits on an event recorded (at tick `at`) before the side
        stream's earliest fork no join answered: that orders none of the fork's
        work, as ATOM's wait for the last step's draft ids' copy orders none of
        this step's sampled ids' copy on the same stream."""
        if not self.on:
            return
        now = next(driverless.ticks) if now is None else now
        if self.leaf is not None:
            self.inner.append(lambda: self.wait(waiter, waited, at, now))
            return
        if waited is driverless.main_stream and waiter is not waited:
            self.forked.setdefault(waiter.stream_id, now)
            item = Fork(waiter.stream_id)
        elif waiter is driverless.main_stream and waited not in (None, waiter):
            if at is not None and at < self.forked.get(waited.stream_id, at):
                return
            self.forked.pop(waited.stream_id, None)
            item = Join(waited.stream_id)
        else:
            return
        self.items.append((self.layer, item))

    def _op(self, name, kind, slots, out_shapes):
        """`name` as an `Op`, or a refusal naming it and what it cannot hold."""
        try:
            args = tuple((slot, self._arg(value)) for slot, value in slots.items())
            ref = next((v for _, v in args if type(v) is ir.ContextRef), None)
            stream = driverless.current[0].stream_id
            layer = slots.get("layer_name") or slots.get("k_cache_prefix")
            stated = self.stated.get(name) or self.latent.get(layer, ())
            return ir.Op(name, kind, args, out_shapes, stream, ref, stated)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(
                f"{name} has no contract a graph can hold: {exc}"
            ) from None

    def _arg(self, value):
        if self._dim(value) is ir.G:
            return ir.G
        if isinstance(value, torch.Tensor):
            role = self.roles.get(_storage(value), ir.Role.METADATA)
            shape, stride = self._dims(value.shape), tuple(
                map(self._dim, value.stride())
            )
            shuffled = bool(getattr(value, "is_shuffled", False))
            host = value.device.type == "cpu"
            marks = shuffled, host, host and not self.pinned(value)
            return ir.Tensor(shape, str(value.dtype), stride, role, *marks)
        if isinstance(value, torch.UntypedStorage):
            # What `set_` rebinds a tensor onto: its bytes, with their role. A
            # fake one is the meta device's, which tells no host from device.
            role = self.roles.get(StorageWeakRef(value), ir.Role.METADATA)
            return ir.Tensor(self._dims((value.nbytes(),)), "torch.uint8", (1,), role)
        if isinstance(value, torch.nn.Module) and id(value) in self.modules:
            return ir.ModuleRef(self._layered(self.modules[id(value)]))
        if isinstance(value, str) and value in self.contexts:
            return ir.ContextRef(self._layered(value))
        if _pytree.is_namedtuple_instance(value):  # its callee reads fields by name
            items = value._asdict().items()
            return Reduced(_class(value), tuple((k, self._arg(v)) for k, v in items))
        if isinstance(value, (list, tuple)):
            return tuple(self._arg(v) for v in value)
        if isinstance(value, (torch.dtype, torch.device, torch.layout)):
            return str(value)
        if isinstance(value, numpy.generic):
            return value.item()
        if type(value) is dict:
            items = tuple((self._arg(k), self._arg(v)) for k, v in value.items())
            return Reduced("builtins:dict", items)
        if isinstance(value, enum.Enum):
            return Reduced(_class(value), value.value)
        if value is None or isinstance(value, (bool, int, float, str, bytes)):
            return value
        held = vars(self.runner).items() if self.runner is not None else ()
        if attr := next((a for a, v in held if v is value), None):
            return ir.ModuleRef(f"runner.{attr}")
        try:
            return self._reduced(value)
        except TypeError:
            if path := self._held(value):
                return ir.ModuleRef(self._layered(path))
            raise

    def _held(self, value) -> str | None:
        """`runner.<attr>.<name>` where an attribute of the runner holds
        `value`: DSpark's `_stage_anchors` takes the drafter's `DraftGraph`
        pass, which holds its forward, a method. Else `<module path>.<name>`
        where an attribute of a module of the model does: V4.1's MoE launches
        its routing through its experts' `fused_route`, a callable `FusedRoute`
        (#3938). Else `runner.drafter.model.<module path>.<name>` where one of
        the drafter's model does: V4.1's DSpark draft reads its anchors through
        the `PeerEmbedding` it holds (`write_peer_stream_state`). Else
        `runner.<attr>.<path>` the fewest attributes deep (`_reached`): V4.1's
        Engram staging gathers through `runner.attn_metadata_builder.engram.
        host.lookup.overlap.gather`, a callable `UvaGather`. None where none
        does."""
        held = vars(self.runner).items() if self.runner is not None else ()
        for attr, owner in held:
            if not hasattr(owner, "__dict__"):
                continue
            if name := next((n for n, v in vars(owner).items() if v is value), None):
                return f"runner.{attr}.{name}"
        # Each value with its path, by its id: held here, no other takes the id.
        paths = vars(self).setdefault("_attribute_paths", {})
        if id(value) not in paths:
            model = getattr(self.runner, "model", None)
            drafter = getattr(getattr(self.runner, "drafter", None), "model", None)
            trees = (("", model), ("runner.drafter.model.", drafter))
            found = next(
                (
                    prefix + (f"{path}.{name}" if path else name)
                    for prefix, tree in trees
                    if tree is not None
                    for path, module in tree.named_modules()
                    for name, v in vars(module).items()
                    if v is value and not isinstance(v, torch.nn.Module)
                ),
                None,
            )
            paths[id(value)] = value, found or self._reached(value)
        return paths[id(value)][1]

    def _reached(self, value) -> str | None:
        """`runner.<attr>.<name>...` where a chain of attributes from one of
        the runner's holds `value`, through objects that are no module, tensor,
        class, function or Python module, the shortest first; None where none
        does. A replay finds it again by those attributes (`referenced`)."""
        skipped = torch.nn.Module, torch.Tensor, type, types.ModuleType
        skipped += types.FunctionType, types.MethodType
        held = vars(self.runner).items() if self.runner is not None else ()
        queue, seen = [(f"runner.{attr}", owner) for attr, owner in held], set()
        for path, owner in queue:  # breadth first: the walk appends as it goes
            if id(owner) in seen or isinstance(owner, skipped):
                continue
            seen.add(id(owner))
            for name, v in getattr(owner, "__dict__", {}).items():
                if v is value:
                    return f"{path}.{name}"
                queue.append((f"{path}.{name}", v))
        return None

    def _reduced(self, value):
        """An object as pickle reduces it, its state a dict of attributes each
        contract-legal; anything else is refused by its type."""
        try:
            reduced = () if callable(value) else value.__reduce_ex__(2)
        except TypeError:  # an object pickle refuses
            reduced = ()
        if (
            len(reduced) < 3
            or reduced[0] is not copyreg.__newobj__
            or reduced[1] != (type(value),)
            or not isinstance(reduced[2] or {}, dict)
            or any(item is not None for item in reduced[3:])
        ):
            raise TypeError(
                f"a {type(value).__qualname__} is neither an argument value nor "
                "an object pickle reduces to its class and a dict of attributes"
            )
        state = reduced[2] or {}
        return Reduced(
            _class(value), tuple((k, self._arg(v)) for k, v in state.items())
        )

    def _layered(self, path):
        if self.layer is None:
            return path
        return re.sub(rf"\blayers\.{self.layer}\b", f"layers.{{{LAYER}}}", path)


class _Pinned(TorchDispatchMode):
    """What ATOM allocates with `pin_memory=True` where the recorder is off, as
    the runner is built and sizes its pools, held pinned (`_Recorder.pin`);
    nothing else is touched, a host array headed for the device among it."""

    def __init__(self, recorder):
        super().__init__()
        self.pin = recorder.pin

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        return self.pin(out) if (kwargs or {}).get("pin_memory") else out


def _coordinator(group_name: str) -> str:
    """The aiter coordinator (`tp:0`) whose device group torch names
    `group_name`, or the name as it is when none is: torch numbers groups in
    the order a process creates them, which the bench's ranks need not share."""
    from aiter.dist.parallel_state import _groups

    held = {g.device_group.group_name: k for k, r in _groups.items() if (g := r())}
    return held.get(group_name, group_name)


def _class(value) -> str:
    cls = type(value)
    return f"{cls.__module__}:{cls.__qualname__}"


def _patches(recorder):
    """What the step runs under besides the modes, as one stack of patches.

    * A raw Triton or FlyDSL launch goes to the driver below the dispatcher: it
      is told to the recorder and not launched. Triton's is taken at
      `JITFunction.run`, a warmup aside, and so is a direct `CompiledKernel`
      launch, and aiter's fast launcher takes Triton's ordinary path to it
      (`_ordinary_triton_launches`); FlyDSL's at `JitFunction.__call__` and at a
      `CompiledFunction`'s call, which `flyc.compile` maps to its jit function.
    * Each call of a launching function, its entry and its return, is told to
      the recorder through `sys.monitoring`, on those functions alone; a raise
      that unwinds a frame, on every function.
    * `CpuGpuBuffer.__init__` (ATOM's own) allocates its host side and that
      side's numpy view outside the fake mode, unpinned (pinning is a driver
      allocation); its device side is ATOM's `zeros_like`, faked. torch
      caches the constructors a default device places at their first call,
      made here before that patch: cached under it, they would leave every
      later `torch.zeros` of ATOM's on the host, not on the runner's device.
    * A host tensor ATOM asks to pin (that host side, `pin_memory=True`, a
      `pin_memory()` copy) is held pinned (`_Recorder.pin`), as `is_pinned`
      answers, and so is `torch.from_numpy` over a numpy view of one, which
      shares its bytes. `torch.tensor` and `torch.arange` build one unpinned
      where torch builds it, a `torch.tensor` for a device on the host and
      then copied there, as torch stages it: torch pins through the driver,
      and the fake mode refuses to pin an `arange`. Beside `out`, torch
      ignores `pin_memory`, and so does the capture.
    * A GDN prefill under ReplaySSM parks the cursors of its live state
      slots, a count of the device's slot indices no fake tensor holds: the
      host-staged indices state it (`_Recorder.counted`).
    * A real host tensor's values are read on the host, `tolist` as `numpy`;
      under a drafter, or where the recorder `lands` them (`_v41`), a device
      value copied to the host, which nothing computed, reads as zeros (a
      drafter's runner reads back the last step's MTP status and draft ids).
      Otherwise such a read raises.
    * ATOM's MoE wrappers run their bodies, not their fakes: inside are the
      collectives, the streams and the expert kernels. A two-batch-overlap
      micro-batch's MoE runs on one stream, as under overlap, where
      `tbo_active()` turns the dual-stream MoE off. aiter's comm-fused MoE
      runs as one leaf (`peers.comm_fused`).
    * The aiter fused-MoE leaves (`FUSED_MOES`) of a layer whose top-k ids
      aiter's table widens with its fused shared experts (`LEGACY_AITER`)
      state the layer's `top_k` and `fused_shared_experts`: the ids' width
      does not tell the router's columns from those.
    * The checkpoint's weights iterator yields nothing: ATOM's dummy load still
      runs it, which would open every shard, or download them for a hub name.
    * No KV connector is built (`get_kvconnector` answers none): under a P/D
      side's `--kv-transfer-config`, ATOM's KV allocation would start the
      worker's transfer engine and register the fake KV pool with it, which
      has no address. The config's other effects on the model stay, such as
      DeepSeek-V4's indexer cache in fp8.
    * A step ATOM splits into two micro-batches (`--enable-tbo`) is refused by
      name before its threads start: one graph cannot hold the two.
    * The step's DP exchange (`sync_dp_metadata`) runs on the host, outside
      the fake mode and the recorder: `decide` runs it on a group of one too,
      and reads its packed rows back as numpy.
    * aiter's top-k scratch sizes are host queries into a module built for a
      device, which a capture cannot load: each answers 0, and the scratch
      the call allocates holds one byte.
    * aiter's scratch caches key a buffer by the graph capture its stream is
      in, which they ask HIP: a capture's streams are in none.
    * A mono runner binds and builds its widths as its deployment does
      (`_mono`).
    * A forced acceptance (`--spec-decode-acceptance-length`) draws with a
      device generator seeded by its sampler's count of steps: the generator
      is a host one, the declared device having none, and the count stays at
      zero, so a decode's two contexts seed alike.
    * A data-parallel DSpark block shards its LM head over the group wherever
      ATOM's own gate takes the sharded head: ATOM shards it only at a row pad
      it measures on the device to keep the GEMM bit-identical
      (`dp_vocab_shard_pad.shard_gemm_pad`, ROCm/ATOM#3939), and a capture has
      no device. Pad 0 is exact, by the host alone, with no collective. That
      is a lower bound: on the card a shape may take zero rows on the GEMM's
      M, or, where no pad is exact, keep the replicated head.
    * DeepSeek-V4.1's Engram snapshot checks that a verify step's cursor
      candidates alias no history by their storages' addresses, which no
      fake holds: a fake storage's address is its own (`_cdata`), the one
      address of every view of it.
    """
    import flydsl
    import triton
    from aiter.ops import topk
    from aiter.ops.opus import pa_mqa_logits_mxfp4 as mxfp4
    from flydsl.compiler import jit_function as fly
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    from torch.utils import _device
    from torch.utils._python_dispatch import _disable_current_modes
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.jit import JITFunction

    from atom.model_loader import loader
    from atom.model_ops import (
        dp_vocab_shard_pad,
        module_dispatch_ops,
        moe,
        rejection_sampler,
    )
    from atom.model_ops.attentions import gdn_attn
    from atom.model_ops.engram.device import staging as engram_staging
    from atom.model_ops.fused_moe import comm_fused_moe
    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
    from atom.utils import CpuGpuBuffer, forward_context
    from atom.utils.tbo import ubatching
    from atom.utils.tbo.ubatch_wrapper import UBatchWrapper

    # aiter launches a FlyDSL kernel through generic launchers of its own:
    # `_run_compiled`, then, where its AOT cache is on, `aot_launch`'s binding
    # and `FlyDSLAotCache.launch`, which hold the kernel in their entries.
    # Their frames are the launch's, as FlyDSL's own are. aiter v0.1.32-44
    # keeps the last two in `aiter.aot.flydsl`; earlier ones, in `aiter.ops`.
    launchers = (
        "aiter.ops.flydsl.kernels.tensor_shim",
        "aiter.ops.flydsl.aot_launch",
        "aiter.ops.flydsl.aot_cache",
        "aiter.aot.flydsl.aot_launch",
        "aiter.aot.flydsl.aot_cache",
    )

    def origin(name):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:  # its package is not in this aiter
            return None
        return spec and spec.origin

    recorder.languages = (
        *(f"{pathlib.Path(m.__file__).parent}/" for m in (triton, flydsl)),
        *filter(None, map(origin, launchers)),
    )

    def run(kernel, *args, grid=None, warmup=False, **kwargs):
        if not warmup:  # a warmup compiles and launches nothing
            recorder.launch(f"triton.{kernel.__name__}", kernel)

    def compiled_kernel(kernel, *args):
        return lambda *a, **k: recorder.launch(f"triton.{kernel.name}", kernel)

    def jit_call(jit, *args, **kwargs):
        recorder.launch(f"flydsl.{jit.func.__name__}", jit)

    def compile_impl(jit, *args, compile_only=False, **kwargs):
        # flyc.compile launches the kernel as it compiles it, unless asked
        # to compile only; a call of what it returns launches it then.
        if not compile_only:
            jit(*args, **kwargs)
        return fly.CompiledFunction(None, jit)

    def compiled_call(compiled, *args):
        jit = compiled._keepalive
        if not isinstance(jit, fly.JitFunction):  # compiled before the capture
            raise ValueError(  # noqa: TRY004 - a refusal the CLI names
                f"a FlyDSL CompiledFunction of {getattr(jit, '_entry', jit)!r} "
                "compiled outside the capture: no jit function names its kernel"
            )
        recorder.launch(f"flydsl.{jit.func.__name__}", compiled, jit)

    init, zeros, numpy = CpuGpuBuffer.__init__, torch.zeros, torch.Tensor.numpy
    from_numpy, tensor, arange = torch.from_numpy, torch.tensor, torch.arange
    tolist = torch.Tensor.tolist
    attach = gdn_attn.GDNStateMixin._attach_replayssm
    fake_tolist, sync = FakeTensor.tolist, ubatching.sync_dp_metadata
    dual_stream = module_dispatch_ops._dual_stream_is_active

    def landed(tensor):
        if not (recorder.lands or getattr(recorder.runner, "drafter", None)):
            return tensor
        if isinstance(tensor, FakeTensor) and tensor.device.type == "cpu":
            with unset_fake_temporarily():
                return zeros(tensor.shape, dtype=tensor.dtype)
        return tensor

    def host_tolist(tensor):
        tensor = landed(tensor)
        if isinstance(tensor, FakeTensor):
            return fake_tolist(tensor)
        with unset_fake_temporarily():
            return tolist(tensor)

    def host_zeros(*size, pin_memory=False, **kwargs):
        if torch.device(kwargs.get("device") or "cpu").type != "cpu":
            return zeros(*size, **kwargs)
        with unset_fake_temporarily():
            out = zeros(*size, **kwargs)
        return recorder.pin(out) if pin_memory else out

    def host_numpy(tensor, *args, **kwargs):
        with unset_fake_temporarily():
            return numpy(tensor, *args, **kwargs)

    def host_from_numpy(array):
        out, base = from_numpy(array), array.base
        while hasattr(base, "base"):  # past the views, to what holds the bytes
            base = base.base
        held = isinstance(base, torch.Tensor) and recorder.pinned(base)
        return recorder.pin(out) if held else out

    def staged(build, moves):
        def call(*args, **kwargs):
            if not kwargs.get("pin_memory") or kwargs.get("out") is not None:
                return build(*args, **kwargs)
            del kwargs["pin_memory"]
            with recorder.quiet():  # the device torch builds it on, index and all
                device = torch.empty(0, device=kwargs.get("device")).device
            if device.type == "cpu" or not moves:
                out = build(*args, **kwargs)
                return recorder.pin(out) if device.type == "cpu" else out
            grad = kwargs.pop("requires_grad", False)
            out = recorder.pin(build(*args, **{**kwargs, "device": "cpu"}))
            out = torch.ops.aten._to_copy.default(out, device=device)  # as torch's
            return out.requires_grad_() if grad else out

        return call

    def staged_init(self, *args, **kwargs):
        with (
            patch.object(torch, "zeros", host_zeros),
            patch.object(torch.Tensor, "numpy", host_numpy),
        ):
            init(self, *args, **kwargs)

    def micro_batches(*args, **kwargs):
        raise ValueError(
            f"{recorder.shape} runs two micro-batches under --enable-tbo, which "
            "one op_graph cannot hold"
        )

    def one_stream_in_micro_batch(moe, num_tokens):
        return not recorder.shape.micro_batch and dual_stream(moe, num_tokens)

    def moe_forward(hidden_states, router_logits, layer_name):
        layer = recorder.contexts[layer_name]
        if layer.expert_layout.mode is not SharedExpertMode.LEGACY_AITER:
            return moe.moe_forward(hidden_states, router_logits, layer_name)
        shared = layer.num_fused_shared_experts
        counts = ("top_k", layer.top_k), ("fused_shared_experts", shared)
        stated = recorder.stated | dict.fromkeys(FUSED_MOES, counts)
        with patch.object(recorder, "stated", stated):
            return moe.moe_forward(hidden_states, router_logits, layer_name)

    def host_sync(**kwargs):
        # Outside every mode: host arithmetic, not the step's device work.
        with _disable_current_modes():
            return sync(**kwargs)

    def replayssm(builder, md, num_reqs, is_prefill):
        staged = builder.non_spec_state_indices_tensor.np[:num_reqs]
        live = int((staged >= 0).sum()) if is_prefill else None
        with patch.object(recorder, "counted", live):
            return attach(builder, md, num_reqs, is_prefill)

    snapshot, data_ptr = engram_staging.engram_snapshot, torch.UntypedStorage.data_ptr

    def own_address(storage):
        return storage._cdata if storage.device.type == "meta" else data_ptr(storage)

    def engram_snapshot(*args, **kwargs):
        with patch.object(torch.UntypedStorage, "data_ptr", own_address):
            return snapshot(*args, **kwargs)

    _device._device_constructors()  # cached while the constructors are torch's
    unpatched = [
        (fly.JitFunction, "__call__", fly.JitFunction.__call__),
        (fly, "_compile_impl", fly._compile_impl),
        (fly.CompiledFunction, "__call__", fly.CompiledFunction.__call__),
    ]
    stack = contextlib.ExitStack()
    for owner, name, value in (
        (JITFunction, "run", run),
        (CompiledKernel, "run", property(compiled_kernel)),
        (CompiledKernel, "__getitem__", compiled_kernel),
        (fly.JitFunction, "__call__", jit_call),
        (fly, "_compile_impl", compile_impl),
        (fly.CompiledFunction, "__call__", compiled_call),
        (CpuGpuBuffer, "__init__", staged_init),
        (ubatching, "sync_dp_metadata", host_sync),
        (gdn_attn.GDNStateMixin, "_attach_replayssm", replayssm),
        (torch.Tensor, "tolist", host_tolist),
        (torch.Tensor, "pin_memory", lambda t, *a, **k: recorder.pin(t.clone())),
        (torch.Tensor, "is_pinned", lambda t, *a, **k: recorder.pinned(t)),
        (torch, "from_numpy", host_from_numpy),
        (torch, "tensor", staged(tensor, moves=True)),
        (torch, "arange", staged(arange, moves=False)),
        (FakeTensor, "tolist", host_tolist),
        (torch.Tensor, "numpy", lambda t, *a, **k: host_numpy(landed(t), *a, **k)),
        (loader, "safetensors_weights_iterator", lambda *a, **k: iter(())),
        (forward_context, "get_kvconnector", lambda *a, **k: None),
        (UBatchWrapper, "_run_ubatches", micro_batches),
        (topk, "topk_ob_workspace_size", lambda *a: 0),
        (topk, "topk_mb_workspace_size", lambda *a: 0),
        (mxfp4, "_instances", driverless.mqa_logits_instances),
        *_in_no_graph_capture(),
        *_ordinary_triton_launches(),
        # Where FusedMoE.forward calls it: the op's eager caller, which holds
        # the op itself, so replacing `torch.ops.aiter.moe_forward` reaches no
        # call and breaks the op's own dispatch.
        (moe, "moe_forward_op", moe_forward),
        (
            torch.ops.aiter,
            "maybe_dual_stream_forward",
            module_dispatch_ops.maybe_dual_stream_forward,
        ),
        (module_dispatch_ops, "_dual_stream_is_active", one_stream_in_micro_batch),
        (rejection_sampler, "_synthetic_generator", lambda device: torch.Generator()),
        (
            dp_vocab_shard_pad,
            "_exact_pads",
            lambda *a: [pad == 0 for pad in dp_vocab_shard_pad.PAD_CANDIDATES],
        ),
        (dp_vocab_shard_pad, "group_min_each", lambda values, group: values),
        (engram_staging, "engram_snapshot", engram_snapshot),
        *peers.comm_fused(recorder, comm_fused_moe),
        *_mono(recorder, unpatched),
    ):
        stack.enter_context(patch.object(owner, name, value))
    steps = property(lambda sampler: 0, lambda sampler, step: None)
    sampler = rejection_sampler.RejectionSampler
    stack.enter_context(patch.object(sampler, "_synthetic_step", steps, create=True))
    stack.enter_context(_entries(recorder))
    return stack


def _in_no_graph_capture():
    """aiter's query of the graph capture a stream is in, answering none, as
    `(owner, name, value)` patches: none where aiter asks no such question."""
    if importlib.util.find_spec("aiter.utility.graph_alloc") is None:
        return ()
    from aiter.utility import graph_alloc

    return ((graph_alloc, "_capture_id", lambda stream: None),)


def _ordinary_triton_launches():
    """aiter's fast launcher (ROCm/aiter#8061), which ATOM's deferred decode
    ids and KV-index kernels launch through (#3851), sent the ordinary way, to
    `JITFunction.run`, as `(owner, name, value)` patches: its own path binds
    the compiled kernel past `run` and asks the Triton driver for the current
    device, which a device-free capture has none of. None where aiter has no
    fast launcher."""
    if importlib.util.find_spec("aiter.ops.triton.utils.fast_launch") is None:
        return ()
    from aiter.ops.triton.utils import fast_launch

    return ((fast_launch, "_BYPASS", True),)


def _mono(recorder, unpatched):
    """What a mono runner's bind and step kernel builds run under the capture,
    as `(owner, name, value)` patches; `unpatched` are FlyDSL's entries before
    `_patches` replaced them.

    Every rank of a capture is this one: the TP votes run on the host, outside
    the fake mode and the recorder, and agree with this rank, and the peer
    buffer is one of the sizes the runner asks for on the declared device
    (`driverless.PeerBuffer`), as is each uncached scratch a bind or a build
    takes, and the V4.1 standalone indexer's workspace, which the model's
    installation allocates (`IndexerWorkspace`, upstream PR 4117)
    (`driverless.uncached_bytes`); a peer embedding's every shard address
    is this rank's (`driverless.PeerView`), and a dual area's copy word is
    declared (`driverless.scratch_word`); a step begin's clear is checked but
    for where its every-step ranges lie (`clear_checked`), and V4.1's K2a
    arguments are not checked for a KV plane at address 0, where a fake
    tensor's address always is (`check_kv_planes`); the draft context
    launch takes its cache's window layer ids as checked (`window_checked`).
    A step's kernels (`StepKernels`) compile for real, compile-only at the
    declared arch through `unpatched`, and the build gate reads their
    binaries as the deployment's does. A refusal the deployment makes too, a
    bind check's `MonoUnsupported` or a build the gate refuses (a kernel that
    addresses scratch), leaves the original path to trace and is told to
    `recorder.declined` by every step it turns away; any other bind or build
    failure is refused by name.
    """
    from torch.utils._python_dispatch import _disable_current_modes

    from atom.distributed import group_agreement
    from atom.model_ops import peer_embedding
    from atom.models.deepseek_v41.mono import indexer_workspace
    from atom.models.deepseek_v41.mono.draft_ctx_launch import MonoDraftContext
    from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
    from atom.mono.runtime import (
        code_objects,
        consensus,
        lifecycle,
        numa,
        route,
        step_kernels,
        uncached,
    )
    from atom.mono.runtime import kernels as mono_kernels
    from atom.mono.runtime import step_begin as begin
    from atom.mono.runtime.compile import compile_kernels

    agree, most = group_agreement.group_agree, group_agreement.group_max
    init, ready = route.LazyRunner.__init__, route.LazyRunner.ready
    prepare = step_kernels.StepKernels.prepare
    check_clear = begin.check_clear
    draft_args = MonoDraftContext._args
    refused = {}  # each refusal, by its runner and step (None for a bind)

    def window_checked(self, taps, positions, cache, step, peers):
        """The draft context launch's arguments, `cache` taken as one whose
        window layer ids were checked: they are the cache's arange over its
        layers taken at the launch's own layer ids, so they are those ids,
        and a fake tensor holds no values to read them by."""
        self._checked.add(cache)
        return draft_args(self, taps, positions, cache, step, peers)

    def clear_checked(peer_at, peer_bytes, peer_n, ranges, epoch_off, every):
        """`check_clear` but for where the every-step ranges lie against the
        peer data and each other: a fake tensor's address is 0, so only the
        deployment can say. Their count and sizes are checked here. A leaf's
        replay rebuilds the scratch ranges, a list, as a tuple."""
        assert len(every) <= begin.EVERY_STEP, every
        assert all(n % begin.ZERO_ALIGN == 0 for _, n in every), every
        check_clear(peer_at, peer_bytes, peer_n, list(ranges), epoch_off, [])

    def host_agree(ok, group):
        with _disable_current_modes():
            return agree(ok, group)

    def host_max(value, group):
        with _disable_current_modes():
            return most(value, group)

    def driverless_scratch():
        """Each loaded module's `uncached_bytes`, ATOM's ctypes HIP allocation,
        as `driverless.uncached_bytes`, and its `scratch_word`, the NUMA
        calibration of a dual area, as `driverless.scratch_word`: a runner
        module binds each name at its import, so the name is replaced where
        each one holds it."""
        held = contextlib.ExitStack()
        for name, real in (
            ("uncached_bytes", uncached.uncached_bytes),
            ("scratch_word", numa.scratch_word),
        ):
            for module in list(sys.modules.values()):
                if getattr(module, "__dict__", {}).get(name) is real:
                    held.enter_context(
                        patch.object(module, name, getattr(driverless, name))
                    )
        return held

    def bound(create, lazy):
        try:
            with driverless_scratch():
                return create()
        except consensus.MonoUnsupported as why:
            if why.__cause__ is not None:  # a failure `bind_agreed` converted
                raise ValueError(
                    f"{lazy.what} failed to bind: {why}"
                ) from why.__cause__
            refused[lazy, None] = {"runner": lazy.what, "width": None, "why": str(why)}
            raise

    def lazy(self, create, what):
        init(self, functools.partial(bound, create, self), what)

    def turned_away(self, rows, *shape):
        held = ready(self, rows, *shape)
        if (self, None) in refused:  # no step of a runner whose bind refused is mono
            recorder.declined.append(refused[self, None])
        return held

    def built(self, step):
        new = step not in self._held and step not in self._refused
        held = building(self, step) if new else prepare(self, step)
        if not held:  # the step takes the original path
            recorder.declined.append(refused[self, step])
        return held

    def building(self, step):
        failed, scratch, gated = [], [], []

        def noted(fn):
            def call(*args):
                try:
                    return fn(*args)
                except Exception as error:
                    failed.append(error)
                    raise

            return call

        def real():
            """FlyDSL's own entries at the declared arch, outside the fake
            mode: the deployment's binaries, compiled without a launch."""
            stack = contextlib.ExitStack()
            for owner, name, value in unpatched:
                stack.enter_context(patch.object(owner, name, value))
            stack.enter_context(patch.dict(os.environ, ARCH=device_arch()))
            stack.enter_context(_disable_current_modes())
            return stack

        def compiled(kernels):
            with real():
                launchers = compile_kernels(kernels)
                scratch.extend(map(code_objects.used_scratch_bytes, launchers))
            logger.info(
                "%s: %d width-%s kernels compiled at %s, scratch %s B a lane",
                *(self._what, len(launchers), step, device_arch(), scratch),
            )
            return launchers

        code = self._compiled_code

        def gate_refusal(key):
            with real():
                why = code.gate_refusal(key)
            if why:
                gated.append(why)
            return why

        def kernel_names(launcher):
            with real():
                return code.kernel_names(launcher)

        # The build gate and the kernel names, read off the real binaries.
        gate = types.SimpleNamespace(
            gate_refusal=noted(gate_refusal), kernel_names=noted(kernel_names)
        )
        with contextlib.ExitStack() as noting:
            noting.enter_context(
                patch.object(self, "_kernels_of", noted(self._kernels_of))
            )
            noting.enter_context(patch.object(self, "_compiled_code", gate))
            for name in ("launcher", "abi"):
                noting.enter_context(
                    patch.object(mono_kernels, name, noted(getattr(mono_kernels, name)))
                )
            noting.enter_context(
                patch.object(step_kernels, "compile_kernels", noted(compiled))
            )
            noting.enter_context(driverless_scratch())
            try:
                held = prepare(self, step)
            except Exception as error:  # a fault naming the step's kernels
                raise ValueError(
                    f"{self._what} declined its width-{step} kernels: {error!r}"
                ) from error
        if failed or not (held or gated):
            why = repr(failed[0]) if failed else "the build gate refused no kernel"
            raise ValueError(
                f"{self._what} declined its width-{step} kernels: {why}"
            ) from (failed[0] if failed else None)
        if not held:  # the build gate refuses, as the deployment's does
            why = (
                f"a kernel needs {max(scratch)} B of scratch a lane"
                if any(scratch)
                else gated[0]
            )
            refused[self, step] = {"runner": self._what, "width": step, "why": why}
        return held

    return (
        # Upstream's `group_agree` and `group_max`, where the mono runtime
        # binds them and where a caller imports them at its call.
        (consensus, "group_agree", host_agree),
        (step_kernels, "group_agree", host_agree),
        (step_kernels, "group_max", host_max),
        (group_agreement, "group_agree", host_agree),
        (group_agreement, "group_max", host_max),
        (lifecycle, "PeerBuffer", driverless.PeerBuffer),
        (peer_embedding, "PeerView", driverless.PeerView),
        (route.LazyRunner, "__init__", lazy),
        (route.LazyRunner, "ready", turned_away),
        (step_kernels.StepKernels, "prepare", built),
        (begin, "check_clear", clear_checked),
        (k2a, "check_kv_planes", lambda args, selects, kv_fp8: None),
        (indexer_workspace, "uncached_bytes", driverless.uncached_bytes),
        (MonoDraftContext, "_args", window_checked),
    )


@contextlib.contextmanager
def _entries(recorder):
    """`recorder.enter` and `recorder.leave` on each call of the functions it
    turns `sys.monitoring`'s events on for, and `recorder.unwind` on every
    frame a raise unwinds (an event no single function can take), under a
    free tool id."""
    monitoring = sys.monitoring
    events = monitoring.events
    recorder.tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    monitoring.use_tool_id(recorder.tool, "compass capture")
    monitoring.register_callback(recorder.tool, events.PY_START, recorder.enter)
    monitoring.register_callback(recorder.tool, events.PY_RETURN, recorder.leave)
    monitoring.register_callback(recorder.tool, events.PY_UNWIND, recorder.unwind)
    monitoring.set_events(recorder.tool, events.PY_UNWIND)
    try:
        yield
    finally:
        for code in recorder.launchers:
            monitoring.set_local_events(recorder.tool, code, 0)
        monitoring.set_events(recorder.tool, 0)
        for event in (events.PY_START, events.PY_RETURN, events.PY_UNWIND):
            monitoring.register_callback(recorder.tool, event, None)
        monitoring.free_tool_id(recorder.tool)


def _v4_attention(v4, recorder):
    """DeepSeek-V4's attention op runs its body, not its fake, so its kernels
    are leaves of their own, as a real step runs it: the capture's batch is a
    dummy run, which the body would skip. The indexer's score and top-k stays
    one leaf: its FP4 kernels launch through aiter's own launcher, which no
    patch here intercepts.

    The attention leaves (`V4_ATTENTIONS`) and the bf16 cache's prefill attention,
    whose operator is V4.1's (`V41_ATTENTION`), state the layer's
    `window_size`, `compress_ratio` and `index_topk` (None when it has no
    indexer), and the indexer's and the fused QK-norms (`V4_QKNS`) its
    `compress_ratio`, none of which they are passed: read off the layer
    `layer_name` names.
    """
    from atom.utils.forward_context import get_forward_context

    def body(x, positions, layer_name):
        layer = recorder.contexts[layer_name]
        top = layer.indexer and layer.indexer.index_topk
        ratio = (("compress_ratio", layer.compress_ratio),)
        geometry = (("window_size", layer.window_size), *ratio, ("index_topk", top))
        stated = {
            **dict.fromkeys((V4_INDEXER, *V4_QKNS), ratio),
            **dict.fromkeys((*V4_ATTENTIONS, V41_ATTENTION), geometry),
        }
        with (
            patch.object(recorder, "stated", stated),
            patch.object(get_forward_context().context, "is_dummy_run", False),
        ):
            return v4.v4_attention_with_output(x, positions, layer_name)

    return patch.object(torch.ops.aiter, "v4_attention_with_output", body)


def _implementation(name):
    """A call of aiter's guarded op `name` that runs the body ATOM wrote, not
    its fake: aiter registers the body as the op's kernel for both device
    keys, and the CPU one, called directly, takes fake tensors as they are."""
    op = getattr(torch.ops.aiter, name).default
    return functools.partial(
        op.redispatch, torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
    )


def _v41(recorder, hf):
    """DeepSeek-V4.1's guarded ops of `V41_OPENED` run their bodies, not their
    fakes, on a real step's batch: V4.1 serves a dummy run as idle padding.
    Its state cursors, read back to the host, read zeros, and the check that
    each request's state is where the scheduler put it has no values to
    judge.

    Its sparse attention (`V41_ATTENTION`, `V41_FP8_ATTENTION`,
    `V41_FUSED_ATTENTION`, or one of `V4_ATTENTIONS` ATOM runs in their
    place) states the layer's `window_size`,
    `compress_ratio` and `index_topk` (None where it compresses nothing), and
    its indexer's scorers (`V41_SCORERS`) the `compress_ratio` and
    `index_candidates`, the most entries it scores where an earlier layer
    chose its candidates, else None: read off the layer `layer_name` names
    and the model's config `hf`. Its index keys' RoPE (`V41_ROPE`) states
    their indexer's `compress_ratio`; its query's, on the step's positions
    at every ratio, states none. Its top-k (`V41_TOPKS`) states the scorers'
    `compress_ratio`. A DSpark draft's attention, the same kernels over each
    row's window and its block (`draft_attention`, two sources since upstream
    b7b5ec3f2), states the `window_size` and no compression.
    """
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.models.deepseek_v41.attention import Indexer

    bodies = {name: _implementation(name) for name in V41_OPENED}
    attend, project_keys = bodies["v41_attention"], Indexer.project_keys

    def attention(hidden, layer_name, *args, **kwargs):
        attn = recorder.contexts[layer_name][0].attn
        ratio, ix = attn.spec.ratio, attn.indexer
        top = hf.index_topk if ratio else None
        chosen = ix is not None and attn.spec.candidate_source is not None
        candidates = ix.topk_blocks * ix.block_size if chosen else None
        geometry = ("window_size", hf.sliding_window), ("compress_ratio", ratio)
        scored = ("compress_ratio", ratio), ("index_candidates", candidates)
        stated = {
            **dict.fromkeys(
                (V41_ATTENTION, V41_FP8_ATTENTION, V41_FUSED_ATTENTION) + V4_ATTENTIONS,
                (*geometry, ("index_topk", top)),
            ),
            **dict.fromkeys(V41_SCORERS, scored),
            **dict.fromkeys(V41_TOPKS, scored[:1]),
        }
        with patch.object(recorder, "stated", stated):
            return attend(hidden, layer_name, *args, **kwargs)

    def keys(indexer, *args):
        ratio = {V41_ROPE: (("compress_ratio", indexer.spec.ratio),)}
        with patch.object(recorder, "stated", recorder.stated | ratio):
            return project_keys(indexer, *args)

    window = ("window_size", hf.sliding_window), ("compress_ratio", 0)
    drafted = dict.fromkeys(
        (V41_ATTENTION, V41_FP8_ATTENTION, *V4_ATTENTIONS),
        (*window, ("index_topk", None)),
    )

    def draft(attend):
        def call(*args, **kwargs):
            with patch.object(recorder, "stated", recorder.stated | drafted):
                return attend(*args, **kwargs)

        return call

    bodies["v41_attention"] = attention
    recorder.lands = True
    stack = contextlib.ExitStack()
    for name, body in bodies.items():
        stack.enter_context(patch.object(torch.ops.aiter, name, body))
    stack.enter_context(
        patch.object(PagedAttentionCache, "_report_stale_state", lambda *a: None)
    )
    stack.enter_context(patch.object(Indexer, "project_keys", keys))
    # Loaded where the runner built a DSpark drafter.
    if (dspark := sys.modules.get("atom.models.deepseek_v41.dspark")) is not None:
        for name in ("draft_attention", "draft_attention_fp8"):
            stack.enter_context(
                patch.object(dspark, name, draft(getattr(dspark, name)))
            )
    return stack


def _engram(builder, recorder):
    """DeepSeek-V4.1's Engram preparer on its metadata `builder`, built as a
    start that reads the checkpoint builds it, over stand-ins for what a
    capture reads none of: each step then runs ATOM's staging, the n-gram
    hashing, the UVA gather of every Engram layer's rows and, at TP above one,
    their all-gather, each its own leaves.

    A capture loads no checkpoint (`--load_dummy`), so ATOM builds no preparer.
    Here its hash mapping is the config's, over a compressed vocabulary of
    zeros where the tokenizer's would be; each table is the config's rows on
    the meta device, and this rank's shard of them is held as fake bytes
    where ATOM holds it, page-locked on the host (or in HBM), at device
    address 0. No value of either reaches a leaf: the gather's leaf names the
    gather by its attributes from the runner (`_Recorder._held`), which a
    measuring runner holds over its own page-locked tables.

    ATOM forks a prefill's lookup onto the staging's side stream, which the
    first Engram layer joins, and no `Par` crosses a layer's edge: the
    staging's stream is the compute stream here, so the lookup is priced in
    line. A step pays most of its span anyway, as the compute stream's kernels
    wait for the CUs its grid holds: in a traced DPA4 c128 window at the
    uncapped grid, each prefill's gather overlapped write_stream_state for
    82% of its span (9 ms beside 10.9 ms; 5 us alone) and the next kernel for
    the rest. A lookup ATOM runs on the host, its device staging off, is
    refused.
    """
    from atom.model_ops.engram import host_memory
    from atom.model_ops.engram.device import uva
    from atom.model_ops.engram.device.runtime import EngramInputPreparer, EngramUva
    from atom.model_ops.engram.host import EngramHost, EngramPrefetcher
    from atom.model_ops.engram.mapping import (
        CompressedTokenizer,
        EngramConfig,
        NgramHashMapping,
    )
    from atom.model_ops.engram.tables import HostEmbeddingTable

    # another model's builder holds no preparer to build
    if getattr(builder, "engram", True) is not None:
        return
    hf = builder.config
    if not hf.engram_layer_ids:
        return
    config = EngramConfig.from_hf(hf.to_dict())
    vocab = CompressedTokenizer.__new__(CompressedTokenizer)
    vocab.lookup_table = numpy.zeros(hf.vocab_size, numpy.int64)
    vocab.num_new_token = config.compressed_vocab_size
    mapping = NgramHashMapping(config, vocab)
    tables = {
        layer: HostEmbeddingTable(
            torch.empty(rows, config.head_dim, dtype=torch.bfloat16, device="meta"),
            rows,
            config.head_dim,
        )
        for layer, rows in zip(config.layer_ids, config.num_embeddings)
    }

    def pinned(sources, share=None):  # page-locked on the host
        return tuple(recorder.pin(torch.empty_like(s, device="cpu")) for s in sources)

    def placed(sources, device):  # in HBM (ATOM_ENGRAM_UVA_HBM)
        return tuple(torch.empty_like(s, device=device) for s in sources)

    with (
        patch.object(host_memory, "pin_rows", pinned),
        patch.object(host_memory, "to_device", placed),
        patch.object(uva, "shard_device_address", lambda shard: 0),
    ):
        host = EngramHost(
            EngramPrefetcher(mapping, tables),
            builder.max_num_batched_tokens,
            config.num_hash_heads,
            config.head_dim,
            builder.device,
            device_lookup=EngramUva,
        )
    if host.overlap is None:
        host.shutdown()
        raise ValueError(
            "DeepSeek-V4.1's Engram lookup runs on the host here (ATOM_ENGRAM_UVA "
            "or ATOM_ENGRAM_OVERLAP off): a capture stages its device staging alone"
        )
    host.overlap.stream = torch.cuda.current_stream(builder.device)
    builder.engram = EngramInputPreparer(mapping, host)


def _build_runner(config, fake_mode):
    """ATOM's `ModelRunner`, built in the mode in the model's dtype, which it
    leaves torch's default for the steps, as ATOM's runner does.

    The group already exists at its width, warmup would run a forward of its
    own, the checkpoint is ATOM's empty dummy (built and post-processed, no
    shard opened, under `_patches`), the declared device's memory is all
    free, and the graphs' keys state the quantization pinned as the target's
    build leaves it, before ATOM builds the drafter (`pin_quantization`).
    Its GPU forward timer is off whatever the environment sets, a simulated
    server's included: a capture's events have no elapsed time to time a
    forward by.
    """
    from aiter.ops import attention

    from atom.model_engine.model_runner import DeviceMemoryReadings, ModelRunner
    from atom.utils import h2d
    from compass.engines.atom.run.step_grid import pin_quantization

    # aiter sizes MLA's metadata for the arch its C++ planner reads off the
    # device through HIP; the declared device answers, for every later step too.
    attention._mla_cpp_gpu_arch = lambda index: (
        torch.cuda.get_device_properties(index).gcnArchName
    )

    class _CapturedRunner(ModelRunner):
        def _setup_device_and_distributed(self, rank, config):
            self.device = torch.device("cuda:0")

        def _build_and_load_model(self, config, model_class, device):
            model = super()._build_and_load_model(config, model_class, device)
            pin_quantization(config)
            return model

        def _maybe_warmup(self):
            return

        def _read_device_memory(self):
            total = torch.cuda.get_device_properties(0).total_memory
            return DeviceMemoryReadings(total, total, 0, 0)

    from atom.utils import packed_h2d

    # A fake tensor has no address: the alias check sees each buffer empty.
    # Nor host bytes: packed H2D (upstream's `packed_h2d.PackedCopy`) maps its
    # pinned staging as numpy, so each group keeps the direct transport it
    # falls back to on any device packing cannot serve. Built in the inference
    # mode its steps run in, so their views of its weights and buffers keep
    # the keys of what they view.
    with (
        fake_mode,
        patch.object(h2d, "_range", lambda t: (0, 0)),
        patch.object(
            packed_h2d.PackedCopy,
            "create",
            classmethod(
                lambda cls, members, device: (None, "a capture packs no bytes")
            ),
        ),
        torch.inference_mode(),
    ):
        runner = _CapturedRunner(0, config)
    runner.gpu_forward_metrics = None
    return runner


def _drafter(runner, recorder):
    """The width of `runner`'s drafter and its models, none without one. Its
    step is cut where the parity record stamps it: its target's work ends at
    `forward_done_event` on a step that samples, else where the drafter's
    draft-KV pass starts, under DP its propose. A block drafter runs its
    draft-KV pass before `forward_done_event` on a step that samples, between
    the target's forward and its sampling: it is cut at both its ends."""
    drafter = getattr(runner, "drafter", None)
    if drafter is None:
        return 0, []
    done, draft_kv = runner.forward_done_event, drafter.compute_draft_kv
    done.record = lambda *a: (recorder.cut(), driverless.Event.record(done, *a))
    propose, block = runner.propose_draft_token_ids, drafter.is_block_drafter

    def compute_draft_kv(*args, **kwargs):
        if not recorder.output:
            recorder.cut()
        elif block:
            recorder.cut(KV)
            out = draft_kv(*args, **kwargs)
            recorder.cut(KV)
            return out
        return draft_kv(*args, **kwargs)

    def propose_draft_token_ids(*args, **kwargs):
        if not recorder.output:
            recorder.cut()
        return propose(*args, **kwargs)

    drafter.compute_draft_kv = compute_draft_kv
    runner.propose_draft_token_ids = propose_draft_token_ids
    return drafter.mtp_k, [drafter.model]


def _latent(models) -> dict:
    """What an MLA attention leaf and its indexer's each state, by the key their
    call names their layer with: as `modules`, the step roofline's `Module`s of
    what the leaf runs (`run.modules.walk`), each by its fields off their default.
    The leaf is passed no head count, no-rope width, or format of the projections
    it runs. Each attention is walked apart, so that no field names its layer. One
    the walk does not classify is stated too, for the pricing to refuse."""
    from compass.cost.work import UNCLASSIFIED, Module
    from compass.engines.atom.run.modules import walk

    def given(m):
        held = ((f, getattr(m, f.name)) for f in dataclasses.fields(Module))
        return tuple((f.name, value) for f, value in held if value != f.default)

    stated = {}
    holders = (m for model in models for m in model.modules())
    for holder, attn in ((h, a) for h in holders for a in h.children()):
        if not getattr(attn, "use_mla", False):
            continue
        impl, indexer = attn.impl, attn.indexer
        runs = attn, impl.rotary_emb, impl.q_proj, impl.kv_b_proj, impl.o_proj
        leaves = {attn.layer_name: runs}
        if indexer is not None:
            leaves[indexer.k_cache.prefix] = (indexer,)
        tree = torch.nn.ModuleDict({"attention": holder})
        found, names = walk(tree), {id(m): n for n, m in tree.named_modules()}
        for key, modules in leaves.items():
            own = {names.get(id(m)) for m in modules}
            own = [
                given(m)
                for m in found
                if m.kind == UNCLASSIFIED or m.name.removesuffix(".topk") in own
            ]
            stated[key] = (("modules", tuple(own)),)
    return stated


def _parts(items):
    """A traced step's `items` by part, each its own graph: the target's, a
    block drafter's draft-KV pass between its two marks on a step that
    samples (`KV`), and the drafter's work after the first cut, a later cut
    in it (a DP middle chunk's propose after its draft-KV pass) dropped."""
    at = next((i for i, (_, item) in enumerate(items) if item is CUT), None)
    parts = [(False, items if at is None else items[:at])]
    if marks := [i for i, (_, item) in enumerate(parts[0][1]) if item is KV]:
        (start, end), target = marks, parts[0][1]
        parts = [(False, target[:start] + target[end + 1 :])]
        parts.append((KV, target[start + 1 : end]))
    if at is not None:
        parts.append((True, [item for item in items[at + 1 :] if item[1] is not CUT]))
    return parts


def _weights(model):
    """Every tensor the model holds: parameters, buffers and tensor attributes."""
    for module in model.modules():
        held = [*module._parameters.values(), *module._buffers.values()]
        for value in [*held, *vars(module).values()]:
            if isinstance(value, torch.Tensor):
                yield value


def _batch(
    shape, block_size, context=1, output=True, drafts=0, stateful=False, real=False
):
    """`shape.seqs` sequences of `shape.tokens` new tokens between them, the
    first `tokens % seqs` one longer, each in blocks of its own; and the
    blocks they take. A decode sequence holds `context` tokens, and under a
    drafter of `drafts` tokens verifies that many more, as ATOM's scheduler
    schedules it, or the `verifies` its shape states. Unless `output`,
    every prefill sequence is a middle chunk,
    so the step samples nothing. Under a drafter a prefill row states its next
    token, -1 where the step samples it, as ATOM's scheduler states it. A
    `stateful` model's sequence holds a state slot of its own, as ATOM's block
    manager gives one to a model with per-request cache. The step is a dummy
    run unless it has a drafter or is `real`."""
    from atom.model_engine import sequence
    from atom.model_engine.scheduler import ScheduledBatch

    drafter, prefill = bool(drafts), shape.phase == "prefill"  # noqa: F811
    drafts = 0 if prefill else drafts if shape.verifies is None else shape.verifies
    shape = shape if prefill else shape._replace(seqs=shape.tokens)
    per, extra = divmod(shape.tokens, shape.seqs)
    counts = [per + (i < extra) + drafts for i in range(shape.seqs)]
    seqs, blocks = {}, 0
    for index, count in enumerate(counts):
        held = context + drafts if shape.phase == "decode" else count
        # An id of 0 would draw one from the class counter instead.
        seq = sequence.Sequence([0] * held, block_size=block_size, id=index + 1)
        seq.status = sequence.SequenceStatus.RUNNING
        seq.type = sequence.SequenceType[shape.phase.upper()]
        seq.num_cached_tokens = held - count
        taken = -(-held // block_size)
        seq.block_table = sequence.new_block_table(list(range(blocks, blocks + taken)))
        if stateful:  # its own committed state slot, as the block manager gives it
            seq.has_per_req_cache, seq.state_slots = True, [index]
        seqs[seq.id], blocks = seq, blocks + taken
    batch = ScheduledBatch(
        seqs=seqs,
        num_scheduled_tokens=numpy.array(counts, dtype=numpy.int32),
        total_tokens_num=sum(counts),
        total_seqs_num=shape.seqs,
        **{f"total_tokens_num_{shape.phase}": sum(counts)},
        **{f"total_seqs_num_{shape.phase}": shape.seqs},
        # ATOM scores drafts, and writes a prefill's draft KV, only on a step
        # that is not a dummy run.
        is_dummy_run=not (drafter or real),
        is_final_chunk=None if output else [False] * shape.seqs,
        next_token_ids=(
            [-1 if output else 0] * shape.seqs if drafter and prefill else None
        ),
        num_spec_step=drafts,
        scheduled_spec_decode_tokens={
            i: numpy.zeros(drafts, dtype=numpy.int32) for i in seqs
        },
    )
    return batch, blocks


def _affine(shape: str, first, second):
    """`first`, a decode step traced at the first of `CONTEXTS`, each integer
    argument that differs in `second`, the step at the second, as an
    `ir.Affine`; refused by operator and slot when it is not affine, and when
    the two differ otherwise."""
    (c0, c1), out = CONTEXTS, []

    def bind(name, slot, u, v):
        if u == v:
            return u
        slope, rest = divmod(v - u, c1 - c0) if type(u) is type(v) is int else (0, 1)
        if rest:
            raise ValueError(
                f"{name} at {shape} takes {slot}={u!r} at context {c0} and {v!r} "
                f"at {c1}: not affine in the context"
            )
        return ir.Affine(slope, u - slope * c0)

    if len(first) != len(second):
        raise ValueError(
            f"{shape} dispatches {len(first)} operators at context {c0} and "
            f"{len(second)} at {c1}"
        )
    for (layer, a), (other, b) in zip(first, second):
        ops = isinstance(a, ir.Op) and isinstance(b, ir.Op)
        if ops and [s for s, _ in a.args] == [s for s, _ in b.args]:
            args = [
                (s, bind(a.name, s, u, v)) for (s, u), (_, v) in zip(a.args, b.args)
            ]
            a, b = (dataclasses.replace(op, args=args) for op in (a, b))
        if (layer, a) != (other, b):
            raise ValueError(
                f"{shape} differs at contexts {c0} and {c1} past an integer "
                f"argument: {getattr(a, 'name', a)} against {getattr(b, 'name', b)}"
            )
        out.append((layer, a))
    return out


def _config(model, tp, atom_args, real_kv=False):
    """ATOM's `Config` for its engine arguments `atom_args`, eager, at level 0,
    the checkpoint an empty dummy; with `real_kv`, its simulated KV connector
    the real one (`drive.run.real_kv`).

    Under `--enable-dp-attention` each TP rank is a DP rank of TP 1, as
    `CoreManager` rewrites it.
    """
    import dataclasses

    from atom.config import Config
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(prog="trace ops --"))
    forced = ["--enforce-eager", "--level", "0", "--load_dummy", "empty"]
    args = parser.parse_args(["--model", model, "-tp", str(tp), *atom_args, *forced])
    if real_kv:
        from compass.engines.atom.drive.run import real_kv as real

        args.kv_transfer_config = real(args.kv_transfer_config)
    engine = EngineArgs.from_cli_args(args)
    names = {field.name for field in dataclasses.fields(Config)}
    kwargs = engine._get_engine_kwargs().items()
    config = Config(engine.model, **{k: v for k, v in kwargs if k in names})
    if config.enable_dp_attention:
        parallel = config.parallel_config
        parallel.data_parallel_size *= config.tensor_parallel_size
        parallel.data_parallel_size_local = parallel.data_parallel_size
        config.tensor_parallel_size = 1
    return config


def capture(
    model: str,
    tp: int,
    shapes,
    tmpdir: str,
    atom_args=(),
    arch="gfx942",
    population=(),
    read=None,
    whole=False,
    symbolic=False,
):
    """Trace one step of `model` at TP `tp` at each of `shapes`, in this process,
    under ATOM's engine arguments `atom_args` on a declared `arch`, or on the
    card `read` declares (`driverless.card`), as `Tracer.trace` traces them.

    The steps of the record directories `population` are shapes too
    (`population_shapes`), under two-batch overlap a split one's two
    micro-batches, each keyed as one (`structure`), and its whole step, where
    a decode's LM head and a drafter run; each of them runs as one forward, as it
    ran; with `whole`, each of `shapes` too. Under a P/D producer's
    drafter each decode of `shapes` verifies none, as its decode does. With
    `symbolic`, each prefill's (T, B) of a DP group with no drafter, at its
    width, is then traced with G a symbol, as a run's lookup traces it
    (`Tracer.symbolic`); one whose two ends differ is named on stderr. Without
    DP, or under a drafter, `symbolic` is refused before any trace.
    """
    from atom.kv_transfer.disaggregation.types import kv_config_has_producer
    from compass.pricing.op.capture import population_shapes

    tracer = Tracer(model, tp, tmpdir, atom_args, arch, read)
    config = tracer.config
    if symbolic and (
        config.parallel_config.data_parallel_size == 1 or config.speculative_config
    ):
        raise ValueError("--symbolic: only a DP prefill with no drafter holds G")
    spec = config.speculative_config
    drafts = spec.num_speculative_tokens if spec else 0
    if drafts and kv_config_has_producer(config.kv_transfer_config):
        # a P/D producer's decode verifies no draft (`Tracer.trace`)
        shapes = [s._replace(verifies=0) if s.phase == "decode" else s for s in shapes]
    ran = population_shapes(
        population, config.enable_tbo, drafts, config.enable_tbo_decode
    )
    shapes = list(dict.fromkeys([*shapes, *ran]))
    if not shapes:
        raise ValueError(f"{', '.join(population)} hold no step to trace")
    with contextlib.closing(tracer):
        yield from tracer.trace(shapes, shapes if whole else set(ran))
        held = (s for s in shapes if symbolic and s.phase == "prefill")
        for shape in dict.fromkeys(s._replace(gathered=None) for s in held):
            try:
                yield from tracer.symbolic(shape)
            except PerG as why:
                print(f"each G traced as it is: {why}", file=sys.stderr)


class Tracer:
    """ATOM's runner of `model` at TP `tp` under ATOM's engine arguments
    `atom_args`, on a declared `arch` or the card `read` declares
    (`driverless.card`), stepped at shapes (`trace`). It is built at the first
    `trace`, once, and every later one steps the same runner. The capture's
    patches hold until `close`; the declared device, for the process. Each
    graph states the files its process ran and read up to its step
    (`capture.files_of`), from the reads watched since this one was made.

    A P/D side's simulated connector is traced as Mooncake's, as `deploy.sh
    record` starts that side (`drive.run.real_kv`): ATOM's attention builders
    publish their transfer regions by connector name, and Kimi's MLA+GDN
    builder refuses any but Mooncake and MoRI-IO as it allocates."""

    def __init__(self, model, tp, tmpdir, atom_args=(), arch="gfx942", read=None):
        self.reads = watch_reads()
        self.declared = driverless.install(tmpdir, arch, read)
        self.config = _config(model, tp, atom_args, real_kv=True)
        # A capture runs no kernel either: as in a simulated server
        # (`driverless.answer_as`), aiter's MLA planner reads the declared arch,
        # not a device's, and aiter loads its image's modules.
        driverless._mla_arch_as(self.declared["arch"])
        driverless._prebuilt_kept(self.declared["arch"])
        self.stack, self.runner, self.blocks = contextlib.ExitStack(), None, 0

    def close(self):
        self.stack.close()

    def _symbol(self, hint: int):
        """A new symbol of the fake mode's shape env at `hint`, a `SymInt`
        with a source of its own, so no earlier trace's guards bind it."""
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        env = self.fake_mode.shape_env
        source = ConstantSource(f"{ir.G}{len(env.var_to_val)}")
        expr = env.create_symbol(hint, source, dynamic_dim=DimDynamic.DYNAMIC)
        return env.create_symintnode(expr, hint=hint, source=source)

    def _build(self):
        """The runner, built under the capture's modes and patches, its layers
        and its drafter's cuts told to the recorder, its pools sized as
        `EngineCore` sizes them."""
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        from atom.config import set_current_atom_config
        from atom.model_engine.per_request_state import holds_per_request_state
        from compass.cost.records import _file_digest

        config, stack = self.config, self.stack
        tp, dp = config.tensor_parallel_size, config.parallel_config.data_parallel_size
        pcp = config.prefill_context_parallel_size
        self.declared["group"] = driverless.group(tp, dp, pcp=pcp)
        set_current_atom_config(config)
        self.digest = _file_digest(config.model, "config.json")
        fake_mode = self.fake_mode = driverless.driverless_mode(ShapeEnv())
        contexts = config.compilation_config.static_forward_context
        recorder = self.recorder = _Recorder(contexts, fake_mode)
        driverless.on_wait = recorder.wait
        # A drafter's runner imports inductor, whose decomposition table walks
        # every `torch.ops.aiter` op, which the patches below replace by functions.
        import torch._inductor.decomposition

        stack.enter_context(_patches(recorder))
        if dp > 1:
            from atom.model_ops import moe
            from atom.model_ops.fused_moe.comm_fused_moe import CommFusedMoeBackend
            from atom.utils.forward_context import DPMetadata
            from atom.utils.tbo import ubatching

            atom_peers = moe, CommFusedMoeBackend, DPMetadata, ubatching
            for owner, name, value in peers.patches(recorder, *atom_peers):
                stack.enter_context(patch.object(owner, name, value))
            if config.enable_expert_parallel:
                peers.install_mori(recorder)
        pinned = _Pinned(recorder)
        with pinned:
            runner = _build_runner(config, fake_mode)
        if v4 := sys.modules.get("atom.models.deepseek_v4"):
            stack.enter_context(_v4_attention(v4, recorder))
        if v41 := "atom.models.deepseek_v41.runtime" in sys.modules:
            stack.enter_context(_v41(recorder, config.hf_config))
            with fake_mode, pinned, torch.inference_mode():
                _engram(runner.attn_metadata_builder, recorder)
        self.v41 = v41
        stacks = [
            module
            for name, module in runner.model.named_modules()
            if isinstance(module, torch.nn.ModuleList) and name.endswith("layers")
        ]
        if not stacks:
            raise ValueError(f"{type(runner.model).__name__} has no `layers` to fold")
        for index, layer in enumerate(max(stacks, key=len)):
            layer.register_forward_pre_hook(
                lambda m, a, i=index: setattr(recorder, "layer", i)
            )
            layer.register_forward_hook(
                lambda m, a, o: setattr(recorder, "layer", None)
            )
        runner.model.register_forward_pre_hook(
            lambda m, a: setattr(recorder, "creating", ir.Role.ACTIVATION)
        )
        recorder.runner = runner
        recorder.modules = {id(m): n for n, m in runner.model.named_modules() if n}
        self.drafts, drafted = _drafter(runner, recorder)
        models = [runner.model, *drafted]
        recorder.latent = _latent(models)
        weights = map(_storage, (w for m in models for w in _weights(m)))
        recorder.roles = dict.fromkeys(weights, ir.Role.WEIGHT)
        self.stateful = holds_per_request_state(config)
        with fake_mode, pinned, torch.inference_mode():
            runner.get_num_blocks()  # sizes the pools, as `EngineCore` does
        # A warmup copy whose bytes nobody reads, like `_maybe_warmup`.
        runner.attn_metadata_builder.warmup_per_req_cache = lambda: None
        # This rank's own two-batch overlap answer, which a prefill `trace`
        # runs as one forward replaces.
        self.own = runner._local_tbo_eligibility
        self.runner = runner

    def symbolic(self, shape):
        """The graphs of the DP prefill `shape`, at its tokens, sequences and
        width, that hold G, the rows its MoE gathers, as `trace` yields them,
        each run as one forward: traced with G a symbol at both ends of its
        range, from each peer's one row past this rank's tokens (a rank with no
        request runs one, `ubatching.sync_dp_metadata`) to each peer at
        `max_num_batched_tokens`. The upper end's are kept, with the
        guards its trace installed on G (MORI's trim admits G up to its hint),
        once the two agree with G and each exchange's `sizes` put at either end
        (`peers.at`); else `PerG` names where they differ, and each G of the
        shape is traced as it is."""
        dp = self.config.parallel_config.data_parallel_size
        tokens = shape.tokens
        top = self.config.max_num_batched_tokens
        lo, hi = hints = tokens + dp - 1, tokens + (dp - 1) * top
        text = symbolic_shape(shape)
        if self.runner is None:
            self._build()
        if dp == 1 or self.drafts:
            raise ValueError(f"{text}: only a DP prefill with no drafter holds G")
        # The upper end first, after warm-up steps as any trace; the lower end
        # follows its steps at the same (T, B), with none of its own.
        ends = {}
        for g, warm in ((hi, True), (lo, False)):
            at = shape._replace(gathered=g).at(dp)
            try:
                ends[g] = [*self.trace([at], [at], symbolic=True, warm=warm)]
            except PerG:
                raise
            except Exception as exc:  # its G are each traced instead
                raise PerG(f"{text} at G={g}: {type(exc).__name__}: {exc}") from exc
        low, high = (
            [json.loads(to_json(graph)) for graph, *_ in ends[g]] for g in hints
        )
        if [x["structure"] for x in low] != [y["structure"] for y in high]:
            raise PerG(f"{text} traces other graphs at G={lo} than at G={hi}")
        for x, y in zip(low, high):
            chunk = "middle" if x["structure"].endswith("no output") else "final"
            (a, in_a), (b, in_b) = (
                (r, peers.slots(r)) for r in (x["region"], y["region"])
            )
            # Each end as it traced, against the upper end's graph put there.
            ran = {
                lo: peers.at(a, in_a, lo, dp, False),
                hi: peers.at(b, in_b, hi, dp, False),
            }
            for g, traced in ran.items():
                if traced != (put := peers.at(b, in_b, g, dp)):
                    why = _differ(traced, put)
                    raise PerG(f"{text}, its {chunk} chunk at G={g}: {why}")
        kept = []
        for graph, digest, declared in ends[hi]:
            applies = dataclasses.replace(graph.applicability, hints=hints)
            graph = dataclasses.replace(graph, applicability=applies)
            kept.append((graph, digest, declared))
        return kept

    def trace(self, shapes, unsplit=(), symbolic=False, warm=True):
        """Yields, per shape of `shapes`, the graph, the model's config digest,
        what the capture declared, the operators it left out of the graph among
        it; per prefill shape, the middle chunk's and then the final one's.
        Under a drafter each step is two graphs, its target's and then its
        drafter's (`_drafter`), and a decode step verifies the drafter's tokens
        in each row, or the `verifies` its shape states, which only a P/D
        producer's decode does, so only a producer traces such a shape. A
        shape of `unsplit` runs as one forward: this rank answers that it
        cannot split a prefill, and a decode, which asks no rank, runs with
        decode overlap off. The KV pool is the one a capture of `shapes` alone
        allocates: the blocks the widest of them takes, `KV_BLOCKS` at the
        fewest.

        `symbolic` traces each shape, a DP prefill, with the rows its MoE
        gathers G, a symbol at that shape's (`_Recorder.symbol`): its graph is
        keyed by `symbolic_shape` and holds the guards the trace installed on
        G (`_guards`). Unless `warm`, no step runs before a traced one: the
        caller has just stepped the runner at that shape."""
        from atom.kv_transfer.disaggregation.types import kv_config_has_producer
        from compass.engines.atom.run import traced_source

        config = self.config
        dp = config.parallel_config.data_parallel_size
        if dp == 1 and (gathering := [s for s in shapes if s.gathered is not None]):
            raise ValueError(f"{gathering[0]} gathers a DP group's rows on one rank")
        if symbolic and (dp == 1 or any(s.phase != "prefill" for s in shapes)):
            raise ValueError("only a DP prefill's graph holds the rows it gathers")
        pcp = config.prefill_context_parallel_size
        if pcp > 1 and (split := [s for s in shapes if s.phase == "prefill"]):
            # A stopgap until the capture stands in for that gather (#4632).
            raise ValueError(
                f"{split[0]} at prefill context-parallel width {pcp}: ATOM gathers "
                "a split prefill's keys on the PCP group's device communicator, "
                "which a capture declines"
            )
        fewer = [s for s in shapes if s.verifies is not None]
        if fewer and not kv_config_has_producer(config.kv_transfer_config):
            raise ValueError(
                f"{fewer[0]} verifies fewer drafts than its drafter's, as only a P/D "
                "producer's decode does: trace it under its --kv-transfer-config"
            )
        if self.runner is None:
            self._build()
        declared, drafts = self.declared, self.drafts
        runner, recorder, fake_mode = self.runner, self.recorder, self.fake_mode
        stateful, v41, own = self.stateful, self.v41, self.own
        block_size = config.kv_cache_block_size
        blocks = max(
            KV_BLOCKS,
            *(_batch(s, block_size, max(CONTEXTS), True, drafts)[1] for s in shapes),
        )
        if blocks != self.blocks:
            self.blocks = blocks
            recorder.creating = ir.Role.KV
            with fake_mode, recorder, torch.inference_mode():
                runner.allocate_kv_cache(self.blocks)
            # The runner, its drafter and its KV pool live to the next pool: no
            # collection need walk them again.
            gc.collect()
            gc.freeze()
        # What earlier steps left answers none of these steps: the roles of
        # storages that died, the leaves replayed, the fake mode's cached
        # outputs. A runner stepped through many shapes holds one call's worth.
        recorder.roles = {k: v for k, v in recorder.roles.items() if not k.expired()}
        recorder.replayed.clear()
        FakeTensorMode.cache_clear()
        # A prefill is traced as a middle chunk, which samples nothing, then as
        # a final one; a decode step always samples, as does a prefill whose
        # LM head pads, except a DP middle chunk's drafter at its later passes.
        variants = [
            (shape, output)
            for shape in shapes
            for output in ((False, True) if shape.phase == "prefill" else (True,))
            if output or not shape.width or dp > 1 and drafts
        ]

        def unsplittable(batch):
            return (False, False, 0, 0)

        for shape, output in variants:
            recorder.shape, recorder.output, recorder.declined = shape, output, []
            # `decide` pads the step to the one width the ladder holds.
            ladder = [shape.width or shape.seqs]
            runner.capture_sizes_np = numpy.array(ladder, dtype=numpy.int32)
            whole = shape in unsplit
            runner._local_tbo_eligibility = unsplittable if whole else own
            tbo = config.enable_tbo_decode and not whole
            decode_tbo = patch.object(config, "enable_tbo_decode", tbo)
            traces, symbol = [], None
            for context in CONTEXTS if shape.phase == "decode" else CONTEXTS[:1]:
                recorder.creating = ir.Role.METADATA
                batch = (shape, block_size, context, output, drafts, stateful, v41)
                try:
                    with fake_mode, recorder, decode_tbo:
                        # A runner's first step takes its own path (a decode
                        # fills no deferred ids), so the traced step follows two
                        # of its own shape, which find its launching functions:
                        # no graph depends on another's.
                        for _ in range(2 * warm):
                            runner.forward(_batch(*batch)[0])
                        recorder.start()
                        recorder.creating, recorder.on = ir.Role.METADATA, True
                        if symbolic:
                            recorder.symbol = self._symbol(
                                shape.gathered or dp * shape.tokens
                            )
                        runner.forward(_batch(*batch)[0])
                finally:
                    symbol, recorder.symbol = recorder.symbol, None
                    recorder.creating, recorder.on = None, False
                traces.append((recorder.items, recorder.left_out))
            guards = _guards(fake_mode.shape_env, symbol) if symbol is not None else ()
            at = symbolic_shape(shape) if symbolic else str(shape)
            items, left_out = traces[0]
            if len(traces) > 1:
                items = _affine(str(shape), items, traces[1][0])
            for draft, part in _parts(items):
                if draft is True:
                    # A decode's drafter is read from its own shape, at its rows.
                    skip = shape.phase == "decode" and shape.width
                else:
                    # Its target ran at its rung; a middle chunk's is read at its rows.
                    skip = shape.tokens < shape.seqs or shape.width and not output
                if skip:
                    continue
                key = structure(
                    config,
                    shape.phase,
                    output=output,
                    draft=draft,
                    micro_batch=shape.micro_batch,
                )
                crossing, traced = [], Traced(key, at, guards)
                graph = build(part, traced, crossing)
                gone = [*left_out, *(("step-crossing", op) for op in crossing)]
                declared["left_out"] = [{"why": why, **_json(op)} for why, op in gone]
                declared.pop("mono", None)
                if mono := list({id(why): why for why in recorder.declined}.values()):
                    declared["mono"] = mono
                read = files_of(self.reads, traced_source())
                yield graph, self.digest, {**declared, "files": read}
