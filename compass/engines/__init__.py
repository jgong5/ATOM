# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each engine's adapter: `compass.engines.<engine>`, whose `ADAPTER` is an
`EngineAdapter`; the start of an LP's runtime, which every adapter calls; and
the walk and the check of the environment that vLLM's and SGLang's share."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import os
import re
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compass.core.clock.channels import ChannelTable
    from compass.cost.features import FeatureProvider
    from compass.cost.shape import BatchView
    from compass.cost.work import Module


@dataclass(frozen=True)
class EngineAdapter:
    """What Compass reads of one engine; an adapter missing a part refuses to
    construct.

    - `topology`: a run file -> its LPs' channel table and their members.
    - `clock_modules`: each module whose clock reads, sockets and event loop
      `compass.core.hooks.install` rebinds -> the globals it rebinds there.
    - `project`: a scheduled batch -> its `BatchView`, one row a request.
    - `walk`: a model built on the meta device -> the `Module`s it prices.
    - `features`: a model architecture -> its step feature provider; any other
      takes the default, which declares none.
    - `metrics`: the sampler of the engine's metric series, or None.
    - `kv_connector`: the module of its KV connector, or None.
    """

    name: str
    topology: Callable[[dict], tuple[ChannelTable, dict | None]]
    clock_modules: Mapping[str, tuple[str, ...]]
    project: Callable[..., BatchView]
    walk: Callable[..., list[Module]]
    features: Mapping[str, FeatureProvider]
    metrics: Callable | None = None
    kv_connector: str | None = None


def adapter(name: str) -> EngineAdapter:
    """Engine `name`'s adapter, `compass.engines.<name>.ADAPTER`."""
    return importlib.import_module(f"{__name__}.{name}").ADAPTER


def topology(run: dict):
    """The channel table of every LP of the run `run` describes, and the
    members of its LPs: the `topology` of the adapter of the engine the run
    file's ``engine`` names, ATOM's where it names none. Only that adapter's
    `topology` module is imported, so a process holding no engine reads it."""
    engine = run.get("engine", "atom")
    return importlib.import_module(f"{__name__}.{engine}.topology").topology(run)


def runtime(lp, run: dict, member=None, cls=None, here=False):
    """`lp`'s runtime, a `cls` or else an `LPRuntime`, connected to the run's
    clock as `member` and installed; `here` when this process serves the clock."""
    # Imported here: a process that only reads the topology loads no runtime.
    from compass.core import clock_transport
    from compass.core import runtime as clock

    reach = clock_transport.connect_here if here else clock_transport.connect
    table, _ = topology(run)
    rt = (cls or clock.LPRuntime)(lp, table, reach(lp, run["clock_endpoint"], member))
    clock.install(rt)
    return rt


#: What starts the names of the HIP and HSA variables a start is checked for; an
#: alternative with a lookahead is a whole name.
FAMILIES = (
    "HIP|HIPRTC|HSA|AMD|GPU|ROC|DEBUG_CLR|DEBUG_HIP"
    "|(DISABLE_DEFERRED|REMOTE)(?=_ALLOC$)|OPENCL_USE_NC_MEMORY(?=_POLICY$)"
    "|LOADER_ENABLE(?=_TRAMPOLINE$)|LOADER_OPTIONS(?=_APPEND$)"
)
#: What both engines' own starts set of them.
HELD = {"GPU_PINNED_MIN_XFER_SIZE": "4194304"}
#: Those that move no kernel and no memory, by why; a `*` ends the name of a whole family.
IDLE_ENV = """
    # The chips AITER builds for, and the cards a process takes.
    GPU_ARCH* HIP_VISIBLE_DEVICES AMD_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
    # Where ROCm is installed.
    HIP_PATH
    # Logs and dumps.
    AMD_LOG_* GPU_DUMP_* GPU_PRINT_CHILD_KERNEL DEBUG_HIP_GRAPH_DOT_PRINT HSA_COREDUMP_*
    HSA_DISABLE_COREDUMP_ON_EXCEPTION HSA_ENABLE_VM_FAULT_MESSAGE HSA_IMAGE_PRINT_SRD
    HSA_ENABLE_QUEUE_FAULT_MESSAGE HSA_TOOLS_REPORT_*
    # Set to 0, as good as unset, by the recorder's rocprofiler-sdk when HSA starts.
    HSA_TOOLS_ROCPROFILER_V1_TOOLS
"""


def environment(
    image: Mapping, idle=IDLE_ENV, families=FAMILIES, registry=()
) -> dict[str, str | None]:
    """The variables that may move a step's kernels, or the memory held before the
    pool is sized, off what an engine's ROCm `image` sets -> the value to start with,
    None for unset; `idle` lists those that move neither, `registry` holds SGLang's."""
    moved = {}
    idle = re.sub("#.*", "", idle).split()
    for name in sorted(image.keys() | os.environ):
        if name in registry:
            field = registry[name]
            off = field.get() != (name in image or field._resolve_default())
        elif name in image:
            off = os.environ.get(name) != image[name]
        else:
            family = re.match(f"({families})_", name)
            off = family and os.environ[name] != HELD.get(name)
        if off and not any(fnmatchcase(name, pattern) for pattern in idle):
            moved[name] = (HELD | image).get(name)
    return moved


def refuse_environment(engine: str, moved: Mapping[str, str | None]) -> None:
    """Raise if any variable is `moved`, with what to start `engine` with."""
    if moved:
        start = (f"{n} unset" if v is None else f"{n}={v}" for n, v in moved.items())
        raise ValueError(
            f"{', '.join(moved)}: not as {engine}'s ROCm image has it, and a run's "
            f"kernels and memory are the image's: start {engine} with {', '.join(start)}"
        )


#: Weight and KV formats a module is priced at, by the torch dtype's name.
FORMATS = {
    "torch.bfloat16": "bf16",
    "torch.float8_e4m3fn": "fp8",
    "torch.float8_e4m3fnuz": "fp8",
}
DESCEND, NOTHING = object(), object()
#: Each attention that norms Q and K with one `qk_norm` -> its launches on an AMD GPU:
#: 2, one for each, or 1 over both joined.
QK_NORMS = {
    "sglang.srt.models.llama4.Llama4Attention": 1,
    "sglang.srt.models.muse_glimmer.MuseGlimmerAttention": 2,
    "vllm.model_executor.models.llama4.Llama4Attention": 2,
    "vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention": 2,
}
#: Each attention that multiplies its output by the sigmoid of a linear's, both as wide.
GATES = {
    "sglang.srt.models.afmoe.AfmoeAttention": "gate_proj",
    "sglang.srt.models.minicpm.MiniCPMAttention": "o_gate",
    "sglang.srt.models.muse_glimmer.MuseGlimmerAttention": "output_gate_proj",
    "vllm.model_executor.models.afmoe.AfmoeAttention": "gate_proj",
    "vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention": "output_gate_proj",
}

#: The update of an SGLang stage that adds the residual after the norm.
POST_NORM_ADD = "sglang.srt.layers.layer_boundary.residual.post_norm.PostNormAdd"
#: The read of one that adds the residual ahead of its norm, in a launch of its own.
UNFUSED_READ = "sglang.srt.layers.layer_boundary.residual.add_norm.UnfusedNormReadout"


@dataclass(frozen=True)
class LayerTypes:
    """One engine's layer types, each by the qualified name of its class, and
    how it reads a row linear's TP ranks, a rope's kernels. `silent` price nothing."""

    embedding: str
    lm_head: str
    linear: str
    row: str
    norms: tuple[str, ...]
    rotary: dict[str, Callable[[object], int]]
    attention: str
    acts: tuple[str, ...]
    silent: tuple[str, ...]
    row_ranks: Callable[[object], int]
    refused: tuple[str, ...] = ()  # containers whose work no kind prices
    fuses: bool = False  # a compiled step fuses `_arithmetic` into its norms


def walk(tree, types: LayerTypes, attention: Callable) -> list[Module]:
    """The modules of `tree`, a model built on the meta device, that the step
    roofline prices, in visiting order.

    It matches `types` by the qualified names of the classes and their bases, and a
    model's own attention or decoder layer only where its `forward` changes what its
    layers launch (`QK_NORMS`, `GATES`, an engine's own lists), importing no engine:
    a dense decoder's embedding, linears, norms, rotary embedding, attention, gated
    activation, LM head and its layers' own `_arithmetic`. ``attention(layer)`` reads
    an attention layer's head counts and head size, its KV cache's torch dtype and,
    where it is not `attention`, its `Module` kind, or None where it runs what no kind
    prices. A container descends; a leaf of a class it does not match, or a container that holds beside a
    linear a parameter of its own or a list of attentions, is one ``unclassified``
    `Module` a class name, which the runner refuses the run by."""
    # Imported here: it loads numpy, which `compass.engines.atom.kv` must not.
    from compass.cost.work import LAYER, UNCLASSIFIED, Module

    found: list[Module] = []
    seen: set[str] = set()

    def visit(module, name, parent):
        m = _classify(module, name, parent, types, attention)
        if m is DESCEND:
            for child, sub in module.named_children():
                visit(sub, f"{name}.{child}" if name else child, module)
            m = _arithmetic(module, name, types)
        if isinstance(m, (Module, list)):
            layer = LAYER.search(name)
            layer = int(layer.group(1)) if layer else -1
            launches = m if isinstance(m, list) else [m]
            found.extend(dataclasses.replace(n, layer=layer) for n in launches)
        elif m is not NOTHING and (cls := type(module).__name__) not in seen:
            seen.add(cls)
            why = m or ""
            found.append(Module(f"{cls} at {name or 'the root'}{why}", UNCLASSIFIED))

    visit(tree, "", None)
    headless = hasattr(tree, "logits_processor") and not hasattr(tree, "lm_head")
    if headless and all(m.kind != "lm_head" for m in found):
        # A tied MiniCPM or Gemma 2 multiplies by its embedding and names no head.
        for embedding in [m for m in tree.modules() if _is(m, types.embedding)][:1]:
            visit(embedding, "lm_head", tree)
    return found


def _arithmetic(layer, name, types: LayerTypes) -> list[Module]:
    """The `launch`es of the additions and scalings a decoder layer runs over its hidden
    states outside its modules: those its own `forward` writes outside an `if`, and SGLang's
    stages declare. A norm that takes the residual adds it in its own kernel."""
    from compass.cost.work import Module

    if not _attends(layer, types):
        return []
    written, adds, ops = [type(layer).forward], 0, []
    for stage in vars(layer).values():
        declared = getattr(stage, "declaration", None)
        adds += _is(getattr(declared, "update", None), POST_NORM_ADD)
        adds += _is(getattr(declared, "read", None), UNFUSED_READ)
        transform = getattr(getattr(declared, "output_transform", None), "apply", None)
        written += [transform] * inspect.ismethod(transform)
    for function in written:
        source = ast.parse(textwrap.dedent(inspect.getsource(function)))
        always = [s for s in source.body[0].body if not isinstance(s, ast.If)]
        ops += [type(getattr(n, "op", None)) for s in always for n in ast.walk(s)]
    adds, scales = adds + ops.count(ast.Add), ops.count(ast.Mult)
    # The whole model's at any TP, as the hidden states are.
    wide = next(
        (c.weight.shape[0] for c in layer.children() if _is(c, *types.norms)), 0
    )
    add = Module(f"{name}.add", "launch", (2 * wide, wide), eager=types.fuses)
    # Inductor fuses a scaling into the addition it feeds.
    fused = types.fuses or adds > 0
    scale = Module(f"{name}.scale", "launch", (wide, wide), eager=fused)
    return [scale] * scales + [add] * adds


def _attends(layer, types: LayerTypes) -> bool:
    return any(_is(a, types.attention) for c in layer.children() for a in c.children())


#: The class of a model's list of layers.
MODULES = "torch.nn.modules.container.ModuleList"


def called(layer, run=None) -> list:
    """The children of `layer` that its `forward`, or a method of its own there, calls, in the
    order it runs them, a stage of SGLang's as the norm it reads through or, at its end, the
    one its output does, and a list of layers where it is named."""
    source = ast.parse(textwrap.dedent(inspect.getsource(run or type(layer).forward)))
    calls = [n for n in ast.walk(source) if isinstance(n, (ast.Call, ast.Attribute))]
    ran, own = [], [*layer.children()]
    # A call ends after those of its arguments, which run first.
    for call in sorted(calls, key=lambda c: (c.end_lineno, c.end_col_offset)):
        text = ast.unparse(getattr(call, "func", call))
        of, name, step = f"{text}..".split(".", 2)
        m = getattr(layer, name, None)
        if isinstance(call, ast.Attribute) and not _is(m, MODULES):
            continue
        if of == "self" and run is None and inspect.ismethod(m):
            ran += [c for c in called(layer, m) if c not in ran]
        if declared := getattr(m, "declaration", None):
            end = getattr(declared, "output_transform", None)
            m = m.norm if step.startswith("prepare") else getattr(end, "apply", None)
        ran += [c for c in own if c is m and c not in ran]
    return ran


def with_sums(modules, after: Callable[[str], bool]) -> list[Module]:
    """`modules` as Inductor compiles them: a kernel that runs a norm runs the addition
    ahead of it too, so it also reads the residual and writes the sum for the next addition,
    but the last, whose sum nothing reads. A norm that is ``after`` a block, by name, with no
    norm behind it (EXAONE 4's) writes the sum in place of its output, and the last one's
    kernel runs the final norm. One with a norm behind it is `eager` already."""
    norms = [m for m in modules if m.kind == "norm" and not m.eager]
    names = [m.name for m in norms]
    owners = [m.name[:-4] for m in modules if m.eager and m.name.endswith(".add")]
    # A final norm, outside the layers, that is handed the last sum's two terms reads one.
    ends = [m for m in norms if not re.search(r"\.\d+\.", m.name)]
    moved = {m.name: m.residual // 2 for m in ends}
    for owner in owners:
        own = [n for n in names if n.rpartition(".")[0] == owner]
        if own and len(own) <= owners.count(owner):
            behind = all(map(after, own))
            moved |= dict.fromkeys(own, 2 - behind)
            if owner == owners[-1] and names[-1] not in own:
                moved |= {names[-1]: None} if behind else {own[-1]: 1}
    values = [moved.get(m.name, m.residual) for m in modules]
    return [
        dataclasses.replace(m, eager=m.eager or n is None, residual=n or 0)
        for m, n in zip(modules, values)
    ]


def handed(module, name, parent) -> int:
    """The `residual` of `module`, a norm of `parent`'s: 2 where it is handed one to add, by a
    call in `parent`'s or a base's `forward` of it and two values or more, or by a stage of
    SGLang's. A stack's first layer or an MTP block has none for its first norm."""
    final = [*getattr(parent, "layers", ())][-1:]
    for stage in [s for m in (parent, *final) for s in vars(m).values()]:
        made = getattr(stage, "declaration", None)
        if made and stage.norm is module:
            before = made.read.is_plain_norm and made.previous
            return 2 * bool(before and before.update.is_plain_add)
        if made and made.terminal and not made.update.is_plain_add:
            return 0  # the stack's end adds it ahead of the final norm
    norm = "self." + name.rpartition(".")[2]
    forwards = (c.forward for c in type(parent).__mro__ if hasattr(c, "forward"))
    source = next((s for s in map(inspect.getsource, forwards) if norm in s), "")
    norms = "|".join(n for n, c in parent.named_children() if type(c) is type(module))
    first = ".0." in name or "mtp_block." in name
    if first and re.findall(rf"self\.(?:{norms})\b", source)[:1] == [norm]:
        return 0
    nodes = ast.walk(ast.parse(textwrap.dedent(source)))
    held = [[*map(ast.unparse, (n.func, *n.args))] for n in nodes if hasattr(n, "func")]
    return 2 * any(norm in h and len(h) - (h[0] != norm) > 2 for h in held)


def _is(module, *names: str) -> bool:
    """Whether `module`'s class is, or derives from, a class of `names`."""
    return any(
        f"{c.__module__}.{c.__qualname__}" in names for c in type(module).__mro__
    )


def _fmt(dtype) -> str | None:
    return FORMATS.get(str(dtype))


def _classify(module, name, parent, types: LayerTypes, attention: Callable):
    """`module`'s `Module` or `Module`s, `NOTHING`, `DESCEND`, or None if unclassified,
    or why it is, as its `Module`'s name ends."""
    from compass.cost.work import Module

    weight, last = getattr(module, "weight", None), name.rpartition(".")[2]
    dtype = getattr(weight, "dtype", None)
    fmt = _fmt(dtype)
    if _is(module, types.lm_head) or last == "lm_head" and _is(module, types.embedding):
        # A tied model's head is its embedding. One that SGLang holds in fp32, under
        # `--rl-on-policy-target`, it casts to bf16 for the product.
        fmt = "bf16" if str(dtype) == "torch.float32" else fmt
        return fmt and Module(name, "lm_head", tuple(weight.shape), fmt, module.tp_size)
    if _is(module, types.embedding):
        return Module(name, "embedding", (weight.shape[1],), ranks=module.tp_size)
    if _is(module, types.linear):
        if not fmt or weight.dim() != 2:
            return None
        row = _is(module, types.row) and module.reduce_results
        ranks = types.row_ranks(module) if row else 1
        return Module(name, "gemm", tuple(weight.shape), fmt, ranks)
    if _is(module, *types.norms):
        width = weight.shape[0]
        # Some attentions state the whole model's `num_heads` beside the rank's own.
        if last in ("q_norm", "q_layernorm", "query_layernorm"):
            counts = "num_local_q_heads", "num_local_heads", "num_heads"
        elif last in ("k_norm", "k_layernorm", "key_layernorm"):
            counts = "num_local_kv_heads", "num_kv_heads"
        elif last == "qk_norm":
            launches = next((n for c, n in QK_NORMS.items() if _is(parent, c)), None)
            q, k = (
                getattr(parent, c, 0) * width for c in ("num_heads", "num_kv_heads")
            )
            # A module each, not `kernels`, which a compiled serve sets to 1.
            widths = {1: (q + k,), 2: (q, k)}.get(launches, ())
            return [Module(name, "norm", (w,)) for w in widths if q and k] or None
        else:
            # Inductor runs a block's output norm, the addition and the norm behind it, of
            # this layer or the next, in one kernel. So it does an embedding's norm straight
            # ahead of the layers and the first one's, if that starts with a norm.
            lists = [s for s in parent.children() if _is(s, MODULES)]
            stack = next((s for s in lists if any(_attends(c, types) for c in s)), None)
            runs = types.fuses and (stack or _attends(parent, types))
            ran = called(parent) if runs else []
            behind = dict(zip(ran, ran[1:] + ran[: not stack])).get(module, module)
            if behind is stack:
                behind = next(iter(called(stack[0])), module)
            fused = behind is not module and _is(behind, *types.norms)
            adds = handed(module, name, parent)
            return Module(name, "norm", (width,), eager=fused, residual=adds)
        heads = next((getattr(parent, c) for c in counts if hasattr(parent, c)), None)
        # It runs over the rank's projection, one head or all of it at a time.
        head = getattr(parent, "head_dim", width)
        full = heads and heads * head
        # One as wide as the TP group's projection runs over it, all-gathered first.
        ranks = getattr(parent, "tp_size", 1)
        if full and ranks > 1 and width == full * ranks:
            return Module(name, "norm", (width,), ranks=ranks, gathers=True)
        return Module(name, "norm", (full,)) if full and width in (head, full) else None
    for cls, kernels in types.rotary.items():
        if _is(module, cls):
            return Module(name, "rotary", (module.rotary_dim,), kernels=kernels(module))
    if _is(module, types.attention):
        dims, dtype, *kind = attention(module) or ((), None)
        kv = _fmt(dtype)
        found = [Module(name, *kind or ["attention"], dims, kv)]
        gate = next((g for c, g in GATES.items() if _is(parent, c)), "")
        if kv and getattr(parent, gate, None) is not None:
            at, wide = name.rpartition(".")[0], dims[0] * dims[2]
            found.append(Module(f"{at}.sigmoid", "launch", (wide, wide), eager=True))
            found.append(Module(f"{at}.gated", "launch", (2 * wide, wide)))
        return found if kv else None
    if _is(module, *types.acts):
        down = (
            [c for c in parent.children() if _is(c, types.row)]
            if parent is not None
            else []
        )
        # A packed linear holds no `weight`.
        weight = getattr(down[0], "weight", None) if len(down) == 1 else None
        return None if weight is None else Module(name, "act", (weight.shape[1],))
    if _is(module, *types.silent):
        return NOTHING
    # A weight beside its own linears is a product no branch reads; one a wrapper or an
    # embedding holds can be one no text forward reads.
    linear = any(_is(c, types.linear) for c in module.children())
    if linear and next(module.parameters(recurse=False), None) is not None:
        return None
    # An attention for each time a forward runs the layer (HRM's): its linears run as often.
    lists = ([_is(a, types.attention) for a in c.children()] for c in module.children())
    if linear and (runs := max(map(sum, lists))) > 1:
        return f", which a forward runs {runs} times"
    if _is(module, *types.refused):
        return None
    return DESCEND if next(module.children(), None) is not None else None
