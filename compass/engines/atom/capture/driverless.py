# SPDX-License-Identifier: MIT
"""What a capture declares in place of a device, so ATOM builds and steps on none.

Every substitution is process-global, and the `torch.cuda` ones must precede
aiter's import (its Triton configs read device properties at import), so a
capture owns its process.
"""

import contextlib
import ctypes
import functools
import itertools
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types

import torch

from atom.mono.runtime import peer_memory

logger = logging.getLogger(__name__)

#: What a declared device's datasheet states none of, stated with no source.
UNSOURCED = {
    "warp_size": 64,
    "max_threads_per_multi_processor": 2048,
    "L2_cache_size": 8 << 20,
    "regs_per_multiprocessor": 65536,
    "shared_memory_per_block": 65536,
}


@functools.cache
def _declared() -> dict:
    """The devices a capture can declare, by arch: each device datasheet that
    states its compute units, which ATOM and aiter size grids by, as they branch
    on the arch. Nothing here reads a device; `card` reads one in their place."""
    from compass.cost.spec.layers import ROOT, datasheet

    declared = {}
    for path in sorted((ROOT / "devices").glob("*.json")):
        values = datasheet(path).values
        if "device.compute_units" in values:
            arch = values["device.arch"]
            if arch in declared:
                raise ValueError(f"two device datasheets declare {arch}: {path.stem}")
            declared[arch] = values
    return declared


def declared(arch: str) -> dict:
    """The datasheet values of the device a capture declares for `arch`."""
    if arch not in _declared():
        raise ValueError(
            f"no declared device for {arch}; declared: {sorted(_declared())}"
        )
    return _declared()[arch]


#: aiter's OPUS MXFP4 MQA-logits instances compiled for each arch, as its
#: registry lists them (`pa_mqa_logits_mxfp4_<arch>.cu`'s table, gfx950's first
#: in `REGISTRIES`, so its ids from 0): heads, rows a wave, waves, LDS stages,
#: scale_tdm, gather, entry_rows_min, entry_rows_max, tile_keys, modes,
#: flat_out, kv_nt and slot_waves. aiter asks HIP for the rest, how many slots
#: of each mode a CU holds at once; `mqa_logits_instances` declares those.
MQA_LOGITS = {
    "gfx950": (
        (64, 1, 1, 2, 0, 0, 64, 64, 64, 7, 0, 0, 1),  # h64_r1w1s2L
        (64, 1, 2, 4, 1, 0, 64, 64, 64, 7, 0, 0, 1),  # h64_r1w2s4T
        (64, 1, 4, 4, 1, 0, 64, 64, 64, 7, 0, 0, 1),  # h64_r1w4s4T
        *(
            (32, rows, 1, stages, 0, 0, 64, 64 << 15, 64, 7, 1, 1, slots)
            for slots in (1, 4)  # h32_r{rows}w1s{stages}Ln, then its x4
            for rows, stages in ((1, 3), (2, 3), (3, 3), (4, 2), (6, 3), (8, 3))
        ),
        (32, 4, 1, 3, 0, 0, 64, 64 << 15, 64, 7, 1, 0, 1),  # h32_r4w1s3L
        (32, 1, 1, 2, 0, 1, 8, 8, 64, 7, 1, 0, 1),  # h32g_r1w1s2L
    ),
}


#: What `card` reads, in a process that sees the one card: the properties
#: `_props` declares, as HIP reports them.
_READ = (
    "import json, torch; p = torch.cuda.get_device_properties(0); print(json.dumps("
    "{f: getattr(p, f) for f in ('multi_processor_count', 'gcnArchName', 'name', "
    "'major', 'minor', 'total_memory', 'warp_size', 'max_threads_per_multi_processor', "
    "'L2_cache_size', 'regs_per_multiprocessor', 'shared_memory_per_block')}))"
)


def card(index: int) -> dict:
    """Card `index` as a capture declares it in place of a datasheet: its
    properties as HIP reports them (``props``), its arch and the stepping
    rocminfo states for it (``revision``), each read in a child that sees that
    card alone, so this process holds nothing on it."""
    env = {**os.environ, "ROCR_VISIBLE_DEVICES": str(index)}
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        env.pop(name, None)
    run = dict(env=env, capture_output=True, text=True, timeout=300, check=False)
    read = subprocess.run([sys.executable, "-c", _READ], **run)
    if read.returncode:
        raise ValueError(f"card {index} reads no device: {read.stderr[-2000:]}")
    props = json.loads(read.stdout.splitlines()[-1])
    arch = props["gcnArchName"].split(":")[0]
    # rocminfo's agents, each with its header fields: aiter reads its stepping
    # off the GPU agent of its arch.
    states = []
    info = subprocess.run(["rocminfo"], **run).stdout
    for agent in re.split(r"^\s*Agent\s+\d+\s*$", info, flags=re.M):
        gpu = re.search(r"^  Device Type:\s*GPU\s*$", agent, re.M)
        named = re.search(rf"^  Name:\s*{arch}\b", agent, re.M)
        stepping = re.search(r"^  ASIC Revision:\s*(\d+)", agent, re.M)
        if gpu and named and stepping:
            states.append(int(stepping[1]))
    if len(states) != 1:
        raise ValueError(f"rocminfo states {len(states)} steppings for card {index}")
    return {"index": index, "arch": arch, "revision": states[0], "props": props}


def _props(arch, read=None):
    if read:
        return types.SimpleNamespace(**read["props"])
    values = declared(arch)
    major, minor = values["device.capability"]
    return types.SimpleNamespace(
        multi_processor_count=values["device.compute_units"],
        gcnArchName=arch,
        # aiter keys its comm-fused MoE's winners on the model in the name.
        name=values.get("device.product_name", arch),
        major=major,
        minor=minor,
        total_memory=values.get(
            "device.properties.total_memory", values["device.memory.capacity_bytes"]
        ),
        **{p: values.get(f"device.properties.{p}", u) for p, u in UNSOURCED.items()},
    )


def properties(arch: str) -> dict:
    """Each property a capture declares for `arch` off its datasheet, by name:
    what `torch.cuda` answers (`_props`) and the stepping, so no value that
    pricing alone reads; none for an arch no datasheet declares."""
    if arch not in _declared():
        return {}
    return vars(_props(arch)) | {"revision": declared(arch).get("device.revision", 0)}


def on_wait(waiter, waited, at=None):
    """Told of each wait one stream makes on another, on its event recorded at
    tick `at` (`ticks`), or on all its work so far; the recorder replaces it."""


#: Orders event records and stream forks: a wait on an event recorded before
#: its stream forked orders none of what the fork runs.
ticks = itertools.count()


class Stream:
    """A stream with an identity and no device."""

    created = 0

    def __init__(self, *args, **kwargs):
        self.stream_id = self.cuda_stream = Stream.created
        Stream.created += 1

    def wait_stream(self, other):
        on_wait(self, other)

    def wait_event(self, event):
        on_wait(self, event.stream, event.at)

    def record_event(self, event=None):
        event = event or Event()
        event.record(self)
        return event

    def synchronize(self):
        return None

    def query(self):
        return True


class Event:
    """An event remembers the stream it was recorded on and when, so a wait
    names it and the work there it orders."""

    def __init__(self, *args, **kwargs):
        self.stream = self.at = None

    def record(self, stream=None):
        self.stream, self.at = stream or current[0], next(ticks)

    def wait(self, stream=None):
        on_wait(stream or current[0], self.stream, self.at)

    def synchronize(self):
        return None

    def query(self):
        return True

    def elapsed_time(self, other):
        raise RuntimeError("a capture runs no kernel and has no elapsed time")


main_stream = Stream()
current = [main_stream]
#: True while a stand-in collective runs: its functional collective is ATOM's
#: work, and the copy back into ATOM's tensor is the stand-in's own.
standing_in = [False]


@contextlib.contextmanager
def _stand_in():
    standing_in[0] = True
    try:
        yield
    finally:
        standing_in[0] = False


@contextlib.contextmanager
def _stream(stream):
    previous, current[0] = current[0], stream or current[0]
    try:
        yield
    finally:
        current[0] = previous


def _cuda(props) -> dict:
    """`torch.cuda`'s answers as the one device `props` declares."""
    return {
        # True: on False ATOM takes paths no deployment runs. The fake mode is
        # told otherwise by `driverless_mode`.
        "is_available": lambda: True,
        "device_count": lambda: 1,
        "_lazy_init": lambda *a, **k: None,
        "get_rng_state": lambda *a, **k: torch.zeros(16, dtype=torch.uint8),
        "set_rng_state": lambda *a, **k: None,
        "get_device_properties": lambda *a, **k: props,
        "current_device": lambda: 0,
        "get_device_capability": lambda *a, **k: (props.major, props.minor),
        "Stream": Stream,
        "Event": Event,
        "current_stream": lambda *a, **k: current[0],
        "default_stream": lambda *a, **k: main_stream,
        "stream": _stream,
        "set_device": lambda *a, **k: None,
        # `torch.cuda.device(i)` swaps the current device: there is one.
        "_exchange_device": lambda device: 0,
        "_maybe_exchange_device": lambda device: 0,
        "synchronize": lambda *a, **k: None,
        "memory_stats": lambda *a, **k: {
            "allocated_bytes.all.current": 0,
            "allocated_bytes.all.peak": 0,
            "reserved_bytes.all.current": 0,
        },
        "memory_allocated": lambda *a, **k: 0,
        # Free and total: nothing is allocated on the declared device.
        "mem_get_info": lambda *a, **k: (props.total_memory,) * 2,
        "reset_peak_memory_stats": lambda *a, **k: None,
        "empty_cache": lambda *a, **k: None,
        "is_current_stream_capturing": lambda: False,
        # A memory pool of no device; allocating from it allocates as before.
        "MemPool": lambda *a, **k: None,
        "use_mem_pool": lambda *a, **k: contextlib.nullcontext(),
    }


def install(tmpdir: str, arch: str, read: dict | None = None) -> dict:
    """Declare the device of `arch`, or the card `read` (`card`); say what."""
    props = _props(arch, read)
    cuda = _cuda(props)
    for name, value in cuda.items():
        setattr(torch.cuda, name, value)
    # ATOM's H2D publication reads the current stream's id off `torch._C`, and
    # aiter's top-k the current device and the raw stream.
    _answer_getters(
        _cuda_getCurrentStream=lambda *a: (current[0].stream_id, 0, 1),
        _cuda_getDevice=lambda: 0,
        _cuda_getCurrentRawStream=lambda *a: current[0].cuda_stream,
    )
    # No checkpoint is read, so a parameter's fill is arbitrary either way, and
    # the in-place RNG fills ask the device for a generator.
    torch.Tensor.uniform_ = torch.Tensor.normal_ = lambda self, *a, **k: self
    # The allocator's note that another stream uses a block: none is allocated.
    torch.Tensor.record_stream = lambda self, stream: None

    from torch._subclasses import fake_tensor

    # A device-tagged fake primes a real CUDA context; nothing here runs backward.
    fake_tensor.init_gpu_context = lambda device: None
    flags = {
        # The default custom vocab gather needs the device communicator.
        "ATOM_USE_CUSTOM_ALL_GATHER": "0",
        # aiter's CU count, which it would otherwise ask rocminfo for.
        "CU_NUM": str(props.multi_processor_count),
        # aiter's check that every rank sets it all-reduces over a group whose
        # collectives reduce nothing; what it shares, the device
        # communicators, a capture declines.
        "AITER_REUSE_IDENTICAL_COMM_GROUPS": "0",
        # `group` names GPUs to HIP, which then holds memory on the first at
        # its first device query; ROCm's own mask, below HIP's, hides them all.
        "ROCR_VISIBLE_DEVICES": "",
    }
    os.environ.update(flags)
    device = read or properties(arch)
    revision = device["revision"]
    _declare_arch(tmpdir, arch, props.multi_processor_count, revision, props.warp_size)
    stated = {"card" if read else "device": device}
    return {"cuda": sorted(cuda), "arch": arch, "flags": flags} | stated


def _answer_getters(**answers) -> None:
    """`torch._C`'s device getters `answers` names, each answering as it says,
    and so every loaded module's own binding of a getter replaced: aiter's
    FlyDSL and OPUS launchers bind the raw-stream getter as they import, which
    a process that imported aiter first has done (`on_arch.declare`, as a
    run's lazy trace process does)."""
    replaced = [(getattr(torch._C, name, None), new) for name, new in answers.items()]
    for name, new in answers.items():
        setattr(torch._C, name, new)
    for module in list(sys.modules.values()):
        for attr, value in list(getattr(module, "__dict__", {}).items()):
            for old, new in replaced:
                if old is not None and value is old:
                    setattr(module, attr, new)


def answer_as(arch: str) -> None:
    """`install`'s `torch.cuda` answers for a device of `arch`, and `torch._C`'s
    device query, for the life of this process. `is_available` keeps this
    host's answer, and nothing else `install` declares is declared. aiter's
    MLA planner's arch probe answers `arch` too (`_mla_arch_as`), and aiter
    loads the JIT modules its image prebuilt (`_prebuilt_kept`)."""
    cuda = _cuda(_props(arch))
    del cuda["is_available"]
    for name, value in cuda.items():
        setattr(torch.cuda, name, value)
    _answer_getters(_cuda_getDevice=lambda: 0)
    _mla_arch_as(arch)
    _prebuilt_kept(arch)


def _prebuilt_kept(arch: str) -> None:
    """aiter's JIT loader loads each module its image prebuilt, as where it
    reads no running GPU, and as aiter's own GPU-free dry run has it
    (`aiter.aot.flydsl.dry_run`). The loader rebuilds a prebuilt module that
    holds no device code for the running GPU (`jit.core._needs_arch_rebuild`),
    and keeps it where no GPU's arch can be read; the declared `arch` answers
    that read here. On an image with no `arch` code each module the start
    loads was rebuilt, and on gfx1250 the image's compiler could not build
    aiter's code for it: a simulated Kimi-K3 lost every rank at its MLA
    builder's first sizing (`get_mla_metadata_info_v1`, `module_mla_metadata`).
    No driver, so none of a module's kernels runs; a start reads only its host
    functions, which take the arch as an argument. A HIP host object is one
    for every offload arch but for the defines aiter's gfx1250 rebuild adds
    to the whole unit, which touch no host function a start calls (checked
    for `module_mla_metadata` alone). Each module kept without `arch` code is logged
    once. A module bound by name is swapped too; an aiter without the check
    is left as it is. `answer_as` runs it; so do a capture
    (`forward.Tracer`) and the bound walk (`validate.bound`), once aiter has
    loaded after `install`, which imports none."""
    from aiter.jit import core

    rebuild = getattr(core, "_needs_arch_rebuild", None)
    if rebuild is None or getattr(rebuild, "keeps_prebuilt", False):
        return
    logged = set()

    def keep_prebuilt(md_name: str) -> bool:
        if md_name not in logged:
            logged.add(md_name)
            so = os.path.join(core.get_user_jit_dir(), md_name + core.JIT_LIB_EXT)
            built = core._so_offload_archs(so)
            if built and arch not in built:
                logger.info(
                    "aiter keeps its prebuilt %s (device code for %s, none for "
                    "%s): no driver here, so none of its kernels runs",
                    md_name,
                    ", ".join(sorted(built)),
                    arch,
                )
        return False

    keep_prebuilt.keeps_prebuilt = True
    for module in list(sys.modules.values()):
        if getattr(module, "__dict__", {}).get("_needs_arch_rebuild") is rebuild:
            module._needs_arch_rebuild = keep_prebuilt


def _mla_arch_as(arch: str) -> None:
    """aiter's MLA planner's device arch, `ops.attention._mla_cpp_gpu_arch`,
    answering `arch`. Asked with no arch, the planner reads the device's in
    C++ (`get_gpu_arch`), and with no driver its `hipGetDeviceCount` aborts
    the process: a decode context-parallel MLA layer asks it as it builds
    (`atom.distributed.dcp_utils.dcp_persistent_supported`), so a simulated
    Kimi-K3.1 at DCP8 lost every rank there. An aiter without the probe is
    left as it is."""
    from aiter.ops import attention

    if hasattr(attention, "_mla_cpp_gpu_arch"):
        attention._mla_cpp_gpu_arch = lambda device_index: arch


#: aiter's padded-M query, a host scalar op: the rows its tuned GEMM tables
#: pad an M to, at a granularity level, when M itself has no row.
PADDED_M = "aiter.get_padded_m.default"


def padded_m(M: int, N: int, K: int, gl: int) -> int:
    """aiter's `get_padded_m` answered on the host: `module_gemm_common`'s
    `getPaddedM`, the library aiter's own op calls, through ctypes. aiter's op
    reads its answer through a dispatch whose fake carries no value, and its
    caller asks HIP for a stream the function never reads."""
    from aiter.jit.core import build_ctypes_module

    common = ctypes.CDLL(build_ctypes_module("module_gemm_common"))
    return common.getPaddedM(*map(ctypes.c_int, (M, N, K, gl)))


def mqa_logits_instances(device):
    """aiter's `pa_mqa_logits_mxfp4._instances` on the declared device: the
    instances `MQA_LOGITS` lists for its arch, each mode's slots resident at
    once one a CU (a slot-wave instance's waves each a slot), stated with no
    source. aiter reads its table off the compiled registry and asks HIP for
    each kernel's occupancy, which no capture has. What the residency moves
    in a graph is the Table schedule's slots, `_build_schedule_raw`'s
    `num_ctas`, a launch op work prices at its floor."""
    from aiter.ops.opus.pa_mqa_logits_mxfp4 import _Instance

    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    if arch not in MQA_LOGITS:
        raise ValueError(
            f"no declared MXFP4 MQA-logits instances for {arch}; "
            f"declared: {sorted(MQA_LOGITS)}"
        )
    cus = props.multi_processor_count
    return tuple(
        _Instance(id, *row, resident=(cus * row[-1],) * 3)
        for id, row in enumerate(MQA_LOGITS[arch])
    )


#: The operators outside torch that the fake mode's dispatch cache takes: each
#: fake builds its outputs from its arguments' shapes, dtypes and devices and
#: nothing else, so equal arguments give equal outputs. Torch caches no other
#: operator outside its own namespaces (`non-builtin`).
CACHED = frozenset(
    {
        "aiter.batched_gemm_a8w8_mxscale.default",
        "aiter.gemm_a8w8_blockscale_preshuffle_impl.default",
        "aiter.indexer_score_topk.default",
        "aiter.linear_attention_with_output_base.default",
        "aiter.mhc_fused_post_pre.default",
        "aiter.mhc_pre.default",
        "aiter.mhc_res_repeat.default",
        "aiter.per_1x128_e8m0_quant.default",
        "aiter.rmsnorm2d_fwd.default",
    }
)


def driverless_mode(shape_env):
    """A fake mode told the device is absent, while ATOM is told it is there.

    `avoid_device_init` keeps `torch.tensor` on the host, makes the device guard
    a no-op and skips constant propagation across a device move, each of which
    would otherwise reach a driver. Its dispatch cache also takes the operators
    of `CACHED` whose schema mutates no argument. aiter's padded-M query answers
    its host value (`padded_m`), so a tuned-table lookup at an M with no row of
    its own walks to the row a device's lookup reaches.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    to, host = torch.ops.aten.to.dtype_layout, torch.device("cpu")

    class _DriverlessFakeTensorMode(FakeTensorMode):
        avoid_device_init = property(lambda self: True)

        def _dispatch_impl(self, func, types, args, kwargs):
            # Under inference mode no autograd kernel decomposes `aten.to`
            # first, so `torch.tensor` under a device default hands the mode
            # its host constant's move whole, which the mode would run on the
            # device as constant propagation. Its decomposition is the
            # `_to_copy` the mode keeps off the device.
            if func is to and kwargs.get("device", host).type != "cpu":
                with self:
                    return func.decompose(*args, **kwargs)
            if str(func) == PADDED_M:
                # Its first tensor is a dummy aiter's schema adds, as is the
                # one it returns beside the answer.
                with self:
                    dummy = torch.empty_like(args[0])
                return dummy, padded_m(*args[1:], **kwargs)
            return super()._dispatch_impl(func, types, args, kwargs)

        def _validate_cache_key(self, func, args, kwargs):
            if str(func) in CACHED and not func._schema.is_mutable:
                return
            super()._validate_cache_key(func, args, kwargs)

    return _DriverlessFakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True)


def _declare_arch(tmpdir: str, arch: str, cus=None, revision=None, warp=None) -> None:
    """Answer aiter's `rocminfo` shell-out and Triton's target query with `arch`,
    its `cus`, stepping `revision` and `warp` size, those its datasheet
    declares unless given (`declared`, `_props`)."""
    cus = _props(arch).multi_processor_count if cus is None else cus
    revision = (
        declared(arch).get("device.revision", 0) if revision is None else revision
    )
    warp = _props(arch).warp_size if warp is None else warp
    import triton
    from triton.backends.compiler import GPUTarget

    rocminfo = pathlib.Path(tmpdir) / "declared-bin" / "rocminfo"
    rocminfo.parent.mkdir(parents=True, exist_ok=True)
    rocminfo.write_text(
        f"#!/bin/sh\necho 'Agent 1\n  Name: {arch}\n  Device Type: GPU\n"
        f"  Compute Unit: {cus}\n  ASIC Revision: {revision}'\n"
    )
    rocminfo.chmod(0o755)
    os.environ["PATH"] = f"{rocminfo.parent}:{os.environ.get('PATH', '')}"
    os.environ["GPU_ARCHS"] = arch

    class _DeclaredTarget:
        def get_current_target(self):
            return GPUTarget("hip", arch, warp)

        def __getattr__(self, name):
            raise RuntimeError(f"a device-free capture has no Triton driver: {name}")

    triton.runtime.driver.set_active(_DeclaredTarget())


def import_aiter_on(arch: str) -> None:
    """Import aiter in this process as on a device of `arch`, whatever device
    this host has. aiter resolves its fp8 dtype at import, ``uint8`` where no
    device is available, and caches each arch probe's first answer; those
    answers stay, as does Triton's target (`_declare_arch`). The device query
    and the environment are put back, so a process this one starts finds this
    host's own."""
    declared(arch)
    if "aiter" in sys.modules:
        raise RuntimeError("aiter is loaded already, its fp8 dtype resolved")
    environ = {name: os.environ.get(name) for name in ("PATH", "GPU_ARCHS")}
    available, torch.cuda.is_available = torch.cuda.is_available, lambda: True
    try:
        with tempfile.TemporaryDirectory(prefix="compass-arch-") as tmpdir:
            _declare_arch(tmpdir, arch)
            from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
            from aiter.utility import dtypes  # noqa: F401  its fp8 resolves here

            get_gfx(), get_gfx_runtime()
    finally:
        torch.cuda.is_available = available
        for name, value in environ.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def group(tp: int, dp: int, pp: int = 1, stage: int = 0, pcp: int = 1) -> dict:
    """A TP x DP process group in one process, its transport declined, with
    `pcp` prefill context-parallel ranks a stage, as a simulated rank builds
    them; over `pp` pipeline stages, this process the first TP and PCP rank of
    stage `stage`, as ATOM numbers a stage's ranks, so a model builds that
    stage's layers.

    Every shard is the one a `tp`-way deployment holds and every collective ATOM
    issues is dispatched; aiter's `all_reduce_` and fused all-reduce norms
    answer from their fakes. The
    legacy `c10d` collectives ATOM reaches have no fake kernel, so they go
    through their functional forms, which give the same shapes, and copy the
    result back under `standing_in`, since the legacy ones write in place.
    """
    import torch.distributed as dist
    from torch.distributed import _functional_collectives as functional
    from torch.testing._internal.distributed.fake_pg import FakeStore

    world, rank = tp * pcp * pp * dp, stage * tp * pcp
    os.environ.update(RANK=str(rank), LOCAL_RANK="0", WORLD_SIZE=str(world))
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(map(str, range(world)))
    dist.init_process_group(
        backend="fake", store=FakeStore(), rank=rank, world_size=world
    )

    from aiter.dist import parallel_state

    group, new_group = parallel_state.init_model_parallel_group, dist.new_group

    def no_transport(*args, **kwargs):
        kwargs.update(
            use_device_communicator=False, use_message_queue_broadcaster=False
        )
        return group(*args, **kwargs)

    def fake_backend(ranks=None, **kwargs):
        kwargs.pop("pg_options", None)
        return new_group(ranks, **{**kwargs, "backend": "fake"})

    parallel_state.init_model_parallel_group, dist.new_group = (
        no_transport,
        fake_backend,
    )
    try:
        parallel_state.init_distributed_environment(
            world_size=tp * pcp * pp,
            rank=rank,
            backend="fake",
            local_rank=0,
            data_parallel_size=dp,
        )
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            data_parallel_size=dp,
            prefill_context_model_parallel_size=pcp,
            backend="fake",
        )
    finally:
        parallel_state.init_model_parallel_group, dist.new_group = group, new_group

    coordinator = parallel_state.GroupCoordinator
    per_group = coordinator.fused_allreduce_rmsnorm_quant_per_group

    @functools.wraps(per_group)  # ATOM reads `gemma_norm` off its signature
    def fused_allreduce_rmsnorm_quant_per_group(self, *args, **kwargs):
        # aiter asks for a communicator before it dispatches its registered op,
        # whose fake answers; the op itself never reaches this stand-in.
        declined, self.device_communicator = self.device_communicator, object()
        try:
            return per_group(self, *args, **kwargs)
        finally:
            self.device_communicator = declined

    coordinator.fused_allreduce_rmsnorm_quant_per_group = (
        fused_allreduce_rmsnorm_quant_per_group
    )
    gather = coordinator.all_gather

    def all_gather(self, input_, use_custom=False, dim=-1):
        # aiter takes its custom all-gather on a group with no communicator to
        # ask, as a capture's is: the NCCL path instead, which reaches
        # `all_gather_into_tensor` below, for every caller (DeepSeek-V4.1's
        # Engram TP gather, its mono decode's row gather), declared as
        # `custom_to_nccl`.
        custom = use_custom and self.device_communicator is not None
        return gather(self, input_, use_custom=custom, dim=dim)

    coordinator.all_gather = all_gather

    def all_gather_into_tensor(output, input, group=None, async_op=False):
        with _stand_in():
            gathered = functional.all_gather_tensor(input, 0, group or dist.group.WORLD)
            output.copy_(gathered.reshape(output.shape))

    def broadcast(tensor, src=0, group=None, async_op=False):
        with _stand_in():
            tensor.copy_(functional.broadcast(tensor, src, group or dist.group.WORLD))

    def all_to_all_single(output, input, *args, group=None, async_op=False):
        with _stand_in():
            sent = functional.all_to_all_single(input, None, None, group)
            output.copy_(sent)

    dist.all_gather_into_tensor, dist.broadcast = all_gather_into_tensor, broadcast
    dist.all_to_all_single = all_to_all_single
    dist.barrier = lambda *args, **kwargs: None  # no shape, nobody to wait for
    # A rank-local verdict every rank of a CPU group takes alike (the agreed KV
    # budget among them): every rank of a capture is this one, so the group's
    # most is this rank's own value, with no all-reduce on a fake tensor.
    from atom.distributed import group_agreement

    group_agreement.group_max = lambda value, group: value
    return {
        "world_size": parallel_state.get_tp_group().world_size,
        "dp": parallel_state.get_dp_group().world_size,
        "declined": ["device_communicator", "message_queue_broadcaster", "barrier"],
        "functional": ["all_gather_into_tensor", "broadcast", "all_to_all_single"],
        "communicator_checked_only": ["fused_allreduce_rmsnorm_quant_per_group"],
        "custom_to_nccl": ["all_gather"],
        "own_verdict": ["group_max"],
    }


def uncached_bytes(nbytes, device):
    """A mono runner's uncached scratch, of the size it asks for, on the
    declared device: a plain tensor, since a capture reads no value through
    it and every rank of a capture is this one."""
    return torch.empty(nbytes, dtype=torch.uint8, device=device)


def scratch_word(scratch, area, name=""):
    """A mono runner's copy word for its dual area, as a capture declares it:
    0, every XCD reading each page's copy 0, the word ATOM falls back to when
    its NUMA calibration finds no home rule. The calibration times round trips
    on the device; the word is a kernel argument, not a build's constant, so
    the kernels a capture records are the same whatever it is."""
    return 0


class PeerView(peer_memory.PeerView):
    """Every rank's address of a device allocation this rank holds, on the
    declared device: no IPC handle exchange, since every rank of a capture is
    this one, so every peer's address is this rank's. Closing it unmaps
    nothing."""

    def __init__(self, make_local, rank=0, npes=1, group=None, what="peer memory"):
        if not 0 <= rank < npes:
            raise ValueError(f"rank must be in [0, {npes}), got {rank}")
        self.rank, self.npes, self.group = rank, npes, group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._remote_bases, self._safety_barrier_complete = [], True
        self.local_address = make_local()
        self.addresses = torch.full(
            (npes,), self.local_address, dtype=torch.int64, device=self.device
        )


class PeerBuffer(peer_memory.PeerBuffer):
    """A mono runner's peer buffer of the sizes it asks for, on the declared
    device: no IPC heap and no handle exchange, since every rank of a capture
    is this one. Its data and never-zeroed regions are tensors of their own,
    and every peer's address is this rank's. Closing it frees nothing."""

    def __init__(self, nbytes, group, rank, npes, device, plain_bytes=0):
        self.local, self.rank, self._opened = 0, rank, []
        self.bytes = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.plain = torch.empty(plain_bytes, dtype=torch.uint8, device=device)
        self.addresses = torch.zeros(npes, dtype=torch.int64, device=device)
