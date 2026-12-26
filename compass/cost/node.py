# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The node a command runs on, read with no engine: its GPUs and the processes
on them (`smi`, `kfd_pid`), the stack and devices a machine spec states
(`_stack`, `_device`), its compilers' cache roots and a library per stack of
the artifacts compiled there (`library`), and a server's process group's stop
(`_stop`).

`--gpu` and the listing use rocm-smi's GPU indexes; HIP and KFD's memory number
GPUs by KFD node, the one `rocm-smi --showhw` lists for each (`_nodes`). Under
ROCm's own mask, `ROCR_VISIBLE_DEVICES` (a shared node's GPU pool hands out
GPUs as their `GPU-<unique id>`), HIP numbers only the GPUs it lists, in its
order (`_masked`), and rocm-smi still lists every GPU of the node.
`hip_visible` maps rocm-smi's indexes to HIP's ordinals.
"""

import argparse
import ctypes
import importlib.util
import itertools
import json
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from compass.cost.artifacts.keys import NO_PTL
from compass.cost.artifacts.provenance import _run, module_root
from compass.cost.records import READY_FILE
from compass.cost.refusal import Refusal

SMI_TIMEOUT_S = 60
#: A `rocm-smi --showhw` row: the GPU's index, then its KFD node.
_NODE = re.compile(r"^(\d+) +(\d+) ", re.MULTILINE)
#: A `rocm-smi --showuniqueid` row: the GPU's index, then its unique id.
_UNIQUE = re.compile(r"GPU\[(\d+)\][\s:]*Unique ID: (?:0x)?([0-9a-fA-F]+)")
MASK = "ROCR_VISIBLE_DEVICES"
KFD = Path("/sys/class/kfd/kfd")
SCHED = Path("/proc/self/sched")
DEV_KFD = Path("/dev/kfd")
#: The blocking-call tool's file and soname, by which a process finds it loaded.
LIBRARY = "libcompass_blocked.so"
#: Each process's KFD entry, by `os.getpid()`, once its own open added one.
_ADDED: dict[int, str] = {}


class GpuRefusal(Refusal):
    """A GPU the run did not have to itself, or a node preflight.sh failed on."""


class Blocked:
    """The tool loaded in this process: calling it reads the calling thread's
    nanoseconds inside each timed call, in the order of `names`."""

    def __init__(self, lib) -> None:
        lib.compass_blocked_name.restype = ctypes.c_char_p
        n = lib.compass_blocked_calls()
        self.names = tuple(lib.compass_blocked_name(i).decode() for i in range(n))
        self._sums = (ctypes.c_uint64 * n)()
        self._read = lib.compass_blocked_read

    def __call__(self) -> tuple[int, ...]:
        self._read(self._sums)
        return tuple(self._sums)

    def between(self, before, after) -> dict[str, int]:
        """The nanoseconds per call from reading `before` to reading `after`,
        each call that blocked."""
        return {n: b - a for n, a, b in zip(self.names, before, after) if b != a}


def loaded() -> Blocked | None:
    """The tool, if HIP's initialization loaded it into this process; None
    without it. Loaded with no dispatch table hooked, it refuses: its sums would
    read nothing blocked."""
    try:
        lib = ctypes.CDLL(LIBRARY, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    except OSError:
        return None
    if lib.compass_blocked_calls() < 0:
        raise RuntimeError(
            f"{LIBRARY} is loaded but HIP handed it no dispatch table to hook; "
            "it is loaded through ROCP_TOOL_LIBRARIES before HIP initializes"
        )
    return Blocked(lib)


def add_gpu_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gpu",
        required=True,
        type=_gpus,
        help="every GPU the run uses, comma-separated, as rocm-smi indexes them; "
        "there is no default device",
    )


def _gpus(text: str) -> tuple[int, ...]:
    gpus = tuple(int(p) for p in text.split(",") if p.isdigit())
    if len(gpus) != len(text.split(",")) or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of distinct GPU indices"
        )
    return gpus


def smi(*args: str) -> str:
    """What `rocm-smi <args>` prints, or a refusal when it fails."""
    done = subprocess.run(
        ["rocm-smi", *args],
        capture_output=True,
        text=True,
        timeout=SMI_TIMEOUT_S,
        check=False,
    )
    if done.returncode:
        raise GpuRefusal(
            f"rocm-smi {' '.join(args)} exited {done.returncode}: {done.stderr.strip()}"
        )
    return done.stdout


def _nodes(gpus: tuple[int, ...]) -> dict[int, int]:
    """Each rocm-smi GPU's KFD node; refuses a GPU of `gpus` it lacks, or a shared node."""
    node = {int(g): int(n) for g, n in _NODE.findall(smi("--showhw"))}
    if missing := [gpu for gpu in gpus if gpu not in node]:
        raise GpuRefusal(f"rocm-smi --showhw lists no GPU {missing}")
    if len(set(node.values())) != len(node):
        raise GpuRefusal(f"rocm-smi --showhw puts two GPUs on one KFD node: {node}")
    return node


def hip_visible(gpus: tuple[int, ...]) -> str:
    """`HIP_VISIBLE_DEVICES` for the rocm-smi GPUs `gpus`: each one's place
    among the GPUs HIP numbers (`_seen`); a GPU the mask hides refuses."""
    seen = _seen(_nodes(gpus))
    if hidden := [gpu for gpu in gpus if gpu not in seen]:
        raise GpuRefusal(
            f"{MASK} shows HIP rocm-smi GPUs {seen} alone, and the run names "
            f"GPU {hidden}"
        )
    return ",".join(str(seen.index(gpu)) for gpu in gpus)


def _seen(node: dict[int, int]) -> list[int]:
    """The rocm-smi GPUs HIP numbers, in its order: under `MASK` the ones it
    lists (`_masked`), else every GPU `node` maps, by its KFD node's rank."""
    listed = _masked(node)
    return sorted(node, key=node.__getitem__) if listed is None else listed


def _masked(node: dict[int, int]) -> list[int] | None:
    """The rocm-smi GPUs `MASK` shows HIP, in the order it lists them, which is
    the order HIP numbers them in; None where it is unset. Set but blank, it
    shows none, as ROCm reads it. An entry is a GPU's `GPU-<unique id>`, as
    `rocm-smi --showuniqueid` prints it, or ROCm's own ordinal: the rank of the
    GPU's KFD node, `node` mapping each rocm-smi GPU to its own. An entry that
    names no GPU, or one an earlier entry names, refuses."""
    mask = os.environ.get(MASK)
    if mask is None:
        return None
    ranked = sorted(node, key=node.__getitem__)
    unique = None
    listed = []
    entries = mask.split(",") if mask.strip() else []
    for entry in (e.strip() for e in entries):
        gpu = None
        if entry.isdigit() and int(entry) < len(ranked):
            gpu = ranked[int(entry)]
        elif entry[:4].upper() == "GPU-":
            if unique is None:
                found = _UNIQUE.findall(smi("--showuniqueid"))
                unique = {_unique_id(u): int(g) for g, u in found}
            gpu = unique.get(_unique_id(entry[4:]))
        if gpu is None:
            raise GpuRefusal(
                f"{MASK}={mask}: {entry!r} is neither a GPU's unique id rocm-smi "
                f"--showuniqueid prints nor an ordinal below {len(ranked)}"
            )
        if gpu in listed:
            raise GpuRefusal(f"{MASK}={mask}: {entry!r} names GPU {gpu} again")
        listed.append(gpu)
    return listed


def _unique_id(text: str) -> str:
    """A unique id as hex digits, so `GPU-00ab` and rocm-smi's `0xab` match."""
    return text.lower().removeprefix("0x").lstrip("0")


def kfd_pid() -> str:
    """This process's PID as KFD lists it: the KFD entry its first open of
    `/dev/kfd` added, which takes that open before the process opens a GPU;
    without one, the PID `/proc/self/sched` prints."""
    procs = KFD / "proc"

    def listed() -> list[str]:
        return os.listdir(procs) if procs.is_dir() else []

    if os.getpid() not in _ADDED:
        seen = listed()
        with suppress(OSError), DEV_KFD.open("rb"):
            # ponytail: a neighbour opening KFD in the same instant adds a
            # second entry; neither is taken, and the checks may name this one.
            if len(added := [p for p in listed() if p not in seen]) == 1:
                _ADDED[os.getpid()] = added[0]
    if _ADDED.get(os.getpid()) in listed():
        return _ADDED[os.getpid()]
    return re.search(r"\((\d+), #threads", SCHED.read_text()).group(1)


#: rocm-smi's series is this brand and then the model a machine spec names.
BRAND = "AMD Instinct "
#: The model a machine spec names for each PCI device id (rocm-smi's model),
#: for a card whose series is not the brand and a model.
MODELS = {"0x75a3": "MI355X", "0x75c7": "MI455X"}
#: The hex digits of aiter's commit a machine spec pins; git's own default
#: follows the checkout's object count, and a shallow clone reads fewer.
AITER_ABBREV = 9
#: Where a card's PCI device is, by bus; `/sys/class/drm/card<n>/device` links here.
PCI = "/sys/bus/pci/devices"


def _stack() -> dict:
    """The stack this process runs, as a machine spec pins it: ROCm's version,
    aiter's commit, RCCL's version and torch's. It needs no engine, so a
    command can read it before it starts one."""
    import torch

    rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / ".info" / "version"
    return {
        "rocm": rocm.read_text().strip(),
        "aiter": _commit(module_root("aiter")),
        "rccl": ".".join(map(str, torch.cuda.nccl.version())),
        "torch": torch.__version__,
    }


def _device(gpus: tuple[int, ...]) -> list[dict]:
    """Each GPU's index, and its name and arch as a machine spec states them,
    from rocm-smi's series and gfx version, or `MODELS` when the series is not
    the brand and a model; a GPU it does not list or a model `MODELS` lacks
    refuses. Each also names its card's PCI bus as rocm-smi's bus listing
    names it, in the lower case of its sysfs directory."""
    if not gpus:
        return []
    cards = json.loads(smi("--showproductname", "--json"))
    missing = [gpu for gpu in gpus if f"card{gpu}" not in cards]
    if missing:
        raise GpuRefusal(f"rocm-smi lists no GPU {missing}; it lists {list(cards)}")
    buses = json.loads(smi("--showbus", "--json"))
    return [
        {
            "index": gpu,
            "name": _model(gpu, cards[f"card{gpu}"]),
            "arch": cards[f"card{gpu}"]["GFX Version"],
            "bus": buses[f"card{gpu}"]["PCI Bus"].lower(),
        }
        for gpu in gpus
    ]


def _ptl(gpus: tuple[int, ...], buses=None) -> str:
    """The PTL state of `gpus`' cards, each read from `ptl_enable` under its
    PCI device, as `buses`, rocm-smi's bus listing, names it, read when not
    given, and `NO_PTL` for a card with no `ptl` directory; cards that disagree
    refuse, naming each."""
    buses = buses or (json.loads(smi("--showbus", "--json")) if gpus else {})
    read = {}
    for gpu in gpus:
        ptl = Path(PCI) / buses[f"card{gpu}"]["PCI Bus"].lower() / "ptl"
        read[gpu] = (ptl / "ptl_enable").read_text().strip() if ptl.is_dir() else NO_PTL
    if len(set(read.values())) > 1:
        cards = ", ".join(f"GPU {gpu} {ptl}" for gpu, ptl in read.items())
        raise GpuRefusal(f"the cards of this run disagree on PTL: {cards}")
    return next(iter(read.values()), NO_PTL)


def _model(gpu: int, card: dict) -> str:
    """The model a machine spec names GPU `gpu` by, from its rocm-smi `card`."""
    series, model = card["Card Series"], card.get("Card Model")
    if series.startswith(BRAND):
        return series.removeprefix(BRAND)
    if model in MODELS:
        return MODELS[model]
    raise GpuRefusal(
        f"GPU {gpu} is {series} with model {model}, which no machine spec names"
    )


def _commit(root: str) -> str:
    """The commit of the checkout at `root` in `AITER_ABBREV` hex digits, and
    `-dirty` when a tracked file differs: with every tag excluded, `git
    describe` names the commit itself. A root git cannot name refuses."""
    argv = ["git", "-C", root, "describe", "--always", "--dirty", "--exclude=*"]
    code, commit, error = _run([*argv, f"--abbrev={AITER_ABBREV}"])
    if code or not commit:
        raise ValueError(f"git names no commit at {root}: {error or 'no output'}")
    return commit


def _roots() -> dict[Path, str]:
    """Each cache root, mapped to the compiler `NAMES` keys it by.

    aiter builds each JIT module in its own directory under a ``build``
    directory of a JIT root: its package's ``jit`` or ``AITER_JIT_DIR``,
    ``~/.aiter``, which holds ``jit`` when the package's is read-only, and
    ``AITER_ROOT_DIR``, ``~/.aiter`` unless set, where its templated modules
    build; `compile_hsaco` its kernels in ``build/<gfx arch>``. FlyDSL
    compiles each kernel in its own directory under
    ``FLYDSL_RUNTIME_CACHE_DIR``, the package's ``jit/flydsl_cache`` unless
    set, and Triton and Inductor in their cache directories. The roots are
    found from the installed aiter, which is not imported."""
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir
    from triton import knobs

    try:
        spec = importlib.util.find_spec("aiter")
    except ValueError:  # an `aiter` in sys.modules with no spec, as a stub is
        spec = None
    package = [Path(p, "jit") for p in (spec and spec.submodule_search_locations) or ()]
    env = [
        Path(os.environ[k])
        for k in ("AITER_JIT_DIR", "AITER_ROOT_DIR")
        if os.environ.get(k)
    ]
    flydsl = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    flydsl = [flydsl] if flydsl else [p / "flydsl_cache" for p in package]
    inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or default_cache_dir()
    return (
        {p: "aiter" for p in (Path.home() / ".aiter", *env, *package)}
        | {Path(p): "flydsl" for p in flydsl}
        | {Path(knobs.cache.dir): "triton", Path(inductor): "inductor"}
    )


def _file(name: str) -> str:
    return name.split(".")[0].removeprefix("__grp__")


def _module(parts: tuple[str, ...]) -> tuple[str, tuple] | None:
    """The module whose build directory holds the path `parts` names under a
    root, the directory after its first ``build`` when the path is inside it,
    and that directory's parts; or `compile_hsaco`'s kernel there, and its
    files' parts less their suffix."""
    i = parts.index("build") if "build" in parts else len(parts)
    if len(parts) > i + 2 and parts[i + 1].startswith("gfx"):  # compile_hsaco's
        return _file(parts[i + 2]), (*parts[: i + 2], _file(parts[i + 2]))
    return (parts[i + 1], parts[: i + 2]) if len(parts) > i + 2 else None


def _flydsl_kernel(parts: tuple[str, ...]) -> tuple[str, tuple] | None:
    """A FlyDSL kernel, named by its directory, and one build of it: the key
    its ``<key>.lock`` and ``<key>.pkl`` share, as parts. A directory holds a
    build per key, each compiled on its own."""
    return (parts[0], (*parts[:-1], _file(parts[-1]))) if len(parts) > 1 else None


#: How each compiler names the compile that wrote a path, given its parts under
#: the compiler's root, with the parts naming its artifact: the directory or
#: the path less suffix that the compile's files, and no other's, share.
NAMES = {
    "aiter": _module,
    "flydsl": _flydsl_kernel,
    "triton": lambda parts: (_file(parts[-1]), parts[:-1]),
    "inductor": lambda parts: (_file(parts[-1]), parts[:-1]),
}
#: The libraries' directory under an artifact store's root.
ROOT = "jit"
#: Where a library mirrors the cache roots.
ROOTS = "roots"


def stack_key(stack: dict, device: list[dict]) -> str:
    """A library's name: `stack`, the stack run.json's ``stack`` states (ROCm's
    version, aiter's commit, RCCL's and torch's), this process's Triton and
    FlyDSL versions, and the gfx arch of `device`, run.json's ``device``."""
    import triton

    try:
        flydsl = version("flydsl")
    except PackageNotFoundError:
        flydsl = "none"
    stack = {**stack, "triton": triton.__version__, "flydsl": flydsl}
    arch = sorted({gpu["arch"] for gpu in device})
    return "_".join([*(f"{k}-{v}" for k, v in stack.items()), *arch])


def library(store, stack: dict, device: list[dict]) -> Path:
    """The library `stack_key` names in the artifact store whose root is
    `store`, under its ``jit`` directory: a library of compiled JIT artifacts
    per stack, so a container compiles a key the stack has already compiled
    once, in any container, never again. A library is what a container can
    read of its stack, since an artifact is reusable only on the stack that
    compiled it and each compiler's own key separates the rest. It mirrors each
    cache root (`_roots`), by its absolute path, under ``roots``. `restore`
    merges it into those roots before a real server starts; `save` writes back,
    once the server has stopped, each artifact the roots finished at or after a
    time. Both copy only finished artifacts, judged per compiler (`_finished`),
    keep each file's mtime, so `step_labels.builds_since` names nothing
    restored, and never replace a file: each file is copied beside its place
    under a temporary name and linked into it, an artifact's files in an order
    that puts last the one its compiler looks for. Two saves at once leave the
    union of their artifacts."""
    return Path(store, ROOT, stack_key(stack, device))


def restore(library) -> None:
    """Merge `library`'s finished artifacts into the cache roots, leaving every
    file a root has."""
    for root, compiler in _roots().items():
        mirror = _mirror(library, root)
        for files in _finished(mirror, compiler):
            _place(files, mirror, root)


def save(library, since_ns: int) -> None:
    """Write into `library` each finished artifact of the cache roots with a
    file written at or after `since_ns`, wall clock nanoseconds."""
    for root, compiler in _roots().items():
        for files in _finished(root, compiler):
            if max(f.lstat().st_mtime_ns for f in files) >= since_ns:
                _place(files, root, _mirror(library, root))


def _mirror(library, root) -> Path:
    return Path(library, ROOTS, Path(root).absolute().relative_to("/"))


def _place(files, src: Path, dst: Path) -> None:
    """Copy `files`, under `src`, to the same paths under `dst`, in order,
    each staged beside its place and linked into it, unless one is there."""
    for f in files:
        to = dst / f.relative_to(src)
        if os.path.lexists(to):
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        fd, staged = tempfile.mkstemp(prefix=f".{to.name}.", dir=to.parent)
        os.close(fd)
        try:
            shutil.copy2(f, staged)
            os.link(staged, to)
        except FileExistsError:  # another save placed it meanwhile
            pass
        finally:
            os.unlink(staged)


def _finished(root, compiler: str):
    """Each finished artifact under `root`, a cache root of `compiler`, as the
    list of its files, the one its compiler looks for last. A dot file is a
    temporary, never an artifact's, as is a Triton ``tmp.`` directory."""
    for top, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith((".", "tmp."))]
        files = sorted(Path(top, n) for n in names if not n.startswith("."))
        yield from RULES[compiler](Path(top), files, Path(root))


def _aiter(top: Path, files: list, root: Path):
    """A module's ``<name>.so`` beside its ``build`` directory, unless that
    holds the build's lock ``lock_<name>``; a templated module's
    ``build/<folder>/lib.so``, unless its folder holds ``lock``; and
    `compile_hsaco`'s ``build/<gfx arch>/<f>.hsaco`` and its ``<f>.json``,
    unless ``<f>.lock`` is beside them. A build's other files are its own."""
    in_build = top.parent.name == "build"
    for f in files:
        if f.suffix == ".so" and "build" not in f.relative_to(root).parts:
            if not (top / "build" / f"lock_{f.stem}").exists():
                yield [f]
        elif f.name == "lib.so" and in_build and not (top / "lock").exists():
            yield [f]
        elif f.suffix == ".hsaco" and in_build and top.name.startswith("gfx"):
            meta = f.with_suffix(".json")
            if meta.exists() and not f.with_suffix(".lock").exists():
                yield [meta, f]


def _flydsl(top: Path, files: list, root: Path):
    """A kernel's ``<key>.pkl``, which FlyDSL writes whole, with its
    ``<key>.lock``."""
    for f in files:
        if f.suffix == ".pkl" and f.with_suffix(".lock").exists():
            yield [f.with_suffix(".lock"), f]


def _kernels(top: Path, files: list, root: Path, inductor=False):
    """A Triton key's directory once it holds its ``__grp__`` json, which
    Triton writes after the files it lists, and an autotune result's
    ``.autotune.json``, which it writes whole. Under Inductor's root, outside
    its ``triton`` directory, each file too, which Inductor writes whole."""
    group = [f for f in files if f.name.startswith("__grp__")]
    if group:
        yield [*(f for f in files if f not in group), *group]
    elif inductor and "triton" not in top.relative_to(root).parts:
        yield from ([f] for f in files)
    else:
        yield from ([f] for f in files if f.name.endswith(".autotune.json"))


RULES = {
    "aiter": _aiter,
    "flydsl": _flydsl,
    "triton": _kernels,
    "inductor": partial(_kernels, inductor=True),
}
POLL_S = 0.5
#: Seconds the group has to leave after SIGTERM. ATOM's server waits
#: ATOM_SHUTDOWN_TIMEOUT_S for its engines, and they as long for their workers.
STOP_GRACE_S = 60
#: Seconds `client.sh --stop` gives the command it stops to leave, unless its
#: WAIT_S says otherwise.
CLIENT_WAIT_S = 600


@contextmanager
def _stop_signals():
    """A list SIGINT and SIGTERM append to instead of ending the command, so
    the server is stopped before the command goes on."""
    got = []
    old = {
        s: signal.signal(s, lambda signum, frame: got.append(signum))
        for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield got
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


#: Its ``raised``, there from a server's start (`launched`) until it is reaped (`Command.end`), holds back
#: `sigterm_raises`'s raise. Signals are handled in the main thread, so a pool thread's own is never read.
_HELD = threading.local()


def _release() -> None:
    """Raise what was held, and hold no more."""
    if raised := vars(_HELD).pop("raised", None):
        raise raised


@contextmanager
def sigterm_raises(prog: str, stopping=None):
    """Under it, SIGTERM raises a SystemExit naming `prog` and the signal, so
    a start waited for (`launched`) is ended, as on Ctrl-C. Either sets the
    event `stopping`, where given, and says that later ones are ignored."""

    def stop(signum, frame):
        # GNU timeout signals the command, then its process group: a repeat must
        # not cut the stop short. Not SIG_IGN, which a process started later inherits.
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: None)
        if stopping:
            stopping.set()
        with suppress(OSError):  # a stderr whose reader left
            said = f"stopping, for at most {START_S // 60} minutes a server"
            os.write(2, f"{prog}: {said}; a second signal is ignored\n".encode())
        raised = SystemExit(f"{prog}: stopped by signal {signum}")
        if signum == signal.SIGINT:
            raised = KeyboardInterrupt()
        if not hasattr(_HELD, "raised"):
            raise raised
        _HELD.raised = raised

    was = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in was.items():
            signal.signal(s, handler)


def _stop(group: int, kfd=None, written=None) -> None:
    """SIGTERM the process group `group`; SIGKILL what is left after
    `STOP_GRACE_S`. Given `kfd`, the processes KFD listed before the server
    started, the group has left only once KFD lists none it did not, as it
    lists an exited process until the driver releases it; its memory can
    read as used a while longer, while the driver clears it. KFD names a
    process by a PID a container's /proc may not show, so no PID is mapped:
    another tenant's process that opened a GPU since holds the stop as long.
    Given `written`, a file the group's leader, process `group`, writes as it
    stops, the SIGKILL also waits until the leader has written it or exited,
    at most until `STOP_GRACE_S` before `CLIENT_WAIT_S` runs out: a simulated
    run's server writes its run summary after SIGTERM, over a minute after a
    3600 s window."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass
        for k in range(int(max(STOP_GRACE_S, CLIENT_WAIT_S - STOP_GRACE_S) / POLL_S)):
            if not _live(group, kfd):
                return
            if k * POLL_S >= STOP_GRACE_S and not (
                sig == signal.SIGTERM and _writing(group, written)
            ):
                break
            time.sleep(POLL_S)


def _writing(group: int, written) -> bool:
    """Whether the group's leader, process `group`, has yet to write `written`
    and has not exited, a zombie has."""
    if written is None or written.exists():
        return False
    try:
        stat = Path(f"/proc/{group}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _kfd() -> set[str]:
    """The processes KFD lists, by name; none where there is no KFD."""
    try:
        return {p.name for p in (KFD / "proc").iterdir()}
    except FileNotFoundError:
        return set()


def _live(group: int, kfd=None) -> bool:
    """Whether a process of `group` has not exited, a zombie has, or, given
    `kfd`, KFD lists a process `kfd` does not."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, pgrp = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except OSError:
            continue
        if int(pgrp) == group and state != "Z":
            return True
    return kfd is not None and bool(_kfd() - kfd)


#: Seconds a start has to answer, and its stop to leave: deploy.sh's default
#: wait for each of its instances and its router.
START_S = 3 * 600


def launched(command: list, env: dict, at: Path, until) -> "Command":
    """`command` under `env`, run into `at` afresh, its output beside it in
    ``<at>.log``, and waited for until it leaves, the ``server.json`` it
    writes in `at` names its server, or `until()` holds, at most `START_S`. When
    the wait raises, as on Ctrl-C, which does not reach the command's session,
    the command is ended first."""
    shutil.rmtree(at, ignore_errors=True)
    at.parent.mkdir(parents=True, exist_ok=True)
    ready = at / READY_FILE
    server = _HELD.raised = None
    try:
        server = Command(command, env, at.with_name(at.name + ".log"))
        server.wait(
            int(START_S / POLL_S), lambda: ready.is_file() or until() or _HELD.raised
        )
    except BaseException:
        if server:
            server.end()
        _release()
        raise
    if _HELD.raised:
        server.end()
    return server


class Command:
    """A command in a process group of its own, run in the caller's directory
    under this process's environment and `env`, its output in `log`; once
    reaped, its exit ``status`` and the CPU seconds it and the processes it
    waited for took."""

    def __init__(self, command: list, env: dict, log: Path):
        self.log = log
        with log.open("w") as written:
            self.process = subprocess.Popen(
                list(map(str, command)),
                stdout=written,
                stderr=subprocess.STDOUT,
                env=os.environ | env,
                start_new_session=True,
            )
        self.status, self.cpu_s = None, 0.0

    def left(self) -> bool:
        """Whether it has exited, reaped here for its status and CPU seconds."""
        if self.status is None:
            pid, status, usage = os.wait4(self.process.pid, os.WNOHANG)
            if pid:
                self.status = os.waitstatus_to_exitcode(status)
                self.process.returncode = self.status
                self.cpu_s = usage.ru_utime + usage.ru_stime
        return self.status is not None

    def wait(self, polls: int | None, until) -> None:
        """Until it exits or `until()` holds, for at most `polls` polls, or
        with no bound when None."""
        for _ in itertools.count() if polls is None else range(polls):
            if self.left() or until():
                return
            time.sleep(POLL_S)

    def end(self) -> None:
        """Stop it with SIGTERM; SIGKILL its group after `START_S`; reap it;
        and raise a signal held since its start (`_HELD`)."""
        # Not Popen's own signalling: its poll would reap the process first.
        if not self.left():
            os.kill(self.process.pid, signal.SIGTERM)
            self.wait(int(START_S / POLL_S), lambda: False)
        if not self.left():
            os.killpg(self.process.pid, signal.SIGKILL)
            self.wait(None, lambda: False)
        _release()


def _child(fn, *args):
    """`fn(*args)` in a spawned process of its own: the device is free again
    at its end, and a capture's process-wide patches end with it."""
    spawn = multiprocessing.get_context("spawn")
    # A script read on stdin (`python3 -`, as deploy.sh builds its run file) names itself `<stdin>`, a file spawn
    # cannot re-import in the child (BrokenProcessPool); `fn` is imported by name, so the child needs no main module.
    main = sys.modules["__main__"]
    path = getattr(main, "__file__", None)
    hidden = path is not None and not os.path.exists(path)
    if hidden:
        del main.__file__
    try:
        with ProcessPoolExecutor(1, mp_context=spawn) as child:
            return child.submit(fn, *args).result()
    finally:
        if hidden:
            main.__file__ = path
