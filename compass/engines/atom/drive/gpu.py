# SPDX-License-Identifier: MIT
"""The checks a GPU command makes before it starts its server or engine and
after it stops: the node passes `scripts/compass/preflight.sh`, and no process
is on a GPU the run names.

A command names every GPU it uses by `--gpu`; there is no default device. Both
checks keep `rocm-smi`'s process listing in the run's directory, as
`gpu_before.txt` and `gpu_after.txt`, and read it as `cctraces_sim.sh` does: a
process is on a GPU when its `PID <n> is using <k> DRM device(s):` entry lists
that GPU's index, or when KFD charges it memory of that GPU
(`/sys/class/kfd/kfd/proc/<n>/vram_<gpu_id>`), which also counts a process that
holds memory there without having opened the GPU's DRM device.

The listing's PIDs are the kernel's. The calling process, which may itself hold
a named GPU's memory (importing LMCache opens a HIP context), is left out by
its own KFD entry (`kfd_pid`), whose PID differs from the one it sees in a
container. The run's own processes are told apart by when the checks run: before
the run none has started, and after it every one has exited, so any other
process listed on a named GPU at either check is not this run's.

`--gpu` and the listing use rocm-smi's GPU indexes; HIP and KFD's memory number
GPUs by KFD node, the one `rocm-smi --showhw` lists for each (`_nodes`). Under
ROCm's own mask, `ROCR_VISIBLE_DEVICES` (a shared node's GPU pool hands out
GPUs as their `GPU-<unique id>`), HIP numbers only the GPUs it lists, in its
order (`_masked`), and rocm-smi still lists every GPU of the node.
`hip_visible` maps rocm-smi's indexes to HIP's ordinals, `smi_gpus` back.
"""

import argparse
import os
import re
import subprocess
from contextlib import contextmanager, suppress
from functools import cache, partial
from pathlib import Path

from compass.cost.refusal import Refusal

PREFLIGHT = Path(__file__).resolve().parents[4] / "scripts/compass/preflight.sh"
#: preflight.sh bounds its own rocminfo at 25 s; this bounds the rest of it.
PREFLIGHT_TIMEOUT_S = 300
SMI_TIMEOUT_S = 60
_ON = re.compile(r"PID (\d+) is using \d+ DRM device\(s\):\n([\d ]*)")
#: A `rocm-smi --showhw` row: the GPU's index, then its KFD node.
_NODE = re.compile(r"^(\d+) +(\d+) ", re.MULTILINE)
#: A `rocm-smi --showuniqueid` row: the GPU's index, then its unique id.
_UNIQUE = re.compile(r"GPU\[(\d+)\][\s:]*Unique ID: (?:0x)?([0-9a-fA-F]+)")
MASK = "ROCR_VISIBLE_DEVICES"
_PID = re.compile(r"PID (\d+) is using")
KFD = Path("/sys/class/kfd/kfd")
SCHED = Path("/proc/self/sched")
DEV_KFD = Path("/dev/kfd")
#: Each process's KFD entry, by `os.getpid()`, once its own open added one.
_ADDED: dict[int, str] = {}


class GpuRefusal(Refusal):
    """A GPU the run did not have to itself, or a node preflight.sh failed on."""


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


def smi_gpus(ordinals: tuple[int, ...]) -> str:
    """`--gpu` for the HIP ordinals `ordinals`, the reverse of `hip_visible`:
    the GPU at each one's place among the GPUs HIP numbers (`_seen`); an
    ordinal past them refuses."""
    seen = _seen(_nodes(()))
    if past := [k for k in ordinals if k >= len(seen)]:
        raise GpuRefusal(
            f"HIP numbers rocm-smi GPUs {seen} alone, and the run names HIP "
            f"device {past}"
        )
    return ",".join(str(seen[k]) for k in ordinals)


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


@contextmanager
def quiet(gpus: tuple[int, ...], out: Path):
    """Refuse to start the run unless the node passes preflight.sh and no
    process is on a GPU in `gpus`; at the run's stop, however it ended, check
    the same and fail the run, naming each process found.

    Enter it before the run touches a GPU, and leave it once the run's
    processes have exited.
    """
    if held := _check(gpus, out, "before"):
        raise GpuRefusal(f"{held} before the run, so it was not started")
    try:
        yield
    finally:
        if held := _check(gpus, out, "after"):
            raise GpuRefusal(f"{held} after the run, so it fails")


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


def _check(gpus: tuple[int, ...], out: Path, when: str) -> str:
    """Run preflight.sh and save the process listing; name what is on `gpus`."""
    log = out / f"preflight_{when}.txt"
    with log.open("w") as f:
        # A file, not a pipe: a rocminfo wedged past preflight's own timeout
        # cannot be killed and would hold a pipe open for ever.
        flight = subprocess.Popen(
            ["bash", str(PREFLIGHT)], stdout=f, stderr=subprocess.STDOUT
        )
        try:
            rc = flight.wait(PREFLIGHT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            flight.kill()
            rc = f"no exit in {PREFLIGHT_TIMEOUT_S} s"
    if rc != 0:
        raise GpuRefusal(f"preflight.sh failed {when} the run ({rc}); see {log}")
    listing = smi("--showpids", "--showpidgpus")
    (out / f"gpu_{when}.txt").write_text(listing)
    on = {pid: drm.split() for pid, drm in _ON.findall(listing)}
    nodes = cache(partial(_nodes, gpus))
    me = kfd_pid()
    return ", ".join(
        f"GPU {gpu} has PID {pid} on it"
        for pid in _PID.findall(listing)
        if pid != me
        for gpu in gpus
        if str(gpu) in on.get(pid, ()) or _vram(pid, nodes, gpu)
    )


def _vram(pid: str, nodes, gpu: int) -> int:
    """Bytes of GPU `gpu`'s memory KFD charges to `pid`; 0 once it has exited.
    KFD names the GPU by its node's `gpu_id`; `nodes()` gives that node.
    The topology is read only for a process KFD lists: a container without the
    GPU devices may not read it."""
    proc = KFD / "proc" / pid
    if not proc.is_dir():
        return 0
    try:
        gpu_id = (KFD / f"topology/nodes/{nodes()[gpu]}/gpu_id").read_text().strip()
        return int((proc / f"vram_{gpu_id}").read_text())
    except FileNotFoundError:
        return 0
