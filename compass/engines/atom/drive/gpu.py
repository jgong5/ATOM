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
"""

import re
import subprocess
from contextlib import contextmanager
from functools import cache, partial
from pathlib import Path

from compass.cost import node
from compass.cost.node import GpuRefusal, _nodes, kfd_pid, smi

PREFLIGHT = Path(__file__).resolve().parents[4] / "scripts/compass/preflight.sh"
#: preflight.sh bounds its own rocminfo at 25 s; this bounds the rest of it.
PREFLIGHT_TIMEOUT_S = 300
_ON = re.compile(r"PID (\d+) is using \d+ DRM device\(s\):\n([\d ]*)")
_PID = re.compile(r"PID (\d+) is using")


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
    proc = node.KFD / "proc" / pid
    if not proc.is_dir():
        return 0
    try:
        gpu_id = (
            (node.KFD / f"topology/nodes/{nodes()[gpu]}/gpu_id").read_text().strip()
        )
        return int((proc / f"vram_{gpu_id}").read_text())
    except FileNotFoundError:
        return 0
