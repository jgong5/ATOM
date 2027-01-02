# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One real start of an engine's server, for the memory readings its ranks write.

`run` is an engine's measuring command: it starts the engine's server on the
GPUs `--gpu` names, one a rank, and stops it once it serves. No process holds
memory of those GPUs before the start or after it. The engine's own hook writes
each rank's file, ``{key, member}``, at the platform it is told: the cards',
this process's ROCm, aiter, RCCL and torch. The ranks agree on their key. The
directory `--out` names, a new one, gets the server's log, each rank's file and
``readings.json``, the ``{key, members}`` a run file's ``memory_readings`` entry
holds. `sizing_env` gives the environment variables an engine's key states.
"""

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch

from compass.core import runfile
from compass.core.recording import write_whole
from compass.cost import node
from compass.cost.artifacts import platform_of
from compass.cost.spec import across_ranks

START_TIMEOUT_S = 3600
SERVES = "Application startup complete"
#: The variables that size what torch's allocator and RCCL hold on a device, each
#: with what it reads as when unset, nothing where that is no single value.
SIZING = dict(
    entry.split("=")
    for entries in (
        # c10/core/AllocatorConfig.cpp and c10/cuda/CUDACachingAllocator.cpp.
        "PYTORCH_CUDA_ALLOC_CONF= PYTORCH_HIP_ALLOC_CONF= PYTORCH_ALLOC_CONF=",
        "PYTORCH_NO_CUDA_MEMORY_CACHING=0 PYTORCH_NO_HIP_MEMORY_CACHING=0",
        # A channel's buffers: `computeBuffSizes` of RCCL's init.cc.
        "NCCL_BUFFSIZE=4194304 NCCL_LL_BUFFSIZE= NCCL_LL128_BUFFSIZE=",
        # The channels: RCCL's init.cc, graph/connect.cc and graph/paths.cc.
        "NCCL_MIN_NCHANNELS=2 NCCL_MAX_NCHANNELS= NCCL_MIN_NRINGS= NCCL_MAX_NRINGS=",
        "NCCL_MIN_CTAS= NCCL_MAX_CTAS= NCCL_WORK_ARGS_BYTES= NCCL_NCHANNELS_PER_PEER=",
        "NCCL_MIN_P2P_NCHANNELS=1 NCCL_MAX_P2P_NCHANNELS= RCCL_SATURATE_P2P_NCHANNELS=",
        # What connects two ranks, made with the communicator, before any KV pool:
        # RCCL's graph/paths.cc, transport/, init.cc, misc/rocmwrap.cc and misc/msccl/.
        "NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL= NCCL_SHM_DISABLE=0 NCCL_NET_DISABLE_INTRA=1",
        "NCCL_P2P_USE_CUDA_MEMCPY=0 NCCL_SHM_USE_CUDA_MEMCPY=0 NCCL_SHM_MEMCPY_MODE=1",
        "RCCL_ENABLE_INTRANET=-2 RCCL_P2P_NET_DISABLE=1 NCCL_CUMEM_ENABLE=",
        "NCCL_RUNTIME_CONNECT=0 RCCL_MSCCL_WORK_FIFO_DEPTH=262144",
        # The topology and what they connect over: graph/topo.cc and search.cc.
        "NCCL_TOPO_FILE= NCCL_GRAPH_FILE= NCCL_RINGS= RCCL_TREES=",
        "RCCL_MODEL_MATCHING_DISABLE=0 RCCL_MSCCL_ENABLE=1 RCCL_MSCCL_FORCE_ENABLE=0",
        # The copy engines' all-reduce, two 256 MiB slots, and the symmetric memory it
        # needs: RCCL's ce_coll.cc, init.cc and dev_runtime.cc.
        "RCCL_CE_ALLREDUCE=0 NCCL_WIN_ENABLE=1 NCCL_LSA_TEAM_SIZE=0",
        # The direct all-reduce's scratch, which these move on a gfx1250 only.
        "RCCL_DDA_ENABLE=1 RCCL_DDA_THRESHOLD=134217728 RCCL_DDA_LL=1 RCCL_DDA_LL128=0",
        "RCCL_DDA_LL128_THRESHOLD=67108864 RCCL_DDA_FABRIC_BUFFER_SIZE=-1",
        "NCCL_MNNVL_ENABLE=2",
    )
    for entry in entries.split()
)
#: The variables that choose how RCCL runs a collective on one node, or set its speed.
#: RCCL drops choices of its own where `NCCL_ALGO` or `NCCL_PROTO` is set, even empty.
CHOOSING = tuple(
    name
    for names in (
        "NCCL_ALGO NCCL_PROTO RCCL_OVERRIDE_ALGO RCCL_OVERRIDE_PROTO",
        "RCCL_LL128_FORCE_ENABLE",
        # The tuner: RCCL reads its own table where no tuner or net plugin loads.
        "NCCL_TUNER_PLUGIN NCCL_TUNER_CONFIG_FILE NCCL_NET_PLUGIN",
        # The copy engines' and the direct all-reduce: `SIZING` has what sizes a buffer.
        "RCCL_FORCE_CE_ALLREDUCE NCCL_LAUNCH_ORDER_IMPLICIT",
        "RCCL_DDA_LL_ONESHOT_THRESHOLD RCCL_DDA_LL_TWOSHOT_THRESHOLD",
        # The direct all-gather, which RCCL 2.30 drops for an AINIC, then its sends.
        "RCCL_DIRECT_ALLGATHER_THRESHOLD RCCL_DIRECT_ALLGATHER_DISABLE",
        "RCCL_AINIC_ROCE NCCL_NET NCCL_CTA_POLICY NCCL_P2P_LL_THRESHOLD",
        "NCCL_P2P_LL128_THRESHOLD NCCL_ALLOC_P2P_NET_LL_BUFFERS NCCL_CHUNK_SIZE",
        "NCCL_P2P_PCI_CHUNKSIZE NCCL_P2P_NVL_CHUNKSIZE RCCL_P2P_BATCH_ENABLE",
        # What takes a network card inside the node, or a third card between two.
        "RCCL_INTRANET_THRESHOLD RCCL_P2P_NET_THRESHOLD NCCL_NVB_DISABLE",
        # The copy engines' all-gather.
        "RCCL_FORCE_CE RCCL_CE_MULTI_STREAMS RCCL_CE_BATCH_ASYNC_ENABLE",
        "RCCL_CE_COOP_LAUNCH",
        # The buffers a ring goes through and its order.
        "NCCL_GRAPH_REGISTER NCCL_P2P_READ_ENABLE NCCL_SHM_LOCALITY NCCL_RINGS_REMAP",
        "NCCL_LEGACY_CUDA_REGISTER NCCL_MULTI_SEGMENT_REGISTER NCCL_CUMEM_HOST_ENABLE",
        "NCCL_LOCAL_REGISTER TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
        # torch's own, some under two names: a NaN check before each collective, its
        # stream's priority, the host's wait for it, and an event at its start.
        "NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK TORCH_NCCL_NAN_CHECK",
        "TORCH_NCCL_HIGH_PRIORITY TORCH_NCCL_BLOCKING_WAIT NCCL_BLOCKING_WAIT",
        "TORCH_NCCL_ENABLE_TIMING NCCL_ENABLE_TIMING TORCH_NCCL_DESYNC_DEBUG",
        "NCCL_DESYNC_DEBUG TORCH_DISTRIBUTED_DEBUG",
        # Where a kernel reads its work, what it waits for, and who reads the links.
        "NCCL_WORK_FIFO_BYTES NCCL_GDRCOPY_ENABLE NCCL_GDRCOPY_FIFO_ENABLE",
        "NCCL_GRAPH_MIXING_SUPPORT CUDA_LAUNCH_BLOCKING NCCL_PROXY_APPEND_BATCH_SIZE",
        "NCCL_PROGRESS_APPENDOP_FREQ RCCL_USE_ROCM_SMI_LIB RCCL_USE_AMD_SMI_LIB",
        # The symmetric kernels, which the first two run without a registered window.
        "NCCL_SYM_NOWIN_ENABLE NCCL_SYM_KERNEL NCCL_SYM_CTAS RCCL_SYM_MODEL",
        # A ring's or a tree's kernel: its channels, threads, unrolling and fences.
        "NCCL_NTHREADS NCCL_LL128_NTHREADS NCCL_THREAD_THRESHOLDS",
        "RCCL_THREADS_PER_BLOCK RCCL_UNROLL_FACTOR RCCL_DISABLE_REDUCE_COPY_PIPELINING",
        "RCCL_GFX9_CHEAP_FENCE_OFF RCCL_CHEAP_POST_SEND_FENCE_OFF",
        # The direct collectives' kernels on a gfx1250.
        "RCCL_DDA_LL_THRESHOLD RCCL_DDA_FABRIC_MAXBLOCKS RCCL_DDA_LL128_AG_THREADS",
        "RCCL_DDA_LL128_AR_THREADS RCCL_DDA_LL128_RS_THREADS RCCL_DDA_LL128_A2A_LPB",
        "RCCL_DDA_LL128_A2A_THREADS RCCL_DDA_LL128_A2A_MAXBPP",
    )
    for name in names.split()
)
INFINIBAND = Path("/sys/class/infiniband")
#: The vendor and the first digits of the device of each kind of network card RCCL
#: 2.30 tells from the others; of two kinds with as many cards it takes the first here.
CARDS = {
    "mlx": ("0x15b3", ""),
    "ainic": ("0x1dd8", "0x10"),
    "bnxt": ("0x14e4", "0x1760"),
}


def rccl_env(home: str | None) -> dict[str, str]:
    """This process's environment and what RCCL's configuration files add to it,
    the user's looked for in `home`."""
    env = dict(os.environ)
    # As `initEnvFunc` of RCCL's misc/param.cc: a line sets what nothing before it did.
    user = env.get("NCCL_CONF_FILE") or ("" if home is None else f"{home}/.rccl.conf")
    for file in filter(os.path.isfile, (user, "/etc/rccl.conf")):
        lines = [os.fsdecode(x) for x in Path(file).read_bytes().splitlines()]
        env = dict(x.split("=", 1) for x in reversed(lines) if "=" in x) | env
    return env


def ainic(home: str | None) -> bool:
    """Whether RCCL 2.30 takes this node's network cards for AMD's AINIC, as
    `rcclDetectIBNics` of its transport/net.cc does: by the kind most of them are,
    of those `NCCL_IB_HCA` leaves. It passes over a card without a vendor or a device
    file, and so does this; one that is there and cannot be read raises."""
    env = rccl_env(home)
    if env.get("NCCL_NET", "").lower() == "rocm-ib":
        return True
    # At 0 an AINIC counts as no known kind, at 1 each other card. RCCL reads the
    # number in C, where `yes` is 0 and `0x1` is 1.
    switch = os.fsencode(env.get("RCCL_AINIC_ROCE") or "-1")
    strtoll = ctypes.CDLL(None).strtoll
    strtoll.restype = ctypes.c_longlong
    switch = strtoll(switch, None, 0)
    listed = env.get("NCCL_IB_HCA", "")
    names = listed.removeprefix("^").removeprefix("=").split(",")
    names = tuple(filter(None, (name.split(":")[0] for name in names)))
    found = []
    for card in INFINIBAND.iterdir() if INFINIBAND.exists() else ():
        taken = not names or card.name.startswith(names)
        if taken == listed.startswith("^"):
            continue
        try:
            vendor = (card / "device/vendor").read_text().strip()
            device = (card / "device/device").read_text()
        except FileNotFoundError:
            continue
        kinds = (
            k for k, (v, d) in CARDS.items() if v == vendor and device.startswith(d)
        )
        kind = next(kinds, "other")
        forced = switch == (0 if kind == "ainic" else 1)
        found.append("other" if forced else kind)
    return max(("other", *CARDS), key=found.count) == "ainic"


def sizing_env(
    ranks: int, home: str | None, also: tuple = (), **image: str
) -> dict[str, str]:
    """The variables of `SIZING` this process's environment, or a configuration
    file of RCCL's, takes off the value they have unset, or off the one the engine
    or its `image` sets, by name; one that names a file, with its digest. And those
    of `also` that are set, but to the image's value.
    RCCL looks for the user's configuration file in `home`, and its variables size
    nothing in an engine of one of `ranks`, which connects to none."""
    env = rccl_env(home)
    now = {name: env.get(name) or unset for name, unset in SIZING.items()}
    stated = {n: v for n, v in now.items() if v != image.get(n, SIZING[n])}
    if ranks == 1:
        return {n: v for n, v in stated.items() if n.startswith("PYTORCH_")}
    loads = "NCCL_ENV_PLUGIN", "MSCCL_SCHEDULER", "MSCCL_ALGO_DIR"
    if loaded := [name for name in loads if env.get(name)]:
        raise ValueError(
            f"{', '.join(loaded)}: gives RCCL settings or algorithms of its own, "
            "which a key cannot state; start without it"
        )
    switches = "NCCL_NET_DISABLE_INTRA", "RCCL_P2P_NET_DISABLE"
    if moved := [name for name in switches if name in stated]:
        raise ValueError(
            f"{', '.join(moved)}: sends a node's own traffic through its network cards, "
            "whose settings a key cannot state; start without it"
        )
    # RCCL's graph/search.cc skips its preset graphs with one of these set, if empty.
    stated |= {n: "" for n in ("NCCL_RINGS", "RCCL_TREES") if env.get(n) == ""}
    stated |= {n: env[n] for n in also if n in env and env[n] != image.get(n)}
    for name in sorted(stated.keys() & {"NCCL_TOPO_FILE", "NCCL_GRAPH_FILE"}):
        if not (file := Path(stated[name])).is_file():
            raise ValueError(f"{name}: no file at {file}; name another or unset it")
        stated[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return stated


def _platform(gpus: tuple[int, ...]) -> dict:
    """The platform of the rocm-smi GPUs `gpus` and this process's stack; aiter
    is the engine image's own wheel, which has a version and no commit."""
    devices = sorted({f"{gpu['name']} {gpu['arch']}" for gpu in node._device(gpus)})
    if len(devices) != 1:
        raise ValueError(f"the cards are {devices}; start on one device")
    root = os.environ.get("ROCM_PATH", "/opt/rocm")
    stack = {
        "rocm": Path(root, ".info", "version").read_text().strip(),
        "aiter": version("amd-aiter"),
        "rccl": ".".join(map(str, torch.cuda.nccl.version())),
        "torch": torch.__version__,
    }
    return platform_of(devices[0], stack, node._ptl(gpus))


def _quiet(gpus: tuple[int, ...], when: str) -> None:
    """Refuse where KFD charges a process, this one aside, memory of a GPU of
    `gpus`."""
    nodes, me = node._nodes(gpus), node.kfd_pid()
    for gpu in gpus:
        at = node.KFD / f"topology/nodes/{nodes[gpu]}/gpu_id"
        vram = f"vram_{at.read_text().strip()}"
        for pid in sorted(node._kfd() - {me}):
            try:
                held = int((node.KFD / "proc" / pid / vram).read_text())
            except FileNotFoundError:  # it has exited
                continue
            if held:
                raise node.GpuRefusal(
                    f"GPU {gpu} has PID {pid} on it, holding {held} bytes, {when}"
                )


def entry(ranks: dict[str, dict], cards: int, log: Path, check) -> dict:
    """The ``memory_readings`` entry of the files `ranks` of a start on `cards`
    cards, by member name, each member's ``record`` the digest of `log`;
    `check(member, name, key)` refuses a member the engine cannot read back."""
    if len(ranks) != cards:
        raise ValueError(
            f"{len(ranks)} ranks wrote readings on {cards} cards; see {log}"
        )
    first = next(iter(ranks.values()))["key"]
    if any(held["key"] != first for held in ranks.values()):
        raise ValueError(f"the ranks disagree on the key: {ranks}")
    record = "sha256:" + hashlib.sha256(log.read_bytes()).hexdigest()
    members = {
        name: held["member"] | {"record": record} for name, held in ranks.items()
    }
    for name, member in members.items():
        check(member, name, first)
    reserve = "driver_and_collective_reserve_bytes"
    across_ranks("non_torch", [member[reserve] for member in members.values()])
    return {"key": first, "members": members}


def run(argv, *, doc: str, serve: str, env: str, command, check) -> None:
    """The measuring command of the engine `doc` describes, whose server is
    `serve`. `command` gives the server's command line from the arguments after
    ``--``. `env` names the variable that tells each rank ``out``, where it
    writes its file, the ``cards`` of the start and their ``platform``, as JSON;
    `check` is `entry`'s."""
    p = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    node.add_gpu_flag(p)
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("serve", nargs="+", help=f"after --, the arguments of {serve}")
    args = p.parse_args(argv)
    platform, log = _platform(args.gpu), args.out / "server.log"
    _quiet(args.gpu, "before the start")
    ranks = (args.out / "ranks").absolute()
    ranks.mkdir(parents=True)
    told = {"out": str(ranks), "cards": len(args.gpu), "platform": platform}
    told = {env: json.dumps(told), "HIP_VISIBLE_DEVICES": node.hip_visible(args.gpu)}
    drop = (runfile.ENV, runfile.CLOCK_ENV)
    environ = {k: v for k, v in os.environ.items() if k not in drop} | told
    with node._stop_signals() as stopped, log.open("w") as sink:
        kfd = node._kfd()
        server = subprocess.Popen(
            command(args.serve),
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=environ,
            start_new_session=True,
        )
        try:
            for _ in range(int(START_TIMEOUT_S / node.POLL_S)):
                if stopped or SERVES in log.read_text(errors="replace"):
                    break
                try:
                    server.wait(node.POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    pass
            serves = SERVES in log.read_text(errors="replace")
        finally:
            node._stop(server.pid, kfd)
            server.wait()
    _quiet(args.gpu, "after the start")
    if stopped or not serves:
        raise ValueError(f"the server did not start, so nothing is read; see {log}")
    held = {f.name: json.loads(f.read_text()) for f in ranks.glob("*.json")}
    entry_file = args.out / "readings.json"
    taken = entry(held, len(args.gpu), log, check)
    write_whole(entry_file, json.dumps(taken, indent=1, sort_keys=True) + "\n")
    print(entry_file)
