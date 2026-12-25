# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One real vLLM start's memory readings, each rank's as vLLM profiled it:

    python -m compass.engines.vllm.measure --gpu G --out D -- <vllm serve args>

It starts ``vllm serve`` with those arguments on the GPUs `--gpu` names, one a
rank, under `Worker`, and stops it once it serves. No process holds memory of
those GPUs before the start or after it. The ranks agree on their key, whose
platform is the cards', this process's ROCm, aiter, RCCL and torch. `D`, a new
directory, gets the server's log, each rank's file and ``readings.json``, the
``{key, members}`` a run file's ``memory_readings`` entry holds.
"""

import argparse
import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from vllm.v1.worker import gpu_worker

from compass.core import runfile
from compass.core.recording import write_whole
from compass.cost import node
from compass.cost.artifacts import platform_of
from compass.cost.artifacts.naming import member_name
from compass.cost.memory.readings import MemoryReadings
from compass.cost.spec import across_ranks
from compass.engines.vllm import memory

WORKER = "compass.engines.vllm.measure.Worker"
#: What the command tells each rank: ``out``, where it writes its file, the
#: ``cards`` of the start and their ``platform``, as JSON.
ENV = "COMPASS_VLLM_MEASURE"
START_TIMEOUT_S = 3600
SERVES = "Application startup complete"


class Worker(gpu_worker.Worker):
    """vLLM's GPU worker, writing its rank's readings once it has sized its KV
    cache from a memory profile taken by the device's free memory."""

    def determine_available_memory(self) -> int:
        cache = self.cache_config
        if cache.enable_extensible_kv_cache:
            raise ValueError(
                "the extensible KV cache is sized after warmup, from no memory "
                "profile; start with --no-enable-extensible-kv-cache"
            )
        fallback, took = gpu_worker.maybe_rocm_profiling_fallback, []

        def profiled(profile):
            took.append((profile, fallback(profile)))
            return took[0][1]

        gpu_worker.maybe_rocm_profiling_fallback = profiled
        try:
            available = super().determine_available_memory()
        finally:
            gpu_worker.maybe_rocm_profiling_fallback = fallback
        if cache.kv_cache_memory_bytes:
            raise ValueError(
                f"kv_cache_memory_bytes is {cache.kv_cache_memory_bytes}, from "
                "an argument or a startup plan, so vLLM profiled no memory"
            )
        [(profile, instead)] = took
        if instead is not None:
            raise ValueError(
                "free memory grew during the profile, so vLLM took its ROCm "
                f"fallback of {instead} bytes; another process left the card"
            )
        told = json.loads(os.environ[ENV])
        dp = told["cards"] // self.parallel_config.world_size
        coords = memory.rank_coords(self.vllm_config, dp, self.rank)
        key = memory.key(
            self.vllm_config, told["platform"], coords.topology, self.get_model()
        )
        held = {"key": key.values, "member": memory.split(self, profile)}
        name = member_name("readings", coords, "json")
        write_whole(Path(told["out"], name), json.dumps(held))
        return available


def _platform(gpus: tuple[int, ...]) -> dict:
    """The platform of the rocm-smi GPUs `gpus` and this process's stack; aiter
    is vLLM's own wheel, which has a version and no commit."""
    devices = sorted({f"{gpu['name']} {gpu['arch']}" for gpu in node._device(gpus)})
    if len(devices) != 1:
        raise ValueError(f"the cards are {devices}; start on one device")
    rocm = Path(os.environ["ROCM_PATH"], ".info", "version").read_text().strip()
    stack = {
        "rocm": rocm,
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


def entry(ranks: dict[str, dict], cards: int, log: Path) -> dict:
    """The ``memory_readings`` entry of the files `ranks` of a start on `cards`
    cards, by member name, each member's ``record`` the digest of `log`."""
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
        MemoryReadings.from_member(member, name)
    reserve = "driver_and_collective_reserve_bytes"
    across_ranks("non_torch", [member[reserve] for member in members.values()])
    return {"key": first, "members": members}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    node.add_gpu_flag(p)
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("serve", nargs="+", help="after --, the arguments of vllm serve")
    args = p.parse_args(argv)
    platform, log = _platform(args.gpu), args.out / "server.log"
    _quiet(args.gpu, "before the start")
    ranks = (args.out / "ranks").absolute()
    ranks.mkdir(parents=True)
    told = {"out": str(ranks), "cards": len(args.gpu), "platform": platform}
    env = {ENV: json.dumps(told), "HIP_VISIBLE_DEVICES": node.hip_visible(args.gpu)}
    drop = (runfile.ENV, runfile.CLOCK_ENV)
    env = {k: v for k, v in os.environ.items() if k not in drop} | env
    with node._stop_signals() as stopped, log.open("w") as sink:
        kfd = node._kfd()
        server = subprocess.Popen(
            ["vllm", "serve", *args.serve, "--worker-cls", WORKER],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=env,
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
    taken = entry(held, len(args.gpu), log)
    write_whole(entry_file, json.dumps(taken, indent=1, sort_keys=True) + "\n")
    print(entry_file)


if __name__ == "__main__":
    main()
