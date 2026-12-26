# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A real vLLM serve's device and host seconds, step by step:

    python -m compass.engines.vllm.record --gpu G --out D --host H --image DIGEST \\
        -- <vllm serve args>

It starts ``vllm serve`` with those arguments on the GPUs `--gpu` names, one a
rank, under `Worker`, and serves until it is stopped. `H` is the node's name and
`DIGEST` the image's, which a container cannot read itself. The environment names
in ``ROCP_TOOL_LIBRARIES`` the tool ``python -m compass.tools.parity.blocked DIR``
builds. `D`, a new directory, gets the server's log, a file of each DP rank's
engine core (`stamp`) and one of each of its workers', and ``node.json`` once the
serve has ended; `read` joins them.

Steps go in threes, the same on every rank. A long kernel is queued ahead of a
held step, whose own kernels so wait until all are launched and then run back to
back: it gives the step's device seconds, unless a rank's launch outlasts its long
kernel or KFD stops a rank's queues meanwhile. The step behind it gives none, since it
waits for the kernel too. A free step gives the host's: from the start of its
schedule to its launch (`E`), its launch (`W_launch`), and from its output's
arrival to its hand-over (`W_post`). A step that waits for KV reads is not held.
"""

import argparse
import collections
import json
import math
import os
import re
import statistics
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import torch
from vllm.distributed import get_tp_group
from vllm.v1.worker import gpu_worker

from compass.core import runfile
from compass.core.recording import write_whole
from compass.cost import measure, node
from compass.cost.artifacts import Kind
from compass.cost.artifacts.keys import differ
from compass.cost.shape import RequestShape
from compass.engines.vllm import laws, memory, project
from compass.engines.vllm.plugin import RECORD

WORKER = "compass.engines.vllm.record.Worker"
KINDS = ("held", "behind", "free")
#: The long kernel's seconds, over any step's launch, and the most it is sized to.
HOLD_S, HOLD_MOST_S = 0.1, 0.13
#: The busy percentage a card's core clock is read at.
BUSY = 50
PROC = Path("/proc/self")


def _event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cpu_quota() -> float | str:
    """The CPUs' worth of time this process may use: the least its cgroup and the
    mounted parents of it state, "none" where each states no limit, else "unknown"."""
    quotas, levels = [], [None]
    with suppress(OSError, ValueError, LookupError, StopIteration):
        lines = (PROC / "cgroup").read_text().splitlines()
        groups = [line.split(":", 2) for line in lines]
        paths = {name: at for _, names, at in groups for name in names.split(",")}
        v1 = ("cgroup", "cpu", ("cpu.cfs_quota_us", "cpu.cfs_period_us"))
        kind, name, files = v1 if "cpu" in paths else ("cgroup2", "", ("cpu.max",))
        lines = (PROC / "mountinfo").read_text().splitlines()
        mounts = [m for m in map(str.split, lines) if m[-3] == kind]
        root, top = next(m[3:5] for m in mounts if name in ("", *m[-1].split(",")))
        own = Path(paths[name]).relative_to(root)
        levels = [own, *own.parents]
        for level in levels:
            with suppress(OSError):
                told = " ".join(Path(top, level, file).read_text() for file in files)
                quota, period = told.split()
                limited = quota not in ("max", "-1")
                quotas.append(int(quota) / int(period) if limited else math.inf)
    if (least := min(quotas, default=math.inf)) < math.inf:
        return least
    return "none" if len(quotas) == len(levels) else "unknown"


def _allowed() -> dict:
    """The CPUs and memory nodes this process may run on and allocate from, its
    `_cpu_quota`, and its main thread's memory policy, as Linux writes it."""
    lines = (PROC / "status").read_text().splitlines()
    status = dict(line.split(":\t", 1) for line in lines)
    told = {n: status[f"{n.title()}_allowed_list"] for n in ("cpus", "mems")}
    told |= {"cpu_quota": _cpu_quota(), "mem_policy": "unknown"}
    with suppress(OSError, ValueError, LookupError):
        maps = (PROC / "numa_maps").read_text()
        # A range `mbind` was called on shows its own policy; the stack, the thread's.
        told["mem_policy"] = re.findall(r" (.*) stack\b", maps)[0]
    return told


class Worker(gpu_worker.Worker):
    """vLLM's GPU worker, holding every third step it is asked for once it has
    warmed up, and timing each."""

    rows = None  # until vLLM's own warmup steps are over
    step = None
    reading = False

    def init_device(self):
        # vLLM states the DP width to the ranks of an MoE model alone.
        if (dp := self.parallel_config.data_parallel_size) > 1:
            raise ValueError(
                f"a data-parallel MoE start (DP {dp}): its engine cores run a loop "
                "of their own, DPEngineCoreProc's, which the recorder does not time"
            )
        self.kfd = node.KFD / "proc" / node.kfd_pid()
        super().init_device()
        self.limits = laws.settings(self.vllm_config)
        self.blocked = node.loaded()
        if self.blocked is None:
            raise ValueError(
                "the blocking-call tool is not loaded, so a launch's time would "
                "hold its waits unseen; build it with python -m "
                "compass.tools.parity.blocked DIR and name it in ROCP_TOOL_LIBRARIES"
            )

    def compile_or_warm_up_model(self):
        times = super().compile_or_warm_up_model()
        told = json.loads(os.environ[RECORD])
        dp = told["cards"] // self.parallel_config.world_size
        coords = memory.rank_coords(self.vllm_config, dp, self.rank)
        platform, image = told["platform"], told["image"]
        keys = {
            kind.value: laws.key(
                kind,
                self.vllm_config,
                platform,
                coords.topology,
                image,
                self.get_model(),
            )
            for kind in (Kind.STEP_LINEAR_LAW, Kind.HOST_LAWS)
        }
        head = {"keys": keys, "settings": self.limits, "hold_s": self._size()}
        head["allowed"] = _allowed()
        file = Path(told["out"], f"worker-dp{coords.dp}-{self.rank}.jsonl")
        self.sink = file.open("w", buffering=1)
        self.sink.write(json.dumps(head) + "\n")
        connector = getattr(self.model_runner.kv_connector, "kv_connector", None)
        if connector is not None:
            connector.start_load_kv = self._read(connector.start_load_kv)
        self.pending, self.rows = collections.deque(), 0
        return times

    @torch.inference_mode()
    def _size(self) -> float:
        """Size the long kernel, a matrix product, to `HOLD_S`; its seconds."""
        n = 8192
        self.one = torch.ones(1, device="cuda")
        for _ in range(8):
            evicted = self._evicted_s()
            self.a = torch.ones(n, n, device="cuda") / n
            self.product = torch.empty_like(self.a)
            for _ in range(3):  # the first runs cold
                start = _event()
                self._hold()
                end = _event()
                end.synchronize()
            took = start.elapsed_time(end) / 1e3
            if self._evicted_s() > evicted:
                continue
            if 0.95 * HOLD_S <= took <= HOLD_MOST_S:
                return took
            n = int(n * (1.03 * HOLD_S / took) ** (1 / 3)) // 64 * 64
        raise ValueError(
            f"no kernel was sized to {HOLD_S} s; the last took {took} s, and KFD "
            f"has stopped this process's queues for {self._evicted_s()} s"
        )

    @torch.inference_mode()
    def _hold(self) -> None:
        torch.mm(self.a, self.a, out=self.product)
        if self.parallel_config.tensor_parallel_size > 1:
            # The ranks' kernels end apart; the step's start together.
            torch.distributed.all_reduce(self.one, group=get_tp_group().device_group)

    def _blocked_s(self) -> float:
        return sum(self.blocked()) / 1e9

    def _evicted_s(self) -> float:
        """The seconds KFD has kept this process's queues off its GPU, which a
        kernel's own time then holds."""
        stops = self.kfd.glob("stats_*/evicted_ms")
        return max((int(ms.read_text()) for ms in stops), default=0) / 1e3

    def _read(self, load):
        """The connector's `load`, its seconds counted in a step that waits for it."""

        def start_load_kv(*args, **kwargs):
            began, blocked = time.monotonic(), self._blocked_s()
            load(*args, **kwargs)
            if self.reading:
                self.read_s += time.monotonic() - began
                self.blocked_before += self._blocked_s() - blocked

        return start_load_kv

    def execute_model(self, scheduler_output):
        tokens = scheduler_output.total_num_scheduled_tokens
        if self.rows is None or not tokens:
            return super().execute_model(scheduler_output)
        launched = time.monotonic()
        self.reading = scheduler_output.has_sync_kv_loads
        kind = "free" if self.reading else KINDS[self.rows % len(KINDS)]
        if kind == "held":
            self._hold()
        row = {"step": self.rows, "kind": kind, "tokens": tokens, "launched": launched}
        row["evicted_s"] = -self._evicted_s()
        self.step = row, _event()
        self.rows += 1
        self.read_s, self.blocked_before = 0.0, self._blocked_s()
        return super().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        if self.step is None:
            return output
        (row, start), self.step, self.reading = self.step, None, False
        row["launch_end"] = time.monotonic()
        row["blocked_s"] = self._blocked_s() - self.blocked_before
        row["read_s"] = self.read_s
        # The device was at the step before its launch was over.
        row["exposed"] = start.query()
        self.pending.append((row, start, _event()))
        while self.pending and self.pending[0][2].query():
            row, start, end = self.pending.popleft()
            row["elapsed_s"] = start.elapsed_time(end) / 1e3
            row["evicted_s"] += self._evicted_s()
            self.sink.write(json.dumps(row) + "\n")
        return output


def stamp(core) -> None:
    """Have each engine core of vLLM's module `core` write what it is `_allowed`, then
    a line a step: when its schedule started, its output arrived and was handed over,
    and its requests."""
    loop = core.EngineCoreProc.run_busy_loop

    def run_busy_loop(self):
        rank = self.vllm_config.parallel_config.data_parallel_index
        out = json.loads(os.environ[RECORD])["out"]
        file = Path(out, f"engine-dp{rank}.jsonl")
        sink = file.open("w", buffering=1)
        sink.write(json.dumps(_allowed()) + "\n")
        schedule, post_step = self.scheduler.schedule, self.post_step
        update = self.scheduler.update_from_output
        steps, lens, asks = collections.deque(), {}, {}
        count, taken = 0, None

        def scheduled(*args, **kwargs):
            now = time.monotonic()
            so = schedule(*args, **kwargs)
            if so.total_num_scheduled_tokens:
                steps.append((now, so))
            return so

        def updated(so, *args, **kwargs):
            nonlocal taken
            if so.total_num_scheduled_tokens:
                taken = (time.monotonic(), *steps.popleft())
                if taken[2] is not so:
                    raise ValueError("vLLM took a step's output out of order")
            return update(so, *args, **kwargs)

        def posted(*args, **kwargs):
            nonlocal taken, count
            handed = time.monotonic()
            post_step(*args, **kwargs)
            if taken is None:
                return
            arrived, now, so = taken
            view = project.batch_view(so, lens, asks)
            row = {"step": count, "now": now, "arrived": arrived, "handed": handed}
            row["requests"] = [
                (r.query_tokens, r.context_tokens, r.decode) for r in view.requests
            ]
            row["logprobs"] = view.logprobs is not None
            sink.write(json.dumps(row) + "\n")
            count, taken = count + 1, None

        self.scheduler.schedule = scheduled
        self.scheduler.update_from_output = updated
        self.post_step = posted
        loop(self)

    core.EngineCoreProc.run_busy_loop = run_busy_loop


def _lines(file: Path) -> list[dict]:
    """The lines of `file` that were written whole."""
    lines = file.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def _step(dp: int, engine: dict, ranks: tuple[dict, ...], free_at: float) -> dict:
    """The step of its engine core's line and its workers', whose first one gives
    its times, with the label it gives, if any. The host was free to launch it at
    `free_at`."""
    worker = ranks[0]
    requests = tuple(RequestShape(*row) for row in engine["requests"])
    tokens = sum(r.query_tokens for r in requests)
    if (engine["step"], tokens) != (worker["step"], worker["tokens"]):
        raise ValueError(
            f"DP rank {dp}'s files are of different steps: {engine}, {worker}"
        )
    step = {"dp": dp, "step": worker["step"], "requests": requests}
    step["logprobs"] = engine.get("logprobs", False)  # an older record says nothing
    step |= {n: engine[n] for n in ("now", "arrived")}
    step |= {n: worker[n] for n in ("launch_end", "read_s", "elapsed_s")}
    step["evicted_s"] = max(rank["evicted_s"] for rank in ranks)
    # A rank whose kernels waited for its launch kept the others' waiting too.
    exposed = any(rank["exposed"] for rank in ranks)
    if worker["kind"] == "held" and not (exposed or step["evicted_s"]):
        step["device_s"] = worker["elapsed_s"]
    elif worker["kind"] == "free" and engine["now"] >= free_at:
        launched = worker["launched"]
        step["E"] = launched - engine["now"]
        launch = worker["launch_end"] - launched
        step["W_launch"] = launch - worker["read_s"] - worker["blocked_s"]
        step["W_post"] = engine["handed"] - engine["arrived"]
    return step


def read(out) -> dict:
    """The record in the directory `out`: the two ``keys`` by law, the ``node``
    (``host``, ``cards`` and, of the engine core and each worker, by its file's name,
    what it is `_allowed`, ``processes``), the stated ``settings``, and the ``steps``,
    each DP rank's in the order it ran them. Every step has its ``requests``, whether
    it computed output ``logprobs``, ``now``, ``launch_end``, ``arrived``, ``read_s``
    and ``elapsed_s``, on one clock, and ``evicted_s``, the most KFD stopped a rank's
    queues for in or near it; a held one has ``device_s``, and a free one that did not
    wait for the launch before it ``E``, ``W_launch`` and ``W_post``."""
    out = Path(out)
    ended = json.loads((out / "node.json").read_text())
    heads, steps, processes = [], [], {}
    for dp in range(len(list(out.glob("worker-dp*-0.jsonl")))):
        files = sorted(out.glob(f"worker-dp{dp}-*.jsonl"))
        (head, *others), *ranks = zip(*map(_lines, files))
        tp = head["keys"][Kind.HOST_LAWS.value]["tensor_parallel_size"]
        if len(files) != tp:
            raise ValueError(
                f"{out} holds {len(files)} of DP rank {dp}'s {tp} TP ranks' files"
            )
        heads.append(head)
        ran = _lines(out / f"engine-dp{dp}.jsonl")
        core = None if not ran or "step" in ran[0] else ran.pop(0)  # an older record's
        processes[f"engine-dp{dp}"] = core
        processes |= {f.stem: r.get("allowed") for f, r in zip(files, (head, *others))}
        free_at = -math.inf
        # The last steps' device seconds, or their outputs, may be of no line.
        for engine, lines in zip(ran, ranks):
            steps.append(_step(dp, engine, lines, free_at))
            free_at = lines[0]["launch_end"]
    first = heads[0]
    for head in heads:
        for law, key in head["keys"].items():
            if moved := differ(first["keys"][law], key):
                raise ValueError(f"the DP ranks' {law} keys differ in {moved}")
    if len(heads) != first["keys"][Kind.HOST_LAWS.value]["data_parallel_size"]:
        raise ValueError(f"{out} holds {len(heads)} DP ranks' files, not every one's")
    settings = first["settings"] | {"hold_s": first["hold_s"], "serve": ended["serve"]}
    at = {"host": ended["host"], "cards": ended["cards"], "processes": processes}
    return {"keys": first["keys"], "node": at, "settings": settings, "steps": steps}


def _card(gpu: dict) -> dict:
    """The card `gpu`, as `node._device` lists it, with its partition modes and
    power cap, which no law's key states."""
    at = Path(node.PCI, gpu["bus"])
    [cap] = at.glob("hwmon/hwmon*/power1_cap")
    return gpu | {
        "compute_partition": (at / "current_compute_partition").read_text().strip(),
        "memory_partition": (at / "current_memory_partition").read_text().strip(),
        "power_cap_w": int(cap.read_text()) / 1e6,
    }


def _core_mhz(gpu: dict) -> float | None:
    """The core clock of the card `gpu` now, None where it is under `BUSY`."""
    at = Path(node.PCI, gpu["bus"])
    [clock] = at.glob("hwmon/hwmon*/freq1_input")
    busy = int((at / "gpu_busy_percent").read_text())
    return int(clock.read_text()) / 1e6 if busy >= BUSY else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    node.add_gpu_flag(p)
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("--host", required=True, help="the node's name")
    p.add_argument("--image", required=True, help="the digest of the image run")
    p.add_argument("serve", nargs="+", help="after --, the arguments of vllm serve")
    args = p.parse_args(argv)
    if not (args.host and args.image):
        p.error("--host and --image name the node and the image, and one is empty")
    platform, cards = measure._platform(args.gpu), node._device(args.gpu)
    cards = [_card(gpu) for gpu in cards]
    measure._quiet(args.gpu, "before the start")
    args.out.mkdir(parents=True)
    out = args.out.absolute()
    told = {"out": str(out), "cards": len(cards), "platform": platform}
    told["image"] = args.image
    env = {RECORD: json.dumps(told), "HIP_VISIBLE_DEVICES": node.hip_visible(args.gpu)}
    drop = (runfile.ENV, runfile.CLOCK_ENV)
    env = {k: v for k, v in os.environ.items() if k not in drop} | env
    clocks = [[] for _ in cards]
    with node._stop_signals() as stopped, (out / "server.log").open("w") as sink:
        kfd = node._kfd()
        server = subprocess.Popen(
            ["vllm", "serve", *args.serve, "--worker-cls", WORKER],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            while not stopped:
                try:
                    server.wait(node.POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    for gpu, samples in zip(cards, clocks):
                        with suppress(OSError):  # the driver answers none now and then
                            samples.append(_core_mhz(gpu))
        finally:
            node._stop(server.pid, kfd)
            server.wait()
    if not stopped:
        raise ValueError(f"the server ended by itself; see {out / 'server.log'}")
    measure._quiet(args.gpu, "after the stop")
    for gpu, samples in zip(cards, clocks):
        loaded = [mhz for mhz in samples if mhz is not None]
        gpu["core_mhz"] = statistics.median(loaded) if loaded else None
    ended = {"host": args.host, "cards": cards, "serve": args.serve}
    write_whole(out / "node.json", json.dumps(ended, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
