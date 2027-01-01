# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the recorders of real serves share between engines, and the timing of a
model's matrix products alone on one card. An engine's worker and engine core write
the files `read` joins, `serve` runs its server under them, and `time_operators`
writes the operators a step law prices from."""

import bisect
import collections
import json
import math
import multiprocessing
import os
import random
import re
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path

import torch

from compass.core import runfile
from compass.core.recording import write_whole
from compass.cost import measure, node
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.artifacts.keys import differ
from compass.cost.records import INTAKE_RECORD
from compass.cost.shape import RequestShape
from compass.pricing.step.step_linear import Operators

#: What a recorder does with its steps, in turn.
KINDS = ("held", "behind", "after", "free")
#: The long kernel's seconds, over any step's launch, and the most it is sized to.
HOLD_S, HOLD_MOST_S = 0.1, 0.13
#: The busy percentage a card's core clock is read at.
BUSY = 50
PROC, CGROUP = Path("/proc/self"), Path("/sys/fs/cgroup")
CPUS = Path("/sys/devices/system/cpu")
#: How often the host's state is read; the busy CPUs over which a reading is a burst;
#: and the share of the time in bursts past which `host_state` names a busy host.
HOST_S, BURST, BUSY_SHARE = 0.05, 30, 0.03
#: In Linux's name of the process an engine's scheduler runs in: vLLM's or SGLang's.
SCHEDULER = "EngineCor|sglang::schedul"
#: How often each launch is timed.
PRODUCT_PASSES, DECODE_PASSES = 9, 5
#: How often in a row a launch is taken before it is refused. Of the runs that ended,
#: none took one more than 272 times.
TAKES = 1000


class Intake:
    """An API server's work on each request it takes in, stamped into the
    `INTAKE_RECORD` of the directory `out` gives, as `step_linear_fit.fit_intake` reads
    it: `app` wraps its ASGI app, and its hook of a request's handler calls `body`."""

    file = None  # until its first request, and nothing is stamped

    def _clocks(self) -> tuple[int, int]:
        """The host's clock and this thread's CPU clock, in ns."""
        return time.monotonic_ns(), time.thread_time_ns()

    def _stamp(self, kind: str, since: tuple, until: tuple, size: int = 0) -> None:
        if self.file is None:
            return
        (start, cpu), (end, end_cpu) = since, until
        thread = threading.get_ident()
        line = f"{end} {thread} {kind} {start} {size} {end_cpu} {cpu}\n"
        os.write(self.file, line.encode())  # whole, from any thread

    def app(self, orig, app, scope, receive, send):
        called, read, sizes = self._clocks(), [], []

        async def received():
            if not read:
                read.append(self._clocks())
            message = await receive()
            sizes.append(len(message.get("body", b"")))
            return message

        scope["compass_intake"] = called, read, sizes
        return orig(app, scope, received, send)

    def body(self, scope, now: tuple) -> None:
        """The request of `scope` is read and parsed, at `now` of `_clocks`."""
        called, read, sizes = scope["compass_intake"]
        if self.file is None:
            path = self.out() / INTAKE_RECORD
            self.file = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
        self._stamp("app", called, called)
        self._stamp("body", read[0], now, sum(sizes))


def _event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cpu_quota() -> float | str:
    """The CPUs' worth of time this process's cgroup may use, "none" where it states no
    limit, else "unknown": the top of the cgroup mount is another cgroup, or unread."""
    with suppress(OSError):
        v1 = (CGROUP / "cpu").is_dir()
        top = CGROUP / "cpu" if v1 else CGROUP
        if str(os.getpid()) in (top / "cgroup.procs").read_text().split():
            files = ("cpu.cfs_quota_us", "cpu.cfs_period_us") if v1 else ("cpu.max",)
            quota, period = " ".join((top / f).read_text() for f in files).split()
            return "none" if quota in ("max", "-1") else int(quota) / int(period)
    return "unknown"


def _status(process: Path) -> dict[str, str]:
    lines = (process / "status").read_text().splitlines()
    return dict(line.split(":\t", 1) for line in lines)


def _allowed() -> dict:
    """The CPUs and memory nodes this process may run on and allocate from, its
    `_cpu_quota`, and its main thread's memory policy, as Linux writes it."""
    status = _status(PROC)
    told = {n: status[f"{n.title()}_allowed_list"] for n in ("cpus", "mems")}
    told |= {"cpu_quota": _cpu_quota(), "mem_policy": "unknown"}
    with suppress(OSError, ValueError, LookupError):
        maps = (PROC / "numa_maps").read_text()
        # A range `mbind` was called on shows its own policy; the stack, the thread's.
        told["mem_policy"] = re.findall(r" (.*) stack\b", maps)[0]
    return told


def _refuse_moved(out: Path) -> None:
    """Refuse a serve one of whose processes has ended, or may now run on other CPUs
    than it stated in the first line of its file in `out`."""
    for file in sorted(out.glob("*-dp*.jsonl")):
        with file.open() as lines:
            line = lines.readline()
        if not line:  # stopped as it started
            continue
        told = json.loads(line)
        was = told.get("allowed", told)["cpus"]
        try:
            now = _status(PROC.parent / str(told["pid"]))["Cpus_allowed_list"]
        except (FileNotFoundError, ProcessLookupError) as error:
            raise ValueError(
                f"the serve is no record: {file.stem}'s process {told['pid']} ended "
                f"before the recording was stopped; see {out / 'server.log'}"
            ) from error
        if now != was:
            raise ValueError(
                f"the serve is no record: {file.stem}'s process {told['pid']} might run "
                f"on CPUs {was} at its start and {now} at its end, so something on the "
                "host moved it, as numad does"
            )


def _blocked() -> Callable:
    """What reads the blocking-call tool; refused where it is not loaded."""
    blocked = node.loaded()
    if blocked is None:
        raise ValueError(
            "the blocking-call tool is not loaded, so a launch's time would "
            "hold its waits unseen; build it with python -m "
            "compass.tools.parity.blocked DIR and name it in ROCP_TOOL_LIBRARIES"
        )
    return blocked


@torch.inference_mode()
def _hold(a, product, one, group) -> None:
    torch.mm(a, a, out=product)
    if group is not None:
        # The ranks' kernels end apart; the step's start together.
        torch.distributed.all_reduce(one, group=group)


@torch.inference_mode()
def _size(kfd: Path, group) -> tuple[Callable, float]:
    """The launch of the long kernel, a matrix product sized to `HOLD_S`, that ends
    on every rank of `group` together, None for one rank; and its seconds."""
    n = 8192
    one = torch.ones(1, device="cuda")
    for _ in range(8):
        evicted = _evicted_s(kfd)
        a = torch.ones(n, n, device="cuda") / n
        hold = partial(_hold, a, torch.empty_like(a), one, group)
        for _ in range(3):  # the first runs cold
            start = _event()
            hold()
            end = _event()
            end.synchronize()
        took = start.elapsed_time(end) / 1e3
        if _evicted_s(kfd) > evicted:
            continue
        if 0.95 * HOLD_S <= took <= HOLD_MOST_S:
            return hold, took
        n = int(n * (1.03 * HOLD_S / took) ** (1 / 3)) // 64 * 64
    raise ValueError(
        f"no kernel was sized to {HOLD_S} s; the last took {took} s, and KFD "
        f"has stopped this process's queues for {_evicted_s(kfd)} s"
    )


def _blocked_s(blocked: Callable) -> float:
    return sum(blocked()) / 1e9


def _evicted_s(kfd: Path) -> float:
    """The seconds KFD has kept this process's queues off its GPU, which a
    kernel's own time then holds."""
    stops = kfd.glob("stats_*/evicted_ms")
    return max((int(ms.read_text()) for ms in stops), default=0) / 1e3


def _busy_s() -> dict[str, float]:
    """The seconds each CPU of the host has been busy: all but idle and iowait."""
    lines = (PROC.parent / "stat").read_text().splitlines()
    rows, hz = (s.split() for s in lines if s[3:4].isdigit()), os.sysconf("SC_CLK_TCK")
    return {r[0]: sum(map(int, r[1:4] + r[6:9])) / hz for r in rows}


def _watch(file: Path, thread: Path | None) -> None:
    at, was = time.monotonic(), _busy_s()
    with file.open("w", buffering=1) as sink:
        while multiprocessing.parent_process().is_alive():
            time.sleep(HOST_S)
            now, busy = time.monotonic(), _busy_s()
            share = {c: (s - was[c]) / (now - at) for c, s in busy.items()}
            row = {"at": now, "time": time.time(), "s": now - at}
            row |= {"busy": sum(share.values()), "load": os.getloadavg()[0]}
            try:
                names = PROC.parent.glob("[0-9]*/comm")
                core = (n.parent for n in names if re.search(SCHEDULER, n.read_text()))
                thread = thread or next(core)
                stat = (thread / "stat").read_text().rpartition(")")[2].split()
                cpu = f"cpu{stat[36]}"
                twins = (CPUS / cpu / "topology/thread_siblings_list").read_text()
                twins = sum(share[f"cpu{c}"] for c in re.findall(r"\d+", twins))
                mhz = int((CPUS / cpu / "cpufreq/scaling_cur_freq").read_text()) / 1e3
                row |= {"cpu": cpu, "mhz": mhz, "sibling": twins - share[cpu]}
                row["node"] = next((CPUS / cpu).glob("node[0-9]*")).name
            except (OSError, StopIteration):  # it has exited, or has not started
                thread = None
            sink.write(json.dumps(row | {"cost_s": time.process_time()}) + "\n")
            at, was = now, busy


def watch_host(file: Path, tid: int | None = None) -> None:
    """Has the host's state written to `file` every `HOST_S` until this process ends,
    beside the first `SCHEDULER`'s thread, or the thread `tid`: by another process, as a
    thread would take the interpreter from what this one times."""
    of, thread = multiprocessing.get_context("fork"), tid and PROC.parent / str(tid)
    of.Process(target=_watch, args=(file, thread), daemon=True).start()


def host_state(rows: list[dict], began=-math.inf, ends=math.inf, by="at") -> dict:
    """What the `rows` of `watch_host` say from `began` to `ends` on the clock `by`,
    while its thread ran: the share of the time in bursts and whether that is a busy
    host, the medians and nodes of the thread's CPU; or why it is `unread`: the rows
    stop before `ends`, or none reads that CPU."""
    if rows and rows[-1][by] < ends < math.inf:
        return {"unread": "the readings stop before the steps do"}
    rows = [r for r in rows if "node" in r and began <= r[by] <= ends]
    if not rows:
        return {"unread": "no reading of the timed thread's CPU"}
    seconds, load = sum(r["s"] for r in rows), [r["load"] for r in rows]
    share = sum(r["s"] for r in rows if r["busy"] > BURST) / seconds
    return {
        "busy_host": share > BUSY_SHARE,
        "burst_share": share,
        "busy_cpus": statistics.median(r["busy"] for r in rows),
        "load": [min(load), max(load)],
        "core_cpu_mhz": statistics.median(r["mhz"] for r in rows),
        "sibling_busy": statistics.fmean(r["sibling"] for r in rows),
        "numa_nodes": sorted({r["node"] for r in rows}),
    }


def _lines(file: Path) -> list[dict]:
    """The lines of `file` that were written whole."""
    lines = file.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def _rows(files: Sequence[Path]) -> Iterator[tuple[dict, ...]]:
    """The lines of one DP rank's workers, each with its other TP ranks', which write
    none for an idle pass."""
    first, *others = map(_lines, files)
    launched = [row for row in first if row.get("kind") != "idle"]
    counts = [len(rows) for rows in (launched, *others)]
    if max(counts) - min(counts) > 1:  # a stop can cut one line of a file
        names = [f.name for f in files]
        raise ValueError(f"{names} hold {counts} launched lines: one ends early")
    joined = zip(launched, *others)
    for row in first:
        if row.get("kind") == "idle":
            yield (row,)
        elif (rows := next(joined, None)) is None:
            return
        else:
            yield rows


def _step(
    dp: int, engine: dict, ranks: tuple[dict, ...], free_at: float, after: dict
) -> dict:
    """The step of its engine core's line and its workers', whose first one gives
    its times, with the label it gives, if any. The host was free to launch it at
    `free_at`, and the engine core's next line is `after`."""
    worker = ranks[0]
    requests = tuple(RequestShape(*row) for row in engine["requests"])
    tokens = sum(r.query_tokens for r in requests)
    told = engine["step"], *[tokens for _ in ranks]
    if told != (worker["step"], *[rank["tokens"] for rank in ranks]):
        raise ValueError(
            f"DP rank {dp}'s files are of different steps: {engine}, {ranks}"
        )
    step = {"dp": dp, "step": worker["step"], "requests": requests}
    step["logprobs"] = engine.get("logprobs", False)  # an older record says nothing
    step |= {n: engine[n] for n in ("now", "arrived")}
    step |= {n: worker[n] for n in ("kind", "launch_end", "read_s", "elapsed_s")}
    step["evicted_s"] = max(rank["evicted_s"] for rank in ranks)
    if "graph_rows" in engine:
        step["graph_rows"] = engine["graph_rows"]
    if worker["kind"] == "idle":
        return step | {"E": engine["handed"] - engine["now"]}
    # A rank whose kernels waited for its launch kept the others' waiting too.
    exposed = any(rank["exposed"] for rank in ranks)
    timed = worker["kind"] == "held" or engine.get("graph_rows")
    if timed and not (exposed or step["evicted_s"]):
        step["device_s"] = worker["elapsed_s"]
    if "gap_s" in worker:
        step["gap_s"] = worker["gap_s"]
    if worker["kind"] == "free":
        launched = worker["launched"]
        if engine["now"] >= free_at:
            step["E"] = launched - engine["now"]
        launch = worker["launch_end"] - launched
        step["W_launch"] = launch - worker["read_s"] - worker["blocked_s"]
        if engine["now"] < free_at:  # queued: what the worker takes to turn to it
            step["W_launch"] += launched - worker.get("left_before", launched)
        step["W_post"] = engine["handed"] - engine["arrived"]
        # One that starts behind a running step is not charged it.
        if worker["exposed"] and "graph_s" in worker:
            step["W_graph"] = worker["graph_s"]
        if "W_take" in engine and "W_loop_before" in after:
            step["W_loop"] = engine["W_take"] + after["W_loop_before"]
    return step


def read(out) -> dict:
    """The record in the directory `out`: the two ``keys`` by law, the ``node``
    (``host``, ``cards`` and, of the engine core and each worker, by its file's name,
    what it is `_allowed`, ``processes``), the stated ``settings``, the steps'
    `host_state`, and the ``steps``, each DP rank's in the order it ran them. Every step
    has its ``kind``, its ``requests``, whether it computed output ``logprobs``, whether
    it met a ``burst`` of the host's CPUs, None where nothing read them, ``now``,
    ``launch_end``, ``arrived``, ``read_s`` and ``elapsed_s``, on one clock, and
    ``evicted_s``, the most KFD stopped a rank's queues for in or near it; a held one
    has ``device_s``, and a free one ``W_launch`` and ``W_post``, ``E`` where it did not
    wait for the launch before it, ``W_loop`` where both its parts were timed, and
    ``W_graph`` where its first kernel was timed on an idle card. An engine
    that replays graphs gives each step its ``graph_rows``, None where it is eager: a
    replayed one has ``device_s`` whatever its kind. A pass that launched nothing is of
    the kind "idle", has no request, and its time is ``E``.

    Where the recorder timed its own part, a step that waited for the one before it has
    ``gap_s``, the device's time between the two, and the ``device_s`` of a decode holds
    the median of its kind's, graph or eager, less that part. A prompt step's does not.
    """
    out = Path(out)
    ended = json.loads((out / "node.json").read_text())
    heads, steps, processes = [], [], {}
    host = out / "host.jsonl"
    rows = _lines(host) if host.exists() else []
    bursts = [(r["at"] - r["s"], r["at"]) for r in rows if r["busy"] > BURST]
    for dp in range(len(list(out.glob("worker-dp*-0.jsonl")))):
        files = sorted(out.glob(f"worker-dp{dp}-*.jsonl"))
        (head, *others), *ranks = _rows(files)
        key = head["keys"][Kind.HOST_LAWS.value]
        tp, apart = key["tensor_parallel_size"], key.get("executor") == "mp"
        if len(files) != tp:
            raise ValueError(
                f"{out} holds {len(files)} of DP rank {dp}'s {tp} TP ranks' files"
            )
        heads.append(head)
        ran = _lines(out / f"engine-dp{dp}.jsonl")
        core = None if not ran or "step" in ran[0] else ran.pop(0)  # an older record's
        if core:
            core.pop("pid", None)  # two runs of one node differ in it
        processes[f"engine-dp{dp}"] = core
        processes |= {f.stem: r.get("allowed") for f, r in zip(files, (head, *others))}
        free_at, ended_at, known = -math.inf, -math.inf, True
        # The last steps' device seconds, or their outputs, may be of no line.
        for engine, lines, after, later in zip(
            ran, ranks, [*ran[1:], {}], [*ranks[1:], [{}]]
        ):
            launched = lines[0].get("launched", ended_at)
            known = known or launched >= ended_at
            ended_at = max(ended_at, launched) + lines[0]["elapsed_s"]
            if lines[0]["kind"] == "held":
                # Good to 0.5 ms, longer than `W_take`: no end is known until a launch
                # finds the device idle.
                ended_at, known = ended_at + head["hold_s"], False
            if apart and known and "left_before" in later[0]:
                done = max(ended_at, later[0]["left_before"])
                engine["W_take"] = engine["arrived"] - done
            steps.append(_step(dp, engine, lines, free_at, after))
            near = bisect.bisect_left(bursts, engine["now"], key=lambda b: b[1])
            met = any(began <= engine["handed"] for began, _ in bursts[near : near + 1])
            steps[-1]["burst"] = met if rows else None
            free_at = lines[0]["launch_end"]
    first = heads[0]
    for head in heads:
        for law, key in head["keys"].items():
            if moved := differ(first["keys"][law], key):
                raise ValueError(f"the DP ranks' {law} keys differ in {moved}")
    if len(heads) != first["keys"][Kind.HOST_LAWS.value]["data_parallel_size"]:
        raise ValueError(f"{out} holds {len(heads)} DP ranks' files, not every one's")
    decodes = [
        s for s in steps if s["requests"] and all(r.decode for r in s["requests"])
    ]
    for graph in (True, False) if "recorder_s" in first else ():
        kind = [s for s in decodes if bool(s.get("graph_rows")) == graph]
        if gaps := [s["gap_s"] for s in kind if "gap_s" in s]:
            gap = statistics.median(gaps) - first["recorder_s"]
            for step in kind:
                if "device_s" in step:
                    step["device_s"] += gap
    settings = first["settings"] | {"hold_s": first["hold_s"], "serve": ended["serve"]}
    at = {"host": ended["host"], "cards": ended["cards"], "processes": processes}
    ran = [s[t] for s in steps for t in ("now", "arrived")]
    state = host_state(rows, min(ran, default=0), max(ran, default=0))
    told = {"keys": first["keys"], "node": at, "settings": settings}
    return told | {"host_state": state, "steps": steps}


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


def serve(args, command: Sequence[str], variable: str) -> None:
    """Record the server `command` starts on the GPUs `args.gpu`, until it is stopped,
    into the new directory `args.out`, whose workers read from `variable` where to
    write and what to state. `args` names the `host`, the `image` and, as `serve`, what
    the server was asked."""
    platform, cards = measure._platform(args.gpu), node._device(args.gpu)
    cards = [_card(gpu) for gpu in cards]
    measure._quiet(args.gpu, "before the start")
    args.out.mkdir(parents=True)
    out = args.out.absolute()
    told = {"out": str(out), "cards": len(cards), "platform": platform}
    told["image"], told["hold"] = args.image, not getattr(args, "stamps", False)
    env = {
        variable: json.dumps(told),
        "HIP_VISIBLE_DEVICES": node.hip_visible(args.gpu),
    }
    drop = (runfile.ENV, runfile.CLOCK_ENV)
    env = {k: v for k, v in os.environ.items() if k not in drop} | env
    clocks = [[] for _ in cards]
    watch_host(out / "host.jsonl")
    with node._stop_signals() as stopped, (out / "server.log").open("w") as sink:
        kfd = node._kfd()
        server = subprocess.Popen(
            command,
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
            if stopped:
                _refuse_moved(out)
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
    state = host_state(_lines(out / "host.jsonl"))
    busy = "warning: a busy host" if state.get("busy_host") else "the host"
    print(f"{busy}: {json.dumps(state)}")
    print(out)


def timed(
    calls: Mapping[object, Callable], passes: int, ahead: Callable | None = None
) -> dict[object, list[float]]:
    """Each of `calls`' seconds in every pass, by its key; where `ahead` is given, of
    its kernels back to back, launched while the card still runs `ahead`. A launch
    that `TAKES` takes in a row do not time is refused."""
    stops = node.KFD / "proc" / node.kfd_pid()

    def stopped():
        return [int(ms.read_text()) for ms in stops.glob("stats_*/evicted_ms")]

    def seconds(key):
        for _ in range(TAKES):
            before = stopped()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if ahead:
                ahead()
            start.record()
            calls[key]()
            end.record()
            late = ahead and start.query()
            end.synchronize()
            if not late and stopped() == before:
                return start.elapsed_time(end) / 1e3
            why = "it outlasted the kernel ahead" if late else "KFD stopped its queues"
            print(f"a launch of {key} is dropped: {why}", flush=True)
        raise ValueError(f"{TAKES} launches of {key} in a row dropped, the last: {why}")

    out, order = collections.defaultdict(list), list(calls)
    for key in order[:3]:  # the kernels' first launches, which compile them
        calls[key]()
    for i in range(passes):
        random.Random(i).shuffle(order)
        for key in order:
            out[key].append(seconds(key))
    return out


def median(*timing) -> dict[object, float]:
    """The median seconds of what `timed` times by `timing`, by its key."""
    return {k: statistics.median(s) for k, s in timed(*timing).items()}


def reader() -> Callable[[int], None]:
    """What launches a kernel that reads 1 GB and writes 8 bytes, `times` over."""
    held = torch.ones(1 << 27, device="cuda", dtype=torch.int64)

    def ahead(times):
        for _ in range(times):
            held.sum()

    return ahead


def products(
    config: Mapping,
    rows: int,
    step: Callable | None = None,
    layer: Callable | None = None,
) -> Callable[[int], None]:
    """What launches the four matrix products of a layer of `config` over a number
    of rows, to `rows`, by `layer` if given; with `step`, every layer's and the head's,
    by it, each on a weight of its own, for a card's last-level cache can hold a layer's.
    Either is the function the engine's layers call, which picks the kernel by the rows
    and the weight."""
    hidden, inner = config["hidden_size"], config["intermediate_size"]
    size, kv = config["head_dim"], config["num_key_value_heads"]
    out = config["num_attention_heads"] * size
    half = {"device": "cuda", "dtype": torch.bfloat16}
    weights = [
        torch.randn(shape, **half)
        for _ in range(config["num_hidden_layers"] if step else 1)
        for shape in (
            (out + 2 * kv * size, hidden),
            (hidden, out),
            (2 * inner, hidden),
            (hidden, inner),
        )
    ]
    product = step or layer or torch.nn.functional.linear
    if step:
        weights.append(torch.randn(config["vocab_size"], hidden, **half))
    x = {w.shape[1]: torch.randn(rows, w.shape[1], **half) for w in weights}

    def launch(n):
        for w in weights:
            product(x[w.shape[1]][:n], w)

    return launch


def time_operators(
    args,
    config: Mapping,
    key: Mapping,
    product: Callable,
    step_rows: int,
    ahead: Callable,
) -> None:
    """Time the matrix products of the model of `config` alone on the one GPU
    `args.gpu`, and write them to `args.out` for the start `key` describes but for its
    platform.
    `product` is `products`' `step`, for a step of up to `step_rows` rows. With 0 of
    them none is timed and `product` launches the layer's.

    Each timed launch runs behind the kernels `ahead` launches."""
    platform, (card,) = measure._platform(args.gpu), node._device(args.gpu)
    measure._quiet(args.gpu, "before the launches")
    card, began = _card(card), time.monotonic()
    with torch.inference_mode():
        layer = products(config, args.rows, layer=None if step_rows else product)
        calls = {n: partial(layer, n) for n in range(1, args.rows + 1)}
        by_rows = median(calls, PRODUCT_PASSES, ahead)
        if step_rows:
            step = products(config, step_rows, product)
            steps = {n: partial(step, n) for n in range(1, step_rows + 1)}
            decoding = median(steps, DECODE_PASSES, ahead)
    measure._quiet(args.gpu, "after the launches")
    operators = {"layers": config["num_hidden_layers"]}
    operators["products_s"] = [by_rows[n] for n in calls]
    passes = {"products": PRODUCT_PASSES}
    if step_rows:
        operators["step_products_s"] = [decoding[n] for n in steps]
        passes["step_products"] = DECODE_PASSES
    Operators(operators)  # refuses what no law could hold
    held = {
        "key": {**key, **keyed_platform(Kind.STEP_LINEAR_LAW, platform)},
        "node": {"host": args.host, "cards": [card]},
        "passes": passes,
        "seconds": time.monotonic() - began,
        "operators": operators,
    }
    write_whole(args.out, json.dumps(held) + "\n")
    print(args.out)
