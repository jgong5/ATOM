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
engine core (`stamp`) and one of each of its workers', the host's state
(`serve_record.watch_host`), and ``node.json`` once the serve has ended;
`serve_record.read` joins them.

Steps go in fours, the same on every rank. A long kernel is queued ahead of a
held step, whose own kernels so wait until all are launched and then run back to
back: it gives the step's device seconds, unless a rank's launch outlasts its long
kernel or KFD stops a rank's queues meanwhile. The step behind it gives none, since it
waits for the kernel too. Nor does the step after: the host launches it straight from
a wait for the held one that no decode of a plain serve has, and is more often slow
to. A free step gives the host's: from the start of its schedule to its launch (`E`),
its launch (`W_launch`), and from its output's arrival to its hand-over (`W_post`). It
also gives the engine core's loop around `W_post`: from its last launch to the arrival
(`W_take`), where the device needs no wait and the worker is the engine core's own, and
from the hand-over to the next schedule (`W_loop_before`, on the next step's line),
where work is left. At TP or DP above 1 the worker is another process, which on its next line
says when it was done with a launch (`left_before`): `serve_record.read` takes `W_take`
from there, or from the step's end where that is later and no long kernel ran since the
device was last idle. The recorder writes outside every span. A step that waits for KV reads is not held.

Two serves also ran stretches with no hold; other jobs' bursts are left out of both.
On a host with 2 busy CPUs at the median, a free launch took as long as theirs, within
0.5%, and one behind a held step 0.7% less. On another host, with 34, a free launch
took 2.9% longer; why is not known.
"""

import argparse
import collections
import json
import os
import time
from pathlib import Path

from vllm.distributed import get_tp_group
from vllm.v1.worker import gpu_worker

from compass.cost import measure, node
from compass.cost.artifacts import Kind
from compass.engines.vllm import laws, memory, project
from compass.engines.vllm.plugin import RECORD
from compass.pricing.step import serve_record
from compass.pricing.step.serve_record import KINDS, _blocked_s, _event, _evicted_s

WORKER = "compass.engines.vllm.record.Worker"


class Worker(gpu_worker.Worker):
    """vLLM's GPU worker, holding every fourth step it is asked for once it has
    warmed up, and timing each."""

    rows = None  # until vLLM's own warmup steps are over
    step = None
    reading = False
    left = None  # when the last launch gave way, and the first step not yet ended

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
        self.blocked = serve_record._blocked()

    def compile_or_warm_up_model(self):
        times = super().compile_or_warm_up_model()
        told = json.loads(os.environ[RECORD])
        dp = told["cards"] // self.parallel_config.world_size
        coords = memory.rank_coords(self.vllm_config, dp, self.rank)
        platform, image = told["platform"], told["image"]
        if measure.ainic(os.environ.get("HOME")):
            platform["network_card"] = "ainic"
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
        group = None
        if self.parallel_config.tensor_parallel_size > 1:
            group = get_tp_group().device_group
        self.hold, hold_s = serve_record._size(self.kfd, group)
        head = {"keys": keys, "settings": self.limits, "hold_s": hold_s}
        head |= {"pid": os.getpid(), "allowed": serve_record._allowed()}
        file = Path(told["out"], f"worker-dp{coords.dp}-{self.rank}.jsonl")
        self.sink = file.open("w", buffering=1)
        self.sink.write(json.dumps(head) + "\n")
        connector = getattr(self.model_runner.kv_connector, "kv_connector", None)
        if connector is not None:
            connector.start_load_kv = self._read(connector.start_load_kv)
        self.pending, self.rows = collections.deque(), 0
        return times

    def _read(self, load):
        """The connector's `load`, its seconds counted in a step that waits for it."""

        def start_load_kv(*args, **kwargs):
            began, blocked = time.monotonic(), _blocked_s(self.blocked)
            load(*args, **kwargs)
            if self.reading:
                self.read_s += time.monotonic() - began
                self.blocked_before += _blocked_s(self.blocked) - blocked

        return start_load_kv

    def execute_model(self, scheduler_output):
        tokens = scheduler_output.total_num_scheduled_tokens
        if self.rows is None or not tokens:
            return super().execute_model(scheduler_output)
        launched = time.monotonic()
        self.reading = scheduler_output.has_sync_kv_loads
        kind = "free" if self.reading else KINDS[self.rows % len(KINDS)]
        if kind == "held":
            self.hold()
        row = {"step": self.rows, "kind": kind, "tokens": tokens, "launched": launched}
        if Worker.left:
            row["left_before"] = Worker.left[0]
        row["evicted_s"] = -_evicted_s(self.kfd)
        self.step = row, _event()
        self.rows += 1
        self.read_s, self.blocked_before = 0.0, _blocked_s(self.blocked)
        return super().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        if self.step is None:
            return output
        (row, start), self.step, self.reading = self.step, None, False
        row["launch_end"] = time.monotonic()
        row["blocked_s"] = _blocked_s(self.blocked) - self.blocked_before
        row["read_s"] = self.read_s
        # The device was at the step before its launch was over.
        row["exposed"] = start.query()
        self.pending.append((row, start, _event()))
        while self.pending and self.pending[0][2].query():
            row, start, end = self.pending.popleft()
            row["elapsed_s"] = start.elapsed_time(end) / 1e3
            row["evicted_s"] += _evicted_s(self.kfd)
            self.sink.write(json.dumps(row) + "\n")
        ended = self.pending[0][0]["step"] if self.pending else self.rows
        Worker.left = time.monotonic(), ended
        return output


def stamp(core) -> None:
    """Have each engine core of vLLM's module `core` write what it is `_allowed`, then
    a line a step: when its schedule started, its output arrived and was handed over,
    its requests, and where it has them `W_take` and `W_loop_before`."""
    loop = core.EngineCoreProc.run_busy_loop

    def run_busy_loop(self):
        rank = self.vllm_config.parallel_config.data_parallel_index
        out = json.loads(os.environ[RECORD])["out"]
        file = Path(out, f"engine-dp{rank}.jsonl")
        sink = file.open("w", buffering=1)
        allowed = {"pid": os.getpid(), **serve_record._allowed()}
        sink.write(json.dumps(allowed) + "\n")
        schedule, post_step = self.scheduler.schedule, self.post_step
        update = self.scheduler.update_from_output
        steps, lens, asks = collections.deque(), {}, {}
        count, taken, resumed, loop_s = 0, None, None, None

        def scheduled(*args, **kwargs):
            nonlocal resumed, loop_s
            now = time.monotonic()
            if resumed is not None:
                resumed, loop_s = None, now - resumed
            so = schedule(*args, **kwargs)
            if so.total_num_scheduled_tokens:
                steps.append((now, so))
            return so

        def updated(so, *args, **kwargs):
            nonlocal taken
            if so.total_num_scheduled_tokens:
                taken = (time.monotonic(), Worker.left, *steps.popleft())
                if taken[3] is not so:
                    raise ValueError("vLLM took a step's output out of order")
            return update(so, *args, **kwargs)

        def posted(model_executed):
            nonlocal taken, count, resumed, loop_s
            handed = time.monotonic()
            Worker.left = resumed = None
            if taken is None:
                return post_step(model_executed)
            arrived, left, now, so = taken
            view = project.batch_view(so, lens, asks)
            row = {"step": count, "now": now, "arrived": arrived, "handed": handed}
            row["requests"] = [
                (r.query_tokens, r.context_tokens, r.decode) for r in view.requests
            ]
            row["logprobs"] = view.logprobs is not None
            if left and left[1] > count:
                row["W_take"] = arrived - left[0]
            if loop_s is not None:
                row["W_loop_before"] = loop_s
            sink.write(json.dumps(row) + "\n")
            count, taken, loop_s = count + 1, None, None
            # Without work left the loop waits for a request, and without a step run
            # it may sleep.
            if model_executed and self.has_work():
                resumed = time.monotonic()
            post_step(model_executed)

        self.scheduler.schedule = scheduled
        self.scheduler.update_from_output = updated
        self.post_step = posted
        loop(self)

    core.EngineCoreProc.run_busy_loop = run_busy_loop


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
    command = ["vllm", "serve", *args.serve, "--worker-cls", WORKER]
    serve_record.serve(args, command, RECORD)


if __name__ == "__main__":
    main()
