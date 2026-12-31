# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A real SGLang serve's device and host seconds, step by step:

    python -m compass.engines.sglang.record --gpu G --out D --host H --image DIGEST \\
        [--stamps] -- <server args>

It starts ``sglang.launch_server`` with those arguments on the GPUs `--gpu` names and
serves until it is stopped; `plugin.general` hooks a `Recorder` into each scheduler, one
a rank.
`H` is the node's name, `DIGEST` the image's, and ``ROCP_TOOL_LIBRARIES`` names the
tool ``python -m compass.tools.parity.blocked DIR`` builds. `D`, a new directory, gets
the files `serve_record.read` joins. What was recorded is printed at the end, a line a
kind of step (`laws.KINDS`).

Eager steps go in fours, as vLLM's do (`serve_record.KINDS`): a long kernel, queued once
the attention's metadata is made, holds the first's kernels until all are launched, and
that step gives its device seconds. A step that replays a graph is not held: it launches
in 1 to 2 ms, and its own events time it. `--stamps` holds no step. What a queued step
waits on the device behind the one before it is its ``gap_s``. The recorder's own part of
that and of the step, ``recorder_s``, is timed at the start: an event's to the second one
after it, with nothing between.

The API server stamps each chat or completion request it takes in (`Intake`) into `D`'s
`INTAKE_RECORD`, by which `fit` states the host law's ``http_intake`` term.

The host's spans and its wait for a result are the whole pass, from one start to the
next. `E` runs from the start to the forward's entry; `W_launch` from there to the wait,
or to the pass's end where it reads no result, since the result's copy is launched after
the forward returns; and `W_post` from the result's arrival to the pass's end, for the
step it is of. `W_graph` is the part of `W_launch` before the step's first kernel, an
eager one's after its attention metadata, of a step that starts on an idle card. A pass
that launches nothing is idle, up to its read if it has one. An idle server makes
thousands a second, of which one in `IDLE_EVERY_S` is kept.
"""

import argparse
import collections
import contextvars
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from compass.cost import node
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.records import INTAKE_RECORD
from compass.engines.sglang import laws, project
from compass.engines.sglang.plugin import MANAGERS, OPENAI, RECORD_ENV, REQUEST_JOBS
from compass.pricing.step import serve_record
from compass.pricing.step.serve_record import KINDS, _blocked_s, _event, _evicted_s

IDLE_EVERY_S = 0.1
#: A launch over this many times its kind's median is a slow one.
SLOW = 1.3
#: The start whose schedulers this times.
TIMED = {
    "pp_size": 1,
    "attention_backend": "aiter",
    "speculative_algorithm": None,
}


class Recorder:
    """The passes of the scheduler its `hooks` are called in."""

    out = None  # until its first pass

    def hooks(self) -> dict:
        """What wraps each function of SGLang's, by its path."""
        return {
            f"sglang.srt.{name}": hook
            for name, hook in {
                "managers.scheduler.Scheduler.ingest_requests": self.ingest,
                "managers.scheduler.Scheduler.run_batch": self.run_batch,
                "managers.tp_worker.TpModelWorker.forward_batch_generation": self.forward,
                "layers.attention.aiter_backend.AiterAttnBackend.init_forward_metadata": self.prepared,
                "model_executor.runner_backend.full_cuda_graph_backend.FullCudaGraphBackend.replay": self.replay,
            }.items()
        }

    def _start(self, scheduler) -> None:
        from sglang.srt.arg_groups.overrides import resolved_view
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )
        from sglang.srt.runtime_context import get_parallel

        told, server = json.loads(os.environ[RECORD_ENV]), scheduler.server_args
        ranks = get_parallel()
        self.tp, dp = ranks.tp_rank, ranks.dp_rank or 0
        resolved = resolved_view(server)
        asked = {name: getattr(resolved, name) for name in TIMED}
        if asked != TIMED:
            raise ValueError(f"the recorder times a start of {TIMED}, not {asked}")
        stated = server, resolved, envs, told["image"]
        laws_of = {Kind.STEP_LINEAR_LAW: laws.key, Kind.HOST_LAWS: laws.host_key}
        keys = {
            kind.value: key(*stated) | keyed_platform(kind, told["platform"])
            for kind, key in laws_of.items()
        }
        self.graphs, self.pads = (), not resolved.disable_cuda_graph_padding
        if resolved.cuda_graph_config.decode.backend != "disabled":
            runner = scheduler.model_worker.model_runner
            self.graphs, _ = get_batch_sizes_to_capture(runner)
        self.kfd = node.KFD / "proc" / node.kfd_pid()
        self.blocked = serve_record._blocked()
        group = ranks.tp_group.device_group if ranks.tp_size > 1 else None
        hold, hold_s = serve_record._size(self.kfd, group)
        hold()  # until all of these are queued
        events = [_event() for _ in range(201)]
        events[-1].synchronize()
        apart = (a.elapsed_time(b) for a, b in zip(events, events[2:]))
        self.hold, self.ended = hold if told["hold"] else None, None
        settings = {name: getattr(resolved, name) for name in sorted(laws.RECORDED)}
        allowed, self.out = serve_record._allowed(), []
        head = {
            "keys": keys,
            "settings": settings,
            "hold_s": hold_s if told["hold"] else None,
            "recorder_s": statistics.median(apart) / 1e3,
            "allowed": allowed,
        }
        files = (f"worker-dp{dp}-{self.tp}", head), (f"engine-dp{dp}", allowed)
        for name, line in files[: 1 if self.tp else 2]:
            self.out.append(Path(told["out"], f"{name}.jsonl").open("w", buffering=1))
            self.out[-1].write(json.dumps(line, default=str) + "\n")
        self.steps, self.since = collections.deque(), KINDS.index("free")
        self.count, self.idled = 0, float("-inf")

    def ingest(self, orig, scheduler, *args, **kwargs):
        """A pass starts here, where the one before it ended."""
        ended = time.monotonic()
        if self.out is None:
            self._start(scheduler)
        else:
            self._end(ended)
        # The step this pass launched, and the one whose result it read.
        self.step = self.taken = None
        self.now = time.monotonic()
        return orig(scheduler, *args, **kwargs)

    def _add(self, kind: str, requests=(), **worker):
        """The record's next step."""
        asked = [(r.query_tokens, r.context_tokens, r.decode) for r in requests]
        engine = {"step": self.count, "now": self.now, "requests": asked}
        row = {"step": self.count, "kind": kind, "tokens": sum(r[0] for r in asked)}
        row |= {"read_s": 0, **worker}
        self.count += 1
        self.steps.append(SimpleNamespace(engine=engine, row=row, end=None))
        return self.steps[-1]

    def forward(self, orig, worker, batch, *args, **kwargs):
        """The step is launched from here. What the recorder does meanwhile is its
        ``read_s``, which `serve_record` takes off the launch."""
        launched = time.monotonic()
        if self.taken:
            raise ValueError("SGLang read a result before the pass's launch")
        view = project.batch_view(batch, self.graphs, self.pads)
        turn = self.since + 1
        if view.graph_rows is None:
            self.since = turn = turn % 4
        elif turn < 3:  # a replay leaves the free turn, and the held, to an eager step
            self.since = turn
        kind = KINDS[min(turn, 3)] if self.hold else "free"
        self.step = step = self._add(kind, view.requests, launched=launched)
        step.engine["logprobs"] = view.logprobs is not None
        step.engine["graph_rows"] = view.graph_rows
        step.row["evicted_s"] = -_evicted_s(self.kfd)
        self.stream = torch.cuda.current_stream()
        if view.graph_rows is not None:  # an eager one starts once it is `prepared`
            step.start = _event()
        self.blocked_before = _blocked_s(self.blocked)
        step.row["read_s"] = time.monotonic() - launched
        return orig(worker, batch, *args, **kwargs)

    def prepared(self, orig, backend, *args, **kwargs):
        """An eager step's metadata is on the device, and its kernels come next."""
        out = orig(backend, *args, **kwargs)
        # SGLang prepares a batch of its own as it captures a graph.
        if self.out and (step := self.step):
            began = self._first_kernel()
            if step.row["kind"] == "held":
                self.hold()
            step.start = _event()
            step.row["read_s"] += time.monotonic() - began
        return out

    def replay(self, orig, backend, *args, **kwargs):
        """A step's graph is launched next."""
        if self.out and self.step:
            began = self._first_kernel()
            self.step.row["read_s"] += time.monotonic() - began
        return orig(backend, *args, **kwargs)

    def _first_kernel(self) -> float:
        """Now, as the step's first kernel is launched: the launch up to here is its
        ``graph_s``."""
        now, row = time.monotonic(), self.step.row
        blocked = _blocked_s(self.blocked) - self.blocked_before
        row["graph_s"] = now - row["launched"] - row["read_s"] - blocked
        return now

    def run_batch(self, orig, scheduler, batch, *args, **kwargs):
        """The step's last kernel, its result's copy, is launched."""
        result, step = orig(scheduler, batch, *args, **kwargs), self.step
        if step is None or result.delay_sample_func is not None:
            raise ValueError("no plain forward, or one that samples later: not timed")
        if result.can_run_cuda_graph != (step.engine["graph_rows"] is not None):
            raise ValueError(f"SGLang replayed a graph, or did not, in {step.engine}")
        began = time.monotonic()
        step.row["exposed"] = step.start.query()
        with torch.cuda.stream(self.stream):
            step.end = _event()
        # The normal schedule makes no event, and waits as it reads the tokens.
        result.copy_done = done = result.copy_done or step.end

        def synchronize():
            del done.synchronize  # the event's own again
            self._launched(time.monotonic())
            done.synchronize()
            self.taken, step.engine["arrived"] = step, time.monotonic()

        done.synchronize = synchronize
        step.row["read_s"] += time.monotonic() - began
        return result

    def _launched(self, now: float) -> None:
        """The pass's launches are over at `now`; without any, it was idle until then,
        which TP rank 0 alone writes."""
        if (step := self.step) is None:
            if self.tp:
                return
            step = self._add("idle", evicted_s=0, exposed=False)
            step.engine |= {"arrived": now, "handed": now}
            step.row |= {"elapsed_s": 0, "blocked_s": 0, "launch_end": now}
            self.idled = now
        else:
            step.row["blocked_s"] = _blocked_s(self.blocked) - self.blocked_before
            step.row["launch_end"] = now

    def _end(self, now: float) -> None:
        """The pass ended at `now`: the steps that are over are written."""
        if self.taken:
            self.taken.engine["handed"] = now
        elif self.step or now - self.idled >= IDLE_EVERY_S:
            self._launched(now)
        while self.steps and "handed" in self.steps[0].engine:
            step = self.steps[0]
            if step.end:
                if not step.end.query():
                    return
                step.row["elapsed_s"] = step.start.elapsed_time(step.end) / 1e3
                step.row["evicted_s"] += _evicted_s(self.kfd)
                if self.ended and not (
                    step.row["exposed"] or step.row["kind"] == "held"
                ):
                    step.row["gap_s"] = self.ended.elapsed_time(step.start) / 1e3
                self.ended = step.end
            self.steps.popleft()
            for file, line in zip(self.out, (step.row, step.engine)):
                file.write(json.dumps(line) + "\n")


def _clocks() -> tuple[int, int]:
    """The host's clock and this thread's CPU clock, in ns."""
    return time.monotonic_ns(), time.thread_time_ns()


class Intake:
    """The API server's work on each chat and completion request, stamped as
    `step_linear_fit.fit_intake` reads it, but for the ``wait`` of a burst's marks: this
    server's loop calls the app for a request only once it has submitted the pool job of
    the one before, so `fit` takes bursts as the loop's busy periods.

    `fit_intake` pairs each ``body`` with one ``send``. A request that sends nothing, as
    `/tokenize`'s or one refused, is closed by a ``send`` as it ends, and a request's
    sends after its first are the loop's `other` work. `/generate` and `/v1/messages` do
    not go through `handle`, and are not taken for requests, nor is one over gRPC."""

    file = None  # until its first request, and nothing is stamped

    def __init__(self):
        self.taken = contextvars.ContextVar("compass_taken", default=None)

    def hooks(self) -> dict:
        """What wraps each function of the API server's, by its path."""
        manager = MANAGERS + "tokenizer_manager.TokenizerManager."
        return {
            "starlette.applications.Starlette.__call__": self.app,
            OPENAI + "serving_base.OpenAIServingBase.handle_request": self.handle,
            **dict.fromkeys(sorted(REQUEST_JOBS), self.job),
            manager + "_send_one_request": self.send,
            manager + "_tokenize_texts": self.other,
            manager + "_handle_batch_output": self.other,
        }

    def _stamp(self, kind: str, since: tuple, until: tuple, size: int = 0) -> None:
        if self.file is None:
            return
        (start, cpu), (end, end_cpu) = since, until
        thread = threading.get_ident()
        line = f"{end} {thread} {kind} {start} {size} {end_cpu} {cpu}\n"
        os.write(self.file, line.encode())  # whole, from any thread

    def app(self, orig, app, scope, receive, send):
        called, read, sizes = _clocks(), [], []

        async def received():
            if not read:
                read.append(_clocks())
            message = await receive()
            sizes.append(len(message.get("body", b"")))
            return message

        scope["compass_intake"] = called, read, sizes
        return orig(app, scope, received, send)

    async def handle(self, orig, serving, request, raw_request):
        """The request is read and parsed, and its pool job comes next."""
        now, scope = _clocks(), getattr(raw_request, "scope", {})
        if "compass_intake" not in scope:  # as the gRPC bridge's stand-in for a request
            return await orig(serving, request, raw_request)
        called, read, sizes = scope["compass_intake"]
        if self.file is None:
            path = Path(json.loads(os.environ[RECORD_ENV])["out"], INTAKE_RECORD)
            self.file = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
        self._stamp("app", called, called)
        self._stamp("body", read[0], now, sum(sizes))
        self.taken.set(taken := SimpleNamespace(sent=False))
        try:
            return await orig(serving, request, raw_request)
        finally:
            if not taken.sent:
                ended = _clocks()
                self._aside(now, ended)
                self._stamp("send", ended, ended)
                taken.sent = True  # a stream may send yet

    def job(self, orig, *args, **kwargs):
        since = _clocks()
        try:
            return orig(*args, **kwargs)
        finally:
            self._stamp("prep", since, _clocks())

    async def send(self, orig, *args, **kwargs):
        since = _clocks()
        await orig(*args, **kwargs)
        if (taken := self.taken.get()) is None:
            return
        if taken.sent:
            self._aside(since, _clocks())
        else:
            self._stamp("send", since, _clocks())
        taken.sent = True

    async def other(self, orig, *args, **kwargs):
        """The loop's work on an output, or on a prompt's encode, which the
        ``tokenizer`` term prices."""
        since = _clocks()
        out = await orig(*args, **kwargs)
        self._aside(since, _clocks())
        return out

    def _aside(self, since: tuple, until: tuple) -> None:
        """Stamp work as a streamed event: `fit_intake` leaves out the lone request, or
        the burst, that it falls in."""
        for kind in "head", "out":
            self._stamp(kind, since, until)


def report(steps: list[dict]) -> list[str]:
    """A line for each kind of `steps`, a record's: how many are free, how many give
    their device seconds, and how many launches are `SLOW`."""
    kinds, lines = {kind: [] for kind in laws.KINDS}, []
    for step in steps:
        kinds[laws.step_kind(step["requests"], step.get("graph_rows"))].append(step)
    for kind, ran in kinds.items():
        timed = sum("device_s" in step for step in ran)
        line = f"{kind}: {len(ran)} steps, {sum('E' in step for step in ran)} with "
        line += f"host seconds, {timed} with device seconds"
        if kind == "graph_decode":
            line += f", {len(ran) - timed} dropped, exposed or stopped by KFD"
        if took := [step["W_launch"] for step in ran if "W_launch" in step]:
            slow = sum(s > SLOW * statistics.median(took) for s in took)
            line += f", {slow} launches ({slow / len(took):.1%}) over {SLOW} medians"
        lines.append(line)
    return lines


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    node.add_gpu_flag(p)
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("--host", required=True, help="the node's name")
    p.add_argument("--image", required=True, help="the digest of the image run")
    p.add_argument("--stamps", action="store_true", help="hold no step")
    p.add_argument("serve", nargs="+", help="after --, the server's arguments")
    args = p.parse_args(argv)
    if not (args.host and args.image):
        p.error("--host and --image name the node and the image, and one is empty")
    command = [sys.executable, "-m", "sglang.launch_server", *args.serve]
    serve_record.serve(args, command, RECORD_ENV)
    print("\n".join(report(serve_record.read(args.out)["steps"])))


if __name__ == "__main__":
    main()
