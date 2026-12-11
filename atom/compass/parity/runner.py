# SPDX-License-Identifier: MIT
"""ATOM's own runner, recording each step: what the frontend names on a real run
with the parity record's variable set.

Kept apart from the package because importing `ModelRunner` needs a driver.
"""

import os
import time

import torch

from atom.compass.parity import (
    ENV,
    StepRecording,
    blocked,
    diag,
    key_memory_formats_by_name,
    moe_keys,
    record_step,
    save_stamps,
    stack_sample,
)
from atom.compass.run import host_key
from atom.model_engine.model_runner import ModelRunner, RapidServeModelRunner

key_memory_formats_by_name()


class _Recording(StepRecording):
    """`StepRecording` on this worker's clocks, with the host key read at
    startup, and the blocking-call tool where HIP's initialization loaded it."""

    def __init__(self, *args, **kwargs) -> None:
        # Under `moe_keys.ENV`, aiter's MoE tuning lookups are logged from the model's load on.
        moe_keys.install(self, os.environ[ENV])
        # Under `save_stamps.ENV`, each KV offload copy is stamped at its submit, start and end.
        save_stamps.install(os.environ[ENV])
        # Under `COMPASS_SAVE_SEGS=1` (item 54), each Store copy segment is stamped too: its enqueue, its fence
        # and the streams (`save_segs`); off, `save_segs` is not even imported.
        if os.environ.get("COMPASS_SAVE_SEGS") == "1":
            from atom.compass.parity import save_segs

            save_segs.install(os.environ[ENV])
        # Under `COMPASS_PP_IPC_STAMPS=1` (item 59), each PP IPC boundary call is stamped for the step lines: send /
        # recv entry and return, every event record and wait with its sub-calls (`pp_ipc_stamps`); off, it is
        # not even imported.
        if os.environ.get("COMPASS_PP_IPC_STAMPS") == "1":
            from atom.compass.parity import pp_ipc_stamps

            pp_ipc_stamps.install(os.environ[ENV])
        # Under `COMPASS_PP_IPC_REAP=1` (item 60; refused without COMPASS_PP_IPC_STAMPS=1 and for any value but 1 /
        # 0), each retired interprocess event's destroy is stamped on the step lines too (`pp_ipc_reap`); unset or
        # 0, it is not even imported.
        if os.environ.get("COMPASS_PP_IPC_REAP", "0") not in ("", "0"):
            from atom.compass.parity import pp_ipc_reap

            pp_ipc_reap.install(os.environ[ENV])
        # Under `COMPASS_PARITY_HEADSTAMPS=1` (item 74, calseg7), a P stage worker stamps each write task's head
        # phases on its writes line and its main thread's device waits and RPCs on its step lines, once its
        # connector is built (`headstamps`); off, it is not even imported.
        if os.environ.get("COMPASS_PARITY_HEADSTAMPS") == "1":
            from atom.compass.parity import headstamps

            headstamps.install(self)
        # Under `COMPASS_PARITY_TCPU=1` (s88t), the forward thread's CPU, runqueue wait and sleep at its launch  # TCPU
        # window's stamps go on its step lines, and each KV send-worker task's CPU on its writes line  # TCPU
        # (`tcpustamps`); off, it is not even imported. After the PP IPC stamps: its send wrapper is outermost.  # TCPU
        if os.environ.get("COMPASS_PARITY_TCPU") == "1":  # TCPU
            from atom.compass.parity import tcpustamps  # TCPU

            tcpustamps.install(self)  # TCPU
        # Under `diag.GC_ENV` / `diag.ALLOC_ENV`, the worker logs its collections / its allocator counters' moves.
        diag.install(self, os.environ[ENV])
        # Under `stack_sample.ENV`, each forward call's Python stacks are sampled every 4 ms (item 23).
        stack_sample.install(self, os.environ[ENV])
        super().__init__(*args, **kwargs)
        # Read once at startup, so no forward pays for it.
        self.host_key = host_key(self.config)
        self._blocked = blocked.loaded()

    @staticmethod
    def step_clock_ns() -> int:
        """The worker's monotonic clock: a real step's host timestamps."""
        return time.monotonic_ns()

    @staticmethod
    def device_event(event=None) -> torch.cuda.Event:
        """`event`, or a new timing event, recorded on the current stream: a
        real step's device stamps. torch creates a new event's device handle at
        its first record."""
        if event is None:
            event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event


class RecordingModelRunner(_Recording, ModelRunner):
    """`ModelRunner`, unchanged, with each forward call recorded around it."""


class RecordingRapidServeModelRunner(_Recording, RapidServeModelRunner):
    """`RapidServeModelRunner`, unchanged, with each forward call recorded
    around it, the prefill engine's `prefill_forward` among them."""

    def prefill_forward(self, batch):
        if self._recording:
            return record_step(self, batch, super().prefill_forward)
        return super().prefill_forward(batch)
