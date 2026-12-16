# SPDX-License-Identifier: MIT
"""ATOM's own runner, recording each step: what the frontend names on a real run
with the parity record's variable set.

Kept apart from the package because importing `ModelRunner` needs a driver.
"""

import time

import torch

from atom.model_engine.model_runner import ModelRunner, RapidServeModelRunner
from compass.engines.atom.parity import (
    StepRecording,
    blocked,
    key_memory_formats_by_name,
    record_step,
)
from compass.engines.atom.run import host_key
from compass.engines.atom.run.step_grid import pin_quantization

key_memory_formats_by_name()


class _Recording(StepRecording):
    """`StepRecording` on this worker's clocks, with the host key read at
    startup, and the blocking-call tool where HIP's initialization loaded it;
    its keys' quantization pinned as the target's build leaves it, before
    ATOM builds the drafter (`pin_quantization`)."""

    def _build_and_load_model(self, config, model_class, device):
        model = super()._build_and_load_model(config, model_class, device)
        pin_quantization(config)
        return model

    def __init__(self, *args, **kwargs) -> None:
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
