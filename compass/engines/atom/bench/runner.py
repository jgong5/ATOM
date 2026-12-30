# SPDX-License-Identifier: MIT
"""The runner the bench starts on every worker: ATOM's recording runner with the
bench's window.

Kept apart from the package because importing `ModelRunner` needs a driver or
a declared arch (`drive.on_arch.declare`).
"""

import torch
from aiter.dist.parallel_state import get_world_group

from compass.engines.atom.bench import routing
from compass.engines.atom.bench.replay import seat_states
from compass.engines.atom.bench.window import BenchWindow
from compass.engines.atom.parity.runner import RecordingModelRunner

#: Spin cycles timed once at startup, to turn a preload's nanoseconds into cycles.
CALIBRATION_CYCLES = 10_000_000


class BenchModelRunner(BenchWindow, RecordingModelRunner):
    """`RecordingModelRunner`, measuring a batch when asked for `bench_step`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The first launch also loads the kernel, which takes longer than it spins.
        torch.cuda._sleep(1)
        start = self.device_event()
        torch.cuda._sleep(CALIBRATION_CYCLES)
        end = self.device_event()
        end.synchronize()
        self.cycles_per_ns = CALIBRATION_CYCLES / (start.elapsed_time(end) * 1e6)

    def forward(self, batch):
        """`batch`'s forward, each row's state first seated at its cached
        context (`replay.seat_states`) on the stream, ahead of the preload and
        the window's entry event."""
        seat_states(self.attn_metadata_builder, batch)
        return super().forward(batch)

    def route_uniformly(self) -> int:
        """Every MoE layer, the drafter's too, routed by a uniform draw of as
        many tokens as a pass routes at data-parallel width 1, ATOM's MoE
        token capacity there
        (`model_ops/fused_moe/config.py::moe_kernel_token_capacity`); how many
        layers, a reply, which the runner manager waits for."""
        return routing.route_uniformly(
            self.config.compilation_config.static_forward_context,
            self.config.max_num_batched_tokens,
            self.device,
        )

    def preload(self, ns: int) -> None:
        """Queue about `ns` of device work on the current stream: a spin kernel."""
        torch.cuda._sleep(round(ns * self.cycles_per_ns))

    @staticmethod
    def bench_group():
        """The workers' CPU group; None for one worker.

        The bench refuses data and pipeline parallelism, so the world is this
        engine's workers.
        """
        group = get_world_group()
        return group.cpu_group if group.world_size > 1 else None
