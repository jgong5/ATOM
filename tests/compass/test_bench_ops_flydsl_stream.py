# SPDX-License-Identifier: MIT
"""`compass measure ops` on a FlyDSL launcher a leaf lifts to, which takes its
stream as an argument, as aiter's `batched_gemm_a8w8_gfx950._launch` does: the
capture holds its device-less stand-in's handle there, 0, the default stream's
on a device. A graph captures only what is launched on its capture stream.
"""

import contextlib
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_bench_ops import _graph, _leaf, _Runner, _t

from atom.utils import forward_context as fctx
from compass.engines.atom.bench import ops
from compass.pricing.op.ir.nodes import Reduced

LEAF = "aiter.ops.flydsl.batched_gemm_a8w8_gfx950:_launch"
STREAM = "flydsl.expr.typing:Stream"
#: Raw stream handles: the default stream's, as the capture's stand-in holds
#: it, and the side stream a graph captures on.
DEFAULT, SIDE = 0, 7


def test_a_flydsl_leaf_launches_on_the_current_stream_and_its_graph_times_it(
    monkeypatch,
):
    # Each launch takes 1 ms on the stream it is given; a capture holds the
    # launches on its own stream and warns, as torch does, when it holds none.
    current, capturing, launched, clock = [DEFAULT], [], [], [0.0]

    def stream(handle):
        return SimpleNamespace(cuda_stream=handle, wait_stream=lambda other: None)

    class Graph:
        kernels = 0

        def replay(self):
            clock[0] += self.kernels

    class Capture:
        capture_stream = stream(SIDE)

        def __init__(self, graph, capture_error_mode):
            self.graph = graph

        def __enter__(self):
            capturing.append(self.graph)
            current.append(SIDE)

        def __exit__(self, *exc):
            capturing.pop()
            current.pop()
            if not self.graph.kernels:
                warnings.warn("The CUDA Graph is empty.")

    @contextlib.contextmanager
    def on(s):
        current.append(s.cuda_stream)
        yield
        current.pop()

    class Event:
        def __init__(self, enable_timing):
            self.synchronize = lambda: None

        def record(self):
            self.at = clock[0]

        def elapsed_time(self, end):
            return end.at - self.at

    def launch(x, stream):
        launched.append((type(stream).__name__, stream.value, current[-1]))
        if capturing and stream.value == SIDE:
            capturing[-1].kernels += 1

    for name, value in {
        "CUDAGraph": Graph,
        "graph": Capture,
        "current_stream": lambda: stream(current[-1]),
        "stream": on,
        "Event": Event,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    leaf = _leaf(
        LEAF,
        ("x", _t([2, 8], "activation")),
        ("stream", Reduced(STREAM, (("value", 0),))),
    )
    [(op, instances)] = ops.leaves(_graph(leaf, layers=1)["region"]).values()
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]

    with (
        patch.object(ops, "_function", return_value=launch),
        patch.object(ops, "_kernels", return_value=(["bmm"], [None], 1e6)),
    ):
        record = stub._time(op, "sig", instances, 1)

    # FlyDSL's own stream, the default one eagerly and the side one as the
    # graph captures, never the handle the capture held there
    assert set(launched) == {("Stream", DEFAULT, DEFAULT), ("Stream", SIDE, SIDE)}
    assert record["cold_ns"] == 1e6  # 1 ms a call, as each launch takes
