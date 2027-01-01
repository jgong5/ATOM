# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's matrix products timed alone: what a law makes of them, the launches a stop of
the queues drops, and the file the command writes."""

import math
import sys
from types import SimpleNamespace as NS

import pytest

from compass.cost import node
from compass.engines.vllm import operators
from compass.pricing.step import serve_record
from compass.pricing.step.step_linear import Operators


def test_a_steps_products_are_those_of_every_layer():
    held = {"layers": 36, "products_s": [1e-6 * rows for rows in range(1, 11)]}
    held["step_products_s"] = [1e-2]
    assert Operators(held).seconds(7) == pytest.approx(36 * 7e-6)
    assert Operators(held).seconds(1, decode=True) == 1e-2
    with pytest.raises(ValueError, match="2 rows, .* up to 1"):
        Operators(held).seconds(2, decode=True)
    del held["step_products_s"]
    assert Operators(held).seconds(2, decode=True) == pytest.approx(36 * 2e-6)
    for change in (
        {"products_s": []},
        {"layers": None},
        {"layers": 0},
        {"products_s": [-1.0]},
        {"products_s": [math.inf]},
        {"step_products_s": [-1.0]},
    ):
        with pytest.raises(ValueError, match="the operators"):
            Operators(held | change)


@pytest.fixture
def card(monkeypatch, tmp_path):
    """A card whose events read its `clock`, and the file of its queues' `stops`."""
    stops = tmp_path / "proc/7/stats_1/evicted_ms"
    stops.parent.mkdir(parents=True)
    stops.write_text("0\n")
    monkeypatch.setattr(node, "KFD", tmp_path)
    monkeypatch.setattr(node, "kfd_pid", lambda: "7")
    clock = NS(now=0.0)

    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            self.at = clock.now

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 1e3 * (end.at - self.at)

    monkeypatch.setattr(serve_record, "torch", NS(cuda=NS(Event=Event)))
    return NS(clock=clock, stops=stops, Event=Event)


def test_a_pass_takes_each_launch_once_and_a_stopped_one_again(card):
    ran = []

    def call(key):
        ran.append(key)
        card.clock.now += key
        if len(ran) == 6:  # the second pass's last launch, after a warm-up of each
            card.stops.write_text("40\n")
            card.clock.now += 0.04

    calls = {key: lambda key=key: call(key) for key in (1, 2)}
    took = serve_record.timed(calls, 3)
    assert took == {key: [pytest.approx(key)] * 3 for key in (1, 2)}
    assert ran[5] == ran[6]
    del ran[5]
    assert ran[:2] == [1, 2]
    assert [sorted(ran[i : i + 2]) for i in (2, 4, 6)] == [[1, 2]] * 3

    # So is one the card had started, the kernel ahead of it done, by its last launch.
    late = [True]
    card.Event.query = lambda self: bool(late and late.pop())
    took = serve_record.timed({1: calls[1]}, 1, lambda: call(9))
    assert took == {1: [pytest.approx(1)]} and ran[-5:] == [1, 9, 1, 9, 1]


def test_a_launch_no_take_times_is_refused_with_its_key_and_the_cause(card, capsys):
    def call():
        card.clock.now += 1

    def stopped():
        card.stops.write_text(f"{int(card.stops.read_text()) + 1}\n")

    # The most takes in a row a launch of a run that ended was dropped in.
    late = [True] * 271
    card.Event.query = lambda self: bool(late and late.pop())
    assert serve_record.timed({"a": call}, 1, call) == {"a": [pytest.approx(1)]}
    assert "a launch of a is dropped: it outlasted" in capsys.readouterr().out

    card.Event.query = lambda self: True
    with pytest.raises(ValueError, match="1000 launches of a in a row.*outlasted the"):
        serve_record.timed({"a": call}, 1, call)
    with pytest.raises(
        ValueError, match="1000 launches of b in a row.*KFD stopped its"
    ):
        serve_record.timed({"b": stopped}, 1)


@pytest.mark.parametrize("tp", [1, 2])
def test_a_run_writes_the_products_alone_as_a_law_reads_them(monkeypatch, tmp_path, tp):
    import functools
    import json
    from collections import defaultdict

    import torch
    from torch.overrides import TorchFunctionMode

    late, product_s = 0.2e-3, 1e-6
    card, behind, widths = NS(now=0.0, idle=True), [], set()
    step_weights = set()

    def launch(seconds):
        """A kernel on the card, which starts `late` where the card is idle."""
        card.now += seconds + late * card.idle
        card.idle = False

    def product(x, weight, seconds=product_s):
        widths.add(tuple(weight.shape))
        launch(seconds * len(x))

    def step_product(x, weight):
        step_weights.add(weight.untyped_storage()._cdata)
        product(x, weight)

    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            self.at = card.now

        def query(self):
            return False

        def synchronize(self):
            card.idle = True

        def elapsed_time(self, end):
            return 1e3 * (end.at - self.at)

    class NoCard(TorchFunctionMode):
        """Large tensors allocate nothing, the others are on the host, and a sum is a
        kernel on the card that only reads."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.sum:
                return behind.append(launch(1))
            at = "meta" if func in (torch.randn, torch.ones) else "cpu"
            at = {"device": at} if "device" in (kwargs or {}) else {}
            return func(*args, **(kwargs or {}) | at)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch, "mm", lambda *_: pytest.fail("a kernel that writes"))
    slower = functools.partial(product, seconds=2 * product_s)
    monkeypatch.setattr(torch.nn.functional, "linear", slower)
    kernels = NS(rocm_unquantized_gemm_impl=step_product)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.utils", kernels)
    monkeypatch.setattr(serve_record, "_card", lambda gpu: gpu)
    monkeypatch.setattr(node, "kfd_pid", lambda: "none")
    monkeypatch.setattr(node, "hip_visible", lambda gpus: "0")
    monkeypatch.setattr(node, "_device", lambda gpus: [{"bus": "80"}])
    monkeypatch.setattr("compass.cost.measure._platform", lambda gpus: defaultdict(str))
    monkeypatch.setattr("compass.cost.measure._quiet", lambda gpus, when: None)
    monkeypatch.setattr(operators, "DECODE_ROWS", 3)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")  # put back after `main` sets it

    config = {"architectures": [operators.MODEL], "num_hidden_layers": 2}
    config |= {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    config |= {"hidden_size": 64, "intermediate_size": 96, "vocab_size": 100}
    (tmp_path / "config.json").write_text(json.dumps(config))
    out = tmp_path / "operators.json"
    flags = [
        "--gpu",
        "1",
        "--host",
        "n",
        "--image",
        "sha256:a",
        "--rows",
        "2",
        "--tp",
        str(tp),
    ]
    with NoCard():
        operators.main([*flags, "--model", str(tmp_path), "--out", str(out)])

    told = json.loads(out.read_text())
    assert {*told} == {"key", "node", "passes", "seconds", "operators"}
    assert told["key"]["tensor_parallel_size"] == tp
    # A rank's share of 32 heads of 128, 8 key-value heads, 96 inner and 100 outputs.
    heads, kv, inner = 4096 // tp, 1024 // tp, 96 // tp
    layer = {(heads + 2 * kv, 64), (64, heads), (2 * inner, 64), (64, inner)}
    assert widths == layer | {(100 // tp, 64)}
    # Four of each layer and the head's: no layer reads what another left in the cache.
    assert len(step_weights) == 4 * 2 + 1
    assert told["passes"] == {"products": 9, "step_products": 5}
    assert {*told["operators"]} == {"layers", "products_s", "step_products_s"}
    # The kernels that only read are ahead of every timed launch.
    layer, step = operators.READS
    assert len(behind) == layer * 2 * 9 + step * 3 * 5
    law = Operators(told["operators"])
    assert law.layers == 2
    # A layer's four products are torch's own, a step's nine the function vLLM's layers
    # call. None starts late, as on an idle card.
    assert law.products == pytest.approx([8 * product_s * n for n in (1, 2)])
    assert law.step_products == pytest.approx([9 * product_s * n for n in (1, 2, 3)])
