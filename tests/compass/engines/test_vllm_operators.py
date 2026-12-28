# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's prefill attention and matrix products timed alone: the queue that prices
an attention launch, against what an MI308X's registers and clock showed of it, the
costs fitted for it, and the launches a stop of the queues drops."""

import math
import sys
from types import SimpleNamespace as NS

import pytest

from compass.cost import node
from compass.cost.shape import RequestShape
from compass.engines.vllm import operators
from compass.pricing.step import serve_record
from compass.pricing.step.step_linear import Operators, attention_s

MI308X = (4, 4, 5)
#: Near what one MI308X card's launches were fitted with, in `Operators.COSTS` order.
COSTS = (12.5e-6, 14.8e-6, 13.2e-6, 13.8e-6, 6.2e-6, 0.184e-6, 1.2e-6, 0.73e-6, 8)


def _among(requests, query=9000):
    """A launch of one prompt of `query` tokens after rows of one token."""
    return ((1, 0),) * (requests - 1) + ((query, 0),)


@pytest.mark.parametrize("requests", range(1, 17))
def test_a_requests_groups_run_on_the_engines_the_registers_named(requests):
    # The prompt's groups take 1 s each and nothing else does: none waits while each
    # engine that runs them has one of its five units free, and one does past five
    # for each.
    engines = 16 // math.gcd(requests, 16)
    few, many = (_among(requests, n * 128) for n in (4 * engines, 5 * engines + 1))
    assert attention_s(few, 1, MI308X, (0, 1, *[0] * 7)) == 1
    assert attention_s(many, 1, MI308X, (0, 1, *[0] * 7)) > 1


@pytest.mark.parametrize(
    "requests, slowdown",
    [
        *((n, 1.00) for n in (1, 2, 4, 8, 16, 32)),
        *((n, 1.11) for n in (3, 6, 12, 24, 40)),
        *((n, 1.17) for n in (5, 7, 9, 11, 13, 15)),
        *((n, 1.18) for n in (10, 14, 47)),
    ],
)
def test_the_queue_gives_the_kernels_slowdown_at_uneven_request_counts(
    requests, slowdown
):
    even = math.gcd(requests, 32)
    took, alone = (attention_s(_among(n), 32, MI308X, COSTS) for n in (requests, even))
    assert took / alone == pytest.approx(slowdown, abs=0.02)


@pytest.mark.parametrize("cached, seconds", [(0, 5), (1024, 5 + 8 * 7)])
def test_a_group_past_its_prompts_end_takes_that_and_its_prompts_cache(cached, seconds):
    # One engine of one unit runs the groups in turn: the long prompt's three, then
    # of the short one's three the two past its end.
    costs, one = (0, 0, 0, 7, 5, 0, 0, 0, 0), (1, 1, 1)
    assert attention_s(((128, cached), (384, 0)), 1, one, costs) == 2 * seconds + (
        cached / 128 * 7
    )
    # A launch asked for a longer grid has the groups the longest prompt has not.
    assert attention_s(((128, cached),), 1, one, costs, 3) == 2 * seconds + (
        cached / 128 * 7
    )


@pytest.mark.parametrize(
    "units, prompts, share, held, seconds",
    [
        (1, ((128, 1024),), 1, 10, 80 + 80),  # two caches, each read for the first time
        (1, ((128, 1024),), 2, 10, 80 + 56),  # the second finds the first's in the die
        (1, ((128, 1024),), 2, 9, 80 + 64),  # and 10 tiles behind, no longer
        # Each request's cache is its own.
        (1, ((128, 1024),) * 2, 2, 20, 80 + 80 + 56 + 56),
        # The second starts at 8 s and ends with the first at 80, as does its unit.
        (2, ((1, 0), (128, 1024)), 3, 10, 80 + 56),
    ],
)
def test_a_group_reads_faster_behind_one_that_read_its_cache(
    units, prompts, share, held, seconds
):
    costs, heads = (0, 0, 0, 7, 0, 4, 1, 2, held), max(2, share)
    assert attention_s(prompts, heads, (1, 1, units), costs, 0, share) == seconds


@pytest.mark.parametrize(
    "prompts, tiles, seconds",
    [
        # What the card took over each; none but the first is in `LAUNCHES`.
        (((5120, 2048),), 0, 8226e-6),
        (((128, 768),) * 16, 11, 6643e-6),
        (((128, 1536),) * 16, 11, 13294e-6),
        (((1, 0),) * 31 + ((476, 6144),), 0, 19753e-6),
    ],
)
def test_the_queue_prices_cached_prompts_as_the_card_ran_them(prompts, tiles, seconds):
    took = attention_s(prompts, 32, MI308X, COSTS, tiles, 4)
    assert took == pytest.approx(seconds, rel=0.02)


def test_the_costs_come_back_from_launches_priced_at_them():
    launches = operators.LAUNCHES
    took = {(r, n): attention_s(r, 32, MI308X, COSTS, n, 4) for r, n in launches}
    fitted = operators.attention_costs(took, 32, MI308X, 4, 8)
    assert list(fitted) == list(Operators.COSTS)
    assert tuple(fitted.values()) == pytest.approx(COSTS, rel=0.01)


def test_a_step_is_launched_by_its_query_tokens_and_priced_for_every_layer():
    held = dict(zip(Operators.COUNTS, (36, 32, 8, *MI308X)))
    held["attention_s"] = dict(zip(Operators.COSTS, COSTS))
    held["attention_timed"] = Operators.TIMED
    held["products_s"] = [1e-6 * rows for rows in range(1, 10001)]
    held["step_products_s"] = [1e-2]
    # (query, context): a cached prompt, a longer one and three rows of one token.
    rows = [(700, 5000), (1, 9000), (9000, 9000), (1, 30), (1, 1)]
    launch = ((1, 8999), (1, 29), (1, 0), (700, 4300), (9000, 0))
    step = [RequestShape(q, context, decode=q == 1) for q, context in rows]
    assert Operators(held).seconds(step) == (
        36 * attention_s(launch, 32, MI308X, COSTS, share=4),
        pytest.approx(36 * 9703e-6),
    )
    # Of 16 requests, the four heads of a KV head run on one die.
    alike = [RequestShape(128, 896, decode=False)] * 16
    shared = attention_s(((128, 768),) * 16, 32, MI308X, COSTS, share=4)
    assert Operators(held).seconds(alike)[0] == 36 * shared
    # A law from before a group could follow another holds the first six costs alone.
    was = held | {"attention_s": dict(zip(Operators.COSTS[:6], COSTS))}
    alone = attention_s(launch, 32, MI308X, (*COSTS[:6], 0, 0, 0))
    assert Operators(was).seconds(step)[0] == 36 * alone
    empty = [{"products_s": []}, {"step_products_s": []}]
    for change in (*empty, {"units": 0}, {"products_s": [-1.0]}):
        with pytest.raises(ValueError, match="the operators"):
            Operators(held | change)
    del held["attention_s"]["past_end_group"]
    with pytest.raises(ValueError, match=r"attention_s \[.*, not \[.*'past_end_group'"):
        Operators(held)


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


def test_a_cards_dies_engines_units_and_cache_are_read_from_kfd(monkeypatch, tmp_path):
    at = tmp_path / "topology/nodes/3"
    at.mkdir(parents=True)
    counts = {"simd_count": 320, "simd_per_cu": 4, "simd_arrays_per_engine": 1}
    counts |= {"array_count": 16, "num_xcc": 4}
    (at / "properties").write_text("".join(f"{k} {v}\n" for k, v in counts.items()))
    monkeypatch.setattr(node, "KFD", tmp_path)
    monkeypatch.setattr(node, "_nodes", lambda gpus: dict.fromkeys(gpus, 3))
    assert serve_record.card_counts(0) == {"dies": 4, "engines": 4, "units": 5}
    for level, size in ((1, 32), (2, 4096), (3, 262144)):
        (at / f"caches/{level}").mkdir(parents=True)
        lines = f"level {level}\nsize {size}\nsibling_map 1,0,\n"
        (at / f"caches/{level}/properties").write_text(lines)
    kv = {"num_key_value_heads": 8, "head_dim": 128}
    assert operators.held_tiles(0, kv) == 8
    assert operators.held_tiles(0, kv | {"num_key_value_heads": 4}) == 16


@pytest.mark.parametrize("kv, size", [(8, 128), (2, 64)])
def test_a_launch_reads_a_cache_over_the_size_triton_compiles_by(monkeypatch, kv, size):
    from torch.overrides import TorchFunctionMode

    class Meta(TorchFunctionMode):
        """Every tensor made is on the meta device, which allocates nothing."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            at = {"device": "meta"} if "device" in (kwargs or {}) else {}
            return func(*args, **(kwargs or {}) | at)

    launched = []
    kernel = NS(context_attention_fwd=lambda *args, **_: launched.append(args))
    kernels = "vllm.v1.attention.ops.prefix_prefill"
    monkeypatch.setitem(sys.modules, kernels, kernel)
    config = {"num_attention_heads": 32, "num_key_value_heads": kv, "head_dim": size}
    with Meta():
        operators.attention(config)((((700, 4096), (1, 0)), 0))()
    keys, values, table = launched[0][5:8]
    assert keys.shape[1:] == (kv, size // 8, 16, 8)
    assert values.shape[1:] == (kv, size, 16)
    assert table.shape == (2, 300)
    # Triton compiles its loads by whether the storage is within 2**31 - 1 bytes.
    assert all(c.untyped_storage().nbytes() > 2**31 - 1 for c in (keys, values))


def test_a_run_writes_the_costs_a_busy_card_shows_as_a_law_reads_them(
    monkeypatch, tmp_path
):
    import functools
    import json
    from collections import defaultdict

    import torch
    from torch.overrides import TorchFunctionMode

    late, product_s = 0.2e-3, 1e-6
    card, price = NS(now=0.0, idle=True), functools.cache(attention_s)

    def launch(seconds):
        """A kernel on the card, which starts `late` where the card is idle."""
        card.now += seconds + late * card.idle
        card.idle = False

    def attention(*args, **_):
        contexts, longest = args[9].tolist(), args[11]
        queries = args[8].diff().tolist()
        prompts = tuple((q, c - q) for q, c in zip(queries, contexts))
        tiles = -(-longest // operators.TILE)
        launch(price(prompts, 32, MI308X, COSTS, tiles, 4))

    def product(x, weight):
        launch(product_s * len(x))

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
        """Random tensors allocate nothing, and the others are on the host."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            at = "meta" if func is torch.randn else "cpu"
            at = {"device": at} if "device" in (kwargs or {}) else {}
            return func(*args, **(kwargs or {}) | at)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch, "mm", lambda *_: launch(1))
    monkeypatch.setattr(torch.nn.functional, "linear", product)
    ops, layers = "vllm.v1.attention.ops", "vllm.model_executor.layers"
    kernels = NS(context_attention_fwd=attention, rocm_unquantized_gemm_impl=product)
    monkeypatch.setitem(sys.modules, f"{ops}.prefix_prefill", kernels)
    monkeypatch.setitem(sys.modules, f"{layers}.utils", kernels)
    monkeypatch.setattr(serve_record, "_card", lambda gpu: gpu)
    monkeypatch.setattr(node, "kfd_pid", lambda: "none")
    monkeypatch.setattr(node, "hip_visible", lambda gpus: "0")
    monkeypatch.setattr(node, "_device", lambda gpus: [{"bus": "80"}])
    monkeypatch.setattr("compass.cost.measure._platform", lambda gpus: defaultdict(str))
    monkeypatch.setattr("compass.cost.measure._quiet", lambda gpus, when: None)
    units = dict(zip(("dies", "engines", "units"), MI308X))
    monkeypatch.setattr(serve_record, "card_counts", lambda gpu: units)
    monkeypatch.setattr(operators, "held_tiles", lambda gpu, config: COSTS[-1])
    monkeypatch.setattr(operators, "DECODE_ROWS", 3)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")  # put back after `main` sets it

    config = {"architectures": [operators.MODEL], "num_hidden_layers": 2}
    config |= {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    config |= {"hidden_size": 64, "intermediate_size": 96, "vocab_size": 100}
    (tmp_path / "config.json").write_text(json.dumps(config))
    out = tmp_path / "operators.json"
    flags = ["--gpu", "1", "--host", "n", "--image", "sha256:a", "--rows", "2"]
    with NoCard():
        operators.main([*flags, "--model", str(tmp_path), "--out", str(out)])

    law = Operators(json.loads(out.read_text())["operators"])
    assert (law.layers, law.heads, law.kv_heads, law.card) == (2, 32, 8, MI308X)
    assert law.costs == pytest.approx(COSTS, rel=0.01)
    # A layer's four products alone, which start late, and a step's nine, which do not.
    assert law.products == pytest.approx([4 * product_s * n + late for n in (1, 2)])
    assert law.step_products == pytest.approx([9 * product_s * n for n in (1, 2, 3)])
