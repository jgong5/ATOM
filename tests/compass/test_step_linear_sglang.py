# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's two attention kernels, timed by a walk of each launch's work groups over the
card, and its step linear law: one vector for its prompts, with or without decode rows
beside them, and one for decodes in graphs of every size and none."""

import copy
import tempfile
from statistics import NormalDist

import numpy as np
import pytest

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step import attention_walk, serve_fit
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    ENGINE_COLUMNS,
    SCHEDULED,
    SOURCE,
    Operators,
    engine_counts,
)
from compass.pricing.step.step_linear_fit import fit

US = 1e-6
TILE = ("launch", "group", "query_row", "key_tile", "by_pixel", "returning")


def _us(*times):
    return [t * US for t in times]


#: Costs read on one card, to the digits a table prints.
COSTS = {
    "prompt": {
        "tiles": {
            "64": dict(zip(TILE, _us(8.037, 1.983, 0.06326, 8.74, 1.069, 0.572))),
            "128": dict(zip(TILE, _us(8.037, 2.233, 0.07904, 9.42, 1.697, 0.572))),
        },
        "speeds": [0.799, 0.591],
        "spread": 1.17 * US,
    },
    "decode": {
        "tokens": [1, 65, 129, 193, 256],
        "load": _us(3.653, 3.644, 3.981, 4.741, 6.583),
        "rest": [
            _us(4.420, 4.969, 5.666, 5.897, 5.295),
            _us(5.438, 5.791, 6.334, 6.819, 7.226),
            _us(7.280, 7.288, 7.640, 7.680, 8.120),
        ],
        "registers": 160,
        "places": {"160": 3, "248": 2, "352": 1},
        "partitions": {"16": 4096, "128": 32768, "1024": 262144},
        "units_loading": [0, 5, 10, 20, 40, 80],
        "factor": [1, 1, 1.0031, 1.0164, 1.0242, 1.0568],
        "row": 0.125 * US,
        "launch": 5.107 * US,
        "returning_die": 0.00436 * US,
        "returning_place": 0.1472 * US,
        "reduce": {
            "16": {"partitions": [1, 16], "one_row": _us(0.1, 0.7)},
            "128": {"partitions": [1, 128], "one_row": _us(0, 4)},
            "1024": {"partitions": [1, 512], "one_row": _us(0, 25)},
        },
    },
}
for _count, _many in (("16", (2.6, 2.4)), ("128", (2.5, 13.4)), ("1024", (9.2, 80))):
    COSTS["decode"]["reduce"][_count]["rows_32"] = _us(*_many)
OPERATORS = {
    "layers": 2,
    "products_s": [2e-7 * rows for rows in range(1, 4097)],
}
ROWS = [50_000, 1500, 1500, 1500, 1500]
FORM = {"form": "mixed", "operators": OPERATORS, "order": SCHEDULED}
#: Seconds per unit of each feature.
PREFILL = (9e-3, 4e-6, 2e-4, 4e-9, 5e-9, 6e-7, 1)
DECODE = (1e-3, 5e-6, 5e-8, 3e-8, 6e-8, 1)
PREFILL = dict(zip(ENGINE_COLUMNS["prefill"], PREFILL))
DECODE = dict(zip(ENGINE_COLUMNS["eager"], DECODE))


def _seconds(view, k=4):
    """The known price of `view`."""
    counts = engine_counts(view, Operators(OPERATORS), k, SCHEDULED)
    return float(np.dot(list((PREFILL if view.prefill else DECODE).values()), counts))


def _attention(kernel=None, **costs):
    """The two kernels' costs with those of `kernel` in `costs` in place of its own."""
    told = copy.deepcopy(COSTS)
    told[kernel or "decode"].update(costs)
    return attention_walk.Attention(told, attention_walk.CARD)


def _walk(
    first_engine, load, rest, places=2, die_s=0, place_s=0, speed=None, slow=None
):
    """The walk of the groups `first_engine`, one after another on engine 0, among
    groups on the other 15 that return; `rest` has a time by the groups on the unit."""
    kinds = np.full(16 * len(first_engine), -1, np.int32)
    kinds[::16] = first_engine
    speed = np.ones((3, 3)) if speed is None else np.array(speed, float)
    slow = np.ones(81) if slow is None else slow
    load, rest = np.array(load, float), np.array(rest, float)
    counts = (kinds.size, 1, places, die_s, place_s)
    return attention_walk._built()(kinds, *counts, load, rest, speed, slow)


def _decode(contexts, graph_rows=None):
    rows = tuple(RequestShape(1, c, True) for c in contexts)
    return BatchView(rows, graph_rows=graph_rows)


def _prompt(*chunks):
    return BatchView(tuple(RequestShape(q, q + cached, False) for q, cached in chunks))


def test_a_pair_shares_a_unit_at_two_speeds_by_age():
    # Groups 0 and 5 of the engine meet on its first unit.
    speed = [[1, 1, 1], [0.5, 0.25, 1], [1, 1, 1]]
    rest = [[30] * 3, [10] * 3, [1] * 3]
    pair = {"load": [0, 0, 0], "rest": rest, "speed": speed}
    # The younger ends at 40, or the older at 20; the other's last 10 or 25 run alone.
    assert _walk([0, 2, 2, 2, 2, 1], **pair) == pytest.approx(50)
    assert _walk([1, 2, 2, 2, 2, 0], **pair) == pytest.approx(45)


def test_a_group_takes_the_next_unit_in_turn_or_past_it_when_it_is_full():
    speed = [[1, 1, 1], [0.5, 0.25, 1], [1, 1, 1]]
    rest = [[100] * 3, [1] * 3, [10] * 3]
    # The die starts a group every 0.5, this engine one every 2. Its sixth starts at 10
    # beside the first, though the other four units are empty by then, and ends at 50.
    turn = _walk([0, 1, 1, 1, 1, 2], [0] * 3, rest, die_s=0.5, speed=speed)
    assert turn == pytest.approx(120)
    # One place a unit: the sixth waits for the second unit, free at 1, the first being
    # full till 100, and the seventh for the third unit, free at 10.
    rest = [[100] * 3, [1] * 3, [10] * 3, [95] * 3]
    assert _walk([0, 1, 2, 0, 0, 2, 3], [0] * 4, rest, 1) == pytest.approx(105)


def test_a_units_loads_run_in_turn_and_loads_elsewhere_slow_them():
    # Two groups start together on the first unit: loads to 2 and 4, a rest of 6 with
    # two there and of 5 alone. The first ends at 8, the second's last third at 9 2/3.
    rest = [[5, 6, 6], [1, 1, 1]]
    first, second = [0, 1, 1, 1, 1, 0], [2, 0.5]
    assert _walk(first, second, rest, 3) == pytest.approx(8 + 5 / 3)
    # Loads of 2 and 4 on two units, each half as slow again while both load: the first
    # ends at 3, and the second has 2 of its 4 left.
    slow = np.ones(81)
    slow[2:] = 1.5
    assert _walk([0, 1], [2, 4], [[1] * 3] * 2, slow=slow) == pytest.approx(6)


def test_a_returning_group_holds_its_die_and_its_place():
    # Four returning groups of the die run to one of this engine; the last group works.
    work = {"load": [0], "rest": [[50] * 3], "places": 1}
    long = [-1] * 2000 + [0]
    assert _walk(long, **work, die_s=0.5, place_s=5) == pytest.approx(4000 + 50)
    # Places held for 30 stop the die at each 20 groups, when all its units are full.
    assert _walk(long, **work, die_s=1, place_s=30) == pytest.approx(400 * 30 + 50)
    # The turn goes on through the run: 2000 groups later the engine is at its first unit
    # again, where the last group doubles both rests, the first with 60% of its own left.
    pair = {"load": [0], "rest": [[10000, 20000, 20000]], "die_s": 0.5, "place_s": 3}
    assert _walk([0, *long[1:]], **pair) == pytest.approx(4000 + 12000 + 4000)
    # The place the engine's sixth group holds on the first unit is free as the eleventh
    # comes, to a rounding: the eleventh's load runs there after the first's.
    tie = {"load": [30 * US], "rest": [[US] * 3], "die_s": 0.1 * US, "place_s": 2 * US}
    assert _walk([0, *[-1] * 9, 0], **tie) == pytest.approx(61 * US)


def test_a_prompts_groups_read_their_tiles():
    one = _attention("prompt", spread=0)
    # One tile of 64: all its keys by pixel. One of 128 past 128 tokens: tile 0 has 3
    # tiles of keys, one by pixel, and the last, of one row, 4 by pixel.
    short = 8.037 + 1.983 + 64 * 0.06326 + 8.74 + 1.069
    assert one.prompt_s(((64, 0),), 16) == pytest.approx(short * US)
    assert one.prompt_s(((128, 0),), 1) == pytest.approx(short * US)
    full = 8.037 + 2.233 + 128 * 0.07904 + 3 * 9.42 + 1.697
    last = 8.037 + 2.233 + 0.07904 + 4 * (9.42 + 1.697)
    assert one.prompt_s(((129, 256),), 1) == pytest.approx(max(full, last) * US)
    # One cached token less: 3 for the last, and the first row of tile 0 fills its second.
    assert one.prompt_s(((129, 255),), 1) == pytest.approx(full * US)
    # An engine's group takes one of the 16 quantiles of the spread, its next the next.
    # The sixth joins the first, and ends last.
    late = [1.17 * NormalDist().inv_cdf((i + 0.5) / 16) for i in range(16)]
    law, group = _attention(), short - 8.037
    assert law.prompt_s(((64, 0),), 16) == pytest.approx((short + late[15]) * US)
    first, sixth = [group + s for s in late], [group + s for s in late[5:] + late[:5]]
    ends = [(1 - 0.591) * a / 0.799 + b for a, b in zip(first, sixth)]
    assert law.prompt_s(((64, 0),), 96) == pytest.approx((8.037 + max(ends)) * US)
    # Here the first returns, in a time without the spread.
    sixth = 8.037 + 2.233 + 0.07904 + 8 * (9.42 + 1.697) + late[15]
    mixed = law.prompt_s(((1, 0), (129, 0), (1, 1000)), 16)
    assert mixed == pytest.approx((sixth + (1 - 0.591) * 0.572 / 0.799) * US)


@pytest.mark.parametrize(
    "chunks, us",
    [
        ([(1, 16000), (2, 0), (1, 4000)], 1481.9),
        ([(1, 4000), (2, 0), (1, 16000)], 1545.5),
        ([(128, 8000)] * 6, 1487.3),
        ([(2, 16000)], 1276.7),
        ([(4000, 0)], 1598.0),
    ],
)
def test_recorded_prompt_launches(chunks, us):
    launch = _attention().prompt_s(tuple(chunks), 32)
    assert launch == pytest.approx(us * US, rel=0.04)


@pytest.mark.parametrize(
    "registers, alone, turns",
    [(160, 187.0, 198.6), (248, 204.8, 258.9), (352, 332.4, 439.1)],
)
def test_recorded_decode_launches_at_each_register_count(registers, alone, turns):
    law = _attention(registers=registers)
    long = [4096] + [1] * 31
    assert law.decode_s(tuple(long), 8) == pytest.approx(alone * US, rel=0.05)
    long[4] = long[20] = 2048
    assert law.decode_s(tuple(long), 8) == pytest.approx(turns * US, rel=0.05)


def test_a_decodes_groups_take_their_costs_and_their_order():
    # One group works, its load three times as long, beside a row's own second and the
    # reduce kernel's.
    alone = _attention(factor=[3] * 6, row=US).decode_s((1,), 1)
    assert alone == pytest.approx((5.107 + 1 + 0.1 + 3 * 3.653 + 4.420) * US)
    # From a walk that starts, loads and ends one group at a time and skips none.
    many = _attention().decode_s((4300, 1, 5800, 1, 1), 8)
    assert many == pytest.approx(54.513662 * US)


def test_the_reduce_kernel_takes_the_longest_row_or_all_rows():
    free = {
        n: {**t, "one_row": [0, 0], "rows_32": [0, 0]}
        for n, t in COSTS["decode"]["reduce"].items()
    }
    law, none = _attention(), _attention(reduce=free)

    def reduce(contexts):
        return (law.decode_s(contexts, 8) - none.decode_s(contexts, 8)) / US

    assert reduce((4096,)) == pytest.approx(0.7)
    assert reduce((4096, 1, 1)) == pytest.approx(0.7)
    assert reduce((256,) * 40) == pytest.approx(2.6 * 40 / 32)
    assert law.decode_s((131072,), 8) > law.decode_s((131071 - 255,), 8)
    with pytest.raises(ValueError, match="row of 131073 tokens.* up to 131072"):
        law.decode_s((131073,), 8)
    with pytest.raises(ValueError, match="256 vector registers"):
        _attention(registers=256)


def _run(run):
    """A serve of prompts, some with decode rows ahead of them, and decodes, these with
    fewer rows than their graph or none, from known coefficients."""
    rng, out = np.random.default_rng(run), []
    for step in range(400):
        if step % 2:
            graph = (4, 8, 16, None)[step // 2 % 4]
            n = int(rng.integers((graph or 40) // 2 + 1, graph or 80))
            contexts = rng.integers(1, 3000, n).tolist()
            contexts[0] = [90_000, 140_000, 2000][step // 8 % 3]
            view = _decode(contexts, graph)
        else:
            chunks = rng.integers(2, 500, (rng.integers(1, 9), 2)).tolist()
            view = _prompt(*[(1, 700)] * (step // 2 % 3), *chunks)
        told = {"source": f"serve{run}", "run": f"run{run}", "requests": []}
        out.append(Sample(step, 0, view, _seconds(view), None, {}, False, told))
    return out


@pytest.fixture(scope="module")
def law():
    return fit(_run(1) + _run(2), FORM)[0]


def _price(law, view):
    cost = StepLinearBackend(StepLinearLaw(law)).price(view)
    (source,) = {t.provenance.source for t in cost.terms}
    return cost.seconds, source


def test_one_vector_serves_every_prompt_and_one_every_graph_size_and_none(law):
    assert {kind: told["k"] for kind, told in law["slots"].items()} == {
        "decode": 4,
        "prefill": 4,
    }
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-5)
    assert "prefill_ones" not in law and list(law["decode"]) == ["eager"]
    assert law["decode"]["eager"]["coefficients"] == pytest.approx(DECODE, rel=1e-5)
    # A decode row beside prompts weighs in the slots where the scheduler puts it.
    mixed = [*[(1, 700)] * 2, (300, 250), (200, 300), (250, 200), (300, 300)]
    price, source = _price(law, _prompt(*mixed))
    assert price == pytest.approx(_seconds(_prompt(*mixed)), rel=1e-6)
    assert source == SOURCE
    assert price != _price(law, _prompt(mixed[0], mixed[2], mixed[1], *mixed[3:]))[0]
    # Five rows run in the graph of eight, as rows of one token; past the largest graph
    # a step has its own.
    price, source = _price(law, _decode(ROWS, 8))
    assert price == pytest.approx(_seconds(_decode(ROWS + [1] * 3)), rel=1e-6)
    assert source == SOURCE and price != _price(law, _decode(ROWS))[0]
    assert price == _price(law, _decode(ROWS + [1] * 3, 8))[0]


def test_the_check_of_a_serves_elapsed_times_prices_its_longest_contexts(law):
    decodes = [s.view for s in _run(1) if not s.view.prefill]
    past = max(decodes, key=lambda view: view.requests[0].context_tokens)
    assert past.requests[0].context_tokens == 140_000
    assert _price(law, past)[1] == SOURCE
    sample = Sample(1, 0, past, 1.0, None, {}, False, {})
    step = dict.fromkeys(("now", "read_s", "evicted_s", "launch_end", "arrived"), 0)
    rank = [(step | {"kind": "free", "device_s": 1, "elapsed_s": 1}, sample)] * 3
    host = {"decode": dict.fromkeys(serve_fit.SEGMENTS, (0, 0, 0))}

    def charge(start, launch, device, end):
        return start, end + device

    found = serve_fit.elapsed([rank], law, host, lambda view: "decode", charge)
    assert found == {"decode": [(1, pytest.approx(_price(law, past)[0]))]}


def test_a_step_or_a_law_that_has_no_price_is_refused(law, monkeypatch, tmp_path):
    short = copy.deepcopy(law)
    short["operators"]["products_s"] = short["operators"]["products_s"][:7]
    with pytest.raises(CostRefused, match="8 rows"):
        _price(short, _decode(ROWS, 8))
    for kernel, cost, match in (
        ("prompt", {"tiles": {}}, "lacks a cost"),
        ("prompt", {"spread": -US}, "spread is"),
        ("decode", {"row": float("nan")}, "decode is"),
        ("decode", {"tokens": [1, 65, 193, 129, 256]}, "load and rest has no time"),
    ):
        with pytest.raises(ValueError, match=match):
            _attention(kernel, **cost)
    # No compiler, one that writes nothing, and no directory to write in.
    (tmp_path / "cc").write_text("#!/bin/sh\n")
    (tmp_path / "cc").chmod(0o755)
    attention_walk._built.cache_clear()
    for path, made in ("", None), (tmp_path, None), (tmp_path, f"{tmp_path}/none"):
        monkeypatch.setenv("PATH", str(path))
        monkeypatch.setattr(tempfile, "tempdir", made)
        with pytest.raises(ValueError, match="the C compiler cc builds"):
            _attention()
