# SPDX-License-Identifier: MIT
"""The sizing estimate over the replay's caches: each deployment's fixed
point and checks, N*, and the rounds of simulations near it."""

import json
import random
import subprocess
import sys

import numpy as np
import pytest
from test_advice_replay import _one_chain, _traces
from test_client_sh import TREE

from compass.tools.advice import replay, size

KV = 1e6


def _side(kv=KV, slots=64, dp=1, gpus=1):
    return size.Side(*(size.Given(v, "test") for v in (kv, slots, dp, gpus)))


def _inputs(lanes, prefill=None, decode=None, **values):
    given = {
        "mu": 1e5,
        "itl": [0.01] * 64,
        "prefill_policy": "cache_aware",
        "decode_policy": "cache_aware",
        "threshold": 0.3,
        "tier": 0,
        "store": 0,
        "admission": None,
        "transfer": (0.0, 0.0),
        "dp_aware": False,
        "dp_load_balance": "least_requests",
        "lanes": lanes,
    } | values
    return size.Inputs(
        prefill or _side(),
        decode or _side(),
        **{k: size.Given(v, "test") for k, v in given.items()},
    )


def _lanes(tmp_path, concurrency, out=8):
    trace = _one_chain(50)
    for r in trace["requests"]:
        r["out"] = out
    return replay.lanes(_traces(tmp_path, trace), concurrency)


@pytest.fixture
def asked(monkeypatch):
    """Each capacity list the estimate runs the replay's caches at."""
    seen, real = [], replay.caches
    monkeypatch.setattr(
        replay, "caches", lambda *a: seen.append(list(a[1])) or real(*a)
    )
    return seen


# MiniMax-M3.1-Flash at c256, prefill PP4, decode TP4, through estimator
# v6.2's rules (#4882's computation): its inputs, and the replay's values each
# deployment read there, by prefill count the hit and mean ISL, by decode
# count the decode hit at the admission's cache.
P_KV, D_KV = 11.46e6, 12.33e6
HITS = {1: (0.13653, 153323), 2: (0.61231, 156770), 3: (0.78162, 148187)}
HITS |= {4: (0.84718, 140594), 5: (0.87200, 134420), 6: (0.91409, 130429)}
HELD = {1: 0.059835, 2: 0.47246, 3: 0.69967, 4: 0.80652, 5: 0.84388}
#: The computation's table: each check's value over its bound, in BOUNDS'
#: order, before its two-decimal rounding.
TABLE = {
    (1, 1): (14.791, 3.425, 0.3029, 0.971, 1.0),
    (2, 1): (3.3952, 1.751, 0.3029, 0.9926, 0.6024),
    (1, 2): (16.4237, 3.425, 0.1069, 0.3425, 0.4989),
    (3, 1): (1.2052, 1.0991, 0.3029, 0.9387, 0.3975),
    (2, 2): (3.7699, 1.751, 0.1069, 0.3502, 0.2756),
    (1, 3): (17.1539, 3.425, 0.0579, 0.1857, 0.3258),
    (4, 1): (0.6001, 0.7852, 0.3029, 0.8909, 0.3088),
    (3, 2): (1.3382, 1.0991, 0.1069, 0.3311, 0.1681),
    (2, 3): (3.9375, 1.751, 0.0579, 0.1899, 0.1693),
    (1, 4): (17.5762, 3.425, 0.0377, 0.1208, 0.2426),
    (5, 1): (0.3845, 0.5982, 0.3029, 0.8521, 0.2653),
    (4, 2): (0.6664, 0.7852, 0.1069, 0.3143, 0.1241),
    (3, 3): (1.3977, 1.0991, 0.0579, 0.1795, 0.0969),
    (2, 4): (4.0345, 1.751, 0.0377, 0.1235, 0.122),
    (1, 5): (17.8544, 3.425, 0.0271, 0.0869, 0.1949),
    (5, 2): (0.4269, 0.5982, 0.1069, 0.3006, 0.104),
    (4, 3): (0.696, 0.7852, 0.0579, 0.1704, 0.0682),
    (6, 1): (0.2087, 0.478, 0.3029, 0.827, 0.2227),
}


def _given(kv, hits, held):
    """Caches given in place of the replay's: x prefill caches of `kv`, the
    instance's KV alone, each with `hits`' hit and mean ISL at x; any other y
    caches, the decode side's, each with `held`'s hit at y; C/x lanes each."""

    def caches(lanes, capacities, policy, threshold):
        assert (policy, threshold) == ("cache_aware", 0.3)
        x, c = len(capacities), lanes.concurrency
        hit, isl = hits[x] if capacities == [kv] * x else (held[x], 1)
        sessions = [
            sum(replay.placed(n, c, x) == k for n in range(c)) for k in range(x)
        ]
        return [replay.Cache(s, 100, 100 * isl, 100 * isl * hit) for s in sessions]

    return caches


@pytest.fixture
def m31(monkeypatch):
    monkeypatch.setattr(replay, "caches", _given(P_KV, HITS, HELD))
    lanes = replay.Lanes(42, 256, (), 17.7177, HITS[1][1], 1050.0, 0.0)
    return size.Search(
        _inputs(
            lanes,
            prefill=_side(P_KV, 256, 1, 4),
            decode=_side(D_KV, 256, 1, 4),
            mu=185e3,
            itl=[6.566e-4 + 6.913e-4 * b**0.5 for b in range(1, 257)],
            store=512 * 2**30 * 0.88 / 49120,
            admission=(0.15, 512),
            transfer=(0.0, 49120 / (50e9 * 0.16463832 * 4)),
        )
    )


def test_minimax_m31_c256_judges_each_deployment_as_its_computation(m31):
    for (x, y), want in TABLE.items():
        row = m31.row(x, y)
        assert list(row.ratios.values()) == pytest.approx(want, rel=0.05), (x, y)
        assert row.binds == list(size.BOUNDS)[want.index(max(want))]
        assert row.stable == (max(want) <= 1)
    record = json.loads(json.dumps(m31.record()))
    assert [r["deployment"] for r in record["rows"]][:3] == ["1P1D", "1P2D", "2P1D"]
    assert (len(record["rows"]), record["inputs"]["mu"]["value"]) == (len(TABLE), 185e3)


def _names(points):
    return ["{}P{}D".format(*p.deployment) for p in points]


def test_minimax_m31_c256_s_nstar_is_20_gpus_and_its_first_round_four_points(m31):
    assert m31.nstar() == 20
    assert _names(m31.plan()) == ["4P1D", "3P1D", "5P1D", "4P2D"]


def test_minimax_m31_c256_s_outcomes_take_the_pivot_s_bracket_and_one_step_up(m31):
    m31.plan()
    met = {(4, 1): False, (3, 1): False, (5, 1): True, (4, 2): True}
    # 4P2D and 5P1D meet at 24 GPUs: the pivot is 4P2D, on fewer prefill
    # instances, among the largest, so the step up comes with its bracket.
    assert m31.pivot(met) == (4, 2)
    assert _names(m31.plan(met)) == ["3P2D", "5P2D", "4P3D"]
    met |= {(3, 2): False, (5, 2): True, (4, 3): True}
    assert m31.plan(met) == ()
    assert len(m31.planned()) == 7
    assert (m31.pivot(met), m31.bracket(met), m31.edge(met)) == ((4, 2), [], False)
    shown = size.lines(json.loads(json.dumps(m31.record())))
    assert "  mu: 185,000 (test)" in shown
    assert shown[-3:] == [
        "N* 20 GPUs",
        (
            "round 1: 4P1D (stable at N*), 3P1D (one smaller), 5P1D (one larger),"
            " 4P2D (one larger)"
        ),
        "round 2: 3P2D (bracket), 5P2D (step up), 4P3D (step up)",
    ]


def test_a_bracket_point_meeting_the_slo_becomes_the_pivot_and_brings_its_bracket(
    m31,
):
    m31.plan()
    met = {(4, 1): False, (3, 1): False, (5, 1): False, (4, 2): True}
    m31.plan(met)
    met |= {(3, 2): True, (5, 2): True, (4, 3): False}
    assert m31.pivot(met) == (3, 2)
    assert _names(m31.plan(met)) == ["2P2D"]
    met[(2, 2)] = False
    assert m31.plan(met) == ()
    assert (len(m31.planned()), m31.bracket(met), m31.edge(met)) == (8, [], False)
    # A one-smaller deployment not simulated, or a coverage report, is named.
    assert m31.bracket(met | {(2, 2): True, (2, 1): None}) == [
        ((1, 2), "not simulated"),
        ((2, 1), "a coverage report"),
    ]


def test_with_no_point_met_the_step_up_starts_from_the_largest_once(m31):
    m31.plan()
    met = dict.fromkeys([(4, 1), (3, 1), (5, 1), (4, 2)], False)
    assert m31.pivot(met) is None
    assert _names(m31.plan(met)) == ["6P1D", "5P2D", "4P3D"]
    met |= {(6, 1): False, (5, 2): True, (4, 3): False}
    assert m31.plan(met) == ()
    assert m31.edge(met)


def test_the_first_round_takes_the_stable_at_nstar_furthest_below_first(monkeypatch):
    # Each prefill count's hit shortens TTFT0 and with it the admission hold:
    # 2P2D, 3P1D and 1P3D are stable at four GPUs, and none below.
    hits = {1: (0, 1000), 2: (0.5, 1000), 3: (0.7, 1000), 4: (0.75, 1000)}
    held = dict.fromkeys(range(1, 5), 0)
    monkeypatch.setattr(replay, "caches", _given(1e9, hits, held))
    search = size.Search(
        _inputs(
            replay.Lanes(42, 10, (), 10.0, 1000.0, 1.0, 0.0),
            prefill=_side(kv=1e9),
            decode=_side(kv=1000),
            mu=5000,
            admission=(0.1, 0),
        )
    )
    assert search.nstar() == 4
    first = ["2P2D", "3P1D", "1P3D", "1P2D", "2P1D", "3P2D", "2P3D", "4P1D"]
    assert _names(search.plan()) == first
    met = {p.deployment: p.deployment == (4, 1) for p in search.rounds[0]}
    assert search.plan(met) == ()
    assert search.edge(met)


def test_no_plan_passes_eight_points_or_repeats_one(m31):
    for seed in range(200):
        rng, search = random.Random(seed), size.Search(m31.inputs)
        met = {}
        while planned := search.plan(met):
            met |= {p.deployment: rng.choice([True, False, None]) for p in planned}
        every = search.planned()
        assert len(every) == len(set(every)) <= size.POINTS, seed


def test_the_rate_is_the_fixed_point_with_itl_linear_between_rows(tmp_path):
    lanes = _lanes(tmp_path, 64, out=2000)
    table = [1e-3 + 1e-4 * b**2 for b in range(1, 65)]
    row = size.Search(_inputs(lanes, itl=table, decode=_side(dp=2))).row(1, 1)
    (one,) = replay.caches(lanes, [KV], "cache_aware", 0.3)
    ttft0 = (one.tokens - one.hits) / one.requests / 1e5
    decoding = row.ratios["decode slots"] * size.BOUNDS["decode slots"] * 64
    itl = np.interp(decoding / 2, range(1, 65), table)
    assert 1 < decoding / 2 < 64
    assert row.rate == pytest.approx(64 / (lanes.idle + ttft0 + lanes.osl * itl))
    assert decoding == pytest.approx(row.rate * lanes.osl * itl, rel=1e-6)


def test_a_tier_counts_where_its_working_set_fits_in_it(tmp_path, asked):
    # Not only up to half of it (#6383): the replay prices a nearly full tier.
    lanes = _lanes(tmp_path, 4)
    (one,) = replay.caches(lanes, [KV], "cache_aware", 0.3)
    served = one.sessions * one.isl
    for tier, capacities in (
        (served, [[KV], [KV + served]]),
        (0.99 * served, [[KV]]),
    ):
        asked.clear()
        size.Search(_inputs(lanes, tier=tier)).row(1, 1)
        assert asked == capacities


@pytest.mark.parametrize(
    "policy, share, capacities, kept",
    [
        ("cache_aware", 1, lambda store: [KV + store / 2] * 2, True),
        ("random", 1, lambda store: [2 * KV + store], True),
        ("random", 0.99, lambda store: [KV, KV], False),
    ],
)
def test_a_store_counts_as_an_even_share_or_one_cache_with_the_side_s_kv(
    tmp_path, asked, policy, share, capacities, kept
):
    # A Store too counts up to a full one, not up to half (#6383).
    lanes = _lanes(tmp_path, 4)
    store = share * lanes.concurrency * lanes.isl
    row = size.Search(_inputs(lanes, prefill_policy=policy, store=store)).row(2, 1)
    assert asked[-1] == pytest.approx(capacities(store))
    assert ("prefill working set" in row.ratios) == kept
    # A shared cache's computed tokens are both instances' work.
    caches = replay.caches(lanes, capacities(store), policy, 0.3)
    each = 2 / len(caches) * 1e5 * size.BOUNDS["prefill load"]
    load = max(c.tokens - c.hits for c in caches) / sum(c.requests for c in caches)
    assert row.ratios["prefill load"] == pytest.approx(row.rate * load / each)


@pytest.mark.parametrize(
    "aware, policy, calls",
    [
        (True, "cache_aware", [("cache_aware", 6, [0, 1, 2, 3, 4, 5])]),
        (False, "cache_aware", [("random", 2, [k, k + 1]) for k in (0, 2, 4)]),
        (False, "random", [("random", 6, [0, 1, 2, 3, 4, 5])]),
    ],
)
def test_a_decode_instance_s_dp_ranks_are_placed_by_the_router_or_its_balance(
    tmp_path, monkeypatch, aware, policy, calls
):
    lanes, seen, real = _lanes(tmp_path, 6), [], replay.caches

    def spy(sent, capacities, *how):
        if capacities[0] < KV:  # the decode side's, at the KV admission leaves
            assert capacities == pytest.approx([0.75 * KV / 2] * len(capacities))
            seen.append(
                (how[0], len(capacities), sorted({e.lane for e in sent.events}))
            )
        return real(sent, capacities, *how)

    monkeypatch.setattr(replay, "caches", spy)
    inputs = _inputs(
        lanes,
        decode=_side(dp=2),
        decode_policy=policy,
        admission=(0.15, 512),
        dp_aware=aware,
    )
    size.Search(inputs).row(1, 3)
    assert seen == calls


def test_a_decode_balance_the_estimate_cannot_place_is_refused_by_name(tmp_path):
    inputs = _inputs(
        _lanes(tmp_path, 2),
        decode=_side(dp=2),
        admission=(0.15, 512),
        dp_load_balance="prefix_spread",
    )
    with pytest.raises(ValueError, match="decode --dp-load-balance prefix_spread: "):
        size.Search(inputs).row(1, 1)


def test_the_probe_holds_each_concurrency_s_prompt_and_decode_context(tmp_path):
    lanes = _lanes(tmp_path, 4)
    context = lanes.isl + lanes.osl / 2
    assert size.probe(lanes) == {"4": {"prompt": lanes.prompt, "context": context}}


def test_the_estimate_imports_nothing_of_atom_or_its_adapter():
    probe = (
        "import sys, compass.tools.advice.size; print([m for m in sys.modules"
        " if m.split('.')[0] == 'atom' or m.startswith('compass.engines')])"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=TREE,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.stdout.strip() == "[]", done.stderr


def test_a_point_with_no_stable_deployment_is_refused_naming_what_binds(tmp_path):
    lanes = _lanes(tmp_path, 2)
    refusal = "no deployment of at most 2 instances a side is stable at c2: at 2P2D"
    with pytest.raises(ValueError, match=f"{refusal} the prefill load binds"):
        size.Search(_inputs(lanes, mu=1e-3)).nstar()
