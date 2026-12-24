# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`COMPASS_FIT_PREFILL_EAGER`: the prefill steps a data-parallel group runs
eagerly priced by a vector of their own (`step_linear.EAGER_KEY`), the group's
step its longest attention over cached history plus its longest output tail plus
its longest rest (`EAGER_PHASES`), not its slowest rank's own sum.

The records are written from two planted laws, `GRAPH` and `EAGER`. The fit, its
held-out errors, the grading of a record, the runner (`overrides.phase_wait`)
and the calibration planner (`calib.engine.Law`) charge one rule; a step that
replays a token graph, and every step under a law without the entry, is priced
as it was. No device.
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_backend_step_linear_fit import _engine_file, traced
from test_copy_contention import _profile
from test_dp_step_max import decode, dp_group, prefill, runner

from compass.cost.cost import StepCost, fold_seconds
from compass.cost.fallback import StepFallbackBackend
from compass.cost.provenance import Refusal
from compass.engines.atom.runner import overrides
from compass.pricing import (
    BatchView,
    CostRefused,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from compass.pricing.step import copy_contention as cc
from compass.pricing.step.accuracy import run_accuracy
from compass.pricing.step.calib import check, engine
from compass.pricing.step.fit.steps import _scaled_stage
from compass.pricing.step.step_linear import (
    EAGER_KEY,
    EAGER_KIND,
    EAGER_PHASES,
    SPREAD_COLUMNS,
    dummy_view,
    eager_waits,
)
from compass.pricing.step.step_linear_fit import (
    PREFILL_EAGER_ENV,
    _fit_form,
    _runs,
    env_options,
    fit,
    fit_copy_contention,
    held_out,
    label_records,
    main,
    mark_held_out,
)
from compass.pricing.step.step_stub import StepStubBackend

DP = 2
BUCKETS = [1024, 4096]
#: The share of its rows a group's gather is uneven from (`SPREAD_COLUMNS`).
SPREAD = 0.2
#: A step that replays a token graph: one rank's price, the group's its largest.
GRAPH = {
    "step": 0.021,
    "tokens": 1.1e-5,
    "query_square": 5e-11,
    "query_cached": 1.7e-11,
    "history": 3e-10,
    "moe_rows": 3.8e-6,
    "seqs": 0.003,
    "out": 0.005,
    "padding": 5e-6,
}
#: A step run eagerly: its three phases, each at the group's longest.
EAGER = {
    "step": 0.013,
    "tokens": 1.3e-5,
    "query_square": 9e-11,
    "query_cached": 6e-11,
    "history": 6e-9,
    "moe_rows": 3.3e-6,
    "seqs": 0.004,
    "out": 0.0067,
}
OPTIONS = {"form": "history", "dp": DP, "buckets": BUCKETS}
ON = {**OPTIONS, "prefill_eager": True}


def _counts(view, padding=0):
    """The features' counts of a rank's `view`, by hand; a dummy forward's
    prompt never ends."""
    q = np.array([r.query_tokens for r in view.prefill], dtype=float)
    n = np.array([r.context_tokens for r in view.prefill], dtype=float)
    ends = bool(view.produces_output) and not view.dp_dummy
    state = view.recurrent_state or (0, 0, 0, 0)
    moe = view.moe_routed_rows or 0
    idle = DP * (view.group_max_tokens or 0) - moe
    idle = idle if idle >= SPREAD * moe else 0
    return {
        "step": 1.0,
        "tokens": q.sum(),
        "query_square": (q * q).sum(),
        "query_cached": (q * (n - q)).sum(),
        "history": (n - q).sum(),
        "moe_rows": float(moe),
        "seqs": float(len(q) * ends),
        "out": float(ends),
        "padding": float(padding),
        "cached_seqs": float((n > q).sum()),
        "serial_moe_rows": float(view.moe_routed_rows * (not view.micro_batch_tokens)),
        **dict(zip(("kda_seqs", "kda_saves", "kda_forks", "kda_moves"), state)),
        "kda_pad_blocks": float((-q % 32).sum() / 32) if state[0] else 0.0,
        "moe_imbalance": float(idle),
        "uneven_rows": float(moe if idle else 0),
    }


def _seconds(law, view, padding=0):
    counts = _counts(view, padding)
    return sum(law[f] * counts[f] for f in law)


def _charged(views, rank, law=EAGER):
    """What `rank` is charged at an eager step of a group's `views`: the group's
    longest history attention and output tail, and the rank's own rest."""
    history, tail = ({f: law[f] for f in p if f in law} for p in EAGER_PHASES)
    rest = {f: c for f, c in law.items() if f not in history | tail}
    longest = [max(_seconds(phase, v) for v in views) for phase in (history, tail)]
    return sum(longest) + _seconds(rest, views[rank])


def _rule(views, law=EAGER):
    """An eager step's seconds over its ranks' `views`: each phase's largest."""
    return max(_charged(views, rank, law) for rank in range(len(views)))


def _group_step(views, eager=EAGER):
    """The group's step under the planted laws."""
    own = [sum(r.query_tokens for r in v.prefill) for v in views]
    bucket = next((b for b in BUCKETS if b >= max(own)), 0)
    if not bucket or views[0].micro_batch_tokens or views[0].group_needs_eager:
        return _rule(views, eager)
    # A graph step's dummy is priced as a rank whose prompt ends, as it was.
    views = [dataclasses.replace(v, dp_dummy=False) for v in views]
    return max(_seconds(GRAPH, v, bucket - q) for v, q in zip(views, own))


def _rows(rng, budget):
    """One to three prompts of `budget` new tokens in all, each on a history."""
    n = int(rng.integers(1, 4))
    cuts = np.sort(rng.integers(1, budget, n - 1)) if n > 1 else []
    parts = np.diff([0, *cuts, budget])
    return tuple(
        RequestShape(int(q), int(q) + int(rng.integers(0, 90000)), False)
        for q in parts
        if q > 0
    )


def _steps(seed=0, n=360, idle=True):
    """`n` prefill steps of two ranks: each fourth replays a token graph, the
    others run eagerly, with `idle` a third of them beside a peer's dummy
    forward; a random half of the ranks end a prompt. Each step's (views,
    seconds)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ranks = []
        for r in range(DP):
            if i % 4 == 0:
                rows = _rows(rng, int(rng.integers(64, 4000)))
            elif idle and i % 3 == 0 and r == i % DP:
                rows = ()
            else:
                rows = _rows(rng, int(rng.integers(5000, 16384)))
            ranks.append((rows, bool(rng.integers(0, 2))))
        tokens = [sum(x.query_tokens for x in rows) for rows, _ in ranks]
        fields = {
            "moe_routed_rows": sum(tokens),
            "group_max_tokens": max(tokens),
            "group_dummies": tokens.count(0),
            "group_prefills": True,
        }
        real = [
            BatchView(x, produces_output=o, **fields) if x else None for x, o in ranks
        ]
        dummy = dummy_view(next(v for v in real if v))
        views = [v or dummy for v in real]
        out.append((views, _group_step(views)))
    return out


#: Each forward's draft, whose label makes the vector carry `seqs` and `out`.
DRAFT_S = 0.001


def _records(directory, steps, engine=None):
    """A real DP2 record of `steps`, each rank's line stamped with the group's step."""
    lines, t = ([], []), 0.0
    directory.mkdir(parents=True, exist_ok=True)
    for i, (views, seconds) in enumerate(steps):
        for r, view in enumerate(views):
            rows = [[x.query_tokens, x.context_tokens, False] for x in view.requests]
            at = round(t * 1e9)
            line = {
                "step": i,
                "dp_rank": r,
                "is_dummy_run": view.dp_dummy,
                "produces_output": view.produces_output,
                "batch": (
                    []
                    if view.dp_dummy
                    else [
                        [r * 100_000 + i * 10 + j, q, c]
                        for j, (q, c, _) in enumerate(rows)
                    ]
                ),
                "named": [],
                "rows": rows,
                "rung": None,
                "moe_rows": view.moe_routed_rows,
                "moe_tokens": view.moe_routed_rows,
                "t_enter_ns": at,
                "t_launch_ns": [at, at],
                "t_recv_ns": [at, at],
                "d_target_ns": round(seconds * 1e9),
                "d_busy_ns": round((seconds + DRAFT_S) * 1e9),
                "t_exit_ns": round((t + seconds + DRAFT_S) * 1e9),
            }
            if view.micro_batch_tokens:
                line["tbo_tokens"] = view.micro_batch_tokens
            if view.group_needs_eager:
                line["group_needs_eager"] = True
            if view.recurrent_state:
                line["kda"] = view.recurrent_state
            lines[r].append(traced(line))
        t += seconds + DRAFT_S
    paths = []
    for r in range(DP):
        path = directory / f"dp{r}.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines[r]))
        stated = {"data_parallel_size": DP, "prefill_buckets": BUCKETS}
        _engine_file(path, stated if engine is None else engine)
        paths.append(path)
    return paths


def _vector(coefficients, **fields):
    names = [f for f in coefficients if f != "step"]
    hull = {"equal": dict.fromkeys(names, 0), "facets": []}
    return {"coefficients": coefficients, "hull": hull, **fields}


def _law(eager=EAGER, buckets=BUCKETS):
    graph = dict(GRAPH)
    if buckets is None:
        del graph["padding"]
    prefill = _vector(graph, **({"buckets": buckets} if buckets else {}))
    if eager:
        prefill[EAGER_KEY] = _vector(eager)
    return {"provenance": "planted", "prefill": prefill, "decode": {}}


def _backend(eager=EAGER, buckets=BUCKETS, dp=DP):
    return StepLinearBackend(StepLinearLaw(_law(eager, buckets)), dp)


# -- the law ------------------------------------------------------------------


def _priced(backend, view):
    return {t.name: t.seconds for t in backend.price(view).terms}


def _view(**fields):
    stated = {
        "moe_routed_rows": 1500,
        "group_max_tokens": 1000,
        "produces_output": True,
    }
    rows = (RequestShape(600, 9600, False), RequestShape(400, 400, False))
    return BatchView(rows, **{**stated, **fields})


def test_a_graph_step_keeps_its_vector_and_an_eager_one_takes_its_own():
    view, old, new = _view(), _backend(None), _backend()

    graph = _priced(new, view)
    assert graph == _priced(old, view)
    assert graph["prefill.padding"] == pytest.approx(24 * GRAPH["padding"])

    view = dataclasses.replace(view, group_max_tokens=4097)
    eager = _priced(new, view)
    assert list(eager) == [f"{EAGER_KIND}.{f}" for f in EAGER]
    counts = _counts(view)
    assert eager == pytest.approx(
        {f"{EAGER_KIND}.{f}": EAGER[f] * counts[f] for f in EAGER}
    )

    # A dummy forward beside a rank that ends a prompt brings no tail of its own.
    dummy = dummy_view(view)
    assert dummy.produces_output
    got = _priced(new, dummy)
    assert got["prefill.eager.seqs"] == got["prefill.eager.out"] == 0.0
    assert got["prefill.eager.step"] == EAGER["step"]


@pytest.mark.parametrize(
    "why",
    [{"group_needs_eager": True}, {"micro_batch_tokens": ((500, 750), (500, 750))}],
    ids=["an attention backend refuses a graph", "two-batch overlap"],
)
def test_a_step_inside_the_buckets_that_runs_eagerly_takes_the_eager_vector(why):
    # Neither needs the group's largest rank to say so.
    for peak in (1000, None):
        view = _view(group_max_tokens=peak, **why)
        assert list(_priced(_backend(), view)) == [f"{EAGER_KIND}.{f}" for f in EAGER]


def test_a_law_without_the_entry_prices_an_eager_step_as_it_did_to_the_bit():
    view = _view(group_max_tokens=4097)
    counts = _counts(view)
    cost = _backend(None).price(view)
    assert [t.name for t in cost.terms] == [f"prefill.{f}" for f in GRAPH]
    assert [t.seconds for t in cost.terms] == [GRAPH[f] * counts[f] for f in GRAPH]
    assert cost.seconds == fold_seconds(GRAPH[f] * counts[f] for f in GRAPH)


def test_an_eager_vector_needs_the_buckets_and_the_group_s_largest_rank():
    with pytest.raises(ValueError, match="states no buckets"):
        StepLinearLaw(_law(buckets=None))
    with pytest.raises(CostRefused, match="no group_max_tokens"):
        _backend().price(_view(group_max_tokens=None))


def test_a_stage_s_vector_holds_its_own_eager_vector_which_scales_with_it():
    def labels(scale):
        rows = (RequestShape(64, 64, False),)
        return [
            SimpleNamespace(step=n, device_s=n * scale, view=BatchView(rows))
            for n in range(1, 9)
        ]

    law = _law()
    scaled, _ = _scaled_stage(1, labels(1.0), labels(1.5), law["prefill"])
    staged = StepLinearLaw({**law, "stage_prefill": {"1": scaled}})
    for peak in (1000, 4097):
        view = _view(group_max_tokens=peak)
        first, own = (
            StepLinearBackend(staged.at_stage(k), DP).price(view).seconds
            for k in (0, 1)
        )
        assert first == _backend().price(view).seconds
        assert own == pytest.approx(1.5 * first)


# -- the runner ---------------------------------------------------------------


class Phased(StepStubBackend):
    """Prices each prefill as `history`, `tail` and `rest` seconds under a law
    holding an eager vector, or under one that holds none."""

    def __init__(self, history, tail, rest, eager=True):
        super().__init__()
        prefill = SimpleNamespace(eager=object() if eager else None)
        self.law = SimpleNamespace(prefill=prefill, copy_contention=None)
        self.seconds = {"query_cached": history, "out": tail, "tokens": rest}

    def price(self, batch_view):
        if not batch_view.prefill:
            return super().price(batch_view)
        return StepCost(
            [self._term(f"prefill.eager.{f}", 1, s) for f, s in self.seconds.items()]
        )


@pytest.fixture
def dp2(monkeypatch):
    with dp_group(monkeypatch, DP) as run:
        yield run


def _bare(backend):
    return backend


def _under_the_roofline(backend):
    """`backend` as a run file's `step_roofline: true` installs it."""
    return StepFallbackBackend(backend, StepStubBackend())


@pytest.mark.parametrize("installed", [_bare, _under_the_roofline])
def test_a_group_prices_its_longest_history_tail_and_rest(dp2, installed):
    split = [(0.30, 0.0, 0.10), (0.05, 0.02, 0.40)]

    def group(eager):
        ranks = [
            runner(installed(Phased(*s, eager)), dp_size=DP, dp_rank=r)
            for r, s in enumerate(split)
        ]
        got = dp2(
            lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
        )
        return [r.predicted_s for r in got]

    assert group(True) == pytest.approx([0.30 + 0.02 + 0.40] * DP)
    # Under a law that holds no eager vector the group's step is its largest sum.
    assert group(False) == pytest.approx([0.47] * DP)


def test_a_group_s_price_under_a_law_is_the_fit_s_rule(dp2):
    """ATOM's own batches, 40 and 24 tokens, over a largest bucket of 32 and one
    of 64: eager, then in a graph; then beside a rank with nothing to run."""

    def group(buckets, *second):
        backend = _backend(buckets=buckets)
        ranks = [runner(backend, dp_size=DP, dp_rank=r) for r in range(DP)]
        other = (lambda: ranks[1].forward(second[0])) if second else None
        got = dp2(
            lambda: ranks[0].forward(prefill(40)), other or ranks[1].dummy_execution
        )
        # An idle rank waits on no output of its own, so it states its own charge.
        assert not second or got[0].predicted_s == got[1].predicted_s
        return got[0].predicted_s

    def view(tokens, moe):
        rows = (RequestShape(tokens, tokens, False),)
        return BatchView(rows, moe_routed_rows=moe, produces_output=True)

    both = [view(40, 64), view(24, 64)]
    assert group([32], prefill(24)) == pytest.approx(_rule(both))
    graph = max(_seconds(GRAPH, v, 64 - t) for v, t in zip(both, (40, 24)))
    assert group([64], prefill(24)) == pytest.approx(graph)
    # Beside a dummy forward the group runs the busy rank's own three phases.
    assert group([32]) == pytest.approx(_seconds(EAGER, view(40, 40)))


class Seen(StepLinearBackend):
    """The law's backend, keeping each view it priced; refuses them when told."""

    refuses = False

    def price(self, batch_view):
        self.view = batch_view
        if self.refuses:
            raise CostRefused(batch_view, [Refusal("planted", "no")])
        return super().price(batch_view)


def test_a_refused_and_a_decoding_rank_wait_for_the_group_s_longest_phases(monkeypatch):
    """Four ranks of an eager step: two prefill, one prefills what the law
    refuses and one decodes beside them, priced 0 s. Every rank meets the same
    exchanges, and the step is the two priced ranks' longest phases."""
    backends = [Seen(StepLinearLaw(_law(buckets=[32])), 4) for _ in range(4)]
    backends[2].refuses = True
    ranks = [runner(b, dp_size=4, dp_rank=r) for r, b in enumerate(backends)]
    batches = [prefill(40), prefill(33), prefill(60), decode(20)]
    with dp_group(monkeypatch, 4) as run:
        got = run(*(lambda r=r, b=b: r.forward(b) for r, b in zip(ranks, batches)))

    priced = [b.view for b in backends[:2]]
    assert backends[3].view.decode and backends[3].price(backends[3].view).seconds == 0
    assert [r.predicted_s for r in got] == [pytest.approx(_rule(priced))] * 4
    assert [r.refused_commands() for r in ranks] == [(), (), ("cost:planted: no",), ()]


def _waits(terms, tops, monkeypatch, backend):
    """`phase_wait` of `terms`, the group's exchange answering each of `tops` or
    the rank's own seconds, whichever are more; and what was exchanged."""
    asked = []

    def all_reduce(own, op=None, group=None):
        asked.append(own.tolist())
        own.copy_(torch.maximum(own, torch.tensor(tops, dtype=own.dtype)))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    terms = [SimpleNamespace(name=n, seconds=s) for n, s in terms.items()]
    return overrides.phase_wait(terms, object(), backend), asked


def test_the_blend_and_the_eager_phases_wait_in_one_exchange(monkeypatch):
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "0.5")
    law, tops = Phased(0, 0, 0), [0.4, 0.3, 0.05]
    eager = {"prefill.eager.history": 0.2, "prefill.eager.out": 0.05}
    got, asked = _waits({**eager, "prefill.eager.step": 1.0}, tops, monkeypatch, law)
    assert asked == [[0.0, 0.2, 0.05]] and got == pytest.approx(0.5 * 0.4 + 0.1)
    # A graph step's history waits at the blend, its tail not at all.
    graph = {"prefill.history": 0.1, "prefill.out": 0.7}
    got, asked = _waits(graph, [0.4, 0.0, 0.0], monkeypatch, law)
    assert asked == [[0.1, 0.0, 0.0]] and got == pytest.approx(0.5 * 0.3)
    # Under a law without the vector only the blend's phase is exchanged.
    got, asked = _waits(graph, [0.4], monkeypatch, Phased(0, 0, 0, eager=False))
    assert asked == [[0.1]] and got == pytest.approx(0.5 * 0.3)


def test_no_law_without_the_entry_and_no_decode_exchanges_a_phase(monkeypatch):
    monkeypatch.delenv("COMPASS_PREFILL_PHASE_MAX", raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", None)
    terms = [SimpleNamespace(name="prefill.eager.out", seconds=1.0)]
    for backend in (_backend(None), StepStubBackend(), None):
        assert overrides.phase_wait(terms, object(), backend) == 0.0
    assert overrides.phase_wait(terms, None, _backend()) == 0.0


def test_a_decoding_group_meets_no_phase(dp2, monkeypatch):
    asked = []
    monkeypatch.setattr(
        overrides, "phase_wait", lambda terms, group, law: asked.append(group) or 0.0
    )
    ranks = [runner(Phased(1, 1, 1), dp_size=DP, dp_rank=r) for r in range(DP)]
    dp2(lambda: ranks[0].forward(decode(40)), lambda: ranks[1].forward(decode(20)))
    assert asked == [None, None]


# -- the fit ------------------------------------------------------------------


def test_the_switch_is_on_or_off_and_off_states_nothing():
    assert env_options({}) == env_options({PREFILL_EAGER_ENV: "0"}) == {}
    assert env_options({PREFILL_EAGER_ENV: "1"}) == {"prefill_eager": True}
    with pytest.raises(ValueError, match=PREFILL_EAGER_ENV):
        env_options({PREFILL_EAGER_ENV: "2"})


def test_a_solve_under_two_phases_recovers_what_the_max_rule_and_one_phase_miss():
    names = ["step", "tokens", "history", "out"]
    true = np.array([0.013, 1.3e-5, 6e-9, 0.0067])
    rng = np.random.default_rng(0)
    x = np.ones((400, 2, 4))
    x[..., 1] = rng.uniform(1e3, 1.6e4, (400, 2))
    x[..., 2] = rng.uniform(0, 3e6, (400, 2))
    x[..., 3] = rng.integers(0, 2, (400, 2))
    real = np.ones((400, 2), dtype=bool)
    seconds = x * true
    y = seconds[..., :2].sum(axis=2).max(axis=1) + seconds[..., 2:].max(axis=1).sum(1)
    history, tail = [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]

    both = _fit_form(x, real, y, names, phase=[(1.0, history), (1.0, tail)])
    one = _fit_form(x, real, y, names, phase=(1.0, history))
    alone = _fit_form(x, real, y, names, phase=[(1.0, history)])

    assert both["coef"] == pytest.approx(true, rel=1e-6, abs=0)
    assert np.abs(both["residual"]).max() < 1e-9
    assert np.abs(one["residual"]).max() > 1e-2
    # A list of one phase is that phase.
    assert np.array_equal(alone["coef"], one["coef"])
    assert np.array_equal(alone["residual"], one["residual"])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two runs' steps, their records' directories and their samples."""
    steps = [_steps(seed) for seed in (0, 1)]
    directories = [tmp_path_factory.mktemp(f"run{k}") / "steps" for k in (0, 1)]
    paths = [_records(d, s) for d, s in zip(directories, steps)]
    return steps, directories, [label_records(p, DP)[0] for p in paths]


@pytest.fixture(scope="module")
def fitted(runs):
    steps, _, samples = runs
    return steps[0], samples[0], fit(samples[0], ON)[0]


def test_the_fit_adds_the_eager_vector_and_leaves_the_first_as_it_was(fitted):
    steps, samples, law = fitted
    law, plain = json.loads(json.dumps(law)), fit(samples, OPTIONS)[0]

    eager = law["prefill"].pop(EAGER_KEY)
    assert json.dumps(law) == json.dumps(plain)
    assert eager["coefficients"] == pytest.approx(EAGER, rel=1e-4, abs=0)
    assert list(eager["coefficients"]) == list(EAGER)
    assert eager["fit"]["samples"] == sum(i % 4 != 0 for i in range(len(steps)))
    assert eager["fit"]["dropped"] == 0
    assert eager["fit"]["mad"] < 1e-6


def test_the_law_prices_the_record_s_eager_steps_as_its_group_ran_them(fitted):
    steps, samples, law = fitted
    [run] = _runs(samples, DP).values()
    eager = {i for i in range(len(steps)) if i % 4}

    graded = run_accuracy(run, law, eager)["graded"]["prefill"]
    assert graded["steps"] == len(eager)
    assert max(abs(b["p10"]) + abs(b["p90"]) for b in graded["bands"].values()) < 1e-4
    # One vector on the largest sum prices the same steps apart from their labels.
    del (old := json.loads(json.dumps(law)))["prefill"][EAGER_KEY]
    was = run_accuracy(run, old, eager)["graded"]["prefill"]
    assert max(b["p90"] - b["p10"] for b in was["bands"].values()) > 0.02


#: Seconds a count of each column past `EAGER`'s that counts work of an eager step.
WORK = {
    "cached_seqs": 4e-4,
    "serial_moe_rows": 2.5e-6,
    "kda_seqs": 5e-4,
    "kda_saves": 2e-4,
    "kda_forks": 3e-4,
    "kda_moves": 1e-4,
    "kda_pad_blocks": 6e-5,
    "moe_imbalance": 4e-7,
    "uneven_rows": 6e-7,
}


def test_the_eager_vector_keeps_each_column_that_counts_work_of_an_eager_step(tmp_path):
    """Rows on a cached history or none, a KDA model's state work, gathers even
    and uneven, and a random half of the eager steps split for two-batch overlap;
    half the steps inside the buckets run eagerly too, an attention backend
    refusing them a graph."""
    planted = {f: c for f, c in (EAGER | WORK).items() if f != "history"}
    rng, steps, eager = np.random.default_rng(5), [], 0
    for i, (views, _) in enumerate(_steps(seed=4, idle=False)):
        split = i % 4 != 0 and bool(rng.integers(0, 2))
        fields = {
            "micro_batch_tokens": ((1, 1), (1, 1)) if split else None,
            "group_needs_eager": i % 8 == 0,
        }
        views = [
            dataclasses.replace(
                v,
                requests=tuple(
                    (
                        RequestShape(r.query_tokens, r.query_tokens, False)
                        if rng.random() < 0.3
                        else r
                    )
                    for r in v.requests
                ),
                recurrent_state=tuple(map(int, rng.integers(1, 5, 4))),
                **fields,
            )
            for v in views
        ]
        eager += i % 4 != 0 or fields["group_needs_eager"]
        steps.append((views, _group_step(views, planted)))
    samples = label_records(_records(tmp_path, steps), DP)[0]

    options = {"form": "cached_seqs", "kda": True}
    options |= dict.fromkeys(SPREAD_COLUMNS, SPREAD)
    law = fit(samples, {**ON, **options})[0]
    got = law["prefill"][EAGER_KEY]
    assert got["coefficients"] == pytest.approx(planted, rel=1e-4, abs=0)
    assert got["fit"]["samples"] == eager and got["fit"]["dropped"] == 0
    # What its group waits for on a peer, the phases price: no column of it.
    assert {"padding", "peer_small", "eager_dummy"}.isdisjoint(got["coefficients"])
    backend = StepLinearBackend(StepLinearLaw(json.loads(json.dumps(law))), DP)
    for views, seconds in steps[1:4]:
        terms = {rank: backend.price(v).terms for rank, v in enumerate(views)}
        waits = eager_waits(terms)
        group = max(sum(t.seconds for t in terms[r]) + waits[r] for r in terms)
        assert group == pytest.approx(seconds, rel=1e-4)


def test_records_stating_no_buckets_refuse_the_eager_vector(tmp_path):
    paths = _records(tmp_path, _steps(n=80), {"data_parallel_size": DP})
    options = {"form": "history", "dp": DP, "prefill_eager": True}
    with pytest.raises(ValueError, match="they state none"):
        fit(label_records(paths, DP)[0], options)


def _graph_steps(seed, n, eager=0):
    """`n` steps that replay a token graph, then `eager` run eagerly."""
    graph = [s for i, s in enumerate(_steps(seed, 4 * n)) if i % 4 == 0]
    return graph + [s for i, s in enumerate(_steps(seed + 1, 40)) if i % 4][:eager]


@pytest.mark.parametrize("eager", [0, 6])
def test_records_of_too_few_eager_steps_name_the_vector_unfitted(tmp_path, eager):
    samples = label_records(_records(tmp_path, _graph_steps(2, 120, eager)), DP)[0]
    law, report = fit(samples, ON)
    said = law["unfitted"].pop(EAGER_KIND)
    assert said == f"{eager} steps for {len(EAGER)} coefficients"
    assert EAGER_KIND not in report["vectors"]
    # The law is the one the switch off fits, whose first vector prices every step.
    assert json.dumps(law) == json.dumps(fit(samples, OPTIONS)[0])
    assert set(_priced(StepLinearBackend(StepLinearLaw(law), DP), _view())) == {
        f"prefill.{f}" for f in law["prefill"]["coefficients"]
    }


def _held(vector):
    return sum(b["steps"] for b in vector["held_out"]["bands"].values())


def test_held_out_errors_are_those_of_the_price_a_run_charges(runs):
    steps, _, samples = runs
    samples = [s for run in samples for s in run]
    law, report = fit(samples, ON)
    mark_held_out(law, report, samples, ON)
    prefill, eager = law["prefill"], law["prefill"][EAGER_KEY]
    warm = sum(map(len, law["warm_steps"]))

    # Each vector on its own steps: the planted eager law holds on every run left out.
    assert _held(eager) == sum(i % 4 != 0 for s in steps for i in range(len(s)))
    assert _held(prefill) + warm == sum(
        i % 4 == 0 for s in steps for i in range(len(s))
    )
    bands = eager["held_out"]["bands"].values()
    assert max(abs(b[p]) for b in bands for p in ("p10", "p50", "p90")) < 1e-4
    assert report["vectors"][EAGER_KIND]["samples"] == eager["fit"]["samples"]
    # So the rank each was priced as is priced validated.
    backend = StepLinearBackend(StepLinearLaw(json.loads(json.dumps(law))), DP)
    for views, _ in steps[1][1::4]:
        top = max(range(DP), key=lambda rank: _charged(views, rank))
        assert all(t.provenance.validated for t in backend.price(views[top]).terms)


def test_a_fold_with_no_eager_step_grades_none_and_stops_no_fit(runs, tmp_path):
    """Two runs, one of graph steps alone: the law fitted on that one holds no
    eager vector, so the other's eager steps have no held-out price."""
    alone = label_records(_records(tmp_path, _graph_steps(2, 120)), DP)[0]
    samples = runs[2][0] + alone
    law, report = fit(samples, ON)
    mark_held_out(law, report, samples, ON)
    prefill, warm = law["prefill"], sum(map(len, law["warm_steps"]))
    assert "held_out" not in prefill[EAGER_KEY]
    assert _held(prefill) + warm == 90 + 120
    bands = held_out(samples, ON)
    ungraded = [len(e) for band, e in bands.items() if band.endswith("(no vector)")]
    assert sum(ungraded) == 270


def test_the_figures_of_a_law_with_an_eager_vector_are_folded_with_one(runs, tmp_path):
    _, directories, samples = runs
    samples = [s for run in samples for s in run]
    law, report = fit(samples, ON)
    mark_held_out(law, report, samples, ON)
    # Each run is priced as it ran by the law fitted on the other.
    for kinds in law["figures"].values():
        assert abs(kinds["prefill"]["median"]) < 1e-4
    stated, file = law["figures"], tmp_path / "law.json"
    file.write_text(json.dumps({**law, "figures": {}}))
    records = [str(d / f"dp{r}.jsonl") for d in directories for r in range(DP)]
    main(["figures", *records, "--law", str(file)])
    assert json.loads(file.read_text())["figures"] == stated


# -- copy contention ----------------------------------------------------------

RATE = 7.9e-12
#: A fit's rates that are the planted one: `approx` alone passes any 1e-12 off.
RATED = {"load": pytest.approx(RATE, rel=1e-3, abs=0)}


def _loading(directory, steps, loads):
    """The records of `steps`, rank 0 loading `loads[i]` bytes from the Store as
    it runs step `i`; and its run's name to `directory`."""
    paths, log = _records(directory / "steps", steps), []
    lines = [json.loads(x) for x in paths[0].read_text().splitlines()]
    for i, bytes_ in loads.items():
        lines[i]["kv"] = [[1000 + i, "load", 0, 4096]]
        log.append(_profile(1000 + i, int(bytes_), 1.0))
    paths[0].write_text("".join(json.dumps(x) + "\n" for x in lines))
    (directory / "server.log").write_text("".join(log))
    samples = label_records(paths, DP)[0]
    return samples, {samples[0].provenance["run"]: directory}


def test_copy_contention_is_fitted_past_the_eager_vector_s_own_group_rule(
    fitted, tmp_path
):
    """Every fifth step's first rank loads from the Store as it runs; the law's
    price of the step, waits and all, is what the copies' seconds are added to."""
    law, loads = fitted[2], {}
    steps = _steps(seed=1, n=200)
    for i in range(1, 200, 5):
        views, seconds = steps[i]
        if i % 4 and not views[0].dp_dummy:
            loads[i] = 1e9 * (2 + i % 7)
            steps[i] = views, max(seconds, _charged(views, 0) + RATE * loads[i])
    samples, where = _loading(tmp_path, steps, loads)

    # Its graph steps' price is the first vector's, fitted on both kinds of step.
    only = [s for s in samples if s.step % 4]
    entry, _ = fit_copy_contention(only, [], OPTIONS, law, ("load",), where)
    assert entry["seconds_per_byte"] == RATED
    law = json.loads(json.dumps(law))
    law["prefill"][cc.LAW_KEY] = entry
    assert StepLinearLaw(law).copy_contention == entry["seconds_per_byte"]


def test_a_contention_record_s_own_dummies_bring_no_tail(tmp_path):
    """The law's records run no eager step beside a dummy forward, so its first
    vector has no `eager_dummy`; a record only the copy fit prices does, and a
    dummy forward there finishes no prompt all the same, as a run prices it."""
    own, where = _loading(tmp_path / "own", _steps(seed=0, idle=False), {})
    law = fit(own, ON)[0]
    assert "eager_dummy" not in law["prefill"]["coefficients"]
    steps, loads = [], {}
    for views, _ in (s for i, s in enumerate(_steps(seed=1)) if i % 4):
        # No real rank ends a prompt, so a dummy's would be the group's tail.
        ends = [
            v if v.dp_dummy else dataclasses.replace(v, produces_output=False)
            for v in views
        ]
        seconds = _group_step(ends)
        if ends[1].dp_dummy and len(steps) % 3 == 0:
            loads[len(steps)] = bytes_ = 1e9 * (2 + len(steps) % 7)
            seconds += RATE * bytes_
        steps.append((ends, seconds))
    extra, there = _loading(tmp_path / "extra", steps, loads)

    entry, _ = fit_copy_contention(own, extra, OPTIONS, law, ("load",), where | there)
    assert entry["seconds_per_byte"] == RATED


# -- the calibration planner --------------------------------------------------


def test_the_planner_reads_a_record_s_eager_groups_at_their_longest_phases(tmp_path):
    steps = _steps(seed=3, n=40)
    _records(tmp_path, steps)
    config = SimpleNamespace(deployment=SimpleNamespace(dp=DP))
    law = engine.Law(_law(), None, DP)
    got, _ = check.record_steps(tmp_path, None, config, law, segment="target")
    assert [s.device for s in got] == pytest.approx([seconds for _, seconds in steps])
    # The priced rank's own seconds are the group's, which its label is.
    assert [s.ranks[s.priced][2] for s in got] == [s.device for s in got]
    own = [max(sum(law.price(v)) for v in views) for views, _ in steps]
    assert max(s.device / o for s, o in zip(got, own)) > 1.05
