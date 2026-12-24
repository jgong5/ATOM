# SPDX-License-Identifier: MIT
"""#734 cell B (P at DP2, a P/D producer): its two kinds of DP dummy step, priced in full where a run refused them.

- An idle-group dummy, every rank of the group stepping while sends and Store work pend, is priced at its device time
  (the step linear law's ``idle_group_s``) and its host refused, the producer's host entry holding no decode law.
  Where the host laws hold the period (``cost.IDLE_GROUP_PERIOD``) the step takes it in all, the rest of it its engine
  loop after the forward, and asks the host laws for nothing.
- A rank's dummy beside its peer's output prefill gets no draft from an ``output_prefill_kv`` draft law and was refused
  as a step that prices no draft, its target's own price thrown away. Under ``COMPASS_DP_DUMMY_NO_DRAFT=1`` it keeps that
  price (`cost.DP_DUMMY_NO_DRAFT`), and the group's device end, an all_reduce(MAX), then holds the real rank back exactly
  when the dummy's price exceeds the peer's. Its engine loop, ``E`` and ``E_out``, is labelled and fitted under
  ``COMPASS_FIT_DUMMY_LOOP=1`` (``E`` with the engine queue's column where ``COMPASS_FIT_HOST_QUEUE`` lists dummy.E).
Every switch unset, nothing changes.
"""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from test_dp_step_max import dp2, prefill, runner  # noqa: F401  the dp2 fixture
from test_dummy_host import _samples, planted  # noqa: F401  its autouse launch provider
from test_eager_dp_dummy import no_eager
from test_producer_output_prefill_draft import _producer_law
from test_speculative_step import _speculative
from test_step_linear_draft import _output

from compass.cost.cost import (
    DP_DUMMY_NO_DRAFT,
    DP_DUMMY_NO_DRAFT_ENV,
    IDLE_DP_GROUP,
    CostTerm,
    StepCost,
    dp_dummy_no_draft,
)
from compass.cost.provenance import Method, Provenance
from compass.engines.atom.runner.overrides import (
    HOST_SEGMENTS,
    OUT_SEGMENT,
    HostDeviceRecurrence,
)
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step import step_labels
from compass.pricing.step.step_linear_fit import DUMMY, HOST_QUEUE_ENV, fit_host
from compass.pricing.step.step_stub import StepStubBackend

DEVICE, PERIOD = 0.0045, 0.00542
#: A producer's host entry: output prefills and middle chunks, no decode law (cell B's P).
PRODUCER = {
    "prefill": {s: [1e-4, 0.0, 0.0] for s in (*HOST_SEGMENTS, OUT_SEGMENT)},
    "middle": {s: [1e-4, 0.0, 0.0] for s in ("E", "W_pre", "W_launch", OUT_SEGMENT)},
}
NO_DECODE = "cost:host: no law for decode.E, decode.W_pre, decode.W_launch, decode.W_post, decode.E_out"


def _idle_batch(period=None):
    b = SimpleNamespace(
        total_seqs_num_prefill=0,
        total_tokens_num=1,
        total_seqs_num=1,
        produces_output=lambda: True,
    )
    if period is not None:
        b.compass_idle_period = period
    return b


# ---- K1: the idle-group dummy's period ----


def test_an_idle_step_with_a_period_asks_no_law_and_takes_the_period_in_all():
    host = HostDeviceRecurrence(PRODUCER, (), lambda: 0.0, defer=False)
    exit_ = host.charge(_idle_batch(PERIOD), DEVICE, 0.0)
    # Its forward returns at its device end; its loop, the rest, follows as E_out.
    assert exit_ == pytest.approx(DEVICE)
    assert host.out_s == pytest.approx(PERIOD - DEVICE)
    assert host.segments[OUT_SEGMENT] == pytest.approx(PERIOD - DEVICE)
    assert all(v == 0.0 for k, v in host.segments.items() if k != OUT_SEGMENT)
    assert exit_ + host.out_s == pytest.approx(PERIOD)


def test_without_an_out_segment_the_loop_runs_before_the_exit():
    laws = {"prefill": {s: [1e-4, 0.0, 0.0] for s in HOST_SEGMENTS}}
    host = HostDeviceRecurrence(laws, (), lambda: 0.0, defer=False)
    assert host.charge(_idle_batch(PERIOD), DEVICE, 0.0) == pytest.approx(PERIOD)
    assert host.out_s is None and host.segments["W_post"] == pytest.approx(
        PERIOD - DEVICE
    )


def test_unset_the_idle_step_is_refused_as_before_and_a_short_period_raises():
    from compass.cost.resolver import CostRefused

    host = HostDeviceRecurrence(PRODUCER, (), lambda: 0.0, defer=False)
    with pytest.raises(CostRefused, match="no law for decode.E"):
        host.charge(_idle_batch(), DEVICE, 0.0)
    with pytest.raises(ValueError, match="shorter than its device time"):
        host.charge(_idle_batch(DEVICE / 2), DEVICE, 0.0)


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
@pytest.mark.parametrize("period", [None, PERIOD], ids=["unset", "set"])
def test_a_producer_s_idle_group_steps_at_the_period_its_host_laws_hold(
    monkeypatch, dp2, period, graphs  # noqa: F811
):
    ranks = [runner(no_eager(2, DEVICE), dp_size=2, dp_rank=r) for r in range(2)]
    for r in ranks:
        if graphs:  # a graph rung the law holds no vector for; else the eager runner's
            r.enforce_eager = False
            r.capture_sizes_np = np.array([1, 2, 4], dtype=np.int32)
        r.compass_host = HostDeviceRecurrence(
            PRODUCER, (), lambda: 0.0, defer=False, idle_period=period
        )

    replies = dp2(ranks[0].dummy_execution, ranks[1].dummy_execution)

    assert [r.predicted_s for r in replies] == pytest.approx([DEVICE, DEVICE])
    if period is None:
        assert [r.refused_commands() for r in ranks] == [(NO_DECODE,), (NO_DECODE,)]
        assert [r.out_s for r in replies] == [0.0, 0.0]
    else:
        assert [r.refused_commands() for r in ranks] == [(), ()]
        assert [r.out_s for r in replies] == pytest.approx([PERIOD - DEVICE] * 2)


def test_the_period_is_only_an_idle_group_dummy_s(monkeypatch):
    """A step priced otherwise, an output prefill here, is charged by its laws as before beside a period."""
    monkeypatch.setattr("torch.distributed.all_reduce", None)
    r = runner(StepStubBackend())
    r.compass_host = HostDeviceRecurrence(
        PRODUCER, (), lambda: 0.0, defer=False, idle_period=PERIOD
    )
    batch = prefill(8)
    on = r.forward(batch)
    assert getattr(batch, "compass_idle_period", "unset") is None
    r2 = runner(StepStubBackend())
    r2.compass_host = HostDeviceRecurrence(PRODUCER, (), lambda: 0.0, defer=False)
    off = r2.forward(prefill(8))
    assert (on.predicted_s, on.out_s) == (off.predicted_s, off.out_s)
    assert IDLE_DP_GROUP  # the treatment the period keys on


def _roofline_idle_step(dp2, drafted, idle_group):  # noqa: F811
    """Each rank's refusals, predicted seconds and out seconds after a P/D
    producer's DP2 group, priced by the step roofline alone, the drafter's
    modules with it where `drafted`, steps one dummy on both ranks."""
    from test_backend_step_roofline_v4 import machine
    from test_backend_step_roofline_v41 import DRAFTER, TARGET

    from compass.pricing.roofline.step_roofline import StepRooflineBackend

    modules = [TARGET, *DRAFTER] if drafted else [TARGET]
    backend = StepRooflineBackend(machine(1e18), modules, idle_group=idle_group)
    ranks = [runner(backend, dp_size=2, dp_rank=r) for r in range(2)]
    for r in ranks:
        if drafted:
            _speculative(r)
        r.enforce_eager = False
        r.capture_sizes_np = np.array([1, 2, 4], dtype=np.int32)
        r.compass_host = HostDeviceRecurrence(
            PRODUCER, (), lambda: 0.0, defer=False, idle_period=PERIOD
        )
    replies = dp2(ranks[0].dummy_execution, ranks[1].dummy_execution)
    return (
        [r.refused_commands() for r in ranks],
        [x.predicted_s for x in replies],
        [x.out_s for x in replies],
    )


@pytest.mark.parametrize("drafted", [False, True], ids=["target", "drafter"])
def test_alone_on_a_producer_the_roofline_s_idle_group_steps_take_the_period(
    dp2, drafted  # noqa: F811
):
    """With the step roofline the run's one backend (#2661) on a producer
    (`idle_group`), its whole-group idle dummies take the period, as under a
    law, a drafter's work none of it; untagged, the producer's host laws
    refused each (#4501)."""
    untagged = _roofline_idle_step(dp2, drafted, None)
    tagged = _roofline_idle_step(dp2, drafted, 2)
    refused, device_s, _ = _roofline_idle_step(dp2, False, None)

    assert refused == untagged[0] == [(NO_DECODE,), (NO_DECODE,)]
    assert tagged[0] == [(), ()]
    # Tagged, the target's device time alone, then the loop fills the period.
    assert 0 < device_s[0] < PERIOD
    assert tagged[1] == pytest.approx(device_s)
    assert tagged[2] == pytest.approx([PERIOD - device_s[0]] * 2)
    # Untagged, the roofline prices the drafter's work beside the target's.
    assert (untagged[1][0] > device_s[0]) is drafted


# ---- K2: the dummy beside an output prefill ----


def test_the_no_draft_switch_is_0_or_1(monkeypatch):
    monkeypatch.delenv(DP_DUMMY_NO_DRAFT_ENV, raising=False)
    assert not dp_dummy_no_draft()
    monkeypatch.setenv(DP_DUMMY_NO_DRAFT_ENV, "1")
    assert dp_dummy_no_draft()
    monkeypatch.setenv(DP_DUMMY_NO_DRAFT_ENV, "yes")
    with pytest.raises(ValueError, match="not 0 or 1"):
        dp_dummy_no_draft()


def test_a_dummy_beside_an_output_prefill_names_no_draft_only_under_the_switch(
    tmp_path, monkeypatch
):
    backend = StepLinearBackend(StepLinearLaw(_producer_law(tmp_path)))
    dummy = dataclasses.replace(_output([(1, 1, False)]), dp_dummy=True)
    monkeypatch.delenv(DP_DUMMY_NO_DRAFT_ENV, raising=False)
    off = backend.price(dummy)
    assert off.draft_terms == () and DP_DUMMY_NO_DRAFT not in off.treatments
    assert not any(
        t.name.startswith("draft.") for t in off.terms
    )  # a dummy runs no draft-KV pass
    monkeypatch.setenv(DP_DUMMY_NO_DRAFT_ENV, "1")
    on = backend.price(dummy)
    assert DP_DUMMY_NO_DRAFT in on.treatments
    assert (
        on.rows() == off.rows() and on.seconds == off.seconds > 0
    )  # the target law's own price
    # The rank's own output prefill, and a dummy at a middle chunk, are as before.
    own = backend.price(_output([(8, 8, False)]))
    assert DP_DUMMY_NO_DRAFT not in own.treatments
    middle = dataclasses.replace(dummy, produces_output=False)
    assert DP_DUMMY_NO_DRAFT not in backend.price(middle).treatments


class _Group(StepStubBackend):
    """The real rank's output prefill at `own_s`, with a draft term (0 s), and its peer's dummy at `dummy_s`, with none,
    as an output_prefill_kv draft law prices them (named `DP_DUMMY_NO_DRAFT` under the switch).
    """

    def __init__(self, own_s, dummy_s):
        super().__init__()
        self.own_s, self.dummy_s = own_s, dummy_s

    def price(self, view):
        said = Provenance(
            Method.DECLARED, "stated", "test", note="planted: no successor"
        )
        if view.dp_dummy:
            named = (DP_DUMMY_NO_DRAFT,) if dp_dummy_no_draft() else ()
            return StepCost(
                [CostTerm("prefill.eager_dummy", self.dummy_s, said)], named
            )
        drafts = [CostTerm("draft.prefill.step", 0.0, said)]
        return StepCost([CostTerm("prefill.step", self.own_s, said)], (), drafts)


LOOP = {s: [0.0, 0.0, 0.0] for s in (*HOST_SEGMENTS, OUT_SEGMENT)}


@pytest.mark.parametrize(
    "switch, own_s, dummy_s, expect",
    [
        (None, 0.1414, 0.1481, 0.1414),  # refused: the dummy's 148 ms thrown away
        (
            "1",
            0.1414,
            0.1481,
            0.1481,
        ),  # priced above its peer: the real rank waits 6.7 ms on it
        ("1", 0.1481, 0.1414, 0.1481),  # priced below: no wait
        ("1", 0.1414, 0.1414, 0.1414),  # equal: no wait
    ],
)
def test_a_priced_dummy_holds_its_peer_back_exactly_when_it_costs_more(
    monkeypatch, dp2, switch, own_s, dummy_s, expect  # noqa: F811
):
    if switch is None:
        monkeypatch.delenv(DP_DUMMY_NO_DRAFT_ENV, raising=False)
    else:
        monkeypatch.setenv(DP_DUMMY_NO_DRAFT_ENV, switch)
    laws = {"prefill": LOOP, "middle": LOOP, DUMMY: LOOP}
    ranks = [
        _speculative(runner(_Group(own_s, dummy_s), dp_size=2, dp_rank=r))
        for r in range(2)
    ]
    for r in ranks:
        r.compass_host = HostDeviceRecurrence(laws, (), lambda: 0.0, defer=False)

    real, dummy = dp2(lambda: ranks[0].forward(prefill(40)), ranks[1].dummy_execution)

    assert real.predicted_s == pytest.approx(expect)
    assert dummy.predicted_s == pytest.approx(
        0.0
    )  # a dummy reads no token: it leaves at its launch
    refused = ("cost:_Group: prices no draft",) if switch is None else ()
    assert [r.refused_commands() for r in ranks] == [(), refused]


# ---- K2: the dummy's engine loop, labelled and fitted ----


def _line(step, dummy, enter, pull=None, prefill_row=True):
    s = {
        "step": step,
        "dp_rank": 1,
        "is_dummy_run": dummy,
        "batch": [] if dummy else [[step, 8, 8]],
        "rows": [[1, 1, not prefill_row]] if dummy else [[8, 8, False]],
        "produces_output": True,
        "t_enter_ns": enter,
        "t_gate_ns": [enter + 10, enter + 20],
        "t_launch_ns": [enter + 100, enter + 200],
        "t_exit_ns": enter + 300,
        "moe_rows": 9,
    }
    if pull is not None:
        s["t_pull_ns"] = pull
    return s


def test_the_group_is_busy_where_some_forward_s_gap_is():
    zero = [
        {"step": 0, "is_dummy_run": False, "batch": [[1, 8, 8]]},
        {"step": 1, "is_dummy_run": False, "batch": [[1, 8, 8]]},
        {"step": 2, "is_dummy_run": False, "batch": [[2, 8, 8]]},
    ]
    one = [
        {"step": 0, "is_dummy_run": True, "batch": []},
        {"step": 1, "is_dummy_run": True, "batch": []},
        {"step": 2, "is_dummy_run": True, "batch": []},
    ]
    # Request 1 spans steps 0-1: the gap before line 1 is busy; request 2 starts at line 2: idle.
    assert step_labels.group_busy([zero, one]) == [False, True, False]
    assert step_labels.group_busy([one, one]) == [False, False, False]


def test_a_dummy_s_loop_is_labelled_under_the_switch_and_only_then(monkeypatch):
    lines = [
        _line(0, False, 0, pull=400),
        _line(1, True, 1000, pull=1350),
        _line(2, True, 2000, pull=2380),
    ]
    starts = [450, 1400, 2400]  # the latest pull over the ranks after each line
    off = step_labels._dummy_hosts(lines, {1: 8, 2: 8}, frozenset())
    assert all(set(h) <= set(step_labels.DUMMY_SEGMENTS) for _, _, h, _ in off)
    on = step_labels._dummy_hosts(
        lines, {1: 8, 2: 8}, frozenset(), None, starts, [False, True, False]
    )
    (s1, _, h1, _), (s2, _, h2, _) = on
    assert (s1, s2) == (1, 2)
    assert h1["E"] == pytest.approx((1000 - 450) * 1e-9) and h1[
        "E_out"
    ] == pytest.approx((1350 - 1300) * 1e-9)
    assert "E" not in h2 and h2["E_out"] == pytest.approx(
        (2380 - 2300) * 1e-9
    )  # its group's gap idle: no E
    for (_, _, a, _), (_, _, b, _) in zip(off, on):
        assert {k: v for k, v in b.items() if k in step_labels.DUMMY_SEGMENTS} == a
    monkeypatch.setenv(step_labels.DUMMY_LOOP_ENV, "2")
    with pytest.raises(ValueError, match="not 0 or 1"):
        step_labels.dummy_loop_on()


def _loop_samples(rng, dummies=80):
    """`test_dummy_host`'s planted samples, each dummy's loop labelled: E 0.2 ms plus 1 ms a queued request up to 4,
    E_out 0.25 ms; the engine queue by step."""
    samples = _samples(rng, dummies)
    queue = {s.step: int(rng.integers(0, 4)) for s in samples}
    rows = []
    for step, view, host, launch in samples[0].dummy_host:
        q = queue.setdefault(step, int(rng.integers(0, 9)))
        loop = {
            "E": (2e-4 + 1e-3 * min(q, 4)) * rng.uniform(0.99, 1.01),
            "E_out": 2.5e-4 * rng.uniform(0.99, 1.01),
        }
        rows.append((step, view, {**host, **loop}, launch))
    samples = [dataclasses.replace(s, dummy_host=tuple(rows)) for s in samples]
    return samples, {"a": queue}


def test_the_dummy_loop_is_fitted_under_the_switch_with_the_queue_column_it_is_given(
    monkeypatch,
):
    samples, queue = _loop_samples(np.random.default_rng(734))
    monkeypatch.delenv(step_labels.DUMMY_LOOP_ENV, raising=False)
    monkeypatch.delenv(HOST_QUEUE_ENV, raising=False)
    off, _ = fit_host(samples)
    assert {"E", "E_out"}.isdisjoint(
        off["laws"][DUMMY]
    )  # labels held, none fitted: as before
    monkeypatch.setenv(step_labels.DUMMY_LOOP_ENV, "1")
    monkeypatch.setenv(HOST_QUEUE_ENV, "4:dummy.E")
    host, report = fit_host(samples, queue=queue)
    law, columns = host["laws"][DUMMY], host["columns"][DUMMY]
    assert law["E"] == pytest.approx([2e-4, 0, 0], abs=2e-5)
    assert columns["E"] == pytest.approx({"queue_sat4": 1e-3}, rel=0.02)
    assert (
        law["E_out"] == pytest.approx([2.5e-4, 0, 0], rel=0.02)
        and "E_out" not in columns
    )
    assert report[f"{DUMMY}.E"]["queue"] == {"column": "queue_sat4", "Q0": 4}
    for segment in step_labels.DUMMY_SEGMENTS:  # the W_* fits are as before
        assert law[segment] == off["laws"][DUMMY][segment]
    monkeypatch.setenv(HOST_QUEUE_ENV, "4:dummy.W_pre")
    with pytest.raises(ValueError, match="takes a queue column"):
        fit_host(samples, queue=queue)
    monkeypatch.setenv(step_labels.DUMMY_LOOP_ENV, "0")
    monkeypatch.setenv(HOST_QUEUE_ENV, "4:dummy.E")
    with pytest.raises(ValueError, match="takes a queue column"):
        fit_host(samples, queue=queue)
