# SPDX-License-Identifier: MIT
"""A KV offload shell aggregates its ranks' reports only on a call that brings
one: `StoreShell` (also under its PP report and head lag), `OffloadShell` and
`LMCacheMPShell`.

Each shell is driven through scripted calls with and without rank reports,
beside a reference twin whose reports never read as empty, so it aggregates on
every call. Both hand ATOM's scheduler half the same answers and say the same
about pending work; the shell aggregates only on calls whose reports hold
something once the Store's PP report and head lag have run, and every rank's
`get_finished` still runs on every call.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from compass.engines.atom.kv import stage_stream
from compass.engines.atom.kv.lmcache_mp import LMCacheMPShell
from compass.engines.atom.kv.lmcache_offload import OffloadShell
from compass.engines.atom.kv.mooncake_store import StoreShell


class _NeverEmpty(KVConnectorOutput):
    """A rank's report the reference aggregates even when it holds nothing."""

    def is_empty(self) -> bool:
        return False


class _Counted(KVOutputAggregator):
    calls = 0

    def aggregate(self, worker_outputs):
        self.calls += 1
        return super().aggregate(worker_outputs)


class _Rank:
    """Hands out its scripted reports, one per `get_finished`."""

    def __init__(self, reports: list, kind: type) -> None:
        self._reports, self._kind, self.calls = iter(reports), kind, 0

    def get_finished(self) -> KVConnectorOutput:
        self.calls += 1
        return self._kind(
            **{name: set(ids) for name, ids in next(self._reports).items()}
        )


def _shell(cls, ranks: list, clock: SimpleNamespace, pp: str | None = None):
    """`cls` over `ranks` with its copies, replies and ATOM's half stood in;
    with `pp` (``report`` or ``pipe``) the Store's PP report on two stages."""
    shell = object.__new__(cls)
    inner = SimpleNamespace(
        process_completions=lambda out: out, has_pending_work=lambda: False
    )
    vars(shell).update(
        _inner=inner,
        _ranks=ranks,
        _tp=_Counted(len(ranks)),
        _held=None,
        _lanes=[],
        _futures={},
        _offered=[],
        _stage=None,
        _pp_path=None,
        _rt=SimpleNamespace(now=0.0),
    )
    for step in ("_flush", "_run_due", "_take", "_take_fabric"):
        setattr(shell, step, lambda: None)
    if pp is not None:
        path = stage_stream.ReportPath(2, 0.1)
        path.sent(0.9, True, None)
        path.forward(1, 0.95, 1.0)  # stage 1 polls at 1.0, then every 0.1 s idle
        vars(shell).update(
            _pp_path=path,
            _per_stage=1,
            _pp_end={("held", 1): 1.25},
            _pp_hold=[],
            _pp_lag0={},
            _pp_polls=2 if pp == "pipe" else 1,
            _rt=SimpleNamespace(read_clock=lambda: clock.t),
            counts={
                "pp_report_held": 0,
                "pp_report_forced": 0,
                "pp_pipe_head_lagged": 0,
            },
        )
    return shell


# Per call: the clock, each of two ranks' report, and what the shell hands ATOM's half.
PLAIN = [
    (0.0, [{"finished_saving": {"s"}}, {}], set()),
    (0.1, [{}, {}], set()),
    (0.2, [{"finished_loading": {"l"}}, {"finished_saving": {"s"}}], set()),
    (0.3, [{}, {}], {"s"}),  # the previous answer still goes out
    (0.4, [{}, {"finished_loading": {"l"}}], set()),
    (0.5, [{}, {}], {"l"}),
    (0.6, [{}, {}], set()),
]
# Stage 1's load of "held" ends at 1.25; its idle pass reports it at 1.3, which the head knows at 1.302.
PP_REPORT = [
    (1.3, [{"finished_loading": {"held"}}, {"finished_loading": {"held"}}], set()),
    (1.302, [{}, {}], set()),  # only `_pp_report`'s release reports
    (1.4, [{}, {}], {"held"}),
    (1.5, [{}, {}], set()),
]
# The head stage's load reaches the report one call late; the pipe hands it out on the call that completes it.
PP_PIPE = [
    (1.3, [{"finished_loading": {"lag"}}, {"finished_loading": {"lag"}}], set()),
    (1.4, [{}, {}], {"lag"}),  # only `_pp_head_lag`'s release reports
    (1.5, [{}, {}], set()),
]


@pytest.mark.parametrize(
    "cls, pp, script, reporting",
    [
        (StoreShell, None, PLAIN, [0, 2, 4]),
        (StoreShell, "report", PP_REPORT, [0, 1]),
        (StoreShell, "pipe", PP_PIPE, [0, 1]),
        (OffloadShell, None, PLAIN, [0, 2, 4]),
        (LMCacheMPShell, None, PLAIN, [0, 2, 4]),
    ],
    ids=["store", "store-pp-report", "store-pp-pipe", "offload", "lmcache-mp"],
)
def test_a_shell_aggregates_only_the_calls_that_bring_a_report_and_answers_as_one_that_always_does(
    cls, pp, script, reporting
):
    clock = SimpleNamespace(t=0.0)
    shells = []
    for kind in (KVConnectorOutput, _NeverEmpty):
        ranks = [
            _Rank([reports[k] for _, reports, _ in script], kind) for k in range(2)
        ]
        shells.append(_shell(cls, ranks, clock, pp))
    shell, reference = shells
    aggregated = []
    for call, (t, _, want) in enumerate(script):
        clock.t, before = t, shell._tp.calls
        out = shell.process_completions(KVConnectorOutput())
        if shell._tp.calls > before:
            aggregated.append(call)
        assert out == reference.process_completions(KVConnectorOutput())
        assert out.finished_saving | out.finished_loading == want
        assert shell.has_pending_work() == reference.has_pending_work()
    assert aggregated == reporting
    assert reference._tp.calls == len(script)
    assert [rank.calls for rank in shell._ranks] == [len(script)] * 2
