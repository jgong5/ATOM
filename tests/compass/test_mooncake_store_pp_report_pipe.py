# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_PP_REPORT_PIPE=1`` (F120, #3720; with ``COMPASS_STORE_PP_REPORT=1``):
ATOM's KV-status poll is pipelined one deep (``AsyncIOProcManager.
call_func_with_aggregation`` returns the snapshot of the previous poll), so a
later stage's finished Store load reaches the head at the stage's SECOND poll
after the copy's end, and the head stage's own ranks' loads one call late.
Unset, nothing changes.
"""

from types import SimpleNamespace

import pytest

from atom.compass.kv import stage_stream


def test_pipe_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(stage_stream.PIPE_ENV, raising=False)
    assert not stage_stream.pipe_enabled()
    monkeypatch.setenv(stage_stream.PIPE_ENV, "1")
    assert stage_stream.pipe_enabled()


def test_pipe_is_refused_without_its_report(monkeypatch):
    monkeypatch.setenv(stage_stream.PIPE_ENV, "1")
    monkeypatch.delenv(stage_stream.REPORT_ENV, raising=False)
    monkeypatch.setenv(stage_stream.ENV, "1")
    with pytest.raises(ValueError, match="pipelines the report"):
        stage_stream.check_pipe()
    monkeypatch.setenv(stage_stream.REPORT_ENV, "1")
    monkeypatch.delenv(stage_stream.ENV, raising=False)
    with pytest.raises(ValueError, match="pipelines the report"):
        stage_stream.check_pipe()
    monkeypatch.setenv(stage_stream.ENV, "1")
    assert stage_stream.check_pipe() is True
    monkeypatch.delenv(stage_stream.PIPE_ENV, raising=False)
    monkeypatch.delenv(stage_stream.REPORT_ENV, raising=False)
    assert stage_stream.check_pipe() is False  # unset: nothing asked, nothing refused


def _path():
    p = stage_stream.ReportPath(2, 0.1)
    p.sent(0.9, True, None)
    p.forward(1, 0.95, 1.0)  # stage 1 polls at 1.0
    return p


def test_one_poll_is_p2_as_it_was():
    p = _path()
    for t_end, now in ((1.25, 1.302), (1.0, 1.5), (1.25, 1.3005)):
        assert p.report_at(1, t_end, now, polls=1) == p.report_at(1, t_end, now)
    with pytest.raises(ValueError, match="at a poll"):
        p.report_at(1, 1.25, 2.0, polls=0)


def test_an_idle_stage_reports_at_its_second_idle_pass():
    p = _path()
    # first pass 1.1 (100 ms after its poll at 1.0) starts the snapshot; the next, 1.2, returns it
    assert p.report_at(1, 1.05, 1.15, polls=2) is None  # 1.2 not reached
    assert p.report_at(1, 1.05, 1.202, polls=2) == pytest.approx(1.2)
    assert p.report_at(1, 1.05, 1.202) == pytest.approx(1.1)  # P2: the first


def test_a_load_ending_in_a_forward_reports_at_the_poll_after_its_return():
    p = _path()
    p.sent(1.1, True, None)
    p.forward(1, 1.2, 1.4)
    assert p.report_at(1, 1.3, 1.45, polls=2) is None  # the pass at 1.5 is not decided
    assert p.report_at(1, 1.3, 1.502, polls=2) == pytest.approx(1.5)
    p.sent(1.45, True, None)
    p.forward(1, 1.45, 1.47)  # a batch wakes it before the pass: its return polls
    assert p.report_at(1, 1.3, 1.6, polls=2) == pytest.approx(1.47)


def test_a_take_between_the_polls_is_the_second():
    p = _path()
    p.sent(1.15, False, 7)
    p.take(1, 1.15, 7)  # a metadata with no request polls at its take
    assert p.report_at(1, 1.05, 1.5, polls=2) == pytest.approx(1.15)


def test_a_batch_sent_unheard_keeps_the_second_poll_undecided():
    p = _path()
    p.sent(1.15, True, None)  # the head sent it; stage 1's note is not in
    assert p.report_at(1, 1.05, 1.5, polls=2) is None
    p.forward(1, 1.16, 1.3)
    assert p.report_at(1, 1.05, 1.5, polls=2) == pytest.approx(1.3)


def _shell(path, per_stage=1, pipe=True):
    from atom.compass.kv.mooncake_store import StoreShell

    now = {"t": 0.0}
    counts = {"pp_report_held": 0, "pp_report_forced": 0}
    if pipe:
        counts["pp_pipe_head_lagged"] = 0
    sh = SimpleNamespace(
        _rt=SimpleNamespace(read_clock=lambda: now["t"]),
        _per_stage=per_stage,
        _pp_path=path,
        _pp_end={},
        _pp_hold=[],
        _pp_polls=2 if pipe else 1,
        _pp_lag0={},
        counts=counts,
    )
    sh._pp_report = lambda outs: StoreShell._pp_report(sh, outs)
    sh._pp_head_lag = lambda outs: StoreShell._pp_head_lag(sh, outs)
    return sh, now


def _outs(*loaded):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    return [KVConnectorOutput(finished_loading=set(x)) for x in loaded]


def test_the_shell_holds_a_later_stages_load_until_its_second_poll():
    sh, now = _shell(_path())
    sh._pp_end[("r1", 1)] = 1.05
    now["t"] = 1.11
    assert sh._pp_report(_outs(set(), {"r1"}))[1].finished_loading == set()  # P2 would give it here
    now["t"] = 1.202
    assert sh._pp_report(_outs(set(), set()))[1].finished_loading == {"r1"}
    assert sh.counts["pp_report_held"] == 1 and sh._pp_hold == []


def test_the_head_stages_loads_come_one_call_late():
    sh, now = _shell(_path(), per_stage=2)
    outs = sh._pp_head_lag(_outs({"a"}, {"b"}, {"c"}))  # ranks 0, 1 = stage 0; rank 2 = stage 1
    assert [o.finished_loading for o in outs] == [set(), set(), {"c"}]
    outs = sh._pp_head_lag(_outs(set(), set(), set()))
    assert [o.finished_loading for o in outs] == [{"a"}, {"b"}, set()]
    assert sh.counts["pp_pipe_head_lagged"] == 2 and sh._pp_lag0 == {}


def _full_shell(pipe):
    """`StoreShell.process_completions` over 2 stages x 1 rank, no Store work."""
    from atom.compass.kv.mooncake_store import StoreShell
    from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    p = stage_stream.ReportPath(2, 0.1)
    p.sent(0.0, True, None)
    p.forward(1, 0.0, 0.01)
    sh, now = _shell(p, pipe=pipe)
    reports = [[], []]  # per rank, the sets get_finished gives next
    rank = lambda k: SimpleNamespace(
        get_finished=lambda: KVConnectorOutput(finished_loading=reports[k].pop(0) if reports[k] else set())
    )
    sh._ranks = [rank(0), rank(1)]
    sh._tp = KVOutputAggregator(world_size=2)
    sh._held = None
    sh._flush = sh._run_due = lambda: None
    sh._inner = SimpleNamespace(process_completions=lambda out: out)
    call = lambda: StoreShell.process_completions(sh, KVConnectorOutput()).finished_loading
    return sh, now, reports, call


def test_under_pipe_a_load_is_reported_at_the_call_its_last_stage_lands():
    sh, now, reports, call = _full_shell(pipe=True)
    sh._pp_end[("r", 1)] = 0.02  # stage 1: idle passes at 0.11 and 0.21
    reports[0].append({"r"})
    reports[1].append({"r"})
    now["t"] = 0.05
    assert call() == set()  # rank 0's load lagged a call; rank 1's held
    now["t"] = 0.15
    assert call() == set()  # rank 0's in; rank 1's first poll only
    now["t"] = 0.25
    assert call() == {"r"}  # rank 1's second poll: done at this call, not the next


def test_unset_the_report_stays_one_call_late_after_its_quorum():
    sh, now, reports, call = _full_shell(pipe=False)
    sh._pp_end[("r", 1)] = 0.02  # P2: stage 1 reports at its first idle pass, 0.11
    reports[0].append({"r"})
    reports[1].append({"r"})
    now["t"] = 0.05
    assert call() == set()
    now["t"] = 0.15
    assert call() == set()  # quorum here, reported at the next call
    now["t"] = 0.25
    assert call() == {"r"}
