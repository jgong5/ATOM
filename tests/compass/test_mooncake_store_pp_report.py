# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_PP_REPORT=1`` (item 36, #3720; `stage_stream.ReportPath`): a
later stage's finished Store load reaches the head as ATOM's downstream loop
reports it: at the return of the forward it ends in, else at the stage's next
idle pass (100 ms after its last poll) or the wake before it. Unset, nothing
changes.
"""

import json
from types import SimpleNamespace

import pytest

from atom.compass.kv import stage_stream


# -- COMPASS_STORE_PP_REPORT ----------------------------------------------------------


def test_report_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(stage_stream.REPORT_ENV, raising=False)
    assert not stage_stream.report_enabled()
    monkeypatch.setenv(stage_stream.REPORT_ENV, "1")
    assert stage_stream.report_enabled()


def test_idle_wait_follows_atoms_metadata_poll():
    plain = {"kv_connector": "multi", "connectors": [{"kv_role": "kv_producer", "kv_connector": "mooncake"}]}
    chunked = {"kv_connector": "mooncake", "kv_role": "kv_producer", "enable_chunked_transfer": True}
    consumer = {"kv_connector": "mooncake", "kv_role": "kv_consumer", "enable_chunked_transfer": True}
    assert stage_stream.idle_poll_s(plain) == 0.1
    assert stage_stream.idle_poll_s(json.dumps(plain)) == 0.1
    assert stage_stream.idle_poll_s(chunked) == 0.001
    assert stage_stream.idle_poll_s(consumer) == 0.1
    assert stage_stream.idle_poll_s(None) == 0.1


def _path():
    p = stage_stream.ReportPath(2, 0.1)
    p.sent(0.9, True, None)
    p.forward(1, 0.95, 1.0)  # stage 1 polls at 1.0
    return p


def test_a_load_ending_in_a_forward_reports_at_its_return():
    p = _path()
    p.sent(1.1, True, None)
    p.forward(1, 1.2, 1.4)
    assert p.report_at(1, 1.3, 2.0) == 1.4


def test_a_load_ending_while_idle_reports_at_the_next_idle_pass():
    p = _path()
    assert p.report_at(1, 1.25, 1.3005) is None  # the pass's word is not in yet
    assert p.report_at(1, 1.25, 1.302) == pytest.approx(1.3)
    assert p.report_at(1, 1.0, 1.5) == 1.0  # it ended as the stage polled


def test_a_wake_before_the_idle_pass_reports_at_its_forward_return():
    p = _path()
    p.sent(1.26, True, None)
    assert p.report_at(1, 1.25, 1.5) is None  # a batch sent before the pass, unheard
    p.forward(1, 1.27, 1.6)
    assert p.report_at(1, 1.25, 1.7) == 1.6


def test_a_later_wake_leaves_the_idle_pass():
    p = _path()
    p.sent(1.5, True, None)
    p.forward(1, 1.5, 1.7)
    assert p.report_at(1, 1.25, 1.8) == pytest.approx(1.3)


def test_a_metadata_with_no_request_reports_at_its_take():
    p = _path()
    p.sent(1.26, False, 7)
    assert p.report_at(1, 1.25, 1.5) is None  # untaken
    p.take(1, 1.27, 7)
    assert p.report_at(1, 1.25, 1.5) == pytest.approx(1.27)
    p.take(1, 1.28, 8)  # a forward batch's metadata: its forward polls, not its take
    assert p.report_at(1, 1.275, 1.5) == pytest.approx(1.37)


def _shell(path, per_stage=1):
    from atom.compass.kv.mooncake_store import StoreShell

    now = {"t": 0.0}
    sh = SimpleNamespace(
        _rt=SimpleNamespace(read_clock=lambda: now["t"]),
        _per_stage=per_stage,
        _pp_path=path,
        _pp_end={},
        _pp_hold=[],
        counts={"pp_report_held": 0, "pp_report_forced": 0},
    )
    return sh, now, lambda outs: StoreShell._pp_report(sh, outs)


def _outs(*loaded):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    return [KVConnectorOutput(finished_loading=set(x)) for x in loaded]


def test_the_shell_holds_a_later_stages_load_until_its_report():
    p = _path()
    sh, now, report = _shell(p)
    sh._pp_end[("r1", 1)] = 1.25
    now["t"] = 1.26
    outs = report(_outs({"r1"}, {"r1"}))
    assert outs[0].finished_loading == {"r1"} and outs[1].finished_loading == set()
    assert sh.counts["pp_report_held"] == 1 and len(sh._pp_hold) == 1
    now["t"] = 1.31
    outs = report(_outs(set(), set()))
    assert outs[1].finished_loading == {"r1"} and sh._pp_hold == []


def test_the_shell_passes_a_load_it_did_not_price():
    sh, now, report = _shell(_path())
    now["t"] = 5.0
    outs = report(_outs({"r2"}, {"r2"}))
    assert outs[1].finished_loading == {"r2"} and sh.counts["pp_report_held"] == 0


def test_a_report_the_stage_never_gives_is_released_and_counted():
    p = _path()
    p.sent(1.26, True, None)  # never heard of
    sh, now, report = _shell(p)
    sh._pp_end[("r3", 1)] = 1.25
    now["t"] = 2.0
    assert report(_outs(set(), {"r3"}))[1].finished_loading == set()
    now["t"] = 1.25 + stage_stream.REPORT_GIVEUP_S + 1
    assert report(_outs(set(), set()))[1].finished_loading == {"r3"}
    assert sh.counts["pp_report_forced"] == 1
