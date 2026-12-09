# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DP group's idle period and wake, fitted into the host laws and read from there.

`compass fit host` on a DP record states `cost.IDLE_GROUP_PERIOD`, the median of
a whole-group dummy step's forward entry to its rank's next pull, over the steps
from the record's first sample to its last, and `run.DP_WAKE`, the median of a
request frame's receipt to its rank's next step where the loop took it in an
idle pass. A run's recurrence takes the period from the host
laws, an offloading DP member its wake, and `compass run --check` names an
offloading member's host laws without a wake stale, made by the command that
fitted them."""

import json
import os

import pytest
from test_backend_step_labels import pulled
from test_dp_member_step_end import collectives  # noqa: F401  dp2's
from test_dp_park import LMCACHE_MP, _enter, dp2  # noqa: F401
from test_drive_run import stub
from test_drive_runfile import host_laws
from test_fit_host import host_laws_key
from test_fit_steps import (  # noqa: F401  its autouse source roots
    ENGINE,
    HOST,
    clients,
    fit,
    member,
    planted_roots,
    record,
)
from test_memory_readings import META_8B
from test_run_lacking import checked, lacked, served
from test_run_step_grid import deployment, publish, run_file

from atom.compass import run as compass_run
from atom.compass.backends.cost import IDLE_GROUP_PERIOD

#: A step past the record's first sample that every rank of it runs as a dummy.
DUMMY = 100


def _dp2(tmp_path):
    """`test_fit_host`'s DP pair record, steps 0 and `DUMMY` whole-group
    dummies, its ranks' pull stamps at a third and a half of each gap."""
    key = {**HOST, "engine": {**ENGINE, "data_parallel_size": 2}}
    a = record(tmp_path / "a", 19, key=key)
    steps = a / "steps"
    for suffix in (".key.json", ".engine.json"):
        (steps / f"dp1{suffix}").write_text((steps / f"dp0{suffix}").read_text())
    idle = {"is_dummy_run": True, "batch": [], "named": []}
    ranks = []
    for r, parts in enumerate((3, 2)):
        lines = [json.loads(x) for x in (steps / "dp0.jsonl").open()]
        for n in (0, DUMMY):
            lines[n] |= idle
        lines = [x | {"dp_rank": r} for x in lines]
        path = steps / f"dp{r}.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        ranks.append((lines, pulled(path, (parts,))))
    return a, key, ranks


def test_fit_host_states_a_dp_record_s_idle_period_and_wake(tmp_path):
    a, key, ranks = _dp2(tmp_path)
    (lines, pulls), (_, pulls1) = ranks
    # Rank 0 takes one frame received during step 60 at the pull after it,
    # and one received past step 70's pull in an idle pass before step 71.
    busy = lines[60]["t_enter_ns"] + 5
    idle = (pulls[70] + lines[71]["t_enter_ns"]) // 2
    frames = [(busy, pulls[60] + 5), (idle, idle + 3)]
    (a / "steps/dp0.handoff.jsonl").write_text(
        "".join(
            json.dumps({"t_recv_ns": r, "t_pull_ns": p, "t_in_get_ns": p + 1}) + "\n"
            for r, p in frames
        )
        + json.dumps({"t_out_put_ns": idle, "t_out_sent_ns": idle + 1, "rows": 1})
    )
    fit(tmp_path, "fit host", a, *clients(a))

    host = member(tmp_path / "store", host_laws_key(key, tmp_path), "params")
    report = member(tmp_path / "store", host_laws_key(key, tmp_path), "report")
    # Step 0, before the first sample, is no part of the period.
    periods = [p[DUMMY] - lines[DUMMY]["t_enter_ns"] for p in (pulls, pulls1)]
    assert host[IDLE_GROUP_PERIOD] == pytest.approx(sum(periods) / 2e9)
    assert report[IDLE_GROUP_PERIOD]["steps"] == 2
    assert host[compass_run.DP_WAKE] == pytest.approx(
        (lines[71]["t_enter_ns"] - idle) * 1e-9
    )
    assert report[compass_run.DP_WAKE]["wakes"] == 1


def test_a_dp_record_with_no_idle_step_or_wake_names_both_unfitted(tmp_path):
    a, key, _ = _dp2(tmp_path)
    for r in (0, 1):
        path = a / f"steps/dp{r}.jsonl"
        lines = [json.loads(x) for x in path.open()]
        lines[DUMMY]["is_dummy_run"] = r == 0  # one rank's dummy beside a forward
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    fit(tmp_path, "fit host", a, *clients(a))

    host = member(tmp_path / "store", host_laws_key(key, tmp_path), "params")
    report = member(tmp_path / "store", host_laws_key(key, tmp_path), "report")
    assert not {IDLE_GROUP_PERIOD, compass_run.DP_WAKE} & set(host)
    assert report["unfitted"][IDLE_GROUP_PERIOD].startswith("no step a whole DP")
    assert report["unfitted"][compass_run.DP_WAKE].startswith("no request frame")


def test_the_runner_s_recurrence_takes_the_period_its_host_laws_hold(
    tmp_path, monkeypatch
):
    r = deployment(tmp_path)
    publish(tmp_path, r)
    key = compass_run.host_key(r.config)
    a = record(tmp_path / "a", 19, key=key)
    fit(tmp_path, "fit host", a, *clients(a))
    host = member(tmp_path / "store", host_laws_key(key, tmp_path), "params")

    run_file(tmp_path, monkeypatch, host={**host, IDLE_GROUP_PERIOD: 0.0542})
    monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    compass_run._PublishedClock(
        compass_run.ENGINE, compass_run.channel_table(compass_run.spec()), None
    )
    compass_run.runner(r, META_8B)
    assert r.compass_host.idle_period == 0.0542


@pytest.mark.parametrize("wake", [0.002, None], ids=["held", "absent"])
def test_an_offloading_member_waits_the_wake_its_host_laws_hold(
    tmp_path, monkeypatch, dp2, wake  # noqa: F811
):
    waits = []
    monkeypatch.setattr(compass_run, "_wake_before_pull", waits.append)
    monkeypatch.setattr(compass_run, "connect", lambda *_: None)
    # `run.engine` names its clock file there, and a refused one left it named
    # (#4461): absent during the case, and unset again after it
    monkeypatch.setenv(compass_run.NOW_ENV, "")
    monkeypatch.delenv(compass_run.NOW_ENV)
    laws = {"laws": {"prefill": {"E": [1e-3, 0.0, 0.0]}}}
    host = laws if wake is None else {**laws, compass_run.DP_WAKE: wake}
    path = tmp_path / "with_host.json"
    path.write_text(json.dumps({**dp2, "host": host}))
    monkeypatch.setenv(compass_run.ENV, str(path))

    if wake is None:
        with pytest.raises(ValueError, match="hold no dp_wake_s"):
            _enter(1, LMCACHE_MP)
        # Nothing a later process starts, or a runner built here, reads it.
        assert compass_run.NOW_ENV not in os.environ
    else:
        _enter(1, LMCACHE_MP)
        assert waits == [wake]


def test_an_engine_refused_past_naming_its_clock_file_unsets_it(
    monkeypatch, dp2  # noqa: F811
):
    monkeypatch.setenv(compass_run.CLOCK_ENV, "nowhere")
    with pytest.raises(ValueError, match="no carrier is guessed"):
        _enter(1, {})
    assert compass_run.NOW_ENV not in os.environ


def test_check_names_an_offloading_member_s_wakeless_host_laws_stale_with_their_refit(
    tmp_path, monkeypatch, capsys
):
    r = deployment(tmp_path)
    r.config.parallel_config.data_parallel_size = 2
    r.config.kv_transfer_config = LMCACHE_MP
    served(monkeypatch, r.config)
    host = host_laws(tmp_path, r)

    flags = ["--step-stub", stub(tmp_path), "--host-laws", host.key.token()]
    assert checked(tmp_path, *flags) == 1

    out = capsys.readouterr().out
    assert "host laws: stale" in lacked(out)
    assert "hold no dp_wake_s" in out
    assert f"  made by: {host.provenance.produced_by}\n" in out
