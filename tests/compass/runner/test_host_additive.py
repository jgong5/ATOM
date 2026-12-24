# SPDX-License-Identifier: MIT
"""`compass run --host-additive`, the run file's ``host_additive``: a forward's
device starts no earlier than its launch's end and its exit waits for its
device end, so it charges its host segments plus its device time, where the
default recurrence overlaps them. A pipeline stage refuses the key, and the
graders refuse a run made under it.

The installed runner is `test_run_step_grid`'s deployment, each decode priced
from that file's step grid, with host laws published as `test_drive_runfile_measured`
publishes them, or a step stub on a pipeline stage; its run file is built
from the command's flags.
"""

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_backend_step_grid import B37, decode
from test_drive_runfile import build
from test_drive_runfile_measured import published
from test_memory_readings import META_8B
from test_run_step_grid import PLATFORM, deployment, host_laws_key, publish

from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.records import ARRIVALS
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner.overrides import (
    HOST_SEGMENTS,
    MTP_COPY,
    MTP_SEGMENT,
    HostDeviceRecurrence,
)
from compass.pricing.step.step_stub import Coefficients
from compass.tools.validate import runs

#: A decode's host segments, seconds a forward: launching outlasts a device
#: run of `UNIT`, so a device started at the launch's start ends before it.
DECODE = {"E": 2.0**-12, "W_pre": 2.0**-11, "W_launch": 2.0**-10, "W_post": 2.0**-12}
HOST = sum(DECODE.values())
#: `test_run_step_grid`'s price of a decode of `B37`.
PRICE = 8897.5e-6
UNIT = 2.0**-11


def _priced(tmp_path, r) -> tuple:
    """The flags naming `r`'s step grid and host laws pricing a decode's
    segments at `DECODE`, both published in the store."""
    key = compass_run.host_key(r.config) | keyed_platform(Kind.HOST_LAWS, PLATFORM)
    laws = {"decode": {s: [v, 0.0, 0.0] for s, v in DECODE.items()}}
    host = published(
        tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), {"key": key, "laws": laws}
    )
    grid = publish(tmp_path, r).key.token()
    return "--step-grid", grid, "--host-laws", host.key.token()


def _stub(tmp_path) -> tuple:
    """The flags naming a step stub, its file written."""
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    return "--step-stub", str(stub)


def _install(tmp_path, monkeypatch, r, *flags, **keys):
    """`r` installed from the run file `flags` build, with `keys` added; its
    engine's clock."""
    run = build(tmp_path, *flags) | keys
    (tmp_path / "run_file.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run_file.json"))
    monkeypatch.setenv(compass_run.NOW_ENV, str(tmp_path / "now.bin"))
    table = compass_run.channel_table(compass_run.spec())
    engine = compass_run._PublishedClock(compass_run.ENGINE, table, None)
    compass_run.runner(r, META_8B)
    return engine


@pytest.mark.parametrize(
    "flags, charges",
    [
        # Overlapped: the first decode leaves at its host's end, the second at
        # the first's device end, its launch run beside that device, and the
        # third at the second's.
        ((), [HOST, PRICE - DECODE["W_launch"], PRICE]),
        (("--host-additive",), [HOST + PRICE] * 3),
    ],
    ids=["max", "additive"],
)
def test_each_decode_charges_its_host_segments_plus_its_device_time(
    tmp_path, monkeypatch, flags, charges
):
    r = deployment(tmp_path)
    engine = _install(tmp_path, monkeypatch, r, *_priced(tmp_path, r), *flags)
    got = []
    for _ in charges:
        got.append(r.forward(decode(B37)).predicted_s)
        assert sum(r.compass_host.segments[s] for s in HOST_SEGMENTS) == HOST
        engine.now += got[-1]
    assert got == pytest.approx(charges, abs=1e-12)


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("draft_s", [0.0, UNIT / 2])
def test_every_kind_of_forward_charges_its_host_segments_plus_its_device_time(
    mtp, draft_s
):
    """An output prefill, a middle chunk and three decodes, each called at the
    clock the charges before it moved; the status copy, `MTP_COPY`, holds no
    forward, whose previous output's target ended before it entered."""
    seg = {**DECODE, MTP_SEGMENT: 2.0**-13, MTP_COPY: 2.0**-9}
    laws = {
        k: {s: [v, 0.0, 0.0] for s, v in seg.items()} for k in ("prefill", "decode")
    }
    laws["middle"] = {s: [seg[s], 0.0, 0.0] for s in ("E", "W_pre", "W_launch")}
    clock = [0.0]
    rec = HostDeviceRecurrence(laws, (), lambda: clock[0], mtp=mtp, additive=True)
    for prefill, output in [(1, True), (1, False), *[(0, True)] * 3]:
        batch = SimpleNamespace(
            total_seqs_num_prefill=prefill,
            total_tokens_num=8,
            total_seqs_num=1,
            produces_output=lambda output=output: output,
        )
        charge = rec.charge(batch, UNIT, draft_s)
        host = sum(rec.segments[s] for s in (*HOST_SEGMENTS, MTP_SEGMENT))
        assert charge == pytest.approx(host + UNIT + draft_s, abs=1e-15)
        clock[0] += charge


def test_the_key_is_written_only_by_the_flag_and_names_the_configuration(tmp_path):
    off = build(tmp_path, *_stub(tmp_path))
    on = build(tmp_path, *_stub(tmp_path), "--host-additive")
    assert compass_run.HOST_ADDITIVE not in off
    assert compass_run.configuration(on)[compass_run.HOST_ADDITIVE] is True


def test_a_key_that_is_no_bool_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 1.0, compass_run.HOST_ADDITIVE: "yes"}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    with pytest.raises(ValueError, match="host_additive is 'yes'"):
        compass_run.spec()


def test_a_pipeline_stage_refuses_the_key_at_its_start(tmp_path, monkeypatch):
    stage = SimpleNamespace(
        data_parallel_size=1, data_parallel_rank=0, pipeline_parallel_rank=1
    )
    r = deployment(tmp_path, pipeline_parallel_size=2, parallel_config=stage)
    with pytest.raises(ValueError, match="this runner is pipeline stage 1 of 2"):
        _install(tmp_path, monkeypatch, r, *_stub(tmp_path), "--host-additive")


def test_a_replay_refuses_the_key(tmp_path, monkeypatch):
    """A replay ends each step where the real one did, so it refuses the key;
    the one-step record here installs without it."""
    record = tmp_path / "record"
    record.mkdir()
    (record / ARRIVALS).write_text(json.dumps({"sent_ns": [0]}))
    step = {"named": [], "batch": [], "t_enter_ns": 1, "t_exit_ns": 2}
    (record / "dp0.jsonl").write_text(json.dumps(step) + "\n")
    r, flags = deployment(tmp_path), (*_stub(tmp_path), "--host-additive")
    with pytest.raises(ValueError, match="this one also has host_additive"):
        _install(tmp_path, monkeypatch, r, *flags, replay=str(record))


def test_the_graders_refuse_an_additive_run():
    why = runs._run_file_not_graded(
        {"host": {}, compass_run.HOST_ADDITIVE: True}, False
    )
    refusal = "it is a what-if run, which no real run can match: host_additive true"
    assert why == [refusal]
