# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A pipeline head's metadata sends that hold no request (#4649).

ATOM's head also sends a later stage a batch with no request, for a KV
connector's work alone (`PPEngineCoreProc._dispatch_connector_only_batch`),
and the stage runs no forward for it. The head lists each such send's seq in
its LP file (`pp_send.install`), and the scenario checks number each
``meta#pp<k>`` past them (`detect.scenario`).
"""

import dataclasses
import json
from types import SimpleNamespace

import pytest
from test_dp_slice import DP_MACHINE
from test_pp_stages import (
    ACKED,
    DATA,
    IN,
    IPC,
    IPC6,
    L_DATA,
    META,
    META1,
    ROUND,
    ROWS,
    SENT,
    STEPS,
    TOK0,
    D,
    L,
    P,
    T,
    _two_stage_table,
)

from atom.compass import run as compass_run
from atom.compass.backends.step_stub import Coefficients
from atom.compass.clock import LpId, single_engine_table
from atom.compass.detect import scenario
from atom.compass.detect.determinism import StepTable
from atom.compass.detect.scenario import pipeline_timeline, stage_timelines
from atom.compass.runner import pp_send
from atom.compass.spec import MachineSpec
from atom.distributed.pp_transport import PPStageTransport
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import Sequence, SequenceType
from atom.utils import clock
from atom.utils.clock import LPRuntime


def test_the_pipeline_check_skips_the_head_s_sends_that_hold_no_request():
    # Between its forwards the head sends, at 1.875, a batch with no request,
    # which the next stage takes and runs no forward for; forward 1 is sent at
    # 2.0, its output at 2.5.
    table = _two_stage_table(
        SENT,
        ACKED,
        ("engine-pp1", IN, 1.8, "TAR"),
        ("engine-pp1", 1.8, 1.875 + IPC, "release", META, 1),
        ("engine-pp0", 2.0, 2.0, "TAR"),
        ("engine-pp1", 1.875 + IPC, 2.0 + IPC, "release", META, 2),
        ("engine-pp1", 2.0 + IPC, 2.5 + L_DATA, "release", DATA, 1),
        ("engine-pp1", 2.5 + L_DATA, 2.75, "TAR"),
    )
    assert pipeline_timeline(table, {"engine-pp0": [1]}) == []
    assert pipeline_timeline(table) == [
        "engine-pp0 starts no forward 1 at 1.875",
        f"engine-pp0 never sent forward 2's output on {DATA}",
    ]


def _stages(rows, requestless=()) -> list[str]:
    """`stage_timelines` on `rows`, under `test_pp_stages`' rendezvous machine
    and stub, each stage one layer of two, with the head's sends with no
    request `requestless`."""
    run = {
        "admission_s": 0.54e-3,
        "ipc_s": IPC6,
        "stream_s": IPC6,
        "pipeline_parallel_size": 2,
        "machine": ROUND,
        "step_stub": dataclasses.asdict(Coefficients.constant(2 * P, 2 * D)),
    }
    table = StepTable(json.dumps(run))
    for row in rows:
        table.record(*row)
    parts = [("gloo", 8), ("rccl", 8)]
    return stage_timelines(
        table.text(), "engine", [STEPS, STEPS], 2, lambda _: parts, requestless
    )


def test_each_stage_s_rows_skip_the_head_s_sends_that_hold_no_request():
    # The head sends a batch with no request before forward 1's, as meta seq
    # 1; forward 1's batch becomes seq 2.
    rows = [(*r[:5], 2) if r[4:] == (META1, 1) else r for r in ROWS]
    rows.append(("engine-pp1", 1 + P + T + P, TOK0 + L, "release", META1, 1))
    assert _stages(ROWS) == []
    assert _stages(rows, [1]) == []
    assert _stages(rows) == [
        f"{META1} seq 1 is {(TOK0 + L,)}; the pipeline implies {(TOK0 + IPC6,)}"
    ]


def _batch(req_id):
    """ATOM's batch of request `req_id`'s decode, or with None of no request,
    as the head builds one for a KV connector's work alone."""
    if req_id is None:
        return ScheduledBatch(seqs={}, num_scheduled_tokens=[], total_tokens_num=0)
    seq = Sequence([0], block_size=16, id=req_id)
    seq.type = SequenceType.DECODE
    return ScheduledBatch(
        seqs={req_id: seq},
        num_scheduled_tokens=[1],
        total_tokens_num=1,
        total_tokens_num_decode=1,
        total_seqs_num=1,
        total_seqs_num_decode=1,
    )


@pytest.mark.parametrize(
    "requests, listed",
    [((1, None, 2, None), [1, 3]), ((1, 2), [])],
    ids=["requestless", "none"],
)
def test_the_head_lists_each_metadata_send_of_the_run_holding_no_request(
    monkeypatch, tmp_path, requests, listed
):
    table = single_engine_table(admission_s=0.54e-3, ipc_s=IPC, stream_s=IPC, pp=2)
    rt = LPRuntime(LpId("engine-pp0"), table, None)
    monkeypatch.setattr(clock, "_installed", rt)
    meta = [f"inproc://pp-meta{k}-{id(rt)}" for k in range(2)]
    tokens = f"inproc://pp-tokens-{id(rt)}"
    pc = SimpleNamespace(pp_meta_addrs=meta, pp_token_addr=tokens, pp_kv_status_addr="")
    config = SimpleNamespace(parallel_config=pc, disagg_p2d_addr="", disagg_d2p_addr="")
    clock.name_endpoints(0, "in", "ctl", "out", config)
    head = PPStageTransport(0, 2, meta, tokens)
    engine = SimpleNamespace(
        pp_rank=0,
        pp_size=2,
        runner_mgr=SimpleNamespace(call_func=None),
        pp_transport=head,
    )
    said = pp_send.install(engine, MachineSpec.from_mapping(DP_MACHINE))
    head.send_metadata(_batch(None))  # before the run, it takes no seq
    rt.start_run()
    for req_id in requests:
        head.send_metadata(_batch(req_id))
    head.close()
    assert [s for ch, s, _ in rt.send_log if ch == META] == list(range(len(requests)))
    assert said == {pp_send.REQUESTLESS: listed}
    # The head's LP file carries the list to the scenario checks.
    compass_run._hand_in({"out_dir": str(tmp_path)}, "engine-pp0", [], **said)
    assert scenario._requestless(tmp_path) == {"engine-pp0": listed}
