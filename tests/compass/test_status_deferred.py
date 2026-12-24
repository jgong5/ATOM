# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Under MTP, an output forward whose status ATOM takes after its launch
(`ModelRunner.spec_status_deferred`: a prefill with no decode rows, or a step
whose builder consumes the device verdict) launches at its own prepare end;
any other waits for the previous output forward's status before its launch
(Ruling (a) on #4647)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_dp_step_max import BLOCK, decode, prefill, runner
from test_parity_recurrence import MS, _labelled, _law, line

import atom
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import (
    Sequence,
    SequenceStatus,
    SequenceType,
    new_block_table,
)
from atom.sampling_params import SamplingParams
from compass.engines.atom.runner.overrides import (
    HOST_SEGMENTS,
    MTP_COPY,
    MTP_SEGMENT,
    HostDeviceRecurrence,
)
from compass.pricing.step.step_labels import PREFILL_WAIT_ENV
from compass.pricing.step.step_stub import Coefficients, StepStubBackend
from compass.tools.parity import recurrence

#: 1 s per host segment, no `W_inputs`, and a 0.5 s status copy.
SEG = {s: [1, 0, 0] for s in HOST_SEGMENTS} | {
    MTP_SEGMENT: [0, 0, 0],
    MTP_COPY: [0.5, 0, 0],
}


def _seq(context, kind):
    seq = Sequence(list(range(5, 5 + context)), BLOCK, sampling_params=SamplingParams())
    seq.status, seq.type = SequenceStatus.RUNNING, kind
    seq.block_table = new_block_table(range(-(-context // BLOCK)))
    return seq


def mixed(context):
    """A prompt of `context` tokens prefilled beside one request's decode."""
    p, d = _seq(context, SequenceType.PREFILL), _seq(context, SequenceType.DECODE)
    d.num_cached_tokens = context
    return ScheduledBatch(
        seqs={p.id: p, d.id: d},
        num_scheduled_tokens=np.array([context, 1], dtype=np.int32),
        total_tokens_num=context + 1,
        total_tokens_num_prefill=context,
        total_tokens_num_decode=1,
        total_seqs_num=2,
        total_seqs_num_prefill=1,
        total_seqs_num_decode=1,
    )


@pytest.mark.parametrize(
    "middle, consumes, exits",
    [
        # The prefill launches at 6, its prepare end, while the first target
        # runs to 12, and leaves at that target's end; the decode after it
        # waits for its target (22) and the copy.
        ("prefill", False, [4, 13, 24.5]),
        # A mixed step, its prefill's and its decode's 20 s of target, launches
        # once the first target and the copy are done (12.5).
        ("mixed", False, [4, 14.5, 35]),
        # A builder that consumes the device verdict: the decode launches at
        # its own prepare end too, and leaves at the prefill's target end.
        ("prefill", True, [4, 13, 23]),
    ],
)
def test_a_forward_that_takes_its_status_after_its_launch_waits_for_none_before_it(
    middle, consumes, exits
):
    """A decode, `middle`, then a decode through a runner's step: 10 s of
    target each, `SEG` per forward. The builder is asked every step."""
    asked, clock = [], [0.0]
    r = runner(StepStubBackend(Coefficients.constant(10.0, 10.0)))
    r.attn_metadata_builder.consumes_device_verdict = (
        lambda batch, q: asked.append(batch) or consumes
    )
    host = HostDeviceRecurrence(
        {"decode": SEG, "prefill": SEG}, (), lambda: clock[0], mtp=True
    )
    r.compass_host = host
    batches = [decode(8), {"prefill": prefill, "mixed": mixed}[middle](8), decode(8)]
    out = []
    for b in batches:
        clock[0] += r.forward(b).predicted_s
        out.append(clock[0])
    assert out == pytest.approx(exits)
    assert asked == batches


@pytest.mark.parametrize("switch", ["1", "0"])
def test_with_prefill_waits_previous_a_deferred_prefill_launches_at_its_prepare_end(
    monkeypatch, switch
):
    """A decode of 10 s of target, then an output prefill that takes its
    status after its launch, `SEG` per forward. With the switch on too, it
    launches at its own prepare end (6), not the decode's device end (12):
    its labels' `prefill_wait_ns` is 0, so `W_pre` keeps any wait."""
    monkeypatch.setenv(PREFILL_WAIT_ENV, switch)
    clock = [0.0]
    host = HostDeviceRecurrence(
        {"decode": SEG, "prefill": SEG}, (), lambda: clock[0], mtp=True
    )
    out = []
    for prefills, deferred in ((0, False), (1, True)):
        b = SimpleNamespace(
            total_seqs_num_prefill=prefills,
            total_tokens_num=8,
            total_seqs_num=1,
            produces_output=lambda: True,
            compass_status_deferred=deferred,
        )
        clock[0] += host.charge(b, 10, 0)
        out.append(clock[0])
    assert out == pytest.approx([4, 13])


def _late_status():
    """A decode, an output prefill whose status wait follows its launch, then a
    decode, written by the wait rules: 10 ms of target each, 1 ms per host
    segment. The prefill launches at 5, while the decode's target runs to 11,
    and its token read waits for that end."""
    steps = []
    for n, (rows, enter, mtp, launch, recv, exit_) in enumerate(
        [
            ([[2, 150, True]], 0, (1, 1), (1, 2), (2, 2), 3),
            ([[8, 8, False]], 4, (6, 6), (5, 6), (6, 11), 12),
            ([[2, 151, True]], 13, (14, 21), (21, 22), (22, 22), 23),
        ]
    ):
        s = line(n, rows, True, enter, (enter,) * 2, launch, recv, exit_)
        s["t_mtp_ns"] = [t * MS for t in mtp]
        s["d_target_ns"] = s["d_busy_ns"]
        steps.append(s)
    return steps


def test_a_law_charges_a_forward_its_record_stamps_waiting_after_its_launch_no_wait_before_it(
    tmp_path,
):
    steps, law = _late_status(), _law()
    seg = {g: [1e-3, 0, 0] for g in HOST_SEGMENTS}
    seg |= {MTP_SEGMENT: [0, 0, 0], MTP_COPY: [0, 0, 0]}
    law["host"]["laws"] = dict.fromkeys(("decode", "prefill", "middle"), seg)
    report = recurrence.priced(steps, _labelled(tmp_path, steps), law)
    for n, p10, p50, p90, r1, ok in report["kinds"].values():
        assert (p10, p90) == pytest.approx((0, 0), abs=1e-9) and ok
    assert report["pass"] and report["refused"] == {}


def test_the_runner_reads_atom_s_own_condition():
    """`status_deferred` restates `ModelRunner.prepare_model`'s; this fails
    when ATOM's changes."""
    src = Path(atom.__file__).parent / "model_engine" / "model_runner.py"
    text = " ".join(src.read_text().split())
    assert (
        "consumes_verdict = self.attn_metadata_builder.consumes_device_verdict( "
        "batch, forward_mode.max_seqlen_q )"
    ) in text
    assert (
        "self.spec_status_deferred = ( forward_mode.is_prefill and not "
        "batch.is_mixed ) or consumes_verdict"
    ) in text
