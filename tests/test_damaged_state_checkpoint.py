# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A prefill that leaves NaN/inf in its state must not serve later requests."""

from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import
from test_state_checkpoint import BLOCK, ckpt_config, make_scheduler, stateful_seq

from atom.model_engine.scheduler import ScheduledBatchOutput

PROMPT = list(range(10, 10 + 3 * BLOCK + 1))
HIT = BLOCK  # where this config files the checkpoint


def step(sched, damaged=None):
    """One schedule/postprocess round; `damaged` as the runner would report it."""
    batch, seqs = sched.schedule()
    out = ScheduledBatchOutput(
        req_ids=list(batch.req_ids),
        token_ids=[(500,)] * len(batch.req_ids) if batch.produces_output() else [],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    out.damaged_state = damaged(batch) if damaged else {}
    sched.postprocess(list(seqs.values()), out, batch=batch)
    return batch


def every_row(batch):
    return dict(zip(batch.req_ids, batch.state_fork_srcs))


def serve(sched, damaged=None):
    """Prefill PROMPT to its end and stop; returns the cached tokens it got."""
    seq = stateful_seq(PROMPT)
    sched.add(seq)
    hit = int(step(sched, damaged).num_cached_tokens[0])
    while seq.num_cached_tokens < len(PROMPT):
        step(sched, damaged)
    sched.block_manager.deallocate(seq)
    sched.running.remove(seq)
    return hit


def test_a_sound_prefill_is_reused():
    sched = make_scheduler(ckpt_config())
    assert serve(sched) == 0
    assert serve(sched) == HIT


def test_a_damaged_prefill_is_not_reused():
    sched = make_scheduler(ckpt_config())
    assert serve(sched, every_row) == 0
    assert serve(sched) == 0
    assert serve(sched) == HIT, "the sound rerun is cached again"


def test_a_damaged_checkpoint_is_dropped_by_its_first_reader():
    """However it got filed: the request that resumes from it reports it."""
    sched = make_scheduler(ckpt_config())
    serve(sched)
    assert serve(sched, every_row) == HIT
    assert serve(sched) == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("plane", [0, 1, 2])
def test_the_scan_names_the_damaged_prefill_rows(bad, plane):
    gdn_attn = gpu_stack_import("atom.model_ops.attentions.gdn_attn")
    planes = [
        torch.zeros(2, 6, 3, dtype=torch.bfloat16),
        torch.zeros(2, 6, 4, 5),
        torch.zeros(1, 6, 7),
        torch.zeros(1, 6, 2, dtype=torch.int32),
    ]
    planes[plane][-1, 4, ..., -1] = bad  # row 1's slot
    planes[plane][0, 5] = bad  # a decode row's slot: not scanned
    batch = SimpleNamespace(
        req_ids=[70, 71, 72, 73],
        total_seqs_num_prefill=3,
        state_rows=[0, 1, 3],
        state_slots_committed=[2, 4, 5],
        state_fork_srcs=[-1, 3, -1],
    )
    owner = SimpleNamespace(_resumed_planes=lambda: planes)
    assert gdn_attn.GDNStateMixin.damaged_state(owner, batch) == {71: 3}


def test_the_speculative_tail_of_a_window_is_not_scanned():
    """A prefill leaves it as the slot's former owner did."""
    qwen4_exp_attn = gpu_stack_import("atom.model_ops.attentions.qwen4_exp_attn")
    conv, ssm, ple = torch.zeros(2, 6, 5, 3), torch.zeros(2, 6, 4), torch.zeros(1, 6, 7)
    conv[:, 4, -2:] = ple[:, 4, -2:] = float("nan")
    builder = object.__new__(qwen4_exp_attn.Qwen4ExpMetadataBuilder)
    builder.num_spec = 2
    builder._checkpoint_plane_tensors = lambda: [conv, ssm, ple]
    assert all(p.isfinite().all() for p in builder._resumed_planes())
    conv[0, 4, 2] = ple[0, 4, 4] = float("nan")
    assert [bool(p.isfinite().all()) for p in builder._resumed_planes()] == [
        False,
        True,
        False,
    ]
