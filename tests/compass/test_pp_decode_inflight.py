# SPDX-License-Identifier: MIT
"""`15` T64, does ATOM microbatch PP, as ATOM's own `Scheduler` answers it.

A pipeline's head keeps up to `pp_max_inflight` batches in flight: the stage
count, twice it over the IPC stage boundary, or `ATOM_PP_MAX_INFLIGHT`. Each
is one `Scheduler.schedule()` of its own (`PPEngineCoreProc._pp_head_step`),
and a row whose sampled token is in flight (`mark_pp_inflight`) is skipped
until the head retires its batch (`release_pp_inflight`, then `postprocess`).
So no batch is split into micro-batches: each crosses the stages whole, and
the batches in flight hold disjoint requests. A schedule takes every running
row it can, so requests that decode together stay one batch, one in flight;
a request that joins while that batch is in flight decodes in a batch of its
own, and the two merge only when both retire before one schedule. The split
is the arrival history's, which a simulated run reproduces by running this
scheduler. No device.
"""

import pytest
from conftest import MockConfig

from atom.model_engine.pp_engine_core import pp_max_inflight
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

BLOCK = 16
#: A token no request stops on (`MockConfig`'s EOS is 2).
TOKEN = 7


def _scheduler() -> Scheduler:
    return Scheduler(
        MockConfig(
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=64,
            max_num_batched_tokens=256,
            max_model_len=256,
            max_num_seqs=8,
            pipeline_parallel_size=2,
        )
    )


def _add(scheduler: Scheduler, i: int) -> Sequence:
    seq = Sequence(
        list(range(100 * i, 100 * i + BLOCK)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=32),
    )
    scheduler.add(seq)
    return seq


def _launch(scheduler: Scheduler):
    """The head's launch of one schedule: its batch and rows, marked in
    flight; None where it schedules nothing, as `_pp_head_step` stops."""
    result = scheduler.schedule()
    batch, seqs = result if result is not None else (None, None)
    if batch is None or not batch.req_ids:
        return None
    scheduler.mark_pp_inflight(batch)
    return batch, seqs


def _retire(scheduler: Scheduler, launched) -> None:
    """The head's retirement of a batch the last stage completed."""
    batch, seqs = launched
    scheduler.release_pp_inflight(batch)
    out = ScheduledBatchOutput(
        req_ids=list(batch.req_ids),
        token_ids=[(TOKEN,)] * len(batch.req_ids),
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    scheduler.postprocess(list(seqs.values()), out, batch=batch)


def _ids(launched) -> set[int]:
    return set(launched[0].req_ids)


def _decodes(launched) -> bool:
    return launched[0].total_seqs_num_prefill == 0


@pytest.mark.parametrize(
    "pp, ipc, env, inflight",
    [(2, False, None, 2), (4, False, None, 4), (4, True, None, 8), (2, False, 3, 3)],
    ids=["pp2", "pp4", "pp4-ipc", "env"],
)
def test_the_head_keeps_up_to_the_stage_count_of_batches_in_flight(
    monkeypatch, pp, ipc, env, inflight
):
    if env is None:
        monkeypatch.delenv("ATOM_PP_MAX_INFLIGHT", raising=False)
    else:
        monkeypatch.setenv("ATOM_PP_MAX_INFLIGHT", str(env))
    assert pp_max_inflight(pp, ipc) == inflight


def test_requests_that_decode_together_stay_one_batch_whole_across_the_stages():
    """Three prompts prefill as one batch and decode as one: while it is in
    flight a second schedule takes nothing, so one batch is in flight and the
    stages take turns on it."""
    scheduler = _scheduler()
    seqs = [_add(scheduler, i) for i in range(3)]
    ids = {s.id for s in seqs}
    prefill = _launch(scheduler)
    assert _ids(prefill) == ids and not _decodes(prefill)
    assert _launch(scheduler) is None
    _retire(scheduler, prefill)
    for _ in range(3):
        decode = _launch(scheduler)
        assert _ids(decode) == ids and _decodes(decode)
        assert _launch(scheduler) is None
        _retire(scheduler, decode)


def test_a_request_joining_mid_flight_decodes_in_a_batch_of_its_own():
    """A fourth prompt arriving while the three decode is scheduled beside
    their batch; from then the two batches alternate over disjoint requests,
    three rows and one, until both retire before one schedule."""
    scheduler = _scheduler()
    three = {_add(scheduler, i).id for i in range(3)}
    _retire(scheduler, _launch(scheduler))
    a = _launch(scheduler)
    fourth = _add(scheduler, 3).id
    b = _launch(scheduler)
    assert _ids(a) == three and _ids(b) == {fourth} and not _decodes(b)
    for _ in range(3):
        _retire(scheduler, a)
        a = _launch(scheduler)
        assert _ids(a) == three and _decodes(a)
        _retire(scheduler, b)
        b = _launch(scheduler)
        assert _ids(b) == {fourth} and _decodes(b)
    _retire(scheduler, a)
    _retire(scheduler, b)
    merged = _launch(scheduler)
    assert _ids(merged) == three | {fourth} and _decodes(merged)
