# SPDX-License-Identifier: MIT
"""A pipeline stage's TP rank 0 keeps each stage-loop frame it posts alive
until it retires it, oldest first: a frame whose sends report done is waited
for at the next send, and past 64 frames posted the oldest is waited for.

The runner's `send_pp_frame` posts through ATOM's own `_async_send_object`;
`torch.distributed.isend` is a stand-in that, as a gloo isend does, reports
done only once waited for, or, to show the head retired, as soon as posted.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter
from test_dp_step_max import runner

KEPT = 64


class Send:
    """One posted isend of frame `seq`; each wait goes on `waits`."""

    def __init__(self, seq: int, waits: list, done: bool) -> None:
        self.seq, self.waits, self.done, self.waited = seq, waits, done, False

    def is_completed(self) -> bool:
        return self.done

    def wait(self) -> bool:
        self.waits.append(self)
        self.done = self.waited = True
        return True


@pytest.mark.parametrize("done_when_posted, kept", [(False, KEPT), (True, 1)])
def test_a_stage_keeps_its_newest_frames_and_waits_for_the_rest_in_send_order(
    monkeypatch, done_when_posted, kept
):
    group = SimpleNamespace(ranks=[3, 5], rank_in_group=0, cpu_group="cpu")
    parallel_state = ModuleType("aiter.dist.parallel_state")
    parallel_state.get_pp_group = lambda: group
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)
    posted, waits, now = [], [], SimpleNamespace(seq=None)

    def isend(tensor, dst, group):  # as `_async_send_object` calls it
        assert (dst, group) == (5, "cpu")
        posted.append(Send(now.seq, waits, done_when_posted))
        return posted[-1]

    monkeypatch.setattr(torch.distributed, "isend", isend)
    stage = runner(None)
    frames = 3 * KEPT
    # ATOM's pp_comm, which the send imports, takes these from aiter.
    with stubbed_aiter("aiter.ops.communication"):
        for seq in range(frames):
            now.seq = seq
            assert stage.send_pp_frame("pp_data", {"seq": seq}) is True
            unwaited = {s.seq for s in posted if not s.waited}
            assert unwaited == set(range(max(0, seq + 1 - kept), seq + 1))
    assert waits == posted[: len(waits)]
    assert {s.seq for s in waits} == set(range(frames - kept))
