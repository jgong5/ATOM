# SPDX-License-Identifier: MIT
"""A Store load past its lease under ``COMPASS_STORE_PAST_LEASE_GET=1``, against LP mooncake_store.

The load asks the master at its lane's start, as ATOM's load pool runs a load's get when a worker takes the job,
and lands at the first look once its priced end has passed and its reply is taken. The step loop never waits for
the reply: a DP peer may sit in the DP state sync's all_reduce, which asks the clock for nothing, so a member
waiting on the clock there would wait for ever. Driven through `test_mooncake_store_shell`'s engine, at DP 2 with
dp1 in a sync of its own, a barrier the clock never sees. Times are derived by hand from the entry's laws.
"""

from __future__ import annotations

import math
import threading

import pytest
from test_dp_member_step_end import collectives  # noqa: F401
from test_mooncake_store_shell import (  # noqa: F401  (factory is a fixture)
    CHUNK,
    CHUNKS,
    LOAD_S,
    MASTER,
    STEP,
    Engine,
    _answered,
    _entry,
    _save,
    _seq,
    factory,
)

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from compass.engines.atom.kv import mooncake_store_server as store
from compass.engines.atom.kv.mooncake_store import PAST_LEASE_GETS

# One hop to the master, longer than the 1 ms lease: a hit's lease has run out when
# it is taken.
HOP = 2.0**-9
LOADED = LOAD_S[0] + CHUNKS * LOAD_S[1]  # a load's priced seconds on its lane
# The master's seconds a key: a get's reply before its load's end, or after it.
FAST, SLOW = 2.0**-14, 0.03
FORWARD_S = 0.05  # the DP group's forward, past a load's priced end
SYNC_S = 30.0  # wall seconds dp1 waits in the sync for dp0


def _engine(tmp_path, monkeypatch, per_key, cls=Engine):
    monkeypatch.setenv(store.PAST_LEASE_GET, "1")
    entry = _entry(
        lookup_s=[2 * HOP, per_key], master=[*MASTER, "--default_kv_lease_ttl=1"]
    )
    return cls(tmp_path, monkeypatch, **{store.ENTRY: entry})


def _stale_hits(engine, seqs) -> None:
    """Prompt 1 saved, then each of `seqs` looked up on it and admitted: each hit's lease has run out."""
    shell, rt = engine.shell, engine.rt
    client = shell._inner._lookup_client
    _save(shell, _seq(1))
    while rt.now < 0.1:
        engine.step()
    for seq in seqs:
        assert client.submit(seq, str(seq.id))
        _answered(engine, client, str(seq.id))
        assert shell.get_num_new_matched_tokens(seq) == (CHUNKS * CHUNK, True)
        shell.update_state_after_alloc(seq)


def _arrivals(engine) -> list:
    """The shell's sends from now on as ``(clock, channel, payload, arrival)``, in place of the engine's record,
    which keeps no arrival."""
    shell, sent = engine.shell, []
    del shell._send
    send = shell._send

    def recording(ch, payload, *at):
        arrival = send(ch, payload, *at)
        sent.append((engine.rt.now, ch, payload, arrival))
        return arrival

    shell._send = recording
    return sent


@pytest.mark.parametrize("per_key", [FAST, SLOW], ids=["reply-first", "end-first"])
def test_a_load_past_its_lease_asks_at_its_lane_s_start_and_lands_past_its_end_and_reply(
    tmp_path, monkeypatch, factory, per_key  # noqa: F811
):
    """Two loads on rank 0's one load lane, the second's lane starting at the first's end: each get is sent as its
    load is queued, reaching the master a hop after its lane's start, and each load rings at the first look past
    both its priced end and its reply."""
    engine = _engine(tmp_path, monkeypatch, per_key)
    shell, rt = engine.shell, engine.rt
    sent = _arrivals(engine)
    _stale_hits(engine, [_seq(2), _seq(3)])
    rang = []
    progress_doorbell.install(lambda: rang.append(rt.now), coalesce=False)
    try:
        queued = rt.now
        assert len(shell.build_connector_meta().requests) == 2
        starts = [queued, queued + LOADED]
        gets = [
            (at, arrival) for at, _, payload, arrival in sent if payload[0] == "get"
        ]
        assert gets == [(queued, pytest.approx(start + HOP)) for start in starts]
        while len(rang) < 2 and rt.now < queued + 1.0:
            engine.step()
    finally:
        progress_doorbell.install(None)
    assert len(rang) == 2
    # The master's start on each get: a channel's calls run one at a time, 2 hops apart.
    served = -math.inf
    for ring, start in zip(rang, starts):
        served = max(start + HOP, served + CHUNKS * per_key + 2 * HOP)
        landed = max(start + LOADED, served + CHUNKS * per_key + HOP)
        assert landed - 1e-9 <= ring <= landed + STEP
    notes = getattr(rt, PAST_LEASE_GETS)
    assert [note["asked_at"] for note in notes] == pytest.approx(starts)
    assert (
        all(note["served"] for note in notes) and shell.counts["past_lease_gets"] == 2
    )
    assert rt.refusals == [] and engine.finish()["refusals"] == []


class _Syncing(Engine):
    """`Engine` at DP 2 whose dp1, after the group's forward (`forward`), sits in the DP state sync's all_reduce,
    the barrier `sync`, which asks the clock for nothing, until dp0 joins it; then it follows the group's rounds to
    the finish. Should dp0 not join within `SYNC_S`, dp1 notes its clock as `stalled` and joins the clock, which
    frees a dp0 waiting on it, so the test fails rather than hangs."""

    def __init__(self, *args, **kwargs) -> None:
        self.sync, self.stalled = threading.Barrier(2), None
        super().__init__(*args, dp=2, **kwargs)

    @staticmethod
    def forward(member) -> None:
        """A member's forward: it parks, then the group's round to the forward's end."""
        member.park()
        end = member.now + FORWARD_S
        member.advance_group([end, end], end)

    def _peer(self) -> None:
        peer = self.peer
        peer.start_run()
        self.forward(peer)
        try:
            self.sync.wait(timeout=SYNC_S)
        except threading.BrokenBarrierError:
            self.stalled = peer.now
        while peer.next_event(math.inf) != math.inf:
            pass
        self.peer_done.set()


@pytest.mark.parametrize("per_key", [FAST, SLOW], ids=["reply-first", "end-first"])
def test_a_dp_member_loading_past_its_lease_meets_its_peer_in_the_state_sync(
    tmp_path, monkeypatch, factory, collectives, per_key  # noqa: F811
):
    """dp0 queues a load past its lease, the group's forward runs past the load's priced end, and dp1 enters the
    DP state sync. dp0's completion poll lands the load once its reply is taken, or holds it, and asks the clock
    nothing, so dp0 reaches the sync too and the group runs to its finish."""
    engine = _engine(tmp_path, monkeypatch, per_key, _Syncing)
    shell, rt = engine.shell, engine.rt
    _stale_hits(engine, [_seq(2)])
    [load] = shell.build_connector_meta().requests
    engine.forward(rt)
    shell.process_completions(KVConnectorOutput())  # the poll after the forward
    try:
        engine.sync.wait(timeout=SYNC_S)
    except threading.BrokenBarrierError:
        pass
    while (
        not any(str(load.req_id) in done for _, done in engine.reported)
        and rt.now < 1.0
    ):
        engine.step()
    handed = engine.finish()
    assert (
        engine.stalled is None
    ), "dp1 sat in the sync while dp0 waited on the clock for its get's reply"
    assert engine.reported[-1][1] == [str(load.req_id)]
    assert (
        shell.counts["past_lease_gets"] == 1
        and rt.refusals == []
        and handed["refusals"] == []
    )
