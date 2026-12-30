# SPDX-License-Identifier: MIT
"""The levels of a serving prefill stage's KV lines and of the Store shell's
finished copies. A stage's lines a write (its send pool start, each write's
serial slot and call law, the transfer's write-done) are DEBUG; the transfer's
served line, which `scripts/compass/serve_fit.py` reads, its call law and its
send workers' creation stay INFO. A finished copy's line is INFO on rank 0, as
`Lanes` logs its copies, and DEBUG on every other rank. A line reads the same at
either level."""

import collections
import logging
import math
import pickle
import re
from types import SimpleNamespace

from compass.cost.kv_transfer import ServeModel
from compass.engines.atom.kv import connector, mooncake_store, stage_stream
from compass.engines.atom.kv.stage_stream import StageTimeline, StreamCopies
from compass.engines.atom.kv.transfer import CallLaw, DeviceQueue, SendWorkers, Wire

#: A float as ``%r`` writes it.
F = r"-?\d+(?:\.\d+)?(?:e[-+]\d+)?"

# -- a serving stage -------------------------------------------------------------------------------------------------

# Four writes a transfer; a call moves 4 bytes in 0.1 + 4 / 2 s, a write's first gathers 0.5 s first.
SERVE = ServeModel(
    chunk_bytes=4,
    call_bandwidth_bytes_per_s=2.0,
    call_s=0.1,
    gather_s=0.5,
    gather_one_s=0.0,
    stagger_s=0.0,
    device_wait=0.2,
    writes=4,
)
FLAT = CallLaw(
    gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1
)
#: The stage's lines for transfer 7 (32 bytes: four writes of two calls each), DEBUG, word for word, each with its
#: count. Worker 0 is one of `connector.SERIAL_WORKERS`.
MOVED = {
    r"compass: KV send pool, stage 1: transfer 7 arrived at 0\.0, started at 0\.0 simulated s, 4 of 16 tasks": 1,
    rf"compass: KV serial slot, stage 1: transfer 7 write ([0-3]) on worker \1( \(serialized\))?, from 0\.0 to {F} "
    r"simulated s, 2 calls, 0 long gaps, waited 0\.0 s": 4,
    rf"compass: KV call law, stage 1: transfer 7 write [0-3], 2 calls, gaps {F} s, tasks at gaps 4, "
    r"calls on the NIC 0": 4,
    rf"compass: KV write-done, stage 1: transfer 7 done at {F}, sent at 12\.7, decided at 12\.7 simulated s": 1,
}
#: The stage's lines that stay INFO, each with its count.
KEPT = {
    rf"compass: KV transfer 7 served on stage 1, 32 blocks, from 0\.0 to {F} simulated s": 1,
    r"compass: KV call law, stage 1: gap True, CallLaw\(.*\)": 1,
    r"compass: KV send worker [0-3] created, stage 1, at 0\.0 simulated s": 4,
}


class _Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


def _serving_stage():
    """Stage 1 of a prefill as `__init__` leaves it under the send pool (16
    tasks), the serial slots and the call gap, every attribute the take and
    the decisions read."""
    st = object.__new__(connector.SimulatedKVConnectorScheduler)
    st.__dict__.update(
        _stage=1,
        _serve=SERVE,
        _rt=SimpleNamespace(now=0.0),
        _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 2,
        _queue=DeviceQueue(),
        _jobs=[],
        _tasks_ended=[],
        _done_socks={"A": _Sent()},
        _latency_s=0.01,
        _pool_waiting=collections.deque(),
        _pool_ends=[],
        _pool_floor=-math.inf,
        _pool_cap=16,
        _serial=SendWorkers(16),
        _serial_tl=StageTimeline(),
        _serial_l0=-math.inf,
        _call_law=FLAT,
        _call_gap=True,
        _wspans=Wire(),
        _call_said=False,
    )
    return st


def _stage_lines(caplog, level):
    """Every line of the connector's logger, ``(level, message)``, as the stage
    takes transfer 7 (32 blocks from decode pair A, arrived at 0) and decides
    its writes up to 12.7 s, the logger at `level`."""
    caplog.clear()
    with caplog.at_level(level, logger=connector.__name__):
        st = _serving_stage()
        st._serve_take("A", 7, 0.0, 32)
        st._serve_settle(12.7)
    # The transfer is done.
    assert [t for t, _ in st._done_socks["A"].msgs] == [7] and not st._jobs
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == connector.__name__
    ]


def _count(lines, patterns):
    return {p: sum(bool(re.fullmatch(p, m)) for _, m in lines) for p in patterns}


def test_a_serving_stage_s_lines_a_write_are_debug_and_its_served_line_info(
    monkeypatch, caplog
):
    monkeypatch.delenv(connector.HOST_LAUNCH_POOL, raising=False)
    at_debug = _stage_lines(caplog, logging.DEBUG)
    assert _count(at_debug, MOVED) == MOVED and _count(at_debug, KEPT) == KEPT
    # No other line.
    assert len(at_debug) == sum(MOVED.values()) + sum(KEPT.values())
    moved = [lv for lv, m in at_debug if any(re.fullmatch(p, m) for p in MOVED)]
    assert moved == [logging.DEBUG] * sum(MOVED.values())
    at_info = _stage_lines(caplog, logging.INFO)
    # The kept lines alone, word for word.
    assert at_info == [(lv, m) for lv, m in at_debug if lv >= logging.INFO]
    assert _count(at_info, KEPT) == KEPT and {lv for lv, _ in at_info} == {logging.INFO}


# -- the Store shell's stage stream ----------------------------------------------------------------------------------

#: Rank `k`'s finished save of request r, word for word.
COPY = rf"compass: mooncake_store save of r, 8 chunks: queued at 0\.0, from 0\.0 to {F}, {F} s on the stream, rank (\d)"


def _store_shell(world, clock):
    """A Store shell of `world` ranks on the stage stream, as `__init__` leaves
    it, every attribute a save's queue, its run and its finish read."""
    from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES

    shell = mooncake_store.StoreShell.__new__(mooncake_store.StoreShell)
    rank = SimpleNamespace(_do_save_req=None, _guard=lambda kind, fn, req: None)
    timelines = [StageTimeline() for _ in range(world)]
    shell.__dict__.update(
        _ranks=[rank] * world,
        _leases={},
        _namespace="ns",
        _world=world,
        chunk=256,
        counts={"saves": 0},
        _rt=SimpleNamespace(read_clock=lambda: clock.t),
        _xfer="xfer",
        _send=lambda channel, payload: None,
        _stage_terms={
            "save": [[0.0001, 0.0001, 0.0003, 0.00015]] * world,
            "save_window": [2] * world,
        },
        _timelines=timelines,
        _stage=StreamCopies([{"save": 1}] * world, timelines, {"save": 0.25}),
    )
    req = SimpleNamespace(
        req_id="r",
        chunk_hashes=b"".join(bytes([i]) * DIGEST_BYTES for i in range(1, 9)),
        save_spec=SimpleNamespace(skip_leading_tokens=0),
    )
    return shell, req


def _copy_lines(caplog, level, world=2):
    """Every line of the Store shell's logger, ``(level, message)``, as each
    rank's save of request r, queued at 0, finishes, the logger at `level`."""
    caplog.clear()
    clock = SimpleNamespace(t=0.0)
    with caplog.at_level(level, logger=mooncake_store.__name__):
        shell, req = _store_shell(world, clock)
        for k in range(world):
            shell._stage_queue(k, "save", req, 0.0)
        clock.t = 5.0
        shell._stage_run_due()
    # Every rank's copy finished.
    assert shell.counts["saves"] == 1 and not shell._stage
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == mooncake_store.__name__
    ]


def test_rank_0_s_finished_copy_logs_at_info_and_every_other_rank_s_at_debug(
    monkeypatch, caplog
):
    # No later stage sends a note.
    monkeypatch.setattr(stage_stream, "drain", list)
    at_debug = _copy_lines(caplog, logging.DEBUG)
    ranks = {int(re.fullmatch(COPY, m).group(1)): lv for lv, m in at_debug}
    # Each rank's line, and no other.
    assert sorted(ranks) == [0, 1] and len(at_debug) == 2
    assert ranks == {0: logging.INFO, 1: logging.DEBUG}
    at_info = _copy_lines(caplog, logging.INFO)
    # Rank 0's line alone, word for word.
    assert at_info == [(lv, m) for lv, m in at_debug if lv >= logging.INFO]
