# SPDX-License-Identifier: MIT
"""The levels of a serving prefill stage's KV lines and of the Store shell's
finished copies. A stage's lines a write (its send pool start, each write's
serial slot and call law, the transfer's write-done) are DEBUG; the transfer's
served line, which `scripts/compass/serve_fit.py` reads, its call law and its
send workers' creation stay INFO. A finished copy's line is INFO on rank 0, as
`Lanes` logs its copies, and DEBUG on every other rank. A line reads the same at
either level."""

import logging
import re

from test_m31_kv_serve import FLAT, done_at, stage
from test_m31_store import _shell

from compass.engines.atom.kv import connector, mooncake_store, stage_stream

#: A float as ``%r`` writes it.
F = r"-?\d+(?:\.\d+)?(?:e[-+]\d+)?"

# -- a serving stage -------------------------------------------------------------------------------------------------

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


def _stage_lines(caplog, level):
    """Every line of the connector's logger, ``(level, message)``, as a stage
    under the send pool, the serial slots and the call gap takes transfer 7 (32
    blocks from decode pair A, arrived at 0) and decides its writes up to
    12.7 s, the logger at `level`."""
    caplog.clear()
    with caplog.at_level(level, logger=connector.__name__):
        cls, st = stage(16, law=FLAT)
        cls._serve_take(st, "A", 7, 0.0, 32)
        cls._serve_settle(st, 12.7)
    # The transfer is done.
    assert list(done_at(st)) == [7] and not st._jobs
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


def _copy_lines(caplog, level):
    """Every line of the Store shell's logger, ``(level, message)``, as each
    of two ranks' saves of request r, queued at 0, finishes, the logger at
    `level`."""
    caplog.clear()
    with caplog.at_level(level, logger=mooncake_store.__name__):
        fake, req, clock, done, sent, refused = _shell(world=2)
        for k in (0, 1):
            fake._stage_queue(k, "save", req, 0.0)
        clock.t = 5.0
        fake._stage_run_due()
    # Every rank's copy finished, its put sent.
    assert (
        sorted(d[:2] for d in done) == [(0, "save"), (1, "save")]
        and len(sent) == 2
        and not refused
    )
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
