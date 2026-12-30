# SPDX-License-Identifier: MIT
"""`transfer.spans_average`, the head's priced Store get's average P->D calls on
the wire (``COMPASS_STORE_GET_NIC``): the same bits as the walk it replaced
(`_spans_average_walk`) on any span set, without copying or comparing the
spans before the window; ``COMPASS_SPANS_CHECK`` computes the walk as well and
raises on any difference."""

import logging
import math
import random
import struct

import pytest

from compass.engines.atom.kv import transfer
from compass.engines.atom.kv.transfer import Wire, _spans_average_walk, spans_average


def _bits(x: float) -> bytes:
    return struct.pack("<d", x)


def _wire(spans) -> Wire:
    w = Wire()
    for s, e in spans:
        w.add(s, e)
    return w


def _random_spans(rng, n, lo, hi, grid=None):
    out = []
    for _ in range(n):
        if grid is None:
            s = rng.uniform(lo, hi)
            out.append((s, s + rng.expovariate(1.0) * (hi - lo) / 50))
        else:
            s = lo + grid * rng.randrange(int((hi - lo) / grid))
            out.append((s, s + grid * rng.randrange(1, 9)))
    return out


def _windows(rng, spans, lo, hi):
    """The windows asked: random ones, and every edge: no span before `a`, all
    before it, `a` and `b` on a start or an end, a lone width that is tiny."""
    points = [p for se in spans for p in se] or [lo, hi]
    first, last = min(points), max(points)
    out = [
        (first - 1.0, first - 0.5),
        (first - 1.0, last + 1.0),
        (last + 1.0, last + 2.0),
        (first, last),
    ]
    for _ in range(40):
        a, b = sorted((rng.uniform(lo, hi), rng.uniform(lo, hi)))
        out.append((a, b))
    for _ in range(40):
        a, b = rng.choice(points), rng.choice(points)
        out.append((a, b) if a < b else (b, a))
        out.append((a, a + abs(a) * 1e-12 + 1e-300))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_the_same_bits_as_the_walk_on_any_span_set(seed):
    rng = random.Random(seed)
    lo, hi = [(0.0, 100.0), (1e9, 1e9 + 30.0), (-5.0, 5.0), (0.0, 1e-6)][seed % 4]
    # on a grid, many spans share a start or an end
    grid = (hi - lo) / 64 if seed % 3 == 0 else None
    spans = _random_spans(rng, rng.choice([0, 1, 7, 200, 3000]), lo, hi, grid)
    live = _random_spans(rng, rng.choice([0, 3]), lo, hi)
    done = _wire(spans)
    for a, b in _windows(rng, spans, lo, hi):
        got = spans_average(done, live, a, b)
        walked = _spans_average_walk(done, live, a, b)
        assert _bits(got) == _bits(walked), (a, b, got.hex(), walked.hex())


def test_extremes_and_empty_sets_have_the_walk_s_bits():
    cases = [
        ([], [], 0.0, 1.0),
        ([(0.0, 1.0)], [], 0.0, 0.0),  # b <= a
        ([(0.0, 1.0)], [], 2.0, 1.0),
        ([(-0.0, 1.0), (0.0, 2.0)], [], 0.0, 3.0),  # signed zeros on `a`
        ([(0.0, 1.0), (-0.0, 2.0)], [], -0.0, 3.0),
        ([(0.0, 1.0)] * 1000, [], 0.5, 0.5 + 1e-9),  # one start 1000 times, before `a`
        ([(1e-300, 2e-300), (3e-300, 1.0)], [(0.0, 1e300)], 1.5e-300, 4e-300),
        (
            [(1e15, 1e15 + 1.0), (1e15 + 0.5, 1e15 + 3.0)],
            [],
            1e15 + 0.75,
            1e15 + 0.75000001,
        ),
        ([(s, s + 0.1) for s in range(10000)], [], 9990.05, 9990.0500001),
        ([(0.0, math.inf), (1.0, 2.0)], [], 0.5, 1.5),
    ]
    for spans, live, a, b in cases:
        done = _wire(spans)
        got, walked = spans_average(done, live, a, b), _spans_average_walk(
            done, live, a, b
        )
        assert _bits(got) == _bits(walked), (a, b, got.hex(), walked.hex())


class _Watched(list):
    """A span list that records each slice taken of it."""

    def __init__(self, items, sliced):
        super().__init__(items)
        self.sliced = sliced

    def __getitem__(self, key):
        if isinstance(key, slice):
            self.sliced.append((key.start or 0, len(range(*key.indices(len(self))))))
        return super().__getitem__(key)


def test_the_spans_before_the_window_are_counted_not_copied(monkeypatch):
    monkeypatch.setattr(transfer, "_SPANS_CHECK", False)  # the check walks them
    spans = [(float(s), s + 0.5) for s in range(5000)]
    done, sliced = _wire(spans), []
    walked = _spans_average_walk(done, [], 4990.25, 4990.75)
    done._s, done._e = _Watched(done._s, sliced), _Watched(done._e, sliced)
    assert _bits(spans_average(done, [], 4990.25, 4990.75)) == _bits(walked)
    # Only the window's own spans are copied: at most one start and one end,
    # none of the ~5000 before it.
    assert sliced and all(start >= 4990 and n <= 1 for start, n in sliced), sliced


def test_the_check_computes_the_walk_too_and_raises_on_a_bit_apart(monkeypatch, caplog):
    done = _wire([(0.0, 1.0), (0.5, 2.0)])
    monkeypatch.setattr(transfer, "_SPANS_CHECK", True)
    monkeypatch.setattr(transfer, "_SPANS_COUNT", [0])
    with caplog.at_level(logging.INFO, logger=transfer.__name__):
        spans_average(done, [], 0.25, 1.5)
    assert transfer._SPANS_COUNT == [1]
    assert any(
        r.getMessage().startswith("compass: spans check, pid ")
        and r.getMessage().endswith(", at 1: 1 calls checked equal")
        for r in caplog.records
    )
    walk = transfer._spans_average_walk
    monkeypatch.setattr(
        transfer, "_spans_average_walk", lambda *a: math.nextafter(walk(*a), math.inf)
    )
    with pytest.raises(
        RuntimeError, match=f"{transfer.SPANS_CHECK}: spans_average over"
    ):
        spans_average(done, [], 0.25, 1.5)
