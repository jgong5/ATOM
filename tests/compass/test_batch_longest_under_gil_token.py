# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_TOKENIZER_BATCH_LONGEST`` beside ``COMPASS_TOKENIZER_GIL_TOKEN_S``:
a several-item ``encode_batch`` in a station job is charged its term over its
longest item, and of that charge the interpreter lock holds the seconds a
token of every item it hands back, at most the charge itself. With either
switch off its charge is the other's alone. No device, no run."""

from types import SimpleNamespace

import pytest

from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.loop import BATCH_LONGEST_ENV, GIL_TOKEN_ENV

ONE = {"fixed_s": 0.001, "tokens_per_s": 1000.0}  # 1 ms + 1 ms a token
SEVERAL = {"fixed_s": 0.002, "tokens_per_s": 1000.0}


@pytest.fixture
def seen(monkeypatch):
    """Each charge, (seconds, holds the lock), made inside a station job."""
    got = []
    monkeypatch.setattr(
        compass_loop, "charge", lambda d, gil=False: got.append((d, gil))
    )
    monkeypatch.setattr(clock.job, "cur", (None, 0), raising=False)
    compass_loop._encoded.ids = 0
    yield got
    clock.job.cur = None


def _batch(*lengths):
    return lambda *a, **k: [SimpleNamespace(ids=[0] * n) for n in lengths]


@pytest.mark.parametrize(
    "longest, token_s, charged",
    [
        # 2 ms + 200 ms over the longest item; 300 ids x 0.2 ms locked.
        ("1", "0.0002", [(0.142, False), (0.060, True)]),
        # Over all 300 ids: 302 ms, the same 60 ms locked.
        ("0", "0.0002", [(0.242, False), (0.060, True)]),
        # No lock: the longest item's charge whole.
        ("1", "0", [(0.202, False)]),
    ],
    ids=["both", "lock only", "longest only"],
)
def test_a_batch_is_priced_over_its_longest_item_and_locked_over_every_id(
    seen, monkeypatch, longest, token_s, charged
):
    monkeypatch.setenv(BATCH_LONGEST_ENV, longest)
    monkeypatch.setenv(GIL_TOKEN_ENV, token_s)
    compass_loop.wrap_encode_batch(_batch(100, 200), ONE, SEVERAL)(["a", "b"])
    assert seen == [(pytest.approx(d), gil) for d, gil in charged]
    assert compass_loop._encoded.ids == 300


def test_one_item_takes_the_encode_term_either_way(seen, monkeypatch):
    monkeypatch.setenv(BATCH_LONGEST_ENV, "1")
    monkeypatch.setenv(GIL_TOKEN_ENV, "0.0002")
    compass_loop.wrap_encode_batch(_batch(100), ONE, SEVERAL)(["a"])
    assert seen == [(pytest.approx(0.081), False), (pytest.approx(0.020), True)]
