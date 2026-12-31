# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_KV_SEND_CARD=<law file>`` (opt-in, on `contention.LAUNCH_RUN`'s law;
unset, nothing changes): a serving prefill stage's KV calls are priced on its
network card by what else is on it.

`transfer.PSLaw` splits one bandwidth among a stage's calls and counts each Store
get or put in flight as so much of a call. On MiniMax-M3.1's CAL records a lone
call has its own ceiling and the calls together another; the rank's own Store
copies leave the calls a fixed share of the card, however many there are of
either; and a call is back only once its thread has the interpreter lock again.
So, from the file's ``send_card`` object:

- a call moves its bytes, from ``c0_s`` after its post, at ``min(solo_bytes_per_s,
  left nic_bytes_per_s / n)``, ``n`` the calls on the wire, itself included, and
  ``left`` 1, or ``left_get`` beside loads of the stage's rank, ``left_put`` beside
  its saves, ``left_both`` beside both;
- its bytes through, it stays on the wire ``return_s min(k, return_k)`` longer,
  ``k`` the stage's send threads that want the lock then (`contention`'s m), one
  more while the main thread launches.

A copy counts from its worker's start to its end: a load's gets, unpacks and
waits, a save's lookups, packs and puts. The Store's head decides it piece by
piece and tells the card each one, a later stage's with the next metadata it sends
there, so a piece can reach a card that has run past its start. It is then played
from where the card stands, in full (`Played`). The Store's own prices
(`transfer.GET_NIC`, `transfer.PUT_NIC`) keep `transfer.PSLaw`."""

from __future__ import annotations

import bisect
import dataclasses
import math
import os
from typing import ClassVar

from compass.cost.json_file import read_json
from compass.engines.atom.kv.contention import _numbers

SEND_CARD = "COMPASS_KV_SEND_CARD"


def send_card_on() -> bool:
    """Whether `SEND_CARD` names a law file."""
    return bool(os.environ.get(SEND_CARD))


@dataclasses.dataclass(frozen=True)
class CardLaw:
    """The law, each field the file's, as the module's docstring names it. A
    stage's fluid reads it as it reads a `transfer.PSLaw`, and `back_s` besides."""

    c0_s: float
    solo_bytes_per_s: float
    nic_bytes_per_s: float
    left_get: float
    left_put: float
    left_both: float
    return_s: float
    return_k: float
    #: The calls take no turns to be posted.
    call_ps_issue_hold_s: ClassVar[float] = 0.0

    @property
    def call_ps_c0_s(self) -> float:
        return self.c0_s

    @classmethod
    def load(cls, path: str) -> CardLaw:
        """The law in the file at `path`; refused where a field is missing,
        malformed or not one of the law's."""
        doc = read_json(path)
        stated = doc.get("send_card") if isinstance(doc, dict) else None
        names = [f.name for f in dataclasses.fields(cls)]
        at, fields = f"{path}: send_card", ", ".join(names)
        if not isinstance(stated, dict) or set(stated) != set(names):
            raise ValueError(f"{at} is {stated!r}, not an object of {fields}")
        law = cls(*_numbers([stated[n] for n in names], len(names), f"{at}'s {fields}"))
        if min(law.solo_bytes_per_s, law.nic_bytes_per_s) <= 0:
            raise ValueError(f"{at}'s rates must be positive: {law}")
        shares = law.left_get, law.left_put, law.left_both
        if min(shares) <= 0 or max(shares) > 1:
            raise ValueError(f"{at}'s shares left must lie in (0, 1]: {law}")
        return law

    def rate(self, calls: int, gets: int = 0, puts: int = 0) -> float:
        """Each call's bytes a second with `calls` on the wire, itself included,
        beside `gets` loads and `puts` saves of the rank."""
        if gets:
            left = self.left_both if puts else self.left_get
        else:
            left = self.left_put if puts else 1.0
        return min(self.solo_bytes_per_s, left * self.nic_bytes_per_s / calls)

    def back_s(self, k: int) -> float:
        """The seconds from a call's last byte to its return, `k` threads wanting
        the lock then."""
        return self.return_s * min(k, self.return_k)


class Played:
    """The rank's Store copies as the card has played them. It counts a kind's
    copies, however many are in service, as one: of the pieces told of a kind it
    plays the time they cover together, once."""

    def __init__(self) -> None:
        #: By kind, the time told so far, as spans in order and apart, and where the
        #: last piece played ends.
        self._told: dict = {}
        self._end: dict = {}

    def place(self, kind: str, start: float, end: float, now: float):
        """``(start, end)`` on a card that has run to `now` of the piece ``[start,
        end]`` of a copy of `kind`: as long as what no piece of its kind has told
        of it, from where that begins, or later once the card and the piece of its
        kind before it are through. None where nothing of it is new."""
        told = self._told.setdefault(kind, [])
        i = bisect.bisect_left(told, start, key=lambda span: span[1])
        j = bisect.bisect_right(told, end, key=lambda span: span[0])
        new, t = [], start
        for a, b in told[i:j]:
            if t < a:
                new.append((t, a))
            t = max(t, b)
        if t < end:
            new.append((t, end))
        if not new:
            return None
        met = [(start, end), *told[i:j]]
        told[i:j] = [(min(a for a, _ in met), max(b for _, b in met))]
        at = max(new[0][0], now, self._end.get(kind, -math.inf))
        self._end[kind] = at + sum(b - a for a, b in new)
        return at, self._end[kind]
