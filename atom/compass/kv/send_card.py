# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SEND_CARD=<law file>`` (opt-in, with `launch_run.LAUNCH_RUN`'s contention law; unset, nothing changes): the card
a serving P stage writes its KV on, as the records of its calls show it.

`transfer.PSLaw` splits a stage's card among its calls and counts a Store get as 1.5 and a put as 0.5 of a call. On
MiniMax-M3.1's CAL records (seven folds at c160 and c120, four stages) the card carries a smaller share beside the rank's own
Store copies, whatever the number of calls, and a call whose bytes are through is back only once its worker has the process's
lock again. So, all from the law file:

- a call moves its bytes, after ``c0_s``, at ``min(R, left x C / n)``, ``n`` the calls on the card and ``left`` 1, or what is
  left beside a get (``left_get``), a save (``left_put``) or both (``left_both``) of the stage's rank in service;
- it is on the wire ``return_s x min(k, return_k)`` longer, ``k`` the send workers that ask for the lock then, plus one while
  the main thread launches (`contention`).

The copies count from their worker's start to their end (a load's gets, unpacks and waits, a save's lookups, packs and puts),
as the records stamp them. The Store's head decides them piece by piece and a later stage learns of them with the head's
metadata, up to a few steps after its fluid has passed them: each piece is played back in full, at its own time where the fluid
has not reached it, else from where the fluid is (`Played`). The Store's own prices (`transfer.GET_NIC`, `transfer.PUT_NIC`)
keep `transfer.PSLaw`. Importing this module loads no third-party package."""

from __future__ import annotations

import bisect
import dataclasses
import json
import math
import os

SEND_CARD = "COMPASS_KV_SEND_CARD"
#: The law file's object.
FIELD = "send_card"


def send_card_on() -> bool:
    """`SEND_CARD` names a law file."""
    return os.environ.get(SEND_CARD, "") not in ("", "0")


@dataclasses.dataclass(frozen=True)
class CardLaw:
    """The module's docstring; `call_ps_c0_s`, `call_ps_issue_hold_s` and `rate` as `transfer.PSLaw`'s, for `transfer.NicPS`."""

    call_ps_c0_s: float
    solo_bytes_per_s: float
    nic_bytes_per_s: float
    left_get: float
    left_put: float
    left_both: float
    return_s: float
    return_k: int
    call_ps_issue_hold_s: float = 0.0

    def __post_init__(self) -> None:
        v = (self.call_ps_c0_s, self.solo_bytes_per_s, self.nic_bytes_per_s, self.left_get, self.left_put, self.left_both, self.return_s, self.return_k)
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in v):
            raise ValueError(f"{FIELD}: finite numbers, none negative, not {v}")
        if min(self.solo_bytes_per_s, self.nic_bytes_per_s) <= 0 or not all(0 < x <= 1 for x in (self.left_get, self.left_put, self.left_both)):
            raise ValueError(f"{FIELD}: the rates must be positive and the shares left in (0, 1]: {v}")

    @classmethod
    def load(cls, path: str) -> CardLaw:
        """The law in the JSON file at `path` (its `FIELD` object; every field stated or refused)."""
        with open(path) as f:
            doc = json.load(f)
        law = doc.get(FIELD) if isinstance(doc, dict) else None
        names = dict(c0_s="call_ps_c0_s", solo_bytes_per_s="solo_bytes_per_s", nic_bytes_per_s="nic_bytes_per_s", left_get="left_get", left_put="left_put", left_both="left_both", return_s="return_s", return_k="return_k")
        if not isinstance(law, dict) or set(law) != set(names):
            raise ValueError(f"{path}: {FIELD} must state {', '.join(names)}")
        return cls(**{names[k]: v for k, v in law.items()})

    def rate(self, calls: int, gets: int = 0, puts: int = 0) -> float:
        """Each call's bytes per second with `calls` calls (itself included) on the card, `gets` / `puts` of the rank's copies in service."""
        left = (self.left_both if puts > 0 else self.left_get) if gets > 0 else (self.left_put if puts > 0 else 1.0)
        return min(self.solo_bytes_per_s, self.nic_bytes_per_s * left / max(1, calls))

    def back_s(self, k: int) -> float:
        """The seconds from a call's last byte to its worker's next line, with `k` asking for the lock."""
        return self.return_s * min(max(k, 0), self.return_k)


class Played:
    """A rank's Store copies as its card's fluid takes them: `place` gives where the piece ``[start, end]`` of a copy of `kind`
    lies on it. Of each kind the union counts (what was told before is not told twice, a piece that fills a hole left before counts:
    a rank's workers are told one by one, `host_rest`'s candidate, 2026-12-24); a piece the fluid has reached is played from
    there, in full, after the pieces of its kind before it."""

    def __init__(self) -> None:
        self._told: dict = {}
        self._end: dict = {}
        self.late = 0
        self.late_s = 0.0

    def place(self, kind: str, start: float, end: float, fluid: float):
        told = self._told.setdefault(kind, [])  # the union told, sorted, apart
        i = bisect.bisect_left(told, start, key=lambda x: x[1])  # the first told span that ends at `start` or later
        new, a, j = 0.0, start, i
        first = None
        while a < end:
            b = min(end, told[j][0]) if j < len(told) else end
            if b > a:
                first = a if first is None else first
                new += b - a
            if j == len(told) or told[j][0] >= end:
                break
            a, j = max(a, told[j][1]), j + 1
        if new <= 0.0:
            return None
        k = j + 1 if j < len(told) and told[j][0] <= end else j
        told[i:k] = [(min([start, *(x[0] for x in told[i:k])]), max([end, *(x[1] for x in told[i:k])]))]
        s = max(first, fluid, self._end.get(kind, -math.inf))
        if s > first:
            self.late += 1
            self.late_s += s - first
        self._end[kind] = s + new
        return s, s + new
