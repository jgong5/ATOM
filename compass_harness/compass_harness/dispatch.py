# SPDX-License-Identifier: MIT
"""aiperf's dispatch of the requests it sends at one instant, on the traffic LP's clock (``COMPASS_CLIENT_DISPATCH``).

A real aiperf run does not put a burst on the wire at one instant: its timing manager issues one credit after another,
``credit_gap_s`` apart, each to the next of its worker processes in turn (round-robin), and a worker builds each request's
payload on its own event loop, one after another, before it stamps and sends it: a conversation's first request
(``cold``: its prompt synthesized) takes ``cold.per_byte_s`` a byte of its body, a later one ``warm.per_byte_s``, plus each
regime's ``fixed_s``. So the k-th credit's request leaves at ``max(k x credit_gap_s, its worker's previous send) + build``
(aiperf workers/worker_manager.py:66-84 sizes the pool: 75 % of the CPUs less one, at most
Environment.WORKER.MAX_WORKERS_CAP = 32, environment.py:1562-1567, at most the concurrency; the traffic LP knows the count
it subscribed). `Dispatch.offsets` gives those send offsets for one instant's requests in credit order.

``COMPASS_CLIENT_DISPATCH=<file>``: the fit report a CAL fit wrote (item 52, i52/dispatch_fit52.py on cal2's raw exports),
``{"credit_gap_s": ..., "cold": {"fixed_s": ..., "per_byte_s": ...}, "warm": {...}}``; unset or empty, off: the traffic LP
stamps one instant's requests together, as before. Imports nothing of ATOM's.
"""

import json
import math
import os

ENV = "COMPASS_CLIENT_DISPATCH"


class Dispatch:
    """One client run's dispatch: its terms, and the conversations it has sent so far (a first send is cold)."""

    def __init__(self, terms: dict) -> None:
        def term(x, where):
            if not (isinstance(x, (int, float)) and math.isfinite(x) and x >= 0):
                raise ValueError(f"{ENV}: {where} is {x!r}; it takes non-negative seconds")
            return float(x)

        self.gap = term(terms.get("credit_gap_s"), "credit_gap_s")
        self.build = {}
        for reg in ("cold", "warm"):
            t = terms.get(reg)
            if not isinstance(t, dict):
                raise ValueError(f"{ENV}: {reg} is {t!r}; it takes fixed_s and per_byte_s")
            self.build[reg] = (term(t.get("fixed_s"), f"{reg}.fixed_s"), term(t.get("per_byte_s"), f"{reg}.per_byte_s"))
        self.seen: set = set()

    @classmethod
    def from_env(cls) -> "Dispatch | None":
        path = os.environ.get(ENV) or ""
        if not path:
            return None
        with open(path) as f:
            return cls(json.load(f))

    def offsets(self, sends, workers: int) -> list[float]:
        """Send offsets (s) of one instant's requests `sends` = [(conversation, body bytes or None)] in credit order,
        over `workers` aiperf workers; marks each conversation seen. A request with no body (one aiperf failed before
        it sent it) builds nothing."""
        workers = max(1, int(workers))
        free = [0.0] * workers
        out = []
        for k, (conv, nbytes) in enumerate(sends):
            reg = "warm" if conv in self.seen else "cold"
            self.seen.add(conv)
            fixed, per_byte = self.build[reg]
            build = 0.0 if not nbytes else fixed + per_byte * nbytes
            w = k % workers
            free[w] = max(k * self.gap, free[w]) + build
            out.append(free[w])
        return out


def conversation_of(rank) -> str:
    """The conversation a send ranked `rank` belongs to: `compass_harness.router.send_rank`'s third field (its phase
    index, phase, conversation id, turn, cache-bust marker); refused for a rank of another shape, whose conversation
    this cannot tell (a conversation's first send is the one built cold)."""
    if not (isinstance(rank, tuple) and len(rank) == 5):
        raise ValueError(
            f"{ENV}: a send's rank {rank!r} is not router.send_rank's (phase index, phase, conversation, turn, marker)"
        )
    return rank[2]


def enabled() -> bool:
    """Whether `ENV` names a fit report (workers then report each body's size before they send)."""
    return bool(os.environ.get(ENV))
