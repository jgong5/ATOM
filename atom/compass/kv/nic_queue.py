"""``COMPASS_STORE_NIC_QUEUE``: a Store read or write of a rank waits for the ones the rank posted before it.

Mooncake's RDMA transport puts the slices of a request on a queue a posting thread and peer path, in arrival order
(``worker_pool.cpp``: ``enqueueSlicesToOwner``), and posts them from its head. A rank reaches its Store owner over its own
network card, so its reads and writes there form one line: a request's first slice goes out once the last slice of the
requests before it has. The model of a request that starts at ``t``:

    begins   = max(t, last end of the rank's reads and writes that started by t)      a write waits for reads only: a rank writes one at a time
    read     = (fixed + chunks x chunk) x (1 + call x n)
    write    = fixed + chunks x (chunk + call_s x n)

``n`` is the stage's KV calls to decode in flight on the same card, averaged over the request's lone time before ``t``, as
`GET_NIC` and `PUT_NIC` read them. The law file names the numbers, one ``chunk_s`` a rank; the wait has none.

A read is priced at its start (`stage_stream.StreamCopies.start_price`), when every request that starts before it has been. A
write's end on the line is its own: the entry's fixed term, which follows a save's last write, holds no card.
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import math
import os

#: The law file (`NicQueueLaw`); unset, nothing changes. It takes the place of the prices of ``COMPASS_STORE_GET_NIC`` and
#: ``COMPASS_STORE_PUT_NIC``, whose hooks and counts of the card's users it needs, and is refused beside ``COMPASS_STORE_PUT_OWNER``.
NIC_QUEUE = "COMPASS_STORE_NIC_QUEUE"


class Line:
    """A rank's Store requests of one kind on its card, ``(start, end)``."""

    def __init__(self) -> None:
        self._v: list = []

    def add(self, start: float, end: float) -> None:
        bisect.insort(self._v, (start, end))

    def last_end(self, t: float) -> float:
        """The last end of the requests that started by `t`; -inf for none. A request is priced before it joins, so one that starts at `t` too was posted first."""
        return max((e for _, e in self._v[: bisect.bisect_right(self._v, (t, math.inf))]), default=-math.inf)

    def forget_before(self, floor: float) -> None:
        """Drop the requests ended before `floor`, in batches: they delay nothing that starts later."""
        if self._v and self._v[0][1] < floor - 5.0:
            self._v = [x for x in self._v if x[1] >= floor]

    def __len__(self) -> int:
        return len(self._v)


@dataclasses.dataclass(frozen=True)
class NicQueueLaw:
    get_fixed_s: float
    get_chunk_s: tuple
    get_call: float
    put_fixed_s: float
    put_chunk_s: tuple
    put_call_s: float

    def __post_init__(self) -> None:
        if len(self.get_chunk_s) != len(self.put_chunk_s) or not self.get_chunk_s:
            raise ValueError("a card queue law states a chunk's read and write time for the same ranks")
        for name, v in dataclasses.asdict(self).items():
            for x in v if isinstance(v, (tuple, list)) else (v,):
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
                    raise ValueError(f"a card queue law's {name} is {x!r}, not finite and non-negative")
        if min(self.get_chunk_s + self.put_chunk_s) <= 0:
            raise ValueError("a card queue law's chunk times must be positive")

    @classmethod
    def load(cls, path: str, world: int) -> NicQueueLaw:
        with open(path) as f:
            doc = json.load(f)
        if doc.get("law") != "STORE_NIC_QUEUE":
            raise ValueError(f"{path} is no STORE_NIC_QUEUE law")
        g, p = doc["get"], doc["put"]
        if g.get("behind_puts") is not True:
            raise ValueError(f"{path}: a read waits for the writes before it (behind_puts), the only form priced here")
        law = cls(float(g["fixed_s"]), tuple(map(float, g["chunk_s"])), float(g["call"]), float(p["fixed_s"]), tuple(map(float, p["chunk_s"])), float(p["call_s"]))
        if len(law.get_chunk_s) != world:
            raise ValueError(f"{path} states {len(law.get_chunk_s)} ranks, the run {world}")
        return law

    def get_lone(self, rank: int, chunks: int, layout: float) -> float:
        return (self.get_fixed_s + chunks * self.get_chunk_s[rank]) * layout

    def put_lone(self, rank: int, chunks: int) -> float:
        return self.put_fixed_s + chunks * self.put_chunk_s[rank]

    def get(self, rank: int, chunks: int, layout: float, t: float, ahead: float, calls: float) -> float:
        """Seconds from `t` to the read's end, the card free of the rank's earlier requests at `ahead`."""
        return max(0.0, ahead - t) + self.get_lone(rank, chunks, layout) * (1.0 + self.get_call * calls)

    def put(self, rank: int, chunks: int, t: float, ahead: float, calls: float) -> float:
        """Seconds from `t` to the write's end."""
        return max(0.0, ahead - t) + self.put_lone(rank, chunks) + chunks * self.put_call_s * calls


def nic_queue_law(world: int) -> NicQueueLaw | None:
    """`NIC_QUEUE`'s law, checked; None unset."""
    path = os.environ.get(NIC_QUEUE, "")
    return NicQueueLaw.load(path, world) if path else None
