# SPDX-License-Identifier: MIT
"""The spread check on a reading taken on every rank of one symmetric group.

`compass measure memory` publishes each rank's own reading and calls this only
to judge how quiet the machine was. Ranks of a symmetric group do identical
work, so the spread across them measures contamination: 0 MiB at widths 1 and
2, 192 MiB at 4 and 640 MiB at 8 on a quiet machine, against the 50-fold case
of a neighbour holding 152 GB beside a rank's 2.9 GB. `SPREAD_LIMIT` sits well
above the first and far below the second. The check is differential, so it
cannot see contamination common to every rank; `measure memory` also checks the
card quiet before and after its start. A pipeline's stages are not one group:
each holds its own layers, the first the embedding too and the last the LM head,
so `measure memory` checks each stage's ranks apart.
"""

from collections.abc import Mapping, Sequence

from .fields import Field, Kind, check
from .rules import Rule, SpecRefusal

#: The widest cross-rank spread accepted, as a fraction of the smallest reading.
SPREAD_LIMIT = 0.25


def across_ranks(name: str, readings: Mapping[str, float] | Sequence[float]) -> None:
    """Refuse readings no spec could hold, or a spread above `SPREAD_LIMIT`
    across `readings`, one symmetric group's ranks each by its name; a
    sequence's ranks are named by their index (``rank 0``, ...)."""
    if not isinstance(readings, Mapping):
        readings = {f"rank {k}": reading for k, reading in enumerate(readings)}
    for rank, reading in readings.items():
        check(Field(name, Kind.QUANTITY), reading, f"{name}[{rank}]")
    low, high = (pick(readings, key=readings.get) for pick in (min, max))
    spread = (readings[high] - readings[low]) / readings[low]
    if spread > SPREAD_LIMIT:
        raise SpecRefusal(
            Rule.RANK_AGREEMENT,
            f"`{name}` reads {readings[low]!r} on {low} and {readings[high]!r} "
            f"on {high}, of one group's {len(readings)} ranks, a spread of "
            f"{spread:.1%} where this accepts {SPREAD_LIMIT:.1%}",
            "ranks of one symmetric group do identical work, so a spread this "
            "wide is another process on the card rather than the engine; find "
            "what else holds memory there and measure again",
        )
