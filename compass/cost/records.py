# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rules over a recorded run's HTTP intake stamps that the host fits and the
replay share, and over its rank records' prefill token-graph buckets and the
rows each rank sends its DP group's MoE gather."""

import bisect
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

#: A rank record's engine file's prefill token-graph buckets its runner
#: recorded, where it recorded some.
PREFILL_BUCKETS = "prefill_buckets"


def app_call(apps: Sequence[int], read_ns: int) -> int | None:
    """The app call of the request whose body's first read starts at
    `read_ns`, among the sorted app-call starts `apps` of an `INTAKE_RECORD`,
    in ns: the last at or before it, since a simulated frontend's LP clock,
    charged nothing between them, stamps both at one instant; None where none
    is. Any other app call, such as a health probe's, reads no body."""
    k = bisect.bisect_right(apps, read_ns)
    return int(apps[k - 1]) if k else None


def stated_buckets(record, engine: str) -> list | None:
    """The prefill token-graph buckets the rank record `record` (`dp<r>.jsonl`)
    of `engine` states: its engine file's `PREFILL_BUCKETS`, else its host
    key's graph sets' (`features.stated`); None where neither does."""
    from compass.cost import features

    path = Path(record)
    own = path.with_suffix(".engine.json")
    raw = json.loads(own.read_text()) if own.exists() else {}
    if PREFILL_BUCKETS in raw:
        return raw[PREFILL_BUCKETS]
    key = path.with_suffix(".key.json")
    stated = key.exists() and json.loads(key.read_text())
    graphs = features.stated(engine, stated)[1]
    return None if graphs is None else graphs["token"]["prefill"]


def group_rows(ranks: Iterable[list[dict]], buckets, tbo=False) -> dict[int, tuple]:
    """Per step some of `ranks`, one run's rank records as their lines in rank
    order, prefills at and each of them holds, the rows each rank sends its
    DP group's MoE gather, as ATOM's DP sync settles them
    (`DPMetadata.get_sizes_across_dp`): each rank's tokens, a rank with none,
    a dummy, the fewest of the others' and one, two under two-batch overlap
    (`tbo`); or every rank the prefill token-graph bucket of `buckets` the
    group replays (`shape.token_graph_bucket`), a line stating the group
    eager (``group_needs_eager``) or split (``tbo_tokens``) where it runs
    none. With `buckets` None, records that state none (`stated_buckets`),
    a step that may replay one states its rows unknown, ``()``."""
    from compass.cost.shape import token_graph_bucket

    lowest = 2 if tbo else 1
    at = [{s["step"]: s for s in lines} for lines in ranks]
    rows = {}
    for step in set.intersection(*map(set, at)) if at else ():
        lines = [r[step] for r in at]
        held = [s.get("rows") or () for s in lines]
        if all(row[2] for r in held for row in r):
            continue  # every rank decodes, at one height
        own = [
            0 if s["is_dummy_run"] else sum(q for q, *_ in h)
            for s, h in zip(lines, held)
        ]
        if not any(own):
            continue
        split = any(s.get("tbo_tokens") for s in lines)
        refused = any(s.get("group_needs_eager") for s in lines)
        if buckets is None and not (split or refused):
            rows[step] = ()
            continue
        bucket = token_graph_bucket(buckets or (), max(own), split, refused)
        idle = min(min(n for n in own if n), lowest)
        rows[step] = (bucket,) * len(own) if bucket else tuple(n or idle for n in own)
    return rows
