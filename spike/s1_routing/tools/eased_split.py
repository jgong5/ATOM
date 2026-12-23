"""eased_split.py: a run's request split (`compass.engines.atom.report.split`) with its one-clock order check eased
to 50 ms: a simulated run's first token can come a few ms before its decode forward's hand-over, and a real run's
across nodes by its clock join's error, which the check refuses. `split_of(run)` reads the run's own
request_split.json where it holds one. Import with PYTHONPATH at a compass checkout."""

import json
import sys
from pathlib import Path

from compass.engines.atom.report import split as splitter

pairwise = splitter.itertools.pairwise


def eased_split(run) -> dict:
    """`run`'s split with the order check eased to 50 ms; ``eased`` counts the requests it let through and the
    largest inversion among them. Only `split`'s own order check counts: its clock join (`_join`) pairs events
    too, and a cross-node pair there runs backwards by design."""
    eased = []

    def counted(items):
        pairs = list(pairwise(items))
        if sys._getframe(1).f_code is splitter.split.__code__ and any(y < x - 1e-9 for (_, x), (_, y) in pairs):
            eased.append(max(x - y for (_, x), (_, y) in pairs))
        return pairs

    splitter.RESOLUTION_S, splitter.itertools.pairwise = 0.05, counted
    try:
        doc = splitter.split(run)
    finally:
        splitter.RESOLUTION_S, splitter.itertools.pairwise = 1e-9, pairwise
    return doc | {"eased": {"requests": len(eased), "max_s": max(eased, default=0.0)}}


def split_of(run) -> dict:
    """`run`'s own split where its request_split.json holds one, else `eased_split`."""
    own = Path(run) / "request_split.json"
    held = json.loads(own.read_text()) if own.exists() else {}
    return held if "requests" in held else eased_split(run)
