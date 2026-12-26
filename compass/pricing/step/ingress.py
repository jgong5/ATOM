# SPDX-License-Identifier: MIT
"""An encoding ingress in front of a simulated deployment: its hop, priced per
request on the traffic LP's clock.

Behind an encoding ingress (`scripts/compass/encoding_ingress.py`, the C1228
recipe's AgentX front end) each chat request is rendered and tokenized before
the router sees it, and the router then parses a body that carries the
prompt's token ids. A run file's ``ingress`` entry states that hop, and the
traffic LP (`compass_harness.traffic_lp`) prices it as `Ingress` does: a
request reaches the ingress at its send plus the HTTP channel's lookahead,
the time a client run's records start it at, waits there for the first of
``workers`` encode threads to come free, first come first served, holds that
thread `thread_s` of the body's bytes, and reaches the router
``router_per_byte_s * bytes`` after it leaves the thread: the router's parse of
the body the ingress forwards, before it places the request. ``bytes`` is the
body the client sent, the one size a client knows before it sends: the ingress
encodes tokens, and the body it forwards adds their ids, so both terms are per
byte of a corpus whose bytes a token are those of the requests they were
fitted on (AgentX's 3.8). A request that has no body, one aiperf failed before
it sent it, takes no thread and reaches the router at its arrival at the
ingress.

The entry's terms: ``fixed_s`` and ``per_byte_s``, each a non-negative number
of seconds; ``per_byte2_s``, optional, 0 when absent, non-negative seconds a
byte squared: the DeepSeek-V4.1 tokenizer's encode grows faster than its body
past about 100 kB (`compass fit ingress --form solo-quadratic` fits it);
``workers``, the encode threads of all the ingress's processes
(the recipe's 4 x 16), taken as one pool, since the kernel spreads the client's
connections over the processes; ``router_per_byte_s``, optional, 0 when absent;
``bytes``, optional, the client bodies it was fitted over, ``[lo, hi]``; and
``ids``, optional, the form the ingress sent the prompt's ids in, ``json`` (a
JSON list, ``prompt_token_ids``, what a term that states none was fitted
behind) or ``b64`` (ROCm/ATOM #3854's ``prompt_token_ids_b64``, spliced into
the client's body, as the DeepSeek-V4.1-Flash P/D recipe's ingress sends
them). The form moves the forwarded body's bytes a token and how the router
and the servers parse them, so a run file whose ingress sends the other form
is refused (`refuse_other_ids`): a run sends b64 under ``ATOM_FRONT_IDS_B64=1``,
the variable the ingress reads (`scripts/compass/encoding_ingress.py`).
`compass fit ingress` fits one from an ingress's stamps (`compass.pricing.step.fit.ingress`).
The ingress's own refusals (``--queued`` beyond the busy threads answers 503)
are not priced: a simulated ingress takes every request.

A `host_laws` entry states its deployment's ingress as its ``ingress`` term,
which `compass.engines.atom.drive.runfile` writes into the run file, a prefill-decode
run's from its prefill side's entry; a run file with no ``ingress`` sends as
it did before. Only aiperf's traffic LP prices it: `compass.engines.atom.parity.traffic`
and the JIT sweep (`compass.engines.atom.drive.sweep`) send as they did. The module
imports nothing of ATOM's, so an aiperf worker reads it without loading the
engine.
"""

import heapq
import json
import math
import os

from compass.cost.json_file import finite

#: The run-file key and the ``host`` entry's term.
KEY = "ingress"
#: The variable naming a simulated run's run file (`compass.core.runfile.ENV`).
RUN_ENV = "ATOM_COMPASS_RUN"
#: The terms an ``ingress`` entry requires, and those it may state.
REQUIRED = ("fixed_s", "per_byte_s", "workers")
OPTIONAL = ("per_byte2_s", "router_per_byte_s", "bytes", "ids")
#: The forms the prompt's ids go on in, ``json`` where a term states none.
IDS = ("json", "b64")
#: The ingress's switch for b64 ids, which a run's environment states.
IDS_B64_ENV = "ATOM_FRONT_IDS_B64"


def check(entry, where: str = "ingress") -> dict:
    """`entry`, refused unless it is an ``ingress`` entry: `REQUIRED` and any of
    `OPTIONAL`, each seconds a finite non-negative number, ``workers`` a
    positive int, ``bytes`` two non-negative numbers, the lower first."""
    seconds = ("fixed_s", "per_byte_s", "per_byte2_s", "router_per_byte_s")
    hull = entry.get("bytes", [0, 0]) if isinstance(entry, dict) else None
    if not (
        isinstance(entry, dict)
        and set(REQUIRED) <= entry.keys() <= {*REQUIRED, *OPTIONAL}
        and all(_number(entry[k]) for k in seconds if k in entry)
        and type(entry["workers"]) is int
        and entry["workers"] >= 1
        and isinstance(hull, list)
        and len(hull) == 2
        and all(map(_number, hull))
        and hull[0] <= hull[1]
        and entry.get("ids", "json") in IDS
    ):
        raise ValueError(
            f"{where} is {entry!r}; it takes fixed_s and per_byte_s, each a "
            "non-negative number of seconds, workers, a positive count of encode "
            "threads, and, optional, per_byte2_s, non-negative seconds a byte "
            "squared, router_per_byte_s, non-negative seconds, "
            "bytes, the client bodies it was fitted over, [lo, hi], and ids, the "
            f"form of the prompt ids it was fitted behind, one of {IDS}"
        )
    return entry


def ids_of(entry: dict) -> str:
    """The form of prompt ids the term `entry` was fitted behind."""
    return entry.get("ids", "json")


def ids_here() -> str:
    """The form this run's ingress sends prompt ids in: ``b64`` under
    ``ATOM_FRONT_IDS_B64=1``, else ``json``."""
    return "b64" if os.environ.get(IDS_B64_ENV) == "1" else "json"


def refuse_other_ids(entry: dict, where: str = "the ingress term") -> None:
    """Refuse a term fitted behind an ingress that sent the prompt's ids in
    another form than this run's (`ids_here`)."""
    if (fitted := ids_of(entry)) != (here := ids_here()):
        raise ValueError(
            f"{where} was fitted behind an ingress that sent {fitted} prompt ids, "
            f"and this run's sends {here} ({IDS_B64_ENV}="
            f"{os.environ.get(IDS_B64_ENV)!r}): its per-byte seconds price "
            "another body; fit the term behind this run's ingress "
            "(compass fit ingress on its stamps)"
        )


def _number(v) -> bool:
    return type(v) in (int, float) and finite(v) and v >= 0


def stated(run: dict | None) -> dict | None:
    """The ``ingress`` entry the run file `run` states, checked; None for a
    real run or a run file with none."""
    if run is None or run.get(KEY) is None:
        return None
    return check(run[KEY], f"the run file's {KEY}")


def stated_here() -> dict | None:
    """The ``ingress`` entry of the run file `RUN_ENV` names, as `stated`."""
    path = os.environ.get(RUN_ENV)
    if not path:
        return None
    with open(path) as f:
        return stated(json.load(f))


def thread_s(entry, body_bytes: int) -> float:
    """The seconds an encode thread holds a body of `body_bytes`: `entry`'s
    ``fixed_s + per_byte_s * bytes + per_byte2_s * bytes**2``, an entry a dict
    or an `Ingress` (whose `admit` adds the same terms to its start)."""
    terms = entry if isinstance(entry, dict) else vars(entry)
    return (
        terms["fixed_s"]
        + terms["per_byte_s"] * body_bytes
        + terms.get("per_byte2_s", 0) * body_bytes * body_bytes
    )


class Ingress:
    """The ingress's encode threads on the traffic LP's clock.

    `admit` takes the requests in the order the traffic LP stamps them, which
    is the order of their sends and then of their seqs, so a run repeats.
    """

    def __init__(self, entry: dict, lookahead_s: float) -> None:
        # lookahead_s: the HTTP channel's, the client's send to the ingress.
        check(entry)
        self.fixed_s, self.per_byte_s = entry["fixed_s"], entry["per_byte_s"]
        self.per_byte2_s = entry.get("per_byte2_s", 0)
        self.router_per_byte_s = entry.get("router_per_byte_s", 0)
        self.lookahead_s = lookahead_s
        self._free = [-math.inf] * entry["workers"]  # each thread's next free time

    def admit(self, now: float, body_bytes: int | None) -> tuple[float, float]:
        """A request sent at `now` with a body of `body_bytes`, or None for
        none: when it reaches the ingress, its start as the client records it,
        and when it reaches the router."""
        at = now + self.lookahead_s
        if body_bytes is None:
            return at, at
        start = max(at, heapq.heappop(self._free))
        # A linear term adds as it always did, so its runs repeat to the bit.
        done = start + self.fixed_s + self.per_byte_s * body_bytes
        if self.per_byte2_s:
            done += self.per_byte2_s * body_bytes * body_bytes
        heapq.heappush(self._free, done)
        return at, done + self.router_per_byte_s * body_bytes
