# SPDX-License-Identifier: MIT
"""The sizing estimate: whether a P/D deployment of one shape pair stays
stable on an AgentX workload at one concurrency, the smallest stable GPU
count N*, and the deployments each round of simulations takes near it.

The inputs (`Inputs`) are plain values, each with its source (`Given`). A
deployment of x prefill and y decode instances (`Search.row`) sends the
replay's lanes to the prefill caches its policy places them on, at the
capacities the inputs give, and takes the request rate to its fixed point:
lam = C / (Z + S), S = TTFT0 + OSL x ITL(b), TTFT0 the mean request's
computed tokens at mu_P, b the requests decoding on a decode rank. Each check
is a value over its bound (`BOUNDS`); the one with the largest ratio binds;
a deployment is stable when no ratio passes 1.

- Prefill load: each instance's computed tokens a second over mu_P, each
  cache's requests at its own mean ISL and hit.
- Prefill working set, where a cache keeps its sessions (one an instance
  under a policy that keeps them, or the side's one shared cache): its
  sessions times its mean ISL over its capacity. A cache's capacity is the
  instance's KV, its CPU tier and an even share of the Store, a tier
  counting only where the working set it serves is at most `TIER_SHARE` of
  it; a spreading side whose Store counts is one cache.
- Decode slots and KV: the requests decoding an instance over its slots, and
  their contexts, the mean ISL plus OSL, over its KV.
- Decode admission, when the decode side admits by credit: the rate a decode
  instance admits times a request's hold over its credits. The credits are
  the admitted fraction of its KV over the mean ISL plus the reserved
  tokens; the hold is the transfer of the context it does not hold, its hit
  at a cache per DP rank of the KV the KV bound and the fraction leave,
  plus TTFT0. The decode policy places sessions on instances, and on DP
  ranks too under the router's ``--dp-aware``; else an instance's ranks take
  its requests as its ``--dp-load-balance`` does, at random under a
  `BALANCED` strategy, any other refused by name.

N* is the first GPU count holding a stable deployment, in order of GPUs, ties
by fewer prefill instances, at most C instances a side. `Search.plan` gives
each round: the first, the stable deployments at N* and their neighbours one
instance smaller and larger; each later one, from stated outcomes, the
pivot's one-smaller deployments not yet simulated, its bracket, and once a
search the step up; at most `POINTS` in all. The pivot (`Search.pivot`) is
the smallest simulated deployment meeting the SLO, in N*'s order, read again
after each round. It reads nothing of ATOM.

`Cell` searches one concurrency within a budget of GPUs and nodes across
pairs, each its `Search`: each deployment placed on the budget's nodes
judged by `Search.row` and bounded (`bounds`); the levels, the GPU counts
holding a deployment within the stability margin; the walk over them, each
round from the outcomes its caller states: first the estimate's three, then
one level a round, those holding a side not yet taken first, climbing at the
ceiling's pace while no point meets the SLO and descending from the least
level holding one that does, skipping a level or a deployment only by a bound
or past the stability margin, at most `CELL_POINTS` in all; and what it
simulated and why each other was not, and where it stopped at the ceiling,
each open deployment by its bound and each level's counts. A cell below
`bounds.BOUNDED_FROM`, or holding a simulated point whose client is not the
margins', skips nothing by the closed-loop or the estimate's bound
(`Cell.unbound`). It names no answer.

`main`, the backtest, holds the estimate to recorded step-roofline grid
points, importing the ATOM part, `size_inputs`, when it runs:

    python -m compass.tools.advice.size --backtest DIR... --points FILE \
        --store GRID TASK [--store GRID TASK]... --out OUT

DIR holds a grid's summaries, a JSON row a point; FILE lists the points
counted, ``{model: {shape pair: [tag, ...]}}``, each rebuilt as it ran
(`configuration`); each shape pair starts once from the copy ``--store``
names of its grid's store (`_pair`). It prints the points called right and
the (model, concurrency) groups whose smallest stable GPU count matches, each
over its total, then each wrong point with its checks and the rows not
counted; OUT gets the starts and ``backtest.json``.
"""

import argparse
import heapq
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from compass.cost import node
from compass.tools.advice import bounds, layouts, replay

PROG = "python -m compass.tools.advice.size"

#: Each check's bound, the requirement's (#4881): the prefill load's fitted
#: on the step-roofline grid points, the others its prototype's.
BOUNDS = {
    "prefill load": 0.5,
    "prefill working set": 1.0,
    "decode slots": 0.9,
    "decode KV": 0.9,
    "decode admission": 0.8,
}
#: A CPU tier counts as cache only where the working set it serves is at most
#: this share of its capacity.
TIER_SHARE = 0.5
#: The stable deployments at N* the first round takes, the points a shape
#: pair and concurrency simulates at most.
AT_NSTAR = 3
POINTS = 8
#: The deployments a cell's level round or the frontier takes, the points a
#: cell simulates at most.
AT_LEVEL = 3
CELL_POINTS = 12
#: ATOM's ``--dp-load-balance`` strategies that pick a DP rank by load
#: alone, so an instance's ranks take its sessions' requests at random.
BALANCED = ("round_robin", "least_requests", "least_tokens")
#: The fixed point stops when an iteration moves the requests decoding by
#: less than this share, or after `ITERATIONS`.
TOLERANCE = 1e-9
ITERATIONS = 1000


class Given(NamedTuple):
    """An input's value and where it came from."""

    value: Any
    source: str


class Side(NamedTuple):
    """An instance of one side, each field a `Given`: the tokens its KV pool
    holds, the requests it runs at once, its DP ranks and its GPUs."""

    kv: Given
    slots: Given
    dp: Given
    gpus: Given


class Inputs(NamedTuple):
    """One shape pair's inputs at one concurrency, each a `Given`."""

    prefill: Side
    decode: Side
    #: mu_P: the tokens a second a prefill instance computes.
    mu: Given
    #: ITL(b): the seconds an output token takes on a decode rank running b
    #: rows, for b from 1 up to the rank's slots.
    itl: Given
    prefill_policy: Given
    decode_policy: Given
    #: The router's ``cache_threshold``.
    threshold: Given
    #: The tokens a prefill instance's CPU tier holds and the tokens of the
    #: Store the prefill side shares, 0 for none.
    tier: Given
    store: Given
    #: ``pd_admission``'s ``(max_pending_kv_fraction,
    #: num_reserved_decode_tokens)``, None when the decode side admits freely.
    admission: Given
    #: A context's transfer from prefill to decode: ``(seconds, seconds a
    #: token)``.
    transfer: Given
    #: Where a decode instance's requests go among its DP ranks: the
    #: router's ``--dp-aware``, which places a rank as an instance, else the
    #: decode side's ``--dp-load-balance``.
    dp_aware: Given
    dp_load_balance: Given
    #: The replay's lanes at the concurrency, a `replay.Lanes`.
    lanes: Given


class Row(NamedTuple):
    """One deployment judged: its instances a side, its GPUs, the prefill
    side's hit, the request rate, each check's value over its bound and the
    check that binds."""

    prefill: int
    decode: int
    gpus: int
    hit: float
    rate: float
    ratios: dict
    binds: str

    @property
    def stable(self):
        return self.ratios[self.binds] <= 1


class Planned(NamedTuple):
    """A deployment a round takes, ``(prefill, decode)``, and why."""

    deployment: tuple
    why: str


def _name(deployment):
    return "{}P{}D".format(*deployment)


def named(point: dict, deployment) -> str:
    """The name of the P/D point a round plans at `deployment`, ``(prefill,
    decode)``, for the pd point `point`: ``<candidate>-<x>p<y>d-c<n>``."""
    x, y = deployment
    return f"{point['candidate']}-{x}p{y}d-c{point['concurrency']}"


def probe(*lanes):
    """The size probe's workload values, by concurrency: the mean first-turn
    prompt, and each decode row's context, the lanes' mean ISL plus half
    their mean OSL."""
    return {
        str(one.concurrency): {"prompt": one.prompt, "context": one.isl + one.osl / 2}
        for one in lanes
    }


class Search:
    """One shape pair's search at one concurrency: each deployment judged,
    the replay's caches run once a count of instances, N*, and the rounds
    planned so far."""

    def __init__(self, inputs: Inputs):
        self.inputs = inputs
        self.concurrency = inputs.lanes.value.concurrency
        self.rows = {}
        self.rounds = []
        self._prefill, self._held, self._nstar = {}, {}, None

    def _gpus(self, x, y):
        return x * self.inputs.prefill.gpus.value + y * self.inputs.decode.gpus.value

    def row(self, x, y) -> Row:
        if (x, y) not in self.rows:
            self.rows[(x, y)] = self._judge(x, y)
        return self.rows[(x, y)]

    def nstar(self) -> int:
        """The first GPU count with a stable deployment, judging every one up
        to it. With none of at most C instances a side, refused, naming the
        check that binds at C of each."""
        if self._nstar is None:
            c, heap = self.concurrency, [(self._gpus(1, 1), 1, 1)]
            while heap and not (self._nstar and heap[0][0] > self._nstar):
                g, x, y = heapq.heappop(heap)
                if self.row(x, y).stable and not self._nstar:
                    self._nstar = g
                for d in ((x + 1, y), (x, y + 1)) if x == 1 else [(x + 1, y)]:
                    if max(d) <= c:
                        heapq.heappush(heap, (self._gpus(*d), *d))
            if not self._nstar:
                top = self.row(c, c)
                raise ValueError(
                    f"no deployment of at most {c} instances a side is stable"
                    f" at c{c}: at {_name((c, c))} the {top.binds} binds at"
                    f" {top.ratios[top.binds]:.2f}"
                )
        return self._nstar

    def planned(self) -> list:
        """Each deployment the rounds took, in the order they took it."""
        return [p.deployment for r in self.rounds for p in r]

    def plan(self, met=None) -> tuple:
        """The next round, empty once the search ends. The first takes no
        outcomes; each later one takes `met`, each simulated deployment's
        ``(prefill, decode)`` and whether it met the SLO, None for a coverage
        report, and reads the pivot there (`pivot`)."""
        met = met or {}
        planned = self.planned()
        if not set(met) <= set(planned):
            raise ValueError(
                f"outcomes of {sorted(set(met) - set(planned))}: each outcome names"
                " a planned deployment"
            )
        if not self.rounds:
            n = self.nstar()
            at = [r for r in self.rows.values() if r.gpus == n and r.stable]
            at = sorted(at, key=lambda r: max(r.ratios.values()))[:AT_NSTAR]
            at = [(r.prefill, r.decode) for r in at]
            new = [(d, "stable at N*") for d in at]
            new += [(s, "one smaller") for d in at for s in self.smaller(*d)]
            new += [(s, "one larger") for d in at for s in self._larger(*d)]
        else:
            pivot = self.pivot(met)
            new = [(s, "bracket") for s in self.smaller(*pivot)] if pivot else []
            if self._steps(met, pivot):
                top = max(self._gpus(*d) for d in met)
                tops = (
                    [pivot]
                    if pivot
                    else [d for d in planned if d in met and self._gpus(*d) == top]
                )
                new += [(s, "step up") for d in tops for s in self._larger(*d)]
        taken = []
        for d, why in new:
            if (
                len(planned) + len(taken) < POINTS
                and d not in planned
                and d not in [t.deployment for t in taken]
            ):
                self.row(*d)
                taken.append(Planned(d, why))
        if taken:
            self.rounds.append(tuple(taken))
        return tuple(taken)

    def pivot(self, met) -> tuple | None:
        """The smallest deployment of `met` that met the SLO, in N*'s order:
        by GPUs, ties by fewer prefill instances; None where none did."""
        meeting = [d for d, ok in met.items() if ok]
        return min(meeting, key=lambda d: (self._gpus(*d), d[0]), default=None)

    def bracket(self, met) -> list:
        """Each one-smaller deployment of the pivot of `met` that was not
        simulated, or is a coverage report, and why; none when the pivot is
        bracketed, each one-smaller deployment missing the SLO or not
        existing."""
        return [
            (d, "not simulated" if d not in met else "a coverage report")
            for d in self.smaller(*self.pivot(met))
            if met.get(d) is not False
        ]

    def edge(self, met) -> bool:
        """Whether the pivot of `met` is at the top edge: among the simulated
        points with the most GPUs, and no step up left."""
        if (pivot := self.pivot(met)) is None:
            return False
        left = POINTS - len(self.planned())
        top = max(self._gpus(*d) for d in met)
        return self._gpus(*pivot) == top and (self._stepped() or not left)

    def record(self) -> dict:
        """Each input's value and source, each judged deployment's row, N*
        and each round's deployments and why, each value plain."""
        given = {}
        for field, value in self.inputs._asdict().items():
            if isinstance(value, Side):
                given.update({f"{field} {k}": v for k, v in value._asdict().items()})
            elif field == "lanes":
                lanes, source = value
                given |= {
                    "Z": Given(lanes.idle, source),
                    "ISL": Given(lanes.isl, source),
                    "OSL": Given(lanes.osl, source),
                }
            else:
                given[field] = value
        rows = sorted(self.rows.values(), key=lambda r: (r.gpus, r.prefill))
        return {
            "concurrency": self.concurrency,
            "inputs": {k: {"value": v, "source": s} for k, (v, s) in given.items()},
            "rows": [
                {"deployment": _name(r[:2]), **r._asdict(), "stable": r.stable}
                for r in rows
            ],
            "nstar": self._nstar,
            "rounds": [[[_name(p.deployment), p.why] for p in r] for r in self.rounds],
        }

    def smaller(self, x, y) -> list:
        """The deployments one instance smaller than ``(x, y)`` that exist,
        both counts at least 1."""
        return [d for d in ((x - 1, y), (x, y - 1)) if min(d) >= 1]

    def _larger(self, x, y):
        return [d for d in ((x + 1, y), (x, y + 1)) if max(d) <= self.concurrency]

    def _stepped(self):
        return any(p.why == "step up" for r in self.rounds for p in r)

    def _steps(self, met, pivot):
        """Whether this round takes the step up: the first time the pivot is
        among the simulated points with the most GPUs, or none met the SLO."""
        if self._stepped() or not met:
            return False
        top = max(self._gpus(*d) for d in met)
        return pivot is None or self._gpus(*pivot) == top

    def _caches(self, x):
        """The prefill side's caches at x instances, their capacities, and
        whether one cache stands for every instance."""
        if x not in self._prefill:
            i = self.inputs
            lanes, kv, tier, store = (
                i.lanes.value,
                i.prefill.kv.value,
                i.tier.value,
                i.store.value,
            )
            policy, threshold = i.prefill_policy.value, i.threshold.value
            bare = replay.caches(lanes, [kv] * x, policy, threshold)
            tiers = [
                tier if c.requests and c.sessions * c.isl <= TIER_SHARE * tier else 0
                for c in bare
            ]
            shares = store and lanes.concurrency * lanes.isl <= TIER_SHARE * store
            shared = bool(shares) and not replay.keeps(policy, threshold)
            if shared:
                capacities = [x * kv + sum(tiers) + store]
            else:
                capacities = [kv + t + (store / x if shares else 0) for t in tiers]
            caches = bare
            if capacities != [kv] * x:
                caches = replay.caches(lanes, capacities, policy, threshold)
            self._prefill[x] = caches, capacities, shared
        return self._prefill[x]

    def _decode_hit(self, y):
        """The decode side's hit at y instances, a cache a DP rank, each the
        KV share running requests and the pending reserve leave."""
        if y not in self._held:
            i = self.inputs
            lanes, dp, fraction = i.lanes.value, i.decode.dp.value, i.admission.value[0]
            share = max(BOUNDS["decode KV"] - fraction, 0) * i.decode.kv.value / dp
            policy, threshold = i.decode_policy.value, i.threshold.value
            ranked = dp > 1 and not i.dp_aware.value
            if ranked and i.dp_load_balance.value not in BALANCED:
                raise ValueError(
                    f"decode --dp-load-balance {i.dp_load_balance.value}: the"
                    " estimate places requests on DP ranks by the router's"
                    f" --dp-aware or {', '.join(BALANCED)} alone"
                )
            if ranked and replay.keeps(policy, threshold):
                kept = [[] for _ in range(y)]
                for e in lanes.events:
                    kept[replay.placed(e.lane, lanes.concurrency, y)].append(e)
                caches = [
                    c
                    for events in kept
                    for c in replay.caches(
                        lanes._replace(events=tuple(events)), [share] * dp, "random", 0
                    )
                ]
            else:
                caches = replay.caches(lanes, [share] * (y * dp), policy, threshold)
            self._held[y] = sum(c.hits for c in caches) / sum(c.tokens for c in caches)
        return self._held[y]

    def _judge(self, x, y) -> Row:
        i = self.inputs
        caches, capacities, shared = self._caches(x)
        requests = sum(c.requests for c in caches)
        tokens = sum(c.tokens for c in caches)
        computed = tokens - sum(c.hits for c in caches)
        mu, isl, osl = i.mu.value, tokens / requests, i.lanes.value.osl
        ttft0 = computed / requests / mu
        rate, decoding = self._fixed_point(ttft0, y)
        each = x if shared else 1
        ratios = {
            "prefill load": max(
                rate * (c.tokens - c.hits) / requests / (each * mu) for c in caches
            )
        }
        if shared or replay.keeps(i.prefill_policy.value, i.threshold.value):
            ratios["prefill working set"] = max(
                c.sessions * c.isl / cap
                for c, cap in zip(caches, capacities)
                if c.requests
            )
        ratios["decode slots"] = decoding / i.decode.slots.value
        ratios["decode KV"] = decoding * (isl + osl) / i.decode.kv.value
        if i.admission.value:
            fraction, reserved = i.admission.value
            fixed, per_token = i.transfer.value
            hold = fixed + isl * (1 - self._decode_hit(y)) * per_token + ttft0
            credits = fraction * i.decode.kv.value / (isl + reserved)
            ratios["decode admission"] = rate / y * hold / credits
        ratios = {k: v / BOUNDS[k] for k, v in ratios.items()}
        binds = max(ratios, key=ratios.get)
        return Row(x, y, self._gpus(x, y), 1 - computed / tokens, rate, ratios, binds)

    def _fixed_point(self, ttft0, y):
        """The request rate and the requests decoding a decode instance:
        from none decoding, each iteration prices ITL at the rows the last
        gave a rank, linear between the table's row counts, its first below
        one row and its last past them, which a rank never runs more than.
        With ITL not falling as rows grow, the rows rise to the fixed point."""
        i = self.inputs
        lanes, table, dp = i.lanes.value, i.itl.value, i.decode.dp.value
        decoding = 0.0
        for _ in range(ITERATIONS):
            itl = float(np.interp(decoding / dp, range(1, len(table) + 1), table))
            rate = lanes.concurrency / (lanes.idle + ttft0 + lanes.osl * itl)
            last, decoding = decoding, rate * lanes.osl * itl / y
            if abs(decoding - last) <= TOLERANCE * decoding:
                break
        return rate, decoding


class Taken(NamedTuple):
    """A deployment a cell's round takes: its pair, ``(prefill, decode)``,
    and why."""

    pair: str
    deployment: tuple
    why: str


class Cell:
    """One concurrency's search within a budget, across pairs: each pair's
    deployments its nodes place judged and bounded, the levels, and the
    rounds planned so far, at most `CELL_POINTS` points."""

    def __init__(self, searches: dict, sides: dict, budget: dict, margins=None):
        """`searches`, each pair's `Search` at one concurrency, and `sides`,
        each its layouts' names a side, by its name; `budget` its ``gpus``,
        ``nodes`` and ``count_per_node``; `margins` those in force by name,
        `bounds.MARGINS` or wider ones. Each deployment of at most C
        instances a side whose instances `layouts.place` places is judged."""
        self.searches, self.sides, self.budget = searches, sides, budget
        self.margins = bounds.MARGINS if margins is None else margins
        first = next(iter(searches.values()))
        self.concurrency, self.lanes = first.concurrency, first.inputs.lanes.value
        self.rounds, self.placed, self._cut = [], {}, []
        gpus, nodes = budget["gpus"], (budget["nodes"], budget["count_per_node"])
        for pair, search in searches.items():
            wide = search.inputs.prefill.gpus.value, search.inputs.decode.gpus.value
            for x in range(1, self.concurrency + 1):
                y = 1
                # One more instance never fits where these did not.
                while y <= self.concurrency and (
                    where := layouts.place(wide[0], x, wide[1], y, *nodes, gpus)
                ):
                    search.row(x, y)
                    self.placed[(pair, (x, y))] = where
                    y += 1
                if y == 1:
                    break
        within = [
            k for k in self.placed if bounds.within(self.bound(k).ratio, self.margins)
        ]
        self.levels = sorted({self.row(k).gpus for k in within})
        self.frontier = [] if self.levels else self._frontier()
        #: The walk's order: each deployment within the stability margin.
        self._walk = sorted(within, key=self._order)

    def row(self, key) -> Row:
        pair, deployment = key
        return self.searches[pair].row(*deployment)

    def throughput(self, key) -> float:
        """The estimated throughput per GPU of the deployment at `key`, its
        request rate times the mean ISL plus OSL over its GPUs."""
        lanes, row = self.searches[key[0]].inputs.lanes.value, self.row(key)
        return row.rate * (lanes.isl + lanes.osl) / row.gpus

    def bound(self, key) -> bounds.Bound:
        """The bounds of the deployment at `key` under the margins in force,
        and its binding check's ratio."""
        r = self.row(key)
        ratio = r.ratios[r.binds]
        return bounds.bound(
            self.lanes, r.gpus, self.throughput(key), ratio, self.margins
        )

    def named(self, key) -> str:
        """The P/D point of the deployment at `key`, ``(pair, (x, y))``."""
        return named({"candidate": key[0], "concurrency": self.concurrency}, key[1])

    def planned(self) -> list:
        """Each deployment the rounds took, ``(pair, (x, y))``, in order."""
        return [(t.pair, t.deployment) for r in self.rounds for t in r]

    def plan(self, outcomes=None) -> tuple:
        """The next round, empty once the search ends, from `outcomes`, each
        simulated deployment's ``(meets, throughput per GPU, client)`` by
        ``(pair, (x, y))``: whether it met the SLO with no refusal, and the
        aiperf version its client export states, None where it states none.
        With a level, the first round takes the first `AT_LEVEL` open
        deployments in the walk's order: within the stability margin, not
        simulated, and bound above B* (`best`'s throughput per GPU) or with no
        B* yet, any where neither bound holds (`unbound`); each later one up
        to `AT_LEVEL` of one level (`_level_round`). With none, the first
        round takes the frontier's nearest to stable, each later one B*'s
        point's one-smaller deployments in its pair, its bracket."""
        outcomes, planned = outcomes or {}, self.planned()
        if not set(outcomes) <= set(planned):
            raise ValueError(
                f"outcomes of {sorted(set(outcomes) - set(planned))}: each outcome"
                " names a planned deployment"
            )
        if self.levels and self.rounds:
            new = self._level_round(outcomes)[:AT_LEVEL]
        elif self.levels:
            three = self._open(outcomes)[:AT_LEVEL]
            new = [(k, f"{self._level(k)}, the estimate's three") for k in three]
        elif not self.rounds:
            new = [(k, "the frontier") for k in self.frontier[:AT_LEVEL]]
        elif best := self.best(outcomes):
            pair, deployment = best
            why = f"the bracket of {self.named(best)}"
            new = [((pair, d), why) for d in self.searches[pair].smaller(*deployment)]
        else:
            new = []
        taken = []
        for k, why in new:
            if k in planned or k in [(t.pair, t.deployment) for t in taken]:
                continue
            if len(planned) + len(taken) >= CELL_POINTS:
                self._cut.append(k)
                continue
            taken.append(Taken(*k, why))
        if taken:
            self.rounds.append(tuple(taken))
        return tuple(taken)

    def best(self, outcomes) -> tuple | None:
        """B*'s point: the simulated deployment meeting the SLO with no
        refusal with the most throughput per GPU in `outcomes`, a tie to the
        one simulated first; None where none met."""
        order = self.planned()
        meeting = [k for k in order if outcomes.get(k, (False, None, None))[0]]
        return max(
            meeting,
            key=lambda k: (outcomes[k][1] or 0.0, -order.index(k)),
            default=None,
        )

    def record(self, outcomes) -> dict:
        """Each pair's `Search.record`, the levels, each round's points and
        why, each simulated deployment with its layouts, counts, GPUs of the
        budget, placement and checks, each judged one not simulated with why
        and, within the stability margin, its bounds; B*'s point, each level
        its closed-loop bound skips, each simulated point passing a bound of
        its own, the ceiling where the walk stopped at it (`_ceiling`), and
        the margins in force, from `outcomes`, each value plain; no point's
        metric; `bounded`, a cell not bounded skipping no level and passing no
        bound, and ``unbound``, why not (`unbound`)."""
        planned, budget, lanes = self.planned(), self.budget, self.lanes
        best, star = self.best(outcomes), self._star(outcomes)
        unbound = self.unbound(outcomes)
        violations = [] if unbound else self._violations(outcomes)
        passed = {v["bound"] for v in violations}
        margin = self.margins["closed-loop"].value
        skipped = [
            {
                "gpus": g,
                "C": self.concurrency,
                "Z": lanes.idle,
                "ISL": lanes.isl,
                "OSL": lanes.osl,
                "margin": margin,
                "bound": bounds.closed_loop(lanes, g, margin),
                "best": self.named(best),
                "unproven": "closed-loop" in passed,
            }
            for g in self.levels
            if star is not None and bounds.closed_loop(lanes, g, margin) <= star
        ]
        stopped = bool(self.levels) and len(planned) >= CELL_POINTS
        return {
            "concurrency": self.concurrency,
            "budget": {k: budget[k] for k in ("gpus", "nodes", "count_per_node")},
            "pairs": {pair: s.record() for pair, s in self.searches.items()},
            "levels": self.levels,
            "rounds": [
                [[self.named((t.pair, t.deployment)), t.why] for t in r]
                for r in self.rounds
            ],
            "simulated": [self._shown(k) for k in planned],
            "not_simulated": [
                self._shown(k) | self._passed(k, best, star, passed, unbound)
                for k in sorted(self.placed, key=self._order)
                if k not in planned
            ],
            "none_meets": best is None,
            "best": None if best is None else self.named(best),
            "skipped_levels": skipped,
            "violations": violations,
            "ceiling": self._ceiling(outcomes) if stopped else None,
            "margins": {k: m._asdict() for k, m in self.margins.items()},
            "bounded": unbound is None,
            "unbound": unbound,
        }

    def unbound(self, outcomes) -> str | None:
        """Why neither the closed-loop nor the estimate's bound skips anything
        at `outcomes`, None where both may: the cell is below
        `bounds.BOUNDED_FROM`, or a simulated point's client, the aiperf
        version its export states, is none or not the client both margins
        were measured over, naming the versions those points ran beside the
        margins', or the first point stating none."""
        if self.concurrency < bounds.BOUNDED_FROM:
            return f"below c = {bounds.BOUNDED_FROM}"
        held = {self.margins[n].client for n in ("closed-loop", "estimate")}
        other = {k: o[2] for k, o in outcomes.items() if o[2] is None or {o[2]} != held}
        theirs = f"the margins' {self.margins['closed-loop'].client}"
        if none := [k for k, ran in other.items() if ran is None]:
            return f"with {self.named(none[0])} stating no aiperf version, {theirs}"
        if other:
            return f"under aiperf {' and '.join(sorted(set(other.values())))}, {theirs}"
        return None

    def _shown(self, key) -> dict:
        r, (x, y) = self.row(key), key[1]
        return {
            "point": self.named(key),
            "pair": key[0],
            "layouts": self.sides[key[0]],
            "counts": {"prefill": x, "decode": y},
            "gpus": r.gpus,
            "placement": self.placed[key],
            "ratios": r.ratios,
            "binds": r.binds,
            "stable": r.stable,
        }

    def _star(self, outcomes) -> float | None:
        """B* as the bounds hold it: the throughput per GPU of `best`'s
        point, None with none or where neither bound holds (`unbound`)."""
        best = self.best(outcomes)
        if best is None or self.unbound(outcomes):
            return None
        return outcomes[best][1] or 0.0

    def _open(self, outcomes) -> list:
        """The walk's deployments not simulated whose bound is above B*, or
        each with no B*, in its order."""
        star, planned = self._star(outcomes), self.planned()
        return [
            k
            for k in self._walk
            if k not in planned and (star is None or self.bound(k).least > star)
        ]

    def _level_round(self, outcomes) -> list:
        """A later round's open deployments, each with why: its level, the
        rule that chose the level, and the sides it tries. The round takes
        one level's, those holding a side not yet taken first (`_untried`).
        While no simulated point meets the SLO the level climbs: of the n
        levels above the greatest level taken that hold an open deployment,
        the one at place ceil(n / r) from the lowest, r the rounds the
        ceiling leaves, so the largest comes within it; with none above, the
        largest level holding one. Once one meets, it descends: the greatest
        level holding an open deployment below the least level holding a
        meeting point; with none, every open deployment in the estimate's
        order."""
        opened, planned = self._open(outcomes), self.planned()
        if not opened or len(planned) >= CELL_POINTS:
            return []
        levels = sorted({self.row(k).gpus for k in opened})
        met = [self.row(k).gpus for k, o in outcomes.items() if o[0]]
        if met:
            below = [g for g in levels if g < min(met)]
            if not below:
                return [(k, f"{self._level(k)}, the estimate's order") for k in opened]
            level = below[-1]
            rule = f"the descent below level {min(met)}, the least meeting"
        else:
            top = max(self.row(k).gpus for k in planned)
            above = [g for g in levels if g > top]
            left = -(-(CELL_POINTS - len(planned)) // AT_LEVEL)
            if above:
                level = above[-(-len(above) // left) - 1]
                rule = (
                    f"the climb: {len(above)} open level{'s' * (len(above) > 1)}"
                    f" above level {top}, {left} round{'s' * (left > 1)} left"
                )
            else:
                level = levels[-1]
                rule = f"the climb: none open above level {top}, the largest open"
        at = [k for k in opened if self.row(k).gpus == level]
        return [
            (k, f"{self._level(k)}, {rule}" + _tries(new))
            for k, new in self._untried(at)
        ]

    def _untried(self, keys) -> list:
        """`keys` reordered, each with the sides it tries: first each holding
        a side no deployment taken holds, one earlier in this order counting,
        those sides, then the rest, none, each in its order."""
        taken = {s for k in self.planned() for s in self._sides(k)}
        first, rest = [], []
        for k in keys:
            new = [s for s in self._sides(k) if s not in taken]
            taken.update(new)
            (first if new else rest).append((k, new))
        return first + rest

    def _ceiling(self, outcomes) -> dict | None:
        """Where the walk stopped at `CELL_POINTS` with a deployment open:
        each open deployment's point, its GPUs and its bound, highest first,
        or where neither bound holds (`unbound`) its estimate; and each
        level's simulated points, how many met, how many are open and the
        range of their bounds or estimates. None where none is open."""
        if not (opened := self._open(outcomes)):
            return None
        unbound = self.unbound(outcomes)
        each = "estimate" if unbound else "bound"

        def value(k):
            return self.throughput(k) if unbound else self.bound(k).least

        held = [
            {"point": self.named(k), "gpus": self.row(k).gpus, each: value(k)}
            for k in sorted(opened, key=value, reverse=True)
        ]
        levels = []
        for g in self.levels:
            ran = [k for k in self.planned() if self.row(k).gpus == g]
            at = [o[each] for o in held if o["gpus"] == g]
            levels.append(
                {
                    "gpus": g,
                    "simulated": len(ran),
                    "met": sum(outcomes.get(k, (False, None, None))[0] for k in ran),
                    "open": len(at),
                    f"{each}s": [min(at), max(at)] if at else None,
                }
            )
        return {"points": CELL_POINTS, "open": held, "levels": levels}

    def _sides(self, key) -> tuple:
        """The sides of the deployment at `key`, each a role, its layout and
        its instance count: ``("P", "TP1.PP4", 1)``."""
        pair, (x, y) = key
        layouts = self.sides[pair]
        return ("P", layouts["prefill"], x), ("D", layouts["decode"], y)

    def _violations(self, outcomes) -> list:
        """Each simulated point whose throughput per GPU in `outcomes` passes
        a bound of its own: its point, the bound, its value and the
        throughput over it."""
        held = []
        for k in self.planned():
            got = outcomes.get(k, (None, None, None))[1]
            if got is None:
                continue
            b = self.bound(k)
            each = (("closed-loop", b.closed_loop), ("estimate", b.estimate))
            held += [
                {"point": self.named(k), "bound": name, "value": v, "ratio": got / v}
                for name, v in each
                if got > v
            ]
        return held

    def _passed(self, key, best, star, passed: set, unbound) -> dict:
        """Why the deployment at `key` was not simulated and, within the
        stability margin, its bounds, against B* `star`, `best`'s; a skip by
        a bound is unproven where a simulated point passed each of its bounds
        at most B*, every one in `passed`. Where neither bound holds, why
        `unbound` says, open with its estimate, no bound."""
        r = self.row(key)
        if not self.levels:
            return {"why": self._off_frontier(key)}
        s, ratio = 1 + self.margins["stability"].value, r.ratios[r.binds]
        if ratio > s:
            return {"why": f"past 1 + s, {s:.2f}: {r.binds} {above(ratio, s)}"}
        b = self.bound(key)
        held = {"bounds": {"closed-loop": b.closed_loop, "estimate": b.estimate}}
        if star is None or b.least > star:
            at = "open"
            if len(self.planned()) >= CELL_POINTS:
                at = f"open at the {CELL_POINTS}-point ceiling, not proven"
            if unbound:
                return {
                    "estimate": self.throughput(key),
                    "why": f"{at}: no bound {unbound}",
                }
            return held | {"why": f"{at}: its bound {b.least:,.0f}"}
        of = f"at most B*, {self.named(best)}'s"
        if b.closed_loop <= star:
            why = f"level {r.gpus}'s closed-loop bound {b.closed_loop:,.0f} {of}"
        else:
            why = (
                f"its bound {b.least:,.0f} {of}: closed-loop {b.closed_loop:,.0f},"
                f" estimate {b.estimate:,.0f}"
            )
        each = (("closed-loop", b.closed_loop), ("estimate", b.estimate))
        unproven = {name for name, v in each if v <= star} <= passed
        why += ", unproven" if unproven else ""
        return held | {"why": why, "unproven": unproven}

    def _off_frontier(self, key) -> str:
        """Why the deployment at `key` was not simulated in a cell with no
        level."""
        if key in self._cut:
            return f"the {CELL_POINTS}-point cut"
        if key in self.frontier:
            return "a place after the frontier's three"
        beater = next(f for f in self.frontier if self._beats(f, key))
        return f"beaten by {self.named(beater)}, on the frontier"

    def _order(self, key) -> tuple:
        """The higher estimated throughput per GPU first, a tie to the one
        furthest below its bounds, then fewer prefill instances."""
        r = self.row(key)
        return -self.throughput(key), r.ratios[r.binds], r.prefill

    def _level(self, key) -> str:
        """Why the walk takes the deployment at `key`: its level."""
        gpus = self.row(key).gpus
        return f"level {gpus}" + (", N*" if gpus == self.levels[0] else "")

    def _beats(self, a, b) -> bool:
        """Whether `a` is no worse than `b` on both the binding check's
        ratio and the estimated throughput per GPU, and ahead on one."""
        ra, rb = (self.row(k).ratios[self.row(k).binds] for k in (a, b))
        ta, tb = self.throughput(a), self.throughput(b)
        return ra <= rb and ta >= tb and (ra < rb or ta > tb)

    def _frontier(self) -> list:
        """The deployments no other beats, the nearest to stable first, a
        tie to the higher estimated throughput per GPU, then fewer GPUs, then
        fewer prefill instances."""
        front = [
            k for k in self.placed if not any(self._beats(o, k) for o in self.placed)
        ]
        return sorted(
            front,
            key=lambda k: (
                self.row(k).ratios[self.row(k).binds],
                -self.throughput(k),
                self.row(k).gpus,
                self.row(k).prefill,
            ),
        )


def _tries(sides: list) -> str:
    """The sides a deployment tries, each a role, its layout and its instance
    count, as its why ends: ``, tries P TP1.PP4 x1, D DEP4 x1``; none, empty."""
    if not sides:
        return ""
    return ", tries " + ", ".join(f"{role} {name} x{n}" for role, name, n in sides)


def above(value: float, bar: float) -> str:
    """`value`, above `bar`, at the fewest decimals from two that print it
    above `bar`: a ratio of 1.192 past 1 + s of 1.19 prints as 1.192."""
    k = 2
    while float(f"{value:.{k}f}") <= bar and k < 9:
        k += 1
    return f"{value:.{k}f}"


def _shown(value):
    if value is None:
        return "none"
    if isinstance(value, (bool, str)):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    if len(value) > 4:
        return f"{len(value)} values, {_shown(value[0])} to {_shown(value[-1])}"
    return ", ".join(_shown(v) for v in value)


def lines(record):
    """`Search.record`'s lines: each input's value and source, each judged
    deployment's checks, N* once found, and each round's points and why."""
    out = [f"c{record['concurrency']} inputs:"]
    out += [
        f"  {k}: {_shown(v['value'])} ({v['source']})"
        for k, v in record["inputs"].items()
    ]
    for r in record["rows"]:
        checks = ", ".join(f"{k} {v:.2f}" for k, v in r["ratios"].items())
        call = "stable" if r["stable"] else "unstable"
        out.append(
            f"  {r['deployment']}, {r['gpus']} GPUs: hit {r['hit']:.1%},"
            f" {r['rate']:.2f} req/s; {checks}; {r['binds']} binds, {call}"
        )
    if record["nstar"]:
        out.append(f"N* {record['nstar']} GPUs")
    for k, r in enumerate(record["rounds"], 1):
        out.append(f"round {k}: " + ", ".join(f"{d} ({why})" for d, why in r))
    return out


def inputs(got: dict, lanes, traces) -> Inputs:
    """`size_inputs.inputs`' `got`, as the estimate takes them at the
    concurrency of `lanes`, the replay's of the traces file `traces`."""

    def side(name):
        return Side(*(Given(*got[f"{name}.{k}"]) for k in Side._fields))

    at = str(lanes.concurrency)
    return Inputs(
        side("prefill"),
        side("decode"),
        *(Given(got[k].value[at], got[k].source) for k in ("mu", "itl")),
        *(Given(*got[k]) for k in Inputs._fields[4:-1]),
        Given(lanes, f"the replay of {traces}, seed {lanes.seed}"),
    )


#: A grid point is stable when its TTFT p90 is at most this, in seconds.
STABLE_TTFT_S = 5.0
#: The run flags a point's configuration reads, and those that set only how
#: its simulation ran, which no sizing input reads; any other set refuses it.
READ = ("device", "ptl", "stack", "network", "store", "step_roofline")
READ += ("mooncake_store", "lmcache_offload", "kv_over_network")
RAN = ("on_refusal", "local_grants", "wide_local_grants", "ids_by_ref")
RAN += ("stream_bypass", "decode_lead", "store_paired", "select_serve", "rare_full_gc")
RAN += ("decode_idle_floor",)
#: Prints, as one JSON line, the variables bash holds and the words given it.
DUMP = """"$0" -c 'import json, os, sys
print(json.dumps([dict(os.environ), sys.argv[1:]]))'"""
#: Where a roof4 grid's env script defines ``role_env`` (Kimi-K3's), each
#: side's variables as its sim script exports them: ``role_env`` of the
#: prefill and decode roles its ``case_of`` names for case ``$2``, which it
#: lists after the two instance counts.
ROLES = r"""
if declare -F role_env >/dev/null; then
  read NP ND P_ROLE D_ROLE <<< "$(case_of "$2")"
  [ -n "$D_ROLE" ] || { echo "case_of names no roles for case $2" >&2; exit 1; }
  export PREFILL_ENV="$(role_env $P_ROLE)" DECODE_ENV="$(role_env $D_ROLE)"
fi
"""
#: ``simR.sh``'s composition of a DeepSeek-V4.1 grid point, case ``$2`` at
#: concurrency ``$3``, from the ``envR.sh`` ``$1``: its P record's network,
#: keyed variables and Store entry, sized to the concurrency into ``$4``;
#: each side's variables and instances; and the recipe's router words, of
#: which a sizing input reads the policies alone. ``$0`` is Python; ``w`` the
#: words.
COMPOSED = r"""
source "$1" >/dev/null 2>&1
set -f
read NP P_TP ND D_ROLE D_TP <<< "$(case_of "$2")"
FP=$DATA/fitsL/$(p_fit $P_TP)
eval "$(source $FP/laws.env; echo "ENTRY=$ENTRY LINK=$LINK IDLE=$IDLE")"
"$0" - "$ENTRY" "$4" $(( ($(store_gib $3) << 30) >> 21 << 21 )) <<'EOF'
import json, sys
e = json.load(open(sys.argv[1])); cap = int(sys.argv[3])
e["capacity_bytes"] = cap; e.pop("clear_between_client_runs", None); e.pop("capacity_by_client_run", None)
json.dump(e, open(sys.argv[2], "w"), indent=1)
EOF
KP=$(cat "$FP/keyed-prefill.env")
for kv in $KP; do export "$kv"; done
export PREFILL_ENV=$(echo $COMMON $KP COMPASS_EXPERIMENT_SIDE_AITER=$(p_aiter $P_TP))
export DECODE_ENV=$(echo $COMMON $(d_env $D_ROLE) $KP COMPASS_EXPERIMENT_SIDE_AITER=$D_AITER)
export COMPASS_IDLE_DP_GROUP_S=${IDLE:-0} WAIT_S=3600 ATOMESH TRACES
read SM SMETA OWN <<< "$("$0" -c 'import json, sys; a = json.load(open(sys.argv[1]))
print(a["master"], a["metadata"], a["owner"])' "$FP/store_addr.json")"
x=$(printf '{"mooncake_store.local_hostname":"%s","mooncake_store.protocol":"rdma","mooncake_store.master":"%s","mooncake_store.metadata":"%s","mooncake_store.owner_rdma_devices":"%s"}' "${SM%%:*}" "$SM" "$SMETA" "$OWN")
p=(--env ATOM_KV_OFFLOAD=mooncake_store --env "ATOM_KV_OFFLOAD_EXTRA_CONFIG=$x")
for v in $(p_only $P_TP); do p+=(--env "$v"); done
STACK="rocm 7.2.4 / aiter $D_AITER / rccl 2.27.7 / torch 2.10.0+rocm7.2.4.git3d3aa833"
w=(--kv-over-network --network "$LINK" --step-roofline $P_DEV --store "$LAWS")
w+=(--mooncake-store "$4" --stack "$STACK")
for ((k = 0; k < NP; k++)); do w+=(--prefill "${p[@]}" -- $(argsR P $P_TP)); done
for ((k = 0; k < ND; k++)); do w+=(--decode -- $(argsR $D_ROLE $D_TP)); done
w+=(--router -- $ROUTER_ARGS)
"""


class Point(NamedTuple):
    """A grid point as it ran: its tag, concurrency, instances a side and the
    GPUs its summary states; its machine, grid store, Store entry file, each
    side's instance (``args``, ``env``), router words, traces and
    ``lmcache_offload`` entry file."""

    tag: str
    concurrency: int
    counts: dict
    gpus: int
    machine: dict
    store: str
    entry: str | None
    instances: dict
    router: list
    traces: str
    offload: str | None = None

    @property
    def shape(self):
        return self.machine, self.store, self.instances, self.traces


def _ran(script: str, *args) -> tuple[dict, list]:
    """The variables bash's run of `script` with `args` exports between its
    first `DUMP` and its last, in an environment holding only ``PATH``, Python
    as ``$0``; and the words its last `DUMP` printed."""
    # The `:` keeps bash from running the last dump in its own place, which
    # would lower that dump's SHLVL.
    done = subprocess.run(
        ["env", "-i", f"PATH={os.environ['PATH']}", "bash", "-c", f"{script}\n:"]
        + [sys.executable, *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )
    dumps = done.stdout.splitlines()
    if done.returncode or len(dumps) < 2:
        why = done.stderr.strip()[-300:]
        raise ValueError(f"bash on {args[0]} exited {done.returncode}: {why}")
    (before, _), (after, words) = json.loads(dumps[0]), json.loads(dumps[-1])
    return {k: v for k, v in after.items() if before.get(k) != v}, words


def _variables(exported: dict, side: str, on: str, own: list) -> dict:
    """An instance's variables as `deploy.sh` starts it: those `exported`, as
    its ``--on`` prefix `on`, an ``env`` one, leaves them, then its side's
    (``PREFILL_ENV`` or ``DECODE_ENV``), then its own ``--env`` words `own`."""
    env, words = dict(exported), on.split()
    if words and words[0] != "env":
        raise ValueError(f"--on {on}: the backtest reads an env prefix alone")
    given, sets = iter(words[1:]), []
    for word in given:
        if word == "-u":
            env.pop(next(given), None)
        elif "=" in word:
            sets.append(word)
        else:
            raise ValueError(f"--on {on}: {word} is no -u or NAME=VALUE")
    for word in sets + exported.get(f"{side.upper()}_ENV", "").split() + own:
        name, _, value = word.partition("=")
        env[name] = value
    return env


def _deployment(words: list, exported: dict) -> tuple:
    """The run flags of `deploy.sh run`'s `words`, each side's instance and
    its count, and the router's words. Refused: a run flag set that a point's
    configuration neither reads nor ran by (`READ`, `RAN`), no
    ``--step-roofline``, and a side whose instances run apart."""
    from compass.cost.records import MARKERS
    from compass.engines.atom.drive import runfile

    parser = runfile.deployment_parser()
    parser.add_argument("--kv-over-network", action="store_true")
    at = next(k for k, word in enumerate(words) if word in MARKERS)
    flags, rest = parser.parse_known_args(words[:at])
    rest += [
        "--" + k.replace("_", "-")
        for k, v in vars(flags).items()
        if k not in READ + RAN and v != parser.get_default(k)
    ]
    if rest or not flags.step_roofline:
        raise ValueError(
            f"run flags {' '.join(rest) or 'without --step-roofline'}: a sizing"
            " start, on the step roofline alone, runs with none of them"
        )
    sides = {"prefill": [], "decode": []}
    while at < len(words) and words[at] != "--router":
        side, own, on = words[at].removeprefix("--"), [], ""
        at += 1
        while words[at] != "--":
            if words[at] == "--env":
                own.append(words[at + 1])
            elif words[at] == "--on":
                on = words[at + 1]
            else:
                raise ValueError(
                    f"{words[at]}: an instance's words read are --env, --on"
                )
            at += 2
        end = next((k for k in range(at, len(words)) if words[k] in MARKERS), None)
        env = _variables(exported, side, on, own)
        sides[side].append({"args": words[at + 1 : end], "env": env})
        at = end or len(words)
    for side, each in sides.items():
        if not each or any(one != each[0] for one in each):
            raise ValueError(f"the {side} instances: a shape pair runs one a side")
    counts = {side: len(each) for side, each in sides.items()}
    return flags, {s: each[0] for s, each in sides.items()}, counts, words[at + 2 :]


def configuration(row: dict, summaries: Path, out: Path) -> Point:
    """`row`'s point, a row of the summaries in `summaries`, as it ran: its
    ``../results/<tag>/run.json`` command under the variables the grid's
    ``../bin/env_<model>.sh`` exports, each side's as `ROLES` gives them, or,
    for a grid that kept no run files, the command and variables `COMPOSED`
    gives from the ``../envR.sh`` beside its summaries; the Store entry it
    ran with written into ``OUT/entries/<tag>.json``, its ``lmcache_offload``
    entry into ``OUT/entries/<tag>.lmcache_offload.json``."""
    tag, grid = row["tag"], summaries.parent
    entry = out / "entries" / f"{tag}.json"
    offload = entry.with_name(f"{tag}.lmcache_offload.json")
    entry.parent.mkdir(parents=True, exist_ok=True)
    ran, composer = grid / "results" / tag / "run.json", grid / "envR.sh"
    if ran.is_file():
        recorded = json.loads(ran.read_text())
        script = f'{DUMP}\nsource "$1" >/dev/null 2>&1\n{ROLES}{DUMP}'
        env_script = grid / "bin" / f"env_{row['model']}.sh"
        exported, _ = _ran(script, env_script, row["case"])
        words = recorded["command"][recorded["command"].index("run") + 1 :]
        for name, path in (("mooncake_store", entry), ("lmcache_offload", offload)):
            if name in recorded["run_file"]:
                path.write_text(json.dumps(recorded["run_file"][name]))
    elif composer.is_file():
        script = f'{DUMP}\n{COMPOSED}\n{DUMP} "${{w[@]}}"'
        exported, words = _ran(script, composer, row["case"], row["conc"], entry)
    else:
        raise ValueError(f"{tag}: no {ran}, and no {composer} beside its summary")
    if "TRACES" not in exported:
        raise ValueError(f"{tag}: its grid's variables name no TRACES")
    flags, instances, counts, router = _deployment(words, exported)
    machine = {"device": flags.device, "ptl": flags.ptl, "network": flags.network}
    if flags.stack:
        machine["stack"] = flags.stack
    return Point(
        tag,
        row["conc"],
        counts,
        row["gpus"],
        machine,
        flags.store,
        str(entry) if flags.mooncake_store else None,
        instances,
        router,
        exported["TRACES"],
        str(offload) if flags.lmcache_offload else None,
    )


def _candidate(point: Point) -> dict:
    """`point`'s candidate, a 1P1D one naming its Store entry and its
    ``lmcache_offload`` entry, each where it ran one."""
    named = {"mooncake_store": point.entry, "lmcache_offload": point.offload}
    named = {k: v for k, v in named.items() if v}
    return {"name": point.tag, "deployment": "1p1d"} | named


def _pair(points: list, stores: dict, out: Path, corpora: dict) -> list:
    """Each of `points`' `Row` and its search's record: their shape pair
    started once at 1P1D into ``OUT/starts/<first tag>``, from the copy of its
    grid store `stores` names, under a probe file of the replay's lanes at
    each point's concurrency; each point judged at its counts. `corpora`
    keeps each traces file's chains and its lanes by concurrency."""
    from compass.engines.atom.advice import size_inputs

    first = points[0]
    if other := next((p.tag for p in points if p.shape != first.shape), None):
        raise ValueError(f"{other} runs another shape pair than {first.tag}")
    if first.store not in stores:
        raise ValueError(f"--store names no copy of {first.store}")
    if first.traces not in corpora:
        corpora[first.traces] = replay.chains(first.traces), {}
    chains, lanes = corpora[first.traces]
    concurrencies = sorted({p.concurrency for p in points})
    for c in concurrencies:
        if c not in lanes:
            lanes[c] = replay.lanes(chains, c)
    at = out / "starts" / first.tag
    probed = at.with_name(at.name + ".probe.json")
    probed.parent.mkdir(parents=True, exist_ok=True)
    probed.write_text(json.dumps(probe(*(lanes[c] for c in concurrencies))))
    one = {"name": first.tag, "candidate": first.tag, "instances": first.instances}
    one["counts"] = {"prefill": 1, "decode": 1}
    store = stores[first.store]
    size_inputs.start(first.machine, _candidate(first), one, store, probed, at)
    judged = []
    for p in points:
        got = size_inputs.inputs(at, p.machine, _candidate(p), one, p.router)
        search = Search(inputs(got, lanes[p.concurrency], p.traces))
        row = search.row(p.counts["prefill"], p.counts["decode"])
        if row.gpus != p.gpus:
            raise ValueError(f"{p.tag} ran {p.gpus} GPUs; its sides count {row.gpus}")
        judged.append((row, search.record()))
    return judged


class Call(NamedTuple):
    """A counted point: its model, its summary row, and its `Row` and its
    search's record, or why its pair was refused."""

    model: str
    summary: dict
    row: Row | None
    record: dict | None
    refused: str | None

    @property
    def stable(self):
        return self.summary["ttft_ms"][2] / 1e3 <= STABLE_TTFT_S

    @property
    def called(self):
        return self.row is not None and self.row.stable

    @property
    def right(self):
        return self.row is not None and self.called == self.stable


def backtest(dirs: list, pairs: dict, stores: dict, out: Path) -> list[str]:
    """The backtest's lines, over the summaries in `dirs`, of the points
    `pairs` lists, ``{model: {shape pair: [tag, ...]}}``, each pair started
    from the copy `stores` names of its grid's store, into `out`."""
    rows = {}
    for summaries in map(Path, dirs):
        for path in sorted(summaries.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["tag"] in rows:
                    raise ValueError(f"{path}: tag {row['tag']} is another row's")
                rows[row["tag"]] = row, summaries
    listed = [t for shapes in pairs.values() for tags in shapes.values() for t in tags]
    if unknown := sorted(set(listed) - rows.keys()):
        raise ValueError(f"no summary row is {', '.join(unknown)}")
    if twice := sorted({t for t in listed if listed.count(t) > 1}):
        raise ValueError(f"listed twice: {', '.join(twice)}")
    calls, corpora = [], {}
    for model, shapes in pairs.items():
        for name, tags in shapes.items():
            try:
                points = [configuration(*rows[t], out) for t in tags]
                said = [(*one, None) for one in _pair(points, stores, out, corpora)]
            except ValueError as refused:
                said = [(None, None, str(refused))] * len(tags)
            calls += [Call(model, rows[t][0], *one) for t, one in zip(tags, said)]
            right = sum(c.right for c in calls[-len(tags) :])
            print(f"{model} {name}: {right} of {len(tags)} called right", flush=True)
    held = [
        {"model": c.model, "tag": c.summary["tag"], "stable": c.stable}
        | (c.record or {"refused": c.refused})
        for c in calls
    ]
    (out / "backtest.json").write_text(json.dumps(held, indent=1))
    return _said(calls, sorted(rows.keys() - set(listed)))


def _said(calls: list, apart: list) -> list[str]:
    """The counts over `calls`, each wrong point with its checks, each group
    whose smallest stable GPU count differs, and the rows `apart`."""
    groups = {}
    for c in calls:
        groups.setdefault((c.model, c.summary["conc"]), []).append(c)
    differ = []
    for (model, concurrency), each in groups.items():
        stable, called = (
            min((c.summary["gpus"] for c in each if getattr(c, k)), default=None)
            for k in ("stable", "called")
        )
        if stable != called or any(c.row is None for c in each):
            differ.append(
                f"  {model} c{concurrency}: smallest stable {stable or 'none'},"
                f" called {called or 'none'}"
            )
    said = [
        f"points called right: {sum(c.right for c in calls)} of {len(calls)}",
        (
            "(model, concurrency) groups whose smallest stable GPU count matches:"
            f" {len(groups) - len(differ)} of {len(groups)}"
        ),
        "wrong points:",
    ]
    for c in (c for c in calls if not c.right):
        s = c.summary
        head = (
            f"  {c.model} {s['tag']}, c{s['conc']}, {s['gpus']} GPUs,"
            f" TTFT p90 {s['ttft_ms'][2] / 1e3:.2f} s"
        )
        if c.row is None:
            said.append(f"{head}: refused: {c.refused}")
            continue
        checks = ", ".join(f"{k} {v:.2f}" for k, v in c.row.ratios.items())
        call = "stable" if c.called else "unstable"
        said.append(
            f"{head}: {c.row.prefill}P{c.row.decode}D called {call}; {checks}; {c.row.binds} binds"
        )
    said += ["groups whose smallest stable GPU count differs:", *differ]
    return said + [f"not counted: {', '.join(apart)}"]


@node.sigterm_raises(PROG)
def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=PROG)
    parser.add_argument(
        "--backtest", nargs="+", required=True, metavar="DIR", help="grid summaries"
    )
    parser.add_argument(
        "--points",
        type=Path,
        required=True,
        help="the points counted: {model: {shape pair: [tag, ...]}}",
    )
    parser.add_argument(
        "--store",
        nargs=2,
        action="append",
        default=[],
        metavar=("GRID", "TASK"),
        help="a grid's store and the copy of it the starts read",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    pairs = json.loads(args.points.read_text())
    out = args.out.resolve()
    print("\n".join(backtest(args.backtest, pairs, dict(args.store), out)))


if __name__ == "__main__":
    from compass.cost.refusal import refusing

    refusing(PROG, main, sys.argv[1:])
