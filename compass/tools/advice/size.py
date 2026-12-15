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
answer's one-smaller deployments not yet simulated, its bracket, and once a
search the step up; at most `POINTS` in all. It reads nothing of ATOM.
"""

import heapq
from typing import Any, NamedTuple

from compass.tools.advice import replay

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


def probe(*lanes):
    """The size probe's workload values, by concurrency: the mean first-turn
    prompt, and each decode row's context, the lanes' mean ISL plus half
    their mean OSL."""
    return {
        str(one.concurrency): {"prompt": one.prompt, "context": one.isl + one.osl / 2}
        for one in lanes
    }


def _itl(table, rows):
    """ITL at `rows`, linear between the table's row counts: its first below
    one row, its last past its rows, which a rank never runs more than."""
    if rows <= 1:
        return table[0]
    if rows >= len(table):
        return table[-1]
    k = int(rows)
    return table[k - 1] + (rows - k) * (table[k] - table[k - 1])


class Search:
    """One shape pair's search at one concurrency: each deployment judged,
    N*, and the rounds planned so far."""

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

    def plan(self, met=None, answer=None) -> tuple:
        """The next round, empty once the search ends. The first takes no
        outcomes; each later one takes `met`, each simulated deployment's
        ``(prefill, decode)`` and whether it met the SLO, and `answer`, the
        one recommended among them, or None."""
        met = met or {}
        planned = [p.deployment for r in self.rounds for p in r]
        if not set(met) <= set(planned) or (answer and not met.get(answer)):
            raise ValueError(
                f"outcomes {sorted(met)} and answer {answer}: each outcome names a"
                " planned deployment, and the answer one that met the SLO"
            )
        if not self.rounds:
            n = self.nstar()
            at = [r for r in self.rows.values() if r.gpus == n and r.stable]
            at = sorted(at, key=lambda r: max(r.ratios.values()))[:AT_NSTAR]
            at = [(r.prefill, r.decode) for r in at]
            new = [(d, "stable at N*") for d in at]
            new += [(s, "one smaller") for d in at for s in self._smaller(*d)]
            new += [(s, "one larger") for d in at for s in self._larger(*d)]
        else:
            new = [(s, "bracket") for s in self._smaller(*answer)] if answer else []
            if self._steps(met, answer):
                top = max(self._gpus(*d) for d in met)
                tops = (
                    [answer]
                    if answer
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

    def bracket(self, met, answer):
        """Each one-smaller deployment of `answer` not simulated, or which met
        the SLO, and why; none when the answer is bracketed."""
        return [
            (d, "met the SLO" if d in met else "not simulated")
            for d in self._smaller(*answer)
            if met.get(d, True)
        ]

    def edge(self, met, answer):
        """Whether `answer` is at the top edge: among the simulated points
        with the most GPUs, and no step up left."""
        if answer is None:
            return False
        left = POINTS - sum(len(r) for r in self.rounds)
        top = max(self._gpus(*d) for d in met)
        return self._gpus(*answer) == top and (self._stepped() or not left)

    def record(self, met=None, answer=None) -> dict:
        """The search as ``sizing.json`` holds it, each value plain."""
        met = met or {}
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
        answered = {"answer": None}
        if answer:
            answered = {
                "answer": _name(answer),
                "bracket": [[_name(d), why] for d, why in self.bracket(met, answer)],
                "edge": self.edge(met, answer),
            }
        return {
            "concurrency": self.concurrency,
            "inputs": {k: {"value": v, "source": s} for k, (v, s) in given.items()},
            "rows": [
                {"deployment": _name(r[:2]), **r._asdict(), "stable": r.stable}
                for r in rows
            ],
            "nstar": self._nstar,
            "rounds": [[[_name(p.deployment), p.why] for p in r] for r in self.rounds],
            **answered,
        }

    def _smaller(self, x, y):
        return [d for d in ((x - 1, y), (x, y - 1)) if min(d) >= 1]

    def _larger(self, x, y):
        return [d for d in ((x + 1, y), (x, y + 1)) if max(d) <= self.concurrency]

    def _stepped(self):
        return any(p.why == "step up" for r in self.rounds for p in r)

    def _steps(self, met, answer):
        """Whether this round takes the step up: the first time the answer is
        among the simulated points with the most GPUs, or none met the SLO."""
        if self._stepped() or not met:
            return False
        top = max(self._gpus(*d) for d in met)
        return answer is None or self._gpus(*answer) == top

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
        gave a rank. With ITL not falling as rows grow, the rows rise to the
        fixed point."""
        i = self.inputs
        lanes, table, dp = i.lanes.value, i.itl.value, i.decode.dp.value
        decoding = 0.0
        for _ in range(ITERATIONS):
            itl = _itl(table, decoding / dp)
            rate = lanes.concurrency / (lanes.idle + ttft0 + lanes.osl * itl)
            last, decoding = decoding, rate * lanes.osl * itl / y
            if abs(decoding - last) <= TOLERANCE * decoding:
                break
        return rate, decoding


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
    deployment's checks, N*, each round's points and why, and the answer's
    bracket and edge."""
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
    out.append(f"N* {record['nstar']} GPUs")
    for k, r in enumerate(record["rounds"], 1):
        out.append(f"round {k}: " + ", ".join(f"{d} ({why})" for d, why in r))
    if record["answer"]:
        missed = "; ".join(f"{d} {why}" for d, why in record["bracket"])
        edge = ", at the top edge" if record["edge"] else ""
        out.append(
            f"answer {record['answer']}: "
            + (f"not bracketed: {missed}" if missed else "bracketed")
            + edge
        )
    return out
