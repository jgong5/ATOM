# SPDX-License-Identifier: MIT
"""The sizing estimate: whether a P/D deployment of one shape pair stays
stable on an AgentX workload at one concurrency.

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

It reads nothing of ATOM.
"""

from typing import Any, NamedTuple

import numpy as np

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


def probe(*lanes):
    """The size probe's workload values, by concurrency: the mean first-turn
    prompt, and each decode row's context, the lanes' mean ISL plus half
    their mean OSL."""
    return {
        str(one.concurrency): {"prompt": one.prompt, "context": one.isl + one.osl / 2}
        for one in lanes
    }


class Search:
    """One shape pair at one concurrency: each deployment judged, the
    replay's caches run once a count of instances."""

    def __init__(self, inputs: Inputs):
        self.inputs = inputs
        self.concurrency = inputs.lanes.value.concurrency
        self.rows = {}
        self._prefill, self._held = {}, {}

    def _gpus(self, x, y):
        return x * self.inputs.prefill.gpus.value + y * self.inputs.decode.gpus.value

    def row(self, x, y) -> Row:
        if (x, y) not in self.rows:
            self.rows[(x, y)] = self._judge(x, y)
        return self.rows[(x, y)]

    def record(self) -> dict:
        """Each input's value and source and each judged deployment's row,
        each value plain."""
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
                {
                    "deployment": f"{r.prefill}P{r.decode}D",
                    **r._asdict(),
                    "stable": r.stable,
                }
                for r in rows
            ],
        }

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
