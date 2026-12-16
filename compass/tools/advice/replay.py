# SPDX-License-Identifier: MIT
"""The AgentX replay: a traces file's requests sent by C lanes as
`client.sh --agentx` has aiperf send them, and the prefix caches they reach.

`chains` reads a traces file, one JSON trace a line, into each trace's
requests in time order, its subagents' among them, each on a context chain by
its ``hash_ids``: a request whose prompt starts with a chain's tip extends that
chain, any other branches a new chain off the tip it shares the most blocks
with. Refused, naming the file and the trace: a request with no ``hash_ids``,
and a trace whose ``block_size`` is not `BLOCK`.

`lanes` sends them from C lanes with the agentic replay flags `client.sh
--agentx` passes aiperf (`START_MIN`, `START_MAX`, `IDLE_CAP_S`, `WARMUP`):
each lane takes the traces in an order its seed draws, its first trajectory
from a uniform `START_MIN` to `START_MAX` of its trace's span, each next one
from its trace's start; a request keeps its recorded start after the one before
it, less any idle past `IDLE_CAP_S` since the latest response. A lane's first
`WARMUP` requests warm the caches; the rest count for `DURATION_S`. The
lanes' values, over the counted requests: ``idle`` (Z), the mean idle between
the latest response and the lane's next request; the mean ISL and OSL; and
``prompt``, the mean of each lane's first request, the prompt a lane opens with
nothing cached.

`caches` runs the lanes against prefix caches at the capacities the caller
gives, each an LRU of `BLOCK`-token blocks that evicts a chain's tail first: a
request's hit is the prefix it shares with its chain's cached part, counted
after the warm-up. A cache is a prefill or decode instance, or a DP rank, whose
placement the caller passes from atomesh's ``--dp-aware`` (off by default) or
else ATOM's ``--dp-load-balance`` (``least_requests`` by default); a side the
caller names one shared cache is one capacity. The policies place sessions as
`atom/mesh/src/policies/cache_aware.rs` routes: `STICKY` below a
``cache_threshold`` of 1 keeps a session on one cache, the lanes split in
order into x runs, each within one lane of C/x; `SPREAD` and `STICKY` at 1
send each request to one of the x caches at random. Any other policy is
refused by name.
"""

import heapq
import itertools
import json
import random
from typing import NamedTuple

#: `client.sh --agentx`'s aiperf flags the lanes follow, each named by its flag.
#: A test holds them to `client.sh`'s until #4895 gives them one home.
START_MIN = 0.25  # --trajectory-start-min-ratio
START_MAX = 0.75  # --trajectory-start-max-ratio
IDLE_CAP_S = 300.0  # --trace-idle-gap-cap-seconds
WARMUP = 10  # --warmup-requests-per-lane
#: `client.sh --agentx`'s default --duration, aiperf's profiling window.
DURATION_S = 3600.0
#: The seed and spacing of the replay the sizing estimate's prefill-load bound
#: was fitted with: each request a lane sends goes out `SPACING_S` later than
#: the one before it records, a lane's next trajectory starts `RECYCLE_S` after
#: its last one's last request, and requests count from when `COUNTED` of the
#: lanes have sent their warm-up.
SEED = 42
SPACING_S = 3.0
RECYCLE_S = 1.0
COUNTED = 0.9
#: Tokens a cached block holds, ATOM's prefix-cache block and the traces'.
BLOCK = 64
#: The router policies whose placement the caches model.
STICKY = "cache_aware"
SPREAD = ("round_robin", "random")


class Request(NamedTuple):
    """One recorded request: its start and the end of its response in seconds
    into its trace, its tokens and blocks, and the chain its prompt is on."""

    t: float
    end: float
    isl: int
    osl: int
    blocks: int
    #: The chain it extends or starts, numbered within its trace.
    chain: int
    #: The chain whose tip it extends or branches off, -1 for none.
    parent: int
    #: The blocks it shares with that tip.
    shared: int


class Event(NamedTuple):
    lane: int
    #: The lane's trajectory it belongs to, counted from 0.
    trajectory: int
    request: Request
    counted: bool


class Lanes(NamedTuple):
    seed: int
    concurrency: int
    #: Every request the lanes send, in send order.
    events: tuple
    #: Z, in seconds.
    idle: float
    isl: float
    osl: float
    prompt: float


class Cache(NamedTuple):
    #: The lanes whose requests reached it.
    sessions: int
    #: Its counted requests, their prompt tokens and the tokens found cached.
    requests: int
    tokens: int
    hits: int

    @property
    def hit(self):
        return self.hits / self.tokens if self.tokens else None

    @property
    def isl(self):
        return self.tokens / self.requests if self.requests else None


def _common(a, b):
    """The length of the common prefix of two block lists."""
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _trace(path, trace):
    if trace.get("block_size") != BLOCK:
        raise ValueError(
            f"{path}: trace {trace['id']} has block_size"
            f" {trace.get('block_size')}; the replay's blocks are {BLOCK} tokens"
        )
    rows = []
    for r in trace["requests"]:
        rows.extend(r["requests"] if r.get("type") == "subagent" else [r])
    tips, out = {}, []  # first block -> [[chain, its tip's blocks], ...]
    for r in sorted((r for r in rows if "in" in r), key=lambda r: float(r["t"])):
        h = r.get("hash_ids")
        if not h:
            raise ValueError(
                f"{path}: trace {trace['id']} has a request with no hash_ids,"
                " which the replay chains requests by"
            )
        group = tips.setdefault(h[0], [])
        best, shared = None, 0
        for tip in group:
            n = _common(h, tip[1])
            if n > shared:
                best, shared = tip, n
        if best is not None and shared == len(best[1]):
            chain = parent = best[0]
            best[1] = h
        else:
            parent, chain = best[0] if best else -1, len(out)
            group.append([chain, h])
        t = float(r["t"])
        end = t + float(r.get("api_time") or 0.0)
        out.append(
            Request(t, end, int(r["in"]), int(r["out"]), len(h), chain, parent, shared)
        )
    return out


def chains(path):
    """Each trace's requests in `path`, in time order, on their chains."""
    with open(path) as f:
        traces = [_trace(path, json.loads(line)) for line in f if line.strip()]
    if not any(traces):
        raise ValueError(f"{path}: holds no request")
    return traces


def _lane(traces, lane, seed):
    """One lane's requests, each (its send time, the idle before it, its
    Event, counted as past the warm-up)."""
    rng = random.Random(seed * 100003 + lane)
    order = list(range(len(traces)))
    rng.shuffle(order)
    now, sent, trajectory = 0.0, 0, 0
    for k in itertools.count(lane):
        reqs = traces[order[k % len(order)]]
        if not reqs:
            continue
        if not trajectory:
            span = max(r.end for r in reqs) - reqs[0].t
            start = reqs[0].t + rng.uniform(START_MIN, START_MAX) * span
            reqs = [r for r in reqs if r.t >= start]
        last = ended = None
        for r in reqs:
            idle = 0.0 if last is None else r.t - ended
            if last is not None:
                now += r.t - last.t - max(idle - IDLE_CAP_S, 0.0)
            event = Event(lane, trajectory, r, sent >= WARMUP)
            yield now + sent * SPACING_S, idle, event
            ended = r.end if last is None else max(ended, r.end)
            last, sent = r, sent + 1
        now += RECYCLE_S
        trajectory += 1


def lanes(traces, concurrency, seed=SEED):
    """`concurrency` lanes sending `traces`, `chains`' output; one seed gives
    one replay."""
    sends = [_lane(traces, lane, seed) for lane in range(concurrency)]
    warm = [list(itertools.islice(s, WARMUP)) for s in sends]
    ends = sorted(w[-1][0] for w in warm)
    begin = ends[max(int(COUNTED * concurrency) - 1, 0)]
    sent = [s for w in warm for s in w if s[0] <= begin + DURATION_S]
    for s in sends:
        sent.extend(itertools.takewhile(lambda s: s[0] <= begin + DURATION_S, s))
    sent.sort(key=lambda s: (s[0], s[2].lane))
    events = tuple(e._replace(counted=e.counted and t >= begin) for t, _, e in sent)
    counted = [(idle, e.request) for (_, idle, _), e in zip(sent, events) if e.counted]
    if not counted:
        raise ValueError(f"{concurrency} lanes counted no request")
    n = len(counted)
    return Lanes(
        seed,
        concurrency,
        events,
        sum(min(max(idle, 0.0), IDLE_CAP_S) for idle, _ in counted) / n,
        sum(r.isl for _, r in counted) / n,
        sum(r.osl for _, r in counted) / n,
        sum(w[0][2].request.isl for w in warm) / concurrency,
    )


def keeps(policy, threshold):
    """Whether `policy` at `threshold` keeps a session on one cache, `STICKY`
    below 1, rather than spreading its requests, `SPREAD` and `STICKY` at 1;
    any other policy refused by name."""
    if policy == STICKY or policy in SPREAD:
        return policy == STICKY and threshold < 1
    raise ValueError(
        f"router policy {policy}: the replay places sessions by"
        f" {', '.join((STICKY, *SPREAD))} alone"
    )


def placed(lane, concurrency, x):
    """The cache of x a policy that `keeps` sessions places `lane`'s on, of
    `concurrency` lanes."""
    return x - 1 - (concurrency - 1 - lane) * x // concurrency


def caches(replay, capacities, policy, threshold):
    """`replay`'s lanes sent to one cache of each capacity, in tokens, by
    `policy` at `threshold`: each cache's `Cache`."""
    spread = not keeps(policy, threshold)
    x, concurrency = len(capacities), replay.concurrency
    rng = random.Random(replay.seed)
    limit = [int(c // BLOCK) for c in capacities]
    held = [{} for _ in capacities]  # chain -> [cached blocks, last touch]
    lru = [[] for _ in capacities]
    total = [0] * x
    reached = [set() for _ in capacities]
    counts = [[0, 0, 0] for _ in capacities]
    for touch, (lane, trajectory, r, counted) in enumerate(replay.events):
        i = rng.randrange(x) if spread else placed(lane, concurrency, x)
        store, heap = held[i], lru[i]
        reached[i].add(lane)
        key = (lane, trajectory, r.chain)
        on = store.get((lane, trajectory, r.parent)) if r.parent >= 0 else None
        if counted:
            hit = min(r.shared, on[0]) * BLOCK if on else 0
            c = counts[i]
            c[0], c[1], c[2] = c[0] + 1, c[1] + r.isl, c[2] + min(hit, r.isl)
        if on and r.parent != r.chain:
            on[1] = 2 * touch
            heapq.heappush(heap, (2 * touch, (lane, trajectory, r.parent)))
        total[i] += r.blocks - (store[key][0] if key in store else 0)
        store[key] = [r.blocks, 2 * touch + 1]
        heapq.heappush(heap, (2 * touch + 1, key))
        while total[i] > limit[i]:
            last, k = heapq.heappop(heap)
            entry = store.get(k)
            if entry is None or entry[1] != last:
                continue
            drop = min(entry[0], total[i] - limit[i])
            entry[0] -= drop
            total[i] -= drop
            if entry[0]:
                heapq.heappush(heap, (last, k))
            else:
                del store[k]
    return [Cache(len(s), *c) for s, c in zip(reached, counts)]
