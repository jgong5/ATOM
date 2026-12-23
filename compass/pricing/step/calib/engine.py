# SPDX-License-Identifier: MIT
"""A CPU rehearsal of a design: the steps a DP engine forms from its
segments, priced by a step law and a host law.

The engine is a simplified ATOM scheduler, deterministic and fast (seconds a
design), not `compass run`: it is what a design is checked against before a
record, and its per-segment combinations are what `check` compares a record
with. What it holds:

- Segments run one after another, chained by events: a segment starts when
  every request of the one before has ended, plus `segment_overhead_s`
  (the client's start and the drain poll), never by predicted time.
- Routing: a pinned lane's request goes to its rank; an unpinned session's
  first turn to the rank with the fewest requests in flight, then fewest
  prompt tokens, then the lowest index (`ATOM_DP_LB_REQ_EQUIV=1e9`), its
  later turns to the same rank (`ATOM_DP_SESSION_AFFINITY=1`), hitting the
  prefix cache on its history in whole `prefix_unit`s.
- A step is prefill when any rank has prompt tokens waiting: such a rank
  schedules its waiting requests first come first served, up to
  `max_num_batched_tokens` and `max_num_seqs` (chunked), and its decode rows
  wait; a rank with only decode rows decodes eagerly beside it (which the step
  law prices 0 s); an idle rank runs a dummy forward (`dummy_view`).
  Otherwise every rank with rows decodes at the rung of the widest rank, an
  idle rank running a dummy forward. A decode row verifies `drafts + 1`
  tokens and emits `acceptance` tokens a step on average; it leaves once its
  output is reached.
- A step's device seconds are the max over its ranks of the law's target and
  draft price, a target with what its rank waits for the group at an eager
  prefill step (`Law.price_group`); its host seconds the host law's per-step
  segments at the costliest rank; it lasts the larger. A decode is GPU-bound
  when its device outlasts the host's step (otherwise its launch is exposed,
  which a fit cuts); a prefill when its device outlasts its host launch by
  more than `step_labels.PACED_S` (otherwise its launch paces it, which a fit
  cuts).
- A pipeline's law (`stages`, a part a stage) is rehearsed a stage at a time
  (`Law`'s `stage`): every stage runs every forward, priced by its own part,
  and no decode step is GPU-bound there, as a fit cuts a stage's decode steps
  whole (`step_labels.PIPELINED`), so a stage is judged on its prefill vector
  alone (`ident.vectors`).

Not modelled: DP prefill cost balancing (`PrefillDelayer`), which trims a
long-context rank's chunk; KV eviction (a design stays far below the pool);
the drafter's acceptance varying around its forced mean; host intake and
tokenizer time.
"""

from __future__ import annotations

import copy
import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field, replace

from compass.cost.cost import fold_seconds
from compass.cost.deployment import Deployment
from compass.cost.registry import build_backend
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, PrefillDuty, RequestShape
from compass.pricing.step import stage_parts
from compass.pricing.step.calib.deploy import Config
from compass.pricing.step.calib.design import Lane, Segment, Session
from compass.pricing.step.step_labels import PACED_S
from compass.pricing.step.step_linear import (
    dummy_view,
    eager_waits,
    key_parts,
    rung_key,
)

#: The router's weight of one request in flight against prompt tokens.
REQ_EQUIV = 10**9
HOST_STEP = ("E", "W_pre", "W_inputs", "W_launch", "W_post")


def proxied(params: dict, rungs) -> tuple[dict, dict]:
    """`params` with a decode vector, target's and draft's, for each of
    `rungs` it holds none for: its nearest rung's (the larger on a tie), and
    {rung: the rung it copies}. A deployment that captures a rung the law was
    never fitted at is rehearsed on its neighbour's prices: the column counts
    identifiability reads are the step's own, and only the prices, and with
    them the GPU minutes and the GPU-bound cut, are its neighbour's. Under a
    mono plan the neighbour is one of the same route (`step_linear.rung_key`),
    target's and draft's alike; a rung with none keeps no vector."""
    decode = params.get("decode") or {}
    have = [key_parts(k) for k in decode]
    missing = [r for r in rungs or () if rung_key(params, r) not in decode]
    if not missing:
        return params, {}
    params = copy.deepcopy(params)
    proxy = {}
    for rung in missing:
        route = key_parts(rung_key(params, rung))[1]
        pool = [h for h, t in have if h is not None and t == route]
        if not pool:
            continue
        near = min(pool, key=lambda h: (abs(h - rung), -h))
        proxy[rung] = near
        for part, law in enumerate((params, params.get("draft"))):
            if not law:
                continue
            src, to = rung_key(law, near, part), rung_key(law, rung, part)
            alike = key_parts(src)[1] == key_parts(to)[1]
            if alike and src in (law.get("decode") or {}):
                law["decode"][to] = law["decode"][src]
    return params, proxy


def stages(law: dict) -> int | None:
    """How many pipeline stages' parts the step law `law` (its file or its
    `params`) holds under ``stages``, as `compass fit steps` fits a pipeline's
    record; None for a law of one stage."""
    parts = law.get("params", law).get("stages")
    return None if parts is None else len(parts)


def _seconds(terms) -> float:
    return fold_seconds(t.seconds for t in terms)


class Law:
    """A step law (`params` of `step_linear_law.json`, or law.json) and a host
    law (`params` of host_laws.json), pricing one rank's view; given the
    deployment's `rungs`, a rung the law holds no vector for is priced by its
    nearest rung's (`proxied`, named in `proxy`). A pipeline's step law (a
    part a stage, `stages`) prices the view at pipeline stage `stage`, each
    stage running every forward on its own layers; its parts' count is the
    pipeline's, which the host laws' must match, read by the rule `compass
    run` reads them by (`stage_parts`). Refused where the step law and
    `stage` disagree: a pipeline's law prices one stage at a time, and a stage
    needs a pipeline's law."""

    def __init__(
        self,
        step_law: dict,
        host_law: dict | None,
        dp: int,
        rungs=(),
        stage: int | None = None,
    ) -> None:
        step = step_law.get("params", step_law)
        n = stages(step)
        if n is not None and stage is None:
            raise ValueError(
                f"the step law is a pipeline's, {n} stages' parts under `stages`: "
                "price it a stage at a time (stage=)"
            )
        if stage is not None and not 0 <= stage < (n or 0):
            held = "no part per stage" if n is None else f"{n} stages' parts"
            raise ValueError(f"the step law holds {held}, so no pipeline stage {stage}")
        n, at = n or 1, stage or 0
        params, self.proxy = proxied(
            stage_parts.stage_part(step, n, at, "step law"), rungs
        )
        self.params = params
        self.stage = stage
        self.backend = build_backend(
            {"step_linear": params}, Deployment(dp=dp, dp_attention=True)
        )
        host = host_law.get("params", host_law) if host_law else {}
        self.host = stage_parts.host_part(host, n, at, "host laws").get("laws", {})
        self.refused = 0

    def _terms(self, view: BatchView) -> tuple:
        """The step law's target and draft terms of `view`, none where it
        refuses it."""
        try:
            cost = self.backend.price(view)
        except CostRefused:
            self.refused += 1
            return (), ()
        return cost.terms, cost.draft_terms

    def price(self, view: BatchView) -> tuple[float, float]:
        """(target, draft) seconds of `view`; (0, 0) where the law refuses it."""
        target, draft = self._terms(view)
        return _seconds(target), _seconds(draft)

    def price_group(self, views) -> list[tuple]:
        """The ranks of one step, `views`' (rank, view) each, as (rank, view,
        target s, draft s): each view's `price`, its target with what the rank
        waits for its group at an eager prefill step
        (`step_linear.eager_waits`), as a run charges it."""
        ranks = [(rank, view, *self._terms(view)) for rank, view in views]
        waits = eager_waits({rank: target for rank, _, target, _ in ranks})
        return [
            (rank, view, _seconds(target) + waits[rank], _seconds(draft))
            for rank, view, target, draft in ranks
        ]

    def host_s(self, kind: str, tokens: int, seqs: int, segments=HOST_STEP) -> float:
        laws = self.host.get(kind, {})
        x = (1.0, float(tokens), float(seqs))
        return sum(
            sum(c * v for c, v in zip(laws[s], x)) for s in segments if s in laws
        )


@dataclass
class Step:
    seg: str
    kind: str  # prefill or decode
    rung: int | None
    t: float
    wall: float
    device: float
    host: float
    gpu_bound: bool
    #: `Law.price_group`'s (rank, view, target s, draft s) of every rank that ran
    #: a forward that prices: rows, or a dummy at a prefill step
    ranks: list
    priced: int  # the index in `ranks` of the costliest rank (the fit's row)

    @property
    def view(self) -> BatchView:
        return self.ranks[self.priced][1]


@dataclass
class _Req:
    seg: int
    sess: _Sess
    turn: int
    rank: int
    prompt: int
    cached: int
    out: int
    start: float
    done: int = 0
    gen: float = 0.0

    @property
    def left(self) -> int:
        return self.prompt - self.cached - self.done


@dataclass
class _Sess:
    lane: _Lane
    session: Session
    turn: int = 0
    rank: int | None = None
    history: int = 0  # the tokens the last turn left in its rank's KV


@dataclass
class _Lane:
    lane: Lane
    queue: deque
    active: int = 0


@dataclass
class _Rank:
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    duty: PrefillDuty = field(default_factory=PrefillDuty)
    inflight: int = 0
    tokens: int = 0


@dataclass
class SegmentRun:
    name: str
    start: float
    end: float
    requests: int


class Engine:
    def __init__(self, cfg: Config, law: Law) -> None:
        self.cfg, self.dep, self.law = cfg, cfg.deployment, law
        self.ranks = [_Rank() for _ in range(self.dep.dp)]
        self.steps: list[Step] = []
        self.runs: list[SegmentRun] = []
        self._seq = itertools.count()

    # -- arrivals -------------------------------------------------------------
    def _route(self, sess: _Sess) -> int:
        if sess.lane.lane.pin is not None:
            return sess.lane.lane.pin
        if sess.rank is None:
            sess.rank = min(
                range(self.dep.dp),
                key=lambda r: (
                    self.ranks[r].inflight * REQ_EQUIV + self.ranks[r].tokens,
                    r,
                ),
            )
        return sess.rank

    def _arrive(self, seg: int, sess: _Sess, t: float) -> None:
        turn = sess.session.turns[sess.turn]
        before = sess.rank
        rank = self._route(sess)
        cached = 0
        if sess.turn and before == rank:  # the history is in this rank's prefix cache
            cached = self.dep.cached(min(sess.history, turn.prompt - 1))
        sess.rank = rank
        req = _Req(seg, sess, sess.turn, rank, turn.prompt, cached, turn.out, t)
        r = self.ranks[rank]
        r.waiting.append(req)
        r.inflight += 1
        r.tokens += turn.prompt

    def _end(self, req: _Req, t: float, due: list) -> None:
        r = self.ranks[req.rank]
        r.inflight -= 1
        r.tokens -= req.prompt
        sess = req.sess
        sess.history = req.prompt + req.out
        sess.turn += 1
        self._open -= 1
        if sess.turn < len(sess.session.turns):
            gap = sess.session.turns[sess.turn].gap
            heapq.heappush(due, (t + gap, next(self._seq), req.seg, sess))
            self._open += 1
            return
        lane = sess.lane
        lane.active -= 1
        if lane.queue:
            nxt = _Sess(lane, lane.queue.popleft())
            lane.active += 1
            heapq.heappush(due, (t, next(self._seq), req.seg, nxt))
            self._open += 1

    # -- steps ----------------------------------------------------------------
    def _prefill_step(self, seg: Segment, t: float, due: list) -> float:
        dep = self.dep
        plan = {}
        for k, r in enumerate(self.ranks):
            if not r.waiting:
                continue
            budget, rows = dep.max_num_batched_tokens, []
            for req in r.waiting:
                if budget <= 0:
                    break
                if not req.done and len(r.running) + len(rows) >= dep.max_num_seqs:
                    break
                q = min(req.left, budget)
                rows.append((req, q))
                budget -= q
            if rows:
                plan[k] = rows
        if not plan:  # every waiting request is held by max_num_seqs: decode instead
            return self._decode_step(seg, t, due)
        tokens = {k: sum(q for _, q in rows) for k, rows in plan.items()}
        dp = dep.dp > 1
        dummies = [
            k for k, r in enumerate(self.ranks) if k not in plan and not r.running
        ]
        tail = any(q == req.left for rows in plan.values() for req, q in rows)
        moe = sum(tokens.values())  # a dummy's row reaches no expert (#3682)
        views = []
        for k, rows in plan.items():
            shapes = tuple(
                RequestShape(q, req.cached + req.done + q, False) for req, q in rows
            )
            view = BatchView(
                shapes,
                moe_routed_rows=moe if dp else None,
                moe_tokens=moe if dp else None,
                produces_output=any(q == req.left for req, q in rows),
                dp_rank=k if dp else None,
                group_dummies=len(dummies),
                group_prefills=dp,
                group_max_tokens=max(tokens.values()) if dp else None,
                group_tail=tail and dp,
                prefill_duty=self.ranks[k].duty.at(t),
                recurrent_state=dep.recurrent_state(shapes),
            )
            views.append((k, view))
        peer = views[0][1]
        for k in dummies:
            view = replace(
                dummy_view(peer), dp_rank=k, prefill_duty=self.ranks[k].duty.at(t)
            )
            views.append((k, view))
        ranks = self.law.price_group(views)
        priced = max(range(len(ranks)), key=lambda i: (ranks[i][2], i))
        device = max(x[2] + x[3] for x in ranks)
        top = ranks[priced][1]
        kind = "prefill" if top.produces_output else "middle"
        n_tok = sum(r.query_tokens for r in top.requests)
        host = self.law.host_s(kind, n_tok, len(top.requests))
        launch = self.law.host_s(kind, n_tok, len(top.requests), ("W_launch",))
        wall = max(device, host)
        gpu_bound = device > launch + PACED_S
        self._record(
            Step(
                seg.name,
                "prefill",
                None,
                t,
                wall,
                device,
                host,
                gpu_bound,
                ranks,
                priced,
            )
        )
        end = t + wall
        # ranks with only decode rows decode eagerly beside the prefill
        for k, r in enumerate(self.ranks):
            if k not in plan and r.running:
                self._advance(r, end, due)
        for k, rows in plan.items():
            r = self.ranks[k]
            for req, q in rows:
                finished = q == req.left
                req.done += q
                if finished:
                    r.waiting.remove(req)
                    req.gen = 1.0
                    if req.gen >= req.out:
                        self._end(req, end, due)
                    else:
                        r.running.append(req)
        self._tick(t, end, True)
        return end

    def _advance(self, r: _Rank, end: float, due: list) -> None:
        keep = []
        for req in r.running:
            req.gen += self.dep.per_step
            if req.gen >= req.out:
                self._end(req, end, due)
            else:
                keep.append(req)
        r.running = keep

    def _decode_step(self, seg: Segment, t: float, due: list) -> float:
        dep = self.dep
        widest = max(len(r.running) for r in self.ranks)
        rung = dep.rung(widest)
        dp = dep.dp > 1
        busy = [k for k, r in enumerate(self.ranks) if r.running]
        dummies = dep.dp - len(busy)
        q = dep.query
        moe = sum(len(self.ranks[k].running) for k in busy) * q  # dummies add none
        ranks = []
        for k in busy:
            rows = tuple(
                RequestShape(q, req.prompt + int(req.gen) - 1 + q, True)
                for req in self.ranks[k].running
            )
            view = BatchView(
                rows,
                graph_rows=rung,
                moe_routed_rows=(rung or widest) * dep.dp * q if dp else None,
                moe_tokens=moe if dp else None,
                produces_output=True,
                dp_rank=k if dp else None,
                group_dummies=dummies,
                prefill_duty=self.ranks[k].duty.at(t),
                recurrent_state=dep.recurrent_state(rows),
            )
            ranks.append((k, view, *self.law.price(view)))
        priced = max(range(len(ranks)), key=lambda i: (ranks[i][2], i))
        device = max(x[2] + x[3] for x in ranks)
        top = ranks[priced][1]
        host = self.law.host_s(
            "decode", sum(r.query_tokens for r in top.requests), len(top.requests)
        )
        wall = max(device, host)
        # A pipeline stage's decode steps are cut whole (`step_labels.PIPELINED`):
        # a fit keeps none, so none is GPU-bound there.
        bound = device >= host and self.law.stage is None
        self._record(
            Step(
                seg.name,
                "decode",
                rung,
                t,
                wall,
                device,
                host,
                bound,
                ranks,
                priced,
            )
        )
        end = t + wall
        for k in busy:
            self._advance(self.ranks[k], end, due)
        self._tick(t, end, False)
        return end

    def _tick(self, t: float, end: float, prefill: bool) -> None:
        for r in self.ranks:
            r.duty.add(t, end, prefill)

    def _record(self, step: Step) -> None:
        self.steps.append(step)

    # -- segments -------------------------------------------------------------
    def run_segment(self, i: int, seg: Segment, t: float) -> float:
        due: list = []
        self._open = 0
        start = t
        for lane in seg.lanes:
            state = _Lane(lane, deque(lane.sessions))
            for _ in range(min(lane.concurrency, len(lane.sessions))):
                sess = _Sess(state, state.queue.popleft())
                state.active += 1
                heapq.heappush(due, (t, next(self._seq), i, sess))
                self._open += 1
        n = sum(len(s.turns) for lane in seg.lanes for s in lane.sessions)
        while self._open:
            while due and due[0][0] <= t:
                _, _, _, sess = heapq.heappop(due)
                self._arrive(i, sess, t)
            if not any(r.waiting or r.running for r in self.ranks):
                t = due[0][0]
                continue
            if any(r.waiting for r in self.ranks):
                t = self._prefill_step(seg, t, due)
            else:
                t = self._decode_step(seg, t, due)
        self.runs.append(SegmentRun(seg.name, start, t, n))
        return t

    def run(self, segments: list[Segment]) -> Rehearsal:
        t = self.cfg.timing["server_start_s"]
        for i, seg in enumerate(segments):
            t = self.run_segment(i, seg, t) + self.cfg.timing["segment_overhead_s"]
        return Rehearsal(self.cfg, self.steps, self.runs, t, self.law.refused)


@dataclass
class Rehearsal:
    cfg: Config
    steps: list[Step]
    runs: list[SegmentRun]
    wall_s: float  # server start to stop
    refused: int

    @property
    def gpu_minutes(self) -> float:
        return self.wall_s / 60.0


def rehearse(cfg: Config, segments: list[Segment], law: Law) -> Rehearsal:
    return Engine(cfg, law).run(segments)
