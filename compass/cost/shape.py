# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The projection a cost backend prices: one row per request, and its sums.

**Every sum runs over requests, one at a time.** `BatchView` holds one row per
request and every shape sum is a function of those rows: no constructor takes
a sum in place of the rows, and no supplied sum can disagree with the rows it
was computed from. That is the point rather than fastidiousness: collapsing a
batch to `tokens x history` and multiplying makes the quadratic term and the
cross term fixed multiples of each other over every batch a scheduler can
build. A fit cannot then separate them, and a feature computed wrongly is
indistinguishable from one that is merely unconstrained. Summing per request
was the repair.

State the property precisely, because a stronger claim was made here and it
was measured false. The type does not make the collapsed form unreachable.
A one-row `BatchView` *is* `tokens x history` -- `RequestShape(512, 2048)`
alone sums to 1048576 where the two 256-token rows it collapses sum to
524288 -- and nothing in the type ties the row count to the number of
requests a scheduler scheduled. Shadowing a reader is refused outright (see
`_refuse_shadowing`); a subclass that adds a field and redefines nothing is
accepted, and its sums still come from its rows. That closes the two routes
that fabricate a reading from a field a subclass added. The row count it does
not close and cannot: what closes that is the projection -- one row per
scheduled request, built by whoever holds the scheduled batch -- and that
builder does not live in this package yet.

`BatchView.graph_rows` is a batch-level scalar, correctly so, because a rung is a
property of the replayed graph rather than of any row. Two disagreements with
the rows are refused: a rung with no decode rows names a graph that replayed
nothing, and a rung narrower than the decode row count makes the padding
negative. Both are contradictions the rows settle by themselves. A rung far
wider than the rows is not -- rows cannot contradict a width, only a ladder of
captured widths can, and `StepStubBackend` has no ladder -- so such a rung is
priced and labelled rather than refused: a `BatchView.graph_rows` of
`10**9` on one decode row prices `decode.graph_padding` at 99.9999999 s, and
that term's provenance says the width was supplied and nothing here bounds
it. A test prices that batch, so a successor who bounds the rung fails a
test rather than leaving this paragraph stale.

The decode padding feature is the *rung's* rectangle, `rung.max - Sum`, and
not the batch's `len.max - Sum`. A replayed graph runs its rung's worth of
rows whatever the batch brought, so the batch's rectangle understates the
padding by exactly the ratio between the two -- which reads as a small
correction at a full rung and a large one at an empty one, and survives
evidence-widening because it is wrong in proportion to something nobody is
plotting. A rung on a step with no decode work is refused outright: that is
the same error in its other direction, a graph charged for a prefill that
replayed nothing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property


def _refuse_shadowing(owner: type, cls: type) -> None:
    """Refuse a subclass of `owner` that redefines anything `owner` reports.

    The shape features are functions of the rows, which is the property the
    whole form rests on -- but a subclass is accepted by the `isinstance`
    check the backend makes, and a subclass that redefines a reader can hand
    back a number that came from a field it added rather than from the rows.
    `cached_tokens` fabricates the cross term directly; `prefill` synthesises
    a single row holding a whole batch's tokens against a whole batch's
    history, which is the collapsed form the summing exists to keep out.
    Refusing that is the same call `StepCost` in this package already makes,
    for the same reason.

    The protected set is read off `owner` rather than listed, so a reader
    added later is covered the day it is added. `__post_init__` is added to
    it by name because it is the only non-public member whose replacement
    also changes what the object reports: it is where a row's integers and a
    rung's width are checked, and a subclass that drops it admits shapes the
    sums are not defined over.
    """
    protected = {
        name
        for name in (*vars(owner), *owner.__annotations__)
        if not name.startswith("_")
    } | {"__post_init__"}
    shadowed = sorted(protected & set(cls.__dict__))
    if shadowed:
        raise TypeError(
            f"{cls.__name__} redefines {', '.join(shadowed)} of "
            f"{owner.__name__}; the shape sums are functions of the rows, and "
            "a reader that answers from anything else is what summing per "
            "request exists to prevent"
        )


@dataclass(frozen=True)
class RequestShape:
    """One request's share of one step, as the scheduler sized it.

    `query_tokens` is what this step computes for the request: a prefill chunk,
    or the one-or-more tokens a decode step verifies. `context_tokens` is the
    KV that attention reads, which for a prefill chunk is what was cached plus
    the chunk itself. `decode` is given rather than inferred, because a
    one-token prefill and a one-token decode are the same pair of integers and
    different work.
    """

    query_tokens: int
    context_tokens: int
    decode: bool

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _refuse_shadowing(RequestShape, cls)

    def __post_init__(self) -> None:
        if self.query_tokens < 1:
            raise ValueError(
                f"a scheduled request computes at least one token, got "
                f"{self.query_tokens}"
            )
        if self.context_tokens < self.query_tokens:
            raise ValueError(
                f"{self.context_tokens} context tokens is fewer than the "
                f"{self.query_tokens} being computed; attention reads at least "
                "what this step writes"
            )

    @property
    def cached_tokens(self) -> int:
        """The history this step did not compute: N_KV minus N_Q."""
        return self.context_tokens - self.query_tokens


def _per_request(
    rows: Sequence[RequestShape], quantity: Callable[[RequestShape], int]
) -> int:
    """Add one quantity over rows, evaluating it on a row before adding.

    Every shape feature below comes through here. The alternative is to
    collapse the batch to a token count and a history length first and
    multiply those, which produces features that are fixed multiples of one
    another and cannot be told apart afterwards.
    """
    total = 0
    for row in rows:
        total += quantity(row)
    return total


def token_graph_bucket(buckets, peak: int, split: bool, refused: bool) -> int:
    """The prefill token-graph bucket a data-parallel group's step replays, as
    ATOM's `ForwardMode._pad_to_token_graph` picks it: the smallest of
    `buckets`, ascending, that holds `peak`, the most tokens a rank of the
    group runs; 0 past the largest, on a step the group splits for two-batch
    overlap (`split`) and on one an attention backend refuses a graph for
    (`refused`), all of which ATOM runs eagerly."""
    if split or refused:
        return 0
    return next((b for b in buckets if b >= peak), 0)


def sum_tokens(rows: Sequence[RequestShape]) -> int:
    """Query tokens this step computes."""
    return _per_request(rows, lambda r: r.query_tokens)


def sum_query_square(rows: Sequence[RequestShape]) -> int:
    """Sum N_Q^2 -- the same quantity the scheduler publishes as `sqsq`."""
    return _per_request(rows, lambda r: r.query_tokens * r.query_tokens)


def sum_query_context(rows: Sequence[RequestShape]) -> int:
    """Sum N_Q.N_KV -- the scheduler's `sqsk`."""
    return _per_request(rows, lambda r: r.query_tokens * r.context_tokens)


def sum_query_cached(rows: Sequence[RequestShape]) -> int:
    """Sum N_Q.(N_KV - N_Q), which is `sqsk` minus `sqsq` and not a new reading."""
    return _per_request(rows, lambda r: r.query_tokens * r.cached_tokens)


def sum_context(rows: Sequence[RequestShape]) -> int:
    """Sum N_KV -- the scheduler's `sk`."""
    return _per_request(rows, lambda r: r.context_tokens)


#: The time constant, in seconds, `PrefillDuty` weights a rank's past forwards by.
DUTY_TAU = 4.0


class PrefillDuty:
    """A rank's prefill duty over its forwards, as `BatchView.prefill_duty`
    states it at each one's entry: the share of the time before `t` that the
    rank spent in forwards of prefill steps, each instant weighted by
    `exp(-(t - instant) / tau)` over `tau`, so a rank that has run nothing but
    prefill forwards for long reads 1 and one that has run none for long reads
    0. A forward runs from its entry to its exit on one clock, the worker's
    `t_enter_ns` and `t_exit_ns` on a real record and the engine's clock on a
    simulated run; forwards on a rank do not overlap. The time between them
    counts as no prefill.

    `at(t)` is the duty at `t`; `add` adds a forward from `enter` to `exit`,
    `prefill` whether its step is a prefill step of its group, after every
    forward that exited before it. A time before the last forward's exit
    reads the duty at that exit, and a forward entered before it is taken to
    start there: a clock that places a forward's entry a little before its
    predecessor's exit moves no duty back.
    """

    def __init__(self, tau: float = DUTY_TAU) -> None:
        if not tau > 0:
            raise ValueError(f"a duty's time constant is positive, not {tau}")
        self.tau = tau
        self.duty = 0.0  # at `self.time`
        self.time = None

    def at(self, t: float) -> float:
        if self.time is None:
            return 0.0
        return self.duty * math.exp(-max(t - self.time, 0.0) / self.tau)

    def add(self, enter: float, exit_: float, prefill: bool) -> None:
        if exit_ < enter:
            raise ValueError(
                f"a forward exits at {exit_} s, before its entry at {enter} s"
            )
        if self.time is not None:  # a forward starts no earlier than the last exit
            enter = max(enter, self.time)
            exit_ = max(exit_, enter)
        start = self.at(enter)
        decay = math.exp(-(exit_ - enter) / self.tau)
        self.duty = start * decay + (1.0 - decay) * bool(prefill)
        self.time = exit_


#: The refusal of a backend with no vision encoder in what it prices from.
IMAGES = "a step with image tokens, and no vision encoder in what this prices from"
#: What a term priced on a `BatchView.skips_attention` view notes.
NO_ATTENTION = (
    "a forward that runs no attention, its attention features counted zero: "
    "estimated, from no observed forward without attention"
)


@dataclass(frozen=True)
class Logprobs:
    """The output logprobs an engine computes on the device in one step.

    `rows` is the rows it computes them for, `passes` each kernel's format and
    the times it reads and writes a row's vocabulary, and `top` the most likely
    ids it picks a row, by a top-k over the last pass's format: 0 for no top-k,
    -1 for the whole vocabulary.
    """

    rows: int
    passes: tuple[tuple[str, int, int], ...]
    top: int = 0


@dataclass(frozen=True)
class BatchView:
    """The projection a cost backend is handed: one row per scheduled request.

    This is the type the backend seam deliberately leaves to whoever prices a
    step, and it lives in this package because the no-engine-imports property
    belongs to a package rather than to a type: the scan that enforces it
    reads the files here and nothing else, so a projection written beside the
    engine would be asserted by nobody. Nothing in this module names an engine
    class. Whoever holds a scheduled batch reads the integers off it and
    builds these rows.

    Every shape sum is a function of the rows: no constructor argument takes a
    sum in place of them, so a caller cannot supply a collapsed pair of
    scalars instead, and cannot supply a sum that disagrees with the rows it
    was supposedly computed from. `graph_rows`, `moe_routed_rows` and
    `produces_output` are the batch-level scalars: a rung is a property of the
    replayed graph, and `moe_routed_rows` is the rows the data-parallel group's MoE
    gather carries, which the MoE segment is priced from. It is None on one
    rank. `draft_moe_routed_rows` is the rows the same gather carries on an MTP
    draft's first pass, which runs each rank's own token count; None on one
    rank or with no such drafter. `draft_group_bs` is the batch a block
    drafter's pass runs at on every rank of a data-parallel group, the
    group's `running_bs` (`ForwardMode.decide`), which it pads its block to,
    so its MoE gather carries that many blocks from each rank; None on one
    rank or with no block drafter. `draft_bs` is the batch an MTP drafter's
    later passes run at, a row a sequence, padded past the rows: the step's
    `running_bs`, a draft graph replaying them or not; None for a block
    drafter or one of one draft, or with none. `draft_rows` is the rows the
    gather carried on the later passes of an MTP drafter that ran them at
    the rows, as a record's line from before ATOM padded them states: every
    rank's, or, where a rank prefilled, a floor on them, the widest rank's and
    one a peer; None in any other view.
    `target_bs` is the step's
    `running_bs` where a target that replays no graph pads past its rows: an
    eager decode every DP rank decodes in, its model; a sampling prefill, its
    LM head; else None. `moe_tokens` is the real tokens among
    `moe_routed_rows`: a padded gather fills the rest with pad rows that all carry
    token 0 at position 0. None on one rank. `produces_output` says whether
    the step runs its LM head, not whether a token is kept: on a pure middle
    prefill chunk False for an engine that skips the head, True for one that
    runs it and drops the token; None when the caller did not say.
    `micro_batch_tokens` is the two-batch-overlap split the data-parallel group
    agreed, a group of one included: per micro-batch, each rank's token
    count. It is None when the step is not split. `dp_rank` is this rank's
    slot in the data-parallel group's counts, `micro_batch_tokens`' among them; None on one rank
    or when the caller did not say. `dp_dummy` says the step is a DP rank's
    dummy forward, run because a peer has work and this rank has none; False
    on one rank. `group_dummies` counts the ranks of the data-parallel group
    that run a dummy forward at this step, this one among them when
    `dp_dummy`; 0 on one rank. `empty_dummies` says those dummies are empty
    batches, as ATOM's `dummy_execution` builds them: every row they run is a
    pad row, which `moe_tokens` does not count and which routes to no expert.
    Without it, as a record from before ATOM's dummy was empty states them,
    a dummy's row is scheduled, counted in `moe_tokens` and reaches the MoE
    gate, and every dummy runs the same rows, from token 0 at position 0, so
    the group's dummies route alike.
    `group_prefills` says some rank of the data-parallel group
    prefills at this step; False on one rank. `group_tail` says some rank of
    the group finishes a prompt's prefill at this step, which runs the decoder
    on that tail on every rank of the group, its MoE collectives being the
    group's (DeepSeek-V4.1); False on one rank. `group_tail_bs` is the requests
    each of those tails runs at, the group's `running_bs`, this rank's too where
    it finishes no prompt; None where `group_tail` is False or the source does
    not state it. `group_decodes` says some rank
    decodes beside one that prefills, which runs that decoder on them all too;
    False on one rank. `group_max_tokens` is the most
    tokens any rank of the group scheduled at this step, which ATOM picks the
    step's prefill token-graph bucket by (`ForwardMode._pad_to_token_graph`),
    never fewer than this rank's; None on one rank. `group_rows` is every
    rank's rows its group's MoE gather sends at this step, in rank order
    (ATOM's `DPMetadata.get_sizes_across_dp`): its tokens, an idle rank's
    row, or each rank's token-graph bucket where one replays; ``()`` where
    the step may replay a bucket its record does not state; None on one
    rank or when the caller did not say. `group_needs_eager` says
    the attention backend of some rank of the group, a group of one included,
    refuses a graph for this step (`DPSyncResult.any_rank_needs_eager`), so
    the group runs it eagerly and replays no token graph for its prefill.
    `prefill_duty` is the share of the time before this step that its rank
    spent in forwards of steps its data-parallel group prefilled at (on one
    rank, its own), exponentially weighted with time constant `DUTY_TAU`
    (`PrefillDuty`), at the step's entry; None when the caller did not say.
    `image_tokens` counts the
    scheduled tokens whose embedding the step's vision encoder supplies; a
    backend that has no basis for pricing that encoder refuses a step with any.
    `recurrent_state` is a KDA model's recurrent state work on the step, four counts the
    rows do not carry: the rows holding a state, the midstep checkpoints the
    forward writes, the rows reading their state from another slot (a fork),
    and the state moves and checkpoint copies run before the forward; None for
    a model with no KDA layer or when the caller did not say
    (`runner.projection.kda_counts`). `skips_attention` says the forward runs
    no attention: a dummy prefill of ATOM's startup sweep for dynamic chunking,
    whose attention returns before it starts (a DP dummy keeps `dp_dummy`).
    A backend that reads it counts the attention features zero and notes the
    price `NO_ATTENTION`; `_group_step_seconds` refuses any other.
    `graph_tokens` is the tokens of the graph a step holding a prompt replays,
    which it pads its own to, on every rank of the group, an idle or a decoding
    one too; None for a step that replays none, or when the caller did not say.
    The step roofline alone reads it.
    `lm_head_unpadded` says the LM head of a step that replays a graph runs
    outside it, on the rows it samples and on no pad row; False where the graph
    holds the head. The step roofline alone reads it.
    `logprobs` is the output logprobs the step computes, None where no request
    asks or the caller did not say. The step roofline alone reads it.
    `decode_tokens` is the rows a decode every rank of the group runs is padded to
    (`ForwardMode.running_tokens`), an idle rank's too, where they are not one of its
    requests' tokens for each of `running_bs`: a peer's verify is longer, its own
    differ, or a token graph packs them. None else, or when the caller did not say.
    The step roofline and the op level read it.
    `draft_blocks` is the fewest blocks a block drafter drafts in a group whose every
    rank decodes: one a request here, and on each peer its scheduled tokens over the
    group's longest query, rounded up. None else, or when the caller did not say. The
    step roofline alone reads it.
    `checkpoint_offsets` is, for each midstep checkpoint the forward writes outside
    its request's live state slot, that request's index in `requests` and its tokens
    the forward runs before it; ``()`` with none or when the caller did not say. The
    step roofline alone reads it.
    `replayssm` is what a decode under ReplaySSM moves besides the records it writes:
    the records its rows read back, and the rows that store their state; None on any
    other step or when the caller did not say. The step roofline alone reads it.
    `samples` says a request of the step draws its token at a temperature or asks for
    its logprobs; False when the caller did not say. `draws` is the requests that draw
    at a temperature and `filtered` those of them behind a top-k or top-p filter, 0 when
    the caller did not say. The step roofline alone reads them.

    What this does not do is make the collapsed form unreachable: one row is
    a legal batch, and a one-row batch is `tokens x history` by construction.
    The row count is the projection's guarantee, not the type's.
    """

    requests: tuple[RequestShape, ...]
    graph_rows: int | None = None
    moe_routed_rows: int | None = None
    draft_moe_routed_rows: int | None = None
    draft_group_bs: int | None = None
    draft_bs: int | None = None
    target_bs: int | None = None
    produces_output: bool | None = None
    micro_batch_tokens: tuple[tuple[int, ...], ...] | None = None
    image_tokens: int = 0
    moe_tokens: int | None = None
    dp_rank: int | None = None
    dp_dummy: bool = False
    group_prefills: bool = False
    draft_rows: int | None = None
    group_dummies: int = 0
    empty_dummies: bool = False
    group_max_tokens: int | None = None
    group_rows: tuple[int, ...] | None = None
    group_needs_eager: bool = False
    group_tail: bool = False
    group_tail_bs: int | None = None
    group_decodes: bool = False
    prefill_duty: float | None = None
    recurrent_state: tuple[int, int, int, int] | None = None
    skips_attention: bool = False
    graph_tokens: int | None = None
    lm_head_unpadded: bool = False
    logprobs: Logprobs | None = None
    checkpoint_offsets: tuple[tuple[int, int], ...] = ()
    replayssm: tuple[int, int] | None = None
    samples: bool = False
    draws: int = 0
    filtered: int = 0
    decode_tokens: int | None = None
    draft_blocks: int | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _refuse_shadowing(BatchView, cls)

    def __post_init__(self) -> None:
        rows = tuple(self.requests)
        object.__setattr__(self, "requests", rows)
        if not rows:
            raise ValueError(
                "a step with no requests has no shape to price; the engine runs "
                "no forward for an empty batch, so one arriving here is a "
                "projection built from the wrong thing"
            )
        for row in rows:
            if not isinstance(row, RequestShape):
                raise TypeError(f"not a request shape: {row!r}")
        if self.recurrent_state is not None:
            counts = tuple(self.recurrent_state)
            object.__setattr__(self, "recurrent_state", counts)
            if len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts):
                raise ValueError(
                    f"recurrent state {counts!r} is not four counts: state rows, "
                    "saves, forks and moves"
                )
        if self.group_rows is not None:
            object.__setattr__(self, "group_rows", tuple(self.group_rows))
        peak = self.group_max_tokens
        if peak is not None and peak < sum_tokens(rows):
            raise ValueError(
                f"group max tokens {peak} is fewer than the {sum_tokens(rows)} "
                "this rank scheduled"
            )
        if self.graph_tokens is not None and self.graph_tokens < sum_tokens(rows):
            raise ValueError(
                f"a graph of {self.graph_tokens} tokens is smaller than the "
                f"{sum_tokens(rows)} it replays"
            )
        if self.graph_rows is None:
            if self.lm_head_unpadded and self.graph_tokens is None:
                raise ValueError(
                    "an unpadded LM head on a step with no graph rows or tokens"
                )
            return
        decode = self.decode
        if not decode:
            raise ValueError(
                f"capture rung {self.graph_rows} on a step with no decode "
                "requests: a rung names a replayed graph, and a step that "
                "replayed nothing has none"
            )
        if self.graph_rows < len(decode):
            raise ValueError(
                f"capture rung {self.graph_rows} is smaller than the "
                f"{len(decode)} decode requests it pads, which would make the "
                "padding negative"
            )

    # The rows never change, so neither do these: each is computed on its
    # first read and kept, where a step's pricing reads them many times.
    @cached_property
    def prefill(self) -> tuple[RequestShape, ...]:
        return tuple(row for row in self.requests if not row.decode)

    @cached_property
    def decode(self) -> tuple[RequestShape, ...]:
        return tuple(row for row in self.requests if row.decode)

    @cached_property
    def graph_padding(self) -> int:
        """`rung.max N_KV - Sum N_KV` over the decode rows; 0 with no rung."""
        rows = self.decode
        if self.graph_rows is None or not rows:
            return 0
        widest = max(row.context_tokens for row in rows)
        return self.graph_rows * widest - sum_context(rows)
