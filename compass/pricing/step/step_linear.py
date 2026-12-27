# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The step linear law: one rank's step priced by a fitted linear law.

An ATOM step is prefill or decode, never both. Prefill has one coefficient
vector, decode one per capture rung, each over the features `StepStubBackend`
reads:

    prefill:        [1, tokens, Sum N_Q^2, Sum N_Q.(N_KV - N_Q)]
    decode, rung r: [1, Sum N_KV, r.max N_KV - Sum N_KV]

An engine that batches prefill and decode rows in one, as vLLM and SGLang do, has
a law of the mixed form:

    prefill or mixed:         [1, rows, attention, products]
    decode, `EAGER`, vLLM:    [1, rows, Sum N_KV, engine_context, launched_context,
                               products], up to `SPLIT_ROWS` rows
    decode, `EAGER_WIDE`:     the same, above `SPLIT_ROWS` rows
    decode, `EAGER`, SGLang:  [1, rows, attention, products], its graph's rows

The first one's `rows` are every request's tokens; `attention` and `products` are
the seconds of all layers' attention and matrix products, each timed alone, which
the law states under `operators` (`Operators`). One vector prices prefill and
mixed steps, as one attention launch takes the rows of both; a prefill price and
a decode price added would charge the body's fixed cost twice. A decode vector's
context columns are what bounds its attention launch: the card's memory reads
Sum N_KV, its busiest engine `engine_context`, and `launched_context`, rows x max N_KV,
is what the launch has work groups for, past the end of a shorter row too. Its
`products` are the seconds of the step's matrix products, launched back to back, from
the same `operators`. Each vector states
`long_context`, whether the steps it was fitted on hold a row of more than
`LONG_CONTEXT` tokens of context, where vLLM runs another attention kernel: a step
on the other side counts as outside the vector's hulls. SGLang's steps are all on
the short side: its kernels do not change. The `operators` name its kernels, and
time a decode launch as they do a prompt's, so one vector prices the graph decodes
of every size and the eager ones.

A prefill vector may add `history`, Sum (N_KV - N_Q): the KV a chunk reads
on its cached history, which a short chunk on a deep history pays apart from
its attention arithmetic; then `cached_seqs`, its rows with cached context
(N_KV above N_Q), each of which adds a cost whatever its history's length;
then `short_hinge`, max(0, K - Sum N_Q), the tokens the chunk falls short of
the vector's `short_knee` K: a MoE prefill reads every routed expert's weights
until each expert's rows fill a tile, a floor a short chunk pays that the
tokens term does not (`step_linear_fit.SHORT_HINGE_ENV`);
and then `moe_rows`, the rows the data-parallel group's MoE gather carries
(`BatchView.moe_routed_rows`), which every rank's MoE runs on.
After `moe_rows` it may add `serial_moe_rows`: `moe_rows` on a step the group did
not split for two-batch overlap (`BatchView.micro_batch_tokens` None), else 0, the MoE
rows no second micro-batch overlaps.
Then it may add `cold_peer_rows` (`cold_peer_rows`): the rows the group's MoE
gather carries from the rank's peers, `moe_rows` less its own tokens, times one
less its `BatchView.prefill_duty`, the share of the last seconds the rank spent
in its group's prefill steps (`shape.PrefillDuty`, at `DUTY_TAU`). On cell A
(DeepSeek-V4.1, DPA4-EP4) a prefill step that several ranks run right after
decode steps costs more than the same step deep in a stretch of prefill steps,
by about the peers' share of the gather: the prefill vector fitted without the
column priced the stretches (the warmup's first turns, c=256's prefill queue)
about 5% high and the isolated prefills of c=8 to c=128 2-4% low (#3747). A
vector with the column states its `duty_tau`, which must be `DUTY_TAU`, and a
step stating no `prefill_duty` is refused.
After it a prefill vector may add `gather_rows` (or `gather_pad_rows`) and
`moe_imbalance` (`GATHER_COLUMNS`, `gather_column`), each over its
data-parallel group's MoE gather and 0 on one rank. `gather_rows`
(`gather_rows`) is the rows the gather carries: on a step whose group replays a
prefill token graph every rank runs the bucket (`token_bucket`,
`ForwardMode._pad_to_token_graph`), so the gather carries `ranks` buckets,
however few tokens each rank scheduled, its pad rows reaching no expert; on one
it runs eagerly the variable-length gather carries each rank's own count,
`moe_rows`. `gather_pad_rows` (`gather_pad_rows`) is the pad rows alone,
`gather_rows` less `moe_rows`: the gather's rows past those its ranks scheduled
under a token graph, 0 on a step run eagerly. It spans what `gather_rows` adds
to `moe_rows` without repeating it (#3720: on cell A's e3v2 record
`gather_rows` held a VIF of 150 against `moe_rows`, its pad rows 2.5), and a
vector takes one of the two. `moe_imbalance` (`moe_imbalance`) is the rows by which a group
running that variable-length gather is uneven: `ranks` times its
`group_max_tokens` less its `moe_rows`, the rows its busiest rank holds past an
even share, where that is at least `min_spread` of `moe_rows`, else 0, and 0
on a step that replays a token graph, whose ranks all run the bucket.
`uneven_rows` (`uneven_rows`), after it, is the `moe_rows` of a step whose
`moe_imbalance` at that `min_spread` is not 0, else 0: the rows of a gather its
group runs uneven, each of which waits on the busiest rank at every layer's
collective. It spans what `moe_imbalance` adds to the base columns without
repeating `tokens` and `moe_rows` on the busiest rank (#3720: on cell A's e3v2
record `moe_imbalance` held a VIF of 17.4 and pushed `moe_rows` to 18.8,
`uneven_rows` 1.7 and 5.7). A vector
with any of them states `ranks`, its group's width, and one with
`moe_imbalance` or `uneven_rows` its `min_spread`; `gather_rows` and
`gather_pad_rows` take the vector's `buckets`, so they come with `padding`. A
data-parallel step stating no `group_max_tokens` is refused.
After the gather columns it may add `tail_peers` (`tail_peers`), stating its
group's width `ranks` as they do: on a data-parallel rank's own prefill forward
at a step whose group runs a finishing prompt's tail (`BatchView.group_tail`),
the group's other ranks running real rows, `ranks` less one less its
`group_dummies`; else 0, on one rank and on a dummy forward, whose tail
`eager_dummy_tail` prices. The tail runs the decoder on every rank of the
group, its MoE collectives being the group's (DeepSeek-V4.1), and each peer
running a real prefill beside it holds the group past the max of its ranks'
prices: on #752's cell A v2 (DPA4, MoE over TP) the prefill vector fitted
without the column on its calibration record and three addenda priced the
output prefill steps of 2-4 real ranks 3-6% low in-sample (about 8 ms a real
peer) and on the c=64-512 targets alike, their middle chunks within 2%.
After `seqs` and `out` it may add `more_rows` and `many_rows` (`FURTHER_ROWS`),
the step's requests past its first: up to `MORE_ROWS` of them in the one, those
beyond in the other, whether or not the step produces output. On
MiniMax-M3.1's calibration records (#6255) a pipeline stage's device runs 2.3
to 2.6 ms longer for each of the former and 0.6 to 1.3 ms for each of the
latter, at the same tokens, their squares and their contexts, and a lone
request that produces output costs nothing more.
After these it may add `peer_small` and `peer_large` (`peer_share`):
on a data-parallel rank's own prefill forward, output or middle chunk, whose
peers run real rows (its group's MoE gather, `BatchView.moe_routed_rows`, carrying
more rows than its own tokens), 1 in the first where those peer rows are under
`PEER_SMALL` of its own and 1 in the second where they are not, else 0; 0 on
one rank and on a dummy forward. Each rank's forward waits on its peers' at
every layer's MoE collective, and a peer's small real prefill costs the group
device time a max over its ranks' prices does not hold: on cell B's P (#3720,
DeepSeek-V4.1 DP2 EP2, store_bF5) steps whose largest rank ran 8k-24k tokens
beside a peer under a quarter of them ran 21-28 ms over the law on every
record, beside a larger peer 6-10 ms and beside a dummy 1-3 ms, both ranks'
device windows alike and their host launches long done.
Then, for a model with KDA layers (`kda_layers`: Kimi-K3), it may add `KDA`, the
recurrent state work its step does beside the tokens (`kda_columns`), four of
them the step's `BatchView.recurrent_state` counts: `kda_seqs`, the rows holding a KDA
state (each read and written once); `kda_saves`, the midstep checkpoints the
forward writes; `kda_forks`, the rows that read their state from another slot
(a prefix-cache hit resuming at a checkpoint slot; Kimi-K3.1's PAGE-backed
checkpoints restore instead, a move); `kda_moves`, the state slot moves and
paged checkpoint copies run before the forward; and, off the rows,
`kda_pad_blocks`, the padding of the prefill rows' last chunks in chunks,
`Sum ceil(N_Q / c) - N_Q / c` at the recurrence's chunk `c` (`KDA_CHUNK`). The chunk kernel's work is
`Sum ceil(N_Q / c)` chunks, which `tokens` holds but for that padding: a column
of the chunks themselves is `tokens / c` but for it: on synthetic Kimi records
(`tests/compass/test_step_linear_kda.py`) its VIF against the other columns was
1.2e5, the padding's 2.0. A vector with these columns states its
`kda_chunk`, which must be `KDA_CHUNK`, and a step stating no `recurrent_state` is
refused.
Last, a prefill vector may add `padding`, the rows its token graph runs past
the step's tokens (`token_padding`): ATOM replays a prefill's first layers at
the smallest of the vector's `buckets`, the prefill token-graph buckets the
runner recorded, that holds the most tokens any rank of the data-parallel group
scheduled. A data-parallel step stating no `group_max_tokens` is refused unless
its group split it for two-batch overlap or runs it eagerly for an attention
backend (`token_padding`), and a vector with a `padding` coefficient states its
`buckets`.
After it a prefill vector may add `graph_tokens` and `graph_query_cached`
(`GRAPH_COLUMNS`, `graph_columns`): its `tokens` and its `query_cached`,
Sum N_Q.(N_KV - N_Q), on a step that replays a prefill token graph
(`token_bucket` above 0), else 0. On #3720's cell A (DeepSeek-V4.1, DPA4-EP4)
a chunk the token graph replays pays about 3.5-4 us more per token than an
eager one, about what `padding` prices each pad row at, whatever its history:
the vector fitted without the columns priced eager prefills within 1% (p50)
and the prefilling rank of a token-graph step of 3k-7k tokens 10-20% low, on
the e3v2 calibration record and on the agentic targets alike. Its dummy peers,
priced at the bucket's pad rows, then set the group's price, which so holds
none of the chunk's attention over its history: 10-18% low at 150k-400k
cached tokens. Those chunks are the follow-up turns of agentic sessions, whose
device time sits on their TTFT at low concurrency. A vector with either column
states its `buckets`.
After it a prefill vector may add `eager_dummy` and `eager_dummy_tail`
(`eager_dummy`): 1 on a data-parallel rank's dummy forward in a prefill step
its group runs eagerly, past the largest of `buckets` (or with none), and the
second only where the group also runs a finishing prompt's tail, else 0. Such a
dummy (`dummy_view`, the row a record's dummy line states) is priced by the
prefill vector like any rank, and the group's step is the max over its ranks:
on real DPA records it holds its peers for about as long as a full-budget
prefill, whatever their tokens, which a one-token row's other features do not
carry.
Last of all a prefill vector may add `short` (`step_linear_fit.PREFILL_SHORT_ENV`):
`max(0, K - tokens)` at the vector's `short_tokens` K, the tokens a short step
falls below K. A short prefill's device labels sit on its host launch's pace
(GLM-5.3-Flash's eager prefill launch runs ~70 ms whatever its tokens), so a
vector over `[1, tokens, ...]` alone takes its intercept from them and prices
the device-bound steps between them and the full step budget high: on
wuhuikx/LLM-Booster#752's CAL (cal.v2 + cal.add1, TP4) 1-6k-token prefills read
7-23% over their labels in-sample, and the targets' middle chunks of 2-4k
tokens 12-19% over. The
column gives the short steps their own slope, so `step` and `tokens` follow the
device-bound ones. A vector with it states `short_tokens`, a positive token
count.
A prefill vector stating its `buckets` may hold, under `eager` (`EAGER_KEY`), a
second vector with its own coefficients and hull: a step its group runs eagerly
(`token_bucket` 0) is priced by that one, its terms named
``prefill.eager.<feature>``, and only a step that replays a token graph by the
first. Such a group's step is not the max over its ranks' sums. The ranks meet
at every layer's collectives, so the group runs its longest attention over
cached history, its longest output tail and its longest rest, whichever ranks
hold them: each rank is charged, beside its own price, what it waits for the
group's longest of each of `EAGER_PHASES` (`eager_waits`). A dummy forward
finishes no prompt, so it brings that vector no `seqs` and no `out`. On
wuhuikx/LLM-Booster#752's cell B (DeepSeek-V4.1, P at DP2 EP2) the device windows
of an eager step's two prefilling ranks differ by 1 ms at the median where one
vector over both kinds of step prices them 57 ms apart, and that vector prices
such a step 5% high where both run near their token budget and no prompt ends.

A law prices one rank's step; the runner takes the group's step as the max
over its ranks, each with its waits (`runner.overrides.phase_wait`). Its
parallel layout is its `engine_config`'s, which a run
checks; a law stating `key` is refused. A backend built for a data-parallel
width above 1 names `UNIFORM_ROUTING` among every step's treatments: the MoE
segment is priced as if routing spread tokens evenly over the experts, which
no feature carries. A run refuses a law whose `platform` differs from the one
its spec states in any field, naming each and both values.

A pipeline's law is one part per stage, each a law of its own, which prices
that stage's work alone (`run.stage_part`): a backend built from a part states
its `stage`, ``(rank, stages)``, which the runner holds to its own.

A decode vector may add one MoE column over `n`, the real tokens the step's
MoE runs on: a data-parallel group's gathered tokens (`BatchView.moe_tokens`),
or on one rank, which has no `moe_routed_rows`, the step's own; a data-parallel step
stating no `moe_tokens` is refused. The column is `moe_tokens`, `n` itself, or
`moe_experts`, the routed experts those tokens are expected to reach,
`E (1 - (1 - K/E)^m)` for the law's `moe_routing` `{"experts": E, "top_k": K}`,
over `m`, `n` with the group's dummy forwards (`BatchView.group_dummies`)
counted as one token: each dummy runs one row, token 0 at position 0, so
together they reach one token's experts, where `n` counts each dummy's row.
Under a drafter a dummy runs `mtp_k + 1` rows, and `m` merges one row per dummy.
The gather pads every rank to the rung, and a pad row reaches no expert
(before #2340, the one expert set of token 0), so at one rung the MoE's work
follows the group's real tokens, which an uneven spread over the ranks leaves
well below the rung's rows. A law whose decode vector carries `moe_experts`
and that states no `moe_routing` is refused.
Before the MoE column a decode vector may add `row_padding` (`row_padding`), its
rows' own rectangle less their context, `len.max N_KV - Sum N_KV`: how uneven
the requests the step decodes are, apart from the slots its rung adds past them,
which `graph_padding` also holds. At one data-parallel rank the two follow each
other within a rung; a step whose rung a wider peer set separates them.
After it a decode vector may add `padded` (`padded`), 1 on a step whose decode
rows are fewer than its capture rung, a graph replayed with pad rows, else 0
(0 eager). On GLM-5.3-Flash at TP4 with MTP3 (#3720, wuhuikx/LLM-Booster#752)
a decode graph replayed with pad rows runs 11-18 ms longer than the same rung's
full one at rungs 16-64, whatever the padding: a padding column, linear in the
slots or in their context, prices the full rung's steps 50-66% slow. It is an
indicator, no hull coordinate (`hull_axes`).
After the MoE column it may add `peer_tokens` (`peer_tokens`), the real MoE
tokens its data-parallel peers bring to the gather, `moe_tokens` less its own
decode rows' tokens, 0 on one rank: at a rung whose `moe_experts` reaches
nearly every expert, the column no longer grows with the group's tokens while
the gather and the experts' rows still do.
After it a decode vector may add `rowmod`, `rowmod(k)` over its rows in scheduled
order: the largest summed N_KV over the rows `i = r (mod k)`, with `k` the
vector's `"rowmod"` entry. It prices an order the same multiset of rows can
take at a different cost; `rowmod(1)` is Sum N_KV.

A decode step that replays no graph (an eager runner, or a batch wider than
the widest captured size) is the rung named `eager`, whose padding is zero.
At any rung the law holds no vector for, `eager` included, a decode-phase dummy
every rank of its group runs (`cost.idle_group`), a P/D producer's, whose
decodes are all such steps, costs the law's `idle_group_s` under its treatment
(`idle_group_dummy`), estimated and unvalidated; a law stating none refuses it
there. At rung `eager`, under a law with no `eager` vector, any other DP dummy
forward, beside a peer holding a request, and a decode while a peer prefills
(`BatchView.dp_dummy`, `group_prefills`) cost 0 s, each under its treatment
(`eager_beside_peer`), not refused.

Every term is `estimated`, but a vector's stating `declared`, the origin of one
fitted on another subject: those are `declared`, with that note, never validated.
Each vector carries the convex hull of the features
it was fitted on, less those `hull_axes` leaves out. A step outside it is priced by the same vector, its terms'
source is `EXTRAPOLATED` and their detail names the hull; it is not refused.
A vector may also carry, under `held_out`, the hull of the steps
`step_linear_fit` priced with a law fitted on the other records and their
errors per band: a term is validated iff its step lies inside that hull, so a
law without one prices every term unvalidated. A step the law has no vector for
is refused: prefill when the law has no prefill vector, a decode rung with
none, a step mixing prefill and decode rows under a prefill vector without the
`MIXED` features, one of more rows than its `operators` time, or one with image
tokens. `compass
fit steps` leaves no captured rung without one: a rung no record reached gets
a declared vector filled from the fitted rungs beside it, under a hull holding
no point (`step_linear_fit.fill_rungs`), named under the law's `filled` and, by
law, its `filled_rungs`.

A law fitted on records of a DeepSeek-V4.1 mono decode states their routing
plan under `ROUTING` and keys each decode vector by rung and the route its
steps took (`decode_key`), a draft law's by the draft's: a step is priced by
the vector of its rung and the route the deployment's feature provider takes
it on (`FeatureProvider.route`), and refused where that pair has none or the
provider states no route.

A law fitted on an MTP record holds a draft law of its own form under `draft`.
Its terms, named `draft.<kind>.<feature>`, are the step's `draft_terms`, priced from the
same features, on a step that produces no output too: there the draft is the
pass that fills the drafter's KV over the chunk.
A draft law may also hold a `propose` vector over `[1, seqs]`, seqs the step's
requests: on a prefill step that produces output it adds the drafter's
`propose` pass, which a middle chunk does not run. Its prefill vector may add
`seqs` and `out`, the step's requests and 1 on a prefill step that produces
output and 0 on one that does not: the draft-KV pass projects and writes a tail
only for requests that finish their prompts. Under either, a prefill step that
does not say whether it produces output is refused.
Beside `propose` it may hold a `short_propose` vector over `[1, seqs]` with a
`below` entry, a token count: an output prefill of fewer tokens prices its
pass by it instead.
Either may add `tokens` (`PROPOSE_EXTRA`), the step's prefill tokens: a
drafter that runs its output prefill's propose pass over every token the step
computes, as Qwen3.8-Flash-Next's MTP does; and then `query_cached`, the
prefill rows' summed query x cached history, the prefill vector's column: a
drafter whose pass attends each of those tokens over its row's history, as
GLM-5.3-Flash's MTP does. A serial drafter's `propose`, which prices the rest
of a decode's draft too, adds none.
A draft law may also hold a `draft_kv` vector over `[1, seqs]`: on a decode
step it adds the drafter's draft-KV pass, which runs before
`forward_done_event`, so its terms are the target's. A draft law with
`output_prefill_kv` true prices that pass on a prefill step that produces
output by its prefill vector, whose terms there are the target's too. One
stating `output_prefill_draft` ``propose`` (`step_linear_fit.DRAFT_MIDDLE_ENV`)
prices nothing by its prefill vector on such a step: its `propose` vector,
fitted on the step's whole draft label, is that step's draft, the drafter
filling its KV inside the pass, and its prefill vector, fitted on the middle
chunks alone, prices theirs. A law stating both is refused.
A data-parallel rank's dummy forward (`BatchView.dp_dummy`) runs no draft-KV
pass, so neither prices one there: its draft is the rest of the draft law's.
Under ``COMPASS_DP_DUMMY_NO_DRAFT=1`` such a dummy at a prefill step that
produces output, where an ``output_prefill_kv`` draft law leaves no rest, names
`cost.DP_DUMMY_NO_DRAFT` among its treatments: its draft is none, not missing,
so the runner charges its target's price rather than refusing it.
A serial drafter's draft law may hold a `forward` vector over the prefill
vector's base features, with `passes`, the draft forwards its `propose` runs.
On a decode and on a prefill step that produces output it prices the draft
as each of those forwards at its own rows (`serial_passes`), named
`draft.pass<i>.<feature>`, plus its `propose` vector, the rest of the draft,
over `[1, seqs]`; there neither its decode vectors nor its prefill vector
price the draft, which on a middle chunk is the draft-KV pass its prefill
vector prices.

A prefill vector may state `copy_contention`, seconds per byte for each kind
of copy (`copy_contention.KINDS`) its rank's GPU moves while a forward runs:
no term of this backend's, which prices a view; the runner adds it to a
prefill forward's device seconds over the copies its engine hands it
(`copy_contention`, `runner.overrides`).

The law is a mapping, as a run file holds it, `prefill` and `draft` optional:

    {"provenance": "<what it was fitted on>",
     "platform": {"device": ..., "software_stack": ..., "ptl": ..., "torch": ...},
     "prefill": VECTOR,   # with a padding column, its "buckets"
     "decode": {"eager": VECTOR, "1": VECTOR, "2": VECTOR, ...},
                          # the mixed form: "eager" and "eager_wide" only
     "operators": {...},  # the mixed form only (`Operators`)
     "moe_routing": {"experts": E, "top_k": K},   # with a moe_experts column
     "idle_group_s": s,   # optional, seconds > 0: an idle DP group's dummy step
     "draft": {"provenance": ..., "prefill": VECTOR, "decode": {...},
               "propose": VECTOR, "draft_kv": VECTOR,   # propose: optional "tokens"
               "short_propose": VECTOR,     # with "below": tokens
               "output_prefill_kv": true,
               "forward": VECTOR}}          # with "passes": K; each optional

    VECTOR = {"coefficients": {<feature>: seconds, ...},
              "hull": HULL,
              "rowmod": k,    # a decode vector with a `rowmod` coefficient only
              "duty_tau": s,  # a prefill vector with a `cold_peer_rows` coefficient only
              "kda_chunk": c, # a prefill vector with `KDA` coefficients only
              "short_tokens": k,  # a prefill vector with a `short` coefficient only
              "ranks": n,     # a prefill vector with a `GATHER_COLUMNS` column only
              "min_spread": f,  # a prefill vector with `moe_imbalance` or `uneven_rows` only
              "long_context": false,  # a vector of the mixed form only
              "copy_contention": {"seconds_per_byte": {kind: s}, ...},  # prefill only, optional
              "eager": VECTOR,  # a prefill vector with its "buckets" only, optional
              "declared": "<where it was fitted>",  # optional
              "held_out": {"hull": HULL, "bands": {<band>: ERRORS, ...}}}  # optional

    HULL = {"equal": {<feature>: value, ...}, "facets": [[a_1, ..., a_k, c], ...]}
    ERRORS = {"steps": n, "p10": e, "p50": e, "p90": e}, e = priced / real - 1

`coefficients` names every feature of its kind, `step` for the intercept.
`equal` holds each feature that was constant over the fit and the value a step
must have; `facets` bound the remaining non-intercept features, in the order
above, as `a . x + c <= 0` inside: the rows of qhull's `ConvexHull.equations`,
and two opposed rows holding each feature that was an affine function of
another over the fit to it.
"""

from __future__ import annotations

import copy
import functools
import heapq
import itertools
import math
from collections.abc import Mapping, Sequence

from compass.cost import features as step_features
from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import (
    DP_DUMMY_NO_DRAFT,
    IDLE_GROUP,
    CostTerm,
    StepCost,
    dp_dummy_no_draft,
    eager_beside_peer,
    idle_group,
    idle_group_dummy,
)
from compass.cost.hull import Hull
from compass.cost.json_file import finite
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.shape import (
    DUTY_TAU,
    IMAGES,
    BatchView,
    RequestShape,
    sum_context,
    sum_query_cached,
    sum_query_square,
    sum_tokens,
    token_graph_bucket,
)
from compass.cost.work import activated_experts
from compass.pricing.step import attention_walk
from compass.pricing.step.copy_contention import LAW_KEY as CONTENTION_KEY
from compass.pricing.step.copy_contention import law_entry
from compass.pricing.step.launch import ENGINE

PREFILL = ("step", "tokens", "query_square", "query_cached")
HISTORY = PREFILL + ("history",)
#: A KDA model's prefill columns: `BatchView.recurrent_state`'s counts in its order, then the
#: prefill rows' chunk padding (`kda_columns`).
KDA = ("kda_seqs", "kda_saves", "kda_forks", "kda_moves", "kda_pad_blocks")
#: The chunk, in tokens, Kimi-K3's KDA prefill recurrence runs its rows in: aiter's
#: FlashKDA path (`kimi_delta_attn.flash_kda.FLASH_KDA_CHUNK`), which its
#: `chunk_kimi_delta_attn` takes at Kimi-K3's K = V = 128 with a safe gate; its
#: default pipeline runs 64.
KDA_CHUNK = 32
#: The features of the mixed form's prefill vector, whose law prices mixed steps.
#: `GIVEN` are seconds the law's `Operators` give, each at a coefficient of 1.
GIVEN = ("attention", "products")
MIXED = ("step", "rows", *GIVEN)
#: The prefill vector's optional features, in the order they follow `PREFILL`.
PREFILL_EXTRA = (
    "history",
    "cached_seqs",
    "short_hinge",
    "moe_rows",
    "serial_moe_rows",
    "cold_peer_rows",
    "gather_rows",
    "gather_pad_rows",
    "moe_imbalance",
    "uneven_rows",
    "tail_peers",
    "seqs",
    "seqs_over",
    "out",
    "more_rows",
    "many_rows",
    "peer_small",
    "peer_large",
    *KDA,
    "padding",
    "graph_tokens",
    "graph_query_cached",
    "eager_dummy",
    "eager_dummy_tail",
    "short",
)
#: The prefill vector's columns over a DP dummy forward run eagerly (`eager_dummy`).
EAGER_DUMMY = ("eager_dummy", "eager_dummy_tail")
#: The entry of a prefill vector holding the vector of the steps its group runs
#: eagerly (`_prefill_vector`), and what names that vector's terms.
EAGER_KEY = "eager"
EAGER_KIND = "prefill.eager"
#: The eager vector's features a data-parallel group waits on apart, phase by
#: phase, each charged at its largest over the ranks: the attention over cached
#: history, and a finishing prompt's tail. Its other features are one more phase.
EAGER_PHASES = (
    ("query_square", "query_cached", "history"),
    ("seqs", "seqs_over", "out"),
)
#: The names of each of `EAGER_PHASES`' terms.
EAGER_TERMS = tuple(
    frozenset(f"{EAGER_KIND}.{f}" for f in phase) for phase in EAGER_PHASES
)
#: The prefill vector's columns over a step that replays a prefill token graph
#: (`graph_columns`): its tokens and its Sum N_Q.(N_KV - N_Q) there, else 0.
GRAPH_COLUMNS = ("graph_tokens", "graph_query_cached")
#: The prefill vector's columns over its data-parallel peers' share of its rows
#: (`peer_share`): below `PEER_SMALL` of them, and at or above it.
PEER_SHARE = ("peer_small", "peer_large")
PEER_SMALL = 0.25
#: The prefill vector's columns over a step's requests past its first: up to
#: `MORE_ROWS` of them, and those beyond.
FURTHER_ROWS = ("more_rows", "many_rows")
MORE_ROWS = 2
DECODE = ("step", "context", "graph_padding")
#: The MoE columns a decode vector may add, over its step's real MoE tokens.
MOE_COLUMNS = ("moe_tokens", "moe_experts")
#: The decode vector's optional features, in the order they follow `DECODE`.
DECODE_EXTRA = ("row_padding", "padded") + MOE_COLUMNS + ("peer_tokens", "rowmod")
#: The prefill vector's columns over its data-parallel group's MoE gather that
#: state the group's width, `ranks`.
GATHER_COLUMNS = (
    "gather_rows",
    "gather_pad_rows",
    "moe_imbalance",
    "uneven_rows",
    "tail_peers",
)
#: The `GATHER_COLUMNS` that state the vector's `min_spread`.
SPREAD_COLUMNS = ("moe_imbalance", "uneven_rows")
PROPOSE = ("step", "seqs")
#: The `propose` (and `short_propose`) vector's optional features, after
#: `PROPOSE`, in this order: the step's prefill tokens, and its prefill rows'
#: summed query x cached history (`sum_query_cached`).
PROPOSE_EXTRA = ("tokens", "query_cached")
EAGER = "eager"
#: The key of the mixed form's decode vector above `SPLIT_ROWS` rows; `EAGER`
#: is that form's up to it.
EAGER_WIDE = "eager_wide"
#: The most rows a ROCm linear layer of vLLM runs on `wvSplitK`; past it the
#: layer runs a general matrix multiply.
SPLIT_ROWS = 5
#: A mixed-form decode vector's features, where a capture rung's are `DECODE`.
#: `EAGER_GIVEN` are seconds the law's `Operators` give, each at a coefficient of 1.
EAGER_GIVEN = ("products",)
EAGER_DECODE = ("step", "rows", "context", "engine_context", "launched_context")
EAGER_DECODE += EAGER_GIVEN
#: The longest context, in tokens, vLLM's custom paged attention kernel takes.
LONG_CONTEXT = 131072
SOURCE = "step-linear"
#: The law's key holding the routing plan its records ran under, which keys
#: its decode vectors by route too (`decode_key`).
ROUTING = "mono"
EXTRAPOLATED = "step-linear-extrapolated"
UNIFORM_ROUTING = "uniform routing"
#: The entries a vector keeps of what earlier steps priced (`_Vector.kept`).
KEPT = 1024


def decode_key(
    rung: int | None, route: str | None = None, rows: int | None = None
) -> str:
    """A law's decode vector key: the rung, `EAGER` for an eager step; under a
    routing plan, then ``/`` and the route (a provider's `routes`). `rows`, the
    step's decode rows, is given under the mixed form alone, whose eager steps
    of more than `SPLIT_ROWS` are `EAGER_WIDE`'s."""
    key = EAGER if rung is None else str(rung)
    if rung is None and rows is not None and rows > SPLIT_ROWS:
        key = EAGER_WIDE
    return key if route is None else f"{key}/{route}"


def mixed_key(view: BatchView, kernels=None) -> str:
    """The key of the mixed form's vector that prices the decode `view`, `kernels`
    being its `Operators`': vLLM's by the rows, SGLang's `EAGER` whatever graph it runs."""
    return EAGER if kernels else decode_key(view.graph_rows, rows=len(view.decode))


def long_context(view: BatchView, kernels=None) -> bool:
    """Whether a row of `view` holds more than `LONG_CONTEXT` tokens of context, where
    vLLM changes kernel; never with SGLang's `kernels` (`Operators`), which do not."""
    return not kernels and max(r.context_tokens for r in view.requests) > LONG_CONTEXT


def key_parts(key: str) -> tuple[int | None, str | None]:
    """The rung (None: eager, `EAGER_WIDE` too) and the route, None without
    one, `key` names (`decode_key`)."""
    rung, _, route = key.partition("/")
    return (None if rung in (EAGER, EAGER_WIDE) else int(rung)), route or None


def rung_key(law: Mapping, rung: int, part: int = 0) -> str:
    """The key of `law`'s decode vector that prices a step replaying `rung`'s
    graph: under a routing plan with the route such a step takes, no rank of
    its group prefilling, the target's at `part` 0, the draft's at 1."""
    plan = law.get(ROUTING)
    if plan is None:
        return decode_key(rung)
    replay = BatchView((RequestShape(1, 1, True),), graph_rows=rung)
    routed = step_features.provider(ENGINE).routed(plan).route(replay)
    return decode_key(rung, routed[part])


#: The query tokens a work group of vLLM's prefill attention kernel computes, and
#: the cached tokens one turn of its loop over a prompt's cache reads.
TILE, TURN = 128, 32
#: The tokens of a row's context a work group of its decode attention kernel reads.
PARTITION = 256


@functools.lru_cache(maxsize=KEPT)
def attention_s(
    prompts: tuple[tuple[int, int], ...],
    heads: int,
    card: tuple[int, int, int],
    costs: tuple[float, ...],
    tiles: int = 0,
    share: int = 1,
) -> float:
    """The seconds one launch of vLLM's prefill attention kernel takes over
    `prompts`, each request's (query tokens, cached tokens) in its launch's order,
    on a `card` of (dies, engines a die, units an engine), at `costs`,
    `Operators.COSTS`'.

    The launch has a work group per tile, head and request, the requests varying
    fastest: the tiles, of `TILE` query tokens, are the longest prompt's, or `tiles`
    where that is more. The groups go to the dies in turn, and a die's to its engines
    in turn; a die starts its groups in order, each once a unit of its engine is free,
    so one that waits holds up those behind it. A group reads its prompt's cache, in
    turns of `TURN` tokens, and its own tiles up to the group's, none past the
    prompt's end; one of a request of one token returns.

    Each `share` heads read one KV head's cache, and a die's own cache holds the last
    `held` tiles of it. A group that starts within them of the one before it on that
    cache takes `cached` a tile, or until that one's end if it catches up with it. Any
    other waits for memory, `alone` a tile more, and `first` more on the launch's first
    read."""
    launch, group, own, cached, past_end, returning, alone, first, held = costs
    dies, engines, units = card
    grid = max(tiles, -(-max(q for q, _ in prompts) // TILE))
    work = []
    for tile in range(grid):
        row = []
        for query, cache in prompts:
            inside = tile * TILE < query
            begin, last = (group, own * (tile + 1)) if inside else (past_end, 0)
            turns = -(-cache // TURN) * TURN / TILE
            row.append((begin, turns, last) if query > 1 else (returning, 0, 0))
        work += row * heads
    caches = [(h // share, r) for h in range(heads) for r in range(len(prompts))] * grid
    unread = math.inf, math.inf, cached + alone + first
    end = 0.0
    for die in range(dies):
        free, start = [[0.0] * units for _ in range(engines)], 0.0
        reads = {}  # each cache's last read: its start, its end, its seconds a tile
        groups = zip(itertools.cycle(free), caches[die::dies], work[die::dies])
        for engine, cache, (begin, turns, last) in groups:
            start = max(start, engine[0])
            read = begin = start + begin
            if turns:
                since, ahead, tile = reads.get(cache, unread)
                # shortcut: a group's own tiles fill that cache too; count them when a long
                # prompt over a short cache is priced off the card's time
                if begin - since > held * (cached + alone):
                    ahead, tile = math.inf, cached + alone
                read = min(begin + turns * tile, max(begin + turns * cached, ahead))
                reads[cache] = begin, read, tile
            heapq.heapreplace(engine, read + last)
        end = max(end, *map(max, free))
    return launch + end


class Operators:
    """The seconds a step's attention and matrix products take, from their times
    alone on one card, as an engine's `operators` command writes them.

    `attention_s` states `COSTS`: a launch's own seconds, a work group's, one's for
    each of its own tiles and each cached tile it reads, one's past its prompt's end,
    in place of the group's and its own tiles', one's that returns at once, what a
    cached tile takes more from memory, and more yet on the launch's first read, and
    the tiles of a prompt's cache a die's cache holds. The last three are 0 in a law
    fitted before they were told apart.
    `products_s` lists a layer's products' seconds at each row count from 1, and
    `step_products_s` those of all the products of a step without a prompt, launched
    back to back. `attention_timed` is `TIMED`: launches timed another way give other
    costs. `layers`, `heads`, `kv_heads` and the card's `dies`, `engines` and
    `units` are counts.

    With `kernels`, SGLang's (`attention_walk.KERNELS`), as `attention_kernels` names
    them, `attention_s` holds the costs of `attention_walk.Attention`, `attention_timed`
    is that module's, and there is no `step_products_s`: a decode step takes
    `products_s` at its graph's rows."""

    COUNTS = ("layers", "heads", "kv_heads", "dies", "engines", "units")
    COSTS = (
        *("launch", "group", "own_tile", "cached_tile"),
        *("past_end_group", "returning_group"),
        *("cached_tile_alone", "cached_tile_first", "held_tiles"),
    )
    #: How `attention_s`' launches were timed.
    TIMED = "over a KV cache of more than 2 GiB, each launch behind another kernel"

    def __init__(self, spec: Mapping) -> None:
        costs, self.products = spec.get("attention_s") or {}, spec.get("products_s")
        self.kernels = tuple(spec.get("attention_kernels") or ())
        if self.kernels not in ((), attention_walk.KERNELS):
            raise ValueError(f"the operators' attention_kernels are {self.kernels}")
        words = attention_walk.TIMED if self.kernels else self.TIMED
        self.step_products = spec.get("step_products_s")
        for name in self.COUNTS:
            if type(spec.get(name)) is not int or spec[name] < 1:
                raise ValueError(f"the operators' {name} is {spec.get(name)!r}")
        if (timed := spec.get("attention_timed")) != words:
            raise ValueError(
                f"the operators' attention_timed is {timed!r}, not {words!r}: time "
                "them again with the engine's operators command, and fit the law on them"
            )
        self.layers, self.heads, self.kv_heads, *card = map(spec.get, self.COUNTS)
        self.card, stated = tuple(card), () if self.kernels else self.COSTS
        if self.kernels:
            self.attention = attention_walk.Attention(costs, self.card)
            costs, self.step_products = {}, self.products
        elif set(costs) == {*self.COSTS[:6]}:
            costs = dict.fromkeys(self.COSTS, 0.0) | costs
        if set(costs) != {*stated} or not (self.products and self.step_products):
            raise ValueError(
                f"the operators state attention_s {sorted(costs)}, not "
                f"{sorted(stated)}, or no products_s or step_products_s"
            )
        times = (*costs.values(), *self.products, *self.step_products)
        if not all(finite(s) and s >= 0 for s in times):
            raise ValueError("the operators state a time that is no duration")
        self.costs = tuple(costs[c] for c in stated)

    def seconds(self, requests) -> tuple[float, float]:
        """`GIVEN` of a step of `requests`, in their scheduled order: vLLM launches
        them by query tokens, those of one count in that order, and SGLang as they are."""
        rows = sum_tokens(requests)
        if rows > len(self.products):
            raise ValueError(
                f"a step of {rows} rows, and the law's matrix products are timed at "
                f"up to {len(self.products)}"
            )
        prompts = (
            (r.query_tokens, r.context_tokens - r.query_tokens) for r in requests
        )
        if self.kernels:
            attention = self.attention.prompt_s(tuple(prompts), self.heads)
        else:
            launch = tuple(sorted(prompts, key=lambda prompt: prompt[0]))
            share = self.heads // self.kv_heads
            attention = attention_s(
                launch, self.heads, self.card, self.costs, share=share
            )
        return self._given(attention, rows)

    def _given(self, attention: float, rows: int) -> tuple[float, float]:
        return self.layers * attention, self.layers * self.products[rows - 1]

    def decode_counts(self, decode, graph_rows=None) -> tuple[float, ...]:
        """`EAGER_DECODE` of the rows `decode`, in their scheduled order. SGLang's is
        `MIXED`, and its graph of `graph_rows` pads them with rows of one token."""
        contexts, rows = [r.context_tokens for r in decode], len(decode)
        if self.kernels and graph_rows:
            contexts += [1] * (graph_rows - rows)
            rows = len(contexts)
        if rows > len(self.step_products):
            raise ValueError(
                f"a decode step of {rows} rows, and the law's are timed at up to "
                f"{len(self.step_products)}"
            )
        if self.kernels:
            attention = self.attention.decode_s(tuple(contexts), self.kv_heads)
            return 1, rows, *self._given(attention, rows)
        dies, engines, _ = self.card
        busiest = engine_context(contexts, self.kv_heads, dies * engines)
        launched = rows * max(contexts)
        return 1, rows, sum(contexts), busiest, launched, self.step_products[rows - 1]


def engine_context(contexts: Sequence[int], kv_heads: int, engines: int) -> float:
    """The context the busiest of a card's `engines` reads in vLLM's decode attention
    kernel over rows at `contexts`, in their launch's order, times `engines`, for one
    KV head: Sum N_KV where the engines share it evenly.

    The launch has a work group per row, `PARTITION` tokens of the longest context and
    KV head, the rows varying fastest, and the groups go to the engines in turn."""
    rows, load = len(contexts), [0] * engines
    for row, context in enumerate(contexts):
        whole, rest = divmod(context, PARTITION)
        for part in range(min(whole, engines)):
            turns = -(-(whole - part) // engines)
            load[(row + rows * part) % engines] += turns * PARTITION
        load[(row + rows * whole) % engines] += rest
    head = rows * -(-max(contexts) // PARTITION)  # the groups of one KV head
    busiest = max(
        sum(load[(engine - head * i) % engines] for i in range(kv_heads))
        for engine in range(engines)
    )
    return busiest * engines / kv_heads


class _Kept(dict):
    """What a vector's earlier steps priced, by the inputs it was priced from;
    emptied once it holds `KEPT` entries, so a run's growing contexts do not
    grow it without bound."""

    def keep(self, key, value):
        if len(self) >= KEPT:
            self.clear()
        self[key] = value
        return value


class _Vector:
    """One kind's (and rung's) coefficients and the hull they were fitted on.

    `verdicts` keeps the hulls' verdicts on each point a step priced, and
    `kept` each term a step priced by its feature's count and those verdicts:
    a later step whose inputs repeat them takes them back rather than
    recomputing them (`StepLinearBackend._priced`). `eager` is a prefill
    vector's own vector of its group's eager steps, None where it has none
    (`_prefill_vector`)."""

    def __init__(self, name: str, features: tuple[str, ...], spec: Mapping) -> None:
        self.name = name
        coefficients = spec["coefficients"]
        if set(coefficients) != set(features):
            raise ValueError(
                f"the {name} vector has coefficients for {sorted(coefficients)}, "
                f"and its features are {list(features)}"
            )
        for feature, value in coefficients.items():
            if not finite(value) or value < 0.0:
                raise ValueError(
                    f"the {name} vector's {feature} coefficient is {value}; a term "
                    "is a non-negative duration"
                )
        self.coefficients = tuple(float(coefficients[f]) for f in features)
        # The intercept, first in `features`, is not a hull coordinate, nor is
        # an `EAGER_DUMMY` column, an indicator (`hull_axes`).
        self.axes = hull_axes(features)
        axes = tuple(features[i] for i in self.axes)
        self.hull = Hull(f"the {name} hull", axes, spec["hull"])
        held = spec.get("held_out")
        self.held_out = held and Hull(f"the {name} held-out hull", axes, held["hull"])
        self.features = features
        self.declared = str(spec.get("declared", "")).strip()
        self.rowmod = int(spec["rowmod"]) if "rowmod" in features else None
        if self.rowmod is not None and self.rowmod < 1:
            raise ValueError(f"the {name} vector's rowmod modulus is {self.rowmod}")
        self.duty_tau = None
        if "cold_peer_rows" in features:
            self.duty_tau = spec.get("duty_tau")
            if self.duty_tau != DUTY_TAU:
                raise ValueError(
                    f"the {name} vector carries cold_peer_rows over a duty of time "
                    f"constant {self.duty_tau!r}; a view states its duty at "
                    f"{DUTY_TAU} s"
                )
        if any(f in KDA for f in features) and spec.get("kda_chunk") != KDA_CHUNK:
            raise ValueError(
                f"the {name} vector carries KDA columns over a chunk of "
                f"{spec.get('kda_chunk')!r} tokens; a view states its padding at "
                f"{KDA_CHUNK}"
            )
        self.seqs_hinge = None
        if "seqs_over" in features:
            self.seqs_hinge = spec.get("seqs_hinge")
            if not isinstance(self.seqs_hinge, int) or self.seqs_hinge < 1:
                raise ValueError(
                    f"the {name} vector carries seqs_over over a seqs_hinge of "
                    f"{self.seqs_hinge!r}; it states the sequences a rank counts "
                    "under seqs, 1 or more, under seqs_hinge"
                )
            if "seqs" not in features:
                raise ValueError(
                    f"the {name} vector carries seqs_over and no seqs, the "
                    "sequences up to its seqs_hinge"
                )
        self.short = None
        if "short" in features:
            self.short = spec.get("short_tokens")
            if (
                not isinstance(self.short, int)
                or isinstance(self.short, bool)
                or self.short < 1
            ):
                raise ValueError(
                    f"the {name} vector carries short and states its short_tokens as "
                    f"{self.short!r}, not a positive token count"
                )
        self.knee = None
        if "short_hinge" in features:
            self.knee = spec.get("short_knee")
            if not isinstance(self.knee, int) or self.knee < 1:
                raise ValueError(
                    f"the {name} vector carries short_hinge and states its "
                    f"short_knee as {self.knee!r}, not a positive token count"
                )
        self.buckets = None
        if "padding" in features:
            self.buckets = tuple(sorted(int(b) for b in spec.get("buckets") or ()))
            if not self.buckets:
                raise ValueError(
                    f"the {name} vector carries padding and states no buckets, "
                    "the prefill token-graph buckets it pads to"
                )
        self.ranks = self.min_spread = None
        if gathered := [f for f in GATHER_COLUMNS if f in features]:
            self.ranks = spec.get("ranks")
            if not isinstance(self.ranks, int) or self.ranks < 2:
                raise ValueError(
                    f"the {name} vector carries {' and '.join(gathered)} over a "
                    f"data-parallel group of {self.ranks!r} ranks; it states its "
                    "group's width, 2 or more, under ranks"
                )
        graphed = [f for f in GRAPH_COLUMNS if f in features]
        if graphed and not self.buckets:
            raise ValueError(
                f"the {name} vector carries {' and '.join(graphed)} and no "
                "padding, whose buckets say which steps replay a token graph"
            )
        if "gather_rows" in features and "gather_pad_rows" in features:
            raise ValueError(
                f"the {name} vector carries gather_rows and gather_pad_rows, "
                "the second the first less moe_rows"
            )
        for padded in ("gather_rows", "gather_pad_rows"):
            if padded in features and not self.buckets:
                raise ValueError(
                    f"the {name} vector carries {padded} and no padding, whose "
                    "buckets say which steps replay a token graph"
                )
        if spread := [f for f in SPREAD_COLUMNS if f in features]:
            self.min_spread = spec.get("min_spread")
            if not isinstance(self.min_spread, (int, float)) or self.min_spread < 0:
                raise ValueError(
                    f"the {name} vector carries {' and '.join(spread)} and states "
                    f"its min_spread as {self.min_spread!r}, not a non-negative share"
                )
        self.long_context = None
        if "rows" in features:
            self.long_context = spec.get("long_context")
            if not isinstance(self.long_context, bool):
                raise ValueError(
                    f"the {name} vector states its long_context as "
                    f"{self.long_context!r}, not whether its steps hold a row of "
                    f"more than {LONG_CONTEXT} tokens of context"
                )
        self.eager = None
        self.verdicts, self.kept = _Kept(), _Kept()


def _prefill_vector(name: str, spec: Mapping) -> _Vector:
    """The prefill vector `spec` states, with the one it holds under
    `EAGER_KEY` as its `eager`. A step is that one's by the vector's `buckets`,
    so a vector that holds one and states none is refused."""
    extra = tuple(f for f in PREFILL_EXTRA if f in spec["coefficients"])
    mixed = "long_context" in spec or "attention" in spec["coefficients"]
    vector = _Vector(name, MIXED if mixed else PREFILL + extra, spec)
    if EAGER_KEY in spec:
        if not vector.buckets:
            raise ValueError(
                f"the {name} vector holds an eager vector and states no buckets, "
                "which say which of its steps run eagerly"
            )
        vector.eager = _prefill_vector(f"{name} eager", spec[EAGER_KEY])
    return vector


#: Text model types whose gated delta-net layers (`layer_types`
#: "linear_attention") keep their recurrent state in ATOM's state slots and
#: checkpoints (`GDNStateMixin`), which the scheduler saves, forks and moves as
#: it does Kimi-K3's KDA states: Qwen3.8-Flash-Next's. Their state work is
#: stated and fitted as KDA layers'. Other GDN models (Qwen3.5, Qwen3.8 dense)
#: keep stating none, so their records and laws are unchanged.
GDN_STATE_MODELS = ("qwen4_exp_text",)


def kda_layers(hf_config) -> int:
    """How many KDA layers the model config `hf_config` states, in its text
    config's `linear_attn_config` (Kimi-K3's, Kimi-Linear's), or, for a model
    of `GDN_STATE_MODELS`, its gated delta-net layers; 0 for none."""
    text = getattr(hf_config, "text_config", None) or hf_config
    linear = getattr(text, "linear_attn_config", None) or {}
    if isinstance(linear, Mapping) and linear.get("kda_layers"):
        return len(linear["kda_layers"])
    return gdn_state_layers(
        getattr(text, "model_type", None), getattr(text, "layer_types", None)
    )


def gdn_state_layers(model_type, layer_types) -> int:
    """The gated delta-net layers of a `GDN_STATE_MODELS` text config of
    `model_type` and `layer_types`; 0 for any other model."""
    if model_type not in GDN_STATE_MODELS:
        return 0
    return sum(t == "linear_attention" for t in layer_types or ())


def kda_columns(view: BatchView) -> tuple | None:
    """`KDA`'s columns of `view`'s step: its `BatchView.recurrent_state` counts, then the padding of
    its prefill rows' last chunks of `KDA_CHUNK` tokens, in chunks, the
    chunked recurrence running each row from its own first token; no padding
    on a step whose rows hold no state (a data-parallel dummy's). None for a
    view stating no counts."""
    if view.recurrent_state is None:
        return None
    padded = (
        sum(-r.query_tokens % KDA_CHUNK for r in view.prefill) if view.recurrent_state[0] else 0
    )
    return (*view.recurrent_state, padded / KDA_CHUNK)


def moe_tokens(view: BatchView) -> int | None:
    """The real tokens `view`'s MoE runs on: its data-parallel group's, or on
    one rank, which has no `moe_routed_rows`, its own decode rows'. None for a
    data-parallel view that states no group tokens."""
    if view.moe_routed_rows is None:
        return sum_tokens(view.decode)
    return view.moe_tokens


def moe_column(
    feature: str, tokens: int, routing: tuple[int, int] | None, dummies: int = 0
) -> float:
    """MoE column `feature` of `MOE_COLUMNS` for a step of `tokens` real MoE
    tokens, `dummies` of them its data-parallel group's dummy forwards' rows:
    `moe_tokens` counts each row, `moe_experts`, over `routing`, the (experts,
    top-k) of `moe_routing`, counts the dummies' rows as one token, since
    every dummy runs the same row."""
    if feature == "moe_experts":
        reached = tokens - max(dummies - 1, 0)
        # An idle rank's dummy is an empty batch that adds no token to `tokens` (#3682), so with three idle ranks
        # beside a one-token decode the subtraction passes below zero and the column, then its term, went negative
        # (CostTerm refuses it). The step reaches at least the experts of one token; where `reached` was already
        # one or more, nothing changes.
        return activated_experts(*routing, max(reached, 1 if tokens or dummies else 0))
    return float(tokens)


def token_bucket(view: BatchView, buckets: tuple[int, ...]) -> int | None:
    """The prefill token-graph bucket of `buckets` `view`'s step replays
    (`shape.token_graph_bucket`), at its group's `group_max_tokens` (on one
    rank its own tokens), its two-batch-overlap split and its
    `group_needs_eager`. None for a data-parallel view stating no
    `group_max_tokens` at a step it does not run eagerly."""
    split, refused = bool(view.micro_batch_tokens), view.group_needs_eager
    peak = sum_tokens(view.requests) if view.moe_routed_rows is None else view.group_max_tokens
    if peak is None and not (split or refused):
        return None
    return token_graph_bucket(buckets, peak or 0, split, refused)


def eager_phases(terms) -> list[float]:
    """The seconds of each of `EAGER_PHASES` among one rank's target `terms`: 0
    each on a step an eager vector does not price."""
    return [sum(t.seconds for t in terms if t.name in names) for names in EAGER_TERMS]


def eager_waits(terms: Mapping) -> dict:
    """What each rank waits, beyond its own price, at a step of a group whose
    ranks' target terms are `terms`, {rank: terms}: the group's longest of each
    of `EAGER_PHASES` less the rank's own. 0 s on a step an eager vector does
    not price."""
    phases = {rank: eager_phases(mine) for rank, mine in terms.items()}
    longest = [max(seconds) for seconds in zip(*phases.values())]
    return {
        rank: sum(most - own for most, own in zip(longest, mine))
        for rank, mine in phases.items()
    }


def token_padding(view: BatchView, buckets: tuple[int, ...]) -> int | None:
    """The rows `view`'s prefill token graph runs past its tokens: its
    `token_bucket` less its own tokens; 0 where it runs eagerly. None for a
    data-parallel view stating no `group_max_tokens`."""
    bucket = token_bucket(view, buckets)
    return bucket and bucket - sum_tokens(view.requests)


def graph_columns(view: BatchView, buckets: tuple[int, ...]) -> tuple | None:
    """`GRAPH_COLUMNS`' counts for `view`: its prefill rows' tokens and their
    Sum N_Q.(N_KV - N_Q) where its step replays a prefill token graph
    (`token_bucket` above 0), else (0, 0), as on a step run eagerly. None for
    a data-parallel view stating no `group_max_tokens`."""
    bucket = token_bucket(view, buckets)
    if bucket is None:
        return None
    if not bucket:
        return 0, 0
    return sum_tokens(view.prefill), sum_query_cached(view.prefill)


def gather_rows(view: BatchView, buckets: tuple[int, ...], ranks: int) -> int | None:
    """The rows `view`'s data-parallel group's MoE gather carries on a prefill
    step of `ranks` ranks: `ranks` times the `token_bucket` it replays, to
    which every rank pads its rows, or, run eagerly, the variable-length
    gather's `moe_routed_rows`; 0 on one rank. None for a data-parallel view stating
    no `group_max_tokens`."""
    if view.moe_routed_rows is None:
        return 0
    bucket = token_bucket(view, buckets)
    if bucket is None:
        return None
    return ranks * bucket if bucket else view.moe_routed_rows


def gather_pad_rows(
    view: BatchView, buckets: tuple[int, ...], ranks: int
) -> int | None:
    """The pad rows `view`'s data-parallel group's MoE gather carries on a
    prefill step of `ranks` ranks, `gather_rows` less `moe_routed_rows`: `ranks`
    times the `token_bucket` it replays less the rows its ranks scheduled,
    rows that reach no expert; 0 on a step run eagerly, whose
    variable-length gather carries no pad, and on one rank. None for a
    data-parallel view stating no `group_max_tokens`."""
    rows = gather_rows(view, buckets, ranks)
    if rows is None:
        return None
    return max(rows - (view.moe_routed_rows or 0), 0)


def gather_column(
    feature: str,
    view: BatchView,
    buckets: tuple[int, ...],
    ranks: int,
    min_spread: float | None = None,
) -> int | None:
    """`view`'s count of `feature`, one of `GATHER_COLUMNS`, over a group of
    `ranks` ranks and the prefill token-graph `buckets`, `moe_imbalance` and
    `uneven_rows` at `min_spread`: the one function the fit and the backend
    count each by."""
    if feature == "gather_rows":
        return gather_rows(view, buckets, ranks)
    if feature == "gather_pad_rows":
        return gather_pad_rows(view, buckets, ranks)
    if feature == "moe_imbalance":
        return moe_imbalance(view, buckets, ranks, min_spread)
    if feature == "uneven_rows":
        return uneven_rows(view, buckets, ranks, min_spread)
    if feature == "tail_peers":
        return tail_peers(view, ranks)
    raise ValueError(f"{feature!r} is not one of {GATHER_COLUMNS}")


def tail_peers(view: BatchView, ranks: int) -> int:
    """`view`'s `tail_peers` in a data-parallel group of `ranks` ranks: on a
    rank's own prefill forward at a step its group runs a finishing prompt's
    tail at (`BatchView.group_tail`), the group's other ranks that run real
    rows, `ranks` less one less `group_dummies`; else 0, on one rank (no
    `moe_routed_rows`), on a dummy forward, on a decode and at a step with no tail."""
    if view.moe_routed_rows is None or view.dp_dummy or not view.prefill:
        return 0
    if not view.group_tail:
        return 0
    return max(ranks - 1 - view.group_dummies, 0)


def uneven_rows(
    view: BatchView, buckets: tuple[int, ...], ranks: int, min_spread: float
) -> int | None:
    """The rows of `view`'s group's variable-length MoE gather where its
    group of `ranks` ranks runs it uneven: its `moe_routed_rows` where its
    `moe_imbalance` at `min_spread` is not 0, else 0 (on a step that replays
    a token graph and on one rank too). None for a data-parallel view stating
    no `group_max_tokens`."""
    idle = moe_imbalance(view, buckets, ranks, min_spread)
    if idle is None:
        return None
    return view.moe_routed_rows if idle else 0


def moe_imbalance(
    view: BatchView, buckets: tuple[int, ...], ranks: int, min_spread: float
) -> int | None:
    """The rows by which `view`'s group of `ranks` ranks runs its
    variable-length MoE gather uneven: `ranks` times its `group_max_tokens`
    less its `moe_routed_rows`, where that is at least `min_spread` times
    `moe_routed_rows`, else 0; 0 on a step that replays a token graph
    (`token_bucket`), whose ranks all run the bucket, and on one rank. None
    for a data-parallel view stating no `group_max_tokens`."""
    if view.moe_routed_rows is None:
        return 0
    bucket = token_bucket(view, buckets)
    if bucket is None or view.group_max_tokens is None:
        return None
    if bucket:
        return 0
    idle = ranks * view.group_max_tokens - view.moe_routed_rows
    return idle if idle > 0 and idle >= min_spread * view.moe_routed_rows else 0


def row_padding(rows) -> int:
    """`rows`' own rectangle less their context, `len.max N_KV - Sum N_KV`: how
    uneven the decode rows are, apart from the slots a rung adds past them."""
    if not rows:
        return 0
    return len(rows) * max(r.context_tokens for r in rows) - sum_context(rows)


def padded(view: BatchView) -> int:
    """1 when `view`'s decode rows are fewer than its capture rung, the graph
    it replays running pad rows, else 0; 0 for an eager step (no rung)."""
    rung = view.graph_rows
    return int(rung is not None and len(view.decode) < rung)


def peer_tokens(view: BatchView) -> int | None:
    """The real MoE tokens `view`'s data-parallel peers bring to its group's
    gather: `moe_tokens` less its own decode rows' tokens, 0 on one rank. None
    for a data-parallel view stating no `moe_tokens`."""
    if view.moe_routed_rows is None:
        return 0
    if view.moe_tokens is None:
        return None
    return max(view.moe_tokens - sum_tokens(view.decode), 0)


def hull_axes(features) -> tuple[int, ...]:
    """The positions in `features` of a vector's hull coordinates: all but the
    intercept, first, the `EAGER_DUMMY` and `PEER_SHARE` indicators, the decode
    `padded` indicator, the `tail_peers` count of 0 to `ranks` less 1 and the
    `FURTHER_ROWS` counts, which a hull in their extra dimensions would only
    split into a face for each value, at a cost qhull's facet count grows by,
    and `products`, a function of `rows`."""
    return tuple(
        i
        for i, f in enumerate(features)
        if i
        and f not in EAGER_DUMMY
        and f not in PEER_SHARE
        and f not in FURTHER_ROWS
        and f not in ("tail_peers", "padded", "products")
    )


def dummy_view(view: BatchView) -> BatchView:
    """The view of a data-parallel rank's dummy forward at the prefill step a
    peer's `view` states: the one-token row at position 0 a record's dummy
    line holds (`ModelRunner.dummy_execution`), producing output as those
    lines say, with the group's fields its peer states; under a KDA model no
    state work, as its batch schedules no request holding a state."""
    import dataclasses

    return dataclasses.replace(
        view,
        requests=(RequestShape(1, 1, False),),
        graph_rows=None,
        produces_output=True,
        dp_dummy=True,
        group_prefills=True,
        draft_bs=None,
        target_bs=None,
        image_tokens=0,
        recurrent_state=None if view.recurrent_state is None else (0,) * len(view.recurrent_state),
    )


def eager_dummy(view: BatchView, buckets: tuple[int, ...]) -> tuple[int, int] | None:
    """`EAGER_DUMMY`'s counts for `view`: (1, 1 where its group runs a
    finishing prompt's tail, `group_tail`, else 0) on a data-parallel rank's
    dummy forward in a prefill step whose body runs eagerly, past the largest
    of `buckets` or with none (`token_padding`), else (0, 0); None on such a
    dummy whose view states no `group_max_tokens`."""
    if not (view.dp_dummy and view.prefill):
        return 0, 0
    if buckets:
        padding = token_padding(view, buckets)
        if padding is None:
            return None
        if padding:
            return 0, 0
    return 1, int(view.group_tail)


def peer_share(view: BatchView) -> tuple[int, int]:
    """`PEER_SHARE`'s counts for `view`: on a data-parallel rank's own prefill
    forward whose peers run real rows, `moe_routed_rows` less its own tokens, (1, 0)
    where those rows are under `PEER_SMALL` of its own and (0, 1) where they
    are not; else (0, 0), on one rank, which has no `moe_routed_rows`, and on a dummy
    forward too."""
    if view.moe_routed_rows is None or view.dp_dummy:
        return 0, 0
    own = sum_tokens(view.requests)
    peers = view.moe_routed_rows - own
    if own <= 0 or peers <= 0:
        return 0, 0
    small = peers < PEER_SMALL * own
    return int(small), int(not small)


def cold_peer_rows(view: BatchView) -> float | None:
    """`view`'s `cold_peer_rows`: the rows its data-parallel group's MoE gather
    carries from its peers, `moe_routed_rows` less its own tokens (a dummy forward's
    one row), times one less its `prefill_duty`; 0 on one rank, which has no
    `moe_routed_rows`. None for a data-parallel view stating no `prefill_duty`."""
    if view.moe_routed_rows is None:
        return 0.0
    if view.prefill_duty is None:
        return None
    peers = max(view.moe_routed_rows - sum_tokens(view.requests), 0)
    return peers * (1.0 - min(max(view.prefill_duty, 0.0), 1.0))


def cached_seqs(rows) -> int:
    """How many of `rows` have cached context, N_KV above N_Q."""
    return sum(1 for r in rows if r.cached_tokens)


def rowmod(context, k: int) -> int:
    """The largest summed context over rows `i = r (mod k)`, in `context`'s order."""
    return max(sum(context[r::k]) for r in range(min(k, len(context))))


def serial_passes(view: BatchView, passes: int) -> list[tuple]:
    """The `PREFILL` features of each of a serial drafter's `passes` draft
    forwards over `view`'s step: the first runs the step's own rows; each
    later one a row a request, at its context, run at `view.draft_bs` rows
    where the view states the step's batch the drafter pads them to."""
    first = view.requests
    later = tuple(RequestShape(1, r.context_tokens, True) for r in first)
    rows = len(later) if view.draft_bs is None else view.draft_bs

    def features(shapes, tokens):
        return (1, tokens, sum_query_square(shapes), sum_query_cached(shapes))

    return [features(first, sum_tokens(first))] + [features(later, rows)] * (passes - 1)


def _propose_features(spec: Mapping) -> tuple[str, ...]:
    """A `propose` (or `short_propose`) vector's features: `PROPOSE`, then
    those of `PROPOSE_EXTRA` its coefficients name."""
    return PROPOSE + tuple(f for f in PROPOSE_EXTRA if f in spec["coefficients"])


class StepLinearLaw:
    """A prefill vector, a decode vector per rung, each with its hull."""

    def __init__(self, law: Mapping) -> None:
        self.fitted_on = str(law.get("provenance", "")).strip()
        if not self.fitted_on:
            raise ValueError("a law states what it was fitted on, under provenance")
        if "key" in law:
            raise ValueError(
                f"the law states key {law['key']}; its engine_config states the "
                "parallel layout it was fitted at"
            )
        self.prefill = None
        # The prefill vector's copy contention, {kind: seconds per byte}, or
        # None (`copy_contention`): what the runner adds to a prefill forward.
        self.copy_contention = None
        if "prefill" in law:
            prefill = law["prefill"]
            self.prefill = _prefill_vector("prefill", prefill)
            self.copy_contention = law_entry(prefill.get(CONTENTION_KEY))
        self.mixed = self.prefill is not None and {*MIXED} <= {*self.prefill.features}
        # A pipelined prefill's later stages, each its own prefill vector fitted on
        # its own record (`compass fit steps --stage-record`); `prefill` is stage 0's.
        self.stage_prefill = {
            int(stage): _prefill_vector(f"stage {stage} prefill", spec)
            for stage, spec in (law.get("stage_prefill") or {}).items()
        }
        # Under a routing plan each decode vector is keyed (rung, route), else by rung.
        self.mono = law.get(ROUTING)
        routes = step_features.provider(ENGINE).routes
        # The mixed form's decode vectors, over rows: `EAGER`, and vLLM's `EAGER_WIDE`.
        self.kernels = (law.get("operators") or {}).get("attention_kernels")
        named = {EAGER} if self.kernels else {EAGER, EAGER_WIDE}
        by_rows = {k for k, v in law["decode"].items() if "rows" in v["coefficients"]}
        self.by_rows = bool(by_rows)
        if (by_rows or EAGER_WIDE in law["decode"]) and not (
            by_rows == set(law["decode"]) <= named
        ):
            raise ValueError(
                f"decode vectors {', '.join(law['decode'])}, of which "
                f"{', '.join(sorted(by_rows)) or 'none'} over rows: a law keeps its "
                f"decode vectors over rows under {' and '.join(sorted(named))}, and no other"
            )
        self.decode = {}
        for key, spec in law["decode"].items():
            rung, route = key_parts(key)
            if (route is None) != (self.mono is None) or route not in (
                None,
                *routes,
            ):
                raise ValueError(
                    f"decode vector {key}: a law keys a decode vector by rung and "
                    "one of the routes "
                    f"{', '.join(routes)} exactly where it states a mono plan"
                )
            extra = tuple(f for f in DECODE_EXTRA if f in spec["coefficients"])
            features = DECODE + extra
            if by_rows:
                features = MIXED if self.kernels else EAGER_DECODE
            at = rung if route is None else (rung, route)
            self.decode[EAGER_WIDE if key == EAGER_WIDE else at] = _Vector(
                f"decode rung {key}", features, spec
            )
        self.operators = None
        vectors = (self.prefill, *self.stage_prefill.values(), *self.decode.values())
        if any(v is not None and "products" in v.features for v in vectors):
            if "operators" not in law:
                raise ValueError(
                    "the law states no operators, which time its steps' attention and "
                    "matrix products alone"
                )
            self.operators = Operators(law["operators"])
        routing = law.get("moe_routing")
        self.moe_routing = routing and (int(routing["experts"]), int(routing["top_k"]))
        if not self.moe_routing and any(
            "moe_experts" in v.features for v in self.decode.values()
        ):
            raise ValueError(
                "a decode vector carries moe_experts and the law states no "
                "moe_routing, the experts and top-k it is counted over"
            )
        idle = law.get(IDLE_GROUP)
        if idle is not None and (
            isinstance(idle, bool)
            or not isinstance(idle, (int, float))
            or not finite(idle)
            or idle <= 0.0
        ):
            raise ValueError(
                f"the law's {IDLE_GROUP} is {idle!r}; it is an idle DP group's "
                "dummy step, a positive number of seconds"
            )
        self.idle_group = idle
        self.draft = StepLinearLaw(law["draft"]) if "draft" in law else None
        # A pipelined producer's draft law prices its drafter's draft-K/V pass on the stage that runs it, the last
        # (`draft_stage`, fit steps --stage-draft); any other stage runs no drafter (`no_drafter`, `at_stage`).
        self.draft_stage = law.get("draft_stage")
        if self.draft_stage is not None and (
            type(self.draft_stage) is not int or self.draft_stage < 1 or self.draft is None
        ):
            raise ValueError(
                f"the law states draft_stage {self.draft_stage!r}; a pipeline stage past 0 "
                "whose drafter its draft law prices, beside a draft law"
            )
        self.no_drafter = False
        self.propose = law.get("propose") and _Vector(
            "propose", _propose_features(law["propose"]), law["propose"]
        )
        short = law.get("short_propose")
        self.short_propose = short and _Vector(
            "short_propose", _propose_features(short), short
        )
        if short and ("below" not in short or not self.propose):
            lacks = "no below" if "below" not in short else "no propose vector"
            raise ValueError(
                "the short_propose vector prices a pass under its below token "
                f"count, beside a propose vector; the law states {lacks}"
            )
        self.below = short and int(short["below"])
        self.draft_kv = law.get("draft_kv") and _Vector(
            "draft_kv", PROPOSE, law["draft_kv"]
        )
        self.output_prefill_kv = bool(law.get("output_prefill_kv"))
        self.output_prefill_draft = law.get("output_prefill_draft")
        if self.output_prefill_draft not in (None, "propose"):
            raise ValueError(
                f"output_prefill_draft {self.output_prefill_draft!r} is not 'propose'"
            )
        if self.output_prefill_draft and self.output_prefill_kv:
            raise ValueError(
                "the law states output_prefill_kv and output_prefill_draft: an output "
                "prefill's draft-KV pass is priced by its prefill vector or held in "
                "its propose vector, not both"
            )
        self.forward = law.get("forward") and _Vector(
            "forward", PREFILL, law["forward"]
        )
        self.passes = self.forward and int(law["forward"]["passes"])
        if self.forward and self.passes < 1:
            raise ValueError(f"the forward vector states {self.passes} passes")
        if self.forward and self.propose and self.propose.features != PROPOSE:
            raise ValueError(
                "a serial drafter's propose vector prices the rest of a decode's "
                f"draft too, over {list(PROPOSE)}; this one has "
                f"{list(self.propose.features)}"
            )

    def key(self, view: BatchView, route, part: int = 0):
        """The `decode` key of the vector pricing `view`'s decode: its rung,
        `EAGER_WIDE` where the mixed form's rows pick it; under a routing plan
        with `route`, the route the step takes, the target's at `part` 0, the
        draft's at 1; None there without a route."""
        if self.by_rows:
            named = self._named(view)
            return named if named == EAGER_WIDE else key_parts(named)[0]
        if self.mono is None:
            return view.graph_rows
        return route and (view.graph_rows, route[part])

    def _named(self, view: BatchView) -> str:
        """The key, less its route, the law's mapping holds `view`'s decode
        vector under (`decode_key`)."""
        if self.by_rows:
            return mixed_key(view, self.kernels)
        return decode_key(view.graph_rows)


def _at_stage(self, stage: int) -> "StepLinearLaw":
    """This law at pipeline stage `stage`: that stage's prefill vector where the
    law states one (`stage_prefill`), else this law's; under a `draft_stage`,
    any other stage with no draft law and `no_drafter` set: it runs no drafter."""
    vector = self.stage_prefill.get(int(stage or 0))
    elsewhere = self.draft_stage is not None and int(stage or 0) != self.draft_stage
    if vector is None and not elsewhere:
        return self
    staged = copy.copy(self)
    if vector is not None:
        staged.prefill = vector
    if elsewhere:
        staged.draft, staged.no_drafter = None, True
    return staged


StepLinearLaw.at_stage = _at_stage


class StepLinearBackend(CostBackend):
    """Prices a step as its features times the law's coefficients, one term each."""

    def __init__(
        self,
        law: StepLinearLaw,
        dp: int = 1,
        stage: tuple[int, int] | None = None,
        features: step_features.FeatureProvider | None = None,
    ) -> None:
        self.law = law
        # The deployment's provider: the route it takes a decode on keys its vector.
        self.features = features or step_features.FeatureProvider()
        self.dp = dp
        self.stage = stage
        self.treatments = (UNIFORM_ROUTING,) if dp > 1 else ()

    @property
    def granularity(self) -> Granularity:
        return Granularity.STEP

    def _refuse(self, view: BatchView, reason: str) -> CostRefused:
        return CostRefused(view, [Refusal(SOURCE, reason)])

    def least_output_step_s(self) -> float:
        """The prefill vector's `step`, `seqs` and `out` at one sequence, or its
        eager vector's where they are less, the least a prefill step that
        produces output is priced at, every other feature being at least 0 and
        every coefficient not negative (`_Vector`); 0 s with no prefill vector,
        or under a serial drafter's `forward`, which prices such a step apart.
        A decode engine finishes nothing a decode lead waits on."""
        vector = self.law.prefill
        if vector is None or self.law.forward:
            return 0.0

        def least(v: _Vector) -> float:
            at_one = dict(zip(v.features, v.coefficients))
            return sum(at_one.get(f, 0.0) for f in ("step", "seqs", "out"))

        return min(least(v) for v in (vector, vector.eager) if v is not None)

    def price(self, batch_view: BatchView) -> StepCost:
        if not isinstance(batch_view, BatchView):
            raise TypeError(
                f"this backend prices a BatchView, not {type(batch_view).__name__}"
            )
        prefill, decode = batch_view.prefill, batch_view.decode
        if batch_view.image_tokens:
            raise self._refuse(batch_view, IMAGES)
        if (
            prefill
            and decode
            and not all(law.mixed for law in (self.law, self.law.draft) if law)
        ):
            raise self._refuse(
                batch_view,
                "a step mixing prefill and decode rows; "
                "the law prices a step of one kind",
            )
        idle = idle_group_dummy(
            batch_view, self.dp, self.law.idle_group, self.law.fitted_on, SOURCE
        )
        route = self.features.route(batch_view)
        if idle is not None and self.law.key(batch_view, route) not in self.law.decode:
            return idle
        beside = eager_beside_peer(batch_view, SOURCE)
        if (
            beside is not None
            and self.law.key(batch_view, route) not in self.law.decode
            and not idle_group(batch_view, self.dp)
        ):
            return beside
        terms, kv = self._terms(self.law, batch_view, "")
        drafts, treatments = [], self.treatments
        if self.law.draft is not None:
            drafts, draft_kv = self._terms(self.law.draft, batch_view, "draft ")
            kv += draft_kv
            # A dummy beside an output prefill runs no draft-KV pass, which an
            # output_prefill_kv draft law prices there and nothing else: no draft.
            if (
                not drafts
                and not draft_kv
                and self.law.draft.output_prefill_kv
                and batch_view.dp_dummy
                and prefill
                and batch_view.produces_output
                and dp_dummy_no_draft()
            ):
                treatments = (*treatments, DP_DUMMY_NO_DRAFT)
        return StepCost(terms + kv, treatments, drafts)

    def _terms(self, law: StepLinearLaw, batch_view: BatchView, what: str) -> tuple:
        """`law`'s terms for the step, named for `what`, and apart its draft-KV
        pass's, which are the target's."""
        prefill, decode = batch_view.prefill, batch_view.decode
        if law.forward and (decode or batch_view.produces_output):
            return self._serial(law, batch_view, what)
        if prefill:
            vector, kind = law.prefill, "prefill"
            if vector is None:
                raise self._refuse(batch_view, f"no {what}prefill vector")
            output = batch_view.produces_output
            if vector.eager is not None:
                bucket = token_bucket(batch_view, vector.buckets)
                if bucket is None:
                    raise self._refuse(
                        batch_view,
                        "no group_max_tokens on this data-parallel step, which "
                        "says whether its group runs it eagerly",
                    )
                if not bucket:
                    vector, kind = vector.eager, EAGER_KIND
                    # A dummy forward finishes no prompt of its own.
                    output = output and not batch_view.dp_dummy
            counts = (
                1,
                sum_tokens(batch_view.requests),
                sum_query_square(prefill),
                sum_query_cached(prefill),
            )
            if "history" in vector.features:
                counts += (sum_context(prefill) - sum_tokens(prefill),)
            if "cached_seqs" in vector.features:
                counts += (cached_seqs(prefill),)
            if "short_hinge" in vector.features:
                counts += (max(0, vector.knee - sum_tokens(prefill)),)
            if "moe_rows" in vector.features:
                if batch_view.moe_routed_rows is None:
                    raise self._refuse(batch_view, "no MoE gather rows on this step")
                counts += (batch_view.moe_routed_rows,)
            if "serial_moe_rows" in vector.features:
                counts += (0 if batch_view.micro_batch_tokens else batch_view.moe_routed_rows,)
            if "cold_peer_rows" in vector.features:
                cold = cold_peer_rows(batch_view)
                if cold is None:
                    raise self._refuse(
                        batch_view,
                        "no prefill duty on this data-parallel step, which its "
                        "peers' MoE rows are priced by",
                    )
                counts += (cold,)
            for feature in GATHER_COLUMNS:
                if feature not in vector.features:
                    continue
                got = gather_column(
                    feature,
                    batch_view,
                    vector.buckets or (),
                    vector.ranks,
                    vector.min_spread,
                )
                if got is None:
                    raise self._refuse(
                        batch_view,
                        "no group_max_tokens on this data-parallel step, which "
                        f"its group's MoE gather's {feature} is counted from",
                    )
                counts += (got,)
            seqs = len(prefill) if output else 0
            hinge = vector.seqs_hinge
            by_output = {
                "seqs": seqs if hinge is None else min(seqs, hinge),
                "seqs_over": 0 if hinge is None else max(seqs - hinge, 0),
                "out": int(bool(output)),
            }
            mine = [f for f in by_output if f in vector.features]
            if output is None and (law.propose or mine):
                raise self._refuse(
                    batch_view,
                    "a prefill step that does not say whether it produces output, "
                    f"which its {what}prefill terms depend on",
                )
            counts += tuple(by_output[f] for f in mine)
            past = len(prefill) - 1
            further = {
                "more_rows": min(past, MORE_ROWS),
                "many_rows": max(past - MORE_ROWS, 0),
            }
            counts += tuple(n for f, n in further.items() if f in vector.features)
            if share := [f for f in PEER_SHARE if f in vector.features]:
                got = dict(zip(PEER_SHARE, peer_share(batch_view)))
                counts += tuple(got[f] for f in share)
            if kda := [f for f in KDA if f in vector.features]:
                if (columns := kda_columns(batch_view)) is None:
                    raise self._refuse(
                        batch_view,
                        "no KDA state counts on this step, which its prefill "
                        "vector's KDA columns price",
                    )
                counts += tuple(dict(zip(KDA, columns))[f] for f in kda)
            if vector.buckets:
                padding = token_padding(batch_view, vector.buckets)
                if padding is None:
                    raise self._refuse(
                        batch_view,
                        "no group_max_tokens on this data-parallel step, which "
                        "its prefill token graph's bucket holds",
                    )
                counts += (padding,)
            if graph := [f for f in GRAPH_COLUMNS if f in vector.features]:
                got = dict(
                    zip(GRAPH_COLUMNS, graph_columns(batch_view, vector.buckets))
                )
                counts += tuple(got[f] for f in graph)
            if eager := [f for f in EAGER_DUMMY if f in vector.features]:
                got = eager_dummy(batch_view, vector.buckets or ())
                if got is None:
                    raise self._refuse(
                        batch_view,
                        "no group_max_tokens on this data-parallel dummy forward, "
                        "which says whether its group runs the step eagerly",
                    )
                counts += tuple(dict(zip(EAGER_DUMMY, got))[f] for f in eager)
            if vector.short is not None:
                counts += (max(0, vector.short - sum_tokens(prefill)),)
            if "attention" in vector.features:
                try:
                    given = law.operators.seconds(batch_view.requests)
                except ValueError as error:
                    raise self._refuse(batch_view, str(error)) from error
                counts = (1, sum_tokens(batch_view.requests), *given)
        else:
            kind = "decode"
            key = law.key(batch_view, self.features.route(batch_view), int(bool(what)))
            vector = law.decode.get(key)
            if vector is None:
                on = ""
                if law.mono is not None:
                    on = f" on the {key[1]} route" if key else ", stating no mono route"
                raise self._refuse(
                    batch_view,
                    f"no {what}decode vector for rung {law._named(batch_view)}{on}",
                )
            counts = (1, sum_context(decode), batch_view.graph_padding)
            if law.by_rows:
                try:
                    counts = law.operators.decode_counts(decode, batch_view.graph_rows)
                except ValueError as error:
                    raise self._refuse(batch_view, str(error)) from error
            if "row_padding" in vector.features:
                counts += (row_padding(decode),)
            if "padded" in vector.features:
                counts += (padded(batch_view),)
            if moe := [f for f in MOE_COLUMNS if f in vector.features]:
                tokens = moe_tokens(batch_view)
                if tokens is None:
                    raise self._refuse(batch_view, "no MoE group tokens on this step")
                dummies = batch_view.group_dummies
                counts += tuple(
                    moe_column(f, tokens, law.moe_routing, dummies) for f in moe
                )
            if "peer_tokens" in vector.features:
                if (peers := peer_tokens(batch_view)) is None:
                    raise self._refuse(batch_view, "no MoE group tokens on this step")
                counts += (peers,)
            if vector.rowmod:
                counts += (rowmod([r.context_tokens for r in decode], vector.rowmod),)
        side = vector.long_context
        across = side is not None and side != long_context(batch_view, law.kernels)
        terms, kv = self._priced(law, vector, kind, counts, what, across), []
        dummy = batch_view.dp_dummy
        if prefill and law.output_prefill_kv and batch_view.produces_output:
            terms, kv = [], ([] if dummy else terms)
        if prefill and law.output_prefill_draft and batch_view.produces_output:
            terms, kv = [], []
        seqs = (1, len(batch_view.requests))
        if prefill and law.propose is not None and batch_view.produces_output:
            propose = law.propose
            if law.short_propose and sum_tokens(prefill) < law.below:
                propose = law.short_propose
            extra = {
                "tokens": lambda: sum_tokens(prefill),
                "query_cached": lambda: sum_query_cached(prefill),
            }
            counts = seqs + tuple(extra[f]() for f in propose.features[len(PROPOSE) :])
            terms += self._priced(law, propose, "propose", counts, what)
        if decode and law.draft_kv is not None and not dummy:
            kv = self._priced(law, law.draft_kv, "draft_kv", seqs, what)
        return terms, kv

    def _serial(self, law: StepLinearLaw, batch_view: BatchView, what: str):
        """A serial draft's terms: each draft forward at its rows, then the
        rest of its draft; on a decode, apart, its draft-KV pass's."""
        terms, kv, seqs = [], [], (1, len(batch_view.requests))
        for i, counts in enumerate(serial_passes(batch_view, law.passes)):
            terms += self._priced(law, law.forward, f"pass{i}", counts, what)
        if law.propose is not None:
            terms += self._priced(law, law.propose, "propose", seqs, what)
        if batch_view.decode and law.draft_kv is not None:
            kv = self._priced(law, law.draft_kv, "draft_kv", seqs, what)
        return terms, kv

    def _priced(
        self,
        law,
        vector: _Vector,
        kind: str,
        counts: tuple,
        what: str,
        across: bool = False,
    ):
        """`vector`'s terms for a step of features `counts`, outside its hulls
        whatever they are when the step is `across` `LONG_CONTEXT` from the
        steps it was fitted on. The hulls' verdicts on a point, and a term from
        its count and those verdicts, are what an earlier step got from the
        same inputs (`_Vector.kept`)."""
        point = tuple(counts[i] for i in vector.axes)
        verdicts = vector.verdicts.get(point)
        if verdicts is None:
            inside = vector.hull.contains(point)
            validated = bool(vector.held_out and vector.held_out.contains(point))
            verdicts = vector.verdicts.keep(point, (inside, validated))
        if across:
            verdicts = (False, False)
        terms = []
        for i, count in enumerate(counts):
            # The count's type too: 1 and 1.0 price alike and read apart.
            key = (what, kind, i, type(count), count, verdicts)
            term = vector.kept.get(key)
            if term is None:
                term = vector.kept.keep(
                    key, _term(law, vector, kind, what, i, count, verdicts)
                )
            terms.append(term)
        return terms

    def describe(self) -> str:
        return f"step linear law; {self.law.fitted_on}"


def _term(
    law, vector: _Vector, kind: str, what: str, i: int, count, verdicts
) -> CostTerm:
    """`vector`'s term for feature `i` at `count`, under the hulls' verdicts
    (inside the hull, inside the held-out hull) on the step's point."""
    (inside, validated), detail, source = verdicts, law.fitted_on, SOURCE
    if not inside:
        source = EXTRAPOLATED
        detail = f"{detail}; outside the {what}{vector.name} hull"
    coefficient = vector.coefficients[i]
    return CostTerm(
        f"{what.replace(' ', '.')}{kind}.{vector.features[i]}",
        count * coefficient,
        Provenance(
            Method.DECLARED if vector.declared else Method.ESTIMATED,
            f"{coefficient:g} s x {count}; {detail}",
            source,
            validated=validated and not vector.declared,
            note=vector.declared,
        ),
    )
