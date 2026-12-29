# SPDX-License-Identifier: MIT
"""`compass measure ops`: each leaf of an `op_graph` timed alone on one device, cold.

    compass measure ops (--width W | --prefill T B [G])... [--context C] [--drafter]
        [--in-sequence] [--region-units] [--cold-code] [--one-queue] [--fork-join]
        [--reach FILE] --llc-mib M --gpu G --store S --out DIR
        -- <ATOM args>
    compass measure ops --plan RECORD [--plan RECORD]... [--reach FILE]
        --llc-mib M --gpu G --store S --out DIR -- <ATOM args>
    compass measure ops --coverage RECORD [--coverage RECORD]... --store S
        --out DIR -- <ATOM args>

Each shape names the `op_graph` `compass trace ops` published in S for the
model and TP width ATOM's arguments resolve, and under a speculative drafter
each graph of the drafter's part of a step S holds at that shape (`DRAFTED`,
`leaves_at`), timed on the target's batch; with `--drafter` those alone, the
points a trace run's drafter kernels take their own lengths from
(`step_labels.Floor`). A point is one leaf of those graphs,
its instances grouped (`leaves`), a call's layers among them when they
differ only in a string that names their layer or the call or, a kernel's, in
where each starts in one pool, its KV view or window ring (`signature`), at
the shape and `--context`: a decode
step's rows each hold `--context` tokens, under a drafter verifying as many
more as it drafts, and a prefill's rows, split as the capture split them,
follow `--context` cached tokens each, none when it is not given; there
the planes of DeepSeek-V4.1's FP8 indexer, which the capture sized to its own
rows' KV blocks, are as wide as the point's rows' (`PAGE_WIDE`), a top-k on
aiter's kernel at that width and rows (`_dispatched`), and a scorer's or a
top-k's plane ATOM's score workspace cannot hold whole is timed as the calls
ATOM scores its pass's rows in, each once, in the record of the leaf holding
its last row (`Stub._bands`). Rows the KV
pool cannot hold at once are ragged (`point_rows`), and the point records its
rows; under `--plan` over ragged decode steps a decode point
the pool cannot hold refuses instead, past the first round (`RAGGED`).

ATOM's runner is built from ATOM's arguments on each GPU `--gpu` names, one
rank each of the layout the arguments resolve (`ranks`), its parameters on the
meta device and with no warmup, under `--plan` its KV pool as large as its
records' (`POOL`) (`_runner`): no forward of the model, its LM
head or its sampler runs. Each point reaches the runner as a batch
(`ReplayRule`) that `ModelRunner.prepare_model` prepares, each row's state
first seated at its cached context (`replay.seat_states`), so ATOM builds its
metadata and forward context; for DeepSeek-V4, the CSA top-k section its
forward writes is written from ids spread over each token's compressed rows
(`Stub._top_k`); for DeepSeek-V4.1's index planes, each table an earlier
leaf of its forward writes (`_WRITTEN`) is written for the reading leaf's pass
as that leaf writes it (`Stub._index`), and the logits plane its scorer
writes, which a top-k or the pick's block maxima ranks (`PAGE_WIDE`), is
each copy's own, drawn for a top-k or block maxima as an activation is,
below each row's bound (`_scores`), on FP4 a packed row from its start,
as the FP4 block maxima's own are each copy's own (`PACKED_ROWS`); its
sparse attention's index lists are
those its index build writes for the leaf's pass, off a selection spread over
each row's visible rows (`Stub._lists`), and its DSpark drafter's FP8 window
read takes the drafter's stage layers and the step's state slots as ATOM's
window read passes them (`Stub._windows`), and its
draft block and cursor commit its anchors, and its RoPE and attention the
positions and indices ATOM builds from them, at zero rejections
(`Stub._block`); at a replayed prefill, layer 39's query rotation and the
draft-KV tail take the positions ATOM gathers there (`_replayed`), and the
tail writing its stages' FP8 windows takes each stage's layer among the ring
pointers as ATOM's cache gives them (`Stub._stage_layers`). A `Stub`
calls each leaf from its contract: a tensor the capture states on the host is
built there on every
copy, as an activation is, pinned (`_host`); an
activation is random at its shape, dtype and stride, except such
a table, the placement's, a router's
top-k expert ids, drawn uniformly on every copy, past top-k the shared
experts' ids ATOM fuses into them, at a point that states its real MoE
rows (``R=``) each row past them routed to no expert as ATOM routes a pad
row, one rank's batch holding its real rows alone (`_route`); under a reach
table `--reach` names, which must state the run's model, routing, EP width
and drafts or the run refuses (`Reach`), a decode point of a leaf of
the target's that takes its layer's expert mask (`at_reach`) draws them
within each rank's pool sized to its bin of real rows, refused at rows no
bin holds; the count
of rows MORI's dispatch hands aiter's fused MoE, every row the leaf holds
(`RECEIVED`), the
`NM_OUTPUTS` slots at
one KV split, a view at the start of twice its span, and aiter's top-k
scratch (`TOPK_WORKSPACE`), one byte in the graph, built as aiter builds it
on the device for the call's rows, row stride, k and path
(`_topk_workspace`); a weight is random at its
shape, dtype and stride, one tensor per occurrence of the leaf in the step,
but an expert mask its MoE layers' own, ones on the rank's experts
(`EXPERT_MASK`);
a metadata tensor is a
view of ATOM's live metadata (`meta`), whose name the point records, or of
the token ids ATOM prepared (`TOKEN_IDS`), or of the field of DeepSeek-V4's
HCA decode workspace an `HCA_DECODE` slot names, or of the buffer
`V4_METADATA` names for a DeepSeek-V4 slot, and on a V4 prefill's step
`V4_SHARED` for one of an operator V4.1 runs too and `V4_PREFILL` for one
ATOM passes another buffer there than at a decode, or beside a DeepSeek-V4
CSA layer `V4_CSA_SHARED` for one of an operator other models run too, or
ATOM's batch-id build's repeats (`BATCH_IDS`), refused when it is not live,
a prefill's index list whole (`V4_LISTS`), or,
when live, `V41_NAMES`' for a DeepSeek-V4.1 slot at its ratio (`_ratio`),
whose step and scorer workspace are live too; a leaf of the drafter's alone
takes what ATOM passes a drafter (`DRAFTER_NAMES`) and, of a pass of its own,
the entry of ATOM's `batch_info` stating its real rows; a leaf of a replaying
prefill's tail rows that runs more than once takes, on a copy past its first
occurrence (copy c mod its occurrences), what layer 39 passes a `QUERIED`
slot; an integer the capture
found affine in a decode step's context is taken at the point's, and the
batch-id build's length is the point's KV tokens (`_summed`); DeepSeek-V4.1's
Engram UVA gather's row ids are drawn within each layer's shard of the
gather it calls, the runner's own (`UVA_IDS`), and the rows it writes are
its own (`UVA_OUT`); a module or
context key is the one each instance names, its module's meta parameters, or
the meta tensors an object that is no module holds itself, moved to the
device and filled as `--load_dummy xavier` fills them (`_fill`), and a runner
attribute this runner's own; a KV tensor is a view of a tensor
ATOM's KV allocation bound, on the runner or a metadata builder (`_bound`),
but no view a builder cut from the runner's (`_cut_from`),
of its layout or `V41_NAMES`' (`_kv`), DeepSeek-V4.1's FP8 attention's
planes whole (`WHOLE`), refused when none is, whose
name the point records, the same on every copy, and a DeepSeek-V4.1 indptr
table (`_CACHE`) a leaf other than its scan reads filled, before the leaf is
timed, for its pass as its forward's first reader fills it
(`PagedAttentionCache.indptrs`), the leaf refused by name where its cache
fills none; an object is rebuilt from its class
and state as the capture's replay rebuilds one, its tensors built as any other
argument's, its activations fresh on every copy, a lifted call's sequence a tuple,
but a DeepSeek-V4.1 window ring (`RING`) as its layer's of the point's pool (`_ring`),
and a FlyDSL stream the stream current at each call (`_on_current_stream`).
A leaf whose operator cannot run, or that copies to the host or with host
memory ATOM keeps pageable (`_pageable`), refuses by name, as does
DeepSeek-V4.1's Engram hashing (`DECLINED`).
On one GPU at a DP-attention layout, the runner is one DP rank's own, TP 1 and DP 1, the
graphs read and the lines written keep the layout, and a collective leaf
refuses: it is measured across the layout's ranks, each on its own rows
where the capture's, rank 0's, are not every rank's (`_own_rows`): a DP
all-gather's `x` its `sizes` entry's, and MORI's dispatch and combine at a G
its DP group gathers, its share of G as the capture splits it, refused by
name where no G gives the rows the leaf states a rank receives.
A collective leaf is one family over its message bytes, decode and prefill
alike (`exchange`), which the plan ladders, densifies and covers; MORI's
dispatch and combine at a shape stating G are a family of their own, over EP
times their largest rank's rows (`exchange_at`), which it does not densify.
aiter's comm-fused MoE (`COMM_FUSED`) runs on a process group, as a collective
does: it is called on the runtime ATOM builds for the model's first MoE layer
that takes it, as its loader builds it before the runner's KV pool is sized,
its runners' peer memory with it (`_comm_fused`), with the leaf's arguments,
its stated group width and reduction aside, and, where it holds no shared
expert's output, as under ATOM's dual-stream MoE, zeros at the rows its
stage 2 asks for, built once (`Stub._comm_fused`). One DP rank alone builds
no runtime, a drafter's load included, its layers keeping their backend with
none (`_unbuilt_comm_fused`), and the leaf refuses as a collective does.
MORI's dispatch and combine are methods of a handle no graph holds: each is
called at MORI's entry point on the handle ATOM builds for the model's MoE,
with the leaf's arguments, and, since neither runs twice in a row, timed
through graphs that keep MORI's order (`_Mori`): a combine alone on one
dispatch's rows, their count restored before each call, less that restore;
a dispatch as rounds of it and a combine of the rows its output holds, less
that combine alone. The point
records each graph's median (`parts_ns`), and its kernels are the leaf's own.

Cold, by copies. A call's bytes are its tensor arguments' spans, a KV
argument's as many entries of its widest-strided dimension, on a tie the
first of size above one, each the span of the others, as the batch's rows,
or its blocks when the model keeps no
per-request state, or, of a decode attention leaf that states its layer's
window and compress ratio, the plane rows the batch's blocks hold at that
ratio, a pointer table's (`_CACHE`) its entries, a DSpark window read's
(`WINDOWS`) its stages' ring rows at its slots, by state slot, a view
operator's none, a RoPE table's (`TABLES`), a weight or a tensor of a module
it names, a row a position its call takes, else a token, a table a leaf
gathers by token ids
(`GATHERED`) as many rows as its ids, V4.1's index plane (`Stub._plane`)
the columns below its rows' bounds, aiter's top-k scratch (`TOPK_WORKSPACE`)
the bytes it launches with, but none of the multi-block path's one cached
buffer, which every copy launches and the point's footprint counts once, the
other tensors of each module it names,
of one whose first dimension is the pool's blocks the batch's blocks, and, for
a leaf that names a context key, the KV and
per-request state its layer holds for the batch, a state slot a row, but at a
decode its recurrent state (`SNAPSHOTS`) at each slot a row holds, which under
a drafter is one a token. One graph runs the leaf K
times, K `CALLS` or the calls that fill `GRAPH_NS` at the device time of the
kernels of one eager call of copy 0, the fewer, at least one, cycling over its
copies: N built ones: M, the least count whose bytes pass `COLD` times the
last-level cache, but for that plane where its copies' buffers pass it 4 times,
raised for a context key to its I instances (at most K),
then, up to the leaf's occurrences when it takes a weight other than a
gathered table (at most K), copy
c mod N with the c-th weights on that copy's other arguments. Of a leaf whose
later occurrences take a `QUERIED` slot, M and N round up to a multiple of its
occurrences, and K past them down, so each occurrence takes as many calls.
A leaf whose N copies stop under both M and K, that plane's where no cold
layout fits beside its widest rows, refuses by name, naming the share of
`COLD` times the cache its copies' bytes read.
Copy c < N takes fresh activations below M and copy c mod M's from there,
weight c mod the more of M and the leaf's occurrences, a gathered table's one
weight, its ids rows c n to (c + 1) n of one seeded permutation of the table's
rows, n the ids' count, and
instance c mod I at placement (c div I) mod P, its metadata and module
tensors cloned past the first round: a placement is the point's batch on KV
blocks and state slots of its own, as many as the pool and a KV registry
entry of per-request state hold, past what the state slots hold on the first
placements' slots again, for which ATOM prepares the forward context
again, it and the metadata views cloned once each, and only where they differ
from the last placement's; a view an operator writes (`_writes`) has clones
apart, which only that operator's leaves share. A KV argument
places a leaf's copies as a context key does. A second graph runs
copy 0 K times, warm, or call c on copy c mod N mod the occurrences where
later ones take a `QUERIED` slot; with one copy, or K under `CALLS`, none.
Before each capture, and once the runner sized its KV pool, the memory the
bench freed goes back to the driver, and the bench waits, at most `CLEAR_S`,
until the card's VRAM in use falls by it (`_release`); a point records the
seconds waited since the last point and how many waits the cap ended.
Each graph is replayed `WARMUPS` times, then `REPEATS` times timed, the cold
one each time after a read of `COLD` times the last-level cache outside the
timing, the host idle `REST` times a replay's device time after each replay;
a repeat is the replay's device time over K, and a graph that captured no
kernel times 0. The kernels one eager call of copy 0 launches, memory copies
aside, are the point's kernel identity, read from two profiles in a row that
name the same, and the point records each one's grid (`grids`), by which
`step_labels` finds a traced kernel's own length; a profile that recorded
nothing of a call whose cold graph timed device work missed it, and the call
is profiled again, refused when no two profiles name its kernels. When
`ReplayRule` refuses a batch, its leaves refuse; an error in ATOM's
preparation fails the run, naming the point.
The points run in a process of their own on each GPU, which dies when its
device faulted (`_alive`); one that dies ends every rank, keeps the points
every rank finished, the point it was measuring refuses, and new ones measure
the rest; two in a row that die having finished no point fail the run.

DIR gets run.json, the run's identity, and ops.jsonl, one line per point, those
S held already among them, each with its store token and the run's parallel
layout. S gets each
measured point as an `op_measurement`, keyed by the model, the device, stack,
PTL state and torch run.json reads, the source root and the point, the layout
only for a leaf on a process group, the reach table's digest only for a point
drawn at one (`point_key`): a point of any other leaf answers at
every layout, and one S holds is not measured again; one another run
publishes to S while this one measures it is listed as S holds it, and named.

`--in-sequence`, on one GPU, times the leaves of each shape's pass alone,
whether S holds them or not, then the pass in graph order in the process
that timed them (`_passed`): the target's forward at a decode width or a
prefill, or with `--drafter` the drafter's decode pass. A unit of the pass is a
leaf's launch outside a `Par`, on the copy its point built for that
occurrence, or a `Par` whole, its branches on two streams as ATOM's
dual-stream MoE runs them; a leaf that refused, a collective on one rank, is
left out. A unit's time in sequence is the graph of the units up to it less
the graph of those before it, each replayed as a point is, behind one kernel
that holds the replay's start, in each of `SEQUENCE_ROUNDS` rounds
(`Stub.in_sequence`). The target's pass holds some twenty times the
drafter's units, so there the units up to one are those of its chunk
before it and the whole chunk before that, each round also replays the
whole pass, and a prefill's long kernels take shorter chunks, fewer rounds
and fewer replays a graph (`SEQUENCED`). The pass is one point of
`op_graph.IN_SEQUENCE`, keyed by the digest of its units and naming its
part: by the term each kind prices under, its ns a pass alone and each
round's in sequence, a `Par`'s split over its longest branch's launches pro
rata to their times alone, and the same of its `Par`s alone (`_kinds`).

`--region-units` times, in the same process after the leaves alone, each
two-stream region of the pass, a `Par` whole, with the unit after its join,
which the join holds up: the graph of the `BEFORE` units before the region and
the two less the graph of those units, in each of `REGION_ROUNDS` rounds
(`Stub.region_units`, `_region_rows`). The pass is one point of
`op_graph.REGION_UNITS`, keyed as `--in-sequence`'s is: by region, the kind
of the unit after it (none where the region ends the pass or another follows
it), the ns alone of the region's longest branch and of that unit, and each
round's ns (`_region_point`). Measured and reported only, as `--in-sequence`'s.

`--cold-code` times, in the same process, each kind of the pass's kernels (a
unit of at least `KERNEL_NS` alone) outside its two-stream regions and past
the first after each join, which the join holds up (`_cold_sites`): the
launches, up to `COLD_LAUNCHES`, of its leaf the pass launches most, each
behind one kernel over 64 MiB (M) and 32 different small kernels (C) or one
small kernel 32 times (C0), as ([M C A] - [M C]) - ([M C0 A] - [M C0]) a
launch, in each of `COLD_ROUNDS` rounds (`Stub.cold_code`, `_cold_arms`,
`_far`). The pass is one point of `op_graph.COLD_CODE`, keyed as
`--in-sequence`'s is: by kind, that leaf, the kind's launches in the pass,
its ns alone and each round's ns a launch (`_cold_coded`). Measured and
reported only.

`--one-queue` runs the measuring process under ``GPU_MAX_HW_QUEUES=1``
(`_hardware_queues`), set past the graph lookup, which keys the environment,
and before the process starts HIP: every stream on the launch stream's
hardware queue, as a server's graph runs where HIP gave its side stream that
queue. Its `--in-sequence` and `--region-units` points name ``queues`` 1, in
their keys too, so each is a point apart from the pass's on four.

`--plan` measures, in rounds, the points the steps of record directories call
for (`record`'s or `trace steps`' output), under `--enable-tbo` a step its DP
group split as its two micro-batches, as `trace ops --population` traces it
(`population_steps`), capturing each `op_graph` S lacks on the run's first GPU
as it reads, a prefill as one forward (`_capture`), or, before any point,
refusing one only that call traces:
every leaf at every rung of ATOM's decode ladder, at the drafts the steps'
decode rows verify, none for a P/D producer's (`capture.Shape.verifies`), a
producer's width captured at none too, and under a speculative
drafter each leaf of its own decode shape past a step's (`parts`) that the
graphs at its width, its B, do not hold, at its rows padded to that width,
and under DP each leaf of a decode's drafter's graphs a run asks at its
later passes' G at that G and the rows it ran there (`_drafter_at`), in
place of its own shape's point, and each leaf of a decode step's shape
stating G that the graphs at its width do not hold, those that hold G
(`fit.ops.holds_g`) among them, at that shape,
at the steps' lowest and highest row context (`_rows`); then each rung's
routed leaf whose ids are every row its MoE runs, a drafter's aside, at each
count of real rows its steps' MoE ran (`_real`) and at one row's tokens; then
each leaf of a
kind those show depends on context (`_dependent`) over a ladder (`_ladder`)
of the steps' row contexts, and, when some step's rows are ragged, at a
shape of more than one row on ragged rows too (`_means`): the first at the
context, the rest sharing a mean, each `GRID`th of it from the least the rows
hold; and each prefill family (`_family`), under a speculative drafter each
leaf of its own prefill shape past a step's that the step's graphs do not
hold too, at its rows padded to its W, and under DP each leaf of a prefill's
drafter's graphs at each G a run asks it at, its later passes' among them
(`_drafter_at`), and at its shape only where its target runs it too or a run
asks it there, over a ladder of their token counts, chunk remainders among them,
a leaf at a shape stating the rows a DP group gathers apart where it holds
them, as `fit ops` prices it,
one of a kind that depends on context at each at the most cached tokens of
steps of its rows, and over a ladder of them once those points and the fresh
ones show the kind still does; then the point halfway between two neighbours
of a family, or of a prefill leaf's token count over cached tokens, that
launched different kernels or, at a decode width, either side of a point off
the line through theirs, or, on rows alike, whose cold times differ where the
leaf's kind steps under one kernel between two adjacent contexts at some width
(`_densify`), until they are adjacent, two token counts of a prefill leaf at a
cached-token count only where they launched different kernels at each count both
hold and halving placed that count at neither; a collective's message bytes bend
as a decode width does; and then, at the rows of each prefill family of a kind
that depends on context or moves with its rows, each token count its leaf's families at other rows hold
between its own least and most, at each of its cached-token counts but those
halving over cached tokens placed on one token count's line (`_filled`),
densifying again after. A family of leaves that hold the rows a DP group
gathers is not halved over its tokens, and is filled only at a token count its
own points hold, on their graph, as `trace ops` traces a shape stating them
only at a record's step; any other prefill family is halved and filled at
shapes stating none. DIR gets each round's ops.jsonl in `round<n>`, a run
resumed into DIR numbering on from the last round there, and after each round
every point held, a measured one with its store token and the run's layout,
in plan.jsonl, those S held before the run among them.

`--coverage` counts the steps of record directories, read as `--plan` reads
them, that DIR's plan.jsonl covers (`coverage`), with the `op_graph`s of the
arch DIR's run.json records, a step only when `fit ops`' price list of those
points prices each leaf, and prints the count by phase, by part of the step
(its target's graph and its drafter's, `parts`) and why each leaf kind left
the rest out, a drafter's kinds named as a run names their terms.
"""

import argparse
import bisect
import contextlib
import copy
import dataclasses
import datetime
import functools
import gc
import hashlib
import importlib
import inspect
import itertools
import json
import os
import re
import shlex
import statistics
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from atom.utils.arg_parser import FlexibleArgumentParser
from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    GateState,
    Kind,
    Provenance,
    Rule,
    Topology,
    member_name,
    roots_for,
)
from compass.cost.node import _child, add_gpu_flag
from compass.engines.atom.bench.routing import Reach, uniform_ids
from compass.pricing.op import ir
from compass.pricing.op.capture.peers import COMM_FUSED, MORI
from compass.pricing.op.exchange import (
    COLLECTIVES,
    DP_GROUP,
    GATHERV,
    RING,
    _dependent,
    _dtype,
    _launched,
    _mori_counts,
    _ref,
    _specs,
    _split,
    _values,
    _widest,
    at_rows,
    exchange,
    exchange_at,
    point_key,
    routed_rows,
    signature,
)
from compass.pricing.op.op_graph import (
    COLD_CODE,
    DRAFT,
    DRAFT_KV,
    IN_SEQUENCE,
    KV,
    PERMILLE,
    REGION_UNITS,
)

PROG = "compass measure ops"
#: aten's copies: each moves a host operand of any size by DMA, where another
#: operator reads a 0-dim host tensor as a number.
COPIES = ("aten.copy_.", "aten.copy.", "aten._to_copy.", "aten.to.")
#: The timing protocol's version; it changes whenever the operator a point
#: times, a count below, the copies a graph reads, what a capture waits for,
#: what a replay follows or the tensors or stream a leaf binds
#: change.
PROTOCOL = 46
WARMUPS = 3
REPEATS = 20
#: Calls a graph holds, and so the copies it cycles over at most. One count for
#: every leaf a graph of which fits `GRAPH_NS`: a replay's fixed cost adds the
#: same share to every such price.
CALLS = 256
#: Device time a graph's calls fill at most: a longer call takes fewer calls,
#: at least one, so a capped graph holds at least 5 ms: a replay's fixed cost,
#: about 19 us on MI308X, is under 0.4% of it.
GRAPH_NS = 10_000_000
#: Profiles of one call taken at most until two in a row name the same kernels:
#: a profile can drop a call's kernel or keep a kernel launched before it.
PROFILES = 4
#: How the profiler's name of a memory copy's device activity starts.
COPY = "Memcpy"
#: The chrome trace categories of a profile's device activity.
DEVICE = ("kernel", "gpu_memset", "gpu_memcpy")
#: Times over the last-level cache the copies' bytes pass, and the bytes read
#: before each cold replay: just past it, part of them stays there, and an
#: MI308X GEMM read up to 7% fast.
COLD = 2
#: Host idle after each replay, as a share of its device time. Replayed back to
#: back on an MI308X, the lm_head GEMM ran at a 1100 MHz memory and 1550 MHz
#: fabric clock, against 1300 and 1800 MHz with an idle after each call, at the
#: same socket power, and read up to 2.55% over ATOM's decode step by block
#: median. A power limit is the suspected cause. With this idle after a replay
#: `GRAPH_NS` bounds, it read 0.22% to 0.58% under the step.
REST = 0.1
#: Seconds a release waits at most for the driver to clear what it returned
#: (`_release`), and the VRAM in use over the release's target that ends it:
#: on MI308X a release of 78 to 208 MiB left VRAM in use where it was for 3 s,
#: while 2.4 to 51 GiB fell by the release's bytes.
CLEAR_S, CLEAR_SLACK = 3.0, 256 << 20
#: The byte boundary each weight a leaf cycles starts on: PyTorch's caching
#: allocator's block size, where an ATOM parameter allocated alone starts.
#: aiter's Mega-MHC launcher aborts the process on an `hc_scale` that is not
#: 16-byte aligned, as three in four three-float slices packed back to back are.
WEIGHT_ALIGN = 512
#: The weight slot in which ATOM passes aiter's MoE operators their layer's
#: expert mask under expert parallelism: ones on the rank's own experts, which
#: aiter's sorting reads to drop each route to another rank's
#: (`get_topk_valid_mask`). Drawn as another integer weight is, all zero, it
#: leaves no route to compute; a leaf takes the layer's own (`Stub._mask`).
EXPERT_MASK = "expert_mask"
#: The integer activation, by operator and slot, in which MORI's dispatch hands
#: aiter's fused MoE how many of its rows it received: aiter sorts those rows
#: alone. Drawn as another integer activation is, zero, it leaves no row to
#: compute; a copy takes every row its expert ids hold (`routed_rows`), a pad
#: row among them routed to no expert (`Stub._route`).
RECEIVED = {("aiter.fused_moe_.default", "num_local_tokens")}
#: The release waits since a point last recorded them: seconds, and how many
#: ended at `CLEAR_S`.
_waited: Counter = Counter()
#: Metadata arguments, by operator and slot, that are the token ids ATOM passes
#: the model's forward; `_meta`'s name rule binds an embedding's `indices` to
#: another index buffer.
TOKEN_IDS = {
    ("aten.embedding.default", "indices"),
    ("aiter.masked_embedding.default", "x"),
}
#: ATOM's batch-id build (`build_batch_ids_device`), the one repeat its input
#: preparation runs, past cached tokens or under TBO, by operator and slot, and
#: what it repeats each row's id by: the row's context, `context_lens` widened
#: to int64 as the build widens it, into their sum (`_summed`). Bound by size,
#: a point past cached tokens repeated another int64 buffer into the length of
#: the capture, which caches none, and its measuring process died.
BATCH_IDS = {("aten.repeat_interleave.self_Tensor", "repeats"): "context_lens.long"}
#: Weight slots, and a named module's tensors, a leaf reads a row a token of:
#: RoPE's cos and sin tables, indexed by each position its call takes, at most
#: one a token, or without them each token's, never read whole.
TABLES = {"cos_cache", "sin_cache", "cos", "sin"}
#: A weight slot a leaf reads a row a token id of, and the slot of the ids, by
#: operator: the embedding and DeepSeek-V4's hash routing table.
GATHERED = {
    "aten.embedding.default": ("weight", "indices"),
    "atom.model_ops.triton_hash_topk:hash_topk_triton": ("tid2eid", "ids"),
}
#: DeepSeek-V4.1's Engram UVA gather and the slot of the row ids it reads its
#: tables' rows at over the bus, its `self` the runner's own gather over the
#: page-locked shards ATOM read from the checkpoint: each copy's ids are drawn
#: within each layer's shard (`_uva_rows`), as its hashing spreads them.
UVA_IDS = "atom.model_ops.engram.device.uva:UvaGather.__call__", "ids"
#: And the slot of the rows it writes, a view of its staging's own buffer,
#: which no live metadata names either: built fresh at each copy.
UVA_OUT = UVA_IDS[0], "out"
#: Leaves the bench declines by operator, and why: DeepSeek-V4.1's Engram
#: hashing, whose tables, cursor and staging its preparer holds apart from any
#: buffer `_meta` binds; their roofline prices them.
DECLINED = dict.fromkeys(
    (
        "atom.model_ops.engram.device.hashing:engram_snapshot",
        "atom.model_ops.engram.device.hashing:engram_cursor_rows",
    ),
    "Engram's hashing reads the hash tables, cursor and staging its preparer "
    "holds, which no metadata of the point's step names",
)
#: The operator whose metadata slots are named as the fields of DeepSeek-V4's
#: HCA decode workspace: aiter defines its schema and the workspace together.
HCA_DECODE = "aiter.mla_decode_v4_ps_asm.default"
#: DeepSeek-V4's metadata arguments, by operator and slot, a dict argument's
#: item by its key (`slot.<key>`), and the live buffer ATOM passes each, at the
#: compress ratio the leaf takes or states (`{ratio}`), that ratio's
#: attention kind (`{kind}`) and its destination rows' class (`{dest}`):
#: `_meta`'s rules bind them to a tighter buffer of their dtype. A leaf whose
#: buffer is not live refuses.
#: A decode's `split_indptr` is its split plan's, `split_plan_<kind>.1`. The
#: paged-decode index leaves write their indptrs into the clone that the
#: leaves timed after them at a placement read. A prefill's index build takes
#: each row's cached tokens, which ATOM uploads apart each step and holds
#: nowhere: `num_cached_tokens` is the batch's (`Stub._prepare`).
_NM = "aiter.mla:mla_decode_fwd_v4_nm"
#: The same decode as aiter's routed operator, which `mla_decode_fwd_v4_nm` calls
#: from ROCm/aiter PR 9206 on, and which a capture then records.
_NM_ROUTED = "aiter_routed.mla_decode_fwd_v4_nm.default"
_INDICES = "atom.model_ops.v4_kernels.paged_decode_indices"
_WRITE = f"{_INDICES}:write_v4_paged_decode_indices"
_CSA = "aiter.ops.flydsl.kernels.fused_compress_attn:flydsl_fused_compress_attn"
_HCA = "aiter.ops.flydsl.kernels.fused_compress_attn_hca:flydsl_hca_compress_attn"
_STATE = "atom.model_ops.v4_kernels.state_writes:update_compressor_states"
_QKN = "aiter._fused_qk_norm_rope_group_quant_kernel.default"
_QKN_BF16 = "aiter.ops.flydsl.kernels.qk_norm_rope_quant:flydsl_qk_norm_rope_quant"
_BF16 = "atom.model_ops.v4_kernels.paged_decode:_sparse_attn_v4_paged_decode_triton"
_FILL = "atom.model_ops.v4_kernels.paged_prefill_indices:write_v4_paged_prefill_indices"
_PREFILL = "aiter.pa_sparse_prefill_fp8_opus.default"
_DESTS = {0: "dense", 4: "csa", 128: "hca"}
V4_METADATA = {
    **{(nm, "kv_indptr"): "kv_indptr_{kind}" for nm in (_NM, _NM_ROUTED)},
    **{(nm, "split_indptr"): "split_plan_{kind}.1" for nm in (_NM, _NM_ROUTED)},
    (_WRITE, "state_slot_per_seq"): "v4_meta_state_slot_out",
    **{
        (_WRITE, f"dest_rows.{ratio}"): f"v4_swa_dest_{dest}"
        for ratio, dest in _DESTS.items()
    },
    **{
        (f"{_INDICES}:{fn}", f"{kind}_indptr"): f"kv_indptr_{kind}"
        for fn in ("build_v4_paged_decode_indptr", "write_v4_paged_decode_indices")
        for kind in ("swa", "csa", "hca")
    },
    (HCA_DECODE, "kv_indptr"): "kv_indptr_{kind}",
    (_BF16, "kv_indptr"): "kv_indptr_{kind}",
    (_CSA, "state_slot_mapping"): "state_slot_in",
    (_CSA, "plan_gpu"): "v4_compress_plan_{ratio}",
    (_HCA, "state_slot_mapping"): "state_slot_in",
    (_HCA, "plan_gpu"): "v4_compress_plan_{ratio}",
    (_STATE, "state_slot_mapping"): "state_slot_out",
    (_STATE, "write_plan"): "v4_write_plan_{ratio}",
    (_QKN, "batch_id_per_token"): "batch_id_per_q_token",
    (_QKN, "swa_dest_row"): "v4_swa_dest_{dest}",
    (_QKN_BF16, "batch_id_per_token"): "batch_id_per_q_token",
    (_QKN_BF16, "swa_dest_rows"): "v4_swa_dest_{dest}",
    (_FILL, "bid_per_token"): "batch_id_per_q_token",
    (_FILL, "chunk_start_per_seq"): "num_cached_tokens",
    (_FILL, "state_slot_per_seq"): "state_slot_out",
    **{
        (_FILL, f"{kind}_{part}"): f"kv_{part}_{kind}"
        for kind in ("extend", "prefix_swa", "prefix_csa", "prefix_hca")
        for part in ("indptr", "indices")
    },
    (_PREFILL, "kv_indptr_prefix"): "kv_indptr_prefix_{kind}",
    (_PREFILL, "kv_indices_prefix"): "kv_indices_prefix_{kind}",
    (_PREFILL, "kv_indptr_extend"): "kv_indptr_extend",
    (_PREFILL, "kv_indices_extend"): "kv_indices_extend",
}
V4_KINDS = {0: "swa", 4: "csa", 128: "hca"}
#: DeepSeek-V4's arguments, keyed as `V4_METADATA`'s, of an operator
#: DeepSeek-V4.1 runs too on buffers of its own (`V41_NAMES`): its prefill
#: attention under the bf16 KV cache, passed the fp8 one's buffers. They bind
#: as `V4_METADATA`'s on a step whose metadata holds V4's prefill lists.
V4_SHARED = {
    ("aiter.pa_sparse_prefill_opus.default", slot): name
    for (op, slot), name in V4_METADATA.items()
    if op == _PREFILL
}
#: DeepSeek-V4's arguments, keyed as `V4_METADATA`'s, that ATOM passes from
#: other buffers on a prefill's step than on a decode's: its CSA top-k
#: translate writes each token's top-k into the layer's prefill list, at that
#: list's indptr past the token's window prefix, where a decode passes the
#: decode list and its indptr. They bind as `V4_SHARED`'s. Bound by size, a
#: prefill's took the extend list's indptr, which ends past the list it wrote,
#: and the measuring process died.
_PACK = "atom.model_ops.v4_kernels.csa_translate_pack:csa_translate_pack"
V4_PREFILL = {
    (_PACK, "kv_indptr_csa"): "kv_indptr_prefix_csa",
    (_PACK, "kv_indices_csa"): "kv_indices_prefix_csa",
    (_PACK, "skip_prefix_len_per_token"): "skip_prefix_len_csa",
}
#: DeepSeek-V4's prefill index lists, which ATOM allocates each step at the
#: entries its rows read (`_build_paged_prefill_meta`). A capture's prefill
#: caches nothing, so past cached tokens each is longer than the leaf's
#: captured one: a slot `V4_METADATA` binds to one takes it whole, as ATOM
#: passes it, and aiter's prefill attention splits its KV by its length. Its
#: bytes still count at the captured span.
V4_LISTS = {
    f"kv_indices_{kind}"
    for kind in ("extend", "prefix_swa", "prefix_csa", "prefix_hca")
}
#: DeepSeek-V4.1's arguments, keyed as `V4_METADATA`'s, and the buffers ATOM
#: passes each (`_named`), at the leaf's ratio (`_ratio`), as `_bound` names
#: them: the paged cache's, the pass's step (`step.`), the decoder plan
#: (`plan.`), the scorer workspace (`workspace.`), the forward context or the
#: runner's buffers; or past one, its first row (`.0`) or it widened to int64
#: (`.long`). A top-k of packed rows is keyed by the role `packed`.
_CACHE = "attn_metadata_builder.cache.indptr_buffers.{ratio}"
_STAGED = "attn_metadata_builder.cache._cursor_staging.gpu"
_LOGITS = (
    "aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx1250:"
    "flydsl_fp8_paged_mqa_logits_gfx1250"
)
# V4.1's FP8 scorers, gfx1250's and gfx950's, which ATOM calls alike
_SCORERS = (
    _LOGITS,
    "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
)
_FP4 = (
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup:"
    "flydsl_pa_mqa_logits_fp4_rowgroup"
)
_PLAN = "step.plans.{ratio}.compress_plan_gpu"
_OFFSETS = "step.planned.v41_score_offsets_{ratio}"
_TOPK = "aiter.ops.flydsl.topk.topk_per_row:flydsl_radix_topk_one_block"
# aiter's other decode top-ks: HIP's, and FlyDSL's multi-CTA one (gfx950's),
# which aiter's decode wrapper runs where its rule (`decode_backend_for_call`)
# answers a backend other than `default`
_MULTI = "aiter.ops.flydsl.topk.topk_per_row:flydsl_top_k_per_row_decode"
_PICK = "aiter._top_k_per_row_decode.default"
# aiter's decode top-k as its routed operator, which picks its kernel itself:
# what DeepSeek-V4.1's scorer calls since upstream b7b5ec3f2
_ROUTED = "aiter_routed.top_k_per_row_decode.default"
_INDPTRS = "atom.model_ops.attentions.deepseek_v41.indices"
_SCAN = f"{_INDPTRS}:_launch_indptr_scan"
_INDICES = f"{_INDPTRS}:_launch_indices"
_FUSED = "atom.model_ops.v4_kernels.fused_compress:_launch_fused_compress"
_ROPE = "aiter.rope_cached_positions_fwd_impl.default"
_FROM = ("replay_start", "cached_until")
_SWA = "atom.model_ops.v4_kernels.state_writes:swa_write"
_GATHER = "atom.model_ops.attentions.token_layout.gather:gather_rows"
_COMMIT = "atom.model_ops.attentions.deepseek_v41.speculative:_launch_commit_cursors"
# its FP8 attention's pool and ring planes, as ATOM passes them (`_planes`)
_PLANES = "attn_metadata_builder.cache.planes"
# and raw, uint8, as ATOM passes them (`_planes`): its last layer's ring
# (`ring_view`) and each ratio's pool, paged as its compressor writes it
# (`compressed_rows`) and whole (`main_view`), which the typed planes view
_RING = "attn_metadata_builder.cache.ring_view"
_MAIN = "attn_metadata_builder.cache.main_view"
_ROWS = "attn_metadata_builder.cache.compressed_rows"
_FP8_SLOTS = ("unified_kv", "unified_kv_scale"), ("kv", "kv_scale")
# its FP8 attention, and gfx950's fused with its query's RoPE and quant and its
# output's cast, which takes the same slots
_FP8_ATTENTIONS = (
    "aiter.mla_sparse_prefill_v41.default",
    "aiter._fused_norm_rope_attn_rope_cast_fwd.default",
)
# an FP8 prefill's window staging, as `planes.prefill_window` splits it
# (`_staging`): the launch that stages each request's ring into it, and the
# launches that write the step's own rows past the rings: its KV row's RoPE,
# beside the fused attention its RMSNorm and RoPE in one, and its window write
_STAGING = "step.prefill_window_staging"
_STAGE = "atom.model_ops.attentions.deepseek_v41.planes:_launch_stage_window"
_ROPES = (
    "atom.model_ops.deepseek_v41.rope_window:_launch_rope_window",
    "atom.model_ops.deepseek_v41.rope_window:_launch_norm_rope_window",
)
_WRITE_PLANES = "atom.model_ops.attentions.deepseek_v41.planes:_launch_write_planes"
# the DSpark drafter's draft-KV tail, which writes its stages' FP8 windows
# itself where `PagedAttentionCache.window_target` gives it their rings
_DRAFT_TAIL = "atom.model_ops.deepseek_v41.dspark:_launch_draft_kv_tail"
# the DSpark drafter's window read, which reads its stages' FP8 rings back
_WINDOWS = "atom.model_ops.attentions.deepseek_v41.planes:gather_windows"
V41_NAMES = {
    # its ring at a decode; at a prefill, its staging of the rings and its rows;
    # a scale plane raw too, uint8, as gfx950's fused attention takes its scales
    # from ROCm/aiter PR 9115 on
    **{
        (f, slot): (
            (f"{_PLANES}.{at}.{i}", f"{_STAGING}.kv.{i}")
            + ((f"{_RING}.1", f"{_STAGING}.planes.1") if i else ())
            if at == "ring"
            else (f"{_PLANES}.{at}.{i}",) + ((f"{_MAIN}.{at}.1",) if i else ())
        )
        for f in _FP8_ATTENTIONS
        for at, slots in zip(("{ratio}", "ring"), _FP8_SLOTS)
        for i, slot in enumerate(slots)
    },
    **{
        (_STAGE, slot): f"{_STAGING}.planes.{i}"
        for i, slot in enumerate(("output", "output_scale"))
    },
    **{
        (f, slot): f"{_STAGING}.tail.{i}"
        for f in (*_ROPES, _WRITE_PLANES)
        for i, slot in enumerate(("values", "scales"))
    },
    # its ring raw: what a prefill's staging copies and its window write
    # stores to, and a decode's RoPE stores to (`pool`)
    **{
        (f, slot): f"{_RING}.{i}"
        for f in (_STAGE, _WRITE_PLANES)
        for i, slot in enumerate(("data", "scale"))
    },
    **{(f, "pool"): (f"{_RING}.0", f"{_RING}.1") for f in _ROPES},
    # its pool raw, paged, where its compressor writes the ratio's rows
    **{
        (_FUSED, slot): f"{_ROWS}.{{ratio}}.{i}"
        for i, slot in enumerate(("kv_cache", "cache_scale"))
    },
    ("aiter.pa_sparse_prefill_opus.default", "kv_indptr_prefix"): f"{_CACHE}.0",
    ("aiter.pa_sparse_prefill_opus.default", "kv_indptr_extend"): f"{_CACHE}.1",
    **{(f, "kv_indptr_prefix"): f"{_CACHE}.0" for f in _FP8_ATTENTIONS},
    **{(f, "kv_indptr_extend"): f"{_CACHE}.1" for f in _FP8_ATTENTIONS},
    (_SCAN, "pptrs"): f"{_CACHE}.0",
    (_SCAN, "eptrs"): f"{_CACHE}.1",
    **{(f, "out_logits"): "workspace._logits" for f in _SCORERS},
    (_FP4, "out"): "workspace._logits",
    **{(f, "context_lens"): "step.visible.{ratio}" for f in _SCORERS},
    (_FP4, "row_ends"): "step.visible.{ratio}",
    **{(f, "kv_indices"): "workspace._tiles.{ratio}" for f in _SCORERS},
    # where each row's logits start in the packed buffer (`score_layout`)
    (_FP4, "out_offsets"): _OFFSETS,
    (_TOPK, "row_starts", "packed"): _OFFSETS,
    (_TOPK, "row_starts"): "step.visible.{ratio}",
    (_TOPK, "row_ends"): "step.visible.{ratio}",
    (_MULTI, "row_starts", "packed"): _OFFSETS,
    (_MULTI, "seq_lens"): "step.visible.{ratio}",
    (_PICK, "seqLens"): "step.visible.{ratio}",
    (_ROUTED, "seqLens"): "step.visible.{ratio}",
    (_FUSED, "plan_gpu"): _PLAN,
    # the rows its pool write takes, a plan of the ratio's own since upstream
    # b7b5ec3f2
    (_FUSED, "write_plan"): "step.plans.{ratio}.write_plan_gpu",
    ("atom.model_ops.deepseek_v41.index_write:write_index_rows", "plan"): _PLAN,
    (_INDICES, "pptr"): f"{_CACHE}.0",
    (_INDICES, "eptr"): f"{_CACHE}.1",
    **{(f, s): f"step.swa_{s}" for f in (_INDICES, _SCAN) for s in _FROM},
    (f"{_INDPTRS}:_launch_window_rows", "eptr"): f"{_CACHE.format(ratio=0)}.1",
    (_FUSED, "state_slot_mapping"): "step.slots",
    (_SWA, "state_slot_per_seq"): "step.slots",
    # the draft-KV tail's ring pointers and the step's rows it writes there
    (_DRAFT_TAIL, "window_ptrs"): "attn_metadata_builder.cache.window_ptrs",
    **{
        (_DRAFT_TAIL, slot): f"step.{field}"
        for slot, field in (
            ("step_positions", "positions"),
            ("batch_ids", "batch_ids"),
            ("cu_seqlens_q", "cu_seqlens_q"),
            ("slots", "slots"),
            ("cached_until", "swa_cached_until"),
        )
    },
    # the window read's rings, a source a layer, their pointers and its layers' ids
    (_WINDOWS, "sources"): "attn_metadata_builder.cache.window_sources.{item}",
    (_WINDOWS, "ptrs"): "attn_metadata_builder.cache.window_ptrs",
    (_WINDOWS, "layer_ids"): "attn_metadata_builder.cache.window_layer_ids",
    # the cursor commit's segment starts, `step.cu_seqlens_q[:count]`
    (_COMMIT, "starts"): "step.cu_seqlens_q",
    (_ROPE, "positions", "query"): "step.positions",
    (_ROPE, "positions", "key"): "step.plans.{ratio}.key_rope_positions_gpu",
    ("aten.index_select.default", "index", "kv"): "step.slots",
    ("aten.index_select.default", "index", "metadata"): "plan.last",
    ("aten.index.Tensor", "indices"): "plan.query_ptrs",
    # the tables a replay's queries take their pointers from at its last
    # layer's ratio, `pptr[query_ptrs]` then `eptr[query_ptrs]`: the first binds
    ("aten.index.Tensor", "self", "kv"): (f"{_CACHE}.0", f"{_CACHE}.1"),
    # the sampler's request of each draft row, a search of its drafts' counts
    ("aten.searchsorted.Tensor", "sorted_sequence"): "cu_num_draft_tokens",
    # the same counts' prefix, which a sampled verify's one pick takes (#3863)
    ("aiter_routed.spec_verify_pick.default", "cu_draft"): "cu_num_draft_tokens",
    ("aten.index_put_.default", "indices"): ("plan.tail_rows", "plan.last_rows"),
    # the cursor write, `cursor[step.slots[:n].long()] = staged[:n]`, whose
    # values at one row are the staging's first, its unit dim dropped
    ("aten.index_put_.default", "indices", "kv"): "step.slots.long",
    ("aten.index_put_.default", "values", "kv"): (_STAGED, f"{_STAGED}.0"),
    (_GATHER, "rows"): ("plan.tail_rows", "plan.last"),
    # since upstream PR 4309 the same pointers in one launch, `gather_rows` of
    # both tables at the queries' pointer rows (`QueryRows.indices`)
    (_GATHER, "rows", "pointers"): "plan.query_ptrs",
    **{(_GATHER, f"tensors.{i}", "pointers"): f"{_CACHE}.{i}" for i in (0, 1)},
    **{
        (fn, f"{field}_state"): f"attn_metadata_builder.cache.state.compress_{field}"
        for fn in (_FUSED, _STATE)
        for field in ("kv", "score")
    },
    ("aiter.fused_moe_.default", "num_local_tokens"): "scheduled_tokens_gpu",
    ("aiter.topk_gating_fwd.default", "num_valid_rows"): "scheduled_tokens_gpu",
    # aiter's routed top-k gating, which V4.1's router calls since upstream
    # b7b5ec3f2
    ("aiter_routed.topk_gating.default", "num_valid_rows"): "scheduled_tokens_gpu",
}
#: DeepSeek-V4's arguments, keyed and bound as `V4_METADATA`'s, to operators
#: other models run too, which a runner binds so only beside a DeepSeek-V4 CSA
#: layer (`Stub.csa`): its window write's state slots, which DeepSeek-V4.1
#: passes its step's (`V41_NAMES`), and its FP8 indexer's prefill row starts,
#: `cu_committed[batch_id_per_q_token]`. Bound by size, the slots were a count
#: and the gather's indices another index list, past the slots and the rows.
V4_CSA_SHARED = {
    (_SWA, "state_slot_per_seq"): "state_slot_out",
    ("aten.index.Tensor", "indices"): "batch_id_per_q_token",
}
#: A drafter's arguments, keyed as `V4_METADATA`'s, that ATOM passes it from
#: buffers no leaf of a target takes: each row's anchor among its sampled
#: tokens on a step that scored no draft, at the runner's zero rejections, and
#: the rows of DeepSeek-V4.1's replayed tail, which its draft-KV pass reads.
DRAFTER_NAMES = {
    ("aten.gather.default", "index"): "zero_spec_counts",
    ("aten.index.Tensor", "indices"): "plan.tail_rows",
}
#: DeepSeek-V4.1's arguments, keyed as `V4_METADATA`'s, that a replaying
#: prefill's layer 39 passes, at its tail's rows, a buffer of its own: its
#: indptr scan and index group's build, which the tail's layers run once a
#: forward, memoized on the tail's step, and layer 39 runs again over its
#: queries (`QueryRows.indices`), whose batch ids are -1 but at each
#: finishing request's last row. A leaf of the tail's rows that runs more
#: than once binds its later occurrences the buffer named (`Stub.later`).
QUERIED = {(op, "batch_ids"): "plan.query_ids" for op in (_SCAN, _INDICES)}
#: DeepSeek-V4.1's FP8 prefill leaves whose logits plane holds the compressed rows
#: of each KV block the step's longest row reaches (`PagedAttentionCache.
#: unit_tiles`), and the tile table's build, which reads as many block-table
#: columns, by operator: the slot of its row bounds, then each slot and
#: integer that wide. A capture's prefill caches nothing, so a point past
#: cached tokens takes them at its own rows' blocks (`_widened`). A leaf whose
#: bounds are a candidate list's (`_written`) scores an earlier layer's
#: candidate blocks, on a plane the checkpoint sizes.
_MAXIMA = "atom.model_ops.deepseek_v41.indexer:_block_maxima"
_V41 = "atom.model_ops.deepseek_v41"
PAGE_WIDE = {
    **dict.fromkeys(
        _SCORERS, ("context_lens", "out_logits", "kv_indices", "max_model_len")
    ),
    _TOPK: ("row_ends", "logits", "stride0"),
    _MULTI: ("seq_lens", "logits", "stride0"),
    _PICK: ("seqLens", "logits", "stride0"),
    _ROUTED: ("seqLens", "logits", "stride0"),
    _MAXIMA: ("visible", "logits", "maxima", "blocks"),
    f"{_V41}.unit_table:unit_table": ("block_tables", "block_tables"),
}
#: V4.1's FP8 scorers and top-ks, which ATOM runs in bands of rows its score
#: workspace holds (`Stub._bands`), and the integers that count a call's rows.
BANDED = (*_SCORERS, _TOPK, _MULTI, _PICK, _ROUTED)
ROW_COUNTS = ("numRows", "num_rows")
#: DeepSeek-V4.1's index planes by operator and slot, its FP4 scorer's and
#: its FP4 block maxima's own among them, where its rows may be packed in one
#: flat run, each at a start of its own (`ScoreWorkspace.pack`): the slot of
#: its row bounds, of their starts, and of a block's rows where bounds count
#: blocks.
PACKED_ROWS = {
    (_FP4, "out"): ("row_ends", "out_offsets", None),
    (_TOPK, "logits"): ("row_ends", "row_starts", None),
    (_MULTI, "logits"): ("seq_lens", "row_starts", None),
    (_MAXIMA, "logits"): ("visible", "packed.0", None),
    (_MAXIMA, "maxima"): ("visible", "packed.1", "block_size"),
}
#: The arches on which aiter's decode top-k (`top_k_per_row_decode`) runs
#: FlyDSL's one-block kernel (`_TOPK`) for every call its signature check
#: takes, k no wider than the logits, as no FlyDSL decode gate of the arch's
#: precedes it, unless `FLYDSL_OFF`, which no `op_graph` key states, holds
#: one of the values aiter reads as off.
ONE_BLOCK = ("gfx1250",)
#: The arches on which aiter's FlyDSL decode gate precedes it: a call its shape
#: rule (`decode_backend_for_shape`) gives a backend other than `default`, by
#: its width, rows, k and `stable`, and its `values` and `max_row_len`, runs
#: FlyDSL's multi-CTA kernel (`_MULTI`).
GATED = ("gfx950",)
FLYDSL_OFF = "AITER_DISABLE_FLYDSL_TOPK_DECODE"
FLYDSL_OFF_VALUES = ("1", "true", "True", "yes", "YES")
#: DeepSeek-V4.1's index tables an earlier leaf of its forward writes, by
#: the operator and slot that read them (`_written`): the page-wide scorer's
#: tile table (`tiles`); the blocks each row keeps of the candidate pick
#: (`ids`) and a candidate list's tile table (`table`) and row bounds
#: (`context`), its scorer's and its top-k's; and the pick's top-k's row
#: bounds (`ends`), there where its logits, the block maxima, are an activation
#: or packed rows. On the FP4 plane, also a candidate list's rows, each a
#: sequence of its own (`starts`), and the packed maxima (`maxima`) and where
#: the pick's packed rows start (`block_offsets`, `offsets`).
_WRITTEN = {
    **{(f, "kv_indices"): "tiles" for f in _SCORERS},
    **{(f, "context_lens"): "context" for f in _SCORERS},
    (_FP4, "block_tables"): "table",
    (_FP4, "row_ends"): "context",
    (_FP4, "query_start_loc"): "starts",
    (_TOPK, "logits"): "maxima",
    (_TOPK, "row_starts"): "context",
    (_TOPK, "row_ends"): "context",
    (_MULTI, "logits"): "maxima",
    (_MULTI, "row_starts"): "context",
    (_MULTI, "seq_lens"): "context",
    (_PICK, "seqLens"): "context",
    (_ROUTED, "seqLens"): "context",
    (_MAXIMA, "packed.0"): "offsets",
    (_MAXIMA, "packed.1"): "block_offsets",
    **{
        (f"{_V41}.candidate_table:{f}", "candidates"): "ids"
        for f in ("candidate_block_table", "lift_candidate_selection")
    },
}
#: DeepSeek-V4.1's sparse attention over its BF16 pool, and over its FP8 one,
#: unfused or fused, by slot: the item of
#: what its forward's index build returns (`PagedAttentionCache.
#: attention_indices`, `(prefix, pptr, second, sptr)`) an activation slot
#: takes, a list or, at a bounded replay's queries, a pointer table.
_ATTEND = "aiter.pa_sparse_prefill_opus.default"
LISTS = {
    (_ATTEND, "kv_indices_prefix"): 0,
    (_ATTEND, "kv_indptr_prefix"): 1,
    (_ATTEND, "kv_indices_extend"): 2,
    (_ATTEND, "kv_indptr_extend"): 3,
}
LISTS |= {(f, s): i for f in _FP8_ATTENTIONS for (_, s), i in LISTS.items()}
#: DeepSeek-V4.1's FP8 attention's KV slots, which ATOM passes its planes whole
#: (`PagedAttentionCache.main_view`, `ring_view`): aiter widens the kernel's
#: offsets where a plane's rows times their stride pass 4 GiB
#: (`kv_offsets_fit_u32`), so a view at the capture's few rows launches the
#: narrow twin where a pool as large as the real's launches the wide one.
WHOLE = {(f, s) for f in _FP8_ATTENTIONS for slots in _FP8_SLOTS for s in slots}
#: DeepSeek-V4.1's DSpark window read over its FP8 pool, by the slots that take
#: the drafter's stage layers and the step's state slots, as ATOM passes them
#: each step (`PagedAttentionCache.read_windows`, `Stub._windows`); its rings,
#: their pointers and its layers' ids are its cache's (`V41_NAMES`).
WINDOWS = {(_WINDOWS, "layers"), (_WINDOWS, "slots")}
#: DeepSeek-V4.1's output inverse RoPE: aiter's kernel, or the routed operator
#: aiter launches for a call that passes no output buffers, as V4.1's does.
INVERSE = (
    "aiter._inverse_rope_group_quant_kernel.default",
    "aiter_routed.inverse_rope_group_quant.default",
)
#: DeepSeek-V4.1's DSpark draft block, by the operator and slot of each leaf
#: of its drafter's that takes its anchors or what ATOM builds from them on
#: the device each step (`DSparkProposer.propose`, `DeepseekV41DSpark.
#: block_backbone`, `TentativeState.commit`, `Stub._block`): the item of that
#: build it takes.
BLOCK = {
    ("atom.spec_decode.dspark_proposer:DSparkProposer._stage_anchors", "rows"): "rows",
    (_COMMIT, "anchors"): "rows",
    (f"{_V41}.dspark:draft_step_indices", "positions"): "anchors",
    (f"{_V41}.rope_window:_launch_rope_window", "positions"): "positions",
    ("atom.model_ops.sparse_attn_v4:_sparse_attn_triton", "topk_idxs"): "indices",
    # The same list over the context and draft keys where each lies.
    (
        "atom.model_ops.sparse_attn_two_buffers:sparse_attn_two_buffers",
        "topk_idxs",
    ): "indices",
    **{(inverse, "positions"): "positions" for inverse in INVERSE},
}
#: DeepSeek-V4.1's leaves whose positions a replayed prefill gathers on the
#: device from the step's, by operator and slot, a leaf of the draft block
#: taking `BLOCK`'s: layer 39's query rotation and its output's inverse at its
#: queries' (`ReplayPlan.queries`), gfx950's fused attention doing both, and
#: its DSpark drafter's draft-KV tail at its tail's rows
#: (`DeepseekV41DSpark.write_context_kv`, `_replayed`).
REPLAYED = {
    (f"{_V41}.rope_window:_launch_rope_window", "positions"): "queries",
    **{(inverse, "positions"): "queries" for inverse in INVERSE},
    (_FP8_ATTENTIONS[1], "positions"): "queries",
    (_DRAFT_TAIL, "positions"): "tail",
}
#: DeepSeek-V4.1's DSpark draft-KV tail's slot of each stage's layer among its
#: cache's ring pointers, which ATOM builds once (`PagedAttentionCache.
#: window_target`, `Stub._stage_layers`).
STAGE_LAYERS = _DRAFT_TAIL, "window_layers"
#: DeepSeek-V4.1's DSpark draft's `PeerEmbedding`, its block's anchors' rows
#: read from the target's vocab shards (`write_peer_stream_state`), as a
#: capture names it (`_Recorder._held`); `_bind_peer_embedding` binds it.
DSPARK_PEER = "runner.drafter.model._embed_peer"
#: The one leaf and slot built past its span, under either name: aiter's
#: `mla_decode_fwd_v4_nm` at one KV split writes its BF16 `output` at the FP32
#: split stride, twice the span, and past an exact buffer kills the process
#: (aiter defect, #1977).
NM_OUTPUTS = {(_NM, "output"), (_NM_ROUTED, "output")}
#: aiter's top-k leaves, each with whether it is the decode one, whose
#: `workspace` aiter sizes by host queries into a module built for the
#: device, which the capture answers 0 (`capture.forward._patches`), so a
#: graph holds one byte. A point records the bytes it launched.
TOPK_WORKSPACE = {
    "aiter._top_k_per_row_decode.default": True,
    "aiter._top_k_per_row_prefill.default": False,
}
#: The field of a per-request state layer of ATOM's KV registry that a decode
#: row's leaf reads and writes at every state slot the row holds: GDN's and
#: KDA's recurrent state, which their spec-decode kernel takes with each row's
#: slots and writes once a token, 1 + K under a drafter of K drafts without
#: ReplaySSM. Their conv state (`k_cache`) takes the row's first slot alone.
SNAPSHOTS = "v_cache"
#: The seed of a copy's drawn expert ids, with the copy's index.
SEED = 0
#: An integer dtype of each element size, which compares a tensor's bits.
BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
#: The values an element of a packed dtype holds, by dtype; one elsewhere.
PACKED = {torch.float4_e2m1fn_x2: 2}
#: The rank `trace ops` writes an `op_graph`'s members at, which `graph` reads.
RANK = Topology().ranks()[0]
#: The runner's metadata builders the KV allocation may bind on: DeepSeek-V4.1's
#: and its DSpark drafter's.
BUILDERS = ("attn_metadata_builder", "draft_kv_builder")
#: The variable naming the file a measuring process appends each point's
#: record to as it finishes it.
JOURNAL = "COMPASS_OPS_JOURNAL"
#: The graphs of a drafter's part of a step at a shape, beside its target's, by
#: the `(output, draft)` `forward.structure` keys them by: its work past the
#: target's on a step that samples, a block drafter's draft-KV pass there
#: (`KV`), and its work past the target's forward on a middle chunk.
DRAFTED = ((True, True), (True, KV), (False, True))
#: The rounds `--in-sequence` times a decode pass in graph order; `fit ops`
#: reads each kind's median over them.
SEQUENCE_ROUNDS = 5
#: `--region-units`: the units before a region in the pass it is timed after,
#: as `SEQUENCED`'s decode chunk times one, and its rounds.
BEFORE, REGION_ROUNDS = 64, 3
#: SPIKE #5980: rounds of a pass and its one-stream twin, alternated.
FORK_JOIN_ROUNDS = 6
#: SPIKE #6487: a unit of the slept pass, a sleep of so many device cycles, and
#: the cycles that calibrate the sleep's rate.
SLEEP, SLEEP_CAL = "sleep", 10**6
#: SPIKE #6614: units of the stand-in passes, compute only and memory only
#: (`side_kernels`), and the sizes each kind of stand-in is calibrated at:
#: device cycles a sleep, iterations a spin, blocks a program a read.
SPIN, STREAM = "spin", "stream"
LADDERS = {
    SLEEP: [250 * 2**i for i in range(11)],
    SPIN: [2**i for i in range(17)],
    STREAM: [2**i for i in range(8)],
}
#: `--cold-code`: the rounds it times each kind in, the launches of a kind's
#: leaf it times at most, and the ns alone under which a unit is a view or a
#: no-op, no kernel of its own.
COLD_ROUNDS, COLD_LAUNCHES, KERNEL_NS = 3, 16, 300
#: `--cold-code`'s small kernels: in place over the same 4 MiB, each its own
#: code, as many kinds as fill the instruction cache, at fp32 and then bf16.
SMALL = (
    "exp_",
    "log_",
    "sin_",
    "cos_",
    "tan_",
    "tanh_",
    "sigmoid_",
    "sqrt_",
    "abs_",
    "neg_",
    "floor_",
    "ceil_",
    "round_",
    "trunc_",
    "frac_",
    "erf_",
    "erfc_",
    "expm1_",
    "log1p_",
    "log2_",
    "log10_",
    "reciprocal_",
    "rsqrt_",
    "square_",
    "sinh_",
    "cosh_",
    "atan_",
    "asinh_",
    "exp2_",
    "digamma_",
    "lgamma_",
    "erfinv_",
    "asin_",
    "acos_",
    "acosh_",
    "atanh_",
    "sgn_",
    "sinc_",
    "i0_",
    "logit_",
)
#: By phase, how `--in-sequence` times a target's pass (`Stub.in_sequence`):
#: the units of a chunk, each timed after the chunk before it at most, since
#: a pass of all its units before each one is some 3,000 graphs of up to
#: 3,000 units a round; its rounds; each graph's warmup and timed replays. A
#: prefill's graphs run up to seconds a pass at 32k tokens.
SEQUENCED = {
    "decode": (64, SEQUENCE_ROUNDS, WARMUPS, REPEATS),
    "prefill": (16, 3, 1, 4),
}
#: The variable `--plan` sets for its measuring processes past its first round
#: when some step's decode rows are ragged: there a uniform decode point the KV
#: pool cannot hold refuses, as a ragged one does, unless every leaf it times is
#: a collective. A cut point's rows hold a mean its context does not name.
RAGGED = "COMPASS_OPS_RAGGED"
#: The variable naming the reach table `--reach` gives, empty without one: the
#: run's keys and its measuring processes read it (`_reach_table`).
REACH = "COMPASS_OPS_REACH"
#: The variable `--plan` sets for its measuring processes: the most KV blocks a
#: rank of its records ran on (`_ran_on`), the pool the runner allocates in
#: place of the one ATOM sizes on this device (`_runner`). A kernel may pick its
#: variant by the pool's size: aiter's V4.1 FP8 attention widens its offsets
#: past 4 GiB of a plane (`WHOLE`).
POOL = "COMPASS_OPS_POOL"


def main(argv: list[str]) -> None:
    from atom.model_engine.arg_utils import EngineArgs
    from compass.cost.node import hip_visible, kfd_pid
    from compass.engines.atom.bench import ranks
    from compass.engines.atom.bench.measure import atom_config
    from compass.engines.atom.capture.forward import decode, prefill
    from compass.engines.atom.drive.gpu import quiet
    from compass.engines.atom.drive.identity import identity
    from compass.engines.atom.run.step_grid import keyed

    cut = argv.index("--") if "--" in argv else len(argv)
    if "--coverage" in argv[:cut]:
        return print(json.dumps(_coverage_main(argv[:cut], argv[cut + 1 :]), indent=1))
    args = _parser().parse_args(argv[:cut])
    if any(len(s) not in (2, 3) for s in args.prefill):
        raise ValueError("--prefill takes T B, or T B G")
    shapes = [decode(w) for w in args.width] + [prefill(*s) for s in args.prefill]
    if not shapes and not args.plan:
        raise ValueError("name a shape: --width or --prefill, or --plan")
    if shapes and args.plan:
        raise ValueError("--plan places every point; name no --width or --prefill")
    if args.drafter and args.plan:
        raise ValueError("--drafter times a named shape's drafter graphs; name one")
    if args.context is None and any(s.phase == "decode" for s in shapes):
        raise ValueError("a decode shape needs --context, each row's tokens")
    sequenced = args.in_sequence or args.region_units or args.cold_code
    sequenced = sequenced or args.fork_join
    if sequenced and (len(args.gpu) > 1 or args.drafter and args.prefill):
        raise ValueError(
            "--in-sequence, --region-units and --cold-code time passes on one "
            "GPU, a drafter's at decode widths: name one --gpu, and with "
            "--drafter no --prefill"
        )
    if args.one_queue and not (args.in_sequence or args.region_units):
        raise ValueError(
            "--one-queue times a pass's streams on one hardware queue: name "
            "--in-sequence or --region-units"
        )
    engine = EngineArgs.add_cli_args(FlexibleArgumentParser(prog=f"{PROG} --"))
    engine = engine.parse_args(argv[cut + 1 :])
    world = engine.tensor_parallel_size * engine.data_parallel_size
    # DP attention makes each TP rank a DP rank, and one GPU can run one alone
    alone = engine.enable_dp_attention and len(args.gpu) == 1
    if world != len(args.gpu) and not alone:
        raise ValueError(
            f"--gpu names {len(args.gpu)} GPUs and ATOM's arguments resolve "
            f"{world} ranks; the op bench runs one on each, or one DP-attention "
            "rank on one GPU"
        )
    os.environ["HIP_VISIBLE_DEVICES"] = hip_visible(args.gpu)
    kfd_pid()  # before atom_config opens a GPU, so quiet leaves this process out
    config = atom_config(argv[cut + 1 :])
    ranks.layout(config)
    if config.compilation_config.level:
        raise ValueError(
            f"--level {config.compilation_config.level} compiles the model, whose "
            "forward the bench never runs; measure at --level 0"
        )
    _eager(config)
    store = ArtifactStore(args.store)
    todo = [
        (s, args.context, leaves_at(store, config, s, drafter=args.drafter))
        for s in shapes
    ]
    # by shape, the graph of the decode pass, the target's or the drafter's,
    # whose leaves alone it times, and its part
    part = "draft" if args.drafter else "target"
    timed = {
        "in_sequence": args.in_sequence,
        "region_units": args.region_units,
        "cold_code": args.cold_code,
        "fork_join": args.fork_join,
    }
    passes = {
        str(s): graph(store, config, s, None, True, args.drafter)
        | {"part": part}
        | timed
        for s in shapes
        if sequenced
    }
    if passes:
        todo = [
            (s, c, {k: f[k] for k in leaves(passes[str(s)]["region"])})
            for s, c, f in todo
        ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "engine.json").write_text(json.dumps(keyed(config)))
    command = [*PROG.split(), *argv]
    named = {REACH: str(Path(args.reach).resolve()) if args.reach else ""}
    with quiet(args.gpu, out), patch.dict(os.environ, named):
        reach = _reach_table()
        run = identity(out / "engine.json", config.model, command, args.gpu)
        (out / "run.json").write_text(json.dumps(run))
        key, held = keys(config, run), []
        if args.plan:
            command, atom_args = " ".join(command), argv[cut + 1 :]
            return plan(store, key, config, run, args, command, out, atom_args)
        for shape, context, found in todo:
            for sig, (op, _) in list(found.items()):
                drawn = at_reach(reach, shape, op)
                at = key(shape, context, sig, exchange(op) is not None, drawn)
                if store.directory_for(at).exists() and not passes:
                    del found[sig]
                    held.append(_stored(store, at, shape))
        print(f"{len(held)} points already in the store", flush=True)
        todo = [point for point in todo if point[2]]
        with _hardware_queues(args.one_queue):
            if passes:  # its leaves' copies stay in the process that times it
                llc = args.llc_mib << 20
                results = _child(measure, config, todo, llc, 0, passes)
            else:
                results = _measured(config, todo, args.llc_mib << 20, len(args.gpu))
    publish(store, key, config, run, " ".join(command), results, out, held)
    refused = [
        f"{r['op']} at {r['shape']}: {r['refused']}" for r in results if "refused" in r
    ]
    print(f"{len(results) - len(refused)} of {len(results)} points measured")
    if refused:
        raise ValueError(f"{len(refused)} points refused:\n" + "\n".join(refused))


def _hardware_queues(one: bool):
    """With `one`, ``GPU_MAX_HW_QUEUES=1`` for the measuring processes started
    in it; else nothing."""
    return patch.dict(os.environ, {"GPU_MAX_HW_QUEUES": "1"} if one else {})


def _one_queue() -> dict:
    """``queues`` 1 where this process runs on one hardware queue
    (`--one-queue`); else none, so a point on four is as it was."""
    return {"queues": 1} if os.environ.get("GPU_MAX_HW_QUEUES") == "1" else {}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--width", type=int, action="append", default=[], help="a decode width"
    )
    p.add_argument(
        "--prefill",
        type=int,
        nargs="+",
        action="append",
        default=[],
        metavar="T B [G]",
        help="a prefill of T tokens over B sequences, its DP group's MoE "
        "gathering G rows when given",
    )
    p.add_argument(
        "--context",
        type=int,
        help="each decode row's tokens, or the tokens cached before each prefill row",
    )
    p.add_argument(
        "--plan",
        action="append",
        default=[],
        metavar="RECORD",
        help="a record directory whose steps the planned points cover",
    )
    p.add_argument(
        "--drafter",
        action="store_true",
        help="each shape's drafter graphs alone",
    )
    p.add_argument(
        "--in-sequence",
        action="store_true",
        help="each width's decode pass also timed in graph order: the "
        "target's, or with --drafter the drafter's",
    )
    p.add_argument(
        "--region-units",
        action="store_true",
        help="each two-stream region of each shape's pass with the unit after "
        "its join, timed after the units before it in the pass",
    )
    p.add_argument(
        "--cold-code",
        action="store_true",
        help="each kind of each shape's pass outside its two-stream regions "
        "timed with its code out of L2 against held there",
    )
    p.add_argument(
        "--fork-join",
        action="store_true",
        help="SPIKE #5980: each shape's pass replayed whole less the pass with "
        "each two-stream region's longer branch on one stream, over its regions; "
        "printed only",
    )
    p.add_argument(
        "--one-queue",
        action="store_true",
        help="the measuring process under GPU_MAX_HW_QUEUES=1: every stream on "
        "the launch stream's hardware queue",
    )
    p.add_argument(
        "--reach",
        metavar="FILE",
        help="a reach table, at whose live reach an expert-parallel decode "
        "point of the routed experts draws its expert ids",
    )
    p.add_argument(
        "--llc-mib",
        type=int,
        required=True,
        help="the device's last-level cache in MiB: 256 on MI300X, MI308X and "
        "MI355X (AMD Infinity Cache, CDNA 3 and CDNA 4 white papers); 512 on "
        "MI455, an upper bound confirmed cold at four times it (#2154's card "
        "runs 7 and 8)",
    )
    add_gpu_flag(p)
    p.add_argument("--store", required=True, help="the artifact store's root")
    p.add_argument(
        "--out",
        required=True,
        help="where run.json and ops.jsonl go; with --plan, each round's "
        "ops.jsonl goes in round<n> and every point held in plan.jsonl",
    )
    return p


def graph(store, config, shape, arch=None, output=True, draft=False) -> dict:
    """The `op_graph` `trace ops` published for `config` at `shape` on `arch`,
    this GPU's when it is None, as JSON: of a step that produces output, or
    one that does not (`output`), of its target or of its drafter's part
    (`draft`, as `forward.structure` keys it). A prefill that produces none
    runs its target's leaves less the LM head and the sampler, so the
    target's points at output cover both. A graph traced under this ATOM
    source and torch answers (`capture.graph_key`), else one whose files read
    here as in its trace (`capture.lookup_by_files`), loaded as a run loads it
    (`run.load_graph`): one whose row states another torch, ATOM source or
    model refuses, naming the axis. A miss where the store
    holds the shape under another engine config or torch, or of a file that
    reads otherwise, refuses naming what differs. A
    two-batch-overlap micro-batch's `shape` reads its own graph, and a shape
    stating its real MoE rows the graph of all of them."""
    from compass.cost.artifacts import ArtifactRefusal, Rule
    from compass.engines.atom.capture.forward import missed, structure
    from compass.engines.atom.run import graph_readings, load_graph, traced_source
    from compass.pricing.op.capture import graph_key, lookup_by_files

    shape = shape._replace(real=None)
    at = structure(
        config,
        shape.phase,
        device=arch,
        output=output,
        draft=draft,
        micro_batch=shape.micro_batch,
    )
    key = graph_key(at, str(shape), traced_source())
    if not store.directory_for(key).exists():
        key = lookup_by_files(store, at, str(shape), traced_source()) or key
    if not store.directory_for(key).exists() and (why := missed(store, key)):
        part = " that produces no output" * (not output)
        part += " as a two-batch-overlap micro-batch" * shape.micro_batch
        part += " for its drafter" * bool(draft) + "'s draft-KV pass" * (draft == KV)
        raise ArtifactRefusal(
            Rule.RESOLUTION,
            f"no op_graph holds {shape}{part} under this engine config, ATOM "
            f"source and torch{why}",
            "compass trace ops captures one under this process's environment",
        )
    entry = load_graph(store, key, graph_readings(config.model))
    return json.loads(entry.read_member("graph", RANK, "json"))


def leaves_at(
    store, config, shape, arch=None, own=(), drafter=False
) -> dict[str, tuple[dict, list]]:
    """Each leaf (`leaves`) of `shape`'s `graph` and, under a speculative
    drafter, of each graph of the drafter's (`DRAFTED`) the store holds there,
    the capture having kept no other; one of a drafter's graphs alone is
    marked ``drafted``. With `own`, `shape` is a drafter's own shape past its
    step's (`parts`), where a capture keeps a decode's drafter's graph alone:
    the leaves of the drafter's graphs there at each `(output, draft)`
    (`graph`'s) `own` holds, as its steps read them. With `drafter`, only the
    leaves some graph of the drafter's holds, each as the whole shape has it.
    A two-batch-overlap micro-batch's are its target's alone: its drafter
    runs past both, at the whole step. A drafter's graph the store holds that
    refuses here (`graph`) refuses."""
    from compass.cost.artifacts import ArtifactRefusal, Rule

    if own:
        found, target = {}, set()
        for output, draft in sorted(own, key=str):
            region = graph(store, config, shape, arch, output, draft)["region"]
            leaves(region, None, found)
    else:
        found = leaves(graph(store, config, shape, arch)["region"])
        target, held = set(found), set()
        spec = getattr(config, "speculative_config", None)
        for output, draft in DRAFTED if spec and not shape.micro_batch else ():
            try:
                region = graph(store, config, shape, arch, output, draft)["region"]
            except ArtifactRefusal as refused:
                if refused.rule is not Rule.RESOLUTION:
                    raise
                continue
            held |= leaves(region).keys()
            leaves(region, None, found)
        if drafter:
            found = {sig: leaf for sig, leaf in found.items() if sig in held}
    for sig, (op, _) in found.items():
        if sig not in target:
            op["drafted"] = True
    return found


def leaves(region: dict, env=None, found=None) -> dict[str, tuple[dict, list]]:
    """Each leaf of a graph's JSON region by `signature`: one of its ops, its
    times in the step under ``occurrences``, and its instances in run order,
    each the key or path every reference slot binds; one that takes a
    DeepSeek-V4.1 window ring (`RING`) with, under ``rings``, every ring the
    instances of `found`'s leaves take, which the capture's one pool placed
    (`_captured`); and a scorer's or a top-k's on a logits plane
    (`_plane_rows`) with, under ``alike``, each leaf of `found` alike but in
    its rows (`_with_rows`), `(rows, occurrences)` the widest first, which
    `Stub._bands` reads for the capture's bands of one call."""
    top, env, found = env is None, env or {}, {} if found is None else found
    if "op" in region:
        bound = {}
        for slot, value in _values(region["args"]):
            if _ref(value):
                ref = ir.ContextRef(next(iter(value.values())))
                bound[slot] = ref.bind(**{n: env[n] for n in ref.index_names}).key
        leaf = region | {"occurrences": 0}
        op, instances = found.setdefault(signature(region), (leaf, []))
        op["occurrences"] += 1
        instances += [bound] if bound not in instances else []
        if rings := _rings(region):  # every instance's: a leaf holds layers'
            op["rings"] = op.get("rings", frozenset()) | frozenset(rings)
    elif "repeat" in region:
        for i in range(region["count"]):
            index = {region["index"]: region["start"] + region["step"] * i}
            leaves(region["repeat"], {**env, **index}, found)
    else:
        for item in region.get("seq", region.get("par", ())):
            leaves(item, env, found)
    if top:  # before any caller cuts `found` to the leaves it measures
        rings = frozenset(r for op, _ in found.values() for r in op.get("rings", ()))
        kinds = defaultdict(list)  # each plane's leaves, by their signature less rows
        for s, (op, _) in found.items():
            op |= {"rings": rings} if _rings(op) else {}
            if (rows := _plane_rows(op)) is not None:
                kind = json.dumps(_with_rows(json.loads(s), None), sort_keys=True)
                kinds[kind].append((rows, op))
        for kind in kinds.values():
            alike = sorted(((n, o["occurrences"]) for n, o in kind), reverse=True)
            for _, op in kind:
                op["alike"] = alike
    return found


def _plane_rows(op) -> int | None:
    """The rows of `op`'s logits plane, a scorer's or a top-k's (`BANDED`);
    None for any other leaf, or one whose rows are packed in one flat run."""
    plane = op["args"].get(PAGE_WIDE.get(op["op"], ("", ""))[1])
    if op["op"] not in BANDED or not isinstance(plane, dict):
        return None
    if len(plane["shape"]) != 2 or not plane["stride"][0]:  # packed rows
        return None
    return plane["shape"][0]


def _rings(op) -> list[tuple]:
    """The states of the DeepSeek-V4.1 window rings (`RING`) `op` takes."""
    return [
        tuple(map(tuple, v["state"]))
        for v in op["args"].values()
        if isinstance(v, dict) and v.get("object") == RING
    ]


def measure(config, todo, llc: int, rank: int = 0, passes=None) -> list[dict]:
    """Each point's record, shape by shape: its timing, or why it refused; at
    `rank` of `config`'s layout, over every rank's points (`ranks.union`);
    each also appended to the `JOURNAL` file as it is finished, when one is
    named, suffixed `.<rank>` over several ranks. With `passes`, by shape, the
    graph of a decode pass and, under ``part``, whose it is, the target's or
    its drafter's: after each shape's points, its pass's in-sequence point
    (`_passed`), region-units point (`_region_point`) and cold-code point
    (`_cold_coded`), as ``in_sequence``, ``region_units`` and ``cold_code``
    name them."""
    from compass.engines.atom.bench import ranks
    from compass.engines.atom.bench.replay import ReplayRule

    runner, journal = _runner(config, rank), os.environ.get(JOURNAL)
    try:
        group = ranks.cpu_group()
        if journal and group is not None:
            journal += f".{torch.distributed.get_rank()}"
        stub, rule, got = Stub(runner, llc, journal), ReplayRule(runner.config), []
        todo = ranks.union(todo, group)
        with torch.inference_mode():
            for shape, context, found in todo:
                stub.sequenced = Counter()  # each leaf's launches in the pass
                held = passes and passes[str(shape)]
                units = held and _sequence(held["region"], stub.sequenced)
                points = stub.point(rule, shape, context, found)
                got += points
                if units and held.get("fork_join"):
                    timed = _kept(units, _alone(stub, points))
                    kernels = {r["leaf"]: r.get("kernels") or [] for r in points}
                    joined = stub.fork_join(timed, _alone(stub, points), kernels)
                    joined = {"shape": str(shape)} | joined
                    print("FORK_JOIN", json.dumps(joined), flush=True)
                # each before `_passed`, whose pass frees the leaves' calls
                if units and held["cold_code"]:
                    coded = _cold_coded(stub, shape, context, units, points, held)
                    got += _journal(journal, [coded])
                if units and held["region_units"]:
                    timed = _region_point(stub, shape, context, units, points, held)
                    got += _journal(journal, [timed])
                if units and held["in_sequence"]:
                    passed = _passed(stub, shape, context, units, points, held["part"])
                    got += _journal(journal, [passed])
                stub.kept = {}  # the leaves' calls, past the pass's points
        return got
    finally:
        runner.exit()


def _sequence(region, seen=None, flat=False) -> list:
    """`region`'s units in run order: a leaf's launch ``(signature, j)``, its
    `j`-th in the region, or a `Par` as its branches, each its launches in
    turn (`flat`: a `Par` inside one, as its branches' launches in turn);
    `seen` counts each leaf's launches."""
    seen = Counter() if seen is None else seen
    if "op" in region:
        sig = signature(region)
        seen[sig] += 1
        return [(sig, seen[sig] - 1)]
    if "repeat" in region:
        body = region["repeat"]
        return [u for _ in range(region["count"]) for u in _sequence(body, seen, flat)]
    if "seq" in region:
        return [u for item in region["seq"] for u in _sequence(item, seen, flat)]
    branches = [_sequence(b, seen, True) for b in region["par"]]
    return [u for b in branches for u in b] if flat else [branches]


def _passed(stub, shape, context, units, points, part) -> dict:
    """The in-sequence point of `part`'s decode pass of `units` (`_sequence`),
    the target's or its drafter's, at `shape` and `context`, whose leaves'
    `points` `stub` timed last: the units less each launch of a leaf that
    refused, timed in sequence (`Stub.in_sequence`), the target's by chunk
    (`SEQUENCED`), by kind (`_kinds`), keyed by the digest of `units`."""
    alone = _alone(stub, points)
    timed = _kept(units, alone)
    plan = SEQUENCED[shape.phase] if part == "target" else None
    rounds, whole = stub.in_sequence(timed, plan)
    digest = hashlib.sha256(json.dumps(units).encode()).hexdigest()
    leaf = {"op": IN_SEQUENCE, "pass": f"sha256:{digest}"}
    leaf |= ({"part": part} if part == "target" else {}) | _one_queue()
    return {
        "shape": str(shape),
        "context": context,
        "op": IN_SEQUENCE,
        "leaf": json.dumps(leaf),
        "part": part,
        **_one_queue(),
        "units": len(timed),
        "pass_ns": whole,
        # each unit's kind, a `Par` as none, its ns alone and each round's in
        # sequence: what follows a join, and the pass's head and tail
        "sequence": [
            [alone[u[0]][0] if isinstance(u, tuple) else None]
            + [alone[u[0]][1] if isinstance(u, tuple) else None]
            + [r[i] for r in rounds]
            for i, u in enumerate(timed)
        ],
        "kinds": _kinds(timed, alone, rounds),
        "regions": _kinds(timed, alone, rounds, regions=True),
        "protocol": PROTOCOL,
    }


def _alone(stub, points) -> dict[str, tuple[str, float]]:
    """By leaf of `points` whose calls `stub` kept, its op and ns alone; none
    of a leaf that refused."""
    return {
        r["leaf"]: (r["op"], r["cold_ns"])
        for r in points
        if "cold_ns" in r and r["leaf"] in stub.kept
    }


def _kept(units, alone) -> list:
    """`units` less each launch of a leaf with no time `alone`, a `Par` less
    its branches' such launches, and a `Par` none of whose launches is left."""
    timed = []
    for unit in units:
        if isinstance(unit, tuple):
            timed += [unit] if unit[0] in alone else []
        elif branches := [
            b for b in ([x for x in b if x[0] in alone] for b in unit) if b
        ]:
            timed.append(branches)
    return timed


def _region_point(stub, shape, context, units, points, held) -> dict:
    """The region-units point of `held`'s pass of `units` (`_sequence`) at
    `shape` and `context`, whose leaves' `points` `stub` timed last: each
    `Par` with the unit after it, timed after the `BEFORE` units before it in
    the pass (`Stub.region_units`), keyed by the digest of `units` and its
    part."""
    alone = _alone(stub, points)
    digest = hashlib.sha256(json.dumps(units).encode()).hexdigest()
    leaf = {"op": REGION_UNITS, "pass": f"sha256:{digest}", "part": held["part"]}
    return {
        "shape": str(shape),
        "context": context,
        "op": REGION_UNITS,
        "leaf": json.dumps(leaf | _one_queue()),
        "part": held["part"],
        **_one_queue(),
        "region_units": stub.region_units(_kept(units, alone), alone),
        "protocol": PROTOCOL,
    }


def _cold_coded(stub, shape, context, units, points, held) -> dict:
    """The cold-code point of `held`'s pass of `units` (`_sequence`) at
    `shape` and `context`, whose leaves' `points` `stub` timed last: by kind
    of its kernels outside its two-stream regions and past the first after
    each join (`_cold_sites`), the leaf of the kind it launches most, the
    kind's launches in the pass, that leaf's ns alone and each round's ns a
    launch with its code out of L2 against held there (`Stub.cold_code`),
    keyed by the digest of `units` and its part."""
    alone = _alone(stub, points)
    timed = _kept(units, alone)
    digest = hashlib.sha256(json.dumps(units).encode()).hexdigest()
    leaf = {"op": COLD_CODE, "pass": f"sha256:{digest}", "part": held["part"]}
    kinds = {}
    for kind, (sig, at, launches) in _cold_sites(timed, alone).items():
        kinds[kind] = {
            "leaf": sig,
            "launches": launches,
            "alone_ns": alone[sig][1],
            "far_ns": stub.cold_code([timed[i] for i in at[:COLD_LAUNCHES]]),
        }
    return {
        "shape": str(shape),
        "context": context,
        "op": COLD_CODE,
        "leaf": json.dumps(leaf),
        "part": held["part"],
        "kinds": kinds,
        "protocol": PROTOCOL,
    }


def _cold_sites(timed, alone) -> dict[str, tuple[str, list[int], int]]:
    """By kind of `timed`'s kernels (a unit of at least `KERNEL_NS` alone)
    outside its two-stream regions and past the first after each join: the
    leaf of that kind launched most, the indices of its launches, and the
    kind's launches."""
    kernels = [
        i
        for i, u in enumerate(timed)
        if isinstance(u, tuple) and alone[u[0]][1] >= KERNEL_NS
    ]
    joined = {
        next((k for k in kernels if k > i), None)
        for i, u in enumerate(timed)
        if isinstance(u, list)
    }
    by_kind: dict[str, dict[str, list[int]]] = {}
    for i in kernels:
        if i not in joined:
            sig = timed[i][0]
            by_kind.setdefault(alone[sig][0], {}).setdefault(sig, []).append(i)
    return {
        kind: (*max(by.items(), key=lambda kv: len(kv[1])), sum(map(len, by.values())))
        for kind, by in by_kind.items()
    }


def _cold_arms(launches) -> dict[str, list]:
    """`Stub.cold_code`'s four arms of `launches`: each launch behind the
    kernel over 64 MiB (-1) and 32 different small kernels (``far1``) or one
    small kernel 32 times (``far0``), and each arm without the launches
    (``far1b``, ``far0b``)."""
    many, one, over = list(range(32)), [0] * 32, [-1]
    n = len(launches)
    return {
        "far1": [u for x in launches for u in [*over, *many, x]],
        "far1b": [*over, *many] * n,
        "far0": [u for x in launches for u in [*over, *one, x]],
        "far0b": [*over, *one] * n,
    }


def _far(ns: dict[str, list[float]], n: int) -> list[float]:
    """Each round's ns a launch of `Stub.cold_code`'s arms `ns` (`_cold_arms`),
    `n` launches: ([M C A] - [M C]) - ([M C0 A] - [M C0]), C many codes, C0
    one."""
    return [
        (a - b - c + d) / n
        for a, b, c, d in zip(
            ns["far1"], ns["far1b"], ns["far0"], ns["far0b"], strict=True
        )
    ]


def _small_kernels(device):
    """run(n): the n-th of `SMALL`'s kernels, fp32 then bf16, in place over the
    same 4 MiB; run(-1): one kernel over 64 MiB, which turns L2 over and not the
    cache behind it. Each runs once here, eager."""
    f32 = torch.full((1 << 20,), 0.5, device=device)
    bf16 = torch.full((1 << 21,), 0.5, dtype=torch.bfloat16, device=device)
    over = torch.zeros(1 << 24, dtype=torch.int32, device=device)

    def run(n):
        if n < 0:
            over.add_(1)
        else:
            getattr(bf16 if n >= len(SMALL) else f32, SMALL[n % len(SMALL)])()

    for n in range(-1, 32):
        run(n)
    return run


def _region_rows(timed, alone, total) -> list[list]:
    """Each `Par` of `timed` (`_kept`'s units) in run order with the unit
    after it, the one its join holds up: that unit's kind, or None where the
    `Par` ends the pass or another follows it, the ns alone of the `Par`'s
    longest branch and of that unit, and each of `REGION_ROUNDS` rounds' ns of
    the two: `total` (a list of units' ns in sequence) of the `BEFORE` units
    before the `Par` and the two, less `total` of those units."""
    got = []
    for i, unit in enumerate(timed):
        if isinstance(unit, tuple):
            continue
        after = timed[i + 1] if i + 1 < len(timed) else None
        after = after if isinstance(after, tuple) else None
        before = timed[max(0, i - BEFORE) : i]
        own = [unit, after] if after else [unit]
        branch = max(unit, key=lambda b: sum(alone[s][1] for s, _ in b))
        got.append(
            [
                alone[after[0]][0] if after else None,
                sum(alone[s][1] for s, _ in branch),
                alone[after[0]][1] if after else 0.0,
                *(total(before + own) - total(before) for _ in range(REGION_ROUNDS)),
            ]
        )
    return got


def _chunks(units, chunk=None) -> list[tuple[list, list]]:
    """`units` in chunks of `chunk`, or one of them all, each with the units
    run before it when it is timed in sequence: the chunk before it."""
    step = chunk or len(units) or 1
    return [
        (units[max(start - step, 0) : start], units[start : start + step])
        for start in range(0, len(units), step)
    ]


def _kinds(units, alone, rounds, regions=False) -> dict[str, dict]:
    """By the term the op-level backend prices each kind of `units` under,
    ``op.<kind>``, its ns a pass alone, by `alone` (each leaf's kind and ns),
    and each round's in sequence, of `rounds`' (each unit's ns): a `Par`'s
    split over its longest branch alone, pro rata to each launch's time alone,
    and none of a unit of no time alone; with `regions`, of its `Par`s alone."""
    got: dict[str, dict] = {}
    for i, unit in enumerate(units):
        if regions and isinstance(unit, tuple):
            continue
        branch = [unit]
        if not isinstance(unit, tuple):
            branch = max(unit, key=lambda b: sum(alone[s][1] for s, _ in b))
        whole = sum(alone[s][1] for s, _ in branch)
        for s, _ in branch:
            kind, ns = alone[s]
            at = got.setdefault(
                f"op.{kind}", {"alone_ns": 0.0, "sequence_ns": [0.0] * len(rounds)}
            )
            at["alone_ns"] += ns
            for r, each in enumerate(rounds):
                at["sequence_ns"][r] += each[i] * ns / whole if whole else 0.0
    return got


def _runner(config, rank: int):
    """ATOM's runner at TP `rank` of `config`'s DP rank, its parameters built on
    the meta device and no warmup run, its KV pool allocated at the blocks
    `POOL` names, refused past the room ATOM sizes, else at the fewest
    blocks a rank has room for, sized by ATOM with the parameters' bytes held
    on the device and then freed for the weights each leaf builds, and with
    the MORI exchange ATOM's loader builds before it, MORI's heap with it, in
    its `mori` (`_prepare_finalize`) where its MoE exchanges through MORI, and
    the runtime of aiter's comm-fused MoE in its `comm_fused` (`_comm_fused`),
    but for one DP rank run alone (`_unbuilt_comm_fused`);
    the runner attributes the allocation set are in its `kv_held`, and by path each
    tensor it bound on a metadata builder (`BUILDERS`, `_bound`) but a view the
    builder cut from one of the runner's (`_cut_from`); and, when
    the runner defers its output, one sampled-id handoff to the host on ATOM's
    copy stream, as ATOM's postprocess makes one after every forward. One DP rank
    of several run alone is built as ATOM's simulated DP attention builds it:
    DP 1, its experts cut as across the ranks."""
    from torch.distributed import TCPStore

    from atom.model_engine.model_runner import ModelRunner
    from atom.model_engine.model_setup import build_model
    from atom.model_loader.weight_utils import params_on_meta
    from compass.engines.atom.bench.ranks import agreed, cpu_group

    class MetaRunner(ModelRunner):
        def _build_and_load_model(self, config, model_class, device):
            with params_on_meta():
                return build_model(config, model_class, device)

        def _maybe_warmup(self):
            pass

        def _kv_pool_memory(self):
            # The pool is this process's own: a measurement moves no KV, so
            # no connector is built to take it over (#3482), as before it.
            from atom.model_engine.kv_block_pool import make_pool_memory

            if self._kv_pool_memory_provider is None:
                self._kv_pool_memory_provider = make_pool_memory(self.config, self.rank)
            return self._kv_pool_memory_provider

    pc, store = config.parallel_config, None
    if not pc._managed_distributed_store:  # one rank: the store is its own
        if pc.data_parallel_size > 1:
            # ponytail: ATOM's top-k buffers then hold one rank's batched
            # tokens, not the rows the layout gathers: a leaf past them refuses
            config = copy.deepcopy(config)
            config.dp_logical_size = pc.data_parallel_size
            pc = config.parallel_config
            pc.data_parallel_size = pc.data_parallel_size_local = 1
        store = TCPStore(
            pc.data_parallel_master_ip,
            pc.data_parallel_base_port,
            is_master=True,
            wait_for_workers=False,
        )
        pc.data_parallel_base_port, pc._managed_distributed_store = store.port, True
    alone = getattr(config, "dp_logical_size", 0)
    with _unbuilt_comm_fused(config) if alone else contextlib.nullcontext():
        runner = MetaRunner(rank, config)
    runner.store = store
    nbytes = sum(p.nbytes for p in runner.model.parameters())
    held = torch.empty(nbytes, dtype=torch.uint8, device=runner.device)
    # as ATOM's loader, before the pool is sized: built at the first MORI
    # leaf instead, the heap took room the pool left the leaves' weights
    modules = dict(runner.model.named_modules())
    runner.mori = _prepare_finalize(modules, mori_only=True)
    # one rank alone has no group to build it on, and `Stub` refuses its leaf
    runner.comm_fused = None if alone else _comm_fused(modules)
    # ATOM's count, which sizes the per-request state either pool takes
    blocks = runner.get_num_blocks()["num_kvcache_blocks"]
    del held
    _release()  # the pool takes the room the hold had
    pool = int(os.environ.get(POOL) or blocks)
    if pool > blocks:  # the leaves' weights would find no room beside it
        raise ValueError(
            f"the plan's records ran on {pool} KV blocks a rank, and this "
            f"device's budget holds {blocks}: raise --gpu-memory-utilization"
        )
    config.num_kvcache_blocks = agreed(pool, cpu_group())
    before = dict(vars(runner))
    builders = {n: b for n in BUILDERS if (b := getattr(runner, n, None)) is not None}
    old = {id(v) for b in [runner, *builders.values()] for v in [b, *vars(b).values()]}
    runner.allocate_kv_cache(config.num_kvcache_blocks)
    # what the allocation bound on the runner: `trace ops` reads a tensor
    # made there as KV
    runner.kv_held = {k: v for k, v in vars(runner).items() if before.get(k) is not v}
    old |= set(map(id, runner.kv_held.values()))
    own = _held(runner, None).values()
    for name, builder in builders.items():
        for key, value in vars(builder).items():
            bound = _bound(f"{name}.{key}", value, old, runner.device)
            runner.kv_held |= {n: t for n, t in bound.items() if not _cut_from(t, own)}
    # with no handoff made, a Qwen3.8-27B GDN decode leaf read 5% under a
    # runner that had made one
    ids, done = runner.tokenID_processor, torch.cuda.Event()
    if ids.is_deferred_out:
        done.record()
        zero = torch.zeros(1, dtype=torch.int32, device=runner.device)
        ids.send_to_cpu_async(zero, ids.token_ids_cpu, done)
        ids.recv_async_output(ids.token_ids_cpu)
    return runner


def _prepare_finalize(modules: dict, mori_only: bool = False):
    """What ATOM's loader (`init_prepare_finalize`) builds for the exchange of
    the first MoE layer in `modules`: the layer's name, what it built and the
    dtype the layer's rows enter in; building MORI's exchange builds MORI's
    heap. None where `modules` hold no MoE layer (a model holding one has
    imported ATOM's MoE module), or, with `mori_only`, where that layer's
    exchange is not MORI's."""
    base = getattr(sys.modules.get("atom.model_ops.moe"), "FusedMoEMethodBase", ())
    name, layer = next(
        (
            (name, m)
            for name, m in modules.items()
            if isinstance(getattr(m, "quant_method", None), base)
        ),
        (None, None),
    )
    if layer is None or (mori_only and not layer.quant_method.moe.use_mori_kernels):
        return None
    method = layer.quant_method
    made = base._maybe_make_prepare_finalize(
        method.moe,
        method.get_fused_moe_quant_config(layer),
        method.routed_rows_wire,
    )
    return name, made, method.moe.in_dtype


def _comm_fused(modules: dict):
    """The runtime ATOM's loader (`init_prepare_finalize`) builds for aiter's
    comm-fused MoE on the first layer in `modules` that takes it, the runners
    every such layer shares with it, their peer memory among them; None where
    no layer takes it."""
    layer = next(
        (m for m in modules.values() if getattr(m, "_comm_fused_moe", None)), None
    )
    if layer is None:
        return None
    layer._comm_fused_moe.initialize(layer)
    return layer._comm_fused_moe.runtime


def _unbuilt_comm_fused(config):
    """A context in which ATOM's runner for one DP rank alone loads its
    drafter's weights with no runtime built for aiter's comm-fused MoE: ATOM's
    loader builds one there (`init_prepare_finalize`), on a group of the
    layout's ranks, which a rank alone holds none of, and refuses a group of
    one. Each layer keeps the backend the layout gives it, with no runtime, as
    the target's layers do, whose parameters on the meta device load nothing."""
    if not getattr(config, "speculative_config", None):
        return contextlib.nullcontext()
    from atom.model_ops.fused_moe.comm_fused_moe import CommFusedMoeBackend

    return patch.object(CommFusedMoeBackend, "initialize", lambda self, layer: None)


class Stub:
    """The leaves of a point timed beside ATOM's runner, on the forward context
    and live metadata ATOM prepared for each placement of its batch. `alone`
    is the layout's ranks when the runner runs one of them by itself, and then
    a collective leaf refuses."""

    def __init__(self, runner, llc: int, journal=None) -> None:
        from atom.model_engine.kv_block import STATE_SLOT_CLASS
        from compass.engines.atom.bench.replay import state_slots_per_request

        self.runner, self.llc, self.journal = runner, llc, journal
        # read before each cold replay, so no call reads what the last left
        # in the cache: under twice the cache, 256 copies alone leave a leaf warm
        self.flush = None
        self.alone = getattr(runner.config, "dp_logical_size", 0)
        self.slots = runner.pool_plan.entries.get(STATE_SLOT_CLASS, 0)
        self.per_row = state_slots_per_request(runner.config)
        self.built, self.leaves, self.placed = {}, {}, []
        # by placement, leaf and slot, what a leaf's later occurrences take
        # where ATOM passes them a buffer of their own (`QUERIED`)
        self.later = {}
        # by leaf, the cache and pass step whose indptrs it reads (`_prepare`)
        self.fills = {}
        # by leaf, the placements its copies read (`point`): `_prepare` clones
        # none of its views past them
        self.reads = {}
        self.cold_copies, self.clones, self.kv, self.state = {}, {}, {}, {}
        self.sizes = {}  # by leaf, its bytes a call (`_plan`)
        # `once`: by leaf, the bytes of a buffer every copy launches
        self.written, self.unplanned, self.once = {}, {}, {}
        # by leaf, its launches in a drafter decode pass timed in sequence
        # (`measure`), and the leaf's call and a copy for each (`_time`)
        self.sequenced, self.kept = Counter(), {}
        # the pass's capture stream and its side stream (`in_sequence`)
        self.streams = None
        # `--cold-code`'s small kernels (`_small_kernels`), built at their first use
        self.small = None
        self.modules = dict(runner.model.named_modules())
        self.contexts = runner.config.compilation_config.static_forward_context
        drafter = getattr(runner, "drafter", None)
        self.moe = _moe(runner.model)
        self.draft_moe = _moe(drafter.model) if drafter else []
        # the expert masks the model's and its drafter's MoE layers hold under
        # expert parallelism, which ATOM built for this rank (`_mask`)
        self.masks = [
            m.expert_mask
            for model in [runner.model, *([drafter.model] if drafter else [])]
            for m in model.modules()
            if torch.is_tensor(getattr(m, EXPERT_MASK, None))
        ]
        # ATOM's top-k weights and ids buffers when its MoE layers fuse shared
        # experts into top-k (`init_aiter_topK_meta_data`), live metadata a
        # leaf may read: past top-k, the shared experts' ids, under EP one
        # more, and the fake expert's on rows another rank owns
        topk = sys.modules.get("atom.model_ops.topK")
        meta = getattr(topk, "aiter_topK_meta_data", None)
        self.topk = dict(
            zip(
                ("topk_weights", "topk_ids"),
                meta if meta and (self.moe or self.draft_moe) else (),
            )
        )
        self.shared = self.topk.get("topk_ids")
        # a point's real MoE rows, its ranks and the rows its MoE runs (`point`)
        self.loads, self.real = [], None
        # the reach table `REACH` names, the point's leaves drawn at it and
        # what the leaf timed last drew there (`_route`)
        self.reach_table, self.pooled, self.drawn = (
            _reach(runner, self.moe),
            set(),
            None,
        )
        # what ATOM builds for MORI's exchange: the runner's, built before
        # its pool was sized (`_runner`), else once a MORI leaf asks (`_mori`)
        self.mori = getattr(runner, "mori", None)
        # and for aiter's comm-fused MoE, when the runner's layers take it
        self.comm_fused = getattr(runner, "comm_fused", None)
        # DeepSeek-V4.1's compress ratios by the rows a page holds at each
        builder = getattr(runner, "attn_metadata_builder", None)
        geometry = getattr(builder, "geometry", None)
        self.known = self.pages = {
            ("rows_per_page", geometry.rows_per_page(r)): r
            for r in getattr(geometry, "layer_ratios", ())
            if r and hasattr(geometry, "rows_per_page")
        }
        # on its FP4 plane, by the index blocks a page holds (a scorer's plan's
        # `pages_per_block`) and the rows its block table's columns hold (the
        # plane a whole context's top-k ranks)
        if getattr(geometry, "index_fp4", False):
            cols = getattr(builder, "block_table_cols", 0)
            self.pages |= {
                key: r
                for r in geometry.layer_ratios
                if r
                for key in (
                    ("pages_per_block", geometry.index_blocks_per_page(r)),
                    ("plane_width", cols * geometry.rows_per_page(r)),
                )
            }
        # and the rows a request's window ring holds at a layer, and a row's bytes
        self.ring = getattr(geometry, "ring_slots", 0)
        self.row = getattr(geometry, "window_row_bytes", 0)
        # V4.1's FP8 index plane, whose prefill logits are as wide as the
        # step's KV blocks (`PAGE_WIDE`); the FP4 plane packs them over the
        # whole block table, which no context widens
        self.paged = bool(self.pages) and not getattr(geometry, "index_fp4", False)
        # its index layer that picks its successors' candidate blocks
        spec = {m: getattr(m, "spec", None) for m in self.modules.values()}
        picks = [m for m, s in spec.items() if getattr(s, "produces_candidates", 0)]
        self.picker = next((m for m in picks if hasattr(m, "topk_blocks")), None)
        # its first attention layer at each ratio, whose lists its index build
        # writes (`_lists`), each pass's window reach and, by leaf, the pass
        # and ratio its lists were built for (`_prepare`)
        specs = {s for s in spec.values() if hasattr(s, "index_group_start")}
        self.specs = {s.ratio: s for s in sorted(specs, key=lambda s: -s.layer_id)}
        self.reach, self.selections = {}, {}
        # a DeepSeek-V4 CSA layer: its forward writes the top-k section of the
        # CSA index buffer, and `_prepare` runs none
        self.csa = next(
            (
                m
                for m in self.modules.values()
                if getattr(m, "indexer", None) is not None
                and hasattr(m, "_fill_csa_paged_compress")
            ),
            None,
        )
        # the buffers ATOM passes a slot by name, DeepSeek-V4's shared ones
        # beside its CSA layer alone
        self.names = V4_METADATA | BATCH_IDS
        self.names |= V4_CSA_SHARED if self.csa is not None else {}

    def _prepare(self, batch) -> None:
        """`batch` prepared by ATOM's runner as its forward prepares one, no
        forward run, and a snapshot of the forward context it built and the
        live metadata each leaf names, beside the KV `point` found for it."""
        from atom.utils.forward_context import get_forward_context
        from compass.engines.atom.bench.replay import seat_states

        seat_states(getattr(self.runner, "attn_metadata_builder", None), batch)
        self.runner._gate_staging_reuse()
        with _uncommitted():
            input_ids = self.runner.prepare_model(batch)[0]
        self.runner._mark_staging_h2d_enqueued()
        fc, live = get_forward_context(), {"input_ids": input_ids, **self.topk}
        if self.csa is not None:
            self._top_k(fc, len(input_ids))
        for name, buffer in self.runner.forward_vars.items():
            live[name] = getattr(buffer, "gpu", buffer)
        for owner in (fc.attn_metadata, fc.context):
            live |= {k: v for k, v in vars(owner).items() if torch.is_tensor(v)}
        device, md = self.runner.device, fc.attn_metadata
        live = {
            k: v
            for k, v in live.items()
            if torch.is_tensor(v) and v.device.type == device.type
        }
        # DeepSeek-V4.1's scorer workspace and decoder plan, and each pass's
        # step first, so a tie takes its own, its real rows' count the context's
        scorer = getattr(getattr(md, "cache", None), "workspace", None)
        plan = getattr(getattr(md, "step", None), "decoder", None)
        workspace = _bound("workspace", scorer, set(), device)
        # V4.1's score workspace, as tall as the batched tokens and as wide as
        # `max_model_len`, taken live as ATOM passes every pass the one: a
        # pass writes what it reads of it first (`unit_tiles`, its scorers),
        # and the tables a placement wrote are bound apart and cloned (`_index`)
        kept = {t.untyped_storage().data_ptr() for t in workspace.values() if t.numel()}
        live |= workspace
        live |= _bound("plan", plan, set(), device)
        passes, running = _passes(fc), getattr(fc.context, "running_tokens", None)
        if running in passes or len(passes) < (1 if plan is None else 3):
            rows = sorted(k for k in passes if k is not None)
            raise PassRows(f"its passes run {rows} rows and its forward {running}")
        lives = {
            rows: _bound("step", step, set(), device)
            | _staging(getattr(md, "cache", None), step)
            | live
            | ({} if count is None else {"scheduled_tokens_gpu": count})
            for rows, (step, count) in passes.items()
        }
        # each V4.1 pass's index builds (`_lists`) and, by the rows it runs,
        # the step's own its width, its window reach: the ring rows its index
        # build lists each request below its window split, from its floor
        # (`_window_split`), none on a replay's tail
        self.lists, self.reach, self.selections = {}, {}, {}
        for rows, (step, _) in passes.items():
            if hasattr(step, "request_floors"):
                split = np.maximum(step.request_positions, step.request_cached_until)
                self.reach[rows or step.running_tokens] = split - step.request_floors
        # DeepSeek-V4's persistent HCA decode workspace, one per device: a slot
        # of `HCA_DECODE` named as one of its fields is a view of that field
        hca = sys.modules.get("atom.model_ops.v4_kernels.hca_persist")
        work = getattr(hca, "_workspaces", {}).get(self.runner.device.index)
        work = work._asdict() if work is not None else {}
        # a decode split plan, `(splits, split_indptr)`: only a slot
        # `V4_METADATA` names takes it, so `_meta`'s rules never offer it
        named = lives[None] | {
            f"{k}.1": v[1]
            for k, v in vars(fc.attn_metadata).items()
            if k.startswith("split_plan_") and v
        }
        if rows := getattr(batch, "total_seqs_num_prefill", 0):
            cached = batch.num_cached_tokens[:rows]
            named["num_cached_tokens"] = torch.tensor(
                cached, dtype=torch.int32, device=device
            )
            if (lens := named.get("context_lens")) is not None:
                named["context_lens.long"] = lens.long()
        # a drafter's pass of rows of its own counts its real rows at the entry
        # of ATOM's `batch_info` stating them, as the drafter publishes its shape
        info = self.runner.forward_vars.get("batch_info")
        counts = {} if info is None else {n: i for i, n in enumerate(info.np.tolist())}
        tokens = getattr(self.runner, "tokenID_processor", None)
        zeros = getattr(tokens, "zero_spec_counts", None)
        drafter = {} if zeros is None else {"zero_spec_counts": zeros}
        meta = dict(self.kv)
        untold = len(set(self.pages.values())) > 1  # V4.1 compressing at several
        for sig, (op, _) in self.leaves.items():
            if op["op"] in DECLINED:  # binds nothing (`_timed_leaf`)
                continue
            writes, rows = _writes(op["op"]), _pass_rows(op)
            read = len(self.placed) < self.reads.get(sig, len(self.placed) + 1)
            # a band's rows past its first (`_band_op`), but its plane: ATOM
            # scores each band at the front of its workspace
            first = op.get("band", (0,))[0]
            plane = PAGE_WIDE.get(op["op"], ("", ""))[1]
            at = None if rows == running else rows
            live = lives.get(at, lives[None])
            if drafted := op.get("drafted", False):
                live = live | drafter
                if at not in lives and rows in counts:
                    i = counts[rows]
                    live = live | {"scheduled_tokens_gpu": info.gpu[i : i + 1]}
            for path, spec in _specs(op["args"]):
                bound = meta.get((sig, path), ("",))[0]
                if op["op"] != _SCAN and bound.startswith(_CACHE.format(ratio="")):
                    # read as the leaf's pass fills it (`point`); the cache's,
                    # which every pass shares (`rows_of`), holds what the last
                    # scan this process timed wrote, or nothing
                    cache = getattr(md, "cache", None)
                    if hasattr(cache, "indptrs"):
                        self.fills[sig] = cache, passes.get(at, passes[None])[0]
                    else:
                        meta[sig, path] = f"no pass here fills {path} {bound}", None
                index = bool(self.pages) and _written(op, path)
                index = None if index == "tiles" and not self.paged else index
                if spec.get("device") == "cpu":  # `_copy` builds it on the host
                    continue
                if (op["op"], path) in (UVA_IDS, UVA_OUT):  # `_copy` builds them
                    continue
                act = self.specs and spec["role"] == "activation"
                listed = LISTS.get((op["op"], path)) if act else None
                window = self.specs and (op["op"], path) in WINDOWS
                block = self.specs and drafted and BLOCK.get((op["op"], path))
                replayed = act and not block and REPLAYED.get((op["op"], path))
                stages = act and (op["op"], path) == STAGE_LAYERS
                built = listed is not None or window or block or replayed or stages
                if spec["role"] == "metadata" or index or built:
                    token = (op["op"], path) in TOKEN_IDS
                    pool = {"input_ids": input_ids} if token else live
                    what, field = "metadata", path.split(".")[0]
                    if op["op"] == HCA_DECODE and field in work:
                        pool, what = {field: work[field]}, "HCA workspace"
                    ratio = _ratio(op, path, self.known)
                    key = op["op"], _keyed(op["args"], path)
                    wanted = self.names.get(key)
                    if "kv_indptr_extend" in named:  # a V4 prefill's step
                        wanted = wanted or V4_SHARED.get(key) or V4_PREFILL.get(key)
                    if wanted:
                        what = wanted.format(
                            ratio=ratio,
                            kind=V4_KINDS.get(ratio),
                            dest=_DESTS.get(ratio),
                        )
                        pool = {what: named[what]} if what in named else {}
                    elif drafted and (want := DRAFTER_NAMES.get(key)) in live:
                        pool = {want: live[want]}
                    elif v41 := _named(op, path, spec, live, self.known):
                        pool = v41
                    try:
                        rope = (op["op"], path, ratio) == (_ROPE, "positions", None)
                        if rope and untold and op["args"]["input"]["shape"][-2] == 1:
                            raise ValueError(  # a key's, over one head
                                "its graph states no compress ratio, and this point "
                                "cannot tell which ratio's compress plan holds its "
                                f"{spec['shape'][-1]} rows: trace its shape again"
                            )
                        top_k = op["op"] in (_TOPK, _MULTI, _PICK, _ROUTED)
                        top_k = top_k and not index
                        bound = V41_NAMES.get(key) == "step.visible.{ratio}"
                        if top_k and ratio is None and untold and bound:
                            raise ValueError(  # a row bound ATOM stages, its ratio's
                                "its graph states no compress ratio, and this point "
                                "cannot tell which ratio's scorer writes its "
                                f"{op['args']['stride0']}-wide logits: trace its "
                                "shape again"
                            )
                        if index:  # as the forward's first reader writes it
                            step = passes.get(at, passes[None])[0]
                            pool = self._index(md.cache, step, index, ratio)
                        if listed is not None:  # as its index build writes it
                            step = passes.get(at, passes[None])[0]
                            pool = self._lists(md.cache, step, ratio, listed, live)
                            self.selections[sig] = md.cache, step, ratio, plan
                        if window:  # as the drafter's window read builds it
                            pool = self._windows(md.cache, live, op)
                        if block:  # as the drafter builds it for its block
                            pool = self._block(md.cache, fc.context, block)
                        if replayed:  # as a replayed prefill gathers them
                            pool = _replayed(plan, fc.context, replayed)
                        if stages:  # as `window_target` gives them its pass
                            step = passes.get(at, passes[None])[0]
                            pool = self._stage_layers(md.cache, step)
                        if not pool:
                            raise ValueError(f"ATOM passes {path} {what}: not live")
                        skip = 0 if path == plane else first
                        name, view = _meta(spec, path, pool, what, skip)
                        if what in V4_LISTS or listed is not None:
                            view = pool[name]  # whole, as ATOM passes it
                        # leaves share a view's clone: DeepSeek-V4's decode
                        # leaves view 2.7 GB of it at a placement. What an
                        # operator writes is cloned apart, or a leaf timed
                        # after it reads what it wrote (a `copy_` bound by
                        # shape); its leaves share that clone, as ATOM's
                        # layers share the HCA decode workspace
                        clones = self.clones
                        if field in writes:
                            clones = self.written.setdefault(op["op"], {})
                        if view.untyped_storage().data_ptr() in kept and not index:
                            meta[sig, path] = name, view
                        elif read:
                            meta[sig, path] = name, _deep(view, {}, clones)
                        later = QUERIED.get(key)  # live where a decoder plan is
                        if (
                            read
                            and later in live
                            and op["occurrences"] > 1
                            and at == plan.tail_rows.numel()
                        ):
                            name, view = _meta(spec, path, {later: live[later]})
                            here = len(self.placed), sig, path
                            self.later[here] = name, _deep(view, {}, clones)
                    except ValueError as error:  # the leaf refuses, not the step
                        meta[sig, path] = str(error), None
        # one clone across placements of what none changed: a leaf may cache
        # what it prepares on the host by its identity (linear attention's
        # chunk indices), and a graph over placements replays all of it
        # but the score workspace, as each pass's step holds it, taken as it is
        memo: dict = {
            id(t): t
            for step, _ in (passes.values() if kept else ())
            for t in _bound("step", step, set(), device).values()
            if t.untyped_storage().data_ptr() in kept
        }
        snap = copy.copy(fc)
        snap.attn_metadata = _deep(fc.attn_metadata, memo, self.clones)
        snap.context = _deep(fc.context, memo, self.clones)
        self.placed.append((snap, meta))

    def _top_k(self, fc, tokens) -> None:
        """The CSA top-k section of the placement's index buffer written as
        ATOM's forward writes it, from top-k ids over the compressed rows each
        of its `tokens` sees: every row when it sees no more than top-k, else
        one drawn from each of top-k equal runs of them, seeded by `SEED` and
        the placement."""
        # ponytail: spread over the rows, ascending; the indexer picks where
        # its scores fall, which no placement has
        positions, k = fc.context.positions[:tokens], self.csa.indexer.index_topk
        seen = (positions.long() + 1) // self.csa.compress_ratio
        run = torch.arange(k, device=positions.device)
        lo, hi = run * seen[:, None] // k, (run + 1) * seen[:, None] // k
        seed = torch.Generator(positions.device)
        seed.manual_seed(SEED * CALLS + len(self.placed))
        draw = torch.rand(lo.shape, generator=seed, device=positions.device)
        ids = torch.where(seen[:, None] > k, lo + (draw * (hi - lo)).long(), run)
        self.csa._fill_csa_paged_compress(
            fc.attn_metadata, ids.int(), fc.context.positions, tokens
        )

    def _index(self, cache, step, kind, ratio) -> dict[str, torch.Tensor]:
        """DeepSeek-V4.1's index table `kind` (`_written`) for the pass `step`,
        by name, as its forward writes it: the tile table at `ratio`, into the
        scorer workspace's (`unit_tiles`); or, off the blocks each row keeps of
        the candidate pick (`_candidates`), those, a candidate list's tile
        table or row bounds (`candidate_blocks`), or each row's visible blocks,
        the pick's top-k's row bounds (`_block_maxima`'s `ends`); the scorer
        workspace's row starts (`starts`) or packed block maxima (`maxima`);
        or where the pick's packed rows start (`score_layout`)."""
        from atom.model_ops.attentions.deepseek_v41.score_planner import score_layout

        if kind == "tiles":  # rewritten: another pass may have written it since
            step.tiles.pop(ratio, None)
            return {f"workspace._tiles.{ratio}": cache.unit_tiles(step, ratio)}
        if kind == "starts":  # each row a sequence of its own
            rows = len(step.batch_ids)
            return {"workspace._row_starts": cache.workspace.row_starts(rows)}
        if kind == "maxima":
            return {"workspace._maxima": cache.workspace.packed_maxima()}
        if self.picker is None:
            raise ValueError("no layer of the model picks candidate blocks")
        spec, block = self.picker.spec, self.picker.block_size
        if kind in ("offsets", "block_offsets"):
            if (layout := score_layout(step, spec.ratio)) is None:
                raise ValueError(f"the step packs no rows at ratio {spec.ratio}")
            return {f"step.planned.{kind}.{spec.ratio}": getattr(layout, kind)}
        ends = (step.visible[spec.ratio] + block - 1) // block
        if kind == "ends":
            return {f"step.visible.{spec.ratio}.blocks": ends}
        if spec.layer_id not in step.candidates:
            step.candidates[spec.layer_id] = _candidates(ends, self.picker.topk_blocks)
        bound = cache.candidate_blocks(step, spec.layer_id, spec.ratio)
        return {f"step.candidate_blocks.{spec.layer_id}.{kind}": getattr(bound, kind)}

    def _lists(self, cache, step, ratio, i, live) -> dict[str, torch.Tensor]:
        """Item `i` of DeepSeek-V4.1's index build (`LISTS`) for the pass
        `step`, by name, as its first attention layer at `ratio` builds it on
        the pass's own copy of `step`, a replay's queries' build: its indptrs
        filled once, into the cache's buffers its pointer tables name, off its
        scorer's selection, where none wrote one spread over each row's visible
        rows (`_candidates`); a pointer table taken as an activation, the
        queries', at their rows."""
        spec = self.specs.get(ratio)
        if spec is None:
            raise ValueError(f"no attention layer of the model runs ratio {ratio}")
        own = self.lists.get(id(step))
        if own is None:
            own = self.lists[id(step)] = dataclasses.replace(
                step,
                indptrs={},
                indptr_buffers=None,
                group_indices={},
                selected=dict(step.selected),
            )
        if ratio and spec.topk_owner not in own.selected:
            top = cache.geometry.batch_topk(ratio)
            own.selected[spec.topk_owner] = _candidates(step.visible[ratio], top)[None]
        built = cache.attention_indices(spec, own)[i]
        if i % 2:  # as `QueryRows.indices` gathers it
            if (rows := live.get("plan.query_ptrs")) is None:
                raise ValueError("a pointer table gathered at no replay's queries")
            built = built[rows.long()]
        return {f"attention_indices.{ratio}.{i}": built}

    def _windows(self, cache, live, op) -> dict[str, torch.Tensor]:
        """What DeepSeek-V4.1's FP8 window read (`WINDOWS`) takes, by name, as
        `PagedAttentionCache.read_windows` passes it (`_decode_windows`): the
        drafter's stage layers and the step's first state slots, as many as
        `op`'s, its gather not launched."""
        from atom.model_ops.attentions.deepseek_v41 import cache as v41

        model = getattr(getattr(self.runner, "drafter", None), "model", None)
        slots = live.get("state_slot_out")
        if not hasattr(model, "_context_layer_ids") or slots is None:
            raise ValueError("no DSpark drafter here reads its window rings")
        layers = model._context_layer_ids(slots.device)
        rows = op["args"]["slots"]["shape"][0]
        got = {}

        def gather(sources, ptrs, layer_ids, layers, slots, *_):
            got.update({"read_windows.layers": layers, "read_windows.slots": slots})

        with patch.object(v41, "gather_windows", gather):
            cache._decode_windows(layers.long()[:, None, None], slots[:rows])
        return got

    def _stage_layers(self, cache, step) -> dict[str, torch.Tensor]:
        """Each DSpark drafter stage's layer among DeepSeek-V4.1's `cache`'s
        ring pointers, by name, as `PagedAttentionCache.window_target` gives
        them for `step` to the drafter's draft-KV tail (`STAGE_LAYERS`)."""
        model = getattr(getattr(self.runner, "drafter", None), "model", None)
        if not hasattr(model, "context_layers"):
            raise ValueError("no DSpark drafter here writes its window rings")
        layers = [attention.spec.layer_id for attention in model.context_layers]
        target = cache.window_target(layers, step)
        if target is None:
            raise ValueError("no FP8 ring here holds every stage's window")
        return {"window_target.layers": target[1]}

    def _block(self, cache, context, item) -> dict[str, torch.Tensor]:
        """`item` of what DeepSeek-V4.1's DSpark drafter builds for its block
        (`BLOCK`), by name, at the step's padded rows, as `propose` and
        `block_backbone` build it at the runner's zero rejections: each row's
        last its anchor (`Drafter.prepare_inputs`), at the step's position
        there, and the block's positions and indices for those anchors
        (`draft_step_indices`), which allocates its own and writes nothing
        else."""
        from atom.model_ops.deepseek_v41.dspark import draft_step_indices

        drafter = getattr(self.runner, "drafter", None)
        model = getattr(drafter, "model", None)
        if not hasattr(model, "_context_layer_ids"):
            raise ValueError("no DSpark drafter here builds its block")
        rows = drafter.prepare_inputs(context.running_bs)
        anchors = context.positions[rows]
        positions, indices, _ = draft_step_indices(
            anchors,
            cache.geometry.ring_slots,
            model.window_size,
            drafter.draft_tokens_per_seq,
        )
        built = {"rows": rows, "anchors": anchors}
        built |= {"positions": positions, "indices": indices}
        return {f"draft_step.{item}": built[item]}

    def _selected(self, sig) -> int | None:
        """The pool rows the selection on leaf `sig`'s lists (`_lists`) names
        for its pass, worked out on the host off the pass's requests
        (`_spread`), a replay's queries each tail request's last row
        (`lay_out_tail`); None where the leaf took no lists or no selection."""
        cache, step, ratio, plan = self.selections.get(sig, (None, None, 0, None))
        if not ratio:
            return None
        spans = [(s.position, s.length) for s in step.requests]
        if plan is not None and step.batch_ids is plan.query_ids:
            spans = [(p + n - 1, 1) for p, n in spans]
        return _spread(tuple(spans), ratio, cache.geometry.batch_topk(ratio))

    def point(self, rule, shape, context, found) -> list[dict]:
        """Each leaf of `found` timed at `shape` on `point_rows`, or every leaf
        refused when `rule` refuses the batch."""
        from atom.utils.forward_context import _forward_kv_cache_context

        def refuse(why):
            return _journal(
                self.journal,
                [
                    {"shape": str(shape), "context": context}
                    | {"op": json.loads(sig)["op"], "leaf": sig, "refused": why}
                    for sig in found
                ],
            )

        pool = self.runner.config.num_kvcache_blocks
        uncut = os.environ.get(RAGGED) and not all(
            exchange(o) for o, _ in found.values()
        )
        drafts = getattr(rule, "drafts", 0)  # a rule of no drafter states none
        batch, self.real = shape, None
        if shape.real is not None:  # its MoE rows past the real ones are pad rows
            dp = self.alone or self.runner.config.parallel_config.data_parallel_size
            moe = shape.gathered or dp * shape.tokens * (drafts + 1)
            self.real = shape.real, dp, moe
            if dp == 1:  # one rank's batch holds its real rows, padded to the
                # rung: as few rows as hold them, each verifying its drafts
                batch = shape._replace(tokens=-(-shape.real // (drafts + 1)))
        rows = point_rows(batch, context, pool, rule.block_size, bool(uncut), drafts)
        if rows is None:
            return refuse(f"its rows need more than the pool's {pool} KV blocks")
        bands = {}  # by leaf, ATOM's calls on its plane its record holds
        if shape.phase != "decode" and self.paged:
            wide = [-(-max(r[i] for r in rows) // rule.block_size) for i in (0, 1)]
            wider = {s: (_widened(op, wide), at) for s, (op, at) in found.items()}
            bands, found = self._bands(found, wider), wider
        found = {s: (_own_rows(_summed(op, rows)), at) for s, (op, at) in found.items()}
        timed = {}  # each leaf, a banded one once a call it holds (`_band_op`)
        for s, (op, at) in found.items():
            if s not in bands:
                timed[s] = op, at
            for a, b, n in bands.get(s, ()):
                timed[s, a, b] = _band_op(op, a, b, n), at
        view = {"rows": rows, "produces_output": True}
        blocks = sum(-(-row[1] // rule.block_size) for row in rows)
        kv = _forward_kv_cache_context.kv_cache_data
        held = _held(self.runner, kv)
        self.state = _state(self.runner, held)
        # V4.1's ratios also by the width of the logits each scorer writes, but
        # a candidate list's, whose width a widened plane can take
        self.known = self.pages | {
            ("stride0", op["args"]["out_logits"]["shape"][1]): ratio
            for op, _ in found.values()
            if (ratio := op.get("stated", {}).get("compress_ratio")) is not None
            and "out_logits" in op["args"]
            and (op["args"].get("context_lens") or {}).get("role") != "activation"
        }
        # and by the rows each compress plan holds, as many as its keys' RoPE's,
        # for a key RoPE captured before it stated its ratio, where the point
        # holds every ratio's compressor: rows that no one ratio's plan here
        # holds tell none, and `_prepare` refuses that key
        ratios = defaultdict(set)
        for op, _ in found.values():
            if op["op"] == _FUSED:
                ratios[op["args"]["plan_gpu"]["shape"][0]].add(op["args"]["ratio"])
        if set().union(*ratios.values()) >= set(self.pages.values()):
            self.known |= {
                ("compressed", n): r.pop() for n, r in ratios.items() if len(r) == 1
            }
        # and its last layer's, whose tables a replay's queries take their
        # pointers from (`QueryRows.indices`)
        model = self.runner.model
        if (last := getattr(model, "last_layer", None)) is not None:
            self.known |= {("queries", None): model.topology[last].ratio}
        bind = {
            (s, path): (spec, _named(op, path, spec, held, self.known) or held)
            for s, (op, _) in timed.items()
            for path, spec in _specs(op["args"])
            # a host one, as V4.1's staged cursors' host side, `_copy` builds
            if spec["role"] == "kv" and spec.get("device") != "cpu"
        }
        self.kv = {
            (s, path): _kv(spec, path, live, whole=(timed[s][0]["op"], path) in WHOLE)
            for (s, path), (spec, live) in bind.items()
        }
        # a view of a pool holding the state arena past its pages, of fewer rows
        # than the widest of it its leaf takes, is a window ring, as `_plan` reads one
        span = {k: _whole(v["shape"], v["stride"]) for k, (v, _) in bind.items()}
        named = {k: (k[0], self.kv[k][0]) for k in bind}
        for k, (spec, live) in bind.items():
            pooled = self.state.get(named[k][1])
            if pooled and span[k] < max(span[j] for j in bind if named[j] == named[k]):
                self.kv[k] = _kv(spec, k[1], live, ring=True)
        taken = len(rows) * self.per_row  # the batch's state slots
        room = [pool // blocks]
        room += [t.k_cache.shape[0] // taken for t in kv.values() if _stateful(t)]
        self.context, self.unplanned, self.once = _split(context)[0], {}, {}
        self.pooled = {
            s for s, (op, _) in found.items() if at_reach(self.reach_table, shape, op)
        }
        tokens = sum(row[0] for row in rows)  # a drafter's rows verify its drafts
        self.leaves, self.placed, self.clones = timed, [], {}
        self.written, self.later, self.fills, self.reads = {}, {}, {}, {}
        plans, p, need = None, 0, 1
        ladder = contextlib.nullcontext
        if shape.width or shape.phase == "decode" and batch.tokens < shape.seqs:
            # a step that pads past its rows is prepared padded, as the
            # capture's runner pads it: to its W, where a prefill's LM head
            # and its drafter's later passes run, or, a drafter's own decode
            # shape, to its B, where a block drafter's passes run, as one
            # rank's real rows are to their rung
            width = np.array([shape.width or shape.seqs], dtype=np.int32)
            ladder = functools.partial(
                patch.object, self.runner, "capture_sizes_np", width
            )
        # its leaves planned once the first placement's passes tell their reach
        while p < max(min(need, *room), 1):
            slot = p * taken
            if self.slots >= taken:  # past the state slots, take them again
                slot %= self.slots - self.slots % taken
            try:
                batch = rule.batch(view, p * blocks, slot)
            except ValueError as error:  # the rule refuses, before any preparation
                return refuse(f"ValueError: {error}")
            try:
                with ladder():
                    self._prepare(batch)
            except PassRows as error:  # no leaf's rows tell which pass it runs
                return refuse(f"ValueError: {error}: a leaf's rows name no pass")
            except Exception as error:
                error.add_note(f"measuring {shape} at context {context}")
                raise
            if plans is None:
                decode = shape.phase == "decode"
                plans = {
                    s: self._plan(op, i, kv, blocks, len(rows), tokens, s, decode)
                    for s, (op, i) in timed.items()
                }
                need = max(n for _, _, n, _ in plans.values())
                # the placements `_copy` takes a leaf's copies from
                for s, (_, instances) in timed.items():
                    self.reads[s] = -(-self._copies(s, plans[s][0]) // len(instances))
            p += 1
        self.sizes = {s: size for s, (_, size, *_) in plans.items()}
        self.cold_copies = {s: self._cold(size) for s, size in self.sizes.items()}
        got = []
        for sig, (op, inst) in found.items():
            # the graph's operator, and the one timed in its place if another
            leaf = json.loads(sig)["op"]
            record = {"shape": str(shape), "context": context, "op": leaf}
            record |= {"leaf": sig, "rows": rows}
            record |= {"timed": op["op"]} if op["op"] != leaf else {}
            record |= {"exchange": ex} if (ex := exchange(op)) else {}
            record |= {"reach": self.reach_table.digest} if sig in self.pooled else {}
            # its text leaves a micro-batch's mark out, which `_densify` reads back
            record |= {"micro_batch": True} if shape.micro_batch else {}
            if sig in bands:  # one record of the calls it holds
                record |= _merged(
                    [
                        {"rows": [a, b]}
                        | self._timed_leaf(shape, (sig, a, b), plans[sig, a, b], taken)
                        for a, b, _ in bands[sig]
                    ]
                )
            else:
                record |= self._timed_leaf(shape, sig, plans[sig], taken)
            record |= {"instances": len(inst), "placements": len(self.placed)}
            got += _journal(self.journal, [record])
        self.placed = []
        return got

    def cold_code(self, launches) -> list[float]:
        """Each of `COLD_ROUNDS` rounds' ns a launch of `launches` (each a leaf's
        launch, on the copy the pass runs it on, at least four, cycled) with its
        code out of L2 against held there (`_far`): each arm of `_cold_arms` a
        graph replayed as a point is (`_replay`) behind one kernel that holds
        its start, the arms in turn, backwards every other round."""
        from atom.utils import forward_context

        if self.streams is None:
            self.streams = torch.cuda.Stream(), torch.cuda.Stream()
        capture = self.streams[0]
        if self.small is None:
            self.small = _small_kernels(self.runner.device)
        anchor = torch.zeros(1, device=self.runner.device)
        while len(launches) < 4:
            launches = launches + launches

        def run(unit=None):
            if unit is None:
                anchor.zero_()
            elif isinstance(unit, int):
                self.small(unit)
            else:
                fn, calls = self.kept[unit[0]]
                kwargs, forward_context._forward_context = calls[unit[1] % len(calls)]
                fn(**kwargs)

        snap = next(iter(self.kept.values()))[1][0][1]
        arms = _cold_arms(launches)

        def total(units) -> float:
            calls = [({"unit": u}, snap) for u in [None, *units]]
            times = _replay(run, calls, self.flush, capture)
            return statistics.median(times) * len(calls)

        try:
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                for unit in launches:
                    run(unit)
            torch.cuda.synchronize()
            ns = {k: [] for k in arms}
            for r in range(COLD_ROUNDS):
                for k in sorted(arms, reverse=bool(r % 2)):
                    ns[k].append(total(arms[k]))
            return _far(ns, len(launches))
        finally:
            forward_context._forward_context = forward_context.ForwardContext()

    def fork_join(self, timed, alone, kernels=None, rounds=FORK_JOIN_ROUNDS) -> dict:
        """SPIKE #5980: the pass of `timed` (`_kept`'s units) replayed whole,
        each `Par` on two streams, less its one-stream twin, where each `Par`
        is its longer branch's launches by their ns `alone`, over the pass's
        `Par`s, in each of `rounds` rounds, the graphs in turn; with each
        region's branches' ns alone. SPIKE #6487: also the pass with each
        region's branches but its longer one a sleep of that branch's ns alone,
        less the same twin (``slept``); ``COMPASS_FORK_JOIN_ROUNDS`` sets the
        rounds. SPIKE #6614: with `kernels` (each leaf's kernels a call), also
        the pass with those branches' kernels each replaced by one stand-in as
        long as it alone (its leaf's ns alone over its kernels): a sleep
        (``sleepn``), compute only (``spin``) or memory only (``stream``,
        `side_kernels`), each kind's sizes read off a ladder of its own timed
        lengths (`LADDERS`); each region's shorter branches, real and stood
        in, timed alone in a graph as the pass is; and each graph's nodes as
        the leaves' kernels count them."""
        from atom.utils import forward_context

        rounds = int(os.environ.get("COMPASS_FORK_JOIN_ROUNDS", rounds))
        if self.streams is None:
            self.streams = torch.cuda.Stream(), torch.cuda.Stream()
        capture, side = self.streams
        anchor = torch.zeros(1, device=self.runner.device)
        stand = None
        if kernels is not None:
            from compass.engines.atom.bench.side_kernels import SideKernels

            stand = SideKernels(self.runner.device, self.flush.view(torch.int32))

        def ns(branch):
            return sum(alone[u[0]][1] for u in branch)

        def count(unit):  # the graph nodes a unit captures: its leaf's kernels
            if unit[0] in (SLEEP, SPIN, STREAM):
                return 1
            k = len(kernels.get(unit[0], ())) if kernels is not None else 1
            return k or int(alone[unit[0]][1] > 0)

        def run(unit=None):
            if unit is None:
                anchor.zero_()
            elif isinstance(unit, tuple) and unit[0] == SLEEP:
                torch.cuda._sleep(unit[1])
            elif isinstance(unit, tuple) and unit[0] == SPIN:
                stand.spin(unit[1])
            elif isinstance(unit, tuple) and unit[0] == STREAM:
                stand.stream(unit[1], unit[2])
            elif isinstance(unit, tuple):
                fn, calls = self.kept[unit[0]]
                kwargs, forward_context._forward_context = calls[unit[1] % len(calls)]
                fn(**kwargs)
            else:
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                for i, branch in enumerate(unit):
                    with torch.cuda.stream(side if i else main):
                        for launch in branch:
                            run(launch)
                main.wait_stream(side)

        snap = next(iter(self.kept.values()))[1][0][1]
        pars = [u for u in timed if not isinstance(u, tuple)]
        twin = [
            v for u in timed for v in ([u] if isinstance(u, tuple) else max(u, key=ns))
        ]

        def total(units) -> float:
            calls = [({"unit": u}, snap) for u in [None, *units]]
            times = _replay(run, calls, self.flush, capture)
            return statistics.median(times) * len(calls)

        def nodes(units) -> int:
            return 1 + sum(
                count(u) if isinstance(u, tuple) else sum(nodes(b) - 1 for b in u)
                for u in units
            )

        try:
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                for unit in timed:
                    run(unit)
            torch.cuda.synchronize()
            cal = [({"unit": (SLEEP, SLEEP_CAL)}, snap)]
            rate = SLEEP_CAL / statistics.median(_replay(run, cal, self.flush, capture))

            def slept(u):  # each branch but the longest, a sleep as long alone
                longest = max(u, key=ns)
                return [
                    b if b is longest else [(SLEEP, round(ns(b) * rate))] for b in u
                ]

            sleeps = [u if isinstance(u, tuple) else slept(u) for u in timed]
            graphs = {
                "forked": timed,
                "twin": twin,
                "slept": sleeps,
                # SPIKE #6614: the same pass with each region's branches in turn
                # on the launch stream (one stream, nothing forked or joined)
                "inline": [
                    v
                    for u in timed
                    for v in (
                        [u] if isinstance(u, tuple) else [x for b in u for x in b]
                    )
                ],
            }
            extra = {}
            # SPIKE #6614: COMPASS_FORK_JOIN_STAND_INS names the stand-in kinds
            # to build (default all; empty: none)
            kinds = os.environ.get("COMPASS_FORK_JOIN_STAND_INS", "sleepn,spin,stream")
            kinds = {k for k in kinds.split(",") if k}
            if stand is not None and kinds:
                extra = self._stand_ins(run, snap, capture, pars, ns, count, stand)
                for kind, make in extra.pop("make").items():
                    if kind not in kinds:
                        continue
                    graphs[kind] = [
                        u if isinstance(u, tuple) else make(u, max(u, key=ns))
                        for u in timed
                    ]
                    # once eager, so each stand-in's kernel compiles outside a capture
                    with torch.cuda.stream(capture):
                        for unit in graphs[kind]:
                            run(unit)
                torch.cuda.synchronize()
            got = {k: [] for k in graphs}
            order = list(graphs)
            for r in range(rounds):
                for which in order[r % len(order) :] + order[: r % len(order)]:
                    got[which].append(total(graphs[which]))
            n = len(pars)
            # each kind's first region's shorter branches, in turn on one stream
            longest, base = max(pars[0], key=ns), total([])
            side_alone = {}
            for k, g in graphs.items():
                if k != "twin" and any(not isinstance(u, tuple) for u in g):
                    u = next(u for u in g if not isinstance(u, tuple))
                    side_alone[k] = (
                        total([x for b in u if b is not longest for x in b]) - base
                    )
            return extra | {
                "cycles_per_ns": rate,
                "slept_ns": got["slept"],
                "slept_per_region_ns": [
                    (s - t) / n for s, t in zip(got["slept"], got["twin"])
                ],
                "units": len(timed),
                "twin_units": len(twin),
                "regions": n,
                "branches_ns": sorted({tuple(round(ns(b)) for b in u) for u in pars}),
                "forked_ns": got["forked"],
                "twin_ns": got["twin"],
                "per_region_ns": [
                    (f - t) / n for f, t in zip(got["forked"], got["twin"])
                ],
                # SPIKE #6614: every graph's rounds and ns a region past the twin
                "arms": {
                    k: {
                        "ns": v,
                        "per_region_ns": [(f - t) / n for f, t in zip(v, got["twin"])],
                        "nodes": nodes(graphs[k]),
                    }
                    for k, v in got.items()
                },
                "side_alone_ns": side_alone,
                "side_nodes": sorted(
                    {
                        sum(nodes(b) - 1 for b in u if b is not max(u, key=ns))
                        for u in pars
                    }
                ),
                "replay_stream": torch.cuda.current_stream().cuda_stream,
                "capture_stream": capture.cuda_stream,
                "segment_scheduling": os.environ.get(
                    "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING"
                ),
                # the twin's leaves: op, signature, launches in the pass, ns alone
                "twin_leaves": [
                    [alone[sig][0], sig, k, alone[sig][1]]
                    for sig, k in Counter(u[0] for u in twin).items()
                ],
            }
        finally:
            forward_context._forward_context = forward_context.ForwardContext()

    def _stand_ins(self, run, snap, capture, pars, ns, count, stand) -> dict:
        """SPIKE #6614: for `fork_join`, by kind of stand-in, ``make``: a
        region `u` with each branch but `longest` replaced kernel for kernel
        (`count`) by stand-ins as long as the kernel alone, its size read off
        the kind's ladder (`LADDERS`, each size one kernel's ns in a graph
        replayed as a point is), piecewise linearly; and the ladders, with
        the bytes a read of each size moves."""
        targets = [
            ns([x]) / count(x)
            for u in pars
            for b in u
            if b is not max(u, key=ns)
            for x in b
            if count(x)
        ]
        longest = max(targets, default=0.0)

        def one(unit) -> float:
            calls = [({"unit": unit}, snap)]
            return statistics.median(_replay(run, calls, self.flush, capture))

        offsets = itertools.count()

        def unit(kind, size):
            if kind != STREAM:
                return (kind, size)
            per = size * len(stand.out)  # int32 a read of `size` blocks a program
            room = stand.src.numel() - per
            return (kind, size, (next(offsets) * per) % max(room, 1))

        ladders = {}
        for kind, sizes in LADDERS.items():
            sizes = [s for s in sizes if kind != STREAM or s <= stand.max_blocks()]
            got = []
            for s in sizes:
                got.append((s, one(unit(kind, s))))
                if got[-1][1] > 1.2 * longest and len(got) > 1:
                    break
            ladders[kind] = got

        def size(kind, target) -> int:
            lad = ladders[kind]
            pairs = list(itertools.pairwise(lad))
            (s0, t0), (s1, t1) = next(
                ((a, b) for a, b in pairs if target <= b[1]), pairs[-1]
            )
            return max(
                lad[0][0], round(s0 + (s1 - s0) * (target - t0) / max(t1 - t0, 1e-9))
            )

        def maker(kind):
            def make(u, longest):
                return [
                    (
                        b
                        if b is longest
                        else [
                            unit(kind, size(kind, ns([x]) / count(x)))
                            for x in b
                            for _ in range(count(x))
                        ]
                    )
                    for b in u
                ]

            return make

        return {
            "make": {
                "sleepn": maker(SLEEP),
                "spin": maker(SPIN),
                "stream": maker(STREAM),
            },
            "ladders": ladders,
            "stream_bytes_a_block": stand.stream_bytes(1),
            "stand_in_programs": stand.programs,
        }

    def region_units(self, timed, alone) -> list[list]:
        """`_region_rows` of `timed` (`_kept`'s units, whose leaves' calls
        `kept` holds) and `alone`, each list of units timed in sequence as a
        graph replayed as a point is (`_replay`) behind one kernel that holds
        its start, a `Par`'s branches on two streams."""
        from atom.utils import forward_context

        if self.streams is None:
            self.streams = torch.cuda.Stream(), torch.cuda.Stream()
        capture, side = self.streams
        anchor = torch.zeros(1, device=self.runner.device)

        def run(unit=None):
            if unit is None:
                anchor.zero_()
            elif isinstance(unit, tuple):
                fn, calls = self.kept[unit[0]]
                kwargs, forward_context._forward_context = calls[unit[1] % len(calls)]
                fn(**kwargs)
            else:
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                for i, branch in enumerate(unit):
                    with torch.cuda.stream(side if i else main):
                        for launch in branch:
                            run(launch)
                main.wait_stream(side)

        snap = next(iter(self.kept.values()))[1][0][1]

        def total(units) -> float:
            calls = [({"unit": u}, snap) for u in [None, *units]]
            times = _replay(run, calls, self.flush, capture)
            return statistics.median(times) * len(calls)

        try:
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                for unit in timed:
                    run(unit)
            torch.cuda.synchronize()
            return _region_rows(timed, alone, total)
        finally:
            forward_context._forward_context = forward_context.ForwardContext()

    def in_sequence(self, units, plan=None) -> tuple[list[list[float]], list[float]]:
        """Each round's ns of each of `units` (`_sequence`), whose leaves'
        calls `kept` holds, run in their order, and each round's ns of them
        all: the graph of the units up to it less the graph of those before
        it, with a `plan` (`SEQUENCED`) only those of its chunk and of the
        chunk before, in its rounds and replays, each replayed as a point is
        (`_replay`) behind one kernel that holds the replay's start, a `Par`'s
        branches on two streams as ATOM's dual-stream MoE runs them: torch's
        pool streams taken one after the other, so on two hardware queues,
        the same two for every pass. A branch on its capture stream's queue
        runs after the other: one new side stream a pass shared the queue
        at every fourth pass, its MoE regions 23 us longer each (#5684)."""
        from atom.utils import forward_context

        if self.streams is None:
            self.streams = torch.cuda.Stream(), torch.cuda.Stream()
        capture, side = self.streams
        anchor = torch.zeros(1, device=self.runner.device)

        def run(unit=None):
            if unit is None:
                anchor.zero_()
            elif isinstance(unit, tuple):
                fn, calls = self.kept[unit[0]]
                kwargs, forward_context._forward_context = calls[unit[1] % len(calls)]
                fn(**kwargs)
            else:
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                for i, branch in enumerate(unit):
                    with torch.cuda.stream(side if i else main):
                        for launch in branch:
                            run(launch)
                main.wait_stream(side)

        snap = next(iter(self.kept.values()))[1][0][1]

        chunk, rounds_n, *replays = plan or (None, SEQUENCE_ROUNDS, WARMUPS, REPEATS)

        def total(prefix) -> float:
            calls = [({"unit": u}, snap) for u in [None, *prefix]]
            times = _replay(run, calls, self.flush, capture, *replays)
            return statistics.median(times) * len(calls)

        try:
            # once eager on the capture stream, as `_replay` warms a call: each
            # stream's scratch, Mega-MHC's among them, grown outside a capture
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                for unit in units:
                    run(unit)
            torch.cuda.synchronize()
            rounds, whole = [], []
            for _ in range(rounds_n):
                got = []
                for before, own in _chunks(units, chunk):
                    ends = [total(before + own[:i]) for i in range(len(own) + 1)]
                    got += [b - a for a, b in itertools.pairwise(ends)]
                rounds.append(got)
                whole.append(sum(got) if chunk is None else total(units) - total([]))
            return rounds, whole
        finally:
            forward_context._forward_context = forward_context.ForwardContext()
            self.sequenced, self.kept = Counter(), {}

    def _timed_leaf(self, shape, key, plan, taken) -> dict:
        """Leaf `key`'s call timed (`_time`) on the copies `plan` gives it, the
        metadata it binds and its later occurrences take, by name, and the
        bytes its copies hold; or refused."""
        op, inst = self.leaves[key]
        n, size, _, (by_block, by_slot) = plan
        names = {p: m[0] for (s, p), m in self.placed[0][1].items() if s == key}
        later = {k[2]: m[0] for k, m in self.later.items() if k[:2] == (0, key)}
        record = {"metadata": names} | ({"later": later} if later else {})
        n = self._copies(key, n)
        if later:  # as many cold copies of each occurrence too
            o, m = op["occurrences"], self.cold_copies[key]
            self.cold_copies[key] = -(-m // o) * o
        try:
            if "refuses" in op:  # its operator at its width (`_dispatched`)
                raise ValueError(op["refuses"])
            if op["op"] in DECLINED:
                raise ValueError(DECLINED[op["op"]])
            if key in self.fills:  # as its pass's first reader fills them
                cache, step = self.fills[key]
                cache.indptrs(
                    dataclasses.replace(step, indptrs={}, indptr_buffers=None)
                )
            record |= self._time(op, key, inst, n)
            # a KV argument is one view every copy reads at its placement:
            # its bytes count once a placement, a slot's once however many
            # placements wrap onto it; a copy past the cold ones reads copy
            # `c mod m`'s activations
            built = min(n, record.get("copies", n))
            at = min(len(self.placed), -(-built // len(inst)))
            wrap = self.slots // taken if self.slots >= taken else at
            # ponytail: routed expert ids and an object's activations are
            # drawn a copy each yet count once a cold copy here; split them
            # out when a leaf with more instances than cold copies holds one
            cols = _columns(op["args"])
            acts = sum(
                _extent(p, s, cols)
                for p, s in _specs(op["args"])
                if s["role"] == "activation"
            )
            record["footprint_bytes"] = (
                built * (size - by_block - by_slot - acts)
                + min(built, self.cold_copies[key]) * acts
                + at * by_block
                + min(at, wrap) * by_slot
                + self.once.get(key, 0)
            )
        except Exception as error:  # noqa: BLE001 - a refusal names what stopped it
            record["refused"] = f"{type(error).__name__}: {error}"
            _alive(self.runner.device)
        copies = record.get("copies", n)
        print(f"{shape}: {op['op']} over {copies} copies {names or ''}", flush=True)
        return record

    def _copies(self, key, n) -> int:
        """Leaf `key`'s copies its plan's `n` give: as many of each
        occurrence where its later occurrences take a buffer of their own
        (`QUERIED`), as the first placement bound them."""
        o = self.leaves[key][0].get("occurrences", 1)
        later = any(k[:2] == (0, key) for k in self.later)
        return -(-n // o) * o if later else n

    def _bands(self, found, wider) -> dict[str, list[tuple[int, int, int]]]:
        """By leaf of `found` as captured and `wider` at a prefill point, a
        scorer's or a top-k's, ATOM's calls on its logits plane that its
        record holds, each `(first, end, rows)` of its pass's rows, where ATOM
        scores them in more than its one call. ATOM scores a pass's rows in
        bands its live score workspace holds at the plane's width
        (`LogitsWorkspace.logits_rows`, as `fp8_rows` cuts them), so the
        capture's bands of one call are the leaves of the step's graph alike
        but in their rows (`leaves`' ``alike``), each as many times a step,
        the widest first, ATOM's cut of their sum at its width; each holds
        the calls at the point's width that end in its rows, whether or not
        the point measures the others. Any other leaf's rows are a pass of
        their own: a leaf that is several bands of one call a layer occurs
        more often than the call's last band."""
        from atom.model_ops.indexer.rows import _plane_bands

        builder = getattr(self.runner, "attn_metadata_builder", None)
        work = getattr(getattr(builder, "cache", None), "workspace", None)
        if work is None:
            return {}

        def calls(rows, op):  # ATOM's cut at `op`'s width, as `fp8_rows` takes it
            width = op["args"][PAGE_WIDE[op["op"]][1]]["shape"][1]
            return _plane_bands(0, rows, width, work)

        out = {}
        for s, (op, _) in found.items():
            if (own := _plane_rows(op)) is None:
                continue
            bands = op["alike"]  # its pass's leaves, the widest first
            cut = [b - a for a, b in calls(sum(n for n, _ in bands), op)]
            if len({o for _, o in bands}) > 1 or cut != [n for n, _ in bands]:
                bands = [(own, op["occurrences"])]  # no one call's bands
            rows = sum(n for n, _ in bands)
            first = sum(n for n, _ in bands if n > own)  # the wider leaves'
            at = calls(rows, wider[s][0])
            held = [(a, b, rows) for a, b in at if first < b <= first + own]
            if held != [(0, rows, rows)]:
                out[s] = held
        return out

    def _plan(
        self, op, instances, kv, blocks, rows, tokens=None, sig=None, decode=False
    ):
        """A leaf's copies, its bytes per call, the placements its context
        keys and KV arguments take, and its KV arguments' bytes per call read
        by blocks and by state slots; `tokens` defaults to `rows`, a
        decode's; at a `decode`, a context key's recurrent state counts each
        state slot a row holds."""
        need, size, shared, most = 1, 0, [0, 0], CALLS
        fn, cia = _overload(op["op"]), "CompositeImplicitAutograd"
        if fn and fn.is_view and not fn.has_kernel_for_dispatch_key(cia):
            return 1, size, need, shared  # reads none; a composite (`reshape`) may copy
        table, ids = GATHERED.get(op["op"], (None, None))
        acts = [s for _, s in _specs(op["args"]) if s["role"] == "activation"]
        pos = op["args"].get("positions")
        pos = pos.get("shape") if isinstance(pos, dict) else None
        rope = pos[-1] if pos else tokens or rows  # a RoPE table's rows
        cols = _columns(op["args"])
        for slot, s in _specs(op["args"]):
            itemsize = _dtype(s["dtype"]).itemsize
            nbytes = _extent(slot, s, cols)
            if s["role"] == "weight" and (slot in TABLES or slot == table):
                read = rope
                if slot == table:  # a row an id
                    read = torch.Size(op["args"][ids]["shape"]).numel()
                entry = _span(s["shape"][1:], s["stride"][1:]) * itemsize
                nbytes = entry * min(read, s["shape"][0])
            if plane := self._plane(op, sig, slot):  # buffers: 4 * COLD * llc
                reach, per, *_, held = plane
                nbytes, most = reach * itemsize, per * self._cold(held * itemsize // 4)
            if s["role"] == "kv":
                # ponytail: its widest-strided dim taken as blocks or state slots,
                # or plane rows when the leaf states its layer's attention geometry;
                # beside state slots a block view is one block a request, the
                # one a decode compressor writes its row to, and a row view
                # holding a state arena past its pages (`_state`) one row a
                # request
                unit, history = rows if self.slots else blocks, 0
                name = self.kv.get((sig, slot), ("",))[0]
                slotted = int(name in self.state)
                stated = op.get("stated", {})
                window = stated.get("window_size")
                if window and (ratio := stated["compress_ratio"]):
                    # the rows the batch's blocks hold at its layer: a row
                    # per `ratio` tokens; its window rows are left out
                    unit = blocks * self.runner.config.kv_cache_block_size // ratio
                    slotted = 0
                    # of which a request reads at most its indexer's top-k; a
                    # leaf on V4.1's lists, the rows their selection names
                    if top := stated.get("index_topk"):
                        chosen = self._selected(sig)
                        unit = min(unit, rows * top if chosen is None else chosen)
                elif window and (self.state.get(name) or name.startswith(_PLANES)):
                    unit = 0  # its window is read from the ring alone
                if self.state.get(name):
                    # its window rings: a ring cut from it (`ring_view`), smaller
                    # than the widest of it a leaf stating its window takes, read
                    # a window a token, or the view a leaf given the ring's
                    # `window` writes a row a token of its pass (`_pass_rows`,
                    # V4.1's window write's values `[1, T, dim]` under FP4); a
                    # ring a request at most. With no activation nor `window`,
                    # V4.1's prefill staging copies each request's ring whole
                    whole = _whole(s["shape"], s["stride"]) * itemsize
                    widest = max(
                        _whole(v["shape"], v["stride"]) * itemsize
                        for p, v in _specs(op["args"])
                        if self.kv.get((sig, p), ("",))[0] == name
                    )
                    given = op["args"].get("window")
                    writes = isinstance(given, dict) and "object" in given
                    # planes of its own
                    ring = name.startswith((f"{_PLANES}.ring.", f"{_RING}."))
                    if ring or (whole < widest if window else writes):
                        reach = rows * self.ring
                        if acts or writes:
                            lead = _pass_rows(op) if writes else acts[0]["shape"][0]
                            reach = lead + rows * ((window or 1) - 1)
                        unit, slotted = min(reach, rows * self.ring), 1
                    elif window and not decode:
                        # a prefill's prefix reads each request's history
                        # through it too, by slot: the window reach of the
                        # pass of its rows, the window less one at most
                        reach = self.reach.get(_pass_rows(op), ())
                        history = int(np.minimum(reach, window - 1).sum())
                # an entry is the span of its other dims: a view may be strided
                # by a whole state slot or by every layer's block, and a field
                # laid out layers first, `[layers, slots, ...]`, is read a slot
                # once a layer; on a tie, the first dim of size above one: a
                # field of one layer filling its entry strides layer and slot alike
                shape, stride = s["shape"], s["stride"]
                cut = _widest(shape, stride)
                rest = shape[:cut] + shape[cut + 1 :], stride[:cut] + stride[cut + 1 :]
                entry = _span(*rest) * itemsize
                if name.startswith(_CACHE.format(ratio="")):
                    unit, history = shape[cut], 0  # a pointer table, at its entries
                if op["op"] == _WINDOWS:
                    # its stages' ring rows at its slots, both planes a row,
                    # read through `ptrs`; of its sources and layer ids, none
                    args, entry, slotted, history = op["args"], self.row, 1, 0
                    stages = torch.Size(args["layers"]["shape"]).numel()
                    rings = stages * args["slots"]["shape"][0]
                    unit = rings * args["ring"] if slot == "ptrs" else 0
                nbytes, need = entry * (unit + history), None
                shared[slotted] += entry * unit
                shared[1] += entry * history
            if slot == "workspace" and op["op"] in TOPK_WORKSPACE:
                try:  # not the byte captured; a query that raises refuses the leaf
                    scratch, cached = self._workspace(op)
                    nbytes = scratch.nbytes
                    if cached:  # no copy's own: one buffer, held once
                        self.once[sig], nbytes = nbytes, 0
                except Exception as error:  # noqa: BLE001 - raised at its copy
                    self.unplanned[sig] = error
            size += nbytes
        for key in instances[0].values():
            module = self.contexts.get(key)
            if hasattr(module, "layer_num"):  # a layer of ATOM's KV registry
                held = kv.get(f"layer_{module.layer_num}")
                unit = rows if _stateful(held) else blocks
                # ponytail: a tensor's first dim is its blocks or its state slots
                for name, t in _fields(held):
                    at = unit
                    if name == SNAPSHOTS and decode and _stateful(held):
                        at *= self.per_row  # each slot a row holds
                    size += t.nbytes // t.shape[0] * at
                need = None
            elif (module := self.modules.get(key, module)) is not None:
                pool = self.runner.config.num_kvcache_blocks
                tables = {id(getattr(module, name, None)) for name in sorted(TABLES)}
                for t in _own(module):
                    if id(t) in tables:  # a RoPE table, a row a token
                        size += t.nbytes // t.shape[0] * min(rope, len(t))
                    # ponytail: a first dim of the pool's blocks is a view of
                    # the KV pool (DeepSeek-V4's Indexer), read at the batch's
                    elif t.dim() and t.shape[0] == pool:
                        size += t.nbytes // pool * blocks
                        need = None
                    else:
                        size += t.nbytes
        n = min(self._cold(size), most)
        if need is None:  # cycle over every instance's state, which is held anyway
            n = min(CALLS, max(n, len(instances)))
        return n, size, need or -(-n // len(instances)), shared

    def _cold(self, size) -> int:
        """Copies of `size` bytes a call whose bytes pass `COLD` times the cache."""
        return min(CALLS, COLD * self.llc // size + 1) if size else 1

    def _plane(self, op, sig, path):
        """V4.1's index plane at `op`'s `path` (`_bounds`), or None: the
        columns below its rows' bounds, all where none is bound, and its
        copies' layout (`_stairs`); of packed rows, read from their starts,
        a copy a band as long as its run to its last row's end, as many in one
        buffer as pass `COLD` times the cache."""
        bound, starts, block = _bounds(op, path)
        spec = op["args"][path] if self.pages and bound else {}
        if spec.get("role") != "metadata":
            return None  # nor the pick's top-k's, on block maxima, an activation
        ends = self.placed[0][1].get((sig, bound), ("", None))[1]
        if starts:  # packed rows: a copy's run ends at its last row's end
            at = self.placed[0][1].get((sig, starts), ("", None))[1]
            if at is None or ends is None:  # unbound: the leaf refuses
                return None
            size, unit = _dtype(spec["dtype"]).itemsize, op["args"].get(block, 1)
            span = _span(spec["shape"], spec["stride"])
            reach = [-(-e // unit) for e in _reached(ends, span * unit)]
            run = max(map(sum, zip(_reached(at, span), reach)), default=0)
            cols = -(-run * size // WEIGHT_ALIGN) * WEIGHT_ALIGN // size
            k = self._cold(sum(reach) * size)
            return sum(reach), k, k, 0, cols, span + (k - 1) * cols
        (rows, width), size = spec["shape"], _dtype(spec["dtype"]).itemsize
        reach = [width] * rows if ends is None else _reached(ends, width)
        stride, span = spec["stride"][0], _span(spec["shape"], spec["stride"])
        return sum(reach), *_stairs(tuple(reach), stride, span, size, self.llc)

    def _time(self, op, sig, instances, n) -> dict:
        """`op` timed in a graph of K calls, `CALLS` or as many as fill
        `GRAPH_NS`, cold over at most `n` copies, past the first `m` its point
        sized to the cache (`cold_copies`) each on copy `c mod m`'s
        activations, then copy `c mod n` with the c-th weight up to the
        leaf's occurrences when it takes one, at most K, each replay after one
        read of `flush`; and, when K is `CALLS`, warm over one, or one an
        occurrence where later ones take a `QUERIED` buffer, with no read;
        with its kernels, profiled again on every rank when any rank's named
        none of a call its cold graph timed. Every rank's graph holds the most K
        any rank's call gives, every rank times the warm graph where any rank
        has several copies, and a leaf any rank refuses, every rank does; K
        past a leaf's occurrences, where later ones take a `QUERIED` buffer, a
        multiple of them. Refused, naming the share of `COLD` times the cache
        its copies read, where `n` stops under both `m` and K. A MORI leaf is
        timed at MORI's entry point through graphs of its own (`_Mori`), each
        one's median kept (`parts_ns`); a combine's routing is its first
        copy's. aiter's comm-fused MoE is called on ATOM's runtime
        (`_comm_fused`)."""
        from atom.utils import forward_context
        from compass.engines.atom.bench.ranks import agreed, cpu_group, refused_together

        if self.alone and (exchange(op) or op["op"] == COMM_FUSED):
            raise ValueError(
                f"a collective over the layout's {self.alone} ranks, measured "
                "across them, not on a runner that runs one alone"
            )
        if op["args"].get("device") == "cpu":
            raise ValueError(
                "a copy to pageable host memory, which ATOM allocates and no "
                "CUDA graph captures"
            )
        if path := _pageable(op):
            raise ValueError(
                f"a copy with pageable host memory, {path}, which ATOM allocates "
                "and no CUDA graph captures"
            )
        if op["op"].startswith(MORI):  # a method of a handle no graph holds
            with refused_together():
                fn = self._mori(op)
        elif op["op"] == COMM_FUSED:
            with refused_together():
                fn = self._comm_fused(op)
        else:
            fn = _on_current_stream(_function(op["op"]))
        m = self.cold_copies.get(sig, n)
        self.loads, self.built, self.drawn = [], {}, None
        if self.flush is None:
            self.flush = torch.empty(
                COLD * self.llc, dtype=torch.uint8, device=self.runner.device
            )
        with refused_together():
            calls = [self._copy(op, sig, instances, 0)]
        # one weight can read a few percent off another of its spec: cycle one
        # per occurrence of the leaf, on the n copies' other arguments; a
        # gathered table is one, its copies reading rows of their own
        table = GATHERED.get(op["op"], ("",))[0]
        weighs = any(
            s["role"] == "weight" and p != table for p, s in _specs(op["args"])
        )
        held = [op["occurrences"]] if weighs else []
        try:
            forward_context._forward_context = calls[0][1]
            with refused_together():
                fn(**calls[0][0])  # compiles and tunes outside the graphs
            kernels, grids, ns = _identity(fn, calls[0][0])
            k = min(CALLS, max(int(GRAPH_NS // ns), 1)) if ns else CALLS
            # a collective's call holds its wait on the last rank to arrive,
            # whose own call is the shortest: every graph takes its calls
            k = agreed(k, cpu_group(), most=True)
            # past its occurrences, as many calls of each (`QUERIED`)
            o = op["occurrences"] if any(s == sig for _, s, _ in self.later) else 1
            k -= k % o if k > o else 0
            n = min(n, k)
            with refused_together():
                # under the cache-sized copies and K: an FP8 index plane's,
                # stopped where their buffers pass 4 * COLD * llc (`_plan`)
                if n < min(m, k):
                    read = 100 * n * self.sizes[sig] // (COLD * self.llc)
                    raise ValueError(
                        f"its {n} copies for {k} calls read {read}% of twice the "
                        "cache: no cold layout fits its ragged rows"
                    )
                calls += [
                    self._copy(op, sig, instances, c) for c in range(1, min(n, m))
                ]
                calls += [
                    self._copy(op, sig, instances, c, calls[c % m]) for c in range(m, n)
                ]
                for c in range(n, min(k, max([n, *held]))):
                    calls.append(self._reweigh(op, sig, calls[c % n], c))
            n = len(calls)
            cycle = [calls[i % n] for i in range(k)]
            if sig in self.sequenced:  # its pass in sequence takes a copy a launch
                self.kept[sig] = fn, cycle[: self.sequenced[sig]]
            cold, parts = _timed(fn, cycle, self.flush)
            # warm: call i on its cold call's occurrence's first copy (`QUERIED`),
            # on every rank where any has several copies: a collective's ranks,
            # each on its own rows (`_own_rows`), can build different counts
            warm = [calls[i % n % o] for i in range(k)]
            several = agreed(int(n > 1), cpu_group(), most=True)
            warm = _timed(fn, warm)[0] if several and k == CALLS else None
            # two profiles that named nothing of a call its graph timed missed it
            if agreed(int(not kernels and any(cold)), cpu_group(), most=True):
                forward_context._forward_context = calls[0][1]
                kernels, grids = _identity(fn, calls[0][0], timed=any(cold))[:2]
        finally:
            forward_context._forward_context = forward_context.ForwardContext()
        medians = statistics.median(cold), warm and statistics.median(warm)
        scratch = {} if parts is None else {"parts_ns": parts}
        if op["op"] in TOPK_WORKSPACE:
            scratch["workspace_bytes"] = calls[0][0]["workspace"].nbytes
        if isinstance(fn, _Mori) and fn.combines:  # every copy on the first's routing
            self.loads = self.loads[:1]
        return scratch | {
            "kernels": kernels,
            "grids": grids,
            "cold_ns": medians[0],
            "warm_ns": medians[1],
            "warm_over_cold": medians[1] / medians[0] if warm and medians[0] else None,
            "cold_repeats": cold,
            "warm_repeats": warm,
            "copies": n,
            "calls": len(cycle),
            "llc_bytes": self.llc,
            "protocol": PROTOCOL,
            "release_wait_s": _waited.pop("s", 0.0),
            "release_capped": _waited.pop("capped", 0),
            "routing": _routing(self.loads, self.drawn) if self.loads else None,
        }

    def _copy(self, op, sig, instances, c, like=None):
        """Copy `c` of `op`'s call: its keyword arguments and forward context,
        on the activations of copy `like` when given."""
        from compass.engines.atom.capture.forward import rebuild_object, referenced

        instance = instances[c % len(instances)]
        p = c // len(instances) % len(self.placed)
        snap, meta = self.placed[p]
        fresh = c >= len(self.placed) * len(instances)
        table, ids = GATHERED.get(op["op"], (None, None))
        drafted = op.get("drafted", False)
        cols, buffers = _columns(op["args"]), {}

        seq = tuple if ":" in op["op"] else list  # a lifted call's, as ATOM's

        def build(path, value, old):
            if isinstance(value, list):
                return seq(
                    build(f"{path}.{i}", v, old and old[i]) for i, v in enumerate(value)
                )
            if isinstance(value, dict) and value.get("device") == "cpu":
                return _host(value, self.runner.device.type != "cpu")
            if (op["op"], path) in (UVA_IDS, UVA_OUT):  # ids drawn below
                return _random(value, self.runner.device)
            if path == ids:  # copy c's own rows of the one table
                out = self._tensor(value, meta.get((sig, path)), True)
                n, rows = out.numel(), op["args"][table]["shape"][0]
                if "rows" not in self.built:
                    seed = torch.Generator(out.device).manual_seed(SEED)
                    self.built["rows"] = torch.randperm(
                        rows, generator=seed, device=out.device
                    )
                at = torch.arange(c * n, (c + 1) * n, device=out.device) % rows
                return out.copy_(self.built["rows"][at].view(out.shape))
            if isinstance(value, dict) and self._routed(value, sig, path, drafted):
                return self._route(value, c, drafted, sig in self.pooled)
            received = (op["op"], path) in RECEIVED and isinstance(value, dict)
            if received and value.get("role") == "activation":
                if (rows := routed_rows(op)) is None:
                    raise ValueError(f"{op['op']} holds no expert ids to count")
                return _random(value, self.runner.device).fill_(rows)
            if isinstance(value, dict) and value.get("role") == "weight":
                # each cache-sized copy takes a weight of its own, as it does
                # activations; a gathered table's copies share one
                count = max(op["occurrences"], self.cold_copies.get(sig, 1))
                return self._weight(value, c, 1 if path == table else count, path)
            if isinstance(value, dict) and "object" in value:
                got = rebuild_object(value["object"], build(path, value["state"], None))
                cache = getattr(snap.attn_metadata, "cache", None)
                geometry = getattr(cache, "geometry", None)
                # A V4.1 pool places its BF16 window rings after its pages; an
                # FP8 window's ring is on planes of its own, whatever the pages.
                placed = hasattr(geometry, "window") and not geometry.window_fp8
                if value["object"] == RING and placed:
                    at = _captured(geometry, op.get("rings", ()))
                    return _ring(geometry, cache.num_pages, got, at)
                return got
            if (
                isinstance(value, dict)
                and value.get("role") == "activation"
                and old is not None
                and (sig, path) not in meta  # one the placement wrote
            ):
                return old
            if path in cols and (sig, path) not in meta:
                # the copy's one buffer of rows, its columns drawn as apart
                (n, width), stride = value["shape"], value["stride"]
                device = self.runner.device
                if (n, stride[0]) not in buffers:
                    buffers[n, stride[0]] = torch.empty(
                        n * stride[0], dtype=torch.uint8, device=device
                    )
                drawn = _random({**value, "stride": [width, 1]}, device)
                view = buffers[n, stride[0]].as_strided((n, width), stride, cols[path])
                return view.copy_(drawn.view(torch.uint8)).view(drawn.dtype)
            if path == "workspace" and op["op"] in TOPK_WORKSPACE:
                if sig in self.unplanned:  # its size query raised at planning
                    raise self.unplanned[sig]
                return self._workspace(op)[0]
            if _ref(value):
                key, module = instance[path], "module" in value
                held = (
                    referenced(self.runner, key) if module else self.contexts.get(key)
                )
                if module and held is None and key == DSPARK_PEER:
                    held = _bind_peer_embedding(
                        self.runner.drafter.model, self.runner.device
                    )
                _fill(held, self.runner.device)
                return (_module_copy(held) if fresh else held) if module else key
            if isinstance(value, dict) and "affine" in value:
                return ir.Affine(*value["affine"]).at(self.context)
            if (op["op"], path) in NM_OUTPUTS and op["args"].get("num_kv_splits") == 1:
                # the captured view at the start of the kernel's write extent
                n = _span(value["shape"], value["stride"])
                device = self.runner.device
                whole = _random({**value, "shape": [2 * n], "stride": [1]}, device)
                return whole.as_strided(value["shape"], value["stride"])
            if isinstance(value, dict):
                taken = meta.get((sig, path))
                if c % op.get("occurrences", 1):  # a later one's own (`QUERIED`)
                    taken = self.later.get((p, sig, path), taken)
                out = self._tensor(value, taken, fresh)
                # V4.1's plane a top-k or block maxima ranks: an earlier leaf
                # writes it first, which here no leaf has, or one timed
                # before has, off its own random inputs. Placements share one
                # clone of it, which ATOM's preparation leaves unchanged, so
                # each copy draws on a plane of its own
                if plane := self._plane(op, sig, path):  # a scorer's too
                    _, per, k, step, band, held = plane
                    b, i = divmod(c, per)
                    if (sig, path, b) not in self.built:
                        self.built[sig, path, b] = out.new_zeros(held)
                    whole, at = self.built[sig, path, b], i // k * step + i % k * band
                    out = whole.as_strided(out.shape, out.stride(), at)
                if plane and path == "logits":
                    bound, starts, _ = _bounds(op, path)
                    if (ends := meta.get((sig, bound), ("", None))[1]) is not None:
                        first = meta.get((sig, starts), ("", None))[1]
                        _scores(out, ends, value, first, band)
                return out
            if isinstance(value, str) and value.startswith("torch."):
                return getattr(torch, value[6:], value)
            if isinstance(value, str) and value.split(":")[0] == "cuda":
                return self.runner.device  # the capture ran on device 0
            return value

        args = op["args"].items()
        built = {s: build(s, v, like[0][s] if like else None) for s, v in args}
        if op["op"] == UVA_IDS[0]:
            _uva_rows(built["self"], built["ids"], c)
        return built, snap

    def _workspace(self, op) -> tuple[torch.Tensor, bool]:
        """`_topk_workspace` for the top-k leaf `op` at the point's context."""
        rows, stride, k = (
            ir.Affine(*v["affine"]).at(self.context) if isinstance(v, dict) else v
            for v in map(op["args"].get, ("numRows", "stride0", "k"))
        )
        # a capture leaves out a trailing argument at its default
        stable = op["args"].get("stable", False)
        return _topk_workspace(op["op"], rows, stride, k, stable, self.runner.device)

    def _routed(self, spec, sig, path, drafted=False) -> bool:
        """Whether `spec` at `sig`'s `path` is a router's top-k expert ids: an
        integer activation, or a metadata view `_meta` bound to ATOM's ids
        buffer, a row per token, a column per expert an MoE layer of the model
        takes, of its drafter's for a leaf of the drafter's alone (`drafted`),
        or, where it holds one, per column of ATOM's ids buffer with its fused
        shared experts."""
        moe = self.draft_moe if drafted else self.moe
        widths = {k for _, k in moe}
        if moe and self.shared is not None:
            widths.add(self.shared.shape[1])
        bound = self.placed[0][1].get((sig, path), ("",))[0]
        return (
            (spec.get("role") == "activation" or bound == "topk_ids")
            and len(spec["shape"]) == 2
            and not _dtype(spec["dtype"]).is_floating_point
            and spec["shape"][1] in widths
        )

    def _route(self, spec, c, drafted=False, pooled=False):
        """Copy `c`'s expert ids for `spec`: each row's experts drawn
        independently and uniformly, distinct, from the model's routed experts,
        its drafter's for a leaf of the drafter's alone (`drafted`), seeded by
        `SEED` and `c`, and past top-k the row's ids in ATOM's buffer; where
        `pooled`, within each rank's pool the reach table sizes to the real
        rows (`Reach.draw`), what it drew in `drawn`. At a
        point stating its real MoE rows, ids of as many rows as its MoE runs
        are routed past the real rows to -1, as ATOM routes a pad row: the
        real ones spread evenly over the ranks, first in each rank's block of
        the gather. The copy's real rows' expert loads go to `loads`."""
        moe = self.draft_moe if drafted else self.moe
        if len(moe) > 1:
            raise ValueError(
                f"the model's MoE layers route (experts, top-k) {moe}: "
                f"which one draws {_text(spec)} is not known"
            )
        [(experts, k)] = moe
        device, rows, seed = self.runner.device, spec["shape"][0], SEED * CALLS + c
        if pooled:
            real = self.real[0] if self.real and rows == self.real[2] else rows
            ids, self.drawn = self.reach_table.draw(rows, real, seed, device)
        else:
            ids = uniform_ids(rows, experts, k, seed, device)
        out = _random(spec, device)
        out[:, :k] = ids
        if out.shape[1] > k:
            out[:, k:] = self.shared[: len(out), k:]
        if self.real and len(out) == self.real[2]:
            real, dp, rows = self.real
            pad = torch.ones(rows, dtype=torch.bool, device=device)
            for r in range(dp):
                first = r * (rows // dp)
                pad[first : first + real // dp + (r < real % dp)] = False
            out[pad, :k] = -1
            ids = ids[~pad]
        self.loads.append(torch.bincount(ids.flatten(), minlength=experts).tolist())
        return out

    def _mori(self, op) -> "_Mori":
        """`_Mori` for the MORI leaf `op` on the handle ATOM builds for the
        model's first MoE layer, as its loader's `init_prepare_finalize`
        builds it, once; refused by name where ATOM builds none, or one for
        another EP width, hidden size or count of experts a token than the
        leaf states, its hidden size the values a row of its `input` holds."""
        self.mori = self.mori or _prepare_finalize(self.modules)
        if self.mori is None:
            raise ValueError("the model has no MoE layer to build MORI's handle for")
        name, made, dtype = self.mori
        if not getattr(made, "_mori_ops", None):
            raise ValueError(f"ATOM builds {type(made).__name__} for {name}, not MORI")
        handle, args = made._mori_ops[0], op["args"]
        c, sent = handle.config, args["input"]
        built = c.world_size, c.hidden_dim, c.num_experts_per_token
        hidden = sent["shape"][1] * PACKED.get(_dtype(sent["dtype"]), 1)
        stated = args["num_ep_ranks"], hidden, args["indices"]["shape"][1]
        if built != stated:
            raise ValueError(
                f"ATOM builds MORI's handle for (EP ranks, hidden, experts a "
                f"token) {built}, and the leaf states {stated}"
            )
        return _Mori(op, handle, dtype)

    def _comm_fused(self, op):
        """A call of aiter's comm-fused MoE leaf `op` on the runtime ATOM
        builds for the model (`_comm_fused`), with the leaf's arguments, the
        group width and reduction it states aside, and, where it holds no
        shared expert's output, zeros at the rows its stage 2 asks for, built
        once, as ATOM's dual-stream MoE hands it that output; refused by name
        where ATOM builds no runtime, or its runners for another group width
        or reduction than the leaf states."""
        runtime, args = self.comm_fused, op["args"]
        if runtime is None:
            raise ValueError("ATOM builds no comm-fused MoE for this model and layout")
        shape, stated = runtime.runners.shape, (args["tp"], args["comm"])
        if (shape.tp, shape.comm) != stated:
            raise ValueError(
                f"ATOM builds aiter's comm-fused runners for (ranks, reduction) "
                f"{(shape.tp, shape.comm)}, and the leaf states {stated}"
            )
        shared = {}

        def output(rows, like):
            if rows not in shared:
                shared[rows] = like.new_zeros(rows, like.shape[1])
            return shared[rows]

        def call(tp, comm, shared_partial, **kwargs):
            rows = None
            if shared_partial is None:
                rows = functools.partial(output, like=kwargs["hidden_states"])
            return runtime.run(
                shared_partial=shared_partial, before_stage2_for_rows=rows, **kwargs
            )

        return call

    def _reweigh(self, op, sig, like, c):
        """Copy `like` of `op`'s call with the c-th weight of each weight
        argument's spec and expert ids of its own, its other arguments and
        forward context shared."""
        drafted = op.get("drafted", False)

        def build(path, value, old):
            if isinstance(value, list):
                return type(old)(
                    build(f"{path}.{i}", v, o)
                    for i, (v, o) in enumerate(zip(value, old))
                )
            if isinstance(value, dict) and value.get("device") == "cpu":
                return old  # the copy's own, built on the host
            if isinstance(value, dict) and value.get("role") == "weight":
                return self._weight(value, c, op["occurrences"], path)
            if isinstance(value, dict) and self._routed(value, sig, path, drafted):
                return self._route(value, c, drafted, sig in self.pooled)
            return old

        kwargs, snap = like
        return {s: build(s, v, kwargs[s]) for s, v in op["args"].items()}, snap

    def _tensor(self, spec, meta, fresh):
        role = spec["role"]
        if role == "activation" and meta is None:
            return _random(spec, self.runner.device)
        if role in ("metadata", "kv", "activation"):
            if meta[1] is None:
                raise ValueError(meta[0])
            return _clone(meta[1]) if fresh and role != "kv" else meta[1]
        raise ValueError(f"a {role} tensor argument {_text(spec)} is not built")

    def _weight(self, spec, c, count, path):
        """Weight `c mod count` of `spec`, random: the `count` of a leaf are
        built once, as slices of one tensor each starting on a `WEIGHT_ALIGN`
        boundary, each marked preshuffled when ATOM marked the captured one, so
        the operator picks the kernel it picked. At the `EXPERT_MASK` slot
        `path`, the MoE layer's own mask (`_mask`)."""
        if path == EXPERT_MASK:
            return self._mask(spec)
        if (_spec_of(spec), 0) not in self.built:
            n = _span(spec["shape"], spec["stride"])
            dtype, device = _dtype(spec["dtype"]), self.runner.device
            room = -(-n * dtype.itemsize // WEIGHT_ALIGN) * WEIGHT_ALIGN
            step = room // dtype.itemsize
            whole = torch.empty(count * step, dtype=dtype, device=device)
            for i in range(count):
                w = whole[i * step : i * step + n]
                w.copy_(_random({**spec, "shape": [n], "stride": [1]}, device))
                view = w.as_strided(spec["shape"], spec["stride"])
                if spec.get("is_shuffled"):
                    view.is_shuffled = True
                self.built[_spec_of(spec), i] = view
        return self.built[_spec_of(spec), c % count]

    def _mask(self, spec):
        """The expert mask of `spec`'s shape and dtype that the model's or its
        drafter's MoE layers hold, as ATOM built it for this rank: ones on the
        experts the rank owns; refused by name where no MoE layer holds one."""
        want = tuple(spec["shape"]), _dtype(spec["dtype"])
        for mask in self.masks:
            if (tuple(mask.shape), mask.dtype) == want:
                return mask.to(self.runner.device)
        raise ValueError(
            f"no MoE layer of the model holds an expert mask of {_text(spec)}"
        )


def _alive(device) -> None:
    """Ends this process when `device` faulted: the fault is sticky, so every
    later call there fails, and a peer rank would wait on this one's next
    collective until it times out. `_measured` refuses the leaf it died on."""
    if device.type != "cuda":
        return
    try:
        torch.cuda.synchronize(device)
    except Exception:  # noqa: BLE001 - any error here is the device's
        os._exit(1)


def _routing(loads, drawn=None) -> dict:
    """The drawn copies' imbalance, recorded and not priced: each copy's
    experts that took a token, and the most tokens one expert took; of copies
    drawn at a reach table (`Reach.draw`), its bin, pool and the reach per
    rank it aimed at, and the copies' mean experts reached per rank."""
    routing = {
        "seed": SEED,
        "experts": len(loads[0]),
        "activated": [sum(n > 0 for n in load) for load in loads],
        "max_load": [max(load) for load in loads],
    }
    if drawn:
        local = len(loads[0]) // drawn["ep"]
        ranks = [
            load[i : i + local] for load in loads for i in range(0, len(load), local)
        ]
        reached = statistics.fmean(sum(n > 0 for n in rank) for rank in ranks)
        routing["reach"] = drawn | {"reached": reached}
    return routing


@contextlib.contextmanager
def _uncommitted():
    """DeepSeek-V4.1's cache, when it is loaded, letting a batch begin over the
    tentative state of the verify step prepared before it, which no sampler
    here commits: that state is dropped rather than refused
    (`PagedAttentionCache.require_committed`), its verdict being the
    sampler's, which the bench never runs."""
    v41 = sys.modules.get("atom.model_ops.attentions.deepseek_v41.cache")
    if v41 is None:
        yield
        return

    def dropped(cache):
        cache.pending = None

    with patch.object(v41.PagedAttentionCache, "require_committed", dropped):
        yield


def point_rows(
    shape, context, pool: int, block_size: int, uncut: bool = False, drafts: int = 0
) -> list[list] | None:
    """A point's rows, `[query, context, decodes]` each, longest first: a decode
    row holds `context` tokens and, of a shape that names its rows alone, under
    a drafter of `drafts` verifies as many more, as the capture's rows do; a
    decode of fewer rows than its B, a drafter's own shape past its step's,
    holds those rows alone, its step padded to B (`Stub.point`); a
    prefill row its query tokens, the capture's split, past `context` cached
    ones, its step padded to its W where it states one. When they need more
    than the `pool`'s KV blocks, the first keeps its context and each other
    shares what it leaves, as the rows of a ragged step do. A ragged decode
    point's rows (`_split`) are its first row's context and, past it, rows
    that hold its mean, each a token at least, under a drafter its query past
    a cached token, the prefix ATOM verifies drafts past; None when they need
    more than the pool, as a decode point's are when `uncut`."""
    decode = shape.phase == "decode"
    context, mean = _split(context)
    seqs = min(shape.tokens, shape.seqs) if decode else shape.seqs
    per, extra = divmod(shape.tokens, seqs)
    per += drafts if decode and shape.tokens <= shape.seqs else 0
    past = context - 1 if decode else context or 0
    rows = [[q, q + past, decode] for q in (per + (i < extra) for i in range(seqs))]
    if mean:
        share = (mean * context * len(rows) // PERMILLE - context) // (len(rows) - 1)
        for row in rows[1:]:
            row[1] = max(share, row[0] + 1 if drafts else 1)
    blocks = [-(-row[1] // block_size) for row in rows]
    if sum(blocks) > pool and (mean or uncut and decode):
        return None
    if sum(blocks) > pool and len(rows) > 1:
        share = (pool - blocks[0]) // (len(rows) - 1) * block_size
        for row in rows[1:]:
            row[1] = min(row[1], max(share, row[0]))
    return rows


def _writes(name: str) -> set[str]:
    """The slots the operator `name` writes, as its schema marks them: an
    in-place operator's or an `out` argument; none for a lifted function."""
    # ponytail: a lifted function states no writes, so its clones are shared:
    # ATOM's lifted metadata writers (`kv_indices_generate_triton`,
    # `fill_deferred_decode_ids`, DeepSeek-V4's index builders) write what
    # ATOM's forward writes from the prepared metadata, which later leaves
    # read; one that writes other values needs its writes named here
    args = target._schema.arguments if (target := _overload(name)) else []
    return {a.name for a in args if a.alias_info and a.alias_info.is_write}


def _overload(name: str):
    """The `torch.ops` overload `name` names; None for a lifted function."""
    target = torch.ops
    for attr in [] if ":" in name else name.split("."):
        target = getattr(target, attr, None)
    return target if isinstance(target, torch._ops.OpOverload) else None


def _keyed(args, path) -> str:
    """A slot path's argument, a dict argument's item `slot.i.1` named by its
    key, `slot.<key>`."""
    slot, *rest = path.split(".")
    value = args.get(slot)
    if rest and isinstance(value, dict) and value.get("object") == "builtins:dict":
        return f"{slot}.{value['state'][int(rest[0])][0]}"
    return slot


class PassRows(ValueError):
    """A step whose passes run rows of one count: a leaf's rows tell no pass."""


def _passes(fc) -> dict:
    """A forward's passes by the rows each runs, each its step and real rows'
    count (`use_pass_rows`): DeepSeek-V4.1's decoder over its tail's rows and
    its finishing requests' last ones; the step's own under the key None."""
    step = getattr(fc.attn_metadata, "step", None)
    plan, passes = getattr(step, "decoder", None), {}
    if plan is not None:
        passes[plan.tail_rows.numel()] = plan.tail, plan.filled_gpu
        queries = dataclasses.replace(plan.tail, batch_ids=plan.query_ids)
        passes[plan.last.numel()] = queries, plan.finishing_gpu
    passes[None] = step, getattr(fc.context, "scheduled_tokens_gpu", None)
    return passes


def _replayed(plan, context, item) -> dict[str, torch.Tensor]:
    """The positions a leaf of `REPLAYED` takes, by name, as the replayed
    prefill of decoder plan `plan` gathers them from `context`'s: layer 39's
    queries' (`ReplayPlan.queries`), or its draft-KV tail's, at the tail's
    rows (`write_context_kv`); each a tensor of its own."""
    if plan is None:
        raise ValueError("no replayed prefill here gathers its positions")
    if item == "queries":
        return {"plan.queries.positions": plan.queries().positions}
    return {"plan.tail_rows.positions": context.positions[plan.tail_rows]}


def _pass_rows(op) -> int | None:
    """The rows a leaf runs: its positions', its batch ids', its row pointers'
    (`kv_indptr_prefix`) less one, DeepSeek-V4.1's window staging's past each
    request's ring (`_STAGE`), or its first activation's; a band's, its
    pass's (`_band_op`)."""
    if "band" in op:
        return op["band"][1]
    specs = dict(_specs(op["args"]))
    if op["op"] == _STAGE:
        requests = specs["cu_seqlens_q"]["shape"][0] - 1
        return specs["output"]["shape"][0] - op["args"]["ring"] * requests
    for slot, end in (("positions", 0), ("batch_ids", 0), ("kv_indptr_prefix", 1)):
        if slot in specs:
            return specs[slot]["shape"][-1] - end
    shape = next((s["shape"] for s in specs.values() if s["role"] == "activation"), [])
    return shape[1] if shape[:1] == [1] and len(shape) > 2 else (shape or [None])[0]


def _ratio(op, path, known=None):
    """The compress ratio `op` runs at for its slot `path`: its `ratio`
    argument, else the one it states; a list slot's i-th item the i-th of its
    `ratios` (DeepSeek-V4.1's indptr scan, a table a ratio); else the ratio
    `known` gives the rows a page holds at it (`rows_per_page`, V4.1's index
    build, 0 when it takes no selection), the index blocks its plan's page
    holds (`pages_per_block`, V4.1's FP4 scorer), the plane its rows stand
    for (an FP4 top-k's: `plane_width` packed, else its logits' `stride0`) or
    the width of the logits it reads (`stride0`, V4.1's top-k, its scorer's),
    or, in a graph captured before V4.1's key RoPE stated its ratio, a RoPE's
    positions the rows its compress plan holds (`compressed`), or aten's index
    its table its model's last layer's (`queries`), where a replay's queries
    take their pointers."""
    args, (slot, *rest) = op["args"], path.split(".")
    listed = args.get("ratios")
    if rest and isinstance(args.get(slot), list) and isinstance(listed, list):
        return listed[int(rest[0])]
    ratio = args.get("ratio", op.get("stated", {}).get("compress_ratio"))
    if ratio is None and "rows_per_page" in args and "selected" in args:
        ratio = (known or {}).get(("rows_per_page", args["rows_per_page"]))
        ratio = ratio if args["selected"] else 0
    plan = args.get("plan") if op["op"] == _FP4 else None
    if ratio is None and known and isinstance(plan, dict):
        blocks = dict(plan.get("state") or ()).get("pages_per_block")
        ratio = known.get(("pages_per_block", blocks))
    if ratio is None and known and "plane_width" in args:
        width = args["plane_width"] or args.get("stride0")
        ratio = known.get(("plane_width", width))
    if ratio is None and known and "stride0" in args:
        ratio = known.get(("stride0", args["stride0"]))
    if ratio is None and known and (op["op"], path) == (_ROPE, "positions"):
        ratio = known.get(("compressed", args[path]["shape"][-1]))
    if ratio is None and known and (op["op"], path) == ("aten.index.Tensor", "self"):
        ratio = known.get(("queries", None))
    if ratio is None and known and op["op"] == _GATHER and _pointers(op):
        ratio = known.get(("queries", None))
    return ratio


def _pointers(op) -> bool:
    """Whether `op`, a `gather_rows`, gathers a replay's queries' row pointer
    tables (upstream PR 4309): every table it takes is a KV one."""
    tables = op["args"].get("tensors") or ()
    return bool(tables) and all(
        isinstance(t, dict) and t.get("role") == "kv" for t in tables
    )


def _named(op, path, spec, pool, known=None) -> dict | None:
    """`pool`'s buffers `V41_NAMES` names for `op`'s `path`, at its ratio or each
    `known` one and, an item of a sequence, its index, of `spec`'s dtype, its
    shape and stride first if any; or None."""
    key = op["op"], _keyed(op["args"], path)
    role = (op["args"].get("self") or {}).get("role")
    if op["op"] == _ROPE:  # over one head a ratio's index keys, over more a query
        role = "key" if op["args"]["input"]["shape"][-2] == 1 else "query"
    if _packed(op):  # a top-k whose rows start apart
        role = "packed"
    if op["op"] == _GATHER and _pointers(op):  # each table by its own slot
        key, role = (op["op"], path), "pointers"
    wanted = V41_NAMES.get((*key, role), V41_NAMES.get(key, ()))
    wanted = wanted if isinstance(wanted, tuple) else (wanted,)
    ratio = _ratio(op, path, known)
    ratios = [ratio] if ratio is not None else sorted(set((known or {}).values()))
    item = path.rpartition(".")[2]
    names = [w.format(ratio=r, item=item) for w in wanted for r in ratios or [None]]
    for n in names:  # past a buffer: its first row, or it widened to int64
        base, _, last = n.rpartition(".")
        if n not in pool and base in pool and last in ("0", "long"):
            pool = pool | {n: pool[base][0] if last == "0" else pool[base].long()}
    held = {
        n: pool[n] for n in names if n in pool and str(pool[n].dtype) == spec["dtype"]
    }
    exact = {n: t for n, t in held.items() if _spec(t) == _spec_of(spec)}
    return exact or held or None


def _widened(op, blocks) -> dict:
    """`op` with the slots and integers `PAGE_WIDE` names for it as wide as
    `blocks[1]` KV blocks rather than the capture's `blocks[0]`: an integer,
    a tensor's columns, and its row stride where that is its columns; the
    operator aiter dispatches at that width and its rows (`_dispatched`)."""
    bound, *wide = PAGE_WIDE.get(op["op"], (None,))
    if blocks[0] == blocks[1] or bound is None or _written(op, bound) == "context":
        return op
    op = copy.deepcopy(op)
    for slot in wide:
        value = op["args"][slot]
        if isinstance(value, int):
            op["args"][slot] = value // blocks[0] * blocks[1]
            continue
        shape, stride = value["shape"], value["stride"]
        if stride[0] == shape[1]:
            stride[0] = stride[0] // blocks[0] * blocks[1]
        shape[1] = shape[1] // blocks[0] * blocks[1]
    return _dispatched(op)


def _dispatched(op) -> dict:
    """`op`, a top-k of aiter's decode wrapper (`top_k_per_row_decode`), on
    the kernel it dispatches to on this device's arch, the one `graph` read
    its graph at: HIP's (`_PICK`) while the logits are narrower than k, else
    FlyDSL's multi-CTA one where a `GATED` arch's shape rule, asked on the
    meta device (`_on_meta`), gives its width, rows, k and `stable` a backend
    other than `default`, or its one-block one there and on `ONE_BLOCK`'s;
    one other than the capture's called as the wrapper calls it, each row
    bound `seqLens`, or marked refused on another arch or under `FLYDSL_OFF`."""
    from compass.engines.atom.capture.forward import device_arch

    name, args = op["op"], op["args"]
    wrapped = not _packed(op) and (name != _TOPK or args.get("is_decode"))
    width = args["logits"]["shape"][1] if name in (_PICK, _MULTI, _TOPK) else None
    if width is None or "k" not in args or args["k"] > width or not wrapped:
        return op
    if (arch := device_arch()) not in GATED and name != _PICK:
        return op
    # the wrapper's call: its HIP kernel's arguments but the scratch
    taken = {"seq_lens": "seqLens", "row_ends": "seqLens", "num_rows": "numRows"}
    drop = ("workspace", "row_starts", "is_decode", "plane_width", "packed_rows")
    args = {taken.get(s, s): v for s, v in args.items() if s not in drop}
    kernel = _TOPK if arch in ONE_BLOCK + GATED else None
    if arch in GATED:
        from aiter.ops.topk import BACKEND_DEFAULT, decode_backend_for_shape

        backend = decode_backend_for_shape(
            _on_meta(args["logits"]),
            _on_meta(args["seqLens"]),
            args["numRows"],
            args["k"],
            bool(args.get("stable", False)),
            _on_meta(args.get("values")),
            args.get("max_row_len"),
        )
        kernel = kernel if backend == BACKEND_DEFAULT else _MULTI
    if kernel == name:
        return op
    off = os.environ.get(FLYDSL_OFF) in FLYDSL_OFF_VALUES
    if kernel is None or off:
        off = f" under {FLYDSL_OFF}={os.environ[FLYDSL_OFF]}" if off else ""
        why = f"aiter's decode top-k of k {args['k']} on logits {width} wide"
        return op | {"refuses": f"{why}: its kernel on {arch}{off} is not known"}
    bound = "seq_lens" if kernel == _MULTI else "row_ends"
    named = {"seqLens": bound, "numRows": "num_rows"}
    called = {named.get(s, s): v for s, v in args.items()}
    if kernel == _TOPK:  # which takes no `max_row_len`, as the wrapper calls it
        called.pop("max_row_len", None)
        called |= {"row_starts": copy.deepcopy(args["seqLens"]), "is_decode": True}
    called |= {"values": args.get("values"), "plane_width": None}
    called |= {"packed_rows": False} if kernel == _TOPK else {"row_starts": None}
    return op | {"op": kernel, "args": called}


def _band_op(op, first, end, rows) -> dict:
    """`op`'s call on rows `[first, end)` of its pass's `rows` (`Stub._bands`),
    its rows cut to the call's (`_with_rows`), on the operator aiter
    dispatches at them (`_dispatched`); `band` its first row and its pass's
    rows (`_pass_rows`)."""
    band = _with_rows(op, end - first)
    band.pop("refuses", None)
    return _dispatched(band | {"band": (first, rows)})


def _with_rows(op, rows) -> dict:
    """A copy of `op`, a scorer's or a top-k's (`BANDED`), with each tensor a
    row a plane row, and each row count, at `rows`."""
    op = copy.deepcopy(op)
    own = op["args"][PAGE_WIDE[op["op"]][1]]["shape"][0]
    for _, spec in _specs(op["args"]):
        if spec["shape"][:1] == [own]:
            spec["shape"][0] = rows
    op["args"] |= {s: rows for s in ROW_COUNTS if s in op["args"]}
    return op


def _merged(bands) -> dict:
    """A banded leaf's record from its bands' (`Stub._timed_leaf`): the first
    band's metadata and refusal, else their kernels and grids in turn, their
    times and bytes summed."""
    out = {"metadata": bands[0]["metadata"], "bands": bands}
    if refused := [b["refused"] for b in bands if "refused" in b]:
        return out | {"refused": refused[0]}
    out |= {k: [x for b in bands for x in b[k]] for k in ("kernels", "grids")}
    for k in ("cold_ns", "warm_ns", "footprint_bytes"):
        got = [b[k] for b in bands]
        out[k] = None if None in got else sum(got)
    cold, warm = out["cold_ns"], out["warm_ns"]
    out["warm_over_cold"] = warm / cold if warm and cold else None
    return out | {k: bands[0][k] for k in ("llc_bytes", "protocol")}


def _summed(op, rows) -> dict:
    """`op`, when it is the batch-id build (`BATCH_IDS`), with its length the
    sum of `rows`' contexts, which it repeats: the point's KV tokens."""
    repeats = op["args"].get("repeats")
    if (op["op"], "repeats") not in BATCH_IDS or repeats.get("role") != "metadata":
        return op
    return {**op, "args": op["args"] | {"output_size": sum(r[1] for r in rows)}}


def _own_rows(op) -> dict:
    """`op` with this rank's rows where the capture's, rank 0's, are not every
    rank's: the DP all-gather (`GATHERV`), each tensor of its `x` holding this
    DP rank's `sizes` entry's rows, as aiter fails a rank whose rows are not
    its entry, and MORI's dispatch and combine (`_mori_rows`)."""
    if op["op"].startswith(MORI):
        return _mori_rows(op)
    if op["op"] != GATHERV:
        return op
    from aiter.dist.parallel_state import get_dp_group

    rows = op["args"]["sizes"][get_dp_group().rank_in_group]

    def own(t):
        return {**t, "shape": [rows, *t["shape"][1:]]}

    x = op["args"]["x"]
    x = [own(t) for t in x] if isinstance(x, list) else own(x)
    return {**op, "args": op["args"] | {"x": x}}


def _mori_rows(op) -> dict:
    """MORI's dispatch or combine `op` on this rank's rows. The capture states
    rank 0's rows, its ids', and the rows a rank receives at most, a
    dispatch's output or a combine's input: the DP group's G rows, sent from
    each of a DP rank's EP ranks (`peers.install_mori`). Where those are rank
    0's rows from every EP rank, every rank sends rank 0's; else this rank
    sends its share of G as the capture split it (`peers.split`), in each
    tensor but a combine's input. Marked refused where no G gives what the
    leaf states; unchanged on a DP group of one, whose rank is rank 0."""
    from aiter.dist.parallel_state import get_dp_group

    from compass.pricing.op.capture.peers import split

    args, combines = op["args"], op["op"].endswith(".combine")
    rows, ep, most = _mori_counts(op)
    group = get_dp_group()
    dp, rank = group.world_size, group.rank_in_group
    if most == rows * ep or dp == 1:
        return op
    g, left = divmod(most * dp, ep)
    if left or g < rows:
        why = f"MORI's {op['op'].rsplit('.', 1)[1]} states {most} rows a rank"
        why += f" receives from {ep} EP ranks, {rows} of them this rank's"
        return op | {"refuses": f"{why}: no split of a DP group of {dp} gives that"}
    own = split(g, rows, dp)[rank]
    sent = {
        slot: {**t, "shape": [own, *t["shape"][1:]]}
        for slot, t in args.items()
        if isinstance(t, dict) and "shape" in t and not (combines and slot == "input")
    }
    return {**op, "args": args | sent}


def _written(op, path) -> str | None:
    """Which index table of `_WRITTEN` `op`'s `path` takes: a scorer's on
    activation row bounds a candidate list's (`table`, `starts`), else the
    FP8 page-wide one's (`tiles`); an activation row bound the pick's
    (`ends`) under a top-k of activation logits or of packed rows, there its
    maxima and their starts too, else a candidate list's (`context`); None
    for a table or row bound ATOM stages, or another slot."""
    kind, args = _WRITTEN.get((op["op"], path)), op["args"]
    role = {s: v.get("role") for s, v in args.items() if isinstance(v, dict)}
    bound = role.get("context_lens") or role.get("row_ends") or role.get("seq_lens")
    listed = bound == "activation"
    packed = listed and _packed(op)  # FP4's pick's top-k
    if kind == "tiles":
        return "table" if listed else kind
    if kind in ("table", "starts"):  # FP4's: else its PAGE table, its sequences
        return kind if listed else None
    if kind == "maxima":
        return kind if packed else None
    if kind == "context" and role.get(path) != "activation":
        return "block_offsets" if packed else None
    picks = role.get("logits") == "activation" or packed
    return "ends" if kind == "context" and picks else kind


def _packed(op) -> bool:
    """Whether the top-k `op` ranks packed rows, each from a start of its own:
    the one-block kernel's told so, the multi-CTA one's given their starts."""
    starts = op["op"] == _MULTI and op["args"].get("row_starts")
    return bool(op["args"].get("packed_rows") or starts)


def _candidates(ends, k) -> torch.Tensor:
    """`[rows, k]` int32 blocks each row of `ends` visible blocks keeps, as V4.1's
    candidate pick keeps them, ascending: every one when it sees no more
    than `k`, -1 past them; else `k` spread evenly from block 0 up to the
    newest, which the pick pins, last."""
    # ponytail: the pick keeps the blocks its scores peak in, which no placement
    # has. Block 0 first: the candidate lift rewrites its selection, zeros
    # (`_random`), in place through the first block, and a copy called again
    # reads what it wrote; through any other block it walks past the list
    run, seen = torch.arange(k, device=ends.device), ends.long()[:, None]
    kept = torch.where(run < seen, run, -1)
    spread = seen - 1 - (k - 1 - run) * (seen - 1) // max(k - 1, 1)
    return torch.where(seen > k, spread, kept).int()


@functools.lru_cache(maxsize=64)
def _spread(spans, ratio, k) -> int:
    """The pool rows `_candidates` keeps at `ratio` over the rows of `spans`,
    `(first position, rows)` a request, a request's apart: each row seeing
    `(position + 1) // ratio`, as ATOM stages `visible`. On the host, where a
    capture's fake mode holds a selection with no values."""
    run, named = np.arange(k), 0
    for start, rows in spans:
        seen = (np.arange(start, start + rows)[:, None] + 1) // ratio
        spread = seen - 1 - (k - 1 - run) * (seen - 1) // max(k - 1, 1)
        kept = np.where(seen > k, spread, np.where(run < seen, run, -1))
        named += np.unique(kept[kept >= 0]).size
    return named


def _meta(spec, slot, live, what="metadata", skip=0) -> tuple[str, torch.Tensor]:
    """The live metadata tensor a metadata argument is a view of, and its name:
    one of its dtype with room for its span: one whose name the slot holds or
    that holds the slot's first, then one of its shape and stride, then the
    tightest; viewed `skip` rows past its start, a band's (`_band_op`)."""
    at = skip and skip * spec["stride"][0]
    need = at + _span(spec["shape"], spec["stride"])
    fits = [
        (name, t)
        for name, t in live.items()
        if str(t.dtype) == spec["dtype"] and _room(t) >= need
    ]
    if not fits:
        raise ValueError(f"ATOM's live {what} has no room for {slot} {_text(spec)}")
    slot = slot.split(".")[0]
    name, t = min(
        fits,
        key=lambda f: (
            not (f[0] in slot or slot in f[0]),
            _spec(f[1]) != _spec_of(spec),
            _room(f[1]),
        ),
    )
    return name, t.as_strided(spec["shape"], spec["stride"], t.storage_offset() + at)


def _kv(spec, slot, live, ring=False, whole=False) -> tuple[str, torch.Tensor | None]:
    """The live KV tensor a KV argument is a view of, and its name, picked as
    `_meta` picks among those whose layout past its widest-strided dim's size
    is its own (`_layout`), when any is: the capture's pool sized that one;
    else among the last layers, `name.i`, of tensors stacked by layer whose
    layer has that layout: ATOM passes a layer of DeepSeek-V4's compressor
    state, and another field's base at this one's slot stride reaches past
    the pool; else among the buffers of arenas, as its dtype views them
    (`_bound`), whose fields' strided views ATOM carves out of them, the
    capture's pool sizing a dimension other than the widest-strided;
    or why none fits, and None: a tensor of another layout is another buffer
    than the one ATOM passes. A flat one takes first an arena's buffer, of its
    own dtype first, whose whole entries (`_entry`) it fills, as the capture's
    pool sized it. Before an arena's buffer, one takes a tensor in one, of its
    strides and dtype, that it lies inside, cut from that tensor's end in
    every dim but the widest-strided (V4.1's cursor history). Else a one-byte
    view takes columns of a held one-byte tensor's rows at its stride, from the
    first if half a row or wider, else the last: V4.1's FP8 values and scales.
    A `ring` (V4.1's `ring_view`) binds the arena buffer ending its tensor,
    past its start by the bytes its whole rows fall short of whole entries,
    or refuses past that buffer's. A `whole` one (`WHOLE`) takes the tensor
    picked at every row it holds, as ATOM passes it, not the capture's rows."""
    shape, stride, dtype = spec["shape"], spec["stride"], _dtype(spec["dtype"])
    nbytes = _whole(shape, stride) * dtype.itemsize
    bufs = {n: (t, _entry(n, live)) for n, t in live.items() if ".buf." in n}
    own = {
        n: t.view(dtype)
        for n, (t, e) in sorted(bufs.items(), key=lambda b: b[1][0].dtype != dtype)
        if stride == [1] and 0 < nbytes <= t.nbytes and not nbytes % e
    }
    want = _layout(spec["shape"], spec["stride"])
    own = own or {n: t for n, t in live.items() if _layout(t.shape, t.stride()) == want}
    own = own or {
        f"{n}.{len(t) - 1}": t[-1]
        for n, t in live.items()
        if t.dim() > 2 and len(t) and _layout(t[-1].shape, t[-1].stride()) == want
    }
    cut, dims = _widest(shape, stride), lambda t: enumerate(zip(t.shape, shape))
    own = own or {
        n: t[tuple(slice(0 if i == cut else m - k, None) for i, (m, k) in dims(t))]
        for n, t in live.items()
        if (t.stride(), t.dtype) == (tuple(stride), dtype)
        and all(m >= k for _, (m, k) in dims(t))
        and any(_inside(t, b) for b, _ in bufs.values())
    }
    flat = f".buf.{spec['dtype']}"
    own = own or {n: t for n, t in live.items() if n.endswith(flat)}
    cols = {}
    if not own:
        cols = {
            n: 0 if 2 * shape[-1] >= t.shape[-1] else t.shape[-1] - shape[-1]
            for n, t in live.items()
            if t.dim() == len(shape) == 2
            and t.element_size() == dtype.itemsize == 1
            and t.stride() == tuple(stride)
            and shape[-1] < t.shape[-1]
        }
        own = {n: live[n].view(dtype)[:, c:] for n, c in cols.items()}
    if not own:
        return f"ATOM's KV holds no tensor laid out as {slot} {_text(spec)}", None
    try:
        name, view = _meta(spec, slot, own, "KV")
    except ValueError as error:  # the leaf refuses, not the point
        return str(error), None
    if whole:
        return name, own[name]
    t, end = own[name], lambda x: x.storage_offset() + _span(x.shape, x.stride())
    rows = live[name] if cols else t  # its rows whole
    for b, e in bufs.values() if ring else ():
        if end(b) * b.itemsize == end(rows) * rows.itemsize and _inside(b, rows):
            n, room = -(-nbytes // e), b.nbytes // e
            if n > room:
                why = f"a window ring over {n} state slots; the bench holds {room}"
                return f"{slot} {_text(spec)}: {why}", None
            at = b.storage_offset() * b.itemsize + n * e - nbytes
            view = t.as_strided(shape, stride, at // t.itemsize + cols.get(name, 0))
    return name, view


def _entry(name, live) -> int:
    """The bytes an entry takes of the arena buffer `name` (`_bound`): its bytes
    over the entries of its fields' views, `[layers, entries, ...]`."""
    arena = name.split(".buf.")[0] + "."
    held = [t.shape[1] for n, t in live.items() if n.startswith(arena) and t.dim() > 1]
    return live[name].nbytes // (held or [1])[0]


def _layout(shape, stride) -> list:
    """Each dimension's size and stride, but the widest-strided one's size,
    which a pool sizes (`_widest`), and any other dimension of one past the first."""
    cut = _widest(shape, stride)
    dims = zip(range(len(shape)), shape, stride)
    return [(None if i == cut else n, s) for i, n, s in dims if n != 1 or i in (0, cut)]


def _whole(shape, stride) -> int:
    """Elements a view's rows reach from its offset, each a whole row: its
    widest-strided dim's size times that stride, its span where it fills its
    rows; past the span of one of some of each row's columns (`_kv`)."""
    cut = _widest(shape, stride)
    return shape[cut] * stride[cut] if len(shape) else 1


def _columns(args) -> dict[str, int]:
    """The column of each of a leaf's two one-byte 2-D activations of the same
    rows and row stride whose widths fill it: one buffer's rows, the wider
    from column 0, the other past it, as ATOM passes V4.1's FP8 extend values
    and scales (`rope_quant_window`)."""
    rows = defaultdict(list)
    for path, s in _specs(args):
        shape, stride = s["shape"], s["stride"]
        one = s["role"] == "activation" and _dtype(s["dtype"]).itemsize == 1
        if one and len(shape) == 2 and stride[1] == 1:
            rows[shape[0], stride[0]].append((shape[1], path))
    cols = {}
    for (_, stride), pair in rows.items():
        if len(pair) == 2 and sum(w for w, _ in pair) == stride:
            (width, wide), (_, narrow) = sorted(pair, reverse=True)
            cols |= {wide: 0, narrow: width}
    return cols


def _extent(path, spec, cols) -> int:
    """Bytes the view at `path` reaches, or, one of `cols` (`_columns`), its
    rows' own columns: the two count their buffer's rows once."""
    if path in cols:
        return spec["shape"][0] * spec["shape"][1]
    return _span(spec["shape"], spec["stride"]) * _dtype(spec["dtype"]).itemsize


@functools.cache
def _layers(geometry, captured) -> dict:
    """By page count, the layer of DeepSeek-V4.1's pool `geometry` whose window
    ring a pool of that many pages starts where `captured` (`RING`) does, and
    its build (`V41PoolGeometry.window`)."""
    found = {}
    for build in (geometry.window,):
        first = build(0, 0)
        if dataclasses.replace(first, ring_start=captured.ring_start) != captured:
            continue  # not this pool's ring
        # a layer's ring starts this far past the last's, on any pool
        step = build(min(1, geometry.layers - 1), 0).ring_start - first.ring_start
        for layer in range(geometry.layers):
            start = captured.ring_start - layer * step
            # the fewest pages whose layer 0's ring starts there or past it
            p = bisect.bisect_left(
                range(max(start, 0) + 1), start, key=lambda n: build(0, n).ring_start
            )
            if build(layer, p) == captured:
                found[p] = build, layer
    return found


@functools.cache
def _captured(geometry, rings) -> int | None:
    """The pages of the capture's pool that placed the DeepSeek-V4.1 window
    rings (`RING`) `rings`, a graph's (`leaves`), as the one count on which
    each is a layer's (`_layers`): one capture's pool placed them all; None
    where not one is."""
    from compass.engines.atom.capture.forward import rebuild_object

    fits = [_layers(geometry, rebuild_object(RING, r)) for r in rings]
    common = [p for p in fits[0] if all(p in f for f in fits)] if fits else []
    return common[0] if len(common) == 1 else None


def _ring(geometry, pages, captured, at=None):
    """DeepSeek-V4.1's window ring `captured` (`RING`) at its layer of a pool of
    `pages` pages, as ATOM's forward builds it: the layer it is on the
    capture's pool of `at` pages (`_captured`), else the one whose ring a pool
    of any count of pages starts there (`_layers`); refused where no layer's
    does, or several layers' do and start apart on `pages`."""
    fits = _layers(geometry, captured)
    fits = {at: fits[at]} if at in fits else fits
    found = {build(layer, pages): layer for build, layer in fits.values()}
    if len(found) != 1:
        raise ValueError(
            f"{len(found) or 'no'} layers' window rings start where the "
            f"capture's {captured} does on some pool"
        )
    [ring] = found
    return ring


def _held(runner, registry) -> dict[str, torch.Tensor]:
    """Each tensor ATOM's KV allocation bound, by name: the runner attributes
    it set (`kv_held`), a list's items as `name.i`, each field of a KV
    `registry` entry as `layer_<n>.field`, the block views of the KV planes
    it bound on DeepSeek-V4's attention compressors, which no runner
    attribute holds, as `<module>.kv_cache` and `<module>.kv_cache_rope` (an
    indexer's compressor writes a layer of a pool the runner holds), and the
    scales it bound on any V4 compressor, an indexer's included, as
    `<module>.cache_scale`: under an FP8 indexer cache, a strided view of
    the scale region of the pool layer the compressor writes."""
    named = [
        (f"{key}.{field}", t)
        for key, entry in (registry or {}).items()
        for field, t in vars(entry).items()
    ]
    model = getattr(runner, "model", None)
    for path, module in model.named_modules() if model is not None else ():
        if path.endswith("attn.compressor"):
            named += [
                (f"{path}.{a}", getattr(module, a, None))
                for a in ("kv_cache", "kv_cache_rope")
            ]
        if path.endswith("compressor"):
            named.append((f"{path}.cache_scale", getattr(module, "cache_scale", None)))
    for name, value in runner.kv_held.items():
        if isinstance(value, (list, tuple)):
            named += [(f"{name}.{i}", t) for i, t in enumerate(value)]
        else:
            named.append((name, value))
    return {name: t for name, t in named if torch.is_tensor(t)}


def _bound(name, value, old, device) -> dict[str, torch.Tensor]:
    """Each tensor on `device` `value` holds, by each path from `name`, the
    shortest first, through items, attributes, an arena's fields (`view`) and
    its buffer in each field's dtype; none `old` holds by id, which gains each
    object entered, nor a module."""
    out, queue = {}, [(name, value)]
    for name, value in queue:  # breadth first: the walk appends as it goes
        if torch.is_tensor(value):
            if value.device.type == device.type and id(value) not in old:
                out[name] = value
        elif id(value) not in old and not isinstance(value, torch.nn.Module):
            old.add(id(value))
            items = ()
            if isinstance(value, dict):
                items = value.items()
            elif isinstance(value, (list, tuple)):
                items = enumerate(value)
            elif hasattr(value, "fields") and callable(getattr(value, "view", None)):
                dtypes = sorted({f.dtype for f in value.fields}, key=str)
                items = [(f.name, value.view(f.name)) for f in value.fields]
                items += [(f"buf.{t}", value.buf.view(t)) for t in dtypes]
            elif hasattr(value, "__dict__"):
                items = [*vars(value).items(), *_planes(value)]
            queue += [(f"{name}.{key}", item) for key, item in items]
    return out


def _planes(cache) -> list:
    """DeepSeek-V4.1's split FP8 KV `cache` as ATOM's FP8 attention takes it
    (`fp8_attention._split`): each ratio's pool, none at ratio 0, and its
    last layer's ring (`ring`), each its data and its scales, as `planes`;
    and the same bytes uint8, as ATOM passes them to what views or writes
    them: each ratio's pool (`main_view`), paged as its compressor writes it
    (`compressed_rows`), and the ring (`ring_view`); nothing for another
    object."""
    if not getattr(cache, "window_fp8", False) or not hasattr(cache, "ring_view"):
        return []
    from atom.model_ops.attentions.deepseek_v41.fp8_attention import _split

    dim = cache.geometry.head_dim
    scale = torch.float8_e4m3fn if cache.packed else torch.float8_e8m0fnu
    owners = ((None, 0), *cache.geometry.owners)
    main = {r: cache.main_view(o) for o, r in owners}
    ring = cache.ring_view(len(cache.window_sources) - 1)
    planes = {r: _split(raw, dim, scale) for r, raw in main.items()}
    planes["ring"] = _split(ring, dim)
    rows = {r: cache.compressed_rows(o, r)[:2] for o, r in cache.geometry.owners}
    held = ("main_view", main), ("compressed_rows", rows), ("ring_view", ring)
    return [("planes", planes), *held]


def _staging(cache, step) -> dict[str, torch.Tensor]:
    """The pass `step`'s window staging on DeepSeek-V4.1's FP8 `cache`, as
    `planes.prefill_window` splits it (`_STAGING`): each request's ring, then
    the step's rows, on a data and a scale plane, as its staging launch
    writes them (`planes`) and as the FP8 attention reads them (`kv`,
    `fp8_attention._split`), and the rows past the rings, which the step's
    window write fills (`tail`); nothing for another step or cache."""
    source = getattr(step, "prefill_window_staging", None)
    if source is None or not getattr(cache, "window_fp8", False):
        return {}
    from atom.model_ops.attentions.deepseek_v41.fp8_attention import _split
    from atom.model_ops.attentions.deepseek_v41.planes import split_source

    dim, rows = cache.geometry.head_dim, cache.geometry.ring_slots
    rows *= step.cu_seqlens_q.numel() - 1
    size = (rows + step.running_tokens) * (dim + dim // 32)
    if source.numel() < size:
        return {}
    planes = split_source(source[:size], dim)
    typed = _split(planes, dim)
    return {
        f"{_STAGING}.{at}.{i}": plane
        for at, held in (("planes", planes), ("kv", typed))
        for i, plane in enumerate(held)
    } | {f"{_STAGING}.tail.{i}": plane[rows:] for i, plane in enumerate(typed)}


def _cut_from(t, held) -> bool:
    """Whether `t` is a view cut from one of the `held` tensors: inside it, of
    its dtype and layout (`_layout`). `_kv`, taking the tightest of a layout,
    would bind the cut at its own base, where ATOM passes its leaves the tensors
    it was cut from (DeepSeek-V4's slot views of its KV planes, one a state slot)."""
    like = t.dtype, _layout(t.shape, t.stride())
    return any(
        (h.dtype, _layout(h.shape, h.stride())) == like and _inside(t, h) for h in held
    )


def _state(runner, held) -> dict[str, bool]:
    """The names of the `held` tensors that hold per-request state, each also
    as `_kv` names its last layer: the fields of an arena of a request's state
    an entry that the runner holds (DeepSeek-V4's compressor state), and each
    tensor inside the state arena of a metadata builder's cache (`BUILDERS`,
    DeepSeek-V4.1's `cache.state`: its fields, a layer of one, the cursor),
    each to False; and each that holds such an arena past its pages as one
    view (V4.1's `cache.pool`, whose window rings lie in it) to True, as is
    a ring on planes of its own (V4.1's FP8 one, `_planes`, typed or raw).
    A KV registry entry of it caps a point's placements at its slots instead."""
    from atom.model_ops.attentions.pool_layout.entry_arena import SplitEntryMajorArena

    state = []
    for arena in runner.kv_held.values():
        if isinstance(arena, SplitEntryMajorArena):
            state += [p.view(f.name) for p in arena.arenas for f in p.fields]
    at = {(t.data_ptr(), t.shape, t.stride()) for t in state}
    caches = [getattr(getattr(runner, b, None), "cache", None) for b in BUILDERS]
    bufs = [s.buf for c in caches if hasattr(s := getattr(c, "state", None), "buf")]
    named = {
        n: False
        for name, t in held.items()
        if (t.data_ptr(), t.shape, t.stride()) in at
        or any(_inside(t, buf) for buf in bufs)
        for n in (name, f"{name}.{len(t) - 1}" if t.dim() else name)
    }
    rings = {n: True for n in held if n.startswith((f"{_PLANES}.ring.", f"{_RING}."))}
    return (
        {n: True for n, t in held.items() for b in bufs if _inside(b, t)}
        | named
        | rings
    )


def _inside(t, buf) -> bool:
    """Whether `t`'s bytes lie within `buf`'s, of one storage."""
    from torch.multiprocessing.reductions import StorageWeakRef

    if StorageWeakRef(t.untyped_storage()) != StorageWeakRef(buf.untyped_storage()):
        return False
    at = buf.storage_offset() * buf.element_size()
    start = t.storage_offset() * t.element_size()
    end = start + _span(t.shape, t.stride()) * t.element_size()
    return at <= start and end <= at + buf.nbytes


def _function(name: str):
    """The callable a leaf names: `ns.op.overload`, or a lifted `module:qualname`;
    a functional collective waited on, as the in-place one ATOM calls is, on
    this rank's group of the coordinator it was captured on (`_on_coordinator`);
    a lifted collective that takes a group on the one ATOM calls it on
    (`DP_GROUP`), refused when ATOM's group is not known; varargs by position."""
    if ":" in name:
        module, qualname = name.split(":")
        fn, path = importlib.import_module(module), qualname.split(".")
    else:
        namespace, rest = name.split(".", 1)
        fn, path = getattr(torch.ops, namespace), rest.split(".")
    for attr in path:
        fn = getattr(fn, attr)
    if name.startswith(COLLECTIVES):
        if name in DP_GROUP:  # the capture drops the group
            from aiter.dist.parallel_state import get_dp_group

            return functools.partial(fn, group=get_dp_group())
        if ":" in name and "group" in inspect.signature(fn).parameters:
            raise ValueError(f"{name} takes a group no leaf name maps to")
        if name.startswith("_c10d_functional."):
            wait, fn = torch.ops._c10d_functional.wait_tensor, _on_coordinator(name, fn)
            return lambda **kwargs: wait(fn(**kwargs))
    params = list(inspect.signature(fn).parameters) if inspect.isfunction(fn) else []
    kinds = [inspect.signature(fn).parameters[p].kind for p in params]
    if (star := inspect.Parameter.VAR_POSITIONAL) in kinds:
        lead, slot = params[: kinds.index(star)], params[kinds.index(star)]
        return lambda **kw: fn(*map(kw.pop, lead), *kw.pop(slot, ()), **kw)
    return fn


def _on_current_stream(fn):
    """`fn` with each FlyDSL stream it is passed replaced by the stream current
    at its call. A FlyDSL launcher a leaf lifts to takes its stream as an
    argument, which the capture holds as the handle of its device-less stand-in
    (`driverless.Stream`), a count: the main one's, 0, is a device's null
    stream, and kernels launched there run outside the graph that times the
    call, which then captures none of them and times 0."""

    def call(**kwargs):
        # FlyDSL marks its stream type so; aiter builds one from a raw handle
        streams = [k for k, v in kwargs.items() if getattr(v, "_is_stream_param", 0)]
        if streams:
            raw = torch.cuda.current_stream().cuda_stream
            kwargs |= {k: type(kwargs[k])(raw) for k in streams}
        return fn(**kwargs)

    return call


def _on_coordinator(name: str, fn):
    """`fn` on this rank's device group of the aiter coordinator a call's
    `group_name` holds (`tp:0`), whatever torch named that group here; refused
    naming the coordinator when this rank has none by that name."""

    def call(**kwargs):
        from aiter.dist.parallel_state import _groups

        ref = _groups.get(coordinator := kwargs["group_name"])
        if (group := ref and ref()) is None:
            raise ValueError(
                f"{name} on coordinator {coordinator!r}, which rank "
                f"{torch.distributed.get_rank()} does not hold: {sorted(_groups)}"
            )
        return fn(**kwargs | {"group_name": group.device_group.group_name})

    return call


class _Mori:
    """MORI's dispatch or combine leaf `op`, called at MORI's entry point on
    `handle`, the one ATOM builds for the model's MoE (`Stub._mori`), with the
    leaf's arguments, its stated EP width aside. A dispatch reserves rows in
    its peers' buffers and adds the rows each received to a count there; a
    combine reduces onto the last dispatch's routing, copies as many rows as
    the count holds, zeroes it and meets every rank at a barrier. A dispatch
    that follows another before a combine can reserve rows a peer has not
    yet released, and a combine after a combine copies no rows, so a call
    (`__call__`) keeps the leaf's own (`own`) in MORI's order (`before`,
    `after`):

    * a dispatch's call is a round: it, then a combine of its rows from a
      buffer as ATOM's experts write one, of `dtype`, as many rows as the
      dispatch's output, every rank's;
    * a combine's call first fills the count of one dispatch back in
      (`_restore`): the first call's, made at once, and again after a round.
      A combine's own dispatch sends zeros at the handle's format, as many
      rows as the combine's ids, and every copy reduces onto its routing.

    `parts` are the graphs the leaf is timed by, each signed: a combine, its
    calls less the fill alone (`fill`); a dispatch, its rounds less a combine
    of its first copy's rows after the fill (`alone`), plus the fill."""

    def __init__(self, op, handle, dtype):
        self.handle, self.dtype = handle, dtype
        self.combines = op["op"].endswith(".combine")
        # the last dispatch's count; the ids and count a combine restores
        self.received = self.routed = self.out = None
        self.parts = [("combine", 1, self), ("fill", -1, self.fill)]
        if not self.combines:
            self.parts = [("round", 1, self), ("combine", -1, self.alone)]
            self.parts.append(("fill", 1, self.fill))
            self.most = op["out"][0][0]  # the rows a rank receives at most

    def __call__(self, **kwargs):
        self.before(**kwargs)
        self.own(**kwargs)
        self.after(**kwargs)

    def before(self, **kwargs):
        if self.combines:
            self._restore(kwargs)

    def own(self, **kwargs):
        if self.combines:
            self.handle.combine(**self._called(kwargs) | {"indices": self.routed[0]})
        else:
            self._dispatch(kwargs)

    def after(self, **kwargs):
        if not self.combines:
            self._combine(kwargs, kwargs["indices"])

    def alone(self, **kwargs):
        self._restore(kwargs)
        self._combine(kwargs, self.routed[0])

    def fill(self, **kwargs):
        """The count zeroed, as a combine leaves it for the next dispatch."""
        self.received.fill_(0)

    def _dispatch(self, kwargs):
        self.received = self.handle.dispatch(**self._called(kwargs))[-1]
        self.routed = None  # its routing is the one a combine now reduces onto

    def _restore(self, kwargs):
        if self.routed is None:
            sent = self._sent(kwargs) if self.combines else kwargs
            self._dispatch(sent)
            self.routed = sent["indices"], int(self.received)
        self.received.fill_(self.routed[1])

    @staticmethod
    def _called(kwargs) -> dict:
        return {k: v for k, v in kwargs.items() if k != "num_ep_ranks"}

    def _sent(self, kwargs) -> dict:
        """The dispatch whose rows a combine's `kwargs` reduce: its ids, and
        zero bits at the handle's format, a packed one's values packed, its
        scales by their byte size."""
        c, ids = self.handle.config, kwargs["indices"]
        zeros = functools.partial(torch.zeros, device=ids.device)
        scales = None
        if c.scale_dim:
            scales = zeros(len(ids), c.scale_dim, dtype=BITS[c.scale_type_size])
        width = c.hidden_dim // PACKED.get(c.data_type, 1)
        sent = zeros(len(ids), width, dtype=BITS[c.data_type.itemsize])
        return kwargs | {
            "input": sent.view(c.data_type),
            "weights": zeros(ids.shape, dtype=torch.float32),
            "scales": scales,
        }

    def _combine(self, kwargs, indices):
        """A combine onto `indices` of the experts' output for every rank's
        rows, the most a rank receives, at the dispatch's launch counts."""
        c, device = self.handle.config, indices.device
        if self.out is None:
            self.out = torch.zeros(
                self.most, c.hidden_dim, dtype=self.dtype, device=device
            )
        launch = {k: kwargs[k] for k in ("block_num", "warp_per_block") if k in kwargs}
        self.handle.combine(self.out, None, indices, **launch)


def _identity(fn, kwargs, timed=False) -> tuple[list[str], list, float]:
    """`_kernels` of one call of `fn`, memory copies aside, with their grids,
    once two profiles in a row name the same kernels on every rank, at most
    `PROFILES`; refused on every rank together when no two do. Of a call whose
    graph `timed` device work, a profile that recorded none, kernel or copy,
    missed the call and agrees with no other."""
    from compass.engines.atom.bench.ranks import agreed, cpu_group

    last = None
    for _ in range(PROFILES):
        names, grids, ns = _kernels(fn, kwargs)
        kept = [(n, g) for n, g in zip(names, grids) if not n.startswith(COPY)]
        kernels = [n for n, _ in kept]
        seen = None if timed and not names else kernels
        if agreed(int(seen is not None and seen == last), cpu_group()):
            return seen, [g for _, g in kept], ns
        last = seen
    raise ValueError(
        f"no two profiles in a row of {PROFILES} named the same kernels; "
        f"the last named {names}"
    )


def _kernels(fn, kwargs) -> tuple[list[str], list, float]:
    """The kernels one call of `fn` launches, in order, or its memory copies
    when it launches no kernel, each one's grid, and the kernels' device time
    in ns: beside a kernel its memory copies are left out, which the profiler
    records at some calls of a leaf and misses at others; started on every
    rank together (`_together`), once the device has finished `_together`'s
    all-reduce, which would otherwise join the call's kernels. Kineto states
    a launch's grid in the profile's chrome trace alone, so all three are
    read from it; a memory set or copy has no grid. Of a MORI leaf, its own
    call alone, with MORI's order kept around the profile (`_Mori`)."""
    from torch.profiler import ProfilerActivity, profile

    mori = isinstance(fn, _Mori)
    if mori:
        fn.before(**kwargs)
    _together()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        (fn.own if mori else fn)(**kwargs)
        torch.cuda.synchronize()
    if mori:
        fn.after(**kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        prof.export_chrome_trace(f"{tmp}/trace.json")
        events = json.loads(Path(tmp, "trace.json").read_text())["traceEvents"]
    device = [e for e in events if e.get("cat") in DEVICE]
    device.sort(key=lambda e: e["ts"])
    kernels = [e for e in device if not e["name"].startswith(COPY)]
    ns = 1e3 * sum(e["dur"] for e in kernels)
    named = kernels or device
    return [e["name"] for e in named], [e["args"].get("grid") for e in named], ns


def _timed(fn, calls, flush=None) -> tuple[list[float], dict | None]:
    """Each timed replay of one graph of `calls` (`_replay`); of a MORI leaf,
    timed through several graphs (`_Mori.parts`), each replay's signed sum
    over them, and each graph's median by name."""
    if not isinstance(fn, _Mori):
        return _replay(fn, calls, flush), None
    got = {name: (sign, _replay(part, calls, flush)) for name, sign, part in fn.parts}
    times = [sum(sign * t[i] for sign, t in got.values()) for i in range(REPEATS)]
    return times, {name: statistics.median(t) for name, (_, t) in got.items()}


def _replay(
    fn, calls, flush=None, stream=None, warmups=WARMUPS, repeats=REPEATS
) -> list[float]:
    """Each of `repeats` timed replays, past `warmups`, of one graph of
    `calls`, captured on `stream` when given, else on torch's capture
    stream, in ns per call, each started
    on every rank together (`_together`) after one read of `flush` when
    given, outside the timed events, the capture refused on every rank
    when any rank's refused, and nothing it left read by a later one
    (`_contained`), captured once the memory earlier leaves freed is cleared
    (`_release`). Over several ranks, a decode step's graph is captured as
    ATOM captures one, each collective on the buffers it registered. The
    graph registers ATOM's forced-acceptance generators (`_synthetic`) before
    its capture, as the capture registers the default one. Before the
    capture, the first call runs once on the stream it captures on, as ATOM's
    runner warms a graph's stream before it captures: aiter's Mega-MHC grows
    a scratch per stream, and refuses to while that stream captures."""
    from atom.utils import forward_context
    from compass.engines.atom.bench.ranks import cpu_group, refused_together

    registered = cpu_group() is not None and not calls[0][1].context.is_prefill
    if registered:
        from aiter.dist.parallel_state import graph_capture
    graph = torch.cuda.CUDAGraph()
    forward_context._forward_context = calls[0][1]
    with refused_together():
        capture = torch.cuda.graph(
            graph, stream=stream, capture_error_mode="thread_local"
        )
        stream, current = capture.capture_stream, torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            fn(**calls[0][0])
        current.wait_stream(stream)
    _release()  # the capture's own release then has nothing to return
    for generator in _synthetic():
        graph.register_generator_state(generator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with (
            refused_together(),
            graph_capture() if registered else contextlib.nullcontext(),
            _contained(capture),
        ):
            for kwargs, snap in calls:
                forward_context._forward_context = snap
                fn(**kwargs)
    if any("Graph is empty" in str(w.message) for w in caught):
        return [0.0] * repeats
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for i in range(warmups + repeats):
        if flush is not None:
            # read, not written, so the replay writes back no line of it; either
            # way it pushes the graph's kernel arguments, cached between
            # replays, out to HBM, and on MI355X each kernel then waits about
            # 0.3 us longer for them
            flush.max()
        _together()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)
        if i >= warmups:
            times.append(ms * 1e6 / len(calls))
        time.sleep(ms * REST / 1e3)
    return times


def _release() -> None:
    """The caching allocator's free memory returned to the driver, then a wait,
    at most `CLEAR_S`, until the card's VRAM in use falls by it, added to
    `_waited`. The driver clears VRAM a process returns in the background,
    about 31 GiB/s on MI308X, and a memory-bound leaf timed during the clear
    read up to 1.20 of its time after it."""
    used, held = _vram_used(), torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    if used is None:
        return
    target = used - (held - torch.cuda.memory_reserved()) + CLEAR_SLACK
    start = time.monotonic()
    while (over := _vram_used() > target) and time.monotonic() - start < CLEAR_S:
        time.sleep(0.005)
    _waited["s"] += time.monotonic() - start
    _waited["capped"] += over


def _vram_used() -> int | None:
    """The bytes in use on this process's GPU as its driver counts them, or
    None when the process has no GPU in use."""
    from compass.cost.node import PCI

    if not torch.cuda.is_initialized():
        return None
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    return int(Path(PCI, bus, "mem_info_vram_used").read_text())


@contextlib.contextmanager
def _contained(capture):
    """`capture` entered with no garbage collection, and when it fails,
    undone what it leaves behind for later leaves: its stream current, each
    generator in capture, and the capture HIP leaves open on its stream when
    a call invalidated it. A failed capture's graph can sit in a reference
    cycle, and a graph freed during a capture synchronizes the device, which
    ends the process."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        with capture:
            yield
    except BaseException:
        if torch.cuda.current_stream() == capture.capture_stream:
            capture.stream_ctx.__exit__(None, None, None)
        with torch.cuda.stream(capture.capture_stream):
            stuck = torch.cuda.is_current_stream_capturing()
        if stuck:
            _end_capture(capture.capture_stream)
        default = torch.cuda.default_generators[torch.cuda.current_device()]
        for generator in (default, *_synthetic()):
            generator.graphsafe_set_state(generator.clone_state())
        raise
    finally:
        if collecting:
            gc.enable()


def _synthetic() -> list[torch.Generator]:
    """The generators ATOM's forced acceptance draws from, one a device it has
    drawn on (`rejection_sampler._synthetic_generator`): in the bench, the
    leaf's, made by the leaf's eager call before its capture. None before
    ATOM imports its sampler, which has made none then: read where it is
    loaded, not imported, as importing it imports aiter."""
    sampler = sys.modules.get("atom.model_ops.rejection_sampler")
    return list(sampler._SYNTHETIC_GENERATORS.values()) if sampler else []


def _end_capture(stream) -> None:
    """End the capture HIP keeps open on `stream` after its end refused it, by
    beginning and ending an empty one on it, through the HIP runtime this
    process loaded."""
    import ctypes

    maps = Path("/proc/self/maps").read_text().splitlines()
    hip = ctypes.CDLL(next(m.split()[-1] for m in maps if "libamdhip64" in m))
    handle, graph = ctypes.c_void_p(stream.cuda_stream), ctypes.c_void_p()
    if hip.hipStreamBeginCapture(handle, 2) or hip.hipStreamEndCapture(  # relaxed
        handle, ctypes.byref(graph)
    ):
        raise RuntimeError(f"the capture HIP left open on {stream} does not end")
    hip.hipGraphDestroy(graph)


def _together() -> None:
    """Over several ranks, a barrier on the host, then one all-reduce each
    rank's stream waits on, so what is launched next starts on every rank's
    device as on the others': a collective's time holds no peer's lateness."""
    from compass.engines.atom.bench.ranks import cpu_group

    if (group := cpu_group()) is None:
        return
    from aiter.dist.parallel_state import get_world_group

    torch.distributed.barrier(group=group)
    device, flag = get_world_group().device_group, torch.zeros(1, device="cuda")
    torch.distributed.all_reduce(flag, group=device)


def _topk_workspace(name, rows, stride, k, stable, device) -> tuple[torch.Tensor, bool]:
    """The `workspace` aiter's top-k leaf `name` launches with on `device`
    for `rows` rows at row stride `stride` and `k`, as aiter's wrappers build
    it: on the multi-block path, which a prefill takes unless `stable` where
    the device's `topk_use_mulblocks` says so, aiter's cached buffer, zeroed
    once and reset by its kernel after each launch; on the one-block path,
    fresh scratch. With it, whether it is that cached buffer."""
    from aiter.ops import topk

    decode = TOPK_WORKSPACE[name]
    if not (decode or stable) and topk.topk_use_mulblocks(rows, stride):
        size = topk.topk_mb_workspace_size(rows, stride, k, False)
        return topk.get_topk_mb_workspace(device, size), True
    size = topk.topk_ob_workspace_size(rows, stride, k, decode)
    return topk.get_topk_scratch_workspace(device, size), False


def _span(shape, stride) -> int:
    """Elements a view of `shape` and `stride` reaches from its offset."""
    if 0 in shape:
        return 0
    return 1 + sum((n - 1) * s for n, s in zip(shape, stride))


def _room(t) -> int:
    return t.untyped_storage().nbytes() // t.element_size() - t.storage_offset()


def _on_meta(spec: dict | None) -> torch.Tensor | None:
    """A tensor's `spec` on the meta device, the shape and dtype a rule of
    aiter's reads off a call without its bytes; None for none."""
    if spec is None:
        return None
    return torch.empty(spec["shape"], dtype=_dtype(spec["dtype"]), device="meta")


def _spec(t) -> tuple:
    return tuple(t.shape), str(t.dtype), tuple(t.stride())


def _spec_of(spec: dict) -> tuple:
    return tuple(spec["shape"]), spec["dtype"], tuple(spec["stride"])


def _text(spec: dict) -> str:
    return f"{spec['shape']} {spec['dtype']} stride {spec['stride']}"


def _random(spec, device) -> torch.Tensor:
    """A tensor of `spec`'s shape, dtype and stride, random over its span when
    floating, else zero: an integer one may index a dimension of one. Packed
    fp4, which no cast reaches, takes random bytes: every e2m1 code is finite."""
    dtype = _dtype(spec["dtype"])
    n = _span(spec["shape"], spec["stride"])
    if dtype == torch.float4_e2m1fn_x2:
        flat = torch.randint(256, (n,), dtype=torch.uint8, device=device).view(dtype)
    elif dtype.is_floating_point:
        flat = torch.randn(n, device=device).mul_(0.1).to(dtype)
    else:
        flat = torch.zeros(n, device=device, dtype=dtype)
    return flat.as_strided(spec["shape"], spec["stride"])


def _uva_rows(gather, ids, c) -> None:
    """`ids` ([layers, tokens, heads]) filled with row indices drawn uniformly
    within each layer's shard of the UVA `gather` (each shard's first row and
    the row past it), copy `c`'s own draw, on the host: a hash spreads a
    head's ids uniformly over its rows, and a shard is a run of whole heads'
    rows, far past any TLB's reach."""
    seed = torch.Generator().manual_seed(SEED + c)
    for layer, (*_, start, end) in enumerate(gather._shards):
        ids[layer].copy_(torch.randint(start, end, ids[layer].shape, generator=seed))


def _pageable(op) -> str | None:
    """The path of the first argument of `op` the capture states ATOM keeps in
    pageable host memory: a copy's (`COPIES`), or any other's but a 0-dim one."""
    copy = op["op"].startswith(COPIES)
    for path, spec in _specs(op["args"]):
        if spec.get("pageable") and (copy or spec["shape"]):
            return path
    return None


def _host(spec, pinned) -> torch.Tensor:
    """`spec` on the host, drawn as `_random` draws it, in pinned memory when
    `pinned`: a CUDA graph replays a copy from pinned memory only, and one
    with memory ATOM keeps pageable refuses first (`_pageable`)."""
    drawn = _random(spec, "cpu")
    out = torch.empty_strided(
        drawn.shape, drawn.stride(), dtype=drawn.dtype, device="cpu", pin_memory=pinned
    )
    return out.copy_(drawn)


def _bounds(op, path) -> tuple:
    """The slot of the row bounds of V4.1's index plane at `op`'s `path`
    (`PAGE_WIDE`, `PACKED_ROWS`), "" where it holds none; and where its rows
    are packed in one flat run, one dimension or rows 0 apart, the slots of
    their starts and of a block's rows, else None."""
    bound, plane = PAGE_WIDE.get(op["op"], ("", ""))[:2]
    bound = bound if path == plane and plane.endswith("logits") else ""
    bound, starts, block = PACKED_ROWS.get((op["op"], path), (bound, None, None))
    spec = op["args"][path] if bound else {"shape": []}
    flat = len(spec["shape"]) < 2 or not spec["stride"][0]
    return (bound, starts, block) if flat else (bound, None, None)


def _scores(plane, ends, spec, starts=None, run=0) -> None:
    """`plane`'s columns below each row's bound in `ends` drawn as an
    activation of `spec` is (`_random`), or of packed rows the first `run`
    elements of its flat run from each row's start in `starts` up to its
    bound; the rest as they were."""
    if starts is not None:  # +1 where a row starts, -1 where it ends
        run = min(run, _room(plane))  # an aligned run past a buffer's end
        edges = torch.zeros(run + 1, dtype=torch.int32, device=plane.device)
        for at, by in ((starts, 1), (starts + ends, -1)):
            at = at.reshape(-1).long().clamp(0, run)
            edges.index_add_(0, at, torch.full_like(at, by, dtype=torch.int32))
        below = edges.cumsum(0, dtype=torch.int32)[None, :run] > 0
        plane = plane.as_strided((1, run), (run, 1))
        spec = {**spec, "shape": [1, run], "stride": [run, 1]}
    else:
        below = torch.arange(plane.shape[-1], device=plane.device) < ends.reshape(-1, 1)
    drawn = _random(spec, plane.device)
    plane.copy_(torch.where(below, drawn, plane))


def _reached(ends, width) -> list[int]:  # each row's columns below its bound
    return ends.reshape(-1).clamp(0, width).tolist()


@functools.lru_cache(maxsize=CALLS)
def _stairs(reach, stride, span, itemsize, llc) -> tuple:
    """`CALLS` copies of a plane whose rows read `reach` columns `stride` apart,
    a view `span` elements of `itemsize` bytes, none reading another's, in the
    fewest buffer bytes: copy c in buffer `c div p`, `c mod p div k` steps and
    `c mod k` bands past its start, each a `WEIGHT_ALIGN` multiple. A step
    passes the rows up to the last widest and the columns the widest row past
    them reads, its drift, so a stair of copies a step apart reads each one's
    widest rows beside the narrower ones of those above; a band is as wide as
    the widest row and its stair's drifts. A stair's buffer holds at most twice
    `COLD` times the cache. Returns p, k, step, band and a buffer's elements."""
    unit, top = max(WEIGHT_ALIGN // itemsize, 1), max(reach)
    q = len(reach) - reach[::-1].index(top)  # past the widest rows
    step = -(-(q * stride + max(reach[q:], default=0)) // unit) * unit
    laid = []
    for a in range(1, CALLS + 1 if q < len(reach) else 2):  # copies a stair
        band = -(-((a - 1) * (step - q * stride) + top) // unit) * unit
        k = stride // max(band, 1) or int(a == 1)
        held = (a - 1) * step + (k - 1) * band + span
        if not k or a > 1 and held * itemsize > 2 * COLD * llc:
            break
        laid.append((-(-CALLS // (a * k)) * held, a * k, k, step, band, held))
    return min(laid)[1:]


def _clone(t) -> torch.Tensor:
    """`t` on storage of its own, its span copied, its shape and stride kept."""
    n = _span(t.shape, t.stride())
    flat = t.as_strided((n,), (1,), t.storage_offset()).clone()
    return flat.as_strided(t.shape, t.stride())


def _deep(x, memo, clones=None):
    """`x` with every tensor it reaches through dataclasses, ATOM objects,
    dicts and lists cloned, aliases kept; with `clones`, a tensor whose bits
    have not changed since the last clone of its live view takes that clone:
    an uninitialised buffer's NaNs equal nothing by value."""
    if id(x) in memo:
        return memo[id(x)]
    if torch.is_tensor(x):
        key = x.data_ptr(), x.shape, x.stride(), x.dtype
        twin = None if clones is None else clones.get(key)
        bits = BITS.get(x.element_size(), x.dtype)
        if twin is None or not torch.equal(twin.view(bits), x.view(bits)):
            twin = _clone(x)
        memo[id(x)] = twin
        if clones is not None:
            clones[key] = twin
    elif isinstance(x, dict):
        memo[id(x)] = {k: _deep(v, memo, clones) for k, v in x.items()}
    elif isinstance(x, list):
        memo[id(x)] = [_deep(v, memo, clones) for v in x]
    elif dataclasses.is_dataclass(x) or type(x).__module__.startswith("atom.utils"):
        if not hasattr(x, "__dict__"):
            return x
        memo[id(x)] = twin = copy.copy(x)
        vars(twin).update({k: _deep(v, memo, clones) for k, v in vars(x).items()})
    else:
        return x
    return memo[id(x)]


def _moe(model) -> list:
    """The `(experts, top-k)` of each MoE layer `model` holds."""
    return sorted(
        {
            (m.global_num_experts, m.top_k)
            for m in model.modules()
            if hasattr(m, "global_num_experts")
        }
    )


def _own(module):
    """The tensors `module` holds itself: attributes, parameters and buffers."""
    held = [*vars(module).values(), *module._parameters.values()]
    return [t for t in [*held, *module._buffers.values()] if torch.is_tensor(t)]


def _fill(held, device) -> None:
    """`held`'s meta parameters moved to `device` and filled as ATOM's
    `--load_dummy xavier` fills a model's: a module's, or the meta tensors an
    object that is no module holds itself, by attribute. V4.1's `FusedRoute`
    holds its gate's selection bias, and its kernel, reading that at a meta
    tensor's address, 0, faulted on the card."""
    if not isinstance(held, torch.nn.Module):
        own = getattr(held, "__dict__", {})
        meta = {n: t for n, t in own.items() if torch.is_tensor(t) and t.is_meta}
        if meta:
            holder = torch.nn.Module()
            for name, t in meta.items():
                holder.register_parameter(name, torch.nn.Parameter(t, False))
            _fill(holder, device)
            own.update(holder._parameters)
        return
    meta = [
        (m, n, p)
        for m in held.modules()
        for n, p in m._parameters.items()
        if p is not None and p.is_meta
    ]
    if not meta:
        return
    from atom.model_loader.loader import initialize_dummy_weights

    for m, n, p in meta:
        t = torch.empty_like(p, device=device)
        m._parameters[n] = torch.nn.Parameter(t, requires_grad=False)
    initialize_dummy_weights(held, "xavier")


def _bind_peer_embedding(draft, device):
    """V4.1 DSpark's `PeerEmbedding`, which its draft binds on its first eager
    draft step (`_bind_embedding`), a step no measurement runs: bound to the
    draft as a capture binds it, every shard's address this rank's own
    (`driverless.PeerView`, no handle exchange). Its leaf then reads each
    anchor's row from this rank's shard, in its own HBM rather than a peer's
    across the fabric: the same rows and bytes, not the remote latency.

    The bench builds the drafter's parameters on the meta device, whose
    `data_ptr` is 0, and a `PeerEmbedding` takes its embedding's address
    once, as it binds: the rows are filled on `device` first (`_fill`), or
    each read of the leaf faults on the card and its measuring process dies."""
    from atom.model_ops import peer_embedding
    from compass.engines.atom.capture import driverless

    _fill(draft.embed, device)
    with patch.object(peer_embedding, "PeerView", driverless.PeerView):
        draft._embed_peer = peer_embedding.PeerEmbedding(draft.embed, None)
    return draft._embed_peer


def _module_copy(module):
    """`module` with its own tensors, parameters and buffers cloned."""
    twin = copy.copy(module)
    for name, value in vars(module).items():
        if torch.is_tensor(value):
            vars(twin)[name] = _clone(value)
        elif name in ("_parameters", "_buffers"):
            vars(twin)[name] = {
                k: v if v is None else _clone(v) for k, v in value.items()
            }
    return twin


def _stateful(held) -> bool:
    return bool(getattr(held, "per_request_state", False))


def _fields(held):
    for name, value in vars(held).items() if held is not None else ():
        if torch.is_tensor(value) and value.dim():
            yield name, value


def keys(config, run: dict):
    """`point_key` of a point measured under `config` on the platform `run`
    reads: `key(shape, context, leaf, collective=False, reach=None)`."""
    from compass.cost.artifacts.keys import keyed_platform, platform_of
    from compass.cost.artifacts.publishing import run_fields

    fields = run_fields(run)
    platform = platform_of(fields["device"], run["stack"], run["ptl"])
    stated = {"model": fields["model"], "source_root": fields["source_root"]}
    stated |= keyed_platform(Kind.OP_MEASUREMENT, platform)
    return functools.partial(point_key, stated, layout_of(config))


def layout_of(config) -> dict:
    """The parallel layout `config` resolves, as a key states it."""
    from compass.cost.artifacts.keys import LAYOUT
    from compass.engines.atom.run.memory import key_fields

    return {k: v for k, v in key_fields(config).items() if k in LAYOUT}


def at_reach(reach, shape, op) -> str | None:
    """The digest of the reach table `reach` where the leaf `op` draws its
    expert ids at it at `shape`: a decode point of a leaf of the target's that
    takes its layer's expert mask (`EXPERT_MASK`), aiter's fused MoE, which
    there is only under expert parallelism; else None."""
    if reach is None or shape.phase != "decode" or op.get("drafted"):
        return None
    return reach.digest if isinstance(op["args"].get(EXPERT_MASK), dict) else None


def _reach_table() -> Reach | None:
    """The reach table `REACH` names, None where it names none."""
    path = os.environ.get(REACH)
    return Reach(Path(path).read_text()) if path else None


def _reach(runner, moe) -> Reach | None:
    """`_reach_table`, refused where the runner's MoE layers run under expert
    parallelism and the table states another model, routing `moe` (`_moe`),
    EP width or drafts."""
    if (reach := _reach_table()) is None:
        return None
    from compass.cost.records import _file_digest

    ep = sorted(
        {m.ep_size for m in runner.model.modules() if getattr(m, "use_ep", False)}
    )
    if ep:
        if len(moe) > 1:
            raise ValueError(
                f"the model's MoE layers route (experts, top-k) {moe}, and a "
                "reach table states one"
            )
        [(experts, top_k)] = moe
        spec = getattr(runner.config, "speculative_config", None)
        reach.check(
            model=_file_digest(runner.config.model, "config.json"),
            experts=experts,
            top_k=top_k,
            ep=ep[0] if len(ep) == 1 else ep,
            drafts=spec.num_speculative_tokens if spec else 0,
        )
    return reach


def _stored(store, at, shape) -> dict:
    """The point `store` holds at `at`, asked at `shape`: with the asking
    shape's micro-batch mark alone, since the point's key holds no TBO switch
    and a store may hold it from before records kept one."""
    entry = store.read(at)
    point = json.loads(entry.read_member("point", entry.topology.ranks()[0], "json"))
    point.pop("micro_batch", None)
    return point | ({"micro_batch": True} if shape.micro_batch else {})


def publish(store, key, config, run: dict, command: str, results, out: Path, held=()):
    """Write `held`, points `store` held, and `results` to ``ops.jsonl`` in
    `out`, each with its store token and `config`'s layout, and each measured
    one of `results` to `store` at its `key`; one another process published
    after it was planned is held as `store` holds it, in its place in
    `results` too, and named."""
    from compass.cost.artifacts.publishing import conditions, ranks, run_fields
    from compass.engines.atom.run.step_grid import keyed

    readings = conditions(
        {**run_fields(run), "engine_config": keyed(config)}
        | {k: run[k] for k in ("stack", "host_key", "ptl")}
    )
    roots = roots_for({"atom": "atom", "aiter": "aiter"})
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    layout = layout_of(config)
    with (out / "ops.jsonl").open("w") as lines:
        for n, record in enumerate([*held, *results]):
            point = record["shape"], record["context"], record["leaf"]
            at = key(*point, "exchange" in record, record.get("reach"))
            if n >= len(held) and "refused" not in record:
                body, every = json.dumps(record).encode(), ranks(at)
                try:
                    store.publish(
                        at,
                        provenance=Provenance(command, now, roots),
                        topology=every[0].topology,
                        conditions=readings,
                        gates=GateState.of(),
                        members={member_name("point", r, "json"): body for r in every},
                    )
                except ArtifactRefusal as refusal:
                    if refusal.rule is not Rule.IMMUTABLE:
                        raise
                    if not store.directory_for(at).exists():
                        raise
                    record = _stored(store, at, _marked(record))
                    results[n - len(held)] = record
                    print(
                        f"{record['op']} at {record['shape']}, context "
                        f"{record['context']}: held, another process published "
                        f"it first ({at.token()})",
                        flush=True,
                    )
            line = record | {"token": at.token(), "layout": layout}
            lines.write(json.dumps(line) + "\n")


#: A ladder keeps a value only this many times the last it kept, and the largest.
LADDER_STEP = 1.25
#: A ragged decode point's rows' mean is a whole number of these parts of their
#: max. At 16, MI308X decode attention at 6 rows and 212k tokens read 5.5% off
#: its neighbours at a mean of 438 permille, past `fit ops`'s 5%.
GRID = 32
#: How far the line through a decode point's two neighbours may price it off its
#: measured cold time, over that time as `fit ops` reads a held-out error, when
#: the three launched one kernel, before the plan halves the gaps either side;
#: and how far a gap's ends' cold times may differ, over the lower, before the
#: plan halves it where the leaf's kind steps (`_apart`). A collective's point
#: over its message bytes is read as a decode one.
BENDS = 0.05


def plan(store, key, config, run, args, command: str, out: Path, atom_args=()) -> None:
    """Measure the points the steps of `--plan`'s record directories call for,
    round by round, numbered on from the last round `out` holds, and after
    each round write every point held, a measured one with its store token, to
    plan.jsonl in `out`; an expert leaf's decode points drawn at the reach
    table `REACH` names, where it names one (`at_reach`); each on a runner
    whose KV pool is as large as the records' (`POOL`)."""
    from compass.cost.artifacts import ArtifactRefusal
    from compass.engines.atom.capture.forward import decode
    from compass.engines.atom.runner.overrides import schedulable_ladder

    steps, reach = parts(args.plan, config), _reach_table()
    pool = _ran_on(args.plan)
    # a drafter's own shapes, past their steps' or a split step's whole one,
    # and the outputs and parts its graphs are read at: a leaf a decode's width's graphs hold is that width's point,
    # and a prefill's family (`_family`) states no W, so a leaf its step's
    # graphs hold is the step's. G and W are None or a count
    own, draft_lines = defaultdict(set), {}
    for line, reads in steps:
        target = None if reads[0][0] else reads[0][1]
        for part, shape, output, draft in reads:
            if part and shape != target:
                own[shape].add((output, draft))
            if part == DRAFT:
                draft_lines.setdefault(shape, (line, set()))[1].add(output)
    steps = [(reads[0][1], line) for line, reads in steps if not reads[0][0]]
    contexts = [
        c for s, line in steps if s.phase == "decode" for c in _rows(line, s.seqs)
    ]
    if not contexts:
        raise ValueError("the --plan records hold no decode step to read contexts of")
    ragged = any(
        _mean(line, s.seqs) < PERMILLE for s, line in steps if s.phase == "decode"
    )
    # the ladder at the drafts each decode step verifies: a producer's, none
    verifies = dict.fromkeys(s.verifies for s, _ in steps if s.phase == "decode")
    ladder = schedulable_ladder(config)
    rungs = [decode(r)._replace(verifies=v) for v in verifies for r in ladder]
    graphs, done, tried = {}, {}, set()
    prefills, cached, step_tokens = set(), defaultdict(list), defaultdict(set)
    for s, line in steps:
        if s.phase == "prefill":
            prefills.add(s)
            cached[s.seqs] += _cached(line)
            step_tokens[s.seqs].add(s.tokens)
    # one that is a step's shape too is measured whole, as that step's
    own = {s: outputs for s, outputs in own.items() if s not in prefills}
    # a decode step stating G: the leaves its width's graphs lack, those that
    # hold G among them, at its shape; a run prices the others at the width.
    # Both ordered as found, not by a per-process string hash
    gathered = dict.fromkeys(
        s for s, _ in steps if s.phase == "decode" and s.gathered is not None
    )
    apart = dict.fromkeys([*own, *gathered])
    # first, so a graph only `trace ops --population` traces refuses before any
    # point; the rungs too, which a decode's drafter's leaf below may join
    widths = {
        decode(s.seqs)._replace(verifies=s.verifies)
        for s in apart
        if s.phase == "decode"
    }
    shapes = prefills | set(apart) | widths | set(rungs)
    _load(store, config, args.store, shapes, graphs, None, atom_args, args.plan, own)
    for s in apart:
        if s.phase == "prefill":
            prefills.add(s)
            continue
        width = graphs[decode(s.seqs)._replace(verifies=s.verifies)]
        graphs[s] = {sig: leaf for sig, leaf in graphs[s].items() if sig not in width}
    # a leaf of a drafter's graphs is a point at each shape a run asks it at
    # (`_drafter_at`), its later passes' under DP among them: a prefill's at
    # their G, a decode's at their batch and G; and at its own shape only
    # while its target runs it too or a run asks it there; a rung keeps each
    # leaf, and a decode's own shape holds none its width does (above): such
    # a leaf moves as its drafter's graph holds it
    moved = {}  # ordered as found, not by a per-process string hash
    for s, (line, outputs) in draft_lines.items():
        if line.get("draft_moe_rows") is None:  # no DP gather, no other G
            continue
        try:  # a step whose drafter's graph is missing is refused by a run too
            drafter = leaves_at(store, config, s, None, {(o, True) for o in outputs})
        except ArtifactRefusal:
            continue
        held = {} if s in rungs else graphs.get(s, {})
        for sig, (op, _) in drafter.items():
            ats = [at for _, at in _drafter_at(s, op, line, config)] or [s]
            leaf = held.get(sig, drafter[sig])
            if s not in ats and leaf[0].get("drafted"):
                held.pop(sig, None)
            for at in ats:
                if at != s:
                    graphs.setdefault(at, {})[sig] = leaf
                    moved[at] = None
    prefills |= {s for s in moved if s.phase == "prefill"}
    # a run resumed into `out` keeps the rounds an earlier one wrote there
    rounds = [int(d.name[5:]) for d in out.glob("round*") if d.name[5:].isdigit()]
    first, layout = max(rounds, default=-1) + 1, layout_of(config)

    def measure_round(want, n):
        dependent = _dependent(done.values())
        _load(store, config, args.store, {s for s, _ in want}, graphs, None, atom_args)
        todo = []
        for (shape, context), families in want.items():
            found = {}
            for sig, (op, instances) in graphs[shape].items():
                fam = _family(shape, context, op["op"], sig, dependent)[0]
                if (
                    (str(shape), context, sig) in done
                    or families
                    and fam not in families
                ):
                    continue
                drawn = at_reach(reach, shape, op)
                at = key(shape, context, sig, exchange(op) is not None, drawn)
                if store.directory_for(at).exists():
                    done[str(shape), context, sig] = _stored(store, at, shape)
                else:
                    found[sig] = op, instances
            todo += [(shape, context, found)] if found else []
        print(f"round {first + n}: {sum(len(f) for *_, f in todo)} points to measure")
        gpus = len(run["device"])
        # round 0 cuts: `_dependent` reads its points for which kinds move
        env = {RAGGED: "1"} if ragged and n else {}
        with patch.dict(os.environ, env | ({POOL: str(pool)} if pool else {})):
            results = _measured(config, todo, args.llc_mib << 20, gpus)
        (into := out / f"round{first + n}").mkdir()
        publish(store, key, config, run, command, results, into)
        done.update((_point(r), r) for r in results)
        with (out / "plan.jsonl").open("w") as lines:
            for r in done.values():
                if "refused" not in r:  # a refused point is not in the store
                    point = r["shape"], r["context"], r["leaf"], "exchange" in r
                    at = key(*point, r.get("reach"))
                    r = r | {"token": at.token(), "layout": layout}
                lines.write(json.dumps(r) + "\n")

    decodes = [
        *rungs,
        *sorted({s for s in [*own, *moved, *gathered] if s.phase == "decode"}, key=str),
    ]
    measure_round(
        {(s, c): None for s in decodes for c in (min(contexts), max(contexts))}, 0
    )
    dependent, want = _dependent(done.values()), defaultdict(set)
    for shape in decodes:
        for sig, (op, _) in graphs[shape].items():
            if dependent.get(op["op"], True) and not exchange(op):
                for c in _ladder(contexts):
                    means = _means(shape.tokens) if ragged else []
                    for at in [c, *((c, m) for m in means)]:
                        fam = _family(shape, at, op["op"], sig, dependent)[0]
                        want[shape, at].add(fam)
    # each rung's routed leaves at each count of real rows its steps' MoE ran
    # (`_real`) and at one row's tokens, at the least context unless their kind
    # depends on it: a leaf round 0 routed whose ids are all the rows its MoE
    # runs, not a drafter's. A ladder's points read over `fit ops`' 5% off the
    # line through their neighbours, the time bending under one kernel
    if routed := [(k, r) for k, r in done.items() if r.get("routing")]:
        dp = config.parallel_config.data_parallel_size
        spec = config.speculative_config
        row = (spec.num_speculative_tokens if spec else 0) + 1
        real = defaultdict(set)
        for s, line in steps:
            if s in rungs and (n := _real(line)):
                real[s].add(n)
        for (text, context, sig), r in routed:
            shape = _shape(text)
            tokens = row if shape.verifies is None else shape.verifies + 1
            full = dp * shape.tokens * tokens
            op = shape in real and graphs[shape][sig][0]
            if not op or routed_rows(op) != full or op.get("drafted"):
                continue
            if context != min(contexts) and not dependent.get(r["op"], True):
                continue
            for n in sorted({tokens, *real[shape]}):
                if n < full:
                    at = shape._replace(real=n)
                    graphs.setdefault(at, {})[sig] = graphs[shape][sig]
                    fam = _family(at, context, r["op"], sig, dependent)[0]
                    want[at, context].add(fam)
    seen = defaultdict(dict)
    for shape in sorted(prefills, key=str):  # G and W are None or a count
        for sig, (op, _) in graphs[shape].items():
            fam, tokens = _family(shape, None, op["op"], sig, dependent)
            # `fit ops` keeps a drafter's pass's G from its step's
            apart = fam, shape in moved
            seen[apart].setdefault(tokens, (shape, op["op"], sig))

    def cached_ladder(top_only: bool) -> dict:
        """The points of each prefill family over its rows' cached tokens, of
        a kind `_dependent` reads as depending on context: only the most, its
        reading's far end, while the kind has no cached point to read. None whose
        first row, the cached tokens and its share of the token count, holds
        more than `max_model_len` tokens, a row ATOM's runner cannot take."""
        dependent, want = _dependent(done.values()), defaultdict(set)
        for at in seen.values():
            for tokens in _ladder(at):
                shape, op, sig = at[tokens]
                ladder = _ladder(cached[shape.seqs])
                room = config.max_model_len - -(-shape.tokens // shape.seqs)
                for c in ladder[-1:] if top_only else ladder:
                    fam = _family(shape, c, op, sig, dependent)[0]
                    if c and c <= room and _cut(fam):
                        want[shape, c].add(fam)
        return want

    for (fam, *_), at in seen.items():
        for tokens in _ladder(at):
            want[at[tokens][0], None].add(fam)
    for point, fams in cached_ladder(top_only=True).items():
        want[point] |= fams
    n, spec = 1, config.speculative_config
    drafts = spec.num_speculative_tokens if spec else 0
    while want:
        measure_round(want, n)
        n += 1
        want = cached_ladder(top_only=False) if n == 2 else {}
        dependent = _dependent(done.values())
        families = _families(done.values(), dependent)
        want = want or _densify(families, tried, step_tokens, dependent, drafts)
        want = want or _filled(families, tried, config.max_model_len)
    kinds = Counter(r["op"] for r in done.values() if "refused" not in r)
    print(json.dumps({"points per leaf kind": dict(kinds.most_common())}, indent=1))
    print(f"{sum(kinds.values())} of {len(done)} points measured in {n} rounds")


def _coverage_main(argv: list[str], atom_args: list[str]) -> dict:
    from compass.engines.atom.bench import ranks
    from compass.engines.atom.bench.measure import atom_config
    from compass.engines.atom.capture import driverless

    p = argparse.ArgumentParser(prog=f"{PROG} --coverage")
    p.add_argument("--coverage", action="append", required=True, metavar="RECORD")
    p.add_argument("--store", required=True, help="the artifact store's root")
    p.add_argument("--out", required=True, help="the --plan run's --out")
    args = p.parse_args(argv)
    out = Path(args.out)
    lines = (out / "plan.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    store = ArtifactStore(args.store)
    arch = json.loads((out / "run.json").read_text())["device"][0]["arch"]
    driverless.declared(arch)
    # aiter resolves its arch and fp8 dtype at import; the config holds the dtype.
    driverless.import_aiter_on(arch)
    config = atom_config(atom_args)
    ranks.layout(config)
    _eager(config)
    names = args.coverage
    return coverage(store, args.store, config, names, records, arch, atom_args)


def _eager(config) -> None:
    """Refuse `config` unless ATOM runs it eager: `trace ops` captures and keys
    every `op_graph` eager, so a graph-mode key names no graph it publishes."""
    if not config.enforce_eager:
        raise ValueError(
            "ATOM's arguments run the model in CUDA graphs, and trace ops "
            "publishes eager op_graphs only; measure with --enforce-eager"
        )


def coverage(store, root, config, names, records, arch, atom_args=()) -> dict:
    """How the measured points among `records` cover the steps of the record
    directories `names`, each micro-batch of a step its DP group split under
    two-batch overlap a step, and under a drafter its drafter's parts at the
    whole step another (`parts`): the steps and those covered by phase and by part
    (`parts`), and per leaf kind, a drafter's prefixed as a run names its
    terms, the steps it left out by why. A step is covered when each leaf of
    each of its parts' `op_graph`s lies on a point or between two of one
    kernel (`_bracket`): a
    decode leaf of a kind that depends on context over its rows' lowest to
    highest context (`_rows`), any other decode leaf at its width, a prefill
    leaf at its tokens, and one of a kind that depends on context over its
    rows' cached tokens too (`_bracket_cached`); and `fit ops`' price list of
    `records` prices it at the step, as `compass run --coverage` asks it, a
    drafter's leaf under DP at each batch and G a run asks it at
    (`_drafter_at`), a target's MORI leaf at a step stating G at the most
    tokens a rank of its group ran (`group_max_tokens`), and its DP group's
    exchanges (`DP_GROUP`) at the rows each rank sent (`group_rows`), in the
    family of their split (`exchange.at_rows`), where its line states them. A
    decode leaf is read at the rows it ran, its shape's T: of a drafter's own
    decode shape past its step's, a leaf its width's graphs hold at that
    width, as `--plan` measures it. A prefill leaf is asked at the B it ran,
    its shape's W where it leads with that and not with its T or B, and at
    either where W is its T too (`fit.ops.ran_counts`). The graphs are
    `arch`'s; a part's graph
    the store does not hold leaves the step out, by its refusal."""
    from compass.cost.artifacts import ArtifactRefusal
    from compass.cost.provenance import Refusal
    from compass.engines.atom.capture.forward import decode
    from compass.pricing.op.fit.ops import PriceList, fit, held_out, ran_counts
    from compass.pricing.op.op_graph import band, counted_rows

    steps = parts(names, config)
    dependent = _dependent(records)
    held_out(params := fit([r for r in records if "refused" not in r]))
    listed = PriceList(params)
    axes, cuts = {}, defaultdict(dict)
    for fam, points in _families(records, dependent).items():
        axes[fam] = [p[0] for p in points], [p[1] for p in points]
        if cut := _cut(fam):
            cuts[cut[0]][cut[1]] = axes[fam]
    report, out, by_part = defaultdict(Counter), defaultdict(Counter), {}
    targets = {shape for _, reads in steps for part, shape, *_ in reads if not part}
    _load(store, config, root, targets, {}, arch, atom_args, names)

    @functools.cache
    def families(shape, output, draft, own):
        try:  # a target's graph at output as `graph` reads it by default
            which = [output, draft] if draft else []
            region = graph(store, config, shape, arch, *which)["region"]
            width, held = shape, {}
            if own:  # a drafter's own decode shape, past its step's
                width = decode(shape.seqs)._replace(verifies=shape.verifies)
                held = leaves_at(store, config, width, arch)
        except ArtifactRefusal as refused:
            return refused.what
        return [
            (op["op"], *_family(at, None, op["op"], sig, dependent), op, at)
            for sig, (op, _) in leaves(region).items()
            for at in [width if sig in held else shape]
        ]

    for line, reads in steps:
        whys, rows = {}, counted_rows((q, c) for q, c, _ in line["rows"])
        for part, shape, output, draft in reads:
            by_part.setdefault(part, Counter())["steps"] += 1
            decoding, before = shape.phase == "decode", len(whys)
            mean, top = band(line["rows"], decoding)
            own = part == DRAFT and decoding and shape != reads[0][1]
            if isinstance(found := families(shape, output, draft, own), str):
                whys[f"{part}op_graph"], found = found, []
            for name, fam, tokens, op, at in found:
                asked = _drafter_at(at, op, line, config) if part == DRAFT else []
                if asked and (moved := asked[0][1]) != at:
                    # a family names G: a decode's its shape, a prefill's
                    # whether its shape states one
                    at = moved
                    fam, tokens = _family(at, None, name, signature(op), dependent)
                # a target at a G: its group's most tokens, after its real rows
                stated = not part and at.gathered is not None
                peak = line.get("group_max_tokens") if stated else None
                group = None if part else line.get("group_rows")
                tail = (
                    () if peak is None and group is None else (None, peak, rows, group)
                )
                if peak is not None and name.startswith(MORI):  # at its largest rank
                    sig = signature(op)
                    fam, tokens = _family(at, None, name, sig, dependent, peak)
                if group and name in DP_GROUP:  # at the rows its ranks sent
                    sig = signature(at_rows(op, group))
                    fam, tokens = _family(at, None, name, sig, dependent)
                bound = (*at[:4], mean, top, *tail)
                if decoding:  # its max, then its mean over T, as `OpGraphBackend` asks
                    total = sum(r[1] for r in line["rows"])
                    bound = (*at[:2], at.tokens, at.gathered, top, total / at.tokens)
                    bound += (None if part else _real(line), peak, rows, group)
                elif asked:  # a prefill's drafter's leaf at each bound a run asks
                    each = [(*b, mean, top) for b, _ in asked]
                    bound = each if each[1:] else each[0]
                elif at.width:  # a padded prefill's leaf at each B it may have run
                    ran = ran_counts(str(at), op)
                    each = [(*at[:2], n["B"], *bound[3:]) for n in ran]
                    bound = each if each[1:] else each[0]
                moves = dependent.get(name, True)
                cut = _cut(fam)
                if cut and cut[0] in cuts:
                    at, (lo, hi) = cuts[cut[0]], _cached(line)
                    why = (
                        "a cached row, measured on fresh rows only"
                        if hi and at.keys() == {0}
                        else _bracket_cached(at, tokens, lo, hi)
                    )
                elif fam not in axes:
                    why = "no measured point"
                elif decoding and not _exchanged(fam):
                    why = _bracket(*axes[fam], *_rows(line, at.tokens)) if moves else ""
                else:
                    why = _bracket(*axes[fam], tokens, tokens)
                if not why and isinstance(
                    got := listed.price((op, bound, None)), Refusal
                ):
                    why = re.sub(r"\d+", "#", got.reason.split(": ")[1])
                if why:
                    whys[part + name] = why
            by_part[part]["covered"] += len(whys) == before
        report[reads[0][1].phase].update(steps=1, covered=not whys)
        for name, why in whys.items():
            out[name][why] += 1
    total = sum(report.values(), Counter())
    return {
        "steps": total["steps"],
        "covered": total["covered"],
        "share": total["covered"] / max(total["steps"], 1),
        "by phase": {phase: dict(c) for phase, c in report.items()},
        "by part": {part.strip() or "target": dict(c) for part, c in by_part.items()},
        "left out, by leaf kind": {k: dict(v) for k, v in sorted(out.items())},
    }


def parts(names, config) -> list:
    """Each step of the record directories `names`, as `--plan` reads them, and
    the graphs a run prices it from, `(part, shape, output, draft)` each, its
    part as the run prefixes its terms: its target's; under a speculative
    drafter its drafter's at the shape `trace ops --population` traces it, of
    a step that samples or not; and a block drafter's draft-KV pass's on a
    step that samples, at the step's shape. A two-batch-overlap micro-batch
    reads its target alone; under a drafter its step, listed before both,
    reads no target, only the drafter's parts at the whole step."""
    from compass.pricing.op.capture import population_steps

    spec, steps = getattr(config, "speculative_config", None), []
    drafts = spec.num_speculative_tokens if spec else 0
    held = population_steps(names, config.enable_tbo, drafters=True, run_drafts=drafts)
    for shape, line in held:
        if steps and line is steps[-1][0]:  # the drafter's own shape, past its step's
            reads = steps[-1][1]
            reads[1:2] = [(DRAFT, shape, *reads[1][2:])] if spec else []
            continue
        samples = shape.phase == "decode" or bool(line.get("produces_output"))
        if spec and shape.micro_batch and not steps[-1][1][0][1].micro_batch:
            del steps[-1][1][0]  # the whole step, listed before it
        reads = [("", shape, True, False)]
        if spec and not shape.micro_batch:
            reads.append((DRAFT, shape, samples, True))
            reads += [(DRAFT_KV, shape, True, KV)] * (samples and spec.use_dspark())
        steps.append((line, reads))
    return steps


def _ran_on(names) -> int:
    """The most KV blocks a rank of the record directories `names` ran on, as
    its `steps/dp<r>.engine.json` states them; 0 where none states any."""
    return max(
        (
            json.loads(p.read_text()).get("num_kvcache_blocks", 0)
            for name in names
            for p in Path(name, "steps").glob("*dp*[0-9].engine.json")
        ),
        default=0,
    )


def _drafter_at(shape, op: dict, line: dict, config) -> list:
    """Each bound ``(phase, T, B, G)`` a run asks the drafter's graph's leaf
    `op` at, on the step `line` records, as `OpGraphBackend._bound` and
    `op_graph._ran_at_each` ask it, with the shape the leaf ran at there,
    `shape` or another; none with no DP gather or no batch for the later
    passes, where `shape` states it. Under DP the drafter's first pass
    gathers `draft_moe_rows`, and its later passes run at `draft_bs`, or at
    the step's rows where they gather `draft_rows`, gathering that or their
    batch on every rank: a leaf that leads with their batch or gather, and
    not with the step's counts or the first gather, is asked at their batch
    and gather, a decode's shape their batch too; one that leads with both
    at the step's tokens and rows and the fewer of the two gathers, off its
    default; any other at `shape`'s. The step's counts are a prefill's
    tokens and rows, and a decode's rows, which are its tokens, or, past a
    batch wider than them, their tokens up to a draft each and one. Where a
    prefill's T is one of the later passes' counts too, a leaf that leads
    with it is asked at each of those it may have run at."""
    from compass.engines.atom.capture.forward import decode
    from compass.pricing.op.op_graph import _ran_at_each, gathered_off_default

    gathered, rows = line.get("draft_moe_rows"), line.get("draft_rows")
    if gathered is None:
        return []
    n, drafts = len(line["rows"]), config.speculative_config.num_speculative_tokens
    width = n if drafts > 1 and rows else line.get("draft_bs")
    if not width:
        return []
    dp = config.parallel_config.data_parallel_size
    later = rows or dp * width
    t, wide, counts = shape.tokens, shape._replace(gathered=later), {shape.tokens, n}
    # a decode of one token a row under the drafter verifies none (`verifies`)
    verifies = drafts if shape.verifies is None else shape.verifies
    if shape.phase == "decode":
        t, wide = n, decode(width, later)._replace(verifies=shape.verifies)
        counts = {n} if width == n else {n * j for j in range(1, verifies + 2)}
    low = gathered_off_default(shape.phase, t, min(gathered, later), dp, verifies)
    sets = frozenset(counts | {gathered}), frozenset({width, dp * width, later})
    both = shape._replace(tokens=t, gathered=low)
    # a prefill's later passes run on its own shape, asked at their batch
    each = _ran_at_each(
        op,
        (
            (shape.phase, t, n, shape.gathered, shape),
            (shape.phase, wide.tokens, width, later, wide),
            (shape.phase, t, n, low, both),
            sets,
        ),
    )
    return [(reading[:4], reading[4]) for reading in each]


def _rows(line, rung: int) -> tuple[int, int]:
    """A step's lowest and highest row context: at least 1, the least over
    `k`, the powers of two up to the rung, of `rowmod(k)` per row of the
    `rung` a class `i mod k` holds (`k = 1`: the mean over the rung's rows,
    padding included); and the max."""
    from compass.pricing.step.step_linear import rowmod

    contexts = [row[1] for row in line["rows"]]
    ks = [1 << i for i in range(rung.bit_length())]
    lo = min(rowmod(contexts, k) // -(-rung // k) for k in ks)
    return max(lo, 1), max(contexts)


def _real(line) -> int | None:
    """A decode step's real MoE rows (`op_graph.real_rows`), as its line and
    its group's dummy forwards at its step (`group_dummies`) state them."""
    from compass.pricing.op.op_graph import real_rows

    own, dummies = sum(row[0] for row in line["rows"]), line.get("group_dummies", 0)
    return real_rows(own, line.get("moe_rows"), line.get("moe_tokens"), dummies)


def _mean(line, rung: int) -> int:
    """A decode step's rows' mean context over its rung, a pad row holding
    none, in `PERMILLE` of their max."""
    contexts = [row[1] for row in line["rows"]]
    return round(PERMILLE * sum(contexts) / (rung * max(contexts)))


def _means(rung: int) -> list:
    """The means, in `PERMILLE` of the max, a rung's ragged points take: the
    least its rows hold, a token past the first each, which a drafted row's
    query and prefix raise at its point (`point_rows`), and each `GRID`th of
    the max past it; none at one row."""
    least = round(PERMILLE / rung)
    grid = (round(PERMILLE * k / GRID) for k in range(1, GRID))
    return [least, *(m for m in grid if m > least)] if rung > 1 else []


def _point(record) -> tuple:
    """A point record's shape, context and leaf, hashable."""
    context = record["context"]
    context = tuple(context) if isinstance(context, list) else context
    return record["shape"], context, record["leaf"]


def _cached(line) -> tuple[int, int]:
    """A step's rows' mean and max cached tokens."""
    cached = [row[1] - row[0] for row in line["rows"]]
    return sum(cached) // len(cached), max(cached)


def _ladder(values) -> list:
    """`values` in order, each kept only `LADDER_STEP` past the last kept,
    and the largest."""
    kept = []
    for v in sorted(set(values)):
        if not kept or v >= kept[-1] * LADDER_STEP:
            kept.append(v)
    return kept + [v] if kept[-1] != v else kept


def _shape(text: str):
    """The `Shape` whose `str` is `text`, each count read by its name; a
    prefill's G may be the rows its drafter's later passes gather, fewer than
    its T (`_drafter_at`)."""
    from compass.engines.atom.capture.forward import decode, prefill
    from compass.pricing.op.fit.ops import shape_counts

    n = shape_counts(text)
    if text.startswith("prefill"):
        return prefill(n["T"], n["B"], None, n.get("W"))._replace(gathered=n.get("G"))
    shape = decode(n["B"], n.get("G"), n.get("T"))
    return shape._replace(width=n.get("W"), real=n.get("R"), verifies=n.get("V"))


def _exchanged(fam: str) -> bool:
    return json.loads(fam)[0].startswith("exchange")


def _family(shape, context, op: str, sig: str, dependent: dict, largest=None):
    """The family a leaf's point belongs to, and where on its axis: a decode
    leaf at its width, and its rows' mean when they are ragged, over context;
    a prefill leaf over its tokens, at its rows unless its kind's prefill
    points show it does not move with them, and at its rows and cached tokens
    when its kind depends on context, as its prefill points read it, else its
    decode points, else by default; at a shape stating G, a leaf that holds
    it apart, and any other at the shape less its G, as `fit ops` keys them
    (`fit.ops.holds_g`); a collective over its message bytes
    (`exchange`), MORI's at a G apart, at its group's `largest` rank where
    stated (`exchange_at`). A prefill leaf reads as `fit.ops.prefill_leaf`
    reads it."""
    from compass.pricing.op.fit.ops import holds_g, prefill_leaf

    leaf = json.loads(sig)
    if op.startswith(COLLECTIVES):
        return tuple(exchange_at(leaf, exchange(leaf), shape.gathered, largest))
    if not holds_g(leaf, shape.gathered):  # on its own rows, at any G
        shape = shape._replace(gathered=None)
    if shape.phase == "decode":
        context, mean = _split(context)
        return json.dumps([str(shape), sig] + ([mean] if mean else [])), context
    leaf = prefill_leaf(leaf, shape.tokens)[0]
    head = "prefill" if shape.gathered is None else "prefill G"
    if not dependent.get(("prefill", op), dependent.get(op, True)):
        rows = shape.seqs if dependent.get(("rows", op), True) else None
        return json.dumps([head, rows, leaf], sort_keys=True), shape.tokens
    fam = [head, shape.seqs, leaf, context or 0]
    return json.dumps(fam, sort_keys=True), shape.tokens


def _cut(fam: str):
    """A prefill family of a kind that depends on context as the family over
    every cached-token count, and its count; None for any other."""
    *base, cached = json.loads(fam)
    return (json.dumps(base, sort_keys=True), cached) if len(base) == 3 else None


def _families(records, dependent) -> dict:
    """Each family's measured points, `(at, kernels, record)` in `at` order."""
    found = defaultdict(list)
    for r in records:
        if "refused" not in r:
            shape = _shape(r["shape"])
            fam, at = _family(shape, r["context"], r["op"], r["leaf"], dependent)
            found[fam].append((at, tuple(_launched(r)), r))
    return {fam: sorted(points, key=lambda p: p[0]) for fam, points in found.items()}


def _bracket(ats, kernels, lo, hi) -> str:
    """'' if `lo` to `hi` lies on or between two points, `ats` in order, that
    launched the same `kernels` as every point between them; else why not."""
    band = _band(ats, lo, hi)
    if band is None:
        return "outside the measured range"
    return "between two kernels" if len(set(kernels[band])) > 1 else ""


def _bracket_cached(cuts: dict, tokens, lo, hi) -> str:
    """`_bracket` over two axes, token counts first, as `fit ops` reads them:
    '' if `tokens` lies on or between two token counts of `cuts`' points, and
    `lo` to `hi` cached tokens on or between two of each one's cached-token
    counts, every point of one kernel; else why not."""
    lines = defaultdict(dict)
    for c, (ats, ks) in cuts.items():
        for t, k in zip(ats, ks):
            lines[t][c] = k
    held = sorted(lines)
    if (band := _band(held, tokens, tokens)) is None:
        return "outside the measured range"
    kernels = set()
    for line in (lines[t] for t in held[band]):
        cached = sorted(line)
        if (inner := _band(cached, lo, hi)) is None:
            return "outside the measured range"
        kernels.update(line[c] for c in cached[inner])
    return "between two kernels" if len(kernels) > 1 else ""


def _band(ats, lo, hi) -> slice | None:
    """The points of `ats`, in order, from the last at or below `lo` to the
    first at or above `hi`; None when either is missing."""
    i, j = bisect.bisect_right(ats, lo) - 1, bisect.bisect_left(ats, hi)
    return None if i < 0 or j == len(ats) else slice(min(i, j), max(i, j) + 1)


def _densify(
    families, tried: set, step_tokens=None, dependent=None, drafts: int = 0
) -> dict:
    """The point halfway between each two neighbours of a family, or of a
    prefill leaf's token count over cached tokens (`_cut`), more than one
    apart, unless `tried`, that launched different kernels or, in a decode
    family, lie either side of a point `_bent` off the line through theirs or,
    on rows alike, are `_apart` where the leaf's kind steps: some decode family
    of the kind holds two adjacent contexts of one kernel that are `_apart`;
    between two
    points of a collective's family, the step of the rows halfway, a decode
    when the farther is one, else a prefill of one sequence, and none where
    the farther's step holds fewer rows (a drafter's collective over its
    anchors or its block, whose bytes do not follow its step's). A collective's
    family is `_bent` too, each message size at the mean of its readings, as
    `fit ops` merges them. Two token counts of a prefill leaf over cached
    tokens are halved only where they launched different kernels at every
    cached-token count both hold, at a count halving placed at neither: a
    switch that moves with cached tokens, as one at a fixed sum of the two
    does, is halved over cached tokens at each token count alone, where `fit
    ops` reads it after the token count. A prefill family of leaves that hold
    G (`_family`) is not halved over its tokens, nor a collective's family
    whose shapes state G (`exchange_at`): `trace ops` traces such a shape only
    at a record's step. Any other is `_bent` on its line as `fit ops` reads
    it, taking in a gap beside a bend each count of a step (`step_tokens`) at
    its rows, or at any for a family stating none; a prefill family is halved
    at a shape stating no G, wherever its points ran. A compressor's decode family
    (`_compressor`) is a line for each way its points' rows complete a
    compressed entry, as `fit ops` reads it (`fit.ops.completion`), each
    halved at the context nearest halfway at which a point's rows
    (`point_rows`, a drafter of `drafts` verifying past each) complete one so,
    and each reaching its family's least and most context at the nearest
    context inside them that does."""
    from compass.engines.atom.capture.forward import decode, prefill
    from compass.pricing.op.fit.ops import completion

    steps = {
        p[2]["op"]
        for points in families.values()
        for p, q in itertools.pairwise(points)
        if p[2]["shape"].startswith("decode") and q[0] - p[0] == 1
        if p[1] == q[1] and _apart(p, q)
    }
    across = defaultdict(list)
    for fam, points in families.items():
        if cut := _cut(fam):
            for tokens, kernels, record in points:
                across[cut[0], tokens].append((cut[1], kernels, record))

    def moves(base, c, a, b) -> bool:
        """Whether token counts `a` and `b` at `c` cached tokens hold no switch
        of T alone: halving over cached tokens placed `c` at either, or some
        count both hold launched one kernel at both."""
        if ((base, a), c) in tried or ((base, b), c) in tried:
            return True
        at_a, at_b = ({x: k for x, k, _ in across[base, t]} for t in (a, b))
        return any(x in at_b and at_a[x] == at_b[x] for x in at_a)

    # a prefill family's line as `fit ops` reads it: at any rows, unless its
    # kind depends on context or its rows move it (`dependent`)
    lines, moved = defaultdict(list), dependent or {}

    def line(fam, points) -> str:
        head, rows, *rest = json.loads(fam)
        rows = rows if rest[1:] or moved.get(("rows", points[0][2].get("op"))) else 0
        return json.dumps([head, rows, *rest])

    for fam, points in families.items():
        if json.loads(fam)[0] == "prefill":
            lines[line(fam, points)] += points

    # a compressor's decode family as its lines, each reaching its family's ends
    want, lined, lines_of = defaultdict(set), [], {}
    for fam, points in families.items():
        if not (ratio := _compressor(points, moved)):
            lined.append((fam, points))
            continue
        shape, ragged = _marked(points[0][2]), json.loads(fam)[2:]

        def completing(m, shape=shape, ragged=ragged, ratio=ratio) -> tuple:
            at = (m, *ragged) if ragged else m
            return completion(
                point_rows(shape, at, sys.maxsize, 1, False, drafts), ratio
            )

        lines_of[fam] = completing, ratio
        least, most = min(p[0] for p in points), max(p[0] for p in points)
        for done in sorted({completion(p[2]["rows"], ratio) for p in points}):
            on = [p for p in points if completion(p[2]["rows"], ratio) == done]
            lined.append((fam, on))
            low, high = min(p[0] for p in on), max(p[0] for p in on)
            for end, lo, hi in ((least, least, low - 1), (most, high + 1, most)):
                if lo > hi or (fam, done, end) in tried:
                    continue
                tried.add((fam, done, end))
                m = _nearest(end, lo, hi, completing, done)
                if m is not None and (fam, m) not in tried:
                    tried.add((fam, m))
                    want[shape, (m, *ragged) if ragged else m].add(fam)
    for fam, points in [*lined, *across.items()]:
        if isinstance(fam, str) and json.loads(fam)[0] == "exchange G":
            continue
        points = sorted(points, key=lambda p: p[0])
        decoding = points[0][2]["shape"].startswith("decode")
        # a ragged decode line is halved where it bends, not where its kind steps
        ragged = decoding and json.loads(fam)[2:]
        # a prefill family over its tokens, stating no G
        tokened = isinstance(fam, str) and json.loads(fam)[0] == "prefill"
        read = points  # a prefill family bends on its line as `fit ops` reads it
        if tokened:
            read = sorted(lines[line(fam, points)], key=lambda p: p[0])
        if tokened or isinstance(fam, str) and _exchanged(fam):  # at each's mean
            sizes = [[*g] for _, g in itertools.groupby(read, key=lambda p: p[0])]
            mean = (statistics.mean(p[2]["cold_ns"] for p in g) for g in sizes)
            at = ((*g[0][:2], {"cold_ns": ns}) for g, ns in zip(sizes, mean))
            bent = _bent([*at]) if len(sizes) > 2 else ()  # no line under three
        else:
            bent = _bent(points, () if ragged else steps) if decoding else ()
        cut = isinstance(fam, str) and _cut(fam)
        at_rows = tokened and json.loads(fam)[1]  # None: a family at any rows
        for (a, ka, record), (b, kb, other) in itertools.pairwise(points):
            # each step's count between two points beside a bend of its line
            if tokened and ka == kb and any(a <= x < b for x in sorted(bent)):
                for r, held in (step_tokens or {}).items():
                    for t in sorted(held) if at_rows in (None, r) else ():
                        if a < t < b and (fam, t, r) not in tried:
                            tried.add((fam, t, r))
                            want[prefill(t, r), cut and cut[1] or None].add(fam)
                continue
            if ka == kb and a not in bent or b - a < 2:
                continue
            mid = (a + b) // 2
            if fam in lines_of:  # a compressor's: the nearest halfway on its line
                completing, ratio = lines_of[fam]
                done = completion(record["rows"], ratio)
                mid = _nearest(mid, a + 1, b - 1, completing, done)
            if mid is None or (fam, mid) in tried:
                continue
            if cut and moves(*cut, a, b):
                continue
            tried.add((fam, mid))
            shape = _marked(record)
            if isinstance(fam, tuple):  # over cached tokens at one token count
                new = json.dumps([*json.loads(fam[0]), mid], sort_keys=True)
                want[shape, mid].add(new)
            elif _exchanged(fam):
                far = _shape(other["shape"])
                if far.tokens < shape.tokens:  # no step's rows lie between
                    continue
                rows = (shape.tokens + far.tokens) // 2
                step = decode(rows) if far.phase == "decode" else prefill(rows, 1)
                want[step, other["context"]].add(fam)
            elif shape.phase == "decode":
                want[shape, (mid, *ragged) if ragged else mid].add(fam)
            elif tokened:  # at a shape stating no G, wherever its points ran
                want[prefill(mid, shape.seqs), record["context"]].add(fam)
    return want


def _filled(families, tried: set, max_model_len: int) -> dict:
    """The points of each prefill family over cached tokens (`_cut`) at its
    rows that its leaf's families at any rows hold the token count of, between
    its own least and most, at each cached-token count its own points hold
    but one that halving over cached tokens placed at every token count
    holding it (`_densify`), which reads that count's switch alone, and that
    its first row has room for under `max_model_len`, unless `tried`. `fit
    ops` reads such a leaf over T, then its rows, then cached tokens: a step's
    rows are bracketed only where the token counts either side of it hold
    them. So too a family of a kind free of cached tokens that its rows move
    (`_dependent`). A family of leaves that hold G (`_family`) reads the token
    counts of such families, as `fit ops` does, and is filled only at a token
    count its own points hold, on their graph: `trace ops` traces a shape
    stating G only at a record's step. Any other is filled at a shape stating
    no G."""
    from compass.engines.atom.capture.forward import prefill
    from compass.pricing.op.fit.ops import skeleton

    held, skeletons, axis, own = defaultdict(set), {}, defaultdict(set), {}
    dependent = _dependent(r for points in families.values() for *_, r in points)
    for fam, points in families.items():
        kept = json.loads(fam)  # at its rows, of a kind its rows move
        moved = dependent.get(("rows", points[0][2]["op"]))
        cut = _cut(fam) or moved and type(kept[1]) is int and (fam, None)
        if cut:
            head = json.loads(cut[0])[0]
            for tokens, _, record in points:
                held[cut[0]].add((tokens, cut[1]))
                skeletons[cut[0]] = skeleton(record["shape"], record["leaf"]), head
                axis[skeletons[cut[0]]].add(tokens)
                own.setdefault((cut[0], tokens), _marked(record))
    want = defaultdict(set)
    for base, at in held.items():
        head, rows, _ = json.loads(base)
        tokens = [t for t, _ in at]
        for t in sorted(axis[skeletons[base]]):
            for c in sorted({c for u, c in at if ((base, u), c) not in tried}):
                fam = json.dumps([*json.loads(base), c], sort_keys=True)
                fam = base if c is None else fam
                if (
                    not min(tokens) < t < max(tokens)
                    or (t, c) in at
                    or (fam, t) in tried
                    or (c or 0) > max_model_len - -(-t // rows)
                ):
                    continue
                # the axis holds other row counts' token counts, some fewer
                # than these rows: a shape is built only inside this range
                shape = prefill(t, rows) if head == "prefill" else own.get((base, t))
                if shape is None:
                    continue
                tried.add((fam, t))
                want[shape, c or None].add(fam)
    return want


def _marked(record):
    """The shape a point's record names, a micro-batch as the record marks it:
    its leaves are read off its own graph."""
    return _shape(record["shape"])._replace(
        micro_batch=record.get("micro_batch", False)
    )


def _bent(points, steps=()) -> set:
    """The lower ends of the gaps either side of each middle point of three
    neighbours that launched one kernel and whose cold time the line through
    the outer two's prices more than `BENDS` off, over that cold time; and,
    for a leaf of a kind in `steps`, of each gap whose ends are `_apart`."""
    ends = set()
    if steps and points[0][2]["op"] in steps:
        ends = {p[0] for p, q in itertools.pairwise(points) if _apart(p, q)}
    for p, q, r in zip(points, points[1:], points[2:]):
        y = [point[2]["cold_ns"] for point in (p, q, r)]
        line = y[0] + (y[2] - y[0]) * (q[0] - p[0]) / (r[0] - p[0])
        if p[1] == q[1] == r[1] and abs(line - y[1]) > BENDS * y[1]:
            ends |= {p[0], q[0]}
    return ends


def _compressor(points, dependent: dict) -> int:
    """The compress ratio the leaf of a decode family's `points` takes, a
    compressor's, of a kind that depends on context (`_dependent`), where its
    points state their rows; else 0."""
    record = points[0][2]
    if not record["shape"].startswith("decode") or "rows" not in record:
        return 0
    if not dependent.get(record["op"], True):
        return 0
    return json.loads(record["leaf"])["args"].get("ratio") or 0


def _nearest(around: int, lo: int, hi: int, of, value) -> int | None:
    """The number nearest `around`, from `lo` to `hi`, the lower first, at
    which `of` gives `value`; None where none is."""
    for d in range(max(around - lo, hi - around) + 1):
        for m in (around - d, around + d):
            if lo <= m <= hi and of(m) == value:
                return m
    return None


def _apart(p, q) -> bool:
    """Whether two points' cold times differ by more than `BENDS` of the
    lower: the line across them may then price a point between them more
    than `BENDS` off its cold time."""
    lo, hi = sorted(point[2]["cold_ns"] for point in (p, q))
    return hi - lo > BENDS * lo


def _load(
    store,
    config,
    root,
    shapes,
    graphs: dict,
    arch=None,
    atom_args=(),
    records=(),
    own=None,
) -> None:
    """Each of `shapes`' leaves (`leaves_at`, a drafter's own at a shape `own`
    maps to its outputs) into `graphs`, its op_graph captured first when the
    store has none (`_capture`, naming the record directories `records` the
    shapes are of). One the store holds that refuses here (`graph`) refuses:
    a capture of its shape would be keyed as it is."""
    from compass.cost.artifacts import ArtifactRefusal, Rule

    own, missing = own or {}, []
    for shape in sorted(shapes - graphs.keys(), key=str):  # G and W: None or a count
        try:
            graphs[shape] = leaves_at(store, config, shape, arch, own.get(shape, ()))
        except ArtifactRefusal as refused:
            if refused.rule is not Rule.RESOLUTION:
                raise
            missing.append(shape)
    if missing:
        _capture(config, missing, root, arch, atom_args, records)
    for shape in missing:
        graphs[shape] = leaves_at(store, config, shape, arch, own.get(shape, ()))


def _capture(config, shapes, root, arch=None, atom_args=(), records=()) -> None:
    """`trace ops` of `shapes` under ATOM's arguments `atom_args` into the store
    at `root`, in a process of its own that sees no GPU, on a declared `arch`,
    or with none on this run's first GPU as it reads (`trace ops --gpu`): its
    stepping and compute units pick kernels as they do on the card. A shape
    its `--prefill` and `--width` cannot name, a DP group's gathered rows or a
    padded width, refuses before any is traced, naming the `trace ops
    --population` of the record directories `records` that traces it; under a
    P/D producer's drafter, `--width` names a decode verifying none. Under
    `--enable-tbo` a prefill is traced as one forward (`--whole`), where ATOM
    would split a step of its tokens: a point times a leaf at its own shape."""
    from atom.kv_transfer.disaggregation.types import kv_config_has_producer
    from atom.model_engine.arg_utils import EngineArgs
    from compass.cost.artifacts import ArtifactRefusal, Rule
    from compass.engines.atom import capture
    from compass.engines.atom.capture.forward import decode, device_arch, prefill

    engine = EngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(atom_args)
    argv = ["--model", config.model, "--tp", str(engine.tensor_parallel_size)]
    argv += ["--arch", arch or device_arch()]
    if not arch:  # the card read by its HIP ordinal, which ROCm indexes alike
        argv += ["--gpu", os.environ.get("HIP_VISIBLE_DEVICES", "0").split(",")[0]]
    # under a P/D producer's drafter `--width` traces a decode verifying none
    producer = kv_config_has_producer(json.loads(engine.kv_transfer_config or "{}"))
    verifies = 0 if producer and getattr(config, "speculative_config", None) else None
    for s in shapes:
        width = decode(s.seqs)._replace(verifies=verifies)
        if s != (prefill(s.tokens, s.seqs) if s.phase == "prefill" else width):
            population = [a for r in records for a in ("--population", r)]
            call = ["compass", "trace", "ops", *argv, *population, "--store", str(root)]
            raise ArtifactRefusal(
                Rule.RESOLUTION,
                f"no op_graph holds {s}, a shape trace ops takes only from the "
                "steps of a record",
                f"trace it with {shlex.join([*call, '--', *atom_args])}",
            )
    for s in shapes:
        argv += ["--prefill", str(s.tokens)] if s.phase == "prefill" else ["--width"]
        argv.append(str(s.seqs))
    if engine.enable_tbo:
        argv.append("--whole")
    # The capture sets HIP_VISIBLE_DEVICES itself, and HIP then holds memory on
    # the GPU it names; ROCm's own mask, below HIP's, hides every GPU.
    with patch.dict(os.environ, ROCR_VISIBLE_DEVICES=""):
        _child(capture.main, [*argv, "--store", str(root), "--", *atom_args])


def _journal(path, records: list[dict]) -> list[dict]:
    """`records`, each first appended to the file at `path` when one is named."""
    if path:
        with open(path, "a") as lines:
            lines.writelines(json.dumps(r) + "\n" for r in records)
    return records


def _measured(config, todo, llc: int, gpus: int = 1) -> list[dict]:
    """`measure` of `todo` on `gpus` GPUs (`ranks.measure`), a child of its own
    on each. A launch whose child dies keeps the points every rank finished;
    the first it left, the one it died measuring, refuses, and another launch
    measures the rest: the pool ends every rank once one dies. Two launches in
    a row that die having finished no point raise: a child itself is failing,
    not a point."""
    from compass.engines.atom.bench import ranks

    got, empty = [], False
    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp, "points.jsonl")
        paths = (
            [journal] if gpus == 1 else [Path(f"{journal}.{r}") for r in range(gpus)]
        )
        while todo:
            for path in paths:
                path.write_text("")
            try:
                with patch.dict(os.environ, {JOURNAL: str(journal)}):
                    return got + ranks.measure(config, todo, llc, gpus)
            except BrokenProcessPool:
                new = ranks.merge(
                    [[json.loads(x) for x in p.read_text().splitlines()] for p in paths]
                )
                if not new and empty:
                    raise
                got, empty = got + new, not new
            done = {_point(r) for r in got}
            todo = [
                (s, c, {k: v for k, v in found.items() if (str(s), c, k) not in done})
                for s, c, found in todo
            ]
            todo = [point for point in todo if point[2]]
            if todo:  # the first point it left is the one it died measuring
                shape, context, found = todo[0]
                sig = next(iter(found))
                op = found.pop(sig)[0]["op"]
                print(f"{shape}: {op}: the measuring process died", flush=True)
                got.append(
                    {"shape": str(shape), "context": context, "op": op}
                    | {"leaf": sig, "refused": "the measuring process died"}
                )
                todo = todo if found else todo[1:]
    return got
