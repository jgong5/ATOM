# SPDX-License-Identifier: MIT
"""A real run's recorded steps, labelled one way for every reader.

A record is a real run's step record (`steps/dp<r>.jsonl`, written with
`ATOM_COMPASS_PARITY_RECORD`), read as JSON lines. `label` makes each forward
that is not a dummy run a `Sample`: its batch view, its device label, its host
labels and its provenance. `step_linear_fit` fits samples and `validate.cost`
prices them; neither reads a step's stamps. Neither takes a record whose
run.json names `BUILDS`, the JIT compiles its server ran while it served, unless
run.json also times each (`COMPILES`) and places them on the step record's
clock (`CLOCK`): then each rank's steps that overlap a compile are cut whole as
`JIT`, no device, draft or host label, a forward whose host segments overlap
one loses its host labels (below), and the record is taken unless the steps
cut whole are more than `JIT_BOUND` of a rank's forwards. `cut_refusal` says
why one is not. Its caller hands `label_run` the spans of the run.json it
checked (`cut_spans`), so the steps cut are those the check counted, whatever
path names the record; given none, nothing is cut. Grading takes no real run
that names `BUILDS` (`refusal`): a stall delays every request after it, so its
error is no longer the simulator's.

A data-parallel step's view takes its line's `moe_tokens`, `tbo_tokens` and
`dp_rank`. An older record's lines state neither count: `group_tokens`
rebuilds `moe_tokens` from every rank's line, and, when its host key's engine
states `enable_tbo`, the caller's `split_rule`, ATOM's two-batch-overlap split
over those lines, rebuilds `tbo_tokens`; with no rule such a line refuses.
No line states its group's dummy forwards: a view's `group_dummies` counts the
run's rank records whose line at its step is a dummy run (`group_dummies`), and
its `group_max_tokens` is the most tokens their lines at its step run
(`group_peaks`), and its `group_rows` the rows each rank's MoE gather sends
there (`group_rows`): under the token-graph buckets the record states
(`records.stated_buckets`: its engine file's, else its host key's), unknown,
``()``, where it states none, and under two-batch overlap where its host key's
engine states it. Its `prefill_duty` is
its rank's `shape.PrefillDuty` at its line's `t_enter_ns`, over the rank's
earlier lines from `t_enter_ns` to `t_exit_ns`, each a prefill forward when
some rank's line at its step, not a dummy run, holds a prefill row
(`group_prefills`); a data-parallel view's `group_prefills` says that of its
own step, as the projection does.
A view also takes its line's `target_bs`, `draft_bs`, `draft_moe_rows` and
`draft_rows`, the widths and rows its target and drafter ran at, which an op
graph reads, and its `group_needs_eager`, which a line states only where it is
true, so a record written before the field reads false throughout, and its
`kda`, which a KDA model's lines state (`runner.projection.kda_counts`), and
its `replayssm`, which a decode's under ReplaySSM state (`replayed` there), each
None where a line states none. No line states the batch a DSpark drafter ran at
in a data-parallel group, its view's `draft_group_bs`: it is rebuilt from
every rank's line and the record's engine file (`group_draft_widths`).

A decode step's device label is its device busy time, `d_busy_ns`, plus the
device work queued since the previous forward's exit, `d_gap_ns`. A decode step
whose device start precedes its host launch end is launch-exposed and cut. The
exit of each wait for the previous output's token copy (`t_recv_ns`)
bounds the host clock's lead over the device's (that forward had finished by
then), as does the exit of a forward's read of its own tokens (`t_read_ns`)
over its device start, its target's end under MTP; the tightest of the last
`ANCHORS` bounds is the lead. A record with a decode step and no such exit
refuses; one with no decode step, as a pipeline producer's head that reads no
token, needs none and is labelled without it. The copy itself
lands on its own stream after the exit event the bound reads, by 14 to 29 us
measured on one host (median 17 us), so each bound carries that much more lead
than the clocks actually have; on the step linear law's records the gap never
moves a decode step across the launch-exposed cut, so it is left in the bound
rather than corrected by a host-specific number with no record or law of its
own to carry it. On an MTP record, one with `d_target_ns`, the device label is
the target's, `d_target_ns` with no gap, and the draft label is the rest of
`d_busy_ns`. A decode's draft-KV pass, `d_draft_kv_ns`, runs before
`forward_done_event`: its device label holds it, as its draft-KV label too,
and its draft label does not. A P/D producer's DSpark drafter writes its
context K/V after every forward and proposes nothing (`Drafter.context_kv_only`):
a record whose forwards ran draft-KV passes and none a `propose` pass
(`context_only`) has no draft past them: the device's tail past the target's
end (its `forward_done_event` to its exit, 0.1-0.5 ms on the c32 CAL P
records) is the target's own work. An output forward's device label is then
its whole `d_busy_ns` and it has no draft label; a middle chunk's device label
is `d_busy_ns` less its draft-KV pass, and its draft label that pass alone, the
label an output prefill's draft-KV pass takes. A device event runs no earlier than the host
records it, so the host clock read just before a launch's entry event is
recorded (`t_launch_event_ns`) less the event's device start bounds the host
clock's lead from below, and an MTP status wait's return less the
`forward_done_event` it waits for bounds it from above. A record without that
read takes the launch's entry stamp, read after the event, so a host stall
between the two lifts its bound. The clocks drift apart over a record, and the
tightest of the last `ANCHORS` status-wait bounds (of the first, before as
many) follows them: a step's lead is the largest launch bound moved by how far
that tightest bound moved since, leaving out any above it at its own launch,
which only a stalled entry stamp or drift faster than the anchors follow
reaches; with no status wait, the largest launch
bound over the record. A decode's draft label, its `propose`
pass, is cut where the device reached the pass, placed by that lead, before
the host's draft copy wait (`t_draft_recv_ns`, or reading its own, `t_draft_read_ns`) began: the host queues the pass
just before that wait, so the window may hold the device's wait for it.
Under an EAGLE3 drafter a decode's line also times each draft forward of that
pass (`DRAFT_PASSES`), which stand and are cut with its draft label.

A prefill step's labels are a trace run's busy time per pass (`parity.busy`),
which a trace run's record joins from `dp<r>.busy.jsonl` beside it: the device
label `b_target_ns`, the draft label `b_draft_ns`, and on a step that produces
output the propose label, the draft's `propose` pass, `b_propose_ns`. An output
prefill's draft-KV pass, `b_draft_kv_ns`, runs before `forward_done_event`, as
a decode's does: its device label holds it, as its draft-KV label too, and its
draft label does not; a middle chunk's stays in its draft label. A window
holds the device's idle between launches the host paced, so a prefill step
without busy time is cut as `untraced`. A trace run, a record with its busy
lines beside it or whose run directory holds `TRACE`, ran under a profiler: its
decode steps are cut as `traced` and its steps carry no host labels.

A pipeline stage's ranks, labelled with their stage (`label_run`'s `stage`),
give samples naming it, and their decode steps are cut as `PIPELINED`, keeping
their host labels: a stage's decode window holds its wait for the stage before
and the stream hold of its last send, which the next stage takes when it is
ready, and no label parts either from the stage's own work. No step of a stage
is cut as launch-exposed, a cut only a decode takes: a stage before the last
reads no token, the read that ties its host clock to its device's. A stage's
prefill step without busy time is cut `untraced` under `PREFILL_LABEL_ENV`
too: its window holds its receive's wait for the stage before, which the
handoff prices.

With `PREFILL_LABEL_ENV` set to ``record``, an opt-in for a fit that has one
plain record and no trace run, a prefill step without busy time that carries
its MTP target end is labelled from its own device window instead, as an MTP
decode is: the device label `d_target_ns` (plus the draft-KV pass on a step
that produces output), the draft label the rest of `d_busy_ns`, and the
propose label `d_propose_ns`. On a record with no speculative decode (no line
carries `d_target_ns`: Kimi-K3.1 at #752's deployment) the whole window is the
target's, so such a step's device label is its `d_busy_ns`. Such a label holds whatever idle the host paced
inside the window, so it reads the step's device span, not its busy time; its
sample's provenance says so (`prefill_label`), and a step with busy time keeps
the trace run's labels. One whose labelled device work, placed on the host
clock by the lead (below), ends within `PACED_S` of its host launch's end ran
at its launch's pace: the device waited for each kernel the host launched, so
its span is the launch's, which the host laws' `W_launch` prices, not device
work. It is cut as `paced` (`_paced`) and keeps its host labels. On #3720's
cell B (DeepSeek-V4.1 1P1D, P at DP2 EP2, eager) an output prefill's launch
takes 55-56 ms up to 8k tokens, and 96% of those of 1024 or fewer tokens end
their device span 0.5-1.5 ms after it, its spike (b3_B3 and r256: 1,987 of
the output prefills within 2 ms, about 40 per 0.5 ms bin past it); the same
tokens after a middle chunk, whose device the host keeps busy, run 24-27 ms.
Fitted on the paced spans, the prefill vector's intercept held the launch
(42 ms) and priced such a tail at 50 ms, and with the launch priced again by
the host's recurrence a lone prefill of 1-2k tokens 13-18% over the real one.

With `PREFILL_EXPOSED_ENV` set to a token count N, an opt-in, a windowed
prefill line of at most N prefill tokens of its own that is launch-exposed,
its device start before its host launch's end as a decode's above, is cut as
`exposed` too and keeps its host labels: its device ran behind the launch, so
its window holds the launch's pace however far past the launch's end it
ends, and the host laws' `W_launch` prices that pace, as a paced line's. A
larger line keeps its window: past the launch's end its device runs its own
work. On #734's cell B (DeepSeek-V4.1 1P1D, P at DP2 EP2, eager) the output
prefills of 512 tokens or fewer whose device started after their launch had
ended (a busy device's next step) ran 24-25 ms at every load from c=8 to
c=307, while the exposed ones the paced cut misses (ending a few ms past the
launch, or held by a slow launch) took the launch's 55-60 ms, and more of
them at high load: fitted with them, the prefill vector's intercept (21 ms)
priced the device-bound ones 36-37% high at every load. Exposed lines of
2048-8192 tokens end 36 ms past their launch at the median, mostly device
work; N=2048, chosen on the calibration records, priced the device-bound
short lines within 2-3% and kept the larger bands within 2-4%.

Given `floored`, a trace run's drafter labels, the draft's and its passes',
lose what the profiler added to each drafter kernel shorter than the profiler's
floor (`parity.busy.floored` under a `Floor`): queued behind another, such a
kernel records the floor, so its term is its recorded length, up to the floor,
less its own (`Floor.term`). A kernel's own
length is the median `warm_ns` of the `compass measure ops` points that launch
it alone, at its grid on any shape, or, replayed from a graph, which states no
grid, at its pass's shape, as `capture.population_steps` places the step: the
draft-KV pass at the step's shape, the rest of the draft at its drafter's. The
profiler adds less than the floor to any kernel, so one recorded at twice the
floor or more is past it. A kernel no point gives its own length, or only a
point launching it among other kernels, keeps its recorded length, and its
sample names it under `floor` for each label holding it.

With `STALL_ENV` set to ``1``, an opt-in, a step at which some DP rank's host
stalled issuing a prefill forward is cut as `stalled` on every rank
(`launch_stalls`): a line not a dummy run, holding a prefill row, whose launch
window (`t_launch_ns`, the host issuing the forward's kernels) lasted
`STALL_FACTOR` times or more its launch path's median (`launch.path`)
over that rank's such lines of the run. That host was then off issuing the
forward at least as long as on it, and every peer's device waited on its
devices at each MoE collective, so each rank's device span holds the stall: the
paced cut above, read off the launch alone and across the group, where a rank
whose device runs on after a stalled launch ends escapes `_paced`. Each such
line keeps its host labels. On #3720's cell B (DeepSeek-V4.1 1P1D, P at DP2,
eager) a prefill's launch stays within 10-25% of its path's median at p90,
and 0.5-4% of the lines take twice it or more, up to 80 times (4.2 s); with
the peer columns' slower tail kept (`--keep-peer-tail`), the stalled ones among
the 75 steps whose peer prefilled under a quarter of the rows carried
`peer_small` from B final's 7 ms to 353 ms. Under the same switch a host fit
(`fit.host.host_laws`) prices the stalls its records hold (`stall_prices`) as
the first launch of a shape on a rank: on #752's cell A v2 (DeepSeek-V4.1, DPA4,
MoE over TP) 95-100% of the stalled prefill lines are their rank's first of
their exact token count, and no exact shape stalls twice, but only 1-3% of such
first lines stall; most are a warm-up that dies out 15 minutes after the first
forward (1-1.7 stalls a rank-minute, then 0.05-0.15). Per launch path, the host
entry's `STALLS` states the stalls' excess past the path's median over the
records' first launches of a `first_launch_key` on a rank, and the key, which a
run charges on each such first launch (`runner.overrides.launch_stall`), with
no randomness. With `KEY_ENV` naming `FLYDSL_KEY` the host fit counts instead
the FlyDSL kernel builds aiter's own selection says each forward makes in its
process (`flydsl_signature`; MiniMax-M3.1's PP4 P, whose all-stage short-forward
stalls are those builds), each new build charged its family's ``first_s``
(`signature_prices`, `runner.overrides.first_compiles`). Unset or ``0``, no
step is cut so, no host entry states stalls, and every label is as before.

A record without device windows is refused. A step mixing prefill and decode
rows is cut. A step of an MTP record without `d_target_ns` is cut as
`unsplit`: its device label would hold a draft the law prices again.

A step's host labels are its segments: `E` from the previous forward's exit,
cut as idle after an idle engine (`busy_gaps`); `W_pre` to the launch, less
the staging gate's wait; `W_launch` from the launch to the token read,
the sampler's launch included, or to the launch's end on a forward with no
such wait, less the time its line's `blocked_ns` states the launch thread
spent in HIP's blocking calls, there waiting on the device; a line without
`blocked_ns` gives its wall time; `W_post` from that wait's end to the exit,
less the draft copy wait, and a middle chunk has none. With an MTP status wait
before the launch, `W_pre` ends at it and `W_inputs` runs from it to the launch;
one stamped after the launch (MiniMax-M3.1's and DeepSeek-V4.1's DSpark prefill
forward with output waits on it after its launch) is no part of the window
before it: `W_pre` then runs to the launch, and `W_inputs` is 0. On an output
forward whose line states no `blocked_ns`, that wait also leaves its `W_launch`
label (`status_wait_after_launch`): it waits for the previous output forward,
as a run's exit does after the launch. Under
`PREFILL_WAIT_ENV` a prefill forward's wait for the previous forward's device
work leaves the label it sat in: a middle chunk's `W_pre`, an output prefill's
`W_inputs` (`prefill_wait_ns`). On a later pipeline stage, `W_recv` runs from
the launch to the receive of its input, and `W_launch` leaves out that
receive, a wait for the stage before's send.
Where the record stamps input pulls (`dp<r>.pulls.jsonl`), `E` runs from the
pull after the previous exit, and `E_out` from the exit to the pull after it.
Where it stamps the engine's offload load-wait holds (`dp<r>.holds.jsonl`,
`parity.holds`, ROCm/ATOM #3772), `E` leaves out the holds between the line
before's exit and its own entry (``hold_ns``): a simulated run prices the
hold on its own clock (`compass.engines.atom.kv.load_wait`), not in `E`.
`L_mtp` is `mtp_copy`'s time on a forward whose MTP status wait began before
the event it waits for, and 0 on one whose wait follows its launch, as its
`W_inputs`. A forward has no host label when a timed compile
overlaps its segments, from the previous line's exit to its own pull
(`jit_hosts`): one between two forwards would sit in the later one's `E`.
`label_run` labels a run's DP ranks together: there `E` runs from the latest
pull, else exit, over the ranks before the same forward, where the group's
`_sync_dp_state` releases each of them. On a pipeline stage it runs from no
earlier than the forward's release (`released`), read with the pipeline's
other stages: the head's at the last stage's exit of the forward whose ack it
waits for, its tokens or a middle chunk's bare ack, a later stage's at the
head's call, so neither holds a wait for another stage. Under
`DP_PEER_CUT_ENV` set to ``1`` its `W_pre`, a dummy forward's too, leaves out
the wait for a later peer at the forward's DP collective (`dp_peer_cuts`),
which a run's group makes itself; unset or ``0``, every label is as before.

A DP rank's dummy forward at a step some rank of its group prefills, its line
holding the one prefill row `ModelRunner.dummy_execution` runs, gives no
sample, but its segments, `W_pre`, `W_inputs`, `W_launch` and `W_post` as
above, are its rank's samples' `dummy_host` (`_dummy_hosts`): it runs the
group's launch path, eagerly past the largest prefill token graph, for as long
as a prefill's own body, after waiting for the step before it at its MTP status
wait, and the group's next forward enters only once it has left. Each holds its
view (`step_linear.dummy_view` of the group's fields) and the launch features its
line states. A dummy forward whose segments overlap a timed compile gives none.

A step's `admitted` is what its `E` spent admitting requests (`admissions`):
the scheduler allocates a request's whole prompt the first time it schedules
it, walking its prefix-cache hit and taking a fresh block for each one past it.
Under `ADMIT_PARK_ENV` a step's `parked` is the tokens of the Store loads its
DP group parked at it (`group_parked`): a request that loads its prefix from an
offload tier is allocated and its load handed to the worker in the schedule of
the step it parks at, not at its own first forward, which resumes it without a
walk; its line names it under `kv` and not in its `batch`.

`write_table` writes a record's labels beside it, `dp<r>.cost.jsonl`, for
people: a first line `{"version": TABLE_VERSION}`, then per step `step`,
`d_busy_s`, `d_gap_s`, `launch_exposed`, `idle`, the segments, `label_s`,
`draft_s` and `cut`, the reason its device label was cut; seconds throughout, null where
the step has none.
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from compass.cost import node
from compass.cost.json_file import read_json, read_jsonl
from compass.cost.records import (
    group_draft_widths,
    group_dummies,
    group_peaks,
    group_rows,
    join_stamps,
    stated_buckets,
    stated_engine,
)
from compass.cost.shape import BatchView, PrefillDuty, RequestShape
from compass.pricing.step.launch import ENGINE, with_short
from compass.pricing.step.launch import path as launch_path
from compass.pricing.step.step_grid_plan import PP_MAX_INFLIGHT

#: The recent bounds whose tightest places a step on the host clock, of either
#: window: token copy wait exits for the launch-exposed cut, MTP status-wait
#: returns for the lead.
ANCHORS = 32
#: Why a device label is cut: a launch-exposed decode (or, under
#: `PREFILL_EXPOSED_ENV`, a launch-exposed windowed prefill of at most its
#: tokens), mixed rows, no MTP target end, a prefill with no traced busy time,
#: a trace run's decode, a windowed prefill its launch paced.
CUTS = ("exposed", "mixed", "unsplit", "untraced", "traced", "paced")
#: The directory beside a trace run's `steps` its traces are in (`parity.busy`).
TRACE = "trace"
HOST_SEGMENTS = ("E", "W_pre", "W_launch", "W_post")
#: The line key timing each pass of an EAGLE3 drafter's `propose`.
DRAFT_PASSES = "d_draft_passes_ns"
TABLE_VERSION = 1
#: run.json's entry naming the JIT modules and kernels its server compiled while
#: it served (`compass.tools.drive.aiter_jit`); a server that compiled none has none.
BUILDS = "aiter_jit_builds"
#: run.json's entry timing each of those compiles: its ``compiler``, ``name``,
#: ``artifact`` (the path its files share) and the wall clock mtimes of its
#: first and last file written, ``first_ns`` and ``last_ns``.
COMPILES = "jit_compiles"
#: run.json's pair of wall clock and monotonic nanoseconds read together on the
#: server's host when serving began, which places those mtimes on the step
#: record's monotonic clock.
CLOCK = "clock_ns"
#: Why a whole step is cut: its window, entry to exit, overlaps a compile's span.
JIT = "jit"
#: Why a pipeline stage's decode step's device label is cut (module docstring);
#: counted, as `JIT` is, only where it cuts a step.
PIPELINED = "pipelined"
#: How long before a compile's first file the span starts: a Triton kernel's
#: front end builds its IR before it writes any file.
JIT_SLACK_NS = 200_000_000
#: The most of a rank's forwards the compiles may cut before the record refuses.
JIT_BOUND = 0.01
#: The variable that, set to ``record``, labels an untraced prefill step from its
#: own device window (module docstring); unset, such a step is cut `untraced`.
PREFILL_LABEL_ENV = "COMPASS_PREFILL_LABEL"
#: How near its host launch's end a windowed prefill's device work ends, either
#: side, to have run at the launch's pace (`_paced`), in seconds.
PACED_S = 2e-3
#: The variable that, set to a positive whole number N, cuts as `exposed` each
#: launch-exposed windowed prefill line of at most N prefill tokens of its own
#: (`prefill_exposed_max`; module docstring); unset or empty, no prefill line
#: is, and a fit is as before.
PREFILL_EXPOSED_ENV = "COMPASS_FIT_PREFILL_EXPOSED_MAX_TOKENS"
#: The variable that, set to ``1``, cuts as `STALLED` each rank's line of a step
#: some rank's host stalled issuing a prefill forward at (`launch_stalls`);
#: unset or ``0``, no step is, and a fit is as before.
STALL_ENV = "COMPASS_FIT_LAUNCH_STALL"
#: How many times its launch path's median over its rank's prefill lines a
#: line's launch window lasts to be a stall: its host was then off issuing the
#: forward at least as long as on it. The same on every record and rank.
STALL_FACTOR = 2.0
#: The cut a stalled step's lines take under `STALL_ENV`; not one of `CUTS`,
#: which every fit counts, since no step is cut so without the switch.
STALLED = "stalled"
#: A host entry's launch stalls under `STALL_ENV` (`stall_prices`): by launch
#: path, ``first_s``, what a rank's first launch of a `first_launch_key` costs,
#: and ``key``, `FIRST_LAUNCH_KEY`, which a run refuses any other of; or, on
#: `FLYDSL_KEY` (`signature_prices`), ``first_s`` per FlyDSL family and the
#: ``selector`` it was counted under.
STALLS = "stalls"
#: The variable that, set to ``1``, has a host fit state `DECODE_QUEUED`
#: (`decode_queued`) in its entry, which a run then charges; unset or ``0``,
#: no entry states it and a run is as before.
DECODE_QUEUED_ENV = "COMPASS_DECODE_QUEUED"
#: A host entry's decode device gap under `DECODE_QUEUED_ENV`: by capture rung
#: (a string), the median `d_gap_ns`, in seconds, of the records' MTP decode
#: lines that follow a decode on their rank. A run's MTP decode queues it ahead
#: of its launch as its `compass_queued_s` (`runner.overrides`), as the
#: measured recurrence (`parity.recurrence.check`) charges each decode its own
#: `d_gap_ns`. Without it a priced decode starts at the previous forward's
#: device end: on wuhuikx/LLM-Booster#752's GLM-5.3-Flash step B record a
#: rung-1 decode's period is its `d_busy_ns` plus a 0.13 ms gap (0.13-0.14 ms
#: at rungs 1-8, 0.31 ms at 64, the same on its c1 and c8 targets), and the
#: priced recurrence charged the record's decodes 0.82% under their periods at
#: the median.
DECODE_QUEUED = "decode_queued"
#: The fewest decode lines a rung needs for `decode_queued` to state it.
DECODE_QUEUED_MIN = 20
#: The shape `first_launch_key` reads: a forward's prefill tokens, up to the
#: next power of 2.
FIRST_LAUNCH_KEY = "pow2_prefill_tokens"
#: The variable that, set to ``1``, labels and simulates a prefill forward as
#: ATOM runs it: its host waits for the PREVIOUS forward's device work before
#: it launches, a middle chunk past its staging gate and an MTP output prefill
#: past its MTP status wait (`prefill_wait_ns`), then does the rest of its
#: host part. Its labels (`take_prefill_wait`) then hold only that rest, and
#: the simulated host (`runner.overrides.HostDeviceRecurrence.prepare_end`)
#: runs it after the previous forward's device end. Unset or ``0``, those
#: labels hold the wait and the simulation has none, as before. Read by the
#: labels and the simulated host alike, so a law fitted under it and a run
#: priced under it agree.
PREFILL_WAIT_ENV = "COMPASS_PREFILL_WAITS_PREVIOUS"
#: The variable that, set to ``1``, takes out of each `W_launch` label of a line
#: with no `blocked_ns` the launch's wait on earlier device work, in the host
#: kinds whose launches wait for it (`launch_waits`, `wait_labels`); unset or
#: ``0``, no label moves, and a fit is as before. It takes the span from the
#: launch's start to the previous forward's device end; `PREFILL_WAIT_ENV`
#: takes the span before the launch's start, so on together no wait is taken
#: twice, and the run's two bounds (`W_pre`'s start and the launch's start, each
#: no earlier than that device end) are one.
WAIT_ENV = "COMPASS_FIT_LAUNCH_WAIT"
#: A host entry's host kinds whose launch waits for the device end of the
#: forward before it, under `WAIT_ENV`, which a run's recurrence keeps
#: (`runner.overrides.HostDeviceRecurrence`).
WAITS = "launch_waits"
#: The share of a host kind's forwards whose launch began before the device
#: finished the forward before it, and that outlasted that end, for the kind's
#: launches to wait for it (`wait_kinds`).
WAIT_SHARE = 0.5
#: The variable that, set to ``1``, cuts from each DP rank's `W_pre` (a dummy
#: forward's too) the wait for its group's latest member at the forward's DP
#: collective (`dp_peer_cuts`): a run's group waits for its latest member on
#: its own (`runner.overrides`' all_reduce of the device ends), so a law fitted
#: on the uncut labels charges that wait twice. Unset or ``0``, no label is cut.
DP_PEER_CUT_ENV = "COMPASS_FIT_DP_PEER_CUT"
#: The variable that, set to ``1``, labels a DP dummy forward's engine loop
#: beside its `DUMMY_SEGMENTS` (`DUMMY_LOOP_SEGMENTS`): its ``E``, from the
#: latest pull over the ranks after the step before to its entry, as a
#: forward's, where the gap of its group's prefilling rank is busy (a forward's
#: own ``E`` is labelled only then), and its ``E_out``, from its exit to its
#: next pull; `step_linear_fit._fit_dummy` then fits the dummy kind's ``E`` and
#: ``E_out``, which a run otherwise takes from the decode kind's laws and a P/D
#: producer, holding none, refuses (#734's cell B P at DP2: dummy E 0.9 ms p50,
#: 0.8 ms mean at an engine queue of 1, 7 ms at 8-15; E_out 0.23 ms p50).
#: Unset or ``0``, a dummy's labels are its `DUMMY_SEGMENTS` alone.
DUMMY_LOOP_ENV = "COMPASS_FIT_DUMMY_LOOP"
#: The variable that, set to ``1``, gives each sample its step's `parked`
#: (`group_parked`), the `admit` law's column on it (`admit_park_x`,
#: `step_linear_fit.ADMIT_PARK_FEATURES`). ATOM's scheduler parks a request whose
#: prefix an offload tier holds (`Scheduler._early_load_tier_prefixes`, any
#: tick, before the prefill delayer's DP all_reduce; Phase 2 for the head): it
#: walks and allocates the whole prompt and hands the load to the worker in that
#: tick's schedule; the request's own first forward later resumes it
#: (`offload_resume`), with no walk or allocation, so an `admit` law on its
#: admissions alone charges the park at the resume and nothing at the park.
#: wuhuikx/LLM-Booster#734's cell B P at DP2 (hi c307, burst recovery): the E of a forward that
#: admits grew past the law with the group's parked tokens, -0.7 ms with none to
#: +18 ms at 1-2M; leave-one-lane-out over CAL took admit's lane-sum error from
#: 101% to 79%. Unset or ``0``, every sample's `parked` is 0 and a fit is as
#: before.
ADMIT_PARK_ENV = "COMPASS_FIT_ADMIT_PARK"
#: The variable that, set to ``1``, gives each sample its `save_q12`
#: (`save_poll_q`), the column `SAVE_POLL_COLUMN` a P/D producer's
#: ``prefill.E_out`` law takes on its residual (`step_linear_fit`). ATOM's
#: offload scheduler hands a Store save out with a forward for the request's
#: tokens through it (`chunked_scheduler` build_connector_meta: [saved,
#: aligned)), the worker saves after the forward, and the engine loop applies
#: each saved chunk's source-safe report in the poll after a later forward
#: (`EngineCore._poll_kv_transfer_progress` -> `_source_group_finished`), which
#: on every chunk rebuilds the set of the whole save's blocks: work ~ the save's
#: blocks x its chunks, its tokens squared. wuhuikx/LLM-Booster#734's cell B P at DP2 (py-spy CAL
#: addendum caladdps, hi c307): E_out over 20 ms held 28-34% of E_out time, two
#: thirds of it in that poll; E_out rose from 1.2 ms with no save handed out in
#: the two forwards before to 30 ms past 262k saved tokens. Unset or ``0``,
#: every sample's `save_q12` is 0 and a fit is as before.
SAVE_POLL_ENV = "COMPASS_FIT_SAVE_POLL"
#: The host-law column `SAVE_POLL_ENV` fits and a run prices
#: (`HostDeviceRecurrence`): `save_poll_q`'s value.
SAVE_POLL_COLUMN = "save_q12"
#: The other key a host entry's `STALLS` may be counted on: the FlyDSL kernel
#: configurations a forward builds on first meeting them in its process
#: (`flydsl_signature.signatures`), each new one charged its family's
#: ``first_s`` (`signature_prices`).
FLYDSL_KEY = "flydsl_signature"
#: The keys a host entry's `STALLS` may name; a run refuses any other.
FIRST_LAUNCH_KEYS = (FIRST_LAUNCH_KEY, FLYDSL_KEY)
#: The variable naming the key a fit under `STALL_ENV` counts its stalls on,
#: and, set on a run, the key that run requires its host entry's `STALLS` be
#: counted on; unset, a fit counts `FIRST_LAUNCH_KEY` as before and a run takes
#: either.
KEY_ENV = "COMPASS_FIRST_LAUNCH_KEY"
#: A first compile's launch excess, in seconds, past which `signature_prices`
#: reads a full compile from source (its artifact absent from the FlyDSL disk
#: cache, which no selection can know) rather than a build from the cached
#: artifact: reported, not priced.
FULL_COMPILE_S = 1.0
#: The fewest single-family first compiles a family needs for its own
#: ``first_s``; with fewer in any family every family takes the shared one.
MIN_FAMILY_EVENTS = 5


def _prefill_label() -> str:
    """``trace``, the default, or ``record``, as `PREFILL_LABEL_ENV` names it."""
    value = os.environ.get(PREFILL_LABEL_ENV, "trace")
    if value not in ("trace", "record"):
        raise ValueError(f"{PREFILL_LABEL_ENV}={value!r}: name trace or record")
    return value


def launch_stall_on() -> bool:
    """Whether `STALL_ENV` is on: ``1`` on, ``0`` or unset off, any other refused."""
    value = os.environ.get(STALL_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{STALL_ENV}={value!r} is not 0 or 1")
    return value == "1"


def decode_queued_on() -> bool:
    """Whether `DECODE_QUEUED_ENV` is on: ``1`` on, ``0`` or unset off, any
    other refused."""
    value = os.environ.get(DECODE_QUEUED_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{DECODE_QUEUED_ENV}={value!r} is not 0 or 1")
    return value == "1"


def decode_queued(runs: Iterable[Iterable[list[dict]]]) -> dict[str, float]:
    """`DECODE_QUEUED` of `runs`, each a run's DP ranks' `lines`: per capture
    rung, the median `d_gap_ns` in seconds over the MTP decode lines (every row
    a decode, a `d_target_ns`, not a dummy) whose previous line on their rank is
    such a decode too; a rung with fewer than `DECODE_QUEUED_MIN` is left out."""
    gaps = defaultdict(list)
    for ranks in runs:
        for lines in ranks:
            prev = False
            for s in lines:
                rows = s.get("rows") or []
                decode = (
                    bool(rows)
                    and all(d for *_, d in rows)
                    and not s.get("is_dummy_run")
                    and "d_target_ns" in s
                )
                if decode and prev and "d_gap_ns" in s and s.get("rung") is not None:
                    gaps[s["rung"]].append(s["d_gap_ns"] * 1e-9)
                prev = decode
    return {
        str(r): statistics.median(v)
        for r, v in sorted(gaps.items())
        if len(v) >= DECODE_QUEUED_MIN
    }


def prefill_waits() -> bool:
    """Whether `PREFILL_WAIT_ENV` is on: ``1`` on, ``0`` or unset off, any
    other refused."""
    value = os.environ.get(PREFILL_WAIT_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{PREFILL_WAIT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def prefill_wait_ns(prev: dict | None, s: dict, middle: bool) -> int:
    """The part of prefill forward `s`'s pre-launch host time its host spent
    waiting for the previous forward `prev`'s device work, whose end is
    estimated as `prev`'s launch start plus its device busy time: from a
    `middle` chunk's staging gate end (in its `W_pre`), or from an output
    prefill's MTP status wait end (in its `W_inputs`), to that end, and none
    past `s`'s own launch. 0 without `prev`'s stamps, or on an output prefill
    with no MTP status wait before its launch, which has no `W_inputs`.

    On the step B records, a prefill forward that waited launched 0.3-0.4 ms
    (Qwen3.8-Flash-Next, TP1) and 2.6-3.7 ms (GLM-5.3-Flash, TP4) after that
    end (p50), about the host part the same kind of forward takes when it does
    not wait, while the wait itself ran from a few ms to 0.5 s."""
    if prev is None or "t_launch_ns" not in prev or "d_busy_ns" not in prev:
        return 0
    l0 = s["t_launch_ns"][0]
    if middle:
        since = s.get("t_gate_ns", (l0, l0))[1]
    elif "t_mtp_ns" in s and s["t_mtp_ns"][0] < l0:
        since = s["t_mtp_ns"][1]
    else:
        return 0
    end = min(prev["t_launch_ns"][0] + prev["d_busy_ns"], l0)
    return max(0, end - since)


def take_prefill_wait(host: dict, prev: dict | None, s: dict, kind: str) -> dict:
    """`host`, line `s`'s segments (`_segments`) of a forward of `host_kind`
    `kind`, less its `prefill_wait_ns` behind `prev`: once, from the one
    segment it sat in, a middle chunk's `W_pre` or an output prefill's
    `W_inputs`; a decode forward's, and a forward's without that segment, as
    they are."""
    segment = {"middle": "W_pre", "prefill": "W_inputs"}.get(kind)
    if segment not in host:
        return host
    wait = prefill_wait_ns(prev, s, kind == "middle")
    return {**host, segment: max(0, host[segment] - wait)}


def dp_peer_cut_on() -> bool:
    """Whether `DP_PEER_CUT_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(DP_PEER_CUT_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{DP_PEER_CUT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def dummy_loop_on() -> bool:
    """Whether `DUMMY_LOOP_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(DUMMY_LOOP_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{DUMMY_LOOP_ENV}={value!r} is not 0 or 1")
    return value == "1"


def admit_park_on() -> bool:
    """Whether `ADMIT_PARK_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(ADMIT_PARK_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{ADMIT_PARK_ENV}={value!r} is not 0 or 1")
    return value == "1"


def parked_tokens(line: dict) -> int:
    """The tokens of the offload-tier loads a step line hands its worker, each a
    request parked at that step (`parity.Recorder.note_kv`'s ``load`` entries:
    its HBM-cached tokens, then the tier's): what each load covers, summed."""
    return sum(
        e[3] - e[2] for e in line.get("kv", ()) if e[1] == "load" and e[3] > e[2]
    )


def group_parked(ranks: list[list[dict]]) -> dict[int, int]:
    """Per step of one run's DP rank records `ranks` (each its lines; one record
    off DP), the most `parked_tokens` any rank's line there holds: a rank parks
    in its schedule before the prefill delayer's all_reduce, which every rank of
    the group then waits at, so each rank's forward enters after the slowest
    rank's parks. A step no rank parks at is absent."""
    out: dict[int, int] = {}
    for lines in ranks:
        for s in lines:
            if n := parked_tokens(s):
                out[s["step"]] = max(out.get(s["step"], 0), n)
    return out


def save_poll_on() -> bool:
    """Whether `SAVE_POLL_ENV` is on: ``1`` on, ``0`` or unset off, any other
    refused."""
    value = os.environ.get(SAVE_POLL_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{SAVE_POLL_ENV}={value!r} is not 0 or 1")
    return value == "1"


def save_tokens(line: dict, context: dict) -> list[int]:
    """The tokens of each Store save a step line hands its worker (its kv
    ``save`` entries: request, ``save``, the tokens already saved, ...): the
    request's context through this line's forward (`context`, by request, which
    the caller has updated with this line's batch) less those saved, none below
    0."""
    return [
        max(0, context.get(e[0], 0) - e[2])
        for e in line.get("kv", ())
        if e[1] == "save"
    ]


def save_poll_q(lines: list[dict]) -> list[float]:
    """Per line of one rank's record (dummies too, in order), `SAVE_POLL_COLUMN`'s
    value: the squares of the tokens of the saves its two previous lines handed
    out (`save_tokens`), summed, in 1e9 tokens^2."""
    context: dict = {}
    per = []
    for s in lines:
        for b in s.get("batch") or ():
            context[b[0]] = b[2]
        per.append(sum(t * t for t in save_tokens(s, context)) / 1e9)
    return [
        (per[i - 1] if i >= 1 else 0.0) + (per[i - 2] if i >= 2 else 0.0)
        for i in range(len(lines))
    ]


def group_busy(ranks: list[list[dict]]) -> list[bool]:
    """Per line index of one run's DP rank records `ranks` (each its lines, in
    order), whether some rank's line there, a forward and no DP dummy, had a
    busy gap before it (`busy_gaps`): its group's loop held a request across
    the gap, so a dummy beside it waited for no arrival there either."""
    flags = [busy_gaps(lines) for lines in ranks]
    n = max(map(len, ranks), default=0)
    return [
        any(
            i < len(lines) and not lines[i]["is_dummy_run"] and f[i]
            for lines, f in zip(ranks, flags)
        )
        for i in range(n)
    ]


def prefill_exposed_max() -> int | None:
    """`PREFILL_EXPOSED_ENV`'s token count, None unset or empty; any value but a
    positive whole number is refused."""
    value = (os.environ.get(PREFILL_EXPOSED_ENV) or "").strip()
    if not value:
        return None
    if not value.isdigit() or int(value) < 1:
        raise ValueError(
            f"{PREFILL_EXPOSED_ENV}={value!r} is not a positive whole number of tokens"
        )
    return int(value)


def _prefill_tokens(line: dict) -> int:
    """The prefill tokens of a line's own rows (its decode rows left out)."""
    return sum(r[0] for r in line["rows"] if not r[2])


def first_launch_key_name(default: str | None = FIRST_LAUNCH_KEY) -> str | None:
    """The key `KEY_ENV` names, one of `FIRST_LAUNCH_KEYS`; `default` unset,
    any other refused."""
    value = os.environ.get(KEY_ENV) or default
    if value is not None and value not in FIRST_LAUNCH_KEYS:
        raise ValueError(f"{KEY_ENV}={value!r} is not one of {FIRST_LAUNCH_KEYS}")
    return value


def launch_stalls(
    ranks: Iterable[list[dict]], factor: float = STALL_FACTOR
) -> frozenset[int]:
    """The steps of one run's DP ranks, each rank's `lines`, at which some rank's
    host stalled issuing a prefill forward: its line, not a dummy run and
    holding a prefill row, whose launch window (`t_launch_ns`) lasted `factor`
    times or more the median of its launch path's (`launch.path` of
    its view and recorded features) over that rank's such lines. The fit's
    `STALL_ENV` cut, `stall_prices` and any record check read the same set."""
    stalled = set()
    for lines in ranks:
        for got in _launch_windows(lines).values():
            median = statistics.median(w for w, _, _ in got)
            stalled.update(step for w, step, _ in got if w >= factor * median)
    return frozenset(stalled)


def _launch_windows(lines: list[dict]) -> dict[str, list[tuple]]:
    """One rank's prefill launch windows by launch path, `launch_stalls`'
    lines: per line not a dummy run, holding a prefill row and stamping its
    launch, in order, ``(window_ns, step, first_launch_key)`` under
    `launch.path` of its view and recorded features."""
    windows = defaultdict(list)
    for s in lines:
        rows = s.get("rows") or ()
        if s["is_dummy_run"] or "t_launch_ns" not in s or all(r[2] for r in rows):
            continue
        shapes = tuple(RequestShape(q, c, bool(d)) for q, c, d in rows)
        view = BatchView(
            shapes, graph_rows=s.get("rung"), produces_output=s["produces_output"]
        )
        start, end = s["t_launch_ns"][:2]
        key = first_launch_key(shapes)
        path = launch_path(view, s.get("launch", {}))
        windows[path].append((end - start, s["step"], key))
    return windows


def first_launch_key(requests: Iterable[RequestShape]) -> int:
    """The shape, `FIRST_LAUNCH_KEY`, whose first launch on a rank `STALLS`
    prices, of a forward holding the requests `requests`: its prefill tokens
    up to the next power of 2. On #752's cell A v2 it is the key a rule fixed
    before the numbers chose on the calibration records alone, from 14
    candidates (exact, multiple-of-16/64/256 and power-of-2 buckets of tokens,
    MoE tokens, context, rows): the least summed error predicting the stall
    excess of each held-out segment of the calibration record and its
    addendum, and of each record from the other, the coarsest within 10%."""
    tokens = sum(r.query_tokens for r in requests if not r.decode)
    return 1 << max(tokens - 1, 0).bit_length()


def stall_prices(
    runs: Iterable[Iterable[list[dict]]], factor: float = STALL_FACTOR
) -> dict[str, dict]:
    """The launch stalls of `runs`, each a run's DP ranks' `lines`, per launch
    path a line `launch_stalls` names stalled on: ``forwards``, that path's
    prefill lines it weighs; ``stalled``, those it finds stalled (`factor`
    times or more their rank's median of the path); ``excess_s``, their
    summed launch window past that median; ``first``, the path's lines that
    are their rank's first of their `first_launch_key` on it; and
    ``first_s``, the excess over those, what a host entry's `STALLS` charges
    each first launch (`stall_entry`)."""
    count, stalled, first = Counter(), Counter(), Counter()
    past = defaultdict(float)
    for ranks in runs:
        for lines in ranks:
            for path, got in _launch_windows(lines).items():
                median = statistics.median(w for w, _, _ in got)
                seen = set()
                for w, _, key in got:
                    count[path] += 1
                    first[path] += key not in seen
                    seen.add(key)
                    if w >= factor * median:
                        stalled[path] += 1
                        past[path] += (w - median) / 1e9
    return {
        path: {
            "forwards": count[path],
            "stalled": stalled[path],
            "excess_s": past[path],
            "first": first[path],
            "first_s": past[path] / first[path],
        }
        for path in sorted(stalled)
    }


def stall_entry(prices: dict[str, dict]) -> dict[str, dict]:
    """A host entry's `STALLS` from `stall_prices`: each path's ``first_s``,
    and the `FIRST_LAUNCH_KEY` it was counted on."""
    return {
        p: {"first_s": v["first_s"], "key": FIRST_LAUNCH_KEY} for p, v in prices.items()
    }


def signature_prices(
    runs: Iterable[Iterable[list[dict]]], selector, laws: dict
) -> dict[str, dict]:
    """The FlyDSL first compiles of `runs`, each a run's DP ranks' `lines` (a
    pipeline's are its first stage's), under `FLYDSL_KEY`: per rank, its
    prefill lines in order (`_launch_windows`' filter), the start-up warmup's
    builds first (`flydsl_signature.warmed`), each line that builds a
    ``(family, signature)`` its rank had not (`flydsl_signature.signatures`
    under `selector`) is a first compile, and its excess is its launch window
    past what the host `laws` (`W_launch` of its `host_kind`, on ``(1,
    tokens, rows)``) give it. Per launch path: ``forwards``, its prefill
    lines; ``rows``, its first compiles (step, excess, new builds by family);
    ``full_compiles``, those past `FULL_COMPILE_S`, which are not priced;
    ``single``, per family the first compiles that built only one signature,
    of that family; and ``first_s``, per family the median excess of its
    single first compiles, or with fewer than `MIN_FAMILY_EVENTS` of them in
    any family, the median over every family's for each (``shared``), which a
    host entry's `STALLS` charges each new build (`signature_entry`). Nothing
    else is fitted: the builds are aiter's choice, not a rate."""
    from compass.cost import flydsl_signature

    warm = flydsl_signature.warmed(selector)
    got: dict = defaultdict(lambda: {"forwards": 0, "rows": [], "full_compiles": []})
    for ranks in runs:
        for lines in ranks:
            seen = set(warm)
            for s in lines:
                rows = s.get("rows") or ()
                if s["is_dummy_run"] or "t_launch_ns" not in s or all(r[2] for r in rows):
                    continue
                shapes = tuple(RequestShape(q, c, bool(d)) for q, c, d in rows)
                view = BatchView(
                    shapes, graph_rows=s.get("rung"), produces_output=s["produces_output"]
                )
                path = launch_path(view, s.get("launch", {}))
                p = got[path]
                p["forwards"] += 1
                built = flydsl_signature.signatures(selector, shapes)
                new = [x for x in built if x not in seen]
                seen.update(new)
                if not new:
                    continue
                start, end = s["t_launch_ns"][:2]
                law = laws[host_kind(view)]["W_launch"]
                x = (1, sum(r.query_tokens for r in shapes), len(shapes))
                excess = (end - start) / 1e9 - sum(c * v for c, v in zip(law, x))
                row = {
                    "step": s["step"],
                    "excess_s": excess,
                    "new": dict(Counter(f for f, _ in new)),
                }
                full = excess > FULL_COMPILE_S
                p["full_compiles" if full else "rows"].append(row)
    out = {}
    for path, p in sorted(got.items()):
        if not p["rows"]:
            continue
        single = {
            f: [
                r["excess_s"]
                for r in p["rows"]
                if r["new"] == {f: 1}
            ]
            for f in flydsl_signature.FAMILIES
        }
        pooled = [v for vs in single.values() for v in vs] or [
            r["excess_s"] / sum(r["new"].values()) for r in p["rows"]
        ]
        shared = any(len(v) < MIN_FAMILY_EVENTS for v in single.values())
        first_s = {
            f: max(0.0, statistics.median(pooled if shared else single[f]))
            for f in flydsl_signature.FAMILIES
        }
        out[path] = {
            "forwards": p["forwards"],
            "rows": p["rows"],
            "full_compiles": p["full_compiles"],
            "single": {f: len(v) for f, v in single.items()},
            "shared": shared,
            "first_s": first_s,
        }
    return out


#: How far a peer forward's tokens may sit from a first compile's, as a factor
#: either side, to be its baseline in `stage_signature_prices` (same row count,
#: context band within one power of 2).
PEER_TOKENS = 1.25
#: The fewest peers a first compile needs for a baseline; with fewer it is
#: reported and not priced.
MIN_PEERS = 3


def _first_family_s(rows: list[dict], key: str) -> tuple[dict, dict, bool]:
    """Per family the single first compiles' ``key`` values, and ``first_s``:
    each family's median, or with fewer than `MIN_FAMILY_EVENTS` in any family
    the median over all for each (shared)."""
    from compass.cost import flydsl_signature

    single = {f: [r[key] for r in rows if r["new"] == {f: 1}] for f in flydsl_signature.FAMILIES}
    pooled = [v for vs in single.values() for v in vs] or [
        r[key] / sum(r["new"].values()) for r in rows
    ]
    shared = any(len(v) < MIN_FAMILY_EVENTS for v in single.values())
    first_s = {
        f: max(0.0, statistics.median(pooled if shared else single[f]))
        for f in flydsl_signature.FAMILIES
    }
    return single, first_s, shared


def stage_signature_prices(
    runs: Iterable[list[list[dict]]], selector, laws: dict
) -> dict[str, dict]:
    """`signature_prices` for pipeline runs, each its stages' `lines` (stage
    0's first, `record_stages`), priced on what every stage pays: a first
    compile's excess on stage k is its own device time there (stage 0's
    ``d_busy``, stage k's ``d_busy`` past stage k-1's, as the stages run
    chained) past the median own time of that stage over its peers, the
    forwards that build nothing new with the same row count, tokens within
    `PEER_TOKENS` either side and context within one power of 2; its
    ``excess_s`` is the mean over the stages, which a run charges each stage
    (`runner.overrides.first_compiles`). On MiniMax-M3.1's PP4 P CAL a router-GEMM
    build costs every stage alike (~75 ms), but an index scorer build often
    costs stage 0 several times what it costs the stages after it, which find
    the artifact stage 0 just compiled in the shared FlyDSL disk cache: the
    first stage's launch excess alone would charge every later stage stage
    0's compile. A first compile whose stage-0 launch window runs past
    `FULL_COMPILE_S` over the laws' `W_launch` is a full compile
    (``full_compiles``), one with fewer than `MIN_PEERS` peers is
    ``unbaselined``; neither is priced."""
    from compass.cost import flydsl_signature

    warm = flydsl_signature.warmed(selector)
    got: dict = defaultdict(
        lambda: {"forwards": 0, "rows": [], "full_compiles": [], "unbaselined": []}
    )
    for stages in runs:
        by = [{s["step"]: s for s in lines if not s["is_dummy_run"]} for lines in stages]
        own, info, seen = {}, [], set(warm)
        for s in stages[0]:
            rows = s.get("rows") or ()
            if s["is_dummy_run"] or "t_launch_ns" not in s or all(r[2] for r in rows):
                continue
            busy = [b.get(s["step"], {}).get("d_busy_ns") for b in by]
            if not all(busy):
                continue
            own[s["step"]] = [busy[0] / 1e9] + [
                (busy[k] - busy[k - 1]) / 1e9 for k in range(1, len(busy))
            ]
            shapes = tuple(RequestShape(q, c, bool(d)) for q, c, d in rows)
            view = BatchView(
                shapes, graph_rows=s.get("rung"), produces_output=s["produces_output"]
            )
            new = [x for x in flydsl_signature.signatures(selector, shapes) if x not in seen]
            seen.update(new)
            tokens = sum(r.query_tokens for r in shapes)
            band = min(max(r.context_tokens for r in shapes).bit_length(), 19)
            info.append((s, view, new, (len(shapes), tokens, band)))
        peers = [(k, own[s["step"]]) for s, _, new, k in info if not new]
        for s, view, new, (nr, tokens, band) in info:
            path = launch_path(view, s.get("launch", {}))
            got[path]["forwards"] += 1
            if not new:
                continue
            start, end = s["t_launch_ns"][:2]
            law = laws[host_kind(view)]["W_launch"]
            launch = (end - start) / 1e9 - sum(c * v for c, v in zip(law, (1, tokens, nr)))
            row = {"step": s["step"], "new": dict(Counter(f for f, _ in new)), "launch_s": launch}
            if launch > FULL_COMPILE_S:
                got[path]["full_compiles"].append(row)
                continue
            mine = [
                o
                for (n2, t2, b2), o in peers
                if n2 == nr and tokens / PEER_TOKENS <= t2 <= tokens * PEER_TOKENS and abs(b2 - band) <= 1
            ]
            if len(mine) < MIN_PEERS:
                got[path]["unbaselined"].append(row)
                continue
            base = [statistics.median(o[k] for o in mine) for k in range(len(own[s["step"]]))]
            stage = [a - b for a, b in zip(own[s["step"]], base)]
            got[path]["rows"].append(
                {**row, "stage_excess_s": stage, "excess_s": statistics.mean(stage), "peers": len(mine)}
            )
    out = {}
    for path, p in sorted(got.items()):
        if not p["rows"]:
            continue
        single, first_s, shared = _first_family_s(p["rows"], "excess_s")
        out[path] = {
            **{k: p[k] for k in ("forwards", "rows", "full_compiles", "unbaselined")},
            "single": {f: len(v) for f, v in single.items()},
            "shared": shared,
            "first_s": first_s,
        }
    return out


def record_stages(record) -> list[list[dict]]:
    """The lines of each pipeline stage's record of the run in the directory
    `record`, stage 0's ``steps/dp0.jsonl`` then ``steps/pp<k>.dp0.jsonl`` in
    stage order; one list for a run with no pipeline."""
    steps = Path(record) / "steps"
    out, k = [read_jsonl(steps / "dp0.jsonl")], 1
    while (f := steps / f"pp{k}.dp0.jsonl").is_file():
        out.append(read_jsonl(f))
        k += 1
    return out


def signature_entry(prices: dict[str, dict], selector) -> dict[str, dict]:
    """A host entry's `STALLS` from `signature_prices`: per path, each
    family's ``first_s``, the key `FLYDSL_KEY`, and the ``selector`` the
    builds were selected under, which a run selects under too."""
    return {
        p: {"first_s": dict(v["first_s"]), "key": FLYDSL_KEY, "selector": selector.as_entry()}
        for p, v in prices.items()
    }


def stall_entry_ok(stalls: dict) -> bool:
    """Whether `stalls` is a host entry's `STALLS`: launch paths to entries
    counted on one key of `FIRST_LAUNCH_KEYS`, each `FIRST_LAUNCH_KEY` one a
    non-negative ``first_s``, each `FLYDSL_KEY` one a non-negative ``first_s``
    per family of `flydsl_signature.FAMILIES` and its ``selector``."""
    from compass.cost import flydsl_signature

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0

    def one(v):
        if not isinstance(v, dict) or v.get("key") not in FIRST_LAUNCH_KEYS:
            return False
        if v["key"] == FIRST_LAUNCH_KEY:
            return set(v) == {"first_s", "key"} and number(v["first_s"])
        try:
            flydsl_signature.Selector.of_entry(v.get("selector"))
        except (TypeError, ValueError):
            return False
        first = v.get("first_s")
        return (
            set(v) == {"first_s", "key", "selector"}
            and isinstance(first, dict)
            and set(first) == set(flydsl_signature.FAMILIES)
            and all(number(s) for s in first.values())
        )

    return isinstance(stalls, dict) and all(one(v) for v in stalls.values()) and (
        len({v["key"] for v in stalls.values()}) <= 1
    )


def record_ranks(record) -> list[list[dict]]:
    """The lines of each DP rank record of the run in the directory `record`,
    its ``steps/dp<r>.jsonl`` (`_peers`)."""
    return [read_jsonl(p) for p in _peers(Path(record) / "steps" / "dp0.jsonl")]


def launch_wait_on() -> bool:
    """Whether `WAIT_ENV` is on: ``1`` on, ``0`` or unset off, any other refused."""
    value = os.environ.get(WAIT_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{WAIT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def _line_kind(s: dict) -> str:
    """A line's `host_kind`: ``middle`` for a forward that produces no output,
    ``prefill`` for one holding a prefill row, else ``decode``."""
    if not s["produces_output"]:
        return "middle"
    return "prefill" if any(not d for _, _, d in s.get("rows") or ()) else "decode"


def launch_waits(
    lines: list[dict],
) -> tuple[dict[int, tuple[str, int]], Counter, Counter]:
    """One rank's `lines`: per step whose line, not a dummy run, stamps its
    launch and no `blocked_ns`, and whose launch began before the device
    finished the forward before it, that forward's device end placed on the
    host clock by `_timed`'s lead, and ended after that end, ``(host kind, ns
    from the launch's start to that end)``, less the part of any MTP status
    wait in it that its label leaves out (`status_wait_after_launch`): the
    part of its `W_launch` window its host spent waiting for earlier device
    work, which a line's
    `blocked_ns` states where the blocking-call tool ran. Also per host kind,
    the forwards whose launch began before that end, and those of them that
    outlasted it (`wait_kinds`). A CUDA-graph decode's launch of a millisecond
    or less ends long before the forward queued ahead of it does; on #752's
    Kimi-K3.1 (TP8 DCP8, eager prefill) a prefill's or middle chunk's launch
    takes 175-185 ms of host work once the device has finished the forward
    before it, every token count alike, on the calibration record and the c=1
    and c=8 targets, and its window holds that forward's rest besides.

    That is where Kimi's wait sits: for 66-99% of its prefill forwards under
    128k tokens of context the previous forward's device end falls inside the
    launch window, after `W_pre`, so `prefill_wait_ns` (`PREFILL_WAIT_ENV`,
    capped at the launch's start) finds 0-1.5 ms of it (p50) in a middle
    chunk's `W_pre`, and none in an output prefill with no MTP status wait. The
    span this takes starts at the launch's start, where that one's ends."""
    waits, began, outlasted = {}, Counter(), Counter()
    end = None
    for s, start, lead, _ in _timed(lines):
        if (
            end is not None
            and not s["is_dummy_run"]
            and "t_launch_ns" in s
            and "blocked_ns" not in s
        ):
            l0, l1 = s["t_launch_ns"][:2]
            if l0 < end:
                kind = _line_kind(s)
                began[kind] += 1
                if l1 > end:
                    outlasted[kind] += 1
                    span = end - l0
                    if wait := status_wait_after_launch(s, s["produces_output"]):
                        # its label left out that wait already (`_segments`)
                        span -= max(0, min(wait[1], end) - wait[0])
                    waits[s["step"]] = (kind, span)
        end = start + s["d_busy_ns"] + lead
    return waits, began, outlasted


def wait_kinds(began: Counter, outlasted: Counter) -> list[str]:
    """The host kinds whose launches wait for the device end of the forward
    before them: those whose launches that began before it outlasted it in
    `WAIT_SHARE` of the forwards or more (`launch_waits`' counts)."""
    return sorted(k for k, n in began.items() if n and outlasted[k] >= WAIT_SHARE * n)


def wait_labels(samples: list, records) -> tuple[list, dict, list[str]]:
    """`samples` of the run records in the directories `records`, each
    `W_launch` label of a forward `launch_waits` finds waiting, in a kind
    `wait_kinds` names, less that wait; the report, per host kind, the
    forwards whose launch began before the previous forward's device end,
    those that outlasted it and, in the waiting kinds, the labels moved and
    their median wait in seconds; and those kinds. A sample is found by its
    run, the `digest`s of its record's rank files as `fit.samples` names it,
    and its DP rank."""
    found, began, outlasted = {}, Counter(), Counter()
    for record in records:
        files = _peers(Path(record) / "steps" / "dp0.jsonl")
        name = ", ".join(map(digest, files))
        for path in files:
            lines = read_jsonl(path)
            got, b, o = launch_waits(lines)
            rank = next((s.get("dp_rank", 0) for s in lines), 0)
            found[(name, rank)] = got
            began.update(b)
            outlasted.update(o)
    kinds = wait_kinds(began, outlasted)
    moved, out = defaultdict(list), []
    for s in samples:
        wait = found.get((s.provenance["run"], s.rank), {}).get(s.step)
        kind = host_kind(s.view)
        if wait and kind in kinds and wait[0] == kind and "W_launch" in s.host:
            moved[kind].append(wait[1] / 1e9)
            s = dataclasses.replace(
                s, host={**s.host, "W_launch": s.host["W_launch"] - wait[1] / 1e9}
            )
        out.append(s)
    report = {
        k: {
            "began": began[k],
            "outlasted": outlasted[k],
            "moved": len(moved[k]),
            "wait_s": statistics.median(moved[k]) if moved[k] else 0.0,
        }
        for k in sorted(began)
    }
    return out, report, kinds


#: The variable that, set to ``1``, takes a record whose run.json names
#: `BUILDS` anyway, with a warning naming them: for a one-real-run fit whose
#: server met kernel shapes no sweep had compiled (Triton specializes per
#: shape), where the few steps that waited on a compile are a known residual
#: rather than a reason to discard the run. Unset, such a record refuses.
ACCEPT_BUILDS_ENV = "COMPASS_ACCEPT_JIT_BUILDS"


def refusal(run: dict) -> str | None:
    """Why grading refuses a real run whose run.json is `run`, naming the
    modules of its `BUILDS`; None when it names none, or when
    `ACCEPT_BUILDS_ENV` is ``1`` (then a warning names them)."""
    if builds := run.get(BUILDS):
        if os.environ.get(ACCEPT_BUILDS_ENV) == "1":
            print(
                f"WARNING: {ACCEPT_BUILDS_ENV}=1 takes a record whose server ran "
                f"a JIT compile of {builds} while it served; a step may have "
                "waited on it",
                file=sys.stderr,
            )
            return None
        return (
            f"its server ran a JIT compile of {builds} while it served, "
            "so a step may have waited on it"
        )
    return None


def cut_refusal(run: dict, ranks: Iterable[list[dict]]) -> str | None:
    """Why a fit or `validate.cost` refuses a record whose run.json is `run`
    and whose rank records' lines are `ranks`, as `refusal` does, unless
    run.json times its `BUILDS` and the steps they cut (`jit_steps`) are at
    most `JIT_BOUND` of each rank's forwards."""
    if (why := refusal(run)) is None:
        return None
    if COMPILES not in run or CLOCK not in run:
        return (
            f"{why}, and its run.json has no {COMPILES} and {CLOCK} to place "
            "them among its steps"
        )
    spans = compile_spans(run)
    for lines in ranks:
        forwards = [s for s in lines if not s["is_dummy_run"]]
        if (n := len(jit_steps(forwards, spans))) > JIT_BOUND * len(forwards):
            return (
                f"its server's JIT compiles of {run[BUILDS]} overlap {n} of DP "
                f"rank {forwards[0]['dp_rank']}'s {len(forwards)} forwards, more "
                f"than {JIT_BOUND:.0%}"
            )
    return None


def compile_spans(run: dict) -> list[tuple[int, int]]:
    """Each compile run.json `run` times, as its span on the step record's
    clock: from `JIT_SLACK_NS` before its first file to its last; none
    without `CLOCK`."""
    if CLOCK not in run:
        return []
    wall, monotonic = run[CLOCK]
    return [
        (
            c["first_ns"] - wall + monotonic - JIT_SLACK_NS,
            c["last_ns"] - wall + monotonic,
        )
        for c in run.get(COMPILES, ())
    ]


def jit_steps(lines, spans) -> set[int]:
    """The steps of `lines`, one rank's record, whose window, from entry to
    exit, overlaps one of `spans`."""
    return {
        s["step"]
        for s in lines
        if any(lo <= s["t_exit_ns"] and s["t_enter_ns"] <= hi for lo, hi in spans)
    }


def jit_hosts(lines, spans) -> set[int]:
    """The steps of `lines`, one rank's record, whose host segments overlap one
    of `spans`: from the previous line's exit, where its `E` may start, or the
    first line's entry, to the step's own pull, where its `E_out` ends."""
    out, start = set(), lines[0]["t_enter_ns"] if lines else None
    for s in lines:
        if any(lo <= _pull(s) and start <= hi for lo, hi in spans):
            out.add(s["step"])
        start = s["t_exit_ns"]
    return out


def cut_spans(run: dict | None) -> list[tuple[int, int]]:
    """The spans `label_run` cuts a record's steps by, given `run`, the
    run.json `cut_refusal` took the record on: its `compile_spans`; none
    without one, or when `ACCEPT_BUILDS_ENV` takes the record whole."""
    if run is None or os.environ.get(ACCEPT_BUILDS_ENV) == "1":
        return []
    return compile_spans(run)


@dataclass(frozen=True)
class Sample:
    """One real forward, labelled.

    `device_s` is its device label, None when cut, and `cut` names why (`CUTS`,
    `PIPELINED`, or `JIT` for a step cut whole).
    `draft_s` is its draft label, None when cut, on a step with no draft
    (an output prefill of a record whose drafter proposes nothing,
    `context_only`), or on a decode whose device reached its `propose` pass
    before the host's draft copy wait.
    `propose_s` is its propose label, the part of `draft_s` that is the
    `propose` pass, on a prefill step that produces output; None elsewhere.
    `draft_kv_s` is its draft-KV label, the part of `device_s` that is the
    drafter's draft-KV pass, on a step that produces output; None elsewhere.
    `host` holds the segments it has, in seconds: no `W_post` on a middle chunk,
    no `E` on the record's first forward or after an idle engine (`idle`), none
    on a step cut `JIT` or whose segments overlap a compile (`jit_hosts`).
    `provenance` holds `source`, `run` (the run's digest), `requests` (the
    request ids the step served) and `config` (the host key the record states,
    or None).
    `dummies` holds the steps its rank ran as a DP dummy forward, which give no
    sample: the same set on each of the rank's samples.
    `admitted` is `(requests, uncached, cached)` of the requests it admits
    (`admissions`). `launch` is its line's, what its launch ran per launch
    feature (the engine's provider's `observe`), empty on a line that states
    none; under `launch.SHORT_ENV` with its view's `launch.SHORT` added.
    `blocked` is the seconds its `W_launch` left out per blocking HIP call
    that blocked, from its line's `blocked_ns`; None on a line without it.
    `passes_s` holds the seconds of each pass an EAGLE3 drafter's `propose`
    ran, from its line's `d_draft_passes_ns`, on a decode whose draft label
    stands; None elsewhere.
    `floor` names, per busy line field of a drafter part, why the profiler's
    floor left a kernel of it at its recorded length (`Floor.term`); empty on
    a cut step, without `floored` or with every term known.
    `dummy_host` holds, per dummy forward its rank ran at a step its group
    prefills, ``(step, view, host, launch)``: its view, its host segments in
    seconds and its line's launch features (`_dummy_hosts`); the same tuple on
    each of the rank's samples, empty on a trace run.
    `ladder` holds the decode rungs a calibration ladder's client run calibrates,
    on a step within that client run's graded span (`fit.samples.load`); None on
    any other step, and wherever a record is labelled without its client runs.
    `stage` is the pipeline stage its record ran at, 0 off a pipeline.
    `parked` is its step's `group_parked` under `ADMIT_PARK_ENV`, else 0.
    `save_q12` is its line's `save_poll_q` under `SAVE_POLL_ENV`, else 0.
    """

    step: int
    rank: int
    view: BatchView
    device_s: float | None
    cut: str | None
    host: dict
    idle: bool
    provenance: dict
    draft_s: float | None = None
    propose_s: float | None = None
    dummies: frozenset = frozenset()
    draft_kv_s: float | None = None
    admitted: tuple = (0, 0, 0)
    launch: dict = field(default_factory=dict)
    blocked: dict | None = None
    floor: dict = field(default_factory=dict)
    passes_s: tuple | None = None
    dummy_host: tuple = ()
    ladder: tuple | None = None
    stage: int = 0
    parked: int = 0
    save_q12: float = 0.0


class Floor:
    """What a trace run's profiler adds to a drafter kernel shorter than its
    floor: the floor, `seconds`, a machine spec's `device.profiler_floor_s`,
    and the measured points of `compass measure ops`, each a kernel's own
    length, held by kernel and grid and by kernel and shape."""

    def __init__(self, seconds: float, points) -> None:
        self.seconds = seconds
        self._at, self._known = defaultdict(list), {}
        for p in points:
            grids = p.get("grids") or [None] * len(p["kernels"])
            keys = [(k, json.dumps(g)) for k, g in zip(p["kernels"], grids) if g]
            for key in dict.fromkeys(keys + [(k, p["shape"]) for k in p["kernels"]]):
                self._at[key].append(p)

    def term(self, name: str, grid, ns: float, shape: str) -> float | str:
        """The ns the profiler added to one kernel recorded `ns` long: its
        recorded length, up to the floor, less its own (`own`), none at or
        past the floor; or why its own length is not known."""
        floor = self.seconds * 1e9
        if ns >= 2 * floor:
            return 0.0
        own = self.own(name, grid, shape)
        return own if isinstance(own, str) else max(0.0, min(ns, floor) - own)

    def own(self, name: str, grid, shape: str) -> float | str:
        """A kernel's own length in ns: the median `warm_ns` of the points
        that launch it alone, at `grid`, or with none at `shape`; or why
        there is none, naming the points that launch it among others."""
        at = shape if grid is None else json.dumps(grid)
        if (name, at) not in self._known:
            where = shape if grid is None else f"grid {grid}"
            self._known[name, at] = self._own(self._at.get((name, at), []), name, where)
        return self._known[name, at]

    @staticmethod
    def _own(found: list, name: str, where: str) -> float | str:
        alone = [p["warm_ns"] for p in found if p["kernels"] == [name]]
        if timed := [ns for ns in alone if ns is not None]:
            return statistics.median(timed)
        if alone:
            return f"{name} at {where}: its points timed no warm replay"
        if found:
            ops = ", ".join(sorted({p["op"] for p in found}))
            return f"{name} at {where} launches beside other kernels in {ops}"
        return f"no measured point launches {name} alone at {where}"


def admissions(lines: list[dict]) -> list[tuple[int, int, int]]:
    """Per line, `(requests, uncached, cached)` of the requests it admits: those
    a prefill row schedules for the first time, with their prompt tokens past
    the prefix-cache hit and within it. A request's prompt is its last prefill
    row's context; its hit, the context its first row starts from."""
    rows = [list(zip(s["batch"], (r[2] for r in s["rows"]))) for s in lines]
    prompt = {r: c for line in rows for (r, _, c), decode in line if not decode}
    seen, out = set(), []
    for line in rows:
        new = [(r, q, c) for (r, q, c), decode in line if r not in seen and not decode]
        seen.update(r for (r, _, _), _ in line)
        hits = [c - q for _, q, c in new]
        out.append((len(new), sum(prompt[r] for r, *_ in new) - sum(hits), sum(hits)))
    return out


def dp_peer_cuts(ranks) -> list[dict[int, int]]:
    """Per DP rank record of a run (`ranks`, each its lines in order), the ns
    each step's `W_pre` holds waiting for a peer at the forward's DP
    collective: `ForwardMode.decide`, which `prepare_model` runs right after
    the staging gate, returns on every rank once the group's latest member
    reaches it. A line's wait is the latest peer's arrival there (the end of
    its gate, `t_gate_ns`, else its entry) less its own, at most the part of
    `W_pre` after its gate; a line with no gate or launch stamp, or no later
    peer, has none. Dummy lines count as peers and are cut alike (their
    `dummy_host`). On #734's cell B (P at DP2) prefill forwards at a queue of
    64 and more held 2.8 ms of it in a 5.4 ms mean `W_pre` (hi), 1.0 of 3.4 (cal)."""
    at = [{s["step"]: s for s in lines} for lines in ranks]

    def arrival(s):
        return s["t_gate_ns"][1] if "t_gate_ns" in s else s["t_enter_ns"]

    out = []
    for r, lines in enumerate(ranks):
        cuts = {}
        for s in lines:
            if "t_gate_ns" not in s or "t_launch_ns" not in s:
                continue
            peers = [
                p[s["step"]] for i, p in enumerate(at) if i != r and s["step"] in p
            ]
            if not peers:
                continue
            g1, l0 = s["t_gate_ns"][1], s["t_launch_ns"][0]
            m0 = s.get("t_mtp_ns", (l0,))[0]
            after = min(l0, m0) - g1
            wait = max(arrival(p) for p in peers) - g1
            if (cut := min(wait, after)) > 0:
                cuts[s["step"]] = cut
        out.append(cuts)
    return out


#: The host-law column of a prefill engine's queue (opt-in,
#: `step_linear_fit.HOST_QUEUE_ENV`), named with its saturation: ``queue_sat<Q0>``
#: holds min(queue, Q0) (`queue_depths`, `QueueDepth`).
QUEUE_COLUMN = "queue_sat"


def queue_columns(names) -> dict[str, int]:
    """The queue columns among `names`, each to its saturation Q0."""
    return {
        n: int(n[len(QUEUE_COLUMN) :])
        for n in names
        if n.startswith(QUEUE_COLUMN) and n[len(QUEUE_COLUMN) :].isdigit()
    }


def queue_depths(sends_ns, ranks) -> dict[int, int]:
    """Per step of a run's DP rank records `ranks` (each its lines, in order;
    one record off DP) at which some rank runs a request, the engine's queue as
    the step's forwards entered: the requests handed to the engine before its
    first rank entered (`sends_ns`, the intake stamps' ``send`` ends, sorted),
    less those any rank's line at an earlier step named (each named once, at
    its prompt's final chunk). The queue is the engine's, over every DP rank:
    the API server hands each request to one of them. A dummy line names none.
    `QueueDepth` counts the same in a run."""
    steps: dict[int, list] = defaultdict(list)
    for lines in ranks:
        for s in lines:
            steps[s["step"]].append(s)
    done, out = 0, {}
    for n in sorted(steps):
        group = steps[n]
        if not all(s["is_dummy_run"] for s in group):
            enter = min(s["t_enter_ns"] for s in group)
            out[n] = bisect.bisect_left(sends_ns, enter) - done
        done += sum(len(s.get("named") or ()) for s in group if not s["is_dummy_run"])
    return out


class QueueDepth:
    """One DP rank's part of `queue_depths` as a run counts it, a batch at a
    time: the requests its engine had taken (its scheduler's arrivals as it
    scheduled the batch; a dummy's, as at its last batch) less those an earlier
    batch named, a row at its prompt's final chunk named once as the record's
    lines name it (`parity`). The ranks' parts summed are the engine's queue."""

    def __init__(self) -> None:
        self.named: set = set()
        self.arrived = 0

    def at(self, arrived: int | None, req_ids=(), final=None) -> int:
        """This rank's part of the queue before a batch of `req_ids`, whose row
        i is at its prompt's final chunk when `final[i]` (None: every row, as
        `parity` names a batch marking no final chunk), `arrived` requests in
        (None: as at the last batch, a dummy's, which runs no request); it then
        counts the batch's."""
        if arrived is not None:
            self.arrived = arrived
        q = self.arrived - len(self.named)
        final = [True] * len(req_ids) if final is None else final
        self.named.update(r for r, f in zip(req_ids, final) if f)
        return q


def admit_x(admitted: tuple) -> tuple[int, int, int]:
    """The `admit` law's features of a forward's `admitted`: 1 if it admits a
    request, then the prompt tokens past the hits and within them, summed over
    every request it admits."""
    requests, uncached, cached = admitted
    return min(requests, 1), uncached, cached


def admit_park_x(admitted: tuple, parked: int) -> tuple[int, int, int, int]:
    """`admit_x` and the step's `parked` (`group_parked`): the `admit` law's
    features under `ADMIT_PARK_ENV`."""
    return (*admit_x(admitted), parked)


def group_tokens(lines) -> int | None:
    """The real tokens among a data-parallel step's `moe_rows`: ATOM's
    `num_tokens_across_dp` summed over every rank's line at that step, a dummy
    rank's one row. None when a rank's line is missing."""
    return None if None in lines else sum(q for s in lines for q, _, _ in s["rows"])


def empty_dummies(line: dict, lines) -> bool:
    """Whether a data-parallel step's dummy forwards ran as empty batches: the
    `moe_tokens` that `line`, one rank's, states fall below the scheduled tokens
    of `lines`, every rank's (`group_tokens`), a dummy rank's row among them.
    False where the line states none or a rank's line is missing."""
    stated = line.get("moe_tokens")
    return stated is not None and None not in lines and stated < group_tokens(lines)


def group_tails(ranks: Iterable[list[dict]]) -> dict[int, int]:
    """The steps at which some rank of `ranks`, one run's rank records as their
    lines, finishes a prompt's prefill: its line names a request (`named`
    holds a request at its first final chunk) or says one finishes again
    (`finishes_prompt`), or it runs prefill rows alone and produces output, which
    tells a second finish in a record without that field. By step, the group's
    `running_bs` (`BatchView.group_tail_bs`), which that line states as
    `target_bs` where its rows are fewer."""
    return {
        s["step"]: s.get("target_bs") or len(s["rows"])
        for lines in ranks
        for s in lines
        if not s["is_dummy_run"]
        and (
            s.get("named")
            or s.get("finishes_prompt")
            or s.get("produces_output")
            and not any(decode for *_, decode in s["rows"])
        )
    }


def context_only(lines: list[dict]) -> bool:
    """Whether one rank's record `lines` is a P/D producer's whose drafter
    writes its context K/V and proposes nothing (`Drafter.context_kv_only`):
    some forward ran a draft-KV pass (`d_draft_kv_ns`) and none a `propose`
    pass (`d_propose_ns`), which every drafter that proposes times."""
    return any("d_draft_kv_ns" in s for s in lines) and not any(
        "d_propose_ns" in s for s in lines
    )


def group_prefills(ranks: Iterable[list[dict]]) -> frozenset[int]:
    """The steps at which some rank of `ranks`, one run's rank records as their
    lines, prefills: its line, not a dummy run, holds a prefill row."""
    return frozenset(
        s["step"]
        for lines in ranks
        for s in lines
        if not s["is_dummy_run"] and any(not d for _, _, d in s["rows"])
    )


def group_decodes(ranks: list[list[dict]]) -> frozenset[int]:
    """The steps of `group_prefills` at which another rank of `ranks` decodes:
    its line, not a dummy run, holds decode rows alone."""
    return group_prefills(ranks) & frozenset(
        s["step"]
        for lines in ranks
        for s in lines
        if not s["is_dummy_run"] and all(d for _, _, d in s["rows"])
    )


def prefill_duties(lines: list[dict], prefills) -> list[float | None]:
    """Per line of one rank's `lines`, in order, its `shape.PrefillDuty` at
    its `t_enter_ns` over the lines before it, each from `t_enter_ns` to
    `t_exit_ns` and a prefill forward when its step is in `prefills`; None for
    each when some line lacks either stamp."""
    if any("t_enter_ns" not in s or "t_exit_ns" not in s for s in lines):
        return [None] * len(lines)
    duty, out = PrefillDuty(), []
    for s in lines:
        enter, exit_ = s["t_enter_ns"] * 1e-9, s["t_exit_ns"] * 1e-9
        out.append(duty.at(enter))
        duty.add(enter, exit_, s["step"] in prefills)
    return out

def _peers(path: Path) -> list[Path]:
    """The rank records of `path`'s run, itself among them: those beside it."""
    return sorted(path.parent.glob(path.name.split("dp")[0] + "dp*[0-9].jsonl"))


def digest(record) -> str:
    """The record's file name and the head of its bytes' SHA-256."""
    path = Path(record)
    return f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"


def host_kind(view: BatchView) -> str:
    """`decode`, `prefill`, or `middle` for a step that produces no output."""
    if not view.produces_output:
        return "middle"
    return "prefill" if view.prefill else "decode"


def _timed(lines) -> list[tuple[dict, int, int, int | None]]:
    """Each line with a device window, its device start, gaps and busy times
    summed, the host clock's lead over that device clock there, and the
    `forward_done_event` of the output forward before it, or None."""
    device, timed, done = 0, [], None
    for s in lines:
        if "d_busy_ns" in s:
            start = device + s.get("d_gap_ns", 0)
            device = start + s["d_busy_ns"]
            timed.append((s, start, done))
            if s["produces_output"]:
                done = None
                if "d_target_ns" in s:
                    done = start + s["d_target_ns"] + s.get("d_draft_kv_ns", 0)
    bounds = [
        s["t_mtp_ns"][1] - d if "t_mtp_ns" in s and d is not None else None
        for s, _, d in timed
    ]
    waits = [b for b in bounds if b is not None]
    first, recent, tight = min(waits[:ANCHORS], default=0), deque(maxlen=ANCHORS), []
    for b in bounds:
        if b is not None:
            recent.append(b)
        tight.append(min(recent) if len(recent) == ANCHORS else first)
    lows = [
        s.get("t_launch_event_ns", s["t_launch_ns"][0]) - start for s, start, _ in timed
    ]
    margins = [t - low for t, low in zip(tight, lows) if low <= t or not waits]
    if not margins:
        raise ValueError("every launch bound exceeds the MTP status waits' bound")
    gap = min(margins)
    return [(s, start, t - gap, d) for (s, start, d), t in zip(timed, tight)]


def mtp_copy(lines) -> dict[int, tuple[int, bool]]:
    """Per forward with an MTP status wait after an output forward that marks
    its target: the nanoseconds from that forward's `forward_done_event`, after
    its target and draft-KV pass, to the wait's return, and whether the wait
    began before the event. The lead places the event no later than it ran
    while the fastest recent status copy holds still, so the time is an upper
    bound."""
    copy = {}
    for s, _, lead, done in _timed(lines):
        if "t_mtp_ns" in s and done is not None:
            m0, m1 = s["t_mtp_ns"]
            copy[s["step"]] = (m1 - done - lead, m0 < done + lead)
    return copy


def host_paced_drafts(lines) -> set[int]:
    """The steps whose device reached their `propose` pass, after their target
    and draft-KV pass and placed by the lead, before their host's draft copy
    wait began: the host queues the pass just before that wait, so the device
    waited for it there."""
    return {
        s["step"]
        for s, start, lead, _ in _timed(lines)
        if ("t_draft_recv_ns" in s or "t_draft_read_ns" in s)
        and "d_target_ns" in s
        and start + s["d_target_ns"] + s.get("d_draft_kv_ns", 0) + lead
        < s.get("t_draft_recv_ns", s.get("t_draft_read_ns"))[0]
    }


def _paced(lines, mtp: bool = True) -> set[int]:
    """The prefill steps of `lines` whose labelled device work, the target's
    and on a step that produces output its draft-KV pass, ends within
    `PACED_S` of their host launch's end, either side, placed on the host
    clock by the lead `_timed` gives: their device ran at the launch's pace.
    On a record with no speculative decode (`mtp` false) the target's work is
    the whole window, `d_busy_ns`."""
    paced = set()
    target = "d_target_ns" if mtp else "d_busy_ns"
    for s, start, lead, _ in _timed(lines):
        if s["is_dummy_run"] or target not in s or "t_launch_ns" not in s:
            continue
        if not any(not decode for _, _, decode in s["rows"]):
            continue
        work = s[target] + s.get("d_draft_kv_ns", 0) * s["produces_output"]
        if abs(start + work + lead - s["t_launch_ns"][1]) <= PACED_S * 1e9:
            paced.add(s["step"])
    return paced


def _host_cut(lines) -> tuple[set[int], set[int]]:
    """The steps whose device start precedes their host launch end, and the
    MTP decodes whose device reached the propose pass before the host's draft
    copy wait; neither, on `lines` with no decode step and no token read exit,
    since only a decode step is cut by them."""
    output_end, timed = None, []
    for s, start, _, _ in _timed(lines):
        bound = None
        if "t_recv_ns" in s and output_end is not None:
            bound = s["t_recv_ns"][1] - output_end
        if "t_read_ns" in s:  # its own tokens: read after its target ran
            bound = s["t_read_ns"][1] - start - s.get("d_target_ns", 0)
        if s["produces_output"]:
            output_end = start + s["d_busy_ns"]
        timed.append((s, start, bound))
    bounds = [b for _, _, b in timed if b is not None]
    decodes = {
        s["step"]
        for s, _, _ in timed
        if not s["is_dummy_run"] and all(r[2] for r in s["rows"])
    }
    if not bounds:
        if not decodes:
            return set(), set()
        raise ValueError(
            "no token read exit (`t_recv_ns` or `t_read_ns`) ties the record's "
            "host and device clocks"
        )
    # Steps before the first anchor read the first ones.
    first, recent, exposed = min(bounds[:ANCHORS]), deque(maxlen=ANCHORS), set()
    for s, start, bound in timed:
        if bound is not None:
            recent.append(bound)
        if start + min(recent, default=first) < s["t_launch_ns"][1]:
            exposed.add(s["step"])
    return exposed, decodes & host_paced_drafts(lines)

def busy_gaps(lines: list[dict]) -> list[bool]:
    """Per line, whether the engine was busy in the gap before it, holding a
    request an earlier line scheduled and this line or a later one schedules
    again. A busy loop steps on at its next pull; an idle one waits there for an
    arrival, which the gap then holds."""
    spans: dict = {}
    for i, s in enumerate(lines):
        for r in s["batch"]:
            spans[r[0]] = (spans.get(r[0], (i,))[0], i)
    opened = [0] * (len(lines) + 1)
    for first, last in spans.values():
        opened[first + 1] += 1
        opened[last + 1] -= 1
    return [n > 0 for n in itertools.accumulate(opened[:-1])]


def join_holds(steps: list[dict], path) -> None:
    """Put into each step the ns its engine held for offload loads
    (`parity.holds`, ``t_hold_ns``) between the step before's exit and its
    own entry, as ``hold_ns``; a step with none gets no key."""
    holds = sorted(tuple(h["t_hold_ns"]) for h in read_jsonl(path))
    starts = [t0 for t0, _ in holds]
    exits = [-math.inf] + [s["t_exit_ns"] for s in steps[:-1]]
    for step, after in zip(steps, exits):
        if "t_enter_ns" not in step:
            continue
        i = bisect.bisect_left(starts, after)
        held = 0
        while i < len(holds) and holds[i][1] <= step["t_enter_ns"]:
            held += holds[i][1] - holds[i][0]
            i += 1
        if held:
            step["hold_ns"] = held


def _read(record, floored=None) -> list[dict]:
    path = Path(record)
    lines = read_jsonl(path)
    if (pulls := path.with_suffix(".pulls.jsonl")).exists():
        join_stamps(lines, pulls)
    if (holds := path.with_suffix(".holds.jsonl")).exists():
        join_holds(lines, holds)
    if (busy := path.with_suffix(".busy.jsonl")).exists():
        got = {b.pop("step"): b for b in read_jsonl(busy)}
        for s in lines:
            s.update(got.get(s["step"], {}))
        if floored is not None:
            for s, row in zip(lines, floored(path)):
                s.update(row)
    elif _traced(path):
        raise ValueError(
            f"{record} is a trace run's record with no {busy.name}; its own "
            "`compass record --trace` writes it"
        )
    return lines


def _traced(record: Path) -> bool:
    """Whether `record` is a trace run's: its busy lines are beside it, so its
    `steps` directory copied alone still says so, or its run directory holds
    `TRACE`."""
    busy = record.with_suffix(".busy.jsonl")
    return busy.exists() or (record.parent.parent / TRACE).is_dir()


def _pull(step: dict) -> int:
    return step.get("t_pull_ns", step["t_exit_ns"])


def in_flight_cap(head, pp: int) -> int:
    """The most forwards the head of a pipeline of `pp` stages keeps in
    flight, as the engine file beside its rank record `head` (``dp<r>.jsonl``)
    states it (`PP_MAX_INFLIGHT`), or `pp` where the file or the field is
    absent, a record of an engine that did not state it. A cap that is not a
    positive integer refuses."""
    engine = Path(head).with_suffix(".engine.json")
    cap = read_json(engine).get(PP_MAX_INFLIGHT, pp) if engine.is_file() else pp
    if type(cap) is not int or cap < 1:
        raise ValueError(
            f"{engine} states {PP_MAX_INFLIGHT} {cap!r}, not a positive integer"
        )
    return cap


def waited(steps: list[dict], n: int, cap: int) -> int | None:
    """The head's last forward before `n` whose ack `n` is scheduled after, or
    None, where the head ran `steps` with at most `cap` forwards in flight
    (`in_flight_cap`): `n - cap`, which leaves the in-flight queue only at the
    last stage's ack, its tokens or a middle chunk's bare ack, or a later one
    producing output and holding a request of `n`'s, every request of a batch
    with a decode in it, else the requests `n` decodes."""
    mine = {k: d for (k, *_), (*_, d) in zip(steps[n]["batch"], steps[n]["rows"])}
    for m in range(n - 1, max(n - cap, 0) - 1, -1):
        s, decode = steps[m], any(d for *_, d in steps[m]["rows"])
        held = any(k in mine and (decode or mine[k]) for k, *_ in s["batch"])
        if m == n - cap or (s["produces_output"] and held):
            return m
    return None


def released(head: list[dict], n: int, pp: int, cap: int, exit_of) -> tuple:
    """Forward `n`'s releases in a pipeline of `pp` stages whose head ran
    `head` with at most `cap` forwards in flight: the head's, at the last
    stage's exit of the forward whose ack it waits for (`waited`), and every
    later stage's, at the head's call, the later of the head's previous exit
    and that release; each None where nothing holds it. `exit_of(k, m)` is
    stage `k`'s exit of forward `m`, measured or predicted, in ns."""
    w = waited(head, n, cap)
    tokens = None if w is None else exit_of(pp - 1, w)
    if not n:
        return tokens, None
    call = exit_of(0, n - 1)
    return tokens, call if tokens is None else max(call, tokens)


def label(
    record, run: str | None = None, split_rule=None, spans=()
) -> tuple[list[Sample], list[dict]]:
    """The record's samples, in step order, and its table's rows.

    `run` names the run in each sample's provenance, the record's `digest` by
    default; `split_rule` rebuilds an older record's split, as above; `spans`
    are the compiles its steps are cut by (`cut_spans`), none by default. A
    data-parallel record's `group_dummies` and `group_max_tokens` are read from
    the rank records beside it.
    """
    lines = _read(record)
    stalled = None
    if launch_stall_on():
        peers = (
            [read_jsonl(p) for p in _peers(Path(record))]
            if lines and "moe_rows" in lines[0]
            else [lines]
        )
        stalled = launch_stalls(peers)
    starts = [_pull(s) for s in lines]
    return _label(
        record,
        lines,
        run,
        starts,
        split_rule,
        None,
        None,
        spans=spans,
        stalled=stalled,
        parked=group_parked([lines]) if admit_park_on() else None,
    )


def label_run(
    records,
    run: str | None = None,
    split_rule=None,
    floored=None,
    spans=(),
    stage: int | None = None,
) -> list[tuple[list[Sample], list[dict]]]:
    """`label` of each of `records`, one run's DP ranks, cut by `spans`, with
    each `E` from the latest pull over the ranks before the same forward, a
    trace run's drafter labels under `floored`, its busy lines less the
    profiler's floor (`parity.busy.floored`), under `DP_PEER_CUT_ENV` each
    `W_pre` less its wait for a peer (`dp_peer_cuts`), and under
    `DUMMY_LOOP_ENV` each DP dummy's engine loop (`_dummy_hosts`,
    `group_busy`). A rank that ran only DP's dummy forwards gives no sample
    and no row. Ranks whose line counts differ by more than the forward a
    stopped server leaves on some refuse. `stage` is the pipeline stage the
    ranks ran at, None off a pipeline: its samples name it, its decode steps
    are cut as `PIPELINED`, and each `E` runs from no earlier than the
    forward's release, read with the pipeline's other stages
    (`_from_release`)."""
    ranks = [_read(r, floored) for r in records]
    counts = {Path(r).name: len(x) for r, x in zip(records, ranks) if x}
    if counts and max(counts.values()) - min(counts.values()) > 1:
        raise ValueError(
            f"the run's rank records hold {counts} lines, so their forwards "
            "do not pair up"
        )
    n = max(map(len, ranks), default=0)
    starts = [max(_pull(x[i]) for x in ranks if i < len(x)) for i in range(n)]
    dummy_ranks, peaks = group_dummies(ranks), group_peaks(ranks)
    sent = _group_rows(records[0], ranks) if len(records) > 1 else {}
    widths = group_draft_widths(ranks, stated_engine(records[0])) if records else {}
    tails, prefills = group_tails(ranks), group_prefills(ranks)
    decodes = group_decodes(ranks)
    stalled = launch_stalls(ranks) if launch_stall_on() else None
    cuts = dp_peer_cuts(ranks) if len(ranks) > 1 and dp_peer_cut_on() else None
    loop = group_busy(ranks) if len(ranks) > 1 and dummy_loop_on() else None
    parked = group_parked(ranks) if admit_park_on() else None
    return [
        (
            ([], [])
            if x and all(s["is_dummy_run"] for s in x)
            else _label(
                r,
                x,
                run,
                starts if stage is None else _from_release(r, stage, starts),
                split_rule,
                dummy_ranks,
                peaks,
                tails,
                prefills,
                spans,
                stage,
                stalled=stalled,
                peer_cut=None if cuts is None else cuts[i],
                group_busy=loop,
                parked=parked,
                sent=sent,
                widths=widths,
                decodes=decodes,
            )
        )
        for i, (r, x) in enumerate(zip(records, ranks))
    ]


def _group_rows(record, ranks) -> dict[int, tuple]:
    """`group_rows` of `ranks`, the rank records beside `record` as their
    lines, under the buckets `record` states and two-batch overlap where its
    host key's engine states it, as `_label` reads it."""
    key = Path(record).with_suffix(".key.json")
    tbo = (read_json(key) if key.exists() else {}).get("engine", {}).get("enable_tbo")
    return group_rows(ranks, stated_buckets(record, ENGINE), bool(tbo))


def _from_release(record, stage: int, starts: list) -> list:
    """`starts`, the times each line's next `E` runs from, each moved to that
    next line's release where later (`released`), on `record`, pipeline stage
    `stage`'s rank record, read with its pipeline's other rank records of its
    DP rank beside it: stage 0's `dp<r>.jsonl`, stage k's `pp<k>.dp<r>.jsonl`,
    and the head's cap on forwards in flight (`in_flight_cap`). Stages whose
    line counts differ refuse, as does a line entered before its release."""
    path = Path(record)
    rank = "dp" + path.name.split("dp", 1)[1]
    paths = [path.with_name(rank)]
    while (more := path.with_name(f"pp{len(paths)}.{rank}")).exists():
        paths.append(more)
    stages = [read_jsonl(p) for p in paths]
    if len({len(s) for s in stages}) > 1:
        raise ValueError(
            f"{record}'s pipeline stages hold {[len(s) for s in stages]} lines, "
            "and each runs every forward"
        )

    def exit_of(k: int, m: int) -> int:
        return stages[k][m]["t_exit_ns"]

    out, cap = list(starts), in_flight_cap(paths[0], len(stages))
    for n, s in enumerate(stages[stage][1:], 1):
        tokens, call = released(stages[0], n, len(stages), cap, exit_of)
        if (release := call if stage else tokens) is None:
            continue
        if (early := release - s["t_enter_ns"]) > 0:
            raise ValueError(
                f"{record} step {s['step']} enters {early * 1e-6:.3f} ms before "
                "the release it waits for"
            )
        out[n - 1] = max(out[n - 1], release)
    return out


def _segments(s: dict, output: bool) -> dict:
    """A line's host segments within its forward, in ns, as the module says:
    `W_pre`, `W_launch`, and where it stamps them `W_inputs`, `W_recv`,
    `W_post` (on a forward with `output`) and `E_out`."""
    enter, (l0, l1) = s["t_enter_ns"], s["t_launch_ns"]
    g0, g1 = s.get("t_gate_ns", (l0, l0))
    r0, r1 = s.get("t_recv_ns", s.get("t_read_ns", (l1, l1)))
    m0, m1 = s.get("t_mtp_ns", (l0, l0))
    # an MTP status wait after the launch is no part of the pre-launch window
    late = m0 >= l0
    blocked = s.get("blocked_ns")
    host = {"W_pre": g0 - enter + (l0 if late else m0) - g1}
    host["W_launch"] = r0 - l0 - sum((blocked or {}).values())
    if wait := status_wait_after_launch(s, output):
        host["W_launch"] -= wait[1] - wait[0]
    if "t_mtp_ns" in s:
        host["W_inputs"] = 0 if late else l0 - m1
    if "t_pp_recv_ns" in s:  # the receive waits for the stage before's send
        p0, p1 = s["t_pp_recv_ns"]
        host["W_recv"], host["W_launch"] = p0 - l0, host["W_launch"] - (p1 - p0)
    if output:
        d0, d1 = s.get("t_draft_recv_ns", s.get("t_draft_read_ns", (0, 0)))
        host["W_post"] = s["t_exit_ns"] - r1 - (d1 - d0)
    if "t_pull_ns" in s:
        host["E_out"] = s["t_pull_ns"] - s["t_exit_ns"]
    return host


def status_wait_after_launch(s: dict, output: bool) -> tuple[int, int] | None:
    """Line `s`'s MTP status wait, its start and end in ns, where it began after
    the launch's start on a forward with `output` whose line states no
    `blocked_ns`; else None. ATOM waits there for the previous output forward
    (`take_deferred_spec_status`), whose target end a run's exit waits for
    after the launch, so the wait is no host work of its `W_launch`; on a
    line with `blocked_ns` that tool already takes it out, and a middle chunk's
    exit waits for no output."""
    if not output or "blocked_ns" in s or "t_mtp_ns" not in s:
        return None
    m0, m1 = s["t_mtp_ns"]
    return (m0, m1) if m0 > s["t_launch_ns"][0] else None


#: The segments a dummy forward's `dummy_host` holds: those within its forward.
DUMMY_SEGMENTS = ("W_pre", "W_inputs", "W_launch", "W_post")


#: The engine-loop segments a dummy forward's `dummy_host` holds under
#: `DUMMY_LOOP_ENV`, beside its `DUMMY_SEGMENTS`.
DUMMY_LOOP_SEGMENTS = ("E", "E_out")


def _dummy_hosts(
    lines,
    peaks,
    tails,
    peer_cut=None,
    starts=None,
    busy=None,
    dropped=frozenset(),
    decodes=frozenset(),
) -> tuple:
    """`Sample.dummy_host` of a rank's `lines`: each dummy forward at a step
    its group prefills, its line holding a prefill row, with its view, the
    group's fields from `peaks` and `tails` (`group_peaks`, `group_tails`),
    `decodes` (`group_decodes`) and
    its line's `group_needs_eager`, its `DUMMY_SEGMENTS` in seconds, `W_pre`
    less its `peer_cut` (`dp_peer_cuts`) where one is given, and its line's
    launch features; none at a step of
    `dropped`, whose host segments overlap a compile (`jit_hosts`). Given
    `busy` (`group_busy`, by line index) and `starts` (`label_run`'s), its
    `DUMMY_LOOP_SEGMENTS` too: ``E`` from the start before its line where
    `busy` holds there, ``E_out`` where its line states its pull."""
    from compass.pricing.step.step_linear import dummy_view

    out = []
    keep = DUMMY_SEGMENTS + (DUMMY_LOOP_SEGMENTS if busy is not None else ())
    for i, s in enumerate(lines):
        rows = s.get("rows") or ()
        if not (s["is_dummy_run"] and "t_launch_ns" in s and rows) or rows[0][2]:
            continue
        if s["step"] in dropped:
            continue
        view = dummy_view(
            BatchView(
                (RequestShape(1, 1, False),),
                moe_routed_rows=s.get("moe_rows"),
                moe_tokens=s.get("moe_tokens"),
                dp_rank=s["dp_rank"],
                group_max_tokens=peaks.get(s["step"]),
                group_needs_eager=s.get("group_needs_eager", False),
                group_tail=s["step"] in tails,
                group_tail_bs=tails.get(s["step"]),
                group_decodes=s["step"] in decodes,
            )
        )
        view = dataclasses.replace(view, produces_output=s["produces_output"])
        host = _segments(s, s["produces_output"])
        if peer_cut:
            host["W_pre"] -= peer_cut.get(s["step"], 0)
        if busy is not None and 0 < i < len(busy) and busy[i]:
            host["E"] = s["t_enter_ns"] - starts[i - 1] - s.get("hold_ns", 0)
        host = {k: host[k] * 1e-9 for k in keep if k in host}
        out.append((s["step"], view, host, with_short(s.get("launch", {}), view)))
    return tuple(out)


def _label(
    record,
    lines,
    run,
    starts,
    split_rule,
    dummy_ranks,
    peaks,
    tails=None,
    prefills=None,
    spans=(),
    stage=None,
    stalled=None,
    peer_cut=None,
    group_busy=None,
    parked=None,
    sent=None,
    widths=None,
    decodes=None,
) -> tuple[list[Sample], list[dict]]:
    """`label` of `record`'s `lines`, each `E` from `starts` at the line before;
    `prefills` the steps its group prefills at (`group_prefills`), read from
    the rank records beside it when None; `spans` the compiles it is cut by;
    `decodes` its `group_decodes`, given and read with `prefills`;
    `stage` the pipeline stage it ran at, None off a pipeline; `stalled` the
    steps cut as `STALLED` (`launch_stalls`), none when None; `peer_cut` by
    step the ns each `W_pre` leaves out (`dp_peer_cuts`), none when None;
    `group_busy` by line index (`group_busy`), with which each dummy's engine
    loop is labelled too (`DUMMY_LOOP_ENV`), none when None; `parked` by step
    each sample's `parked` (`group_parked`), 0 when None; `sent` by step the
    rows each rank's MoE gather sends (`group_rows`) and `widths` by step the
    batch its group's block drafter ran at (`group_draft_widths`), read with
    `peaks` from the rank records beside it when those are."""
    path = Path(record)
    steps = [s for s in lines if not s["is_dummy_run"]]
    dummies = frozenset(s["step"] for s in lines if s["is_dummy_run"])
    if not steps or "t_enter_ns" not in steps[0]:
        raise ValueError(
            f"{record} has no timed steps; a fit needs a real run's record"
        )
    if "d_busy_ns" not in steps[0]:
        raise ValueError(
            f"{record} has no device windows (`d_busy_ns`); a fit labels a step "
            "by its device time"
        )
    # A stage's decodes are cut whole, and a stage before the last reads no token.
    exposed, early = _host_cut(lines) if stage is None else (set(), set())
    traced = _traced(path)
    jit, jit_host = jit_steps(lines, spans), jit_hosts(lines, spans)
    copy = mtp_copy(lines)
    mtp = any("d_target_ns" in s for s in steps)
    # A stage's window holds its receive's wait for the stage before.
    window_prefill = _prefill_label() == "record" and not traced and stage is None
    paced = _paced(lines, mtp) if window_prefill else set()
    exposed_max = prefill_exposed_max() if window_prefill else None
    key = path.with_suffix(".key.json")
    config = read_json(key) if key.exists() else None
    tbo = (config or {}).get("engine", {}).get("enable_tbo")
    only_kv = context_only(lines)
    run = run or digest(record)
    samples, table, prev, ranks = [], [], None, None
    busy, admits = busy_gaps(lines), admissions(lines)
    if prefills is None:
        group = (
            [read_jsonl(p) for p in _peers(path)] if "moe_rows" in steps[0] else [lines]
        )
        prefills, decodes = group_prefills(group), group_decodes(group)
    duties = prefill_duties(lines, prefills)
    save_q = save_poll_q(lines) if save_poll_on() else None
    dummy_host = ()
    if dummies and not traced and "moe_rows" in steps[0]:
        if dummy_ranks is None:
            peers = [read_jsonl(p) for p in _peers(path)]
            dummy_ranks, peaks = group_dummies(peers), group_peaks(peers)
            tails, sent = group_tails(peers), _group_rows(path, peers)
            widths = group_draft_widths(peers, stated_engine(path))
        dummy_host = _dummy_hosts(
            lines,
            peaks,
            tails or {},
            peer_cut,
            starts,
            group_busy,
            dropped=jit_host,
            decodes=decodes,
        )
    for i, s in enumerate(lines):
        if s["is_dummy_run"]:
            prev = s
            continue
        dp, tokens = "moe_rows" in s, s.get("moe_tokens")
        split = s.get("tbo_tokens")
        if dp and dummy_ranks is None:
            peers = [read_jsonl(p) for p in _peers(path)]
            dummy_ranks, peaks = group_dummies(peers), group_peaks(peers)
            tails, sent = group_tails(peers), _group_rows(path, peers)
            widths = group_draft_widths(peers, stated_engine(path))
        if dp and tokens is None:
            if ranks is None:
                ranks = [{t["step"]: t for t in read_jsonl(p)} for p in _peers(path)]
            group = [r.get(s["step"]) for r in ranks]
            tokens = group_tokens(group)
            if tokens is not None and tbo:
                if split_rule is None:
                    raise ValueError(
                        f"{record} step {s['step']} states no two-batch-overlap "
                        "split under enable_tbo, and no split rule was given to "
                        "rebuild it"
                    )
                split = split_rule(group)
        empty = False
        if dp and dummy_ranks.get(s["step"], 0) and s.get("moe_tokens") is not None:
            if ranks is None:
                ranks = [{t["step"]: t for t in read_jsonl(p)} for p in _peers(path)]
            empty = empty_dummies(s, [r.get(s["step"]) for r in ranks])
        view = BatchView(
            tuple(RequestShape(q, c, bool(d)) for q, c, d in s["rows"]),
            graph_rows=s["rung"],
            moe_routed_rows=s.get("moe_rows"),
            draft_moe_routed_rows=s.get("draft_moe_rows"),
            draft_group_bs=(widths or {}).get(s["step"]) if dp else None,
            draft_bs=s.get("draft_bs"),
            draft_rows=s.get("draft_rows"),
            target_bs=s.get("target_bs"),
            decode_tokens=s.get("decode_tokens"),
            produces_output=s["produces_output"],
            micro_batch_tokens=None if split is None else tuple(map(tuple, split)),
            moe_tokens=tokens,
            dp_rank=s["dp_rank"] if dp else None,
            group_dummies=dummy_ranks.get(s["step"], 0) if dp else 0,
            empty_dummies=empty,
            group_max_tokens=peaks.get(s["step"]) if dp else None,
            group_rows=(sent or {}).get(s["step"]) if dp else None,
            group_needs_eager=s.get("group_needs_eager", False),
            group_tail=dp and s["step"] in (tails or ()),
            group_tail_bs=(tails or {}).get(s["step"]) if dp else None,
            group_prefills=dp and s["step"] in prefills,
            group_decodes=dp and s["step"] in decodes,
            prefill_duty=duties[i],
            recurrent_state=tuple(s["kda"]) if "kda" in s else None,
            replayssm=tuple(s["replayssm"]) if "replayssm" in s else None,
        )
        cut = None
        # An untraced prefill labelled from its own window (`PREFILL_LABEL_ENV`):
        # its MTP target's, or with no speculative decode the whole window.
        windowed = (
            view.prefill
            and "b_target_ns" not in s
            and ("d_target_ns" in s or not mtp)
            and window_prefill
        )
        if s["step"] in jit:
            cut = JIT
        elif view.prefill and view.decode:
            cut = "mixed"
        elif not view.prefill and stage is not None:
            cut = PIPELINED
        elif not view.prefill and s["step"] in exposed:
            cut = "exposed"
        elif not view.prefill and traced:
            cut = "traced"
        elif view.prefill and "b_target_ns" not in s and not windowed:
            cut = "untraced"
        elif windowed and s["step"] in paced:
            cut = "paced"
        elif (
            windowed
            and exposed_max is not None
            and s["step"] in exposed
            and _prefill_tokens(s) <= exposed_max
        ):
            cut = "exposed"
        elif stalled and s["step"] in stalled:
            cut = STALLED
        elif mtp and "d_target_ns" not in s:
            cut = "unsplit"
        gap = 0 if view.prefill else s.get("d_gap_ns", 0)
        device = None if cut else (gap + s["d_busy_ns"]) * 1e-9
        draft = propose = draft_kv = passes = None
        if not (cut or view.prefill or s["step"] in early or DRAFT_PASSES not in s):
            passes = tuple(p * 1e-9 for p in s[DRAFT_PASSES])
        if "d_target_ns" in s:  # an MTP record: the target alone, no gap
            target = s["d_target_ns"]
            if view.produces_output:  # the pass precedes forward_done_event
                draft_kv = s.get("d_draft_kv_ns")
                target += draft_kv or 0
            draft = (s["d_busy_ns"] - target) * 1e-9
            if only_kv:  # no draft past the draft-KV pass: the tail is the target's
                kv = 0 if view.produces_output else s.get("d_draft_kv_ns", 0)
                target = s["d_busy_ns"] - kv
                draft = None if view.produces_output else kv * 1e-9
            device = None if cut else target * 1e-9
        if windowed and not cut:  # its own window, as an MTP decode's above
            propose = s.get("d_propose_ns") if view.produces_output else None
        elif view.prefill and not cut:  # a trace run's busy time
            target, draft = s["b_target_ns"], s.get("b_draft_ns")
            draft_kv = s.get("b_draft_kv_ns") if view.produces_output else None
            target += draft_kv or 0
            device = target * 1e-9
            draft = None if draft is None else (draft - (draft_kv or 0)) * 1e-9
            propose = s.get("b_propose_ns") if view.produces_output else None
        enter, blocked = s["t_enter_ns"], s.get("blocked_ns")
        host = _segments(s, host_kind(view) != "middle")
        if prefill_waits():
            host = take_prefill_wait(host, prev, s, host_kind(view))
        if peer_cut:
            host["W_pre"] -= peer_cut.get(s["step"], 0)
        if "t_mtp_ns" in s and s["t_mtp_ns"][0] > s["t_launch_ns"][0]:
            host["L_mtp"] = 0  # a wait after the launch holds no launch back
        elif copy.get(s["step"], (0, False))[1]:
            host["L_mtp"] = copy[s["step"]][0]
        idle = prev is not None and not busy[i]
        if prev is not None and not idle:
            host["E"] = enter - starts[i - 1] - s.get("hold_ns", 0)
        if traced or s["step"] in jit_host:
            host = {}
        host = {k: v * 1e-9 for k, v in host.items()}
        provenance = {
            "source": "record",
            "run": run,
            "requests": [r[0] for r in s["batch"]],
            "config": config,
        }
        if windowed and not cut:
            provenance["prefill_label"] = "record"
        samples.append(
            Sample(
                s["step"],
                s["dp_rank"],
                view,
                device,
                cut,
                host,
                idle,
                provenance,
                None if cut or s["step"] in early else draft,
                None if cut or propose is None else propose * 1e-9,
                dummies,
                None if cut or draft_kv is None else draft_kv * 1e-9,
                admits[i],
                with_short(s.get("launch", {}), view),
                None if blocked is None else {k: v * 1e-9 for k, v in blocked.items()},
                {} if cut else s.get("floor", {}),
                passes,
                dummy_host,
                stage=stage or 0,
                parked=(parked or {}).get(s["step"], 0),
                save_q12=save_q[i] if save_q else 0.0,
            )
        )
        gap_ns = s.get("d_gap_ns")
        table.append(
            {
                "step": s["step"],
                "d_busy_s": s["d_busy_ns"] * 1e-9,
                "d_gap_s": None if gap_ns is None else gap_ns * 1e-9,
                "launch_exposed": s["step"] in exposed,
                "idle": idle,
                **{k: host.get(k) for k in (*HOST_SEGMENTS, "W_inputs", "E_out")},
                "label_s": device,
                "draft_s": draft,
                "cut": cut,
            }
        )
        prev = s
    return samples, table


def write_table(record, table: list[dict]) -> Path:
    """Write `table`, `label`'s rows for `record`, beside it; return its path."""
    path = Path(record).with_suffix(".cost.jsonl")
    lines = [{"version": TABLE_VERSION}, *table]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def builds_since(since_ns: int) -> dict:
    """run.json's entries for each aiter JIT module or compiled kernel with a
    file written at or after `since_ns`, wall clock nanoseconds: its name in
    `BUILDS`, and in `COMPILES` each compile, one per artifact (`NAMES`), with
    its first and last such file's mtime; {} when none was.

    aiter builds a module the first time a process meets a kernel variant its
    image did not prebuild, and keeps it for every later process of that aiter
    tree; the step that meets it waits on the build, about a minute for
    `mha_varlen_fwd`'s. A module counts, named by its directory under its
    root's ``build`` (`node._roots`), when a path inside that directory was
    written at or after `since_ns`, so a build the server's stop cut short
    counts too, and the modules a start builds, before ``/health`` answers, do
    not. A module another server of the same aiter tree built meanwhile counts
    as well, since this server may have waited on it. So does each kernel
    compiled the same way, each named by its file, FlyDSL's by its directory.

    ATOM's compile cache, ``~/.cache/atom``, is left out: each start derives a
    directory of its own there, points Triton and Inductor into it, and the
    stop removes it, so every process pays its compiles. Under
    ``COMPASS_KEEP_COMPILED=1`` a start reuses a kept directory there
    (`compass.engines.atom.run.kept_cache_dir`), still left out: what it holds
    is what every process paid before; a record's listing of compile-cache
    writes (the kit's) places a new write in its windows for the stall gate."""
    spans = {}
    atom_cache = Path(os.path.expanduser("~/.cache/atom"))
    for root, compiler in node._roots().items():
        if root.is_relative_to(atom_cache):
            continue  # ATOM's compiled-graph cache: never a build (docstring)
        for top, _, files in os.walk(root):
            for path in (Path(top, f) for f in files):
                with suppress(FileNotFoundError):  # a temporary since renamed
                    ns = path.lstat().st_mtime_ns
                    parts = path.relative_to(root).parts
                    if ns >= since_ns and (named := node.NAMES[compiler](parts)):
                        key = (compiler, named[0], str(Path(root, *named[1])))
                        first, last = spans.get(key, (ns, ns))
                        spans[key] = (min(first, ns), max(last, ns))
    if not spans:
        return {}
    compiles = [
        {"compiler": c, "name": n, "artifact": a, "first_ns": f, "last_ns": t}
        for (c, n, a), (f, t) in sorted(spans.items(), key=lambda kv: kv[1])
    ]
    return {BUILDS: sorted({n for _, n, _ in spans}), COMPILES: compiles}
