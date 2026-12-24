<!-- SPDX-License-Identifier: MIT -->
# The step record and its compare

Record a run by setting `ATOM_COMPASS_PARITY_RECORD` to a directory before
starting it, real or simulated; `__init__.py` says what each line holds.
Beside each `dp<r>.jsonl`, the rank's first step writes `dp<r>.engine.json`,
the engine its runner resolved: `keyed` (`compass/engines/atom/run/step_grid.py`),
which holds the ladder the runner replays and each context-parallel width
above 1; the scheduler's bounds
`max_num_seqs`, `max_num_batched_tokens` and `max_model_len`;
`num_kvcache_blocks`, the KV block count the runner's `allocate_kv_cache` set;
`enable_prefix_caching`, which a JIT sweep's plan reads
(`compass/engines/atom/drive/sweep_plan.py`); `min_final_prefill_rows`, only
above 0 and in no key, the fewest rows the forward finishing a prompt runs,
and `replays_state`, only when true and in no key, whether a prefix hit
rebuilds the per-request state a hash block below it, both of which a JIT
sweep's plan reads; `pp_max_inflight`, only on a pipeline stage and in no
key, the most forwards the head keeps in flight
(`atom/model_engine/pp_engine_core.py`'s `pp_max_inflight`), which the stage
labels and the recurrence's gate read off the head's file, the stage count
where it states none; and `prefill_buckets`, the prefill
token-graph buckets the runner recorded, empty where it recorded none, which a
step linear fit pads prefill to.
A simulated run also writes `dp<r>.cost.jsonl`, a line per step saying what
its charge was made of (`_group_step_seconds` in
`compass/engines/atom/runner/overrides.py` says what each line holds).
A 1P1D decode instance also writes `transfers.jsonl` (`transfers` in
`__init__.py` says what it joins). On a real Mooncake P/D side, every worker writes
`dp<r>.tp<t>.writes.jsonl` too, a line per KV write it served or write-done it
received, a write-done's line saying when its write request was sent, and a
line per write request none answered (`writes.py` says what each line holds),
and a consumer's worker `dp<r>.tp<t>.receives.jsonl`, a line per receive it
completed. `python -m compass.tools.report.kv_receive OUT` splits each receive
of a deployment's decode side from its write-done to the first forward holding
it (`kv_receive.py` says how).

A real run's lines also state the time each launch blocked in HIP, `blocked_ns`,
which `W_launch` leaves out (`compass/pricing/step/step_labels.py`), when the
run starts with `ROCP_TOOL_LIBRARIES` naming the blocking-call tool:
`python -m compass.tools.parity.blocked DIR` builds it into `DIR` with `g++`
against ROCm's rocprofiler-sdk and prints its path (`blocked.py` says what it
times). A trace run takes no host labels, so it needs no tool.

Compare two records with

```
python -m compass.tools.parity REAL_DIR SIMULATED_DIR
```

It prints `compare`'s report as JSON: per DP rank, the first step whose
decision differs (null where none does), the steps compared and how many are
identical, and each request's DP rank in both.

`python -m compass.tools.parity.recurrence REAL_DIR` gates the host/device
recurrence on a real record with device windows (`recurrence.py` says how).

`scripts/compass/parity_one_node.sh` runs the whole test on one node: a real
run of `traffic.py`'s workload (DP-attention DP2, plain TP2, or DeepSeek-V4-Pro at DP8;
its header says how to pick), then a simulated one that replays the real
run's arrivals and step times (`replay.py`), then the compare.
