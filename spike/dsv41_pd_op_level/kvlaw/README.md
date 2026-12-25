# #5384 lever (d): KV-side laws for the PD sims

Fitted on ungraded records only (the pair's cal and hi records); the graded reals only validate.

- `host_P_relay47.json`: P's host laws (`dd0cf8e8577e`) with the relay term refit, 103.0 ms to 4.7 ms fixed
  (`relay.py`, `relay_net.py`: P seq's first step entry to D's app call, joined by transfer id, net of the sim's own
  answer build; p50 over requests alone on D's loop). Passed as `HOST_P` (a law file `--host-laws` takes).
- `mooncake_store_entry_{c8,c128}_load5384d.json`: the Store entries with `load_s` refit, 3.94 ms + 597 us a chunk to
  1.31 ms + 25.0 us a chunk (L1 relative error over every ok `[OFFLOAD-LOAD-PROF]` load of P's cal and hi server logs;
  the tail above each band's p90, the unpack, is not in the law). Passed as `STORE_ENTRY`.
- `COMPASS_KV_NOTICE_AT_FORWARD=1` (compass/engines/atom/kv/connector.py): P's chunked send's write-done notice at the
  send's end, not at the next KV poll.
- `kvlaw.py`, `est_*.py`, `kvlaw_rows.py`, `combo.py`: the measurements and static stage-substitution estimates.
