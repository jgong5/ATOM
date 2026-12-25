# SPDX-License-Identifier: MIT
"""callers.py FILE...: for each py-spy raw (collapsed) file, one process, the share of its samples that wait on the
clock socket (leaf `readinto (socket.py)`), then, of the rest (its busy samples), the share under each frame NAMES lists
and the TOP (default 8) leaf frames, line numbers dropped. The hot-spot shares in jgong5/ATOM#5758 are these busy
shares. callers.py [--top N] FILE...; stdlib only, spike-only."""

import collections
import re
import sys

NAMES = ["first_done", "project_ps", "_serve_decide", "_next_stop", "pd_note", "settle_ps", "spans_average",
         "_poll_kv_transfer_progress", "drain (atom/kv_transfer", "process_completions", "mooncake_store_server.py",
         "transfer.py", "generate_latest", "stage_stream.py", "_ipc_forward", "take_grant", "_serve_poll", "_at_stop",
         "_serve_take", "pd_tasks", "scheduler.py", "yield_gil", "gc_utils", "tokeniz"]
LINE = re.compile(r":\d+\)")


def main() -> None:
    args, top = sys.argv[1:], 8
    if args[:1] == ["--top"]:
        top, args = int(args[1]), args[2:]
    for path in args:
        busy, n, hit, leaf = 0, 0, collections.Counter(), collections.Counter()
        for line in open(path, errors="replace"):
            stack, _, c = line.rstrip("\n").rpartition(" ")
            if not c.isdigit():
                continue
            c = int(c)
            n += c
            frames = [LINE.sub(")", f) for f in stack.split(";") if not f.startswith(("process ", "thread "))]
            if not frames or frames[-1].startswith("readinto (socket.py"):
                continue
            busy += c
            leaf[frames[-1]] += c
            joined = ";".join(frames)
            for name in NAMES:
                if name in joined:
                    hit[name] += c
        print(f"== {path.rsplit('/', 1)[-1]}: {n} samples, {n - busy} ({(n - busy) / max(n, 1):.0%}) on the clock "
              f"socket, {busy} busy")
        for name in NAMES:
            if hit[name]:
                print(f"   {hit[name] / busy:6.1%} {name}")
        for f, c in leaf.most_common(top):
            print(f"   leaf {c / max(busy, 1):6.1%} {f[:140]}")


if __name__ == "__main__":
    main()
