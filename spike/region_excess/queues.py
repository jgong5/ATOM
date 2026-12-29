"""queues.py LOG...: a HIP log taken at AMD_LOG_LEVEL=5 (API|AQL|QUEUE|CODE): for each graph launched with at least
`BIG` packets a launch, how many launches, and its packets by hardware queue. A pass's graphs hold thousands of
kernels; a leaf's graph a few."""
import collections
import re
import sys

BIG = 1000
LINE = re.compile(r"^:\d:.*?: *(\d+) us: \[pid:\d+ tid: (0x[0-9a-f ]+)\] (.*)$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
launches, cur = [], {}
for path in sys.argv[1:]:
    with open(path, errors="replace") as f:
        for raw in f:
            m = LINE.match(ANSI.sub("", raw.rstrip("\n")))
            if not m:
                continue
            tid, msg = m[2].strip(), m[3]
            q = re.search(r"HWq=(0x[0-9a-f]+), id=\d+, (Dispatch|BarrierAND|BarrierValue) Header", msg)
            if q:
                if (ln := cur.get(tid)) is not None:
                    ln[1][q[1]] += 1
                continue
            api = re.match(r"^\s*(hip\w+) \( ?(.*?) ?\)\s*$", msg)
            if api:
                if api[1] == "hipGraphLaunch":
                    ln = (api[2].split(",")[0].strip(), collections.Counter())
                    launches.append(ln)
                    cur[tid] = ln
                else:
                    cur[tid] = None
by = collections.defaultdict(list)
for ex, qs in launches:
    by[ex].append(qs)
for ex, ls in by.items():
    total = collections.Counter()
    for qs in ls:
        total.update(qs)
    if sum(total.values()) / len(ls) >= BIG:
        print(f"graph {ex}: {len(ls)} launches, {len(total)} hardware queues, packets {dict(total)}")
