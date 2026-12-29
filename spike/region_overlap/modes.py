"""modes.py LOG... [--last N] [--names a,b,...]: from HIP logs taken at
AMD_LOG_LEVEL=5, each graph in the order HIP instantiated it: how HIP replays
it, node by node (`Complex graph detected`, with its segments and their mean
nodes) or by segment (`ScheduleNodesIntoBatches`: nodes and segments), and,
where the log holds packets (mask AQL), each graph's launches and the hardware
queues their packets went to. --last N keeps the last N graphs of at least
--min-nodes nodes (100), named in turn by --names."""

import argparse
import collections
import re

LINE = re.compile(r"^:\d:.*?: *(\d+) us: \[pid:(\d+) tid: (0x[0-9a-f ]+)\] (.*)$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SEG = re.compile(
    r"ScheduleNodesIntoBatches: Total nodes = (\d+), total segments = (\d+)"
)
NBN = re.compile(r"Complex graph detected: (\d+) segments, avg length ([\d.]+)")


def read(paths):
    """[(mode, nodes, segments, exec handle or None, Counter of packet queues)],
    one a graph in instantiation order; a graph's exec handle is the first
    hipGraphLaunch after its instantiation that names a new handle."""
    graphs, launches, cur = [], [], {}
    for path in paths:
        with open(path, errors="replace") as f:
            for raw in f:
                m = LINE.match(ANSI.sub("", raw.rstrip("\n")))
                if not m:
                    continue
                tid, msg = m[3].strip(), m[4]
                if s := SEG.search(msg):
                    graphs.append(["segment", int(s[1]), int(s[2])])
                    continue
                if s := NBN.search(msg):
                    segs, avg = int(s[1]), float(s[2])
                    graphs.append(["node by node", round(segs * avg), segs])
                    continue
                q = re.search(
                    r"HWq=(0x[0-9a-f]+), id=\d+, (Dispatch|Barrier\w+) Header", msg
                )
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
    by = collections.defaultdict(collections.Counter)
    seen = []
    for ex, qs in launches:
        by[ex].update(qs)
        if ex not in seen:
            seen.append(ex)
    return graphs, [(ex, by[ex], sum(1 for e, _ in launches if e == ex)) for ex in seen]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--last", type=int, default=0)
    p.add_argument("--names", default="")
    p.add_argument("--min-nodes", type=int, default=100)
    a = p.parse_args()
    names = a.names.split(",") if a.names else []
    for path in a.logs:  # a file a process: HIP appends its pid to the name
        graphs, launched = read([path])
        big = [(i, g) for i, g in enumerate(graphs) if g[1] >= a.min_nodes]
        if a.last:
            big = big[-a.last :]
        print(
            f"== {path}: {len(graphs)} graphs instantiated, {len(big)} shown, {len(launched)} launched"
        )
        # graphs are launched in instantiation order: the last launched handles are the last shown
        tail = launched[-len(big) :] if big and len(launched) >= len(big) else []
        for k, (i, (mode, nodes, segs)) in enumerate(big):
            name = names[k] if k < len(names) else f"graph {i}"
            line = f"{name}: {mode}, {nodes} nodes, {segs} segments, {nodes / segs:.2f} a segment"
            if tail:
                ex, qs, n = tail[k]
                line += (
                    f"; exec {ex}, {n} launches, {len(qs)} hardware queues {dict(qs)}"
                )
            print(line)


if __name__ == "__main__":
    main()
