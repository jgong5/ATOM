"""graphs2.py LOG...: from HIP logs taken at AMD_LOG_LEVEL=5 with the CODE bit in
AMD_LOG_MASK (16384, decimal: HIP reads the mask with atoi), each process's graphs
in the order HIP instantiated them: its mode (by segment, from
`ScheduleNodesIntoBatches`, or node by node after `Complex graph detected`), its
nodes and segments, and the parallel streams it created (`Creating N parallel
streams`, which HIP prints in GraphExec::Init right after scheduling a graph with
parallel branches; 0 for a graph with one stream)."""

import gzip
import re
import sys

SEG = re.compile(
    r"ScheduleNodesIntoBatches: Total nodes = (\d+), total segments = (\d+)"
)
NBN = re.compile(r"Complex graph detected: (\d+) segments, avg length ([\d.]+)")
NEW = re.compile(r"\[hipGraph\] Creating (\d+) parallel streams for device (\d+)")
FAIL = re.compile(r"UpdateStreams failed for device id:(\d+)")


def read(path):
    graphs, fails = [], 0
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            if m := SEG.search(line):
                graphs.append(["segment", int(m[1]), int(m[2]), 0])
            elif m := NBN.search(line):
                segs = int(m[1])
                graphs.append(["node by node", round(segs * float(m[2])), segs, 0])
            elif m := NEW.search(line):
                if graphs and graphs[-1][3] == 0:
                    graphs[-1][3] = int(m[1])
                else:  # no scheduling line before it (segment scheduling off)
                    graphs.append(["unscheduled", 0, 0, int(m[1])])
            elif FAIL.search(line):
                fails += 1
    return graphs, fails


def main():
    for path in sys.argv[1:]:
        graphs, fails = read(path)
        forked = [g for g in graphs if g[3] > 0]
        modes = {}
        for g in graphs:
            modes[g[0]] = modes.get(g[0], 0) + 1
        print(
            f"== {path}: {len(graphs)} graphs, {len(forked)} with parallel streams, "
            f"{len(graphs) - len(forked)} with one stream; modes {modes}; "
            f"{fails} UpdateStreams failed"
        )
        for i, (mode, nodes, segs, streams) in enumerate(graphs):
            if nodes >= 100 or streams:
                print(
                    f"graph {i}: {mode}, {nodes} nodes, {segs} segments, {streams} parallel streams"
                )


if __name__ == "__main__":
    main()
