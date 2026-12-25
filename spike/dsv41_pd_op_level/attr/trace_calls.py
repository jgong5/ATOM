"""trace_calls.py TRACE.json.gz OUT.jsonl.gz: one rank's kineto trace reduced to its forwards, each with its
device rows and the aiter / torch op that launched each. Stdlib only, streamed.

Per forward (an ``ATOM::forward`` range): tokens, run (ATOM::run_model start), end, and ``k``: each kernel,
memcpy or memset launched inside the forward on a stream that runs kernels, as
[start_us, dur_us, stream, name, op, grid], start-ordered; ``op`` is the innermost cpu_op on the launching
thread whose range holds the launch call (``-`` when none). A first line lists the trace's streams.
"""
import bisect
import gzip
import json
import re
import sys

CHUNK = 1 << 24
SKIP = re.compile(r"[\s,]*")
GPU = ("kernel", "gpu_memcpy", "gpu_memset")
RUNTIME = ("cuda_runtime", "cuda_driver")


def events(path):
    decode = json.JSONDecoder().raw_decode
    with gzip.open(path, "rt") as f:
        buf = ""
        while (at := buf.find('"traceEvents"')) < 0:
            chunk = f.read(CHUNK)
            if not chunk:
                raise ValueError("no traceEvents")
            buf += chunk
        buf, pos = buf[buf.index("[", at) + 1:], 0
        while True:
            pos = SKIP.match(buf, pos).end()
            if buf.startswith("]", pos):
                return
            try:
                e, pos = decode(buf, pos)
            except json.JSONDecodeError:
                chunk = f.read(CHUNK)
                if not chunk:
                    raise
                buf, pos = buf[pos:] + chunk, 0
                continue
            yield e


def main(src, dst):
    ranges, runs, launches, gpu, ops, computes = [], [], {}, [], {}, set()
    for e in events(src):
        cat, ts = e.get("cat"), e.get("ts")
        if cat == "user_annotation":
            if e["name"].startswith("ATOM::forward"):
                ranges.append((ts, ts + e["dur"], e["name"]))
            elif e["name"] == "ATOM::run_model":
                runs.append(ts)
        elif cat == "cpu_op":
            ops.setdefault(e["tid"], []).append((ts, ts + e["dur"], e["name"]))
        elif cat in RUNTIME and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = (ts, e["tid"])
        elif cat in GPU:
            a = e["args"]
            gpu.append((ts, e["dur"], a.get("stream"), e["name"], a["correlation"], a.get("grid")))
            if cat == "kernel":
                computes.add(a.get("stream"))
    ranges.sort()
    runs.sort()
    starts = [r[0] for r in ranges]
    for tid in ops:
        ops[tid].sort()
    opstarts = {tid: [o[0] for o in v] for tid, v in ops.items()}

    def op_of(t, tid):
        v = ops.get(tid)
        if not v:
            return "-"
        i = bisect.bisect_right(opstarts[tid], t) - 1
        best = "-"
        # innermost: the latest-starting op that still holds t; nested ops start after their parent
        j, seen = i, 0
        while j >= 0 and seen < 64:
            o = v[j]
            if o[0] <= t <= o[1]:
                return o[2]
            j -= 1
            seen += 1
        return best

    fw = [{"tokens": int(re.search(r"tokens=(\d+)", r[2]).group(1)), "f0": r[0], "f1": r[1],
           "run": runs[bisect.bisect_left(runs, r[0])] if bisect.bisect_left(runs, r[0]) < len(runs) and runs[bisect.bisect_left(runs, r[0])] <= r[1] else r[0],
           "k": []} for r in ranges]
    gpu.sort()
    for ts, dur, stream, name, corr, grid in gpu:
        if stream not in computes:
            continue
        la = launches.get(corr)
        if la is None:
            continue
        i = bisect.bisect_right(starts, la[0]) - 1
        if i < 0 or not (fw[i]["run"] <= la[0] <= ranges[i][1]):
            continue
        fw[i]["k"].append([round(ts, 3), round(dur, 3), stream, name, op_of(la[0], la[1]), grid])
    with gzip.open(dst, "wt") as f:
        f.write(json.dumps({"streams": sorted(map(str, computes)), "forwards": len(fw)}) + "\n")
        for x in fw:
            f.write(json.dumps(x) + "\n")
    print(src, "forwards", len(fw), "gpu rows", len(gpu), "streams", sorted(map(str, computes)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
