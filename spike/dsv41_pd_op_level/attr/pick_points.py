"""pick_points.py OUT.jsonl TAR...: from measure-ops unit tars, every measured prefill point at T 32768 B 1 (one
sequence, the group full: no G, no W) of every op, and every fused_moe_ point, each as op, shape, context,
cold_ns, warm_ns, copies, calls, kernels, grids and its leaf's tensor shapes. Stdlib, streamed."""
import json, sys, tarfile
out = open(sys.argv[1], "w")
n = kept = 0
for path in sys.argv[2:]:
    with tarfile.open(path) as t:
        for m in t:
            if not (m.isfile() and m.name.endswith("/ops.jsonl") and "/round" in m.name):
                continue
            f = t.extractfile(m)
            for raw in f:
                n += 1
                if b'"refused"' in raw:
                    continue
                full = raw.startswith(b'{"shape": "prefill T=32768 B=1"')
                if not (full or b'"op": "aiter.fused_moe_.default"' in raw[:400]):
                    continue
                d = json.loads(raw)
                leaf = json.loads(d["leaf"])
                shapes = {k: v["shape"] for k, v in leaf["args"].items() if isinstance(v, dict) and "shape" in v}
                ints = {k: v for k, v in leaf["args"].items() if type(v) is int}
                out.write(json.dumps({"src": m.name, "op": d["op"], "shape": d["shape"], "context": d.get("context"),
                                      "cold_ns": d.get("cold_ns"), "warm_ns": d.get("warm_ns"), "copies": d.get("copies"),
                                      "calls": d.get("calls"), "kernels": d.get("kernels"), "grids": d.get("grids"),
                                      "shapes": shapes, "ints": ints, "routing": d.get("routing"),
                                      "parts_ns": d.get("parts_ns")}) + "\n")
                kept += 1
    print(path, "lines", n, "kept", kept, flush=True)
