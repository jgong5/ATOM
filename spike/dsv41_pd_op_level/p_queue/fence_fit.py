"""#5384's own fence law (patchfence.py's COMPASS_STORE_LOAD_FENCE) from the ungraded records' Store load lines
([OFFLOAD-LOAD-PROF]): load_s = LAD of total_ms - unpack_ms on chunks (IRLS); kernel_s = p50 of unpack_ms a
window over the loads under 8 ms a window; window 630 chunks, as the dashboard session's rule.
usage: fence_fit.py OUT.json LOG..."""
import json, re, sys, math
out, logs = sys.argv[1], sys.argv[2:]
R = re.compile(r'chunks=(\d+) windows=(\d+).*?unpack_ms=([\d.]+).*?total_ms=([\d.]+)')
rows = []
for p in logs:
    for line in open(p):
        m = R.search(line)
        if m: rows.append(tuple(float(x) for x in m.groups()))
def lad(xy):
    a, b = 1.0, 0.03
    for _ in range(200):
        w = [1.0 / max(abs(y - a - b * x), 1e-3) for x, y in xy]
        sw = sum(w); sx = sum(wi * x for wi, (x, _) in zip(w, xy)); sy = sum(wi * y for wi, (_, y) in zip(w, xy))
        sxx = sum(wi * x * x for wi, (x, _) in zip(w, xy)); sxy = sum(wi * x * y for wi, (x, y) in zip(w, xy))
        d = sw * sxx - sx * sx; nb = (sw * sxy - sx * sy) / d; na = (sy - nb * sx) / sw
        if abs(na - a) < 1e-9 and abs(nb - b) < 1e-12: break
        a, b = na, nb
    return a, b
xy = [(c, t - u) for c, wnd, u, t in rows]
a, b = lad(xy)
per = sorted(u / max(1, math.ceil(c / 630)) for c, wnd, u, t in rows)
kept = [v for v in per if v < 8.0]
k = kept[len(kept) // 2]
err = sorted(abs((a + b * x) - y) / max(y, 1e-6) for x, y in xy)
law = {"window": 630, "load_s": [round(a * 1e-3, 7), round(b * 1e-3, 9)], "kernel_s": round(k * 1e-3, 6),
       "fit": {"logs": logs, "loads": len(rows), "kept_for_kernel": len(kept),
               "rule": "ungraded #5384 records only: load_s = LAD (IRLS) of total_ms - unpack_ms on chunks; kernel_s = p50 of unpack_ms a window (630 chunks) over the loads under 8 ms a window",
               "load_rel_err_p50": round(err[len(err)//2], 3)}}
json.dump(law, open(out, 'w'), indent=1)
print(json.dumps(law)[:600])
