"""insitu_trend.py CALLS_DIR: within each prefill forward of 8192+ tokens, the first 20 layers' calls of a kind (one
shape a forward): each call's time over the median of those 20, by layer; and the first layer's over the median by
the device idle before the forward. A clock that falls under sustained load shows as a rising trend. Stdlib."""
import gzip, json, statistics as st, sys, collections
D = sys.argv[1]
KINDS = {
    "moe1 (fused_moe_ stage 1)": lambda k: k[3].startswith("mfma_moe1"),
    "moe2 (fused_moe_ stage 2)": lambda k: k[3].startswith("mfma_moe2"),
    "dispatch": lambda k: k[3].startswith("EpDispatchIntraNode"),
    "combine": lambda k: k[3].startswith("EpCombineIntraNode"),
    "blockscale mxpsh": lambda k: k[3].startswith("flydsl_mxpsh"),
    "blockscale mxfp8 k8192": lambda k: k[3].startswith("flydsl_mxfp8_4wave_v5_k8192"),
    "aten add (memory-bound)": lambda k: k[4] == "aten::add",
}
out = collections.defaultdict(lambda: collections.defaultdict(list))
gap = collections.defaultdict(lambda: collections.defaultdict(list))
for r in (0, 1):
    prev = None
    with gzip.open(f"{D}/dp{r}.calls.jsonl.gz", "rt") as f:
        f.readline()
        for line in f:
            fw = json.loads(line)
            ks = [k for k in fw["k"] if k[1] > 0]
            if not ks:
                continue
            start = min(k[0] for k in ks)
            idle = (start - prev) / 1e3 if prev else None
            prev = max(k[0] + k[1] for k in ks)
            if fw["tokens"] < 8192 or idle is None:
                continue
            for kind, pred in KINDS.items():
                calls = [k for k in ks if pred(k)][:20]
                if len(calls) < 20:
                    continue
                med = st.median(c[1] for c in calls)
                for j, c in enumerate(calls):
                    out[kind][j].append(c[1] / med)
                g = "<1" if idle < 1 else "1-20" if idle < 20 else "20-200" if idle < 200 else ">=200"
                gap[kind][g].append(st.median(c[1] for c in calls[:3]) / med)
for kind in KINDS:
    v = out[kind]
    if not v:
        continue
    print(f"{kind} (n forwards {len(v[0])}): layer j call / median of the 20:",
          " ".join(f"{j}:{st.median(v[j]):.3f}" for j in range(20)))
    print("    first 3 layers / median, by idle ms before the forward:",
          {g: (len(x), round(st.median(x), 3)) for g, x in sorted(gap[kind].items())})
