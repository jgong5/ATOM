"""alone_vs_insitu.py CALLS_DIR POINTS.jsonl: each measured point at prefill T 32768 B 1 (a one-sequence chunk, the
group full) against the same leaf's calls in trace2's forwards of 32768 tokens on one rank whose peer also ran 32768
(G 65536): a call is a run of consecutive kernels one cpu_op launched, keyed by its kernels and its last kernel's grid,
as a point's kernels and grids are; per key, the point's cold time per call (alone) against the calls' median device
time (in situ). Context-dependent kinds are matched only where the point's kernels and grids match. Stdlib."""
import gzip, json, statistics as st, sys, collections
D, P = sys.argv[1], sys.argv[2]
OPS = {"aiter_routed.gemm_a8w8_blockscale.default": "aiter::gemm_a8w8_blockscale",
       "aiter.fused_moe_.default": "aiter::fused_moe_",
       "aiter.v41_mhc_pre_delayed.default": None,
       "aiter._fused_norm_rope_attn_rope_cast_fwd.default": "aiter::_fused_norm_rope_attn_rope_cast_fwd",
       "aiter.gemm_a16w16.default": None, "aiter_routed.per_group_quant.default": None,
       "aiter.silu_and_mul_mxfp8_fuse.default": None, "aiter_routed.top_k_per_row_decode.default": None,
       "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits": None,
       "aiter.rmsnorm2d_fwd_.default": None, "aten.add.Tensor": "aten::add"}
pts = [json.loads(l) for l in open(P)]
pts = [p for p in pts if p["shape"] == "prefill T=32768 B=1" and p["op"] in OPS and p["cold_ns"]]
fw = {}
for r in (0, 1):
    with gzip.open(f"{D}/dp{r}.calls.jsonl.gz", "rt") as f:
        f.readline()
        fw[r] = [json.loads(l) for l in f]
calls = collections.defaultdict(list)   # (kernel tuple, last grid) -> [dur us]
for i in range(min(len(fw[0]), len(fw[1]))):
    if not (fw[0][i]["tokens"] == fw[1][i]["tokens"] == 32768):
        continue
    for r in (0, 1):
        ks = [k for k in fw[r][i]["k"] if k[2] == 3]
        run = []
        for k in ks + [None]:
            if run and (k is None or k[4] != run[-1][4]):
                key = (tuple(dict.fromkeys(x[3] for x in run)), tuple(run[-1][5] or ()))
                calls[key].append(sum(x[1] for x in run))
                run = []
            if k is not None:
                run.append(k)
# index calls by last kernel name and grid for loose matching
by_last = collections.defaultdict(list)
for (names, grid), v in calls.items():
    by_last[(names[-1], grid)].append((names, v))
rows = collections.defaultdict(list)
for p in pts:
    names = tuple(dict.fromkeys(p["kernels"] or []))
    grid = tuple((p["grids"] or [None])[-1] or ())
    if not names:
        continue
    got = calls.get((names, grid))
    how = "exact"
    if not got:
        cand = by_last.get((names[-1], grid), [])
        got = [x for _, v in cand for x in v]
        how = "last kernel"
    if not got:
        continue
    insitu = st.median(got)
    rows[p["op"]].append((p["cold_ns"] / 1e3, insitu, len(got), how, names[-1][:60], grid, p.get("context")))
for op, v in rows.items():
    a = sum(x[0] for x in v); b = sum(x[1] for x in v)
    print(f"== {op}: {len(v)} points matched, alone / in situ, summed {a/b:.3f}, per point median {st.median(x[0]/x[1] for x in v):.3f}")
    for x in sorted(v, key=lambda x: -x[1])[:6]:
        print(f"   alone {x[0]:9.1f} us  in situ {x[1]:9.1f} us (n {x[2]}, {x[3]})  {x[0]/x[1]:.3f}  {x[4]} {x[5]} ctx {x[6]}")
