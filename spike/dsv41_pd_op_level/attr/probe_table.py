"""probe_table.py PROBE_DIR CALLS_DIR VARIANT...: probe.sh's points per variant against trace2's in situ, per leaf:
each variant's time per call over the in-situ median of the same leaf (`alone_vs_insitu.py`'s matching: kernels and
last grid, in forwards of 32768 tokens on both ranks), for the kinds (e) follows; and each variant's card clock and
power while its points ran (clocks.py's samples at or above 1 GHz, the card busy). Stdlib only.
"""

import gzip
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

KINDS = {
    "aiter._fused_norm_rope_attn_rope_cast_fwd.default": "norm_rope",
    "aiter.v41_mhc_pre_delayed.default": "mhc_pre",
    "aiter_routed.gemm_a8w8_blockscale.default": "blockscale",
    "aiter.fused_moe_.default": "fused_moe_",
    "aiter.silu_and_mul_mxfp8_fuse.default": "silu_mul",
    "aiter_routed.per_group_quant.default": "per_group_quant",
    "aten.add.Tensor": "add",
    "aiter.gemm_a16w16.default": "gemm_a16w16",
    "aiter.rmsnorm2d_fwd_.default": "rmsnorm",
}


def insitu(d):
    fw = {}
    for r in (0, 1):
        with gzip.open(f"{d}/dp{r}.calls.jsonl.gz", "rt") as f:
            f.readline()
            fw[r] = [json.loads(x) for x in f]
    calls = defaultdict(list)
    for i in range(min(len(fw[0]), len(fw[1]))):
        if not fw[0][i]["tokens"] == fw[1][i]["tokens"] == 32768:
            continue
        for r in (0, 1):
            run = []
            for k in [k for k in fw[r][i]["k"] if k[2] == 3] + [None]:
                if run and (k is None or k[4] != run[-1][4]):
                    names = tuple(dict.fromkeys(x[3] for x in run))
                    calls[names[-1], tuple(run[-1][5] or ())].append(
                        sum(x[1] for x in run)
                    )
                    run = []
                if k is not None:
                    run.append(k)
    # fused_moe_'s kernels come from several cpu ops: its call is moe1 to moe2 of one layer
    for r in (0, 1):
        for i in range(len(fw[r])):
            if fw[r][i]["tokens"] != 32768 or fw[1 - r][i]["tokens"] != 32768:
                continue
            ks, start = fw[r][i]["k"], None
            for j, k in enumerate(ks):
                if (
                    "MoeSortingChunkCount" in k[3]
                    or "MoeSortingMultiPhaseKernel_P0" in k[3]
                ):
                    start = j
                if k[3].startswith("mfma_moe2") and start is not None:
                    calls["fused_moe_", ()].append(
                        sum(x[1] for x in ks[start : j + 1] if x[2] == 3)
                    )
                    start = None
    return calls


def main(probe, calls_dir, variants):
    calls = insitu(calls_dir)
    rows = defaultdict(dict)
    for v in variants:
        with open(Path(probe) / v / "ops.jsonl") as f:
            for p in map(json.loads, f):
                if p["op"] not in KINDS or not p.get("cold_ns") or "refused" in p:
                    continue
                names = tuple(dict.fromkeys(p["kernels"] or []))
                key = (
                    (names[-1], tuple((p["grids"] or [None])[-1] or ()))
                    if names
                    else None
                )
                if p["op"] == "aiter.fused_moe_.default":
                    hs = json.loads(p["leaf"])["args"]["hidden_states"]["shape"][0]
                    key = ("fused_moe_", ()) if hs == 65536 else None
                if key not in calls:
                    continue
                rows[KINDS[p["op"]], key][v] = p["cold_ns"] / 1e3
    print("| kind | kernel (grid) | in situ us | " + " | ".join(variants) + " |")
    print("|---|---|---|" + "---|" * len(variants))
    for (kind, key), got in sorted(
        rows.items(), key=lambda kv: -st.median(calls[kv[0][1]])
    ):
        ins = st.median(calls[key])
        if ins < 20:
            continue
        cells = [f"{got[v] / ins:.3f}" if v in got else "-" for v in variants]
        print(
            f"| {kind} | {key[0][:40]} {list(key[1])} | {ins:.0f} | "
            + " | ".join(cells)
            + " |"
        )
    print("\nclocks while busy (sclk MHz p50/p10, power W p50/p90):")
    for v in variants:
        try:
            s = [
                tuple(map(float, x.split())) for x in open(Path(probe) / f"{v}.clocks")
            ]
        except OSError:
            continue
        busy = [x for x in s if x[1] >= 1000]
        if busy:
            f = sorted(x[1] for x in busy)
            w = sorted(x[2] for x in busy)
            print(
                f"  {v}: {len(busy)} busy samples, sclk {f[len(f) // 2]:.0f}/{f[len(f) // 10]:.0f}, "
                f"power {w[len(w) // 2]:.0f}/{w[9 * len(w) // 10]:.0f}"
            )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
