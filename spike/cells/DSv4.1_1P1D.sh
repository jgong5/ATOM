# DSv4.1_1P1D: Perry's cell B, DeepSeek-V4.1-Flash 1P1D on one node (P -tp 2 DPA2 EP2 on GPUs 4,5 with a Mooncake Store
# owned on rdma6, D -tp 4 DPA4 on GPUs 0-3), graded with IRSW4 at 7df2238af (LLM-Booster data 4925, item 1). POINT:
# hi_c307, hi_c256, r240_c240, w1_c64 or w1_c16, IN/b/POINT as spike/cellb_in.py wrote it from the graded record. As the
# graded sims ran: the network file g08-gpuwrite-w1 (IN/b/link.json) and Perry's Store entry (IN/b/mooncake_store_entry.json).
RUN=$IN/b/$POINT TOPO=$IN/b/dsv41_cal_layoutA.json LINK=$IN/b/link.json ENTRY0=$IN/b/mooncake_store_entry.json
. "$(dirname "${BASH_SOURCE[0]}")/_pd_m3.sh"
