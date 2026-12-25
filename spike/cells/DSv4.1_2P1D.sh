# DSv4.1_2P1D: Perry's cell B 2P1D on one node (two P -tp 2 DPA2 EP2 on GPUs 0,1 and 2,3, D -tp 4 DPA4 on GPUs 4-7, the
# Store owned on rdma6), graded with IRSW4 at 7df2238af at c128 only (LLM-Booster data 4925, item 3). POINT: c128, IN/b/2p1d_c128
# from spike/cellb_in.py; network file and Store entry as spike/cells/DSv4.1_1P1D.sh.
RUN=$IN/b/2p1d_$POINT TOPO=$IN/b/dsv41_2p1d_onenode.json LINK=$IN/b/link.json ENTRY0=$IN/b/mooncake_store_entry.json
. "$(dirname "${BASH_SOURCE[0]}")/_pd_m3.sh"
