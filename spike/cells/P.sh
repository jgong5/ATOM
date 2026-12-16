# P: #4315's cell P, DeepSeek-V4.1-Flash 1P1D (P -tp 2 DPA2 EP2 with a Mooncake Store, D -tp 4 DPA4), agentx for 900 s.
# POINT: c256, c128, c32 or c1, each its graded record's (p_c256_r2, p_c128, p_c32, p_c1_r2).
case $POINT in c256|c1) RUN=$IN/m3/p/p_${POINT}_r2 ;; *) RUN=$IN/m3/p/p_$POINT ;; esac
TOPO=$IN/m3/dsv41_cal_layoutA.json
. "$(dirname "${BASH_SOURCE[0]}")/_pd_m3.sh"
