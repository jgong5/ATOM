#!/bin/bash
# gate_share.sh MAX CMD...: wait until this user's leased GPUs (agp mine) are at most MAX, then exec CMD.
AGP=/shared/amdgpu/home/perzhang_qle/aac-pool/bin/agp MAX=$1; shift
held() { $AGP mine 2> /dev/null | awk '/^A[0-9a-f]+ / { l = $0; while (match(l, /\[[0-9,]+\]/)) { n += split(substr(l, RSTART + 1, RLENGTH - 2), a, ","); l = substr(l, RSTART + RLENGTH) } } END { print n + 0 }'; }
until [ "$(held)" -le "$MAX" ]; do sleep 120; done
echo "$(date -u +%FT%TZ) gate_share: $(held) GPUs held, at most $MAX: starting $*"
exec "$@"
