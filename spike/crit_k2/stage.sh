#!/bin/bash
# stage.sh OUT [SHA]: on g27 (git and tar only), the instrumented tree jgong5/ATOM#5855 traces, into the absent directory
# OUT; then `onaac.sh put OUT <AAC dir>`. OUT/tree.tar: ATOM/, a depth-1 clone of SHA (default cbc774a235, the integration
# tip 9527c3c3b0 with #5813, the tree #5758's c160 profile ran), with three spike/ layers laid over it, untracked: #4921's
# (task-4921 at 91d6f339bd: cells, timed.sh), #5758's (task-5758 at db79f292a1: K2P, send_floor/, sim_speed_k2/) and this
# branch's (its HEAD, named in OUT/spike_head). Then queue.patch gives #5758's queue.sh the `trace` and `trace-lead`
# settings (cell K2P takes the latter's --decode-lead through K2_SERVE_EXTRA), and the
# trace is hooked in: _sample5855.py imported from compass/core/__init__.py, _trace5855.py installed from the end of
# compass/core/clock_transport/service.py. Both are under compass/core, outside atom_digest's files.
set -euo pipefail
OUT=${1:?out} SHA=${2:-cbc774a2357d02d2b8faea295bc2faa565ce7a7f}
W=$(git rev-parse --show-toplevel) H=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir)
[ -e "$OUT" ] && { echo "stage: $OUT exists" >&2; exit 1; }
mkdir -p "$OUT/src/ATOM"
C=$OUT/src/ATOM
git -C "$C" init -q
git -C "$C" fetch -q --depth 1 --upload-pack='git -c uploadpack.allowAnySHA1InWant=true upload-pack' "file://$REPO" "$SHA"
git -C "$C" checkout -q --detach FETCH_HEAD
for layer in 91d6f339bd db79f292a1 HEAD; do git -C "$W" archive "$layer" spike | tar -x -C "$C"; done
git -C "$W" rev-parse HEAD > "$OUT/spike_head"
patch -s -d "$C" -p1 < "$H/queue.patch"
cp "$H/_sample5855.py" "$C/compass/core/"
cp "$H/_trace5855.py" "$C/compass/core/clock_transport/"
cat >> "$C/compass/core/__init__.py" <<'EOF'

# jgong5/ATOM#5855 spike stack sampler (instrumented copy only): off unless COMPASS_TRACE_DIR and COMPASS_TRACE_HZ.
from . import _sample5855  # noqa: E402,F401
EOF
cat >> "$C/compass/core/clock_transport/service.py" <<'EOF'

# jgong5/ATOM#5855 spike trace (instrumented copy only): off unless COMPASS_TRACE_DIR is set.
from . import _trace5855  # noqa: E402

_trace5855.install(_Server, _Connection, _HereConnection)
EOF
echo "tree $(git -C "$C" rev-parse HEAD), status: $(git -C "$C" status --porcelain | tr '\n' ' ')"
tar -C "$OUT/src" -cf "$OUT/tree.tar" ATOM && rm -rf "$OUT/src"
ls -la "$OUT"
