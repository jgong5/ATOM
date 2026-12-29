#!/bin/bash
# stage.sh OUT N SHA [HARNESS_SHA]: on g27 (git and tar only), one node tree of jgong5/ATOM#6597 into the absent
# directory OUT; then `onaac.sh put OUT ~/agent_team/s6597/stage/st_N`.
#   N            the node tree's name, six characters (#5824's K2 runs staged theirs as s5758a: the model path, priced
#                per byte in the client body and the prefill response, keeps their length, #5693); a name ending in T
#                is a traced tree (#5855's trace hooked in). Names in use: hpsnp0 / hpsnpT (the snapshot wip/p2/hp),
#                hpstk0 / hpstkT (#6253's stack head).
#   SHA          the full sha of the measured tree: 5d22db8ea6bd082330631cc6f122c836e87e31f2 (wip/p2/hp) or the stack's head.
#   HARNESS_SHA  when given, the tree's compass_harness/ is replaced by that commit's: the stack's head pins aiperf
#                0.16.0 (#5788) and refuses 0.12.0 at import, so its 0.12.0 client is another commit's harness
#                (which one is for Perry to name: the PR's input list).
# OUT/tree.tar holds ATOM/: a depth-1 clone of SHA with the spike layers laid over it, untracked, so its HEAD stays SHA:
#   #4921's spike/ at 2890659183 (timed.sh, window.py, sample.py, hits.py), #5758's at e021701d28 (PR #5824's head:
#   send_floor/result.py, sim_speed_k2/), for a traced tree #5855's spike/crit_k2/ at 39025cc330, and this branch's
#   spike/s6597/ at its HEAD, its cells/HPP.sh copied to spike/cells/.
# Per layout (each checked):
#   tip    (compass/engines/atom/run): the spike's atom.compass names mapped to the compass ones (#5867), as the batch
#          S vs T0's stage.sh maps them; a traced tree hooks #5855's trace as #5855's stage.sh does;
#   atom   (atom/compass/run, the snapshot): names kept; a traced tree hooks the same trace into atom/compass/ (both files
#          outside atom_digest's), with a no-op _Server._submit_here where the tree has none (its in-process requests
#          go through submit). No WrappedSocket there: the trace writes no M lines, so crit.py's msg_wait is 0 and
#          those waits stay inside lp_work.
#   both   window.py's and cpu_phase.py's phase match widened to aiperf 0.16's names too (0.12.0's still match).
# OUT/tree.env: the tree's facts the cell and the node scripts read (layout, harness pin, the switches the tree has).
set -euo pipefail
OUT=${1:?out} N=${2:?node tree name} SHA=${3:?full sha} HSHA=${4:-}
W=$(git rev-parse --show-toplevel) H=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir)
L4921=2890659183 L5758=e021701d28 L5855=39025cc330
[ ${#N} = 6 ] || { echo "stage: tree name $N is not six characters" >&2; exit 1; }
[[ $SHA =~ ^[0-9a-f]{40}$ ]] || { echo "stage: $SHA is not a full sha" >&2; exit 1; }
[ -e "$OUT" ] && { echo "stage: $OUT exists" >&2; exit 1; }
[ -z "$(git -C "$W" status --porcelain -- spike/s6597)" ] || { echo "stage: spike/s6597 has uncommitted changes" >&2; exit 1; }
TR=; [[ $N == *T ]] && TR=1
mkdir -p "$OUT/src/ATOM"; C=$OUT/src/ATOM
git -C "$C" init -q
git -C "$C" fetch -q --depth 1 --upload-pack='git -c uploadpack.allowAnySHA1InWant=true upload-pack' "file://$REPO" "$SHA"
git -C "$C" checkout -q --detach FETCH_HEAD
if [ -n "$HSHA" ]; then
  rm -rf "$C/compass_harness"
  git -C "$W" archive "$HSHA" compass_harness | tar -x -C "$C"
fi
layers="$L4921 $L5758"; [ -n "$TR" ] && layers="$layers $L5855"
for layer in $layers; do git -C "$W" archive "$layer" spike | tar -x -C "$C"; done
git -C "$W" archive HEAD spike/s6597 | tar -x -C "$C"
cp "$C/spike/s6597/cells/HPP.sh" "$C/spike/cells/HPP.sh"
if [ -d "$C/compass/engines/atom/run" ]; then LAYOUT=tip
elif [ -d "$C/atom/compass/run" ]; then LAYOUT=atom
else echo "stage: $SHA has neither compass/engines/atom/run nor atom/compass/run" >&2; exit 1; fi
if [ $LAYOUT = tip ]; then
  grep -rlE "atom\.compass\.(run|backends\.json_file|validate\.curves)" "$C/spike" | xargs -r sed -i \
    -e 's/atom\.compass\.run/compass.engines.atom.run/g' -e 's/atom\.compass\.backends\.json_file/compass.cost.json_file/g' \
    -e 's/atom\.compass\.validate\.curves/compass.tools.report.curves/g'
  ! grep -rnE "from atom\.compass|import atom\.compass|atom\.compass\.run" "$C/spike" || { echo "stage: atom.compass left" >&2; exit 1; }
fi
if [ $LAYOUT = atom ]; then  # cpu_phase.py names the authority's run process by the tip's module
  sed -i 's/compass\.engines\.atom\.run --compass-run/atom.compass.run --compass-run/' "$C/spike/sim_speed_k2/cpu_phase.py"
  grep -q 'atom\.compass\.run --compass-run' "$C/spike/sim_speed_k2/cpu_phase.py" || { echo "stage: cpu_phase.py's authority not renamed" >&2; exit 1; }
fi
for f in spike/window.py spike/sim_speed_k2/cpu_phase.py; do
  sed -i 's/Phase (warmup|profiling) \\(\\w+\\) (started|complete)/Phase (?:\\w+\\.)?(warmup|profiling) \\(\\w+\\) (started|complete)/' "$C/$f"
  grep -qF 'Phase (?:\w+\.)?(warmup|profiling) \(\w+\) (started|complete)' "$C/$f" || { echo "stage: $f's phase match not widened" >&2; exit 1; }
done
if [ -n "$TR" ]; then
  if [ $LAYOUT = tip ]; then
    P=compass/core
    py=$(awk '/^class WrappedSocket/{c=1} c && /    def settle\(self\) -> None:/{f=1} f{print} f && /self.raw.poll\(\)/{exit}' "$C/$P/runtime.py")
    [ "$(echo "$py" | grep -cE 'self\.pull\(\)|if not any\(self\.rt\.unread\.get\(c\) for c in self\.into\)|self\.raw\.poll\(\)')" = 3 ] ||
      { echo "stage: WrappedSocket.settle is not the loop _trace5855 times" >&2; exit 1; }
    SHIM=
  else
    P=atom/compass
    SHIM='if not hasattr(_Server, "_submit_here"):  # this tree serves in-process requests through submit
    _Server._submit_here = lambda self, address, message: None
'
  fi
  for x in _Server _Connection _HereConnection; do
    grep -q "^class $x\b" "$C/$P/clock_transport/service.py" || { echo "stage: $P/clock_transport/service.py has no $x" >&2; exit 1; }
  done
  cp "$C/spike/crit_k2/_sample5855.py" "$C/$P/"
  cp "$C/spike/crit_k2/_trace5855.py" "$C/$P/clock_transport/"
  printf '\n# jgong5/ATOM#5855 spike stack sampler (instrumented copy only): off unless COMPASS_TRACE_DIR and COMPASS_TRACE_HZ.\nfrom . import _sample5855  # noqa: E402,F401\n' >> "$C/$P/__init__.py"
  printf '\n# jgong5/ATOM#5855 spike trace (instrumented copy only): off unless COMPASS_TRACE_DIR is set.\nfrom . import _trace5855  # noqa: E402\n\n%s_trace5855.install(_Server, _Connection, _HereConnection)\n' "$SHIM" >> "$C/$P/clock_transport/service.py"
fi
has() {  # the tree's code (the harness as laid out) names $1
  grep -rqE --include='*.py' --include='*.sh' "$1" "$C/atom" "$C/compass" "$C/compass_harness" "$C/scripts" 2> /dev/null && echo 1 || echo 0
}
{
  echo "N=$N"
  echo "SHA=$SHA"
  echo "LAYOUT=$LAYOUT"
  echo "TRACED=${TR:-0}"
  echo "HARNESS_SHA=${HSHA:-$SHA}"
  echo "AIPERF_PIN=$(grep -oE "[0-9a-f]{40}" "$C/compass_harness/pyproject.toml" | head -1 | cut -c1-12)"
  echo "HAS_TOKSTORE=$(has ATOM_COMPASS_TOKEN_IDS)"
  echo "HAS_RARE_GC=$(has 'rare_full_gc')"
  echo "HAS_EARLY_HANDOFF=$(has ATOM_PD_EARLY_HANDOFF)"
  echo "HAS_LP_PLACE=$(has COMPASS_LP_PLACE)"
  echo "MESH=$(git -C "$C" rev-parse HEAD:atom/mesh | cut -c1-12)"
  echo "SPIKE_HEAD=$(git -C "$W" rev-parse HEAD)"
  echo "LAYERS=\"$layers\""
} > "$OUT/tree.env"
[ "$(git -C "$C" rev-parse HEAD)" = "$SHA" ] || { echo "stage: HEAD is not $SHA" >&2; exit 1; }
echo "$SHA" > "$OUT/commit"
git -C "$W" rev-parse HEAD > "$OUT/spike_head"
tar -C "$OUT/src" -cf "$OUT/tree.tar" ATOM && rm -rf "$OUT/src"
echo "tree.tar md5 $(md5sum < "$OUT/tree.tar" | cut -c1-32), $(du -h "$OUT/tree.tar" | cut -f1)" >> "$OUT/tree.env.txt"
cat "$OUT/tree.env" "$OUT/tree.env.txt"
