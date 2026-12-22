#!/bin/bash
# refit.sh OUT ENTRY...: in the fit container from /, each graded host entry ENTRY (a store's host_laws/<name> directory)
# fitted again by spike/additive_fit.py, twice: ADDITIVE=0, the control, and the additive labels. Each fit runs at the tree
# that fitted ENTRY (its provenance's atom source root), with ENTRY's own `compass fit host` arguments (its produced_by, a
# fresh --store and --out) and the switches its fit ran under (below, by ENTRY's token), on its records at their own paths.
# Writes OUT/<token>/{control,additive}/{store/,host/,fit.log} and OUT/<token>/control.txt, which says whether the
# control's params are ENTRY's, its key and the host terms a later re-key added left aside. Fits run at once.
set -uo pipefail
OUT=${1:?out}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
switches() {  # the graded fit's switches, from its job's notes on g08
  case $1 in
    480610071d0b | 26c996789c36) echo COMPASS_FIT_HOST_KIND_BLOCKS=1 ;;  # DPA4, M3.1 TP4: HOSTSET=hkb
    186996e32206) echo COMPASS_FIT_GRADED_ONLY=1 COMPASS_PREFILL_LABEL=record COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_FIT_DECODE_SHARED_CONTEXT=1 \
      COMPASS_FIT_DECODE_ROWS=1 COMPASS_FIT_PROPOSE_TOKENS=1 COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1 ;;
    4f21f709f5f7) echo "COMPASS_FIT_HOST_QUEUE=8:prefill.E,prefill.W_pre,prefill.E_out;16:prefill.W_inputs,prefill.W_launch,prefill.W_post;4:dummy.E" \
      COMPASS_FIT_HOST_EQUAL_RUNS=prefill.E,prefill.W_pre,prefill.E_out,prefill.W_launch,prefill.W_post \
      COMPASS_FIT_DUMMY_LOOP=1 COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1 COMPASS_FIT_GRADED_ONLY=1 ;;  # DSv4.1 1P1D prefill
    edd307f548bb) echo COMPASS_FIT_GRADED_ONLY=1 ;;  # DSv4.1 1P1D decode
    *) echo "refit.sh: no switches known for $1" >&2; return 1 ;;
  esac
}
fit() {  # ENTRY TOKEN ARM(control|additive)
  local e=$1 t=$2 arm=$3 d=$OUT/$2/$3 tree argv
  read -r tree < <(python3 -I -c 'import json, sys, os
p = json.load(open(sys.argv[1]))["provenance"]
print(os.path.dirname(next(r["root"] for r in p["source_roots"] if r["name"] == "atom")))' "$e/entry.json")
  mapfile -t argv < <(python3 -I -c 'import json, shlex, sys
w = shlex.split(json.load(open(sys.argv[1]))["provenance"]["produced_by"].split(";")[0])[3:]
i = 0
while i < len(w):
    if w[i] in ("--store", "--out"):
        i += 2
        continue
    print(w[i]); i += 1' "$e/entry.json")
  rm -rf "$d"; mkdir -p "$d"
  local sw; sw=$(switches "$t") || return 1
  # shellcheck disable=SC2086
  (cd / && env -u PYTHONPATH ADDITIVE=$([ "$arm" = control ] && echo 0 || echo 1) $sw \
    python3 -I "$HERE/additive_fit.py" "$tree" "${argv[@]}" --store "$d/store" --out "$d/host") > "$d/fit.log" 2>&1
  echo "$t $arm rc=$? tree $tree: $(tail -2 "$d/fit.log" | tr '\n' ' ' | cut -c1-400)"
}
for e in "$@"; do
  t=${e##*-}; mkdir -p "$OUT/$t"
  fit "$e" "$t" control &
  fit "$e" "$t" additive &
done
wait
for e in "$@"; do
  t=${e##*-}
  python3 -I - "$e" "$OUT/$t/control/store" > "$OUT/$t/control.txt" <<'EOF'
import json, sys
from pathlib import Path
terms = ("idle_group_period_s", "dp_wake_s")  # #4291's re-key added these to the cell B entries
g = json.loads(next(Path(sys.argv[1]).glob("params.*.json")).read_text())
c = json.loads(next(Path(sys.argv[2]).glob("host_laws/*/params.*.json")).read_text())
drop = lambda p: {k: v for k, v in p.items() if k != "key" and not (k in terms and k not in c)}  # noqa: E731
same = drop(g) == drop(c)
print(f"{Path(sys.argv[1]).name}: control params {'equal' if same else 'DIFFER from'} the graded ones"
      + ("" if same else f"; terms that differ: {sorted(k for k in drop(g).keys() | drop(c).keys() if drop(g).get(k) != drop(c).get(k))}"))
EOF
  cat "$OUT/$t/control.txt"
done
