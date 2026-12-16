#!/bin/bash
# reals.sh DEST: from g27, the files spike/score.py reads of every graded real run and graded simulated run that
# spike/points.tsv names, copied (read only) from g08's host into DEST/<path under /var/tmp>: each run's
# artifacts/{profile_export.jsonl,client_run.json,server_metrics_export.json,profile_export_console.txt} and its engine
# records, steps/dp0.engine.json (validate.curves.gpus counts GPUs from them). Every ":" in a path becomes "_" (the NFS
# here refuses it). A Cell B real run (a client run of a
# P/D record, REC/<point>) takes its record's REC/real/{prefill,decode}/steps/dp0.engine.json as prefill/ and decode/.
set -euo pipefail
DEST=${1:?dest}; HERE=$(cd "$(dirname "$0")" && pwd)
runs=$(awk -F'\t' '!/^#/ {n = split($11, r, ","); for (i = 1; i <= n; i++) print r[i]; if ($12 != "-") print $12}' "$HERE/points.tsv")
mkdir -p "$DEST"
# shellcheck disable=SC2086
timeout 1800 ssh -o ConnectTimeout=30 pit2-p03-g08 bash -s -- $runs <<'EOS' | tar -C "$DEST" --transform "s/:/_/g" -xzf -
set -e; cd /var/tmp; files=()
for r in "$@"; do r=${r#/var/tmp/}
  for f in profile_export.jsonl client_run.json server_metrics_export.json profile_export_console.txt; do
    [ -f "$r/artifacts/$f" ] && files+=("$r/artifacts/$f"); done
  if [ -f "$r/steps/dp0.engine.json" ]; then files+=("$r/steps/dp0.engine.json")
  else rec=$(dirname "$r"); for s in prefill decode; do files+=("$rec/real/$s/steps/dp0.engine.json"); done; fi
done
tar -czf - "${files[@]}"
EOS
# a Cell B client run's sides, beside its export (a copy per run: two points of one record share the record's)
awk -F'\t' '$1 == "DSv4.1_1P1D" {n = split($11, r, ","); for (i = 1; i <= n; i++) print r[i]}' "$HERE/points.tsv" | while read -r r; do
  r=$DEST/${r#/var/tmp/}; r=${r//:/_}; for s in prefill decode; do mkdir -p "$r/$s/steps"; cp "$(dirname "$r")/real/$s/steps/dp0.engine.json" "$r/$s/steps/"; done
done
find "$DEST" -type f | wc -l
