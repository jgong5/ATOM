#!/bin/bash
# cell.sh CELL SIM REAL...: inside the container (cx.sh), the `validate` cell CELL of the simulated
# run SIM (a `compass run --op-graph` --out, as CELL/op_graph) and the reals REAL (`compass record`
# --outs, each as CELL/<its name>, real*), each a hard-linked copy but for its report.html, which
# grading writes again; then `python -m compass.tools.validate CELL` of the tree on PYTHONPATH, its
# reals' prefill steps labelled from their own device windows as reprice.sh labels them.
# Exit: validate's.
set -eu
CELL=$1 SIM=$2
shift 2
[ ! -e "$CELL" ] || { echo "cell.sh: $CELL exists" >&2; exit 2; }
mkdir -p "$CELL"
link() {
    cp -al "$1" "$2"
    if [ -f "$1/report.html" ]; then cp --remove-destination "$1/report.html" "$2/report.html"; fi
}
link "$SIM" "$CELL/op_graph"
for r in "$@"; do link "$r" "$CELL/$(basename "$r")"; done
cd /
export COMPASS_PREFILL_LABEL=record
exec python3 -P -m compass.tools.validate "$CELL"
