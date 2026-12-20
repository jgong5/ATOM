#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# roofline_nogpu.sh [--device D]: ATOM serving Qwen3-8B at TP1, one instance,
# every step priced by the step roofline, with no GPU and no artifact store,
# run twice through cctraces_sim.sh on the run file built from the template
# roofline_nogpu/D.json (default mi308x). The machine is D's datasheet with
# MI355X's committed platform readings assumed; the KV pool is sized from the
# memory readings in roofline_nogpu/readings.json, assumed on every device.
#
# Takes MODEL (Qwen3-8B's config.json and tokenizer), TRACES (cc-traces-256k's
# traces.jsonl) and HARNESS_PYTHON as cctraces_sim.sh does, and OUT (default
# a new temporary directory), which gets run.json and each run's directory,
# run1 and run2.
# Prints ROOFLINE_NOGPU_RC=<rc> DIGESTS_EQUAL=<0/1>, 1 when both runs wrote
# the same step table, and exits with <rc>.
set -euo pipefail

equal=0
trap 'rc=$?; echo "ROOFLINE_NOGPU_RC=$rc DIGESTS_EQUAL=$equal"; exit $rc' EXIT
device=mi308x
[ "${1:-}" != --device ] || { device=${2:?--device names a template}; shift 2; }
[ $# -eq 0 ] || { echo "usage: $0 [--device D]" >&2; exit 2; }
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
template=$here/roofline_nogpu/$device.json
[ -f "$template" ] || { echo "roofline_nogpu: no template $template" >&2; exit 2; }
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"

PYTHONPATH=$root python3 - "$template" "$here/roofline_nogpu/readings.json" "$out/run.json" <<'EOF'
import json, sys, tempfile

from compass.cost.artifacts import ArtifactStore, Kind, keyed_platform, machine_platform
from compass.cost.spec.fit_device import assumed_entry
from compass.cost.spec.layers import composed, datasheet
from compass.engines.atom import run
from compass.engines.atom.drive.runfile import _stated
from compass.engines.atom.run.memory import CARRIED

template, readings, out = sys.argv[1:]
spec = json.load(open(template))
with tempfile.TemporaryDirectory() as empty:  # no store: the committed copy
    key, document, _, where = assumed_entry(ArtifactStore(empty), "MI355X", "disabled")
machine = composed(datasheet(spec.pop("device")), key, document, source=where)
held = json.load(open(readings))
# Assumed on every device: keyed at this machine's platform and this tree's ATOM.
held["key"] |= keyed_platform(Kind.MEMORY_READINGS, machine_platform(machine))
spec |= {
    "machine": machine.echo(),
    "backend": _stated({run.STEP_ROOFLINE: True}),
    CARRIED: [held | {"atom": run.atom_digest(), "law": readings}],
}
json.dump(spec, open(out, "w"), indent=1)
EOF

# The engine config the readings were measured under; the rest is the caller's.
export SERVER_ARGS=--enforce-eager SESSIONS=${SESSIONS:-1} DURATION_S=${DURATION_S:-60}
# Every cc-traces trace outgrows Qwen3-8B's 40960-token context at some turn,
# and ATOM's 400 for it ends the run with OverflowError in the harness (#5135).
# Trace 128 peaks lowest; its first such turn starts 1506 s into the trace.
export FIRST_SESSION=${FIRST_SESSION:-128}
export AIPERF_EXTRA_ARGS=${AIPERF_EXTRA_ARGS---trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0}
for n in 1 2; do
    "$root/scripts/compass/cctraces_sim.sh" "$out/run.json" "$out/run$n"
done
digests=$(cd "$out" && sha256sum run1/step_table.txt run2/step_table.txt)
echo "$digests"
[ "$(cut -d' ' -f1 <<<"$digests" | uniq | wc -l)" != 1 ] || equal=1
