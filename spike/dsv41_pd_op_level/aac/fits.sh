#!/bin/bash
# fits.sh CPUS RECORD...: on an AAC pool node inside a CPU-only agp lease of ours, step 2's CPU fits of the
# PD pair from the AAC home's records (rec.sh's pair/), as pair/calibrate.sh's fit, derive and params steps
# run them, then the KV link's NIC rate, in a GPU-less container (ctr.sh) pinned to CPUS:
#   1. the RECORDs (pd.json's: cal hi) copied to the node's NVMe (OUT), each point's files named with its :
#      again (rec.sh writes _ for it, which AAC's NFS refuses);
#   2. pair/fit.sh over pd.json: each side's step and host laws, published into STORE (the AAC home store);
#   3. calibrate.sh's derive and params steps: P's admission, loop, start and wake (fit_admit.py, fit_loop.py on
#      the prefill host laws, aps_fit.py, pwfit.py on STORE_ENTRY's lookup law), into OUT/params/;
#   4. rdma_link.py nic on the writes writes_fit.py fitted the link from (pair/fits/cal/writes, link.json),
#      the link with the NIC rate written to pair/fits/cal/link_nic.json;
# then OUT's fit/, derived/, params/ and logs copied back to pair/fits/pair/. T: the tree; STORE_ENTRY:
# the Store's run-file entry (default the c8 entry; pwfit.py reads its lookup law and chunk, the same in
# both). Log: N/logs/fits.log; last line "fits done rc=<rc>". `fits.sh in RECORD...` is steps 2-4, run
# in the container.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
N=/media/NVME/var/tmp/$USER/5384
SRC=$H/agent_team/5384/pair STORE=$H/agent_team/5384/store CONFIG=$(dirname "$K")/pd.json OUT=$N/pairfit
: "${T:?T, the tree}"
STORE_ENTRY=${STORE_ENTRY:-$SRC/fits/cal/mooncake_store_entry_c8.json}
log() { echo "$(date -u +%FT%TZ) fits: $*"; }
done_() { log "done rc=$1"; echo "fits done rc=$1"; exit "$1"; }

if [ "${1-}" = in ]; then
    shift
    P=$T/scripts/compass/pair
    export MODEL=/models/dsv41 STORE STORE_ENTRY PYTHONPATH=$T
    # The image's untracked FlyDSL cache leaves aiter dirty, and a law of a dirty tree is not published
    # (#5333's fits.sh)
    (cd /app/aiter-test && f=$(git rev-parse --git-path info/exclude) && mkdir -p "$(dirname "$f")" &&
        { grep -qxF aiter/jit/flydsl_cache/ "$f" || echo aiter/jit/flydsl_cache/ >> "$f"; })
    # the ported derive_admit.py's own test (#5445), in this container, not fatal
    (cd "$T" && python3 -m pytest -q -p no:cacheprovider tests/compass/test_pair_derive_admit.py > "$OUT/test_derive_admit.log" 2>&1)
    log "test_pair_derive_admit.py rc=$?: $(tail -1 "$OUT/test_derive_admit.log")"
    cd /
    log "fit.sh"
    bash "$P/fit.sh" "$OUT" "$CONFIG" "$T" > "$OUT/fit.log" 2>&1 || { log "fit.sh failed; see $OUT/fit.log"; exit 1; }
    token() { sed -n 's/^rc=0 .* token=//p' "$OUT/fit/$1/DONE"; }
    for f in prefill/host decode/host prefill/steps decode/steps; do log "$f $(cat "$OUT/fit/$f/DONE")"; done
    log "derive"
    python3 - "$OUT" "$CONFIG" "$P" > "$OUT/derive.log" 2>&1 << 'EOF' || { log "derive failed; see $OUT/derive.log"; exit 2; }
# calibrate.sh's derive(), as it is
import json
import subprocess
import sys
from pathlib import Path

out, config, here = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, here)
from derive_common import derived  # noqa: E402

params = json.loads(config.read_text())["params"]


def run(tool, *argv):
    subprocess.run([sys.executable, f"{here}/{tool}", *map(str, argv)], check=True)


def at(record, point, name):
    path = derived(out, record, point, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


for record, points in params["aiperf_start"]["runs"].items():
    for point in points:
        run("derive_start.py", "aps", out / record / point, at(record, point, "aps"))
        caches = [*(out / record / point / "dataset_mmap").glob("*/manifest.json")]
        if len(caches) != 1:
            sys.exit(f"refused: {record}/{point} read {len(caches)} aiperf dataset caches, not one")
        run("derive_start.py", "conv", caches[0].parent, at(record, point, "conv"))
wakes = [out / r for r in params["p_wake"]["records"]]
run("derive_start.py", "wakes", *wakes, "--out", out / "derived" / "wakes.json.gz")
admit = params["admit"]
cohorts = {(r, p) for r, ps in admit["runs"].items() for p in ps} | {*params["loop"]["runs"].items()}
for record, point in sorted(cohorts):
    name, deploy, cohort = f"{record}/{point}", out / record / "real", at(record, point, "cohort")
    run("derive_admit.py", "cohort", name, deploy, out / record / point, "--out", cohort)
    if point in admit["runs"].get(record, []):
        seg = at(record, point, "seg")
        run("derive_admit.py", "seg", name, deploy / "prefill" / "steps", cohort, admit["at_s"], "--out", seg)
EOF
    log "params"
    params() {  # calibrate.sh's params(), as it is
        local law
        law=$(python3 -c 'import sys
from atom.compass.artifacts import ArtifactStore, Kind
store = ArtifactStore(sys.argv[1])
print(store.directory_for(store.key_from_token(Kind.HOST_LAWS, sys.argv[2])))' "$STORE" "$(token prefill/host)") &&
            python3 "$P/fit_admit.py" "$OUT" "$CONFIG" && python3 "$P/fit_loop.py" "$OUT" "$CONFIG" "$law" &&
            python3 "$P/mk_admit_params.py" "$OUT" && python3 "$P/aps_fit.py" "$OUT" "$CONFIG" &&
            python3 "$P/mk_aps_params.py" "$OUT" && python3 "$P/pwfit.py" "$OUT" "$STORE_ENTRY"
    }
    params > "$OUT/params.log" 2>&1 || { log "params failed; see $OUT/params.log"; exit 3; }
    log "nic"
    python3 "$T/scripts/compass/rdma_link.py" nic "$SRC/fits/cal/writes" --network "$SRC/fits/cal/link.json" \
        --out "$SRC/fits/cal/link_nic.json" > "$OUT/nic.log" 2>&1 || { log "nic failed; see $OUT/nic.log"; exit 4; }
    exit 0
fi

CPUS=$1
shift
mkdir -p "$N/logs" "$OUT"
exec >> "$N/logs/fits.log" 2>&1
log "start: records $*, tree $T, CPUs $CPUS, Store entry $STORE_ENTRY; NVMe free $(df -h --output=avail "$N" | tail -1)"
for r in "$@"; do
    [ -e "$OUT/$r" ] && continue
    rm -rf "${OUT:?}/$r.part"
    { cp -a "$SRC/$r" "$OUT/$r.part" && mv "$OUT/$r.part" "$OUT/$r"; } || { log "copy $r failed"; done_ 90; }
done
python3 - "$OUT" "$CONFIG" "$@" << 'EOF' || done_ 91
import json, sys
from pathlib import Path
out, points, records = Path(sys.argv[1]), json.load(open(sys.argv[2]))["records"]["points"], sys.argv[3:]
for r in records:
    for name in (p["point"] for p in points[r] if ":" in p["point"]):
        flat = name.replace(":", "_")
        for a, b in ((flat, name), (f"{flat}.client.log", f"{name}.client.log"), (f"jit_{flat}.txt", f"jit_{name}.txt")):
            if (out / r / a).exists() and not (out / r / b).exists():
                (out / r / a).rename(out / r / b)
                print(f"{r}/{a} -> {b}")
EOF
log "records copied: $(du -sh "$OUT" | cut -f1)"
C=xingjche_5384_fits
bash "$K/ctr.sh" $C "$CPUS" > "$N/logs/ctr_fits.log" 2>&1 || { log "ctr failed"; done_ 92; }
podman exec -w / -e T="$T" -e STORE_ENTRY="$STORE_ENTRY" -e USER="$USER" $C nice -n 10 bash "$K/fits.sh" in "$@"
rc=$?
mkdir -p "$SRC/fits/pair"
for d in fit derived params fit.log derive.log params.log nic.log; do
    [ ! -e "$OUT/$d" ] || cp -a "$OUT/$d" "$SRC/fits/pair/"
done
podman rm -f $C > /dev/null
done_ $rc
