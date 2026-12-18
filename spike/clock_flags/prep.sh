#!/bin/bash
# SPDX-License-Identifier: MIT
# spike/clock_flags/prep.sh STEP...: in the timing host's work container (node2's xingjche_t4922_node2; for X, g08's
# xingjche_t4922_g08 with IN=/var/tmp/xingjche_spk/4922/in), from this tree's root, at nice 19:
# what run.sh reads under IN (default /data/xingjche/spk/4922/in), from the copies fetch.sh put in IN/<cell>/src (read
# only). A cell's store is re-keyed to this tree's ATOM digest by scripts/compass/pair/rekey.py, its stack kept, into
# IN/<cell>/store; IN/<cell>/laws.env names the new tokens. IN/<cell>/terms.env, where it exists, exports the
# HOST_TERMS, STEP_TERMS or ENGINE_TERMS rekey.py adds: a field this tree keys that the old laws lack, as the run's
# refusal names it.
#   x      8P16D C1228: the c1 canonical's laws_c1 (its link and Store entry run.sh reads from src as they are)
#   p      DSv4.1 1P1D c256: store R, and IN/p/store_entry.json, the Store entry at the record's mounted capacity
#   q      Qwen3.8-Flash-Next TP1 c64: its store, and IN/q/traces.jsonl, the graded run's traces one a line
#   mesh   IN/atomesh, the router built at this tree's commit from a clean clone of it (Cargo.lock: the image's)
#   venv   IN/../venv, the client's Python: the image's packages, the aiperf wheel and this tree's compass-harness
set -euo pipefail
T=$PWD IN=${IN:-/data/xingjche/spk/4922/in}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
git config --global --add safe.directory '*'
rekey() {  # CELL SOURCE STACK STEP... -- HOST...: IN/CELL/store and IN/CELL/rekey.log
    local cell=$1 src=$2 stack=$3 d
    shift 3
    d=$(python3 -c 'from compass.engines.atom.run import atom_digest; print(atom_digest())')
    rm -rf "$IN/$cell/store"
    (
        [[ ! -f $IN/$cell/terms.env ]] || . "$IN/$cell/terms.env"
        python3 "$T/scripts/compass/pair/rekey.py" "$src" "$IN/$cell/store" "$d" "$stack" "$@"
    ) | tee "$IN/$cell/rekey.log"
    echo "tree $(git rev-parse HEAD), ATOM digest $d" >>"$IN/$cell/rekey.log"
}
for step; do
    S=$IN/$step/src
    case $step in
    x)
        rekey x "$S/laws_c1" 'rocm 7.2.4 / aiter 183a6ce66 / rccl 2.27.7' d54e0aa12bf1 3d2794c2e165 -- 0fd0df787d2b e2293fab1387
        read -r _ a b c d < <(grep '^TOKENS' "$IN/x/rekey.log")
        echo "STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" >"$IN/x/laws.env" ;;
    p)
        rm -rf /tmp/storeR && mkdir /tmp/storeR && tar -xzf "$S/sims/inputs/storeR.tgz" -C /tmp/storeR
        rekey p /tmp/storeR/R 'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' bdac7a7b2224 625d28a96c4d -- 4f21f709f5f7 edd307f548bb
        read -r _ a b c d < <(grep '^TOKENS' "$IN/p/rekey.log")
        echo "STEP_P=$a STEP_D=$b HOST_P=$c HOST_D=$d" >"$IN/p/laws.env"
        python3 -c 'import json, sys
e = json.load(open(sys.argv[1])); cap = int(open(sys.argv[2]).read())
e["capacity_bytes"] = cap; e["capacity_by_client_run"] = [cap]
json.dump(e, open(sys.argv[3], "w"))' "$S/sims/inputs/mooncake_store_entry.json" "$S/runs/p/p_c256_r2/logs/store_cap_mounted.txt" \
            "$IN/p/store_entry.json" ;;
    q)
        rekey q "$S/store_q38a1r_sldsrpt" 'rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7' 4a28b3f1de5b -- 186996e32206
        read -r _ a b < <(grep '^TOKENS' "$IN/q/rekey.log")
        echo "STEP=$a HOST=$b" >"$IN/q/laws.env"
        for f in "$S"/traces/*.json; do tr -d '\n' <"$f"; echo; done >"$IN/q/traces.jsonl" ;;
    mesh)
        rm -rf /tmp/mesh && git clone -q --no-checkout "file://$T" /tmp/mesh && git -C /tmp/mesh checkout -q --detach HEAD
        cd /tmp/mesh/atom/mesh && { [[ -f Cargo.lock ]] || cp /app/ATOM/atom/mesh/Cargo.lock .; }
        CARGO_TARGET_DIR=/tmp/mesh_target /root/.cargo/bin/cargo build --release -j 16 --bin atomesh 2>&1 | tail -3
        cp /tmp/mesh_target/release/atomesh "$IN/atomesh" && cd "$T" && "$IN/atomesh" --version-verbose | grep -E 'Commit|Status' ;;
    venv)
        V=$IN/../venv
        [[ -x $V/bin/python ]] || /opt/venv/bin/python3 -m venv "$V"
        echo 'import site; site.addsitedir("/opt/agentx-venv/lib/python3.12/site-packages"); site.addsitedir("/opt/venv/lib/python3.12/site-packages")' \
            >"$V/lib/python3.12/site-packages/zz_image.pth"
        rm -rf /tmp/ch && cp -r "$T/compass_harness" /tmp/ch
        "$V/bin/pip" install -q --no-deps "$IN/../src/aiperf-0.12.0-py3-none-any.whl" /tmp/ch ;;
    *) echo "prep: unknown step $step" >&2; exit 2 ;;
    esac
done
