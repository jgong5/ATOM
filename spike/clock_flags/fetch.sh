#!/bin/bash
# SPDX-License-Identifier: MIT
# spike/clock_flags/fetch.sh CELL...: on pit2-p03-g27, copies each CELL's inputs to the timing host NODE (default
# node2, which has no /share_nfs) over `ssh NODE` into B (default /data/xingjche/spk/4922; on g08
# /var/tmp/xingjche_spk/4922): B/in/<cell>/src (prep.sh reads them there), B/models/<cell> (the model directory without
# weights: each file as it is, each shard its safetensors header alone) and B/in/traces.jsonl. Sources are read only.
#   x  the sim-speed c1 canonical's laws, link and Store entry (x8p16d/b5/tiptree2), its token store tok_warm4458
#      (unpacked on node2 into B/in/x/tok)
#   p  cell P's store R, link, topology and Store entry (agent_team/m3cells/sims/inputs), p_c256_r2's record logs
#   q  Qwen3.8-Flash-Next Cell A's graded run's traces, on pit2-p03-g08 (perzhang's q38 tree)
#   qstore  that cell's store, store_q38a1r_sldsrpt, from the copy agent_team/perry_stores/Q38 (its Q38.source names
#      the store there, Q38.md5 lists the copy's checksums and matches Q38.src.md5, the source's)
#   traces  the agentx corpus both DSv4.1 cells read (x8p16d/inputs/cc, sha256 29b6a19e...)
#   wheel   the aiperf wheel the client's venv installs (prep.sh venv)
set -euo pipefail
B=${B:-/data/xingjche/spk/4922} NODE=${NODE:-node2} SSH=(ssh -q -o LogLevel=ERROR -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=10m
    -o "ControlPath=/tmp/fetch4922_%h_%p") NFS=/share_nfs/xingjche
put() { "${SSH[@]}" "$NODE" "mkdir -p $B/$1 && tar -C $B/$1 -xf -"; }
model() {  # DIR NAME CELL: DIR's files as B/models/CELL/NAME, links followed, a shard cut to its length and header
    python3 -I - "$1" "$2" <<'EOF' | put "models/$3"
import io, struct, sys, tarfile
from pathlib import Path
src, name = Path(sys.argv[1]), sys.argv[2]
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
    for p in sorted(src.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".cache" in p.parts:
            continue
        with open(p, "rb") as f:
            data = f.read() if p.suffix != ".safetensors" else (h := f.read(8)) + f.read(struct.unpack("<Q", h)[0])
        info = tarfile.TarInfo(f"{name}/{p.relative_to(src)}")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
EOF
}
for cell; do
    case $cell in
    x)
        tar -C $NFS/x8p16d/b5/tiptree2 -cf - laws_c1 inputs/link.json inputs/mooncake_store_entry.json | put in/x/src
        tar -C $NFS/x8p16d/b5/round4/node3/xfer -cf - tok4458.tar.zst | put in/x/src
        "${SSH[@]}" "$NODE" "rm -rf $B/in/x/tok && mkdir $B/in/x/tok &&
            zstd -dc --long=31 $B/in/x/src/tok4458.tar.zst | tar -x -C $B/in/x/tok"   # run.sh copies tok/tok_warm a run
        model $NFS/x8p16d/models/dsv41 dsv41 x ;;
    p)
        tar -C $NFS/agent_team/m3cells -cf - sims/inputs/{storeR.tgz,dsv41_cal_layoutA.json,link.json,mooncake_store_entry.json} \
            runs/p/p_c256_r2/logs/{env.txt,deploy_cmd.txt,client_cmd.txt,store_cap_mounted.txt} | put in/p/src
        model $NFS/agent_team/4248/inputs/dsv41 dsv41 p ;;
    q)
        "${SSH[@]}" pit2-p03-g08 tar -C /var/tmp/perzhang_compass/q38/a_c64/a1sldsrpt_s0/client -cf - traces | put in/q/src
        model /share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8 Qwen3.8-Flash-Next-FP8 q ;;
    qstore)
        (cd $NFS/agent_team/perry_stores/Q38 && md5sum -c --quiet ../Q38.md5)
        tar -C $NFS/agent_team/perry_stores -cf - --transform 's,^Q38,store_q38a1r_sldsrpt,' Q38 | put in/q/src ;;
    traces) tar -C $NFS/x8p16d/inputs/cc -cf - traces.jsonl | put in ;;
    wheel) tar -C $NFS/agent_team/wheels -cf - aiperf-0.12.0-py3-none-any.whl | put src ;;
    *) echo "fetch: unknown cell $cell" >&2; exit 2 ;;
    esac
done
