#!/bin/bash
# mkstub.sh: in a timing container (root), Kimi-K3's model directory rebuilt on the node, as Perry's
# k3/sim/s308/setup308k3.sh does for a node without weights: the shared NFS copy's shards are a symlink loop since
# 2026-12-06/12-14 (/shared_nfs/models/moonshotai/Kimi-K3 <-> huggingface_models), so each of the 96 shards is its
# safetensors header (Perry's hdrs_12030730, sha256 checked against his SHA256SUMS_xz_12030815) truncated to its
# original size (a sparse file); every other file is copied from the NFS model directory (/src/Kimi-K3, read-only).
set -euo pipefail
O=/tmp/xingjche_spk/4957/models; S=/src/Kimi-K3; H=/shared_nfs/perzhang/kimi/xfer308_pz/hdrs_12030730.tar.xz
[ -e $O/.done ] && { echo "stub exists"; exit 0; }
echo "fb7ce640706ce7277d7b2944fe1c66677b5edde441f8422b68b28559cdb1aea1  $H" | sha256sum -c
mkdir -p $O/Kimi-K3; rm -rf $O/hdrs; mkdir -p $O/hdrs
python3 -I -c 'import sys, tarfile; tarfile.open(sys.argv[1], "r:xz").extractall(sys.argv[2])' $H $O/hdrs
for f in $S/*; do case $(basename "$f") in model-*-of-*.safetensors) ;; *) cp -rL "$f" $O/Kimi-K3/ ;; esac; done
python3 -I - $O/hdrs "$(dirname $O)" <<'PY'
import json, os, sys
h, r = sys.argv[1:3]
m = {k: v for k, v in json.load(open(os.path.join(h, "manifest.json"))).items() if k.startswith("models/Kimi-K3/")}
for rel, size in m.items():
    hdr = open(os.path.join(h, rel + ".hdr"), "rb").read()
    with open(os.path.join(r, rel), "wb") as f:
        f.write(hdr)
        f.truncate(size)
print(f"stubs: {len(m)} shards, apparent {sum(m.values()) / 1e12:.3f} TB")
PY
echo "files $(ls $O/Kimi-K3 | wc -l), shards $(ls $O/Kimi-K3/model-*-of-*.safetensors | wc -l), on disk $(du -sh $O/Kimi-K3 | cut -f1)"
touch $O/.done
