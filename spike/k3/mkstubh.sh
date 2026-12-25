#!/bin/bash
# mkstubh.sh: mkstub.sh for job4957h.sh, in a timing container (root). The shared NFS model directories mkstub.sh read
# on 2026-12-17 are gone, so both model directories are rebuilt on the node from Perry's packages, as his
# k3/sim/s308/setup308k3.sh does for a node without weights; the simulator reads each shard's safetensors header, never
# its data:
#   /models/Kimi-K3: every file but the shards from base_12030715 (the graded runs' model directory, HF revision
#     f831ab66), each of the 96 shards its header from hdrs_12030730 truncated to its original size (a sparse file);
#   /models/Kimi-K3-DSpark: the draft's files from the HF hub cache snapshot cf6b8244 (dereferenced), its one shard the
#     same kind of stub, whose header is checked against the snapshot's own model.safetensors. Its config.json is the
#     revision's own blob 52f13da1, not the snapshot's file, which was rewritten in place (1295 bytes against 1251): the
#     graded laws key the draft by config.json's sha256 (step_grid.DRAFT), 5a3c2f4f, which only the blob has.
# Both packages' sha256 are checked against Perry's SHA256SUMS_xz_12030815; Kimi-K3's config.json's git blob id against
# the HF hub cache's revision f831ab66, the draft's config.json's sha256 against the laws' draft_model.
set -euo pipefail
O=${STUB_O:-/tmp/xingjche_spk/4957/models}; X=/shared_nfs/perzhang/kimi/xfer308_pz
B=$X/base_12030715.tar.xz; H=$X/hdrs_12030730.tar.xz
D=/shared_nfs/hf-hub-cache/models--Inferact--Kimi-K3-DSpark/snapshots/cf6b8244620e7ea4b0651d214f28e89eac75bed6
[ -e $O/.done_h2 ] && { echo "stub exists"; exit 0; }
printf '%s  %s\n' 9997cbee413d4338d5f9d00adffaa1fe64d243875dfce8db2018986337038765 $B \
  fb7ce640706ce7277d7b2944fe1c66677b5edde441f8422b68b28559cdb1aea1 $H | sha256sum -c
rm -rf $O/Kimi-K3/* $O/Kimi-K3/.[!.]* $O/Kimi-K3-DSpark/* $O/Kimi-K3-DSpark/.[!.]* $O/hdrs
mkdir -p $O/Kimi-K3 $O/Kimi-K3-DSpark $O/hdrs
python3 -I - $B $H $O <<'PY'
import os, re, sys, tarfile
b, h, o = sys.argv[1:4]
shard = re.compile(r"models/Kimi-K3/model-\d+-of-\d+\.safetensors$")
with tarfile.open(b, "r:xz") as t:
    m = [i for i in t.getmembers() if i.name.startswith("models/Kimi-K3/") and not shard.match(i.name)]
    t.extractall(os.path.dirname(o), members=m)
print(f"base: {len(m)} members under models/Kimi-K3/")
with tarfile.open(h, "r:xz") as t:
    t.extractall(os.path.join(o, "hdrs"))
PY
for f in LICENSE README.md .gitattributes; do cp -L $D/$f $O/Kimi-K3-DSpark/; done
cp $D/../../blobs/52f13da177159382e2a3787ef63651ced7e5b0d3 $O/Kimi-K3-DSpark/config.json
echo "5a3c2f4f91c965ed93b14de5f12a4e9c17fd98d8c99916ed2deb26ce8702f970  $O/Kimi-K3-DSpark/config.json" | sha256sum -c
python3 -I - $O/hdrs "$(dirname $O)" $D/model.safetensors <<'PY'
import json, os, struct, sys
h, r, real = sys.argv[1:4]
m = json.load(open(os.path.join(h, "manifest.json")))
for rel, size in m.items():
    hdr = open(os.path.join(h, rel + ".hdr"), "rb").read()
    with open(os.path.join(r, rel), "wb") as f:
        f.write(hdr)
        f.truncate(size)
k3 = [k for k in m if k.startswith("models/Kimi-K3/")]
print(f"stubs: {len(k3)} Kimi-K3 shards, apparent {sum(m[k] for k in k3) / 1e12:.3f} TB; DSpark", m.get("models/Kimi-K3-DSpark/model.safetensors"))
with open(real, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    f.seek(0)
    want = f.read(8 + n)
got = open(os.path.join(h, "models/Kimi-K3-DSpark/model.safetensors.hdr"), "rb").read()
assert got == want and os.path.getsize(real) == m["models/Kimi-K3-DSpark/model.safetensors"], "DSpark header or size differs from the snapshot's"
print(f"DSpark stub header = snapshot's ({len(want)} bytes), size {os.path.getsize(real)}")
PY
c=$(git hash-object $O/Kimi-K3/config.json)
[ "$c" = d7f26ead420b1d967f2759679dbebc65edfcff93 ] || { echo "config.json $c is not revision f831ab66's"; exit 1; }
echo "Kimi-K3: files $(ls $O/Kimi-K3 | wc -l), shards $(ls $O/Kimi-K3/model-*-of-*.safetensors | wc -l), on disk $(du -sh $O/Kimi-K3 | cut -f1), config.json = f831ab66's; DSpark: $(ls -A $O/Kimi-K3-DSpark | tr '\n' ' ')"
touch $O/.done_h2
