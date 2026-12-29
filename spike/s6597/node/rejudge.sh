#!/bin/bash
# rejudge.sh TAG [RUN_DIR]: on the node, after a run's step has ended, its verdicts again under this version's
# causality.py (a finished client's final NER exempt, ctrix 12-29) and post6597.py, from the run's own files, writing
# only new files beside the old: RUN/causality.v8.json, RUN/post.v8.json and, for each earlier client segment, RUN/
# post_<point>.v8.json; then copies them to RES (~/agent_team/s6597/results/timed): RES/TAG/{post,causality}.v8.json and
# RES/<segment's tag>/post.v8.json. Nothing is overwritten or removed. table.py and lane.sh's done check read a
# post.v8.json in place of its post.json. RUN_DIR defaults to B/runs_6597/TAG (pass TAG's copy set aside, e.g.
# TAG.keep, the same way). The run's other facts are its post.json's; OTHER_SAME (default 1: two lanes on one socket)
# as the lane had it. Run it as ctrix decides: off the timed lanes' CPUs (e.g. a core of the other socket), nice 19,
# no bytecode written.
set -euo pipefail
TAG=${1:?tag}
B=/media/NVME/var/tmp/$USER/spk/4921 V=$(cd "$(dirname "$0")/.." && pwd) RES=${RES:-$HOME/agent_team/s6597/results/timed}
RUN=${2:-$B/runs_6597/$TAG} C=$B/runs_6597/$TAG.contend.jsonl
export PYTHONDONTWRITEBYTECODE=1
[ -s "$RUN/post.json" ] || { echo "rejudge: no $RUN/post.json"; exit 1; }
for f in causality.v8.json post.v8.json; do [ ! -e "$RUN/$f" ] || { echo "rejudge: $RUN/$f exists: not overwritten"; exit 1; }; done
python3 -B -I "$V/node/causality.py" "$RUN" --out "$RUN/causality.v8.json" || true
read -r tree sha try hm image imgid hts kind lane < <(python3 -B -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
print(*[d.get(k) or "-" for k in ("tree", "sha", "try", "hp_manifest_sha256", "image", "image_id")], int(bool(d.get("has_tokstore"))), d.get("kind"), d.get("lane"))' "$RUN/post.json")
T=$B/tree/$tree/ATOM
kv=(kind=$kind lane=$lane tree=$tree sha=$sha try=$try store_before=0 has_tokstore=$hts other_same_socket=${OTHER_SAME:-1}
    hp_manifest=$hm image=$image image_id=$imgid causality="$RUN/causality.v8.json")
python3 -B -I "$V/post6597.py" "$RUN" "$C" point=c$((10#${TAG:4:3})) "${kv[@]}" store_after=0 out="$RUN/post.v8.json"
mkdir -p "$RES/$TAG" && cp "$RUN/post.v8.json" "$RUN/causality.v8.json" "$RES/$TAG/"
for sd in "$RUN"/sim/seg_*; do
  [ -d "$sd" ] || continue
  sc=${sd##*/seg_} segtag=HP_c$(printf %03d "${sc#c}")_${TAG##*_}
  sched=$B/runs_6597/$TAG.seg_$sc/sched.json
  python3 -B -I "$V/post6597.py" "$RUN" "$C" "${kv[@]}" segment="$sd" point=$sc out="$RUN/post_$sc.v8.json" \
    sched="$sched" tree_dir=$T tag=$segtag
  mkdir -p "$RES/$segtag" && cp "$RUN/post_$sc.v8.json" "$RES/$segtag/post.v8.json"
done
echo "rejudge $TAG: $(ls "$RES/$TAG"/*.v8.json "$RES"/HP_c*_"${TAG##*_}"/post.v8.json 2> /dev/null | sort -u | tr '\n' ' ')"
