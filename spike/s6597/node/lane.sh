#!/bin/bash
# lane.sh LANE CPUS SIBS OTHER OURS PLAN: one lane of jgong5/ATOM#6597 on an AAC node: PLAN's runs one after another,
# each #4921's spike/timed.sh of cell HPP in a fresh container xingjche_6597_LANE pinned to CPUS (SIBS, their siblings,
# idle). The batch S vs T0's bst_lane.sh cut to one cell, with a store that lives as long as the lane. Run from the
# node-local copy of the scripts (V); never from a file that may change while it runs.
# A PLAN line: KIND POINT TREE TAG TIMEOUT_S, where KIND is
#   smoke  untimed: SMOKE_S graded seconds (default 120) on TREE, its post and causality; one that fails stops the lane;
#   warm   untimed: fills the lane's token-ids store with POINT's texts; skipped when the tree has no store or the store
#          already names POINT (its warmed.txt, which the prep step's store carries);
#   timed  counted under rules.py (post6597.py): a VOID run is set aside as TAG.void<try> and run again, MAX_TRIES tries
#          in all; a COLD one has warmed the store, so its rerun is warm;
#   trace  untimed: #5855's trace on (COMPASS_TRACE_DIR, COMPASS_TRACE_HZ=20; TREE a traced tree), crit.py after; an
#          earlier client segment of the server (c120's c160) gets crit.py too, on a stand-in directory: the segment's
#          client run as its sim, the server's frames (its post and crit.json as point c160's); a trace counts as done
#          once its crit.json is there, so a stand-in's spares c160's own run;
#   ident  untimed, whole (no SMOKE_S): the identity check's run (node/ident.sh), its post and hashes; never counted;
#   slice  untimed: SLICE_S graded seconds (default 300) a segment instead, as smoke; the identity check's c256 slice.
#   RUN_ENV (ident.sh's): words NAME=VALUE each run of a kind other than timed gets (COMPASS_KV_STOP_CHECK=1).
# The store: at the lane's start the node's B/STORE (setup.sh's) is copied, hard-linked, to B/tok_6597_LANE, and every
# run of the lane reads and grows that copy (ATOM_COMPASS_TOKEN_IDS), so each run's growth is its own (#5824's
# LANESTORE); a tree without the store (the snapshot) gets no such variable.
# Per run: contend_bst.py and schedmon.py on OURS; then the tree's spike/send_floor/result.py, bst_post.py,
# causality.py, schedpost (fixed copy), crit.py for a trace, and post6597.py (RUN/post.json, the verdict). A run's small
# files reach RES (AAC home) the moment its post ends. A run whose RES/TAG/post.json shows it done on the same commit
# is skipped, so a restarted step resumes. No run starts unless its estimate (est.tsv; a trace 1.5 times plus 10 min)
# ends before STOPAT; the stop file L/stop (a YIELD) ends the lane at the run's end. A run whose rc is not 0 marks its
# tree bad on this lane: the lane skips the tree's other runs.
# Environment: L (node-local log dir), V (node-local scripts), RES, STOPAT (epoch s), IMG, CTR_MEM, CELL (default HPP;
# K2P, #5758's cell over K2's inputs, smokes the flow before the second landing's inputs exist), STORE (B/STORE,
# default tok6597), OTHER_SAME (1: the other lane is on this lane's socket). Writes L/cur_LANE ("TAG epoch") while a
# run is up, for the driver's watchdog.
set -u
LANE=$1 CPUS=$2 SIBS=$3 OTHER=$4 OURS=$5 PLAN=$6
B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk
: "${L:?}" "${V:?}" "${RES:?}" "${STOPAT:?}"
RUNS=$B/runs_6597 SR=$S/4921/runs_6597 CTR=xingjche_6597_$LANE TOK=$B/tok_6597_$LANE
IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016}
mkdir -p "$RUNS" "$RES"
log() { echo "$(date -u +%FT%TZ) [$LANE] $*" >> "$L/lane_$LANE.log"; }
te() {  # TREE KEY: the tree's fact (its tree.env; a tree staged before #6597, such as #5824's s5758a, takes TE_KEY)
  if [ -s "$B/tree/$1/tree.env" ]; then sed -n "s/^$2=//p" "$B/tree/$1/tree.env"; else v=TE_$2; echo "${!v:-0}"; fi
}
est() {  # POINT TREE KIND: minutes
  local m; m=$(awk -v p="$1" -v c="$([[ $2 == hpsn[abdefghjkmnpqrvw]* || $2 == hps[am][0-9]T ]] && echo 4 || { [[ $2 == hpsn* ]] && echo 3; } || echo 2)" '$1 == p {print $c}' "$V/est.tsv")
  case $3 in smoke) m=15 ;; slice) m=${SLICE_MIN:-100} ;; trace) m=$((m * 3 / 2 + 10)) ;; esac
  echo "${m:-60}"
}
hm_of() { (HP_MANIFEST_SHA256=none; [ ! -s "$B/in_$1/hppkg.env" ] || . "$B/in_$1/hppkg.env"; echo "$HP_MANIFEST_SHA256"); }
want_profile() {  # TREE KIND: P's OFFLOAD_PROFILE in this tree's run (rules.offload_profile's on / off): off where the
  # tree's cell drops it (cells/HPP.sh from v12b, laid in at stage time) unless HPP_KEEP_OFFLOAD_PROFILE reaches the
  # container (RUN_ENV: untimed kinds only), on with a cell from before (which kept the package's OFFLOAD_PROFILE=1)
  if grep -q HPP_KEEP_OFFLOAD_PROFILE "$B/tree/$1/ATOM/spike/cells/${CELL:-HPP}.sh" 2> /dev/null; then
    if [ "$2" != timed ] && [[ " ${RUN_ENV:-} " =~ \ HPP_KEEP_OFFLOAD_PROFILE=[^\ ] ]]; then echo on; else echo off; fi
  else echo on; fi
}
done_before() {  # TAG TREE KIND: RES/TAG's post (post.v8.json, a re-judged one, before post.json) holds it done on the
  # tree's commit and the package now laid out, with P's OFFLOAD_PROFILE as this run would have it (a post of the other
  # state is not done: walls with it on and off are never one cell)
  local p=$RES/$1/post.json; [ -s "$RES/$1/post.v8.json" ] && p=$RES/$1/post.v8.json
  [ -s "$p" ] && python3 -B -I -c 'import json, sys
sys.path.insert(0, sys.argv[6])
import rules
d = json.load(open(sys.argv[1])); v = d["verdict"]
sys.exit(not (d.get("sha") == sys.argv[2] and d.get("hp_manifest_sha256") == sys.argv[4]
             and rules.offload_profile(d) == sys.argv[5]
             and (v["counted"] if sys.argv[3] == "timed" else d.get("rc") == [0, 0])))' \
    "$p" "$(git -C "$B/tree/$2/ATOM" rev-parse HEAD)" "$3" "$(hm_of "$2")" "$(want_profile "$2" "$3")" "$V" 2> /dev/null &&
    { [ "$3" != trace ] || [ -s "$RES/$1/crit.json" ]; }  # a trace is done once its crit.json is (a stand-in's too)
}
clean_ctr() { podman stop -t 20 $CTR > /dev/null 2>&1; podman rm -f $CTR > /dev/null 2>&1; }
small() {  # TAG DEST
  local r=$RUNS/$1 d=$2 a
  mkdir -p "$d"
  cp "$r"/{post.json,result.json,bst.json,causality.json,timed.json,timed.log,env.txt,sched.json,crit.json,crit.txt} "$d"/ 2> /dev/null
  cp "$r"/sim.*.txt "$RUNS/$1.out" "$RUNS/$1.contend.jsonl" "$d"/ 2> /dev/null
  cp "$r/sim/client_wall.json" "$r"/sim/artifacts/profile_export_aiperf.{json,csv} "$d"/ 2> /dev/null
  a=$(find "$r/sim" -name aiperf.log -print -quit 2> /dev/null); [ -n "$a" ] && cp "$a" "$d"/
  a=$(ls -d "$r"/sim/client-* 2> /dev/null | sort -t- -k2 -n | tail -1); [ -n "$a" ] && cp "$a/summary.json" "$d/client_summary.json"
}
. "$V/node/other.sh"
store=0
while read -r _ _ t _; do [ -n "${t:-}" ] && [ "$(te "$t" HAS_TOKSTORE)" = 1 ] && store=1; done < <(grep -v '^#' "$PLAN")
if [ $store = 1 ]; then
  [ -n "${STORE:-}" ] || { log "a tree of the plan has the token-ids store and STORE is unset: refused (no fallback to tok6597)"; exit 4; }
  rm -rf "$TOK" && mkdir -p "$TOK" && cp -al "$B/${STORE:-tok6597}/cc.token_ids" "$TOK/" || { log "lane store copy failed"; exit 4; }
  cp "$B/${STORE:-tok6597}/warmed.txt" "$TOK/warmed.txt" 2> /dev/null || : > "$TOK/warmed.txt"  # a copy: the lane appends to it
  log "lane store $TOK: $(find "$TOK/cc.token_ids" -type f | wc -l) files, warmed: $(tr '\n' ' ' < "$TOK/warmed.txt")"
fi
log "lane on $(hostname -s): CPUs $CPUS (siblings $SIBS idle), other lane $OTHER, ours $OURS, plan $PLAN, governor $(cat /sys/devices/system/cpu/cpu${CPUS%%[-,]*}/cpufreq/scaling_governor 2> /dev/null)"
while read -r -u 3 kind point tree tag to; do
  [[ -z $kind || $kind == \#* ]] && continue
  [ -e "$L/stop" ] && { log "stop file: lane ends before $tag"; break; }
  # KEEP_GOING (ident.sh's): a failed item marks nothing; each item runs whatever another's rc was
  [ -z "${KEEP_GOING:-}" ] && [ -e "$L/bad_${LANE}_$tree" ] && { log "$tag skipped: tree $tree failed earlier on this lane"; continue; }
  sha=$(git -C "$B/tree/$tree/ATOM" rev-parse HEAD) ts=$(te "$tree" HAS_TOKSTORE)
  hm=$(hm_of "$tree")
  if [ "$kind" = warm ]; then
    [ "$ts" = 1 ] || { log "$tag skipped: tree $tree has no token-ids store"; continue; }
    grep -qx "$point" "$TOK/warmed.txt" && { log "$tag skipped: the lane store holds $point's texts"; continue; }
  elif done_before "$tag" "$tree" "$kind"; then
    log "$tag done before on $sha (OFFLOAD_PROFILE $(want_profile "$tree" "$kind")): skipped"; continue
  fi
  for try in $(seq 1 "$(python3 -B -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import rules; print(rules.MAX_TRIES)' "$V")"); do
    [ $try -gt 1 ] && [ -e "$L/stop" ] && { log "stop file: $tag's rerun not started"; break 2; }
    need=$(est "$point" "$tree" "$kind") left=$((STOPAT - $(date +%s)))
    [ $left -gt $((need * 60)) ] || { log "STOPAT: $((left / 60)) min left, $tag needs ~$need: lane stops"; exit 3; }
    rm -rf "$RUNS/$tag"
    env=()
    [ "$ts" = 1 ] && env+=(-e "ATOM_COMPASS_TOKEN_IDS=$S/4921/${TOK#"$B"/}/cc.token_ids")
    [ "$kind" = trace ] || [ "$(te "$tree" TRACED)" = 1 ] && env+=(-e "COMPASS_TRACE_DIR=$SR/$tag/frames" -e "COMPASS_TRACE_HZ=${TRACE_HZ:-20}")
    [ "${CELL:-HPP}" = K2P ] && env+=(-e ATOM_GC_THRESHOLD=10000,10,1000000 -e K2_RARE_FULL_GC=1)  # #5824's timing setting, as queue.sh
    [ "$kind" = smoke ] && env+=(-e "SMOKE_S=${SMOKE_S:-120}")
    [ "$kind" = slice ] && env+=(-e "SMOKE_S=${SLICE_S:-300}")
    if [ "$kind" != timed ]; then for w in ${RUN_ENV:-}; do env+=(-e "$w"); done; fi
    [ -n "${TASK_SEED:-}" ] && env+=(-e "HP_SEED=$TASK_SEED")  # claim_lane.sh's task seed (cells/HPP.sh's send order)
    nb=0; [ "$ts" = 1 ] && nb=$(find "$TOK/cc.token_ids" -type f | wc -l)
    [ "$kind" = timed ] || other_wait "$tag ($kind)" || { log "$tag: HARD reached while waiting: lane stops"; exit 3; }
    if [ "$kind" = timed ] && [ -n "${SOCKCPUS:-}" ]; then  # #5824's chain_lane.sh look, before each timed run
      for i in $(seq 1 30); do
        q=$(python3 -B -I "$V/node/quiet.py" "$SOCKCPUS" "$MINE" 30)
        python3 -B -I -c 'import sys; sys.exit(float(sys.argv[1]) > 0.5)' "$q" && break
        log "$tag waits: socket outside our lanes $q busy cores over 30 s ($i of 30)"; sleep 30
      done
      log "$tag: socket outside our lanes $q busy cores at its start"
    fi
    clean_ctr
    IMG=$IMG CTR_MEM=${CTR_MEM:-} taskset -c "$CPUS,$SIBS" bash "$V/node/ctr.sh" $CTR 4921 >> "$L/lane_$LANE.log" 2>&1 || { log "container $CTR failed"; exit 90; }
    rm -f "$RUNS/$tag.done" "$RUNS/$tag.contend.jsonl" "$RUNS/$tag.schedmon.jsonl"
    taskset -c "$OURS" nice -n 10 python3 -B -I "$V/node/contend_bst.py" "$RUNS/$tag.contend.jsonl" $CTR "$CPUS,$SIBS" "$OTHER" "$OURS" \
      "$RUNS/$tag.done" $((to + 1800)) 2>> "$L/lane_$LANE.log" &
    mon=$!
    taskset -c "$OURS" nice -n 10 python3 -B -I "$V/node/schedmon.py" "$RUNS/$tag.schedmon.jsonl" $CTR 1 2>> "$L/lane_$LANE.log" &
    smon=$!
    echo "$tag $(date +%s)" > "$L/cur_$LANE"
    log "start $kind $point $tree $tag (try $try), store $nb files, load $(cut -d' ' -f1-3 /proc/loadavg)"
    taskset -c "$CPUS" podman exec -w / -e CPUS="$CPUS" -e SIBS="$SIBS" -e ATOMESH=$S/4921/build/atomesh_$tree -e RUNS=$SR \
      -e IN=$S/4921/in_$tree -e T=$S/4921/tree/$tree/ATOM ${env[@]+"${env[@]}"} $CTR nice -n 0 timeout "$to" \
      bash $S/4921/tree/$tree/ATOM/spike/timed.sh "${CELL:-HPP}" "$point" "$tag" > "$RUNS/$tag.out" 2>&1
    rc=$?
    rm -f "$L/cur_$LANE"; touch "$RUNS/$tag.done"
    memlim=$(timeout 60 podman inspect -f '{{.HostConfig.Memory}}' $CTR 2> /dev/null)
    imgid=$(timeout 60 podman inspect -f '{{.Image}}' $CTR 2> /dev/null)  # the image the run's container actually ran
    clean_ctr
    for p in $mon $smon; do
      for _ in $(seq 1 40); do kill -0 $p 2> /dev/null || break; sleep 2; done
      kill -0 $p 2> /dev/null && grep -qE 'contend_bst.py|schedmon.py' /proc/$p/cmdline 2> /dev/null && kill $p
    done
    na=0; [ "$ts" = 1 ] && na=$(find "$TOK/cc.token_ids" -type f | wc -l)
    T=$B/tree/$tree/ATOM
    if [ -d "$RUNS/$tag" ]; then
      taskset -c "$OURS" python3 -B -I $T/spike/send_floor/result.py "$RUNS/$tag" >> "$L/lane_$LANE.log" 2>&1
      taskset -c "$OURS" python3 -B -I "$V/node/bst_post.py" "$RUNS/$tag" "$RUNS/$tag.contend.jsonl" kind=$kind lane=$LANE tree=$tree \
        try=$try store_before=$nb store_after=$na timed_rc=$rc cpus=$CPUS sibs=$SIBS host="$(hostname -s)" tree_dir=$T \
        atom_digest="$(cat $B/in_$tree/atom_digest.txt 2> /dev/null)" mem_limit="${memlim:-none}" >> "$L/lane_$LANE.log" 2>&1
      taskset -c "$OURS" python3 -B -I "$V/node/causality.py" "$RUNS/$tag" >> "$L/lane_$LANE.log" 2>&1
      [ -s "$RUNS/$tag.schedmon.jsonl" ] && taskset -c "$OURS" python3 -B -I "$V/schedpost_fixed.py" "$RUNS/$tag" \
        "$RUNS/$tag.schedmon.jsonl" $T >> "$L/lane_$LANE.log" 2>&1
      if [ -d "$RUNS/$tag/frames" ]; then
        taskset -c "${CPUS%%[-,]*}" python3 -B -I $T/spike/crit_k2/crit.py "$RUNS/$tag" --json "$RUNS/$tag/crit.json" > "$RUNS/$tag/crit.txt" 2>&1
        log "$tag crit.py rc=$?"
      fi
      taskset -c "$OURS" python3 -B -I "$V/post6597.py" "$RUNS/$tag" "$RUNS/$tag.contend.jsonl" kind=$kind lane=$LANE tree=$tree \
        sha=$sha try=$try store_before=$nb store_after=$na has_tokstore=$ts other_same_socket=${OTHER_SAME:-0} hp_manifest=$hm image="$IMG" image_id="${imgid:-unknown}" >> "$L/lane_$LANE.log" 2>&1
      # TRACE_SHARED (a one-card traced run on a shared socket): its crit and post say shares only, not wall
      [ "$kind" = trace ] && [ -n "${TRACE_SHARED:-}" ] && python3 -B -I "$V/node/shares_only.py" "$RUNS/$tag"/{crit.json,crit.txt,post.json}
      for sd in "$RUNS/$tag"/sim/seg_*; do  # an earlier client segment of the same server (HPP.sh): posted as its own point
        [ -d "$sd" ] || continue
        sc=${sd##*/seg_} segtag=HP_c$(printf %03d "${sc#c}")_${tag##*_} sh=$RUNS/$tag.seg_$sc
        rm -rf "$sh" && mkdir -p "$sh" && ln -s "../$tag/sim/seg_$sc" "$sh/sim"
        if [ -d "$RUNS/$tag/frames" ]; then  # the stand-in directory: the segment's client run beside the server's frames
          ln -s "../$tag/frames" "$sh/frames"
          taskset -c "${CPUS%%[-,]*}" python3 -B -I $T/spike/crit_k2/crit.py "$sh" --json "$sh/crit.json" > "$sh/crit.txt" 2>&1
          log "$segtag stand-in crit.py rc=$?: $(head -1 "$sh/crit.txt" | cut -c1-200)"
        fi
        [ -s "$RUNS/$tag.schedmon.jsonl" ] && taskset -c "$OURS" python3 -B -I "$V/schedpost_fixed.py" "$sh" "$RUNS/$tag.schedmon.jsonl" $T >> "$L/lane_$LANE.log" 2>&1
        taskset -c "$OURS" python3 -B -I "$V/post6597.py" "$RUNS/$tag" "$RUNS/$tag.contend.jsonl" kind=$kind lane=$LANE tree=$tree \
          sha=$sha try=$try store_before=$nb has_tokstore=$ts other_same_socket=${OTHER_SAME:-0} hp_manifest=$hm image="$IMG" image_id="${imgid:-unknown}" segment="$sd" point=$sc \
          out="$RUNS/$tag/post_$sc.json" sched="$sh/sched.json" tree_dir=$T tag=$segtag >> "$L/lane_$LANE.log" 2>&1
        [ "$kind" = trace ] && [ -n "${TRACE_SHARED:-}" ] && python3 -B -I "$V/node/shares_only.py" "$sh"/{crit.json,crit.txt} "$RUNS/$tag/post_$sc.json"
        [ -e "$RES/$segtag" ] && mv "$RES/$segtag" "$RES/$segtag.old$(date -u +%Y%m%dT%H%M%S)"
        mkdir -p "$RES/$segtag"; cp "$RUNS/$tag/post_$sc.json" "$RES/$segtag/post.json"
        cp "$sd/client_wall.json" "$sd"/artifacts/profile_export_aiperf.{json,csv} "$sh/sched.json" "$RES/$segtag"/ 2> /dev/null
        [ -s "$sh/crit.json" ] && cp "$sh/crit.json" "$sh/crit.txt" "$RES/$segtag"/
        a=$(find "$sd" -name aiperf.log -print -quit 2> /dev/null); [ -n "$a" ] && cp "$a" "$RES/$segtag"/
      done
    fi
    log "end $tag rc=$rc, store $na files: $(tail -1 "$L/lane_$LANE.log" | cut -c1-400)"
    [ -e "$RES/$tag" ] && mv "$RES/$tag" "$RES/$tag.old$(date -u +%Y%m%dT%H%M%S)"
    small "$tag" "$RES/$tag"
    if [ $rc != 0 ]; then
      if [ -n "${KEEP_GOING:-}" ]; then log "$tag rc=$rc: recorded failed; the lane goes on with its other items (KEEP_GOING)"
      else touch "$L/bad_${LANE}_$tree"; log "$tag rc=$rc: tree $tree's other runs on this lane are skipped"; fi
      [ "$kind" = smoke ] && { log "smoke failed: lane stops"; exit 6; }
      break
    fi
    if [ "$kind" = smoke ] && ! python3 -B -I -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["causality_ok"])' "$RUNS/$tag/post.json" 2> /dev/null; then
      log "smoke $tag: causality not OK: lane stops"; exit 6
    fi
    if [ "$kind" = warm ]; then echo "$point" >> "$TOK/warmed.txt"; break; fi
    if [ "$kind" = timed ] && python3 -B -I -c 'import json, sys; sys.exit(not any(json.load(open(p))["verdict"]["void"] for p in sys.argv[1:]))' \
      "$RUNS/$tag/post.json" "$RUNS/$tag"/post_c*.json 2> /dev/null; then  # a void segment voids its server's run
      log "void $tag (try $try): $(python3 -B -I -c 'import json, sys; print([json.load(open(p))["verdict"]["void_why"] for p in sys.argv[1:]])' "$RUNS/$tag/post.json" "$RUNS/$tag"/post_c*.json 2> /dev/null)"
      mkdir -p "$RES/void"; for x in "$RUNS/$tag"/post_c*.json; do [ -s "$x" ] || continue; y=$(python3 -B -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["tag"])' "$x"); [ -e "$RES/$y" ] && mv "$RES/$y" "$RES/void/$y.void$try" 2> /dev/null; done
      mkdir -p "$RES/void"; rm -rf "$RES/void/$tag.void$try"; mv "$RES/$tag" "$RES/void/$tag.void$try"
      mv "$RUNS/$tag" "$RUNS/$tag.void$try"; mv "$RUNS/$tag.out" "$RUNS/$tag.void$try.out"
      mv "$RUNS/$tag.contend.jsonl" "$RUNS/$tag.void$try.contend.jsonl"
      continue
    fi
    break
  done
done 3< "$PLAN"
log "plan $PLAN done"
