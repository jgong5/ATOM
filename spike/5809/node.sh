#!/bin/bash
# node.sh STEP [ARG]: #5809's steps on its leased AAC node (onaac.sh NN bash <tree>/spike/5809/node.sh STEP), each
# from a shell pinned to the lease's OS CPUs (NV/cpus, written by `stage`), each step's work in the container CT;
# `node.sh in STEP` is the container's half. NV holds the inputs (in/), the tree (tree/ATOM, a clone at the measured
# head), the router (build/) and every output (out/), mounted at /k768. Steps, in order:
#   stage CPUS TREE  inputs from ~/agent_team/k768 and the clone TREE to NV, traces checked, image pulled, CT started
#   router           atomesh built in the tree's atom/mesh (a clean checkout, as router_binary asks)
#   harness          the client's Python, /k768/hvenv: the agentx-harness 7e1332c4 wheel (aiperf 0.16.0, the
#                    tip's compass_harness pin) and compass_harness, the rest from the image's two venvs
#   fit              the four laws refit at the tree with the original fits' switches into out/fit/S, the decode
#                    host law with the hand fix (fithostfix.py)
#   rekey            S plus lawsLF's aiter 977531f13 platform readings, probe record, jit dir and both sides' memory
#                    readings, re-keyed to the tree's ATOM digest into out/laws, mono 16 on decode and
#                    ATOM_TOKEN_GRAPH_SIZES on prefill (rekey_env.py); out/laws_tip.env names the four laws
#   check            cell.sh's check alone
#   fill             one cell filling the token store out/warm, on every CPU of the lease
#   pair A B         two cells at once, cell L on CPUs A and R on CPUs B, each on its own copy of out/warm; mon.py
#                    logs the load per CCD; the comparison in out/pair.summary
#   clean            CT removed; out/ less the token stores and cell trees copied to ~/agent_team/k768/out/<tree sha>
# stage moves a previous run's out/ aside to out.<its tree sha>, so each staged tree starts from an empty out/.
set -u
NV=/media/NVME/var/tmp/${USER:-}/k768 CT=xingjche_5809_w IMG=docker.io/rocm/atom-dev:nightly_202612151512
TRACES=/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl
TRACES_SHA=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
T=/k768/tree/ATOM D=/share_nfs/xingjche/c512opt O=/k768/out B=/share_nfs/xingjche/x8p16d/b5/dsv41speed/bin
M=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 S5=/k768/tree/ATOM/spike/5809
tok() { awk '/^published / {t = $NF} END {print t}' "$1"; }
if [ "$1" = in ]; then  # inside CT
  shift; cd /; export PYTHONPATH=$T
  case $1 in
  router)
    set -o pipefail; cd $T/atom/mesh && { [ -f Cargo.lock ] || cp /app/ATOM/atom/mesh/Cargo.lock .; }
    b() { CARGO_TARGET_DIR=/k768/build/target nice -n 19 /root/.cargo/bin/cargo build --release $1 -j 32 --bin atomesh 2>&1 | tail -3; }
    b --offline || b ""
    cp /k768/build/target/release/atomesh /k768/build/atomesh && /k768/build/atomesh --version-verbose | grep -i git ;;
  fit)
    R=$D/runsL/recP2D8b_c768/real C=$D/calD/calD_f1_080215/rec F=$O/fit; rm -rf $F && mkdir -p $F || exit 1
    export COMPASS_FIT_GRADED_ONLY=1 COMPASS_ACCEPT_JIT_BUILDS=1
    run() { local n=$1 t0=$(date +%s); shift; nice -n 19 "$@" > $F/$n.log 2>&1; echo "$n rc=$? $(( $(date +%s) - t0 )) s $(tok $F/$n.log)"; }
    CRD=(); for c in $C/*/*/artifacts/client_run.json; do CRD+=(--client-run $C/real $c); done
    run prefill-steps env COMPASS_PREFILL_LABEL=record $T/scripts/compass/compass fit steps --backend step-linear --form history \
      --model $M $R/prefill --client-run $R/prefill $R/artifacts/client_run.json --store $F/S --out $F/prefill-steps &
    run prefill-host $T/scripts/compass/compass fit host $R/prefill --client-run $R/prefill $R/artifacts/client_run.json \
      --store $F/S --out $F/prefill-host --stated-hop router_s=0.0015 --stated-hop kv_write_req_s=0.000106 \
      --ingress $D/fitsL/recP2D8b_c768/ingress.json &
    run decode-host python3 -P $S5/fithostfix.py $D/analysis/loop_refit.json recP2D8b_c768 -- fit host $R/decode \
      --client-run $R/decode $R/artifacts/client_run.json --store $F/S --out $F/decode-host &
    run calD-steps env COMPASS_PREFILL_LABEL=record $T/scripts/compass/compass fit steps --backend step-linear --form history \
      --model $M $C/real "${CRD[@]}" --store $F/S --out $F/calD-steps &
    wait ;;
  rekey)
    F=$O/fit S=$O/fit/S L=$D/lawsLF PM=df99a12c0326 DM=dc7ad7250479   # lawsLF's c768-record memory readings, P DEP2 and D DEP8
    SP=$(tok $F/prefill-steps.log) HP=$(tok $F/prefill-host.log) SD=$(tok $F/calD-steps.log) HD=$(tok $F/decode-host.log)
    mkdir -p $S/platform_readings $S/probe_record $S/memory_readings && cp -a $L/jit $S/ \
      && cp -a $L/platform_readings/*-aiter-977531f13-* $S/platform_readings/ && cp -a $L/probe_record/*-aiter-977531f13-* $S/probe_record/ \
      && cp -a $L/memory_readings/*-$PM $L/memory_readings/*-$DM $S/memory_readings/ || exit 1
    DIG=$(python3 -c 'from compass.engines.atom.run import atom_digest; print(atom_digest())')
    ENGINE_TERMS=$(python3 - $S "$SP $HP $PM" "$SD $HD $DM" <<'PY'
import glob, json, sys
s, p, d = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
terms = {t: {"mono": {"poll_sleep_units": 16}} for t in d}
for t in p:
    (e,) = glob.glob(f"{s}/*/*-{t}/entry.json")
    env = json.loads(json.load(open(e))["key"]["engine_config"]).get("env", {})
    terms[t] = {"env": {**env, "ATOM_TOKEN_GRAPH_SIZES": "256,512,1024,2048,3072"}}
print(json.dumps(terms))
PY
) || exit 1
    echo "ATOM digest $DIG; ENGINE_TERMS $ENGINE_TERMS"
    rm -rf $O/laws
    ENGINE_TERMS=$ENGINE_TERMS PYTHONPATH=$T:$T/scripts/compass/pair python3 -P $S5/rekey_env.py $S $O/laws $DIG \
      "rocm 7.2.4 / aiter 977531f13 / rccl 2.27.7" $SP $SD -- $HP $HD > $O/rekey.log 2>&1 || { cat $O/rekey.log; exit 1; }
    cat $O/rekey.log; read -r _ N1 N2 N3 N4 <<< "$(grep '^TOKENS ' $O/rekey.log)"
    printf '# #5809: the k768_3P2D laws refit at %s (fits %s %s %s %s), re-keyed to ATOM digest %s\nSTEP_P=%s HOST_P=%s STEP_D=%s HOST_D=%s\nLAWS=%s\n' \
      "$(cat $T/.compass-commit 2>/dev/null || git -C $T rev-parse --short=10 HEAD)" $SP $HP $SD $HD ${DIG:0:12} $N1 $N3 $N2 $N4 $O/laws > $O/laws_tip.env
    cat $O/laws_tip.env ;;
  harness)
    H=/k768/hvenv SP=/k768/hvenv/lib/python3.12/site-packages; rm -rf $H /tmp/hsrc && /usr/bin/python3.12 -m venv --without-pip $H \
      && cp -r $T/compass_harness /tmp/hsrc && /opt/venv/bin/python -m pip install -q --no-deps --no-build-isolation --no-index \
      --target $SP /tmp/hsrc /k768/in/wheels/aiperf-0.16.0-py3-none-any.whl > /dev/null 2>&1 || exit 1
    printf '/opt/agentx-venv/lib/python3.12/site-packages\n/opt/venv/lib/python3.12/site-packages\n' > $SP/zz_parents.pth
    PYTHONPATH=$T/compass_harness:$T $H/bin/python -c 'import aiperf, compass_harness; print(aiperf.__file__, compass_harness.__file__)' ;;
  cell)  # TAG CPUS TOKEN_IDS
    mkdir -p $O/cells/$2.logs ${4:+$4} && echo "$3" > $O/cells/$2.logs/slot
    TREE=$T MESH=/k768/build/atomesh LAWSF=$O/laws_tip.env SOUT=$O/cells TOKEN_IDS=$4 HARNESS_PY=/k768/hvenv/bin/python \
      taskset -c $3 bash $S5/cell.sh $2 ;;
  esac
  exit
fi
[ "$1" = stage ] || taskset -cp "$(cat $NV/cpus)" $$ > /dev/null
X() { podman exec -w / -e CHECK_ONLY=${CHECK_ONLY:-0} -e GIT_OPTIONAL_LOCKS=0 $CT bash $S5/node.sh in "$@"; }
case $1 in
stage)
  if [ -n "$(ls -A $NV/out 2>/dev/null)" ]; then
    mv -T $NV/out $NV/out.$(git -C $NV/tree/ATOM rev-parse --short=10 HEAD 2>/dev/null || date +%s) || exit 1
  fi
  mkdir -p $NV/in $NV/out $NV/build $NV/empty_kfd && echo "$2" > $NV/cpus && taskset -cp "$2" $$ > /dev/null || exit 1
  [ -d $NV/in/c512opt ] || { cp -a ~/agent_team/k768/c512opt $NV/in/ && mkdir -p $NV/in/c512opt/clients && cp -a ~/agent_team/5287/in/venv/venv-sim $NV/in/c512opt/clients/; } || exit 1
  [ -s $NV/in/traces.jsonl ] || cp ~/agent_team/5075/in/traces.jsonl $NV/in/traces.jsonl
  [ "$(nice -n 19 sha256sum $NV/in/traces.jsonl | cut -c1-64)" = $TRACES_SHA ] || { echo "traces: sha256 differs"; exit 1; }
  rm -rf $NV/tree && mkdir -p $NV/tree && cp -a "$3" $NV/tree/ATOM && git -C $NV/tree/ATOM log --oneline -1 && git -C $NV/tree/ATOM status --short | head -3
  podman image exists $IMG || nice -n 19 podman pull -q $IMG
  podman rm -f $CT > /dev/null 2>&1
  podman run -d --name $CT --pids-limit -1 --ulimit nofile=1048576:1048576 --shm-size 64g \
    --tmpfs /root/.cache:exec,size=50g --tmpfs /tmp:exec,size=100g -v $NV/empty_kfd:/sys/class/kfd:ro \
    -v $HOME/aacspk/reaper.py:/reaper.py:ro -v $NV:/k768 -v $NV/in/c512opt:$D:ro -v $NV/in/traces.jsonl:$TRACES:ro \
    -v $HOME/models/DeepSeek-V4.1-Flash:$M:ro -v $HOME/agent_team/k768/dsv41speed/bin:$B:ro \
    --entrypoint python3 $IMG -u /reaper.py > /dev/null || exit 1
  podman exec $CT bash -c "git config --global --add safe.directory '*'; nproc; cd /; PYTHONPATH=$T python3 -c 'import atom; print(atom.__file__)'" ;;
router | fit | rekey) X $1 ;;
harness) mkdir -p $NV/in/wheels && cp ~/agent_team/wheels/aiperf-0.16.0-py3-none-any.whl $NV/in/wheels/ && X harness ;;
check) CHECK_ONLY=1 X cell check "$(cat $NV/cpus)" "" ;;
fill) X cell fill "$(cat $NV/cpus)" $O/warm ;;
pair)
  rm -rf $NV/out/warm_L $NV/out/warm_R && cp -a $NV/out/warm $NV/out/warm_L && cp -a $NV/out/warm $NV/out/warm_R || exit 1
  nohup nice -n 19 python3 $NV/tree/ATOM/spike/5809/mon.py $NV/out/mon_pair.jsonl 10 "$2=$2" "$3=$3" > /dev/null 2>&1 &
  MP=$!
  X cell pair_L "$2" $O/warm_L > $NV/out/pair_L.out 2>&1 & XL=$!
  X cell pair_R "$3" $O/warm_R > $NV/out/pair_R.out 2>&1 & XR=$!
  wait $XL; echo "pair_L rc=$?"; wait $XR; echo "pair_R rc=$?"; kill $MP
  podman exec -w $O/cells $CT bash -c "for c in pair_L pair_R; do python3 $B/sumD.py $O/mon_pair.jsonl \$c; echo '-- clock errors / tracebacks'
      grep -lE 'BackdatedEvent|Straggler|ClockAbort|ServeError|UnansweredRequests|malformed compass|Traceback' \$c/*.log \$c/*/server.log \$c.logs/*.log 2>/dev/null || echo none; done
    echo '== client records'; python3 $B/cmp_dl.py pair_L pair_R; python3 $B/recdiff.py pair_L pair_R | head -20
    echo '== grants'; python3 $B/grants.py pair_L pair_R
    echo '== step tables'; sha256sum pair_L/step_table.txt pair_R/step_table.txt" > $NV/out/pair.summary 2>&1
  cat $NV/out/pair.summary ;;
clean)
  K=~/agent_team/k768/out/$(git -C $NV/tree/ATOM rev-parse --short=10 HEAD); podman rm -f $CT > /dev/null; mkdir -p $K || exit 1
  tar -C $NV/out --exclude='./warm*' --exclude='./cells/*/token_ids' --exclude=./fit/S/jit -cf - . | tar -C $K -xf - && du -sh $K ;;
esac
