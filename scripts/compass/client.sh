#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# One client run against a `compass record` or `compass run` server: aiperf
# with cctraces_sim.sh's arguments over traces A to B, or with InferenceX's
# agentx client over every trace, then the run's export.
#
# Usage: client.sh OUT --traces A-B --concurrency C [--duration S] [--after DIR]... [--stop]
#        client.sh OUT --agentx --concurrency C [--duration S] [--after DIR]... [--stop]
#        client.sh OUT --recipe --concurrency C [--duration S] [--after DIR]... [--stop]
#        client.sh OUT --sweep --traces A-B --stop
#        client.sh OUT --mlperf-endpoints DATASET --concurrency C [--trajectories N]
#            [--method s8|f] [--stop-issuing] [--max-issue-s S] [--after DIR]... [--stop]
#        client.sh OUT --mlperf-endpoints DATASET --points C:N[,C:N]... [--method s8|f]
#            [--stop-issuing] [--max-issue-s S] [--after DIR]... [--stop]
#   OUT              the server's --out, whose server.json names its URL and,
#                    for a simulated server, its run file; a deploy.sh OUT's
#                    prefill/server.json names its prefill instance's URL, as
#                    does the one beside the run file for an OUT that holds a
#                    copy of a deploy.sh OUT's server.json
#   --traces A-B     TRACES' traces A to B, each counted from 0
#   --concurrency C  aiperf --concurrency
#   --duration S     aiperf --benchmark-duration, seconds on the server's clock
#                    (default 1800, 3600 with --agentx)
#   --agentx         in place of --traces, the defaults of agentx-harness's
#                    agentx scenario, which InferenceX's agentic submissions
#                    run, as flags on the base scenario: every trace in TRACES
#                    (the scenario's is the full-length corpus; a warmup
#                    request longer than the server's context aborts aiperf's
#                    run, so a shorter context takes the 256k-capped copy), seed
#                    42, a trajectory start between 0.25 and 0.75 of each
#                    trace, 10 warmup requests per lane (--warmup-per-lane N)
#                    with 1800 s grace, a
#                    per-trace idle cap of 300 s, a system idle cap of 10 s,
#                    the chat template applied, and against a real server
#                    aiperf's scrape of its /metrics, which InferenceX takes
#                    hit rates from; for a MODEL whose tokenizer runs its
#                    repository's code (its tokenizer_config.json's auto_map
#                    names an AutoTokenizer, as Kimi's does),
#                    --tokenizer-trust-remote-code, unless AIPERF_EXTRA_ARGS
#                    holds it
#   --recipe         --agentx as the DeepSeek-V4.1-Flash P/D recipe's AgentX
#                    client sends it (recipes/DeepSeek-V4.1-Flash-PD.md, every
#                    point's aiperf command): the scenario's flags above less
#                    --apply-chat-template, which the recipe does not pass
#                    (aiperf's default is off), plus --num-dataset-entries,
#                    every trace in TRACES (the recipe's 393, the whole
#                    semianalysis_cc_traces_weka_062126 corpus, which TRACES
#                    holds as its traces.jsonl), --failed-request-threshold
#                    0.1, --slice-duration 1.0, --stats-interval 30,
#                    --tokenizer-trust-remote-code, temperature 1 beside
#                    ignore_eos, and no scrape of /metrics, real or simulated
#   --after DIR      DIR is the OUT of an earlier client.sh run against the
#                    same servers, ended and its export written; the export
#                    names it, relative to OUT, so grading takes the steps of
#                    its requests, each before this run's first, as its, not
#                    this run's (compass/tools/validate/runs.py)
#   --stop           then SIGTERM the command that started the server, wait
#                    WAIT_S (default 600) for it to write OUT/run.json and leave
#                    (as a client run that fails once aiperf has run does too),
#                    a trace run's (OUT/trace) serve.TRACE_STOP_S more, set
#                    the export's server_stopped and, for an instance, write
#                    each request's split, OUT/request_split.json
#                    (compass/engines/atom/report/split.py), then CI's Prometheus
#                    report of a simulated run's series, OUT/prometheus.html,
#                    or why there is none, OUT/prometheus.txt
#                    (compass/tools/report/prometheus.py), a failure of which
#                    fails no stop, then the run's report, OUT/report.html
#                    (compass/tools/report/html.py), all of which deploy.sh
#                    writes for a deployment as it stops
#   --mlperf-endpoints DATASET
#                    in place of aiperf, the MLPerf Endpoints v1.0 agentic
#                    client's own code (mlcommons/endpoints 4b385eb, installed
#                    in COMPASS_MLPERF_SITE, by default /opt/mlperf-endpoints,
#                    which leads PYTHONPATH in its processes) over DATASET, the
#                    official agentic JSONL or one of its format, against a
#                    simulated server alone: C users, --trajectories N of
#                    them (default 613; official runs a multiple of 613),
#                    salted, with the dataset's tool delays, the seeded order
#                    (seed 42), stop_issuing_on_first_user_complete false
#                    (--stop-issuing: true) and the 455 line's stop once every
#                    window turn has ended; --max-issue-s S stops issuing S
#                    simulated seconds in, as max_issue_duration_ms, the
#                    DeepSeek-V4.1-Flash PD line's 600 s window. It writes
#                    OUT/client/events.jsonl (the client's records) and
#                    mlperf_turns.jsonl, OUT/artifacts' profile_export.jsonl,
#                    client_run.json, workload.json, the client's
#                    final_snapshot.json and result_summary.json, and
#                    mlperf.json, the client's window metrics next to
#                    InferenceX's from the same turns (compass/engines/atom/
#                    mlperf, compass/tools/validate/mlperf.py); with --stop,
#                    no request split or HTML report, which read aiperf's raw
#                    records. MLPERF_EXTRA_ARGS adds `python -m
#                    compass.engines.atom.mlperf run` options (--preset,
#                    --osl, --tokenizer, --seed, --no-sigint, ...). --method s8
#                    or f takes that 455 method's stop rules, preset, output
#                    lengths and, without --trajectories, the budget its table
#                    states for C (compass/engines/atom/mlperf/__init__.py,
#                    METHODS); a flag given wins
#   --points C:N,... in place of --concurrency, one point after another on the
#                    one server, as the 455 line's 12-02 sweep ran c512, c1024
#                    and c2560: point k at concurrency C with N trajectories
#                    into OUT/mlperf/<k>-c<C>/ (its turns, artifacts and
#                    metrics, each naming the points before it, its sides
#                    linked to OUT's), each reading the cache the points
#                    before it left (the salt repeats across points)
#   --sweep          in place of aiperf, send the JIT sweep of the cell the
#                    server's engine and traces A to B make, then after the
#                    stop keep the points its record covers in the server's
#                    JIT cache library (compass/engines/atom/drive/sweep.py); only
#                    points not yet covered are sent, and the last line says
#                    whether the cell is swept. Refuses a server that
#                    `compass record --sweep` did not start. Needs TRACES alone
#   MODEL, TRACES    as cctraces_sim.sh takes them. Each request names the
#                    model MODEL, or, against a simulated server whose run file
#                    states served_model_name (ATOM's --served-model-name), that
#                    name; the tokenizer is MODEL's directory either way
#   HARNESS_PYTHON   the Python with agentx-harness, and with compass-harness
#                    when the server is simulated and only then
#   AIPERF_EXTRA_ARGS  more aiperf arguments, after client.sh's own, as
#                    cctraces_sim.sh takes them (default none); a --random-seed
#                    there replaces client.sh's; aiperf appends a --url, --model
#                    or --extra-inputs there to client.sh's, and refuses any
#                    other option given twice. aiperf reads its AIPERF_* settings,
#                    its timeouts among them, from client.sh's environment, and
#                    runs with HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE unset
#   COMPASS_HARNESS_SEND_ORDER  against a simulated server, aiperf: the requests
#                    aiperf sends at one instant are numbered in the order it
#                    issued them; under COMPASS_HARNESS_AIPERF_START, which
#                    orders their timers and triggers, those of one timer or one
#                    trigger. Unset, as the seed below says. The client run's
#                    export names it, send_order, as it does the seed
#   COMPASS_HARNESS_SEND_ORDER_SEED  against a simulated server, the order its
#                    traffic LP numbers the requests aiperf sends at one
#                    instant in, which its router places them in: unset, by
#                    each one's phase, conversation and turn, so a run repeats;
#                    set, by a digest of the seed and those, one draw of that
#                    order per seed, the same in every run. The client run's
#                    export names it, send_order_seed; the workload does not,
#                    as a real run has no such order (compass_harness/traffic_lp.py)
#
# A simulated server's client paces aiperf on the server's clock through this
# tree's compass-harness; a real one's pins aiperf's benchmark id as
# compass-harness does, so both send the same prompts, after the scenario's own
# warmup. OUT/client/ holds the traces aiperf is given, each a file
# named by its line in TRACES, aiperf's dataset and its log; OUT/artifacts/
# aiperf's artifacts at --export-level raw, its raw records with no payload
# and gzipped (profile_export_raw.jsonl.gz), that scrape's export
# (server_metrics_export.json) where it ran, and the client run's export,
# client_run.json (compass/tools/parity/client_run.py), and its workload,
# workload.json, as cctraces_sim.sh writes it into run.json, so
# `python -m compass.tools.validate` grades the two in one cell. Against a
# simulated server the export also states the clock aiperf's records and the
# run's Prometheus series share: records_epoch_ns, the ns stamp the records
# give that clock's 0 (compass/core/carriers.py, EPOCH_NS), and
# series_origin_s, the Unix second OUT/prometheus.json's series give it, 0.
# One client run per OUT: an OUT/client/ there refuses. The server keeps
# serving unless --stop. Exits 2
# on bad arguments, 90 to 99 as _lib.sh's tree checks refuse, else 1 naming the
# step that failed. aiperf exiting 1 with the scenario's coverage check as its
# only exit error is no failure: this prints that check's line and goes on.
# Ended early, by SIGTERM while aiperf runs, it gives aiperf its own graceful
# stop, SIGINT, waits WAIT_S for it to leave, writes the export of the requests
# aiperf recorded, then ends by SIGTERM; a request aiperf had in flight is in
# no record, so the export cannot name it.
set -euo pipefail
. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"

USAGE="usage: client.sh OUT --traces A-B --concurrency C [--duration S] [--after DIR]... [--stop] | OUT --agentx|--recipe --concurrency C [--duration S] [--warmup-per-lane N] [--after DIR]... [--stop] | OUT --sweep --traces A-B --stop | OUT --mlperf-endpoints DATASET --concurrency C [--trajectories N] | --points C:N[,C:N]... [--method s8|f] [--stop-issuing] [--max-issue-s S] [--after DIR]... [--stop]"
bad() { echo "client: $1; $USAGE" >&2; exit 2; }
fail() { echo "client: $1" >&2; exit 1; }
ROOT=$(compass_tree_root) || exit $?
(($#)) && [[ $1 != -* ]] || bad "no OUT"
OUT=$1 stop=0 sweep=0 agentx=0 recipe=0 after=() mlperf="" mlperf_args=() points=""
shift
while (($#)); do
    case $1 in
    --mlperf-endpoints)
        [[ -s ${2-} ]] || bad "--mlperf-endpoints takes the dataset, a JSONL file"
        mlperf=$(realpath "$2")
        shift ;;
    --trajectories) [[ ${2-} =~ ^[1-9][0-9]*$ ]] || bad "--trajectories takes a positive integer"; mlperf_args+=(--trajectories "$2"); shift ;;
    --stop-issuing) mlperf_args+=(--stop-issuing-on-first-user-complete) ;;
    --max-issue-s) [[ ${2-} =~ ^[1-9][0-9]*$ ]] || bad "--max-issue-s takes whole seconds"; mlperf_args+=(--max-issue-s "$2"); shift ;;
    --method) [[ ${2-} =~ ^(s8|f)$ ]] || bad "--method takes s8 or f"; mlperf_args+=(--method "$2"); shift ;;
    --points)
        [[ ${2-} =~ ^[1-9][0-9]*:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*$ ]] || bad "--points takes C:N[,C:N]..., each a concurrency and its trajectories"
        points=$2
        shift ;;
    --traces)
        [[ ${2-} =~ ^(0|[1-9][0-9]*)-(0|[1-9][0-9]*)$ ]] && ((BASH_REMATCH[1] <= BASH_REMATCH[2])) ||
            bad "--traces takes A-B, A at most B"
        first=${BASH_REMATCH[1]} last=${BASH_REMATCH[2]}
        shift ;;
    --concurrency) [[ ${2-} =~ ^[1-9][0-9]*$ ]] || bad "--concurrency takes a positive integer"; c=$2; shift ;;
    --duration) [[ ${2-} =~ ^[1-9][0-9]*$ ]] || bad "--duration takes whole seconds"; duration=$2; shift ;;
    --stop) stop=1 ;;
    --sweep) sweep=1 ;;
    --agentx) agentx=1 mode=--agentx ;;
    --recipe) agentx=1 recipe=1 mode=--recipe ;;
    --warmup-per-lane) [[ ${2-} =~ ^(0|[1-9][0-9]*)$ ]] || bad "--warmup-per-lane takes a whole number"; warmup=$2; shift ;;
    --after)
        [[ -s ${2-}/artifacts/client_run.json ]] || bad "--after takes the OUT of an earlier client run that wrote its export"
        after+=("$(realpath "$2")")
        shift ;;
    *) bad "unknown argument $1" ;;
    esac
    shift
done
[[ -z ${warmup-} ]] || ((agentx)) || bad "--warmup-per-lane is the agentx scenario's warmup, and takes --agentx"
[[ -n $mlperf || (${#mlperf_args[@]} -eq 0 && -z $points) ]] ||
    bad "--trajectories, --method, --points, --stop-issuing and --max-issue-s take --mlperf-endpoints"
if [[ -n $mlperf ]]; then
    ((!agentx && !sweep)) && [[ -z ${first-} && -z ${duration-} ]] ||
        bad "--mlperf-endpoints takes its dataset's trajectories, and none of --traces, --agentx, --recipe, --sweep or --duration"
    if [[ -n $points ]]; then
        [[ -z ${c-} && " ${mlperf_args[*]} " != *" --trajectories "* ]] ||
            bad "--points states each point's concurrency and trajectories, in place of --concurrency and --trajectories"
    else
        [[ -n ${c-} ]] || bad "--concurrency is required"
    fi
    need=(MODEL)
elif ((agentx)); then
    ((!sweep)) && [[ -z ${first-} ]] || bad "$mode takes every trace, and neither --traces nor --sweep"
    [[ -n ${c-} ]] || bad "--concurrency is required"
    need=(MODEL TRACES HARNESS_PYTHON)
elif ((sweep)); then
    [[ -n ${first-} ]] && ((stop)) && ((!${#after[@]})) || bad "--sweep takes --traces and --stop, and no --after"
    need=(TRACES)
else
    [[ -n ${first-} && -n ${c-} ]] || bad "--traces and --concurrency are required"
    need=(MODEL TRACES HARNESS_PYTHON)
fi
for v in "${need[@]}"; do [[ -n ${!v-} ]] || bad "$v is not set"; done
# The agentx scenario's defaults, as flags on the base scenario.
agentx_args=()
if ((agentx)); then
    last=$(awk 'END {print NR - 1}' "$TRACES") || fail "traces: cannot read $TRACES"
    ((last >= 0)) || fail "traces: $TRACES holds no trace"
    first=0 duration=${duration:-3600} random_seed=42
    agentx_args=(--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75
        --warmup-requests-per-lane "${warmup:-10}" --agentic-warmup-grace-period 1800
        --trace-idle-gap-cap-seconds 300 --system-idle-gap-cap-seconds 10)
    if ((recipe)); then
        # The recipe's aiperf command: no chat template, its dataset's every
        # trace, its thresholds, temperature 1 and no scrape (below).
        agentx_args+=(--num-dataset-entries $((last + 1)) --failed-request-threshold 0.1
            --slice-duration 1.0 --stats-interval 30 --tokenizer-trust-remote-code
            --extra-inputs temperature:1)
    else
        agentx_args+=(--apply-chat-template)
    fi
fi
duration=${duration:-1800}

[[ -s $OUT/server.json ]] || fail "server: no $OUT/server.json; a compass record or compass run --out $OUT writes it once its server answers"
OUT=$(realpath "$OUT")
read -r url pid run_file < <(python3 -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(s["url"], s["pid"], s.get("run_file", ""))' "$OUT/server.json") ||
    fail "server: $OUT/server.json names no url and pid"
curl -sf --max-time 10 "$url/health" >/dev/null || fail "server: $url/health does not answer"

compass_env "$ROOT"
export PYTHONPATH=$ROOT:$ROOT/compass_harness
compass_require_tree "$ROOT" || exit $?
unset ATOM_COMPASS_RUN ATOM_COMPASS_CLOCK_ENDPOINT COMPASS_HARNESS_PREFILL_URL

stop_server() {
    # The command that started the server is its parent.
    local stat command deadline allow=${WAIT_S:-600} more
    stat=$(cat "/proc/$pid/stat" 2>/dev/null) || fail "stop: the server, process $pid, has left"
    read -r _ command _ <<<"${stat##*\) }"
    [[ $(tr '\0' ' ' <"/proc/$command/cmdline") == *compass* ]] ||
        fail "stop: process $command, the server's parent, is no compass command"
    # A trace run's command first writes every rank's trace, which serve gives
    # TRACE_STOP_S, then reduces them (parity.busy). With every profiler row
    # kept, a 120 s V4.1-Flash TP4 trace run's command left about 11 min after
    # SIGTERM: 178 s to export, 445 s to reduce (#3106).
    if [[ -d $OUT/trace ]]; then
        more=$(cd / && python3 -c 'from compass.engines.atom.drive.serve import TRACE_STOP_S as s; print(s)') ||
            fail "stop: cannot read serve's TRACE_STOP_S"
        allow=$((allow + more))
    fi
    kill -TERM "$command" || fail "stop: SIGTERM to process $command failed"
    deadline=$((SECONDS + allow))
    # Until it has exited; a zombie has.
    while stat=$(cat "/proc/$command/stat" 2>/dev/null) && [[ ${stat##*\) } != Z* ]]; do
        ((SECONDS < deadline)) || fail "stop: the command, process $command, is up $allow s after SIGTERM"
        sleep 1
    done
    [[ -s $OUT/run.json ]] || fail "stop: the command left without writing $OUT/run.json"
    echo "client: stopped the server; $OUT/run.json written"
}

if ((sweep)); then
    traces=$(realpath "$TRACES")
    (cd / && python3 -m compass.engines.atom.drive.sweep send "$OUT" "$traces" "$first" "$last") ||
        fail "sweep: compass.engines.atom.drive.sweep send exited $?"
    stop_server
    (cd / && python3 -m compass.engines.atom.drive.sweep cover "$OUT") ||
        fail "sweep: compass.engines.atom.drive.sweep cover exited $?"
    exit 0
fi
# The model each request names: the name a simulated server answers under where
# its run file states one (compass/core/runfile.py, SERVED_MODEL_NAME), else MODEL.
model_name=${MODEL-}
if [[ -n $run_file ]]; then
    served=$(cd / && python3 -c 'import json, sys
from compass.core.runfile import SERVED_MODEL_NAME
print(json.load(open(sys.argv[1])).get(SERVED_MODEL_NAME, ""))' "$run_file") ||
        fail "server: cannot read its run file, $run_file"
    model_name=${served:-$model_name}
fi
# The MLPerf client is the run's traffic LP itself (compass/engines/atom/mlperf):
# no aiperf, no compass-harness. The session header is that of --traces, below.
if [[ -n $mlperf ]]; then
    [[ -n $run_file ]] ||
        fail "server: --mlperf-endpoints drives a simulated server; against a real one run mlcommons/endpoints 4b385eb itself"
    export ATOM_COMPASS_RUN=$run_file
    read -rd '' -a mlperf_extra <<<"${MLPERF_EXTRA_ARGS-}" || :
    header=$(compass_dynamo_header)
    # The client and the packages it pins, ahead of the image's (compass/engines/atom/mlperf/upstream.py).
    site=${COMPASS_MLPERF_SITE:-/opt/mlperf-endpoints}
    [[ -d $site/inference_endpoint ]] ||
        fail "mlperf: no MLPerf Endpoints client in $site (COMPASS_MLPERF_SITE); see scripts/compass/README.md"
    # Each point: its directory, concurrency and trajectories (empty: --trajectories
    # or the method's table, in mlperf_args). One point runs in OUT itself.
    dirs=() concs=() budgets=()
    if [[ -n $points ]]; then
        [[ ! -e $OUT/mlperf ]] || fail "out: $OUT/mlperf exists; one client run per server --out"
        IFS=, read -ra plist <<<"$points"
        for k in "${!plist[@]}"; do
            concs+=("${plist[k]%%:*}") budgets+=("${plist[k]#*:}")
            dirs+=("$OUT/mlperf/$k-c${plist[k]%%:*}")
        done
        mkdir "$OUT/mlperf"
    else
        dirs=("$OUT") concs=("$c") budgets=("")
    fi
    trap 'set +e; kill -TERM $(jobs -p) 2>/dev/null; wait' EXIT
    earlier=("${after[@]}")
    for k in "${!dirs[@]}"; do
        dir=${dirs[k]} log=${dirs[k]}.log point=(--concurrency "${concs[k]}")
        [[ $dir != "$OUT" ]] || log=$OUT/mlperf.log
        [[ -z ${budgets[k]} ]] || point+=(--trajectories "${budgets[k]}")
        [[ $dir == "$OUT" ]] || point+=(--server "$OUT")
        ((${#earlier[@]} == 0)) || point+=(--after "${earlier[@]}")
        (cd / && PYTHONPATH=$site${PYTHONPATH:+:$PYTHONPATH} exec python3 -m compass.engines.atom.mlperf run "$dir" "$mlperf" "${point[@]}" \
            --model "$model_name" --tokenizer "$MODEL" --session-header "${header:-X-Session-ID}" \
            "${mlperf_args[@]}" "${mlperf_extra[@]}") \
            >"$log" 2>&1 &
        wait $! || {
            rc=$?
            ((stop)) && (stop_server)
            fail "mlperf: point $k (c${concs[k]}) exited $rc; see $log"
        }
        # A point's sides are the deployment's, so its GPUs are read from them.
        if [[ $dir != "$OUT" ]]; then
            for side in "$OUT"/prefill* "$OUT"/decode*; do
                if [[ -d $side ]]; then ln -s "$side" "$dir/${side##*/}"; fi
            done
        fi
        earlier+=("$dir")
    done
    trap - EXIT
    if ((stop)); then
        stop_server
        # No later client run reached the server than the last point.
        python3 - "${dirs[-1]}/artifacts/client_run.json" <<'EOF' || fail "stop: cannot mark ${dirs[-1]}/artifacts/client_run.json"
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
path.write_text(json.dumps(json.loads(path.read_text()) | {"server_stopped": True}, sort_keys=True))
EOF
        (cd / && python3 -m compass.tools.report.prometheus "$OUT") ||
            echo "client: prometheus: compass.tools.report.prometheus exited $?" >&2
        echo "client: no request split or report.html for an MLPerf run: they read aiperf's raw records"
    fi
    for dir in "${dirs[@]}"; do
        (cd / && PYTHONPATH=$site${PYTHONPATH:+:$PYTHONPATH} python3 -m compass.tools.validate.mlperf "$dir") ||
            fail "mlperf: compass.tools.validate.mlperf exited $? on $dir"
    done
    exit 0
fi
# Importing compass_harness also checks the aiperf it would run against.
harness=$(cd / && "$HARNESS_PYTHON" -c 'import compass_harness; print(compass_harness.__file__)') ||
    fail "harness: $HARNESS_PYTHON cannot import compass_harness"
[[ $harness == "$ROOT"/* ]] || fail "harness: compass_harness resolved to $harness"
# Its plugin paces aiperf on a simulated clock: a real server has none, and a
# simulated one waits at time 0 for an unpaced aiperf. PYTHONPATH imports
# compass_harness without installing the plugin.
plugins=$(cd / && "$HARNESS_PYTHON" -c 'from importlib.metadata import entry_points as e
print(*(p.value for p in e(group="aiperf.plugins")))') ||
    fail "harness: $HARNESS_PYTHON cannot list aiperf's plugins"
if [[ -n $run_file ]]; then
    [[ $plugins == *compass_harness* ]] || fail "harness: the server is simulated, and $HARNESS_PYTHON has no compass-harness installed"
    export ATOM_COMPASS_RUN=$run_file
    # deploy.sh's prefill instance: behind a router that is no LP, the traffic
    # LP posts each cancel there (compass_harness/traffic_lp.py). Its
    # server.json is in OUT when OUT is deploy.sh's, or else beside the run
    # file, which deploy.sh writes in its OUT, for an OUT given a copy of the
    # deployment's server.json alone: a cancel posted to the router is answered
    # 400 and never reaches frontend-P, which then waits for it for ever.
    for prefill in "$OUT/prefill/server.json" "$(dirname -- "$run_file")/prefill/server.json"; do
        [[ -s $prefill ]] || continue
        COMPASS_HARNESS_PREFILL_URL=$(python3 -c 'import json, sys
print(json.load(open(sys.argv[1]))["url"])' "$prefill") ||
            fail "server: $prefill names no url"
        export COMPASS_HARNESS_PREFILL_URL
        break
    done
    aiperf=(-m aiperf)
else
    [[ $plugins != *compass_harness* ]] || fail "harness: the server is real, and $HARNESS_PYTHON has compass-harness installed"
    aiperf=(-c "$COMPASS_REAL_AIPERF" "$ROOT/compass_harness/compass_harness/session_ids.py")
fi

mkdir "$OUT/client" 2>/dev/null || fail "out: $OUT/client exists; one client run per server --out"
mkdir "$OUT/client/traces"
awk -v d="$OUT/client/traces" -v first="$first" -v last="$last" '
    NR > first {f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}
    NR > last {exit}' "$TRACES" || fail "traces: cannot read $TRACES"
n=$(find "$OUT/client/traces" -type f | wc -l)
((n == last - first + 1)) || fail "traces: $TRACES holds $n of traces $first to $last"
read -rd '' -a extra <<<"${AIPERF_EXTRA_ARGS-}" || :
# A tokenizer that runs its repository's code, as Kimi's does, loads only under
# aiperf's --tokenizer-trust-remote-code, which --recipe always passes: --agentx
# passes it for a MODEL whose tokenizer_config.json's auto_map names an
# AutoTokenizer, unless AIPERF_EXTRA_ARGS does. Base mode sends what
# cctraces_sim.sh sends.
trust=()
if ((agentx && !recipe)) && [[ " ${extra[*]} " != *" --tokenizer-trust-remote-code "* ]] &&
    python3 -c 'import json, sys
sys.exit("AutoTokenizer" not in (json.load(open(sys.argv[1])).get("auto_map") or {}))' \
        "$MODEL/tokenizer_config.json" 2>/dev/null; then
    trust=(--tokenizer-trust-remote-code)
fi
[[ " ${extra[*]} " =~ \ --random-seed[\ =] ]] && seed=() || seed=(--random-seed "${random_seed:-20260707}")
# aiperf's scrape of the server's /metrics changes what aiperf writes, not what
# it sends. Base mode and --recipe turn it off in the hashed arguments, as their
# graded runs recorded them; --agentx leaves it out of them, as the export
# level, so a real and a simulated run hash alike: on against a real server, as
# InferenceX's agentx client runs it, off against a simulated one, whose
# compass-harness refuses it.
hashed_scrape=(--no-server-metrics) scrape=()
if ((agentx && !recipe)); then
    hashed_scrape=()
    [[ -z $run_file ]] || scrape=(--no-server-metrics)
fi
# What aiperf sends: all but paths, the URL, the export level and the scrape
# --agentx sets, as cctraces_sim.sh hashes them into its run.json's workload.
args=(--endpoint-type chat --custom-dataset-type weka_trace
    --concurrency "$c" --benchmark-duration "$duration"
    "${seed[@]}" --scenario inferencex-agentx-mvp --unsafe-override
    --streaming --use-server-token-count --extra-inputs ignore_eos:true
    "${hashed_scrape[@]}" --no-gpu-telemetry --ui none "${agentx_args[@]}" "${trust[@]}" "${extra[@]}")

# Each request carries one session header: the Dynamo one where the arm sets it,
# as ATOM's DP submissions do; else, with --agentx, X-Session-Affinity, aiperf's
# default, which InferenceX's ATOM recipes keep; else X-Session-ID, as the
# nightly's agentic cell and the --recipe runs sent it. workload.json names the
# first two. The raw records leave out each request's payload, its prompt, and
# are compressed once the export is written. aiperf runs as a job, so that any
# exit of this script, a SIGTERM's included, stops it. Its graceful stop is
# SIGINT, which a client.sh started as a shell's background job inherits ignored
# and would pass on ignored, so aiperf starts with SIGINT at its default. Its
# tokenizer is MODEL's directory, read with no network; offline, aiperf looks
# the name up in the Hugging Face cache alone and refuses a directory, so it
# runs with the offline switches unset.
header=$(compass_dynamo_header) affinity=false session=false
if [[ -z $header ]] && ((agentx && !recipe)); then
    header=X-Session-Affinity affinity=true
elif [[ -z $header ]]; then
    session=true
fi
default_int='import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])'
trap 'set +e; kill -TERM $(jobs -p) 2>/dev/null; wait' EXIT
(cd "$OUT/client" && unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE &&
    AIPERF_DATASET_MMAP_BASE_PATH=$OUT/client AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=$session \
    AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID=$affinity \
    AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true exec python3 -c "$default_int" "$HARNESS_PYTHON" "${aiperf[@]}" \
    profile --url "${url#http://}" --model "$model_name" --tokenizer "$MODEL" \
    --input-file "$OUT/client/traces" --artifact-dir "$OUT/artifacts" "${scrape[@]}" \
    --export-level raw "${args[@]}") \
    >"$OUT/client/aiperf.log" 2>&1 &
aiperf=$!
# A failure from here on stops a --stop server first: a caller waiting on the
# command that started it, as a driver does, would otherwise wait for ever.
stop_and_fail() {
    ((stop)) && (stop_server)
    fail "$1"
}
warn() { echo "client: $1" >&2; }
# The export, stating a simulated server's clock axes and naming each earlier
# client run --after gave by its path from OUT; a failure goes to $1.
write_export() {
    (cd / && python3 -m compass.tools.parity.client_run "$OUT/artifacts") ||
        { "$1" "export: compass.tools.parity.client_run exited $? on $OUT/artifacts"; return 1; }
    # compass-harness stamps the records (compass_harness/timesource.py), and
    # each LP its series at its own clock's seconds (compass/engines/atom/run/
    # metrics.py).
    if [[ -n $run_file ]]; then
        (cd / && python3 - "$OUT/artifacts/client_run.json") <<'EOF' || { "$1" "export: cannot state the clock axes in $OUT/artifacts/client_run.json"; return 1; }
import json, sys
from pathlib import Path

from compass.core.carriers import EPOCH_NS

path = Path(sys.argv[1])
axes = {"records_epoch_ns": EPOCH_NS, "series_origin_s": 0}
path.write_text(json.dumps(json.loads(path.read_text()) | axes, sort_keys=True))
EOF
    fi
    ((${#after[@]})) || return 0
    python3 - "$OUT" "${after[@]}" <<'EOF' || { "$1" "export: cannot name the earlier client runs in $OUT/artifacts/client_run.json"; return 1; }
import json, os, sys
from pathlib import Path

out, *after = sys.argv[1:]
path = Path(out, "artifacts/client_run.json")
named = {"after": [os.path.relpath(a, out) for a in after]}
path.write_text(json.dumps(json.loads(path.read_text()) | named, sort_keys=True))
EOF
}
ended() {
    local stat deadline=$((SECONDS + ${WAIT_S:-600}))
    trap - TERM
    set +e
    kill -INT "$aiperf" 2>/dev/null
    # Until it has exited; a zombie has.
    while stat=$(cat "/proc/$aiperf/stat" 2>/dev/null) && [[ ${stat##*\) } != Z* ]]; do
        ((SECONDS < deadline)) || { kill -KILL "$aiperf"; break; }
        sleep 1
    done
    # An aiperf that wrote no artifacts leaves nothing to export.
    [[ ! -d $OUT/artifacts ]] || write_export warn
    kill -TERM $$
}
trap ended TERM
# The coverage check wants a first token or a request's end in the duration's
# last 5%. A request in flight across that window, which aiperf cancels at the
# cutoff and records nothing of, fails it with the export whole; and every run
# here is already no valid submission of the scenario (--unsafe-override).
wait $aiperf || {
    rc=$? log=$OUT/client/aiperf.log
    errors=$(sed -n '/AIPerf System Exit Errors/,/╰/s/^│    Error: \([^ ]*\).*/\1/p' "$log" | sort -u)
    ((rc == 1)) && [[ $errors == ProfileMetricCoverageError ]] || stop_and_fail "aiperf: exited $rc; see $log"
    echo "client: aiperf failed its coverage check alone: $(grep -om1 'Profiling metric coverage below .* duration' "$log")"
}
trap - TERM
write_export stop_and_fail
if [[ -n $run_file && -n ${COMPASS_HARNESS_SEND_ORDER-}${COMPASS_HARNESS_SEND_ORDER_SEED-} ]]; then
    python3 - "$OUT/artifacts/client_run.json" <<'EOF' || stop_and_fail "export: cannot name the send order in $OUT/artifacts/client_run.json"
import json, os, sys
from pathlib import Path

path = Path(sys.argv[1])
named = {"send_order": "COMPASS_HARNESS_SEND_ORDER", "send_order_seed": "COMPASS_HARNESS_SEND_ORDER_SEED"}
order = {name: os.environ[env] for name, env in named.items() if os.environ.get(env)}
path.write_text(json.dumps(json.loads(path.read_text()) | order, sort_keys=True))
EOF
fi
gzip "$OUT/artifacts/profile_export_raw.jsonl" || stop_and_fail "export: cannot compress $OUT/artifacts/profile_export_raw.jsonl"
python3 - "$OUT" "$TRACES" "$header" "${args[@]}" <<'EOF' || stop_and_fail "workload: cannot write $OUT/artifacts/workload.json"
import hashlib, json, sys
from pathlib import Path

out, traces, header, *args = sys.argv[1:]
sha256 = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
export = json.loads(Path(out, "artifacts/profile_export_aiperf.json").read_text())
given = sorted(Path(out, "client/traces").iterdir())
workload = {"dataset_sha256": sha256(traces), "traces_sha256": [*map(sha256, given)]}
workload |= {"aiperf_args": args, "benchmark_id": export["benchmark_id"]}
workload |= {"session_header": header} if header else {}
Path(out, "artifacts/workload.json").write_text(json.dumps(workload))
EOF

((stop)) || exit 0
stop_server
# No later client run reached the server: whole grading takes the steps after
# this one's own, of requests aiperf cancelled at its cutoff and recorded nothing of.
python3 - "$OUT/artifacts/client_run.json" <<'EOF' || fail "stop: cannot mark $OUT/artifacts/client_run.json"
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
export = json.loads(path.read_text()) | {"server_stopped": True}
path.write_text(json.dumps(export, sort_keys=True))
EOF
[[ -d $OUT/prefill ]] && exit 0
(cd / && python3 -m compass.engines.atom.report.split "$OUT") ||
    fail "split: compass.engines.atom.report.split exited $?"
(cd / && python3 -m compass.tools.report.prometheus "$OUT") ||
    echo "client: prometheus: compass.tools.report.prometheus exited $?" >&2
(cd / && python3 -m compass.tools.report.html "$OUT") ||
    fail "report: compass.tools.report.html exited $?"
