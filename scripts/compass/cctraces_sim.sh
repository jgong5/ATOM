#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# One cell of cc-traces through agentx-harness on a simulated TP1 or 1P1D run:
# ATOM with --compass-run, driven by `aiperf profile` with the AgentX
# scenario and compass-harness, until the scenario's duration has passed on the
# simulated clock. With REAL=1, the same cell on a real TP1 server: ATOM on the
# GPU, aiperf as shipped, the duration on the wall clock.
#
# Usage: cctraces_sim.sh RUN_FILE OUT_DIR
#   RUN_FILE        a run file; its out_dir and clock_endpoint are replaced,
#                   and its client_runs set to 1
#   MODEL           model directory: config.json and the tokenizer (required;
#                   with REAL=1, the weights too), whose tokenizer aiperf reads
#                   with HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE unset
#   TRACES          a cc-traces traces.jsonl (required)
#   HARNESS_PYTHON  the Python that has agentx-harness and compass-harness
#                   installed; with REAL=1, agentx-harness without
#                   compass-harness (required)
#   REAL            1 for a real cell (default 0)
#   RECORD          0 turns the step record off (default 1)
#   FIRST_SESSION   skip the first FIRST_SESSION traces (default 0); each
#                   trace aiperf is given is a file named by its session,
#                   its line in TRACES counted from 0
#   SESSIONS        replay SESSIONS traces (default 2)
#   CONCURRENCY     aiperf --concurrency (default 1)
#   DURATION_S      aiperf --benchmark-duration, seconds on the cell's clock
#                   (default 1800)
#   SEED            aiperf --random-seed (default 20260707)
#   SERVER_ARGS     more API server flags (default: --enforce-eager
#                   --max-model-len 262144)
#   AIPERF_EXTRA_ARGS  more aiperf arguments, appended after the scenario's
#                   own, on both a simulated and a real cell (default none);
#                   e.g. `--trajectory-start-min-ratio 0
#                   --trajectory-start-max-ratio 0` to start every trajectory
#                   at its first turn, with no warmup
#   DECODE_EXEC, ATOMESH, PREFILL_ARGS, DECODE_ARGS, PREFILL_ENV, DECODE_ENV
#                   as pd_sim.sh takes them, for a 1P1D cell
#   WAIT_S          seconds the deployment has to start, and to leave once
#                   aiperf has; seconds aiperf has to finish once the
#                   deployment has left (default 600)
#   HTTP_INTAKE     a file: a TP1 cell's server runs under http_intake.py,
#                   which stamps each request its event loop takes in there
#   STORE           with REAL=1, an artifact store: the server's start merges
#                   its JIT cache library for this stack into the container's
#                   caches, and its stop writes back what the server finished
#                   compiling (compass/cost/node.py, `library`); unset, no
#                   library is touched
#
# A run file with `router_s` makes the cell 1P1D: the deployment is pd_sim.sh's,
# and aiperf drives its atomesh router.
#
# It runs its own tree, as the gates do, compass-harness included. OUT_DIR gets
# run.json (RUN_FILE plus a `workload` entry hashing the traces, the dataset
# and the aiperf arguments, and for a TP1 cell `argv`, its server's ATOM
# arguments after `--`, which grading builds the step roofline from), the
# server and aiperf logs, aiperf's artifacts at
# --export-level raw, its raw records with no payload and gzipped
# (profile_export_raw.jsonl.gz), the client run's export in artifacts/client_run.json
# (compass/tools/parity/client_run.py), and the step table and run summary.
# The last line is the cell's result, with the KV transfer count and mean
# simulated seconds for a 1P1D cell. It exits non-zero when aiperf or the
# deployment did, when aiperf's benchmark id is not the one recorded, when the
# export refuses, or when aiperf outlives the deployment by WAIT_S.
#
# A TP1 cell also writes its step record to steps/. A real cell writes no step
# table or summary; it saves rocm-smi's process listing before and after it in
# gpu_before.txt and gpu_after.txt, and its result names the processes on its
# GPUs (HIP_VISIBLE_DEVICES, default 0, as rocm-smi indexes them), with their
# VRAM bytes; its run.json names in `aiter_jit_builds` each JIT module or kernel
# built, or begun, while its server served, times each compile in
# `jit_compiles`, and states in `clock_ns` its host's wall clock and monotonic
# nanoseconds read together when its server first answered, which place the
# compiles among its steps: the fits and `validate.cost` cut the steps they
# overlap, and grading refuses the run (compass/pricing/step/step_labels.py).
# It keeps Triton's autotune results in TRITON_CACHE_DIR, the caller's or the
# directory Triton resolves (~/.triton/cache by default), as `compass record`
# does, and its run.json's `env` states both variables, so a kernel tuned by a
# record or real run of that directory loads its choice in the next instead of
# tuning inside it. Unset, Inductor would set its own directory mid-run.
set -euo pipefail
. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"

ROOT=$(compass_tree_root) || exit $?
compass_env "$ROOT"
export PYTHONPATH=$ROOT:$ROOT/compass_harness
compass_require_tree "$ROOT" || exit $?
RUN_FILE=$(realpath "${1:?usage: cctraces_sim.sh RUN_FILE OUT_DIR}")
OUT=${2:?usage: cctraces_sim.sh RUN_FILE OUT_DIR}
MODEL=${MODEL:?MODEL names the model directory}
TRACES=${TRACES:?TRACES names a cc-traces traces.jsonl}
HARNESS_PYTHON=${HARNESS_PYTHON:?HARNESS_PYTHON names the Python with agentx-harness}
SESSIONS=${SESSIONS:-2}
REAL=${REAL:-0}
if ((REAL)); then
    TRITON_CACHE_DIR=$(python3 -c 'from triton import knobs; print(knobs.cache.dir)')
    export TRITON_CACHE_AUTOTUNING=1 TRITON_CACHE_DIR
fi
SERVER_ARGS=${SERVER_ARGS:---enforce-eager --max-model-len 262144}
AIPERF_EXTRA_ARGS=${AIPERF_EXTRA_ARGS:-}
WAIT_S=${WAIT_S:-600}
# compass-harness pins aiperf's benchmark id: uuid4 is UUID(int=0).
BENCHMARK_ID=000000000000

mkdir -p "$OUT/traces"
OUT=$(realpath "$OUT")
# Importing compass_harness also checks the aiperf it would run against.
harness=$(cd / && "$HARNESS_PYTHON" -c 'import compass_harness; print(compass_harness.__file__)')
[[ $harness == "$ROOT"/* ]] || { echo "cctraces_sim: compass_harness resolved to $harness" >&2; exit 92; }
if ((REAL)); then
    # Its plugin paces aiperf on a simulated clock, which a real cell has not got.
    plugins=$(cd / && "$HARNESS_PYTHON" -c 'from importlib.metadata import entry_points as e
print(*(p.value for p in e(group="aiperf.plugins")))')
    [[ $plugins != *compass_harness* ]] || { echo "cctraces_sim: REAL=1 and $HARNESS_PYTHON has compass-harness installed" >&2; exit 92; }
fi

awk -v d="$OUT/traces" -v first="${FIRST_SESSION:-0}" -v n="$SESSIONS" '
    NR > first {f = sprintf("%s/%05d.json", d, NR - 1); print > f; close(f)}
    NR >= first + n {exit}' "$TRACES"

# Everything but paths, the URL and the export level, which changes what aiperf
# writes and not what it sends, so it can be hashed into the run record.
args=(--endpoint-type chat --custom-dataset-type weka_trace
    --concurrency "${CONCURRENCY:-1}" --benchmark-duration "${DURATION_S:-1800}"
    --random-seed "${SEED:-20260707}" --scenario inferencex-agentx-mvp --unsafe-override
    --streaming --use-server-token-count --extra-inputs ignore_eos:true
    --no-server-metrics --no-gpu-telemetry --ui none)
# shellcheck disable=SC2206 # AIPERF_EXTRA_ARGS is a word list
args+=($AIPERF_EXTRA_ARGS)
# Where the arm sets aiperf's Dynamo session header, aiperf sends it in place
# of X-Session-ID, as client.sh's does, and the workload names it.
DYNAMO=$(compass_dynamo_header)
# atomesh keys a session on this header too, and no graded cell sent it.
export AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID=false
[[ -z $DYNAMO ]] || export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=false

read -r MODE CLOCK_PORT PORT DECODE_PORT ROUTER_PORT KV_WRITE_REQ_PORT PROMETHEUS_PORT < <(
MODEL=$MODEL SERVER_ARGS=$SERVER_ARGS REAL=$REAL DYNAMO=$DYNAMO python3 - $$ "$RUN_FILE" "$OUT" "$TRACES" "$BENCHMARK_ID" "${args[@]}" <<'EOF'
import hashlib, json, os, select, socket, sys
from pathlib import Path

script, run_file, out, traces, benchmark_id, *args = sys.argv[1:]
out = Path(out)
run = json.loads(Path(run_file).read_text())
dp = run.get("data_parallel_size", 1)
# One write-request port per prefill rank and decode rank pair, as pd_sim.sh binds.
n = run.get("prefill_data_parallel_size", dp) * run.get("decode_data_parallel_size", dp)
# Held together, so no two are the same port, and until this script exits, as
# compass_held_port holds its port, so no other process binds one first.
socks = [socket.socket() for _ in range(6)]
for s in socks:
    s.bind(("", 0))
ports = [s.getsockname()[1] for s in socks]
# The write requests take n ports from KV_WRITE_REQ_PORT, the fifth: hold the
# rest of its block too, re-picking it, the others still held, until they bind.
block = []
while len(block) < n - 1:
    block.append(socket.socket())
    try:
        block[-1].bind(("", ports[4] + len(block)))
    except (OSError, OverflowError):
        while block:
            block.pop().close()
        socks.append(socket.socket())
        socks[-1].bind(("", 0))
        ports[4] = socks[-1].getsockname()[1]
for s in socks + block:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


run["out_dir"] = str(out)
run["clock_endpoint"] = f"tcp://127.0.0.1:{ports[0]}"
# The cell is one client run, and its end the run's finish: a run file that
# declares more, or none (null, as `compass run` keeps one), leaves the server
# up after aiperf.
run["client_runs"] = 1
if "router_s" not in run:
    run["argv"] = ["--", "--model", os.environ["MODEL"], *os.environ["SERVER_ARGS"].split()]
run["workload"] = {
    "dataset_sha256": sha256(traces),
    "traces_sha256": [sha256(p) for p in sorted((out / "traces").iterdir())],
    "aiperf_args": args,
    "benchmark_id": benchmark_id,
} | ({"session_header": os.environ["DYNAMO"]} if os.environ["DYNAMO"] else {})
if int(os.environ["REAL"]):
    run["env"] = {k: os.environ[k] for k in ("TRITON_CACHE_AUTOTUNING", "TRITON_CACHE_DIR")}
(out / "run.json").write_text(json.dumps(run))
print("1p1d" if "router_s" in run else "tp1", *ports)
sys.stdout.close()
select.select([os.pidfd_open(int(script))], [], [])
EOF
)

trap 'kill -- $(jobs -p) ${server:+-$server} ${client:+-$client} 2>/dev/null || true' EXIT
gpu=${HIP_VISIBLE_DEVICES:-0}
gpu_processes() { rocm-smi --showpids --showpidgpus >"$OUT/gpu_$1.txt"; }
if ((REAL)); then
    [[ $MODE == tp1 ]] || { echo "cctraces_sim: a real cell is TP1, and the run file is 1P1D" >&2; exit 2; }
    gpu=$(compass_gpus smi "$gpu")
    gpu_processes before
    jit_since=$(date +%s%N)
    [[ -z ${STORE:-} ]] || python3 -m compass.tools.drive.jit_cache restore "$STORE" "$gpu"
fi
if [[ $MODE == 1p1d ]]; then
    # pd_sim.sh takes the authority's port from its own variable; the run file
    # names the same one for the traffic LP.
    # Each side's DP master port is held too, or a second run on this host
    # network finds pd_sim.sh's default taken.
    PREFILL_DP_PORT=$(compass_held_port) DECODE_DP_PORT=$(compass_held_port)
    export MODEL SERVER_ARGS WAIT_S CLOCK_PORT DECODE_PORT ROUTER_PORT KV_WRITE_REQ_PORT PROMETHEUS_PORT \
        PREFILL_DP_PORT DECODE_DP_PORT
    # An agentic cell, as the real one is launched: under DP attention its
    # router is the --dp-aware router LP, which draws from the cell's seed, and
    # its dp_sticky keys off X-Session-ID, which the real cell's aiperf sends.
    export BENCHMARK_KIND=aiperf_agentic SEED=${SEED:-20260707}
    [[ -z $DYNAMO && " $SERVER_ARGS ${PREFILL_ARGS:-} ${DECODE_ARGS:-} " == *" --enable-dp-attention "* ]] && export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true
    PREFILL_PORT=$PORT bash "$ROOT/scripts/compass/pd_sim.sh" "$OUT/run.json" >"$OUT/pd_sim.log" 2>&1 &
    ready=("pd_sim: ready" "$OUT/pd_sim.log")
    # Behind a router that is no LP, the traffic LP posts each cancel to the
    # prefill server (compass_harness/traffic_lp.py).
    export COMPASS_HARNESS_PREFILL_URL=http://127.0.0.1:$PORT
    PORT=$ROUTER_PORT
else
    compass=(--compass-run "$OUT/run.json")
    ((REAL)) && compass=()
    on_arch=$( ((REAL)) || compass_on_arch "$OUT/run.json")
    record=$OUT/steps
    ((${RECORD:-1})) || record=
    main=(-m atom.entrypoints.openai.api_server)
    [[ -z ${HTTP_INTAKE:-} ]] || main=("$ROOT/scripts/compass/http_intake.py" serve "$HTTP_INTAKE")
    # on_arch runs a module: the probe as one, from its directory.
    [[ -z ${HTTP_INTAKE:-} || -z $on_arch ]] || main=(-m http_intake serve "$HTTP_INTAKE") PYTHONPATH+=:$ROOT/scripts/compass
    # The keep-alive timeout as in pd_sim.sh, aiperf's pool in the router's place.
    # Its own process group, so a real server's workers stop with it. A held
    # DP master port, as `compass record` gives one: the port keys ATOM's
    # compiled-graph cache, and the first start that loads it autotunes again.
    # No later start loads it, so the server's stop removes it, as there. Its
    # record keeps a real step's line until the exit, as `compass record`'s
    # does, whatever the caller exports (parity.WRITE_THROUGH).
    # shellcheck disable=SC2086 # SERVER_ARGS and on_arch are word lists
    ATOM_DP_MASTER_PORT=$(compass_held_port) ATOM_COMPASS_PARITY_RECORD=$record \
        ATOM_COMPASS_PARITY_WRITE_THROUGH=0 setsid python3 $on_arch "${main[@]}" \
        --model "$MODEL" --host 127.0.0.1 --server-port "$PORT" --timeout-keep-alive 1000000 \
        $SERVER_ARGS "${compass[@]}" >"$OUT/server.log" 2>&1 &
    # Ready once uvicorn listens; the frontend answers /health from then on,
    # before the traffic LP joins the run too.
    ready=("Uvicorn running" "$OUT/server.log")
fi
server=$!
deadline=$((SECONDS + WAIT_S))
until grep -q "${ready[@]}"; do
    kill -0 $server 2>/dev/null || { echo "cctraces_sim: the deployment exited before it started" >&2; exit 1; }
    ((SECONDS < deadline)) || { echo "cctraces_sim: no deployment after $WAIT_S s" >&2; exit 1; }
    sleep 1
done
# Read together: the compiles counted are those written since the wall clock
# one, and the pair places them on the step record's monotonic clock.
read -r serving_ns serving_monotonic_ns < <(python3 -c 'import time; print(time.time_ns(), time.monotonic_ns())')

rc=0
aiperf=(-m aiperf)
# Without compass-harness, what it fixes is fixed here, so both modes send the
# same requests.
((REAL)) && aiperf=(-c "$COMPASS_REAL_AIPERF" "$ROOT/compass_harness/compass_harness/session_ids.py")
# Its own process group, so stopping it stops its workers too. Its raw records
# leave out each request's payload, its prompt. Its tokenizer is MODEL's
# directory, read with no network; offline, aiperf looks the name up in the
# Hugging Face cache alone and refuses a directory, so it runs with the offline
# switches unset.
(cd "$OUT" && unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE &&
    ATOM_COMPASS_RUN=$OUT/run.json AIPERF_DATASET_MMAP_BASE_PATH=$OUT AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true \
    exec setsid "$HARNESS_PYTHON" "${aiperf[@]}" profile --url "127.0.0.1:$PORT" --model "$MODEL" \
    --tokenizer "$MODEL" --input-file "$OUT/traces" --artifact-dir "$OUT/artifacts" \
    --export-level raw "${args[@]}") >"$OUT/aiperf.log" 2>&1 &
client=$!
# Once the deployment has left, aiperf gets WAIT_S to finish; the trap stops it.
left=
while kill -0 $client 2>/dev/null; do
    kill -0 $server 2>/dev/null || left=${left:-$((SECONDS + WAIT_S))}
    [[ -z $left ]] || ((SECONDS < left)) ||
        { echo "cctraces_sim: aiperf is still up $WAIT_S s after the deployment left" >&2; exit 1; }
    sleep 1
done
wait $client || rc=$?
# The deployment leaves at the finish, once the step table is written. A real
# server serves until it is stopped, so one that has already left failed.
((REAL)) && { kill -TERM -- -$server 2>/dev/null || rc=$((rc ? rc : 1)); }
deadline=$((SECONDS + WAIT_S))
while kill -0 $server 2>/dev/null && ((SECONDS < deadline)); do sleep 1; done
kill -0 $server 2>/dev/null && { echo "cctraces_sim: the deployment is still up $WAIT_S s after aiperf" >&2; exit 1; }
wait $server || rc=$((rc || REAL ? rc : $?))
((REAL)) && { kill -KILL -- -$server 2>/dev/null || true; gpu_processes after; }
[[ $MODE == 1p1d ]] || python3 -c 'import sys; from compass.engines.atom.drive import serve; serve.drop_compiled(sys.argv[1])' "$OUT/server.log"
((REAL)) && { python3 -m compass.tools.drive.aiter_jit "$OUT/run.json" "$serving_ns" "$serving_monotonic_ns" || rc=$((rc ? rc : 1)); }
((REAL)) && [[ -n ${STORE:-} ]] && { python3 -m compass.tools.drive.jit_cache save "$STORE" "$gpu" "$jit_since" || rc=$((rc ? rc : 1)); }
# The raw records keep each response's chunks, so the export names each request
# by its response id; once it is written, they are compressed. A run that
# failed before aiperf wrote any has none.
if [[ -e $OUT/artifacts/profile_export_raw.jsonl ]]; then
    { python3 -m compass.tools.parity.client_run "$OUT/artifacts" &&
        gzip "$OUT/artifacts/profile_export_raw.jsonl"; } || rc=$((rc ? rc : 1))
fi

python3 - "$OUT" "$BENCHMARK_ID" "$rc" "$REAL" "$gpu" <<'EOF'
import json, re, sys
from pathlib import Path

out, benchmark_id, rc = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
export = out / "artifacts/profile_export_aiperf.json"
# aiperf exports nothing from a run that failed before any request completed.
if not export.exists():
    print(f"cctraces_sim: rc={rc}, aiperf wrote no export")
    sys.exit(rc or 1)
export = json.loads(export.read_text())
avg = lambda k: export[k]["avg"]
if export["benchmark_id"] != benchmark_id:
    sys.exit(f"cctraces_sim: benchmark id {export['benchmark_id']}, recorded {benchmark_id}")
if sys.argv[4] == "1":
    def others(when):
        """pid:VRAM bytes of each KFD process on the cell's GPUs."""
        text = (out / f"gpu_{when}.txt").read_text()
        vram = dict(re.findall(r"^(\d+) *\t[^\t]*\t[^\t]*\t(\d+)", text, re.M))
        on = re.findall(r"PID (\d+) is using \d+ DRM device\(s\):\n([\d ]*)", text)
        return ",".join(f"{p}:{vram.get(p, '?')}" for p, d in on if set(sys.argv[5].split(",")) & set(d.split()))

    before, after = others("before"), others("after")
    print(
        f"cctraces_sim: rc={rc} requests={avg('request_count'):.0f} "
        f"errors={len(export['error_summary'])} "
        f"cache_read_pct={avg('overall_usage_prompt_cache_read_pct'):.2f} "
        f"theoretical_hit_pct={avg('theoretical_prefix_cache_hit'):.2f} "
        f"ttft_ms={avg('time_to_first_token'):.2f} itl_ms={avg('inter_token_latency'):.3f} "
        f"request_throughput={avg('request_throughput'):.4f} "
        f"contaminated={bool(before or after)} gpu_before={before} gpu_after={after}"
    )
    sys.exit(rc)
summary = json.loads((out / "summary.json").read_text())
# Prefill logs one line per KV transfer, with the simulated times its write
# request arrived and its write finished.
prefill = out / "prefill.log"
kv = ""
if prefill.exists():
    found = re.findall(r"KV transfer .*, from (\S+) to (\S+) simulated s", prefill.read_text())
    t = [float(end) - float(start) for start, end in found]
    kv = f" kv_transfers={len(t)} kv_transfer_mean_s={sum(t) / len(t) if t else 0:.6g}"
print(
    f"cctraces_sim: rc={rc} requests={avg('request_count'):.0f} "
    f"errors={len(export['error_summary'])} "
    f"simulated_s={summary['cost']['simulated_seconds']:.2f} wall_s={summary['cost']['wall_seconds']:.0f} "
    f"cache_read_pct={avg('overall_usage_prompt_cache_read_pct'):.2f} "
    f"theoretical_hit_pct={avg('theoretical_prefix_cache_hit'):.2f} "
    f"ttft_ms={avg('time_to_first_token'):.2f} itl_ms={avg('inter_token_latency'):.3f} "
    f"request_throughput={avg('request_throughput'):.4f} "
    f"refusals={summary['schedule']['refusals']['count']} "
    f"coverage_report={summary['coverage_report']}"
    + kv
)
sys.exit(rc)
EOF
