#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# A prefill-decode deployment: one or more prefill and one or more decode
# instances, each one `compass run` with its own ATOM arguments that joins the
# clock authority this script starts, or, real, one `compass record`, and the
# Atomesh router between them, beside the first prefill instance.
#
# Usage: deploy.sh OUT run|record <flags> --prefill [<own>] -- <ATOM args> [--prefill ...] --decode [<own>] -- <ATOM args> [--decode ...] --router -- <router args>
#        deploy.sh B export <flags> --prefill ... --decode ... --router -- <router args>
#        deploy.sh OUT run --bundle B [<per-run and what-if flags>] -- --model DIR [<changes>]
#   OUT            the deployment's directory, absent or empty
#   <flags>        run: `compass run`'s run-file flags: the backend, --device,
#                  --ptl, --network across nodes,
#                  --store, ... (compass/engines/atom/drive/runfile.py), and
#                  --acceptance-record, a speculative decode record such as a
#                  real deployment's OUT/decode, whose rates the decode
#                  instance, and a drafting prefill, are given as `compass run`
#                  gives them; record: the `compass record` flags both
#                  instances take, e.g. --gpu
#   <own>          that instance's own `compass record` flags, e.g. --gpu, or
#                  --host, an address the router reaches; --on PREFIX
#                  (below); and --env NAME=VALUE, repeated, a variable that
#                  instance's command alone runs under, such as a prefill's
#                  ATOM_KV_OFFLOAD=mooncake_store and its
#                  ATOM_KV_OFFLOAD_EXTRA_CONFIG, which ATOM folds into the
#                  instance's --kv-transfer-config as the recipe's `multi`
#                  connector (atom/model_engine/arg_utils.py)
#   <ATOM args>    each instance's ATOM arguments; the script adds its
#                  --kv-transfer-config, the simulated connector and the
#                  write-request address, or, real, Mooncake and a handshake
#                  port, each prefill's free here, and refuses one among them.
#                  Every instance of a side takes the same ATOM arguments, the
#                  run file's one engine config of that side
#   --prefill, --decode
#                  repeated, each one more instance of that side, every
#                  --prefill before the first --decode; above one instance of
#                  a side each is named by its index, prefill0/ and prefill1/
#                  in place of prefill/, and, simulated, names it in its
#                  kv_transfer_config as `compass_instance`, so its LPs carry
#                  it (engine-P1), and the router, choosing among them, runs as
#                  LP `router` (the run file's `prefill_instances` and
#                  `decode_instances`)
#   <router args>  `atomesh launch` arguments, as given; the script adds the
#                  router's host and ports, --pd-disaggregation and each
#                  instance's URL; run with --dp-aware runs the router as LP
#                  `router`, refusing an ATOMESH not built from this tree,
#                  and the run file gains `router_in_s`, each hop into it,
#                  at `ipc_s`, borrowed: Atomesh logs no receipt to measure
#                  its own from; with no `router_s` stated, the router's hop
#                  is the floor and `router_in_s` half of it
#                  (`runfile.deployment`). run refuses --prefill and --decode, a worker more to
#                  choose, and --max-concurrent-requests and
#                  --rate-limit-tokens-per-second, a limiter on the wall
#                  clock, and a --backend (or --runtime) other than atom, or
#                  none: atomesh's default is SGLang's, and Compass simulates
#                  ATOM's PD dispatches alone; it sets --request-timeout-secs,
#                  --prepare-queue-timeout-ms, --prepare-timeout-ms and
#                  --prepare-queue-capacity
#                  (`_lib.sh`: COMPASS_SIM_ROUTER_BOUNDS; with
#                  COMPASS_SIM_ROUTER_LOG, a recorded router.log, also that
#                  router's prepare pool: --prepare-workers,
#                  --prepare-max-tokenize-bytes)
#                  and refuses the
#                  caller's (compass_sim_router_refusal, which pd_sim.sh's
#                  ROUTER_ARGS meets too); the caller switches the router's
#                  wall-clock detectors off, as pd_sim.sh does:
#                  --disable-health-check
#                  --disable-circuit-breaker --disable-retries. run refuses
#                  a router LP without --disable-retries: one that retries
#                  resends a request under the seq it was first sent with,
#                  and the frontend refuses it as arrived twice
#   ATOMESH        the router binary (default atomesh)
#   SEED           the router LP's seed (default 20260707, client.sh's)
#   COMPASS_ROUTER_SEED_FROM_ORDER
#                  1: with COMPASS_HARNESS_SEND_ORDER_SEED set, the router
#                  LP's seed is compass.tools.drive.router_seed's draw of SEED
#                  and that seed, so each send order seed also draws the
#                  router's tie-breaks; unset or 0, or with no send order
#                  seed, the router LP's seed is SEED (any other value exits 2)
#   COMPASS_NIC_MODEL, COMPASS_STORE_OWNER_MODEL
#                  run only: 1 turns the term on (compass/engines/atom/kv/fabric.py),
#                  frozen into the run file's `fabric` entry with the
#                  topology file COMPASS_TOPOLOGY names (refused if unset)
#                  and the parameter file COMPASS_FABRIC_PARAMS names (default
#                  networks/pit2-mi355x-fabric-b12.json);
#                  COMPASS_STORE_OWNER_MODEL_FORCE=1 runs the Store term's LP
#                  path even where the topology lets it move nothing (an
#                  identity check on the CAL layout)
#   COMPASS_ROUTER_QUEUE
#                  run only, with a router LP: 1 makes the router a queue
#                  (compass/tools/drive/router_queue.py), frozen into the run
#                  file's `router_queue` entry (COMPASS_ROUTER_QUEUE_PARAMS,
#                  COMPASS_ROUTER_QUEUE_MODE wait|replace)
#   WAIT_S         seconds each instance and the router have to answer, and
#                  the deployment to leave once stopped: real, the prefill
#                  instances to leave, then, from the decode instances' stop,
#                  the rest (default 600)
#   PREFIX_S       seconds --on's prefix has to start the decode's command,
#                  to show its environment, to send it a stop, and to pair
#                  its node's clock (default 60)
#   CLOCK_PAIR_S   seconds between two pairs of a node's clock (below; default
#                  60)
#   CLOCK_PAIR_PREFIX_<node>
#                  a command prefix, split on whitespace, that pairs <node>'s
#                  clock in place of the --on prefix of its instances, such as
#                  `ssh -o BatchMode=yes <host>` where that one carries no
#                  stdin, as a relay may not; it reaches the node as --on's
#                  does, this tree at its path. <node> is the address its
#                  instances' server.json URLs name, each character other
#                  than a letter, a digit or _ an _: 10.19.0.127's is
#                  CLOCK_PAIR_PREFIX_10_19_0_127, fd00::7's
#                  CLOCK_PAIR_PREFIX_fd00__7
#   PREFILL_ENV DECODE_ENV
#                  NAME=VALUE words, split on whitespace, set in that side's
#                  instances only, as pd_sim.sh takes them: each instance's
#                  command (OUT/<name>.sh, below) sets them, so --on carries
#                  them, e.g. `ATOM_KV_OFFLOAD=mooncake_store
#                  ATOM_KV_OFFLOAD_EXTRA_CONFIG=<JSON>` for a prefill side on
#                  the Mooncake Store; a word that is no NAME=VALUE exits 2
#
# OUT gets run_file.json, the deployment's one run file, built from the run
# flags and both sides' ATOM arguments (`runfile.prefill_decode`), whose
# out_dir is OUT and whose clock_endpoint the authority's; authority.log;
# prefill/ and decode/, each instance's `compass run --out`, its step record
# among it, with its command's log beside it; router.log; and, once the router
# answers, server.json as `compass run` writes one: the router's URL, the
# process id of a child of this script, the run file and the clock endpoint.
# Simulated, a --dp-aware router must also have counted every DP rank of the
# instances (compass/tools/drive/router_workers.py), or the script exits 1,
# naming its count, before server.json.
# The authority writes the step table, the run summaries and the hand-ins in
# OUT. A client drives the deployment through server.json as it drives one
# server (client.sh); no client starts here. It serves until SIGTERM or SIGINT,
# then stops the instances, the router and the authority, writes OUT/run.json,
# the command line, the KV link, whether the decode ran on another node
# (`across_nodes`), the run file, each what-if key it sets with its value
# (`what_if`, `run.what_if`) and the router's command, and,
# once a client's export is complete (OUT/artifacts/client_run.json), each
# request's split, OUT/request_split.json (compass/engines/atom/report/split.py), CI's
# Prometheus report of a simulated run's series, OUT/prometheus.html, or why
# there is none, OUT/prometheus.txt (compass/tools/report/prometheus.py), which
# fails no stop, then the run's report, OUT/report.html
# (compass/tools/report/html.py), and exits 0, or 1 when something left on its
# own, a router LP as the traffic closes aside, failed to stop, or the split or
# the run's report failed. Exits 2 on bad arguments.
#
# Real, there is no run file or authority: each instance is one `compass
# record --out`, which checks its node's GPUs before and after. Router args
# carrying --atom-grpc-session make it a record over atomesh's gRPC Session:
# each instance also serves ATOM's gRPC service (`compass record --grpc-port`,
# added unless its flags name one) and writes its steps/grpc.stamps; the router
# is given each instance's server.json `grpc_url` as its --prefill or
# --decode, and an instance naming none exits 1 before the router starts,
# naming it. The router writes its stamps (atom/mesh/src/compass_stamps.rs) to
# ATOM_COMPASS_ROUTER_STAMPS, a file in a new directory on this node's disk
# (`mktemp -d`, under TMPDIR), with ATOM_COMPASS_ROUTER_STAMPS_ENT_EVERY as
# this script's environment sets it, else 32: one request's decode entries in
# 32, which unsampled run to gigabytes an hour. Once the router has left, they
# are copied to OUT/router.stamps. The router runs where this script does: run
# it on the decode's node, the prefill instances --on theirs, for a recipe that
# places the router beside the decode.
# --on PREFIX, a command prefix, one word split on whitespace, such as `ssh
# <host>` or `srun -w <host> ...`, starts the decode instance on another node,
# and the KV link is then inter_node, else intra_node. --kv-over-network, among
# <flags>, keeps both instances on this node but makes the KV link inter_node
# too: Mooncake moves the KV through the NICs (RDMA) or over TCP, never over the
# GPUs' intra-node links, so an 8-GPU node holding both instances (an MI355X's,
# 1P1D at DPA4 a side) prices its KV on --network's link, as a measured or
# assumed network file states it. run.json names where the decode ran,
# `across_nodes`, apart from `kv_link`. KV_EXTRA, a JSON object, is merged into
# each real instance's Mooncake kv config, such as '{"protocol": "tcp"}' on a
# node with no RDMA HCA; a simulated instance's connector takes none.
# PREFILL_KV_EXTRA and DECODE_KV_EXTRA, JSON objects, are merged into that
# side's kv config after KV_EXTRA, such as a decode's `pd_admission` (the M3.1
# 1P1D recipe's) or a prefill's chunked-transfer settings, which a real
# instance takes whole; a simulated one takes `SIM_KV_KEYS` among them, the
# settings its connector honours as Mooncake's does (`pd_admission`, and the
# chunked transfer's), and the script names on stderr each key it leaves out.
# A prefill's `enable_chunked_transfer` true makes a simulated run's KV
# transfer chunked: the run file's `kv_chunked`, its ids inline unless
# --ids-by-ref (which the run refuses), and each instance's write-done notice
# address (`compass_kv_write_done`), from a port block of its own. A --network
# file whose KV link states a stage's serving (`serve_*`, opt-in) makes each
# stage of a pipelined prefill serve its own writes: the run file's
# `kv_serve`, a write-request and a write-done port a stage, the write-done
# notice address (`compass_kv_write_done`) from a port block of its own. A
# prefill that answers early, as ATOM reads ATOM_PD_EARLY_HANDOFF (on unless
# 0) in this script's environment, then PREFILL_ENV, then the instance's own
# --env, with no chunked transfer, makes it the run file's
# `kv_early_handoff`, with those notice addresses; every prefill instance
# answers early or none does (runfile.answers_early).
# Each instance runs its
# command, OUT/<name>.sh, which first writes its process id to OUT/<name>.pid;
# one given --on as `PREFIX bash OUT/<name>.sh`, stopped as `PREFIX kill -TERM
# <pid>`, and after a failed start or prefix waited for by `PREFIX tail --pid=<pid>`, a
# second command under the first, so srun inside an allocation takes
# --overlap. Each process of the deployment, a prefix too, leads a session of its
# own: a signal to the script's process group reaches the script alone, which stops them.
# --on on any instance makes the KV link inter_node, and, unless
# --ids-by-ref, hands prompt ids from prefill to decode inline, not through a
# file on this host (runfile.prefill_decode). Each node
# other than this one that an --on prefix starts an instance on, named by the
# address that instance's server.json URL gives (none for a loopback or
# unspecified one, which the split takes as this node), has its CLOCK_MONOTONIC
# paired with this one's over that prefix, or CLOCK_PAIR_PREFIX_<node>'s
# (compass/tools/drive/clock_pair.py):
# as the router answers and every CLOCK_PAIR_S while the deployment serves and
# stops, apart from it, and once it has stopped, each pair a line of
# OUT/clock_pairs.jsonl, by which the split joins that node's instances to the
# client's clock. A pair that fails, the prefix closing or not answering in
# PREFIX_S, writes no line, why on stderr, and fails nothing. run.json's
# `instances` names each instance, its side and index and, real, its Mooncake
# handshake port, by which the split tells a decode's transfers apart by the
# prefill instance they came from (compass/engines/atom/report/split.py). A shell may
# parse those words again, so OUT, this tree and the caller's directory must be
# paths `printf %q` leaves as they are. That node sees them at their paths, and,
# simulated, this node's 127.0.0.1. Simulated, where the host entries' hops
# differ, each instance picks its entry under the variables its command starts
# in: those its --on prefix starts it in, which `PREFIX env -0` shows, one more
# command under it, else this script's, then its side's (PREFILL_ENV,
# DECODE_ENV), then its own (--env). A side's instances whose picks state other
# hops or ingress exit 1 before any process starts, naming both: the run file
# holds one of each a side (`runfile._picked`).
#
# export writes into B, absent or empty, the bundle that carries the run's
# deployment to a machine with no GPU (compass/engines/atom/drive/bundle.py): it starts
# nothing, resolves each instance as `compass run --check prefill|decode`
# resolves its side, under its own variables too, and refuses what the run
# lacks, --on, whose uses are --kv-over-network and a side's variables, and a
# run switch set. run --bundle B checks B, refusing --prefill, --decode,
# --router and any other run flag but the per-run and what-if ones beside it,
# then runs the deployment B holds as run, its files from B, the model
# directory DIR, under the variables B records, and <changes>: ATOM arguments,
# both sides', then --prefill --, --decode -- or --router -- and that side's or
# the router's, a change that moves a key refused naming it.
# `compass run --bundle B --check -- --model DIR` checks B and stops.
set -euo pipefail
. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"

USAGE="usage: deploy.sh OUT run|record|export <flags> --prefill [<own>] -- <ATOM args> [--prefill ...] --decode [<own>] -- <ATOM args> [--decode ...] --router -- <router args>, or deploy.sh OUT run --bundle B [<per-run and what-if flags>] -- --model DIR [<changes>]"
bad() { echo "deploy: $1; $USAGE" >&2; exit 2; }
fail() { echo "deploy: $1" >&2; exit 1; }
push() { local -n into=$1; into+=("$2"); } # ARRAY WORD
quoted() { local -n words=$1; printf '%q ' "${words[@]}"; } # ARRAY: its words, one string
ROOT=$(compass_tree_root) || exit $?
ARGV=("$0" "$@")
(($# >= 2)) && [[ $1 != -* ]] || bad "no OUT"
[[ $2 == run || $2 == record || $2 == export ]] || bad "the command after OUT is run or record, or export to write a bundle"
OUT=$1 cmd=$2 state=flags seen= head=0 KV_OVER_NETWORK=0
shift 2
BUNDLE=(python3 -c 'import sys; from compass.engines.atom.drive.bundle import deploy; deploy(sys.argv[1:])')
# run --bundle B: the bundle's check, which then runs this script with the words
# and variables it replays in place of its own.
if [[ $cmd == run ]]; then
    for word; do
        case $word in
        --bundle | --bundle=*) compass_env "$ROOT" && exec "${BUNDLE[@]}" replay "$OUT" "$@" ;;
        -- | --prefill | --decode | --router) break ;;
        esac
    done
fi
# Instance i: its side, sides[i], prefill or decode; its ATOM arguments atom_i,
# its own flags own_i and its --on prefix on_i.
flags=() router=() sides=()
while (($#)); do
    # An instance's own flags run from its marker to its --; the router has none.
    if [[ $state != router && ($1 == --prefill || $1 == --decode || $1 == --router && ${2-} == --) ]]; then
        state=${1#--} head=1
        [[ $seen == *" $state" ]] || seen+=" $state"
        if [[ $state != router ]]; then
            i=${#sides[@]}
            sides+=("$state")
            declare -ga "atom_$i=()" "own_$i=()" "on_$i=()" "env_$i=()"
        fi
    elif ((head)) && [[ $1 == -- ]]; then
        head=0
    elif [[ $state$head$1 == prefill1--on || $state$head$1 == decode1--on ]]; then
        [[ ${2-} == [!-]* ]] || bad "--on takes a command prefix, a command and its words"
        read -ra "on_$i" <<<"$2"
        shift
    elif [[ $state$head$1 == prefill1--env || $state$head$1 == decode1--env ]]; then
        [[ ${2-} =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || bad "--env takes NAME=VALUE"
        push "env_$i" "$2"
        shift
    else
        case $state$head in
        flags0) [[ $1 == --kv-over-network ]] && KV_OVER_NETWORK=1 || flags+=("$1") ;;
        prefill0 | decode0) push "atom_$i" "$1" ;;
        prefill1 | decode1) push "own_$i" "$1" ;;
        router0) router+=("$1") ;;
        esac
    fi
    shift
done
[[ $seen == " prefill decode router" ]] || bad "--prefill -- (once or more), --decode -- (once or more) and --router -- come once each, in that order"
NP=0 ND=0 names=() index=() any_on=0
for i in "${!sides[@]}"; do
    if [[ ${sides[i]} == prefill ]]; then index+=($((NP++))); else index+=($((ND++))); fi
    declare -n on=on_$i
    ((${#on[@]} == 0)) || any_on=1
    unset -n on
done
for i in "${!sides[@]}"; do
    n=$([[ ${sides[i]} == prefill ]] && echo $NP || echo $ND)
    names+=("${sides[i]}$( ((n == 1)) || echo "${index[i]}")")
    [[ " $(quoted "atom_$i") " != *" --kv-transfer-config"* ]] || bad "an instance's ATOM arguments carry --kv-transfer-config, which the script fills"
    first=$([[ ${sides[i]} == prefill ]] && echo 0 || echo $NP)
    [[ $(quoted "atom_$i") == "$(quoted "atom_$first")" ]] || bad "${names[i]}'s ATOM arguments differ from ${names[first]}'s: every instance of a side takes the same"
done
declare -n prefill=atom_0 decode=atom_$NP
ATOMESH=${ATOMESH:-atomesh} ROUTER_LP= GRPC=0
# Real, a router on atomesh's gRPC Session reaches each instance's gRPC service.
[[ $cmd != record || " ${router[*]} " != *" --atom-grpc-session "* ]] || GRPC=1
# A simulated router chooses among a side's instances as LP `router`, as a
# --dp-aware one chooses among DP ranks.
[[ $cmd == record ]] || { [[ " ${router[*]} " != *" --dp-aware "* ]] && ((NP == 1 && ND == 1)); } || ROUTER_LP=$ATOMESH
if [[ $cmd != record ]]; then
    why=$(compass_sim_router_refusal "$([[ -n $ROUTER_LP ]] && echo 1 || echo 0)" atom "${router[@]}")
    [[ -z $why ]] || bad "$why"
fi
[[ ${COMPASS_ROUTER_SEED_FROM_ORDER:-0} =~ ^[01]$ ]] || bad "COMPASS_ROUTER_SEED_FROM_ORDER=$COMPASS_ROUTER_SEED_FROM_ORDER is not 0 or 1"
if [[ $cmd == export ]]; then
    ((!any_on)) || fail "export refuses --on: --kv-over-network prices the KV on --network's link on one node, and a variable one side alone runs under goes in that side's variables, PREFILL_ENV or DECODE_ENV, or its instances' --env"
    compass_env "$ROOT"
    compass_require_tree "$ROOT" || exit $?
    # Each instance's side and its own words, counted, its --env pairs among them.
    handed=()
    for i in "${!sides[@]}"; do
        declare -n own=own_$i envs=env_$i
        words=("${own[@]}")
        for word in "${envs[@]}"; do words+=(--env "$word"); done
        handed+=("${sides[i]}" ${#words[@]} "${words[@]}")
        unset -n own envs
    done
    exec "${BUNDLE[@]}" export "$OUT" "$KV_OVER_NETWORK" "${#flags[@]}" "${flags[@]}" "${#prefill[@]}" "${prefill[@]}" "${#decode[@]}" "${decode[@]}" "${#router[@]}" "${router[@]}" "${handed[@]}"
fi
for path in "$(realpath -m "$OUT")" "$ROOT" "$PWD"; do
    ((!any_on)) || [[ $(printf %q "$path") == "$path" ]] || bad "--on's prefix may parse $path again, which a shell would split or expand"
done
mkdir -p "$OUT"
[[ -z $(ls -A "$OUT") ]] || bad "$OUT holds an earlier deployment's files"
OUT=$(realpath "$OUT")
WAIT_S=${WAIT_S:-600}
PREFIX_S=${PREFIX_S:-60}
KV_LINK=intra_node ACROSS_NODES=0
((!any_on)) || KV_LINK=inter_node ACROSS_NODES=1
((!KV_OVER_NETWORK)) || KV_LINK=inter_node
((!ACROSS_NODES || !KV_OVER_NETWORK)) || bad "--kv-over-network keeps the decode on this node, and --on starts it on another"
for extra in KV_EXTRA PREFILL_KV_EXTRA DECODE_KV_EXTRA; do
    [[ -z ${!extra:-} ]] ||
        python3 -c 'import json, sys; assert isinstance(json.loads(sys.argv[1]), dict)' "${!extra}" 2>/dev/null ||
        bad "$extra is no JSON object: ${!extra}"
done
# The side kv settings a simulated instance's connector honours.
SIM_KV_KEYS="pd_admission enable_chunked_transfer chunked_admission_timeout_s"
KV_CHUNKED=0
if [[ -n ${PREFILL_KV_EXTRA:-} ]] && python3 -c 'import json, sys
sys.exit(json.loads(sys.argv[1]).get("enable_chunked_transfer") is not True)' "$PREFILL_KV_EXTRA"; then
    KV_CHUNKED=1
fi
read -ra prefill_env <<<"${PREFILL_ENV:-}"
read -ra decode_env <<<"${DECODE_ENV:-}"
for word in "${prefill_env[@]}" "${decode_env[@]}"; do
    [[ $word =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || bad "PREFILL_ENV and DECODE_ENV take NAME=VALUE words, not $word"
done
# Instance I's variables, vars_I: its side's, then its own (--env), which win.
# The build picks each instance's host entry from its side, its name, its --on
# prefix and its variables, counted.
picks=()
for i in "${!sides[@]}"; do
    declare -n side_vars=${sides[i]}_env own_vars=env_$i vars=vars_$i on=on_$i
    vars=("${side_vars[@]}" "${own_vars[@]}")
    picks+=("${sides[i]}" "${names[i]}" "${on[*]}" ${#vars[@]} "${vars[@]}")
    unset -n side_vars own_vars vars on
done

compass_env "$ROOT"
compass_require_tree "$ROOT" || exit $?
RUN_FILE= CLOCK=
[[ $cmd == record ]] || RUN_FILE=$OUT/run_file.json
ROUTER_SEED=${SEED:-20260707}
if [[ -n $ROUTER_LP ]]; then
    ROUTER_SEED=$(cd / && python3 -m compass.tools.drive.router_seed "$ROUTER_SEED") || bad "SEED=${SEED:-} is no router seed"
fi
# The ports, all held together so no two are the same: the router's and its
# metrics', and each side's KV block. Simulated, both sides share one block of
# write requests, one per prefill and decode rank pair, and the authority
# takes one more, as the run file states; real, the prefill's Mooncake write
# listeners take one per rank from its handshake port. The decode's handshake
# port, the prefill's plus its ranks as the nightly's 1P1D launch gives it, is
# not held: its listeners bind ports the kernel hands out.
ports=$(DEPLOY_KV_CHUNKED=$KV_CHUNKED python3 - $$ "$RUN_FILE" "$KV_LINK" "$ACROSS_NODES" "$ROUTER_LP" "$PREFIX_S" "$NP" "$ND" "${#flags[@]}" "${flags[@]}" "${#prefill[@]}" "${prefill[@]}" "${#decode[@]}" "${decode[@]}" "${#router[@]}" "${router[@]}" "${picks[@]}" <<'EOF'
import functools, json, os, random, socket, subprocess, sys
from pathlib import Path
from compass.engines.atom import run as compass_run
from compass.cost.artifacts import ArtifactRefusal
from compass.tools.drive import router_queue
from compass.engines.atom.drive import runfile, serve
from compass.engines.atom.drive.run import side_env
from compass.engines.atom.kv import fabric as compass_fabric
from compass.cost.spec import SpecRefusal

# Python names a program read from stdin <stdin>, a file that a process this
# one spawns to resolve a side's config would run as its main, and not find.
globals().pop("__file__", None)
script, run_file, kv_link, across, router_lp, prefix_s, np_, nd, *words = sys.argv[1:]
np_, nd = int(np_), int(nd)
def counted():
    """The next words, as many as the word before them says."""
    global words
    n, *words = words
    taken, words = words[: int(n)], words[int(n) :]
    return taken
flags, prefill, decode, router_args = counted(), counted(), counted(), counted()
held, room = [], serve.below_ephemeral(serve.DEPLOY_PORTS)
def block(n):
    bases = range(room.start, room.stop - n + 1)
    for base in random.sample(bases, len(bases)):
        try:
            for p in range(base, base + n):
                held.append(socket.socket())
                held[-1].bind(("", p))
            return base
        except OSError:
            [held.pop().close() for _ in range(p - base + 1)]
    sys.exit(f"deploy: no {n} free ports in a row from {room.start} below {room.stop}, where {serve.PORT_RANGE} starts")
def hand(*ports):
    """Print `ports` and exit; a holder keeps every drawn port until the script
    exits, as compass_held_port's does, spawned since this process runs threads."""
    for s in held:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    hold = "import os, select, sys; select.select([os.pidfd_open(int(sys.argv[1]))], [], [])"
    subprocess.Popen([sys.executable, "-c", hold, script], pass_fds=[s.fileno() for s in held], stdout=subprocess.DEVNULL)
    print(*ports)
    sys.exit()
router, prometheus = block(1), block(1)
if not run_file:
    # Real: each prefill instance's Mooncake handshake block, one port a rank;
    # each decode's, the first prefill's plus its ranks, then one more each.
    ranks = runfile.gpus(prefill)
    bases = [block(ranks) for _ in range(np_)]
    hand(router, prometheus, "-", "-", *bases, *(bases[0] + ranks + k for k in range(nd)))
def variables(name, on, words):
    """The variables instance `name`'s command starts in: the environment its
    --on prefix starts it in, with what compass_env sets over it there, else
    this script's, which compass_env has set; then its `words`, NAME=VALUE."""
    env = dict(os.environ)
    if on:
        shown = subprocess.run([*on.split(), "env", "-0"], stdin=subprocess.DEVNULL, capture_output=True, timeout=float(prefix_s))
        if shown.returncode:
            said = shown.stderr.decode(errors="replace").strip()
            raise ValueError(f"--on's prefix exited {shown.returncode} showing the {name}'s environment: {said}")
        env = dict(v.split("=", 1) for v in shown.stdout.decode(errors="surrogateescape").split("\0") if v)
        env |= side_env(env)
    return env | dict(word.split("=", 1) for word in words)
instances = {"prefill": [], "decode": []}
# Each instance's variables as this script states them, its --on prefix's
# environment aside: what `runfile.answers_early` reads ATOM_PD_EARLY_HANDOFF from.
stated = {"prefill": [], "decode": []}
while words:
    side, name, on, *words = words
    own = counted()
    instances[side].append((name, functools.partial(variables, name, on, own)))
    stated[side].append((name, functools.partial(variables, name, "", own)))
args = runfile.deployment_parser().parse_args(flags)
try:
    run = runfile.deployment(args, prefill, decode, kv_link, instances, router_args, across == "0")
    chunked = os.environ.get("DEPLOY_KV_CHUNKED") == "1"
    if chunked:
        run[compass_run.KV_CHUNKED] = True
        # Its router drains prefill's reply, so no decode frontend would take
        # ids by reference (run.spec): inline unless --ids-by-ref asks.
        if args.ids_by_ref is None:
            run[compass_run.IDS_BY_REF] = False
    early = runfile.answers_early(stated, chunked)
    if early:
        run[compass_run.KV_EARLY_HANDOFF] = True
        # Its table refuses what the run cannot serve, before any instance starts.
        compass_run.channel_table(run)
    # COMPASS_NIC_MODEL / COMPASS_STORE_OWNER_MODEL, frozen with the
    # deployment's topology and the bench parameters (kv/fabric.py).
    if (fab := compass_fabric.build_entry()) is not None:
        run[compass_fabric.ENTRY] = fab
    # A KV link that states a stage's serving (compass/cost/kv_transfer.py ServeModel): each
    # prefill stage serves its own writes, a write-request and a write-done
    # channel each (`kv_serve`).
    serving = compass_run.kv_serves(run)
    if serving:
        run[compass_run.KV_SERVE] = True
    lookaheads = "-"
    if router_lp:
        run["router"] = compass_run.router_binary(router_lp)
        # COMPASS_ROUTER_QUEUE (drive/router_queue.py).
        if (rq := router_queue.build_entry(run)) is not None:
            run[router_queue.ENTRY] = rq
        table = compass_run.channel_table(run)
        lookaheads = json.dumps({c.name: table.lookahead(c.name) for c in table.channels_from(compass_run.ROUTER)}, separators=(",", ":"))
except (ValueError, OSError, subprocess.TimeoutExpired, ArtifactRefusal, SpecRefusal) as refused:
    sys.exit(f"deploy: {refused}")
clock = block(1)
# One write-request port a (prefill instance, decode instance, prefill rank,
# decode rank), from one base every instance is given (`kv.connector`).
pairs = np_ * nd * run["prefill_data_parallel_size"] * run["decode_data_parallel_size"]
# Serving stages: one a pair and prefill stage, for both blocks.
stages = run.get(compass_run.PREFILL_PP, 1) if serving else 1
base = block(pairs * stages)
# Chunked or early: one write-done port a pair, which decode binds and prefill
# connects to; serving: one a pair and stage, which each prefill stage
# connects to.
done = [block(pairs * stages)] * (np_ + nd) if chunked or serving or early else []
run |= {"out_dir": str(Path(run_file).parent), "clock_endpoint": f"tcp://127.0.0.1:{clock}"}
Path(run_file).write_text(json.dumps(run))
hand(router, prometheus, clock, lookaheads, *[base] * (np_ + nd), *done)
EOF
)
# Its last line; an import may print before it.
# Then each instance's KV port, in instance order.
read -ra drawn <<<"${ports##*$'\n'}"
ROUTER_PORT=${drawn[0]} PROMETHEUS_PORT=${drawn[1]} CLOCK_PORT=${drawn[2]} LOOKAHEADS=${drawn[3]}
KV_PORTS=("${drawn[@]:4:$((NP + ND))}") DONE_PORTS=("${drawn[@]:$((4 + NP + ND))}")

pids=()
instance_pid() { # I: instance I's command's process id, waiting up to PREFIX_S while its prefix runs
    local deadline=$((SECONDS + PREFIX_S)) file=$OUT/${names[$1]}.pid pid=${pids[$1]-}
    # Launched, its id not kept yet: the last process started, no earlier one.
    [[ -n $pid || ! -e $OUT/${names[$1]}.sh || " $authority ${pids[*]} " == *" ${!-} "* ]] || pid=$!
    until [[ -s $file ]]; do
        [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null && ((SECONDS < deadline)) || return 1
        sleep 0.2
    done
    cat "$file"
}
stop_instance() { # I [SIG]: signal instance I's command, SIGTERM by default, through its prefix
    local -n prefix=on_$1
    local pid
    if ((${#prefix[@]} == 0)); then
        [[ -z ${pids[$1]-} ]] || kill -TERM "${pids[$1]}" 2>/dev/null || true
        return 0
    fi
    pid=$(instance_pid "$1") || return 0
    timeout "$PREFIX_S" "${prefix[@]}" kill -"${2:-TERM}" "$pid" </dev/null 2>/dev/null || true
}
# I DEADLINE: see instance I leave if an --on prefix runs it, since it can outlive
# that prefix, as past a dropped ssh; at DEADLINE, or once the prefix fails
# again, it gets SIGKILL.
await_remote() {
    local -n prefix=on_$1
    local pid
    ((${#prefix[@]} == 0)) || ! pid=$(instance_pid "$1") ||
        timeout $(($2 > SECONDS ? $2 - SECONDS : 1)) "${prefix[@]}" tail --pid="$pid" -f /dev/null </dev/null >/dev/null 2>&1 ||
        { stop_instance "$1" KILL; echo "deploy: the ${names[$1]} instance, not seen to leave, sent SIGKILL" >&2; }
}
stop_remote() { # SIGTERM each instance an --on prefix runs elsewhere
    local i
    for i in "${!sides[@]}"; do
        local -n prefix=on_$i
        ((${#prefix[@]} == 0)) || stop_instance "$i"
        unset -n prefix
    done
}
# On a failure, SIGTERM each process this script started, one whose id it has not
# kept yet included, and see it leave, with a SIGKILL after WAIT_S, as the stop
# below does: none outlives the script, and a further signal, to it or to its
# process group, cuts no wait short.
stop_started() {
    trap '' TERM INT
    local i pid deadline=$((SECONDS + WAIT_S)) started=($(jobs -p))
    stop_remote
    for pid in "${started[@]}"; do kill -TERM $pid 2>/dev/null || true; done
    for pid in "${started[@]}"; do
        while kill -0 $pid 2>/dev/null; do
            ((SECONDS < deadline)) || { kill -KILL $pid 2>/dev/null || true; echo "deploy: process $pid killed after $WAIT_S s" >&2; }
            sleep 0.2 || true
        done
    done
    for i in "${!sides[@]}"; do await_remote "$i" $deadline; done
}
authority=
trap stop_started EXIT
if [[ $cmd == run ]]; then
    CLOCK=tcp://127.0.0.1:$CLOCK_PORT
    setsid python3 -m compass.engines.atom.run --compass-run "$RUN_FILE" --compass-clock-endpoint "$CLOCK" \
        >"$OUT/authority.log" 2>&1 &
    authority=$!
    until (exec 3<>"/dev/tcp/127.0.0.1/$CLOCK_PORT") 2>/dev/null; do
        kill -0 $authority 2>/dev/null || fail "the authority exited; see $OUT/authority.log"
        sleep 0.2
    done
fi

instance() { # I: write instance I's command, OUT/<name>.sh, and run it
    local i=$1 name=${names[$1]}
    local -n atom=atom_$1 own=own_$1 prefix=on_$1 vars=vars_$1
    local role=kv_consumer command=("$cmd" --join "$RUN_FILE") several=$ND
    [[ ${sides[i]} == decode ]] || role=kv_producer several=$NP
    local kv="{\"kv_role\":\"$role\",\"kv_connector\":\"compass\",\"compass_kv_write_req\":\"tcp://127.0.0.1:${KV_PORTS[i]}\""
    ((several == 1)) || kv+=",\"compass_instance\":${index[i]}"
    [[ $cmd != run || -z ${DONE_PORTS[i]:-} ]] || kv+=",\"compass_kv_write_done\":\"tcp://127.0.0.1:${DONE_PORTS[i]}\""
    kv+="}"
    if [[ $cmd == record ]]; then
        command=("$cmd" "${flags[@]}")
        # Its gRPC service on a port the driver draws, unless its flags name one.
        ((!GRPC)) || [[ " ${flags[*]} ${own[*]} " == *" --grpc-port"* ]] || command+=(--grpc-port)
        kv="{\"kv_role\":\"$role\",\"kv_connector\":\"mooncake\",\"handshake_port\":${KV_PORTS[i]}}"
        [[ -z ${KV_EXTRA:-} ]] || kv=$(python3 -c 'import json, sys
print(json.dumps({**json.loads(sys.argv[2]), **json.loads(sys.argv[1])}))' "$kv" "$KV_EXTRA")
    fi
    local side_extra=PREFILL_KV_EXTRA
    [[ ${sides[i]} == prefill ]] || side_extra=DECODE_KV_EXTRA
    [[ -z ${!side_extra:-} ]] || kv=$(python3 -c 'import json, sys
kv, extra, keep = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3].split()
if sys.argv[4] == "run":
    left = sorted(k for k in extra if k not in keep)
    if left:
        print(f"deploy.sh: {sys.argv[5]} leaves {left} out of a simulated instance", file=sys.stderr)
    extra = {k: v for k, v in extra.items() if k in keep}
print(json.dumps({**extra, **kv}))' "$kv" "${!side_extra}" "$SIM_KV_KEYS" "$cmd" "$side_extra")
    command+=("${own[@]}" --out "$OUT/$name" -- "${atom[@]}" --kv-transfer-config "$kv")
    # Its process id, which exec keeps; then this tree, checked, and the caller's directory.
    printf 'echo $$ >%q\n. %q && compass_env %q && compass_require_tree %q && cd %q &&\n    exec' \
        "$OUT/$name.pid" "$ROOT/scripts/compass/_lib.sh" "$ROOT" "$ROOT" "$PWD" >"$OUT/$name.sh"
    # Its variables, after compass_env so they win, quoted so a JSON value arrives whole.
    ((${#vars[@]} == 0)) || printf ' %q' env "${vars[@]}" >>"$OUT/$name.sh"
    printf ' %q' python3 -c 'from compass.tools.cli import main; main()' "${command[@]}" >>"$OUT/$name.sh"
    setsid "${prefix[@]}" bash "$OUT/$name.sh" >"$OUT/$name.log" 2>&1 &
    pids[i]=$!
}
# I [KEY]: instance I's URL, or server.json's KEY, empty if it names none, once
# its server.json is written, while every instance runs
# and none has failed at start: exited, or its engine raised (`engine_raised`,
# _lib.sh's stopgap for #4873, read in the instance's server log).
url() {
    local deadline=$((SECONDS + WAIT_S)) j
    until [[ -s $OUT/${names[$1]}/server.json ]]; do
        for j in "${!sides[@]}"; do
            kill -0 "${pids[j]}" 2>/dev/null || fail "the ${names[j]} instance exited before it answered; see $OUT/${names[j]}.log"
            ! engine_raised "$OUT/${names[j]}/server.log" ||
                fail "the ${names[j]} instance failed at start: its engine raised; see $OUT/${names[j]}/server.log"
        done
        ((SECONDS < deadline)) || fail "no ${names[$1]} instance after $WAIT_S s"
        sleep 1
    done
    python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$OUT/${names[$1]}/server.json" "${2:-url}"
}
for i in "${!sides[@]}"; do
    instance "$i"
    # Its process id first, so that any stop from here on reaches it.
    instance_pid "$i" >/dev/null || {
        kill -0 "${pids[i]}" 2>/dev/null || fail "the ${names[i]} instance exited before it answered; see $OUT/${names[i]}.log"
        fail "the ${names[i]} instance wrote no process id in $PREFIX_S s; see $OUT/${names[i]}.log"
    }
done
urls=()
for i in "${!sides[@]}"; do urls+=("$(url "$i")"); done
# The router reaches each instance at its URL, or, on a gRPC record, its gRPC service's.
workers=("${urls[@]}")
if ((GRPC)); then
    for i in "${!sides[@]}"; do
        workers[i]=$(url "$i" grpc_url)
        [[ -n ${workers[i]} ]] || fail "the ${names[i]} instance's server.json names no grpc_url, by which --atom-grpc-session reaches it"
    done
fi
# Real, each --on instance's URL and prefix, whose node's clock is paired with
# this one's; the pairing leaves out an instance on this node.
clocked=() watch=
if [[ $cmd == record ]]; then
    for i in "${!sides[@]}"; do
        declare -n on=on_$i
        ((${#on[@]} == 0)) || clocked+=("${urls[i]}" "${#on[@]}" "${on[@]}")
        unset -n on
    done
fi
pair=(python3 -m compass.tools.drive.clock_pair "$OUT/clock_pairs.jsonl" --timeout "$PREFIX_S")
# The router's requests to each instance, and the wait on the router, go
# direct, never through a proxy the environment names.
hosts=127.0.0.1
for u in "${urls[@]}"; do u=${u#*://} && hosts+=,${u%:*}; done
export NO_PROXY=$hosts${NO_PROXY:+,$NO_PROXY} no_proxy=$hosts${no_proxy:+,$no_proxy}

ROUTER=("$ATOMESH" launch --host 127.0.0.1 --port "$ROUTER_PORT" --prometheus-port "$PROMETHEUS_PORT")
[[ -z $RUN_FILE ]] || ROUTER+=("${COMPASS_SIM_ROUTER_BOUNDS[@]}")
ROUTER+=(--pd-disaggregation)
for i in "${!sides[@]}"; do ROUTER+=("--${sides[i]}" "${workers[i]}"); done
ROUTER+=("${router[@]}")
router_env=() STAMPS=
# A gRPC record's router appends its stamps every 50 ms, to this node's disk
# rather than OUT, which may be a network file system.
if ((GRPC)); then
    STAMPS=$(mktemp -d --tmpdir compass-router-stamps.XXXXXX) || fail "no directory for the router's stamps under ${TMPDIR:-/tmp}"
    router_env+=(ATOM_COMPASS_ROUTER_STAMPS="$STAMPS/router.stamps"
        ATOM_COMPASS_ROUTER_STAMPS_ENT_EVERY="${ATOM_COMPASS_ROUTER_STAMPS_ENT_EVERY:-32}")
fi
[[ -z $ROUTER_LP ]] || router_env=(ATOM_COMPASS_CLOCK_ENDPOINT="$CLOCK" ATOM_COMPASS_SEED="$ROUTER_SEED" ATOM_COMPASS_ROUTER_LOOKAHEADS="$LOOKAHEADS")
# The run file's router_queue entry, if any (COMPASS_ROUTER_QUEUE, drive/router_queue.py).
if [[ -n $ROUTER_LP ]]; then
    queue=$(python3 -c 'import json, sys
q = json.load(open(sys.argv[1])).get("router_queue")
print(json.dumps(q, separators=(",", ":")) if q else "")' "$RUN_FILE")
    [[ -z $queue ]] || router_env+=(ATOM_COMPASS_ROUTER_QUEUE="$queue")
fi
if [[ -n $ROUTER_LP ]] && ((NP > 1 || ND > 1)); then
    # As pd_sim.sh gives them: the router LP's workers in `worker_order`'s
    # order as (URL, DP rank) pairs, and above one instance of a side each
    # URL's frontend LP.
    order=$(python3 - "$RUN_FILE" "$NP" "${urls[@]}" <<'EOF'
import json, sys
from compass.engines.atom.run import worker_order

run_file, np_, *urls = sys.argv[1:]
url = {"P": urls[: int(np_)], "D": urls[int(np_) :]}
try:
    order = worker_order(json.load(open(run_file)))
except Exception as e:
    sys.exit(f"deploy: {e}")
workers = {u: f"frontend-{s}{k}" for s in url if len(url[s]) > 1 for k, u in enumerate(url[s])}
print(json.dumps([[url[s][k], r] for s in order for k, r in order[s]]))
print(json.dumps(workers))
EOF
) || fail "the router LP's worker order: $order"
    router_env+=(ATOM_COMPASS_ROUTER_ORDER="${order%%$'\n'*}" ATOM_COMPASS_ROUTER_WORKERS="${order#*$'\n'}")
fi
# Atomesh holds a descriptor for each client connection and each upstream one,
# and raises no limit of its own: at a soft limit of 1024 a c=1228 router ran
# out, answered 502 for the prefill instances it could not reach, and a request
# the router LP was released never reached it, so the run hung (#3720). It starts
# at the hard limit, as a `compass run` server raises its own (#3819).
(ulimit -n "$(ulimit -Hn)" 2>/dev/null || true; exec setsid env "${router_env[@]}" "${ROUTER[@]}") >"$OUT/router.log" 2>&1 &
R=$!
compass_wait_up router $R "http://127.0.0.1:$ROUTER_PORT/v1/models"
# Simulated, a --dp-aware router serves only once it has counted every worker
# its routes need, each instance's DP ranks: one that counted fewer fails each
# request on a rank registered later after its relay is stamped.
if [[ -n $RUN_FILE && " ${router[*]} " == *" --dp-aware "* ]]; then
    why=$(python3 -m compass.tools.drive.router_workers "$RUN_FILE" "$OUT/router.log" 2>&1) || fail "$why"
fi
# A stop from here on, one server.json's reader sends included, also stops the
# prefill instances, so the wait below ends even when the stop comes before it:
# each here by a SIGTERM, each elsewhere through its prefix, as the stop below
# reaches every instance. A signal to the prefix itself would end it apart
# from its command, with a status of its own, ssh's 255 or a shell's 143, on
# which a normal stop failed; ended by its command, it ends with its status.
# Once: a second SIGTERM after `compass record` has stopped its server would end it there.
stop_prefills() {
    ((!stopped)) || return 0
    stopped=1
    trap '' TERM INT # by this script's commands too, so a further signal cuts no stop short
    local i
    for ((i = 0; i < NP; i++)); do stop_instance "$i"; done
}
stopped=0
trap stop_prefills TERM INT
# Each other node's clock paired as the deployment starts and every
# CLOCK_PAIR_S after, apart, so a prefix slow to pair delays no start.
if ((${#clocked[@]})); then
    (cd / && exec "${pair[@]}" --every "${CLOCK_PAIR_S:-60}" -- "${clocked[@]}") &
    watch=$!
fi
# server.json names a child of this script that lives as long as it does, so a
# client's stop, sent to its parent, reaches the script whatever else has left.
# It holds none of the script's output, which its caller may read to the end.
tail --pid=$$ -f /dev/null >/dev/null 2>&1 &
python3 -c 'import json, sys
url, pid, run_file, clock, out = sys.argv[1:]
ready = {"url": url, "pid": int(pid)}
if run_file:
    ready |= {"clock_endpoint": clock, "run_file": run_file}
open(out + ".part", "w").write(json.dumps(ready))' \
    "http://127.0.0.1:$ROUTER_PORT" $! "$RUN_FILE" "$CLOCK" "$OUT/server.json"
# Apart from the script's process group, which server.json's reader may signal.
setsid mv "$OUT/server.json.part" "$OUT/server.json"
echo "deploy: ready at http://127.0.0.1:$ROUTER_PORT"

# Polled, not `wait -n`: a stop's trap breaks into bash's wait, which then loses
# a child that left at that moment, and a later `wait` for that child lasts until
# some other child leaves, which the tail above never does. A signal to the
# process group ends a sleep as well, here and below, which is no failure.
until ((stopped)); do
    for pid in $authority "${pids[@]}" $R; do kill -0 $pid 2>/dev/null || break 2; done
    sleep 1 || true
done
# A router LP leaves when the traffic closes its clock connection as aiperf
# ends, which ends the run: no failure, so serve on until the stop.
if ((!stopped)) && [[ -n $ROUTER_LP ]] && grep -qs 'ClockAbort: traffic closed its connection' "$OUT/router.log"; then
    until ((stopped)); do sleep 1 || true; done
fi
rc=$((!stopped))
((stopped)) || echo "deploy: a process of the deployment left before a stop" >&2
# Each instance stops its server, whose frontend ends a simulated run through
# the authority; the authority leaves once it has written the summary.
# The prefill instances stop first. Real, the decode ones stop only once every
# prefill one has left: a decode stopped sooner can deregister the KV memory a
# prefill still writes into. One elsewhere has left when its prefix has, which
# ends with its command, or, past a failed one, once seen to. Simulated, they stop with the prefill ones: a prefill's
# stop ends the run, after which a decode's server leaves on its own, and a
# SIGTERM then could end its command before it writes its run.json.
# The router stops last: a router LP's run needs it until then.
stop_prefills
decodes_at=${pids[NP]}
[[ $cmd == record ]] || decodes_at=${pids[0]}
deadline=$((SECONDS + WAIT_S)) at=0
for pid in "${pids[@]}" $authority $R; do
    if ((pid == decodes_at)); then
        for ((i = NP; i < ${#sides[@]}; i++)); do stop_instance "$i"; done
        deadline=$((SECONDS + WAIT_S))
    fi
    ((pid != R)) || kill -TERM $R 2>/dev/null || true
    while kill -0 $pid 2>/dev/null; do
        ((SECONDS < deadline)) || { kill -KILL $pid; rc=1; echo "deploy: process $pid killed after $WAIT_S s" >&2; }
        sleep 1 || true
    done
    wait $pid || ((pid == R)) || { rc=1; ((at >= ${#pids[@]})) || await_remote $at $deadline; }
    ((++at))
done
# The router has left: its stamps, whole, into OUT.
if [[ -n $STAMPS && ! -s $STAMPS/router.stamps ]]; then
    echo "deploy: the router wrote no stamps into $STAMPS: an ATOMESH built without Compass's stamps writes none" >&2
elif [[ -n $STAMPS ]]; then
    cp "$STAMPS/router.stamps" "$OUT/router.stamps.part" && mv "$OUT/router.stamps.part" "$OUT/router.stamps" &&
        rm -r "$STAMPS" || { echo "deploy: the router's stamps stay in $STAMPS" >&2; rc=1; }
fi
if [[ -n $watch ]]; then
    kill -TERM "$watch" 2>/dev/null || true
    wait "$watch" || true
    (cd / && "${pair[@]}" -- "${clocked[@]}") || true
fi
trap - EXIT
# Each instance: its directory's name, side and index, and, real, its
# Mooncake handshake port, which a prefill's transfers carry to the decode.
instances=()
for i in "${!sides[@]}"; do
    instances+=("${names[i]} ${sides[i]:0:1} ${index[i]} $([[ $cmd == record ]] && echo "${KV_PORTS[i]}" || echo -)")
done
python3 -c 'import json, os, sys
out, link, across, k, *rest = sys.argv[1:]
held, rest = rest[: int(k)], rest[int(k) :]
n, rest = int(rest[0]), rest[1:]
run = {"command": rest[:n], "kv_link": link, "across_nodes": across == "1", "router": rest[n:]}
run["instances"] = []
for line in held:
    name, side, index, port = line.split()
    run["instances"].append({"name": name, "side": side.upper(), "index": int(index)})
    if port != "-":
        run["instances"][-1]["handshake_port"] = int(port)
if os.path.exists(out + "/run_file.json"):
    from compass.engines.atom.run import what_if
    run["run_file"] = json.load(open(out + "/run_file.json"))
    run["what_if"] = what_if(run["run_file"])
open(out + "/run.json.part", "w").write(json.dumps(run))' \
    "$OUT" "$KV_LINK" "$ACROSS_NODES" "${#instances[@]}" "${instances[@]}" "${#ARGV[@]}" "${ARGV[@]}" "${ROUTER[@]}"
mv "$OUT/run.json.part" "$OUT/run.json"
if [[ -s $OUT/artifacts/client_run.json ]]; then
    (cd / && python3 -m compass.engines.atom.report.split "$OUT") ||
        { echo "deploy: split: compass.engines.atom.report.split exited $?" >&2; rc=1; }
    (cd / && python3 -m compass.tools.report.prometheus "$OUT") ||
        echo "deploy: prometheus: compass.tools.report.prometheus exited $?" >&2
    (cd / && python3 -m compass.tools.report.html "$OUT") ||
        { echo "deploy: report: compass.tools.report.html exited $?" >&2; rc=1; }
fi
exit $rc
