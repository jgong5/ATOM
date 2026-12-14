#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Spike #4809, never lands. In the CPU gate container (no driver), from the
# root of a scripts/compass/snapshot.sh tree:
#
#   SPIKE_IN=<inputs> SPIKE_MESH=<checkout> SPIKE_TARGET=<dir> SPIKE_OUT=<dir> \
#       bash spike/run_4809.sh
#
#   SPIKE_IN      slice/ moe/ mtp/ dsv41/: each a config.json and a tokenizer,
#                 dsv41/ also its index and each shard's header; no weights
#   SPIKE_MESH    a git checkout of this tree's commit: atomesh is built there,
#                 since the router LP takes only a binary built at the
#                 snapshot's own commit (atom.compass.run.router_binary)
#   SPIKE_TARGET  its cargo target directory
#   SPIKE_OUT     where the records, logs and pytest's temp dirs go
#   COMPASS_AGENTX_HARNESS
#                 the aiperf wheel, as gate_cpu.sh takes it
#
# Two passes. Each runs two pytest processes at once, single-server cases and
# P/D cases, each collecting tests/ as the CPU gate does and keeping its cases
# (spike/plugin_4809.py). The second pass runs again every case the first
# passed. Then spike/summary_4809.py prints the table.
set -uo pipefail
ROOT=$(pwd -P)
OUT=${SPIKE_OUT:?}
. scripts/compass/_lib.sh
compass_env "$ROOT"
compass_require_tree "$ROOT" || exit 91
compass_cpu_ignores "$ROOT" || exit 94
compass_cpu_alone "$ROOT" || exit 94
# As gate_cpu.sh: compass_harness and the aiperf wheel COMPASS_AGENTX_HARNESS
# names, or two compass files fail to collect.
compass_harness "$ROOT" || { echo "$WHY"; exit 96; }
mkdir -p "$OUT/bin"
echo "commit: $(cat .compass-commit)  torch.cuda.is_available: $(python -c 'import torch; print(torch.cuda.is_available())')  /dev/kfd: $(ls /dev/kfd 2>&1)"

# git here only reads: the checkout's HEAD, and atomesh's build script its commit.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
want=$(cat .compass-commit)
have=$(git -C "$SPIKE_MESH" rev-parse HEAD)
[ "$have" = "$want" ] || { echo "the mesh checkout is at $have, not $want"; exit 2; }
cp /app/ATOM/atom/mesh/Cargo.lock "$SPIKE_MESH/atom/mesh/Cargo.lock"
t0=$SECONDS
(cd "$SPIKE_MESH/atom/mesh" && CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=$SPIKE_TARGET \
    cargo build --release --bin atomesh) >"$OUT/mesh_build.log" 2>&1 ||
    { tail -20 "$OUT/mesh_build.log"; exit 3; }
cp "$SPIKE_TARGET/release/atomesh" "$OUT/bin/atomesh"
echo "atomesh: built in $((SECONDS - t0)) s;" \
    $("$OUT/bin/atomesh" --version-verbose | grep -E 'Git (Commit|Status)')
export PATH=$OUT/bin:$PATH

export ATOM_COMPASS_SLICE_MODEL=$SPIKE_IN/slice ATOM_COMPASS_MOE_MODEL=$SPIKE_IN/moe
export ATOM_COMPASS_MTP_MODEL=$SPIKE_IN/mtp ATOM_COMPASS_DSPARK_MODEL=$SPIKE_IN/dsv41
export PYTHONPATH=$PYTHONPATH:$ROOT/spike

C=tests/compass
SINGLE=(
    $C/test_vertical_slice.py::test_one_request_meets_every_scenario_check
    $C/test_tp_slice.py::test_a_tp2_engine_meets_every_scenario_check
    "spike/cases_4809.py::test_form[cell_t]"
    "spike/cases_4809.py::test_form[cell_t_v41]"
    "spike/cases_4809.py::test_form[ep_dp]"
    "spike/cases_4809.py::test_form[tp4]"
    $C/test_dp_slice.py::test_four_requests_meet_every_scenario_check_on_both_ranks
    "spike/cases_4809.py::test_form[ep]"
    "$C/test_pp_stages.py::test_a_pipeline_meets_the_run_properties_and_uses_every_stage_channel[2]"
    "spike/cases_4809.py::test_form[tbo]"
    "$C/test_spec_scenario.py::test_a_speculative_run_meets_every_scenario_check[mtp]"
    "$C/test_lmcache_mp_scenario.py::test_each_run_meets_every_scenario_check_and_loads_the_prefix_back[dp1]"
    "$C/test_spec_scenario.py::test_a_speculative_run_meets_every_scenario_check[dspark]"
)
PD=(
    $C/test_pd_slice.py::test_one_request_meets_every_scenario_check
    "spike/cases_4809.py::test_cell_p[v41]"
    $C/test_pd_xpyd.py::test_2p2d_at_dp2_behind_the_recipe_s_router_meets_every_scenario_check
    "spike/cases_4809.py::test_cell_p[slice]"
    $C/test_pd_xpyd.py::test_2p2d_meets_every_scenario_check_with_requests_on_every_deployment
    $C/test_mooncake_store_scenario.py::test_both_seeds_meet_every_scenario_check
)

# run NAME SECONDS NODEID...: one pytest process keeping NODEIDs, in order.
run() {
    local name=$1 limit=$2 keep
    shift 2
    keep=$(IFS=,; echo "$*")
    : >"$OUT/$name.jsonl"
    SPIKE_KEEP=$keep SPIKE_RECORD=$OUT/$name.jsonl timeout "$limit" \
        python -m pytest tests/ spike/cases_4809.py "${IGN[@]}" "${ALONE_FILES[@]/#/--ignore=}" \
        -p plugin_4809 -p no:cacheprovider -q --no-header -rfEs \
        --basetemp="$OUT/bt_$name" >"$OUT/$name.log" 2>&1
    echo "$name: rc=$? $(tail -1 "$OUT/$name.log")"
}
# passed NAME: the node ids NAME's record passed.
passed() {
    python -c 'import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["outcome"] == "passed":
        print(r["nodeid"])' "$OUT/$1.jsonl"
}

run single1 5400 "${SINGLE[@]}" &
run pd1 5400 "${PD[@]}" &
wait
mapfile -t again_single < <(passed single1)
mapfile -t again_pd < <(passed pd1)
[ ${#again_single[@]} -eq 0 ] || run single2 3600 "${again_single[@]}" &
[ ${#again_pd[@]} -eq 0 ] || run pd2 3600 "${again_pd[@]}" &
wait
python spike/summary_4809.py "$OUT"
