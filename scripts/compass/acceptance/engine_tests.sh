#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# engine_tests.sh: tests/compass/engines/test_<engine>_*.py of vLLM and of
# SGLang, each in its engine's pinned image, in a container mvp_env.sh starts
# with no GPU and this script removes.
#
# Runs on the docker host. Takes MODEL, Qwen3-8B's directory, of which it reads
# config.json and the tokenizer files.
# Prints ENGINE_TESTS_RC=<rc> and exits with <rc>: 0 only when both engines ran
# and every test collected passed, so a skipped test or none collected is not 0.
# One engine's failure still runs the other.
set -euo pipefail

work=$(mktemp -d)
label=compass_engine_tests=$(</proc/sys/kernel/random/uuid)
rc=1 # Until both engines ran: a signal not trapped below comes to finish with $? 0.
finish() {
    rc=$(($? ? $? : rc))
    # `timeout` signals this script and then its process group, itself included.
    trap '' TERM INT HUP USR1 ALRM
    # Docker still makes the container of a `docker run` stopped at its start.
    # shortcut: 5 s, where docker takes under 0.3 s; raise it if a container is left.
    [ "$rc" != 143 ] || sleep 5
    # The containers docker made for this run, never one found by its name.
    ids=$(docker ps -aq --filter "label=$label") || rc=$((rc ? rc : 1))
    # shellcheck disable=SC2086 # one id a word
    [ -z "$ids" ] || docker rm -f $ids || rc=$((rc ? rc : 1))
    # What a stopped test run still prints comes before the last line.
    wait
    rm -rf "$work"
    echo "ENGINE_TESTS_RC=$rc"
    exit "$rc"
}
trap finish EXIT
trap 'echo; exit 143' TERM INT HUP USR1 ALRM
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
model=$(readlink -f -- "${MODEL:?MODEL names the directory of Qwen3-8B}")
for file in config.json tokenizer.json; do
    # A link, as in a Hub snapshot, points outside the mount.
    [ -f "$model/$file" ] && [ ! -L "$model/$file" ] ||
        { echo "engine_tests: $model/$file is not a regular file" >&2; exit 2; }
done

run_tests() {
    local name=compass_engine_tests_$1_$$
    MVP_CONTAINER=$name MVP_RUN_ARGS="${MVP_RUN_ARGS:-} --label $label -v $model:$model:ro" "$here/mvp_env.sh" "$1" || return 1
    # In the background, since bash takes a signal only once a foreground command ends.
    docker exec -w "$root" -e COMPASS_TEST_QWEN3_8B="$model" "$name" \
        python3 -m pytest -p no:cacheprovider --color=no -ra "$root"/tests/compass/engines/test_"$1"_*.py |
        tee "$work/$1.log" &
    wait $! || return 1
    # pytest exits 0 past a skip or an xfail, and names it in its last line.
    tail -n 1 "$work/$1.log" | grep -qE '^=+ [0-9]+ passed(, [0-9]+ warnings?)? in '
}
failed=0
for engine in vllm sglang; do
    run_tests "$engine" || { echo "engine_tests: $engine: not every test ran and passed" >&2; failed=1; }
done
rc=$failed
