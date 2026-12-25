#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Per-task test gate: the test files that run without a GPU driver.
# Green is the bar: this subset really is green.
#
# Excluded, and why neither is a judgement call:
#   tests/plugin/          needs sglang + vllm -- in neither image
#   tests/gpu/             upstream's GPU suite, which fails without a GPU:
#                          collected in a process of its own, so its imports
#                          are checked, and none of it run; gate_gpu.sh runs it
#   cpu_gate_exclude.txt   files that reach the driver, most at *collection*
#                          time via rocminfo, the rest on a driver call after
#                          collecting. That file names which is which and
#                          which is generated; README.md's row counts both.
#
# What this gate cannot see is not left to memory. gpu_gate_triggers.txt lists
# the source paths whose only coverage is in the excluded set; a diff touching
# one of them fails this gate with an instruction to run gate_gpu.sh. Before
# that, the rule was a sentence in a design document and nothing read it.
#
# tests/compile_only/, upstream's compile-only suite, runs in processes of its
# own under the arch and CU count its runner sets (_lib.sh, COMPASS_COMPILE_ENV).
#
# Run in the CPU container. Regenerate the exclusion list with
# regen_cpu_gate_exclude.sh; never hand-edit the GENERATED section.
#
# COMPASS_GATE_INPUTS, a directory gate_inputs.sh built, and ATOMESH give the
# scenario cases their inputs; each is checked and exported before pytest, and
# a tree with the scenario tests refuses to run without both, naming each.
set -uo pipefail
. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"

# GATE_CPU_RC is printed exactly once, on every path out of this script. It is
# defined here, above the first exit, and not further down beside the pytest
# result, because three drafts got the arithmetic of "exactly once" wrong in
# three different ways:
#   - an early draft printed it after pytest and again after the blind-spot
#     check, so a run that failed the second emitted `GATE_CPU_RC=0` followed by
#     `GATE_CPU_RC=98`, and anything grepping for the first answer got the wrong
#     one;
#   - a second draft exited before pytest on an unanswerable GPU question, so
#     that run printed it zero times -- equally unusable to a caller;
#   - a third draft -- this one, until the review that produced this comment --
#     defined finish() *below* seven FATAL exits. A tree that could not be
#     resolved, an unreadable exclusion list, or a stale --ignore= line all left
#     the script with no verdict line at all, which reads to a caller exactly
#     like a run that has not finished yet. A gate that cannot say it failed has
#     not failed safely.
# The rule this encodes: the verdict is the script's only output contract, so no
# path may skip it, including the ones that give up before measuring anything.
#
# The verdict line also carries its reason, because it is the only line every
# pipe keeps. `gate_cpu.sh | tail -6` hands the caller tail's exit status, not
# this script's, and nothing a script does can change that: the status of a
# pipeline belongs to the caller's shell. What survives is the text, and the
# three common pipes keep different parts of it -- `2>/dev/null | tail -6` drops
# every stderr line, so a bare `GATE_CPU_RC=98` there sits under pytest's green
# summary with nothing to say why it is not a pass. Stated on the verdict line,
# the reason survives any pipe that keeps the verdict at all.
#
# Refusing to run when stdout is a pipe was weighed and rejected. It cannot tell
# `| tail` from the callers that keep the status: under `docker exec`, which is
# how the gate runs on the CPU node, stdout is a FIFO too, as it is under any
# harness that captures output. Every normal run would need an override, and an
# override set by habit lets `| tail` through with it.
finish() {
    [ -z "$STOP" ] || set -- 143 "stopped by a SIGTERM; tests not yet started did not run"
    # A signal cuts a wait short, so wait again until none does.
    [ -z "$STOP" ] || until wait; do :; done
    compass_gate_ends
    if [ "$1" -eq 0 ]; then
        printf 'GATE_CPU_RC=0 PASSED\n'
    else
        printf 'GATE_CPU_RC=%s NOT PASSED -- %s\n' "$1" "$2"
    fi
    exit "$1"
}
# On a SIGTERM to this shell alone the running tests end. On any SIGTERM no others
# start (_lib.sh, compass_gate_stops).
compass_gate_stops
printf 'verdict: the last line of stdout; if this run is piped, $? is the pipe'"'"'s\n'

# pytest's -r is store-last-wins, so a caller's -rE silently replaces the -rfE
# below. This gate's own verdict is pytest's exit code and survives that, but
# its sibling gate_gpu.sh builds its verdict out of those report lines and does
# not -- `gate_gpu.sh -rE` on d78f3bbd3 reported all five baseline failures "no
# longer failing" and exited 0 while they had failed. The two gates are read as
# one contract, so they refuse the same flag rather than differing on which
# arguments are safe; and the -rfE list is the only place this script names
# which tests failed or errored, which is the whole of its value to the person
# reading it.
for arg in "$@"; do
    case "$arg" in
    -r | -r*)
        printf 'REFUSED: %s sets pytest -r, which this gate owns. It selects the\n' "$arg" >&2
        printf '  report lines that name the failing tests, and -r is\n' >&2
        printf '  store-last-wins, so your flag would replace them silently.\n' >&2
        finish 95 "refused a -r argument; nothing was run"
        ;;
    esac
done

INTEGRATION=${COMPASS_INTEGRATION_REF:-feature/atomcompass_new}

ROOT=$(compass_tree_root) || finish $? "the tree to measure could not be resolved; nothing was run"
cd "$ROOT" || finish 90 "cannot cd into the tree; nothing was run"
compass_env "$ROOT"
compass_require_tree "$ROOT" || finish $? "atom does not import from this tree; nothing was run"
compass_describe "$ROOT"
# The scenario cases' inputs, which a tree with the scenario tests requires.
compass_gate_inputs "$ROOT" || finish $? "$WHY; nothing was run"

compass_cpu_ignores "$ROOT" || finish $? "$WHY; nothing was run"
compass_cpu_alone "$ROOT" || finish $? "$WHY; nothing was run"
TRIGGERS=$ROOT/scripts/compass/gpu_gate_triggers.txt
[ -r "$TRIGGERS" ] || { printf 'FATAL: cannot read %s\n' "$TRIGGERS" >&2; finish 94 "trigger list unreadable; nothing was run"; }
printf 'gate:   %s files excluded + tests/plugin, %s run alone, %s collected only, %s apart\n' \
    "$NEX" "${#ALONE_FILES[@]}" "$COMPASS_GPU_SUITE" "$COMPASS_COMPILE_SUITE"

# --- does this change need the GPU gate? -------------------------------------
# Answered here, enforced after pytest, so a run yields both answers rather than
# trading one for the other. That includes the case where the question cannot be
# answered at all: it is recorded, not exited on, so the suite still reports,
# and the run below exits 98 rather than passing -- reporting "GPU not
# required" there would be a guess that reads as a clear.
GPU_NEEDED=
compass_changed "$ROOT" "$INTEGRATION" || finish $? "$WHY; nothing was run"
SRC=$CHANGED_SRC
GPU_SRC_UNKNOWN=$CHANGED_UNKNOWN

# Print `<path> -> <trigger>` for each path in $1 a trigger matches.
trigger_hits() {
    while IFS= read -r pat; do
        pat=${pat%$'\r'}
        case "$pat" in ''|'#'*) continue ;; esac
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            case "$pat" in
            */) case "$f" in "$pat"*) printf '%s -> %s\n' "$f" "$pat" ;; esac ;;
            *)  [ "$f" != "$pat" ] || printf '%s -> %s\n' "$f" "$pat" ;;
            esac
        done <<<"$1"
    done <"$TRIGGERS"
}
[ -n "$GPU_SRC_UNKNOWN" ] || GPU_NEEDED=$(trigger_hits "$CHANGED")

if [ -n "$GPU_SRC_UNKNOWN" ]; then
    printf 'gpu:    UNKNOWN -- %s\n' "$GPU_SRC_UNKNOWN"
elif [ -n "$GPU_NEEDED" ]; then
    printf 'gpu:    REQUIRED (%s)\n' "$SRC"
    printf '%s\n' "$GPU_NEEDED" | sed 's/^/          /'
else
    printf 'gpu:    not required (%s)\n' "$SRC"
fi
printf '\n'

# Identify the tree before running, not after: an attestation that this diff
# already passed the GPU gate is per-tree, so it cannot be honoured on a tree we
# cannot name.
HEAD_SHA=$(compass_head_sha "$ROOT") || HEAD_SHA=UNKNOWN

# The compass_harness tests run, or the gate refuses (_lib.sh, compass_harness).
compass_harness "$ROOT" || finish $? "$WHY; nothing was run"
# So do the MLPerf Endpoints client's (_lib.sh, compass_mlperf).
compass_mlperf "$ROOT" || finish $? "$WHY; nothing was run"

# atomesh's unit tests and every Compass cargo target (tests/compass_*.rs) run
# beside the pytest processes, offline, since the gate has no network: from the
# container's crate cache, under the lockfile that cache was fetched for.
# test_mesh_clock_client.py skips on the same `cargo metadata` probe, so a diff
# touching atom/mesh is refused here, before any test runs, when the probe fails.
MESH=$ROOT/atom/mesh
MESH_RC=0
MESH_TEST=()
MESH_PID=
CARGO_BIN=
if [ -r "$MESH/Cargo.toml" ]; then
    # pytest's cargo calls in atom/mesh run under flock (below), so a missing
    # flock is refused here, before any cargo runs.
    if CARGO_BIN=$(command -v cargo); then
        command -v flock >/dev/null ||
            finish 96 "flock not found, so cargo in atom/mesh cannot run one process at a time; nothing was run"
    fi
    if compass_cargo_probe "$MESH"; then
        TARGETS=(--lib)
        for f in "$MESH"/tests/compass_*.rs; do
            [ -e "$f" ] && f=${f##*/} && TARGETS+=(--test "${f%.rs}")
        done
        MESH_TEST=(cargo test "${TARGETS[@]}" -- "${MESH_SKIP[@]}")
    else
        grep -q '^atom/mesh/' <<<"$CHANGED" &&
            finish 96 "this diff touches atom/mesh and its cargo tests would skip ($WHY); see scripts/compass/README.md; nothing was run"
        printf 'mesh:   cargo tests skipped, atom/mesh unchanged (%s)\n' "$WHY"
    fi
fi

# pytest's own status, captured directly. Piping it into `tail` discards the
# exit code and a failing suite reports success.
#
# tests/compass holds most of the suite's time, in model traces that each take
# one core, so it runs as COMPASS_GATE_SHARDS pytest processes and the rest of
# tests/ as COMPASS_GATE_REST_SHARDS more, no process running files of both;
# COMPASS_GATE_SHARDS=0 runs tests/ as one process. Each set is dealt to its
# processes, never more of them than the set has files. Every process collects
# all of tests/ and deselects what it does not run, because test files collect
# only after earlier files have imported engine modules under an aiter stub;
# alone, they reach rocminfo. A file cpu_gate_alone.txt lists fails in such a
# process on what another file's collection leaves there, so the others leave
# it out and it runs in a process that collects it alone. The first rest
# process prints as it runs, the others' output follows. A process left with no
# test to run (exit 5) fails the gate only when none ran. tests/compile_only is
# dealt the same way to COMPASS_GATE_COMPILE_SHARDS processes of its own, each
# collecting only tests/compile_only. A caller's --junitxml
# or --basetemp path is the first rest process's; compass shard k writes
# <path>.shard<k>, rest process k <path>.rest<k>, alone file k
# <path>.alone<k> and compile process k <path>.compile<k>, since a shared one
# is overwritten or cleared by every process.
SHARDS=${COMPASS_GATE_SHARDS:-$DEFAULT_SHARDS}
RS=${COMPASS_GATE_REST_SHARDS:-$DEFAULT_REST_SHARDS}
CS=${COMPASS_GATE_COMPILE_SHARDS:-$DEFAULT_COMPILE_SHARDS}
[[ $SHARDS =~ ^[0-9]+$ ]] || finish 95 "COMPASS_GATE_SHARDS=$SHARDS is not a count; pytest was not run"
[[ $RS =~ ^[1-9][0-9]*$ ]] || finish 95 "COMPASS_GATE_REST_SHARDS=$RS is not a count of 1 or more; pytest was not run"
[[ $CS =~ ^[1-9][0-9]*$ ]] || finish 95 "COMPASS_GATE_COMPILE_SHARDS=$CS is not a count of 1 or more; pytest was not run"
DURATIONS=$ROOT/scripts/compass/cpu_gate_durations.txt
[ -r "$DURATIONS" ] || finish 94 "cannot read $DURATIONS; nothing was run"
CF=()
[ -d tests/compass ] && mapfile -t CF < <(find tests/compass \( -name 'test_*.py' -o -name '*_test.py' \) | sort |
    grep -vxF -f <(printf '%s\n' "${ALONE_FILES[@]}"))
mapfile -t RF < <(find tests \( -path tests/compass -o -path tests/plugin -o -path "$COMPASS_GPU_SUITE" \
    -o -path "$COMPASS_COMPILE_SUITE" \) -prune -o \
    \( -name 'test_*.py' -o -name '*_test.py' \) -print | sort |
    grep -vxF -f <(printf '%s\n' "${IGN[@]#--ignore=}" "${ALONE_FILES[@]}"))
KF=()
[ -d "$COMPASS_COMPILE_SUITE" ] && mapfile -t KF < <(find "$COMPASS_COMPILE_SUITE" \( -name 'test_*.py' -o -name '*_test.py' \) |
    sort | grep -vxF -f <(printf '%s\n' "${COMPILE_IGN[@]#--ignore=}"))
ALONE=("${ALONE_FILES[@]}")
# COMPASS_GATE_SELECT names a map gate_map.sh wrote. gate_select.py prints how
# many test files the diff since the map's commit reaches and then each file
# every process deselects, or why the whole gate runs. Every process still
# collects all of tests/, and a selection of none passes on that collection.
UNSEL=()
SEL_NONE=
if [ -n "${COMPASS_GATE_SELECT:-}" ]; then
    SEL=$(python "$ROOT/scripts/compass/gate_select.py" select "$COMPASS_GATE_SELECT" "$ROOT" "${IGN[@]#--ignore=}") ||
        finish 94 "gate_select.py could not read COMPASS_GATE_SELECT=$COMPASS_GATE_SELECT; nothing was run"
    printf '%s\n' "${SEL%%$'\n'*}"
    [[ $SEL != "select: 0 of "* ]] || SEL_NONE=1
    mapfile -t UNSEL < <(tail -n +2 <<<"$SEL")
    [ "${#UNSEL[@]}" -eq 0 ] || [ "${#CF[@]}" -eq 0 ] ||
        mapfile -t CF < <(printf '%s\n' "${CF[@]}" | grep -vxF -f <(printf '%s\n' "${UNSEL[@]}"))
    [ "${#UNSEL[@]}" -eq 0 ] || [ "${#RF[@]}" -eq 0 ] ||
        mapfile -t RF < <(printf '%s\n' "${RF[@]}" | grep -vxF -f <(printf '%s\n' "${UNSEL[@]}"))
    [ "${#UNSEL[@]}" -eq 0 ] || [ "${#ALONE[@]}" -eq 0 ] ||
        mapfile -t ALONE < <(printf '%s\n' "${ALONE[@]}" | grep -vxF -f <(printf '%s\n' "${UNSEL[@]}"))
fi
[ "$SHARDS" -le "${#CF[@]}" ] || SHARDS=${#CF[@]}
[ "$SHARDS" -gt 0 ] || RS=1
[ "$RS" -le "${#RF[@]}" ] || RS=$((${#RF[@]} > 0 ? ${#RF[@]} : 1))
[ "$CS" -le "${#KF[@]}" ] || CS=${#KF[@]}
LOGS=$(mktemp -d) || finish 96 "mktemp failed; nothing was run"
trap 'rm -rf "${HARNESS:-}" "$LOGS"' EXIT
# More than one of these processes runs cargo in atom/mesh (_lib.sh,
# compass_cargo_serial).
[ -z "$CARGO_BIN" ] || compass_cargo_serial "$LOGS" "$MESH" || finish $? "$WHY; pytest was not run"
PYTEST=(tests/ "${IGN[@]}" "${ALONE_FILES[@]/#/--ignore=}" -q --no-header -p no:cacheprovider -rfE
    "${UNSEL[@]/#/--deselect=}")
ARGS=("$@")
REST=()
for e in tests/*; do
    [ -d "$e" ] && e=$e/
    [ "$e" = tests/compass/ ] || REST+=(--deselect="$e")
done
# others P LINE...: sets OTHERS to a --deselect for each unit, a file or a node
# id, a LINE deals to a process other than P. After a SIGTERM it ends the gate, as
# its caller starts pytest next.
others() {
    [ -z "$STOP" ] || finish 143
    local p=$1 a
    shift
    OTHERS=()
    for a; do [ "${a%% *}" = "$p" ] || OTHERS+=(--deselect="${a#* }"); done
}
CPACK=()
RPACK=()
# A unit gate_units.py leaves unprinted would run in every process, so a pack
# it cannot price fails the gate.
if [ "$SHARDS" -gt 0 ]; then
    PACKED=$(compass_pack "$DURATIONS" "$SHARDS" "${CF[@]}") ||
        finish 94 "gate_units.py could not price tests/compass by $DURATIONS; pytest was not run"
    mapfile -t CPACK <<<"$PACKED"
fi
if [ "$RS" -gt 1 ]; then
    PACKED=$(compass_pack "$DURATIONS" "$RS" "${RF[@]}") ||
        finish 94 "gate_units.py could not price the rest of tests/ by $DURATIONS; pytest was not run"
    mapfile -t RPACK <<<"$PACKED"
fi
KPACK=()
if [ "$CS" -gt 1 ]; then
    PACKED=$(compass_pack "$DURATIONS" "$CS" "${KF[@]}") ||
        finish 94 "gate_units.py could not price $COMPASS_COMPILE_SUITE by $DURATIONS; pytest was not run"
    mapfile -t KPACK <<<"$PACKED"
fi
[ -z "$STOP" ] || finish 143
# Through the wrapper, so pytest's cargo calls in atom/mesh wait for it.
if [ "${#MESH_TEST[@]}" -gt 0 ]; then
    (cd "$MESH" && exec "${MESH_TEST[@]}") >"$LOGS/mesh" 2>&1 &
    MESH_PID=$!
fi
PIDS=()
for ((s = 0; s < SHARDS; s++)); do
    others "$s" "${CPACK[@]}"
    compass_own ".shard$((s + 1))" "$LOGS/ts$s"
    python -m pytest "${PYTEST[@]}" "${OWN[@]}" "${REST[@]}" "${OTHERS[@]}" >"$LOGS/$s" 2>&1 &
    PIDS+=($!)
done
DROP=()
[ "$SHARDS" -eq 0 ] || DROP=(--deselect=tests/compass/)
for ((r = 1; r < RS; r++)); do
    others "$r" "${RPACK[@]}"
    compass_own ".rest$((r + 1))" "$LOGS/tr$r"
    python -m pytest "${PYTEST[@]}" "${OWN[@]}" "${DROP[@]}" "${OTHERS[@]}" >"$LOGS/r$r" 2>&1 &
    PIDS+=($!)
done
for ((a = 0; a < ${#ALONE[@]}; a++)); do
    [ -z "$STOP" ] || finish 143
    compass_own ".alone$((a + 1))" "$LOGS/ta$a"
    python -m pytest "${ALONE[a]}" -q --no-header -p no:cacheprovider -rfE "${OWN[@]}" >"$LOGS/a$a" 2>&1 &
    PIDS+=($!)
done
KPIDS=()
for ((k = 0; k < CS; k++)); do
    others "$k" "${KPACK[@]}"
    compass_own ".compile$((k + 1))" "$LOGS/tc$k"
    env "${COMPASS_COMPILE_ENV[@]}" python -m pytest "$COMPASS_COMPILE_SUITE" "${COMPILE_IGN[@]}" -q --no-header \
        -p no:cacheprovider -rfE "${UNSEL[@]/#/--deselect=}" "${OWN[@]}" "${OTHERS[@]}" >"$LOGS/c$k" 2>&1 &
    KPIDS+=($!)
done
# tests/gpu: its collection alone, so that its imports are checked.
GPU_COLLECT=
[ -z "$STOP" ] || finish 143
if [ -d "$COMPASS_GPU_SUITE" ]; then
    python -m pytest "$COMPASS_GPU_SUITE" "${GPU_IGN[@]}" --collect-only -q --no-header -p no:cacheprovider \
        >"$LOGS/g" 2>&1 &
    GPU_COLLECT=$!
fi
others 0 "${RPACK[@]}"
compass_own "" "$LOGS/tr0"
python -m pytest "${PYTEST[@]}" "${OWN[@]}" "${DROP[@]}" "${OTHERS[@]}"
CODES=($?)
for ((r = 1; r < RS; r++)); do
    wait "${PIDS[SHARDS + r - 1]}"
    CODES+=($?)
    printf '\n== the rest of tests/, process %s of %s: rc=%s\n' $((r + 1)) "$RS" "${CODES[-1]}"
    cat "$LOGS/r$r"
done
for ((s = 0; s < SHARDS; s++)); do
    wait "${PIDS[s]}"
    CODES+=($?)
    printf '\n== tests/compass, shard %s of %s: rc=%s\n' $((s + 1)) "$SHARDS" "${CODES[-1]}"
    cat "$LOGS/$s"
done
for ((a = 0; a < ${#ALONE[@]}; a++)); do
    wait "${PIDS[SHARDS + RS - 1 + a]}"
    CODES+=($?)
    printf '\n== %s, alone: rc=%s\n' "${ALONE[a]}" "${CODES[-1]}"
    cat "$LOGS/a$a"
done
for ((k = 0; k < CS; k++)); do
    wait "${KPIDS[k]}"
    CODES+=($?)
    printf '\n== %s, process %s of %s, apart under %s: rc=%s\n' "$COMPASS_COMPILE_SUITE" $((k + 1)) "$CS" \
        "${COMPASS_COMPILE_ENV[*]}" "${CODES[-1]}"
    cat "$LOGS/c$k"
done
if [ -n "$GPU_COLLECT" ]; then
    wait "$GPU_COLLECT"
    G=$?
    printf '\n== %s, collected only: rc=%s\n' "$COMPASS_GPU_SUITE" "$G"
    # Its node-ids are not printed: the summary, or its errors when it has any.
    case $G in
    0 | 5) tail -n 1 "$LOGS/g" ;;
    *) sed -n '/^=* ERRORS =*$/,$p' "$LOGS/g"; CODES+=("$G") ;;
    esac
fi
if [ -n "$MESH_PID" ]; then
    wait "$MESH_PID"
    MESH_RC=$?
    printf '\n== atom/mesh, cargo test: rc=%s\n' "$MESH_RC"
    cat "$LOGS/mesh"
fi
RC=0
RAN=
for c in "${CODES[@]}"; do
    case $c in 0) RAN=1 ;; 5) ;; *) [ "$RC" -ne 0 ] || RC=$c ;; esac
done
[ "$RC" -ne 0 ] || [ -n "$RAN$SEL_NONE" ] || RC=5
printf '\npytest: rc=%s\n' "$RC"

if [ "$RC" -ne 0 ]; then
    # Keep these nine lines last in this block, and keep the class name and
    # scripts/compass/README.md inside the final five. A caller who pipes loses
    # $? but not the text: `2>&1 | tail -6` keeps only the last five of them,
    # and `2>/dev/null | tail -6` drops them all but keeps pytest's own FAILED
    # line. Either way the reader still ends up holding the test's identity.
    # Appending to this block -- or inserting after the class name -- breaks
    # that, and nothing here will fail if it does.
    printf 'CPU gate FAILED. The baseline is measured, not read:\n' >&2
    printf 'run this script on the integration head this branch forked from and\n' >&2
    printf 'compare -- see scripts/compass/README.md.\n' >&2
    printf 'Before you read it as your diff, check the FAILED line above. One test in\n' >&2
    printf 'ATOM'"'"'s own suite -- TestTheRegionIsNotCopiedPerChunk in\n' >&2
    printf 'tests/entrypoints/test_stream_marker_properties.py -- asserts a wall-clock\n' >&2
    printf 'timing property and fails intermittently on a loaded box. The\n' >&2
    printf 'scripts/compass/README.md section names it, what it was measured to do, and\n' >&2
    printf 'to run gates one at a time. It is not a Compass defect and is not excluded.\n' >&2
    finish "$RC" "pytest failed; the FAILED and ERROR lines above name the tests"
fi
[ "$MESH_RC" -eq 0 ] || finish "$MESH_RC" "cargo test failed in atom/mesh; its output is above, after pytest's"

if [ -n "$GPU_SRC_UNKNOWN" ]; then
    printf 'pytest is green, but the CPU gate is not passed: %s.\n' "$GPU_SRC_UNKNOWN" >&2
    printf 'So this run cannot tell whether the diff needs the GPU gate, and an\n' >&2
    printf 'unanswered question is not a "no". It is not a finding about the tree.\n' >&2
    printf '  Fix by any one of: stage with scripts/compass/snapshot.sh, which stamps\n' >&2
    printf '  .compass-changed; set COMPASS_CHANGED_FILES=<file listing the diff>; or\n' >&2
    printf '  run in a tree where %s resolves.\n' "$INTEGRATION" >&2
    finish 98 "unknown whether this diff needs the GPU gate: $GPU_SRC_UNKNOWN"
fi

# A green pytest run is not a passed gate when the diff lands in the blind spot:
# the GPU gate has to have run on this same tree, or carry to it, and said so.
if [ -n "$GPU_NEEDED" ]; then
    DONE=${COMPASS_GPU_GATE_DONE:-}
    if [ -z "$DONE" ]; then
        printf 'this diff touches the CPU gate'"'"'s blind spot; the GPU gate has not run.\n' >&2
        printf '  Run gate_gpu.sh, then re-run with COMPASS_GPU_GATE_DONE=<that tree'"'"'s HEAD>\n' >&2
        finish 98 "this diff needs the GPU gate, which has not run; run gate_gpu.sh"
    fi
    # An attestation names a tree. Without a commit we cannot check it names
    # THIS tree, and accepting it unchecked would make the whole rule
    # bypassable by running in a snapshot -- which is where the gate normally
    # runs. Refuse instead: stamp the snapshot with snapshot.sh.
    if [ "$HEAD_SHA" = UNKNOWN ]; then
        printf 'COMPASS_GPU_GATE_DONE=%s cannot be checked: this tree has no commit.\n' "$DONE" >&2
        printf '  No .git and no .compass-commit stamp, so the attestation could name\n' >&2
        printf '  any tree. Rebuild the snapshot with scripts/compass/snapshot.sh.\n' >&2
        finish 98 "COMPASS_GPU_GATE_DONE cannot be checked; this tree has no commit"
    fi
    # A GPU gate passed on full sha G carries here when the diff from G, git's or
    # snapshot.sh's .compass-gpu-carry stamp (G, HEAD, the diff), hits no trigger.
    G=$DONE CARRY= WHY= HITS=
    if [ "$DONE" = "$HEAD_SHA" ]; then :
    elif git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
        { [ "$(git -C "$ROOT" rev-parse --verify --quiet "$DONE^{commit}")" = "$DONE" ] &&
            CARRY=$(git -C "$ROOT" -c core.quotePath=false diff --no-renames --name-only "$G"); } || WHY="$DONE is not the full sha of a commit here"
    elif [ -s "$ROOT/.compass-gpu-carry" ]; then
        { read -r G; read -r TO; CARRY=$(cat); } <"$ROOT/.compass-gpu-carry"
        [ "$G $TO" = "$DONE $HEAD_SHA" ] || WHY="the .compass-gpu-carry stamp carries $G to $TO"
    else
        WHY="the snapshot has no .compass-gpu-carry stamp; stage it with COMPASS_GPU_GATE_DONE set"
    fi
    [ -n "$WHY" ] || HITS=$(trigger_hits "$CARRY")
    [ -z "$HITS" ] || WHY="the diff from ${G:0:9} touches a trigger: $(printf '%s' "$HITS" | tr '\n' ' ')"
    if [ -n "$WHY" ]; then
        printf 'COMPASS_GPU_GATE_DONE=%s but this tree is %s.\n' "$DONE" "$HEAD_SHA" >&2
        printf '  The GPU gate passed on a different tree. Re-run it here.\n' >&2
        finish 98 "COMPASS_GPU_GATE_DONE names a different tree and does not carry here: $WHY; run gate_gpu.sh here"
    fi
    [ "$G" = "$HEAD_SHA" ] && printf 'gpu:    satisfied by COMPASS_GPU_GATE_DONE=%s\n' "${DONE:0:9}" ||
        printf 'gpu:    satisfied by %s carried to %s\n' "${G:0:9}" "${HEAD_SHA:0:9}"
fi
finish 0
