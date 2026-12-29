#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# The task gate: the test files under tests/ this tree's change adds or edits,
# and tests/compass/test_layers.py for a change under compass/ or to the root
# pyproject.toml, run as gate_cpu.sh runs them. Before them, for a change under
# atom/mesh, atomesh's cargo tests. gate_cpu.sh, the whole CPU suite, is the
# batch gate.
#
# What it keys on:
#   the change         gate_cpu.sh's sources (_lib.sh, compass_changed):
#                      COMPASS_CHANGED_FILES, the diff since
#                      COMPASS_INTEGRATION_REF's merge-base, or .compass-changed
#   the container      the GPU container where torch reads a GPU target for
#                      the first card in HIP_VISIBLE_DEVICES, which takes a
#                      driver; else the CPU container. In the GPU container the
#                      caller sets the driver-run inputs gate_gpu.sh names
#   the inputs         COMPASS_GATE_INPUTS and ATOMESH, as in gate_cpu.sh;
#                      in the GPU container only where COMPASS_GATE_INPUTS is set
#   the smoke's model  ATOM_COMPASS_CCTRACES_MODEL (GPU)
#   the harness wheel  COMPASS_AGENTX_HARNESS, as in gate_cpu.sh
#   the processes      COMPASS_GATE_JOBS, the most pytest processes the
#                      selection runs in, in the CPU container (default as many
#                      as gate_cpu.sh runs its suites but tests/compile_only in),
#                      one per unit of gate_units.py when there are fewer; its
#                      tests/compile_only files run after the rest, in 8 or in
#                      COMPASS_GATE_JOBS if lower
#
# A changed atom/mesh/tests/<name>.rs runs as `cargo test --test <name>`, any
# other path under atom/mesh as `cargo test --tests`, offline, in either
# container, less gate_cpu.sh's load-sensitive tests. A failing one ends the run
# with cargo's status before pytest; cargo missing, or unable to resolve
# atomesh's crates, is 96 with nothing run. The ext-proc code and tests, behind a
# feature cargo leaves off, exit 98 by name after everything else ran.
#
# The selected files under tests/compile_only/ run in the CPU container, apart,
# under _lib.sh's COMPASS_COMPILE_ENV, their cases dealt to processes by
# gate_share.py; one under tests/gpu/ runs in the GPU container. Either in the
# other container exits 98. The GPU container leaves out the multi_gpu(n) tests,
# as gate_gpu.sh does.
#
# In the CPU container a selected file runs unless it is under tests/plugin/, in
# cpu_gate_exclude.txt, or has a test that skipped for want of a driver or of
# gate_gpu.sh's driver-run inputs; any of those makes the run exit 98, naming
# the file. A tree with the scenario tests refuses to run there without
# COMPASS_GATE_INPUTS and ATOMESH, as gate_cpu.sh does, and a skip whose reason
# names only inputs the run set fails it with 92: that test had them and still
# did not run. In the
# GPU container every selected file runs but those under tests/plugin/, those
# gpu_gate_skip.txt leaves out on the target, and, where it says the target's
# nodes hold no driver-run inputs, those with a capability-marked case, which
# gate_gpu.sh leaves out there too (98 again), the cc-traces smoke
# apart, with its own model as its slice model, as in gate_gpu.sh; a driver-run
# skip fails the run with 92, unless gpu_gate_skip.txt says the target's nodes
# hold no driver-run inputs. A selected file that collects no test passes. A
# selected file that skipped because cargo cannot resolve atomesh's crates
# refuses the run with 96, as gate_cpu.sh refuses an atom/mesh diff. In the
# CPU container a selected file that ran no test and skipped one for want of a
# GPU exits 98, by name.
#
# A change on a GPU-trigger path is the batch gate's to send to gate_gpu.sh,
# not this one's.
set -uo pipefail
. "$(dirname -- "${BASH_SOURCE[0]}")/_lib.sh"

# The verdict line is printed exactly once, on every path, and carries its
# reason, as gate_cpu.sh's does: it is the only line every pipe keeps.
finish() {
    [ -z "$STOP" ] || set -- 143 "stopped by a SIGTERM; tests not yet started did not run"
    # A process the signal killed leaves its last output line unended.
    [ -z "$STOP" ] || echo
    compass_gate_ends
    if [ "$1" -eq 0 ]; then
        printf 'GATE_TARGETED_RC=0 PASSED\n'
    else
        printf 'GATE_TARGETED_RC=%s NOT PASSED -- %s\n' "$1" "$2"
    fi
    exit "$1"
}
# On a SIGTERM to this shell alone the running tests end and leave their reports.
# On any SIGTERM no others start (_lib.sh, compass_gate_stops). The trap must not
# wait: it also runs while this shell reads a pipe, whose writer ends only once it
# is read.
compass_gate_stops
printf 'verdict: the last line of stdout; if this run is piped, $? is the pipe'"'"'s\n'

for arg in "$@"; do
    case "$arg" in
    -r | -r*)
        printf 'REFUSED: %s sets pytest -r, which this gate owns. Its report lines\n' "$arg" >&2
        printf '  name the failing tests and the driver-run skips, and -r is\n' >&2
        printf '  store-last-wins, so your flag would replace them silently.\n' >&2
        finish 95 "refused a -r argument; nothing was run"
        ;;
    esac
done
ARGS=("$@")
JOBS=${COMPASS_GATE_JOBS:-$((DEFAULT_SHARDS + DEFAULT_REST_SHARDS))}
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || finish 95 "COMPASS_GATE_JOBS=$JOBS is not a count of 1 or more; nothing was run"
COMPILE_JOBS=$((JOBS < 8 ? JOBS : 8))

ROOT=$(compass_tree_root) || finish $? "the tree to measure could not be resolved; nothing was run"
cd "$ROOT" || finish 90 "cannot cd into the tree; nothing was run"
compass_env "$ROOT"
compass_require_tree "$ROOT" || finish $? "atom does not import from this tree; nothing was run"
compass_describe "$ROOT"
CARD=${HIP_VISIBLE_DEVICES:-0}
ARCH=$(compass_gpu_arch "${CARD%%,*}")
GPU=${ARCH:+1}
# The CPU container requires the scenario cases' inputs, as gate_cpu.sh does;
# the GPU container takes the driver-run inputs gate_gpu.sh names instead.
if [ -z "$GPU" ] || [ -n "${COMPASS_GATE_INPUTS:-}" ]; then
    compass_gate_inputs "$ROOT" || finish $? "$WHY; nothing was run"
fi

compass_changed "$ROOT" "${COMPASS_INTEGRATION_REF:-feature/atomcompass_new}" || finish $? "$WHY; nothing was run"
[ -z "$CHANGED_UNKNOWN" ] || finish 98 "unknown which files this change touches: $CHANGED_UNKNOWN; nothing was run"

# NEED holds `<file>: <why>` for each changed file this run does not test.
NEED=()
MESH=$ROOT/atom/mesh
MESH_TESTS=() MESH_ALL=()
while IFS= read -r f; do
    name=
    [[ $f =~ ^tests/([^/]+)\.rs$ ]] && name=${BASH_REMATCH[1]}
    if [ -n "$name" ] && [ ! -e "$MESH/$f" ]; then
        continue # deleted: no target is left
    elif [[ $name == ext_proc_* || $f == src/ext_proc/* ]]; then
        NEED+=("atom/mesh/$f: built only with atomesh's ext-proc feature, which no gate turns on")
    elif [ -n "$name" ]; then
        MESH_TESTS+=(--test "$name")
    else
        MESH_ALL=(--tests)
    fi
done < <(sort -u <<<"$CHANGED" | sed -n 's|^atom/mesh/||p')
[ "${#MESH_ALL[@]}" -eq 0 ] || MESH_TESTS=("${MESH_ALL[@]}")
if [ "${#MESH_TESTS[@]}" -gt 0 ]; then
    compass_cargo_probe "$MESH" ||
        finish 96 "this change needs atomesh's cargo tests and they cannot run here ($WHY); see scripts/compass/README.md; nothing was run"
    [ -z "$STOP" ] || finish 143
    printf 'mesh:   cargo test %s\n' "${MESH_TESTS[*]}"
    (cd "$MESH" && cargo test "${MESH_TESTS[@]}" -- "${MESH_SKIP[@]}") 2>&1 ||
        finish $? "cargo test failed in atom/mesh; no test file under tests/ was run"
fi

# The test files pytest collects (test_*.py, *_test.py) that the change adds or
# edits, each once; one it deletes has nothing left to run.
SEL=()
while IFS= read -r f; do
    [[ $f =~ ^tests/(.*/)?(test_[^/]*|[^/]*_test)\.py$ ]] && [ -f "$f" ] && SEL+=("$f")
done < <(sort -u <<<"$CHANGED")
# A change to the compass package or to the root pyproject.toml, which holds
# its import contracts, also runs the contracts' test.
LAYERS=tests/compass/test_layers.py
if grep -qE '^(compass/|pyproject\.toml$)' <<<"$CHANGED" && ! grep -qxF "$LAYERS" <<<"$CHANGED"; then
    SEL+=("$LAYERS")
fi
[ "${#SEL[@]}" -gt 0 ] || [ "${#NEED[@]}" -gt 0 ] || { printf 'select: none (%s)\n' "$CHANGED_SRC"; finish 0; }
# The MLPerf Endpoints client's tests run, or the gate refuses (_lib.sh, compass_mlperf).
if printf '%s\n' "${SEL[@]}" | grep -qx tests/compass/test_mlperf_endpoints.py; then
    compass_mlperf "$ROOT" || finish $? "$WHY; no test file under tests/ was run"
fi

NO_DRIVER_RUN=
ALONE_FILES=() MARKED=() MARKS=()
if [ -n "$GPU" ]; then
    printf 'gpu:    %s, card %s\n' "$ARCH" "${CARD%%,*}"
    IGN=(--ignore=tests/plugin --ignore=$COMPASS_COMPILE_SUITE)
    # gpu_gate_skip.txt, read for the first card's target as gate_gpu.sh reads it.
    while IFS= read -r f; do
        [ "$f" = driver-run ] && NO_DRIVER_RUN=1 || IGN+=(--ignore="$f")
    done < <(compass_gpu_skip_lines "$ARCH")
    LEFT="gpu_gate_skip.txt leaves it out on $ARCH"
    # On a target whose nodes hold no driver-run inputs, a selected file with a
    # capability-marked case is left out too, as gate_gpu.sh leaves it out there.
    if [ -n "$NO_DRIVER_RUN" ]; then
        mapfile -t COMPASS_SEL < <(printf '%s\n' "${SEL[@]}" | grep '^tests/compass/')
        [ "${#COMPASS_SEL[@]}" -eq 0 ] || mapfile -t MARKED < <(compass_marked_files "$ROOT" "${COMPASS_SEL[@]}")
    fi
    # One process, as gate_gpu.sh runs its files on the one card, and without
    # the multi_gpu(n) tests it leaves out there (_lib.sh, COMPASS_GPU_MARKS).
    JOBS=1
    MARKS=("${COMPASS_GPU_MARKS[@]}")
else
    compass_cpu_ignores "$ROOT" || finish $? "$WHY; no test file under tests/ was run"
    compass_cpu_alone "$ROOT" || finish $? "$WHY; no test file under tests/ was run"
    LEFT="cpu_gate_exclude.txt leaves it out, it needs a driver"
fi
RUN=() COMPILE_RUN=()
for f in "${SEL[@]}"; do
    why=
    for i in "${IGN[@]#--ignore=}"; do
        [[ $f == "$i" || $f == "$i"/* ]] || continue
        why=$LEFT
        [ "$i" != tests/plugin ] || why="tests/plugin needs sglang and vllm, in no image"
        [ "$i" != "$COMPASS_COMPILE_SUITE" ] || why=compile
    done
    [ -n "$GPU" ] || [[ $f != $COMPASS_GPU_SUITE/* ]] || why="$COMPASS_GPU_SUITE fails without a GPU; gate_gpu.sh runs it"
    if [ -z "$why" ] && printf '%s\n' "${MARKED[@]}" | grep -qxF -- "$f"; then
        why="$ARCH's nodes hold no driver-run inputs, so the CPU container runs this scenario file"
    fi
    if [ "$why" = compile ] && [ -z "$GPU" ]; then
        COMPILE_RUN+=("$f")
    elif [ "$why" = compile ]; then
        NEED+=("$f: $COMPASS_COMPILE_SUITE runs with no GPU visible, in the CPU container")
    elif [ -z "$why" ]; then
        RUN+=("$f")
    else
        NEED+=("$f: $why")
    fi
done
RUN+=("${COMPILE_RUN[@]}")
printf 'select: %s file(s) (%s), %s run here\n' "${#SEL[@]}" "$CHANGED_SRC" "${#RUN[@]}"
[ "${#RUN[@]}" -eq 0 ] || printf '        %s\n' "${RUN[@]}"

RC=0
if [ "${#RUN[@]}" -gt 0 ]; then
    compass_harness "$ROOT" || finish $? "$WHY; no test file under tests/ was run"
    export CARGO_NET_OFFLINE=${CARGO_NET_OFFLINE:-true}
    [ ! -r "$ROOT/atom/mesh/Cargo.toml" ] || compass_cargo_lock "$ROOT/atom/mesh"
    LOGS=$(mktemp -d) || finish 96 "mktemp failed; no test file under tests/ was run"
    LOG=$LOGS/log
    trap 'rm -rf "${HARNESS:-}" "$LOGS"' EXIT
    mapfile -t ALL < <(find tests \( -name 'test_*.py' -o -name '*_test.py' \) | sort)
    # run_tests UNIT...: one process that collects all of tests/, as
    # gate_cpu.sh's do, and deselects every test file but those of UNIT..., a
    # file or a node id compass_pack deals, and the units in OTHERS: run alone, a
    # file can reach rocminfo at collection that it does not reach in the batch.
    # run_tests --alone FILE: one process that collects FILE alone, as gate_cpu.sh
    # runs a file cpu_gate_alone.txt lists.
    # RC keeps the first failing status; 5, no test collected, is not one.
    # run_tests --compile FILE...: one process that collects FILE... alone under
    # COMPASS_COMPILE_ENV, as gate_cpu.sh runs tests/compile_only, and runs the
    # SHARE of their cases gate_share.py keeps.
    run_tests() {
        [ -z "$STOP" ] || return
        local rc desel xml a own= scope=(tests/ "${IGN[@]}") envs=()
        if [ "$1" = --alone ]; then
            shift
            scope=("$@")
        elif [ "$1" = --compile ]; then
            shift
            scope=(-p scripts.compass.gate_share "$@")
            envs=("${COMPASS_COMPILE_ENV[@]}" COMPASS_GATE_SHARE="$SHARE" COMPASS_GATE_CASES="$LOGS/cases" PYTHONHASHSEED=0)
        else
            mapfile -t desel < <(printf '%s\n' "${ALL[@]}" | grep -vxF -f <(printf '%s\n' "${@%%::*}"))
            scope+=("${desel[@]/#/--deselect=}" "${OTHERS[@]}")
        fi
        # Last, this path wins over a caller's --junitxml, whose file gets a copy:
        # an old report there is never read as this process's.
        xml=$(mktemp "$LOGS/XXXXXX.xml")
        env "${envs[@]}" python -m pytest "${scope[@]}" "${MARKS[@]}" -q --no-header \
            -p no:cacheprovider "${OWN[@]}" --junitxml="$xml" -rfEs 2>&1 | tee -a "$LOG"
        rc=${PIPESTATUS[0]}
        for a in "${OWN[@]}"; do
            [[ $a != --junitxml=* ]] || own=${a#*=}
        done
        if [ -n "$own" ] && [ -s "$xml" ]; then
            mkdir -p -- "$(dirname -- "$own")" && cat "$xml" >"$own" || rc=1
        fi
        printf '\npytest: rc=%s\n' "$rc"
        if [ "$rc" -eq 5 ]; then
            printf 'pytest: no test collected from %s\n' "$*"
        elif [ "$RC" -eq 0 ]; then
            RC=$rc
        fi
    }
    # run_jobs N DEAL WHAT: N processes at once, process k as run_tests UNITS...
    # with what `DEAL k` sets; WHAT starts the header of its output.
    run_jobs() {
        local n=$1 out=$LOGS/$2 k c pids=()
        for ((k = n; k > 0; k--)); do
            "$2" "$k"
            if [ "$k" -eq 1 ]; then
                run_tests "${UNITS[@]}"
            else
                # Its trap keeps this shell until its pytest has ended.
                (trap STOP=1 TERM; LOG=$out$k.log; run_tests "${UNITS[@]}"; exit "$RC") >"$out$k" 2>&1 &
                pids[k]=$!
            fi
        done
        for ((k = 2; k <= n; k++)); do
            [ -n "$STOP" ] || wait "${pids[k]}"
            c=$?
            # A signal cuts either wait short, so wait again until none does.
            [ -z "$STOP" ] || until wait; do :; done
            [ "$RC" -ne 0 ] || RC=$c
            printf '\n== %sprocess %s of %s\n' "$3" "$k" "$n"
            cat "$out$k"
            cat "$out$k.log" >>"$LOG"
        done
    }
    deal_main() {
        mapfile -t UNITS < <(printf '%s\n' "${PACK[@]}" | sed -n "s/^$(($1 - 1)) //p")
        mapfile -t OTHERS < <(printf '%s\n' "${PACK[@]}" | grep -v "^$(($1 - 1)) " | sed -n 's/^[0-9]* \(.*::.*\)/--deselect=\1/p')
        compass_own "$([ "$1" -eq 1 ] || printf .shard%s "$1")" "$LOGS/t$1"
    }
    deal_compile() {
        UNITS=(--compile "${COMPILE_RUN[@]}")
        SHARE=$1/$COMPILE_JOBS
        compass_own ".compile$1" "$LOGS/tc$1"
    }
    # The report path pytest would take from PYTEST_ADDOPTS and the caller's
    # arguments, expanded as pytest expands it, goes last in ARGS, where it wins.
    REPORT=$(python -c '
import argparse, os, shlex, sys
p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
p.add_argument("--junitxml", "--junit-xml", default="")
args = shlex.split(os.environ.get("PYTEST_ADDOPTS", "")) + sys.argv[1:]
path = p.parse_known_args(args)[0].junitxml
print(os.path.expanduser(os.path.expandvars(path)))
' "${ARGS[@]}")
    [ -z "$REPORT" ] || ARGS+=(--junitxml="$REPORT")
    # The cc-traces smoke replays turns longer than the slice model's context,
    # so in the GPU container it runs alone, as gate_gpu.sh runs it.
    SMOKE=tests/compass/test_cctraces_sim_smoke.py
    MAIN=() OTHERS=() ALONE= k=0
    for f in "${RUN[@]}"; do
        if [ -n "$GPU" ] && [ "$f" = "$SMOKE" ]; then
            ALONE=1
        elif printf '%s\n' "${ALONE_FILES[@]}" | grep -qxF -- "$f"; then
            k=$((k + 1))
            compass_own ".alone$k" "$LOGS/ta$k"
            run_tests --alone "$f"
        elif printf '%s\n' "${COMPILE_RUN[@]}" | grep -qxF -- "$f"; then
            :
        else
            MAIN+=("$f")
        fi
    done
    # The other selected files run as JOBS processes, never more than the units
    # gate_units.py prices them as, dealt by cpu_gate_durations.txt as
    # gate_cpu.sh deals its own (_lib.sh, compass_pack). Process 1 prints as it
    # runs, the others' output follows. A caller's --junitxml or --basetemp path
    # is process 1's; process k writes <path>.shard<k>, the k-th file run alone,
    # the smoke included, <path>.alone<k>, and tests/compile_only process k
    # <path>.compile<k>. More than one of the JOBS processes can run cargo in
    # atom/mesh (_lib.sh, compass_cargo_serial).
    if [ "${#MAIN[@]}" -gt 0 ]; then
        PACKED=$(compass_pack "$ROOT/scripts/compass/cpu_gate_durations.txt" "$JOBS" "${MAIN[@]}") ||
            finish 94 "gate_units.py could not price the selected files by cpu_gate_durations.txt; the files outside cpu_gate_alone.txt were not run"
        mapfile -t PACK <<<"$PACKED"
        # A unit goes to an empty process while there is one, so those used are 0..JOBS-1.
        JOBS=$(cut -d' ' -f1 <<<"$PACKED" | sort -u | wc -l)
        [ "$JOBS" -eq 1 ] || [ ! -r "$ROOT/atom/mesh/Cargo.toml" ] ||
            compass_cargo_serial "$LOGS" "$ROOT/atom/mesh" || finish $? "$WHY; the files outside cpu_gate_alone.txt were not run"
        run_jobs "$JOBS" deal_main ""
    fi
    if [ "${#COMPILE_RUN[@]}" -gt 0 ] && [ -z "$STOP" ]; then
        run_jobs "$COMPILE_JOBS" deal_compile "$COMPASS_COMPILE_SUITE, "
        [ "$RC" -ne 0 ] || [ "$(sort -u "$LOGS/cases" | wc -l)" -eq 1 ] ||
            finish 94 "the $COMPASS_COMPILE_SUITE processes did not collect the same cases in one order, so some may not have run"
    fi
    if [ -n "$ALONE" ]; then
        compass_own .alone1 "$LOGS/ta1"
        PYTHONPATH=$ROOT/compass_harness:$PYTHONPATH ATOM_COMPASS_SLICE_MODEL=${ATOM_COMPASS_CCTRACES_MODEL:-} \
            run_tests "$SMOKE"
    fi
    # skipped: the files the SKIPPED lines on stdin name. A skip line names the
    # file and line that raised it. One outside any function in a test file the
    # change did not select is that file's module-level skip, taken because it
    # was collected only to be deselected, and is dropped. One inside a function
    # is a helper a selected test called, and is kept wherever it lives; a
    # fixture's skip names the test that asked for it.
    skipped() {
        python -c '
import ast, re, sys
run = set(sys.argv[1:])
for line in sys.stdin:
    path, n = re.match(r"SKIPPED (?:\[\d+\] )?([^:]*):?(\d+)?", line).groups()
    test = re.fullmatch(r"tests/(.*/)?(test_[^/]*|[^/]*_test)\.py", path)
    if path in run or not test or not n or any(
        isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))
        and d.lineno <= int(n) <= d.end_lineno
        for d in ast.walk(ast.parse(open(path).read()))
    ):
        print(path)
' "${RUN[@]}" | sort -u
    }
    [ "$RC" -eq 0 ] || finish "$RC" "pytest failed; the FAILED and ERROR lines above name the tests"
    CARGO=$(grep -E "$COMPASS_CARGO_SKIP" "$LOG" | skipped)
    [ -z "$CARGO" ] || finish 96 "$(tr '\n' ' ' <<<"$CARGO")skipped, cargo cannot resolve atomesh's crates here; see scripts/compass/README.md"
    # A selected file none of whose tests ran, one of them for want of a GPU, gets
    # a SKIPPED line of its own: pytest's names the helper that raised the skip.
    # The junit reports name the file, a module-level skip's under `name`. A skip's
    # text is `path:line: reason`, or `(path, line, reason)` at module level.
    python - "$LOGS" "${RUN[@]}" >>"$LOG" <<'PY' || finish 94 "a junit report could not be read; see above"
import glob, re, sys
import xml.etree.ElementTree as ET

logs, *run = sys.argv[1:]
cases = [c for x in glob.glob(logs + "/*.xml") for c in ET.parse(x).iter("testcase")]
for path in run:
    module = path[: -len(".py")].replace("/", ".") + "."
    skips = [
        c.find("skipped")
        for c in cases
        if ((c.get("classname") or c.get("name")) + ".").startswith(module)
    ]
    ran = any(s is None or s.get("type") == "pytest.xfail" for s in skips)
    reason = r"(:|, )\d+[:,] .*\bGPUs?\b"
    if not ran and any(re.search(reason, s.text, re.S) for s in skips):
        print(f"SKIPPED {path}: every test skipped, for want of a driver")
PY
    if [ -n "$NO_DRIVER_RUN" ]; then
        printf 'driver-run: skips accepted on %s, whose nodes hold no inputs\n' "$ARCH"
    else
        # CUT matches each input this run set: in the CPU container, a skip
        # whose reason names none but those had its inputs and fails the run.
        # One whose reason, past the path, names a driver did not have it there.
        CUT= MISS=$COMPASS_DRIVER_RUN_SKIP
        [ -n "$GPU" ] || MISS+='|^SKIPPED \S+ \S+ .*\bdriver\b'
        if [ -z "$GPU" ] && [ "${#GATE_INPUTS[@]}" -gt 0 ]; then
            CUT="$(IFS='|'; printf '%s' "${GATE_INPUTS[*]}")|needs atomesh|atomesh on PATH"
        fi
        while IFS= read -r f; do
            NEED+=("$f: a test skipped for want of a driver or of gate_gpu.sh's driver-run inputs")
        done < <(sed -E "${CUT:+s/$CUT/<set>/g}" "$LOG" | grep -E "$MISS" | skipped)
        HAD=$(sed -E "${CUT:+s/$CUT/<set>/g}" "$LOG" | grep -E '^SKIPPED .*<set>' |
            grep -vE "$MISS" | skipped)
        [ -z "$HAD" ] || finish 92 "$(tr '\n' ' ' <<<"$HAD")skipped with the inputs COMPASS_GATE_INPUTS sets; see the SKIPPED lines above"
    fi
fi

if [ "${#NEED[@]}" -gt 0 ]; then
    printf 'not run here:\n' >&2
    printf '  %s\n' "${NEED[@]}" >&2
    if [ -n "$GPU" ] && printf '%s\n' "${NEED[@]}" | grep -q "driver-run inputs$"; then
        finish 92 "a driver-run test skipped in the GPU container: ${NEED[*]%%: *}; set every driver-run input gate_gpu.sh names"
    fi
    finish 98 "${#NEED[@]} file(s) not run here: ${NEED[*]%%: *}; see 'not run here' above"
fi
finish 0
