#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# mvp_env.sh vllm|sglang: starts the engine's pinned ROCm image, detached and
# with no GPU device, as the container MVP_CONTAINER names (default
# compass_mvp_<engine>), with this tree mounted at its own path, and installs
# compass and compass_harness editable from the tree, with aiperf at the
# harness's pinned commit, into the engine's Python. No package the image
# ships changes version. MVP_RUN_ARGS, a word list, is added to `docker run`.
#
# Where jgong5/<engine> has a branch `compass`, the Python files it changes
# since the engine's release tag are copied over the installed engine package,
# and a change to the repository's own tests is skipped. Any other change (a file
# that is not Python, outside the package, or deleted) stops the script, naming
# the file.
#
# Runs on the docker host, which needs git and access to github.com. Ends with
# `import compass, compass_harness` in the container and prints
# MVP_ENV_RC=<rc> CONTAINER=<name>, exiting with <rc>. A container of that name
# already present is refused, never replaced.
set -euo pipefail

engine=${1:-}
name=${MVP_CONTAINER:-compass_mvp_$engine}
work=$(mktemp -d)
trap 'rc=$?; rm -rf "$work"; echo "MVP_ENV_RC=$rc CONTAINER=$name"; exit $rc' EXIT
case $engine in
vllm)
    image=vllm/vllm-openai-rocm:v0.35.0@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7
    upstream=https://github.com/vllm-project/vllm tag=v0.35.0 src=vllm/ tests=tests/
    ;;
sglang)
    image=lmsysorg/sglang:v1.0.0-rocm724-mi30x@sha256:b1284dbf87da3bbdc38937d84d19e4dbe8d2da1247496ccc9ee3d7401b17ed9b
    upstream=https://github.com/sgl-project/sglang tag=v1.0.0 src=python/sglang/ tests=test/
    # At each start the image tries for 10 s to install the Rust prefix cache's toolchain; a
    # start that finds it half installed can fail. Python's needs none.
    MVP_RUN_ARGS="-e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python ${MVP_RUN_ARGS:-}"
    ;;
*)
    echo "usage: $0 vllm|sglang" >&2
    exit 2
    ;;
esac
fork=https://github.com/jgong5/$engine
root=$(cd "$(dirname "$0")/../../.." && pwd)

fail() {
    echo "mvp_env: $*" >&2
    exit 1
}

[ -z "$(docker ps -aq --filter "name=^${name}\$")" ] || fail "a container named $name exists"

# The fork's change, checked before any container starts.
heads=$(git ls-remote --heads "$fork" compass) || fail "cannot read $fork"
if [ -n "$heads" ]; then
    git -C "$work" init -q repo
    git -C "$work/repo" fetch -q --depth 1 "$upstream" "refs/tags/$tag:refs/tags/$tag"
    git -C "$work/repo" fetch -q --depth 1 "$fork" compass
    mkdir "$work/overlay"
    git -C "$work/repo" diff --no-renames --name-status "$tag" FETCH_HEAD >"$work/changed"
    while read -r status path; do
        [[ $path != "$tests"* ]] || continue
        rel=${path#"$src"}
        [[ $status == [AM] && $path == "$src"* && $path == *.py ]] ||
            fail "$fork compass changes $path ($status), which is not a Python file of the $engine package"
        mkdir -p "$work/overlay/$(dirname "$rel")"
        git -C "$work/repo" show "FETCH_HEAD:$path" >"$work/overlay/$rel"
        echo "overlay: $path"
    done <"$work/changed"
fi

# The container runs as root: bytecode is cached outside the mounted tree. A TP
# serve's workers talk over shared memory, past docker's 64 MiB default.
# shellcheck disable=SC2086 # MVP_RUN_ARGS is a word list
docker run -d --name "$name" -v "$root:$root" -e PYTHONPYCACHEPREFIX=/tmp/compass_pycache \
    --shm-size 4g ${MVP_RUN_ARGS:-} --entrypoint sleep "$image" infinity
run_in() { docker exec -w / "$name" "$@"; }
if [ -n "$heads" ]; then
    pkg=$(run_in python3 -c "import importlib.util as u; print(u.find_spec('$engine').submodule_search_locations[0])")
    docker cp "$work/overlay/." "$name:$pkg/"
fi

# aiperf pins older releases of packages the images ship, and vLLM's Python is
# past its range, so it goes in without its dependencies, as in the gate
# containers. A requirement of the three that is not installed is added as its
# distribution declares it, constrained to keep the image's own versions.
aiperf=$(sed -n 's/^ *"\(aiperf @ [^"]*\)".*/\1/p' "$root/compass_harness/pyproject.toml")
run_in python3 -m pip list --format=freeze >"$work/image.txt"
docker cp "$work/image.txt" "$name:/tmp/compass_mvp_constraints.txt"
run_in python3 -m pip install -q --no-deps --ignore-requires-python \
    -e "$root/compass" -e "$root/compass_harness" "$aiperf"
missing=$(run_in python3 -c '
import importlib.metadata as md
from packaging.requirements import Requirement
for dist in ("aiperf", "compass-sim", "compass-harness"):
    for req in map(Requirement, md.requires(dist) or []):
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            md.distribution(req.name)
        except md.PackageNotFoundError:
            req.marker = None
            print(req)
')
if [ -n "$missing" ]; then
    mapfile -t reqs <<<"$missing"
    printf 'missing: %s\n' "${reqs[@]}"
    run_in python3 -m pip install -q -c /tmp/compass_mvp_constraints.txt "${reqs[@]}"
fi
run_in chown -R "$(id -u):$(id -g)" "$root/compass_sim.egg-info" "$root/compass_harness/compass_harness.egg-info"
run_in python3 -c "import compass, compass_harness"
