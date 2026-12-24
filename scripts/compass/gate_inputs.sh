#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# The inputs gate_inputs.txt lists: each a model's config and tokenizer, no weight.
#
#   gate_inputs.sh build DIR   writes each input under DIR/<repository>: each
#                              file its line lists, at its revision (hf download),
#                              and, where those files hold the shard index, each
#                              shard it names as its header alone
#                              (compass/engines/atom/drive/shard_headers.py).
#                              An input already built from its line is kept, so a
#                              rerun resumes; one built from another is rebuilt.
#   gate_inputs.sh check DIR   prints <variable>=DIR/<repository> for each input,
#                              or exits 1, naming on stderr each input DIR holds
#                              unbuilt, built from another line, or lacking a
#                              listed file or a shard header.
#
# An input's .compass-input stamp holds the line it was built from. It is
# written last, so an input whose build stopped is unbuilt.
set -uo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
STAMP=.compass-input

[ $# -eq 2 ] && [[ $1 =~ ^(build|check)$ ]] || {
    printf 'usage: %s build|check DIR\n' "$0" >&2
    exit 2
}
VERB=$1
[ "$VERB" = check ] || mkdir -p "$2" || exit 1
DIR=$(cd -- "$2" 2>/dev/null && pwd) || {
    printf 'gate_inputs: %s is not a directory\n' "$2" >&2
    exit 1
}

# py ARG...: python3 run from /, this tree's atom first, so neither the
# caller's directory nor its PYTHONPATH picks another checkout's.
py() { (cd / && PYTHONPATH=$ROOT python3 "$@"); }

# LINES: one input a line, its words single-spaced, as its stamp holds it. A
# line that is not `<variable> <owner>/<name> <commit sha> <file>...` refuses.
LINES=()
while IFS= read -r raw; do
    read -ra W <<<"${raw%%#*}"
    [ "${#W[@]}" -gt 0 ] || continue
    [ "${#W[@]}" -ge 4 ] && [[ ${W[0]} =~ ^[A-Z][A-Z0-9_]*$ ]] &&
        [[ ${W[1]} =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] &&
        [[ ${W[2]} =~ ^[0-9a-f]{40}$ ]] || {
        printf 'gate_inputs: gate_inputs.txt: not <variable> <owner>/<name> <commit sha> <file>...: %s\n' "$raw" >&2
        exit 2
    }
    LINES+=("${W[*]}")
done < <(tr -d '\r' <"$HERE/gate_inputs.txt")

# fetch REPO REVISION DEST FILE...: each FILE of REPO at REVISION into DEST,
# then each shard header its index names, where DEST holds one.
fetch() {
    local repo=$1 revision=$2 dest=$3 f
    shift 3
    HF_HUB_DISABLE_PROGRESS_BARS=1 hf download "$repo" "$@" --revision "$revision" \
        --local-dir "$dest" >/dev/null || return 1
    # hf download's own record of the download, which nothing here reads.
    rm -rf "$dest/.cache"
    for f; do
        [ -f "$dest/$f" ] || {
            printf 'gate_inputs: %s at %s has no %s\n' "$repo" "$revision" "$f" >&2
            return 1
        }
    done
    [ ! -f "$dest/model.safetensors.index.json" ] ||
        py -m compass.engines.atom.drive.shard_headers "$dest" --repo "$repo" --revision "$revision"
}

if [ "$VERB" = build ]; then
    for line in "${LINES[@]}"; do
        read -ra W <<<"$line"
        dest=$DIR/${W[1]}
        if [ "$(cat "$dest/$STAMP" 2>/dev/null)" = "$line" ]; then
            printf 'kept:  %s\n' "$dest"
            continue
        fi
        rm -rf "$dest" && mkdir -p "$dest" && fetch "${W[1]}" "${W[2]}" "$dest" "${W[@]:3}" || exit 1
        printf '%s\n' "$line" >"$dest/$STAMP" || exit 1
        printf 'built: %s, %s bytes\n' "$dest" "$(du -sb "$dest" | cut -f1)"
    done
    printf 'total: %s bytes in %s\n' "$(du -sb "$DIR" | cut -f1)" "$DIR"
    exit 0
fi

OUT=() BAD=() DESTS=()
for line in "${LINES[@]}"; do
    read -ra W <<<"$line"
    dest=$DIR/${W[1]}
    OUT+=("${W[0]}=$dest")
    if ! built=$(cat "$dest/$STAMP" 2>/dev/null); then
        BAD+=("${W[0]}: $dest is unbuilt, it has no $STAMP")
    elif [ "$built" != "$line" ]; then
        BAD+=("${W[0]}: $dest was built from another line of gate_inputs.txt: $built")
    else
        DESTS+=("${W[0]}=$dest")
        for f in "${W[@]:3}"; do
            [ -f "$dest/$f" ] || BAD+=("${W[0]}: $dest lacks $f")
        done
    fi
done
# Each shard header, read as ATOM's quantization config reads it.
if [ "${#DESTS[@]}" -gt 0 ]; then
    ERR=$(mktemp) || exit 1
    trap 'rm -f "$ERR"' EXIT
    LACK=$(py -c 'import sys
from compass.engines.atom.drive.shard_headers import missing
for given in sys.argv[1:]:
    var, _, dest = given.partition("=")
    if shards := missing(dest):
        print(f"{var}: {dest} lacks the safetensors header of {len(shards)} shard(s), first {shards[0]}")' "${DESTS[@]}" 2>"$ERR") ||
        LACK="the shard headers could not be read: $(tail -1 "$ERR")"
    [ -z "$LACK" ] || mapfile -t -O "${#BAD[@]}" BAD <<<"$LACK"
fi
if [ "${#BAD[@]}" -gt 0 ]; then
    printf 'gate_inputs: %s\n' "${BAD[@]}" >&2
    exit 1
fi
printf '%s\n' "${OUT[@]}"
