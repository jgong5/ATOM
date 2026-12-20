#!/bin/bash
# kfd.sh FILE: on the node's host, append every 5 s each KFD process's evicted_ms per GPU, as
# `validate.stalls --kfd` reads them: wall time, pid, stats node, cumulative evicted_ms (tabs).
# Runs until killed.
F=$1
while :; do
    t=$(date +%s.%N)
    for f in /sys/class/kfd/kfd/proc/*/stats_*/evicted_ms; do
        [ -r "$f" ] || continue
        v=$(cat "$f" 2> /dev/null) || continue
        p=${f#/sys/class/kfd/kfd/proc/}
        printf '%s\t%s\t%s\t%s\n' "$t" "${p%%/*}" "$(basename "$(dirname "$f")")" "$v"
    done >> "$F"
    sleep 5
done
