#!/bin/bash
# pin.sh PGID CPUS NAME LOG DONE: on an AAC node, until LOG holds DONE: every 30 s, each process of process group PGID
# and of container NAME (its host pids) pinned to CPUS (taskset -a) at nice 10. AAC enforces no job cpuset. From
# #5684's pin5684.sh.
PG=$1 CPUS=$2 NAME=$3 LOG=$4 DONE=$5
while ! grep -q "$DONE" "$LOG" 2>/dev/null; do
    for p in $(pgrep -g "$PG") $(podman top "$NAME" hpid 2>/dev/null | tail -n +2); do
        [ "$(ps -o ni= -p $p 2>/dev/null | tr -d ' ')" = 10 ] || renice -n 10 -p $p > /dev/null 2>&1
        taskset -a -cp "$CPUS" $p > /dev/null 2>&1
    done
    sleep 30
done
