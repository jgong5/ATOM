#!/bin/bash
# flydsl_keep.sh NAME: on an AAC node, copy the FlyDSL builds in #5384's running container NAME's aiter tree to
# the node's N/aiter_flydsl_cache, which ctr.sh mounts into later GPU containers there (merging into what is
# there: a build already kept is left as it is). Run before a lease's containers are removed.
set -eu
N=/media/NVME/var/tmp/$USER/5384 F=/media/NVME/var/tmp/$USER/5384/aiter_flydsl_cache
mkdir -p "$F"
podman exec "$1" tar -C /app/aiter-test/aiter/jit/flydsl_cache -cf - . | tar -C "$F" --skip-old-files -xf -
echo "$(hostname -s): $(find "$F" -type f | wc -l) FlyDSL files kept in $F"
