#!/bin/bash
# cx.sh NAME CMD...: run CMD in this spike's container NAME from /, PYTHONPATH the pinned tree T,
# under Cell A's environment (AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1) and no other:
# a trace keys its graphs by the performance environment, which a reader must match.
H=/shared/amdgpu/home/$USER T=${T:-/shared/amdgpu/home/$USER/agent_team/trees/5075@2169599ae/ATOM}
exec podman exec -w / -e PYTHONPATH="$T" -e T="$T" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 "$1" "${@:2}"
