# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# DPA4g (jgong5/ATOM#5151 spike): DPA4 with the per-run flag --rare-full-gc (compass.core.runfile.RARE_FULL_GC): every
# simulated process's generation-2 collection threshold raised (run.rare_full_gc), as the 8P16D cell runs.
. "$(dirname "${BASH_SOURCE[0]}")/DPA4.sh"
serve() {
  HF_HUB_OFFLINE=1 "$T/scripts/compass/compass" run --rare-full-gc --step-linear "$STEP" --host-laws "$HOST" --device mi355x \
    --ptl disabled --store "$STORE" --out "$1" -- --model "$MODEL" "${ARGS[@]}"
}
