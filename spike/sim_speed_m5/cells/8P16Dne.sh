# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# 8P16Dne: spike/cells/8P16D.sh with ATOM_PD_EARLY_HANDOFF=0 on both sides, as the record's ATOM ran: r8 (x8_c1228_r8)
# was recorded before ATOM's early handoff (ROCm/ATOM#3773 11-30, default on from #3976 12-02), so its environment
# names no such variable, and a run file built from it at a tree with Compass's early-handoff port (18b6fba2f, 12-14)
# reads the variable's default, on (`drive.runfile.answers_early`). jgong5/ATOM#5153's factor run. POINT: c1228.
. "$(dirname "${BASH_SOURCE[0]}")/8P16D.sh"
export ATOM_PD_EARLY_HANDOFF=0 PREFILL_ENV="$PREFILL_ENV ATOM_PD_EARLY_HANDOFF=0" DECODE_ENV="$DECODE_ENV ATOM_PD_EARLY_HANDOFF=0"
