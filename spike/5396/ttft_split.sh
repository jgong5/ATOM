#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# ttft_split.sh: serves SGLang TP1, TP2 and DP2 with mvp.sh, one after another,
# and splits DP2's summed TTFT over TP2's into DP2/TP1 (routing and the
# controller's hop) and TP1/TP2 (a step priced on one device).
#
# Runs on the docker host. Takes mvp.sh's environment: MODEL and TRACES, and
# MVP_CONTAINER, OUT and the rest. OUT gets each serve's directory, tp1, tp2
# and dp2.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export MVP_CONTAINER=${MVP_CONTAINER:-compass_mvp_sglang}
out=${OUT:-$(mktemp -d)}
for config in tp1 tp2 dp2; do
    echo "== mvp.sh sglang $config"
    OUT=$out/$config "$here/../../scripts/compass/acceptance/mvp.sh" sglang "$config"
done
cd "$out"
tar -c {tp1,tp2,dp2}/run{1,2}/{run.json,server.log,artifacts/profile_export.jsonl} |
    docker exec -i -w / "$MVP_CONTAINER" python3 "$here/ttft_split.py"
