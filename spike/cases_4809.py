# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4809, never lands: the topologies the brief names that no scenario
case at the tip runs, each built from the tip's helpers and checks exactly as
its nearest existing case is.

- ``tp4``: `test_tp_slice`'s TP2 case at ``-tp 4``.
- ``ep``, ``ep_dp``, ``tbo``: #3979's `test_moe_scenario` forms, level 0
  (Qwen3-30B-A3B's config in `ATOM_COMPASS_MOE_MODEL`; ``ep_dp`` is EP under
  DP-attention, where MoRI carries the tokens).
- ``cell_t``: #4370's cell T, that ``ep`` form at ``-tp 4``, DP 1.
- ``cell_p``: #4370's cell P, `test_tp_slice`'s P/D case with the prefill at
  ``-tp 2`` and the decode at ``-tp 4``.
"""

import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
for p in (TREE / "tests" / "compass", TREE / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pytest  # noqa: E402
import test_dp_slice  # noqa: E402
from test_dp_slice import (  # noqa: E402, F401
    MAX_TOKENS,
    device_classes_put_back,
    run_dp_slice,
)
from test_pd_slice import run_pd  # noqa: E402
from test_vertical_slice import MAX_TOKENS as ONE_REQUEST  # noqa: E402

from atom.compass.detect.scenario import check_run  # noqa: E402

MOE = os.environ.get("ATOM_COMPASS_MOE_MODEL")
DPA_EP = ["-tp", "2", "--enable-dp-attention", "--enable-expert-parallel"]
#: Each form: its model (None: the slice model), the server's flags, its DP
#: ranks and the environment its runs add.
FORMS = {
    "tp4": (None, ["-tp", "4"], 1, {}),
    "ep": (MOE, ["-tp", "2", "--enable-expert-parallel"], 1, {}),
    "ep_dp": (MOE, DPA_EP, 2, {}),
    "tbo": (MOE, [*DPA_EP, "--enable-tbo"], 2, {"ATOM_TBO_PREFILL_MIN_TOKENS": "0"}),
    "cell_t": (MOE, ["-tp", "4", "--enable-expert-parallel"], 1, {}),
}


@pytest.mark.parametrize("form", list(FORMS))
def test_form(form, tmp_path, monkeypatch):
    model, flags, dp, env = FORMS[form]
    if model:
        monkeypatch.setattr(test_dp_slice, "MODEL", model)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runs = [run_dp_slice(tmp_path / s, s, flags, dp) for s in ("1", "2")]
    failed = check_run(
        [r["out"] for r in runs],
        MAX_TOKENS,
        [line for _, line in runs[0]["events"]],
        {"engine": runs[0]["out"] / "parity"},
    )
    assert not failed, "\n".join(failed)


def test_cell_p(tmp_path, monkeypatch):
    monkeypatch.setenv("PREFILL_ARGS", "-tp 2")
    monkeypatch.setenv("DECODE_ARGS", "-tp 4")
    runs = [run_pd(tmp_path / s, s) for s in ("1", "2")]
    parity = runs[0]["out"] / "parity"
    failed = check_run(
        [r["out"] for r in runs],
        [ONE_REQUEST],
        [line for _, line in runs[0]["events"]],
        {"engine-P": parity / "prefill", "engine-D": parity / "decode"},
    )
    assert not failed, "\n".join(failed)
