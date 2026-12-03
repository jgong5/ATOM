# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass trace ops` on DeepSeek-V4.1-Flash with its mono decode on, at the
deployment V4.1's high-interactivity (hi) path serves: gfx950, TP4, DSpark's
five drafts, a bf16 KV cache and the FP4 index cache.

Five of V4.1's mono functions take the forward's `BatchStep` and launch a
kernel, so each would be a leaf holding the step, whose numpy fields no
contract holds: the capture would refuse it by name. A launch the capture
reaches must pass its kernel the step's fields instead, so the capture
refuses none of the five.
"""

from test_capture_v41_flash import traced

#: The hi path's deployment (`hi_gate.refusal`), at one request: a decode of
#: six rows, a width the hi path serves.
HI = (
    "--width 1 -- --kv_cache_dtype bf16 --index-cache-dtype fp4"
    " --method dspark --num-speculative-tokens 5 --max-model-len 65536"
)
MONO = "atom.models.deepseek_v41.mono"
#: The mono functions that take the forward's step and launch a kernel: the
#: hi runner's ring invalidation, begin-step and end-step, its in-graph
#: post-verify, and the step metadata ATOM's own mono decode writes.
STEP_LAUNCHES = (
    f"{MONO}.hi_runner:HiLayers.invalidate",
    f"{MONO}.hi_runner:HiLayers.begin_step",
    f"{MONO}.hi_runner:HiLayers._end_step",
    f"{MONO}.round.post_verify:PostVerify.launch",
    f"{MONO}.step_meta:write_step_meta",
)


def test_a_mono_capture_refuses_no_launch_for_the_step_it_takes(tmp_path_factory):
    [(done, _)] = traced(tmp_path_factory, (HI, "gfx950", ""))

    log = done.stdout + done.stderr
    assert "V4.1 mono decode on" in log, log[-4000:]
    # A capture that stops names the leaf it refused on its last line.
    refusal = done.stderr.strip().splitlines()[-1] if done.returncode else ""
    refused = [
        name
        for name in STEP_LAUNCHES
        if refusal.startswith(f"compass trace ops: {name} ")
    ]
    assert not refused, refusal
