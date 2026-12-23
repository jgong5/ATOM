# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass trace ops` on DeepSeek-V4.1-Flash as a P/D run's prefill side
traces its decode, its mono decode on: TP2 with DP attention and expert
parallelism, DSpark, an FP8 KV cache, a Mooncake producer, at gfx950.

A producer's decode verifies no draft, so a P rank's one-row decode (its DP
dummy step, `decode B=1 V=0`) runs eagerly through the mono runner's draft
context launch, which checks the cache's window layer ids by their values the
first time it meets the cache. Under the capture those ids are a fake
tensor's: the capture takes them as checked. The traced step then begins
with the mono step begin, called again from its contract, and stops by name
at the first mono runner launch that takes the step itself.
"""

from child_stderr import last_line
from test_capture_mono_step_launches import _trace

#: The prefill side's engine arguments at DEPA2, and the decode it traces.
PRODUCER = '{"kv_role":"kv_producer","kv_connector":"mooncake"}'
P_SIDE = (
    "--width 1 -- --kv_cache_dtype fp8 --index-cache-dtype fp8"
    " --enable-dp-attention --enable-expert-parallel"
    f" --method dspark --num-speculative-tokens 5 --kv-transfer-config {PRODUCER}"
)
#: The mono runner's layer launch, which takes the step and the rope.
LAYER = "atom.models.deepseek_v41.mono.runner:V41MonoDecodeRunner._layer"


def test_a_producer_s_mono_dummy_decode_stops_by_name_at_the_mono_layer_launch(
    tmp_path,
):
    """Before the capture took the window ids as checked, the first untraced
    step raised `GuardOnDataDependentSymNode` at their check; before a step
    begin's replay took its scratch ranges as rebuilt, the traced step
    stopped at `step_begin`, which did not rebuild from its contract."""
    done = _trace(tmp_path, 2, P_SIDE)

    log = done.stdout + done.stderr
    assert "V4.1 mono decode on" in log, log[-4000:]
    assert done.returncode and "published" not in done.stdout
    refusal = last_line(done.stderr)
    assert refusal.startswith(
        f"compass trace ops: {LAYER} has no contract a graph can hold: "
    ), refusal
