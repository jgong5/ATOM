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
with the mono step begin, called again from its contract, and its mono
layers launch from the launchers, which take the fields their kernels read.
"""

from child_stderr import last_line
from test_capture_mono_step_launches import _trace

#: The prefill side's engine arguments at DEPA2, and the decode it traces.
PRODUCER = '{"kv_role":"kv_producer","kv_connector":"mooncake"}'
P_ARGS = (
    "--kv_cache_dtype fp8 --index-cache-dtype fp8"
    " --enable-dp-attention --enable-expert-parallel"
    f" --method dspark --num-speculative-tokens 5 --kv-transfer-config {PRODUCER}"
)
P_SIDE = f"--width 1 -- {P_ARGS}"


def test_a_producer_s_mono_dummy_decode_traces_through_its_mono_layers(tmp_path):
    """Before the capture took the window ids as checked, the first untraced
    step raised `GuardOnDataDependentSymNode` at their check; before a step
    begin's replay took its scratch ranges as rebuilt, the traced step
    stopped at `step_begin`, which did not rebuild from its contract; before
    the launchers, it stopped by name at `V41MonoDecodeRunner._layer`, which
    took the step and the RoPE."""
    done = _trace(tmp_path, 2, P_SIDE)

    log = done.stdout + done.stderr
    assert "V4.1 mono decode on" in log, log[-4000:]
    assert done.returncode == 0, last_line(done.stderr)
    assert "published" in done.stdout, done.stdout[-4000:]
