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
tensor's: the capture takes them as checked, and the launch is the step's.
"""

import json
import re

from child_stderr import last_line
from test_capture_ir import _ops
from test_capture_mono_step_launches import _trace

from atom.compass.artifacts import ArtifactStore, Kind, Topology

#: The prefill side's engine arguments at DEPA2, and the decode it traces.
PRODUCER = '{"kv_role":"kv_producer","kv_connector":"mooncake"}'
P_SIDE = (
    "--width 1 -- --kv_cache_dtype fp8 --index-cache-dtype fp8"
    " --enable-dp-attention --enable-expert-parallel"
    f" --method dspark --num-speculative-tokens 5 --kv-transfer-config {PRODUCER}"
)
DUMMY = "decode B=1 V=0"
#: The draft context launch the mono runner calls in the step's draft-KV pass.
LAUNCH = "atom.models.deepseek_v41.mono.draft_ctx_launch:MonoDraftContext.launch"


def test_a_producer_s_dummy_decode_traces_through_the_mono_draft_context_launch(
    tmp_path,
):
    """Before the capture took the ids as checked, the first untraced step
    stopped the trace: `GuardOnDataDependentSymNode` at the ids' check."""
    done = _trace(tmp_path, 2, P_SIDE)

    log = done.stdout + done.stderr
    assert "V4.1 mono decode on" in log, log[-4000:]
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert done.returncode == 0 and tokens, last_line(done.stderr)
    store, rank = ArtifactStore(str(tmp_path / "store")), Topology().ranks()[0]
    graphs = {}
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        graphs[graph["structure"].rsplit(" eager", 1)[1].strip()] = graph
    assert {graph["shape"] for graph in graphs.values()} == {DUMMY}
    # The draft-KV pass runs the launch: the mono step's, not the original path.
    names = [op["op"] for op in _ops(graphs["draft kv"]["region"])]
    assert names.count(LAUNCH) == 1, names
