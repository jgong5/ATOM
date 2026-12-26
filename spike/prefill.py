# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6039: prefill.py {alone OUT | step OUT MODEL LADDER}, in ATOM's image, one MI308X card.

alone: `aiter.flash_attn_varlen_func` with the arguments of `PagedAttentionImpl.prefill_attention`, by itself.
step: ATOM's whole prefill step on MODEL with random weights; LADDER is its capture sizes. rank4/, beside a Qwen3 tokenizer, is
what one of Qwen3-8B's four TP4 ranks computes, as one TP1 engine: all its step but the all-reduces.
An empty request appended to a launch adds no work: it only moves which shader engine each workgroup runs on.
"""
import glob, json, random, sys, time

import torch

MODE, OUT = sys.argv[1:3]
MIXES = [(9700,), (4850, 4850), (9000, 700), (700, 9000), (15684, 700), (6000, 3700), (3233, 3233, 3234),
         (6000, 3000, 700), (700, 3000, 6000), (9000, 350, 350), (2425,) * 4, (4500, 350, 4500, 350), (4500, 4500, 350, 350),
         (350, 4500, 350, 4500), (8650, 350, 350, 350), (1940,) * 5, (2883, 350) * 3, (2883,) * 3 + (350,) * 3,
         (1386,) * 7, (2075, 350) * 4, (2075,) * 4 + (350,) * 4]


def stopped():
    """Milliseconds the driver has kept queues of the container's one card stopped, every process on it together."""
    for node in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/gpu_id"):
        try: card = int(open(node).read()) or card
        except (PermissionError, UnboundLocalError): pass  # another card, or a CPU
    return lambda: sum(int(open(f).read()) for f in glob.glob(f"/sys/class/kfd/kfd/proc/*/stats_{card}/evicted_ms"))


def alone():
    import aiter

    def call(heads, kv, dim, mix):
        x = [torch.randn(sum(mix), n, dim, device="cuda", dtype=torch.bfloat16) for n in (heads, kv, kv)]
        cu = torch.tensor([0, *torch.tensor(mix).cumsum(0)], device="cuda", dtype=torch.int32)
        def run(cu=cu):
            return aiter.flash_attn_varlen_func(*x, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(mix), max_seqlen_k=max(mix), min_seqlen_q=0,
                                                dropout_p=0.0, softmax_scale=dim**-0.5, causal=True, window_size=(-1, -1, 0), sink_ptr=None)
        return run, torch.cat((cu, cu[-1:]))

    halted = stopped()
    with open(OUT, "w") as out:
        # Qwen3-8B's 32 heads over 4, 2 and 1 ranks; Qwen3.8-27B's 24
        for heads, kv, dim in ((8, 2, 128), (16, 4, 128), (32, 8, 128), (24, 4, 256)):
            calls = {}
            for mix in MIXES:
                run, more = call(heads, kv, dim, mix)
                assert torch.equal(run(), run(more)), "the empty request changed the output"
                calls[mix, 0], calls[mix, 1] = run, lambda run=run, more=more: run(more)
            for turn in range(21):  # the first is not kept
                for (mix, empty), f in random.sample(list(calls.items()), len(calls)):
                    torch.cuda.synchronize()
                    before, a, b = halted(), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); f(); b.record(); b.synchronize()
                    if turn: print(json.dumps([heads, dim, mix, empty, a.elapsed_time(b), halted() - before]), file=out)


def step():
    from atom import SamplingParams
    from atom.model_engine.arg_utils import EngineArgs

    llm = EngineArgs(model=sys.argv[3], load_dummy="xavier", cudagraph_capture_sizes=sys.argv[4], enable_prefix_caching=False,
                     max_model_len=16384, max_num_batched_tokens=16384, max_num_seqs=16, gpu_memory_utilization=0.5).create_engine()
    halted = stopped()
    with open(OUT, "w") as out:
        for turn in range(11):
            for mix in random.sample(MIXES, len(MIXES)):
                before, start = halted(), time.perf_counter()
                llm.generate([[random.randrange(1000, 30000) for _ in range(n)] for n in mix], SamplingParams(temperature=0.0, max_tokens=1))
                if turn: print(json.dumps([sys.argv[4], mix, 1e3 * (time.perf_counter() - start), halted() - before]), file=out, flush=True)
    llm.close()


if __name__ == "__main__":  # ATOM's engine spawns
    {"alone": alone, "step": step}[MODE]()
