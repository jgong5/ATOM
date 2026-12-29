"""The write's device time in vLLM's own steps, dummy weights, 4 layers: step.py MODEL OUT [MODE]"""
import glob, gzip, json, os, statistics, sys

import torch
from vllm import LLM, SamplingParams
from vllm.v1.attention.ops.paged_attn import PagedAttention

LAYERS, plain, how = 4, PagedAttention.write_to_paged_cache, "as served"


def patched(key, value, key_cache, value_cache, slots, *rest):
    """Controls: a launch of the same kernel just before the step's own one."""
    if how == "after the same write":
        plain(key, value, key_cache, value_cache, slots, *rest)
    elif how == "after a write to other blocks":
        plain(key, value, key_cache, value_cache, slots.flatten() + key_cache.shape[0] // 2 * key_cache.shape[3], *rest)
    elif how == "every slot -1":
        slots = torch.full_like(slots, -1)
    plain(key, value, key_cache, value_cache, slots, *rest)


if __name__ == "__main__":
    model, out = sys.argv[1:3]
    PagedAttention.write_to_paged_cache = staticmethod(patched)
    kw = {"compilation_config": {"mode": int(sys.argv[3])}} if len(sys.argv) > 3 else {}
    llm = LLM(model, load_format="dummy", skip_tokenizer_init=True, hf_overrides={"num_hidden_layers": LAYERS},
              max_model_len=8200, gpu_memory_utilization=0.5, max_num_seqs=32, enable_prefix_caching=False,
              disable_log_stats=True, **kw,
              profiler_config={"profiler": "torch", "torch_profiler_dir": out, "torch_profiler_with_stack": False})
    c = llm.llm_engine.vllm_config
    print("CONFIG", c.compilation_config.mode, c.compilation_config.cudagraph_mode, c.scheduler_config.max_num_batched_tokens)

    def go(batch, length, new):
        sp = SamplingParams(max_tokens=new, ignore_eos=True, detokenize=False)
        llm.generate([{"prompt_token_ids": [3 + (i + b) % 7000 for i in range(length)]} for b in range(batch)], sp, use_tqdm=False)

    # rows of the write -> the load that launches it, and how many of its last launches have that many rows
    loads = {1: ((1, 64, 24), 20), 32: ((32, 64, 24), 20), 512: ((1, 512, 1), 3), 8192: ((1, 8192, 1), 3)}
    for rows, (load, steps) in loads.items():
        for how in ("as served", "after the same write", "after a write to other blocks", "every slot -1"):
            if rows <= 32 and how != "as served" and c.compilation_config.mode != 1:
                continue  # a captured graph replays the write without calling the patch
            for _ in range(2):
                go(*load)
            tag = f"r{rows}_{how.replace(' ', '_')}"
            llm.start_profile(tag)
            for _ in range(1 if rows <= 32 else steps):
                go(*load)
            llm.stop_profile()
            (f,) = glob.glob(f"{out}/**/{tag}_rank0*.json*", recursive=True)
            ev = json.load((gzip.open if f.endswith(".gz") else open)(f, "rt"))["traceEvents"]
            kern = sorted((e["ts"], e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel")
            with open(f"{out}/{tag}.kernels", "w") as h:
                h.writelines(f"{ts} {dur} {name[:200]}\n" for ts, dur, name in kern)
            writes = [dur for _, dur, name in kern if "reshape_and_cache_kernel" in name]
            twice = 2 if "after" in how else 1
            # A step in flight past the last token would shift the tail, so the count is checked.
            print("LAUNCHES", len(writes), "=", len(writes) / LAYERS / twice, "steps")
            t = writes[-steps * LAYERS * twice :][twice - 1 :: twice]
            print(f"STEP {os.path.basename(model)} {rows} rows, {how}: median {statistics.median(t):.3f} min {min(t):.3f} max {max(t):.3f} n {len(t)}", flush=True)
