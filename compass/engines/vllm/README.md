# Serving vLLM under a Compass run

vLLM v0.35.0 loads Compass through two of its plugin groups, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
both. `scripts/compass/acceptance/mvp_env.sh vllm` starts vLLM's pinned ROCm image
with no GPU device and installs it editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `vllm.general_plugins` | `compass.engines.vllm.plugin:general` | installs the clock hooks (`HOOKS.md`) in every process vLLM starts, and the API server's and the engine core's LP runtimes | returns at once |
| `vllm.platform_plugins` | `compass.engines.vllm.plugin:platform` | names `Platform`, vLLM's ROCm platform answering the device of the run file's `machine` | returns None |

Where `VLLM_PLUGINS` is set, it names `compass`, or vLLM loads neither entry.

## The run's environment

Every process of the run, the authority and `vllm serve`, reads:

- `ATOM_COMPASS_RUN`: the run file. Its `engine` is `vllm`; its `machine` is
  the machine spec, whose `device.vendor` is `amd`.
- `ATOM_COMPASS_CLOCK_ENDPOINT`: the authority's endpoint, `tcp://host:port`.

The authority starts first, over this adapter's topology:

    python -m compass.tools.authority --compass-run run.json \
        --compass-clock-endpoint tcp://127.0.0.1:5600

Then vLLM serves in the same environment, on the simulated worker:

    vllm serve Qwen/Qwen3-8B --worker-cls compass.engines.vllm.runner.Worker \
        --enforce-eager --attention-backend ROCM_ATTN

With no driver, vLLM cannot pick an attention backend, so the run names one.
A trace longer than the model's context, 40960 tokens for Qwen3-8B, also
takes `--max-model-len` with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.

Under a run, `plugin.general` installs each process's LP runtime from
`compass.engines.topology(run)`, connected to the authority, before the
process's loop starts: the API server's (`frontend`) as `vllm serve`
dispatches, so its event loop runs on that LP's clock, and the engine core's
(`engine`) as the engine core is constructed. Each starts its run once it is
ready: the API server once its engine client is built, the engine core as its
busy loop starts. The API server's renderer jobs (chat template, tokenization,
detokenization) run on its loop's executor, on the frontend LP's clock. An empty
input queue is the engine LP's idle point.

The worker (`runner.Worker`) builds the model on the meta device and reads no
weight. It sizes the KV cache from the run file's one `memory_readings` entry,
its TP1 member, by vLLM's own arithmetic: `gpu_memory_utilization` of the
device's memory, less the readings' `peak_torch` and `non_torch`, or
`--kv-cache-memory-bytes` where set. Each step is priced by the step roofline
(`walk.py` reads the model's modules, `project.py` the scheduler output's
rows) and charged on the engine LP's clock; its sampled tokens are all 0. The
authority's `step_table.txt` records each step.

The worker serves one eager TP1 engine with no drafter, priced by the step
roofline alone, and refuses any other: TP, PP or DP above 1, CUDA graphs,
speculative decoding, a run file whose backend is priced from a profile,
a run file that marks refused steps (`on_refusal` other than `abort`), and a
model with a layer the step roofline does not match, named by its class. The
API server refuses `data_parallel_size` above 1, and the send floor.

## The topology

`topology.py` declares the LPs from the run file: `traffic`, `frontend` (the API
server) and `engine`, or `engine-dp<r>` per rank and `coordinator` at
`data_parallel_size` 2 and above. TP workers belong to their engine core's LP. A
dense model's DP ranks step on their own, so no LP has members. Each hop's
lookahead is the run file's `admission_s`, `ipc_s`, `ipc_out_s` or `stream_s`.

## Checking the clock hooks

In the vLLM container:

    python -m compass.tools.clock_scan /usr/local/lib/python3.14/dist-packages/vllm --adapter vllm

prints `UNHOOKED_TIME_READS=0`.
