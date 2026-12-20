# Serving vLLM under a Compass run

vLLM v0.35.0 loads Compass through two of its plugin groups, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
both. `scripts/compass/acceptance/mvp_env.sh vllm` starts vLLM's pinned ROCm image
with no GPU device and installs it editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `vllm.general_plugins` | `compass.engines.vllm.plugin:general` | installs the clock hooks (`HOOKS.md`) in every process vLLM starts | returns at once |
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

Then vLLM serves in the same environment:

    vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2
    vllm serve Qwen/Qwen3-8B --data-parallel-size 2 --api-server-count 1

A DP run serves one API server: two share one listening socket, and which takes a
connection is the kernel's choice, which a run cannot repeat.

This package does not yet hold the rest of a simulated serve: the worker
`--worker-cls` names, and the LP runtime each process installs. Without the
latter, `vllm serve` under a run stops as its event loop starts, refusing for
want of the frontend's runtime.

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
