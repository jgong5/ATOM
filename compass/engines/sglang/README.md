# Serving SGLang under a Compass run

SGLang v1.0.0 loads Compass through two of its plugin groups, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
both. `scripts/compass/acceptance/mvp_env.sh sglang` starts SGLang's pinned ROCm
image with no GPU device and installs Compass editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `sglang.srt.plugins` | `compass.engines.sglang.plugin:general` | installs the clock hooks and registers the run's hooks with SGLang's hook registry (`HOOKS.md`) in every process SGLang starts, the DP controller's dispatch check among them | returns at once |
| `sglang.srt.platforms` | `compass.engines.sglang.plugin:platform` | names `Platform`, an out-of-tree platform answering the device of the run file's `machine` | returns None |

Where `SGLANG_PLUGINS` is set, it names `compass`, or SGLang skips the entries.

## The run's environment

Every process of the run, the authority and the SGLang server, reads:

- `ATOM_COMPASS_RUN`: the run file. Its `engine` is `sglang`; its `machine` is
  the machine spec; its `memory_readings` holds one entry, whose member for
  each DP and TP rank sizes that rank's KV pool; its `data_parallel_size` is
  the server's `--dp-size`.
- `ATOM_COMPASS_CLOCK_ENDPOINT`: the authority's endpoint, `tcp://host:port`.

The authority starts first, over this adapter's topology:

    python -m compass.tools.authority --compass-run run.json \
        --compass-clock-endpoint tcp://127.0.0.1:5600

Then SGLang serves in the same environment:

    python -m sglang.launch_server --model-path Qwen/Qwen3-8B --skip-server-warmup

The server's warmup request is not the run's traffic, so a run refuses to start
without `--skip-server-warmup`.

A DP run dispatches round robin, SGLang's default `--load-balance-method` for
a run that is not prefill-decode. The `total_requests` and `total_tokens`
methods pick a rank from loads that the schedulers publish over shared memory,
and no channel carries them, so the DP controller refuses any other method as
it starts, naming it, and the server stops.

## The simulated serve

A run serves TP and DP over one pipeline stage with no drafter: the runner
refuses PP above 1, DP attention and speculative decoding, and runs only with
the run file's `on_refusal` `abort`. The scheduler builds `runner.Worker` in
place of SGLang's worker. Its model runner builds the model on the meta device
and reads no weight. It sizes the KV pool by SGLang's own arithmetic over its
rank's memory readings, and holds no KV buffer, attention backend or graph. Each step is priced by the step
roofline over the walk (`walk.py`) of the rank's model, on its DP rank's LP
clock, from the batch's projection (`project.py`). A rank's schedulers past TP
rank 0 step on the input rank 0 broadcasts, so they hold no clock and charge
nothing: rank 0 charges the step once. Every sampled token is 0: only the
output's length, which the scheduler and the client set, is simulated.

The tokenizer manager, the detokenizer, the DP controller and each DP rank's
scheduler install their LP's runtime as they are constructed; their sockets
carry SGLang's msgpack frames, whatever `SGLANG_USE_PICKLE_IPC` says.

## The topology

`topology.py` declares the LPs from the run file: `traffic`, `frontend` (the
HTTP server and its tokenizer manager), `detokenizer`, and `scheduler`, or
`scheduler-dp<r>` per rank and `controller` at `data_parallel_size` 2 and
above. A rank's TP schedulers belong to its LP. A dense model's DP ranks step
on their own, so no LP has members. A scheduler sends its outputs through the
detokenizer, and sends aborts, control replies and health-check answers to the
frontend directly. Each hop's lookahead is the run file's `admission_s`,
`ipc_s`, `ipc_out_s` or `stream_s`. The DP controller hands requests to the
ranks round robin; it refuses the load-aware methods, which read the ranks'
load through shared memory, outside the run's channels.

## Checking the clock hooks

In the SGLang container:

    PYTHONPATH=/sgl-workspace/sglang/python \
        python -m compass.tools.clock_scan /sgl-workspace/sglang/python/sglang --adapter sglang

prints `UNHOOKED_TIME_READS=0`. SGLang is installed editable and `sglang.srt`
has no `__init__.py`, so the scan names its modules only with the source on
`sys.path`.
