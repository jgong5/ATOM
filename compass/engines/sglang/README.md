# Serving SGLang under a Compass run

SGLang v1.0.0 loads Compass through its general plugin group, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
it. `scripts/compass/acceptance/mvp_env.sh sglang` starts SGLang's pinned ROCm
image with no GPU device and installs Compass editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `sglang.srt.plugins` | `compass.engines.sglang.plugin:general` | installs the clock hooks (`HOOKS.md`) in every process SGLang starts, and the DP controller's dispatch check | returns at once |

Where `SGLANG_PLUGINS` is set, it names `compass`, or SGLang skips the entry.

## The run's environment

Every process of the run, the authority and the SGLang server, reads:

- `ATOM_COMPASS_RUN`: the run file. Its `engine` is `sglang`.
- `ATOM_COMPASS_CLOCK_ENDPOINT`: the authority's endpoint, `tcp://host:port`.

The authority starts first, over this adapter's topology:

    python -m compass.tools.authority --compass-run run.json \
        --compass-clock-endpoint tcp://127.0.0.1:5600

Then SGLang serves in the same environment:

    python -m sglang.launch_server --model-path Qwen/Qwen3-8B --tp-size 2
    python -m sglang.launch_server --model-path Qwen/Qwen3-8B --dp-size 2

A DP run dispatches round robin, SGLang's default `--load-balance-method` for
a run that is not prefill-decode. The `total_requests` and `total_tokens`
methods pick a rank from loads that the schedulers publish over shared memory,
and no channel carries them, so the DP controller refuses any other method as
it starts, naming it, and the server stops.

This package does not yet hold the rest of a simulated serve: the model runner
and the LP runtime each process installs. Without them, the SGLang server
does not serve under a run.

## The topology

`topology.py` declares the LPs from the run file: `traffic`, `frontend` (the
HTTP server and its tokenizer manager), `detokenizer`, and `scheduler`, or
`scheduler-dp<r>` per rank and `controller` at `data_parallel_size` 2 and
above. A rank's TP schedulers belong to its LP. A dense model's DP ranks step
on their own, so no LP has members. A scheduler sends its outputs through the
detokenizer, and sends aborts, control replies and health-check answers to the
frontend directly. Each hop's lookahead is the run file's `admission_s`,
`ipc_s`, `ipc_out_s` or `stream_s`.

## Checking the clock hooks

In the SGLang container:

    PYTHONPATH=/sgl-workspace/sglang/python \
        python -m compass.tools.clock_scan /sgl-workspace/sglang/python/sglang --adapter sglang

prints `UNHOOKED_TIME_READS=0`. SGLang is installed editable and `sglang.srt`
has no `__init__.py`, so the scan names its modules only with the source on
`sys.path`.
