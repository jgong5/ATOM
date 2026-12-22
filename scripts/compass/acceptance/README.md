# Compass acceptance scripts

Each script checks one acceptance item of the engine-neutral refactor
([topic 20](../../../atom/compass/design/20_engine_neutral_refactor.md#d135-the-acceptance-scripts))
and ends with one line, exiting with the code that line prints.

## `mvp_env.sh vllm|sglang`

```
scripts/compass/acceptance/mvp_env.sh vllm
MVP_CONTAINER=my_sglang scripts/compass/acceptance/mvp_env.sh sglang
```

Prints `MVP_ENV_RC=<rc> CONTAINER=<name>`.

Run it on a docker host with git and access to github.com and PyPI. It starts the
engine's ROCm image, pinned by digest, detached and with no GPU device, as the
container `MVP_CONTAINER` names (default `compass_mvp_<engine>`), with the tree
mounted at its own path, leaving no file there owned by the container's root. Into the engine's Python it installs `compass` and
`compass_harness` editable from the tree, and the aiperf `compass_harness` pins.
No package the image ships changes version: these three go in without their
dependencies, since aiperf pins older releases than the images ship (and vLLM's
Python 3.14 is past aiperf's range), and each requirement of the three still
missing is then installed at the versions its distribution declares,
constrained to the image's `pip list`. The `compass` package's distribution is
`compass-sim`, since PyPI's `compass` is an unrelated project. It ends with `import compass, compass_harness` in the
container.

When `jgong5/<engine>` has a branch `compass`, the Python files that branch
changes since the engine's release tag are copied over the installed engine
package, so a framework change reaches the MVP runs. Any other change on the
branch (a file that is not Python, outside the package, or deleted) stops the
script before a container starts, naming the file. Without the branch the
engine is the image's own.

A container of that name already present is refused; remove it yourself to
start again.

## `roofline_nogpu.sh [--device D]`

```
MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> HARNESS_PYTHON=<python> \
  scripts/compass/acceptance/roofline_nogpu.sh
MODEL=... TRACES=... HARNESS_PYTHON=... \
  scripts/compass/acceptance/roofline_nogpu.sh --device h100
```

Prints `ROOFLINE_NOGPU_RC=<rc> DIGESTS_EQUAL=<0/1>`.

It needs no GPU, and runs in the CPU gate container. It serves
Qwen3-8B at TP1, one ATOM instance, with every step priced by the step
roofline and no artifact store, twice through `cctraces_sim.sh` (`MODEL`,
`TRACES` and `HARNESS_PYTHON` as that script takes them; `MODEL` needs only
`config.json` and the tokenizer, `TRACES` is cc-traces-256k's
`traces.jsonl`, and `HARNESS_PYTHON` has compass-harness installed).
`DIGESTS_EQUAL` is 1 when both runs wrote the same step table, by sha256.
`OUT` names the directory that gets the run file and both runs, a new
temporary one by default; `FIRST_SESSION`, `SESSIONS` (default
1), `DURATION_S` (default 60) and `AIPERF_EXTRA_ARGS` (default: every
trajectory starts at its first turn) pass through. A turn that outgrows
Qwen3-8B's 40960-token context is refused with a 400. aiperf ends its
trajectory there and keeps the 400 out of its errors and metrics, as a
context overflow.

The run file is `roofline_nogpu/D.json` (default `mi308x`) with its machine
composed from D's datasheet and MI355X's committed platform readings, every
one assumed, as `compass fit device --assume-from MI355X` takes them. The KV
pool is sized from `roofline_nogpu/readings.json`, the readings `compass
measure memory` took of this configuration on an MI308X, each stating
`assumed`; the script keys them at the run's platform and this tree's ATOM, so
they are assumed on every device. `h100.json` runs on the H100 datasheet,
building the model at `build_arch` `gfx942`.

## `standalone.sh`

```
scripts/compass/acceptance/standalone.sh
```

Prints `STANDALONE_RC=<rc>`.

It needs no GPU and no ATOM, and runs in the CPU gate container with access to
PyPI and download.pytorch.org. It makes a fresh virtualenv, installs torch's
CPU wheel into it, then the `compass` distribution (`compass/pyproject.toml`)
from a copy of `compass/`, so the build writes nothing into the tree. With the
tree off `sys.path`, it imports every module under `compass.core`,
`compass.cost` and `compass.pricing`, found by `pkgutil.walk_packages`, and
fails on a module that does not import and on any `atom` module in
`sys.modules`, naming each. A third-party import those modules need and the
distribution does not declare fails the import. `OUT` names the directory that
gets the virtualenv and keeps it; by default it is a new temporary directory,
deleted on exit. Each run first deletes the `venv` and `src` an earlier run left
in `OUT`, so a rerun checks the current tree. An `OUT` holding a `venv` or `src`
no run made (each run marks its own with a `.standalone` file) exits 2 before
deleting anything, keeping both.
