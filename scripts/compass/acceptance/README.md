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
mounted at its own path. Into the engine's Python it installs `compass` and
`compass_harness` editable from the tree, and the aiperf `compass_harness` pins.
The install is constrained to the image's `pip list`, so no package the image
ships changes version. It ends with `import compass, compass_harness` in the
container.

When `jgong5/<engine>` has a branch `compass`, the Python files that branch
changes since the engine's release tag are copied over the installed engine
package, so a framework change reaches the MVP runs. Any other change on the
branch (a file that is not Python, outside the package, or deleted) stops the
script before a container starts, naming the file. Without the branch the
engine is the image's own.

A container of that name already present is refused; remove it yourself to
start again.
