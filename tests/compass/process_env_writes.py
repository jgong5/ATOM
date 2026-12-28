# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compass's process-environment writes outside ``atom/process_env.py``, by
``<path>::<function>``, each with why it is not ``process_env``'s.

``tests/test_process_env_rule.py`` (ROCm/ATOM#4049) passes a write made in a
function named here; one anywhere else in ``atom/`` or ``compass/`` still
fails it. A write
is either set once where a Compass process starts, before its work (as a
``setup_*`` function is), or set for one call and put back after it (as
``scoped_env`` is), or made in a device-free capture's own child process."""

_ENTRY = "set once where this Compass process starts, before its work"
_SCOPED = "set for one call and put back after it"
_CAPTURE = (
    "a device-free capture's own child process: the declared device, arch and "
    "rank, for libraries that read them from the environment as they import "
    "(aiter, Triton, torch.distributed), set before any of them loads"
)

COMPASS_WRITES = {
    "compass/cost/records.py::_env": (
        f"{_SCOPED}: a check side's variables, the saved environment restored"
    ),
    "compass/engines/atom/bench/measure.py::main": f"{_ENTRY}: the GPU it measures on",
    "compass/engines/atom/bench/ops.py::main": (
        f"{_ENTRY}: the GPU it measures on; its named variables {_SCOPED}"
    ),
    "compass/engines/atom/bench/ops.py::plan.measure_round": _SCOPED,
    "compass/engines/atom/bench/ops.py::_capture": _SCOPED,
    "compass/engines/atom/bench/ops.py::_measured": _SCOPED,
    "compass/engines/atom/capture/driverless.py::install": _CAPTURE,
    "compass/engines/atom/capture/driverless.py::_declare_arch": _CAPTURE,
    "compass/engines/atom/capture/driverless.py::import_aiter_on": _CAPTURE,
    "compass/engines/atom/capture/driverless.py::group": _CAPTURE,
    "compass/engines/atom/capture/forward.py::_mono.building.real": _SCOPED,
    "compass/engines/atom/drive/bundle.py::_deployed": _SCOPED,
    "compass/engines/atom/drive/bundle.py::_environment": (
        f"{_ENTRY}: the recorded environment a bundle's replay runs under"
    ),
    "compass/engines/atom/drive/run.py::main": f"{_ENTRY}: a check side's variables",
    "compass/engines/atom/drive/runfile.py::_picked": _SCOPED,
    "compass/engines/atom/drive/sweep.py::send": (
        f"{_ENTRY}: the TBO variables its plan reads off this process"
    ),
    "compass/engines/atom/run/__init__.py::engine": (
        "the simulated engine's clock file while its runtime is built, deleted "
        "when the build ends (`_named`)"
    ),
    "compass/engines/atom/run/__init__.py::_named": "that clock file's deletion",
    "compass/engines/atom/run/__init__.py::tokenizer": (
        f"{_ENTRY}: a simulated server's tokenizer parallelism, which the "
        "tokenizers library reads at each call"
    ),
    "compass/engines/atom/run/__main__.py::<module>": f"{_ENTRY}: its run file",
    "compass/engines/atom/runner/overrides.py::start_on_host": (
        "a simulated rank on the host: the rendezvous address "
        "torch.distributed's init reads from the environment"
    ),
    "compass/engines/sglang/operators.py::_keep_in": f"{_ENTRY}: where AITER compiles",
    "compass/engines/sglang/operators.py::main": f"{_ENTRY}: the GPU it measures on",
    "compass/engines/vllm/operators.py::main": f"{_ENTRY}: the GPU it measures on",
    "compass/tools/authority.py::main": f"{_ENTRY}: its run file",
    "compass/engines/vllm/plugin.py::_frontend": (
        f"{_ENTRY}: a simulated vLLM API server's multiprocessing method, spawn, "
        "which vLLM reads as it starts the engine core"
    ),
    "compass/engines/vllm/plugin.py::_serve.serve": (
        f"{_ENTRY}: what this vLLM server was asked and its config does not say, "
        "for the workers it starts"
    ),
    "compass/engines/vllm/kv.py::serve_side": (
        f"{_ENTRY}: which side of a prefill-decode run this vLLM server is, for "
        "the engine core it starts"
    ),
    "atom/entrypoints/openai/api_server.py::main": (
        "the server's --compass-run and --compass-clock-endpoint, set at its "
        "entrypoint for the engine processes it starts"
    ),
}
