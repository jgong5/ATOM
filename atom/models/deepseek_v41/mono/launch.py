# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1's mono launches, each one launch of a build key's launcher
(``kernels.launcher``: the one a step's ``StepKernels`` loaded) on the
arguments its kernel's ABI names, by name: a tensor for its address, an int
for the rest. A launch takes the fields its kernel reads, which its caller
read off the step, the cache and the RoPE, never those records themselves.
It runs on the caller's stream: a FlyDSL launcher left to its default
submits on the NULL stream, outside a graph capture."""

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.mono.runtime import kernels


def addresses(args: dict) -> dict:
    """``args`` with each tensor its address: the ints an ABI packs."""
    return {
        name: value.data_ptr() if isinstance(value, torch.Tensor) else value
        for name, value in args.items()
    }


def launch_k1(key, **args) -> None:
    """K1 (``kernels.attn_pre``) build ``key`` on ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *k1.ABI.pack(addresses(args)), stream)


def launch_layer(key, **args) -> None:
    """Layer kernel (``kernels.layer``) build ``key`` on ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *kl.ABI.pack(addresses(args)), stream)


def launch_k2(key, **args) -> None:
    """K2 (``kernels.layer_post``) build ``key`` on ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *k2.ABI.pack(addresses(args)), stream)


def launch_draft_ctx(key, **args) -> None:
    """The draft's context write (``kernels.draft_ctx``) build ``key`` on
    ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *dc.ABI.pack(addresses(args)), stream)


def launch_compress(key, **args) -> None:
    """The compressor (``kernels.compress``) build ``key`` on ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *cp.ABI.pack(addresses(args)), stream)


def launch_engram(key, **args) -> None:
    """The Engram gate (``kernels.engram``) build ``key`` on ``args``."""
    stream = torch.cuda.current_stream()
    _run_compiled(kernels.launcher(key), *eg.ABI.pack(addresses(args)), stream)
