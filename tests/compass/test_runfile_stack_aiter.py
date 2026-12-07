# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run whose entries state stacks that differ in their aiter build alone
reads the platform at the `--stack` it names; any other difference refuses."""

from types import SimpleNamespace

import pytest

from atom.compass.drive import runfile

P = "rocm 7.2.4 / aiter 00b279ca3 / rccl 2.27.7 / torch 2.10.0"
D = "rocm 7.2.4 / aiter 977531f13 / rccl 2.27.7 / torch 2.10.0"
RCCL = "rocm 7.2.4 / aiter 977531f13 / rccl 2.28.0 / torch 2.10.0"


def _spec(monkeypatch, stated, stack):
    monkeypatch.setattr(runfile, "_stacks", lambda args, store: stated)
    monkeypatch.setattr(runfile, "compose", lambda dev, store, ptl, st, net: st)
    args = SimpleNamespace(network=None, stack=stack, device="mi355x", ptl="disabled")
    return runfile.spec(args, store=None)


def test_a_prefill_and_decode_on_two_aiter_builds_read_the_named_stack(monkeypatch):
    assert _spec(monkeypatch, {"p": P, "d": D}, D) == D


def test_two_aiter_builds_without_a_named_stack_refuse(monkeypatch):
    with pytest.raises(ValueError, match="one run reads one platform"):
        _spec(monkeypatch, {"p": P, "d": D}, None)


def test_stacks_that_differ_beyond_aiter_refuse(monkeypatch):
    with pytest.raises(ValueError, match="one run reads one platform"):
        _spec(monkeypatch, {"p": P, "d": RCCL}, D)


def test_one_stack_reads_it(monkeypatch):
    assert _spec(monkeypatch, {"p": D, "d": D}, None) == D
