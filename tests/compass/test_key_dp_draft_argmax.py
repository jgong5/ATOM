# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #3939's DP-vocab-sharded draft head changes a pure-DP DSpark step's
draft (a ``V / dp`` slice of the LM head, one DP all-gather and a Markov pick
over the group, in place of the whole replicated head), so a law, host law or
memory reading taken with it switched off, or its row bound moved, is keyed
apart; a server at ATOM's defaults (on, 256 rows) keys as one that sets
neither, so no key written before it moves.

No device: `keyed_env` reads only this process's environment.
"""

import pytest

from atom.benchmarks.results.metadata import PERFORMANCE_KEYS
from atom.compass.run.step_grid import READ_OFF_DEFAULT, keyed_env

SWITCH, BOUND = "ATOM_DP_DRAFT_ARGMAX", "ATOM_DP_DRAFT_ARGMAX_MAX_ROWS"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in (*PERFORMANCE_KEYS, *READ_OFF_DEFAULT):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "env",
    [{}, {SWITCH: "1"}, {SWITCH: "true"}, {BOUND: "256"}, {SWITCH: "1", BOUND: "256"}],
)
def test_atom_s_defaults_key_as_unset(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert keyed_env() == {}


@pytest.mark.parametrize(
    "env", [{SWITCH: "0"}, {BOUND: "64"}, {SWITCH: "0", BOUND: "512"}]
)
def test_off_its_defaults_it_is_keyed_by_value(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert keyed_env() == env
