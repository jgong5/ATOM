# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each engine's adapter: `compass.engines.<engine>`."""

import importlib


def topology(run: dict):
    """The channel table of every LP of the run `run` describes, and the
    members of its LPs: the `topology` of the adapter of the engine the run
    file's ``engine`` names, ATOM's where it names none."""
    engine = run.get("engine", "atom")
    return importlib.import_module(f"{__name__}.{engine}.topology").topology(run)
