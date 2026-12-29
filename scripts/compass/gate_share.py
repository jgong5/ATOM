# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The pytest plugin that deals a collection's cases to N processes, each of which
collects the same ones: under COMPASS_GATE_SHARE=k/N, process k of N keeps every
N-th case from the k-th and deselects the rest.
"""

import os

import pytest


@pytest.hookimpl(trylast=True)  # deals what a caller's -k or -m left
def pytest_collection_modifyitems(config, items):
    k, n = map(int, os.environ["COMPASS_GATE_SHARE"].split("/"))
    share = items[k - 1 :: n]
    del items[k - 1 :: n]
    config.hook.pytest_deselected(items=list(items))
    items[:] = share
