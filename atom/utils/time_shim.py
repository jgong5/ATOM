# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.time_shim` is `compass.core.time_shim` under its old name:
importing it gives that module itself, so `from atom.utils import time_shim as
time` and every read and write through it reach the one module."""

import sys

from compass.core import time_shim

sys.modules[__name__] = time_shim
