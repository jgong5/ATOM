# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.zmq_shim` is `compass.core.zmq_shim` under its old name:
importing it gives that module itself, so `from atom.utils import zmq_shim as
zmq`, `mock.patch` and attribute writes on the old name reach the one module."""

import sys

from compass.core import zmq_shim

sys.modules[__name__] = zmq_shim
