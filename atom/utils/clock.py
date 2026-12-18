# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.clock` is `compass.core.runtime` under its old name: importing
it gives that module itself, so `import`, `mock.patch` and attribute writes on
the old name reach the one module."""

import sys

from compass.core import runtime

sys.modules[__name__] = runtime
