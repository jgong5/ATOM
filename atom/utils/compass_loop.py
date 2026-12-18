# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.compass_loop` is `compass.core.loop` under its old name: importing
it gives that module itself, so `import`, `mock.patch` and attribute writes on
the old name reach the one module, and the API server's loop factory
``atom.utils.compass_loop:CompassEventLoop`` loads the core's loop."""

import sys

from compass.core import loop

sys.modules[__name__] = loop
