# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's entry point into Compass, named in ``compass/pyproject.toml``.

`general`, a ``sglang.srt.plugins`` entry, installs the clock hooks; SGLang
calls it in every process it starts. Without a run file
(`compass.core.runfile.ENV`) it returns at once and SGLang runs as it would.
"""

from compass.core import hooks
from compass.engines.sglang.clock_modules import CLOCK_MODULES


def general() -> None:
    hooks.install(CLOCK_MODULES)
