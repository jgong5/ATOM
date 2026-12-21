# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's adapter. SGLang loads it through its own plugin entry point
(`compass.engines.sglang.plugin`), so the engine-neutral core's `compass`
logger hangs under SGLang's `sglang` logger, which holds the process's level
and handler."""

import logging

logging.getLogger("compass").parent = logging.getLogger("sglang")
