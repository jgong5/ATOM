# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's adapter. vLLM loads it through its own plugin entry points
(`compass.engines.vllm.plugin`), so the engine-neutral core's `compass` logger
hangs under vLLM's `vllm` logger, which holds the process's level and handler."""

import logging

logging.getLogger("compass").parent = logging.getLogger("vllm")
