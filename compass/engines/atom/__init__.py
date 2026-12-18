# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's adapter. Every ATOM process Compass simulates imports it (through
`compass.engines.atom.run`), so the engine-neutral core's `compass` logger
hangs under ATOM's `atom` logger, which holds the process's level and console
handler, in the frontend, the engine processes and a standalone run alike."""

import logging

logging.getLogger("compass").parent = logging.getLogger("atom")
