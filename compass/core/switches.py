# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How compass reads an opt-in switch from the environment.

A switch is on at 1 and off when unset, empty or 0. Any other value is
refused by name, so a value such as ``true`` or ``off`` never turns a switch
on or off silently.
"""

import os


def switch_on(name: str, environ=None) -> bool:
    """Whether the opt-in switch `name` is set to 1 in `environ` (the process
    environment by default); refused for any value but 1, 0 or empty."""
    value = (os.environ if environ is None else environ).get(name, "")
    if value not in ("", "0", "1"):
        raise ValueError(
            f"{name}={value!r} is refused: set it to 1 for on, or to 0 or unset for off"
        )
    return value == "1"
