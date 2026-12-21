# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's entry point into Compass, named in ``compass/pyproject.toml``.

`general`, a ``sglang.srt.plugins`` entry, installs the clock hooks and, before
the DP controller starts, refuses a dispatch method the run's channels do not
carry (`topology.check_dispatch`); SGLang calls it in every process it starts.
Without a run file (`compass.core.runfile.ENV`) it returns at once and SGLang
runs as it would.
"""

import os

from compass.core import hooks, runfile
from compass.engines.sglang import topology
from compass.engines.sglang.clock_modules import CLOCK_MODULES

CONTROLLER_INIT = (
    "sglang.srt.managers.data_parallel_controller.DataParallelController.__init__"
)


def general() -> None:
    hooks.install(CLOCK_MODULES)
    if os.environ.get(runfile.ENV):
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        HookRegistry.register(CONTROLLER_INIT, check_dispatch, HookType.BEFORE)


def check_dispatch(*args, **kwargs) -> None:
    """Refuse the DP controller's ``--load-balance-method`` unless the run's
    channels carry what it reads."""
    from sglang.srt.runtime_context import get_parallel

    topology.check_dispatch(get_parallel().load_balance_method)
