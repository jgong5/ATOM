# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Restore or save a stack's JIT cache library: `compass.cost.node.library`
says what a library holds, `restore` and `save` what each does.

    python -m compass.tools.drive.jit_cache restore STORE GPUS
    python -m compass.tools.drive.jit_cache save STORE GPUS SINCE_NS

as `cctraces_sim.sh` runs them around a real server: GPUS comma-separated, as
rocm-smi indexes them, and SINCE_NS wall clock nanoseconds.
"""

import sys

from compass.cost.node import _device, _stack, library, restore, save


def main(argv=None) -> None:
    action, store, gpus, *since = sys.argv[1:] if argv is None else argv
    path = library(store, _stack(), _device(tuple(int(g) for g in gpus.split(","))))
    if action == "restore" and not since:
        restore(path)
    elif action == "save" and len(since) == 1:
        save(path, int(since[0]))
    else:
        sys.exit("usage: jit_cache restore STORE GPUS | save STORE GPUS SINCE_NS")


if __name__ == "__main__":
    main()
