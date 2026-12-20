# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A library of compiled JIT artifacts per stack, so a container compiles a key
the stack has already compiled once, in any container, never again.

A library is the directory `library` names under ``<store>/jit``, one per
`stack_key`: what a container can read of its stack, since an artifact is
reusable only on the stack that compiled it and each compiler's own key
separates the rest. It mirrors each cache root `aiter_jit` reads, by its
absolute path, under ``roots``. `restore` merges it into those roots before a
real server starts; `save` writes back, once the server has stopped, each
artifact the roots finished at or after a time. Both copy only finished
artifacts, judged per compiler (`_finished`), keep each file's mtime, so
`aiter_jit.builds_since` names nothing restored, and never replace a file:
each file is copied beside its place under a temporary name and linked into
it, an artifact's files in an order that puts last the one its compiler looks
for. Two saves at once leave the union of their artifacts.

    python -m atom.compass.drive.jit_cache restore STORE GPUS
    python -m atom.compass.drive.jit_cache save STORE GPUS SINCE_NS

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
