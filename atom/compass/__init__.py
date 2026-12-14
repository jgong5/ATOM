# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.compass` is the `compass` package under its old name.

Importing it puts `compass` in `sys.modules` as `atom.compass`, and a finder
that maps each old module name to its moved module (`moved.MOVED`): `import`,
`importlib.import_module`, `mock.patch` and `python -m` on an old name reach
the moved module itself, the same object its new name gives.
"""

import importlib
import importlib.util
import sys
from importlib.machinery import ModuleSpec, PathFinder

import compass

from .moved import MOVED


def _names():
    """Each old name the finder answers, and the module it stands for: every
    name in `MOVED`, and an old module under its old package's new name, as
    `from atom.compass.backends import step_linear` asks for it
    (`compass.pricing.step_linear`)."""
    names = dict(MOVED)
    for old, new in MOVED.items():
        package, _, leaf = old.rpartition(".")
        parent = "compass" if package == "atom.compass" else MOVED.get(package)
        if parent and f"{parent}.{leaf}" != new:
            names[f"{parent}.{leaf}"] = new
    return names


class _Moved:
    """The loader of an old name: it gives the moved module, and the moved
    file's code to `runpy`."""

    def __init__(self, spec):
        self.spec = spec

    def create_module(self, spec):
        return importlib.import_module(self.spec.name)

    def exec_module(self, module):
        # Loading under the old name set the old name's spec on the module.
        module.__spec__ = self.spec

    def get_code(self, name):
        return self.spec.loader.get_code(self.spec.name)


class _Finder:
    def __init__(self, names):
        self.names = names

    def find_spec(self, name, path=None, target=None):
        new = self.names.get(name)
        if new is None:
            return None
        moved = sys.modules[new].__spec__ if new in sys.modules else None
        moved = moved or importlib.util.find_spec(new)
        spec = ModuleSpec(name, _Moved(moved), origin=moved.origin)
        spec.submodule_search_locations = moved.submodule_search_locations
        return spec


# Just ahead of the path finder, which would load a moved package's unmoved
# child a second time under its old name; a finder installed before it still
# answers first. A second import of this file, after a test dropped it from
# `sys.modules`, replaces the finder the first one installed.
_others = [f for f in sys.meta_path if type(f).__module__ != __name__]
_at = _others.index(PathFinder) if PathFinder in _others else len(_others)
sys.meta_path[:] = [*_others[:_at], _Finder(_names()), *_others[_at:]]
sys.modules[__name__] = compass
