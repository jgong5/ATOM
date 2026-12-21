#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# standalone.sh: the compass distribution installs and imports without ATOM.
# Makes a fresh virtualenv holding the torch CPU wheel, installs ./compass into
# it, imports every module under compass.core, compass.cost and
# compass.pricing, and checks that no `atom` module was loaded.
#
# Takes OUT, a directory that gets the virtualenv and is kept; by default a new
# temporary directory, deleted on exit. A run replaces OUT's venv and src.
# Prints STANDALONE_RC=<rc> and exits with <rc>.
set -euo pipefail

out=${OUT:-$(mktemp -d)}
trap 'rc=$?; [ -n "${OUT:-}" ] || rm -rf "$out"; echo "STANDALONE_RC=$rc"; exit $rc' EXIT
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
root=$(cd "$here/../../.." && pwd)
# A kept OUT from an earlier run would install its copy and keep its packages.
rm -rf "$out/src" "$out/venv"
mkdir -p "$out/src"

python3 -m venv "$out/venv"
py=$out/venv/bin/python
"$py" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch
# Built from a copy, so the build writes nothing into the tree.
cp -r "$root/compass" "$out/src/compass"
"$py" -m pip install --quiet "$out/src/compass"

# -I: neither the working directory nor PYTHONPATH puts the tree on sys.path.
"$py" -I - <<'EOF'
import importlib
import pkgutil
import sys

import compass

assert compass.__file__.startswith(sys.prefix), compass.__file__
failed = []
names = []
for top in ("compass.core", "compass.cost", "compass.pricing"):
    names.append(top)
    path = importlib.import_module(top).__path__
    names += [m.name for m in pkgutil.walk_packages(path, top + ".", failed.append)]
for name in names:
    try:
        importlib.import_module(name)
    except Exception as error:
        failed.append(name)
        print(f"standalone: {name}: {type(error).__name__}: {error}", file=sys.stderr)
atom = sorted(m for m in sys.modules if m == "atom" or m.startswith("atom."))
print(f"standalone: {len(names)} modules walked, {len(set(failed))} failed, atom modules: {atom}")
sys.exit(1 if failed or atom else 0)
EOF
