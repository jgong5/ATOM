#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""diff_rows.py OLD NEW [--allow PATH ...]: what a data update changed.

OLD and NEW are two directories of split.py's JSON files, before and after an
update. Their rows are compared key by key and every changed path is printed,
named by file and key path, e.g. `index.DATA.tables.dsb.rows[0][1]`; a list
whose length changed is one path, `...cols[#7->9]`, and an added or removed
file is its name, `index.NAME`. A changed path is allowed when it is an
`--allow` PATH or lies under one; any other fails the run.
"""

import argparse
import json
import sys
from pathlib import Path


def diff(a, b, path=""):
    """the paths whose value differs"""
    if type(a) is not type(b):
        return [path]
    if isinstance(a, dict):
        out = []
        for k in list(a) + [k for k in b if k not in a]:
            out += (
                [f"{path}.{k}"]
                if (k not in a or k not in b)
                else diff(a[k], b[k], f"{path}.{k}")
            )
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}[#{len(a)}->{len(b)}]"]
        return [
            x for i, (u, v) in enumerate(zip(a, b)) for x in diff(u, v, f"{path}[{i}]")
        ]
    return [] if a == b else [path]


def changed(old, new):
    rows = [
        {f.stem: json.loads(f.read_text("utf-8")) for f in d.glob("*.json")}
        for d in (old, new)
    ]
    out = []
    for stem in sorted(rows[0].keys() | rows[1].keys()):
        if stem in rows[0] and stem in rows[1]:
            out += diff(rows[0][stem], rows[1][stem], stem)
        else:
            out.append(stem)
    return out


def allowed(path, allow):
    return any(path == a or path.startswith((a + ".", a + "[")) for a in allow)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--allow", nargs="*", default=[], metavar="PATH")
    args = ap.parse_args(argv)
    bad = 0
    for path in changed(args.old, args.new):
        ok = allowed(path, args.allow)
        bad += not ok
        print(("changed      " if ok else "NOT ALLOWED  ") + path)
    print(f"RESULT: {bad} changed path(s) outside --allow")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
