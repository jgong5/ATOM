#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""split.py PAGES DATA: the hub pages' data rows to JSON files.

PAGES is the directory holding the Compass hub pages (LLM-Booster
`dashboard/compass/`). A data row is a page's `const NAME = <JSON>` block, as
blk.py reads it; every one of them is written to `DATA/<page>.<NAME>.json`, the
row's source from then on. build.py writes the files back into the pages.
"""

import json
import re
import sys
from pathlib import Path

from blk import block

PAGE_NAMES = ("index", "internal")
_ROW = re.compile(r"const ([A-Z][A-Z0-9_]*) = (?=[\{\[])")


def rows(txt):
    """The page's data rows, {NAME: value}, in page order."""
    out = {}
    for m in _ROW.finditer(txt):
        try:
            out[m.group(1)] = block(txt, m.group(0))[0]
        except ValueError:  # a JavaScript literal, not JSON: page code
            continue
    return out


def row_file(page, name):
    return f"{page}.{name}.json"


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def main(pages, data):
    data.mkdir(parents=True, exist_ok=True)
    for page in PAGE_NAMES:
        for name, value in rows((pages / f"{page}.html").read_text("utf-8")).items():
            (data / row_file(page, name)).write_text(dump(value), "utf-8")
            print(f"{page}.html {name} -> {row_file(page, name)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
