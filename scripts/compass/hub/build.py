#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""build.py DATA PAGES: write split.py's JSON files back into the hub pages.

Each `DATA/<page>.<NAME>.json` replaces the value of the page's `const NAME =`
block and nothing else, in the serialisation the block already has (blk.py).
A file whose page has no such data row, or a data row with no file, is refused
by name. Every page is built before any is written, so a refused file, or one
that is not JSON, leaves both pages as they were.

A row that no serialisation of blk.py reproduces (internal.html's DATA, which
was edited by hand) is written once in json.dumps' default form; from then on
it is reproducible like the others.
"""

import json
import sys
from pathlib import Path

from blk import block, put
from split import PAGE_NAMES, row_file, rows


def build_page(txt, values):
    for name, value in values.items():
        tag = f"const {name} = "
        _, i, n, sep = block(txt, tag)
        if sep == "NOT_REPRODUCIBLE":
            txt = txt[:i] + "null" + txt[i + n :]  # put() then keeps the default form
        txt = put(txt, tag, value)
    return txt


def main(data, pages):
    texts = {page: (pages / f"{page}.html").read_text("utf-8") for page in PAGE_NAMES}
    want = {row_file(p, name): (p, name) for p, t in texts.items() for name in rows(t)}
    have = {f.name for f in data.glob("*.json")}
    refused = [
        f"{data / f}: no data row of that name in its page"
        for f in sorted(have - want.keys())
    ]
    refused += [
        f"{want[f][0]}.html {want[f][1]}: no file {data / f}"
        for f in sorted(want.keys() - have)
    ]
    if refused:
        sys.exit("build.py refused:\n  " + "\n  ".join(refused))
    built = {}
    for page, txt in texts.items():
        values = {
            n: json.loads((data / row_file(page, n)).read_text("utf-8"))
            for n in rows(txt)
        }
        built[page] = build_page(txt, values), values
    for page, (txt, values) in built.items():
        (pages / f"{page}.html").write_text(txt, "utf-8")
        print(f"{page}.html: {', '.join(values)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
