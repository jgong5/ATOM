#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Write each import-linter contract's `ignore_imports` list into the root
`pyproject.toml`: every import that breaks the contract in this tree.

    python3 scripts/compass/layer_ignores.py

Needs import-linter (`scripts/compass/cpu_gate_aiperf_deps.txt` pins it). Each
contract is checked with no list, then again with the first import of every
chain it reports ignored, until it is kept: the list names the imports that
leave the contract's lower or independent module, never the modules a chain
passes through further on. Writing the lists replaces those already there, so
`lint-imports` passes on the tree as it is.
"""

import copy
import re
import sys
from pathlib import Path

import grimp
from importlinter.api import read_configuration
from importlinter.contracts.forbidden import ForbiddenContract
from importlinter.contracts.independence import IndependenceContract
from importlinter.contracts.layers import LayersContract

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
CONTRACTS = {
    "forbidden": ForbiddenContract,
    "independence": IndependenceContract,
    "layers": LayersContract,
}
#: A contract's table, from its header to the next table: the name is its first
#: key, as the root `pyproject.toml` writes it.
BLOCK = re.compile(
    r'(?ms)^\[\[tool\.importlinter\.contracts\]\]\nname = "([^"]*)"\n.*?(?=\n*(?:^\[|\Z))'
)
OLD_LIST = re.compile(r"(?ms)^ignore_imports = \[.*?\]\n?")


def first_links(metadata):
    """The first import of each chain a broken contract's check reports."""
    groups = metadata.get("invalid_dependencies") or metadata["invalid_chains"]
    for group in groups:
        for chain in group.get("routes") or group["chains"]:
            # A layers or independence route folds its other heads into
            # extra_firsts; a forbidden chain is a plain list of links.
            if isinstance(chain, dict):
                yield from (chain["chain"][0], *chain["extra_firsts"])
            else:
                yield chain[0]


def ignores(graph, session, options):
    """The imports `options`' contract must ignore to be kept on `graph`."""
    found = set()
    while True:
        opts = {**options, "ignore_imports": sorted(found)}
        contract = CONTRACTS[opts["type"]](
            name=opts["name"], session_options=session, contract_options=opts
        )
        check = contract.check(copy.deepcopy(graph), verbose=False)
        if check.kept:
            return sorted(found)
        new = {
            f"{link['importer']} -> {link['imported']}"
            for link in first_links(check.metadata)
        } - found
        if not new:
            sys.exit(f"{opts['name']}: broken, and no import left to ignore")
        found |= new


def rewrite(text, lists):
    """`text` with each contract block's `ignore_imports` replaced by `lists`'."""

    def block(m):
        body = OLD_LIST.sub("", m.group(0)).rstrip("\n")
        entries = "".join(f'    "{line}",\n' for line in lists[m.group(1)])
        return f"{body}\nignore_imports = [\n{entries}]" if entries else body

    return BLOCK.sub(block, text)


def main():
    config = read_configuration(str(PYPROJECT))
    session = config["session_options"]
    graph = grimp.build_graph(*session["root_packages"], cache_dir=None)
    lists = {
        options["name"]: ignores(graph, session, options)
        for options in config["contracts_options"]
    }
    PYPROJECT.write_text(rewrite(PYPROJECT.read_text(), lists))
    for name, found in lists.items():
        print(f"{name}: {len(found)} ignored")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
