# SPDX-License-Identifier: MIT
"""c140_cmp.py MODE RUNS TAG...: jgong5/ATOM#6597's c140 runs compared pairwise from their run files on the node, in one
streaming pass over all of them (stdlib only; read-only; no copy; one thread).

  tables  RUNS/TAG/sim/step_table.txt, line 1's law-store path written TREE (/tmp/xingjche_spk/4921/in_<tree>/hppkg/
          law_store: the staged tree's name, never a result), every other byte as it is. Per run: rows and the sha256
          of the normalized file. Per pair: SAME, or the first differing line, both lines, and the sim time each starts
          with (the line's first decimal number). Run only once every run has ended: the authority writes the table
          whole at the run's end, its last row without a newline; that row is compared and counted too, as result.py
          counts it.
  jsonl   RUNS/TAG/<REL> (default sim/decode/steps/dp0.jsonl, written while the run goes on), ATOM's per-run request,
          early-handoff and transfer ids (chatcmpl-/early-<32 hex>, xfer-<uuid>) renumbered by first use in each file,
          as ident_cmp.py does. Only complete lines count, so a live run's file is read up to its last newline. Per
          pair: SAME, the first differing line, or "same through line N" where one file ends first (a run still going
          or a shorter one).

A run whose file is missing is named and left out. Prints one line a run, then one a pair (each of the C(n, 2)).
"""

import hashlib
import itertools
import re
import sys
from pathlib import Path

LAW_STORE = re.compile(rb"(/tmp/xingjche_spk/4921/in_)[A-Za-z0-9]{6}(/hppkg/law_store)")
ID = re.compile(
    rb"(?:chatcmpl|early)-[0-9a-f]{32}|xfer-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
)
NUM = re.compile(rb"\d+\.\d+")


def lines(path: Path, mode: str):
    """The file's lines as compared: line 1 normalized (tables), ids renumbered (jsonl); complete lines only."""
    ids: dict = {}
    with open(path, "rb", buffering=1 << 20) as f:
        for n, line in enumerate(f, 1):
            if not line.endswith(b"\n") and mode == "jsonl":
                return  # a line still being written
            # tables: the authority writes the table whole at the run's end, "\n".join of its rows, so its last
            # row has no newline (result.py's row count includes it): every line is compared and hashed
            if mode == "tables" and n == 1:
                line = LAW_STORE.sub(rb"\1TREE\2", line)
            elif mode == "jsonl":
                line = ID.sub(lambda m: b"R%d" % ids.setdefault(m[0], len(ids)), line)
            yield line


def sim_t(line: bytes) -> str:
    m = NUM.search(line)
    return m[0].decode() if m else "-"


def show(line: bytes) -> str:
    return repr(line.rstrip(b"\n")[:200].decode("utf-8", "replace"))


def main() -> None:
    mode, runs, tags = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    if mode not in ("tables", "jsonl") or len(tags) < 2:
        sys.exit(__doc__)
    rel = Path("sim/step_table.txt")
    if mode == "jsonl" and tags[0].startswith("REL="):
        rel, tags = Path(tags[0][4:]), tags[1:]
    elif mode == "jsonl":
        rel = Path("sim/decode/steps/dp0.jsonl")
    have = []
    for t in tags:
        p = runs / t / rel
        if p.is_file():
            have.append((t, p))
        else:
            print(f"{t}: {rel} missing, left out")
    names = [t for t, _ in have]
    its = [lines(p, mode) for _, p in have]
    sha = [hashlib.sha256() for _ in have]
    rows = [0] * len(have)
    first: dict = {}  # (i, j) -> (n, line i or None, line j or None)
    pairs = list(itertools.combinations(range(len(have)), 2))
    for n, got in enumerate(itertools.zip_longest(*its), 1):
        for i, x in enumerate(got):
            if x is not None:
                sha[i].update(x)
                rows[i] = n
        if all(x == got[0] for x in got):
            continue
        for i, j in pairs:
            if (i, j) not in first and got[i] != got[j]:
                first[i, j] = (n, got[i], got[j])
    for i, t in enumerate(names):
        print(
            f"{t}: {rows[i]} lines, sha256 {sha[i].hexdigest()} ({'line 1 normalized' if mode == 'tables' else 'ids renumbered'})"
        )
    for i, j in pairs:
        a, b = names[i], names[j]
        if (i, j) not in first:
            print(f"{a} vs {b}: SAME ({rows[i]} lines)")
            continue
        n, x, y = first[i, j]
        if x is None or y is None:
            short = a if x is None else b
            print(f"{a} vs {b}: same through line {n - 1}; {short} ends there")
        else:
            print(
                f"{a} vs {b}: first difference at line {n}, sim t {sim_t(x)} vs {sim_t(y)}: {show(x)} vs {show(y)}"
            )


if __name__ == "__main__":
    main()
