# SPDX-License-Identifier: MIT
"""store_merge.py OUT SRC...: jgong5/ATOM#6597's merged token-ids store (ctrix, 12-30 11:30): the union by file name of
the stores SRC (a lane's store directory, B/tok_6597_<LANE>, or a tar of one: cc.token_ids/ and warmed.txt) into the
absent directory OUT (OUT/cc.token_ids, OUT/warmed.txt). A name met again must hold the same bytes; every one that does
not is a conflict, listed, and the store is refused (exit 1, OUT left as OUT.part). Files are hard-linked where they
can be (one file system), else copied; warmed.txt is the union of the lines. Prints the sources' file counts, then
"STORE_N=<files> STORE_DIGEST=<sha256 of the sorted '<path>\\t<size>\\n' lines>" (setup.sh's check) and
"CONFLICTS=<n>". Stdlib only."""

import filecmp
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path


def digest(root):
    rows = []
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p):
                rows.append(f"{os.path.relpath(p, root)}\t{os.path.getsize(p)}\n")
    rows.sort()
    return len(rows), hashlib.sha256("".join(rows).encode()).hexdigest()


def main():
    out, srcs = Path(sys.argv[1]), sys.argv[2:]
    if out.exists() or not srcs:
        raise SystemExit(f"store_merge: {out} exists, or no source")
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    (part / "cc.token_ids").mkdir(parents=True)
    tmp = tempfile.TemporaryDirectory(dir=out.parent)
    warmed, conflicts, seen = [], [], {}
    for i, s in enumerate(srcs):
        src = Path(s)
        if src.is_file():  # a tar of a store: extracted beside OUT first
            x = Path(tmp.name) / f"src{i}"
            x.mkdir()
            with tarfile.open(src) as t:
                try:
                    t.extractall(x, filter="data")
                except TypeError:  # a Python before the extraction filters: our own tars
                    t.extractall(x)
            src = x
        ids = src / "cc.token_ids"
        if not ids.is_dir():
            raise SystemExit(f"store_merge: {s} holds no cc.token_ids/")
        n = new = 0
        for d, _, fs in os.walk(ids):
            for f in fs:
                p = Path(d) / f
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(ids)
                n += 1
                q = part / "cc.token_ids" / rel
                if q.exists():  # one inode (lanes hard-link their start store) needs no read
                    if not os.path.samefile(p, q) and not filecmp.cmp(p, q, shallow=False):
                        conflicts.append(f"{rel}: {s} differs from {seen[rel]}")
                    continue
                q.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(p, q)
                except OSError:
                    shutil.copy2(p, q)
                seen[rel], new = s, new + 1
        if (src / "warmed.txt").is_file():
            warmed += [
                w for w in (src / "warmed.txt").read_text().split() if w not in warmed
            ]
        print(f"source {s}: {n} files, {new} new")
    (part / "warmed.txt").write_text("".join(f"{w}\n" for w in warmed))
    tmp.cleanup()
    for c in conflicts[:50]:
        print(f"CONFLICT {c}")
    n, dg = digest(part / "cc.token_ids")
    print(f"STORE_N={n} STORE_DIGEST={dg}")
    print(f"CONFLICTS={len(conflicts)}")
    if conflicts:
        raise SystemExit(
            f"store_merge: {len(conflicts)} names hold other bytes in another source: refused ({part} kept)"
        )
    part.rename(out)


if __name__ == "__main__":
    main()
