# SPDX-License-Identifier: MIT
"""lpcmp.py A B: two cells' LP files (lp-*.json, each LP's hand-in at the finish) compared, leaf by leaf: per file,
whether the two refusal lists are identical, and the top-level sections whose leaves differ, with how many leaves.
Two cells of one tree differ in owed, parks, load_wait and stopped too (#5809's pair_L against pair_R)."""
import json
import sys
from collections import Counter
from pathlib import Path


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{p}[{i}]")
    else:
        yield p, x


a, b = map(Path, sys.argv[1:3])
names = sorted({f.name for d in (a, b) for f in d.glob("lp-*.json")})
same, sections, ref = 0, Counter(), Counter()
for n in names:
    if not ((a / n).exists() and (b / n).exists()):
        print(f"{n}: only in {a if (a / n).exists() else b}")
        continue
    ja, jb = (json.loads((d / n).read_text()) for d in (a, b))
    ra, rb = ja.pop("refusals", []), jb.pop("refusals", [])
    ref["A"], ref["B"] = ref["A"] + len(ra), ref["B"] + len(rb)
    ref["files differing"] += ra != rb
    la, lb = dict(leaves(ja)), dict(leaves(jb))
    diff = Counter(k[1:].split(".")[0].split("[")[0] for k in la.keys() | lb.keys() if la.get(k) != lb.get(k))
    sections.update(diff.keys())
    same += not diff and ra == rb
    if diff or ra != rb:
        print(f"{n}: refusals {len(ra)} / {len(rb)}{'' if ra == rb else ' DIFFER'}; differs in "
              + (", ".join(f"{s} ({c} leaves)" for s, c in sorted(diff.items())) or "nothing else"))
print(f"LP files: {len(names)}, {same} identical; refusals {ref['A']} / {ref['B']}, "
      f"lists differing in {ref['files differing']} files; sections differing (files): "
      + (", ".join(f"{s} {c}" for s, c in sorted(sections.items())) or "none"))
