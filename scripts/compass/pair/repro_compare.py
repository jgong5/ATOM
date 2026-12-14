# SPDX-License-Identifier: MIT
"""repro_compare.py law|json SHIPPED REPRO [--map SHIPPED_PREFIX=REPRO_PREFIX ...] [--ignore KEY ...] [--rtol R]

Checks a reproduced calibration artifact against the shipped one (wuhuikx/LLM-Booster#752 DeepSeek-V4.1 IRSW4, README.md).

law: two law set dirs (artifact stores) file by file. json: two JSON files. Each file is IDENTICAL (same bytes),
NORMALIZED (equal once every REPRO_PREFIX in a string is read as its SHIPPED_PREFIX, the keys named by --ignore are
dropped wherever they appear, and, in a store entry's entry.json, the members' sha256 are dropped when the member
files themselves compare equal) or DIFFERENT (with the first differing leaves, and the largest relative difference of
the numeric ones). A fit run on copies of the records at other paths writes those paths into its provenance, and an
entry's produced_at is its fit's time: law mode ignores produced_at by default. Numbers compare exactly unless --rtol
is given. Prints one line a file and a verdict; exits 0 when nothing is DIFFERENT. Stdlib only.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def mapped(value, maps):
    if isinstance(value, str):
        for shipped, repro in maps:
            value = value.replace(repro, shipped)
        return value
    if isinstance(value, list):
        return [mapped(v, maps) for v in value]
    if isinstance(value, dict):
        return {mapped(k, maps): mapped(v, maps) for k, v in value.items()}
    return value


def dropped(value, ignore):
    if isinstance(value, list):
        return [dropped(v, ignore) for v in value]
    if isinstance(value, dict):
        return {k: dropped(v, ignore) for k, v in value.items() if k not in ignore}
    return value


def leaves(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, value


def diff_json(a, b, rtol):
    """(differing leaves [(path, shipped, repro)], max relative difference of numeric leaves)."""
    la, lb = dict(leaves(a)), dict(leaves(b))
    out, worst = [], 0.0
    for k in sorted(set(la) | set(lb)):
        x, y = la.get(k, "<missing>"), lb.get(k, "<missing>")
        num = isinstance(x, (int, float)) and isinstance(y, (int, float))
        if num and not isinstance(x, bool) and not isinstance(y, bool):
            rel = abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0
            worst = max(worst, rel)
            if rel > rtol:
                out.append((k, x, y))
        elif x != y:
            out.append((k, x, y))
    return out, worst


def compare_json_text(ta, tb, maps, ignore, rtol):
    a = dropped(json.loads(ta), ignore)
    b = dropped(mapped(json.loads(tb), maps), ignore)
    return diff_json(a, b, rtol)


def show(rows, n=8):
    return "; ".join(
        f"{k}: {json.dumps(x)[:80]} vs {json.dumps(y)[:80]}" for k, x, y in rows[:n]
    )


def compare_law(a: Path, b: Path, maps, ignore, rtol):
    files = sorted(
        {p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file()}
        | {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()}
    )
    verdict = {}
    for rel in files:
        fa, fb = a / rel, b / rel
        if not fa.is_file() or not fb.is_file():
            verdict[rel] = (
                "DIFFERENT",
                "only in " + ("repro" if fb.is_file() else "shipped"),
            )
        elif fa.read_bytes() == fb.read_bytes():
            verdict[rel] = ("IDENTICAL", "")
    # members first, so an entry.json can drop the sha256 of members that compare equal
    for rel in sorted(files, key=lambda r: r.endswith("/entry.json")):
        if rel in verdict:
            continue
        ta, tb = (a / rel).read_text(), (b / rel).read_text()
        if not rel.endswith(".json"):
            same = ta == mapped(tb, maps)
            verdict[rel] = ("NORMALIZED", "paths") if same else ("DIFFERENT", "text")
            continue
        ja, jb = json.loads(ta), mapped(json.loads(tb), maps)
        if rel.endswith("/entry.json"):
            d = rel.rsplit("/", 1)[0]
            ok = {
                m
                for m in ja.get("members", {})
                if verdict.get(f"{d}/{m}", ("DIFFERENT",))[0] != "DIFFERENT"
            }
            for j in (ja, jb):
                j["members"] = {
                    m: s for m, s in j.get("members", {}).items() if m not in ok
                }
        rows, worst = diff_json(dropped(ja, ignore), dropped(jb, ignore), rtol)
        if rows:
            verdict[rel] = (
                "DIFFERENT",
                f"{len(rows)} leaves (max rel {worst:.3g}): {show(rows)}",
            )
        else:
            verdict[rel] = (
                "NORMALIZED",
                f"max rel {worst:.3g}" if worst else "paths/ignored keys",
            )
    return verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("mode", choices=("law", "json"))
    ap.add_argument("shipped", type=Path)
    ap.add_argument("repro", type=Path)
    ap.add_argument("--map", action="append", default=[])
    ap.add_argument("--ignore", action="append", default=None)
    ap.add_argument("--rtol", type=float, default=0.0)
    a = ap.parse_args(argv)
    maps = [tuple(m.split("=", 1)) for m in a.map]
    if any(len(m) != 2 for m in maps):
        raise SystemExit("--map takes SHIPPED_PREFIX=REPRO_PREFIX")
    ignore = set(
        a.ignore
        if a.ignore is not None
        else (["produced_at"] if a.mode == "law" else [])
    )
    if a.mode == "json":
        ta, tb = a.shipped.read_text(), a.repro.read_text()
        if ta == tb:
            print(
                f"IDENTICAL {a.shipped} sha256 {hashlib.sha256(ta.encode()).hexdigest()}"
            )
            return 0
        rows, worst = compare_json_text(ta, tb, maps, ignore, a.rtol)
        if rows:
            print(
                f"DIFFERENT {len(rows)} leaves (max rel {worst:.3g}): {show(rows, 20)}"
            )
            return 1
        print(f"NORMALIZED (max rel {worst:.3g}; ignored {sorted(ignore)})")
        return 0
    verdict = compare_law(a.shipped, a.repro, maps, ignore, a.rtol)
    for rel, (v, note) in verdict.items():
        print(f"{v:10s} {rel} {note}".rstrip())
    bad = sum(v == "DIFFERENT" for v, _ in verdict.values())
    counts = {
        k: sum(v == k for v, _ in verdict.values())
        for k in ("IDENTICAL", "NORMALIZED", "DIFFERENT")
    }
    print(f"VERDICT {'DIFFERENT' if bad else 'SAME'} {counts}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
