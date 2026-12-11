# SPDX-License-Identifier: MIT
"""graft_law.py PARENT OUT FIT --kind KIND --token TOKEN [--fit-env copy|append] [--label TEXT] [--same KEY ...]

A child law set from its parent and one fresh fit, the way DeepSeek-V4.1 Cell B's law lineage was built (wuhuikx/LLM-Booster#752):
v2gA_h0bsq_r3k --(P host refit, fit_host.sh)--> v2gA_h0bsq_r3kps --(P step refit, fit_steps.sh)--> v2gA_h0bsq_r3kpsC.

PARENT is a law set dir (an artifact store holding host_laws/, step_linear_law/, ...) with its token list beside it,
PARENT.laws. FIT is a fit_host.sh or fit_steps.sh output dir: its DONE must read rc=0 and token=TOKEN, and its
store/KIND/ must hold exactly one entry whose dir name ends in -TOKEN, named as PARENT's own. OUT becomes a copy of
PARENT with only that entry replaced by FIT's, byte for byte; OUT.laws a copy of PARENT.laws (the tokens do not move:
an entry's token is its key's, not its params'); OUT/FIT_ENV.txt the fit's env.txt (--fit-env copy, the host graft) or
PARENT's FIT_ENV.txt, a blank line and "LABEL: <the fit's env.txt>" (--fit-env append, the step graft). --same KEY
asks the fit's params[KEY] to equal PARENT's (floats to 1e-12 relative): r3kps's graft held http_intake fixed.

Refuses an existing OUT or OUT.laws. Checks that OUT differs from PARENT only in FIT_ENV.txt and the grafted entry,
then writes OUT.graft.json beside OUT: the inputs (paths, the tokens file's and every grafted file's sha256, the
fit's DONE and env.txt), this tool's sha256 and the sha256 of OUT's file tree (tree_sha256: the sha256 of the sorted
"<relative path> <file sha256>" lines). Originally two scripts: mk_h0bsq.py (host graft, sha256 9e833fac...) and
c2fix_f2p's mk_law.sh (step graft, sha256 06478b12...), each with its paths fixed; this one takes them as arguments
and writes the same law dir. Stdlib only.
"""

import argparse
import filecmp
import hashlib
import json
import shutil
import sys
from pathlib import Path

KINDS = ("host_laws", "step_linear_law")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_sha256(root: Path) -> str:
    """sha256 over the sorted '<relative path> <file sha256>' lines of every file under root."""
    lines = sorted(
        f"{p.relative_to(root).as_posix()} {sha256(p)}"
        for p in root.rglob("*")
        if p.is_file()
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def differing(a: Path, b: Path, rel: str = "") -> list:
    """Relative paths that differ in content between dirs a and b, or exist on one side only."""
    cmp = filecmp.dircmp(a, b)
    out = [f"{rel}{x}" for x in cmp.left_only + cmp.right_only]
    out += [
        f"{rel}{x}"
        for x in cmp.common_files
        if not filecmp.cmp(a / x, b / x, shallow=False)
    ]
    for sub in cmp.common_dirs:
        out += differing(a / sub, b / sub, f"{rel}{sub}/")
    return sorted(out)


def same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1e-30)
    return a == b


def one_entry(store: Path, kind: str, token: str) -> Path:
    found = sorted(p for p in (store / kind).iterdir() if p.name.endswith(f"-{token}"))
    if len(found) != 1:
        raise SystemExit(
            f"refused: {store / kind} holds {len(found)} entries of token {token}"
        )
    return found[0]


def params_of(entry: Path) -> dict:
    files = sorted(entry.glob("params.*.json"))
    if len(files) != 1:
        raise SystemExit(f"refused: {entry} holds {len(files)} params files")
    return json.loads(files[0].read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("parent", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--token", required=True)
    ap.add_argument("--fit-env", choices=("copy", "append"), default="copy")
    ap.add_argument("--label", default=None)
    ap.add_argument("--same", action="append", default=[])
    a = ap.parse_args(argv)
    parent, out, fit = a.parent.resolve(), a.out.absolute(), a.fit.resolve()
    parent_laws = parent.with_name(parent.name + ".laws")
    out_laws = out.with_name(out.name + ".laws")
    for p in (out, out_laws):
        if p.exists():
            raise SystemExit(f"refused: {p} exists")
    if not parent_laws.is_file():
        raise SystemExit(f"refused: no {parent_laws}")
    done = (fit / "DONE").read_text()
    fields = dict(w.split("=", 1) for w in done.split() if "=" in w)
    if fields.get("rc") != "0" or fields.get("token") != a.token:
        raise SystemExit(f"refused: {fit / 'DONE'}: {done.strip()}")
    new = one_entry(fit / "store", a.kind, a.token)
    old = one_entry(parent, a.kind, a.token)
    if new.name != old.name:
        raise SystemExit(
            f"refused: the fit's entry {new.name} is not the parent's {old.name}"
        )
    for key in a.same:
        pn, po = params_of(new), params_of(old)
        if not same(pn.get(key), po.get(key)):
            raise SystemExit(f"refused: params[{key!r}] differs from the parent's")
    env = (fit / "env.txt").read_text()
    if a.fit_env == "copy":
        fit_env = env
    else:
        label = a.label or f"{a.kind} {a.token} refit by {fit}"
        was = parent / "FIT_ENV.txt"
        fit_env = (was.read_text() if was.is_file() else "") + "\n"
        fit_env += f"{label}: {env.rstrip(chr(10))}\n"

    shutil.copytree(parent, out, symlinks=True)
    shutil.rmtree(out / a.kind / old.name)
    shutil.copytree(new, out / a.kind / old.name, symlinks=True)
    shutil.copy(parent_laws, out_laws)
    (out / "FIT_ENV.txt").write_text(fit_env)

    changed = differing(parent, out)
    allowed = {"FIT_ENV.txt"} | {
        f"{a.kind}/{old.name}/{p.relative_to(new).as_posix()}"
        for p in new.rglob("*")
        if p.is_file()
    }
    allowed |= {
        f"{a.kind}/{old.name}/{p.relative_to(old).as_posix()}"
        for p in old.rglob("*")
        if p.is_file()
    }
    stray = [c for c in changed if c not in allowed]
    if stray:
        raise SystemExit(
            f"refused: {out} differs from {parent} outside the graft: {stray}"
        )
    manifest = {
        "tool": "graft_law.py",
        "tool_sha256": sha256(Path(__file__)),
        "kind": a.kind,
        "token": a.token,
        "entry": old.name,
        "parent": str(parent),
        "parent_tree_sha256": tree_sha256(parent),
        "parent_laws_sha256": sha256(parent_laws),
        "fit": str(fit),
        "fit_done": done.strip(),
        "fit_env": env.rstrip("\n"),
        "fit_env_mode": a.fit_env,
        "same": a.same,
        "replaced": {p.name: sha256(p) for p in sorted(old.iterdir()) if p.is_file()},
        "grafted": {p.name: sha256(p) for p in sorted(new.iterdir()) if p.is_file()},
        "differs_from_parent": changed,
        "out": str(out),
        "out_tree_sha256": tree_sha256(out),
        "out_laws": out_laws.read_text().strip(),
    }
    graft = out.with_name(out.name + ".graft.json")
    graft.write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"made {out} ({manifest['out_laws']}); differs from {parent.name} in {changed}"
    )
    print(f"tree_sha256 {manifest['out_tree_sha256']}; manifest {graft}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
