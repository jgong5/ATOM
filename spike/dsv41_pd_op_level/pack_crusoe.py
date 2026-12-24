# SPDX-License-Identifier: MIT
"""PYTHONPATH=<tree> pack_crusoe.py STORE OUT RECORD...: each sampled P record (subparts.py's) packed as one unit
another cluster runs with no store of its own: OUT/<name>.tar holding <name>/plan/ (the record) and
<name>/store/op_graph/ (every P graph, mono off, the unit's `measure ops --plan` loads: the shapes
`population_steps` gives the record's steps, its drafter's included, each entry of STORE's op_graph keyed at one of
them under P's structure, DP 2 with expert parallelism, and ATOM_MONO_ENABLE 0) and an empty op_measurement/.
OUT/manifest.json lists each unit's steps, shapes, graph entries and bytes. Refuses a shape no entry holds.
"""

import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

from compass.pricing.op.capture import population_steps

P = ('"data_parallel_size":2', '"enable_expert_parallel":true')
MONO_OFF = '"ATOM_MONO_ENABLE":"0"'


def index(store: Path) -> dict:
    """STORE's P graphs (mono off) by shape."""
    by = {}
    for entry in (store / "op_graph").iterdir():
        key = json.loads((entry / "entry.json").read_text())["key"]
        s = key["structure"]
        if all(m in s for m in P) and MONO_OFF in s:
            by.setdefault(key["shape"], []).append(entry)
    return by


def main(store, out, *records):
    store, out = Path(store), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by, manifest = index(store), {}
    print(
        f"{sum(map(len, by.values()))} P mono-off graphs at {len(by)} shapes",
        flush=True,
    )
    for rec in map(Path, records):
        name = f"{rec.parent.parent.name}_{rec.name}"  # plans/<real>/sub/prefill_s<j> -> <real>_prefill_s<j>
        shapes = {
            str(s) for s, _ in population_steps([rec], drafters=True, run_drafts=5)
        }
        if missed := sorted(s for s in shapes if s not in by):
            sys.exit(f"{rec}: no P graph at {missed[:5]} ({len(missed)} shapes)")
        entries = [e for s in sorted(shapes) for e in by[s]]
        if not (
            out / f"{name}.tar"
        ).exists():  # a rerun keeps the tars an earlier run wrote whole
            # staged on node-local disk (STAGE): NFS leaves .nfs files behind in a directory removed after a tar
            stage = Path(os.environ.get("STAGE", out / "stage")) / name
            shutil.rmtree(stage, ignore_errors=True)
            shutil.copytree(rec, stage / "plan")
            (stage / "store" / "op_measurement").mkdir(parents=True)
            for e in entries:
                shutil.copytree(e, stage / "store" / "op_graph" / e.name)
            with tarfile.open(out / f"{name}.part", "w") as tar:
                tar.add(stage, arcname=name)
            (out / f"{name}.part").rename(out / f"{name}.tar")
            shutil.rmtree(stage, ignore_errors=True)
        steps = len(
            {
                json.loads(t)["step"]
                for f in (rec / "steps").glob("dp*[0-9].jsonl")
                for t in f.read_text().splitlines()
            }
        )
        manifest[name] = {
            "record": str(rec),
            "steps": steps,
            "shapes": len(shapes),
            "graphs": len(entries),
            "bytes": (out / f"{name}.tar").stat().st_size,
        }
        print(name, manifest[name], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        f"{len(manifest)} units, {sum(m['bytes'] for m in manifest.values()) / 2**20:.0f} MiB"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
