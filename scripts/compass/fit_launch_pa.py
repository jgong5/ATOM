# SPDX-License-Identifier: MIT
"""fit_launch_pa.py SRC_STORE DST_STORE HOST_TOKEN SPEC.json: under COMPASS_FIT_HOST_LAUNCH_PA=median|mean (#3720 item
45), a law store DST that is SRC with the host_laws entry HOST_TOKEN (a pipelined prefill's host laws) also stating the
launch-share term `COMPASS_HOST_LAUNCH_PA` prices (`atom.compass.runner.overrides.LAUNCH_PA`), fitted on the segments
SPEC names by `atom.compass.fit.launch_pd.fit_pa` (its report under the same name). Every other byte of the entry and of
the store is SRC's; a run without COMPASS_HOST_LAUNCH_PA=1 prices nothing from the new field.

SPEC: as fit_launch_pd.py's: {"segments": [{"name", "steps": <record's prefill steps dir>, "window": {"raw":
<profile_export_raw.jsonl.gz>} | {"export": <profile_export.jsonl>, "first_step": n} | [t0, t1], "cut": [steps]}, ...]}."""

import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

from atom.compass.artifacts import Kind
from atom.compass.artifacts.fingerprints import Conditions, Reading
from atom.compass.artifacts.provenance import Provenance, roots_for
from atom.compass.artifacts.store import ArtifactStore
from atom.compass.fit import launch_pd
from atom.compass.runner.overrides import LAUNCH_PA, launch_pa_entry


def main(argv) -> None:
    src, dst, token, spec_path = argv
    how = launch_pd.centring(launch_pd.FIT_PA_ENV)
    if how is None:
        sys.exit(f"{launch_pd.FIT_PA_ENV} is unset: set median or mean to fit the launch-share term")
    if Path(dst).exists():
        sys.exit(f"{dst} exists")
    spec = json.loads(Path(spec_path).read_text())
    old = ArtifactStore(src)
    key = old.key_from_token(Kind.HOST_LAWS, token)
    entry = old.read(key)
    members = {}
    for name, digest in entry.members.items():
        body = (entry.directory / name).read_bytes()
        if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
            sys.exit(f"{name}: its bytes are not the digest the entry states")
        members[name] = json.loads(body)
    pname = next(n for n in members if n.startswith("params."))
    rname = next(n for n in members if n.startswith("report."))
    params, report = members[pname], members[rname]
    if LAUNCH_PA in params:
        sys.exit(f"the source entry already states {LAUNCH_PA}")
    segments = launch_pd.of_spec(spec)
    term, rep = launch_pd.fit_pa(segments, how)
    launch_pa_entry(term)  # as a run reads it
    params[LAUNCH_PA] = term
    report[LAUNCH_PA] = {**rep, "spec": spec}
    shutil.copytree(src, dst, symlinks=True)
    new = ArtifactStore(dst)
    shutil.rmtree(new.directory_for(key))
    cells = {}
    for fp in entry.fingerprints.values():
        for axis, reading in fp.cells:
            cells[axis.field] = reading
    cells.setdefault("ptl", Reading("stated", "disabled"))
    command = f"{launch_pd.FIT_PA_ENV}={how} scripts/compass/fit_launch_pa.py " + " ".join(argv)
    out = new.publish(
        key,
        provenance=Provenance(
            command,
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            roots_for({"atom": "atom", "aiter": "aiter"}),
        ),
        topology=entry.topology,
        conditions=Conditions.of(**cells),
        gates=entry.gate_state,
        members={pname: json.dumps(params).encode(), rname: json.dumps(report).encode()},
        notes=f"{getattr(entry, 'notes', None) or ''} + {LAUNCH_PA} ({how}-centred, #3720 item 45)".strip(" +"),
    )
    print("published", out.key.token(), "at", out.directory)
    print(json.dumps(term))
    for name, r in rep["segments"].items():
        print(name, json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])
