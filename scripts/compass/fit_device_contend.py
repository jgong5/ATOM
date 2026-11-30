# SPDX-License-Identifier: MIT
"""fit_device_contend.py SRC_STORE DST_STORE LAW_TOKEN SPEC.json: under COMPASS_FIT_DEVICE_CONTEND=median|mean
(#3720 item 42), a law store DST that is SRC with the step_linear_law entry LAW_TOKEN (a pipelined prefill's step
law) also stating the device term `COMPASS_DEVICE_CONTEND_PD` prices (`atom.compass.runner.overrides.CONTEND_PD`),
fitted on the segments SPEC names by `atom.compass.fit.device_contend` (its report under the same name). Every other
byte of the entry and of the store is SRC's; a run without COMPASS_DEVICE_CONTEND_PD=1 prices nothing from the field.

SPEC: {"segments": [{"name", "steps": <record's prefill steps dir>, "window": {"raw": <profile_export_raw.jsonl.gz>} |
{"export": <profile_export.jsonl>, "first_step": n} | [t0, t1], "cut": [steps], "warm": bool}, ...]}."""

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
from atom.compass.fit import device_contend
from atom.compass.runner.overrides import CONTEND_PD, contend_pd_entry


def main(argv) -> None:
    src, dst, token, spec_path = argv
    how = device_contend.centring()
    if how is None:
        sys.exit(f"{device_contend.FIT_ENV} is unset: set median or mean to fit the device term")
    if Path(dst).exists():
        sys.exit(f"{dst} exists")
    spec = json.loads(Path(spec_path).read_text())
    old = ArtifactStore(src)
    key = old.key_from_token(Kind.STEP_LINEAR_LAW, token)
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
    if CONTEND_PD in params:
        sys.exit(f"the source entry already states {CONTEND_PD}")
    segments = device_contend.of_spec(spec, params)
    term, rep = device_contend.fit(segments, how)
    contend_pd_entry(term)  # as a run reads it
    params[CONTEND_PD] = term
    report[CONTEND_PD] = {**rep, "spec": spec}
    shutil.copytree(src, dst, symlinks=True)
    new = ArtifactStore(dst)
    shutil.rmtree(new.directory_for(key))
    cells = {}
    for fp in entry.fingerprints.values():
        for axis, reading in fp.cells:
            cells[axis.field] = reading
    cells.setdefault("ptl", Reading("stated", "disabled"))
    # A step law's row depends on no host CPU, so its fingerprint holds none; a
    # publish states every axis (the row keeps its own): the record's, from the
    # report's provenance.
    if "host_cpu" not in cells:
        cpu = next((p.get("config", {}).get("host_cpu") for p in report.get("provenance") or () if isinstance(p, dict)), None)
        if not cpu:
            sys.exit("the law's report states no record host_cpu, which a publish states")
        cells["host_cpu"] = Reading("stated", cpu)
    command = f"{device_contend.FIT_ENV}={how} scripts/compass/fit_device_contend.py " + " ".join(argv)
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
        notes=f"{getattr(entry, 'notes', None) or ''} + {CONTEND_PD} ({how}-centred, #3720 item 42)".strip(" +"),
    )
    print("published", out.key.token(), "at", out.directory)
    print(json.dumps(term))
    for name, r in rep["segments"].items():
        print(name, json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])
