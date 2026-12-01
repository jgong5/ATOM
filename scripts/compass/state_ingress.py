# SPDX-License-Identifier: MIT
"""state_ingress.py SRC_STORE DST_STORE HOST_TOKEN INGRESS_FILE: (#3720 item 56) a law store DST that is SRC with the
host_laws entry HOST_TOKEN also stating the ``ingress`` term (`atom.compass.ingress`) that INGRESS_FILE holds, as
`compass fit ingress` writes one ({"ingress": <term>, "report": <report>}), its report under the entry's report as
``stated_ingress``. Every other byte of the entry and of the store is SRC's, and the entry keeps its key, so its token is
HOST_TOKEN. A run whose laws come from DST gets the term in its run file (`atom.compass.drive.runfile`, a prefill-decode
run's from its prefill side's entry), and only aiperf's traffic LP prices it (`compass_harness.traffic_lp`); a run on
SRC is unchanged.

M3.1's use: atomesh's store-and-forward (ingress.rs read_body + parse + the PD body build, over its prepare workers) as
an ingress in front of the router hop, its terms from item 52's router microbench (i56/mkingress56.py)."""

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
from atom.compass.ingress import KEY, check


def with_ingress(params: dict, report: dict, stated: dict, source: str) -> tuple[dict, dict]:
    """`params` and `report` of a host_laws entry, also stating `stated`'s ``ingress`` term (checked), named in the
    report's ``stated_ingress`` with `source` and `stated`'s report; refused when the entry states one already."""
    if KEY in params:
        raise ValueError(f"the source entry already states {KEY}")
    if KEY not in stated:
        raise ValueError(f"{source}: holds no {KEY} term")
    term = check(stated[KEY], f"{source}: its {KEY}")
    return {**params, KEY: term}, {**report, "stated_ingress": {"file": source, KEY: term, "report": stated.get("report")}}


def main(argv) -> None:
    src, dst, token, ingress_path = argv
    if Path(dst).exists():
        sys.exit(f"{dst} exists")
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
    params, report = with_ingress(members[pname], members[rname], json.loads(Path(ingress_path).read_text()), ingress_path)
    shutil.copytree(src, dst, symlinks=True)
    new = ArtifactStore(dst)
    shutil.rmtree(new.directory_for(key))
    cells = {}
    for fp in entry.fingerprints.values():
        for axis, reading in fp.cells:
            cells[axis.field] = reading
    cells.setdefault("ptl", Reading("stated", "disabled"))
    out = new.publish(
        key,
        provenance=Provenance(
            "scripts/compass/state_ingress.py " + " ".join(argv),
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            roots_for({"atom": "atom", "aiter": "aiter"}),
        ),
        topology=entry.topology,
        conditions=Conditions.of(**cells),
        gates=entry.gate_state,
        members={pname: json.dumps(params).encode(), rname: json.dumps(report).encode()},
        notes=f"{getattr(entry, 'notes', None) or ''} + {KEY} stated (#3720 item 56)".strip(" +"),
    )
    if out.key.token() != token:
        sys.exit(f"published as {out.key.token()}, not {token}")
    print("published", out.key.token(), "at", out.directory)
    print(json.dumps(params[KEY]))


if __name__ == "__main__":
    main(sys.argv[1:])
