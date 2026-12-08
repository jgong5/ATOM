# SPDX-License-Identifier: MIT
"""rekey.py OLD_STORE NEW_STORE ATOM_DIGEST STACK STEP_TOKEN... -- HOST_TOKEN...

#4291's named result: a 752/dev law store's entries re-keyed for the head,
without a refit or a re-measure, into NEW_STORE (created empty). Every
entry of the kinds in REKEYED moves:
  - its software stack (key and fingerprint cell) to STACK, the head's image's
    ("rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7");
  - its ATOM digest to ATOM_DIGEST, the head's: a host entry's key atom_src,
    its atom_src cell and its params' key.atom; a step entry's key
    source_root and its atom_src cell; any other atom_src cell;
  - a step or host entry's key gains fit_src (the sha256 of its fitted
    entry without a key, step_linear_fit.fit_src), as the head keys them;
  - with HOST_TERMS set to a JSON object of host-law terms, e.g.
    '{"idle_group_period_s": 0.00542, "dp_wake_s": 0.00134}', each host
    entry's params take those top-level terms before its fit_src is computed.
    A head that reads a term from the host laws (#4437: dp_wake_s,
    idle_group_period_s) refuses laws without it, where the old store's runs
    set it by variable (COMPASS_DP_WAKE_S, COMPASS_IDLE_DP_GROUP_PERIOD_S);
    an entry that already holds a term at another value refuses.
Members are written back unchanged but a step entry's params, whose
platform's stack moves, and a host entry's, whose key moves as above. Any other kind's directory is copied as it is. Prints each
named token's new one, then "TOKENS" and the new step and host tokens.
Run with PYTHONPATH naming the head's tree.
"""

import datetime
import json
import os
import shutil
import sys
from pathlib import Path

from atom.compass.artifacts import Axis, Conditions, GateState, Key, Kind
from atom.compass.artifacts.fingerprints import Reading
from atom.compass.artifacts.naming import Topology
from atom.compass.artifacts.provenance import Provenance
from atom.compass.artifacts.store import ArtifactStore
from atom.compass.backends.step_linear_fit import fit_src

REKEYED = (
    Kind.STEP_LINEAR_LAW,
    Kind.HOST_LAWS,
    Kind.MEMORY_READINGS,
    Kind.PLATFORM_READINGS,
    Kind.PROBE_RECORD,
)
PARAMS = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"


def rekey(d: Path, new: ArtifactStore, kind: Kind, atom: str, stack: str) -> str:
    entry = json.loads((d / "entry.json").read_text())
    members = {p.name: p.read_bytes() for p in d.iterdir() if p.name != "entry.json"}
    key = dict(entry["key"])
    prints = entry["fingerprints"]
    if len(prints) != 1:
        raise SystemExit(f"{d}: {len(prints)} fingerprint rows")
    ((_row, printed),) = prints.items()
    cells = {a: Reading.from_json(c) for a, c in printed["cells"].items()}
    was_stack = key.get("software_stack")
    moved = []
    if was_stack is not None and was_stack != stack:
        key["software_stack"] = stack
        moved.append(f"stack {was_stack} -> {stack}")
    if "software_stack" in cells:
        cells["software_stack"] = Reading(cells["software_stack"].kind, stack)
    was_atom = cells["atom_src"].value if "atom_src" in cells else None
    if was_atom is not None:
        cells["atom_src"] = Reading(cells["atom_src"].kind, atom)
    if "atom_src" in key:
        key["atom_src"] = atom
    if kind is Kind.STEP_LINEAR_LAW:
        source, _ = key["source_root"].split("-", 1)
        key["source_root"] = f"{source}-{atom}"
        law = json.loads(members[PARAMS])
        if "software_stack" in law.get("platform", {}):
            law["platform"]["software_stack"] = stack
        key["fit_src"] = fit_src(law)
        members[PARAMS] = json.dumps(law).encode()
    if kind is Kind.HOST_LAWS:
        params = json.loads(members[PARAMS])
        params["key"]["atom"] = atom
        if "software_stack" in params["key"]:
            params["key"]["software_stack"] = stack
        terms = json.loads(os.environ.get("HOST_TERMS") or "{}")
        for term, value in terms.items():
            if params.get(term, value) != value:
                raise SystemExit(f"{d}: {term} is {params[term]}, not {value}")
            params[term] = value
        if terms:
            moved.append(f"host terms {terms}")
        params["key"]["fit_src"] = key["fit_src"] = fit_src(params)
        members[PARAMS] = json.dumps(params).encode()
    if was_atom is not None and was_atom != atom:
        moved.append(f"atom {was_atom[:12]} -> {atom[:12]}")
    if "fit_src" in key:
        moved.append(f"fit_src {key['fit_src'][:12]}")
    unread = Reading("unread", "re-keyed entry; not one of its row's axes")
    conditions = Conditions.of(**{a.field: cells.get(a.field, unread) for a in Axis})
    was = Provenance.from_json(entry["provenance"])
    provenance = Provenance(
        f"{was.produced_by}; re-keyed without a refit by #4291: {', '.join(moved)}",
        datetime.datetime.now(datetime.timezone.utc).isoformat(),
        was.source_roots,
    )
    k = Key.of(kind, **key)
    new.publish(
        k,
        provenance=provenance,
        topology=Topology.from_mapping(entry["topology"]),
        conditions=conditions,
        gates=GateState.of(),
        members=members,
        notes=entry.get("notes", ""),
    )
    return k.token()


def main(argv) -> None:
    old, root, atom, stack = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    rest = argv[4:]
    cut = rest.index("--")
    named = {Kind.STEP_LINEAR_LAW: rest[:cut], Kind.HOST_LAWS: rest[cut + 1 :]}
    root.mkdir(parents=True)
    new = ArtifactStore(root)
    tokens = {}
    for place in sorted(old.iterdir()):
        kind = next((k for k in REKEYED if k.value == place.name), None)
        if kind is None:
            if place.is_dir():
                shutil.copytree(place, root / place.name)
            else:
                shutil.copy2(place, root / place.name)
            continue
        for d in sorted(place.iterdir()):
            if (d / "entry.json").is_file():
                tokens[kind, d.name.rsplit("-", 1)[1]] = rekey(
                    d, new, kind, atom, stack
                )
    out = []
    for kind, olds in named.items():
        for t in olds:
            print(f"{kind.value} {t} -> {tokens[kind, t]}")
            out.append(tokens[kind, t])
    print("TOKENS " + " ".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
