# SPDX-License-Identifier: MIT
"""rekey.py OLD_STORE NEW_STORE ATOM_DIGEST STACK STEP_TOKEN... -- HOST_TOKEN...
rekey.py --pair NEW_STORE CONFIG RUNS CHECK PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST SWITCH=VALUE...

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
  - with STEP_TERMS set to a JSON object of step-law terms by the old token
    of the step entry that takes them, e.g. '{"1ef15307edea":
    {"idle_group_s": 0.0045}}', that entry's params take those top-level
    terms before its fit_src is computed, and no other step entry's do. A
    head that prices an idle DP group's dummy step from the step law
    (compass.engines.atom.run.idle_group_s) refuses a DP-attention law holding
    neither the term nor a decode vector at the dummy's rung; a token that
    names no step entry, or an entry that already holds a term at another
    value, refuses.
  - with ENGINE_TERMS set to a JSON object of engine-config fields by the old
    token of each entry that takes them, e.g. '{"1ef15307edea": {"mono":
    {"poll_sleep_units": 16}}}', that entry's engine config takes them: its
    key's engine_config and fingerprint cell, a step law's own engine_config
    and a host law's key engine, before its fit_src is computed. A head that keys a field its old
    fits did not state (#4674: `mono`, mono decode's plan, where it serves)
    refuses their laws and readings without it; a token that names no entry
    with an engine config, or an engine config holding a field at another
    value, refuses.
Members are written back unchanged but a step entry's params, whose
platform's stack moves, a host entry's, whose key moves as above, and each
member of a memory_readings entry, which states `assumed`: the ATOM digest and
stack it was measured at, or, after a note it states already, those it is
re-keyed from, as readings re-keyed without a re-measure serve as declared. Any other kind's directory is copied as it is. Prints each
named token's new one, then "TOKENS" and the new step and host tokens.

With --pair, once the re-keyed laws are checked, writes NEW_STORE's pair
entry, pairs/<NEW_STORE's name>.json, by write_pair.py's writer: the four
re-keyed tokens in its order; CONFIG's run_switches with the params each
SWITCH=VALUE names in place of a calibration's own files (one for each of
write_pair.PARAMS); each side's covered load and the records, from the
records under RUNS, named as CONFIG's fits and params name them; then
`rekey`, each token's entry's produced_by, which states its re-key, and
`check`, CHECK's JSON object, which holds "passed": true. Refuses a CHECK
that does not, and whatever write_pair.py refuses.
Run with PYTHONPATH naming the head's tree.
"""

import datetime
import json
import os
import shutil
import sys
from pathlib import Path

import write_pair

from compass.cost.artifacts import Axis, Conditions, GateState, Key, Kind
from compass.cost.artifacts.fingerprints import Reading
from compass.cost.artifacts.naming import Topology
from compass.cost.artifacts.provenance import Provenance
from compass.cost.artifacts.store import ArtifactStore
from compass.cost.memory.readings import ASSUMED
from compass.pricing.step.step_linear_fit import fit_src

REKEYED = (
    Kind.STEP_LINEAR_LAW,
    Kind.HOST_LAWS,
    Kind.MEMORY_READINGS,
    Kind.PLATFORM_READINGS,
    Kind.PROBE_RECORD,
)
PARAMS = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"


def add_terms(d: Path, params: dict, terms: dict, moved: list, what: str) -> None:
    """`terms` into `params`, top-level; refused where one holds another value."""
    for term, value in terms.items():
        if params.get(term, value) != value:
            raise SystemExit(f"{d}: {term} is {params[term]}, not {value}")
        params[term] = value
    if terms:
        moved.append(f"{what} {terms}")


def rekey(
    d: Path,
    new: ArtifactStore,
    kind: Kind,
    atom: str,
    stack: str,
    terms: dict,
    engine: dict,
) -> str:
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
    if engine:
        config = json.loads(key["engine_config"])
        add_terms(d, config, engine, moved, "engine terms")
        key["engine_config"] = json.dumps(config, sort_keys=True)
        if "engine_config" in cells:
            cell = json.loads(cells["engine_config"].value) | engine
            cells["engine_config"] = Reading(
                cells["engine_config"].kind, json.dumps(cell, sort_keys=True)
            )
    # The engine config a law states of itself, besides its key's.
    stated = {
        Kind.STEP_LINEAR_LAW: ("engine_config",),
        Kind.HOST_LAWS: ("key", "engine"),
    }
    if engine and kind in stated:
        law = json.loads(members[PARAMS])
        held = law
        for name in stated[kind]:
            held = held[name]
        add_terms(d, held, engine, [], "")
        members[PARAMS] = json.dumps(law).encode()
    if kind is Kind.STEP_LINEAR_LAW:
        source, _ = key["source_root"].split("-", 1)
        key["source_root"] = f"{source}-{atom}"
        law = json.loads(members[PARAMS])
        if "software_stack" in law.get("platform", {}):
            law["platform"]["software_stack"] = stack
        add_terms(d, law, terms, moved, "step terms")
        key["fit_src"] = fit_src(law)
        members[PARAMS] = json.dumps(law).encode()
    if kind is Kind.HOST_LAWS:
        params = json.loads(members[PARAMS])
        params["key"]["atom"] = atom
        if "software_stack" in params["key"]:
            params["key"]["software_stack"] = stack
        add_terms(d, params, terms, moved, "host terms")
        params["key"]["fit_src"] = key["fit_src"] = fit_src(params)
        members[PARAMS] = json.dumps(params).encode()
    if kind is Kind.MEMORY_READINGS:
        # A member stating `assumed` was not measured at its key: it names
        # where its readings were taken, and the re-key only follows it.
        at = f"ATOM digest {was_atom} and software stack {was_stack}"
        to = f"to ATOM digest {atom} without a re-measure"
        for name, body in members.items():
            member = json.loads(body)
            held = member.get(ASSUMED)
            member[ASSUMED] = (
                f"{held}; re-keyed from {at} {to}"
                if held
                else f"measured at {at}, re-keyed {to}"
            )
            members[name] = json.dumps(member).encode()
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


def pair(argv) -> None:
    root, config, runs, check = (Path(a).resolve() for a in argv[:4])
    tokens, words = argv[4:8], argv[8:]
    checked = json.loads(check.read_text())
    if checked.get("passed") is not True:
        raise SystemExit(f"refused: {check} does not hold a passed check")
    params = dict(w.split("=", 1) for w in words if "=" in w)
    if len(params) != len(words) or set(params) != set(write_pair.PARAMS):
        raise SystemExit(
            f"refused: {words} are not {sorted(write_pair.PARAMS)}, each SWITCH=VALUE"
        )
    entry = write_pair.pair(runs, config, root, tokens, params)
    store, laws = ArtifactStore(root), {}
    for token, kind in zip(tokens, write_pair.KINDS):
        d = store.directory_for(store.key_from_token(kind, token))
        laws[token] = json.loads((d / "entry.json").read_text())["provenance"][
            "produced_by"
        ]
    entry |= {"rekey": laws, "check": checked}
    print(write_pair.write(root, root.name, entry), "written")


def main(argv) -> None:
    if argv[:1] == ["--pair"]:
        pair(argv[1:])
        return
    old, root, atom, stack = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    rest = argv[4:]
    cut = rest.index("--")
    named = {Kind.STEP_LINEAR_LAW: rest[:cut], Kind.HOST_LAWS: rest[cut + 1 :]}
    terms = {
        Kind.STEP_LINEAR_LAW: json.loads(os.environ.get("STEP_TERMS") or "{}"),
        Kind.HOST_LAWS: json.loads(os.environ.get("HOST_TERMS") or "{}"),
    }
    engine = json.loads(os.environ.get("ENGINE_TERMS") or "{}")
    held = {}
    for e in old.glob("*/*/entry.json"):
        token = e.parent.name.rsplit("-", 1)[1]
        held.setdefault(e.parent.parent.name, set()).add(token)
        if "engine_config" in json.loads(e.read_text())["key"]:
            held.setdefault("engine", set()).add(token)
    steps = held.get(Kind.STEP_LINEAR_LAW.value, set())
    if stray := sorted(set(terms[Kind.STEP_LINEAR_LAW]) - steps):
        raise SystemExit(f"STEP_TERMS names {stray}, no step entry of {old}")
    if stray := sorted(set(engine) - held.get("engine", set())):
        raise SystemExit(
            f"ENGINE_TERMS names {stray}, no entry of {old} with an engine config"
        )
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
                token = d.name.rsplit("-", 1)[1]
                these = terms.get(kind, {})
                if kind is Kind.STEP_LINEAR_LAW:
                    these = these.get(token, {})
                tokens[kind, token] = rekey(
                    d, new, kind, atom, stack, these, engine.get(token, {})
                )
    out = []
    for kind, olds in named.items():
        for t in olds:
            print(f"{kind.value} {t} -> {tokens[kind, t]}")
            out.append(tokens[kind, t])
    print("TOKENS " + " ".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
