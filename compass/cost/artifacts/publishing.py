# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the step and op fits share: the identity a run.json states, the
measured points a `measure ops --out` directory lists, and publishing a fit.

`publish` hands off one store entry whose members are `params`, what a run
file carries, and `report`, the fit's report, under the readings it is
given, and writes both, with the entry's key and token, as `<kind>.json` in
`--out`; its provenance names the command and the ATOM and aiter trees it ran
from.
"""

import datetime
import itertools
import json
from pathlib import Path

from compass.cost.artifacts import (
    AXES,
    ArtifactStore,
    Conditions,
    GateState,
    Kind,
    Provenance,
    Reading,
    Topology,
    member_name,
    platform_of,
    roots_for,
)
from compass.cost.json_file import read_json
from compass.cost.records import source_root

#: What names a GPU's model in run.json's `device`.
CARD = ("name", "arch")


def run_fields(run: dict, record="run.json") -> dict:
    """The `model`, `device` and `source_root` a run.json's identity states.
    A run on a tree with uncommitted files refuses, naming `record`: its
    provenance names the tree's HEAD, which is not the code that ran."""
    if dirty := run["source"].get("dirty"):
        raise ValueError(
            f"{record} ran with {dirty} uncommitted files in its source tree; "
            "commit them and run again"
        )
    return {
        "model": run["host_key"]["model"],
        "device": ", ".join(
            sorted({" ".join(str(gpu[f]) for f in CARD) for gpu in run["device"]})
        ),
        "source_root": source_root(run["host_key"]["atom"]),
    }


def op_points(store, dirs) -> tuple[list[dict], dict, dict]:
    """The measured points the ops.jsonl of `dirs` list, a `--plan` run's in
    each round<n> and its plan.jsonl, as `store` holds them, their
    configuration, and the `price_list` key fields they name: their model,
    platform and source root at the layout each line states."""
    points, keys, named, config = {}, {}, {}, None
    idle = {}  # by token, whether no listing plan's busy rank asks it (`at_rest`)
    key_of = store.keys_by_token(Kind.OP_MEASUREMENT)
    for d in dirs:
        run = json.loads((d / "run.json").read_text())
        engine = json.loads((d / "engine.json").read_text())
        config = {**run_fields(run, d / "run.json"), "engine_config": engine}
        config |= {k: run[k] for k in ("stack", "host_key", "ptl")}
        marks = {}
        lines = sorted(d.glob("round*/ops.jsonl")) or [d / "ops.jsonl"]
        lines += [d / "plan.jsonl"] if (d / "plan.jsonl").is_file() else []
        for line in itertools.chain(*(f.read_text().splitlines() for f in lines)):
            record = json.loads(line)
            if "refused" in record:
                continue
            if "layout" not in record:
                raise ValueError(
                    f"{d} lists {record['op']} at {record['shape']} with no "
                    "parallel layout: list it again by a `measure ops --plan` "
                    "run, whose plan.jsonl names each point it finds in the store"
                )
            if (token := record["token"]) not in keys:
                keys[token] = key = key_of(token)
                entry = store.read(key)
                rank = entry.topology.ranks()[0]
                points[key] = json.loads(entry.read_member("point", rank, "json"))
            marks[token] = record.get("idle", False)  # plan.jsonl's is last
            fields = {k: v for k, v in keys[token].values.items() if k != "point"}
            fields |= record["layout"]
            named.setdefault(json.dumps(fields, sort_keys=True), d)
        idle |= {t: mark and idle.get(t, True) for t, mark in marks.items()}
    if not points:
        raise ValueError("these directories list no measured point")
    if len(named) > 1:
        raise ValueError(
            f"the points name {len(named)} price lists, by key fields: "
            + "; ".join(f"{k} in {d}" for k, d in named.items())
        )
    for token, alone in idle.items():
        if alone:
            points[keys[token]]["idle"] = True
    return list(points.values()), config, json.loads(next(iter(named)))


def ranks(key) -> tuple:
    """Every rank of the layout `key` states, one when it states none; a fit
    has one writer, so each rank holds the same file."""
    return Topology(**{a: key.values.get(a, 1) for a in AXES}).ranks()


def platform(config) -> dict:
    """The platform `config`, the inputs' configuration, states."""
    return platform_of(config["device"], config["stack"], config["ptl"])


def conditions(config) -> Conditions:
    """The readings `config`, the inputs' configuration, states for every axis."""
    return Conditions.of(
        **platform(config),
        atom_src=Reading(*config["source_root"].split("-", 1)),
        model=config["model"],
        host_cpu=config["host_key"]["host_cpu"],
        engine_config=json.dumps(config["engine_config"], sort_keys=True),
    )


def publish(args, command: str, key, readings: Conditions, params, report):
    """Hand `params` and `report` off at `key` in `args.store` under `readings`,
    and write their readable copy in `args.out`."""
    if args.ptl:
        report = {**report, "stated_ptl": args.ptl}
    if engine := getattr(args, "engine", None):  # `fit ops` states none
        report = {**report, "stated_engine": read_json(engine)}
    members, at = {"params": params, "report": report}, ranks(key)
    ArtifactStore(args.store).publish(
        key,
        provenance=Provenance(
            command,
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            roots_for({"atom": "atom", "aiter": "aiter"}),
        ),
        topology=at[0].topology,
        conditions=readings,
        gates=GateState.of(),
        members={
            member_name(stem, rank, "json"): json.dumps(body).encode()
            for stem, body in members.items()
            for rank in at
        },
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    copy = {"key": key.values, "token": key.token(), **members}
    (out / f"{key.kind}.json").write_text(json.dumps(copy, indent=1) + "\n")
    print(f"published {key} as {key.token()}")
