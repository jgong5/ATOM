# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The record format: the names of the files and fields a recorded run writes,
and their readers, for the engine adapters that write them and the fits,
checks and tools that read them.

A server serves any number of client runs, one client invocation each, and its
step record holds them all. A client run is stated by its export, a JSON
document ``{"requests": {NAME: {"trace": TRACE, "sampling": {...}}}}`` naming
each request it sent by its response ``id``, with the trace it came from and
its request parameters; or by that ``requests`` mapping itself. A request the
record names with no response id (`read`) is named by its key instead.

`served` splits a record by them: a step belongs to the client run whose
requests it holds, a step holding none to no client run, and a step holding two
client runs' requests refuses the split, and so does a client run whose
requests no step holds.

A deployment's prefill side names each request by its own response id, and its
client saw the decode's: where the record's directory holds the prefill's
`TRANSFERS` and its deployment's decode sides theirs (``deploy.sh``'s
``OUT/prefill/steps`` beside ``OUT/decode*/steps``), each request is named by
the decode response id its transfer id joins it to (`decode_names`), or by its
own where the client run was renamed to the prefill's ids already (`_named`).
"""

import argparse
import bisect
import contextlib
import hashlib
import ipaddress
import json
import os
import pathlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from compass.cost.json_file import read_json, read_jsonl

#: The files a recorded real run's frontend writes beside its step record:
#: each served tokenizer call, each HTTP request's intake stamps, and, when it
#: serves gRPC, each stage of its Session calls (`run.grpc_stamps`).
TOKENIZER_RECORD, INTAKE_RECORD = "tokenizer.jsonl", "intake.stamps"
GRPC_RECORD = "grpc.stamps"
#: The file a gRPC deployment's router writes its stamps to, in the
#: deployment's directory (atomesh under ``ATOM_COMPASS_ROUTER_STAMPS``).
ROUTER_RECORD = "router.stamps"
#: Beside one of those, ``<name>.local`` names the file its lines are in until
#: the server's stop moves them there (`run._LineFile`).
LOCAL = ".local"
#: The host laws' term (`fit.host.dp_wake`) for the seconds each DP member of
#: an engine offloading to a tier it looks requests up in waits back from its
#: idle point, while its group was idle at its last DP state sync, before its
#: input pull (`run._wake_before_pull`).
DP_WAKE = "dp_wake_s"
#: The reading kind of ATOM's source as `run.atom_digest` reads it.
ATOM_PY = "atom_py"
#: run.json's entry naming each change of its cards' PTL state while the
#: command served (`drive.identity.ptl_changes`); a run whose cards changed
#: none has none.
PTL_CHANGES = "ptl_changes"
#: The raw records aiperf writes beside a client run's export.
RAW = "profile_export_raw.jsonl"
#: A client run's export, beside aiperf's raw records.
NAME = "client_run.json"
#: aiperf's export of the client run a `record` or `run` directory grades.
EXPORT = "artifacts/profile_export_aiperf.json"
#: The export of the client run a `record` or `run` directory grades.
CLIENT_RUN = f"artifacts/{NAME}"
#: The file in a real run's record directory holding when its workload was sent
#: and when the server admitted each request.
ARRIVALS = "arrivals.json"
#: The file in a decode instance's record directory joining each request's
#: response id to the prefill request its KV came from
#: (`parity.carry_response_ids`); under early handoff, in a prefill
#: instance's too (`prefill_transfer_ids`).
TRANSFERS = "transfers.jsonl"
#: The file in a record directory with a line ``{key, rank, reqs, tokens}`` per
#: request the frontend routed across DP ranks, in routing order: its whole
#: prompt's digest, its rank, and each rank's in-flight requests and queued
#: prefill tokens the router weighed (`atom.compass.run._record_routes`).
ROUTES = "routes.jsonl"
#: A deployment's sides, each its servers' directory in it.
SIDES = ("prefill", "decode")
#: Who served the prefill, as a simulated decode's transfers name it
#: (`engine_id`). An identity, and deliberately not an address.
SIMULATED_ENGINE_ID = "compass-simulated"
#: What of a step-record line is the batch it measures; a planned line may also
#: state the KV blocks its rows share, `shared`.
VIEW = ("rows", "rung", "produces_output")
#: A rank record's engine file's prefill token-graph buckets its runner
#: recorded, where it recorded some.
PREFILL_BUCKETS = "prefill_buckets"


def source_root(digest: str) -> str:
    """The ``source_root`` a key holds for ATOM's source at `digest`, as
    `run.atom_source` reads it: ``<kind>-<value>``."""
    return f"{ATOM_PY}-{digest}"


def _file_digest(name: str, filename: str) -> str | None:
    """``sha256:<hex>`` of a model's `filename`, resolved from `name` as loading
    does; None when it is not there."""
    from transformers.utils import cached_file

    try:
        path = cached_file(name, filename, local_files_only=True)
    except OSError:
        return None
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def join_stamps(steps: list[dict], path) -> None:
    """Put into each step the first stamp of each key in `path` at or after
    its exit and before the next step's entry."""
    times = defaultdict(list)
    for stamps in read_jsonl(path):
        for key, ns in stamps.items():
            times[key].append(ns)
    ends = [s["t_enter_ns"] for s in steps[1:]] + [float("inf")]
    for step, end in zip(steps, ends):
        for key, ts in times.items():
            i = bisect.bisect_left(ts, step["t_exit_ns"])
            if i < len(ts) and ts[i] < end:
                step[key] = ts[i]


def app_call(apps: Sequence[int], read_ns: int) -> int | None:
    """The app call of the request whose body's first read starts at
    `read_ns`, among the sorted app-call starts `apps` of an `INTAKE_RECORD`,
    in ns: the last at or before it, since a simulated frontend's LP clock,
    charged nothing between them, stamps both at one instant; None where none
    is. Any other app call, such as a health probe's, reads no body."""
    k = bisect.bisect_right(apps, read_ns)
    return int(apps[k - 1]) if k else None


def read(directory, stage: int = 0) -> dict[int, list[dict]]:
    """A record directory's `stage` as {DP rank: steps}, each named request under its key.

    A request the record never named keeps its request id, so a record that
    ends inside a request's prefill parts from a full one at that request's
    first step. With `ARRIVALS`, the worker-clock times a workload was sent,
    the steps entered before the first send are the engine's start, not the
    workload's: they are left out and the rest renumbered from 0. A step
    naming requests with response ids holds them by key in `response_ids`,
    and their request ids by key in `request_ids`.
    A real rank's ``dp<rank>.pulls.jsonl`` (`clock.PullStamps`) gives each
    step the first ``t_pull_ns`` and ``t_put_ns`` at or after its
    ``t_exit_ns`` and before the next step's ``t_enter_ns``, where there is one.
    """
    directory, record, start = pathlib.Path(directory), {}, None
    if (directory / ARRIVALS).exists():
        start = min(read_json(directory / ARRIVALS)["sent_ns"])
    # Each rank's record, and not the cost lines a simulated run writes beside it.
    prefix = f"pp{stage}." if stage else ""
    for path in sorted(directory.glob(f"{prefix}dp*[0-9].jsonl")):
        steps = read_jsonl(path)
        if (pulls := path.with_suffix(".pulls.jsonl")).exists():
            join_stamps(steps, pulls)
        keys = {}
        for step in steps:
            for req_id, key, *response_id in step.pop("named"):
                keys[req_id] = key
                if response_id:
                    step.setdefault("response_ids", {})[key] = response_id[0]
                    step.setdefault("request_ids", {})[key] = req_id
        if start is not None:
            steps = [s for s in steps if s["t_enter_ns"] >= start]
            for i, step in enumerate(steps):
                step["step"] = i
        for step in steps:
            for row in (*step["batch"], *step.get("kv", ())):
                row[0] = keys.get(row[0], row[0])
        record[int(path.stem[len(prefix) + 2 :])] = steps
    return record


def transfers(directory, fields=None) -> dict[tuple[int, int], str]:
    """`TRANSFERS` in `directory` as {(prefill DP rank, prefill request id):
    decode response id}; empty without it. With `fields`, one prefill
    instance's `parity.INSTANCE_FIELDS` values, only the transfers that came from it:
    each of a deployment's prefill instances numbers its transfer ids from its
    own sequence ids, so two instances' ids meet. Under early handoff a
    transfer id is the prefill request's own (`prefill_transfer_ids`)."""
    path = pathlib.Path(directory) / TRANSFERS
    if not path.exists():
        return {}
    return {
        (t["remote_dp_rank"], t["transfer_id"]): t["response_id"]
        for t in read_jsonl(path)
        if all(t.get(f) == v for f, v in (fields or {}).items())
    }


def prefill_transfer_ids(directory) -> dict:
    """A prefill instance's own `TRANSFERS` in `directory` as {its response
    id: transfer id}; empty without it. Under early handoff the prefill's
    server gives its request a transfer id, ``early-<uuid>``, which the
    decode side's transfers then name in place of the prefill's request id:
    so a prefill request with a line here joins them by that id, and one
    without by its request id. A line's ``remote_dp_rank`` is not read: a
    prefill request names no remote rank, so it is always 0."""
    path = pathlib.Path(directory) / TRANSFERS
    if not path.exists():
        return {}
    return {t["response_id"]: t["transfer_id"] for t in read_jsonl(path)}


def requests(client_run) -> dict[str, dict]:
    """A client run's requests by name: from its export at a path, or the mapping given."""
    if isinstance(client_run, Mapping):
        return dict(client_run)
    return json.loads(Path(client_run).read_text())["requests"]


def served(directory, client_runs: Sequence = ()) -> dict[int, list[dict]]:
    """The record at `directory` as `read` gives it, each step with `client_run`,
    the index in `client_runs` of the client run whose requests it holds, or
    None; `traces`, the traces those requests came from; and `sampling`, their
    request parameters, each set once, as sorted JSON."""
    runs = [requests(c) for c in client_runs]
    owner: dict[str, int] = {}
    for k, run in enumerate(runs):
        for name in run:
            if owner.setdefault(name, k) != k:
                raise ValueError(
                    f"request {name} is in client runs {owner[name]} and {k}; "
                    "a request is sent by one client run"
                )
    record = read(directory)
    seen = decode_names(Path(directory))
    for rank, steps in record.items():
        ids = {k: v for s in steps for k, v in s.get("response_ids", {}).items()}
        for step in steps:
            names = [n for r in step["batch"] if (n := _named(r[0], ids, seen, owner))]
            ks = sorted({owner[n] for n in names})
            if len(ks) > 1:
                raise ValueError(
                    f"DP rank {rank} step {step['step']} holds requests of client "
                    f"runs {ks}; a step belongs to one client run"
                )
            sent = [runs[owner[n]][n] for n in names]
            step["client_run"] = ks[0] if ks else None
            step["traces"] = sorted({r["trace"] for r in sent})
            step["sampling"] = sorted(
                {json.dumps(r["sampling"], sort_keys=True) for r in sent}
            )
    owning = {s["client_run"] for steps in record.values() for s in steps}
    idle = [k for k in range(len(runs)) if k not in owning]
    if idle:
        raise ValueError(f"client runs {idle} name no request this record's steps hold")
    return record


def _named(key, ids, seen, owner) -> str | None:
    """The name a client run gives the request a step names by `key`, or None:
    the decode response id its transfer joins (`decode_names`), else its own
    response id, else `key`. An export renamed to the prefill's ids before it
    is read (`named_by_prefill`, as the fits and grading read a
    prefill side) is found by the second, so no name is translated twice."""
    response = ids.get(key, key)
    return next((n for n in (seen.get(response), response) if n in owner), None)


def decode_names(directory: Path) -> dict[str, str]:
    """A deployment's prefill side's response ids at `directory`, each the
    response id the decode that took its transfer answered with, which the
    client saw: joined on the transfer id each side's `TRANSFERS` line names.
    Empty where `directory` holds no `TRANSFERS` or no decode side beside it
    does; a transfer id two decode requests name joins neither."""
    own = directory / TRANSFERS
    decodes = sorted(
        directory.parent.parent.glob(f"decode*/{directory.name}/{TRANSFERS}")
    )
    if not own.exists() or not decodes:
        return {}
    taken: dict[str, set] = {}
    for path in decodes:
        for t in read_jsonl(path):
            taken.setdefault(t["transfer_id"], set()).add(t["response_id"])
    return {
        t["response_id"]: next(iter(names))
        for t in read_jsonl(own)
        if len(names := taken.get(t["transfer_id"], ())) == 1
    }


def group_dummies(ranks: Iterable[list[dict]]) -> Counter:
    """Per step, how many of `ranks`, one run's rank records as their lines,
    ran it as a DP dummy forward; a record that lacks the step counts none."""
    return Counter(s["step"] for lines in ranks for s in lines if s["is_dummy_run"])


def group_peaks(ranks: Iterable[list[dict]]) -> dict[int, int]:
    """Per step, the most tokens any of `ranks`, one run's rank records as their
    lines, runs at it, a dummy rank's its rows': ATOM's largest
    `num_tokens_across_dp`."""
    peaks: dict[int, int] = {}
    for lines in ranks:
        for s in lines:
            tokens = sum(q for q, _, _ in s["rows"])
            peaks[s["step"]] = max(tokens, peaks.get(s["step"], 0))
    return peaks


def stated_buckets(record, engine: str) -> list | None:
    """The prefill token-graph buckets the rank record `record` (`dp<r>.jsonl`)
    of `engine` states: its engine file's `PREFILL_BUCKETS`, else its host
    key's graph sets' (`features.stated`); None where neither does."""
    from compass.cost import features

    path = Path(record)
    raw = stated_engine(path)
    if PREFILL_BUCKETS in raw:
        return raw[PREFILL_BUCKETS]
    key = path.with_suffix(".key.json")
    stated = key.exists() and json.loads(key.read_text())
    graphs = features.stated(engine, stated)[1]
    return None if graphs is None else graphs["token"]["prefill"]


def group_rows(ranks: Iterable[list[dict]], buckets, tbo=False) -> dict[int, tuple]:
    """Per step some of `ranks`, one run's rank records as their lines in rank
    order, prefills at and each of them holds, the rows each rank sends its
    DP group's MoE gather, as ATOM's DP sync settles them
    (`DPMetadata.get_sizes_across_dp`): each rank's tokens, a rank with none,
    a dummy, the fewest of the others' and one, two under two-batch overlap
    (`tbo`); or every rank the prefill token-graph bucket of `buckets` the
    group replays (`shape.token_graph_bucket`), a line stating the group
    eager (``group_needs_eager``) or split (``tbo_tokens``) where it runs
    none. With `buckets` None, records that state none (`stated_buckets`),
    a step that may replay one states its rows unknown, ``()``."""
    from compass.cost.shape import token_graph_bucket

    lowest = 2 if tbo else 1
    at = [{s["step"]: s for s in lines} for lines in ranks]
    rows = {}
    for step in set.intersection(*map(set, at)) if at else ():
        lines = [r[step] for r in at]
        held = [s.get("rows") or () for s in lines]
        if all(row[2] for r in held for row in r):
            continue  # every rank decodes, at one height
        own = [
            0 if s["is_dummy_run"] else sum(q for q, *_ in h)
            for s, h in zip(lines, held)
        ]
        if not any(own):
            continue
        split = any(s.get("tbo_tokens") for s in lines)
        refused = any(s.get("group_needs_eager") for s in lines)
        if buckets is None and not (split or refused):
            rows[step] = ()
            continue
        bucket = token_graph_bucket(buckets or (), max(own), split, refused)
        idle = min(min(n for n in own if n), lowest)
        rows[step] = (bucket,) * len(own) if bucket else tuple(n or idle for n in own)
    return rows


def stated_engine(record) -> dict:
    """The engine file beside the rank record `record` (`dp<r>.jsonl`), or
    ``{}`` where it has none."""
    path = Path(record).with_suffix(".engine.json")
    return read_json(path) if path.exists() else {}


def group_draft_widths(ranks: Sequence[list[dict]], engine: dict) -> dict[int, int]:
    """Per step of `ranks`, one run's rank records as their lines, the batch
    a block drafter's pass runs at on every rank of their DP group, ATOM's
    `ForwardMode.decide`'s `running_bs`: the smallest rung of the ladder their
    `engine` file states that holds the most rows a rank scheduled, a dummy
    none, at least one; past the ladder, that count. Empty for a group of
    one, or where `engine` states no DSpark drafter."""
    if len(ranks) < 2 or (engine.get("speculative") or (None,))[0] != "dspark":
        return {}
    widest: dict[int, int] = {}
    for lines in ranks:
        for s in lines:
            rows = 0 if s["is_dummy_run"] else len(s["rows"])
            widest[s["step"]] = max(rows, widest.get(s["step"], 1))
    ladder = engine["ladder"]
    return {step: next((r for r in ladder if r >= n), n) for step, n in widest.items()}


def sides(run) -> list[Path]:
    """Where `run`'s servers wrote their records: the prefill/ and decode/ of a
    deployment `deploy.sh` wrote, or, above one instance of a side, that side's
    prefill<k>/ or decode<k>/, in index order, else `run` itself."""
    run = Path(run)
    found = []
    for side in SIDES:
        if (run / side).is_dir():
            found.append(run / side)
            continue
        indexed = (p for p in run.glob(f"{side}*") if p.name[len(side) :].isdigit())
        found += sorted(
            (p for p in indexed if p.is_dir()), key=lambda p: int(p.name[len(side) :])
        )
    return found or [run]


def _side(run: Path, side: str) -> list[Path]:
    """A deployment's instances of `side` as `deploy.sh` lays them out: its one
    `side/`, or `side0/`, `side1/`, ... above one; none on one server."""
    if (run / side).is_dir():
        return [run / side]
    held = {p.name[len(side) :]: p for p in run.glob(f"{side}[0-9]*") if p.is_dir()}
    return [held[k] for k in sorted(held, key=int) if k.isdigit()]


def _instances(run: Path, meta: dict, simulated: bool) -> tuple[list, list]:
    """Where `run`'s servers recorded: a deployment's prefill instances, each
    its directory and the `parity.INSTANCE_FIELDS` its transfers name it by
    (none where it is the only one), and its decode instances' directories;
    else `run` itself, one server, and no decode side."""
    prefills, decodes = _side(run, "prefill"), _side(run, "decode")
    if not prefills:
        return [(run, {})], []
    if len(prefills) == 1:
        return [(prefills[0], {})], decodes
    held = {i["name"]: i for i in meta.get("instances", ())}
    named = []
    for k, path in enumerate(prefills):
        if simulated:
            named.append((path, {"remote_engine_id": engine_id(f"engine-P{k}")}))
        elif "handshake_port" in held.get(path.name, {}):
            named.append(
                (path, {"remote_handshake_port": held[path.name]["handshake_port"]})
            )
        else:
            raise ValueError(f"run.json names no handshake port of {path.name}")
    return named, decodes


def engine_id(lp: str) -> str:
    """The engine id a producer that is engine LP `lp` gives: one label, with
    the deployment's index when it is one of several (``engine-P1``), on any
    of its pipeline stages (``engine-P1-pp0``)."""
    lp = lp.partition("-pp")[0]
    index = lp.removeprefix("engine-P") if lp.startswith("engine-P") else ""
    return f"{SIMULATED_ENGINE_ID}-p{index}" if index else SIMULATED_ENGINE_ID


def named_by_prefill(
    export, prefill, decode, fields=None, keys=("requests", "warmup")
) -> dict:
    """`export`, whose names are decode's response ids, with each request of
    its mappings at `keys` renamed by the response id `prefill`'s record names
    it by: its prefill DP rank and request id, or under early handoff its own
    transfer id (`prefill_transfer_ids`), join the decode response id in
    `decode`'s `transfers`. `decode` is one decode instance's directory or a
    list of them; `fields`, the instance fields `prefill_join` gives, keeps
    only the transfers that came from `prefill`."""
    decodes = [decode] if isinstance(decode, (str, os.PathLike)) else decode
    sent = {}
    for d in decodes:
        sent |= transfers(Path(d) / "steps", fields)
    own, names = prefill_transfer_ids(Path(prefill) / "steps"), {}
    for rank, steps in read(Path(prefill) / "steps").items():
        for step in steps:
            for key, request in step.get("request_ids", {}).items():
                response = step["response_ids"][key]
                if (name := sent.get((rank, own.get(response, request)))) is not None:
                    names[name] = response

    def renamed(requests):
        return {names.get(n, n): r for n, r in (requests or {}).items()}

    return export | {k: renamed(export.get(k)) for k in keys}


def prefill_join(record) -> tuple[list[Path], dict] | None:
    """The decode instances and the instance fields through which `record`, a
    prefill instance of a deployment, joins its client's export
    (`named_by_prefill`), as `report.split` reads them: a real instance's
    handshake port, which the deployment's run.json states, a simulated one's
    engine id, and none where it is its side's only instance. None for any
    other record, and for a prefill side with no decode side."""
    record = Path(record)
    run = record.parent
    if record not in sides(run) or not record.name.startswith(SIDES[0]):
        return None
    path = run / "run.json"
    meta = read_json(path) if path.is_file() else {}
    prefills, decodes = _instances(run, meta, simulated="run_file" in meta)
    return (decodes, dict(prefills)[record]) if decodes else None


def deployment_side(record) -> bool:
    """Whether `record` is an instance of a side of a deployment with a prefill
    side, behind its router: one of the directories `sides` finds beside it."""
    found = sides(Path(record).parent)
    return Path(record) in found and any(p.name.startswith(SIDES[0]) for p in found)


def measurement_key(configuration: dict, engine: dict, sampling, view: dict):
    """The key of `view`'s measurement under `configuration` (model, source
    root, platform), `engine`, `keyed`'s fields, and `sampling`."""
    from compass.cost.artifacts import Key, Kind

    return Key.of(
        Kind.STEP_MEASUREMENT,
        **configuration,
        engine_config=json.dumps(engine, sort_keys=True),
        sampling=json.dumps(sampling, sort_keys=True),
        step_kind=_kind(view),
        view=_digest(view),
    )


def _span(text: str) -> tuple[int, int]:
    a, colon, b = text.partition(":")
    if colon and a.isdigit() and b.isdigit() and int(a) <= int(b):
        return int(a), int(b)
    raise argparse.ArgumentTypeError(f"{text!r} is not A:B, with A at most B")


def view_of(line: dict) -> dict:
    """The batch `line` states, as its measurement's key digests it."""
    view = {k: line[k] for k in VIEW}
    return view | {"shared": line["shared"]} if "shared" in line else view


def _digest(document) -> str:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _kind(view: dict) -> str:
    """`decode rung R`, `decode eager`, or `prefill with output` or `without`."""
    if all(decode for *_, decode in view["rows"]):
        rung = view["rung"]
        return "decode eager" if rung is None else f"decode rung {rung}"
    return f"prefill {'with' if view['produces_output'] else 'without'} output"


def node(url: str) -> str | None:
    """The node an instance serving at `url` ran on: the host the URL names,
    None for this one, a loopback or unspecified address."""
    host = urlsplit(url).hostname
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a name
        return None if host == "localhost" else host
    return None if address.is_loopback or address.is_unspecified else host


#: Where a deployment keeps its clock pairs (`deploy.sh` record), as
#: `compass.tools.drive.clock_pair` writes them.
CLOCK_PAIRS = "clock_pairs.jsonl"


class Offsets:
    """A node's pairs, as CLOCK_PAIRS holds them: its offset, that node's
    clock less this one's, at an instant of that node's clock, in seconds;
    piecewise linear between its pairs and the nearest pair's outside them."""

    def __init__(self, rows: list):
        """`rows`, each ``(mono_ns, offset_ns, error_ns)``. Each pair is an
        instant of that node's clock, its `mono_ns` plus its `offset_ns`; of
        two at or out of that order, as only an exchange's error can put them,
        the one of smaller error is kept."""
        kept = []
        for row in sorted(rows):
            if kept and row[0] + row[1] <= kept[-1][0] + kept[-1][1]:
                if row[2] < kept[-1][2]:
                    kept[-1] = row
                continue
            kept.append(row)
        self.rows = kept
        self._there = [(m + o) * 1e-9 for m, o, _ in kept]

    def at(self, there_s: float) -> tuple[float, float]:
        """The offset at `there_s` on that node's clock and its error, in
        seconds: linear between the pairs either side, whose larger error it
        takes, and the nearest pair's outside them. Its offset is linear in
        this node's clock between two pairs, as c2verify's c2split.py takes
        it, and so in that node's too, between the same two instants."""
        k = bisect.bisect_right(self._there, there_s)
        if k in (0, len(self.rows)):
            _, offset, error = self.rows[min(k, len(self.rows) - 1)]
            return offset * 1e-9, error * 1e-9
        (_, a, ea), (_, b, eb) = self.rows[k - 1], self.rows[k]
        x0, x1 = self._there[k - 1], self._there[k]
        offset = a * 1e-9 + (there_s - x0) / (x1 - x0) * (b - a) * 1e-9
        return offset, max(ea, eb) * 1e-9


def read_clock_pairs(path) -> dict:
    """The pairs in the CLOCK_PAIRS file at `path`, an `Offsets` a node."""
    rows = {}
    with open(path, "rb") as lines:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                held = json.loads(line)
                row = (held["mono_ns"], held["offset_ns"], held["error_ns"])
                name = held["node"]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path} line {n} is no clock pair: {error}")
            rows.setdefault(name, []).append(row)
    return {name: Offsets(held) for name, held in rows.items()}


READY_FILE, LOG_FILE, RUN_JSON, STEPS = "server.json", "server.log", "run.json", "steps"


RUN_FILE = "run_file.json"


#: The words that start a deployment's instance or its router.
MARKERS = ("--prefill", "--decode", "--router")


#: The command that makes a prefill or decode instance's law, `fit` its
#: `compass fit` command: each `deploy.sh record` deployment writes the side's
#: record in OUT/<side>.
SIDE_LAW = (
    "deploy.sh OUT record of the deployment, then compass fit {fit} on each OUT/{side}"
)


def response_id(responses) -> str | None:
    """The `id` of the first data chunk: an SSE message's `data`, or a body."""
    for r in responses or ():
        texts = [p.get("value") for p in r.get("packets", ()) if p["name"] == "data"]
        texts += [r["text"]] if "text" in r else []
        if texts:
            try:
                return json.loads(texts[0]).get("id")
            except (TypeError, ValueError, AttributeError):
                return None
    return None


#: The file a run's per-request split is written to (`report.split`).
FILE = "request_split.json"
#: The verdicts, in OUT.
REUSE = "reuse.json"
#: Each candidate's state, in OUT.
STATES = "states.json"
#: A budget space's layouts, each side's with its state, and its pairs', in OUT.
LAYOUTS = "layouts.json"
#: Where each candidate's calibration writes, and each point starts, in OUT.
CAL, STARTS = "cal", "starts"
#: The file a calibration appends each step's start, end or failure to, in its
#: directory, and ``end calibration`` once it has fitted both laws.
STATUS = "status"
#: What makes a law an earlier candidate's calibration makes at its key: that
#: calibration, named by its candidate and its directory, and the store it
#: publishes into.
BORROWED = (
    "{}'s calibration in {}, whose law is at this configuration's key, "
    "publishing into {}"
)
#: The file a calibration writes its inputs to, in its directory: a line
#: ``store <path>`` names the store it publishes into, when one was named; a
#: side pair's, a line ``STORE=<path>``.
INPUTS = "inputs"
#: A candidate's calibration directory after its first, in OUT's `CAL`, by
#: its count from 2: no candidate's name holds a ``+``.
AGAIN = "{}+{}"
#: Where a point's verdicts on the step roofline go, in place of law verdicts,
#: when SPACE names it the backend; and why one serves.
ROOFLINE = "roofline"


def calibrating(out: Path, name: str) -> tuple[Path, Path | None]:
    """Where candidate `name`'s calibration runs, in `out`'s `CAL`: its latest
    directory, ``<name>`` or the last of ``<name>+2``, ``<name>+3``, ... there,
    and None; or, once the calibration there has ended, the next, and that
    one, since `calibrate.sh` records nothing more where one has ended."""
    cal, k = Path(out) / CAL, 2
    while (cal / AGAIN.format(name, k)).is_dir():
        k += 1
    latest = cal / (AGAIN.format(name, k - 1) if k > 2 else name)
    return (cal / AGAIN.format(name, k), latest) if _ended(latest) else (latest, None)


def _ended(directory: Path) -> bool:
    """Whether the calibration in `directory` has ended: its status file's
    last line is the ``end calibration`` a run that fits both laws writes."""
    status = directory / STATUS
    said = status.read_text().splitlines() if status.is_file() else []
    return bool(said) and said[-1].split()[1:3] == ["end", "calibration"]


def _candidate(directory: Path) -> str:
    """The candidate whose calibration runs in `directory`, ``<name>`` or one
    `AGAIN` names after it."""
    return directory.name.partition("+")[0]


def switches(candidate: dict, verdicts: dict) -> dict:
    """The run switches a point of `candidate` whose law `verdicts` these are
    runs under: on xPyD, the ``run_switches`` of the side pair entry the reuse
    check found naming its sides' laws (``pair``); none where it found none or
    the entry states none, and on one server. A ValueError refuses sides whose
    laws two entries name, or an entry and none, as a deployment runs under one
    set, and ``run_switches`` that are no map of variables to strings."""
    if candidate["deployment"] == "single":
        return {}
    pairs = {side: law.get("pair") for side, law in verdicts["law"].items()}
    if len(set(pairs.values())) > 1:
        each = ", ".join(f"its {s} side's by {p or 'none'}" for s, p in pairs.items())
        raise ValueError(
            "a deployment runs under one side pair's run switches, and side pair "
            f"entries name its laws apart: {each}"
        )
    if not (pair := next(iter(pairs.values()), None)):
        return {}
    held = json.loads(Path(pair).read_text()).get("run_switches", {})
    if not isinstance(held, dict) or not all(isinstance(v, str) for v in held.values()):
        raise ValueError(
            f"{pair}'s run_switches are no map of each variable to its string "
            "value, which a point on the laws it names runs under"
        )
    return held


def _said(log: Path, last: bool = False) -> str | None:
    """The exception line of the first traceback in `log`, else an argument
    parser's error line, else, with `last`, its last line."""
    lines = [line for line in log.read_text("utf-8", "replace").splitlines() if line]
    for i, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last):"):
            return next((a for a in lines[i + 1 :] if not a[0].isspace()), None)
    if error := next((line for line in lines if ": error: " in line), None):
        return error
    return lines[-1] if last and lines else None


def started_store(directory: Path) -> str | None:
    """The store the `INPUTS` of the calibration started in `directory` name,
    None when they name none or no calibration started there."""
    return _started_input(directory, "store")


def _started_input(directory: Path, field: str) -> str | None:
    """What the line of the `INPUTS` of the calibration started in `directory`
    that `field` and a space, or a side pair's that `field` and ``=``, opens
    holds after it, None when they hold none or no calibration started
    there."""
    inputs = directory / INPUTS
    given = inputs.read_text().splitlines() if inputs.is_file() else []
    opens = (f"{field} ", f"{field}=")
    return next((s[len(field) + 1 :] for s in given if s.startswith(opens)), None)


@contextlib.contextmanager
def _env(env: dict):
    """This process's environment with `env` set, as the instance's server
    runs under; restored after."""
    saved = dict(os.environ)
    os.environ.update(env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
