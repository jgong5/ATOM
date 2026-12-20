# SPDX-License-Identifier: MIT
"""A client run's export, written from an aiperf run's raw records.

    python -m atom.compass.parity.client_run ARTIFACTS

ARTIFACTS is the artifact directory of an aiperf run at ``--export-level raw``;
its ``client_run.json`` gets the export `served` reads. ``requests`` names the
requests of aiperf's profiling phase and ``warmup`` those of its warmup phase,
so a reader can see the warmup ran and which steps it took. `served` reads
``requests`` alone: a step holding only warmup requests belongs to no client
run, and one holding a warmup and a profiling request belongs to the profiling
request's. Each request is named by the ``id`` of the first data chunk the
server sent it, the id the step record names it by; its trace is its
``conversation_id`` up to any ``::``, which aiperf's trace loader appends to
name the conversations it derives from one trace; and its request parameters
are its payload less the prompt, the model, the output length and the stream's
framing. A request that got no response id, cancelled or failed before its
first chunk, is listed under ``unnamed`` by its ``x_request_id``, phase and
trace, so a reader knows which requests aiperf sent the export cannot name.
A record whose payload aiperf left out
(``AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true``) takes its request parameters from
the endpoint's ``extra`` inputs, all aiperf adds to a weka trace request's
payload.
``traces`` names every trace aiperf was given: the ``id`` of each weka trace
its input config's dataset holds, a file or each
``*.json`` of a directory, as aiperf's weka trace loader reads them. Which of
them a run's finished requests came from moves with its schedule, since aiperf
records nothing of a request in flight at its cutoff. ``sessions`` gives each
of them whose file is named by a number that number, its session:
`cctraces_sim.sh` names each trace's file by its line in the traces it splits,
counted from 0. ``arguments`` names, by its path in the input config, all else
there that decides which requests aiperf sends, when, and what each asks for:
every field of each phase (concurrency, duration, grace period, warmup) and of
the dataset but its path (its seed), the endpoint's `ENDPOINT` fields, and the
scenario; and the export's ``benchmark_id``, which marks each conversation's
first turn, so every prompt's length moves with it.

An aiperf ended before it wrote its export leaves only the raw records its
record processors had flushed (`PARTS`): the export then names each of them as
above, and states no ``traces``, ``sessions`` or ``arguments``, and a stripped
record's request parameters as None, since only aiperf's export states them.
A processor buffers its raw records, so a killed aiperf loses those of
requests that finished last; aiperf's per-request metrics (`METRICS`), which
name no response id, may still hold some, and the export lists each such
request under ``unnamed``. A request aiperf cancelled in flight is in neither,
so no export names it. aiperf's graceful stop (SIGINT) flushes both.
"""

import argparse
import json
from pathlib import Path

from compass.cost.records import RAW

#: The raw records aiperf's record processors write in batches as requests
#: finish, which aiperf joins into `RAW` once its run ends, and removes.
PARTS = "raw_records/*.jsonl"
#: aiperf's metrics of each finished request, flushed apart from its raw records.
METRICS = "profile_export.jsonl"
#: aiperf's export, whose `input_config` names the dataset aiperf was given.
AIPERF = "profile_export_aiperf.json"
NAME = "client_run.json"
#: aiperf's phases, as a raw record's `benchmark_phase` states them.
WARMUP, PROFILING = "warmup", "profiling"
#: Payload fields that are not request parameters.
NOT_SAMPLING = frozenset(
    {
        "messages",
        "prompt",
        "tools",
        "model",
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
    }
)
#: The endpoint's fields that shape what a request asks for, how long aiperf
#: waits on it (ATOM aborts a request whose client leaves), or how aiperf
#: counts its tokens. The others say where and how it connects, or shape a
#: request as no documented client run does (`template`, `headers`).
ENDPOINT = ("type", "streaming", "use_server_token_count", "extra", "timeout")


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


def given(artifacts) -> dict:
    """The traces of the one dataset aiperf was given, as its export names it,
    each to its file's name when that is a number, else None. aiperf records
    the path as typed, so only an absolute one names the traces it read."""
    config = json.loads((Path(artifacts) / AIPERF).read_text())["input_config"]
    if len(config["datasets"]) != 1:
        names = [d.get("name") for d in config["datasets"]]
        raise ValueError(f"aiperf was given datasets {names}, not one")
    (d,) = config["datasets"]
    if d.get("format") != "weka_trace" or not d.get("path"):
        raise ValueError(f"aiperf's dataset {d['name']} is not weka traces at a path")
    path = Path(d["path"])
    if not path.is_absolute():
        raise ValueError(f"aiperf's dataset {d['name']} path {path} is not absolute")
    files = path.glob("*.json") if path.is_dir() else [path]
    return {
        json.loads(f.read_text())["id"]: int(f.stem) if f.stem.isdigit() else None
        for f in files
    }


def arguments(artifacts) -> dict:
    """The export's ``arguments``, from aiperf's export in `artifacts`."""
    export = json.loads((Path(artifacts) / AIPERF).read_text())
    config = export["input_config"]
    (d,) = config["datasets"]
    out = {
        f"phases.{p['name']}.{k}": v
        for p in config["phases"]
        for k, v in p.items()
        if k != "name"
    }
    out |= {
        f"datasets.{d['name']}.{k}": v
        for k, v in d.items()
        if k not in ("name", "path")
    }
    out |= {f"endpoint.{k}": config["endpoint"].get(k) for k in ENDPOINT}
    return out | {
        "scenario": config.get("scenario"),
        "benchmark_id": export["benchmark_id"],
    }


def records(path):
    """Each raw record at `path`, read a line at a time, in bytes, so lines end
    at \\n only, which JSON escapes inside strings: aiperf writes a string's
    U+2028 unescaped, where str.splitlines would cut."""
    with open(path, "rb") as lines:
        for line in lines:
            yield json.loads(line.decode())


def _unnamed(meta) -> dict:
    """A request the export cannot name, by its raw record's `metadata`."""
    trace = meta["conversation_id"].split("::", 1)[0]
    return {
        "x_request_id": meta.get("x_request_id"),
        "phase": meta["benchmark_phase"],
        "trace": trace,
    }


def write(artifacts) -> tuple[Path, dict, int]:
    """Write `artifacts`' export; its path, the export, and how many requests
    it cannot name."""
    artifacts, named, unnamed = Path(artifacts), {PROFILING: {}, WARMUP: {}}, []
    recorded = set()
    exported = (artifacts / AIPERF).is_file()
    traces = given(artifacts) if exported else {}
    args = arguments(artifacts) if exported else {}
    raws = [artifacts / RAW]
    if not raws[0].is_file() and not (raws := sorted(artifacts.glob(PARTS))):
        raise ValueError(f"{artifacts} holds neither {RAW} nor {PARTS}")
    for record in (r for path in raws for r in records(path)):
        meta = record["metadata"]
        recorded.add(meta.get("x_request_id"))
        if meta["benchmark_phase"] not in named:
            raise ValueError(
                f"request {meta.get('x_request_id')} is in phase "
                f"{meta['benchmark_phase']!r}, neither {WARMUP} nor {PROFILING}"
            )
        if not meta.get("conversation_id"):
            raise ValueError(
                f"request {meta.get('x_request_id')} has no conversation_id, "
                "so no trace"
            )
        trace = meta["conversation_id"].split("::", 1)[0]
        rid = response_id(record.get("responses"))
        if rid is None:
            unnamed.append(_unnamed(meta))
            continue
        if rid in named[PROFILING] or rid in named[WARMUP]:
            raise ValueError(f"two requests got response id {rid}")
        payload = record.get("payload")
        if not payload and exported:
            payload = args["endpoint.extra"] or {}
        named[meta["benchmark_phase"]][rid] = {
            "trace": trace,
            "sampling": (
                None
                if payload is None
                else {k: v for k, v in payload.items() if k not in NOT_SAMPLING}
            ),
        }
    if raws[0].name != RAW and (artifacts / METRICS).is_file():
        lost = (r["metadata"] for r in records(artifacts / METRICS))
        unnamed += [_unnamed(m) for m in lost if m.get("x_request_id") not in recorded]
    export = {"requests": named[PROFILING], "warmup": named[WARMUP], "unnamed": unnamed}
    if exported:
        export["traces"] = sorted(traces)
        export["sessions"] = {t: s for t, s in traces.items() if s is not None}
        export["arguments"] = args
    path = artifacts / NAME
    path.write_text(json.dumps(export, sort_keys=True))
    return path, export, len(unnamed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="python -m atom.compass.parity.client_run",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("artifacts", help="an aiperf run's artifact directory")
    path, export, unnamed = write(parser.parse_args().artifacts)
    print(
        f"client_run: wrote {path}: {len(export['requests'])} profiling and "
        f"{len(export['warmup'])} warmup requests; it cannot name {unnamed}"
    )
