# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The readers and the writer a side pair's derivations share over its real 1P1D records, and where the params fits read
what they derive. Standard library only.

A real record's stamps (step entry and exit, handoff, intake) and aiperf's `start_perf_ns` are CLOCK_MONOTONIC of the
one node both sides and the client ran on, so they compare as they are."""

import gzip
import json
import re
from pathlib import Path

RANK = re.compile(r"dp(\d+)\.jsonl")


def dump(out, obj):
    """OBJ as one gzipped JSON document at OUT."""
    with gzip.open(out, "wt") as f:
        json.dump(obj, f)


def derived(out, record, point, name):
    """A calibration OUT's derived input NAME of a record's point, where the params fits read it:
    OUT/derived/<record>/<point>/<NAME>.json.gz, the point's ':' written '_' (`aps_fit.py` joins two inputs with ':').
    """
    return Path(out) / "derived" / record / point.replace(":", "_") / f"{name}.json.gz"


def dp_ranks(steps):
    """The DP ranks a steps dir records, one step file dp<r>.jsonl each, in order."""
    return sorted(
        int(m[1]) for p in Path(steps).iterdir() if (m := RANK.fullmatch(p.name))
    )


def jl(path):
    """The JSON lines of PATH, read through gzip when it ends in .gz; blank lines skipped."""
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def plain_or_gz(path):
    """PATH, or PATH.gz where PATH does not exist: an aiperf export, read either way."""
    path = Path(path)
    return path if path.exists() else path.with_name(path.name + ".gz")


def is_sim(deploy):
    """Whether DEPLOY is a simulated deployment: `deploy.sh` writes its run file there for every command but record."""
    return (Path(deploy) / "run_file.json").exists()


def metric(record, name):
    """The value of an aiperf export record's metric NAME, None where it has none."""
    return ((record.get("metrics") or {}).get(name) or {}).get("value")


def profiling(point):
    """The profiled requests of a client run, POINT its point dir: {response id: dict(ttft_s, e2el_s, isl, osl, conv,
    turn, send_ns, xid)}, send_ns aiperf's `start_perf_ns`. A request cancelled, failed or without TTFT or latency is
    left out, and so is one whose raw export holds no response id."""
    art = Path(point) / "artifacts"
    rec = {}
    for r in jl(plain_or_gz(art / "profile_export.jsonl")):
        md = r.get("metadata", {})
        if (
            md.get("benchmark_phase") != "profiling"
            or md.get("was_cancelled")
            or r.get("error")
        ):
            continue
        ttft, e2el = metric(r, "time_to_first_token"), metric(r, "request_latency")
        if ttft is None or e2el is None:
            continue
        rec[md["x_request_id"]] = {
            "ttft_s": ttft / 1e3,
            "e2el_s": e2el / 1e3,
            "isl": metric(r, "input_sequence_length"),
            "osl": metric(r, "output_sequence_length"),
            "conv": md.get("conversation_id"),
            "turn": md.get("turn_index"),
        }
    out = {}
    for d in jl(plain_or_gz(art / "profile_export_raw.jsonl")):
        xid = d["metadata"]["x_request_id"]
        if xid not in rec:
            continue
        rid = None
        for resp in d.get("responses") or ():
            texts = [
                p.get("value")
                for p in resp.get("packets", ())
                if p.get("name") == "data"
            ]
            texts += [resp["text"]] if "text" in resp else []
            if texts:
                try:
                    rid = json.loads(texts[0]).get("id")
                except (TypeError, ValueError, AttributeError):
                    rid = None
                break
        if rid:
            out[rid] = rec[xid] | {"send_ns": d["start_perf_ns"], "xid": xid}
    return out
