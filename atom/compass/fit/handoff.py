# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass fit handoff`: what a recorded P/D run's early handoffs and chunked
KV transfers took (ROCm/ATOM #3773 + #3976, #4064), read off the stamps its
record holds, for the simulation's stated departures to be fitted or checked
against.

    compass fit handoff RECORD... --out FILE

Each RECORD is a `deploy.sh record` deployment directory: its prefill and
decode instances (`atom.compass.validate.runs.sides`), each instance's step
record under ``steps/``, and beside them the router's stamps
(`atom.compass.parity.early.ROUTER_STAMPS`) and, across nodes, the clock pairs
(`atom.compass.drive.clock_pair`), by which every instance's stamps are put on
the deployment node's clock (`atom.compass.parity.early.instance_clock`).
Name calibration (CAL) records only: what this writes is a parameter or a
check of one, and a validation target's record graded against the simulation
must not be among what it is fitted on.

It reads, under each instance's ``steps/``: a prefill worker's chunked
transfers and writes (``*.chunks.jsonl``, ``*.writes.jsonl``,
`atom.compass.parity.writes`), a decode worker's writes and receives
(``*.writes.jsonl``, ``*.recvs.jsonl``), a prefill engine core's early answers
(``dp*.early.jsonl``) and its API server's early requests
(``early.frontend.jsonl``, `atom.compass.parity.early`). FILE gets one entry
per quantity it could read, each with its ``source``, the files it read and
their sha256, and its ``method``; one it could not read is under
``unfitted`` with why:

- ``chunk_link``: each chunk's write, from its first `_rdma_write` call's
  start to its last call's end over its bytes, those whose span no other
  write of its HCA overlapped (``solo``) fitted to ``latency + bytes /
  bandwidth`` on relative error (as `scripts/compass/rdma_link.py`'s `link`),
  over all HCAs and per HCA, beside the per-chunk rate's quantiles: the
  simulation's per-chunk rate on the link or fabric rail, which prices an
  intermediate chunk at bandwidth alone.
- ``publication_to_write_s``: per chunk whose reader was already waiting when
  the publication that released it was made, from that publication (the
  forward's return to the host, where the simulation publishes) to its first
  RDMA call's start, and its ``parts``: the reader's wake (``wake``), its
  synchronize on the chunk's GPU event (``gpu_event``) and its preparation of
  the write (``prepare``).
- ``early_answer_s``: per early answer, from the engine core's send
  (`EarlyAnswerSender.send`'s entry) to the API server listener's receipt,
  both on prefill's node: the simulation's output channel lookahead
  (``ipc_out_s``) prices it.
- ``final_write``: per chunked transfer whose model writes per-request state
  after its handoff: ``tail_s`` from the handoff reaching the reader to its
  write-done sent, with ``parts`` (``to_write``, the final state write's
  ``write`` and the write-done's ``notify``), and the final write's bytes by
  its calls' label (``slot`` its state slot and staging row).
- ``kv_write_req_s``: per write request, from decode's send's return to
  prefill's listener's receipt, decode's clock put on the deployment's by its
  clock pairs, whose ``clock_error_s`` bounds it: the write request's hop,
  which a law file states.
- ``fence``: per write request decode's write-request thread waited on #4064's
  write fences for, the wait's seconds, its polls, and from the last poll that
  found a fence running to the wait's end (``after_busy_s``), which the
  simulation's ``WRITE_FENCE_POLL_S`` polls price.
- ``decode_receive``: per receive decode completed, from the last write-done
  to its completion (``complete_s``) and from it to the runner's taking it
  (``hand_in_s``).
- ``router``: per early handoff the router stamped, its turn from line 1 to
  decode's send (``line1_to_send_s``) and from line 2 to prefill's load
  dropped (``line2_to_drop_s``).

Each quantile set is ``n``, ``p10``, ``p50``, ``p90`` and ``mean``, seconds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atom.compass.parity import early
from atom.compass.parity.writes import CHUNKS, RECVS
from atom.compass.validate.runs import SIDES, sides

PROG = "compass fit handoff"
WRITES = ".writes.jsonl"
#: Fewest solo chunks a link fit takes.
MIN_SOLO = 3


def _quantiles(values) -> dict:
    v = np.array(list(values), dtype=np.float64)
    if not len(v):
        return {"n": 0}
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return {
        "n": len(v),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "mean": float(v.mean()),
    }


def link(rows) -> tuple[float, float]:
    """``(latency s, bandwidth B/s)`` of ``t = latency + n / bandwidth`` over
    ``(n, t)`` rows, least squares on relative error (``latency / t + (n / t)
    / bandwidth`` against 1), as `scripts/compass/rdma_link.py`'s `link`."""
    a = np.array([[1 / t, n / t] for n, t in rows], dtype=np.float64)
    (latency, per_byte), *_ = np.linalg.lstsq(a, np.ones(len(a)), rcond=None)
    return float(latency), float(1 / per_byte) if per_byte > 0 else float("inf")


class _Sources:
    """The files a quantity read, hashed as read."""

    def __init__(self, roots) -> None:
        self.roots = [Path(r).resolve() for r in roots]
        self.digests: dict[Path, str] = {}

    def lines(self, path: Path) -> list[dict]:
        data = path.read_bytes()
        self.digests[path.resolve()] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.decode().splitlines() if line]

    def text(self, path: Path) -> str:
        data = path.read_bytes()
        self.digests[path.resolve()] = hashlib.sha256(data).hexdigest()
        return data.decode()

    def named(self, paths) -> dict:
        """``{"files", "sha256"}`` of `paths`, each read before: relative to its
        record, and one digest over theirs in order."""
        paths = sorted(Path(p).resolve() for p in paths)
        names = []
        for p in paths:
            root = next((r for r in self.roots if p.is_relative_to(r)), None)
            names.append(
                str(p if root is None else Path(root.name) / p.relative_to(root))
            )
        total = hashlib.sha256("".join(self.digests[p] for p in paths).encode())
        return {"files": names, "sha256": total.hexdigest()}


class _Deployment:
    """One record's stamps, each instance's put on the deployment node's clock."""

    def __init__(self, root: Path, src: _Sources) -> None:
        self.root = root
        found = sides(root)
        self.prefills = [p for p in found if p.name.startswith(SIDES[0])]
        self.decodes = [p for p in found if p.name.startswith(SIDES[1])]
        if not self.prefills or not self.decodes:
            raise ValueError(
                f"{root}: no prefill and decode instance directories; name a "
                "deploy.sh record's deployment directory"
            )
        self.clock_error_s = 0.0
        self.files: dict[str, list[Path]] = {}
        self.sources, self.readers, self.p_writes = {}, [], []
        self.senders, self.frontend = {}, {}
        for inst in self.prefills:
            here, error = early.instance_clock(inst)
            self.clock_error_s = max(self.clock_error_s, error)
            steps = inst / "steps"
            for path in sorted(steps.rglob(f"*{CHUNKS}")):
                self._note("chunks", path)
                for line in src.lines(path):
                    line = _moved(line, here)
                    if line.get("kind") == "source":
                        self.sources[line["transfer_id"]] = line
                    else:
                        self.readers.append(line | {"file": path.name})
            for path in sorted(steps.rglob(f"*{WRITES}")):
                self._note("p_writes", path)
                self.p_writes += [_moved(w, here) for w in src.lines(path)]
            # Hashed as `src` reads them, then read by their own readers.
            for path in sorted(steps.glob(f"dp*{early.SENDER_SUFFIX}")):
                self._note("senders", path)
                src.lines(path)
            for t, line in early.read_senders(steps).items():
                self.senders[t] = _moved(line, here)
            if (steps / early.FRONTEND).is_file():
                self._note("frontend", steps / early.FRONTEND)
                src.lines(steps / early.FRONTEND)
            for t, line in early.read_frontend(steps).items():
                self.frontend[t] = _moved(line, here)
        self.d_writes, self.recvs = [], []
        for inst in self.decodes:
            here, error = early.instance_clock(inst)
            self.clock_error_s = max(self.clock_error_s, error)
            steps = inst / "steps"
            for path in sorted(steps.rglob(f"*{WRITES}")):
                self._note("d_writes", path)
                self.d_writes += [_moved(w, here) for w in src.lines(path)]
            for path in sorted(steps.rglob(f"*{RECVS}")):
                self._note("recvs", path)
                self.recvs += [_moved(r, here) for r in src.lines(path)]
        path = root / early.ROUTER_STAMPS
        self.router = {}
        if path.is_file():
            self._note("router", path)
            src.text(path)
            self.router = early.read_router(path)

    def _note(self, kind: str, path: Path) -> None:
        self.files.setdefault(kind, []).append(path)


def _moved(line, here):
    """`line` with every stamp it holds (a key ``t_*``, an int or nested
    lists of them, or a ``published`` or ``rdma`` list's leading times) put
    on the deployment node's clock by `here`."""

    def move(v):
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, int):
            return here(v)
        if isinstance(v, list):
            return [move(x) for x in v]
        return v

    out = {}
    for k, v in line.items():
        if k.startswith("t_"):
            out[k] = move(v)
        elif k == "published":
            out[k] = [[here(t), n] for t, n in v]
        elif k in ("chunks",):
            out[k] = [_moved(c, here) for c in v]
        elif k == "final" and v is not None:
            out[k] = _moved(v, here)
        elif k == "rdma":
            out[k] = [[here(c[0]), here(c[1]), *c[2:]] for c in v]
        else:
            out[k] = v
    return out


def chunk_link(deps, src) -> dict:
    spans, files = [], []
    for dep in deps:
        files += dep.files.get("chunks", []) + dep.files.get("p_writes", [])
        for r in dep.readers:
            for c in r["chunks"]:
                if c["rdma"]:
                    spans.append(_span(c["rdma"], r.get("hca"), chunk=True))
        # The legacy writes share the HCA: a chunk beside one is no solo chunk.
        for w in dep.p_writes:
            if w.get("rdma") and w.get("hca") is not None:
                spans.append(_span(w["rdma"], w["hca"], chunk=False))
    chunks = [s for s in spans if s["chunk"] and s["n"] > 0 and s["t"] > 0]
    if not chunks:
        raise ValueError("no chunked transfer's chunk wrote any bytes")
    by_hca: dict = {}
    for s in spans:
        by_hca.setdefault(s["hca"], []).append(s)
    for held in by_hca.values():
        held.sort(key=lambda s: s["start"])
        for s in held:
            s["solo"] = not any(
                o is not s and o["start"] < s["end"] and s["start"] < o["end"]
                for o in held
            )
    solo = [s for s in chunks if s["solo"]]
    out = {
        "chunks": len(chunks),
        "solo": len(solo),
        "rate_bytes_per_s": _quantiles(s["n"] / s["t"] for s in chunks),
        "solo_rate_bytes_per_s": _quantiles(s["n"] / s["t"] for s in solo),
        "bytes": _quantiles(s["n"] for s in chunks),
        "source": src.named(files),
        "method": (
            "each chunk's span, its first _rdma_write call's start to its last "
            "call's end, over the bytes its calls were handed; latency + bytes / "
            "bandwidth on relative error over the solo chunks (no other write "
            "of their HCA overlapping)"
        ),
    }
    if len(solo) < MIN_SOLO:
        out["unfitted"] = f"{len(solo)} solo chunks; the fit takes {MIN_SOLO}"
        return out
    rows = [(s["n"], s["t"]) for s in solo]
    out["latency_s"], out["bandwidth_bytes_per_s"] = link(rows)
    out["per_hca"] = {}
    for hca in sorted(h for h in by_hca if h is not None):
        held = [(s["n"], s["t"]) for s in solo if s["hca"] == hca]
        if len(held) >= MIN_SOLO:
            lat, bw = link(held)
            out["per_hca"][hca] = {
                "solo": len(held),
                "latency_s": lat,
                "bandwidth_bytes_per_s": bw,
            }
    return out


def _span(rdma, hca, chunk: bool) -> dict:
    start, end = min(c[0] for c in rdma), max(c[1] for c in rdma)
    n = sum(c[2] for c in rdma)
    t = (end - start) * 1e-9
    return {"start": start, "end": end, "t": t, "n": n, "hca": hca, "chunk": chunk}


def publication_to_write(deps, src) -> dict:
    took, parts, files = [], {"wake": [], "gpu_event": [], "prepare": []}, []
    for dep in deps:
        files += dep.files.get("chunks", [])
        for r in dep.readers:
            source = dep.sources.get(r["transfer_id"])
            if source is None:
                continue
            published = source["published"]
            for c in r["chunks"]:
                if not c["rdma"] or "t_exec_ns" not in c:
                    continue
                end = c["blocks"][1]
                pub = next((t for t, n in published if n >= end), None)
                # Released by that publication: the reader waited before it.
                if pub is None or not c["t_wait_ns"][0] <= pub <= c["t_wait_ns"][1]:
                    continue
                first = min(x[0] for x in c["rdma"])
                took.append((first - pub) * 1e-9)
                parts["wake"].append((c["t_wait_ns"][1] - pub) * 1e-9)
                parts["gpu_event"].append(
                    (c["t_exec_ns"][0] - c["t_wait_ns"][1]) * 1e-9
                )
                parts["prepare"].append((first - c["t_exec_ns"][0]) * 1e-9)
    if not took:
        raise ValueError(
            "no chunk whose reader waited for the publication that released it"
        )
    return _quantiles(took) | {
        "parts": {k: _quantiles(v) for k, v in parts.items()},
        "source": src.named(files),
        "method": (
            "per chunk whose reader's wait_chunk was entered before the "
            "publication (publish_prefill_chunks's entry, at the forward's host "
            "return) that first published its last block: that publication to "
            "its first RDMA call's start"
        ),
    }


def early_answer(deps, src) -> dict:
    took, files = [], []
    for dep in deps:
        files += dep.files.get("senders", []) + dep.files.get("frontend", [])
        for t, line in dep.frontend.items():
            sent = dep.senders.get(t)
            if sent is not None and line.get("t_answer_ns") is not None:
                took.append((line["t_answer_ns"] - sent["t_send_ns"][0]) * 1e-9)
    if not took:
        raise ValueError(
            "no early answer both sent by an engine core and received by its "
            "API server in the records"
        )
    return _quantiles(took) | {
        "source": src.named(files),
        "method": (
            "per transfer id, EarlyAnswerSender.send's entry in the engine core "
            "to the API server listener's run of the request's callback"
        ),
    }


def final_write(deps, src) -> dict:
    tail, to_write, write, notify, files = [], [], [], [], []
    labels: dict = {}
    for dep in deps:
        files += dep.files.get("chunks", [])
        for r in dep.readers:
            final = r.get("final")
            if not final or not r.get("t_handoff_ns") or not r.get("t_notify_ns"):
                continue
            handed = r["t_handoff_ns"][1]
            tail.append((r["t_notify_ns"][1] - handed) * 1e-9)
            to_write.append((final["t_exec_ns"][0] - handed) * 1e-9)
            write.append((final["t_exec_ns"][1] - final["t_exec_ns"][0]) * 1e-9)
            notify.append((r["t_notify_ns"][1] - r["t_notify_ns"][0]) * 1e-9)
            for c in final["rdma"]:
                label = c[3] if len(c) > 3 else None
                labels.setdefault(str(label), []).append(c[2])
    if not tail:
        raise ValueError("no chunked transfer with a final state write")
    return {
        "tail_s": _quantiles(tail),
        "parts": {
            "to_write": _quantiles(to_write),
            "write": _quantiles(write),
            "notify": _quantiles(notify),
        },
        "bytes_by_label": {k: _quantiles(v) for k, v in sorted(labels.items())},
        "source": src.named(files),
        "method": (
            "per chunked transfer: wait_handoff's return to its write-done's "
            "send's return, through the final _execute_block_slot_transfer"
        ),
    }


def kv_write_req(deps, src) -> dict:
    took, files, error = [], [], 0.0
    for dep in deps:
        files += dep.files.get("d_writes", []) + dep.files.get("chunks", [])
        files += dep.files.get("p_writes", [])
        error = max(error, dep.clock_error_s)
        sent = {}
        for w in dep.d_writes:
            if w.get("t_send_ns"):
                sent[w["request_id"], w.get("write_nonce")] = w["t_send_ns"][0][1]
        received = [
            line
            for line in (*dep.readers, *dep.p_writes)
            if line.get("t_receipt_ns") is not None
        ]
        for line in received:
            key = (line["request_id"], line.get("write_nonce"))
            if key in sent:
                took.append((line["t_receipt_ns"] - sent[key]) * 1e-9)
    if not took:
        raise ValueError(
            "no write request both sent by a decode rank and received by a "
            "prefill rank in the records"
        )
    return _quantiles(took) | {
        "clock_error_s": error,
        "source": src.named(files),
        "method": (
            "per write request (decode's request id and nonce): the return of "
            "decode's send of it to prefill's listener's receipt (a chunked "
            "request's queueing, a whole one's deadline stamp)"
        ),
    }


def fence(deps, src) -> dict:
    waits, polls, after, files = [], [], [], []
    for dep in deps:
        files += dep.files.get("d_writes", [])
        for w in dep.d_writes:
            if w.get("t_fence_ns") is None:
                continue
            enter, exit_ = w["t_fence_ns"]
            waits.append((exit_ - enter) * 1e-9)
            polls.append(w["fence_polls"])
            if w.get("t_fence_busy_ns") is not None:
                after.append((exit_ - w["t_fence_busy_ns"]) * 1e-9)
    if not waits:
        raise ValueError("no write request waited on a polled write fence")
    return {
        "wait_s": _quantiles(waits),
        "polls": _quantiles(polls),
        "after_busy_s": _quantiles(after),
        "source": src.named(files),
        "method": (
            "per write request, the write-request thread's _wait_write_fences "
            "that preceded its send: its span, its query calls, and from the "
            "last query that found a fence running to the wait's end"
        ),
    }


def decode_receive(deps, src) -> dict:
    complete, hand_in, files = [], [], []
    for dep in deps:
        files += dep.files.get("recvs", []) + dep.files.get("d_writes", [])
        done = {}
        for w in dep.d_writes:
            if w.get("t_write_done_ns") is not None:
                done[w["request_id"]] = max(
                    done.get(w["request_id"], 0), w["t_write_done_ns"]
                )
        for r in dep.recvs:
            if r["failed"]:
                continue
            if r["request_id"] in done:
                complete.append((r["t_complete_ns"][1] - done[r["request_id"]]) * 1e-9)
            if r.get("t_finished_ns") is not None:
                hand_in.append((r["t_finished_ns"] - r["t_complete_ns"][1]) * 1e-9)
    if not complete and not hand_in:
        raise ValueError("no receive decode completed in the records")
    return {
        "complete_s": _quantiles(complete),
        "hand_in_s": _quantiles(hand_in),
        "source": src.named(files),
        "method": (
            "per receive: its last write-done's arrival to _complete_recv's "
            "return, and that to the return of the get_finished that handed it "
            "to the runner"
        ),
    }


def router(deps, src) -> dict:
    send, drop, files = [], [], []
    for dep in deps:
        files += dep.files.get("router", [])
        for stamps in dep.router.values():
            if {"l1", "d"} <= stamps.keys():
                send.append((stamps["d"] - stamps["l1"]) * 1e-9)
            if {"l2", "drop"} <= stamps.keys():
                drop.append((stamps["drop"] - stamps["l2"]) * 1e-9)
    if not send and not drop:
        raise ValueError(
            f"no router stamps ({early.ROUTER_STAMPS}; deploy.sh record sets "
            "ATOM_COMPASS_ROUTER_STAMPS)"
        )
    return {
        "line1_to_send_s": _quantiles(send),
        "line2_to_drop_s": _quantiles(drop),
        "source": src.named(files),
        "method": "per transfer id, the router's own stamps",
    }


#: Each quantity FILE holds, in order, and its reader.
QUANTITIES = {
    "chunk_link": chunk_link,
    "publication_to_write_s": publication_to_write,
    "early_answer_s": early_answer,
    "final_write": final_write,
    "kv_write_req_s": kv_write_req,
    "fence": fence,
    "decode_receive": decode_receive,
    "router": router,
}


def fit_handoff(records) -> dict:
    """FILE's document over the deployment directories `records`."""
    src = _Sources(records)
    deps = [_Deployment(Path(r), src) for r in records]
    doc: dict = {
        "schema_version": 1,
        "records": [str(Path(r).resolve()) for r in records],
    }
    doc["clock_error_s"] = max(d.clock_error_s for d in deps)
    unfitted = {}
    for name, read in QUANTITIES.items():
        try:
            doc[name] = read(deps, src)
        except ValueError as e:
            unfitted[name] = str(e)
    doc["unfitted"] = unfitted
    return doc


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    parser.add_argument("records", nargs="+", metavar="RECORD")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    doc = fit_handoff(args.records)
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("records", "unfitted")}, indent=1))
