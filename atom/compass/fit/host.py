# SPDX-License-Identifier: MIT
"""`compass fit host`: the host laws, fitted on real runs' records and published.

    compass fit host RECORD... --client-run RECORD EXPORT... --store ROOT
        [--decode-client-run RECORD EXPORT...] [--intake-burst-run RECORD EXPORT...]
        [--stated-hop NAME=SECONDS...] [--ingress FILE] --out DIR

`host_laws` fits the samples' host labels by `step_linear_fit.fit_host`, under
the host key the real runner writes beside each record, and its report names
each run with every trace its steps served. On a pipeline's records it fits
each stage's samples (`Sample.stage`) apart, each `E` from its release
(`step_labels.label_run`), into one entry: each stage's ``laws``, ``admit``
and ``columns`` under ``stages``, in stage order, and the report's under its
own ``stages``, beside the frontend's terms below and the host key, once;
stages under two host keys refuse. From the tokenizer calls and HTTP
intake stamps the recorded server wrote beside its steps
(`atom.compass.run.TOKENIZER_RECORD`, `INTAKE_RECORD`) it fits the entry's
``tokenizer`` term (`step_linear_fit.fit_tokenizer`) and ``http_intake`` term
(`step_linear_fit.fit_intake`); and from those stamps, the engine's queue
handoffs and step lines, and the aiperf raw records beside each client run's
export (`client_run.RAW`, gzipped or not), its ``hops``
(`step_linear_fit.fit_hops`). A prefill side's record beside its deployment's
decode side's, both stamped on one host's clock, also gives the ``relay``
term (`step_linear_fit.fit_relay`): a prefill response's time through the
router to decode's app call, which a run delays past ``router_s``; a prefill
side whose API server answered P/D early handoffs (ROCm/ATOM #3773 + #3976,
`atom.compass.parity.early`) times it from each early answer's receipt
instead, paired by the router's stamps where the record holds them, and on
the deployment node's clock by its clock pairs, which the report's
``relay.early`` describes. Records of
a server that streamed its responses give the ``http_stream`` term
(`step_linear_fit.fit_stream`): its API loop's CPU per SSE event; a server
that streamed none has no such term to fit. A record whose server did not exit refuses: its
server's lines are where ``steps/<name>.local`` names (`atom.compass.run.LOCAL`),
not in its steps. A term the records cannot give, or a kind of
tokenizer call as ``tokenizer.<kind>`` or a hop as ``hops.<hop>``, is left out
and its reason listed under the report's ``unfitted``. The host key gains the
fields of the configuration's platform a `host_laws` key states, which a run's
spec must match, and ``fit_src``, the digest of the entry without its key
(`step_linear_fit.fit_src`), so a refit whose laws differ, by any cause, is
another entry; the entry is keyed by that host key's values and holds the run
file's `host` entry as its params.

`--stated-hop NAME=SECONDS` writes a hop no record times into the entry's
``hops``, as a committed law file states it: ``router_s``, the router's
per-request forward, which a `deploy.sh run` with a `--dp-aware` router needs
above the IPC hop it borrows for ``router_in_s``, and ``kv_write_req_s``,
Mooncake's write request (`STATED_HOPS`). The report's ``stated_hops`` names
each, so the entry says which hops were stated rather than fitted.

`--ingress FILE` states the encoding ingress in front of the deployment as the
entry's ``ingress`` term (`atom.compass.ingress`): FILE's ``ingress``, as
`compass fit ingress` writes it from the ingress's stamps, which no record
here holds. The report's ``stated_ingress`` names FILE and the term. Fit such
an entry on records taken behind that ingress: their server took each prompt's
token ids, so it rendered and tokenized nothing, and read larger bodies.

`--decode-client-run RECORD EXPORT` names a client run RECORD's server served,
as `--client-run` does, whose host samples are its decode drains alone
(`drain_cut`); the report's ``decode_client_runs`` says what each kept and
left out. Without it, the fit is as it was.

`--intake-burst-run RECORD EXPORT` names a client run of RECORD whose span,
from its first send to its last response's end by the aiperf raw records
beside EXPORT, holds bursts of requests: the ``http_intake`` term's
``fixed_s``, what a request costs the API loop while a queue stands, is then
fitted on the loop's busy periods that begin within those spans
(`step_linear_fit.fit_intake`'s ``busy``) in place of its bursts, which a
server that renders its templates off the loop never shows, so that its
``fixed_s`` was its ``idle_s``; the report's ``intake_burst_runs`` names each
span. ``idle_s``, ``per_byte_s`` and every other term are as without it.

With `host_blocks.KIND_BLOCKS_ENV` set to ``1``, the kind-block host fit
(`host_blocks`): the decode, prefill and middle launch laws take one constant
per launch path where those hold out lower than the laws `fit_host` gave, the
tokenizer and intake terms are fitted on the `--client-run`s' windows alone,
and the report's ``kind_blocks`` states the checks a calibration record's
host fit is held to. Unset, the fit is as it was.
"""

import dataclasses
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from atom.compass.artifacts import Key, Kind, keyed_platform
from atom.compass.backends import launch_features
from atom.compass.backends.step_labels import (
    STALLS,
    WAITS,
    digest,
    dp_peer_cut_on,
    dp_peer_cuts,
    group_prefills,
    launch_stall_on,
    launch_wait_on,
    queue_depths,
    record_ranks,
    stall_entry,
    stall_prices,
    wait_labels,
)
from atom.compass.backends.step_linear_fit import (
    fit_hops,
    fit_host,
    fit_intake,
    fit_relay,
    fit_src,
    fit_stream,
    fit_tokenizer,
    host_queue_spec,
    streams,
    worker_stamps,
)
from atom.compass.fit import host_blocks, publish
from atom.compass.fit.samples import client_spans
from atom.compass.ingress import KEY as INGRESS
from atom.compass.ingress import check as check_ingress
from atom.compass.parity.client_run import RAW
from atom.compass.parity.served import served
from atom.compass.run import INTAKE_RECORD, LOCAL, TOKENIZER_RECORD, worker_record
from atom.compass.validate.runs import SIDES, deployment_side

PROG = "compass fit host"


def _rank_files(record) -> list[Path]:
    """The DP rank records of the record directory `record`, in rank order, as
    `fit.samples` names its run."""
    steps = Path(record) / "steps"
    return sorted(steps.glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:]))


def record_queue_depths(records) -> dict[str, dict[int, int]]:
    """Per run (its rank records' digests, as `fit.samples` names it) of each
    record directory in `records` that stamped its intake, its steps' queue
    depths over every DP rank (`queue_depths` over its ``send`` stamps)."""
    out = {}
    for r in records:
        stamps = Path(r) / "steps" / INTAKE_RECORD
        files = _rank_files(r)
        if not stamps.is_file() or not files:
            continue
        sends = sorted(
            int(w[0])
            for w in (line.split() for line in stamps.read_text().splitlines())
            if len(w) > 2 and w[2] == "send"
        )
        ranks = [
            [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            for f in files
        ]
        out[", ".join(map(digest, files))] = queue_depths(sends, ranks)
    return out


def record_peer_cuts(records) -> dict[str, dict]:
    """Per DP run of `records` (named as `record_queue_depths` names it), what
    `step_labels.DP_PEER_CUT_ENV` cut from its lines' `W_pre`
    (`dp_peer_cuts`): the lines cut, their seconds summed and the median cut."""
    out = {}
    for r in records:
        files = _rank_files(r)
        if len(files) < 2:
            continue
        ranks = [
            [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            for f in files
        ]
        cuts = sorted(ns for c in dp_peer_cuts(ranks) for ns in c.values())
        out[", ".join(map(digest, files))] = {
            "lines": len(cuts),
            "seconds": sum(cuts) * 1e-9,
            "p50_s": cuts[len(cuts) // 2] * 1e-9 if cuts else None,
        }
    return out


def host_laws(
    samples, records=(), client_runs=(), steady=None, busy=None
) -> tuple[dict, dict]:
    """The host laws over `samples`, with the tokenizer, HTTP intake and hop
    terms of the record directories `records`, each served the client runs
    `client_runs` pairs it with by their exports, as a run file's `host` entry,
    and their report, a pipeline's stages fitted apart (`_staged`); samples
    with no host labels under a host key refuse.
    With `steady`, each record's steady client runs' host-clock windows
    (`host_blocks.steady_windows`), the kind-block host fit: the launch laws
    refitted per launch path (`host_blocks.refit`), the tokenizer and intake
    terms fitted within those windows, none in a record with none, and the
    report's ``kind_blocks``. Under ``COMPASS_FIT_LAUNCH_STALL=1``
    (`step_labels.STALL_ENV`) the entry also states `step_labels.STALLS`, per
    launch path what a rank's first launch of a shape costs
    (`step_labels.stall_prices`, which the report states with its counts),
    which a run charges (`runner.overrides.launch_stall`). Under
    ``COMPASS_FIT_LAUNCH_WAIT=1`` (`step_labels.WAIT_ENV`) each `W_launch`
    label in a host kind whose launches wait for the device end of the
    forward before them loses that wait (`step_labels.wait_labels`, which the
    report states under `step_labels.WAITS`), and the entry states those kinds
    under `step_labels.WAITS`, which a run's recurrence keeps
    (`runner.overrides.HostDeviceRecurrence`). With `busy`, per record
    directory the host-clock spans of its `--intake-burst-run`s
    (`burst_spans`), the ``http_intake`` term's ``fixed_s`` is fitted on the
    loop's busy periods within them (`step_linear_fit.fit_intake`). Under
    ``COMPASS_FIT_HOST_QUEUE`` (`step_linear_fit.HOST_QUEUE_ENV`) the listed
    segments take the records' engine queue (`record_queue_depths`); under
    ``COMPASS_FIT_DP_PEER_CUT=1`` (`step_labels.DP_PEER_CUT_ENV`), which the
    samples' labels took, the report's ``dp_peer_cut`` states the cut
    (`record_peer_cuts`). The kind-block fit, the launch waits and stalls and
    the queue column each fit one entry, so a pipeline's samples, fitted per
    stage, refuse them."""
    from scipy.spatial import QhullError

    bare = sorted(
        {s.provenance["run"] for s in samples if s.provenance["config"] is None}
    )
    if bare:
        raise ValueError(
            f"{'; '.join(bare)} holds steps with no host labels under a host key, "
            "which the real runner writes beside its record; host laws are "
            "fitted on real runs only"
        )
    for name in (TOKENIZER_RECORD, INTAKE_RECORD):
        stem, _, suffix = name.partition(".")
        for r in records:
            # The server's file, and each front-end worker's (`worker_record`).
            for named in sorted((Path(r) / "steps").glob(f"{stem}*.{suffix}{LOCAL}")):
                held = named.name[: -len(LOCAL)]
                raise ValueError(
                    f"{r}: its server did not exit, so steps/{held} does not hold "
                    f"its lines; steps/{named.name} names the file that holds "
                    f"them, {named.read_text().strip()}"
                )
    if any(s.stage for s in samples) and (
        steady is not None
        or launch_wait_on()
        or launch_stall_on()
        or host_queue_spec() is not None
    ):
        raise ValueError(
            "the samples are a pipeline's stages, fitted apart; the kind-block "
            "host fit, COMPASS_FIT_LAUNCH_WAIT, COMPASS_FIT_LAUNCH_STALL and "
            "COMPASS_FIT_HOST_QUEUE each fit one entry"
        )
    if long := launch_features.long_tokens_fit():
        # `launch_features.LONG_ENV`: each sample's `LONG_CONTEXT`, as a run predicts it.
        samples = launch_features.long_samples(samples, long)
    waits = None
    if launch_wait_on():
        # `step_labels.WAIT_ENV`: launch labels less their wait on earlier work.
        samples, waited, waits = wait_labels(samples, records)
    if host_queue_spec() is None:
        host, report = _staged(samples)
    else:
        host, report = fit_host(samples, queue=record_queue_depths(records))
    if waits is not None:
        host[WAITS], report[WAITS] = waits, waited
    if dp_peer_cut_on():
        report["dp_peer_cut"] = record_peer_cuts(records)
    if steady is not None:
        host_blocks.refit(samples, host, report)
    if launch_stall_on():
        # `step_labels.STALL_ENV`: the records' launch stalls, per launch path.
        report[STALLS] = stall_prices(map(record_ranks, records))
        host[STALLS] = stall_entry(report[STALLS])
    stamped = [r for r in records if (Path(r) / "steps" / INTAKE_RECORD).is_file()]
    windows = None if steady is None else [steady.get(Path(r), []) for r in stamped]
    queued = None if busy is None else [busy.get(Path(r), []) for r in stamped]
    steps = [Path(r) / "steps" / INTAKE_RECORD for r in stamped]
    calls = [d.with_name(TOKENIZER_RECORD) for d in steps]
    # Each API loop's stamps and tokenizer calls, the terms a loop prices fitted
    # over all of them: at --api-server-count above one each front-end worker's,
    # beside its server's (`run.worker_record`), else the server's. The hops and
    # the relay read each server's, its workers' merged in (`_stamps`).
    loops, loop_calls, of = [], [], []
    for i, d in enumerate(steps):
        for w in worker_stamps(d) or [d]:
            k = None if w == d else int(w.name.split(".")[1][1:])
            loops.append(w)
            loop_calls.append(
                calls[i]
                if k is None
                else d.with_name(worker_record(TOKENIZER_RECORD, k))
            )
            of.append(i)
    loop_windows = None if windows is None else [windows[i] for i in of]
    loop_queued = None if queued is None else [queued[i] for i in of]
    clients = [
        _client(r, [e for d, e in client_runs if Path(d) == Path(r)]) for r in stamped
    ]
    # A prefill side whose deployment's decode side stamped its intake too.
    relayed = [
        (d, sibling)
        for r, d in zip(stamped, steps)
        if Path(r).name == SIDES[0]
        and (sibling := Path(r).parent / SIDES[1] / "steps" / INTAKE_RECORD).is_file()
    ]
    # A server that streamed its responses: a non-streaming one, as a
    # prefill-decode prefill side, sends no event to price.
    streamed = any(streams(d) for d in loops)
    for term, fit in (
        ("tokenizer", lambda: fit_tokenizer(loop_calls, loops, loop_windows)),
        (
            "http_intake",
            lambda: fit_intake(loops, loop_calls, loop_windows, loop_queued),
        ),
        ("hops", lambda: fit_hops(steps, clients)),
        *([("http_stream", lambda: fit_stream(loops))] if streamed else []),
        *([("relay", lambda: fit_relay(relayed))] if relayed else []),
    ):
        try:
            if not steps:
                raise ValueError(f"no record holds steps/{INTAKE_RECORD}")
            host[term], report[term] = fit()
        except (ValueError, QhullError) as e:
            report["unfitted"][term] = str(e).splitlines()[0]
    for term in ("tokenizer", "hops"):
        for kind, why in report.get(term, {}).pop("unfitted", {}).items():
            report["unfitted"][f"{term}.{kind}"] = why.splitlines()[0]
    if host.get("hops") == {}:
        del host["hops"]
    if steady is not None:
        report["kind_blocks"] |= host_blocks.spans(stamped, windows, steps, calls)
    return host, {"provenance": publish.runs(samples), **report}


def _staged(samples) -> tuple[dict, dict]:
    """`fit_host` of `samples`, on a pipeline's each stage's apart: one entry
    under their one host key, each stage's part under ``stages``."""
    pp = 1 + max((s.stage for s in samples), default=0)
    if pp == 1:
        return fit_host(samples)
    parts = [fit_host([s for s in samples if s.stage == k]) for k in range(pp)]
    keys = [json.dumps(host["key"], sort_keys=True) for host, _ in parts]
    if len(set(keys)) > 1:
        raise ValueError(
            f"the pipeline's stages carry the host keys {' / '.join(keys)}; a "
            "pipeline's host laws are fitted under one"
        )
    stages = [{k: v for k, v in host.items() if k != "key"} for host, _ in parts]
    host = {"key": parts[0][0]["key"], "stages": stages}
    return host, {"stages": [report for _, report in parts], "unfitted": {}}


def _client(record, exports) -> dict:
    """Each request's send and ack on CLOCK_MONOTONIC, in ns, from the aiperf
    raw records beside the client runs' `exports` of `record`, as `fit_hops`
    takes them. aiperf takes ``start_perf_ns`` on that clock and states
    ``request_ack_ns`` on the wall clock it read beside it as
    ``request_start_ns``. A prefill-decode side's requests and streams pass the
    router, so its client's sends and acks time no hop of its own."""
    if deployment_side(record):
        return {"missing": f"{record} is a side of a deployment, behind its router"}
    sent, acked = [], []
    for export in exports:
        raw = Path(export).with_name(RAW)
        if not raw.is_file():
            raw = raw.with_name(f"{RAW}.gz")
        if not raw.is_file():
            return {"missing": f"no {RAW} beside {export}"}
        with (gzip.open if raw.suffix == ".gz" else open)(raw, "rb") as lines:
            for r in map(json.loads, lines):
                meta, start = r["metadata"], r["start_perf_ns"]
                sent.append(start)
                if meta.get("request_ack_ns") is not None:
                    acked.append(
                        start + meta["request_ack_ns"] - meta["request_start_ns"]
                    )
    return {"sent": sent, "acked": acked}


def burst_spans(runs) -> list[tuple[str, str, tuple[int, int]]]:
    """``(record, export, span)`` for each client run `runs` names as
    ``(record, export)``, its span on the host clock: from its first send to
    its last response's end, by the aiperf raw records beside the export
    (`client_run.RAW`, gzipped or not), on CLOCK_MONOTONIC, the clock the
    intake stamps are on. Raises on an export with no raw records beside it."""
    out = []
    for record, export in runs:
        raw = Path(export).with_name(RAW)
        if not raw.is_file():
            raw = raw.with_name(f"{RAW}.gz")
        if not raw.is_file():
            raise ValueError(
                f"--intake-burst-run {record} {export}: no {RAW} beside it"
            )
        lo, hi = math.inf, -math.inf
        with (gzip.open if raw.suffix == ".gz" else open)(raw, "rb") as lines:
            for r in map(json.loads, lines):
                meta, start = r["metadata"], r["start_perf_ns"]
                end = meta.get("request_end_ns")
                lo = min(lo, start)
                hi = max(hi, start + end - meta["request_start_ns"] if end else start)
        if lo > hi:
            raise ValueError(f"--intake-burst-run {record} {export}: no request")
        out.append((record, export, (int(lo), int(hi))))
    return out


def drain_cut(samples, decode) -> tuple[list, list]:
    """`samples` less, for each client run `decode` names as ``(record,
    export)``, the steps of its graded span (`fit.samples.client_spans`) in
    which some rank prefills and the dummy forwards there: a batch admitted at
    once is decoded down, so its host samples are its drains', the stretches
    of its span in which its ranks only decode. And the report's
    ``decode_client_runs``: per run its record, export, span, drains and their
    steps, and its samples left out and kept. A prefill side refuses."""
    named: dict = {}
    for record, export in decode:
        named.setdefault(Path(record), []).append(export)
    bursts, report = {}, []
    for record, exports in named.items():
        if record.name == SIDES[0] and (record.parent / SIDES[1]).is_dir():
            raise ValueError(
                f"--decode-client-run names {record}, a prefill side, which "
                "decodes nothing"
            )
        steps = served(record / "steps", exports)
        prefills = group_prefills(steps.values())
        # The run name `fit.samples.load` gives the record's samples.
        files = sorted(
            (record / "steps").glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:])
        )
        name = ", ".join(map(digest, files))
        at = Counter(s.step for s in samples if s.provenance["run"] == name)
        for k, (a, b) in sorted(client_spans(steps).items()):
            cut = {n for n in prefills if a <= n <= b}
            bursts.setdefault(name, set()).update(cut)
            # In step order: a set read in hash order is refused
            # (test_set_iteration_lint), whatever the sum.
            drains = [n for n in range(a, b + 1) if n not in cut]
            held = set(drains)
            report.append(
                {
                    "record": str(record),
                    "export": exports[k],
                    "span": [a, b],
                    "drains": sum(n - 1 not in held for n in drains),
                    "drain_steps": len(drains),
                    "dropped": sum(at[n] for n in cut),
                    "kept": sum(at[n] for n in drains),
                }
            )
    kept = []
    for s in samples:
        cut = bursts.get(s.provenance["run"], ())
        if s.step not in cut:
            dummies = tuple(d for d in s.dummy_host if d[0] not in cut)
            kept.append(dataclasses.replace(s, dummy_host=dummies))
    return kept, report


#: The hops no record times, each stated in a law file until now: the router's
#: per-request forward (#3009's assumed 1.5 ms) and Mooncake's KV write request
#: (#2603's p10), which need the router stamped and both sides on one clock.
STATED_HOPS = ("router_s", "kv_write_req_s")


def stated_hops(words: list[str], fitted: dict) -> dict:
    """The hops `--stated-hop NAME=SECONDS` words state, by name: each a hop
    of `STATED_HOPS`, once, a positive number of seconds; refused for any
    other hop, which the records fit or name unfitted (`fitted`, the entry's
    own ``hops``), and so is never stated over them."""
    out = {}
    for word in words:
        name, _, value = word.partition("=")
        if name not in STATED_HOPS:
            raise ValueError(
                f"--stated-hop {word}: only {', '.join(STATED_HOPS)}, which no "
                "record times, is stated; the others are fitted from the records"
            )
        if name in out or name in fitted:
            raise ValueError(
                f"--stated-hop {word}: the entry's hops state {name} already"
            )
        try:
            seconds = float(value)
        except ValueError:
            seconds = math.nan
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"--stated-hop {word}: not a positive number of seconds")
        out[name] = seconds
    return out


def stated_ingress(path: str) -> dict:
    """The ``ingress`` term `--ingress path` states: the file's ``ingress``,
    refused unless it is one (`atom.compass.ingress.check`)."""
    got = json.loads(Path(path).read_text())
    if not isinstance(got, dict) or INGRESS not in got:
        raise ValueError(f"--ingress {path}: holds no {INGRESS} term")
    return check_ingress(got[INGRESS], f"--ingress {path}: its {INGRESS}")


def main(argv: list[str]) -> None:
    parser = publish.parser(PROG, __doc__.split("\n\n")[0])
    parser.add_argument(
        "--stated-hop",
        action="append",
        default=[],
        metavar="NAME=SECONDS",
        help=f"a hop no record times, one of {', '.join(STATED_HOPS)}, written "
        "into the entry's hops and named under the report's stated_hops",
    )
    parser.add_argument(
        "--decode-client-run",
        nargs=2,
        action="append",
        default=[],
        metavar=("RECORD", "EXPORT"),
        help="a client run RECORD's server served, by its export, whose decode "
        "drains alone give host samples: the steps of its span in which no rank "
        "prefills",
    )
    parser.add_argument(
        "--intake-burst-run",
        nargs=2,
        action="append",
        default=[],
        metavar=("RECORD", "EXPORT"),
        help="a client run of RECORD, by its export, whose span holds bursts: "
        "http_intake's fixed_s is fitted on the API loop's busy periods there",
    )
    parser.add_argument(
        "--ingress",
        metavar="FILE",
        help="the encoding ingress in front of the deployment, compass fit "
        "ingress's FILE, written as the entry's ingress term and named under the "
        "report's stated_ingress",
    )
    args = parser.parse_args(argv)
    ingress = stated_ingress(args.ingress) if args.ingress else None
    records = {Path(i) for i in args.inputs if (Path(i) / "run.json").is_file()}
    for record, _ in args.decode_client_run:
        if Path(record) not in records:
            raise ValueError(
                f"--decode-client-run names {record}, which is not a RECORD"
            )
    for record, _ in args.intake_burst_run:
        if Path(record) not in records:
            raise ValueError(
                f"--intake-burst-run names {record}, which is not a RECORD"
            )
    queued = burst_spans(args.intake_burst_run)
    busy = None
    if queued:
        busy = {}
        for record, _, span in queued:
            busy.setdefault(Path(record), []).append(span)
    steady_runs = args.client_run
    args.client_run = [*args.client_run, *args.decode_client_run]
    samples, config = publish.inputs(args, ("record",))
    # The --client-runs' windows, once `publish.inputs` has checked their records.
    steady = host_blocks.steady_windows(steady_runs) if host_blocks.enabled() else None
    drained = []
    if args.decode_client_run:
        samples, drained = drain_cut(samples, args.decode_client_run)
    host, report = host_laws(samples, args.inputs, args.client_run, steady, busy)
    if busy is not None:
        report["intake_burst_runs"] = [[r, e, list(span)] for r, e, span in queued]
    if args.decode_client_run:
        report["decode_client_runs"] = drained
    if steady is not None:
        report["kind_blocks"]["steady_only"] = host_blocks.steady_only(drained)
    if stated := stated_hops(args.stated_hop, host.get("hops", {})):
        host["hops"] = {**host.get("hops", {}), **stated}
        report["stated_hops"] = stated
    if ingress is not None:
        host[INGRESS] = ingress
        report["stated_ingress"] = {"file": args.ingress, INGRESS: ingress}
    k = host["key"]
    k |= keyed_platform(Kind.HOST_LAWS, config["platform"])
    k["fit_src"] = fit_src(host)
    key = Key.of(
        Kind.HOST_LAWS,
        **keyed_platform(Kind.HOST_LAWS, k),
        host_cpu=k["host_cpu"],
        atom_src=k["atom"],
        model=k["model"],
        engine_config=json.dumps(k["engine"], sort_keys=True),
        fit_src=k["fit_src"],
    )
    command = " ".join([PROG, *argv])
    publish.publish(args, command, key, publish.conditions(config), host, report)
