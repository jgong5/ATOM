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
(`records.TOKENIZER_RECORD`, `INTAKE_RECORD`) it fits the entry's
``tokenizer`` term (`step_linear_fit.fit_tokenizer`) and ``http_intake`` term
(`step_linear_fit.fit_intake`); and from those stamps, the engine's queue
handoffs and step lines, and the aiperf raw records beside each client run's
export (`records.RAW`, gzipped or not), its ``hops``
(`step_linear_fit.fit_hops`). A prefill side's record beside its deployment's
decode side's, both stamped on one host's clock, also gives the ``relay``
term (`step_linear_fit.fit_relay`): a prefill response's time through the
router to decode's app call, which a run delays past ``router_s``. Records of
a server that streamed its responses give the ``http_stream`` term
(`step_linear_fit.fit_stream`): its API loop's CPU per SSE event; a server
that streamed none has no such term to fit. DP records give the two terms a
group with no request times (`idle_period`, `dp_wake`), which a run reads in
place of a variable. A record whose server did not exit refuses: its
server's lines are where ``steps/<name>.local`` names (`records.LOCAL`),
not in its steps. A term the records cannot give, or a kind of
tokenizer call as ``tokenizer.<kind>`` or a hop as ``hops.<hop>``, is left out
and its reason listed under the report's ``unfitted``. The host key gains the
fields of the configuration's platform a `host_laws` key states, which a run's
spec must match, and ``fit_src``, the digest of the entry without its key
(`step_linear_fit.fit_src`), so a refit whose laws differ, by any cause, is
another entry; the entry is keyed by that host key's values and holds the run
file's `host` entry as its params.

The entry's ``recorded_model_name`` is the model name its client runs sent,
as aiperf's export beside each `--client-run` EXPORT names it
(`records.AIPERF`): each request's body carries it, and the per-byte terms
price it, so a run sending another name is told (`drive.runfile`). Client runs
that sent two names refuse, naming both; one beside which aiperf left no
export, as an MLPerf run's, leaves the field out, listed under ``unfitted``.

`--stated-hop NAME=SECONDS` writes a hop no record times into the entry's
``hops``, as a committed law file states it: ``router_s``, the router's
per-request forward, which a `deploy.sh run` with a `--dp-aware` router splits
around ``router_in_s``, the IPC hop it borrows (with none stated, the router's
hop is the floor and its hop in half of it), and ``kv_write_req_s``,
Mooncake's write request (`STATED_HOPS`). The report's ``stated_hops`` names
each, so the entry says which hops were stated rather than fitted.

`--ingress FILE` states the encoding ingress in front of the deployment as the
entry's ``ingress`` term (`compass.pricing.step.ingress`): FILE's ``ingress``, as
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

import bisect
import dataclasses
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from compass.core.runfile import RECORDED_MODEL_NAME
from compass.cost import flydsl_signature
from compass.cost.artifacts import Key, Kind, keyed_platform, publishing
from compass.cost.cost import IDLE_GROUP_PERIOD
from compass.cost.json_file import read_jsonl
from compass.cost.records import (
    AIPERF,
    DP_WAKE,
    INTAKE_RECORD,
    LOCAL,
    RAW,
    SIDES,
    TOKENIZER_RECORD,
    deployment_side,
    group_dummies,
    join_stamps,
    served,
)
from compass.pricing.step.fit import host_blocks, publish
from compass.pricing.step.fit.samples import client_spans
from compass.pricing.step.ingress import KEY as INGRESS
from compass.pricing.step.ingress import check as check_ingress
from compass.pricing.step.launch import long_samples, long_tokens_fit
from compass.pricing.step.step_labels import (
    DECODE_QUEUED,
    FLYDSL_KEY,
    STALLS,
    WAITS,
    decode_queued,
    decode_queued_on,
    digest,
    dp_peer_cut_on,
    dp_peer_cuts,
    first_launch_key_name,
    group_prefills,
    launch_stall_on,
    launch_wait_on,
    queue_depths,
    record_ranks,
    record_stages,
    signature_entry,
    signature_prices,
    stage_signature_prices,
    stall_entry,
    stall_prices,
    wait_labels,
)
from compass.pricing.step.step_linear_fit import (
    fit_hops,
    fit_host,
    fit_intake,
    fit_relay,
    fit_relay_joined,
    fit_src,
    fit_stream,
    fit_tokenizer,
    host_queue_spec,
    relay_join_on,
    streams,
)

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
    `client_runs` pairs it with by their exports, and of those of DP width 2 or
    more, `idle_period` and `dp_wake`, as a run file's `host` entry, and their
    report, a pipeline's stages fitted apart (`_staged`); samples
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
    (`record_peer_cuts`). Under ``COMPASS_DECODE_QUEUED=1``
    (`step_labels.DECODE_QUEUED_ENV`) the entry also states
    `step_labels.DECODE_QUEUED`, per capture rung the records' median MTP
    decode device gap (`step_labels.decode_queued`), which a run's MTP decode
    queues ahead of its launch. The kind-block fit, the launch waits and
    stalls, the queue column and the decode gap each fit one entry, so a
    pipeline's samples, fitted per stage, refuse them.

    Pooled (`_pooled`: ``COMPASS_FIRST_LAUNCH_KEY=flydsl_signature``, #3720's
    M3.1 PP fits), a pipeline's host laws are one entry fitted on stage 0's
    samples, as #3720 fitted them, and the entry's `STALLS` state what each new FlyDSL build of a family costs
    (`step_labels.signature_prices`; for a pipeline's records, on every
    stage's own device time, `step_labels.stage_signature_prices`), selected
    as the records' P selected (`flydsl_signature.of_records`)."""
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
        for r in records:
            if (named := Path(r) / "steps" / (name + LOCAL)).is_file():
                raise ValueError(
                    f"{r}: its server did not exit, so steps/{name} does not hold "
                    f"its lines; steps/{name + LOCAL} names the file that holds "
                    f"them, {named.read_text().strip()}"
                )
    pooled = _pooled()
    if pooled:
        # #3720: a pipeline's laws are stage 0's, the later stages pooled in.
        samples = [s for s in samples if not s.stage]
    if any(s.stage for s in samples) and (
        steady is not None
        or launch_wait_on()
        or launch_stall_on()
        or host_queue_spec() is not None
        or decode_queued_on()
    ):
        raise ValueError(
            "the samples are a pipeline's stages, fitted apart; the kind-block "
            "host fit, COMPASS_FIT_LAUNCH_WAIT, COMPASS_FIT_LAUNCH_STALL, "
            "COMPASS_FIT_HOST_QUEUE and COMPASS_DECODE_QUEUED each fit one entry"
        )
    if long := long_tokens_fit():
        # `launch.LONG_ENV`: each sample's `LONG_CONTEXT`, as a run predicts it.
        samples = long_samples(samples, long)
    waits = None
    if launch_wait_on():
        # `step_labels.WAIT_ENV`: launch labels less their wait on earlier work.
        samples, waited, waits = wait_labels(samples, records)
    if pooled:
        extra = {}
        if host_queue_spec() is not None:
            extra["queue"] = record_queue_depths(records)
        host, report = fit_host(samples, **extra)
    elif host_queue_spec() is None:
        host, report = _staged(samples)
    else:
        host, report = fit_host(samples, queue=record_queue_depths(records))
    if waits is not None:
        host[WAITS], report[WAITS] = waits, waited
    if dp_peer_cut_on():
        report["dp_peer_cut"] = record_peer_cuts(records)
    if steady is not None:
        host_blocks.refit(samples, host, report)
    if launch_stall_on() and first_launch_key_name() == FLYDSL_KEY:
        # `step_labels.KEY_ENV` names FLYDSL_KEY: the records' FlyDSL first
        # compiles, priced per family on the host laws' launch excess.
        selector = flydsl_signature.of_records(records)
        stages = [record_stages(r) for r in records]
        if all(len(s) > 1 for s in stages):
            # A pipeline: priced on what every stage pays.
            report[STALLS] = stage_signature_prices(stages, selector, host["laws"])
        else:
            report[STALLS] = signature_prices(
                map(record_ranks, records), selector, host["laws"]
            )
        host[STALLS] = signature_entry(report[STALLS], selector)
    elif launch_stall_on():
        # `step_labels.STALL_ENV`: the records' launch stalls, per launch path.
        report[STALLS] = stall_prices(map(record_ranks, records))
        host[STALLS] = stall_entry(report[STALLS])
    if decode_queued_on():
        # `step_labels.DECODE_QUEUED_ENV`: the records' decode device gap, per rung.
        host[DECODE_QUEUED] = decode_queued(map(record_ranks, records))
        report[DECODE_QUEUED] = dict(host[DECODE_QUEUED])
    stamped = [r for r in records if (Path(r) / "steps" / INTAKE_RECORD).is_file()]
    windows = None if steady is None else [steady.get(Path(r), []) for r in stamped]
    queued = None if busy is None else [busy.get(Path(r), []) for r in stamped]
    steps = [Path(r) / "steps" / INTAKE_RECORD for r in stamped]
    calls = [d.with_name(TOKENIZER_RECORD) for d in steps]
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
    streamed = any(streams(d) for d in steps)
    for term, fit in (
        ("tokenizer", lambda: fit_tokenizer(calls, steps, windows)),
        ("http_intake", lambda: fit_intake(steps, windows, queued)),
        ("hops", lambda: fit_hops(steps, clients)),
        *([("http_stream", lambda: fit_stream(steps))] if streamed else []),
        *(
            [
                (
                    "relay",
                    lambda: (fit_relay_joined if relay_join_on() else fit_relay)(
                        relayed
                    ),
                )
            ]
            if relayed
            else []
        ),
    ):
        try:
            if not steps:
                raise ValueError(f"no record holds steps/{INTAKE_RECORD}")
            host[term], report[term] = fit()
        except (ValueError, QhullError) as e:
            report["unfitted"][term] = str(e).splitlines()[0]
    if dp := dp_records(records):
        for term, fit in ((IDLE_GROUP_PERIOD, idle_period), (DP_WAKE, dp_wake)):
            try:
                host[term], report[term] = fit(dp, samples)
            except ValueError as e:
                report["unfitted"][term] = str(e)
    for term in ("tokenizer", "hops"):
        for kind, why in report.get(term, {}).pop("unfitted", {}).items():
            report["unfitted"][f"{term}.{kind}"] = why.splitlines()[0]
    if host.get("hops") == {}:
        del host["hops"]
    if steady is not None:
        report["kind_blocks"] |= host_blocks.spans(stamped, windows, steps, calls)
    return host, {"provenance": publish.runs(samples), **report}


def _windowed(records, samples):
    """Each of the DP record directories `records` whose run gives `samples`:
    its rank records' paths, their lines, each with its next pull
    (`join_stamps`), and the steps from the run's first sample to its last, so
    under `fit.samples.GRADED_ONLY_ENV` its graded window."""
    for r in records:
        files = _rank_files(r)
        name = ", ".join(map(digest, files))
        steps = [s.step for s in samples if s.provenance["run"] == name]
        if not steps:
            continue
        ranks = [read_jsonl(f) for f in files]
        for f, lines in zip(files, ranks):
            if (pulls := f.with_suffix(".pulls.jsonl")).is_file():
                join_stamps(lines, pulls)
        yield files, ranks, range(min(steps), max(steps) + 1)


def _median(ns: list, count: str, why: str) -> tuple[float, dict]:
    """The median of `ns`, in seconds, and its report: p10, p50, p90 and
    `count`, their number; refused with `why` when there are none."""
    if not ns:
        raise ValueError(why)
    p10, p50, p90 = np.percentile(np.array(ns) * 1e-9, [10, 50, 90]).tolist()
    return p50, {"p10_s": p10, "p50_s": p50, "p90_s": p90, count: len(ns)}


def dp_records(records) -> list:
    """The record directories of `records` holding more than one DP rank's
    record."""
    return [r for r in records if len(_rank_files(r)) > 1]


def _idle_steps(records, samples):
    """Each of the DP record directories `records` whose run gives `samples`:
    its rank records' paths, the steps `_windowed` keeps, and per rank its
    lines of those every rank ran as a dummy (`group_dummies`)."""
    for files, ranks, window in _windowed(records, samples):
        whole = group_dummies(ranks)
        yield files, window, [
            [s for s in lines if s["step"] in window and whole[s["step"]] == len(ranks)]
            for lines in ranks
        ]


def idle_period(records, samples) -> tuple[float, dict]:
    """The ``IDLE_GROUP_PERIOD`` term of the DP record directories `records`
    and its report: the median, over each rank's line of a step every rank ran
    as a dummy within the steps `_windowed` keeps (`_idle_steps`), of its
    forward's entry to the rank's next input pull."""
    ns = [
        s["t_pull_ns"] - s["t_enter_ns"]
        for _, _, idle in _idle_steps(records, samples)
        for lines in idle
        for s in lines
        if "t_pull_ns" in s
    ]
    why = "no step a whole DP group ran as a dummy has its next pull stamped"
    return _median(ns, "steps", why)


def idle_group(records, samples) -> tuple[float, dict]:
    """The ``IDLE_GROUP`` term of the DP record directories `records`, the
    seconds a step linear law prices an idle DP group's dummy at, and its
    report: per rank, the median of its forward's entry to exit over the steps
    `idle_period` reads (`_idle_steps`), then the mean of those medians over
    every rank of every record, rounded to 0.1 ms; refused when no record holds
    such a step. The report states each record's window, each rank's count and
    median, and the mean unrounded."""
    medians, read = [], []
    for files, window, idle in _idle_steps(records, samples):
        ranks = []
        for lines in filter(None, idle):
            ns = [s["t_exit_ns"] - s["t_enter_ns"] for s in lines]
            ranks.append({"steps": len(ns), "median_s": float(np.median(ns)) * 1e-9})
            medians.append(ranks[-1]["median_s"])
        record = str(files[0].parents[1])
        read.append(
            {"record": record, "window": [window[0], window[-1]], "ranks": ranks}
        )
    if not medians:
        raise ValueError(
            "no step in the records' windows that every rank of a DP group ran as "
            "a dummy"
        )
    mean = float(np.mean(medians))
    return round(mean, 4), {"records": read, "mean_s": mean}


def dp_wake(records, samples) -> tuple[float, dict]:
    """The ``DP_WAKE`` term of the DP record directories `records` whose runs
    give `samples`, and its report: the median, over each request frame a
    rank's loop took in an idle pass, its group idle at its last DP state sync,
    of its receipt to the entry of the rank's next step. A frame
    (``dp<r>.handoff.jsonl``) was taken in an idle pass when received after the
    first pull that followed the rank's last step before that pass: a loop
    takes a frame received during a step at the first pull after it. It reads
    every frame, as the hops do, not only `_windowed`'s steps: a record serving
    its graded load idles little (#4341: the C1228 8P16D record's prefill
    instances woke 46 times, twice in its graded window)."""
    ns = []
    for files, ranks, _ in _windowed(records, samples):
        for f, lines in zip(files, ranks):
            enters = [s["t_enter_ns"] for s in lines]
            handoff = f.with_suffix(".handoff.jsonl")
            for h in read_jsonl(handoff) if handoff.is_file() else ():
                if "t_recv_ns" not in h:
                    continue  # an output's handoff
                last = bisect.bisect_left(enters, h["t_pull_ns"]) - 1
                k = bisect.bisect_left(enters, h["t_in_get_ns"])
                if (
                    last >= 0
                    and k < len(lines)
                    and h["t_recv_ns"] > lines[last].get("t_pull_ns", math.inf)
                ):
                    ns.append(lines[k]["t_enter_ns"] - h["t_recv_ns"])
    why = "no request frame reached a rank's loop in an idle pass"
    return _median(ns, "wakes", why)


def _pooled() -> bool:
    """Whether `step_labels.KEY_ENV` names `FLYDSL_KEY`, which fits a
    pipeline's host laws as one entry on stage 0's samples (`host_laws`, #3720).
    Unset, a pipeline's stages are fitted apart (`_staged`)."""
    return first_launch_key_name(None) == FLYDSL_KEY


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


def recorded_model_name(client_runs) -> tuple[str | None, str | None]:
    """The model name the client runs `client_runs`, each ``(record,
    export)``, sent, as aiperf's export beside each export names it (its
    ``input_config.models``), or None and why where one has no aiperf export
    beside it, as an MLPerf run has none. Runs that sent two names refuse,
    naming both."""
    names, missing = {}, []
    for _, export in client_runs:
        aiperf = Path(export).with_name(AIPERF)
        if not aiperf.is_file():
            missing.append(export)
            continue
        for model in json.loads(aiperf.read_text())["input_config"]["models"]["items"]:
            names.setdefault(model["name"], export)
    if len(names) > 1:
        each = "; ".join(f"{name} ({export})" for name, export in names.items())
        raise ValueError(
            f"the client runs sent the model names {each}; one entry's recording "
            "sends one, which its per-byte terms price"
        )
    if missing:
        return None, f"no {AIPERF} beside {missing[0]} names the model it sent"
    (name,) = names
    return name, None


def burst_spans(runs) -> list[tuple[str, str, tuple[int, int]]]:
    """``(record, export, span)`` for each client run `runs` names as
    ``(record, export)``, its span on the host clock: from its first send to
    its last response's end, by the aiperf raw records beside the export
    (`records.RAW`, gzipped or not), on CLOCK_MONOTONIC, the clock the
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
    refused unless it is one (`compass.pricing.step.ingress.check`)."""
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
    model_name, unnamed = recorded_model_name(args.client_run)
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
    if model_name is None:
        report["unfitted"][RECORDED_MODEL_NAME] = unnamed
    else:
        host[RECORDED_MODEL_NAME] = model_name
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
    publishing.publish(args, command, key, publishing.conditions(config), host, report)
