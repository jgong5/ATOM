# SPDX-License-Identifier: MIT
"""`compass fit steps`: a step-level backend fitted on labelled samples and published.

    compass fit steps --backend step-linear [--form FORM]
        [--moe-routing E,K | --model DIR] [--seed S] RECORD...
        --client-run RECORD EXPORT... [--ops DIR...] --store ROOT --out DIR
    compass fit steps --backend step-grid --grid INPUT... --grid-definition FILE
        [--sessions A:B] [--seed S] TARGET... --client-run INPUT EXPORT...
        [--ops DIR...] --store ROOT --out DIR

Each backend in `BACKENDS` states the kind it publishes, the label sources it
takes and its fit, which returns the key fields the configuration does not
give, the params and the report; a flag only another backend reads refuses.
The entry is published under the readings a run on the inputs' platform
takes, which `publish.inputs` loads each measurement under. `--ops` names
`measure ops --out` directories whose points take the profiler's floor out
of a trace run's drafter labels (`publish.inputs`); the report's `floor`
counts, per kernel the floor could not place and per label field, the steps
the fit labels whose label keeps that kernel's recorded length.

`step-linear` takes real runs only and fits `step_linear_fit.FORMS`' `--form`,
`history` by default, with `--cold-peer-rows` its prefill vector's
`cold_peer_rows` (`step_linear_fit._cold`), with `--peer-share` its
`peer_small` and `peer_large` (`step_linear_fit._share`), with
`--keep-peer-tail` the MAD rounds keeping the slower steps they mark
(`step_linear_fit._keep_peer_tail`), and the opt-in columns and rules
`step_linear_fit.env_options` reads from the environment, each off unless set:
`COMPASS_FIT_ROW_PADDING=1` (decode `row_padding`), `COMPASS_FIT_PADDED=1`
(decode `padded`, a graph replayed with pad rows), `COMPASS_FIT_DECODE_SHARED=1`
(the decode rungs in one solve, context and graph_padding shared, the prefill
vector in its form; ``moe_tokens``, each rung also a `moe_tokens` coefficient), `COMPASS_FIT_GATHER_ROWS=1`
(prefill `gather_rows`; ``pad``, its pad rows alone, `gather_pad_rows`),
`COMPASS_FIT_MOE_IMBALANCE=1` (prefill
`moe_imbalance`, over `COMPASS_FIT_MOE_MIN_SPREAD`, 0.2 by default),
`COMPASS_FIT_UNEVEN_ROWS=1` (prefill `uneven_rows`, over the same spread),
`COMPASS_FIT_GRAPH_TOKENS=1` and `COMPASS_FIT_GRAPH_QUERY_CACHED=1` (prefill
`graph_tokens` and `graph_query_cached`),
`COMPASS_FIT_PREFILL_EAGER=1` (a vector of their own for the prefill steps a
group ran eagerly, `eager` in the prefill vector),
`COMPASS_FIT_MOE_SELECT=insample` (each decode rung's MoE column by its fit on
all its steps; ``fallback``, only where its records hold out none), `COMPASS_FIT_PEER_TOKENS` (decode `peer_tokens`: ``1`` at
each rung whose `moe_experts` column is saturated, else the rungs named) and
`COMPASS_FIT_DRAFT_PEER_TOKENS` (the draft law's: ``1`` at every rung, else
the rungs named),
joining each step's ranks at the engine config's
`data_parallel_size`, so a record with a
rank that gave no sample refuses; it pads prefill to the records'
`prefill_buckets`, naming under `unfitted` records stating none, and holds
out each run on the others when
there are two or more, as that module's command does, the law and its report
stating each held-out run's figures per kind; `--seed` fixes its shuffles.
With `--moe-routing E,K`, the model's routed experts and top-k,
the law states them as `moe_routing`, and each decode rung may adopt a MoE
column over them, as that command's `--moe-routing` fits it. `--model DIR`
reads them from the model directory the records served, as ATOM loads its
config, and refuses one whose config.json is not the records'; a model that
names no routed experts gives none. For a model with KDA layers (Kimi-K3,
`step_linear.kda_layers`) `--model` also adds the prefill vector's KDA state
columns (`step_linear_fit._kda`), which the records' lines must state. It reads a block drafter's own routing too
(`DRAFT_ROUTING`), over which a draft law fitted above data-parallel width 1
may adopt a MoE column. The law states,
as `platform`, the platform fields of its key,
and `engine_config`, as that command's does, and the key holds them, and
`records_atom` as that command's states it; the key holds ``fit_src`` too, the
law's own digest (`step_linear_fit.fit_src`), so a refit whose law differs,
on other records or by other code, is another entry. Each rung of the capture ladder
no record reached gets a declared vector, filled from the fitted rungs beside
it (`step_linear_fit.fill_rungs`), and the law and the report name each under
`filled`; the law also lists them by law under `filled_rungs`, and the command
warns on stderr naming them (`step_linear_fit.filled_warning`). The report's
provenance names each run with every trace its steps served. A step stub's
coefficients are stated, not fitted, so `step-stub` refuses.

Above one pipeline stage, as the records' engine config states
(`pipeline_parallel_size`), `step-linear` fits each stage's samples
(`Sample.stage`) apart, as it fits one stage's: held out, filled and named
alike. The law holds each stage's under `stages`, in stage order, with its
own `provenance`, and states `platform`, `engine_config` and `records_atom`
once, at its top, beside a `provenance` naming the stages; the report holds
each stage's under `stages`. Only the last stage runs the drafter, so only
its part holds a draft law, and every stage's decode steps are cut
(`step_labels.PIPELINED`), so no part holds a decode vector.

On records of more than one DP rank, `step-linear`'s law states, at its top,
``idle_group_s`` (`cost.IDLE_GROUP`), the device seconds of a step every rank
of a group ran as a dummy, which prices it at a rung the law holds no vector
for (`fit.host.idle_group`, over the steps from each run's first sample to its
last, before `--ladder-run`'s cut), and the report its figures; records
holding no such step name it under the law's `unfitted`. A pipeline's law
states none.

Under `COMPASS_FIT_COPY_CONTENTION=<kinds>` (`copy_contention.FIT_ENV`, copy
kinds comma separated), `step-linear` then fits, with the law held fixed, its
prefill vector's ``copy_contention``: the seconds per byte its forwards pay for
each kind of copy their GPU moves while they run
(`step_linear_fit.fit_copy_contention`), over every prefill step of its records
and of each `--contention-run RECORD EXPORT`, a client run RECORD's server
served that this fit alone prices (the law is not fitted on it); the report
states it under ``copy_contention``. `--contention-run` without the switch
refuses, as does a record of another model, platform or engine layout, and the
switch refuses records of more than one pipeline stage.

`--ladder-run RECORD EXPORT RUNGS` names one more client run RECORD's server
served, a calibration ladder that calibrates the decode rungs RUNGS (comma
separated): it is served and graded as a `--client-run` is, and its decode
steps at any other rung give no sample, nor do its prefill steps
(`step_linear_fit.ladder_cut`); the report counts them, per run and rung or
step kind, under `ladder`. Only `step-linear` reads it.

`step-grid` plans again over `--grid`'s inputs, record directories and
`shape_population` tokens, and over its ragged targets, with the nodes and
margin `--grid-definition` states, as `measure steps` plans, and reads each
planned point's `step_measurement` by its batch view under its targets'
configuration, whichever replay or plan measured it; a planned point the store
does not hold refuses, naming each, and no other measurement is read as a
point. Its targets
are records and `measure steps`' replayed batches (`TARGET`), each by its token
or all of a run's by its `--out` (`publish.MEASUREMENTS`); a planned point
named as one refuses, and a ragged one (`measure steps --ragged`) fits the
decode lookup's alpha, not the residual. `step_grid_fit.bundle` fits the bundle,
keyed by the grid definition's digest; `--seed` fixes its held-out split. The
report's provenance names each target run with every trace it served, and the
plan with the `--grid` inputs it read and the traces their lines served; the
plan states it was not profiled, as the measurements at its points were not.

A `--grid` input is read with the client runs a `--client-run` names for it,
and one no `--client-run` names refuses, as `measure steps` refuses to plan
over it; so does one that ran under another engine or sampling than the
targets', naming the targets'. `--sessions A:B` keeps the `--grid` lines
`measure steps --sessions A:B` keeps.
"""

import copy
import dataclasses
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from compass.cost.artifacts import (
    ArtifactStore,
    GateState,
    Key,
    Kind,
    keyed_platform,
    publishing,
)
from compass.cost.cost import IDLE_GROUP
from compass.cost.records import (
    _digest,
    _file_digest,
    _span,
    measurement_key,
    served,
    view_of,
)
from compass.pricing.step import copy_contention, step_grid_fit, step_linear_fit
from compass.pricing.step.fit import publish
from compass.pricing.step.fit.host import dp_records, idle_group
from compass.pricing.step.fit.samples import MEMBER
from compass.pricing.step.step_grid_plan import keyed_of, plan
from compass.pricing.step.step_labels import digest
from compass.pricing.step.step_linear import EAGER_KEY
from compass.pricing.step.step_linear_fit import recorded_level

PROG = "compass fit steps"
STUB = "a step stub's coefficients are stated, not fitted; a run takes their file"
#: What a `--grid` input's engine and sampling are compared with, as a refusal
#: names each.
TARGETS = ("the targets'", "the targets' sampling is")
#: The names a model's config gives its routed experts and its top-k by, as
#: ATOM's models read them, the first one set taken.
EXPERTS = ("n_routed_experts", "num_local_experts", "num_experts")
TOP_K = ("num_experts_per_tok", "num_experts_per_token")
#: The names a block drafter's config gives its own routed experts and top-k by.
DRAFT_ROUTING = (("dspark_n_routed_experts",), ("dspark_num_experts_per_tok",))


def _model_routing(
    model: str, served: str, read_config, names=(EXPERTS, TOP_K)
) -> tuple[int, int] | None:
    """The routed experts and top-k the model directory `model` states under
    `names`, the target's by default, read from its config as the engine loads
    it (`read_config`), in its text config where it has one; None for a model
    naming no routed experts. Refused unless its config.json is `served`, the
    records' digest of theirs."""
    if (digest := _file_digest(model, "config.json")) != served:
        raise ValueError(
            f"--model {model} holds config.json {digest}; the records served {served}"
        )
    config = read_config(model)
    config = getattr(config, "text_config", config)
    experts, top_k = (
        next((v for v in (getattr(config, n, None) for n in kind) if v), None)
        for kind in names
    )
    if experts and not top_k:
        raise ValueError(
            f"--model {model} names {experts} routed experts and no top-k "
            f"({', '.join(names[1])})"
        )
    return (experts, top_k) if experts else None


def _model_kda(model: str, read_config) -> bool:
    """Whether the model directory `model` states KDA layers
    (`step_linear.kda_layers`), its config read as the engine loads it
    (`read_config`); `_model_routing` has checked its config.json is the
    records'."""
    from compass.pricing.step.step_linear import kda_layers

    return bool(kda_layers(read_config(model)))


def _step_linear(samples, config, args) -> tuple[dict, dict, dict]:
    form = args.form or "history"
    windows = samples
    samples, ladder = step_linear_fit.ladder_cut(samples)
    options = {"form": form, "dp": step_linear_fit.join_width(config["engine_config"])}
    options["moe_routing"] = args.moe_routing or (
        args.model and _model_routing(args.model, config["model"], args.read_config)
    )
    if args.model:
        drafter = _model_routing(
            args.model, config["model"], args.read_config, DRAFT_ROUTING
        )
        options["draft_moe_routing"] = drafter
    options["buckets"] = config.get("prefill_buckets")
    options["cold"] = bool(args.cold_peer_rows)
    if args.peer_share:
        options["peer_share"] = True
    if args.keep_peer_tail:
        options["keep_peer_tail"] = True
    options["kda"] = bool(args.model) and _model_kda(args.model, args.read_config)
    options |= step_linear_fit.env_options()
    engine = config["engine_config"]
    stages = engine.get("pipeline_parallel_size", 1)
    tracked = copy_contention.fit_kinds()
    if tracked and stages > 1:
        raise ValueError(
            f"{copy_contention.FIT_ENV} fits one prefill vector; a {stages}-stage "
            "pipeline's law holds one per stage"
        )
    parts = [
        _part([s for s in samples if s.stage == k], options, args.seed, engine)
        for k in range(stages)
    ]
    law, report = parts[0]
    if len(parts) > 1:
        law = {
            "provenance": f"step_linear_fit {form} on {len(parts)} pipeline "
            "stages, each part on its own stage's records",
            "stages": [p[0] for p in parts],
        }
        report = {"stages": [p[1] for p in parts]}
    elif dp := dp_records(args.inputs):
        try:
            law[IDLE_GROUP], report[IDLE_GROUP] = idle_group(dp, windows)
        except ValueError as e:
            law["unfitted"][IDLE_GROUP] = str(e)
    if tracked:
        extra, _ = step_linear_fit.ladder_cut(getattr(args, "contention_samples", []))
        records = [*args.inputs, *(r for r, _ in args.contention_run or ())]
        law["prefill"][copy_contention.LAW_KEY], report["copy_contention"] = (
            step_linear_fit.fit_copy_contention(
                samples, extra, options, law, tracked, _run_directories(records)
            )
        )
    if args.ladder_run:
        report["ladder"] = {
            "runs": [[r, e, list(rungs)] for r, e, rungs in args.ladder_run],
            "left_out": ladder,
        }
    law["platform"] = keyed_platform(Kind.STEP_LINEAR_LAW, config["platform"])
    law["engine_config"] = config["engine_config"]
    if atom := step_linear_fit.records_atom(samples):
        law["records_atom"] = atom
    fit_src = step_linear_fit.fit_src(law)
    return {"form": form, **law["platform"], "fit_src": fit_src}, law, report


def _part(samples, options, seed: int, engine: dict) -> tuple[dict, dict]:
    """The law fitted on `samples`, one pipeline stage's, under `options` and
    `seed`, held out when they hold two runs or more, its rungs filled at
    `engine`'s ladder; and its report, naming each run it was fitted on."""
    law, report = step_linear_fit.fit(samples, options, seed)
    if options["buckets"] is None:
        law["unfitted"]["padding"] = step_linear_fit.NO_BUCKETS
    if len({s.provenance["run"] for s in samples}) > 1:
        step_linear_fit.mark_held_out(law, report, samples, options, seed)
    report["filled"] = step_linear_fit.fill_rungs(law, engine.get("ladder"))
    if warning := step_linear_fit.filled_warning(law):
        print(warning, file=sys.stderr)
    report["provenance"] = publish.runs(samples)
    return law, report


def _run_directories(records) -> dict:
    """Each record directory in `records` by its run's name, its step files'
    digests as `fit.samples` names a run."""
    out = {}
    for record in dict.fromkeys(map(Path, records)):
        files = sorted(
            (record / "steps").glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:])
        )
        out[", ".join(map(digest, files))] = record
    return out


#: The configuration fields a --contention-run record must share with the
#: records the law is fitted on (its engine config but for the ladder).
CONTENTION_SAME = ("model", "platform", "source_root")


def _contention_samples(args, target_args, sources, config) -> list:
    """The samples of `args`' --contention-run records, refused without
    `copy_contention.FIT_ENV` and where they ran another configuration."""
    if not args.contention_run:
        return []
    if not copy_contention.fit_kinds():
        raise ValueError(
            f"--contention-run names records only the copy-contention fit prices; "
            f"set {copy_contention.FIT_ENV}"
        )
    extra_args = copy.copy(target_args)
    extra_args.inputs = list(dict.fromkeys(r for r, _ in args.contention_run))
    extra_args.client_run = [tuple(c) for c in args.contention_run]
    extra_args.ladder_run = None
    extra, theirs = publish.inputs(extra_args, ("record",), args.ops)

    def engine(c):
        return {k: v for k, v in c["engine_config"].items() if k != "ladder"}

    differ = [f for f in CONTENTION_SAME if theirs.get(f) != config.get(f)]
    differ += ["engine_config"] * (engine(theirs) != engine(config))
    if differ:
        raise ValueError(
            f"the --contention-run records ran another {', '.join(differ)} than "
            "the records the law is fitted on"
        )
    return extra


def _step_grid(samples, config, args) -> tuple[dict, dict, dict]:
    named = [s.provenance["run"] for s in samples if s.provenance["source"] == "plan"]
    if named:
        raise ValueError(
            f"{', '.join(named)} measured a planned point, and the residual's "
            "targets are records and replayed batches"
        )
    store = ArtifactStore(args.store)
    engine, sampling = config["engine_config"], config["sampling"]
    read = read_inputs(args, args.grid, store, engine, sampling, TARGETS)
    ragged = [
        (
            s.provenance["run"],
            {
                "rows": [dataclasses.astuple(r) for r in s.view.requests],
                "rung": s.view.graph_rows,
                "produces_output": s.view.produces_output,
            },
        )
        for s in samples
        if s.provenance["source"] == "ragged"
    ]
    grid = grid_plan(args, read, ragged)
    planned = grid["plan"]
    fields = {f: config[f] for f in ("model", "source_root")}
    fields |= keyed_platform(Kind.STEP_MEASUREMENT, config["platform"])
    keys = [
        measurement_key(
            fields,
            engine,
            sampling,
            view_of(line),
        )
        for line in planned["lines"]
    ]
    missing = [str(key) for key in keys if not store.directory_for(key).exists()]
    if missing:
        raise ValueError(
            f"{len(missing)} of the {len(keys)} planned points are not measured:\n"
            + "\n".join(missing)
        )
    entries = [
        store.load(key, conditions=config["readings"], gates=GateState.of())
        for key in keys
    ]
    points = [json.loads(entry.read_member(*MEMBER)) for entry in entries]
    bundle, report = step_grid_fit.bundle(
        grid["definition"], planned, points, samples, args.seed
    )
    report["provenance"] = publish.runs(samples) + [
        {**grid["provenance"], "profiled": False}
    ]
    grid_key = keyed_platform(Kind.STEP_GRID_BUNDLE, config["platform"])
    return {**grid_key, "grid": grid["grid"]}, bundle, report


def _stage_draft(args, sources, fit, config, stage, record) -> tuple[dict, dict]:
    """The draft law of stage `stage`'s own fit on `record` (as `_stage_prefill`
    swaps it in), which, a producer's drafter writing draft K/V on that stage,
    prices it with output_prefill_kv; and its report. Refused when that fit
    gives no draft law or one without output_prefill_kv."""
    samples, got, staged = _stage_samples(args, sources, config, stage, record, "--stage-draft")
    _, params, report = fit(samples, got, staged)
    draft = params.get("draft")
    if not draft or not draft.get("output_prefill_kv"):
        raise ValueError(
            f"--stage-draft {stage} {record}: its fit gives no draft law pricing a "
            "draft-K/V pass (output_prefill_kv): the record's prefill steps time no "
            "drafter window"
        )
    return draft, report.get("draft", {})


def _stage_samples(args, sources, config, stage, record, flag="--stage-record"):
    """The prefill inputs of `args` with `record` in place of the first prefill
    RECORD, its client runs the same: (samples, config, args); refused unless
    that stage ran stage 0's engine config."""
    prefill = [i for i in args.inputs if Path(i).name == "prefill"]
    if not prefill:
        raise ValueError(f"{flag} replaces a prefill RECORD, and no RECORD is one")
    if Path(record).name != "prefill":
        raise ValueError(
            f"{flag} {stage} {record}: a stage's record is a prefill/ "
            "directory, beside the decode/ its client runs were served with"
        )
    swap = {Path(prefill[0]): str(record)}
    staged = copy.copy(args)
    staged.inputs = [swap.get(Path(i), i) for i in args.inputs if Path(i) in swap]
    staged.client_run = [(swap[Path(r)], e) for r, e in args.client_run if Path(r) in swap]
    staged.ladder_run = None
    samples, got = publish.inputs(staged, sources)
    if got["engine_config"] != config["engine_config"]:
        raise ValueError(
            f"stage {stage}'s record ran another engine config than stage 0's"
        )
    return samples, got, staged


def _stage_prefill(
    args, sources, fit, config, stage, record, first=(), law=None
) -> tuple[dict, dict]:
    """Stage `stage`'s prefill vector and its figures, from the prefill inputs of
    `args` with `record` in place of the first prefill RECORD, its client runs
    the same; refused unless that stage ran stage 0's engine config. Under
    ``--stage-form scaled``, stage 0's vector in `law` times the median ratio of
    the stage's device labels to stage 0's (`first`, its samples) on the
    prefill steps both label at or above stage 0's median label; under
    ``fitted``, the stage's own fit."""
    prefill = [i for i in args.inputs if Path(i).name == "prefill"]
    if not prefill:
        raise ValueError("--stage-record replaces a prefill RECORD, and no RECORD is one")
    if Path(record).name != "prefill":
        raise ValueError(
            f"--stage-record {stage} {record}: a stage's record is a prefill/ "
            "directory, beside the decode/ its client runs were served with"
        )
    swap = {Path(prefill[0]): str(record)}
    staged = copy.copy(args)
    staged.inputs = [swap.get(Path(i), i) for i in args.inputs if Path(i) in swap]
    staged.client_run = [(swap[Path(r)], e) for r, e in args.client_run if Path(r) in swap]
    staged.ladder_run = None
    samples, got = publish.inputs(staged, sources)
    if got["engine_config"] != config["engine_config"]:
        raise ValueError(
            f"stage {stage}'s record ran another engine config than stage 0's"
        )
    if getattr(args, "stage_form", "fitted") == "scaled":
        return _scaled_stage(stage, first, samples, (law or {}).get("prefill"))
    _, params, report = fit(samples, got, staged)
    if params.get("prefill") is None:
        raise ValueError(f"stage {stage}'s record gives no prefill vector")
    return params["prefill"], report.get("vectors", {}).get("prefill", {})


def _scaled_stage(stage, first, samples, vector) -> tuple[dict, dict]:
    """Stage 0's prefill `vector` times the median ratio of stage `stage`'s
    device labels (`samples`) to stage 0's (`first`) on the prefill steps both
    label at or above stage 0's median label, and its figures."""
    import numpy as np

    if vector is None:
        raise ValueError("--stage-form scaled scales stage 0's prefill vector, and it has none")

    def labelled(got):
        return {
            s.step: s.device_s
            for s in got
            if s.device_s is not None and s.view.prefill and not s.view.decode
        }

    mine, base = labelled(samples), labelled(first)
    both = sorted(set(mine) & set(base))
    if not both:
        raise ValueError(f"stage {stage} labels none of stage 0's prefill steps")
    floor = float(np.median([base[n] for n in both]))
    long = [n for n in both if base[n] >= floor]
    ratios = np.array([mine[n] / base[n] for n in long])
    scale = float(np.median(ratios))
    p10, p90 = np.percentile(ratios, [10, 90]).tolist()

    def times(v):
        coefficients = {k: c * scale for k, c in v["coefficients"].items()}
        return {**v, "coefficients": coefficients}

    scaled = times(vector)
    if EAGER_KEY in vector:
        scaled[EAGER_KEY] = times(vector[EAGER_KEY])
    figures = {
        "form": "scaled",
        "scale": scale,
        "p10": p10,
        "p90": p90,
        "steps": len(long),
        "at_or_above_s": floor,
    }
    scaled["fit"] = dict(vector.get("fit", {}), stage=figures)
    return scaled, figures


def _rungs(word: str) -> tuple[int, ...]:
    """The decode rungs `--ladder-run`'s RUNGS names, comma separated, each a
    positive whole number, once."""
    try:
        rungs = [int(w) for w in word.split(",")]
    except ValueError:
        rungs = []
    if not rungs or min(rungs) < 1 or len(set(rungs)) != len(rungs):
        raise ValueError(
            f"--ladder-run RUNGS {word!r}: name the decode rungs it calibrates, "
            "comma separated, e.g. 24,32,48,64"
        )
    return tuple(sorted(rungs))


#: Each backend's name, to the kind it publishes, its label sources and its fit.
BACKENDS = {
    "step-linear": (Kind.STEP_LINEAR_LAW, ("record",), _step_linear),
    "step-grid": (Kind.STEP_GRID_BUNDLE, ("record", "replay"), _step_grid),
}
#: The flags only one backend reads, each to that backend.
OWN = {
    "form": "step-linear",
    "cold_peer_rows": "step-linear",
    "peer_share": "step-linear",
    "keep_peer_tail": "step-linear",
    "moe_routing": "step-linear",
    "model": "step-linear",
    "ladder_run": "step-linear",
    "contention_run": "step-linear",
    "grid": "step-grid",
    "grid_definition": "step-grid",
    "sessions": "step-grid",
}


def main(argv: list[str], read_config) -> None:
    """`compass fit steps` on `argv`, a ``--model`` directory's config read by
    the engine's `read_config`."""
    parser = publish.parser(PROG, __doc__.split("\n\n")[0])
    parser.add_argument("--backend", required=True, help=", ".join(BACKENDS))
    parser.add_argument(
        "--form", choices=step_linear_fit.FORMS, help="history by default"
    )
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument(
        "--moe-routing",
        metavar="E,K",
        type=step_linear_fit._routing_arg,
        help="the model's routed experts and top-k, over which each decode rung "
        "may adopt a MoE column",
    )
    routing.add_argument(
        "--model",
        metavar="DIR",
        help="the model directory the records served, whose config gives the "
        "routing --moe-routing states",
    )
    parser.add_argument(
        "--grid",
        nargs="+",
        metavar="INPUT",
        help="record directories and shape_population tokens the planner reads",
    )
    parser.add_argument("--grid-definition", metavar="FILE", help="the grid's nodes")
    parser.add_argument(
        "--sessions",
        type=_span,
        metavar="A:B",
        help="the --grid lines measure steps --sessions A:B keeps",
    )
    parser.add_argument(
        "--cold-peer-rows",
        action="store_const",
        const=True,
        help="the prefill vector adds cold_peer_rows: its peers' MoE rows on a "
        "step outside a stretch of prefill steps (data-parallel records only)",
    )
    parser.add_argument(
        "--peer-share",
        action="store_const",
        const=True,
        help="the prefill vector adds peer_small and peer_large: a prefill whose "
        "data-parallel peers run real rows under a quarter of its own, and at or "
        "above it (data-parallel records only)",
    )
    parser.add_argument(
        "--keep-peer-tail",
        action="store_const",
        const=True,
        help="with --peer-share, the prefill vector's MAD rounds keep the slower "
        "steps those columns mark, so the columns price their class's mean",
    )
    parser.add_argument(
        "--ladder-run",
        nargs=3,
        action="append",
        metavar=("RECORD", "EXPORT", "RUNGS"),
        help="a client run RECORD's server served as a calibration ladder, by its "
        "export, and the decode rungs it calibrates (comma separated); its decode "
        "steps at any other rung give no sample",
    )
    parser.add_argument(
        "--contention-run",
        nargs=2,
        action="append",
        metavar=("RECORD", "EXPORT"),
        help="a client run RECORD's server served, by its export, that only the "
        f"copy-contention fit prices ({copy_contention.FIT_ENV})",
    )
    parser.add_argument(
        "--stage-record",
        nargs=2,
        action="append",
        metavar=("STAGE", "RECORD"),
        help="a pipelined prefill's later stage STAGE, its record a prefill/ "
        "directory of that stage's step file (beside the decode/ its client runs "
        "were served with); its prefill vector is fitted on it, the client runs "
        "named for the first prefill RECORD, and stated under stage_prefill",
    )
    parser.add_argument(
        "--stage-draft",
        nargs=2,
        metavar=("STAGE", "RECORD"),
        help="a pipelined producer's drafter stage STAGE (the last), its record a "
        "prefill/ directory of that stage's step file: the draft law fitted on it "
        "(output_prefill_kv, the draft-K/V pass) is the law's, stated with "
        "draft_stage STAGE; the other stages run no drafter",
    )
    parser.add_argument(
        "--stage-form",
        choices=("scaled", "fitted"),
        default="scaled",
        help="a --stage-record's vector: stage 0's times the median ratio of the "
        "stage's device labels to stage 0's on the prefill steps both label at or "
        "above stage 0's median (scaled), or the stage's own fit (fitted), whose "
        "short steps hold the wait on the stage before",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ops",
        nargs="+",
        default=(),
        metavar="DIR",
        help="measure ops --out directories giving a trace run's drafter kernels "
        "their own lengths",
    )
    args = parser.parse_args(argv)
    args.read_config = read_config
    if args.backend == "step-stub":
        raise ValueError(STUB)
    if args.backend not in BACKENDS:
        raise ValueError(
            f"no backend {args.backend} is fitted; {' and '.join(BACKENDS)} are"
        )
    for flag, owner in OWN.items():
        if getattr(args, flag) is not None and args.backend != owner:
            raise ValueError(
                f"--{flag.replace('_', '-')} is read by {owner}, not {args.backend}"
            )
    if args.ladder_run:
        args.ladder_run = [
            (record, export, _rungs(rungs)) for record, export, rungs in args.ladder_run
        ]
    if args.backend == "step-grid" and not (args.grid and args.grid_definition):
        raise ValueError(
            "step-grid plans over --grid INPUT... with the nodes and margin "
            "--grid-definition FILE states"
        )
    named = {Path(r) for r, _ in args.client_run}
    if unnamed := [n for n in args.grid or () if Path(n) not in named]:
        raise ValueError(
            f"{', '.join(unnamed)} is named by no --client-run; name the client "
            "runs its server served, as measure steps planned over it with them"
        )
    kind, sources, fit = BACKENDS[args.backend]
    # A --client-run naming a --grid input and no target is the planner's alone.
    grid_only = {Path(n) for n in args.grid or ()} - {Path(i) for i in args.inputs}
    target_args = copy.copy(args)
    target_args.client_run = [c for c in args.client_run if Path(c[0]) not in grid_only]
    samples, config = publish.inputs(target_args, sources, args.ops)
    args.contention_samples = _contention_samples(args, target_args, sources, config)
    fields, params, report = fit(samples, config, args)
    for stage, record in args.stage_record or ():
        params.setdefault("stage_prefill", {})[str(int(stage))], report.setdefault(
            "stage_prefill", {}
        )[str(int(stage))] = _stage_prefill(
            target_args, sources, fit, config, stage, record, samples, params
        )
    if getattr(args, "stage_draft", None):
        stage, record = args.stage_draft
        if params.get("draft"):
            raise ValueError(
                "--stage-draft: the first prefill RECORD's fit has a draft law of its own"
            )
        params["draft"], report["draft"] = _stage_draft(
            target_args, sources, fit, config, stage, record
        )
        params["draft_stage"] = int(stage)
    if args.ops:
        refused = [
            f"{f}: {w}" for s in samples for f, ws in s.floor.items() for w in ws
        ]
        report["floor"] = dict(Counter(refused).most_common())
    key = Key.of(
        kind,
        **{f: config[f] for f in ("model", "source_root")},
        engine_config=json.dumps(config["engine_config"], sort_keys=True),
        **fields,
    )
    command = " ".join([PROG, *argv])
    publishing.publish(args, command, key, config["readings"], params, report)


#: What an input's engine and sampling are compared with, as a refusal names
#: each: here ATOM's arguments and `--sampling`.
AGAINST = ("ATOM's arguments resolve", "--sampling states")


def read_inputs(args, names, store, engine: dict, sampling: dict, against=AGAINST):
    """Each input of `names`, read with the client runs `args.client_run` names
    for it under `args.sessions`, refusing as `_read` does."""
    read = {}
    for n in dict.fromkeys(names):
        runs = [e for r, e in args.client_run if Path(r) == Path(n)]
        read[n] = _read(n, store, runs, args.sessions, engine, sampling, against)
    return read


def grid_plan(args, read: dict, views=()) -> dict:
    """The step grid: the `definition` `args.grid_definition` holds and its
    digest, `grid`; the `plan` over the lines of the `--grid` inputs, as
    `read_inputs` read them into `read`, for the engine they state, and over
    the ragged `views`, named lines; and the plan's `provenance`: its digest,
    `run`, those inputs as sources and the traces their lines served."""
    definition = json.loads(Path(args.grid_definition).read_text())
    steps = [(f"{n} step {x['step']}", x) for n in args.grid for x in read[n][1]]
    engines = {f"{n} dp0": read[n][2] for n in args.grid}
    planned = plan(definition, steps, engines, views)
    provenance = {
        "source": "plan",
        "run": _digest(planned),
        "inputs": sorted({read[n][0] for n in args.grid}),
        "traces": sorted({t for _, x in steps for t in x["traces"]}),
    }
    grid = {"definition": definition, "grid": _digest(definition), "plan": planned}
    return grid | {"provenance": provenance}


def _read(name: str, store, client_runs, sessions, engine, sampling, against=AGAINST):
    """The input `name`: what names it as a source, its kept lines, and the
    engine its rank states. One whose engine, a record's over its level
    (`recorded_level`), or sampling is not `engine` or `sampling` refuses,
    naming what states those as `against` does; a `sampling` of None is
    checked by the caller."""
    path = Path(name)
    with tempfile.TemporaryDirectory() as unpacked:
        if (path / "run.json").is_file():
            steps = path / "steps"
            files = sorted(steps.glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:]))
            source = ", ".join(map(digest, files))
        else:
            key = store.key_from_token(Kind.SHAPE_POPULATION, name)
            entry, steps, source = store.read(key), Path(unpacked), str(key)
            for rank in entry.topology.ranks():
                for stem, extension, file in (
                    ("steps", "jsonl", f"dp{rank.dp}.jsonl"),
                    ("engine", "json", f"dp{rank.dp}.engine.json"),
                ):
                    (steps / file).write_bytes(entry.read_member(stem, rank, extension))
        record = served(steps, client_runs)
        if len(record) != 1:
            raise ValueError(
                f"{name} holds {len(record)} DP ranks, and the bench measures one"
            )
        ((rank, lines),) = record.items()
        stated = json.loads((steps / f"dp{rank}.engine.json").read_text())
    ran = recorded_level(path / "steps" / "dp0.jsonl") | keyed_of(stated)
    differ = [
        k for k in sorted(ran.keys() | engine.keys()) if ran.get(k) != engine.get(k)
    ]
    if differ:
        raise ValueError(
            f"{name} ran under another engine than {against[0]}: "
            + "; ".join(
                f"{k} {ran.get(k)!r} there, {engine.get(k)!r} here" for k in differ
            )
        )
    if sessions:
        exports = [json.loads(Path(c).read_text()) for c in client_runs]
        pairs = sorted(
            {(t, s) for e in exports for t, s in e.get("sessions", {}).items()}
        )
        given = dict(pairs)
        if twice := sorted({t for t, s in pairs if given[t] != s}):
            raise ValueError(
                f"the client runs naming {name} give "
                + "; ".join(
                    f"{t} sessions {' and '.join(str(s) for u, s in pairs if u == t)}"
                    for t in twice
                )
                + ", and --sessions selects a trace by its one session"
            )
        traces = sorted({r["trace"] for e in exports for r in e["requests"].values()})
        if unnumbered := [t for t in traces if t not in given]:
            raise ValueError(
                f"--sessions selects traces by the session their client run's "
                f"export states, and {name} served {', '.join(unnumbered)}, which "
                "no export gives one"
            )
        chosen = {t for t in traces if sessions[0] <= given[t] <= sessions[1]}
    lines = [
        line
        for line in lines
        if not line["is_dummy_run"]
        and (not sessions or line["traces"] and set(line["traces"]) <= chosen)
    ]
    wanted = json.dumps(sampling, sort_keys=True)
    sent = sorted({p for line in lines for p in line["sampling"]} - {wanted})
    if sampling is not None and sent:
        raise ValueError(
            f"{name} served requests under {' and '.join(sent)}, and {against[1]} "
            f"{wanted}"
        )
    return source, lines, stated
