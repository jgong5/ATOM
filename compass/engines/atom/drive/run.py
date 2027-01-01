# SPDX-License-Identifier: MIT
"""`compass run`: one simulated instance's server, serving whatever client runs
reach it until it is stopped, with run.json recording what grading reads.

    compass run <backend> --device DEV --ptl PTL [--stack STACK] --store S
        [--host-laws FILE] [--coverage INPUT...] [--on-refusal mark|abort]
        [--step-roofline] [--acceptance-record RECORD] --out D -- <ATOM args>

    compass run --join RUN_FILE --out D -- <ATOM args>

    compass run <backend> --device DEV --ptl PTL --store S ... --export B
        -- <ATOM args>

    compass run --bundle B (--out D | --check) [per-run flags] [what-if flags]
        -- --model DIR [ATOM args]

    compass run <backend> --device DEV --ptl PTL --store S [--host-laws FILE]
        ... --check [prefill|decode] -- <ATOM args>

`runfile` builds the run file from the flags, the platform composed from
`--device`'s datasheet and the readings `--store` holds for it at `--ptl` and
at the stack the backend's and host laws' entries state, or `--stack` where
they state none (`runfile.spec`), the backend exactly one, or the step roofline
alone, with no default (`runfile.named_backend`), and
`serve` starts the server simulated from it with the step record on, and
ATOM's GPU forward timer unless the environment sets it (`timer_env`). `--out`
holds what `serve` writes and what the run writes there: each DP rank's step
record and cost lines, the step table, the run summary and each LP's hand-in.

`--join` names a deployment's run file in place of every flag but `--out`: the
server joins the clock authority its ``clock_endpoint`` names, which writes the
step table, the run summary and the hand-ins in its ``out_dir``, and grading
reads them there. `scripts/compass/deploy.sh` builds that file, starts the
authority and joins each instance to it. A prefill or a decode instance shares a
clock with its peer, so it refuses without `--join`, but under `--check` with
its side named; a plain `--check` of its arguments refuses, naming that side's.

`--coverage` names record directories and `shape_population` tokens whose steps
the backend's coverage check reads before the server starts: the step grid's
is `step_grid_plan.coverage`, over the bundle `step_grid.load` loads under the
config ATOM's arguments resolve on the machine spec's device arch (`_config`).
An input whose DP rank's engine file (a
record's `steps/dp<r>.engine.json`, a population's `engine` member) states
another `SHAPING` field than that config refuses first, naming each field and
both values. The check refuses no step: it counts those the grid extrapolates
and those that fall to the step roofline below it, naming each with the grid's
reasons. The op graph's is `op_coverage`, over the backend `run.op_graph`
builds from the run file: a step is covered when its price list prices every
leaf, a step its DP group splits under `--enable-tbo` read as its two
micro-batches, and a run file that names no price list refuses. Another backend
has no check, and refuses `--coverage`.

`--check` starts no server: it lists every input the run lacks and the command
that makes each, exiting 1 when one is lacking (`lacking`); its `--out` is the
directory a step linear law's printed calibration writes, and it writes none.
`--check prefill` or `--check decode` checks that side of a deployment, its
flags and ATOM arguments as `deploy.sh run` takes them, so `--network` names a
deployment across nodes. Its ATOM arguments gain the `--kv-transfer-config` the
script adds, the side's KV role on the simulated connector, and it reads the
variables the script starts the side in (`side_vars`): this process's,
`AITER_LOG_LEVEL` WARNING when unset or empty, then the side's `PREFILL_ENV`
or `DECODE_ENV` words, so it resolves the config the side's instances run; an
instance's own `--env` it does not see. A `--kv-transfer-config` among them
refuses, as the script refuses one. The readings command it prints takes
Mooncake's connector in the simulated one's place, as `deploy.sh record`
starts the side: a real start has no clock to build the simulated one on. It
names each variable the check set, since the readings key may hold it.

`--export B` starts no server either: it writes into B, absent or empty, the
bundle that carries this command's calibration to a machine with no GPU
(`bundle`), refusing beside it `--join` and what `bundle` refuses. `--bundle B`
checks B and replays its command in place of every flag but `--out`,
`--check`, the per-run flags and the what-if flags, its ATOM arguments with the
user's `--model` and each the user changes after it, a change that moves a key
refused naming it (`bundle.replay`), refusing beside it `--join` and
`--export`; under `--check` it stops after the check. A `deploy.sh` bundle replays through `deploy.sh D run --bundle B`; `--check`
checks it as that does, each instance under its own variables, and stops.

`--acceptance-record` names a speculative `compass record` directory: its
histograms' rates (`measured`) go to ATOM as ``--spec-decode-acceptance-rates``,
and the run file names the record, so the summary states the input ``measured``.
A deployment's run file that names one, a decode record, gives its rates to
each instance that joins it as `joined_atom_args` says.

Once the server stops, run.json gains, beside `serve`'s identity: `run_file`,
the run file the server was handed; `step_roofline`, the run file's key,
whether `--step-roofline` was on; `skip`, the host segments the run file's host
entry skips; `what_if`, each what-if key the run file sets with its value
(`run.what_if`), empty for a prediction; `refusals`, client run 0's summary's,
absent when it has none, as when a stop came before it ended; `coverage`, the
check's report with the inputs it read, or None when no check ran; and
`provenance`, the backend's digest and fit provenance as the run file states
them, and as `memory_readings_assumed` the assumption each assumed
`memory_readings` member an engine read states, empty when every one was
measured.
"""

import argparse
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from compass.core.recording import write_whole
from compass.cost.artifacts import ArtifactStore, Kind
from compass.cost.records import (
    PREFILL_BUCKETS,
    RUN_FILE,
    RUN_JSON,
    STEPS,
    group_draft_widths,
    group_dummies,
    group_peaks,
    group_rows,
    stated_buckets,
)
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, lacking, runfile, serve
from compass.engines.atom.features import step_split
from compass.engines.atom.run import OP_GRAPH, STEP_GRID, step_grid
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.step.launch import ENGINE
from compass.pricing.step.step_grid_plan import BOUNDS, coverage
from compass.pricing.step.step_labels import empty_dummies

PROG = "compass run"
#: The engine fields that shape a step's batches: the scheduler's bounds, the
#: capture ladder and the TP width. An input states them as this run resolves
#: them, or refuses.
SHAPING = (*BOUNDS, "ladder", "tensor_parallel_size")
#: A number standing alone in a reason, which `op_coverage` masks so one cause
#: at many steps' counts is one reason; a kernel's name keeps its digits.
NUMBER = r"(?<![\w.])\d+(?:\.\d+)?"
#: The KV role `scripts/compass/deploy.sh` gives each side's instance.
ROLES = {"prefill": "kv_producer", "decode": "kv_consumer"}
#: The variable holding the words deploy.sh sets in each side's instances.
SIDE_WORDS = {"prefill": "PREFILL_ENV", "decode": "DECODE_ENV"}
#: The connector a side runs on: `deploy.sh run`'s simulated one, and the one
#: a real start of it takes, `deploy.sh record`'s.
SIMULATED, REAL = "compass", "mooncake"
#: The ATOM argument naming a side's connector, which deploy.sh adds.
KV_FLAG = "--kv-transfer-config"
#: ATOM's GPU forward timer, which CI's `pd_server_atom.sh` turns on for both
#: sides unless set, as a simulated server's start does (`timer_env`).
DEVICE_TIMER = "ATOM_ENABLE_METRICS_DEVICE_TIMER"


def main(argv: list[str]) -> None:
    cut = argv.index("--") if "--" in argv else len(argv)
    atom_args = argv[cut + 1 :]
    joining = argparse.ArgumentParser(prog=PROG, add_help=False)
    joining.add_argument("--join")
    joining.add_argument("--export")
    joining.add_argument("--bundle")
    known = joining.parse_known_args(argv[:cut])[0]
    if known.join and known.export:
        raise ValueError(
            f"--export {known.export} refuses --join: a bundle carries compass "
            "run's own flags, and --join names a deployment's run file"
        )
    if known.bundle and (known.join or known.export):
        beside = "--join" if known.join else "--export"
        raise ValueError(
            f"--bundle {known.bundle} refuses {beside}: it replays the compass "
            "run command its bundle holds"
        )
    if known.join:
        side = runfile.pd_side(atom_args)
        join(_joining_parser().parse_args(argv[:cut]), atom_args, side)
        return
    if known.bundle:
        if replayed := bundle.replay(_parser, argv[:cut], atom_args):
            _serve(*replayed)
        return
    parser = _parser()
    args = parser.parse_args(argv[:cut])
    if args.export:
        runfile.pd_side(atom_args, refuse=True)
        serve._refuse(atom_args)
        bundle.export(parser, args, atom_args)
        return
    key = runfile.named_backend(args)
    if args.coverage and key not in (STEP_GRID, OP_GRAPH):
        raise ValueError(
            f"--coverage: --{key.replace('_', '-')} has no coverage check; only "
            "--step-grid's and --op-graph's steps are checked"
        )
    if args.check in ROLES:
        serve._refuse(atom_args)
        env = side_vars(args.check, os.environ)
        os.environ.update(env)
        sides = [side_args(args.check, atom_args, c) for c in (SIMULATED, REAL)]
        raise SystemExit(lacking.report(args, *sides, env))
    if args.check:
        if side := runfile.pd_side(atom_args):
            name = lacking.SIDES[side]
            raise ValueError(
                f"{KV_FLAG} makes this a {name} instance: check it with --check "
                f"{name}, without its {KV_FLAG}, which the check adds as deploy.sh does"
            )
        serve._refuse(atom_args)
        raise SystemExit(lacking.report(args, atom_args))
    runfile.pd_side(atom_args, refuse=True)
    if not args.out:
        parser.error("the following arguments are required: --out")
    _serve(args, atom_args, runfile.build(args, atom_args))


def _serve(args, atom_args, run: dict) -> None:
    """Serve the run file `run` of `args` and ATOM's arguments `atom_args`,
    with its acceptance record's rates and its coverage check, and record what
    grading reads."""
    if record := args.acceptance_record:
        atom_args = with_measured_rates(record, atom_args, run["data_parallel_size"])
        run[compass_run.ACCEPTANCE_RECORD] = str(Path(record).resolve())
    report = check(args.coverage, run, atom_args) if args.coverage else None
    serve.serve(atom_args, args.out, run=run, extra_env=timer_env(os.environ))
    write_grading(args.out, report)


def join(args, atom_args, side) -> None:
    """Serve one instance of a deployment whose authority already runs, from
    its run file `args.join` and with `timer_env`'s variables, and record what
    grading reads for its `side`."""
    run = json.loads(Path(args.join).read_text())
    if not {"clock_endpoint", "out_dir"} <= run.keys():
        raise ValueError(
            f"--join {args.join} names no clock_endpoint and out_dir; a "
            "deployment's run file names its authority and its directory"
        )
    atom_args = joined_atom_args(run, atom_args, side)
    serve.serve(
        atom_args, args.out, run=run, extra_env=timer_env(os.environ), joined=True
    )
    write_grading(args.out, None, side)


def _joining_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    p.add_argument("--join", required=True, metavar="RUN_FILE")
    p.add_argument("--out", required=True, help="an empty directory for its files")
    return p


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    runfile.add_arguments(p)
    p.add_argument(
        "--coverage",
        nargs="+",
        metavar="INPUT",
        help="record directories and shape_population tokens the check reads",
    )
    p.add_argument(
        "--acceptance-record",
        metavar="RECORD",
        help="a speculative record directory whose acceptance the run draws from",
    )
    p.add_argument(
        "--check",
        nargs="?",
        const=True,
        choices=tuple(ROLES),
        help="list every input the run lacks, and start no server; of that side "
        "of a deploy.sh deployment when one is named",
    )
    p.add_argument("--out", help="an empty directory for the run's files and logs")
    p.add_argument(
        "--export",
        metavar="B",
        help="write the run's bundle into B, an absent or empty directory, and "
        "start no server",
    )
    p.add_argument(
        "--bundle",
        metavar="B",
        help="check the bundle B and replay its command; with --check, check only",
    )
    return p


def side_args(side: str, atom_args, connector: str) -> list[str]:
    """ATOM's arguments `atom_args` of a deployment's `side`, as deploy.sh takes
    them, with the `KV_FLAG` it adds: the side's KV role on `connector`. One
    among them refuses, as the script refuses it; the one added overrides
    another spelling, as the script's does."""
    for arg in atom_args:
        if arg.startswith(KV_FLAG):
            raise ValueError(
                f"{arg} is among the {side} side's ATOM arguments; --check {side} "
                f"adds its {KV_FLAG}, as deploy.sh does"
            )
    kv = {"kv_role": ROLES[side], "kv_connector": connector}
    return [*atom_args, KV_FLAG, json.dumps(kv)]


def real_kv(kv_transfer_config: str) -> str:
    """ATOM's `--kv-transfer-config` JSON `kv_transfer_config` with the
    simulated connector, alone or one of a ``multi``'s, the `REAL` one at its
    role, as `deploy.sh record` starts the side it stands in for; any other
    connector as it is."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    def real(sub):
        try:
            name = KVConnectorFactory.canonical_name(sub.get("kv_connector"))
        except (AttributeError, ValueError):
            return sub
        if name != SIMULATED:
            return sub
        return {k: v for k, v in sub.items() if k == "kv_role"} | {"kv_connector": REAL}

    kv = real(json.loads(kv_transfer_config or "{}"))
    if isinstance(kv, dict) and isinstance(kv.get("connectors"), list):
        kv["connectors"] = [real(sub) for sub in kv["connectors"]]
    return json.dumps(kv)


def side_env(env) -> dict:
    """The variables deploy.sh's `compass_env` (scripts/compass/_lib.sh) sets
    over the environment `env` it starts a side in: AITER_LOG_LEVEL WARNING
    where `env` has it unset or empty."""
    return {} if env.get("AITER_LOG_LEVEL") else {"AITER_LOG_LEVEL": "WARNING"}


def side_vars(side: str, env) -> dict:
    """The variables deploy.sh starts a deployment's `side` in over the
    environment `env` it runs in: `side_env`'s, then the side's
    `SIDE_WORDS` variable's NAME=VALUE words, split on whitespace, which win.
    A word that is no NAME=VALUE refuses, as the script refuses it."""
    name = SIDE_WORDS[side]
    words = env.get(name, "").split()
    for word in words:
        if not re.match(r"[A-Za-z_][A-Za-z0-9_]*=", word):
            raise ValueError(f"{name} takes NAME=VALUE words, not {word}")
    return side_env(env) | dict(word.split("=", 1) for word in words)


def timer_env(env) -> dict:
    """The variables a simulated server starts with over the environment
    `env`: `DEVICE_TIMER` 1 where `env` has it unset or empty, so the server's
    GPU forward histograms hold each step's predicted device seconds."""
    return {} if env.get(DEVICE_TIMER) else {DEVICE_TIMER: "1"}


def measured(record, atom_args, ranks: int) -> list[float]:
    """The rates the accepted-draft histograms of `record` give over DP ranks
    ``0..ranks-1``: entry ``i`` the share of rows that accepted more than ``i``
    drafts. Refuses no histogram, a missing rank's, another draft width, and a
    stated acceptance."""
    engine = runfile._engine_args(atom_args)
    for knob in ("rate", "length", "rates"):
        if getattr(engine, f"spec_decode_acceptance_{knob}") is not None:
            raise ValueError(
                f"--acceptance-record states the acceptance, and ATOM's arguments "
                f"state --spec-decode-acceptance-{knob} too"
            )
    width = engine.num_speculative_tokens if engine.method else 0
    steps = Path(record) / STEPS
    drawn = any(steps.glob(compass_run.ACCEPTANCE_FILE.format("*")))
    files = compass_run.acceptance_files(record, ranks) if drawn else []
    if missing := [p.name for p in files if not p.is_file()]:
        raise ValueError(
            f"--acceptance-record: {record} holds no {', '.join(missing)}, and "
            f"ATOM's arguments run {ranks} DP ranks"
        )
    counts = Counter()
    for path in files:
        held = json.loads(path.read_text())
        if held["draft_tokens"] != width:
            raise ValueError(
                f"--acceptance-record: {path} drafted {held['draft_tokens']} "
                f"tokens a step, and ATOM's arguments draft {width}"
            )
        counts.update({int(a): n for a, n in held["distribution"].items()})
    rows = counts.total()
    if not rows:
        raise ValueError(
            f"--acceptance-record: {record} holds no accepted-draft histogram; "
            "a speculative record writes one per DP rank in its steps"
        )
    return [sum(n for a, n in counts.items() if a > i) / rows for i in range(width)]


def with_measured_rates(record, atom_args, ranks: int) -> list[str]:
    """ATOM's arguments `atom_args` stating the rates `measured` reads from
    `record` over DP ranks ``0..ranks-1``."""
    rates = measured(record, atom_args, ranks)
    return [*atom_args, "--spec-decode-acceptance-rates", ",".join(map(str, rates))]


def joined_atom_args(run: dict, atom_args, side) -> list[str]:
    """ATOM's arguments `atom_args` of a deployment's `side` instance, stating
    the rates of the decode record its run file `run` names: the decode
    instance always, the prefill instance when it drafts, since its hand-in
    reads the same run file."""
    record = run.get(compass_run.ACCEPTANCE_RECORD)
    if not record or (side == "P" and not runfile._engine_args(atom_args).method):
        return atom_args
    try:
        return with_measured_rates(record, atom_args, run[compass_run.DP_WIDTHS["D"]])
    except ValueError as refused:
        name = "prefill" if side == "P" else "decode"
        raise ValueError(f"the {name} instance: {refused}") from None


def check(inputs, run: dict, atom_args) -> dict:
    """The coverage of the steps `inputs` hold by the step grid or the op
    graph's price list the run file `run` names, loaded under the config
    `atom_args` resolve on its machine's device arch, a prefill-decode run's
    at that config's layout (`run.own_price_list`); an input that ran under
    other `SHAPING` fields refuses."""
    machine = compass_run._machine(run)
    store = ArtifactStore(run["store"])
    config = _config(atom_args, machine.value("device.arch"))
    if run.get(OP_GRAPH) and compass_run.own_price_list(run, config) is None:
        raise ValueError(
            "--coverage: the store holds no price_list at this run's key, so "
            "the op graph prices every leaf by its roofline and no step is "
            "covered; compass fit ops publishes one"
        )
    here = step_grid.keyed(config) | {name: getattr(config, name) for name in BOUNDS}
    # The step grid prices a decode by its rung, split or not.
    tbo = config.enable_tbo, config.enable_tbo_decode and bool(run.get(OP_GRAPH))
    steps = [s for name in inputs for s in _steps(name, store, here, *tbo)]
    if run.get(OP_GRAPH):
        # ATOM's MoE shards no experts without expert parallelism.
        ep = _ep_width(atom_args, machine) if config.enable_expert_parallel else 1
        backend = compass_run.op_graph(run, config, machine, ep)
        return {"inputs": list(inputs), **op_coverage(backend, steps)}
    backend, _ = step_grid.load(run[STEP_GRID], config, machine)
    return {"inputs": list(inputs), **coverage(backend, steps)}


def _ep_width(atom_args, machine) -> int:
    """`run.ep_width` of the model ATOM's arguments `atom_args` build on the meta
    device of `machine`'s arch, in a process of its own: the build declares a
    device process-wide, which the server this process starts must not inherit."""
    from compass.cost.node import _child

    return _child(_built_ep_width, atom_args, machine.value("device.arch"))


def _built_ep_width(atom_args, arch: str) -> int:
    from compass.engines.atom.run.modules import _build

    engine, kept = runfile._engine_args(atom_args), runfile.engine_only(atom_args)
    with tempfile.TemporaryDirectory(prefix="compass-run-ep-") as tmpdir:
        _, tree = _build(engine.model, engine.tensor_parallel_size, kept, arch, tmpdir)
    return compass_run.ep_width(tree)


def op_coverage(backend, steps) -> dict:
    """How the price list of `backend`, an `OpGraphBackend`, covers the named
    step-record lines `steps`: the steps and those covered by phase, and per
    leaf kind the steps it left out by why, numbers masked, one why (its last)
    per kind per step so a kind's counts sum to steps. A step is covered
    when the list prices each leaf the backend asks it for; a leaf it declines,
    on a line the fit declined among them, goes to the roofline and leaves its
    step out. A step the backend refuses is left out under ``step refused``.
    A line's `tbo_tokens`, the two-batch-overlap split its data-parallel
    group agreed, makes the step its rank's (`dp_rank`) two micro-batches;
    its `group_max_tokens`, the most tokens a rank of the group ran, and its
    `group_rows`, the rows each rank's MoE gather sent, are the step's, as a
    run's projection states them; so are its `moe_tokens`, its `group_dummies`
    and whether those ran empty, `empty_dummies`.
    Its `target_bs`, `draft_bs`, `draft_moe_rows`, `draft_rows` and
    `draft_group_bs` read its target and its drafter at the widths and rows
    they ran at, as a simulated run reads them."""
    by_phase, out = defaultdict(Counter), defaultdict(Counter)
    for _, line in steps:
        split = line.get("tbo_tokens")
        view = BatchView(
            tuple(RequestShape(*row) for row in line["rows"]),
            graph_rows=line["rung"],
            moe_routed_rows=line.get("moe_rows"),
            moe_tokens=line.get("moe_tokens"),
            group_dummies=line.get("group_dummies", 0),
            empty_dummies=line.get("empty_dummies", False),
            draft_moe_routed_rows=line.get("draft_moe_rows"),
            draft_group_bs=line.get("draft_group_bs"),
            draft_bs=line.get("draft_bs"),
            draft_rows=line.get("draft_rows"),
            target_bs=line.get("target_bs"),
            decode_tokens=line.get("decode_tokens"),
            produces_output=line["produces_output"],
            micro_batch_tokens=split and tuple(map(tuple, split)),
            dp_rank=split and line.get("dp_rank"),
            group_max_tokens=line.get("group_max_tokens"),
            group_rows=line.get("group_rows"),
        )
        try:
            cost = backend.price(view)
            terms = [
                (t.name.removeprefix("op."), t.refusals)
                for t in (*cost.terms, *cost.draft_terms)
            ]
        except CostRefused as refused:
            terms = [("step refused", refused.declined)]
        whys = {
            kind: re.sub(NUMBER, "#", r.reason.removeprefix(f"{kind}: "))
            for kind, refusals in terms
            for r in refusals
        }
        phase = "prefill" if view.prefill else "decode"
        by_phase[phase].update(steps=1, covered=int(not whys))
        for kind, why in whys.items():
            out[kind][why] += 1
    total = sum(by_phase.values(), Counter())
    return {
        "steps": total["steps"],
        "covered": total["covered"],
        "share": total["covered"] / max(total["steps"], 1),
        "by phase": {phase: dict(c) for phase, c in sorted(by_phase.items())},
        "left out, by leaf kind": {k: dict(v) for k, v in sorted(out.items())},
    }


def _steps(name: str, store, here: dict, tbo: bool, tbo_decode=False) -> list:
    """The steps of the record directory or `shape_population` token `name`,
    less DP's dummy runs, each named `<name> dp<r> step <n>`; a rank whose
    engine states other `SHAPING` fields than `here` refuses, naming each.
    Its `tbo_tokens` is, under two-batch overlap (`tbo`, `tbo_decode`: ATOM's
    `enable_tbo`, `enable_tbo_decode`), the split `features.step_split` takes off every
    rank's line at that step, one rank's included, else None; and, in a DP
    group, its `group_max_tokens`, the most tokens a rank's line runs at
    that step (`records.group_peaks`), and its `group_rows`, the rows each
    rank's MoE gather sends there under the prefill token-graph buckets its
    rank 0 states (`records.group_rows`, `records.stated_buckets`; a store
    entry's engine member's), else None; and its `draft_group_bs`, the batch
    its group's DSpark drafter ran at under rank 0's engine
    (`records.group_draft_widths`), else None; and its `group_dummies`, the
    ranks that ran the step as a dummy forward, 0 off a DP group, and whether
    those ran empty (`step_labels.empty_dummies`), as `validate.bound` reads
    them."""
    path = Path(name)
    if (path / RUN_JSON).is_file():
        records = {
            int(p.stem[2:]): (p.read_text(), p.with_suffix(".engine.json").read_text())
            for p in (path / STEPS).glob("dp*[0-9].jsonl")
        }
    else:
        entry = store.read(store.key_from_token(Kind.SHAPE_POPULATION, name))
        records = {
            rank.dp: (
                entry.read_member("steps", rank, "jsonl").decode(),
                entry.read_member("engine", rank, "json").decode(),
            )
            for rank in entry.topology.ranks()
        }
    for rank, (_, engine) in sorted(records.items()):
        ran = json.loads(engine)
        if differ := [k for k in SHAPING if ran.get(k) != here[k]]:
            raise ValueError(
                f"--coverage: {name} dp{rank} ran under another engine than "
                "ATOM's arguments resolve: "
                + "; ".join(
                    f"{k} {ran.get(k)!r} there, {here[k]!r} here" for k in differ
                )
            )
    at = {
        rank: {s["step"]: s for s in map(json.loads, text.splitlines())}
        for rank, (text, _) in sorted(records.items())
    }
    engine = json.loads(records[min(records)][1]) if records else {}
    splits = {
        n: step_split([r.get(n) for r in at.values()], tbo_decode, name, engine)
        for n in sorted(set().union(*at.values()) if tbo else ())
    }
    ran = [{n: s for n, s in r.items() if "rows" in s} for r in at.values()]
    peaks = group_peaks(r.values() for r in ran) if len(at) > 1 else {}
    dummies = group_dummies(r.values() for r in at.values()) if len(at) > 1 else {}
    buckets, sent = None, {}
    if len(records) > 1 and (path / RUN_JSON).is_file():
        buckets = stated_buckets(path / STEPS / f"dp{min(records)}.jsonl", ENGINE)
    elif len(records) > 1:
        buckets = json.loads(records[min(records)][1]).get(PREFILL_BUCKETS)
    if len(records) > 1:
        sent = group_rows([list(r.values()) for r in at.values()], buckets, tbo)
    widths = group_draft_widths([list(r.values()) for r in at.values()], engine)
    return [
        (
            f"{name} dp{rank} step {n}",
            line
            | {"tbo_tokens": splits.get(n), "group_max_tokens": peaks.get(n)}
            | {"group_rows": sent.get(n) if len(at) > 1 else None}
            | {"draft_group_bs": widths.get(n), "group_dummies": dummies.get(n, 0)}
            | {"empty_dummies": empty_dummies(line, [r.get(n) for r in ran])},
        )
        for rank, steps in at.items()
        for n, line in steps.items()
        if not line["is_dummy_run"]
    ]


def _config(atom_args, arch: str | None = None):
    """ATOM's `Config` for a server's arguments, as the server runs it; with
    `arch`, as it runs on a device of that arch (`_declared`)."""
    if arch is not None:
        from transformers.dynamic_module_utils import init_hf_modules

        from compass.cost.node import _child

        # A model's remote code loads in the child, which writes it to
        # transformers' module cache; its config classes load here from there.
        init_hf_modules()
        return _child(_declared, atom_args, arch)
    from compass.engines.atom.bench.measure import atom_config

    return atom_config(atom_args, server=True)


def _declared(atom_args, arch: str):
    """`_config` of `atom_args` in a process that declares a device of `arch`
    before aiter loads: aiter resolves its fp8 dtype at import from the device
    it finds, ``uint8`` where it finds none, and ATOM's quantization config
    holds that dtype, which its hash keys. The config states `arch`
    (`mono_plan.RESOLVED_ARCH`), which the process it is handed to keys by."""
    from compass.engines.atom.capture import driverless
    from compass.engines.atom.run.mono_plan import RESOLVED_ARCH

    with tempfile.TemporaryDirectory(prefix="compass-run-config-") as tmpdir:
        driverless.install(tmpdir, arch)
        config = _config(atom_args)
    setattr(config, RESOLVED_ARCH, arch)
    return config


def write_grading(out, report, side=None) -> None:
    """Add what grading reads to the run.json of `out`, a stopped server's
    directory, the coverage check's `report` among it: from the run summary
    and hand-ins in its run file's ``out_dir``, its own engine's of a
    deployment's prefill (`side` ``P``) or decode (``D``) instance."""
    out = Path(out)
    run = json.loads((out / RUN_FILE).read_text())
    where = Path(run.get("out_dir", out))
    first = where / compass_run.CLIENT_DIR.format(0) / compass_run.SUMMARY_FILE
    written = json.loads((out / RUN_JSON).read_text())
    engine = compass_run.ENGINE.name + (f"-{side}" if side else "")
    engines = where.glob(compass_run.LP_FILE.format(f"{engine}*"))
    memory = [json.loads(p.read_text()).get("memory") or {} for p in engines]
    assumed = sorted({m["assumed"] for m in memory if m.get("assumed")})
    written |= {
        "run_file": run,
        "step_roofline": run["step_roofline"],
        "skip": [
            s for h in compass_run.entries(run, "host") for s in h.get("skip", [])
        ],
        "what_if": compass_run.what_if(run),
        "coverage": report,
        "provenance": {**run["backend"], "memory_readings_assumed": assumed},
    }
    if first.is_file():
        summary = json.loads(first.read_text())
        written["refusals"] = summary["schedule"]["refusals"]
    write_whole(out / RUN_JSON, json.dumps(written))
