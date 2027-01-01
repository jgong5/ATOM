# SPDX-License-Identifier: MIT
"""`compass run --check`: every input a run lacks, listed before any server.

`lacking` resolves the run's inputs as `runfile.build`, the runner and the
server do, calling per input the function whose refusal the run would meet,
so one lacking input hides no other: the safetensors header of each shard of
the model's checkpoint (`shard_headers.missing`), which ATOM's config reads,
so that without one nothing but the platform resolves; the platform, its
datasheet and readings (`runfile.spec`); a step stub's file, read as
`runfile.build` reads it, and its `Coefficients` as the runner builds them; an
``lmcache_offload`` entry's file, read as `runfile.build` reads it, or its
absence, held to this deployment as the engine holds it
(`run.refuse_offload_tier`, `lmcache_offload.tier_config`);
each store key or law file a flag
names (`runfile.resolve`); a step linear law and host laws held against this
run's engine config, widths, platform and host key
(`run.pick_fitted`, `run.refuse_unfitted_law`, `run.refuse_unfitted_host`),
and to the prefill token-graph buckets it records (`run.refuse_other_buckets`),
and the step linear law's decode vectors against the rungs this configuration
schedules (`uncovered_rungs`), and its idle DP group's dummy step under
DP-attention (`run.idle_group_s`); the host laws' tokenizer term against the
backend of the tokenizer ATOM's server loads (`run.tokenizer_term`), and
their wake where a DP member offloads to a tier it looks requests up in
(`run.dp_wake_s`). Laws fitted before the idle term or the wake, where this
run needs it, are stale, made by the command their entry records, rerun on
their own records (`refit`); a step
grid bundle's load; the configuration's memory readings; an op graph's price
list; and an `--acceptance-record`, a deployment side's as it joins
(`drive.run.joined_atom_args`). An input is missing when nothing resolves
for it, and stale when the run refuses the entry it holds, naming each artifact
axis that moved, or refuses steps it would price, as a step linear law's
coverage is where a rung the run schedules has no vector. A memory readings
entry holds every rank's member, or the store refuses it, so rank 0's load
stands for each rank's. Each is held to ATOM's config as a server resolves it
on the machine spec's device arch, whatever device this host has
(`run._config`).

Each lacking input is printed with the command that makes it. A step linear
law's is the `calibrate.sh` command that records and fits one for this
configuration (`calibration`), into `--out`, or `cal` in the current directory
without one, naming each client variable it requires that this environment
does not set, with its expected time, unknown, as no earlier calibration's
status is read for it; or, where none serves, why, as for a server that
decodes above one pipeline stage, whose stages' decode steps the fit cuts.
Memory readings whose key holds a stale entry are measured into a new store
beside that directory (`readings_store`), as the store refuses a second
publish at the key.

A prefill or decode instance's run reads a network file across nodes, as
`deploy.sh run` hands it one, and its readings command takes the ATOM
arguments a real start of it takes, where they are not the run's, and the
environment the run's check set. Its step linear law and host laws are made
by `deploy.sh record`, which records both sides together, and a fit of that
side's records (`SIDE_LAW`), but the step linear law of a side above one
prefill context-parallel rank, which is left to the designed calibration
(`DESIGNED`): this check knows one side's arguments, and the
side pair's `scripts/compass/pair/calibrate.sh` command, which takes both
sides' (`pair_calibration`), is `compass advice`'s, which knows both.

Printed apart, outside the exit status: the gaps `--coverage`'s check counts;
an op graph's absent price list, which prices every leaf by its analytical
law, unless `--coverage` asks for its check, which then refuses; and the
modules the step roofline leaves unclassified on the model built on the meta
device, each pipeline stage's, or else each reason it refuses their steps for
on this platform, a split step's among them, when it prices every step, as
``--step-roofline`` alone, or the steps the backend refuses; and why the
prefill token-graph buckets cannot be worked out, so no law is held to them.
"""

import functools
import json
import multiprocessing
import os
import re
import shlex
import tempfile
from pathlib import Path

from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    Kind,
    Rule,
    machine_platform,
)
from compass.cost.artifacts.store import ENTRY_FILE
from compass.cost.memory.readings import PAGE_BOUND
from compass.cost.records import SIDE_LAW, STEPS
from compass.cost.spec import SpecRefusal
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import runfile, shard_headers
from compass.engines.atom.kv.lmcache_offload import ENTRY as OFFLOAD
from compass.engines.atom.kv.lmcache_offload import tier_config
from compass.engines.atom.run import (
    OP_GRAPH,
    PRICE_LIST,
    STEP_GRID,
    STEP_LINEAR,
    STEP_STUB,
)
from compass.engines.atom.runner.overrides import schedulable_bound, schedulable_ladder
from compass.pricing.step.step_linear import rung_key
from compass.pricing.step.step_linear_plan import (
    TRACE_RUNS,
    records,
    scheduled_rungs,
)
from compass.pricing.step.step_stub import Coefficients

#: Each store input by its run-file key.
NAMES = {
    STEP_LINEAR: "step linear law",
    STEP_GRID: "step grid bundle",
    "host": "host laws",
    PRICE_LIST: "price list",
}
#: The commands that make each input.
MADE_BY = {
    "platform": "compass measure device on each node, then compass fit device",
    STEP_STUB: "a JSON file of the stated fields of backends.step_stub.Coefficients",
    OFFLOAD: "python -m compass.pricing.step.step_linear_fit offload LOG... --out "
    "ENTRY, on real runs' server logs at OFFLOAD_PROFILE=1",
    STEP_GRID: "compass trace steps, compass measure steps --grid, then compass "
    "fit steps --backend step-grid",
    "host": "compass record, then compass fit host",
    "memory readings": "compass measure memory --gpu G --out D "
    "--store {store}{beside} -- {atom}",
    PRICE_LIST: "compass trace ops --population, compass measure ops --plan, then "
    "compass fit ops",
    "acceptance record": "compass record of a speculative run",
    "coverage input": "compass record or compass trace steps under these ATOM "
    "arguments",
    "coverage": "compass measure steps --grid, or compass measure ops --plan",
}
#: What `measuring` gives once the new store holds the readings at their key,
#: where a second measure would be refused.
MEASURED = (
    "none: they are at their key in {}, which a run reads once it holds the "
    "run's other inputs too, its platform readings among them"
)
#: The artifact axis each cell of an invalidation refusal names.
AXIS = re.compile(r"` x `([^`]+)`")
#: The script that takes a step linear law's records and fits it.
CALIBRATE = Path(__file__).resolve().parents[4] / "scripts/compass/calibrate.sh"
#: The designed calibration's guide, which a law at prefill context parallelism
#: is left to: `calibrate.sh` makes none, nor a fit of a side's records.
DESIGNED = CALIBRATE.parent / "calib" / "README.md"
#: Its directory when `--out` names none, in the current one.
CALIBRATION_OUT = "cal"
#: The variables `calibrate.sh` requires for its clients, which no configuration
#: states: its command states each this process's environment sets, and names
#: each it does not.
CLIENT_ENV = ("TRACES", "AIPERF_PYTHON")
#: A side pair's calibration: its configs, ``<name>.json`` each, and the script
#: that records the pair and fits both sides' laws.
PAIR = CALIBRATE.parent / "pair"
PAIR_CALIBRATE = PAIR / "calibrate.sh"
#: The variables `PAIR_CALIBRATE` requires that no side states: the clients',
#: the Mooncake Store's run-file entry, and the node's own setup, the command
#: that empties its Store and the rail count its NICs give; stated or named as
#: `CLIENT_ENV` is.
PAIR_ENV = ("TRACES", "HARNESS_PYTHON", "STORE_ENTRY", "STORE_RESET", "RAILS")
#: Each law a side fits from its own records, by its `compass fit` command.
FITS = {STEP_LINEAR: "steps --backend step-linear", "host": "host"}
#: Each side by the letter `runfile.pd_side` gives it.
SIDES = {"P": "prefill", "D": "decode"}
#: The state of a step linear law with no vector at a decode rung this
#: configuration schedules (`uncovered_rungs`), which a run refuses step by step.
COVERAGE = "stale (coverage)"
#: How long the child reading ATOM's attention builder may take, in seconds, far
#: past the few it takes on a CPU host; past it, the child is ended.
PROBE_SECONDS = 300


def report(args, atom_args, real=None, env=None) -> int:
    """Print what `lacking` finds (`printed`); 1 when one is lacking, else 0."""
    lacks, apart = lacking(args, atom_args, real, env)
    print(printed(lacks, apart))
    return 1 if lacks else 0


def printed(lacks, apart) -> str:
    """Each lacking input of `lacks`, with the run's refusal and the command
    that makes it, then each line of `apart`."""
    lines = [
        f"lacking {name}: {state}\n  refused: {refusal}\n  made by: {made_by}"
        for name, state, refusal, made_by in lacks
    ]
    if not lacks:
        lines.append("nothing lacking: every input the run reads resolves and holds")
    return "\n".join(lines + [f"apart: {line}" for line in apart])


def lacking(args, atom_args, real=None, env=None) -> tuple[list, list]:
    """Each input the run `args`, parsed by `run`, lacks under ATOM's arguments
    `atom_args`, as ``(name, state, refusal, made by)``; and the lines printed
    apart. The readings command takes `real`, a real start's ATOM arguments,
    and runs under `env`, the variables the check set, where given."""
    from atom.model_engine.llm_engine import load_tokenizer
    from compass.engines.atom.drive import run as drive_run
    from compass.engines.atom.run import memory, step_grid

    lacks, apart = [], []

    def met(name, made_by, check, *given, state=None):
        """`check(*given)`'s value, True for None, or False when it refuses,
        its refusal recorded as `name` lacking, made by `made_by`, or what it
        gives when it is a callable."""
        try:
            return check(*given) or True
        except (ArtifactRefusal, SpecRefusal, ValueError) as refused:
            made_by = made_by() if callable(made_by) else made_by
            lacks.append((name, state or _state(refused), str(refused), made_by))
            return False

    store = ArtifactStore(Path(args.store).resolve())
    side = runfile.pd_side(atom_args)
    across = bool(args.network) and side is not None
    engine = runfile._engine_args(atom_args)
    if shards := shard_headers.missing(engine.model):
        why = shard_headers.refusal(engine.model, shards)
        made = shard_headers.made_by(engine.model)
        lacks.append(("model shard headers", "missing", why, made))
    try:
        machine = runfile.spec(args, store, across)
    except (OSError, ArtifactRefusal, SpecRefusal, ValueError) as refused:
        lacks.append(("platform", "missing", str(refused), MADE_BY["platform"]))
    if lacks:  # the rest resolves under ATOM's config: each header, on the arch
        return lacks, []
    arch = machine.value("device.arch")
    config = drive_run._config(atom_args, arch)
    run = {"machine": machine.echo(), "store": str(store.root)}
    if runfile.aiter_by_side(args, store):
        run[compass_run.AITER_BY_SIDE] = True
    flags = {k: getattr(args, k) for k in runfile.KINDS if getattr(args, k)}
    made_by, out = dict(MADE_BY), args.out or CALIBRATION_OUT
    if side:
        made_by |= {
            k: SIDE_LAW.format(fit=f, side=SIDES[side]) for k, f in FITS.items()
        }
        if designed := _designed(engine):
            made_by[STEP_LINEAR] = f"no fit of this side's records: {designed}"
    elif STEP_LINEAR in flags:
        made_by[STEP_LINEAR] = calibration(out, atom_args, config)
    if stub := getattr(args, STEP_STUB):
        try:
            Coefficients(**json.loads(Path(stub).read_text()))
        except (OSError, TypeError, ValueError) as unread:
            lacks.append(
                (f"step stub {stub}", "missing", str(unread), made_by[STEP_STUB])
            )
    entry, path = {}, args.lmcache_offload
    try:
        if path:
            entry[OFFLOAD] = json.loads(Path(path).read_text())
        compass_run.refuse_offload_tier(config, entry)
        # Past the refusal a side that offloads holds an entry, and a decode
        # side that offloads nothing reads past its prefill side's.
        if compass_run._offloads(config.kv_transfer_config, OFFLOAD):
            tier_config(entry[OFFLOAD], config)
    except (OSError, TypeError, ValueError) as refused:
        name = f"{OFFLOAD} entry" + (f" {path}" if path else "")
        state = "stale" if entry else "missing"
        lacks.append((name, state, str(refused), made_by[OFFLOAD]))
    for name, tokens in (flags | {"host": args.host_laws or []}).items():
        tokens, held = [tokens] if isinstance(tokens, str) else tokens, []
        for token in tokens:
            made = made_by[name]
            given = store, name, token, machine, atom_args
            if found := met(f"{NAMES[name]} {token}", made, runfile.resolve, *given):
                held.append(found[0])
        if held and len(held) == len(tokens):
            run[name] = held if len(held) > 1 else held[0]
    law, host = NAMES[STEP_LINEAR], NAMES["host"]
    try:
        buckets = {STEP_LINEAR, "host"} & run.keys() and recorded_buckets(config, arch)
    except ValueError as unworked:
        buckets = ()
        apart.append(f"{unworked}, so no law is held to them")
    if STEP_LINEAR in run and met(
        law, made_by[STEP_LINEAR], compass_run.pick_fitted, run, STEP_LINEAR, config
    ):
        made = made_by[STEP_LINEAR]
        if met(law, made, compass_run.refuse_unfitted_law, run, config):
            given = config, buckets, {STEP_LINEAR: run[STEP_LINEAR]}
            met(law, made, compass_run.refuse_other_buckets, *given)
            given = store, Kind.STEP_LINEAR_LAW, args.step_linear, run[STEP_LINEAR]
            made = functools.partial(refit, *given, made)
            met(law, made, compass_run.idle_group_s, run[STEP_LINEAR], config)
        if rungs := uncovered_rungs(run[STEP_LINEAR], config):
            whose = (
                " in the law or its draft law" if "draft" in run[STEP_LINEAR] else ""
            )
            refusal = (
                f"no decode vector{whose} for rung{'s' * (len(rungs) > 1)} "
                f"{', '.join(map(str, rungs))}, which this configuration "
                "schedules; the law refuses a decode step at each"
            )
            lacks.append((law, COVERAGE, refusal, made_by[STEP_LINEAR]))
    if "host" in run and met(
        host, made_by["host"], compass_run.pick_fitted, run, "host", config
    ):
        given = run["host"], config, machine_platform(compass_run._machine(run))
        met(host, made_by["host"], compass_run.refuse_unfitted_host, *given)
        given = config, buckets, {"host": run["host"]}
        met(host, made_by["host"], compass_run.refuse_other_buckets, *given)
        tok = load_tokenizer(engine.model, engine.trust_remote_code)
        met(host, made_by["host"], compass_run.tokenizer_term, run, tok, config)
        given = store, Kind.HOST_LAWS, args.host_laws, run["host"], made_by["host"]
        made = functools.partial(refit, *given)
        met(host, made, compass_run.dp_wake_s, run["host"], config)
    grid, made = NAMES[STEP_GRID], MADE_BY[STEP_GRID]
    checked = STEP_GRID in run and (
        met(grid, made, compass_run.refuse_context_parallel, STEP_GRID, config)
        and met(grid, made, step_grid.load, run[STEP_GRID], config, machine)
    )

    def made() -> str:
        """The readings command, built only once they lack: into the run's
        store, else, where an entry there holds their key, the new store."""
        into, key = args.store, memory.key_of(config, compass_run._machine(run))
        if holds(into, key):
            into = readings_store(Path(out).resolve(), compass_run.atom_digest())
        return measuring(into, key, real or atom_args, env)

    carried = runfile.carried(runfile.priced_by(args))
    given = run["store"], config, compass_run._machine(run), 0, carried
    read = met("memory readings", made, memory.load, *given)
    if read and (why := stale_page_bound(read, config)):
        lacks.append(("memory readings", "stale", why, made()))

    if getattr(args, OP_GRAPH):
        run[OP_GRAPH], key = True, runfile._price_list_key(atom_args, machine)
        listed, made = NAMES[PRICE_LIST], MADE_BY[PRICE_LIST]
        if store.directory_for(key).exists():
            run[PRICE_LIST] = key.values
            checked = met(listed, made, compass_run._price_list, run, config, machine)
        elif args.coverage:
            given = args.coverage, run, atom_args
            met(listed, made, drive_run.check, *given, state="missing")
        else:
            apart.append(
                f"price list: none at {key}, so the op graph prices every leaf by "
                f"its analytical law; made by {made}"
            )
    if record := args.acceptance_record:
        steps = Path(record) / STEPS
        drawn = list(steps.glob(compass_run.ACCEPTANCE_FILE.format("*")))
        ranks = runfile._dp_width(atom_args)
        check, given = drive_run.measured, (record, atom_args, ranks)
        if side:
            # A side reads the decode's record as it joins, over the decode's
            # ranks, which a prefill's check cannot see: every rank it holds.
            joined = {compass_run.ACCEPTANCE_RECORD: record}
            joined[compass_run.DP_WIDTHS["D"]] = len(drawn) if side == "P" else ranks
            check, given = drive_run.joined_atom_args, (joined, atom_args, side)
        made, state = MADE_BY["acceptance record"], None if drawn else "missing"
        met("acceptance record", made, check, *given, state=state)
    if args.coverage and checked:
        made, given = MADE_BY["coverage input"], (args.coverage, run, atom_args)
        if found := met("coverage input", made, drive_run.check, *given):
            apart.append(_coverage(found))
    if args.step_roofline or STEP_GRID in flags:
        apart += _unclassified(atom_args, machine, config)
    return lacks, apart


def refit(store, kind, tokens, held: dict, otherwise: str) -> str:
    """The command that fitted `held`, the run file's entry of the artifact
    `kind`, as the entry of `tokens` in `store` whose params it holds records
    it (a step linear law's adds its key's engine config), to rerun on its own
    records; `otherwise` for laws a law file holds."""
    for token in tokens:
        if not Path(token).is_file():
            entry = store.read(store.key_from_token(kind, token))
            if runfile._member(entry, "params").items() <= held.items():
                return entry.provenance.produced_by
    return otherwise


def measure_memory(store, atom_args, env=None, beside=None) -> str:
    """The command that measures the memory readings of a start under ATOM's
    arguments `atom_args` into `store`, run under the variables `env`, with
    the command `beside`, a list of words, run beside the engine when given."""
    beside = f" --beside {shlex.quote(shlex.join(beside))}" if beside else ""
    atom = shlex.join(atom_args)
    made = MADE_BY["memory readings"].format(store=store, beside=beside, atom=atom)
    return " ".join([*(f"{k}={shlex.quote(v)}" for k, v in (env or {}).items()), made])


def measuring(store, key, atom_args, env=None, beside=None) -> str:
    """`measure_memory`'s command for the readings at `key` into `store`, or,
    once an entry there holds their key, which the store refuses a second
    publish at, `MEASURED`."""
    if holds(store, key):
        return MEASURED.format(store)
    return measure_memory(store, atom_args, env, beside)


def readings_store(beside, digest: str) -> Path:
    """The new store readings are measured into where an entry holds their key
    in the store a run reads, as one an older tree measured still does:
    ``<beside>@<d>/store``, `d` the first 12 hex digits of this tree's ATOM
    digest `digest`, which no older tree's entry is in."""
    return Path(f"{beside}@{digest[:12]}") / "store"


def holds(store, key) -> bool:
    """Whether an entry is at `key` in `store`, valid or not."""
    return (ArtifactStore(store).directory_for(key) / ENTRY_FILE).is_file()


def stale_page_bound(read, config) -> str | None:
    """Why the memory readings `read` are stale for a start of `config`: it
    reads the PAGE bound (`_reads_page_bound`), and they state none; else
    None."""
    if PAGE_BOUND in read.values or not _reads_page_bound(config):
        return None
    return f"{read.source} states no {PAGE_BOUND}, which an fp4 V4.1 start reads"


def _reads_page_bound(config) -> bool:
    """Whether a start of `config` sizes by what `memory_allocated` answers on
    its device: DeepSeek-V4.1's builder under --index-cache-dtype fp4."""
    from atom.utils import get_hf_text_config
    from atom.utils.selector import Family, attn_family

    if getattr(config, "index_cache_dtype", None) != "fp4":
        return False
    return attn_family(get_hf_text_config(config.hf_config)) is Family.CSA2


def recorded_buckets(config, arch: str) -> tuple[int, ...]:
    """The prefill token-graph buckets a run of `config` on a device of `arch`
    records at capture (`state_prefill_buckets`): `ATOM_TOKEN_GRAPH_SIZES` up to
    `ModelRunner.warmup_max_tokens` where ATOM's attention builder for its model
    records token graphs; none if eager or under RapidServe, whose prefill is eager.
    Where the builder cannot be read (`_token_graphs`), a value error says why."""
    from atom.utils import envs, get_hf_text_config
    from atom.utils.selector import attn_family

    if config.enforce_eager or getattr(config, "enable_rapidserve", False):
        return ()
    dp = 1 if config.enable_dp_attention else config.parallel_config.data_parallel_size
    limit = config.max_num_batched_tokens // dp // config.prefill_context_parallel_size
    sizes = sorted({n for n in envs.ATOM_TOKEN_GRAPH_SIZES if 0 < n <= limit})
    family = attn_family(get_hf_text_config(config.hf_config))
    records = bool(sizes) and _token_graphs(family, arch)
    if isinstance(records, str):
        raise ValueError(records)  # noqa: TRY004 - why, not a wrong type
    if isinstance(records, tuple):  # the builder decides per deployment
        records = _deployment_records(records[1], config)
    return tuple(sizes) if records else ()


#: The builders whose `supports_token_graph` is a property of the deployment,
#: by `module.qualname`: MiniMax-M3's prefill token graphs (#2904) on
#: aiter's builder, Kimi-K3's (#2942) on its MLA/GDN one.
AITER_BUILDER = (
    "atom.model_ops.attentions.aiter_attention.AiterAttentionMetadataBuilder"
)


def _deployment_records(builder: str, config) -> bool:
    """Whether `builder`, whose `supports_token_graph` is a property, records
    prefill token graphs under `config`, by what that property reads. Neither
    records under DP. Aiter's records for a MiniMax-M3 config with its sparse
    attention (the builder's `_has_sparse_attention`, set from the config
    alone) without SP or PCP. Any other such builder reads the model it builds
    (Kimi-K3's, its MLA layers' prefill split), which a check does not build:
    a value error says so."""
    from atom.config import _is_minimax_m3_config

    if config.parallel_config.data_parallel_size != 1:
        return False
    if builder == AITER_BUILDER:
        text = getattr(config.hf_config, "text_config", config.hf_config)
        sparse = bool(getattr(text, "sparse_attention_config", None))
        return (
            sparse
            and _is_minimax_m3_config(config.hf_config)
            and config.sequence_parallel_size == 1
            and config.prefill_context_parallel_size == 1
        )
    raise ValueError(
        f"{builder} decides from the model it builds whether a prefill records "
        "token graphs, so the prefill token-graph buckets this run records "
        "cannot be worked out before it builds"
    )


@functools.cache
def _token_graphs(family, arch: str) -> bool | str | tuple[str, str]:
    """Whether ATOM's attention builder for `family` records token graphs
    (`_builder_records`: a tuple where the deployment decides), in a
    process declaring a device of `arch`: its module imports aiter, which needs one.
    Compass's own defect there raises as a runtime error (`check._resolving`).
    Anything else it raises, the child dying, or the child outliving
    `PROBE_SECONDS`, which ends it, gives why the buckets cannot be worked out,
    cached as an answer is, so a child that hangs is waited for once."""
    from concurrent.futures.process import BrokenProcessPool, ProcessPoolExecutor

    from compass.engines.atom.advice.check import _resolving

    of, spawn = "attention builder", multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn) as child:
        try:
            read = child.submit(_resolving, _builder_records, family, arch, of)
            records, raised, said = read.result(PROBE_SECONDS)
        except BrokenProcessPool as died:
            raised, said = "refused", f"the child reading ATOM's {of} died: {died}"
        except TimeoutError:
            for process in list(child._processes.values()):  # 3.14: kill_workers
                process.kill()
            raised = "refused"
            said = f"the child reading ATOM's {of} outlived {PROBE_SECONDS} s"
    if raised == "defect":
        raise RuntimeError(f"Compass's own code raised reading ATOM's {of}:\n{said}")
    if raised:
        why = "the prefill token-graph buckets this run records cannot be worked out"
        return f"{why}: {said}"
    return records


def _builder_records(family, arch: str) -> bool | tuple[str, str]:
    """The builder's `supports_token_graph` where its class states it, else
    ``("per deployment", "<module>.<qualname>")`` of the class that defines it
    a property, which reads the deployment (`_deployment_records`): Qwen3.5's
    GDN builder takes aiter's."""
    import inspect

    from atom.utils.selector import get_attn_backend
    from compass.engines.atom.capture import driverless

    with tempfile.TemporaryDirectory(prefix="compass-check-") as tmpdir:
        driverless.install(tmpdir, arch)
        builder = get_attn_backend(family).get_builder_cls()
        stated = inspect.getattr_static(builder, "supports_token_graph")
        if isinstance(stated, property):
            owner = next(
                c for c in builder.__mro__ if "supports_token_graph" in vars(c)
            )
            return "per deployment", f"{owner.__module__}.{owner.__qualname__}"
        return bool(stated)


def _state(refused) -> str:
    """``missing`` when nothing resolves for an input, else ``stale``, with each
    artifact axis that moved."""
    if isinstance(refused, SpecRefusal) or getattr(refused, "rule", None) is (
        Rule.RESOLUTION
    ):
        return "missing"
    axes = AXIS.findall(str(refused))
    return f"stale ({', '.join(axes)})" if axes else "stale"


def uncovered_rungs(law: dict, config) -> list:
    """Each decode rung `config` schedules (`scheduled_rungs`, of its capture
    ladder, `schedulable_ladder`, and the scheduler's bound) that the step
    linear `law` has no vector for, or its draft law, whose decode vectors
    price a decode's draft unless it states a `forward` vector. A step outside
    a vector's hull is priced, not refused, so no context counts. Under a mono
    plan a vector is the one of the route a step at the rung takes
    (`step_linear.rung_key`).

    A prefill-decode producer (`_producer`) schedules none: its requests leave
    after their prefill, and the one decode-phase step it takes, the dummy a
    DP group runs with every rank idle, is priced by the law's idle term
    where it holds no vector (`cost.idle_group_dummy`), which
    `run.idle_group_s` holds the law to."""
    if _producer(config):
        return []
    rungs = scheduled_rungs(_ladder(config), schedulable_bound(config))
    draft = law.get("draft")
    laws = [law] + ([draft] if draft and "forward" not in draft else [])
    return [
        r
        for r in rungs
        if any(
            rung_key(each, r, part) not in each.get("decode", {})
            for part, each in enumerate(laws)
        )
    ]


def _producer(config) -> bool:
    """Whether `config` is a prefill-decode producer: every prefill-decode
    transport it runs (`KVConnectorFactory.leaf_connectors`, a `multi`
    expanded, offload tiers left out) states ``kv_role`` ``kv_producer``, as
    the recipe's prefill's Mooncake ``kv_producer`` beside its
    ``mooncake_store`` offload does. A consumer, ``kv_both``, a transport
    stating no role, or none at all decodes."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    leaves = KVConnectorFactory.leaf_connectors(config) or ()
    roles = {
        (getattr(sub, "kv_transfer_config", None) or {}).get("kv_role")
        for name, sub in leaves
        if not KVConnectorFactory.is_offload_backend(name)
    }
    return roles == {"kv_producer"}


def _ladder(config) -> list[int]:
    """The capture sizes the scheduler can produce (`schedulable_ladder`); none
    on an eager runner, which captures none."""
    return [] if config.enforce_eager else schedulable_ladder(config)


def calibrate_inputs(atom_args, config, env=None) -> dict:
    """What a `calibrate.sh` command takes of the server, or a side pair's of
    the P/D side, that ATOM's arguments `atom_args` start under its variables
    `env`, resolved
    as `config`, under this process's environment: its ``model``; its
    ``server`` arguments (`_server_args`); ``env``, `env` and, as set, the
    variables a law's key reads (`keyed_env`, `RCCL`, `COLLECTIVES`); ``gpus``, those
    its arguments run (`runfile.gpus`); ``rungs``, a first-turn
    record of each decode rung it schedules (`step_linear_plan.records`); and
    ``untraced``, why `compass record --trace` refuses it, else None. Where
    `calibrate.sh` cannot take its arguments, or no law it fits prices the
    server's decode, ``refused`` alone says why: a server above one pipeline
    stage that decodes, unlike a producer (`_producer`), whose stages' decode
    steps every fit cuts (`step_labels.PIPELINED`); one above one prefill
    context-parallel rank, whose law is left to the designed calibration
    (`DESIGNED`)."""
    from compass.engines.atom.drive.record import refuse_trace
    from compass.engines.atom.run.step_grid import COLLECTIVES, RCCL, keyed_env

    try:
        server = _server_args(atom_args)
    except ValueError as refused:
        return {"refused": str(refused)}
    if (stages := config.pipeline_parallel_size) > 1 and not _producer(config):
        return {
            "refused": f"it decodes on {stages} pipeline stages, and the fit cuts "
            "each stage's decode steps, whose window holds the stream hold of the "
            "stage's last send and its wait for the stage before, which no label "
            "parts from its own work"
        }
    engine = runfile._engine_args(atom_args)
    if designed := _designed(engine):
        return {"refused": designed}
    try:
        refuse_trace(atom_args)
        untraced = None
    except ValueError as refused:
        untraced = str(refused)
    bound, width = schedulable_bound(config), runfile._dp_width(atom_args)
    # Each of `RCCL`, since one the key leaves out can hide RCCL's file's, which the
    # recording reads again; `keyed_env` of no width states none of `COLLECTIVES`.
    names = "NCCL_CONF_FILE", *RCCL, *keyed_env()
    own = {
        k: v for k, v in os.environ.items() if k in names or k.startswith(COLLECTIVES)
    }
    return {
        "model": str(Path(engine.model).resolve()),
        "server": server,
        "env": dict(sorted(((env or {}) | own).items())),
        "gpus": runfile.gpus(atom_args),
        "rungs": records(_ladder(config), bound, width, False),
        "untraced": untraced,
    }


def _designed(engine) -> str | None:
    """Why the step linear law of a server on ATOM's parsed arguments `engine`
    is left to the designed calibration (`DESIGNED`): it splits each prefill
    over more than one prefill context-parallel rank; else None."""
    if (pcp := engine.prefill_context_parallel_size) > 1:
        return (
            f"it splits each prefill over {pcp} prefill context-parallel ranks, "
            f"whose step linear law is left to the designed calibration: {DESIGNED}"
        )
    return None


def calibration(out, atom_args, config, store=None, env=None) -> str:
    """The `calibrate.sh` command that records and fits a step linear law for
    `config`, ATOM's arguments `atom_args` resolved under the server's
    variables `env`, into `out`, publishing into `store` when given, else into
    its own, then its expected time: the records `step_linear_plan.records`
    plans, the trace runs only where `compass record --trace` takes one; on as
    many GPUs as ATOM's ranks use; under `env` and, as set, the variables a
    law's key reads (`keyed_env`, `RCCL`, `COLLECTIVES`), and each of `CLIENT_ENV`
    it sets, then a line naming each it does not, which `calibrate.sh` refuses to
    run without. Where `calibrate.sh` cannot take ATOM's arguments, or no law it
    fits prices `config`'s decode (`calibrate_inputs`), why."""
    held = calibrate_inputs(atom_args, config, env)
    if "refused" in held:
        return f"no calibrate.sh command: {held['refused']}"
    env = {
        "MODEL": held["model"],
        "GPU": _cards(0, held["gpus"]),
        "SERVER_ARGS": " ".join(held["server"]),
    }
    traced = held["untraced"] is None
    untraced = (
        ""
        if traced
        else f"\n  no trace run, which compass record refuses: {held['untraced']}; "
        "so the law's prefill stays unfitted"
    )
    planned = held["rungs"] + (list(TRACE_RUNS) if traced else [])
    words = [str(Path(out).resolve()), *planned]
    return _command(CALIBRATE, words, held["env"], env, CLIENT_ENV, store, untraced)


def pair_calibration(
    out, config, sides: dict, router, node: int, store=None, entry=None
) -> str:
    """The `PAIR_CALIBRATE` command that records a P/D side pair by its
    calibration config `config`, a config's name in `PAIR` or an absolute
    path, and fits both sides' laws, into `out`, publishing into `store` when
    given, else into its own, its router on the arguments `router`, then its
    expected time, as `calibration`'s; `sides` holds each side's
    `calibrate_inputs`. Both sides take cards of one node, which holds `node`:
    the prefill side the first, the decode side the next. The variables both
    sides run under alike are the command's, and each side's others its
    ``PREFILL_ENV`` or ``DECODE_ENV``; ``STORE_ENTRY`` is `entry`, the
    Mooncake Store's run-file entry, when given; each other of `PAIR_ENV` is
    stated or named as `CLIENT_ENV` is. A ValueError says why no command
    serves: `calibrate_inputs` refusing a side, which the other side is
    recorded with and fitted beside; sides serving two models, or taking more
    cards than one node holds, as a deployment across two nodes does; no
    `config`, or one that names another architecture than the model's
    ``config.json`` does."""
    for side, held in sides.items():
        if "refused" in held:
            raise ValueError(
                "it records both sides together and fits both sides' laws from "
                f"those records, and the {side} side: {held['refused']}"
            )
    prefill, decode = sides["prefill"], sides["decode"]
    if prefill["model"] != decode["model"]:
        raise ValueError(
            "it takes one MODEL, and the prefill side "
            f"serves {prefill['model']} and the decode side {decode['model']}"
        )
    if (cards := prefill["gpus"] + decode["gpus"]) > node:
        raise ValueError(
            f"it records both sides on one node, and they take {cards} cards, "
            f"where a node holds {node}; a deployment across two nodes is not one "
            "command"
        )
    if config is None:
        raise ValueError(
            "the space names no calibration_config, the config of a side pair's "
            f"calibration, a name in {PAIR} or an absolute path"
        )
    path = Path(config) if Path(config).is_absolute() else PAIR / f"{config}.json"
    model = Path(prefill["model"]) / "config.json"
    try:
        stated = json.loads(path.read_text()).get("architecture")
        served = json.loads(model.read_text()).get("architectures") or []
    except (OSError, ValueError, AttributeError) as unread:
        raise ValueError(
            f"the architecture {path} calibrates and the ones {model} names "
            f"cannot be read: {unread}"
        ) from unread
    if stated not in served:
        raise ValueError(
            f"{path} calibrates architecture {stated}, and {model} names "
            f"{', '.join(served) or 'none'}"
        )
    both = {k: v for k, v in prefill["env"].items() if decode["env"].get(k) == v}
    env, first, own = {"MODEL": prefill["model"]}, 0, {}
    for side in SIDES.values():
        held = sides[side]
        env[f"{side.upper()}_GPU"] = _cards(first, held["gpus"])
        first += held["gpus"]
        own[side] = [f"{k}={v}" for k, v in held["env"].items() if k not in both]
        if spaced := [word for word in own[side] if len(word.split()) != 1]:
            raise ValueError(
                f"deploy.sh splits {side.upper()}_ENV on whitespace, and "
                f"{', '.join(spaced)} holds whitespace"
            )
    for side in SIDES.values():
        env[f"{side.upper()}_ARGS"] = " ".join(sides[side]["server"])
    env |= {f"{s.upper()}_ENV": " ".join(words) for s, words in own.items() if words}
    env["ROUTER_ARGS"] = " ".join(router)
    if entry:
        env["STORE_ENTRY"] = str(entry)
    words = [str(Path(out).resolve()), str(path)]
    return _command(PAIR_CALIBRATE, words, both, env, PAIR_ENV, store, "")


def _cards(first: int, count: int) -> str:
    """`count` cards from card `first`, as `--gpu` takes them."""
    return ",".join(map(str, range(first, first + count)))


def _command(script, words, keyed: dict, env: dict, required, store, untraced) -> str:
    """`script` on the arguments `words`, under the keyed variables `keyed`,
    then each of `required` this process sets, then `env` and `store` as
    ``STORE`` when given; a line naming each of `required` still unset,
    `untraced`, and its expected time."""
    # The scripts refuse an empty value as they refuse an unset one.
    env = keyed | {k: os.environ[k] for k in required if os.environ.get(k)} | env
    if store is not None:
        env["STORE"] = str(store)
    unset = [k for k in required if not env.get(k)]
    unheld = (
        f"\n  before it runs, set {' and '.join(unset)}, which {script.name} "
        "requires and this environment does not set"
        if unset
        else ""
    )
    words = [
        *(f"{k}={shlex.quote(v)}" for k, v in env.items()),
        *map(shlex.quote, [str(script), *words]),
    ]
    return (
        " ".join(words)
        + unheld
        + untraced
        + "\n  expected time: unknown, as no earlier calibration's status is read for it"
    )


def _server_args(atom_args) -> list[str]:
    """ATOM's arguments `atom_args` less `--model`, which `calibrate.sh` takes
    apart, as its `SERVER_ARGS` takes them: split on whitespace, and its own
    default in place of none."""
    server, given = [], iter(atom_args)
    for arg in given:
        if arg == "--model":
            next(given, None)
        elif not arg.startswith("--model="):
            server.append(arg)
    if not server:
        raise ValueError(
            "it serves --max-model-len 262144 when SERVER_ARGS states nothing, and "
            "ATOM's arguments state nothing but --model"
        )
    if spaced := [arg for arg in server if len(arg.split()) != 1]:
        raise ValueError(
            "it splits SERVER_ARGS on whitespace, so it cannot pass ATOM's "
            f"argument{'s' * (len(spaced) > 1)} {', '.join(map(repr, spaced))}"
        )
    return server


def _coverage(report: dict) -> str:
    """The coverage check's `report`: its counts, and its gaps as JSON."""
    gaps = {k: v for k, v in report.items() if k not in ("inputs", "steps", "share")}
    return (
        f"coverage of {', '.join(report['inputs'])}: {gaps.pop('covered')} of "
        f"{report['steps']} steps covered; made by {MADE_BY['coverage']}\n"
        + json.dumps(gaps, indent=1)
    )


def _unclassified(atom_args, machine, config) -> list[str]:
    """The line naming each module the step roofline leaves unclassified on the
    model ATOM's arguments build on the meta device of `machine`'s arch, each
    pipeline stage's, which refuses every step it is asked for; else that of each
    reason it refuses their least prefill or decode for, whole or as `config`, theirs
    resolved, splits it in two overlapped batches, a P/D side's own. Above
    one stage, a module is named with the stage it sits in. Each build declares a
    device process-wide, so it runs in a process of its own."""
    from atom.utils import envs
    from compass.cost.node import _child
    from compass.cost.resolver import CostRefused
    from compass.cost.shape import BatchView, RequestShape
    from compass.cost.work import UNCLASSIFIED
    from compass.engines.atom.run.modules import walked
    from compass.pricing.roofline.step_roofline import StepRooflineBackend

    engine, side = runfile._engine_args(atom_args), runfile.pd_side(atom_args)
    n = 1 + (engine.num_speculative_tokens if engine.method else 0)  # a verify's
    # A data-parallel group's MoE is refused without these; one rank ignores them.
    gathers = {"moe_routed_rows": 1, "draft_moe_routed_rows": 1, "draft_group_bs": 1}
    asked = functools.partial(BatchView, produces_output=True, **gathers)
    prefill, decode = RequestShape(1, 1, False), RequestShape(n, n + 1, True)
    steps = {"P": [asked((prefill,))], "D": [asked((decode,))]}
    if config.enable_tbo:
        total = max(2, envs.ATOM_TBO_PREFILL_MIN_TOKENS)
        most = min(config.max_model_len, config.long_prefill_token_threshold or total)
        if total <= min(config.max_num_batched_tokens, most * config.max_num_seqs):
            cut = [min(most, total - at) for at in range(0, total, most)]
            rows = tuple(RequestShape(t, t, False) for t in cut)
            halves = (total // 2,), (total - total // 2,)
            steps["P"].append(asked(rows, micro_batch_tokens=halves))
    if config.enable_tbo_decode and schedulable_bound(config) > 2:
        steps["D"].append(asked((decode,) * 4, micro_batch_tokens=((2 * n,), (2 * n,))))
    names, reasons, stages = [], {}, engine.pipeline_parallel_size
    for stage in range(stages):
        on = f" on pipeline stage {stage}" if stages > 1 else ""
        modules = _child(walked, atom_args, machine.value("device.arch"), stage)
        names += [m.name + on for m in modules if m.kind == UNCLASSIFIED]
        backend = StepRooflineBackend(machine, modules, rectangular=True)
        for step in steps[side] if side else steps["P"] + steps["D"]:
            try:
                backend.price(step)
            except CostRefused as refused:
                reasons |= dict.fromkeys(r.reason for r in refused.declined)
    if names:
        return [
            "the step roofline refuses each step it is asked for, leaving these "
            "modules unclassified: " + ", ".join(names)
        ]
    said = "the step roofline refuses steps it is asked for: "
    return [said + "; ".join(reasons)] if reasons else []
