# SPDX-License-Identifier: MIT
"""The run file a simulated run hands ATOM, built from its command's flags.

`add_arguments` adds the flags `trace steps` and `run` share, and `build`
resolves them, store keys included, into the run file's mapping; the command
then sets ``out_dir`` and ``clock_endpoint`` and hands it to the server.

- The backend, exactly one, each flag named by its `run` run-file key:
  ``--step-stub FILE``, the stated `Coefficients`; ``--step-linear KEY``, a
  `step_linear_law` entry's params with its key's ``engine_config``, the entry
  loaded through `ArtifactStore.load` under `law_readings`;
  ``--step-grid KEY``, the store's root and a `step_grid_bundle` entry's key;
  ``--op-graph``, ``true``, and as ``price_list`` the fields of the
  `price_list` key this run's model, parallel layout, platform and ATOM
  source name, when ``--store`` holds one there; a prefill-decode run whose
  sides run two layouts lists each side's ``--store`` holds, each process
  installing its own layout's. Or none of them and
  ``--step-roofline`` alone: the step roofline prices every step, its
  ``backend`` stated (`named_backend`).
  A KEY is the token `Key.token` prints, resolved under ``--store``, or the
  fit's ``--out`` directory, or the copy there, which states it, read as the
  flag is parsed (`_copy_token`); for
  ``--step-linear`` and ``--host-laws`` a law file `step_linear_fit` writes
  may stand in: its law less ``host``, ``host_fit`` and ``memory_readings``,
  or its ``host``, each at the keys it states, and its ``backend`` stated as a
  stub's is. The ``memory_readings`` the law files named carry go into the run
  file as `memory.CARRIED` (`carried`), which a run reads where ``--store``
  holds none.
  ``backend`` holds the backend's ``digest`` and, for a store entry, its
  ``provenance``, with its report's as ``inputs``; a stub's, and an op graph's
  with no price list, is None, its digest over what the run file states.
- ``--host-laws KEY``, a `host_laws` entry's params, as ``host``, and its
  ``hops``, each at the run-file key of its name, ``router_s`` only in a
  prefill-decode run's; without it the run charges no host time and each hop
  its floor (`topology.HOP_FLOOR_S`). The entry's ``ingress`` term, the encoding
  ingress in front of the deployment (`compass.pricing.step.ingress`), goes to the run
  file's ``ingress``, a prefill-decode run's from its prefill side's entry,
  refused where it was fitted behind another form of prompt ids than this
  run's ingress sends (``ATOM_FRONT_IDS_B64``, `ingress.refuse_other_ids`).
- ``--step-linear`` and ``--host-laws`` repeat, one entry per engine config:
  the key then holds a list, each process installing its own config's entry,
  and where their hops differ, the hops are those of the entry fitted under the
  config ATOM's arguments resolve, as `drive.run.check` resolves one,
  and ``backend``'s digest is over every law's in any order, their provenance
  ``entries``, as it is over two price lists'; so is the ``ingress`` term.
- ``--lmcache-offload FILE``, the ``lmcache_offload`` entry
  `step_linear_fit`'s offload form writes, at that key; ``--lmcache FILE``,
  the ``lmcache`` entry of a deployment offloading to an lmcache server, as
  `compass advice` writes it, at that key; and ``--mooncake-store FILE``, a
  shared Mooncake Store's ``mooncake_store`` entry, at that key.
- ``--device``, ``--ptl``, ``--stack`` and ``--network``, the platform
  flags, whose spec `spec` composes, as ``machine``, with
  ``aiter_by_side`` where the run's sides read their laws at two aiter
  builds (`aiter_by_side`); ``--store``'s root as
  ``store``; ``--on-refusal``;
  ``--step-roofline``; ``--padding none``, which prices a replayed graph's
  real rows; ``--local-grants``, on unless ``--no-local-grants``, which gives
  grants their ceilings; ``--wide-local-grants``, on with local grants unless
  ``--no-wide-local-grants``, which widens them; ``--stream-bypass``, off
  unless given, which takes a decode stream's events but its last past LP
  ``router``; ``--decode-lead``, off unless given, which declares the decode
  lead's delays and promises (`topology.DECODE_LEAD`); ``--store-paired``, on
  with the decode lead and ``--mooncake-store`` unless ``--no-store-paired``,
  which declares the Store's calls answered in pairs
  (`compass.core.runfile.STORE_PAIRED`); ``--decode-idle-floor``, on unless
  ``--no-decode-idle-floor``, which has a decode DP group state a send floor
  at a step every rank of it idles
  (`compass.core.runfile.DECODE_IDLE_FLOOR`); ``--ids-by-ref``, which
  hands a prefill-decode run's prompt ids from prefill to decode by
  reference, on unless ``--no-ids-by-ref`` where `prefill_decode` is told
  every instance runs on this host, else off unless given, refused under a
  chunked transfer (`run.spec`); ``--select-serve``, on unless
  ``--no-select-serve``, which serves the authority's connections on one
  selector thread; ``--rare-full-gc``, off unless given, which raises every
  simulated process's generation-2 collection threshold (`run.rare_full_gc`);
  ``--host-additive``, off unless given, which charges each forward its host
  segments plus its device time (`run.HOST_ADDITIVE`).
- ``--host-skip SEG[,SEG...]``, each of `runner.overrides.SEGMENTS`: every
  host entry skips them beside any it skips already (its ``skip``,
  `run.HOST_SKIP`), as does a pipeline stage's part holding a ``skip`` of its
  own, so they cost 0 s on every instance and stage, both sides of a
  prefill-decode run alike. Refused without
  ``--host-laws``: with no host time to skip, it would take no effect.
- ``--device-time-factor prefill=F,decode=G``, either key alone, each factor
  above 0 and not 1 (`device_time_factor.checked`), as
  `device_time_factor.KEY`: each forward's device seconds times its kind's
  factor, a prefill-decode side's on that side, a what-if.
- ``--kv-blocks-factor F``, every engine's, or ``prefill=F,decode=G``, either
  key alone, each P/D side's, as `run.KV_BLOCKS_FACTOR`, refused as
  `run.kv_blocks_factor` refuses it, a side's on a single server among them
  (`build`): each engine's KV pool, the block count ATOM's budget arithmetic
  gives, times its factor, a side not named keeping its own, a what-if.
- Not flags: `FIXED`, and ``data_parallel_size``, read from ATOM's arguments,
  as is `compass.core.runfile.SERVED_MODEL_NAME`, written only where they give
  ``--served-model-name``. A host entry stating the model name its recording
  sent (`compass.core.runfile.RECORDED_MODEL_NAME`) apart from the one this
  run's client sends, that or the model's path, gets a one-line notice on
  stderr: its per-byte terms price each request's name.
  The server serves client runs until it is stopped.

`prefill_decode` builds the one run file of a prefill and a decode instance,
and `deployment` that of a `scripts/compass/deploy.sh run` deployment, which
the script hands its clock authority and every instance, its bundle's export
records and its bundle's check compares (`drive.bundle`).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from compass.core.runfile import (
    DECODE_IDLE_FLOOR,
    IDS_BY_REF,
    LOCAL_GRANTS,
    RARE_FULL_GC,
    RECORDED_MODEL_NAME,
    SELECT_SERVE,
    SERVED_MODEL_NAME,
    STORE_PAIRED,
    WIDE_LOCAL_GRANTS,
)
from compass.cost import device_time_factor
from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    GateState,
    Key,
    Kind,
    keyed_platform,
    machine_platform,
    member_name,
)
from compass.cost.json_file import copy_token, read_json
from compass.cost.records import _file_digest, source_root
from compass.cost.spec.fit_device import compose
from compass.cost.spec.layers import stack_of
from compass.engines.atom import run, topology
from compass.engines.atom.drive import shard_headers
from compass.engines.atom.run import memory
from compass.engines.atom.run.step_grid import readings
from compass.pricing.step.fit.publish import RANK

#: Each backend flag's store kind; the step stub's coefficients are a file.
KINDS = {run.STEP_LINEAR: Kind.STEP_LINEAR_LAW, run.STEP_GRID: Kind.STEP_GRID_BUNDLE}
#: A simulated-time bound past any run's.
FIXED = {"bound_s": 1e7}
#: A law file's members that are not its step law: its host laws, their fit
#: report and the memory readings it carries.
NOT_STEP_LAW = ("host", "host_fit", memory.LAW_MEMBER)
#: A host entry's fields a side's run file holds one of, from the entry its
#: instances pick (`_picked`).
PICKED = ("hops", run.INGRESS)
#: What a flag naming a fitted entry takes, and what ``--step-linear`` and
#: ``--host-laws`` take beside it.
FIT_OUT = "a fit's --out directory, the copy in it, or its token"
LAW_FILE = ", or a law file"


def add_arguments(parser) -> None:
    """Add the run file's flags to `parser`."""
    # None of them names the step roofline alone, which `named_backend` checks.
    backend = parser.add_mutually_exclusive_group()
    for key in (run.STEP_STUB, *KINDS):
        flag, given = "--" + key.replace("_", "-"), {}
        if key in KINDS:
            given = {"type": _copy_token(KINDS[key], flag), "help": FIT_OUT}
        if key == run.STEP_LINEAR:
            given |= {"action": "append", "help": FIT_OUT + LAW_FILE}
        backend.add_argument(flag, dest=key, metavar="FILE", **given)
    backend.add_argument("--op-graph", dest=run.OP_GRAPH, action="store_true")
    parser.add_argument(
        "--host-laws",
        metavar="FILE",
        action="append",
        type=_copy_token(Kind.HOST_LAWS, "--host-laws"),
        help=FIT_OUT + LAW_FILE,
    )
    parser.add_argument("--lmcache", metavar="FILE", help="the lmcache entry")
    for entry in ("lmcache_offload", "mooncake_store"):
        flag = "--" + entry.replace("_", "-")
        parser.add_argument(flag, metavar="FILE", help=f"the {entry} entry")
    parser.add_argument("--device", required=True, help="the datasheet, SKU or path")
    parser.add_argument("--ptl", required=True, choices=("enabled", "disabled"))
    parser.add_argument("--stack", help="the readings' stack and torch, of several")
    parser.add_argument("--network", help="a run across nodes' network file")
    parser.add_argument("--store", required=True, help="the artifact store's root")
    parser.add_argument("--on-refusal", choices=("mark", "abort"), default="mark")
    parser.add_argument("--step-roofline", action="store_true")
    parser.add_argument("--padding", choices=("none",))
    parser.add_argument(
        "--local-grants", action=argparse.BooleanOptionalAction, default=True
    )
    # Unset: wide grants follow --local-grants; ids go by reference where
    # `prefill_decode` finds every frontend on the authority's host.
    for flag in ("--wide-local-grants", "--ids-by-ref"):
        parser.add_argument(flag, action=argparse.BooleanOptionalAction)
    parser.add_argument("--stream-bypass", action="store_true")
    parser.add_argument("--decode-lead", action="store_true")
    # Unset: on with the decode lead and a Store entry.
    parser.add_argument("--store-paired", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--decode-idle-floor", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--select-serve", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--rare-full-gc", action="store_true")
    parser.add_argument("--host-additive", action="store_true")
    parser.add_argument(
        "--host-skip",
        metavar="SEG[,SEG...]",
        # Repeated, it gives every value: a bundle writes a list flag a value each.
        action="extend",
        type=_segments,
        help="host segments every host entry skips, a what-if",
    )
    parser.add_argument(
        "--device-time-factor",
        metavar="prefill=F,decode=G",
        type=_factor_flag,
        help="each forward's device seconds times its kind's factor, a what-if",
    )
    parser.add_argument(
        "--kv-blocks-factor",
        metavar="F|prefill=F,decode=G",
        type=_kv_factor_flag,
        help="each engine's KV pool, or each P/D side's, times its factor, a what-if",
    )


def spec(args, store: ArtifactStore, across: bool = False):
    """The machine spec `args`' platform flags compose (`fit.device.compose`), at
    the stack and torch the entries the run prices with state, else at
    `--stack`; entries and `--stack` that state two refuse, naming each,
    unless they differ in their aiter build alone in a run its sides read so
    (`aiter_by_side`), whose platform is read at `--stack`. `--network` is for
    a run across nodes (`across`), which refuses without one."""
    if bool(args.network) != across:
        raise ValueError(
            "a run across nodes reads a network file and names none"
            if across
            else f"--network {args.network}: a run on one node reads no network"
        )
    stated = _stacks(args, store)
    if _by_side(args, stated):
        return compose(args.device, store, args.ptl, args.stack, args.network)
    stacks = stated | ({"--stack": args.stack} if args.stack else {})
    if len(set(stacks.values())) > 1:
        each = "; ".join(f"{name}: {stack}" for name, stack in stacks.items())
        raise ValueError(
            f"the entries the run prices with state {len(set(stacks.values()))} "
            f"stacks, and one run reads one platform: {each}"
        )
    stack = next(iter(stacks.values()), None)
    return compose(args.device, store, args.ptl, stack, args.network)


def apart_by_aiter_alone(stacks) -> bool:
    """Whether the stacks `stacks` (as `stack_of` writes them, ``rocm X /
    aiter Y / rccl Z / torch T``) are alike once their aiter part is left out.
    Their platform readings can still differ: a readings entry's FP4 GEMM rate
    is the best of hipBLASLt, Triton and aiter's (`device_probe.probe`). A run
    priced by step linear laws alone reads no field an aiter build sets: from
    the platform it reads only the card's memory capacity and its links, whose
    probes run no aiter kernel, and no compute rate, bandwidth curve or kernel
    floor, while each side's step law carries the kernels it ran."""
    rest = {
        " / ".join(p for p in s.split(" / ") if not p.startswith("aiter "))
        for s in stacks
    }
    return len(rest) == 1


def aiter_by_side(args, store) -> bool:
    """Whether the run `args` names reads each side's laws at its own aiter
    build (`run.AITER_BY_SIDE`), its platform at `--stack`: a prefill and a
    decode that ran two aiter builds, as DeepSeek-V4.1-Flash's c512 PD recipe
    mounts one aiter overlay on each."""
    return _by_side(args, _stacks(args, store))


def _by_side(args, stated: dict) -> bool:
    """`aiter_by_side` of the stacks `stated` (`_stacks`): the run is priced by
    step linear laws, whose own stack each engine reads its laws at, with no
    step roofline, which reads the card's compute rates; `--stack` is named,
    and it and the entries state stacks apart by aiter alone.

    A stopgap until #4515, under which each side reads the platform at its own
    stack: it holds only while a step linear run reads no field a readings
    entry sets on the card (`apart_by_aiter_alone`)."""
    stacks = {*stated.values(), args.stack}
    priced = getattr(args, run.STEP_LINEAR, None) and not args.step_roofline
    return (
        bool(args.stack and priced) and len(stacks) > 1 and apart_by_aiter_alone(stacks)
    )


def at_own_aiter(machine, values: dict):
    """`machine` pinned to the aiter build an entry keyed by `values` states,
    where its stack is apart from `machine`'s by aiter alone, else `machine`:
    `spec` admits entries on two stacks only so (`aiter_by_side`)."""
    stack = values.get("software_stack")
    here = machine_platform(machine)["software_stack"]
    if not stack or stack == here or not apart_by_aiter_alone({stack, here}):
        return machine
    return run.with_aiter(machine, run.aiter_of(stack))


def _stacks(args, store) -> dict:
    """The stack and torch, as `--stack` names them, of each store entry and
    law file the backend and `--host-laws` name that states them, by token; a
    token that names no entry states none, and `resolve` refuses it."""
    stated = {}
    for name, kind in (*KINDS.items(), ("host_laws", Kind.HOST_LAWS)):
        tokens = getattr(args, name) or []
        for token in [tokens] if isinstance(tokens, str) else tokens:
            if (law := _law_file(token)) is None:
                try:
                    fields = store.key_from_token(kind, token).values
                except ArtifactRefusal:
                    continue
            elif kind is Kind.HOST_LAWS:
                fields = law.get("host", {}).get("key", {})
            else:
                fields = law.get("platform", {})
            if {"software_stack", "torch"} <= fields.keys():
                stated[token] = stack_of(fields)
    return stated


def named_backend(args) -> str:
    """The run-file key of the backend `args`, parsed with `add_arguments`,
    name: its backend flag's, else `run.STEP_ROOFLINE` for ``--step-roofline``
    alone; with neither it refuses, naming all five."""
    flags = (run.STEP_STUB, *KINDS, run.OP_GRAPH)
    named = [k for k in flags if getattr(args, k)]
    if named:
        return named[0]
    if args.step_roofline:
        return run.STEP_ROOFLINE
    each = ", ".join("--" + k.replace("_", "-") for k in flags)
    raise ValueError(
        f"a run prices its steps from one of {each}, or from --step-roofline "
        "alone, and these flags name none"
    )


def build(args, atom_args, across: bool = False) -> dict:
    """The run file of `args`, parsed with `add_arguments`, for a server
    started with ATOM's arguments `atom_args`, across nodes when `across`. A
    model lacking a shard's header, which ATOM's config reads, refuses
    (`shard_headers.refuse`), as does a side's KV blocks factor: a single
    server has no side."""
    return _built(args, atom_args, across)[0]


def _built(
    args, atom_args, across: bool, instances=None, sides=None
) -> tuple[dict, dict]:
    """`build`'s run file, its hops and ingress those of the host entry its
    `instances` pick (`_picked`), and that entry, {} without host laws; under
    ``--op-graph`` the price lists of `sides`, each P/D side's ATOM arguments,
    by default `atom_args` alone (`_price_lists`); its KV blocks factor a
    side's only where the run has `sides`."""
    if args.host_skip and not args.host_laws:
        raise ValueError(
            f"--host-skip {','.join(args.host_skip)}: a run without --host-laws "
            "charges no host time, so skipping a segment would take no effect"
        )
    engine = _engine_args(atom_args)
    shard_headers.refuse(engine.model)
    named = named_backend(args)
    store = ArtifactStore(Path(args.store).resolve())
    picked = {}
    out = {
        **FIXED,
        "client_runs": None,
        "data_parallel_size": _dp_width(atom_args),
        "machine": spec(args, store, across).echo(),
        "store": str(store.root),
        "on_refusal": args.on_refusal,
        "step_roofline": args.step_roofline,
        LOCAL_GRANTS: args.local_grants,
        WIDE_LOCAL_GRANTS: (
            args.local_grants
            if args.wide_local_grants is None
            else args.wide_local_grants
        ),
        STORE_PAIRED: (
            args.decode_lead and bool(args.mooncake_store)
            if args.store_paired is None
            else args.store_paired
        ),
        DECODE_IDLE_FLOOR: args.decode_idle_floor,
        IDS_BY_REF: args.ids_by_ref is True,
        SELECT_SERVE: args.select_serve,
        RARE_FULL_GC: args.rare_full_gc,
    }
    if args.stream_bypass:  # part of the configuration, so written only when on
        out[topology.STREAM_BYPASS] = True
    if args.decode_lead:  # so is this
        out[topology.DECODE_LEAD] = True
    if args.host_additive:  # and this
        out[run.HOST_ADDITIVE] = True
    if engine.served_model_name:  # and this
        out[SERVED_MODEL_NAME] = engine.served_model_name
    if aiter_by_side(args, store):  # and this
        out[run.AITER_BY_SIDE] = True
    if args.device_time_factor:  # and this
        factors = _side_factors(args.device_time_factor)
        out[run.DEVICE_TIME_FACTOR] = device_time_factor.checked(factors)
    if args.kv_blocks_factor:  # and this
        out[run.KV_BLOCKS_FACTOR] = _kv_factors(args.kv_blocks_factor, bool(sides))
    # Read back as the runner reads it, so a spec it would refuse refuses
    # before a server starts.
    machine = run._machine(out)
    if named == run.STEP_ROOFLINE:
        out["backend"] = _stated({run.STEP_ROOFLINE: True})
    elif stub := getattr(args, run.STEP_STUB):
        out[run.STEP_STUB] = json.loads(Path(stub).read_text())
        out["backend"] = _stated(out[run.STEP_STUB])
    elif getattr(args, run.OP_GRAPH):
        out[run.OP_GRAPH] = True
        out |= _price_lists(store, sides or [atom_args], machine)
    else:
        name = named
        tokens = getattr(args, name)
        tokens = [tokens] if isinstance(tokens, str) else tokens
        resolved = [resolve(store, name, t, machine, atom_args) for t in tokens]
        laws = [law for law, _ in resolved]
        out[name] = laws if len(laws) > 1 else laws[0]
        out["backend"] = _over_all([backend for _, backend in resolved])
    if args.host_laws:
        hosts = [
            resolve(store, "host", k, machine, atom_args)[0] for k in args.host_laws
        ]
        out["host"] = hosts if len(hosts) > 1 else hosts[0]
        _recorded_apart(hosts, engine.served_model_name or engine.model)
        if args.host_skip:
            # A stage's part holding its own skip too, which replaces its entry's;
            # one holding none inherits the entry's (`stage_part`).
            held = [p for h in hosts for p in h.get("stages") or () if "skip" in p]
            for part in (*hosts, *held):
                part["skip"] = sorted({*part.get("skip", ()), *args.host_skip})
        picked = _picked(hosts, atom_args, machine.value("device.arch"), instances)
        # A run file's router_s makes it prefill-decode: `prefill_decode` writes it.
        out |= {k: v for k, v in picked.get("hops", {}).items() if k != "router_s"}
        if run.INGRESS in picked:
            from compass.pricing.step.ingress import refuse_other_ids

            refuse_other_ids(picked[run.INGRESS], f"the host laws' {run.INGRESS}")
            out[run.INGRESS] = picked[run.INGRESS]
    if held := carried(priced_by(args)):
        out[memory.CARRIED] = held
    if args.padding:
        out["padding"] = args.padding
    for name in ("lmcache", "lmcache_offload", "mooncake_store"):
        if entry := getattr(args, name, None):
            out[name] = json.loads(Path(entry).read_text())
    # A pipeline above one stage: its width, which each stage's LP names.
    if (pp := engine.pipeline_parallel_size) > 1:
        out["pipeline_parallel_size"] = pp
    return out, picked


def _recorded_apart(hosts: list, sent: str) -> None:
    """One line on stderr where a host entry of `hosts` states the model name
    its recording's client runs sent apart from `sent`, the one this run's
    client sends: their per-byte terms then price another name's bytes. It
    refuses nothing."""
    recorded = {h[RECORDED_MODEL_NAME] for h in hosts if RECORDED_MODEL_NAME in h}
    if apart := sorted(recorded - {sent}):
        print(
            f"notice: the host laws' recording named the model "
            f"{' and '.join(apart)}; this run's client names it {sent}, whose "
            "bytes their per-byte terms price apart (--served-model-name sets it)",
            file=sys.stderr,
        )


def priced_by(args) -> list[str]:
    """The ``--step-linear`` and ``--host-laws`` values of `args`."""
    return [*(getattr(args, run.STEP_LINEAR, None) or ()), *(args.host_laws or ())]


def carried(named) -> list:
    """The memory readings the law files among `named`, values of
    ``--step-linear`` and ``--host-laws``, carry, as the run file holds them
    (`memory.CARRIED`); a token names no law file."""
    laws = {t: law for t in named if (law := _law_file(t)) is not None}
    return [c for t, law in laws.items() if (c := memory.carried_by(law, t))]


def resolve(store, name: str, token: str, machine, atom_args) -> tuple:
    """The run file's `name` value for `token`, with its ``backend``, as
    `build` takes each: a step linear law from a law file, else the params of
    the entry `token` names, loaded under `law_readings`, with its key's
    engine config; a bundle's key; host laws as `_host` reads them, which have
    no backend."""
    if name == "host":
        return _host(store, token), None
    if name == run.STEP_LINEAR and (law := _law_file(token)) is not None:
        law = {k: v for k, v in law.items() if k not in NOT_STEP_LAW}
        return law, _stated(law)
    key = store.key_from_token(KINDS[name], token)
    if name == run.STEP_GRID:
        return {"store": str(store.root), **key.values}, _backend(store.read(key))
    conditions = law_readings(key, at_own_aiter(machine, key.values), atom_args)
    entry = store.load(key, conditions=conditions, gates=GateState.of())
    engine_config = json.loads(key.values["engine_config"])
    law = {**_member(entry, "params"), "engine_config": engine_config}
    return law, _backend(entry)


def prefill_decode(
    args, prefill_args, decode_args, kv_link, instances=None, one_host=False
) -> dict:
    """The run file `build` builds from `args` for one prefill and one decode
    instance, started with ATOM's arguments `prefill_args` and `decode_args`:
    each side's DP width read from its own, the prefill side's pipeline width
    above one as `topology.PREFILL_PP`, the router's per-request forward
    cost the prefill side's host entry's ``router_s`` hop, None for the floor
    where it states none, and the KV transfers priced on the spec's
    `kv_link`, ``intra_node`` for two instances on one node whose KV moves
    over the GPUs' own links and ``inter_node`` across two, or on one node
    whose KV crosses the network (`deploy.sh --kv-over-network`: Mooncake's
    RDMA through the NICs, or TCP), which alone reads ``--network``. Its hops are
    the prefill side's host entry's, its ``decode_hops`` the decode side's,
    each side's config resolved from its arguments as deploy.sh starts its
    instance, with its KV role on the simulated connector
    (`drive.run.side_args`), under the variables each of its instances
    starts in: `instances`' ``prefill`` and ``decode``, as `_picked` takes
    them, each by default one instance in this process's environment.
    Under ``--op-graph`` it names each side's price list the store holds
    (`_price_lists`). Either side's model lacking a shard's header refuses
    (`build`), as do sides that give two ``--served-model-name``s, or one
    and none. With ``args.acceptance_record``, a decode record, it names the
    record as ``compass run`` does, refusing what either instance would refuse
    as it joins (`drive.run.joined_atom_args`). Without ``--ids-by-ref`` or
    ``--no-ids-by-ref``, ids go by reference when `one_host`: every instance
    starts on this host, whose tmpfs holds the authority's ids directory
    (`run.ids_dir`), as `deploy.sh` starts them without ``--on``."""
    from compass.engines.atom.drive.run import SIMULATED, joined_atom_args, side_args

    instances = instances or {}
    prefill_args = side_args("prefill", prefill_args, SIMULATED)
    decode_args = side_args("decode", decode_args, SIMULATED)
    shard_headers.refuse(_engine_args(decode_args).model)
    names = [_engine_args(a).served_model_name for a in (prefill_args, decode_args)]
    if names[0] != names[1]:
        each = [f"--served-model-name {n}" if n else "none" for n in names]
        raise ValueError(
            f"the prefill instance gives {each[0]} and the decode instance "
            f"{each[1]}: the client names one model, and ATOM answers 400 to a "
            "request naming another, so both sides give one name or neither does"
        )
    across = kv_link == "inter_node"
    sides = [prefill_args, decode_args]
    out, picked = _built(args, prefill_args, across, instances.get("prefill"), sides)
    if args.ids_by_ref is None:
        out[IDS_BY_REF] = one_host
    del out["data_parallel_size"]
    # A pipelined prefill's width; the decode side runs one stage.
    if (pp := out.pop("pipeline_parallel_size", 1)) > 1:
        out[run.PREFILL_PP] = pp
    out[run.DP_WIDTHS["P"]] = _dp_width(prefill_args)
    out[run.DP_WIDTHS["D"]] = _dp_width(decode_args)
    if (stages := _engine_args(prefill_args).pipeline_parallel_size) > 1:
        out[run.PREFILL_PP] = stages
    if hosts := run.entries(out, "host"):
        arch = run._machine(out).value("device.arch")
        decoding = _picked(hosts, decode_args, arch, instances.get("decode"))
        out[topology.DECODE_HOPS] = decoding.get("hops", {})
    if record := getattr(args, "acceptance_record", None):
        out[run.ACCEPTANCE_RECORD] = str(Path(record).resolve())
        for side, atom_args in (("D", decode_args), ("P", prefill_args)):
            joined_atom_args(out, atom_args, side)
    return out | {
        "router_s": picked.get("hops", {}).get("router_s"),
        "kv_link": kv_link,
    }


def deployment_parser() -> argparse.ArgumentParser:
    """`deploy.sh run`'s parser of its run flags: the run file's, and
    ``--acceptance-record``, a decode record."""
    parser = argparse.ArgumentParser(prog="deploy.sh run")
    add_arguments(parser)
    parser.add_argument("--acceptance-record", metavar="RECORD")
    return parser


def deployment(
    args, prefill_args, decode_args, kv_link, instances, router, one_host=False
) -> dict:
    """The run file of a `deploy.sh run` deployment: `prefill_decode`'s, its
    sides' `instances` each a list of ``(name, env)`` (`_picked`), every
    instance on this host when `one_host`, with each side's count of
    instances above one as ``prefill_instances`` or ``decode_instances``,
    and ``router_in_s`` where the router, given the arguments `router`, runs
    as LP ``router``: with ``--dp-aware``, or choosing among a side's
    instances. It is ``ipc_s``'s hop where the run file states ``router_s``,
    else half the floor (`topology.HOP_FLOOR_S`): ``router_s`` is then the floor,
    as ``ipc_s`` is with no host laws, and a hop into LP ``router`` must lie
    below it, the router's whole hop still the floor."""
    out = prefill_decode(args, prefill_args, decode_args, kv_link, instances, one_host)
    counts = [len(instances[side]) for side in ("prefill", "decode")]
    for side, count in zip(("prefill_instances", "decode_instances"), counts):
        if count > 1:
            out[side] = count
    if "--dp-aware" in router or max(counts) > 1:
        stated = out["router_s"] is not None
        hop_in = topology.hop(out, "ipc_s") if stated else topology.HOP_FLOOR_S / 2
        out.setdefault("router_in_s", hop_in)
    return out


#: ATOM's switch for a prefill's early answer, on unless set off.
EARLY_HANDOFF_ENV = "ATOM_PD_EARLY_HANDOFF"


def answers_early(instances, chunked: bool) -> bool:
    """Whether a `deployment`'s prefill answers the router early, as ATOM
    decides it: `EARLY_HANDOFF_ENV` on in each prefill instance's variables,
    read as `atom.utils.envs` reads a flag, on unless 0, false, no, off or
    empty, and no chunked transfer (`chunked`), whose producer offers no early
    handoff (api_server.py ``kv_transfer_info_body``). Prefill instances that
    differ refuse by name."""
    said = set()
    for _, env in instances["prefill"]:
        raw = env().get(EARLY_HANDOFF_ENV, "1").strip().lower()
        said.add(bool(raw) and raw not in ("0", "false", "no", "off"))
    if len(said) > 1:
        raise ValueError(
            f"the prefill instances differ in {EARLY_HANDOFF_ENV}: every one "
            "answers early or none does"
        )
    return said == {True} and not chunked


def law_readings(key: Key, machine, atom_args):
    """The readings a run on `machine` from this ATOM source, serving the model
    ATOM's arguments `atom_args` name, loads the `step_linear_law` at `key`
    under: its engine config as `key` states it, the one the runner then holds
    the resolved config to."""
    return readings(
        machine_platform(machine),
        atom_src=run.atom_source(),
        model=_model_digest(_engine_args(atom_args).model),
        engine_config=key.values["engine_config"],
    )


def _model_digest(model: str) -> str:
    """`records._file_digest` of the config.json of the model `model` names, found
    or fetched as ATOM's loader finds it, so a hub id with no local copy reads
    the one its server will load; one it cannot find or fetch refuses."""
    from transformers.utils import cached_file

    try:
        why = cached_file(model, "config.json") is None and "there is none"
    except OSError as error:
        why = error
    if why:
        raise ValueError(
            f"--model {model}: its config.json is neither local nor fetchable: {why}"
        )
    return _file_digest(model, "config.json")


def _picked(hosts: list, atom_args, arch: str, instances=None) -> dict:
    """The entry of `hosts` fitted under the config ATOM's arguments
    `atom_args` resolve on a device of `arch` under the variables each of a
    side's `instances` starts in, picked as the runner picks its own
    (`run.pick_fitted`): each instance a ``(name, env)``, `env()` giving its
    variables, by default one in this process's environment. Two whose picks
    state their ``hops`` or ``ingress`` apart refuse, naming both and the
    field, since the run file holds one of each a side. The first entry where
    every entry states them alike, with no config resolved and no `env`
    called."""
    host = hosts[0]
    if all(h.get(k) == host.get(k) for h in hosts for k in PICKED):
        return host
    from compass.engines.atom.drive.run import _config

    picks, first = {}, None
    for name, env in instances or [(None, None)]:
        variables = env() if env else dict(os.environ)
        # Instances alike in their variables pick alike: resolved once.
        at = tuple(sorted(variables.items()))
        if at not in picks:
            picked = {"host": hosts}
            with patch.dict(os.environ, variables, clear=True):
                run.pick_fitted(picked, "host", _config(atom_args, arch))
            picks[at] = picked["host"]
        first = first or (name, picks[at])
        for field in PICKED:
            if picks[at].get(field) != first[1].get(field):
                raise ValueError(
                    f"{first[0]} and {name} pick host entries whose {field} "
                    f"differ, each under its own variables: the run file holds "
                    f"one {field} a side"
                )
    return first[1]


def _dp_width(atom_args) -> int:
    """The DP ranks ATOM's arguments run: under DP-attention every TP rank is
    one, as `run.frontend` counts."""
    engine = _engine_args(atom_args)
    ranks = engine.tensor_parallel_size if engine.enable_dp_attention else 1
    return engine.data_parallel_size * ranks


def gpus(atom_args) -> int:
    """The GPUs ATOM's arguments run: TP x DP x PP x PCP, a rank on each.
    Under DP attention each TP rank is a DP rank on the same GPU."""
    engine = _engine_args(atom_args)
    return (
        engine.tensor_parallel_size
        * engine.data_parallel_size
        * engine.pipeline_parallel_size
        * engine.prefill_context_parallel_size
    )


def _stated(value) -> dict:
    """The ``backend`` of a backend the run file states whole as `value`."""
    stated = json.dumps(value, sort_keys=True).encode()
    return {
        "digest": "sha256:" + hashlib.sha256(stated).hexdigest(),
        "provenance": None,
    }


def _backend(entry) -> dict:
    """The ``backend`` of the store entry `entry`: its digest and provenance,
    with its report's provenance as ``inputs``."""
    reported = member_name("report", RANK, "json") in entry.members
    inputs = _member(entry, "report").get("provenance") if reported else None
    provenance = {**entry.provenance.as_json(), "inputs": inputs}
    return {"digest": entry.digest, "provenance": provenance}


def _over_all(backends: list) -> dict:
    """The ``backend`` of a run file naming the entries whose own ``backend``s
    are `backends`: one's as it is; of several, a digest over every one's in any
    order, with their provenance as ``entries`` and their reports' ``inputs``."""
    if len(backends) == 1:
        return backends[0]
    digests = " ".join(sorted(b["digest"] for b in backends)).encode()
    return {
        "digest": "sha256:" + hashlib.sha256(digests).hexdigest(),
        "provenance": {
            "entries": [b["provenance"] for b in backends],
            "inputs": [
                i for b in backends for i in (b["provenance"] or {}).get("inputs") or ()
            ],
        },
    }


def _price_lists(store, sides: list, machine) -> dict:
    """The ``price_list`` and ``backend`` of an op graph run whose sides start
    with ATOM's arguments `sides`, on `machine`: at one layout, the fields of
    its `price_list` key where `store` holds one; at two, a prefill-decode
    run's, a list of each side's `store` holds, so each process installs its
    own layout's and a side whose list `store` lacks none (`run._price_list`).
    ``backend`` is the named entries' (`_over_all`), or the op graph's stated
    when it names none."""
    layouts = list(dict.fromkeys(_price_list_key(side, machine) for side in sides))
    held = [k for k in layouts if store.directory_for(k).exists()]
    if not held:
        return {"backend": _stated({run.OP_GRAPH: True})}
    listed = [k.values for k in held]
    return {
        run.PRICE_LIST: listed if len(layouts) > 1 else listed[0],
        "backend": _over_all([_backend(store.read(k)) for k in held]),
    }


def _price_list_key(atom_args, machine) -> Key:
    """The `price_list` key of the model and parallel layout ATOM's arguments
    serve, as `CoreManager` lays it out under DP attention, each TP rank a DP
    rank of TP 1, on `machine`, from this ATOM source."""
    engine = _engine_args(atom_args)
    return Key.of(
        Kind.PRICE_LIST,
        model=_model_digest(engine.model),
        dp=_dp_width(atom_args),
        pp=engine.pipeline_parallel_size,
        pcp=engine.prefill_context_parallel_size,
        tp=1 if engine.enable_dp_attention else engine.tensor_parallel_size,
        enable_expert_parallel=engine.enable_expert_parallel,
        enable_dp_attention=engine.enable_dp_attention,
        decode_context_parallel_size=engine.decode_context_parallel_size,
        **keyed_platform(Kind.PRICE_LIST, machine_platform(machine)),
        source_root=source_root(run.atom_digest()),
    )


def _member(entry, stem: str):
    """`entry`'s `stem` member, as `fit` publishes one, read as JSON."""
    return json.loads(entry.read_member(stem, RANK, "json"))


def _copy_token(kind: Kind, flag: str):
    """The argparse type of `flag`, which names a `kind` entry: the token the
    copy of one states, given a fit's ``--out`` or the copy there
    (`json_file.copy_token`), so every reader of the flag resolves the store
    entry as for the token; a token or a law file as given."""

    def token(value: str) -> str:
        try:
            copied = copy_token(value, kind, flag)
        except ValueError as refused:
            raise argparse.ArgumentTypeError(str(refused)) from refused
        return value if copied is None else copied

    return token


def _segments(value: str) -> list[str]:
    """The argparse type of ``--host-skip``: the comma-separated host segments
    `value` names, each refused unless one of `runner.overrides.SEGMENTS`."""
    from compass.engines.atom.runner.overrides import SEGMENTS

    named = value.split(",")
    if outside := [s for s in named if s not in SEGMENTS]:
        raise argparse.ArgumentTypeError(
            f"{', '.join(map(repr, outside))}: no host segment; a run skips any "
            f"of {', '.join(SEGMENTS)}"
        )
    return named


def _side_factors(value: str) -> dict[str, float]:
    """``prefill=F,decode=G``, either key alone, as each key with its factor;
    refused, naming why, for a part that is no ``key=number`` or a key named
    twice."""
    factors = {}
    for part in value.split(","):
        key, _, number = part.partition("=")
        try:
            factor = float(number)
        except ValueError:
            raise ValueError(f"{part!r} is no key=factor") from None
        if key in factors:
            raise ValueError(f"{key} is named twice")
        factors[key] = factor
    return factors


def _factor_flag(value: str) -> str:
    """The argparse type of ``--device-time-factor``: `value`, refused as
    `_side_factors` and `device_time_factor.checked` refuse it. The run file
    holds its factors (`build`); the flag keeps its text, which a bundle's run
    flags give back to its replay."""
    try:
        device_time_factor.checked(_side_factors(value))
    except ValueError as refused:
        raise argparse.ArgumentTypeError(str(refused)) from refused
    return value


def _kv_factors(value: str, sides: bool) -> float | dict[str, float]:
    """``F``, or ``prefill=F,decode=G`` as `_side_factors` reads it, as the run
    file holds it, refused as `run.kv_blocks_factor` refuses it in a run with
    P/D `sides`, or with none."""
    if "=" in value:
        return run.kv_blocks_factor(_side_factors(value), sides)
    try:
        factor = float(value)
    except ValueError:
        raise ValueError(f"{value!r} is no factor") from None
    return run.kv_blocks_factor(factor, sides)


def _kv_factor_flag(value: str) -> str:
    """The argparse type of ``--kv-blocks-factor``: `value`, refused as
    `_kv_factors` refuses it; a side's on a single server is refused where
    the run file is built (`build`). The flag keeps its text, as
    ``--device-time-factor`` does."""
    try:
        _kv_factors(value, True)
    except ValueError as refused:
        raise argparse.ArgumentTypeError(str(refused)) from refused
    return value


def _law_file(value: str) -> dict | None:
    """The law file `value` names, read as `read_json` reads it; None when it
    names no file, as a token does not."""
    path = Path(value)
    return read_json(path) if path.is_file() else None


def _host(store, value: str) -> dict:
    """The run file's ``host`` entry `--host-laws value` names: a law file's
    ``host``, else the params of the `host_laws` entry its token names."""
    if (law := _law_file(value)) is None:
        key = store.key_from_token(Kind.HOST_LAWS, value)
        return _member(store.read(key), "params")
    if "host" not in law:
        raise ValueError(
            f"--host-laws {value} states no host laws; a law file fitted on "
            "records with host labels holds them as host"
        )
    return law["host"]


def _engine_args(atom_args, parser_class=None):
    """ATOM's arguments as its own parser reads them, or as `parser_class`, a
    subclass of it, does."""
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    parser = (parser_class or FlexibleArgumentParser)(add_help=False)
    EngineArgs.add_cli_args(parser)
    return parser.parse_known_args(atom_args)[0]


def pd_side(atom_args, refuse: bool = False) -> str | None:
    """``P`` or ``D`` for a prefill or a decode instance, else None; `refuse` raises."""
    transfer = _engine_args(atom_args).kv_transfer_config
    side = run._pd_side(SimpleNamespace(kv_transfer_config=json.loads(transfer)))
    if refuse and side is not None:
        raise ValueError(
            f"--kv-transfer-config {transfer} makes this a "
            f"{'prefill' if side == 'P' else 'decode'} instance, which shares a clock "
            "with its peer: start it with compass run --join, as deploy.sh does"
        )
    return side


def engine_only(atom_args) -> list[str]:
    """ATOM's arguments `atom_args` less the server's, which a build that
    parses ATOM's engine arguments alone refuses."""
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))
    left, kept = iter(parser.parse_known_args(atom_args)[1]), []
    drop = next(left, None)
    for arg in atom_args:
        if arg == drop:
            drop = next(left, None)
        else:
            kept.append(arg)
    return kept
