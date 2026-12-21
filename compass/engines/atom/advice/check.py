# SPDX-License-Identifier: MIT
"""The check `compass advice` makes before a search simulates: the reuse
check's verdicts (`drive.reuse`) on each point's laws and memory readings,
written into OUT as `REUSE`, and each candidate's one state, written as
`STATES`.

The head is taken once, at the commit SPACE freezes or the integration branch's
tip; a tree that is not the head gives every verdict ``refused``, requirement
1, with the reason. A candidate is looked up in each of `reuse.stores` in turn
and takes the first that holds every input of its points, whatever the verdicts
on them there: its platform readings compose with SPACE's machine, and no
verdict names requirement 1, so each point's readings, and each law that is not
a checked-in file, are at their key at the head's ATOM digest. With none, it
takes the first whose platform readings compose and that one of its laws is
read from, the store's own step linear law at the head's ATOM digest, whatever
the verdict on it, as a readings gap is measured into the store a law is read
from; else the shared store's. There, each instance of
each point is resolved as ATOM's server resolves its arguments, under its
variables, on the device arch of the machine spec that store's platform
readings compose with SPACE's machine; a 1P1D side as `deploy.sh run` starts
it, as `compass run --check` resolves one. The laws are judged at each point,
since an argument that varies with the concurrency moves their key. A refusal
of the composition, of an argument by ATOM's parser, of a configuration or of
the runner under a law is ``refused``, verbatim, naming no requirement; so is
any exception resolving a configuration, by its exception line, but one
Compass's own code raises other than as a refusal, a defect, which fails
`compass advice` with its traceback. A law
verdict ``calibrate``
names the command that makes the law as `compass run --check` prints it: on
one node the `calibrate.sh` command of its records into the candidate's
calibration directory under OUT's ``cal/`` (`calibrating`), its clients on
SPACE's traces, publishing into the store
the `INPUTS` of a calibration started there name, or its own when they name
none, as a resume must take the store it started with; before one starts, into
the shared store when the verdicts were judged there and it holds neither a
step linear law of the configuration at the head's ATOM digest nor readings at
their key, nor a stale entry at the readings key of a later candidate looked up
there, none of whose verdicts is refused, that names that calibration (below),
since it refuses a second publish at a key, else into the calibration's own.
Where an earlier candidate none of whose verdicts is refused
calibrates a law at the same key, by model, platform and engine config, a
candidate names that calibration in place of its own command, which the store
would refuse as a second law at the key, with the command measuring its
readings into the store that calibration publishes into, unless they are at
their key there; into the calibration's own store, only once it has started,
as a publish there before would leave its directory holding files, which
`calibrate.sh` refuses.
A calibration that has ended records nothing more, so the next goes into a new
directory; where it would take what the ended one took and each law it fitted,
on P/D each side's, is at that configuration's key at the head's ATOM digest
(`_refits`), it would refit those laws, and the verdict says so in place of a
command, as does a later candidate's at such a key, with the command measuring
its readings into the store that law was published into, unless they are at
their key there. Where the store such a calibration publishes into, once it has
started or ended, holds a stale entry at the later candidate's readings key,
which it refuses, the later candidate takes its own command, into its own
store, as one no calibration lends to: a run reads one store. A P/D point,
judged one instance a side, takes its side pair's one
`scripts/compass/pair/calibrate.sh` command (`lacking.pair_calibration`) by
SPACE's calibration config, with the Store's entry its candidate names,
fitting both sides: into the shared store where the candidate is looked up in
it and it holds nothing either side would publish, nor will an earlier
candidate's calibration publish there at either side's key; else into its own;
once one has started, into the store its `INPUTS` name. A later candidate both
of whose sides' laws an earlier candidate's calibration makes names that
calibration, with the command measuring a side's readings where their key is
not its lender side's and they are not at their key there. Where no command
serves, as when SPACE names no calibration config or the sides take more cards
than one node holds, each side sent to calibrate gets why, or, where the
command refuses that side's own arguments, that side's refusal, as on one
server, and the calibration lends no side.
A readings verdict ``measure`` names the `compass measure memory` command,
under the instance's variables, a 1P1D side's on the connector a real start of
it takes; an offloading instance's with the candidate's lmcache server beside
the engine, reached as a start of its point reaches its own, at the port of
the first of the candidate's points that runs alike. A point whose offloading
instance's variables cannot name that server is ``refused``, as its start
would be.
Where a verdict sends a point's readings to measure though an entry holds their
key in the store a candidate is looked up in, every point's command measures
its readings into a new store under OUT's ``cal/`` (`READINGS`), those at their
key in that store too, as a run reads one store; `reuse.stores` looks every
candidate up there.

Where SPACE names the step roofline the backend, no law is judged and no
calibration named: each instance takes, in place of its law verdicts, the step
roofline's (`ROOFLINE`), ``refused`` with the line `compass run --check` prints
where the model its arguments build holds a module the roofline leaves
unclassified, else ``classified``; its readings are judged as under a law, from
the store alone; and each start runs with ``--step-roofline`` alone.

`states` gives each candidate one state: ``refused``, with each refusal
verbatim, when any verdict is; else, when a law's verdict is ``calibrate``,
``calibrating`` while the `STATUS` file in the candidate's calibration
directory ends in a step's start or end, with each command as the
one that resumes it once no `calibrate.sh` runs, as after a kill that records
no failure; else ``missing a law``, with each command, which resumes a
calibration that stopped; either with the status file's last line and how many
steps it has seen end; else ``searchable``. A searchable candidate's point
whose readings a verdict sends to measure is ``missing readings``, with its
command. Each other point starts with no traffic, as the search will run it,
for what only a start shows, in the directory the check resolved its arguments
in: `compass run`, or `deploy.sh run` on xPyD with `ROUTER`'s router arguments,
each side's variables its instance's own, under its side pair's run switches
and its candidate's topology (`serving`); a point offloading to an
lmcache server with the run file's ``lmcache`` entry, its server at the point's
own port; a point of a candidate naming a Mooncake Store's entry or an
``lmcache_offload`` one with that file, every point the same.
A point answers once the start's ``server.json`` names it, and is
``searchable``; a start that leaves first, or does not answer in `START_S`,
refuses the candidate with the start's last line and each log's first raised
error. Points whose instances run alike start once. Nothing is calibrated or
measured. A budget space's starts run at once, as many as this process's
CPUs hold their ranks (`ranks`), each rank one CPU, a start wider than them
alone, each drawing its own ports; the states are those of a check starting
them one after another. SIGINT or SIGTERM stops every running start, and the
check exits naming the signal.

`layouts`, phase one of a budget space, judges each layout of each side
once, as one instance of its side, before any pair, written into OUT as
`LAYOUTS` with its lines (`layout_lines`): its arguments resolved as above,
many layouts a child, each group of one variables (`_resolving_many`), a
refusal verbatim; layouts ATOM resolves alike, by their readings key less
their variables (`_alike`), both with or both without the speculative words,
are one, the first generated, each other the same as it. Under step linear laws, each other is judged as an instance of a
point is; under the step roofline, its readings first, and the meta build's
classification only where they are at their key, so no layout lacking
readings is built. A layout is ``searchable`` when nothing refuses it and
its readings are at their key; else ``lacking readings`` or ``lacking a
law``, with what makes it, or ``refused``. The configs and the roofline's
verdicts it took serve the pairs' check (`check`'s `seen`).

A pd point, whose counts `compass advice` sizes, is judged one instance a
side, as every P/D point is, and starts 1P1D under its candidate's size probe
(`serving`), its start's directory, which its ranks' size records are written
into, its state's ``start``. Under the step roofline, a model its side builds
that the roofline leaves unclassified refuses the candidate before any start
as ``<side> side <its arguments>: no step price: <the line>``; so do side pair
run switches pricing a placement, which a sized count has no topology for.
Each P/D point sizing plans takes the pd point's verdicts and state
(`sized`).
"""

import concurrent.futures
import contextlib
import functools
import hashlib
import itertools
import json
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path

from atom.utils import envs
from compass.cost import node
from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    Kind,
    keyed_platform,
    machine_platform,
)
from compass.cost.artifacts.store import ENTRY_FILE
from compass.cost.records import READY_FILE, _file_digest, source_root
from compass.cost.spec import SpecRefusal
from compass.cost.spec.fit_device import compose
from compass.cost.spec.layers import stack_of
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import lacking, reuse, runfile, serve
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.kv import fabric
from compass.engines.atom.kv.lmcache_server import DECLARED_LAWS
from compass.engines.atom.run import memory
from compass.engines.atom.run.step_grid import keyed
from compass.engines.atom.runner.overrides import SIZE_PROBE
from compass.engines.atom.topology import LOOKUP_THREAD

#: The verdicts, in OUT.
REUSE = "reuse.json"
#: What a refusal of an input raises, recorded as its verdict.
REFUSALS = (ArtifactRefusal, SpecRefusal, ValueError, OSError)
#: Compass's own code: anything else raised in it resolving a config is a defect.
OWN = Path(__file__).resolve().parents[3]
#: Each candidate's state, in OUT.
STATES = "states.json"
#: A budget space's layouts, each side's with its state, and its pairs', in OUT.
LAYOUTS = "layouts.json"
#: A layout's states, in the order its lines show them.
LAID_OUT = ("searchable", "lacking readings", "lacking a law", "refused", "the same as")
#: Where each candidate's calibration writes, and each point starts, in OUT.
CAL, STARTS = "cal", "starts"
#: Beside what, in `CAL`, readings meeting a stale entry at their key are
#: measured into a new store (`lacking.readings_store`); no candidate's name
#: holds the ``@`` its store's directory name does.
READINGS = "readings"
#: Why readings at their key in a candidate's store are measured into the new
#: store, with those of its points whose key holds a stale entry there.
MOVED = (
    "at their key in {}, which holds a stale entry at another of the "
    "candidate's readings keys, so they go into {} with the others: a run "
    "reads one store"
)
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
#: What stands for a borrower's readings command into the calibration's own
#: store until that calibration starts.
PENDING = (
    "its readings, into {}, once {}'s calibration in {} has started: compass "
    "advice then prints their command"
)
#: The file a calibration writes its inputs to, in its directory: a line
#: ``store <path>`` names the store it publishes into, when one was named; a
#: side pair's, a line ``STORE=<path>``.
INPUTS = "inputs"
#: A candidate's calibration directory after its first, in OUT's `CAL`, by
#: its count from 2: no candidate's name holds a ``+``.
AGAIN = "{}+{}"
#: The step linear law a calibration fits, in its directory, as `calibrate.sh`
#: writes it; a side pair's, each side's, as `scripts/compass/pair/fit.sh` does.
FITTED = Path("fit_steps", "step_linear_law.json")
PAIR_FITTED = "fit/{}/steps/out/step_linear_law.json"
#: What a side pair's calibration took, of its `INPUTS`, that a new one taking
#: the same would refit its laws on: its config, by its real path and sha256,
#: then these variables, ``MODEL`` and ``TRACES`` by their real paths.
PAIR_TAKEN = (
    "MODEL",
    "TRACES",
    "PREFILL_ARGS",
    "DECODE_ARGS",
    "PREFILL_ENV",
    "DECODE_ENV",
    "KV_EXTRA",
    "PREFILL_KV_EXTRA",
    "DECODE_KV_EXTRA",
    "ROUTER_ARGS",
)
#: What stands for the command of a candidate whose calibration has ended,
#: when one in a new directory would refit its law (`_refits`).
REFITS = (
    "no calibrate.sh command: the calibration in {} has ended on the inputs a "
    "new one would take, its law at this configuration's key at the head's ATOM "
    "digest, so a new one refits the law it published into {}"
)
#: What a start runs: a server on one node, a deployment on xPyD.
COMPASS, DEPLOY = (
    serve.TREE / "scripts" / "compass" / n for n in ("compass", "deploy.sh")
)
#: Seconds a start has to answer, and its stop to leave: deploy.sh's default
#: wait for each of its instances and its router.
START_S = 3 * 600
#: Set while a signal stops a budget space's starts (`_at_once`): each running
#: start stops, as a signal stops the whole process.
_stopping = threading.Event()
#: The router arguments of an xPyD start: ATOM's adapter, which asks the
#: prefill side for the KV transfer the decode side takes, where the router's
#: default is SGLang's; and none of the wall-clock failure detectors, which
#: `deploy.sh run` leaves its caller to switch off.
ROUTER = (
    "--backend",
    "atom",
    "--disable-health-check",
    "--disable-circuit-breaker",
    "--disable-retries",
)
#: The variable ATOM reads its KV offload connector's extra config from, which
#: names the lmcache server an offloading point reaches.
EXTRA = "ATOM_KV_OFFLOAD_EXTRA_CONFIG"
#: The variable that runs ATOM's lmcache lookup driver in a thread of its own,
#: which every process of a deployment checks against the run file.
LOOKUP_SWITCH = "OFFLOAD_MP_LOOKUP_THREAD"
#: Where a point's verdicts on the step roofline go, in place of law verdicts,
#: when SPACE names it the backend; and why one serves.
ROOFLINE = "roofline"
CLASSIFIED = "the step roofline classifies every module of the model it builds"
#: Each side's KV settings, which `deploy.sh` reads from its own environment
#: alone and merges into that side's instances' kv config, such as a prefill's
#: chunked transfer: the variable of each side.
KV_EXTRAS = {"prefill": "PREFILL_KV_EXTRA", "decode": "DECODE_KV_EXTRA"}
#: The run switches of a side pair's entry its client reads, which go into the
#: client's variables too.
CLIENT_SWITCHES = ("COMPASS_HARNESS_AIPERF_START",)


def check(expansion: dict, out: Path, seen: dict | None = None) -> dict:
    """`expansion`'s verdicts, written into `out`: the ``head``, the reason
    the tree is ``refused``, if it is, and per candidate the ``store`` it is
    looked up in and each point's ``law`` and ``readings`` verdicts per
    instance; judged again where a calibration not yet started would publish
    into a store holding a stale entry at a borrower's readings key, that
    calibration then publishing into its own. `seen` holds each instance's
    config and roofline verdict a phase one took (`layouts`)."""
    head, refused = _head(expansion)
    seen = {} if seen is None else seen
    judged, alone = _judging(expansion, out, head, refused, seen, set())
    if alone:
        # A calibration into its own store meets no entry there: once is enough.
        judged, _ = _judging(expansion, out, head, refused, seen, alone)
    written = {"head": head, "refused": refused, "candidates": judged}
    (out / REUSE).write_text(json.dumps(written, indent=1) + "\n")
    return written


def _head(expansion: dict) -> tuple:
    """The head the check takes and None, or None and the verdict refusing
    the tree, requirement 1."""
    try:
        head = reuse.head(expansion["commit"])
        reuse.refuse_another_tree(head)
    except ValueError as error:
        return None, _refused(error, 1)
    return head, None


def layouts(expansion: dict, out: Path) -> tuple[dict, dict]:
    """Phase one of the budget space `expansion`, written into `out` as
    `LAYOUTS`: the ``head``, the ``store``, the ``rule`` no layout is wider
    than a node by, as the expansion states it, and each side's layouts, each
    its name, ``mtp``,
    ``gpus``, words, ``state``, each reason ``why``, each command
    ``made_by`` and, the same as another, that one's ``same_as``; and each
    instance's config and roofline verdict, as `check` keeps them in `seen`."""
    head, refused = _head(expansion)
    machine, seen = expansion["machine"], {}
    stores = reuse.stores(expansion["store"], out)
    store = stores[-1]
    given = machine["device"], store, machine["ptl"]
    spec = refused or _or_refused(
        compose, *given, machine.get("stack"), machine.get("network")
    )
    listed = {
        "head": head,
        "store": str(store.root),
        "rule": expansion["rule"],
        "speculative": expansion["speculative"],
        "sides": {},
        "pairs": {},
    }
    roofline = expansion["backend"] == compass_run.STEP_ROOFLINE
    for side, held in expansion["layouts"].items():
        laid = [_laid(one) for one in held]
        if isinstance(spec, dict):
            for one in laid:
                one |= _state("refused", [spec])
        else:
            _laying(side, held, laid, stores, spec, head["atom"], seen, roofline)
            _named_commands(side, laid, store, head["atom"], out)
        listed["sides"][side] = laid
    (out / LAYOUTS).write_text(json.dumps(listed, indent=1) + "\n")
    return listed, seen


def _laid(one: dict) -> dict:
    """A layout's entry in `LAYOUTS`, before it is judged."""
    words = {k: one["instance"][k] for k in ("args", "env")}
    return {k: one[k] for k in ("name", "mtp", "gpus")} | words | {"same_as": None}


def _laying(side, held, laid, stores, spec, atom, seen, roofline) -> None:
    """Judge each of `held`, `side`'s layouts, into its entry in `laid`, on
    `spec` at the head's ATOM digest `atom`: each resolved once, in batches,
    into `seen`; those ATOM resolves alike one, with the speculative words
    alike; each first judged under step linear laws as `_judged` judges an
    instance, or under the `roofline`, its readings first; in the first of
    `stores` (`reuse.stores`) where nothing it reads is missing, else in the
    last, the space's."""
    arch = spec.value("device.arch")
    words, groups = {}, {}
    for k, one in enumerate(held):
        args, env = _side(side, one["instance"], drive_run.SIMULATED)
        if isinstance(args, dict):
            laid[k] |= _state("refused", [args])
            continue
        try:
            _parsed(args)
        except ValueError as error:
            laid[k] |= _state("refused", [_refused(error)])
            continue
        words[k] = args, env
        if (instance := (tuple(args), tuple(env.items()))) not in seen:
            groups.setdefault(tuple(env.items()), []).append((k, instance))
    for env, group in groups.items():
        with _env(dict(env)):
            given = [list(instance[0]) for _, instance in group]
            got = _resolving_many_here(given, arch)
        for (k, instance), resolved in zip(group, got):
            seen[instance] = resolved
    firsts = {}
    for k, (args, env) in words.items():
        config = seen[(tuple(args), tuple(env.items()))]
        if isinstance(config, dict):
            laid[k] |= _state("refused", [config])
            continue
        with _env(env):
            alike = _alike(config), held[k]["mtp"]
        if alike in firsts:
            first = laid[firsts[alike]]
            laid[k] |= _state("the same as") | {
                "same_as": [first["name"], first["mtp"]]
            }
            continue
        firsts[alike] = k
        one = held[k]["instance"]
        if roofline:
            laid[k] |= _laid_on_roofline(
                stores, config, spec, side, one, args, env, seen
            )
            continue
        made = None, None, None, None
        for store in stores:
            law, read = _judged(store, spec, atom, seen, made, False, side, one)
            if all(v["requirement"] != 1 for v in (law, read)):
                break
        laid[k] |= _laid_by_law(side, law, read)


def _laid_on_roofline(stores, config, spec, side, one, args, env, seen) -> dict:
    """A layout's state under the step roofline alone: its readings
    verdict, in the first of `stores` where they are not missing, else in
    the last; and only where they are at their key, the meta build's
    classification, walked once an instance and kept in `seen`."""
    with _env(env):
        for store in stores:
            read = _readings(store, config, spec, None, side, one, env)
            if read["requirement"] != 1:
                break
    if read["verdict"] != "reuse":
        return _layout_state([read], read)
    walked = (ROOFLINE, tuple(args), tuple(env.items()))
    if walked not in seen:
        with _env(env):
            seen[walked] = _or_refused(_classified, args, spec.value("device.arch"))
    return _layout_state([seen[walked]], read)


def _laid_by_law(side: str, law: dict, read: dict) -> dict:
    """A layout's state under step linear laws, from its law and readings
    verdicts as `_judged` gives them: a lacking law made by its side's fits
    after a record of the deployment, as each side of a P/D point is."""
    law = {k: v for k, v in law.items() if k not in ("side", "calibration")}
    if law["verdict"] == "calibrate":
        fits = lacking.FITS.values()
        law["made_by"] = [lacking.SIDE_LAW.format(fit=f, side=side) for f in fits]
    return _layout_state([law], read)


def _layout_state(verdicts: list, read: dict) -> dict:
    """A layout's state from its law or roofline `verdicts` and its readings
    verdict `read`, which keeps what names its command (`_measuring`)."""
    if refused := [v for v in [*verdicts, read] if v["verdict"] == "refused"]:
        return _state("refused", refused)
    if calibrate := [v for v in verdicts if v["verdict"] == "calibrate"]:
        return _state("lacking a law", calibrate) | {"readings": read}
    if read["verdict"] == "measure":
        return _state("lacking readings", [read]) | {"readings": read}
    return _state("searchable") | {"readings": read}


def _named_commands(side: str, laid: list, store, atom: str, out: Path) -> None:
    """Name the command of each of `laid`'s readings verdicts that sends them
    to measure, into `store`, the space's, as `_measuring` names a
    candidate's, each layout one instance alone; and drop the verdicts."""
    new = lacking.readings_store(out / CAL / READINGS, atom)
    for one in laid:
        if (read := one.pop("readings", None)) is None:
            continue
        held = {"store": str(store.root), "points": {0: {"readings": {side: read}}}}
        _measuring(held, new)
        made = held["points"][0]["readings"][side].get("made_by", [])
        one["made_by"] = list(dict.fromkeys(one["made_by"] + made))


def layout_lines(listed: dict) -> list[str]:
    """`layouts`' `listed` as lines: the rule once, then each side's
    layouts by state, each refusal's reason with the layouts it refuses, and
    each pair's state once phase two has added them."""
    out = [listed["rule"]]
    for side, laid in listed["sides"].items():
        named = {
            state: [one for one in laid if one["state"] == state] for state in LAID_OUT
        }
        counts = ", ".join(f"{len(v)} {state}" for state, v in named.items() if v)
        out.append(f"{side}, {len(laid)} layouts: {counts}")
        label = functools.partial(_label, listed["speculative"])
        if named["searchable"]:
            out.append("  searchable: " + ", ".join(map(label, named["searchable"])))
        for state in ("lacking readings", "lacking a law"):
            out += [
                f"  {state}: {label(one)}: {c}"
                for one in named[state]
                for c in one["made_by"]
            ]
        refusing = {}
        for one in named["refused"]:
            refusing.setdefault("; ".join(one["why"]), []).append(label(one))
        out += [
            f"  refused: {why}: {', '.join(held)}" for why, held in refusing.items()
        ]
        same = [
            f"{label(one)} as {label(dict(zip(('name', 'mtp'), one['same_as'])))}"
            for one in named["the same as"]
        ]
        if same:
            out.append("  the same as another: " + ", ".join(same))
    for name, state in listed["pairs"].items():
        why = f": {'; '.join(state['why'])}" if state["why"] else ""
        out.append(f"pair {name}: {state['state']}{why}")
    return out


def _label(speculative: bool, one: dict) -> str:
    """A layout's name, with whether it takes the speculative words where
    the recipe states some."""
    return one["name"] + ((" mtp" if one["mtp"] else " nomtp") if speculative else "")


def _alike(config) -> str:
    """`config`'s readings key less its platform and its variables
    (`memory.key_fields`), by which two layouts ATOM resolves alike are one."""
    fields = memory.key_fields(config)
    engine = json.loads(fields["engine_config"])
    engine.pop("env", None)
    return json.dumps(fields | {"engine_config": engine}, sort_keys=True)


def _judging(
    expansion: dict, out: Path, head, refused, seen: dict, alone: set
) -> tuple:
    """Each candidate's verdicts as `check` gives them, each instance's config
    and verdicts kept in `seen` (`_judged`), the calibration in each directory
    in `alone` publishing into its own store; and the directory of each
    calibration a borrower's readings meet a stale entry in the store of
    (`_borrowing`)."""
    judged, machine, calibrations, moving = {}, expansion["machine"], {}, set()
    roofline = expansion["backend"] == compass_run.STEP_ROOFLINE
    priced_by = ROOFLINE if roofline else "law"
    for candidate in expansion["candidates"]:
        points = [p for p in expansion["points"] if p["candidate"] == candidate["name"]]
        if refused:
            verdicts = {
                p["name"]: _point(p, lambda *_: (refused, refused), priced_by)
                for p in points
            }
            judged[candidate["name"]] = {"store": None, "points": verdicts}
            continue
        holding_law, reached = None, _reached(candidate, points)
        directory, ended = calibrating(out, candidate["name"])
        made = directory, expansion["workload"]["traces"]
        made += (None if directory in alone else expansion["store"], ended)
        for store in reuse.stores(expansion["store"], out):
            given = (machine["device"], store, machine["ptl"])
            given += (machine.get("stack"), machine.get("network"))
            spec = _or_refused(compose, *given)
            given = store, spec, head["atom"], seen, made, roofline
            judge = functools.partial(_judged, *given)
            verdicts = {p["name"]: _point(p, judge, priced_by) for p in reached}
            if isinstance(spec, dict):
                continue
            if all(v["requirement"] != 1 for v in _each(verdicts)):
                break
            laws = (v for point in verdicts.values() for v in point["law"].values())
            read = any(v.get("store") == str(store.root) for v in laws)
            if holding_law is None and read:
                holding_law = store, verdicts
        else:
            store, verdicts = holding_law or (store, verdicts)
        judged[candidate["name"]] = {"store": str(store.root), "points": verdicts}
        if candidate["deployment"] == "pd":
            _unpriced(verdicts, reached)
        held = reached, judged[candidate["name"]], calibrations, made, moving
        _borrowing(candidate, *held, expansion["calibration_config"])
        new = lacking.readings_store(out / CAL / READINGS, head["atom"])
        _measuring(judged[candidate["name"]], new)
    return judged, moving


def _unpriced(verdicts: dict, points: list) -> None:
    """Name, in each step roofline verdict refusing the model a side of a pd
    point of `points` builds, the side and its arguments: sizing reads that
    side's step prices, and the roofline gives none. A refusal of the instance
    itself, which its readings verdict holds alike, stays as it is."""
    for point in points:
        held = verdicts[point["name"]]
        for side, v in held.get(ROOFLINE, {}).items():
            if v["verdict"] == "refused" and v != held["readings"][side]:
                args = shlex.join(map(str, point["instances"][side]["args"]))
                why = f"{side} side {args}: no step price: {v['reason']}"
                held[ROOFLINE][side] = v | {"reason": why}


def lines(judged: dict) -> list[str]:
    """A candidate's `check` verdicts as lines: where it is looked up, and each
    distinct verdict per input and instance, naming its points where they
    differ."""
    out = [f"  looked up in {judged['store']}"]
    for what in ("law", ROOFLINE, "readings"):
        held = {}
        for point, verdicts in judged["points"].items():
            for side, v in verdicts.get(what, {}).items():
                held.setdefault((side, json.dumps(v)), []).append(point)
        for (side, v), points in held.items():
            v, every = json.loads(v), len(points) == len(judged["points"])
            at = "" if every else " at " + ", ".join(points)
            n = f", requirement {v['requirement']}" if v["requirement"] else ""
            out.append(f"  {what} {side}{at}: {v['verdict']}{n}: {v['reason']}")
    return out


def states(expansion: dict, judged: dict, out: Path) -> dict:
    """Each candidate's one state from its `check` verdicts `judged`, written
    into `out` as `STATES`: its ``state``, each distinct reason ``why`` and
    command ``made_by`` of the verdicts that decide it, and its ``points``,
    each with its own state, for a searchable candidate. A budget space's
    starts run at once (`_at_once`), any other's one after another."""
    found, searching = {}, []
    for candidate in expansion["candidates"]:
        held = judged["candidates"][candidate["name"]]
        laws = [v for point in held["points"].values() for v in point["law"].values()]
        if refused := [v for v in _each(held["points"]) if v["verdict"] == "refused"]:
            state = _state("refused", refused, points={})
        elif calibrate := [v for v in laws if v["verdict"] == "calibrate"]:
            directory, _ = calibrating(out, candidate["name"])
            state = _calibration(directory, calibrate)
        else:
            state = None  # Once its starts have run, below.
            searching.append(candidate)
        found[candidate["name"]] = state
    start = _start
    if "budget" in expansion:
        start = _at_once(expansion, judged, searching, out)
    for candidate in searching:
        held = judged["candidates"][candidate["name"]]
        found[candidate["name"]] = _searchable(expansion, candidate, held, out, start)
    (out / STATES).write_text(json.dumps(found, indent=1) + "\n")
    return found


def _at_once(expansion: dict, judged: dict, candidates: list, out: Path):
    """Run each start `_searchable` makes of `candidates`, whose `check`
    verdicts `judged` hold, at once while the running starts' ranks (`ranks`,
    each rank one CPU) sum within this process's CPUs, a start wider than
    them alone; each as `_start` starts it, every command made first, here,
    as `serving` sets this process's variables to read an instance's. What
    gives a start, by `_start`'s arguments, what it said. SIGINT or SIGTERM
    stops every running start, and the check exits naming the signal."""
    plans, said = [], {}

    def planned(machine, candidate, point, verdicts, store, at):
        try:
            command, env = serving(machine, candidate, point, verdicts, store, at)
        except ValueError as refused:
            said[at] = str(refused)
            return said[at]
        plans.append((command, env, at, ranks(point)))
        return None

    for candidate in candidates:
        held = judged["candidates"][candidate["name"]]
        _searchable(expansion, candidate, held, out, planned)
    cpus = len(os.sched_getaffinity(0))
    free, turn = [cpus], threading.Condition()

    def started(command, env, at, wide):
        with turn:
            turn.wait_for(lambda: free[0] >= wide or _stopping.is_set())
            if _stopping.is_set():
                return None
            free[0] -= wide
        try:
            return _started(command, env, at)
        finally:
            with turn:
                free[0] += wide
                turn.notify_all()

    try:
        with (
            node._stop_signals() as got,
            concurrent.futures.ThreadPoolExecutor(cpus) as pool,
        ):
            running = {
                at: pool.submit(started, command, env, at, min(n, cpus))
                for command, env, at, n in plans
            }
            while not all(f.done() for f in running.values()):
                if got:
                    with turn:
                        _stopping.set()
                        turn.notify_all()
                concurrent.futures.wait(running.values(), timeout=node.POLL_S)
    finally:
        _stopping.clear()
    if got:
        raise SystemExit(
            f"compass advice: stopped by signal {got[0]}; each running start "
            "stopped, and no state written"
        )
    said |= {at: f.result() for at, f in running.items()}
    return lambda *given: said[given[-1]]


def state_lines(state: dict) -> list[str]:
    """A candidate's `states` entry as lines: its state, then each reason and
    command, a calibrating one's as resuming it, then each point missing
    readings with its command."""
    searchable = [p for p, v in state["points"].items() if v["state"] == "searchable"]
    out = [f"  state: {state['state']}"]
    if state["points"]:
        out[0] += f", {len(searchable)} of {len(state['points'])} points searchable"
    out += [
        f"    refused: {why}" for why in state["why"] if state["state"] == "refused"
    ]
    if "calibration" in state:
        out.append(f"    calibration: {state['calibration']}")
    out += [f"    made by: {command}" for command in state["made_by"]]
    out += [
        f"    resumed, once no calibrate.sh runs, by: {command}"
        for command in state.get("resumed_by", [])
    ]
    for point, held in state["points"].items():
        out += [f"    {point}: {held['state']}, made by: {c}" for c in held["made_by"]]
    return out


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


def _calibration(at: Path, calibrate: list) -> dict:
    """The state of a candidate whose law verdicts `calibrate` send it to
    calibrate into `at`: ``calibrating`` while the `STATUS` file there ends in
    a step's start or end, with each verdict's command as ``resumed_by``, since
    a kill that records no failure, as a node's job end, leaves the file ending
    there too; else ``missing a law``, with each verdict's reason and command.
    With a status file, either states its last line and how many steps it has
    seen end."""
    status = at / STATUS
    said = status.read_text().splitlines() if status.is_file() else []
    lines = [line.split() for line in said if line]
    if not lines:
        return _state("missing a law", calibrate, points={})
    ended = {step for _, event, step, *_ in lines if event == "end"}
    ended.discard("calibration")
    said = f"{status}, {len(ended)} steps ended, last: {' '.join(lines[-1])}"
    held = [*calibrate, {"reason": said}]
    state = _state("missing a law", held, points={}, calibration=said)
    _, event, step, *_ = lines[-1]
    if event in ("start", "end") and step != "calibration":
        resumed = {"why": [said], "made_by": [], "resumed_by": state["made_by"]}
        state |= {"state": "calibrating"} | resumed
    return state


def _searchable(
    expansion: dict, candidate: dict, held: dict, out: Path, starting
) -> dict:
    """The state of `candidate`, whose every law its verdicts `held` reuse:
    each point whose readings a verdict sends to measure ``missing readings``,
    each other ``searchable`` once its start answers; or the candidate
    ``refused`` with what the first start that does not answer says, in its
    points' order. Each start by `starting`, given `_start`'s arguments."""
    points, started = {}, {}
    for point in expansion["points"]:
        if point["candidate"] != candidate["name"]:
            continue
        verdicts = held["points"][point["name"]]
        if measure := [
            v for v in verdicts["readings"].values() if v["verdict"] == "measure"
        ]:
            points[point["name"]] = _state("missing readings", measure)
            continue
        alike = json.dumps(point["instances"], sort_keys=True)
        if alike not in started:
            at = out / STARTS / point["name"]
            given = expansion["machine"], candidate, point, verdicts, held["store"]
            started[alike] = starting(*given, at), at
        said, at = started[alike]
        if said:
            return _state("refused", [{"reason": said}], points={})
        start = {"start": str(at)} if point["counts"] is None else {}
        points[point["name"]] = _state("searchable", **start)
    return _state("searchable", points=points)


def sized(judged: dict, found: dict, point: dict, planned: dict) -> None:
    """Judge `planned`, a P/D point sizing plans for the pd `point`, as every
    P/D point is judged, one instance a side, in the verdicts `judged` and
    the states `found`: `point`'s verdicts and state, its instances, the
    same, started once."""
    for held in (judged["candidates"], found):
        points = held[point["candidate"]]["points"]
        points[planned["name"]] = points[point["name"]]


def _start(machine, candidate, point, verdicts, store, at: Path) -> str | None:
    """Start `point` of `candidate` with no traffic, on `machine` from `store`
    under the laws its `verdicts` name, into `at`: None once it answers, else
    why not."""
    try:
        command, env = serving(machine, candidate, point, verdicts, store, at)
    except ValueError as refused:
        return str(refused)
    return _started(command, env, at)


def serving(machine, candidate, point, verdicts, store, at: Path) -> tuple[list, dict]:
    """The command that serves `point` of `candidate` on `machine` from
    `store`, under the laws its `verdicts` name, or the step roofline alone
    where they were judged under it (`ROOFLINE`), into `at`, and the variables
    it runs under: `compass run`, or `deploy.sh run` on xPyD under none of
    them but each side's `KV_EXTRAS` variable, the script's own setting, each
    side's block once for each instance the point ``counts``, one a side on a
    pd point, whose counts sizing finds, with
    its instance's ``--env`` words, as ``--env`` adds a
    variable and unsets none, and its KV priced on `machine`'s network with
    both sides on this node (``--kv-over-network``) where it names one, under
    its side pair's run switches (`switches`), `LOOKUP_SWITCH` where its
    lmcache entry states the lookup thread, and its candidate's topology as
    `fabric.TOPOLOGY_ENV`; a ValueError refuses a point whose switches turn on
    a term pricing its placement, `fabric.NIC_ENV` or `fabric.STORE_ENV`, where
    its candidate names no topology, as it does on a pd candidate, which has
    none. A pd point runs under `SIZE_PROBE`, its candidate's ``size_probe``,
    so each rank of its start prices its side's designed steps. A
    point with an ``lmcache_port`` takes ``--lmcache``, its entry written
    beside `at` (`_lmcache`); a point of a candidate naming a
    ``mooncake_store`` entry takes ``--mooncake-store`` and that file, as each
    of its points does, since each deployment's Store binds a port of its own;
    one naming an ``lmcache_offload`` entry, ``--lmcache-offload`` and that
    file, which an offloading instance's start refuses without.
    A ValueError says why a point cannot reach its lmcache server. A law
    verdict stating another aiter build (`reuse.law`) needs the platform named,
    so the run reads each side's laws at its own build: where `machine` names
    no ``stack``, it is the stack of the platform the check composed."""
    flags = ["--device", machine["device"], "--ptl", machine["ptl"], "--store", store]
    stack = machine.get("stack")
    if not stack and any(reuse.STACK in v for v in verdicts["law"].values()):
        spec = compose(machine["device"], ArtifactStore(Path(store)), machine["ptl"])
        stack = stack_of(machine_platform(spec))
    flags += ["--stack", stack] if stack else []
    flags += ["--step-roofline"] if ROOFLINE in verdicts else []
    for flag, i in (("--step-linear", 0), ("--host-laws", 1)):
        for value in dict.fromkeys(v["run"][i] for v in verdicts["law"].values()):
            flags += [flag, value]
    for entry in ("lmcache_offload", "mooncake_store"):
        if entry in candidate:
            flags += ["--" + entry.replace("_", "-"), candidate[entry]]
    sides, driven = point["instances"], False
    if "lmcache_port" in point:
        entry, sides, driven = _lmcache(candidate, point, at)
        flags += ["--lmcache", entry]
    if candidate["deployment"] == "single":
        (one,) = sides.values()
        return [COMPASS, "run", *flags, "--out", at, "--", *one["args"]], one["env"]
    if network := machine.get("network"):
        flags += ["--kv-over-network", "--network", network]
    command = [DEPLOY, at, "run", *flags]
    for side in ("prefill", "decode"):
        own = [w for k, v in sides[side]["env"].items() for w in ("--env", f"{k}={v}")]
        block = [f"--{side}", *own, "--", *sides[side]["args"]]
        command += block * _counts(point)[side]
    kv = {n: sides[s]["env"][n] for s, n in KV_EXTRAS.items() if n in sides[s]["env"]}
    switched = switches(candidate, verdicts)
    if driven:
        switched[LOOKUP_SWITCH] = "1"
    placing = (fabric.NIC_ENV, fabric.STORE_ENV)
    if "topology" in candidate:
        switched[fabric.TOPOLOGY_ENV] = candidate["topology"]
    elif on := [s for s in placing if fabric.switch_on(s, switched)]:
        if candidate["deployment"] == "pd":
            raise ValueError(
                f"candidate {candidate['name']} is pd, and its side pair's run "
                f"switches turn {' and '.join(on)} on, which price a placement "
                "from a topology file, and counts compass advice sizes have none"
            )
        raise ValueError(
            f"its side pair's run switches turn {' and '.join(on)} on, which "
            "price the deployment's placement from its topology file, "
            f"{fabric.TOPOLOGY_ENV}, and no block of the candidate names its topology"
        )
    if point["counts"] is None:
        switched[SIZE_PROBE] = candidate["size_probe"]
    return command + ["--router", "--", *ROUTER], kv | switched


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


def ranks(point: dict) -> int:
    """The ranks `point` runs: each instance's GPUs (`runfile.gpus`), each
    side's as many times as the point runs its instances (`_counts`)."""
    return sum(
        _counts(point)[side] * runfile.gpus(one["args"])
        for side, one in point["instances"].items()
    )


def _counts(point: dict) -> dict:
    """Each side's instances `point` runs: its ``counts``, or on a pd point,
    whose counts sizing finds, one a side, as the check starts it."""
    return point["counts"] or dict.fromkeys(point["instances"], 1)


def _lmcache(candidate: dict, point: dict, at: Path) -> tuple[Path, dict, bool]:
    """The run file's ``lmcache`` entry of `point` of `candidate`, written
    beside `at` in ``<at>.lmcache.json``: its lmcache server's flags, whether
    the lookup driver runs in a thread (`lookup_thread`) and the request
    loop's declared laws; the point's instances, each reaching that server
    (`_reaching`); and that lookup thread, which on xPyD the deployment's
    variables carry to its every process."""
    server, sides = _reaching(candidate, point)
    driven = lookup_thread(sides)
    entry = at.with_name(at.name + ".lmcache.json")
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        json.dumps({"server": server, LOOKUP_THREAD: driven, **DECLARED_LAWS})
    )
    return entry, sides, driven


def lookup_thread(sides: dict) -> bool:
    """Whether ATOM's lmcache lookup driver runs in a thread of its own in a
    deployment of `sides`: `LOOKUP_SWITCH` as ATOM reads it under this
    process's environment and each instance's own, of each instance offloading
    through ``lmcache_mp`` or naming the switch. A ValueError refuses
    instances that read it apart, as one run file states it for them all."""
    read = {}
    for side, one in sides.items():
        if (
            one["env"].get("ATOM_KV_OFFLOAD") == "lmcache_mp"
            or LOOKUP_SWITCH in one["env"]
        ):
            with _env(one["env"]):
                read[side] = envs.OFFLOAD_MP_LOOKUP_THREAD
    if len(set(read.values())) > 1:
        each = ", ".join(f"{s} {'on' if on else 'off'}" for s, on in read.items())
        raise ValueError(
            f"its instances turn {LOOKUP_SWITCH} {each}; the run file's lmcache "
            "entry states one lookup thread for every process of the deployment"
        )
    return any(read.values())


def _reaching(candidate: dict, point: dict) -> tuple[list, dict]:
    """The flags of the lmcache server of `point` of `candidate`, at
    `serve.HOST` and the point's port; and the point's instances, each
    offloading through ``lmcache_mp`` reaching that server through `EXTRA`,
    which a ValueError refuses when not a JSON object or naming either, with
    the server's command as ``beside``, which a start of it alone runs beside
    the engine. ATOM refuses `EXTRA` with no offload, so an instance
    offloading through none keeps its variables."""
    port = point["lmcache_port"]
    server = [*candidate["lmcache_server"], "--host", serve.HOST, "--port", str(port)]
    reached = {"lmcache.mp.host": f"tcp://{serve.HOST}", "lmcache.mp.port": port}
    sides = dict(point["instances"])
    for side, one in sides.items():
        if one["env"].get("ATOM_KV_OFFLOAD") != "lmcache_mp":
            continue
        try:
            extra = json.loads(one["env"].get(EXTRA, "{}"))
        except ValueError:
            extra = None
        if not isinstance(extra, dict) or reached.keys() & extra.keys():
            raise ValueError(
                f"{EXTRA} is {one['env'][EXTRA]}: compass advice takes a JSON "
                f"object naming neither {' nor '.join(reached)}, which it assigns"
            )
        env = one["env"] | {EXTRA: json.dumps(extra | reached)}
        sides[side] = one | {"env": env, "beside": ["lmcache", "server", *server]}
    return server, sides


def _reached(candidate: dict, points: list) -> list:
    """`points`, `candidate`'s, each instance offloading to an lmcache server
    reaching one as `_reaching` gives it, at the port of the first of `points`
    that runs alike, as alike points start once (`_searchable`), so one
    readings command measures them all; or, where `_reaching` refuses a point,
    each of its instances holding the verdict refusing it as ``refused``."""
    first, reached = {}, []
    for point in points:
        alike = json.dumps(point["instances"], sort_keys=True)
        if "lmcache_port" in point and alike not in first:
            try:
                first[alike] = _reaching(candidate, point)[1]
            except ValueError as error:
                why = {"refused": _refused(error)}
                first[alike] = {s: one | why for s, one in point["instances"].items()}
        reached.append(point | {"instances": first.get(alike, point["instances"])})
    return reached


def launched(command: list, env: dict, at: Path, until) -> "Command":
    """`command` under `env`, run into `at` afresh, its output beside it in
    ``<at>.log``, and waited for until it leaves, the ``server.json`` it
    writes in `at` names its server, or `until()` holds, at most `START_S`."""
    shutil.rmtree(at, ignore_errors=True)
    at.parent.mkdir(parents=True, exist_ok=True)
    server = Command(command, env, at.with_name(at.name + ".log"))
    ready = at / READY_FILE
    server.wait(int(START_S / node.POLL_S), lambda: ready.is_file() or until())
    return server


def _started(command: list, env: dict, at: Path) -> str | None:
    """Run `command` under `env` until the ``server.json`` it writes in `at`
    names its server, then stop it with SIGTERM, as each is stopped: None.
    When it leaves first, does not answer in `START_S` or a signal stops it
    (`_stopping`), its last line and the first error raised in each log
    under `at`."""
    server = launched(command, env, at, _stopping.is_set)
    ready = at / READY_FILE
    answered, left = ready.is_file(), server.left()
    server.end()
    if answered:
        return None
    said = [] if left else [f"no {ready} in {START_S} s"]
    said += [_said(server.log, last=True)]
    said += [_said(p) for p in sorted(at.rglob("*.log"))]
    return "; ".join(dict.fromkeys(filter(None, said)))


class Command:
    """A command in a process group of its own, run in the caller's directory
    under this process's environment and `env`, its output in `log`; once
    reaped, its exit ``status`` and the CPU seconds it and the processes it
    waited for took."""

    def __init__(self, command: list, env: dict, log: Path):
        self.log = log
        with log.open("w") as written:
            self.process = subprocess.Popen(
                list(map(str, command)),
                stdout=written,
                stderr=subprocess.STDOUT,
                env=os.environ | env,
                start_new_session=True,
            )
        self.status, self.cpu_s = None, 0.0

    def left(self) -> bool:
        """Whether it has exited, reaped here for its status and CPU seconds."""
        if self.status is None:
            pid, status, usage = os.wait4(self.process.pid, os.WNOHANG)
            if pid:
                self.status = os.waitstatus_to_exitcode(status)
                self.process.returncode = self.status
                self.cpu_s = usage.ru_utime + usage.ru_stime
        return self.status is not None

    def wait(self, polls: int | None, until) -> None:
        """Until it exits or `until()` holds, for at most `polls` polls, or
        with no bound when None."""
        for _ in itertools.count() if polls is None else range(polls):
            if self.left() or until():
                return
            time.sleep(node.POLL_S)

    def end(self) -> None:
        """Stop it with SIGTERM; SIGKILL its group after `START_S`; and reap
        it."""
        # Not Popen's own signalling: its poll would reap the process first.
        if not self.left():
            os.kill(self.process.pid, signal.SIGTERM)
            self.wait(int(START_S / node.POLL_S), lambda: False)
        if not self.left():
            os.killpg(self.process.pid, signal.SIGKILL)
            self.wait(None, lambda: False)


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


def _state(state: str, verdicts=(), **more) -> dict:
    """`state`, with each distinct reason and command of `verdicts`."""
    return {
        "state": state,
        "why": list(dict.fromkeys(v["reason"] for v in verdicts)),
        "made_by": list(
            dict.fromkeys(c for v in verdicts for c in v.get("made_by", []))
        ),
        **more,
    }


def _point(point: dict, judge, priced_by: str) -> dict:
    """`point`'s ``law`` and ``readings`` verdicts per instance, as `judge`
    gives them for each, given its side; with `priced_by` `ROOFLINE`, its law
    verdicts none and the first of each pair its `ROOFLINE` verdict."""
    verdicts = {"law": {}, priced_by: {}, "readings": {}}
    for side, one in point["instances"].items():
        verdicts[priced_by][side], verdicts["readings"][side] = judge(side, one)
    return verdicts


def _judged(
    store, machine, atom, seen: dict, made, roofline: bool, side: str, one: dict
) -> tuple:
    """The instance `one`'s law and readings verdicts in `store` on `machine`,
    a spec or the verdict its refusal gives, at the head's ATOM digest `atom`:
    each instance's config resolved once, under its variables, and judged once
    a store, both kept in `seen`. A 1P1D `side` runs as `_side` gives it, on
    the simulated connector. `made` is the calibration's directory, traces and
    the shared store a ``calibrate`` verdict's command may take, or None,
    which `seen` keeps a verdict apart for, and the directory
    of one that ended before it, or None, whose law a command refitting it
    (`_refits`) gives way to `REFITS`; a ``calibrate`` verdict, and a P/D
    side's whatever its verdict, states, for `_borrowing`, its
    ``calibration``: the ``key`` its law is published at, by model, platform
    and engine config, and on one server its directory, ``in``, and the store
    it publishes ``into``; one giving way to `REFITS`, the ended one's
    directory and the store its law was published into, and that it
    ``refits``. A P/D side's law verdict states what its side pair's one
    command takes of it, ``side``: its `lacking.calibrate_inputs`,
    where a calibration of it publishes (`_keys`), and the cards one node of
    `machine` holds, ``node``; `seen` keeps nothing of one candidate's there,
    as two candidates' deployments may run a side alike. An instance holding a
    verdict as ``refused`` takes it for both; one holding a command as
    ``beside`` gives it its readings' ``measuring``, to run beside the
    engine. An instance whose law verdict states another aiter build than
    `machine`'s (`reuse.law`) has its readings judged and measured, and its
    calibration keyed, at that build, as a run reads them there. With
    `roofline`, the first verdict is the step roofline's on the model the
    instance builds (`_classified`), walked once an instance and kept in
    `seen`, which states no aiter build, and the readings carry none a law
    file holds."""
    if isinstance(machine, dict):
        return machine, machine
    if "refused" in one:
        return one["refused"], one["refused"]
    args, env = _side(side, one, drive_run.SIMULATED)
    if isinstance(args, dict):
        return args, args
    instance, arch = (tuple(args), tuple(env.items())), machine.value("device.arch")
    if (at := (store.root, made[2], *instance)) not in seen:
        with _env(env):
            if instance not in seen:
                seen[instance] = _or_refused(_resolved, args, arch)
            if isinstance(config := seen[instance], dict):
                verdicts = config, config
            else:
                if not roofline:
                    law = _or_refused(reuse.law, store, config, machine, args, atom)
                elif (walked := (ROOFLINE, *instance)) in seen:
                    law = seen[walked]
                else:
                    law = seen[walked] = _or_refused(_classified, args, arch)
                machine = runfile.at_own_aiter(machine, law)
                given = store, config, machine, None if roofline else law
                readings = _readings(*given, side, one, env)
                refused = "refused" in (law["verdict"], readings["verdict"])
                if side in drive_run.ROLES and not refused and not roofline:
                    given = one["args"], config, one["env"]
                    law["side"] = lacking.calibrate_inputs(*given)
                    law["side"] |= _keys(config, machine, atom)
                    law["side"]["node"] = machine.value("device.count_per_node")
                if law["verdict"] == "calibrate" or "side" in law:
                    key = [config.model, machine_platform(machine), keyed(config)]
                    law["calibration"] = {"key": key}
                if law["verdict"] == "calibrate" and side not in drive_run.ROLES:
                    into = _publishing(store, made, law, readings)
                    with _env({"TRACES": made[1]}):
                        given = made[0], args, config, into, one["env"]
                        command = lacking.calibration(*given)
                        law["made_by"] = [command]
                    into = str(into or made[0] / "store")
                    law["calibration"] |= {"in": str(made[0]), "into": into}
                    if (ended := made[3]) and _refits(
                        ended, command, {None: _keys(config, machine, atom)}
                    ):
                        held = started_store(ended) or str(ended / "store")
                        law["made_by"] = [REFITS.format(ended, held)]
                        refitting = {"in": str(ended), "into": held, "refits": True}
                        law["calibration"] |= refitting
                verdicts = law, readings
        seen[at] = verdicts
    return seen[at]


def _readings(store, config, machine, law, side: str, one: dict, env: dict) -> dict:
    """The readings verdict on `config` in `store` on `machine` under its law
    verdict `law`, None under the step roofline (`reuse.readings`); one not
    refused holds as ``measuring`` its key, the real ATOM arguments of the
    instance `one` on `side`, its variables `env` and the command it holds
    as ``beside``, which `_measuring` names its command from."""
    readings = _or_refused(reuse.readings, store, config, machine, law)
    if readings["verdict"] != "refused":
        real = _side(side, one, drive_run.REAL)[0]
        readings["measuring"] = (
            memory.key_of(config, machine),
            real,
            env,
            one.get("beside"),
        )
    return readings


def _classified(args, arch: str) -> dict:
    """The step roofline's verdict on the model ATOM's arguments `args` build
    on the meta device of `arch`: ``refused`` with the line `compass run
    --check` prints where it leaves a module unclassified, as it then refuses
    every step; else ``classified``."""
    if left := lacking._unclassified(args, arch):
        return {"verdict": "refused", "requirement": None, "reason": left[0]}
    return {"verdict": "classified", "requirement": None, "reason": CLASSIFIED}


def _side(side: str, one: dict, connector: str) -> tuple:
    """The ATOM arguments and variables the instance `one` runs under, or the
    verdict a refusal of its arguments gives, as both: on one server its own;
    on a 1P1D `side`, with the KV transfer config `deploy.sh` adds, on
    `connector`, and its variables over this process's ``AITER_LOG_LEVEL``,
    with those the script sets over them (`drive_run.side_env`)."""
    args, env = one["args"], one["env"]
    if side in drive_run.ROLES:
        args = _or_refused(drive_run.side_args, side, args, connector)
        env = {"AITER_LOG_LEVEL": os.environ.get("AITER_LOG_LEVEL", "")} | env
        env |= drive_run.side_env(env)
    return args, env


def _keys(config, machine, atom: str) -> dict:
    """Where a calibration of `config` on `machine` publishes, in any store:
    its readings' entry, as a ``readings`` path under the store; and its step
    linear law's key at the head's ATOM digest `atom`, as the reuse check
    finds one (`reuse.law`), by ``engine`` config and the ``law``'s other
    fields."""
    readings = memory.key_of(config, machine)
    law = {"model": _file_digest(config.model, "config.json")}
    law["source_root"] = source_root(atom)
    law |= keyed_platform(Kind.STEP_LINEAR_LAW, machine_platform(machine))
    return {
        "readings": str(Path(readings.kind.value, readings.dirname())),
        "engine": keyed(config),
        "law": law,
    }


def _holds(root, keys: dict) -> bool:
    """Whether the store at `root` holds what a calibration publishing at
    `keys` (`_keys`) would publish there, which it would refuse: readings at
    their key, or a step linear law at its key at the head's ATOM digest."""
    if _holds_readings(root, keys["readings"]):
        return True
    store, engine = ArtifactStore(Path(root)), keys["engine"]
    return bool(reuse._keyed(store, Kind.STEP_LINEAR_LAW, engine, **keys["law"]))


def _borrowing(
    candidate: dict,
    points: list,
    held: dict,
    calibrations: dict,
    made,
    alone: set,
    config: str | None,
) -> None:
    """Take each ``calibration`` `_judged` states out of the law verdicts in
    `held`, `candidate`'s at its `points`, and name, in place of a verdict's own
    `calibrate.sh` command, the calibration an earlier candidate's in
    `calibrations` makes at its key, since the store refuses a second law at a
    key: such a verdict is made by that calibration, or, where a new one would
    refit the law that one fitted, by why none serves (`REFITS`), and by what
    measures this candidate's readings into the store it publishes into
    (`_readings_by`), unless they are at their key there. Each other
    calibration joins `calibrations`, unless a verdict of the candidate is
    refused, whose state prints no command. A P/D point's sides take their
    side pair's one command by the calibration config `config` into `made`'s
    calibration directory (`_pairing`). Where this
    candidate's readings, unless refused, meet a stale entry at their key in
    the store that calibration publishes into, which refuses them, one that has
    not started joins `alone`; one that has started or ended keeps that store,
    as a resume takes it and an ended one's law is there, so the candidate
    keeps its own command, into its own store (`_publishing`), and joins
    `calibrations` as one no calibration lends to: a run reads one store."""
    refused = any(v["verdict"] == "refused" for v in _each(held["points"]))
    for point in points:
        verdicts = held["points"][point["name"]]
        if candidate["deployment"] != "single":
            entry = candidate.get("mooncake_store")
            _pairing(point, held, refused, calibrations, made, config, entry)
            continue
        for side, law in verdicts["law"].items():
            law = dict(law)
            if (mine := law.pop("calibration", None)) is None:
                continue
            key = json.dumps(mine["key"], sort_keys=True)
            lending = calibrations.get(key, mine)
            lender, into = Path(lending["in"]), lending["into"]
            there = Path(into).resolve() == Path(held["store"]).resolve()
            readings = verdicts["readings"][side]
            stale = there and readings.get("held") and not refused
            if stale and (lender / INPUTS).is_file():
                # A started or ended calibration keeps the store refusing them.
                lending = mine
            if lending["in"] == mine["in"] and not refused:
                calibrations[key] = mine
            elif lending["in"] != mine["in"]:
                law["made_by"] = [_lent(lending)]
                if readings["verdict"] != "reuse" or not there:
                    one = point["instances"][side]
                    law["made_by"].append(_readings_by(lender, into, one))
                if stale:
                    alone.add(lender)
            verdicts["law"][side] = law


def _lent(lending: dict) -> str:
    """What makes a law the calibration `lending`, an earlier candidate's in
    `calibrations`, makes at its key: that calibration (`BORROWED`), or, where
    a new one would refit the law it fitted, why none serves (`REFITS`)."""
    lender, into = Path(lending["in"]), lending["into"]
    if lending.get("refits"):
        return REFITS.format(lender, into)
    return BORROWED.format(_candidate(lender), lender, into)


def _pairing(
    point, held: dict, refused: bool, calibrations: dict, made, config, entry
) -> None:
    """Take each ``calibration`` and ``side`` `_judged` states out of the law
    verdicts of the P/D `point` in `held`, and, unless a verdict of its
    candidate is `refused`, name on each side sent to calibrate what makes its
    law. Where an earlier candidate's calibration in `calibrations` makes this
    side pair's laws, at both sides' keys, that calibration, or why none
    serves where a new one would refit them (`_lent`), and the command
    measuring the side's readings into the store it publishes into
    (`_readings_by`), unless their key is that calibration's side's or they
    are at their key there. Else the side pair's one
    `lacking.pair_calibration` command by the calibration config `config`,
    with the Store's entry `entry`, into the calibration directory `made`
    names and the store `_paired` gives it, fitting both sides; or why none
    serves, or, on a side `lacking.calibrate_inputs` refuses, that side's
    refusal, as on one server, either lending no side; or, where it would
    refit the laws the calibration that ended before it, as `made` names it,
    fitted (`_refits`), `REFITS`. The side pair, and each side alone, as a
    lone server may borrow its law, then join `calibrations`, made by that
    command or, where it gives way to `REFITS`, by the ended calibration."""
    laws, mine, sides = held["points"][point["name"]]["law"], {}, {}
    for side, law in laws.items():
        laws[side] = law = dict(law)
        mine[side], sides[side] = law.pop("calibration", None), law.pop("side", None)
    calibrate = [side for side, law in laws.items() if law["verdict"] == "calibrate"]
    if refused or not calibrate:
        return
    keys = {side: json.dumps(c["key"], sort_keys=True) for side, c in mine.items()}
    pair = json.dumps([keys[side] for side in lacking.SIDES.values()])
    directory, traces, shared, ended = made
    if calibrations.get(pair, {}).get("in", str(directory)) != str(directory):
        lending = calibrations[pair]
        lender, there = Path(lending["in"]), lending["into"]
        for side in calibrate:
            laws[side]["made_by"] = [_lent(lending)]
            read = sides[side]["readings"]
            if read != lending["readings"][side] and not _holds_readings(there, read):
                one = point["instances"][side]
                args, env = _side(side, one, drive_run.REAL)
                one = one | {"args": args, "env": env}
                laws[side]["made_by"].append(_readings_by(lender, there, one))
        return
    lent = [
        calibrations[key]
        for key in keys.values()
        if calibrations.get(key, {}).get("in", str(directory)) != str(directory)
    ]
    into = _paired(directory, held["store"], shared, lent, sides)
    try:
        with _env({"TRACES": traces}):
            given = directory, config, sides, ROUTER, sides["prefill"]["node"]
            command = lacking.pair_calibration(*given, into, entry)
    except ValueError as why:
        for side in calibrate:
            own = sides[side].get("refused", why)
            laws[side]["made_by"] = [f"no calibrate.sh command: {own}"]
        return
    made_here = {"in": str(directory), "into": str(into or directory / "store")}
    if ended and _refits(ended, command, sides):
        published = _started_input(ended, "STORE")
        command = REFITS.format(ended, published)
        made_here = {"in": str(ended), "into": published, "refits": True}
    for side in calibrate:
        laws[side]["made_by"] = [command]
    readings = {side: one["readings"] for side, one in sides.items()}
    calibrations.setdefault(pair, made_here | {"readings": readings})
    for key in keys.values():
        calibrations.setdefault(key, made_here)


def _paired(directory: Path, looked_up: str, shared, lent: list, sides) -> str | None:
    """The store a side pair's calibration into `directory` publishes into,
    None its own. Once one has started there, the store its `INPUTS` name, as
    a resume takes the inputs it started with. Before then, the shared store
    `shared`, where the candidate is looked up in it (`looked_up`), it holds
    nothing either side would publish (`_holds`, as `sides` gives where each
    publishes), and no earlier candidate's calibration in `lent`, at a side's
    key, publishes there, since a store refuses a second publish at a key;
    else its own."""
    if (directory / INPUTS).is_file():
        return _started_input(directory, "STORE")
    there = shared and Path(looked_up).resolve() == Path(shared).resolve()
    if not there or any(_holds(shared, s) for s in sides.values()):
        return None
    taken = {Path(c["into"]).resolve() for c in lent}
    return None if Path(shared).resolve() in taken else shared


def _measuring(held: dict, new: Path) -> None:
    """Name the command of each readings verdict in `held`, a candidate's in
    its store, that sends them to measure: into that store, or, once one sends
    readings whose key an entry there holds, which it refuses a second publish
    at, into `new` for every point, those at their key there too (`MOVED`), as
    a run reads one store. Each verdict sheds ``measuring``, its key, real ATOM
    arguments and variables, and the command run beside the engine, or None,
    which `_judged` gives it."""
    taken = []
    for point in held["points"].values():
        for side, readings in point["readings"].items():
            readings = point["readings"][side] = dict(readings)
            if (measuring := readings.pop("measuring", None)) is not None:
                taken.append((readings, *measuring))
    moved = any(v["verdict"] == "measure" and v["held"] for v, *_ in taken)
    into = new if moved else held["store"]
    for readings, key, real, env, beside in taken:
        reused = readings["verdict"] == "reuse"
        if moved and reused and lacking.holds(held["store"], key):
            why = MOVED.format(held["store"], into)
            readings |= {"verdict": "measure", "reason": why}
        if readings["verdict"] == "measure":
            readings["made_by"] = [lacking.measuring(into, key, real, env, beside)]


def _readings_by(lender: Path, into: str, one: dict) -> str:
    """The command measuring the instance `one`'s readings into `into`, the
    store the calibration in `lender` publishes into, with the command `one`
    holds as ``beside``, if any, beside the engine; while that is its own
    store and it has not started, `PENDING`: a publish there first leaves the
    calibration's directory holding files, which `calibrate.sh` refuses."""
    if Path(into) == lender / "store" and not (lender / INPUTS).is_file():
        return PENDING.format(into, _candidate(lender), lender)
    return lacking.measure_memory(into, one["args"], one["env"], one.get("beside"))


def _holds_readings(root, at: str) -> bool:
    """Whether the store at `root` holds readings at the entry `at` under it."""
    return (Path(root) / at / ENTRY_FILE).is_file()


def _publishing(store, made, law: dict, readings: dict) -> str | None:
    """The store the calibration into `made`'s directory, whose verdicts `law`
    and `readings` were judged in `store`, publishes into, None its own. Once
    one has started there, the store its `INPUTS` name, if any: a resume must
    take the store it started with, though the readings or a law it published
    there now hold their keys. Before then, `made`'s shared store when it is
    `store` and holds neither a step linear law at the head's ATOM digest nor
    readings at their key, since a store refuses a second publish at a key."""
    directory, _, shared, _ = made
    if (directory / INPUTS).is_file():
        return started_store(directory)
    held = "store" in law or readings["verdict"] == "reuse" or readings.get("held")
    return shared if shared and store.root == Path(shared) and not held else None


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


def _refits(ended: Path, command: str, keys: dict) -> bool:
    """Whether the `calibrate.sh` `command`, or a side pair's, refits the laws
    the calibration that ended in `ended` fitted: it takes what that one took,
    as its `INPUTS` state it (ATOM's arguments, the traces and the records; a
    side pair's, its config and `PAIR_TAKEN`), and each law it fits is at the
    key where it publishes, which `keys` holds as `_keys` gives it, on one
    server under None, on P/D under the side: as `reuse.law` matches a store
    law, its model, the platform of the machine, the head's ATOM digest, and
    the engine config as `keyed` states it under the instance's environment,
    whose performance variables the command sets. No command, as
    `lacking.calibration` words why there is none, takes nothing; a directory
    holding no law refits none."""
    scripts = (str(lacking.CALIBRATE), str(lacking.PAIR_CALIBRATE))
    if not any(script in (line := command.split("\n")[0]) for script in scripts):
        return False
    words = shlex.split(line)
    at = next(i for i, word in enumerate(words) if word in scripts)
    env = dict(word.split("=", 1) for word in words[:at])
    inputs = ended / INPUTS
    given = inputs.read_text().splitlines() if inputs.is_file() else []
    if words[at] == str(lacking.PAIR_CALIBRATE):
        config = Path(os.path.realpath(words[at + 2]))
        taken = [f"config {config} {hashlib.sha256(config.read_bytes()).hexdigest()}"]
        real = {k: os.path.realpath(env[k]) for k in ("MODEL", "TRACES") if k in env}
        taken += [f"{k}={real.get(k, env.get(k, ''))}" for k in PAIR_TAKEN]
        # calibrate.sh writes `config CONFIG <sha256sum's line>`.
        took = [
            " ".join(s.split()[:3]) if s.startswith("config ") else s for s in given
        ]
        took = [
            s for s in took if s.startswith(("config ", *(f"{k}=" for k in PAIR_TAKEN)))
        ]
        fitted = {side: ended / PAIR_FITTED.format(side) for side in keys}
    else:
        taken = [f"atom --model {env['MODEL']} {env['SERVER_ARGS']}"]
        taken += [f"traces {env.get('TRACES')}"]
        taken += [f"record {record}" for record in words[at + 2 :]]
        # calibrate.sh writes `traces TRACES CAL_TRACES`.
        took = [s.rsplit(" ", 1)[0] if s.startswith("traces ") else s for s in given]
        took = [s for s in took if s.startswith(("atom ", "traces ", "record "))]
        fitted = {None: ended / FITTED}
    if took != taken:
        return False
    for side, law in fitted.items():
        if not law.is_file():
            return False
        key, held = json.loads(law.read_text())["key"], keys[side]
        if not reuse.at_key(Kind.STEP_LINEAR_LAW, key, held["engine"], **held["law"]):
            return False
    return True


def _resolved(args, arch: str):
    """ATOM's config of its arguments `args` on a device of `arch`, resolved
    as `drive_run._config` resolves it, in a child that hands back what it
    raises as text (`_resolving`), once `runfile._engine_args` reads them
    here: a value ATOM's parser rejects raises its error, where the child
    would exit. A refusal raises as a value error; Compass's own defect as a
    runtime error holding the child's traceback, which no verdict records."""
    from transformers.dynamic_module_utils import init_hf_modules

    _parsed(args)
    # As `drive_run._config`: the child writes a model's remote code to
    # transformers' module cache, whose config classes then load here.
    from compass.engines.atom.bench import ops

    init_hf_modules()
    return _config(args, ops._child(_resolving, drive_run._declared, args, arch))


def _parsed(args) -> None:
    """Read ATOM's arguments `args` as `runfile._engine_args` does, a value
    ATOM's parser rejects raising its error as a value error."""
    from atom.utils.arg_parser import FlexibleArgumentParser

    class Refusing(FlexibleArgumentParser):
        def error(self, message):
            raise ValueError(f"ATOM's parser: {message}")

    runfile._engine_args(args, Refusing)


def _config(args, resolved: tuple):
    """The config `_resolving` handed back for `args`, its refusal raised as
    a value error, Compass's own defect as a runtime error."""
    config, raised, said = resolved
    if raised == "defect":
        raise RuntimeError(f"Compass's own code raised resolving {args}:\n{said}")
    if raised:
        raise ValueError(said)
    return config


def _resolving_many_here(many: list, arch: str) -> list:
    """Each of `many`, ATOM's arguments the parser reads, resolved as
    `_resolved` resolves one, all in one child under this process's
    variables: its config, or the verdict its refusal gives."""
    from transformers.dynamic_module_utils import init_hf_modules

    from compass.engines.atom.bench import ops

    init_hf_modules()
    got = ops._child(_resolving_many, drive_run._declared, many, arch)
    return [_or_refused(_config, args, one) for args, one in zip(many, got)]


def _resolving_many(declared, many: list, arch: str) -> list:
    """In the child: `_resolving` of each of `many`."""
    return [_resolving(declared, args, arch) for args in many]


def _resolving(declared, args, arch: str, of: str = "config") -> tuple:
    """In the child: `declared(args, arch)`, else what it raised as text, which
    always unpickles: ``refused`` with its exception line, ATOM's, or with its
    message, a refusal Compass raises; ``defect`` with its traceback, anything
    else raised in Compass's own code, its innermost frame under `OWN`."""
    try:
        return declared(args, arch), None, None
    except BaseException as error:  # noqa: BLE001 - each handed back as text
        *_, inner = traceback.extract_tb(error.__traceback__)
        if not Path(inner.filename).resolve().is_relative_to(OWN):
            said = traceback.format_exception_only(error)[-1].strip()
            return None, "refused", f"ATOM's {of}: {said}"
        if isinstance(error, REFUSALS):
            return None, "refused", str(error)
        return None, "defect", "".join(traceback.format_exception(error))


def _or_refused(call, *args):
    """`call(*args)`, or the verdict its refusal gives."""
    try:
        return call(*args)
    except REFUSALS as error:
        return _refused(error)


def _each(verdicts: dict):
    """Each verdict in `verdicts`, of each point, input and instance."""
    for point in verdicts.values():
        for of in point.values():
            yield from of.values()


def _refused(error: Exception, requirement: int | None = None) -> dict:
    return {"verdict": "refused", "requirement": requirement, "reason": str(error)}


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
