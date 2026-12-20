# SPDX-License-Identifier: MIT
"""The reuse check: whether calibrated data serves a configuration of a search,
judged requirement by requirement, the first that fails named.

Only the head is supported. `head` takes it from the git repository of the tree
`atom` resolves under (`TREE`): the commit a space file freezes, which must be
one of the integration branch's (`INTEGRATION`, or the line `INTEGRATION_REF`
names), else that branch's tip at its remote-tracking ref, as last fetched;
and the ATOM digest of the ``atom/`` and the LP runtime and shim files it holds
(`run.committed_atom_digest`). A tree that is not its repository's root,
a repository with no such ref, or with two remotes' refs at two commits,
refuses by name. `refuse_another_tree` refuses a tree whose ATOM digest
(`run.atom_digest`) is not the head's, naming both and the commit taken as the
head: every key reads that digest, so a tree that differs from the head only
outside ATOM's Python and the real-run code of the LP runtime and the clock shims passes.

`law` gives the step linear law and host laws a resolved config runs under one
verdict, `reuse`, `calibrate` or `refused`, from each law file under `LAWS` and
each step linear law in a store whose key states the config's model, engine
config and platform, at any ATOM digest and form, the engine config at any
ladder the config's is a prefix of, and of those at one key but their law's
digest (``fit_src``), the newest (``produced_at``): a refit whose law differs
is another entry; of several, reuse comes
first, then refused, then calibrate. A store entry whose key lacks a field its
kind is keyed by, published before the kind gained it, is passed by. A law's
software stack may be apart from the machine's by the aiter build alone
(`runfile.apart_by_aiter_alone`), as `compass run --stack` reads each side's
laws at its own aiter: the law is then judged, and its host laws found, on the
machine pinned to that aiter (`runfile.at_own_aiter`), and its verdict states
the stack as ``software_stack``. The requirement a verdict names:

1. the same key: none there, a store law, or host laws beside it, at another
   ATOM digest than the head's, or a law file whose host key states another,
   or a law the runner refuses for the prefill token-graph buckets it records
   whose records ran at another ATOM digest (`records_atom`) or state none,
   since a calibration of the config records them (calibrate); host laws
   fitted on another host CPU serve, predicting the host they timed, and of
   several beside a law, those of this host CPU are taken first, then the
   newest (``produced_at``): a refit whose laws differ is another entry;
   laws of the config that would be reused at two aiter builds, each named,
   since a configuration runs one (refused);
2. not invalidated: a store law the store refuses to load under the head's
   readings (calibrate);
3. coverage: a decode rung the config schedules with no vector
   (`lacking.uncovered_rungs`), each listed (calibrate);
4. accuracy: no cost-accuracy figures, on the law or on one of its sources
   whose vectors price a step, which a source of host laws alone does not
   (calibrate); a figure on totals, holding out the costliest step or per step
   at the median past `GATE`, on some held-out run and kind, refused when the
   law's records ran at the head's ATOM digest (`records_atom`), since a
   calibration refits the same miss, else calibrate. A law above one pipeline
   stage is judged on each stage's part under ``stages`` as a law is, the
   stage named. A side pair's store law, one whose step and host laws' tokens
   an entry in the ``pairs/`` of the store it is read from lists under
   ``tokens`` (`PAIRS`), is reuse instead, each figure past `GATE` reported,
   as ``figures`` too, and the entry named; a law no entry in its store names,
   and every law file, which sits in no store, keeps those verdicts;
5. a P/D prefill side's relay: host laws with no ``relay`` term
   (`run.RELAY_TERM`), which only a record of its side pair times, on a
   prefill instance (`runfile.pd_side`), whose run would charge each relayed
   request nothing (calibrate).

A verdict on a law found names, as ``run``, the ``--step-linear`` and
``--host-laws`` values a run of it takes, and one on a store's own step linear
law at the head's ATOM digest names that ``store``, whatever the verdict, and,
as ``pair``, the side pair entry there naming its laws, if any. A
refusal the runner makes of the config under the law, as of context
parallelism, propagates; so does one of the prefill token-graph buckets it
records, on a law whose records ran at the head's ATOM digest.
`readings` gives the config's memory readings in a
store, or where it holds none and the config's law verdict is ``reuse`` the
assumed ones carried by the law files it names as ``run``, as a run of it
reads them, the store's alone under no law, `reuse`, or `measure` where none is
at their key or the one there was measured at another ATOM digest
(requirement 1), or where it lacks the PAGE
bound a start of the config reads, which `compass run --check` finds stale
(`lacking.stale_page_bound`, requirement 2), ``held`` saying whether readings
are at their key, since the store refuses a second publish there. `stores`
orders the stores a candidate is looked up in.
"""

import datetime
import json
import os
import subprocess
from pathlib import Path

import atom
from compass.cost.artifacts import (
    KEY_FIELDS,
    ArtifactRefusal,
    ArtifactStore,
    Axis,
    Key,
    Kind,
    Rule,
    keyed_platform,
    machine_platform,
)
from compass.cost.artifacts.store import ENTRY_FILE
from compass.cost.json_file import XZ, read_json
from compass.cost.records import _file_digest, source_root
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import lacking, runfile
from compass.engines.atom.drive.lacking import AXIS, stale_page_bound, uncovered_rungs
from compass.engines.atom.features import GRAPHS
from compass.engines.atom.run import STEP_LINEAR, memory
from compass.engines.atom.run.step_grid import differ, keyed
from compass.pricing.step.step_grid_plan import at_ladder

#: The tree `atom` resolves under, whose repository the head is read from.
TREE = Path(atom.__file__).resolve().parents[1]
#: The checked-in law files, stored xz-compressed; a plain JSON one reads too.
LAWS = TREE / "scripts" / "compass" / "laws"
#: The integration branch, whose tip at its remote-tracking ref is the head.
INTEGRATION = "feature/atomcompass_new"
#: The variable naming another line's branch as the integration branch, as the
#: gate scripts read it (`scripts/compass/_lib.sh`): a branch name, which each
#: remote's same-named ref resolves, or one remote's ref, ``<remote>/<name>``.
INTEGRATION_REF = "COMPASS_INTEGRATION_REF"
#: The cost-accuracy gate, and the figures of a held-out run's kind it holds.
GATE, GATED = 0.05, ("on_totals", "held_out", "median")
#: A configuration's verdicts on its laws, the first preferred.
PREFERRED = ("reuse", "refused", "calibrate")
#: A store's directory of side pair entries, ``<name>.json`` each, beside its
#: kinds' and read by none of them.
PAIRS = "pairs"
#: The platform field stating ROCm's, aiter's and RCCL's versions, a law's
#: matching the machine's but for the aiter build.
STACK = "software_stack"


def head(commit: str | None = None) -> dict:
    """The head: ``commit``, the commit taken as it, `commit` when a space file
    freezes one, else the tip of ``ref``, `INTEGRATION`'s remote-tracking ref;
    and ``atom``, the ATOM digest of the ``atom/`` and the LP runtime and shim files it
    holds."""

    def git(*args) -> tuple[int, str]:
        done = subprocess.run(
            ["git", "-C", str(TREE), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode, (done.stderr if done.returncode else done.stdout)

    code, top = git("rev-parse", "--show-toplevel")
    if code or Path(top.strip()).resolve() != TREE:
        raise ValueError(
            f"the tree atom resolves under, {TREE}, is not a git repository's "
            f"root, so the head's ATOM digest cannot be read: {top.strip()}"
        )
    line = os.environ.get(INTEGRATION_REF) or INTEGRATION
    remotes = git("remote")[1].split()
    # One remote's ref, named whole, is taken alone; a branch name, each remote's.
    named = [line] if line.split("/", 1)[0] in remotes else []
    tips = {}
    for ref in named or [f"{remote}/{line}" for remote in remotes]:
        code, tip = git("rev-parse", "--verify", f"refs/remotes/{ref}^{{commit}}")
        if not code:
            tips[ref] = tip.strip()
    if len(set(tips.values())) != 1:
        raise ValueError(
            f"{TREE}'s repository has {len(set(tips.values()))} commits at a "
            f"remote-tracking ref of {line}, and the head is one: "
            + ("; ".join(f"{r} at {t}" for r, t in tips.items()) or "fetch it")
        )
    ref, tip = next(iter(tips.items()))
    taken = tip
    if commit is not None:
        code, taken = git("rev-parse", "--verify", f"{commit}^{{commit}}")
        taken = taken.strip()
        if code or git("merge-base", "--is-ancestor", taken, tip)[0]:
            raise ValueError(
                f"the frozen commit {commit} is not one of {ref}'s, at {tip}: a "
                "search runs at the head or at a commit of its branch"
            )
    atom_digest = compass_run.committed_atom_digest(TREE, taken)
    return {"commit": taken, "ref": ref, "atom": atom_digest}


def refuse_another_tree(taken: dict) -> None:
    """Refuse when the tree `atom` resolves under is not the head `taken`
    (`head`) by ATOM digest, naming both digests and the commit."""
    if (here := compass_run.atom_digest()) != taken["atom"]:
        raise ValueError(
            f"the tree atom resolves under, {TREE}, has ATOM digest {here}, and "
            f"the head, {taken['commit']} at {taken['ref']}, has {taken['atom']}: "
            "only the head is supported"
        )


def stores(shared: str, out: Path) -> list[ArtifactStore]:
    """The stores a candidate is looked up in, in order: each under `out`'s
    ``cal/``, a calibration's own or the one readings meeting a stale entry are
    measured into (`check.READINGS`), the latest published into first, then
    `shared`."""

    def latest(root: Path) -> float:
        entries = root.glob(f"*/*/{ENTRY_FILE}")
        return max((p.stat().st_mtime for p in entries), default=0.0)

    own = sorted(Path(out).glob("cal/*/store"), key=latest, reverse=True)
    return [ArtifactStore(root) for root in [*own, Path(shared)]]


def law(store: ArtifactStore, config, machine, atom_args, atom: str) -> dict:
    """The verdict on the laws `config`, ATOM's arguments `atom_args` resolved,
    runs under on `machine`, from `LAWS` and `store`, at the head's ATOM digest
    `atom`, a law at another aiter build judged on `machine` pinned to it."""
    model = _file_digest(config.model, "config.json")
    engine, platform = keyed(config), machine_platform(machine)
    stated = keyed_platform(Kind.STEP_LINEAR_LAW, platform)
    prefill = runfile.pd_side(atom_args) == "P"
    found, stacks = [], {}
    for path in sorted([*LAWS.glob("*.json"), *LAWS.glob(f"*.json{XZ}")]):
        held = read_json(path)
        host = held.get("host")
        at = host and _on(held.get("platform"), stated) and host["key"].get("model")
        if at == model and _same(held.get("engine_config"), engine):
            own = runfile.at_own_aiter(machine, held["platform"])
            found.append(_law_file(str(path), held, config, own, atom, prefill))
            found[-1]["run"] = [str(path)] * 2
            stacks[str(path)] = held["platform"][STACK]
    laws = _keyed(store, Kind.STEP_LINEAR_LAW, engine, model=model)
    for key in _newest(store, [k for k in laws if _on(k.values, stated)]):
        where = f"{key.kind} {key.token()} in {store.root}"
        stacks[where] = key.values[STACK]
        if (ran := key.values["source_root"]) != source_root(atom):
            why = f"ran at {ran}, and a store entry is never re-keyed"
            found.append(_verdict("calibrate", 1, f"{where} {why}", law=where))
            continue
        read = {"law": where, "store": str(store.root)}
        try:
            step = runfile.resolve(store, STEP_LINEAR, key.token(), machine, atom_args)
        except ArtifactRefusal as refused:
            if refused.rule is not Rule.INVALIDATED:
                raise
            found.append(_verdict("calibrate", 2, f"{where}: {refused}", **read))
            continue
        own = runfile.at_own_aiter(machine, key.values)
        here = {"model": model, "atom_src": atom}
        here |= keyed_platform(Kind.HOST_LAWS, machine_platform(own))
        hosts = _keyed(store, Kind.HOST_LAWS, engine, **here)
        if not hosts:
            why = (
                f"{where} has no host laws beside it at the head's ATOM digest "
                "keyed by fit_src, their laws' own digest"
            )
            found.append(_verdict("calibrate", 1, why, **read))
            continue
        cpu = compass_run.host_cpu()
        hosts.sort(key=lambda k: (k.values["host_cpu"] != cpu, -_produced(store, k)))
        host = runfile._member(store.read(hosts[0]), "params")
        tokens = [key.token(), hosts[0].token()]
        pair = _pair(store, tokens)
        given = where, step[0], host, config, own, atom, prefill, pair
        found.append(_judged(*given) | read | ({"pair": pair} if pair else {}))
        found[-1]["run"] = tokens
    if not found:
        why = (
            f"no step linear law at its key, model {model}, this engine config and "
            f"platform {stated} at any aiter build, in {store.root}, keyed by "
            f"fit_src, its law's own digest, or in {LAWS}"
        )
        return _verdict("calibrate", 1, why)
    reused = {v["law"]: stacks[v["law"]] for v in found if v["verdict"] == "reuse"}
    if len(builds := set(reused.values())) > 1:
        each = "; ".join(f"{where} at {stack}" for where, stack in reused.items())
        why = (
            f"step linear laws of this engine config reused at {len(builds)} aiter "
            f"builds, and a configuration runs one: {each}"
        )
        return _verdict("refused", 1, why)
    taken = min(found, key=lambda v: PREFERRED.index(v["verdict"]))
    stack = stacks[taken["law"]]
    return taken if stack == stated[STACK] else taken | {STACK: stack}


def readings(store: ArtifactStore, config, machine, law: dict | None) -> dict:
    """The verdict on `config`'s memory readings in `store` on `machine`, else,
    when `config`'s verdict `law` is ``reuse``, in the law files it names to run
    with, as `compass run` reads them: a calibration runs with the store law it
    publishes, which carries none; with no law, as under the step roofline
    alone, in `store` only."""
    reused = law is not None and law["verdict"] == "reuse"
    carried = runfile.carried(law["run"]) if reused else ()
    try:
        read = memory.load(str(store.root), config, machine, 0, carried)
    except ArtifactRefusal as refused:
        stale = refused.rule is Rule.INVALIDATED
        if refused.rule is not Rule.RESOLUTION and not (
            stale and AXIS.findall(str(refused)) == [str(Axis.ATOM_SRC)]
        ):
            raise
        return _verdict("measure", 1, str(refused), held=stale)
    held = (store.directory_for(memory.key_of(config, machine)) / ENTRY_FILE).is_file()
    if why := stale_page_bound(read, config):
        return _verdict("measure", 2, why, held=held)
    where = f"at their key in {store.root}" if held else f"in {read.source}"
    return _verdict("reuse", None, where)


def _law_file(where: str, held: dict, config, machine, atom: str, prefill) -> dict:
    if (ran := held["host"]["key"].get("atom")) != atom:
        why = f"{where} states ATOM digest {ran}, and the head's is {atom}"
        return _verdict("calibrate", 1, why, law=where)
    step = {k: v for k, v in held.items() if k not in runfile.NOT_STEP_LAW}
    return _judged(where, step, held["host"], config, machine, atom, prefill)


def _on(fields, stated: dict) -> bool:
    """Whether `fields`, a law file's platform or a store law's key, state the
    platform `stated`, their software stack apart from its by the aiter build
    alone (`runfile.apart_by_aiter_alone`)."""
    if not isinstance(fields, dict) or not isinstance(fields.get(STACK), str):
        return False
    same = all(fields.get(f) == v for f, v in stated.items() if f != STACK)
    return same and runfile.apart_by_aiter_alone({fields[STACK], stated[STACK]})


def _pair(store: ArtifactStore, tokens: list[str]) -> str | None:
    """The first of `store`'s side pair entries whose ``tokens`` list each of
    `tokens`, by path; None where none does. An entry that is no JSON object
    listing ``tokens`` is refused by name."""
    for path in sorted((store.root / PAIRS).glob("*.json")):
        held = json.loads(path.read_text())
        if not isinstance(held, dict) or not isinstance(held.get("tokens"), list):
            raise ValueError(  # noqa: TRY004 - a refusal, not a wrong argument type
                f"{path} is no side pair entry: it lists no tokens"
            )
        if set(tokens) <= set(held["tokens"]):
            return str(path)
    return None


def _judged(
    where: str, law: dict, host: dict, config, machine, atom: str, prefill, pair=None
) -> dict:
    """The verdict on the step linear law `law` and host laws `host` found at
    `where`, both at the head's key, on any host CPU, the one they timed being
    the one predicted: requirement 1's prefill token-graph buckets, then
    requirements 3 and 4, a side pair's law, one the entry `pair` names, reused
    with each figure past `GATE` reported, then, on a `prefill` instance of a
    P/D deployment, requirement 5."""
    compass_run.refuse_unfitted_law(
        {STEP_LINEAR: law, "machine": machine.echo()}, config
    )
    compass_run.refuse_unfitted_host(host, config, machine_platform(machine))
    buckets = lacking.recorded_buckets(config, machine.value("device.arch"))
    try:
        compass_run.refuse_other_buckets(
            config, buckets, {STEP_LINEAR: law, "host": host}
        )
    except ValueError as refused:
        if (ran := law.get("records_atom")) == atom:
            raise
        ran = f"from ATOM digest {ran}" if ran else "stating no ATOM digest"
        why = f"{where}: {refused}, on records re-keyed {ran}"
        return _verdict("calibrate", 1, why, law=where)
    if rungs := [str(r) for r in uncovered_rungs(law, config)]:
        why = (
            f"{where} has no decode vector for rung{'s' * (len(rungs) > 1)} "
            f"{', '.join(rungs)}, which this configuration schedules"
        )
        return _verdict("calibrate", 3, why, law=where, rungs=rungs)
    past = []
    for of, held in _folded(law):
        if not held.get("figures"):
            why = f"{where} states no cost-accuracy figures{of}"
            return _verdict("calibrate", 4, why, law=where)
        past += [
            (abs(v), f"run {run}, {kind}, {figure} {v:+.2%}{of}")
            for run, kinds in held["figures"].items()
            for kind, figures in kinds.items()
            for figure in GATED
            if (v := figures.get(figure)) is not None and abs(v) > GATE
        ]
    if (not past or pair) and prefill and compass_run.RELAY_TERM not in host:
        why = (
            f"{where}'s host laws hold no {compass_run.RELAY_TERM} term, which only "
            "a record of its side pair times, so a run would charge each relayed "
            "request nothing"
        )
        return _verdict("calibrate", 5, why, law=where)
    if not past:
        return _verdict("reuse", None, where, law=where)
    if pair:
        figures = [figure for _, figure in past]
        why = f"{where}, a side pair's law {pair} names: {'; '.join(figures)}"
        why += f", past {GATE:.0%}, reported"
        return _verdict("reuse", None, why, law=where, figures=figures)
    worst = f"{where}: {max(past)[1]}, past {GATE:.0%}"
    if (ran := law.get("records_atom")) == atom:
        why = f"{worst}, on records run at the head, which a calibration refits alike"
        return _verdict("refused", 4, why, law=where)
    ran = f"from ATOM digest {ran}" if ran else "stating no ATOM digest"
    return _verdict("calibrate", 4, f"{worst}, on records re-keyed {ran}", law=where)


def _folded(law: dict) -> list[tuple[str, dict]]:
    """What of `law` states cost-accuracy figures, each with the words naming
    it: above one pipeline stage, what of each stage's part under ``stages``
    does, as of a law, ``of pipeline stage <k>`` added (`fit.steps`); of a
    law, each of its `sources` with a vector that prices a step, the prefill
    one or a decode one (`step_linear_fit._vector_of`), as ``step_linear_fit
    figures`` folds no other, such as one of host laws alone, ``of source
    <name>``; else the law itself, named by nothing."""
    if stages := law.get("stages"):
        return [
            (f"{of} of pipeline stage {k}", held)
            for k, part in enumerate(stages)
            for of, held in _folded(part)
        ]
    sources = (law.get("sources") or {}).items()
    priced = [
        (f" of source {name}", source)
        for name, source in sources
        if any(v == "prefill" or v.startswith("decode ") for v in source["vectors"])
    ]
    return priced or [("", law)]


def _keyed(store: ArtifactStore, kind: Kind, engine: dict, **fields) -> list[Key]:
    """The keys of `store`'s `kind` entries at `fields` and `engine`
    (`at_key`)."""
    keys = []
    for path in sorted((store.root / kind.value).glob(f"*/{ENTRY_FILE}")):
        key = json.loads(path.read_text())["key"]
        if at_key(kind, key, engine, **fields):
            keys.append(Key.of(kind, **key))
    return keys


def _newest(store: ArtifactStore, keys: list[Key]) -> list[Key]:
    """Of `keys`, `store`'s, in their order, the newest (`_produced`) of those
    at one key but ``fit_src``, the digest of what was fitted."""
    newest = {}
    for key in sorted(keys, key=lambda k: _produced(store, k)):
        newest[tuple(f for f in key.fields if f[0] != "fit_src")] = key
    return [key for key in keys if key in newest.values()]


def _produced(store: ArtifactStore, key: Key) -> float:
    """When `store`'s entry at `key` was published, its ``produced_at``, in
    seconds since the epoch."""
    entry = json.loads((store.directory_for(key) / ENTRY_FILE).read_text())
    when = entry["provenance"]["produced_at"]
    return datetime.datetime.fromisoformat(when).timestamp()


def at_key(kind: Kind, key: dict, engine: dict, **fields) -> bool:
    """Whether `key`, a `kind` key's values, states each of `fields` as given,
    and `engine` as its engine config, less its graph sets; a key lacking a
    field `kind` is keyed by, published before the kind gained it, is not."""
    if not set(KEY_FIELDS[kind]) <= key.keys():
        return False
    theirs = json.loads(key["engine_config"])
    theirs.pop(GRAPHS, None)
    return all(key.get(f) == v for f, v in fields.items()) and _same(theirs, engine)


def _same(there, here: dict) -> bool:
    """Whether `there` is the engine config `here`, as the runner compares one:
    `here` at `there`'s ladder where its own is a prefix of it (`at_ladder`)."""
    return isinstance(there, dict) and not differ(there, at_ladder(here, there), "")


def _verdict(verdict: str, requirement: int | None, reason: str, **more) -> dict:
    return {"verdict": verdict, "requirement": requirement, "reason": reason, **more}
