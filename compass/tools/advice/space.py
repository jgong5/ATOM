# SPDX-License-Identifier: MIT
"""The space file `compass advice` searches, expanded into candidates and points.

A space file is one JSON object. `expand` reads it and returns its model,
machine, store, frozen commit, workload and SLO, beside ``candidates``, one
per combination of the dimensions' values that no exclusion names, and
``points``, each candidate at each of the workload's concurrencies, in that
order. A candidate is named by its values joined with ``-``, in the
dimensions' order, and takes ``common``'s block and each of its values'
blocks; each instance's arguments are ATOM's, ``--model`` first, and a
point's add each argument that varies with the concurrency, its factor times
the point's concurrency. A candidate whose blocks set ``lmcache_server``
holds those `lmcache server` flags, and each of its points
``lmcache_port``, its own from `LMCACHE_PORTS` in the points' order, so
points started at once each reach their own server. A candidate whose blocks
set ``mooncake_store`` holds that path, the run file's ``mooncake_store``
entry, which every one of its points runs with: each starts a Store of its
own at a port it draws itself. A candidate whose blocks set
``lmcache_offload`` holds that path, the run file's ``lmcache_offload`` entry,
which every one of its points runs with: the tier lives in each rank, with no
address. A candidate's ``deployment`` is ``single``,
``<x>p<y>d``, x prefill and y decode instances, each instance of a side taking
its blocks, or ``pd``, a prefill and a decode side whose numbers of instances
`compass advice` sizes; each point's ``counts`` holds each side's number of
instances, None under ``pd``. A space holding a ``pd`` candidate may leave
``slo`` out, which then reads TTFT p90 at most 5 s. A
P/D candidate whose blocks set ``topology`` holds that file's absolute path, a
relative one joined to the space file's directory: the deployment's
placement, which a fabric term prices. The
space's calibration config, a side pair's, by a config's name in
``scripts/compass/pair/`` or an absolute path, joins the expansion as given,
None when unset, and its
``backend``, what prices each point's steps: `BACKENDS`' first, step linear
laws, when unset, or the step roofline alone, which needs no law.

Every refusal is a ValueError naming the file and the field: an unknown field,
a key given twice in one object, a value of the wrong kind, a backend not in
`BACKENDS`, an lmcache server's ``--host`` or ``--port``; contradictory values,
two blocks of one candidate that set an argument, a variable, an lmcache server
flag, a departure's reason, its basis, its deployment, its Store's entry, its
offload entry or its topology apart, or an argument both fixed and varying with
the concurrency; a candidate that names no basis; a single-node candidate given
a side or a topology; a ``pd`` candidate given a topology or on a workload
whose ``select`` is not ``agentx``; ``per_concurrency`` on a shape with more
than one instance of a side, or on ``pd``; a space with no ``slo`` and no
``pd`` candidate; an empty expansion; and more offloading points than
`LMCACHE_PORTS` holds. An excluded combination is never judged.
"""

import itertools
import json
import re
from pathlib import Path

from compass.engines.atom.run import STEP_LINEAR, STEP_ROOFLINE

#: What may price each point's steps, by its run-file key, the default first.
BACKENDS = (STEP_LINEAR, STEP_ROOFLINE)
#: A dimension's or a value's name; a candidate's joins its values with "-".
NAME = re.compile(r"[A-Za-z0-9_.]+")
FLAG = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")
VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
COMMIT = re.compile(r"[0-9a-f]{7,40}")
#: `client.sh`'s ``--traces A-B`` or ``--agentx``.
SELECT = re.compile(r"(0|[1-9][0-9]*)-(0|[1-9][0-9]*)|agentx")
#: A P/D deployment's shape: x prefill and y decode instances, each count a
#: positive integer with no leading zero.
SHAPE = re.compile(r"([1-9][0-9]*)p([1-9][0-9]*)d")
#: A P/D deployment's sides.
PD_SIDES = ("prefill", "decode")
#: What a block sets for one instance, and what it sets for the candidate.
SIDE = ("args", "env", "per_concurrency")
BLOCK = (
    *SIDE,
    "basis",
    "deployment",
    "departures",
    "lmcache_offload",
    "lmcache_server",
    "mooncake_store",
    "topology",
    *PD_SIDES,
)
#: The run file's entries a block names by an absolute path, one a candidate.
ENTRIES = ("lmcache_offload", "mooncake_store")
#: The `lmcache server` flags `compass advice` sets itself: its address.
LMCACHE_OWNED = ("--host", "--port")
#: Each offloading point's lmcache server port, by its order among them: from
#: lmcache's default up, below the ports `compass run` and `deploy.sh` draw a
#: server's from (`drive.serve.SERVE_PORTS`, `DEPLOY_PORTS`).
LMCACHE_PORTS = range(5555, 10000)


def expand(path) -> dict:
    """The space file at `path`, expanded."""
    where = str(path)
    space = _read(Path(path))
    _check(space, where)
    dims = space["dimensions"]
    kept = []
    for values in itertools.product(*dims.values()):
        chosen = dict(zip(dims, values))
        if not any(ex.items() <= chosen.items() for ex in space.get("exclude", [])):
            kept.append(chosen)
    if not kept:
        raise ValueError(
            f"{where}: the exclusions remove every combination of the dimensions, "
            "so it expands to no candidate"
        )
    common = [("common", space.get("common", {}))]
    candidates = [
        _candidate(
            chosen,
            common + [(f"dimensions.{d}.{v}", dims[d][v]) for d, v in chosen.items()],
            space["model"],
            where,
        )
        for chosen in kept
    ]
    sized = next((c["name"] for c in candidates if c["deployment"] == "pd"), None)
    if sized and (select := space["workload"]["select"]) != "agentx":
        raise ValueError(
            f"{where}: candidate {sized} is pd, sized on AgentX sessions, and "
            f"workload.select is {select}, not agentx"
        )
    if "slo" not in space:
        if not sized:
            raise ValueError(
                f"{where}: no 'slo', which only a space holding a pd candidate "
                "leaves out"
            )
        # A sized search's default: TTFT p90 at most 5 s, no interactivity bound.
        space["slo"] = {"max_ttft_p90_s": 5}
    points = [
        _point(candidate, n)
        for candidate in candidates
        for n in space["workload"]["concurrency"]
    ]
    named = {candidate["name"]: candidate for candidate in candidates}
    offloading = [p for p in points if "lmcache_server" in named[p["candidate"]]]
    if len(offloading) > len(LMCACHE_PORTS):
        raise ValueError(
            f"{where}: {len(offloading)} points offload to an lmcache server, each "
            f"on its own port, and {len(LMCACHE_PORTS)} ports from "
            f"{LMCACHE_PORTS.start} are compass advice's"
        )
    for point, port in zip(offloading, LMCACHE_PORTS):
        point["lmcache_port"] = port
    given = (
        "model",
        "machine",
        "store",
        "commit",
        "calibration_config",
        "workload",
        "slo",
    )
    return {
        "space": str(Path(path).resolve()),
        **{field: space.get(field) for field in given},
        "backend": space.get("backend", BACKENDS[0]),
        "candidates": candidates,
        "points": points,
    }


def _point(candidate: dict, n: int) -> dict:
    """`candidate` at concurrency `n`: each argument varying with the
    concurrency is its factor times `n`."""
    instances = {}
    for side, one in candidate["instances"].items():
        scaled = [w for f, k in one["per_concurrency"].items() for w in (f, str(k * n))]
        instances[side] = {"args": one["args"] + scaled, "env": one["env"]}
    name = candidate["name"]
    return {
        "name": f"{name}-c{n}",
        "candidate": name,
        "concurrency": n,
        "counts": _counts(candidate["deployment"]),
        "instances": instances,
    }


def _read(path: Path) -> dict:
    def unique(pairs):
        keys = [key for key, _ in pairs]
        if twice := next((k for k in keys if keys.count(k) > 1), None):
            raise ValueError(f"{path}: {twice!r} is given twice in one object")
        return dict(pairs)

    try:
        return json.loads(path.read_text(), object_pairs_hook=unique)
    except json.JSONDecodeError as bad:
        raise ValueError(f"{path}: not JSON: {bad}") from bad


def _candidate(chosen: dict, blocks: list, model: str, where: str) -> dict:
    name = "-".join(chosen.values())
    # A relative topology is joined to the space file's directory.
    here, where = Path(where).resolve().parent, f"{where}: candidate {name}"
    once, departures, server = {}, {}, {}
    for source, block in blocks:
        for field in ("basis", "deployment", *ENTRIES, "topology"):
            if field in block:
                value = block[field]
                value = str(here / value) if field == "topology" else value
                _put(once, field, value, f"{field} {value}", source, where)
        for flag, value in block.get("lmcache_server", {}).items():
            # As lmcache's parser reads it: --no-x is the flag --x.
            words = (flag,) if value is True else (flag, str(value))
            key = flag[2:].removeprefix("no-")
            _put(server, key, words, " ".join(words), f"{source}.lmcache_server", where)
        for what, reason in block.get("departures", {}).items():
            key = what  # a variable's name
            if what.startswith("--"):  # an argument, as ATOM's parser reads it
                flag, (what,) = _argument(what, True)
                key = f"--{flag}"
            shown = f"{what} departs: {reason}"
            _put(departures, key, (what, reason), shown, source, where)
    if "basis" not in once:
        raise ValueError(f"{where} names no ATOM basis: give it to common or a value")
    deployment = once.get("deployment", ("single",))[0]
    for source, block in blocks if deployment == "single" else ():
        if side := next((s for s in PD_SIDES if s in block), None):
            raise ValueError(
                f"{where} is single-node, and {source} gives it a {side} side"
            )
        if "topology" in block:
            raise ValueError(
                f"{where} is single-node, and {source} gives it a topology"
            )
    if deployment == "pd" and "topology" in once:
        raise ValueError(
            f"{where} is pd, and {once['topology'][1]} gives it a topology: a "
            "placement of counts compass advice sizes"
        )
    counts = _counts(deployment)
    sides = counts or PD_SIDES
    instances = {side: _instance(side, blocks, model, where) for side in sides}
    many = not counts or max(counts.values()) > 1
    for side, one in instances.items() if many else ():
        if scaled := next(iter(one["per_concurrency"]), None):
            runs = "runs" if counts else "may run, as compass advice sizes it,"
            raise ValueError(
                f"{where}: {deployment} {runs} more than one instance of a side and "
                f"takes no per_concurrency, but its {side} side sets {scaled} "
                "per_concurrency: on a side of more than one instance, each instance "
                "would take the factor times the whole concurrency, not its share, so "
                "the shape takes it on no side"
            )
    candidate = {
        "name": name,
        "values": chosen,
        "deployment": deployment,
        "basis": once["basis"][0],
        "departures": dict(value for value, *_ in departures.values()),
        "instances": instances,
    }
    if server:
        candidate["lmcache_server"] = [
            w for words, *_ in server.values() for w in words
        ]
    for field in (*ENTRIES, "topology"):
        if field in once:
            candidate[field] = once[field][0]
    return candidate


def _counts(deployment: str) -> dict | None:
    """Each side's number of instances under `deployment`; None under ``pd``,
    whose counts compass advice sizes."""
    if deployment == "single":
        return {"server": 1}
    if deployment == "pd":
        return None
    x, y = SHAPE.fullmatch(deployment).groups()
    return {"prefill": int(x), "decode": int(y)}


def _instance(side: str, blocks: list, model: str, where: str) -> dict:
    args, env, scaled = {}, {}, {}
    _put(args, "model", ("--model", model), f"--model {model}", "model", where)
    for source, block in blocks:
        for part, at in ((block, source), (block.get(side, {}), f"{source}.{side}")):
            for flag, value in part.get("args", {}).items():
                key, words = _argument(flag, value)
                _put(args, key, words, " ".join(words), at, where)
            for var, value in part.get("env", {}).items():
                _put(env, var, str(value), f"{var}={value}", at, where)
            for flag, factor in part.get("per_concurrency", {}).items():
                key, (spelled, _) = _argument(flag, factor)
                shown = f"{spelled} {factor}x the concurrency"
                _put(scaled, key, (spelled, factor), shown, at, where)
    if both := next((key for key in scaled if key in args), None):
        (_, fixed, was), (_, varied, shown) = args[both], scaled[both]
        raise ValueError(f"{where}: {was} in {fixed}, but {shown} in {varied}")
    return {
        "args": [word for words, *_ in args.values() for word in words],
        "env": {var: value for var, (value, *_) in env.items()},
        "per_concurrency": dict(value for value, *_ in scaled.values()),
    }


def _argument(flag: str, value) -> tuple[str, tuple]:
    """`flag`'s identity as ATOM's parser reads it, ``--a_b`` and ``--a-b``
    one flag and ``--no-x`` the flag ``--x``, and its words."""
    name = flag[2:].replace("_", "-")
    words = ("--" + name,) if value is True else ("--" + name, str(value))
    return name.removeprefix("no-"), words


def _put(table: dict, key: str, value, shown: str, source: str, where: str) -> None:
    """`table[key]` is `value`, shown as `shown`, which `source` sets, unless
    another source set it apart."""
    if key in table and table[key][0] != value:
        _, by, was = table[key]
        raise ValueError(f"{where}: {was} in {by}, but {shown} in {source}")
    table.setdefault(key, (value, source, shown))


def _check(space: dict, where: str) -> None:
    need = ("model", "machine", "store", "workload", "dimensions")
    given = ("commit", "calibration_config", "backend", "slo", "common", "exclude")
    _object(where, space, need, given)
    _is(f"{where}: model", _text(space["model"]), "a model directory or name")
    machine = _object(
        f"{where}: machine", space["machine"], ("device", "ptl"), ("stack", "network")
    )
    for field, value in machine.items():
        _is(f"{where}: machine.{field}", _text(value), "a string")
    _is(
        f"{where}: machine.ptl",
        machine["ptl"] in ("enabled", "disabled"),
        "enabled or disabled",
    )
    _is(f"{where}: store", _absolute(space["store"]), "an absolute path")
    if "commit" in space:
        commit = space["commit"]
        ok = isinstance(commit, str) and COMMIT.fullmatch(commit)
        _is(f"{where}: commit", ok, "a commit's hash, 7 to 40 hex digits")
    if "calibration_config" in space:
        given = space["calibration_config"]
        ok = _absolute(given) or isinstance(given, str) and NAME.fullmatch(given)
        what = "a config's name in scripts/compass/pair/ or an absolute path"
        _is(f"{where}: calibration_config", ok, what)
    if "backend" in space:
        _is(f"{where}: backend", space["backend"] in BACKENDS, " or ".join(BACKENDS))
    at = f"{where}: workload"
    workload = _object(
        at, space["workload"], ("traces", "select", "concurrency"), ("duration_s",)
    )
    _is(f"{at}.traces", _absolute(workload["traces"]), "an absolute path")
    select = workload["select"]
    picked = isinstance(select, str) and SELECT.fullmatch(select)
    ok = picked and (select == "agentx" or int(picked[1]) <= int(picked[2]))
    _is(f"{at}.select", ok, "A-B, A at most B, or agentx")
    concurrency = workload["concurrency"]
    ok = isinstance(concurrency, list) and all(_count(n) for n in concurrency)
    _is(f"{at}.concurrency", ok, "a list of positive integers")
    if not concurrency:
        raise ValueError(f"{at}.concurrency lists none, so it expands to no point")
    if twice := next((n for n in concurrency if concurrency.count(n) > 1), None):
        raise ValueError(f"{at}.concurrency lists {twice} twice")
    if "duration_s" in workload:
        _is(f"{at}.duration_s", _count(workload["duration_s"]), "a positive integer")
    bounds = ("min_interactivity_p90", "max_ttft_p90_s")
    slo = _object(f"{where}: slo", space.get("slo", {}), (), bounds)
    for field, value in slo.items():
        _is(f"{where}: slo.{field}", _number(value) and value > 0, "a positive number")
    _block(f"{where}: common", space.get("common", {}))
    dims = space["dimensions"]
    _is(f"{where}: dimensions", isinstance(dims, dict), "an object")
    if not dims:
        raise ValueError(
            f"{where}: dimensions names none, so it expands to no candidate"
        )
    for dim, values in dims.items():
        _name(f"{where}: dimensions", dim)
        _is(f"{where}: dimensions.{dim}", isinstance(values, dict), "an object")
        if not values:
            raise ValueError(
                f"{where}: dimensions.{dim} has no value, so it expands to no candidate"
            )
        for value, block in values.items():
            _name(f"{where}: dimensions.{dim}", value)
            _block(f"{where}: dimensions.{dim}.{value}", block)
    exclude = space.get("exclude", [])
    _is(f"{where}: exclude", isinstance(exclude, list), "a list")
    for i, excluded in enumerate(exclude):
        _is(f"{where}: exclude[{i}]", isinstance(excluded, dict), "an object")
        for dim, value in excluded.items():
            if dim not in dims:
                raise ValueError(f"{where}: exclude[{i}]: unknown dimension {dim!r}")
            if not isinstance(value, str) or value not in dims[dim]:
                raise ValueError(f"{where}: exclude[{i}]: {dim} has no value {value!r}")


def _block(where: str, block, sides: bool = True) -> None:
    block = _object(where, block, (), BLOCK if sides else SIDE)
    _flags(f"{where}.args", block.get("args", {}))
    at = f"{where}.lmcache_server"
    flags = _flags(at, block.get("lmcache_server", {}))
    if owned := next((flag for flag in flags if flag in LMCACHE_OWNED), None):
        raise ValueError(
            f"{at}: {owned} is compass advice's, which gives each point its own "
            "lmcache server address"
        )
    for var, value in _map(f"{where}.env", block.get("env", {})).items():
        _is(f"{where}.env: {var!r}", VARIABLE.fullmatch(var), "a variable's name")
        ok = _number(value) or isinstance(value, str)
        _is(f"{where}.env.{var}", ok, "a string or a number")
    at = f"{where}.per_concurrency"
    for flag, factor in _map(at, block.get("per_concurrency", {})).items():
        _is(f"{at}: {flag!r}", FLAG.fullmatch(flag), "a long flag, --name")
        _is(f"{at}.{flag}", _count(factor), "a positive integer factor")
    if "basis" in block:
        _is(f"{where}.basis", _text(block["basis"]), "a recipe, as a string")
    for entry in ENTRIES:
        if entry in block:
            ok = _absolute(block[entry])
            _is(f"{where}.{entry}", ok, "its entry file's absolute path")
    if "topology" in block:
        what = "its topology file's path, absolute or relative to the space file"
        _is(f"{where}.topology", _text(block["topology"]), what)
    if "deployment" in block:
        shape = block["deployment"]
        ok = shape in ("single", "pd") or _text(shape) and SHAPE.fullmatch(shape)
        _is(
            f"{where}.deployment",
            ok,
            "single or <x>p<y>d, x and y positive integers with no leading zero, or pd",
        )
    at = f"{where}.departures"
    for what, reason in _map(at, block.get("departures", {})).items():
        ok = FLAG.fullmatch(what) or VARIABLE.fullmatch(what)
        _is(f"{at}: {what!r}", ok, "a long flag, --name, or a variable's name")
        _is(f"{at}.{what}", _text(reason), "its reason, as a string")
    for side in PD_SIDES:
        if side in block:
            _block(f"{where}.{side}", block[side], sides=False)


def _flags(where: str, given) -> dict:
    """`given`, each long flag to its value, a string, a number, or true for a
    bare flag."""
    for flag, value in _map(where, given).items():
        _is(f"{where}: {flag!r}", FLAG.fullmatch(flag), "a long flag, --name")
        ok = value is True or _number(value) or isinstance(value, str)
        _is(f"{where}.{flag}", ok, "a string, a number, or true for a bare flag")
    return given


def _object(where: str, given, required: tuple, optional: tuple) -> dict:
    _map(where, given)
    if unknown := next((f for f in given if f not in (*required, *optional)), None):
        fields = ", ".join((*required, *optional))
        raise ValueError(f"{where}: unknown field {unknown!r}; the fields are {fields}")
    if missing := next((f for f in required if f not in given), None):
        raise ValueError(f"{where}: no {missing!r}")
    return given


def _name(where: str, name: str) -> None:
    if not NAME.fullmatch(name):
        raise ValueError(f"{where}: {name!r} is not a name of letters, digits, . and _")


def _map(where: str, given) -> dict:
    _is(where, isinstance(given, dict), "an object")
    return given


def _is(where: str, ok, what: str) -> None:
    if not ok:
        raise ValueError(f"{where} takes {what}")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _text(value) -> bool:
    return isinstance(value, str) and value != ""


def _absolute(value) -> bool:
    return _text(value) and Path(value).is_absolute()
