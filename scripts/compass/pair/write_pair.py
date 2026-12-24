# SPDX-License-Identifier: MIT
"""PYTHONPATH=$T write_pair.py OUT CONFIG STORE PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST

A side pair's calibration OUT's pair.json, written into STORE as pairs/<OUT's name>.json, beside its kinds' entries and
read by none of them (`compass/engines/atom/drive/reuse.py` reads its `tokens`):

- `tokens`: the four laws' tokens as given, each side's step linear law then its host laws, prefill first; each names
  one entry of its kind in STORE, keyed by that token (`ArtifactStore.key_from_token`).
- `run_switches`: CONFIG's `run_switches`, then, where CONFIG has `params`, COMPASS_HTTP_ADMIT,
  COMPASS_HARNESS_AIPERF_START and COMPASS_P_WAKE naming the pair's params, OUT/params/admit.json, aiperf_start.json and
  p_wake.json, by absolute path.
- `covered`: each side's covered load, the most requests a point CONFIG's `fits` name for that side held in flight,
  its client's concurrency, as the point's client run export states it.
- `config`: CONFIG; `records`: OUT/<record> for each record a fit or a params fit of CONFIG reads; by absolute path.

Refuses a token that names no entry of its kind keyed by it, a params file OUT lacks where CONFIG has `params`, a run switch that is no switch
`compass.engines.atom.run` reads (`RUN_SWITCHES`) set to a string or sets one of the params, a record OUT lacks, a client run
that states no concurrency, and an entry already at that name holding another pair. $T is the tree whose store and
switches it reads. `pair` and `write` are this writer for `rekey.py --pair` too, whose params are the tree's named ones.
"""

import json
import sys
from pathlib import Path

from compass.cost.artifacts import ArtifactRefusal, Kind
from compass.cost.artifacts.store import ArtifactStore
from compass.engines.atom.run import RUN_SWITCHES

USAGE = "usage: write_pair.py OUT CONFIG STORE PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST"
#: Each switch naming a params file in OUT/params/, as the params fits write them.
PARAMS = {
    "COMPASS_HTTP_ADMIT": "admit.json",
    "COMPASS_HARNESS_AIPERF_START": "aiperf_start.json",
    "COMPASS_P_WAKE": "p_wake.json",
}
#: Each token's kind of entry, in the order the tokens are given.
KINDS = (Kind.STEP_LINEAR_LAW, Kind.HOST_LAWS) * 2
CONCURRENCY = "phases.profiling.concurrency"


def refuse(why):
    sys.exit(f"refused: {why}")


def points(fits):
    """(record, point) of each run a side's fits name, its config `*_runs`."""
    for fit in fits.values():
        for key, runs in fit.items():
            if key.endswith("_runs"):
                yield from (
                    (record, point) for record, ps in runs.items() for point in ps
                )


def concurrency(out, record, point):
    export = out / record / point / "artifacts" / "client_run.json"
    load = json.loads(export.read_text()).get("arguments", {}).get(CONCURRENCY)
    if not isinstance(load, int):
        refuse(f"{export} states no {CONCURRENCY}")
    return load


def pair(out, config, store, tokens, params=None) -> dict:
    """The pair entry of OUT's records, CONFIG and STORE's four `tokens`; `params`, each of PARAMS' switches to its
    value, in place of OUT/params/'s files, which a CONFIG without `params` has none of.
    """
    for token, kind in zip(tokens, KINDS):
        try:
            ArtifactStore(store).key_from_token(kind, token)
        except ArtifactRefusal as refused:
            refuse(f"{token} names no {kind.value} entry of {store}: {refused}")
    cfg = json.loads(config.read_text())
    switches = cfg["run_switches"]
    if bad := [
        k
        for k, v in switches.items()
        if k not in RUN_SWITCHES or not isinstance(v, str)
    ]:
        refuse(f"{config}'s run_switches {bad} are no run switches set to a string")
    if both := sorted(set(switches) & set(PARAMS)):
        refuse(f"{config}'s run_switches set {both}, which name the pair's params")
    if params is None:
        params = {}
        for switch, name in PARAMS.items() if "params" in cfg else ():
            if not (path := out / "params" / name).is_file():
                refuse(f"no {path}")
            params[switch] = str(path)
    switches = switches | params
    fits = cfg["fits"]
    read = {record for kinds in fits.values() for record, _ in points(kinds)}
    if "params" in cfg:
        given = cfg["params"]
        read |= {
            *given["admit"]["runs"],
            *given["loop"]["runs"],
            *given["aiperf_start"]["runs"],
            *given["p_wake"]["records"],
        }
    if missing := sorted(r for r in read if not (out / r / "real").is_dir()):
        refuse(f"{out} holds no record {missing}")
    covered = {
        side: max(concurrency(out, *p) for p in points(kinds))
        for side, kinds in fits.items()
    }
    return {
        "tokens": tokens,
        "run_switches": switches,
        "covered": covered,
        "config": str(config),
        "records": {r: str(out / r) for r in sorted(read)},
    }


def write(store, name, entry) -> Path:
    """`entry` as STORE's pairs/<name>.json; refused where another pair is there."""
    path, text = store / "pairs" / f"{name}.json", json.dumps(entry, indent=1) + "\n"
    if path.exists() and path.read_text() != text:
        refuse(f"{path} exists and holds another pair")
    path.parent.mkdir(exist_ok=True)
    (tmp := path.with_suffix(".tmp")).write_text(text)
    tmp.replace(path)
    return path


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit(USAGE)
    out, config, store = (Path(a).resolve() for a in sys.argv[1:4])
    print(write(store, out.name, pair(out, config, store, sys.argv[4:])), "written")
