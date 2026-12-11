# SPDX-License-Identifier: MIT
"""write_pair.py OUT CONFIG STORE PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST

A side pair's calibration OUT's pair.json, written into STORE as pairs/<OUT's name>.json, beside its kinds' entries and
read by none of them (`atom/compass/drive/reuse.py` reads its `tokens`):

- `tokens`: the four laws' tokens as given, each side's step linear law then its host laws, prefill first; each names
  one entry of its kind in STORE.
- `run_switches`: CONFIG's `run_switches`, then COMPASS_HTTP_ADMIT, COMPASS_HARNESS_AIPERF_START and COMPASS_P_WAKE
  naming the pair's params, OUT/params/admit.json, aiperf_start.json and p_wake.json, by absolute path.
- `covered`: each side's covered load, the most requests a point its fits read (CONFIG's `fits`) held in flight, its
  client's concurrency, as the point's client run export states it.
- `config`: CONFIG; `records`: OUT/<record> for each record a fit or a params fit of CONFIG reads; by absolute path.

Refuses a token that names no one entry of its kind, a params file OUT lacks, a run switch that is no COMPASS_ variable
set to a string or sets one of the params, a record OUT lacks, a client run that states no concurrency, and an entry
already at that name holding another pair. Stdlib only.
"""

import json
import re
import sys
from pathlib import Path

USAGE = "usage: write_pair.py OUT CONFIG STORE PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST"
#: Each switch naming a params file in OUT/params/, as the params fits write them.
PARAMS = {
    "COMPASS_HTTP_ADMIT": "admit.json",
    "COMPASS_HARNESS_AIPERF_START": "aiperf_start.json",
    "COMPASS_P_WAKE": "p_wake.json",
}
#: Each token's kind of entry, in the order the tokens are given.
KINDS = ("step_linear_law", "host_laws") * 2
CONCURRENCY = "phases.profiling.concurrency"


def refuse(why):
    sys.exit(f"refused: {why}")


def points(fits):
    """(record, point) of each run a side's fits read, its config `*_runs`."""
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


if len(sys.argv) != 8:
    sys.exit(USAGE)
out, config, store = (Path(a).resolve() for a in sys.argv[1:4])
tokens = sys.argv[4:]
for token, kind in zip(tokens, KINDS):
    if len(list((store / kind).glob(f"*{token}/entry.json"))) != 1:
        refuse(f"{store} holds no one {kind} entry ending in {token}")
pair = json.loads(config.read_text())
switches = pair["run_switches"]
if bad := [
    k
    for k, v in switches.items()
    if not re.fullmatch(r"COMPASS_[A-Z0-9_]+", k) or not isinstance(v, str)
]:
    refuse(f"{config}'s run_switches {bad} are no COMPASS_ variables set to a string")
if both := sorted(set(switches) & set(PARAMS)):
    refuse(f"{config}'s run_switches set {both}, which name the pair's params")
for switch, name in PARAMS.items():
    if not (path := out / "params" / name).is_file():
        refuse(f"no {path}")
    switches = switches | {switch: str(path)}
fits, params = pair["fits"], pair["params"]
read = {record for kinds in fits.values() for record, _ in points(kinds)}
read |= {
    *params["admit"]["runs"],
    *params["loop"]["runs"],
    *params["aiperf_start"]["runs"],
    *params["p_wake"]["records"],
}
if missing := sorted(r for r in read if not (out / r / "real").is_dir()):
    refuse(f"{out} holds no record {missing}")
covered = {
    side: max(concurrency(out, *p) for p in points(kinds))
    for side, kinds in fits.items()
}
entry = {
    "tokens": tokens,
    "run_switches": switches,
    "covered": covered,
    "config": str(config),
    "records": {r: str(out / r) for r in sorted(read)},
}
path, text = store / "pairs" / f"{out.name}.json", json.dumps(entry, indent=1) + "\n"
if path.exists() and path.read_text() != text:
    refuse(f"{path} exists and holds another pair")
path.parent.mkdir(exist_ok=True)
(tmp := path.with_suffix(".tmp")).write_text(text)
tmp.replace(path)
print(path, "written")
