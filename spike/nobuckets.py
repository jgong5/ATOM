#!/usr/bin/env python3
"""nobuckets.py STORE_COPY: in a copy of a graded store, each entry whose key holds an engine config states
ATOM_TOKEN_GRAPH_SIZES empty (no prefill token-graph buckets) in that config's env, and nothing else changes; no refit.
The entry's key engine_config and fingerprint cell take it, and so does the engine config a law states of itself (a
step law's params engine_config, a host law's params key.engine), each file keeping its JSON layout. spike/laws.sh runs
it on its copy before the tree's scripts/compass/pair/rekey.py re-keys the copy: rekey.py's ENGINE_TERMS sets top-level
fields only, and this one is inside env. Why (the Ruling on #4921, 2026-12-17 03:44 UTC): runs graded before #2904
recorded no buckets, while the measured tree's runner records its default buckets unless the variable is set empty,
and refuses laws that state none; the cell then runs with the variable empty, as graded. Refuses an env holding the
variable at another value, and a file or config string json would rewrite in another layout. Stdlib only.
"""
import json
import sys
from pathlib import Path

NAME = "ATOM_TOKEN_GRAPH_SIZES"
PARAMS = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"
STATED = {"step_linear_law": ("engine_config",), "host_laws": ("key", "engine")}  # as rekey.py's `stated`
COMPACT = {"separators": (",", ":")}  # entry.json's layout; params files take json.dumps's default


def state(config: dict, where) -> dict:
    env = config.setdefault("env", {})
    if env.get(NAME, "") != "":
        sys.exit(f"{where}: env holds {NAME}={env[NAME]!r}")
    env[NAME] = ""
    return config


def restate(text: str, where) -> str:
    """An engine config serialized as the store keys it (sorted keys), with the variable stated."""
    config = json.loads(text)
    if json.dumps(config, sort_keys=True) != text:
        sys.exit(f"{where}: an engine config not in json.dumps's sorted layout")
    return json.dumps(state(config, where), sort_keys=True)


def load(path: Path, layout: dict):
    raw = path.read_text()
    data = json.loads(raw)
    if json.dumps(data, **layout) != raw:
        sys.exit(f"{path}: not in json.dumps's layout {layout}, so a rewrite would change more than {NAME}")
    return data


def main(root: Path) -> None:
    for e in sorted(root.glob("*/*/entry.json")):
        entry = load(e, COMPACT)
        if "engine_config" not in entry["key"]:
            continue
        entry["key"]["engine_config"] = restate(entry["key"]["engine_config"], e)
        for row in entry["fingerprints"].values():
            cell = row["cells"].get("engine_config")
            if cell:
                cell["value"] = restate(cell["value"], e)
        e.write_text(json.dumps(entry, **COMPACT))
        kind, where = e.parent.parent.name, ""
        if kind in STATED:
            p = e.parent / PARAMS
            law = held = load(p, {})
            for name in STATED[kind]:
                held = held[name]
            state(held, p)
            p.write_text(json.dumps(law))
            where = f" and {PARAMS} {'.'.join(STATED[kind])}"
        print(f"{kind} {e.parent.name}: {NAME} empty in key, fingerprint cell{where}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
