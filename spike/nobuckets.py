"""nobuckets.py STORE: in a copy of a law store (spike/laws.sh's, before rekey.py re-keys it), every entry keyed by an
engine config states ATOM_TOKEN_GRAPH_SIZES "" in that config's env: its key's engine_config, its fingerprint cell and
the config its params state of themselves (a step law's engine_config, a host law's key.engine). Nothing else changes.
For a store whose runs' runner recorded no prefill token graphs (M3.1 TP4's, graded at d8275e336, before #2904), run
with ATOM_TOKEN_GRAPH_SIZES empty: the Ruling on #4923 (and on #4921, whose diagnostic m31_nobuckets.py this follows).
An env holding the variable at another value refuses."""

import json
import sys
from pathlib import Path

VAR = "ATOM_TOKEN_GRAPH_SIZES"


def add(config: dict) -> dict:
    env = config.setdefault("env", {})
    if env.get(VAR, "") != "":
        raise SystemExit(f"refused: env holds {VAR}={env[VAR]!r}")
    env[VAR] = ""
    return config


def main(store: Path) -> None:
    for e in sorted(store.glob("*/*/entry.json")):
        entry = json.loads(e.read_text())
        if "engine_config" not in entry["key"]:
            continue
        entry["key"]["engine_config"] = json.dumps(add(json.loads(entry["key"]["engine_config"])), sort_keys=True)
        for row in entry["fingerprints"].values():
            cell = row["cells"].get("engine_config")
            if cell:
                cell["value"] = json.dumps(add(json.loads(cell["value"])), sort_keys=True)
        e.write_text(json.dumps(entry))
        for p in sorted(e.parent.glob("params.*.json")):
            params = json.loads(p.read_text())
            if "engine_config" in params:
                add(params["engine_config"])
            elif "engine" in params.get("key", {}):
                add(params["key"]["engine"])
            else:
                continue
            p.write_text(json.dumps(params))
        print(f"{VAR} stated empty: {e.parent.relative_to(store)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
