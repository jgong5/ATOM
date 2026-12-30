# SPDX-License-Identifier: MIT
"""shares_only.py FILE...: mark a traced run's files (lane.sh, kind trace, TRACE_SHARED=1) as shares only: the run ran on
a shared socket (a one-card lease beside other untimed runs), so its crit.py shares hold and its walls are no timing.
A JSON file (crit.json, post.json, post_c*.json) gets "shares_only" (the note) and, where it has one, its verdict's
"counted" False with the note in "void_why"; crit.txt gets the note as its first line. A missing file is passed over;
marking twice changes nothing. Stdlib only."""

import json
import sys
from pathlib import Path

NOTE = "shared socket: shares only, not wall (a one-card traced run beside other untimed runs; its walls are no timing)"


def main():
    for f in map(Path, sys.argv[1:]):
        if not f.is_file():
            continue
        if f.suffix == ".json":
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict) or d.get("shares_only") == NOTE:
                continue
            d["shares_only"] = NOTE
            v = d.get("verdict")
            if isinstance(v, dict):
                v["counted"] = False
                v["void_why"] = [*(v.get("void_why") or []), NOTE]
            f.write_text(json.dumps(d, indent=1) + "\n")
        else:
            t = f.read_text(errors="replace")
            if not t.startswith("NOTE: " + NOTE):
                f.write_text(f"NOTE: {NOTE}\n{t}")


if __name__ == "__main__":
    main()
