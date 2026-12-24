# SPDX-License-Identifier: MIT
"""k2cmd.py POINT OUT SIDE: one K2 point's recorded sim command, rewritten to the measured tree (stdlib only).

POINT is the point's recorded command as JSON: {"server": [...], "client": [...], "env": {...}, "client_env": {...}},
bare or under "ran" (as pit2/m31pd's point.json holds it). Its deploy.sh is server[0] and its run directory server[1]:
the recorded tree is server[0] less /scripts/compass/deploy.sh. SIDE is server or client (prints the argv), env or
client_env (prints KEY=VALUE words), each word NUL-terminated. Rewrites, from the environment the cell sets:
  - the recorded run directory to OUT, the recorded tree to T;
  - each path IN/k2/paths.json maps (recorded path -> path under IN), and the K2 store (--store) to IN/laws/K2;
  - each law token IN/laws/K2.env maps (OLD=NEW a line, spike/send_floor/k2laws.sh);
  - the record's socket names (GLOO/MORI/NCCL_SOCKET_IFNAME) to lo; a client --duration to SMOKE_S when set;
  - env leaves out ATOMESH (the tree's own router, timed.sh's), COMPASS_STORE_DRAFT_KEYS (HEAD refuses the draft keys
    by name), and the three switches the runs compare (COMPASS_SEND_FLOOR, COMPASS_CA_TAR_CUT, COMPASS_PP_QUIET), which
    the run's setting alone sets (spike/send_floor/queue.sh); client_env's HARNESS_PYTHON is IN's venv.
It refuses a recorded path left in the output, so an input missing from paths.json fails here, not mid-run.
"""

import json
import os
import sys
from pathlib import Path

DEPLOY = "/scripts/compass/deploy.sh"
DROP = ("ATOMESH", "COMPASS_STORE_DRAFT_KEYS", "COMPASS_SEND_FLOOR", "COMPASS_CA_TAR_CUT", "COMPASS_PP_QUIET")
NICS = ("GLOO_SOCKET_IFNAME", "MORI_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME")


def main(point, out, side):
    rec = json.loads(Path(point).read_text())
    rec = rec.get("ran", rec)
    IN, T = os.environ["IN"], os.environ["T"]
    tree, run = rec["server"][0][: -len(DEPLOY)], rec["server"][1]
    assert rec["server"][0].endswith(DEPLOY), rec["server"][0]
    paths = json.loads(Path(IN, "k2", "paths.json").read_text())
    tokens = dict(
        x.split("=", 1) for x in Path(IN, "laws", "K2.env").read_text().split()
    )

    def swap(w):
        if w in paths:
            return str(Path(IN, paths[w]))
        w = tokens.get(w, w)
        return w.replace(run, out).replace(tree, T)

    if side in ("server", "client"):
        words = [swap(w) for w in rec[side]]
        if side == "server":
            words[words.index("--store") + 1] = str(Path(IN, "laws", "K2"))
        elif os.environ.get("SMOKE_S") and "--duration" in words:
            words[words.index("--duration") + 1] = os.environ["SMOKE_S"]
    else:
        env = {
            k: ("lo" if k in NICS else swap(v))
            for k, v in rec.get(side, {}).items()
            if k not in DROP
        }
        if side == "client_env":
            env["HARNESS_PYTHON"] = str(Path(IN, "venv-sim", "bin", "python"))
        words = [f"{k}={v}" for k, v in env.items()]
    left = [w for w in words if tree in w or run in w or any(p in w for p in paths)]
    if left:
        sys.exit(f"k2cmd: recorded paths left in {side}: {left}")
    sys.stdout.write("".join(w + "\0" for w in words))


if __name__ == "__main__":
    main(*sys.argv[1:4])
