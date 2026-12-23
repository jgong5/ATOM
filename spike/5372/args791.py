"""args791.py RUN_JSON SIDE: the store, TP width and ATOM arguments (one a line) a #791 run priced SIDE's steps with.
RUN_JSON is a `compass run` run.json (its argv) or a deploy.sh one (its command: --prefill [--env ...] -- ARGS
--decode -- ARGS --router -- ...); SIDE names a prefill side with `_p`, else the decode side.
"""

import json
import sys

with open(sys.argv[1]) as f:
    run = json.load(f)
side = sys.argv[2]
argv = run.get("command") or run["argv"]
store = argv[argv.index("--store") + 1]
if "command" in run:
    i = argv.index("--", argv.index("--prefill" if "_p" in side else "--decode")) + 1
    ends = [
        k
        for k in range(i, len(argv))
        if argv[k] in ("--prefill", "--decode", "--router")
    ]
    atom = argv[i : ends[0] if ends else len(argv)]
else:
    atom = argv[argv.index("--") + 1 :]
# Server flags the engine's argument parser does not take (the front end's alone).
FRONT = {"--tool-call-parser": 1, "--disable-uvicorn-access-log": 0}
kept, skip = [], 0
for w in atom:
    if skip:
        skip -= 1
    elif w in FRONT:
        skip = FRONT[w]
    else:
        kept.append(w)
atom = kept
print(store)
print(atom[atom.index("-tp") + 1])
print("\n".join(atom))
