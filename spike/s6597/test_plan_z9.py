# SPDX-License-Identifier: MIT
"""test_plan_z9.py: the new table's timing tree hpsnz9 (hpsnc9's code e599cfb0a9, OFFLOAD_PROFILE off) in this kit
(stdlib only; python3 -B -I test_plan_z9.py, in the git clone): plans/tasks_z9.txt (its eight points in ctrix's order,
tasks_m8's timeouts), plans/ident_z9k.txt (c16, c64, c120 under all six checks, each paired with its timed task), the
registry (trees.tsv, the version letter z judged as a), keep_profile_trees.txt (hpsnc9 on, hpsnz9 not) and
node/profile.sh's want_profile (hpsnz9 off, hpsnc9 on), and the estimate lane.sh gives it. "N/N pass".
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE / "node")
)  # ident_cmp, task_verdict: python3 -I leaves these off sys.path
sys.dont_write_bytecode = True
import ident_cmp
import task_verdict

SHA = "e599cfb0a9b2e139130c11add79656ac71fda74e"
ok, n = 0, 0


def check(cond, what):
    global ok, n
    n += 1
    ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {what}")


def lines(name):
    return [
        x.split()
        for x in (HERE / "plans" / name).read_text().splitlines()
        if x.strip() and not x.startswith("#")
    ]


def bash(script, **env):
    e = {k: v for k, v in os.environ.items() if k != "KEEP_PROFILE_TREES"}
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**e, **env},
        check=False,
    ).stdout.strip()


# --- plans/tasks_z9.txt -----------------------------------------------------------------------------------------------
t = lines("tasks_z9.txt")
m8 = {x[1]: x[4] for x in lines("tasks_m8.txt")}
check(
    re.match(r"^tasks[a-z0-9_]*\.txt$", "tasks_z9.txt") is not None,
    "1a. tasks_z9.txt is a name drive.sh's tasks step takes",
)
check(
    [x[1] for x in t] == ["c120", "c140", "c128", "c64", "c256", "c16", "c1"],
    "1b. its eight points (the c120 server first), ctrix's order",
)
check(
    all(
        len(x) == 5
        and x[0] == "timed"
        and x[2] == "hpsnz9"
        and x[3] == f"HP_c{int(x[1][1:]):03d}_z9t1"
        for x in t
    ),
    "1c. each a timed task of hpsnz9, tagged HP_c<NNN>_z9t1, no seed word (seed 1)",
)
check(
    all(x[4] == m8[x[1]] for x in t),
    f"1d. timeouts as tasks_m8's ({', '.join(f'{x[1]} {x[4]}' for x in t)})",
)
check(
    all(
        task_verdict.TASK.match(x[3])
        and task_verdict.TASK.match(x[3]).group(2)
        + task_verdict.TASK.match(x[3]).group(3)
        == "z9"
        for x in t
    ),
    "1e. task_verdict reads each tag as version z, batch 9 (its --all regeneration: tree hpsnz9)",
)

# --- plans/ident_z9k.txt ----------------------------------------------------------------------------------------------
CHECKS = [
    "COMPASS_KV_STOP_CHECK=1",
    "COMPASS_DRY_POLL_CHECK=1",
    "COMPASS_KV_PROJ_CHECK=1",
    "COMPASS_PP_FLUSH_CHECK=1",
    "COMPASS_SPANS_CHECK=1",
    "COMPASS_AGG_CHECK=1",
]
k = lines("ident_z9k.txt")
check(
    re.match(r"^ident[a-z0-9_]*\.txt$", "ident_z9k.txt") is not None,
    "2a. ident_z9k.txt is a name ident.sh takes (IDENT_PLAN)",
)
check(
    [x[:7] for x in k]
    == [
        ["1", "ident", "c16", "hpsnz9", "HP_c016_z9r1", "3600", "always"],
        ["2", "ident", "c64", "hpsnz9", "HP_c064_z9r1", "5400", "always"],
        ["3", "ident", "c120", "hpsnz9", "HP_c120_z9r1", "21600", "always"],
    ],
    "2b. c16, c64, c120 on hpsnz9, as ident_m8k's items (ID KIND POINT TREE TAG TIMEOUT_S COND)",
)
check(all(x[7:] == CHECKS for x in k), "2c. each under all six checks")
check(
    all(x[4][:-2] + "t" + x[4][-1] in {y[3] for y in t} for x in k),
    "2d. each repeat paired with a timed task of tasks_z9 (HP_c<NNN>_z9r1 -> _z9t1)",
)
items = ident_cmp.plan(HERE / "plans" / "ident_z9k.txt")
check(len(items) == 3, f"2e. ident_cmp.plan reads its 3 items ({len(items)})")

# --- the registry -----------------------------------------------------------------------------------------------------
check(
    ident_cmp.TREE_SHAS.get("hpsnz9") == SHA
    and ident_cmp.TREE_SHAS.get("hpsnc9") == SHA,
    "3a. trees.tsv: hpsnz9 and hpsnc9, both e599cfb0a9",
)
check(
    bool(ident_cmp.PATH_A.match("hpsnz9"))
    and task_verdict.version("hpsnz9") == "without_6233",
    "3b. hpsnz9 is a path-A tree judged as a (without #6233: identity to the old snapshot required)",
)

# --- the keep list and want_profile -----------------------------------------------------------------------------------
keep = (HERE / "keep_profile_trees.txt").read_text().split()
check(
    "hpsnc9" in keep and "hpsnz9" not in keep,
    "4a. keep_profile_trees.txt: hpsnc9 on it, hpsnz9 not",
)
with tempfile.TemporaryDirectory() as b:
    for tree in (
        "hpsnz9",
        "hpsnc9",
    ):  # both staged with a cell that drops it would be laid out so
        c = Path(b) / "tree" / tree / "ATOM" / "spike" / "cells"
        c.mkdir(parents=True)
        (c / "HPP.sh").write_text((HERE / "cells" / "HPP.sh").read_text())
    want = {
        tree: bash(
            f'. "$V/node/profile.sh"; want_profile {tree} timed', V=str(HERE), B=b
        )
        for tree in ("hpsnz9", "hpsnc9")
    }
    hand = {
        tree: bash(
            f'. "$V/node/profile.sh"; keeps_profile {tree} && echo keep || echo none',
            V=str(HERE),
            B=b,
        )
        for tree in ("hpsnz9", "hpsnc9")
    }
check(
    want == {"hpsnz9": "off", "hpsnc9": "on"}
    and hand == {"hpsnz9": "none", "hpsnc9": "keep"},
    f"4b. want_profile: hpsnz9 off (its timed runs get no HPP_KEEP_OFFLOAD_PROFILE), hpsnc9 on ({want})",
)

# --- lane.sh's estimate -----------------------------------------------------------------------------------------------
lane = (HERE / "node" / "lane.sh").read_text()
a = lane.index("est() {")
est = lane[a : lane.index("\n}\n", a) + 3]
col4 = {
    x.split("\t")[0]: x.split("\t")[3]
    for x in (HERE / "est.tsv").read_text().splitlines()
    if x and not x.startswith("#")
}
got = bash(f"{est}est c120 hpsnz9 timed", V=str(HERE))
check(
    got == col4["c120"],
    f"5. lane.sh's estimate of hpsnz9's c120: est.tsv's column 4, as hpsnm8's ({got} min)",
)
print(f"{ok}/{n} pass")
sys.exit(ok != n)
