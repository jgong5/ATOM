# SPDX-License-Identifier: MIT
"""test_task_verdict.py: node/task_verdict.py on stub posts (stdlib only; python3 -B -I test_task_verdict.py).

The review's must-fixes of v11b: a c160 segment (whose post carries no hashes) takes its server run's identity, store
state and void, for timed tasks and repeats alike; c140 is identical to the old snapshot when it matches HP_c140_time
or its rules.ALT_REFERENCES rerun HP_c140_id0a (results/ident). Prints "N/N pass"."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = "5d22db8ea6bd082330631cc6f122c836e87e31f2"
A2 = "fc797d3610d43d45c0fd8de2425f1d839e1779f6"
COLD = "cold: store grew 900 files over 300 requests"


def hashes(tag, table="T"):
    return {
        "steps": f"s-{tag}",
        "summary": f"u-{tag}",
        "records": f"r-{tag}",
        "step_table": [table, 10],
    }


def post(d, sha, h, counted=True, why=(), growth=0, tag=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "post.json").write_text(
        json.dumps(
            {
                "sha": sha,
                "rc": [0, 0],
                "tag": tag or d.name.split(".void")[0],
                "causality_ok": True,
                "hashes": h,
                "verdict": {
                    "counted": counted,
                    "void": not counted,
                    "void_why": list(why),
                    "provisional": [],
                },
                "store_growth": growth,
                "client_wall_s": 1.0,
            }
        )
    )


def main():
    checks = []

    def check(ok, what):
        checks.append(ok)
        print(("ok   " if ok else "FAIL ") + what)

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        timed, ident, tasks = t / "timed", t / "ident", t / "tasks"
        post(timed / "HP_c120_time", OLD, hashes("c120"))
        post(timed / "HP_c160_time", OLD, None)  # a segment's post: no hashes
        post(timed / "HP_c140_time", OLD, hashes("c140time"))
        post(ident / "HP_c140_id0a", OLD, hashes("c140id0a"))  # the ALT reference
        post(ident / "HP_c140_id0b", OLD, hashes("c140id0b"))  # the old tree's third outcome
        post(tasks / "HP_c120_a2t1", A2, hashes("c120", "new"), growth=3)
        post(tasks / "HP_c160_a2t1", A2, None, growth=3)
        post(
            tasks / "void" / "HP_c120_a2t1.void1",
            A2,
            hashes("c120", "new"),
            False,
            [COLD],
            900,
        )
        post(
            tasks / "void" / "HP_c160_a2t1.void1", A2, None, True, [], 900
        )  # its own rules counted it
        post(tasks / "HP_c140_a2t1", A2, hashes("c140id0a", "new"))
        post(tasks / "HP_c140_b2t1", "cb172bb880225742c575edc48044d05ffd6570a2", hashes("c140id0b", "new"))
        post(tasks / "HP_c140_a3t1", "b4e9248f409ffb55a835a2abf20a9c24697dfb7a", hashes("c140none", "new"))
        post(tasks / "HP_c120_a2t3", A2, hashes("c120seed3", "new"))  # HP_SEED=3: no old run to be identical to
        post(tasks / "HP_c160_a2t3", A2, None)
        post(tasks / "HP_c128_a2t1", A2, hashes("other"))
        post(ident / "HP_c120_a2r1", A2, hashes("c120", "new"))
        (ident / "HP_c120_a2r1" / "verdict6597.json").write_text(json.dumps(  # the node's last verdict: the checks passed
            {"stop_check": {"state": "STOP_CHECK", "text": "x"}, "note_check": {"state": "NOTE_CHECK", "text": "x"}}))
        post(ident / "HP_c160_a2r1", A2, None)
        post(tasks / "HP_c064_a2t1", A2, hashes("c064", "timedtable"))
        post(ident / "HP_c064_a2r1", A2, hashes("c064", "checktable"))  # DRY_POLL_CHECK: another step table
        (tasks / "HP_c016_a2t1").mkdir(parents=True)
        (tasks / "HP_c016_a2t1" / "post.json").write_text('{"sha": "half cop')  # a half-copied post
        r = subprocess.run(
            [
                sys.executable,
                "-B",
                "-I",
                str(HERE / "node" / "task_verdict.py"),
                "--all",
                str(tasks),
                str(ident),
                str(timed),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        print(r.stdout, r.stderr, sep="")

        def v(d):
            return json.loads((d / "verdict6597.json").read_text())

        x = v(tasks / "HP_c120_a2t1")
        check(
            x["verdict"] == "COUNTED" and x["identity"]["ref_tag"] == "HP_c120_time",
            "c120: COUNTED, identical",
        )
        x = v(tasks / "HP_c160_a2t1")
        check(
            x["verdict"] == "COUNTED"
            and x["identity"]["verdict"] == "IDENTICAL"
            and x["identity"]["from"] == "HP_c120_a2t1",
            "c160 segment: its server's identity, COUNTED",
        )
        x = v(tasks / "void" / "HP_c120_a2t1.void1")
        check(
            x["verdict"] == "VOID_COLD" and x["store"] == "cold",
            "c120 cold try: VOID_COLD, cold",
        )
        x = v(tasks / "void" / "HP_c160_a2t1.void1")
        check(
            x["verdict"] == "VOID_COLD"
            and x["store"] == "cold"
            and x["store_growth"] == 900
            and x["identity"]["from"] == "HP_c120_a2t1.void1",
            "c160 segment of the cold try: its server's store, void",
        )
        x = v(tasks / "HP_c140_a2t1")
        check(
            x["verdict"] == "COUNTED"
            and x["identity"]["ref_tag"] == "HP_c140_id0a"
            and x["identity"]["refs_checked"] == ["HP_c140_time", "HP_c140_id0a", "HP_c140_id0b"],
            "c140: identical to the ALT HP_c140_id0a",
        )
        x = v(tasks / "HP_c140_b2t1")
        check(x["identity"]["verdict"] == "IDENTICAL" and x["identity"]["ref_tag"] == "HP_c140_id0b",
              "c140: identical to the third outcome HP_c140_id0b, named")
        x = v(tasks / "HP_c140_a3t1")
        check(x["verdict"] == "VOID_IDENTITY" and x["identity"]["ref_tag"] == "HP_c140_time",
              "c140 matching none of the three: VOID_IDENTITY")
        x = v(tasks / "HP_c120_a2t3")
        y = v(tasks / "HP_c160_a2t3")
        check(x["verdict"] == "COUNTED" and x["identity"]["verdict"] == "NOT_APPLICABLE" and x["seed"] == 3
              and y["verdict"] == "COUNTED" and y["seed"] == 3, "seed 3 (HP_SEED=3): counted, identity not applicable")
        x = v(tasks / "HP_c128_a2t1")
        check(
            x["verdict"] == "NO_REFERENCE"
            or x["identity"]["verdict"] == "NO_REFERENCE",
            "c128 without a reference: NO_REFERENCE",
        )
        x = v(ident / "HP_c120_a2r1")
        check(
            x["verdict"] == "REPEAT_SAME" and x["repeat_of"] == "HP_c120_a2t1",
            "c120 repeat: REPEAT_SAME",
        )
        x = v(ident / "HP_c160_a2r1")
        check(
            x["verdict"] == "REPEAT_SAME" and x["repeat_of_from"] == "HP_c120_a2r1",
            "c160 repeat segment: its server's",
        )
        check(
            x["stop_check"]["state"] == "NOT_READ" if "stop_check" in x else True,
            "repeat checks: {state, text}",
        )
        x = v(ident / "HP_c064_a2r1")
        check(x["verdict"] == "REPEAT_SAME_UNCHECKED" and x["same_as_timed"]["step_table"] == "differs",
              "repeat with another step table (DRY_POLL_CHECK), its checks not read here: REPEAT_SAME_UNCHECKED")
        check(not (tasks / "HP_c016_a2t1" / "verdict6597.json").exists() and "HP_c016_a2t1: post.json unreadable" in r.stdout,
              "a half-copied post: skipped, logged, the rest judged")
    print(f"{sum(checks)}/{len(checks)} pass")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
