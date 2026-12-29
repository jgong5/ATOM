# SPDX-License-Identifier: MIT
"""node/causality.py's step-table rule for an earlier client run's NER to +inf (jgong5/ATOM#6596), stdlib only:
python3 -B spike/s6597/test_causality.py (exit 0 when every case holds)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

CAUSALITY = Path(__file__).resolve().parent / "node" / "causality.py"  # #6597: its copy, with --out
END0, END1 = 394.58799262374424, 1990.2066059773401  # the 12-29 smoke's two client runs (x_def_s0)


def run(rows, ends=(END0, END1)):
    """causality.py over a run whose step table is `rows` and whose client runs end at `ends`: (exit, json)."""
    with tempfile.TemporaryDirectory() as d:
        sim = Path(d, "sim")
        start = 0.0
        for k, end in enumerate(ends):
            (sim / f"client-{k}").mkdir(parents=True)
            summary = {"client_run": {"index": k, "start": start, "end": end},
                       "schedule": {"ended_by": "end_workload", "refusals": {"reasons": []}}}
            (sim / f"client-{k}" / "summary.json").write_text(json.dumps(summary))
            start = end
        (sim / "artifacts").mkdir()
        (sim / "artifacts" / "profile_export.jsonl").write_text("{}\n")
        (sim / "step_table.txt").write_text("configuration {}\n" + "".join(r + "\n" for r in rows))
        rc = subprocess.run([sys.executable, "-B", "-I", str(CAUSALITY), d], capture_output=True, text=True).returncode
        return rc, json.loads(Path(d, "causality.json").read_text())


# The smoke's rows, shaped as they stand in its table (sorted by time_to): client 0 reaches END0, client 1 runs on
# from END0 to END1, and client 0's open NER to +inf sorts after them.
SMOKE = [
    f"traffic 96.21967209470169 {END0!r} NER - - -",
    f"traffic {END0!r} 394.5986600780967 NER - - -",
    f"traffic 394.5986600780967 {END1!r} NER - - -",
    f"router 1980.0 inf NER - - -",
    f"traffic {END0!r} inf NER - - -",
    f"traffic {END1!r} inf NER - - -",
    f"traffic {END1!r} inf running - - -",
]


def case(name, rows, want_rc, want, ends=(END0, END1)):
    rc, out = run(rows, ends)
    st = out["step_table"]
    got = {k: st[k] for k in want}
    ok = rc == want_rc and got == want
    print(f"{'ok' if ok else 'FAILED'}: {name}: exit {rc}, {got}")
    return ok


results = [
    case("the smoke's earlier client run's NER to +inf is exempt", SMOKE, 0,
         {"lp_clock_back": 0, "lp_clock_back_exempt": 1, "exempt_over": False}),
    case("a row back with a finite time_to still fails",
         [*SMOKE[:3], f"traffic {END0!r} {END1!r} NER - - -", *SMOKE[3:]], 1,
         {"lp_clock_back": 1, "lp_clock_back_exempt": 1}),
    case("more exempt rows than client runs less one fail", [*SMOKE[:5], SMOKE[4], *SMOKE[5:]], 1,
         {"lp_clock_back": 0, "lp_clock_back_exempt": 2, "exempt_over": True}),
    case("with one client run none is exempt", SMOKE, 1, {"lp_clock_back": 1, "lp_clock_back_exempt": 0},
         ends=(END1,)),
    case("an NER to +inf back from an instant that is no client run's end fails",
         [*SMOKE[:3], "traffic 394.5986600780967 inf NER - - -", *SMOKE[5:]], 1,
         {"lp_clock_back": 1, "lp_clock_back_exempt": 0}),
    case("a client run's end the LP never reached is not exempt",
         [SMOKE[2].replace("394.5986600780967", "100.0"), f"traffic {END0!r} inf NER - - -", *SMOKE[5:]], 1,
         {"lp_clock_back": 1, "lp_clock_back_exempt": 0}),
]
sys.exit(0 if all(results) else 1)
