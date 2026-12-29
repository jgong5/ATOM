# causality.py RUN: the owner's causality condition (12-27: no LP receives an event earlier than its own clock) read
# from one finished spike/timed.sh run RUNS/TAG's own records, as #6216's designer specified it (12-28), stdlib only.
# Writes RUN/causality.json, prints one line per check, and exits 0 only when every check holds.
#   0. Not vacuous: the last client run's summary.json exists, its schedule's ended_by is "end_workload" and no
#      refusal reason starts "ended:"; the client graded more than 0 requests (profile_export.jsonl's records). A run
#      that died before its traffic FAILS here rather than showing zero counts.
#   1. BackdatedEvent: <n>    lines naming BackdatedEvent in every process log of the run directory (servers,
#      engines, frontends, client, authority: every *.log and *.out below RUN, and RUNS/TAG.out), plus the summaries'
#      refusal reasons naming it.
#   2. Straggler: <n>         the Straggler exception's text, "<ch> seq <n> arrives at <t> but <LP> has released up
#      to <t> without it", in every log.
#   3. ClockAbort (other): <n>  error lines (naming Error, Abort, Exception, refus or raise) with "lowered its promise",
#      "below ... floor", "standing", or "arrives at ..., before ... promise"; examples printed for reading.
#   4. Sender refusals by kind (the summaries' `clock:` reasons from LPRuntime._check_send and promise): promise
#      ("before its promise"), standing bound ("promise on standing"), floor group ("below its floor group"), least
#      send ("under the least send"), least past input ("it answers arrived"), least intake ("the least its input
#      allows"), other stamp_send: each 0.
#   5. The authority's step table (sim/step_table.txt): release rows at or after the receiver's clock, step rows not
#      backwards, no LP's clock moving back (each 0); an LP's previous instant keeps finite values only, so a grant up
#      to +inf followed by a row back at its last finite instant passes, and every row (+inf ones too) is checked.
#      One row back is exempt (jgong5/ATOM#6596, ctrix 12-29): a client run that is not the last ends with the client's
#      open NER answered to +inf at that run's end (ClockAuthority._end_client_run), and the table, sorted by time_to,
#      puts that row after the next client run's rows. It is exempt only as an NER step row to +inf whose time_from is
#      exactly an earlier client run's end (its summary's client_run.end) and an instant the same LP reached (an
#      earlier row of it ends there), at most one a client run but the last; more fail. Every other row back fails,
#      one with a finite time_to above all. The exempt rows are counted and shown apart.
#   Secondary, shown only: the summaries' `stragglers` field (always 0: no code sets DetectorState, designer 12-28).
import glob
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
# jgong5/ATOM#6597: --out FILE writes the JSON there instead of RUN/causality.json (node/rejudge.sh); nothing else of
# #6596's fixed copy (scratch/6596/fix_causality/causality.py, md5 fdee7cf7f4e8c252991a96a39e4c6bcc) changes.
out_path = Path(sys.argv[3]) if sys.argv[2:3] == ["--out"] else run / "causality.json"
sim = run / "sim"
out = {"run": run.name, "examples": {}}


def ex(kind, text):
    out["examples"].setdefault(kind, [])
    if len(out["examples"][kind]) < 5:
        out["examples"][kind].append(text.strip()[:300])


# 0. the summaries and the graded requests
summaries = sorted(
    sim.glob("client-*/summary.json"), key=lambda p: int(p.parent.name.split("-")[1])
)
reasons, ended, stragglers_field, client_ends = [], [], 0, []
for p in summaries:
    d = json.loads(p.read_text())
    s = d.get("schedule", {})
    client_ends.append((d.get("client_run") or {}).get("end"))
    ended.append(s.get("ended_by"))
    stragglers_field += int(s.get("stragglers") or 0)
    reasons += [(r, int(n)) for r, n in (s.get("refusals") or {}).get("reasons", [])]
records = sim / "artifacts" / "profile_export.jsonl"
graded = 0
if records.is_file():
    with open(records, "rb") as f:
        graded = sum(1 for _ in f)
ended_refusals = [r for r, _ in reasons if r.startswith("ended:")]
out["summary_found"] = bool(summaries)
out["ended_by"] = ended[-1] if ended else None
out["ended_refusals"] = ended_refusals
out["graded_requests"] = graded
out["not_vacuous"] = (
    bool(summaries)
    and out["ended_by"] == "end_workload"
    and not ended_refusals
    and graded > 0
)
# 1-3. the logs
frames = run / "frames"
logs = sorted(
    p
    for p in {
        Path(x)
        for x in glob.glob(str(run / "**" / "*.log"), recursive=True)
        + glob.glob(str(run / "**" / "*.out"), recursive=True)
        + glob.glob(str(run.parent / f"{run.name}.out"))
    }
    if frames not in p.parents
)
STRAG = re.compile(r"seq \S+ arrives at \S+ but .+ has released up to \S+ without it")
ERRLINE = re.compile(r"Error|Abort|Exception|refus|raise")
OTHER = re.compile(
    r"lowered its promise|below .*floor|standing|arrives at [^,]+, before .*promise"
)
n_back = n_strag = n_other = 0
for p in logs:
    try:
        with open(p, errors="replace") as f:
            for line in f:
                if "BackdatedEvent" in line:
                    n_back += 1
                    ex("BackdatedEvent", f"{p.name}: {line}")
                if STRAG.search(line):
                    n_strag += 1
                    ex("Straggler", f"{p.name}: {line}")
                if ERRLINE.search(line) and OTHER.search(line):
                    n_other += 1
                    ex("ClockAbort (other)", f"{p.name}: {line}")
    except OSError:
        continue
for r, n in reasons:
    if "BackdatedEvent" in r:
        n_back += n
        ex("BackdatedEvent", f"summary refusal: {r}")
out["logs_read"] = len(logs)
out["BackdatedEvent"], out["Straggler"], out["ClockAbort (other)"] = (
    n_back,
    n_strag,
    n_other,
)
# 4. sender refusals
KINDS = (
    ("promise", "before its promise"),
    ("standing bound", "promise on standing"),
    ("floor group", "below its floor group"),
    ("least send", "under the least send"),
    ("least past input", "it answers arrived"),
    ("least intake", "the least its input allows"),
)
sender = {k: 0 for k, _ in KINDS}
sender["other stamp_send"] = 0
for r, n in reasons:
    if not (
        r.startswith(("clock:stamp_send", "clock:promise on standing"))
    ):
        continue
    kind = next((k for k, pat in KINDS if pat in r), "other stamp_send")
    sender[kind] += n
    ex(f"sender refusal: {kind}", r)
out["sender_refusals"] = sender
# 5. the step table
def step_table_check(table, early_ends, exempt_max):
    """The step-table checks over `table` (a step_table.txt path), self-contained (stdlib only): the counts and up
    to five examples of each kind. `early_ends`: the end instants of the client runs before the last; `exempt_max`:
    how many rows back may be exempt, one a client run but the last (jgong5/ATOM#6596)."""
    inf = float("inf")
    st = {"rows": 0, "release_before_clock": 0, "step_backwards": 0, "lp_clock_back": 0,
          "lp_clock_back_exempt": 0, "lp_clock_back_exempt_max": exempt_max}
    examples, last, reached = {}, {}, {}

    def ex(kind, text):
        if len(examples.setdefault(kind, [])) < 5:
            examples[kind].append(text.strip()[:300])

    if Path(table).is_file():
        with open(table, errors="replace") as f:
            f.readline()
            for line in f:
                p = line.rstrip("\n").split(" ", 6)
                if len(p) < 6:
                    continue
                lp, t0, t1, event, ch = p[0], float(p[1]), float(p[2]), p[3], p[4]
                st["rows"] += 1
                if event == "release":
                    if t1 < t0:
                        st["release_before_clock"] += 1
                        ex("step table", line)
                elif ch == "-":
                    if t1 < t0:
                        st["step_backwards"] += 1
                        ex("step table", line)
                    if lp in last and t0 < last[lp]:
                        if event == "NER" and t1 == inf and t0 in early_ends and t0 in reached.get(lp, ()):
                            st["lp_clock_back_exempt"] += 1
                            ex("step table, exempt (an earlier client run's NER to +inf)", line)
                        else:
                            st["lp_clock_back"] += 1
                            ex("step table", line)
                    # an LP's previous instant keeps finite values only: a grant up to +inf (the traffic LP's NER at
                    # the end) is no instant its clock reached; its last "running" row writes back its last finite one
                    # (ctrix, 12-28: the m31 / ident false positive). No other rule is relaxed.
                    if t1 != inf:
                        last[lp] = max(t1, last.get(lp, t1))
                        if t1 in early_ends:
                            reached.setdefault(lp, set()).add(t1)
    st["exempt_over"] = st["lp_clock_back_exempt"] > exempt_max
    return st, examples


early = {float(e) for e in client_ends[:-1] if e is not None}
st, table_examples = step_table_check(sim / "step_table.txt", early, max(0, len(summaries) - 1))
for k, v in table_examples.items():
    for x in v:
        ex(k, x)
out["step_table"] = st
out["stragglers_field"] = stragglers_field
out["ok"] = bool(
    out["not_vacuous"]
    and n_back == 0
    and n_strag == 0
    and n_other == 0
    and not any(sender.values())
    and st["rows"] > 0
    and not (st["release_before_clock"] or st["step_backwards"] or st["lp_clock_back"] or st["exempt_over"])
)
out_path.write_text(json.dumps(out, indent=1))
print(f"{run.name}: causality {'OK' if out['ok'] else 'FAIL'}")
print(
    f"  not vacuous: {out['not_vacuous']} (summary {out['summary_found']}, ended_by {out['ended_by']}, "
    f"ended: refusals {len(ended_refusals)}, graded requests {graded})"
)
print(f"  BackdatedEvent: {n_back}")
print(f"  Straggler: {n_strag}")
print(f"  ClockAbort (other): {n_other}")
print("  sender refusals: " + ", ".join(f"{k} {v}" for k, v in sender.items()))
print(
    f"  step table: {st['rows']} rows; release before clock {st['release_before_clock']}, step backwards "
    f"{st['step_backwards']}, LP clock back {st['lp_clock_back']}"
)
print(
    f"  LP clock back exempt (an earlier client run's NER to +inf): {st['lp_clock_back_exempt']}, at most "
    f"{st['lp_clock_back_exempt_max']}{' (OVER)' if st['exempt_over'] else ''}"
)
print(
    f"  secondary: the summaries' stragglers field {stragglers_field} (never set: proves nothing); logs read {len(logs)}"
)
for k, v in out["examples"].items():
    print(f"  e.g. {k}: {v[0]}")
sys.exit(0 if out["ok"] else 1)
