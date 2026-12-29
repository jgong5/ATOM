# SPDX-License-Identifier: MIT
"""jgong5/ATOM#6596's pre-registered rules, as code (stdlib only): #4922's 8P16D C1228 column with early handoff off.

judge.py keys DIR: each setting's run file DIR/<setting>/run_file.json (node.sh setup's start-only runs), its clock keys
    against EXPECTED (exit 1 on any difference) and against #4922's own runs (REF4922, shown, never a failure).
judge.py check RUN SETTING: one timed run's RUN/result.json "keys" against EXPECTED[SETTING]; exit 1 on a difference.
judge.py void RUN: RUN's foreign load over its window; exit 3 when void (node.sh's void check).
judge.py counts RUN [SETTING]: whether RUN counts (below), and why not; exit 1 when it does not (node.sh's resume).
judge.py table RUN...: the result table and each run's verdict, from each run's result.json (measure.py result, with
    node.sh's host and spike head), timing.json (run.sh) and checks.json (node.sh's causality and step-table checks).
    Every RUN is listed; only those that count enter the table.

The rules, fixed before any run:
- Window W: the graded client run's aiperf window, its warmup started to its profiling complete (measure.py).
- Void: foreign load over the window above VOID_CORES busy cores, either on the run's own 16 CPUs (#4922's line,
  the Ruling of 2026-12-16 06:39 UTC) or on the rest of its socket (the same line; ctrix, 2026-12-29). The socket's
  figure leaves out this spike's own samplers' cores, whose load is reported apart. A run with no socket reading
  over its window is void too. A void run is rerun, at most twice, and stays listed.
- Counts: a run counts only when both its exit codes are 0, its run-file keys are EXPECTED's for its setting, it is
  not void, and its checks.json says causality OK. A run set aside (NAME.void<k>, NAME.fail<k>) or without
  result.json and timing.json counts nowhere.
- Change c = W(setting, round) / W(default, same round) - 1.
- Spread S = |W(default, r1) - W(default, r2)| / min of the two: the larger default window over the smaller, less 1.
- A run's call: |c| <= S "no change"; c < -S "faster"; c > S "slower". A setting's call is its two rounds' call when
  they agree, else "not settled". Without both defaults there is no S, and no call.
- Identity against the round's default: the authority step table (vendor/steptable.py: line 1 field by field less
  the backend digest and the laws' re-key times, the body byte for byte), the engine steps (ATOM's per-run ids
  renumbered), the client summary (profile_export_aiperf.csv) and the client records (aiperf's random ids dropped).
  Expected identical for no-local-grants and no-select-serve (their run-file keys stay out of the step table's line
  1); decode-lead's step table is expected to differ, its client summary not. Any other difference is a finding,
  reported, not a void.
- Causality (vendor/causality.py): not vacuous, and no BackdatedEvent, Straggler, other clock abort, sender refusal or
  backwards step-table row. A run that fails it stops the batch for diagnosis.
- Keys: a run whose run file's clock keys differ from EXPECTED for its setting counts nowhere and stops the batch.
- Provisional: a run whose run-queue wait per wall second over the window exceeds the larger of the two defaults' by
  more than PROVISIONAL_POINTS points (a default: the other default's); every run's own figure is printed.
- Real over simulated: REAL_S over the default's W, per round and over their mean, beside #5153's.
"""

import json
import sys
from pathlib import Path

VOID_CORES = 2.0
PROVISIONAL_POINTS = 2.0
REAL_S = 2494.2  # 8P16D C1228's real record r8 (x8_c1228_r8), its aiperf window (#4921's reals_window.tsv)
REF5153 = (2494.2, 2324.4)  # fX_c1228_1, #5153's 8P16D window at ffdc08802 (PR #5338)
SETTINGS = ("default", "no-local-grants", "no-select-serve", "decode-lead")
# The tip's deploy.sh with no clock flag, early handoff off (compass/engines/atom/drive/runfile.py); None: absent
DEFAULT = {
    "local_grants": True,
    "wide_local_grants": True,
    "select_serve": True,
    "decode_lead": None,
    "store_paired": False,
    "stream_bypass": None,
    "ids_by_ref": True,
    "rare_full_gc": False,
    "decode_idle_floor": True,
    "kv_early_handoff": None,
}
FLIPS = {
    "default": {},
    "no-local-grants": {"local_grants": False, "wide_local_grants": False},
    "no-select-serve": {"select_serve": False},
    "decode-lead": {"decode_lead": True, "store_paired": True},
}
EXPECTED = {s: {**DEFAULT, **f} for s, f in FLIPS.items()}
# #4922's own 8P16D runs at a8352b7200 (early handoff on), their run_file.json on AAC (aacspk/results/4922):
# x_default_2c, x_no-local-grants_2, x_no-select-serve_2, x_decode-lead_2
REF4922 = {
    s: {**DEFAULT, "decode_idle_floor": None, "kv_early_handoff": True, **f}
    for s, f in FLIPS.items()
}


def diff(a, b):
    return {
        k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)
    }


def keys(d):
    bad = False
    for s in SETTINGS:
        f = Path(d) / s / "run_file.json"
        if not f.is_file():
            print(f"{s}: no run file")
            bad = True
            continue
        run = json.loads(f.read_text())
        got = {k: run.get(k) for k in DEFAULT}
        off = diff(got, EXPECTED[s])
        print(
            f"{s}: {'as expected' if not off else 'DIFFERS ' + json.dumps(off)}; keys {json.dumps(got)}"
        )
        print(
            f"  against #4922's {s} [here, #4922]: {json.dumps(diff(got, REF4922[s]))}"
        )
        bad = bad or bool(off)
    if not bad:
        flips = {s: sorted(FLIPS[s]) for s in SETTINGS if s != "default"}
        print(
            f"each setting flips only its own keys from the default: {json.dumps(flips)}"
        )
    return int(bad)


def check(run, setting):
    got = json.loads((Path(run) / "result.json").read_text())["keys"]
    off = diff(got, EXPECTED[setting])
    say = f"as {setting} expects" if not off else "DIFFER " + json.dumps(off)
    print(f"{Path(run).name}: keys {say}")
    return int(bool(off))


def void_reason(r):
    """Why a run's result.json makes it void, or None."""
    a = r["window_load"]["outside_cores"]
    b = (r.get("socket") or {}).get("outside_mean")
    if a > VOID_CORES:
        return f"set {a:.2f} over {VOID_CORES}"
    if b is None:
        return "no socket reading over the window"
    if b > VOID_CORES:
        return f"socket {b} over {VOID_CORES}"
    return None


def void(run):
    r = json.loads((Path(run) / "result.json").read_text())
    why = void_reason(r)
    b = (r.get("socket") or {}).get("outside_mean")
    print(
        f"set {r['window_load']['outside_cores']:.2f} socket {b}"
        + (f" VOID ({why})" if why else "")
    )
    return 3 if why else 0


def read(p):
    return json.loads(p.read_text()) if p.is_file() else None


def not_counted(run, setting=None):
    """Why RUN counts nowhere, or None when it counts."""
    run = Path(run)
    if ".void" in run.name or ".fail" in run.name:
        return "set aside as " + run.name.split(".", 1)[1]
    r, t = read(run / "result.json"), read(run / "timing.json")
    if r is None or t is None:
        return "no result.json or timing.json"
    setting = setting or t["setting"]
    if t["setting"] != setting:
        return f"ran {t['setting']}, not {setting}"
    if (t["client_rc"], t["server_rc"]) != (0, 0):
        return f"rc {t['client_rc']}/{t['server_rc']}"
    off = diff(r.get("keys") or {}, EXPECTED[setting])
    if off:
        return "run-file keys differ " + json.dumps(off)
    why = void_reason(r)
    if why:
        return "void: " + why
    c = read(run / "checks.json") or {}
    if c.get("causality") != "OK":
        return f"causality {c.get('causality', 'not checked')}"
    return None


def counts(run, setting=None):
    why = not_counted(run, setting)
    print(f"{Path(run).name}: " + (f"counts nowhere, {why}" if why else "counts"))
    return int(bool(why))


def load(run):
    run = Path(run)
    r, t = read(run / "result.json"), read(run / "timing.json")
    if r is None or t is None:
        return None
    c = read(run / "checks.json") or {}
    wl, sock = r["window_load"], r.get("socket") or {}
    out = sock.get("outside_mean")
    return {
        "name": run.name,
        "setting": t["setting"],
        "round": int(run.name.split(".")[0].rsplit("_r", 1)[1]),
        "W": r["window_s"],
        "warmup": r["warmup_s"],
        "wall": t["wall_s"],
        "calls": r["calls"],
        "grants": r["grants"],
        "rc": (t["client_rc"], t["server_rc"]),
        "set_out": wl["outside_cores"],
        "sock_out": out,
        "mhz": sock.get("mhz"),
        "ours": sock.get("ours_mean"),
        "delay": wl["wait_s"] / wl["sampled_s"],
        "void": ".void" in run.name or void_reason(r) is not None,
        "why": not_counted(run),
        "r": r,
        "c": c,
        "head": t.get("head", ""),
        "host": r.get("host", "?"),
        "spike": r.get("spike_head", "?"),
    }


def call(c, spread):
    if c is None or spread is None:
        return None
    return "no change" if abs(c) <= spread else ("faster" if c < 0 else "slower")


def identical(x, base, what):
    """'yes', 'no' or '?' (not checked yet); '-' without both runs."""
    if not (x and base):
        return "-"
    if what == "step_table":
        ok = (x["c"].get("steptable_vs_default") or {}).get("pass")
    else:
        ok = x["r"][what] == base["r"][what]
    return "?" if ok is None else ("yes" if ok else "no")


def row(s, xs, base, spread):
    cs = [x["W"] / b["W"] - 1 if x and b else None for x, b in zip(xs, base)]
    calls = [call(c, spread) for c in cs]
    if s == "default":
        verdict = change = "-"
        ident = ["-"] * 4
    else:
        verdict = (
            calls[0]
            if calls[0] and calls[0] == calls[1]
            else ("not settled" if all(calls) else "no call")
        )
        change = " / ".join(f"{c * 100:+.1f}%" if c is not None else "-" for c in cs)
        ident = [
            " / ".join(identical(x, b, w) for x, b in zip(xs, base))
            for w in ("step_table", "steps", "summary", "records")
        ]
    win = " / ".join(f"{x['W']:.1f}" if x else "-" for x in xs)
    nc = " / ".join(f"{x['calls']:,}" if x else "-" for x in xs)
    ng = " / ".join(f"{x['grants']:,}" if x else "-" for x in xs)
    caus = " / ".join((x["c"].get("causality") or "?") if x else "-" for x in xs)
    return f"| {s} | {win} | {change} | {verdict} | {nc} | {ng} | {' | '.join(ident)} | {caus} |"


def table(runs):
    loaded = [(r, load(r)) for r in runs]
    rows = [x for _, x in loaded if x]
    good = {(x["setting"], x["round"]): x for x in rows if x["why"] is None}
    d1, d2 = good.get(("default", 1)), good.get(("default", 2))
    spread = abs(d1["W"] - d2["W"]) / min(d1["W"], d2["W"]) if d1 and d2 else None
    print(
        f"spread S = {spread * 100:.2f}%"
        if spread is not None
        else "spread S: needs both rounds' defaults"
    )
    print(
        "| setting | window s, r1 / r2 | change from its round's default | call | authority calls | grants "
        "| step table identical | engine steps identical | client summary identical | records identical "
        "| causality |"
    )
    print("|" + "---|" * 11)
    for s in SETTINGS:
        print(row(s, [good.get((s, 1)), good.get((s, 2))], [d1, d2], spread))
    for k, d in ((1, d1), (2, d2)):
        if d:
            print(
                f"default r{k}: real / simulated {REAL_S / d['W']:.3f} ({REAL_S} / {d['W']:.1f} s)"
            )
    if d1 and d2:
        m = (d1["W"] + d2["W"]) / 2
        print(
            f"default, mean of both rounds: real / simulated {REAL_S / m:.3f} ({REAL_S} / {m:.1f} s)"
        )
        each = {
            w: identical(d2, d1, w)
            for w in ("step_table", "steps", "summary", "records")
        }
        flag = ", FINDING" if "no" in each.values() else ""
        print(f"default r2 against r1 (? not checked): {json.dumps(each)}{flag}")
    print(
        f"#5153 (fX_c1228_1): real / simulated {REF5153[0] / REF5153[1]:.3f} ({REF5153[0]} / {REF5153[1]} s)"
    )
    print()
    dmax = max([d["delay"] for d in (d1, d2) if d] or [0])
    for x in sorted(
        rows, key=lambda x: (x["round"], SETTINGS.index(x["setting"]), x["name"])
    ):
        if x["setting"] == "default":
            ref = max(
                [d["delay"] for d in (d1, d2) if d and d is not x] or [x["delay"]]
            )
        else:
            ref = dmax
        prov = (x["delay"] - ref) * 100 > PROVISIONAL_POINTS
        r = x["r"]
        print(
            f"{x['name']} {x['setting']} r{x['round']} counts={'yes' if x['why'] is None else 'no (' + x['why'] + ')'} "
            f"host={x['host']} spike={x['spike'][:10]} head={x['head'][:10]} window={x['W']:.1f} "
            f"warmup={x['warmup']:.1f} wall={x['wall']:.1f} calls={x['calls']} grants={x['grants']} "
            f"rc={x['rc'][0]}/{x['rc'][1]} set_outside={x['set_out']:.2f} socket_outside={x['sock_out']} "
            f"samplers={x['ours']} MHz={x['mhz']} run_delay/wall={x['delay']:.3f} void={'yes' if x['void'] else 'no'} "
            f"provisional={'yes' if prov else 'no'} causality={x['c'].get('causality', '?')} "
            f"steps={r['step_table'][0][:12]} summary={r['summary'][:12]} "
            f"records={r['records'][0][:12]}/{r['records'][1]} errors={r['errors']}"
        )
    for r, x in loaded:
        if x is None:
            print(f"{Path(r).name} counts=no (no result.json or timing.json)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "table":
        table(args)
    else:
        sys.exit(
            {"keys": keys, "check": check, "void": void, "counts": counts}[cmd](*args)
        )
