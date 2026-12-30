# SPDX-License-Identifier: MIT
"""jgong5/ATOM#6597's decision rules, fixed before any run (stdlib only).

post6597.py applies `verdict` to every finished run; table.py applies `ratio`, `below_one` and `task_of` to the
counted ones. Nothing here is tuned after a run: a change is a new commit, reviewed before the runs it governs.

A timed run COUNTS when all hold:
  - client and deployment rc 0 and 0; result.py's errors 0 and aborts 0;
  - causality OK (batch S vs T0's causality.py: not vacuous, no BackdatedEvent, Straggler or other ClockAbort in any
    process log, no sender refusal, the authority's step table monotone);
  - the client is aiperf AIPERF (profile_export_aiperf.json's aiperf_version), and its container ran IMAGE_ID;
  - it is not VOID.
VOID (set aside, run again; at most MAX_TRIES tries a run), over the aiperf window:
  - QUIET: the busy cores on the lanes' socket outside both lanes and our housekeeping CPUs average over
    QUIET_SOCKET_MEAN (#5824: #5692's quiet range, "outside-socket mean at most 0.44"); the other lane is a known
    neighbour, recorded and never voiding (the batch S vs T0's reading), and the other socket is recorded;
  - SET: sample.py's own-set outside load over SET_OUTSIDE_CORES (#4921's rule);
  - COLD, on a tree with the token-ids store: the store grew by more than max(COLD_FLOOR_FILES, COLD_PER_REQUEST x
    graded requests) files over the run (#5824: warm runs grew 0.003 to 0.015 files a request, cold ones 2.66 to
    2.84). A cold run has warmed the lane's store, so its rerun is warm.
PROVISIONAL (counted, flagged, the figure kept):
  - CLOCK: the lane's mean clock over the window outside MHZ_BAND (#5692's band, which #5824 counted within);
  - RUN_DELAY: an LP's main thread waited runnable for more than RUN_DELAY_SHARE of the window's wall: provisional
    only, never void and never rerun (owner, 12-28;
    ctrix, 12-29: the line reads the LP main threads, schedmon.py's once-a-second schedstat; the run_delay of all the
    run's threads, 7% to 12% of wall on quiet 16-core K2P lanes in the batch S vs T0's 1a, is recorded, never judged).
    The largest LP main thread's share and its role are printed for every run.
RATIO (table.py), per point: the real's figure over the counted run's, each two ways:
  - client wall: the real client's whole run (warmup in, the deployment's startup out; #823's minutes) over the
    simulated client_wall.json (launch to return), as #5824's table;
  - window: the real's aiperf window (warmup start to profiling complete, spike/window.py) over the run's.
  A point with several graded recordings takes their mean, each figure from its own recording.
BELOW ONE: a point is below 1 when either ratio, unrounded, is under 1. One from 0.95 up to 1 (NEAR_ONE, #5824's
  reproduction band, 5% of a client wall) is marked so, and traced all the same.
CRITICAL PATH (table.py --shares), each point below 1: one traced, untimed run of the point at the same tree and
  setting (#5855's crit.py); the window's critical path split by role and segment (lp_work, msg_wait, transport,
  ca_queue, ca_serve) and the on-path LP work by bucket, each as a share of the window's wall; the TOP_SHARES largest
  shown, each with the open task that addresses it by TASKS (first match wins), or "none of the three".
LABEL: every figure names its tree. A run on the snapshot wip/p2/hp is labelled snapshot.
"""

import re

AIPERF = "0.12.0"
MAX_TRIES = 3
QUIET_SOCKET_MEAN = 0.44
SET_OUTSIDE_CORES = 2.0
COLD_FLOOR_FILES = 10
COLD_PER_REQUEST = 0.05
MHZ_BAND = (4559, 5019)
RUN_DELAY_SHARE = 0.02
NEAR_ONE = 0.05
TOP_SHARES = 6
SNAPSHOT_SHA = "5d22db8ea6bd082330631cc6f122c836e87e31f2"
# the image every counted run ran in: the 12-20 nightly with aiter's source at c2f06e016, the software stack the
# second landing's laws were fitted under (ctrix built it on gpu-44, 12-29); a run in any other image is not counted
IMAGE = "localhost/xingjche_6597:aiter_c2f06e016"
IMAGE_ID = "bc18206e899c"

# (task, roles, segments, buckets): a path cell (role, segment) or an on-path LP-work bucket (role, bucket) matches
# when its role is in roles (None: any) and its segment or bucket in the set given. Roles are crit.py's.
P_STAGES = {"P stage 1", "P stage 2", "P stage 3"}
# #6216 runs the D engine, its frontend and the traffic beside the prefill side (its Build); the router is not in it
D_SIDE = {"D engine", "D frontend", "client"}
# schedpost's roles (cpu_phase.roles) whose main thread is an LP's
LP_MAIN = re.compile(r"^(P|D) (frontend|engine \d+)$|^(Store|router|client|authority \(run process\))$")
TASKS = (
    ("#5814", None, set(), {"store_model"}),
    (
        "#5814",
        {"Store"},
        {"lp_work", "msg_wait", "transport", "ca_queue", "ca_serve"},
        set(),
    ),
    ("#6212", None, set(), {"pp_handoff", "pp_forward"}),
    ("#6212", P_STAGES, {"transport", "ca_queue", "ca_serve", "msg_wait"}, set()),
    (
        "#6216",
        D_SIDE,
        {"lp_work", "msg_wait", "transport", "ca_queue", "ca_serve"},
        set(),
    ),
)
TASK_NOTES = {
    "#5814": "the P head's Store master (open)",
    "#6212": "the prefill pipeline's stage hand-offs (closed unbuilt by its Ruling (c) of 12-28; the hand-off move it weighed has no issue)",
    "#6216": "the decode side run beside the prefill side (open design)",
}


def task_of(role, segment=None, bucket=None):
    """The task a critical-path cell or on-path bucket maps to, or None."""
    for task, roles, segs, buckets in TASKS:
        if roles is not None and role not in roles:
            continue
        if bucket is not None and bucket in buckets:
            return task
        if segment is not None and segment in segs:
            return task
    return None


def cold(growth, requests):
    """The token-ids store grew like a cold run's."""
    return growth > max(COLD_FLOOR_FILES, COLD_PER_REQUEST * (requests or 0))


# P's OFFLOAD_PROFILE (#6597 logging (a), owner 12-30 15:22): only log lines in a simulated run, yet a run with it on and
# one with it off are never one cell. v12b's cells/HPP.sh drops it from P's words (HPP_KEEP_OFFLOAD_PROFILE=1 keeps it);
# a tree staged before carries the old HPP.sh, which kept it. The real recordings ran with it on.
OFFLOAD_PROFILE_LEGACY = "on"  # a post written before post6597.py recorded it: every such run ran with it on
OFFLOAD_PROFILE_REALS = "on"
OFFLOAD_LINES = re.compile(rb"\[OFFLOAD-(?:PERF|SAVE-PROF|LOAD-PROF)\]")  # what it writes in P's logs


def flag_on(value):
    """ATOM's `envs._flag_env` reading of a flag's value: stripped, empty, 0, false, no and off are off."""
    raw = (value or "").strip().lower()
    return bool(raw) and raw not in ("0", "false", "no", "off")


def offload_profile_of_words(words):
    """"on" or "off": P's OFFLOAD_PROFILE in its words (PREFILL_ENV, space-separated; the last one wins, as an
    export of them does); None for None (no words recorded)."""
    if words is None:
        return None
    vals = [w.split("=", 1)[1] for w in words.split() if w.startswith("OFFLOAD_PROFILE=")]
    return "on" if vals and flag_on(vals[-1]) else "off"


def offload_profile(post):
    """A post's OFFLOAD_PROFILE state (post6597.py's `offload_profile`); one written before the field: on."""
    return post.get("offload_profile", OFFLOAD_PROFILE_LEGACY)


def verdict(r):
    """r: a run's facts (post6597.py). Returns counted, void and provisional with their reasons."""
    void, prov, bad = [], [], []
    if r.get("rc") != [0, 0]:
        bad.append(f"rc {r.get('rc')}")
    if r.get("errors") or r.get("aborts"):
        bad.append(f"errors {r.get('errors')}, aborts {r.get('aborts')}")
    if not r.get("causality_ok"):
        bad.append("causality not OK")
    if r.get("aiperf_version") != AIPERF:
        bad.append(f"aiperf {r.get('aiperf_version')}, not {AIPERF}")
    if not str(r.get("image_id") or "").startswith(IMAGE_ID):
        bad.append(f"image {str(r.get('image_id'))[:12]}, not {IMAGE_ID}")
    q = r.get("socket_foreign_mean")
    if q is None:
        void.append("no contention rows over the window")
    elif q > QUIET_SOCKET_MEAN:
        void.append(
            f"socket outside the lanes {q:.2f} busy cores > {QUIET_SOCKET_MEAN}"
        )
    s = r.get("set_outside_cores")
    if s is not None and s > SET_OUTSIDE_CORES:
        void.append(f"own set's outside load {s:.2f} > {SET_OUTSIDE_CORES}")
    if (
        r.get("has_tokstore")
        and r.get("store_growth") is not None
        and cold(r["store_growth"], r.get("requests"))
    ):
        void.append(
            f"cold: store grew {r['store_growth']} files over {r.get('requests')} requests"
        )
    if r.get("offload_profile") == "off" and r.get("offload_profile_lines"):
        bad.append(f"OFFLOAD_PROFILE off in P's words, yet {r['offload_profile_lines']} [OFFLOAD-*] lines in P's logs")
    elif r.get("offload_profile") == "off" and r.get("offload_profile_lines") is None:
        bad.append("OFFLOAD_PROFILE off in P's words, unverified: no P log read (RUN/sim/prefill*/)")
    m = r.get("lane_mhz")
    if m is None or not MHZ_BAND[0] <= m <= MHZ_BAND[1]:
        prov.append(f"lane clock {m} MHz outside {MHZ_BAND[0]}-{MHZ_BAND[1]}")
    d = r.get("lp_run_delay_max")
    if d is None or d > RUN_DELAY_SHARE:
        prov.append(
            f"LP main thread run_delay {'unknown' if d is None else f'{d:.1%}'} of wall"
            f" ({r.get('lp_run_delay_role')}) > {RUN_DELAY_SHARE:.0%}"
        )
    return {
        "counted": not bad and not void,
        "bad": bad,
        "void": bool(void) and not bad,
        "void_why": void,
        "provisional": prov,
    }


def ratio(real, sim):
    """Unrounded: below_one compares it as measured (0.995 is below 1); the table prints two decimals."""
    return real / sim if real and sim else None


def below_one(by_wall, by_window):
    """(below, near): below 1 by either ratio; near when the lower one is within NEAR_ONE of 1."""
    xs = [x for x in (by_wall, by_window) if x is not None]
    if not xs:
        return None, None
    low = min(xs)
    return low < 1.0, low < 1.0 and low >= 1.0 - NEAR_ONE


# the snapshot with the speed-ups merged into the integration branch after its base (owner, 12-29 23:35), on branch
# task-6597-hpspeed, and its drop-order reverts: each figure names which
SPEEDUP_SHAS = {
    "7ac2c640b236bd03a0ce310c59c61f51f4c5c674": "snapshot+speed-ups",
    "470fc48361d06c032026a695cb8d172b0c40bce5": "snapshot+speed-ups without #5357",
    "29f9334e76efaf1a69a7c55930a20241d8e1031c": "snapshot+speed-ups without #5841",
    "510eaf44f1539323acee7af82317cbdaef1d40b9": "snapshot+speed-ups without #5357 and #5841",
}

# A speed-up run published without a byte-identical match to the old snapshot, named one by one (ctrix's ruling,
# 12-30 05:0x, option 1): (sha, point) -> (the retime_cmp state it is published under, the run's step-table sha256,
# the reason table.py prints beside it). Only that state of that run: a rerun of the point, or another state, is
# warned as any other (table.py `excepted`).
IDENTITY_EXCEPTIONS = {}  # c140's, VOID, gave way to its ALT_REFERENCES entry once id0a matched (12-30)

# A named alternate old-side reference for a speed-up run (ctrix, 12-30): where the old snapshot gives more than one
# outcome at a point (c140: three in three runs; #5375's turn-order race, which #5407 fixes and neither tree has), its
# untimed rerun that the speed-up run matches byte for byte stands as the reference. (sha, point) -> (the rerun's tag,
# the rerun's tree sha, the rerun's step-table sha256, the speed-up run's step-table sha256, the note table.py prints).
# The two sha256s pin the whole-file compare: the speed-up run's step table, line 1's tree name written as the rerun's,
# hashes to the rerun's raw sha256; table.py checks the rerun's post against them and its engine steps, client summary
# and client records hashes against the run's (table.py `alt_reference`). The real/sim figures stay the timed run's.
ALT_REFERENCES = {
    ("7ac2c640b236bd03a0ce310c59c61f51f4c5c674", "c140"): (
        "HP_c140_id0a",
        "5d22db8ea6bd082330631cc6f122c836e87e31f2",
        "543fddeace2dae87541508456c55f25c24b7f12484ba39f61fac5ec3bf9352cc",  # HP_c140_id0a's
        "419352bebd03c76a4eed764257cda40cc380a43cb886625c621f278e4254837d",  # HP_c140_spd1's
        "the old tree gave three outcomes in three runs here, the HP_c140_time / HP_c140_spd1 split being #5375's "
        "race (fixed by #5407, in neither tree); the speed-up run is byte-identical to one of them (HP_c140_id0a)",
    ),
}


def label(sha):
    return "snapshot" if sha == SNAPSHOT_SHA else SPEEDUP_SHAS.get(sha, "stack")
