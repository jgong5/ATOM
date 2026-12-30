# SPDX-License-Identifier: MIT
"""test_offload_profile.py: P's OFFLOAD_PROFILE, dropped by cells/HPP.sh from v12b on, recorded a run and never mixed
(stdlib only; python3 -B -I test_offload_profile.py, in the git clone). Each part on this kit's own files:

1. cells/HPP.sh's drop (its block run in bash): OFFLOAD_PROFILE=1 out of P's words, listed as added; kept under
   HPP_KEEP_OFFLOAD_PROFILE=1; words without it untouched.
2. rules.offload_profile_of_words / offload_profile: ATOM's flag reading, the last word winning; a post from before the
   field is on.
3. post6597.py on stub runs: offload_profile from env.txt's PREFILL_ENV, offload_profile_lines from P's logs
   (RUN/sim/prefill*.log and under RUN/sim/prefill*/), and a run whose words say off but whose P logs hold [OFFLOAD-*]
   lines not counted.
4. node/lane.sh's done_before (with want_profile, run in bash, git and the package stubbed): a post of the other state
   is not done.
5. table.py: a cell whose counted runs mix on and off is refused; the table says which state its runs ran in.
Prints one line a check and "N/N pass".
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # rules.py: python3 -I leaves this directory off sys.path
sys.dont_write_bytecode = True
import rules

ok, n = 0, 0


def check(cond, what):
    global ok, n
    n += 1
    ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {what}")


def bash(script, **env):
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=False,
    )


SHA, PKG = "a" * 40, "b" * 64

# --- 1. cells/HPP.sh's drop -----------------------------------------------------------------------------------------
def part_1():
    hpp = (HERE / "cells" / "HPP.sh").read_text().splitlines()
    i = next(
        k
        for k, line in enumerate(hpp)
        if line.startswith('if [ -z "${HPP_KEEP_OFFLOAD_PROFILE:-}" ]')
    )
    block = "\n".join(hpp[i : i + 4])
    check(hpp[i + 3] == "fi", "1. HPP.sh's drop block found (4 lines, through its fi)")


    def drop(words, keep=None):
        s = f'PE=({words}); ADDED=(X:Y)\n{block}\necho "PE=${{PE[*]}}|ADDED=${{ADDED[*]}}"'
        return bash(
            s, **({"HPP_KEEP_OFFLOAD_PROFILE": keep} if keep is not None else {})
        ).stdout.strip()


    check(
        drop("A=1 OFFLOAD_PROFILE=1 B=2")
        == "PE=A=1 B=2|ADDED=X:Y P_ENV:-OFFLOAD_PROFILE=1",
        "1a. OFFLOAD_PROFILE=1 taken out of P's words, listed as added (P_ENV:-OFFLOAD_PROFILE=1)",
    )
    check(
        drop("A=1 OFFLOAD_PROFILE=1", keep="1") == "PE=A=1 OFFLOAD_PROFILE=1|ADDED=X:Y",
        "1b. HPP_KEEP_OFFLOAD_PROFILE=1 keeps it",
    )
    check(
        drop("A=1 B=2") == "PE=A=1 B=2|ADDED=X:Y",
        "1c. words without it: untouched, nothing listed",
    )


# --- 2. rules ---------------------------------------------------------------------------------------------------------
def part_2():
    w = rules.offload_profile_of_words
    check(
        [
            w("A=1 OFFLOAD_PROFILE=1"),
            w("A=1"),
            w(""),
            w("OFFLOAD_PROFILE=0"),
            w("OFFLOAD_PROFILE=off"),
            w("OFFLOAD_PROFILE="),
            w("OFFLOAD_PROFILE=true"),
            w("OFFLOAD_PROFILE=1 OFFLOAD_PROFILE=0"),
            w(None),
        ]
        == ["on", "off", "off", "off", "off", "off", "on", "off", None],
        "2a. words: =1 on; none, empty, 0, off, = off; true on; the last word wins; no words None",
    )
    check(
        rules.offload_profile({}) == "on"
        and rules.offload_profile({"offload_profile": "off"}) == "off",
        "2b. a post from before the field: on; else its field",
    )


# --- 3. post6597.py ---------------------------------------------------------------------------------------------------
def part_3():


    def post(t, tag, prefill_env=None, logs=None, nested=None):
        """post6597.py over a stub run (counted on every other rule) with env.txt's PREFILL_ENV (none: no env.txt) and P's
        logs (RUN/sim/prefill.log lines; nested: RUN/sim/prefill/rank0/x.log lines): its post.
        """
        d = Path(t) / tag
        (d / "sim" / "artifacts").mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps(
                {
                    "point": "c16",
                    "host": "h",
                    "cpus": "0-15",
                    "client_wall_s": 500.0,
                    "window_s": 400.0,
                    "warmup_s": 100.0,
                    "profiling_s": 300.0,
                    "start": "2026-12-29T03:00:00",
                    "end": "2026-12-29T03:20:00",
                    "client_rc": 0,
                    "deploy_rc": 0,
                    "errors": 0,
                    "aborts": [],
                    "outside_cores": 0.1,
                }
            )
        )
        (d / "bst.json").write_text(
            json.dumps(
                {
                    "contention": {
                        "window": {
                            "other_lane_mean": 1.5,
                            "foreign_mean": 3.0,
                            "lane_mhz_mean": 4900,
                            "run_delay_per_wall": 0.09,
                        }
                    },
                    "hashes": {"records": {"n": 4000}},
                }
            )
        )
        (d / "causality.json").write_text(json.dumps({"ok": True}))
        (d / "sim" / "artifacts" / "profile_export_aiperf.json").write_text(
            json.dumps({"aiperf_version": rules.AIPERF})
        )
        (d / "sched.json").write_text(
            json.dumps(
                {
                    "window": {
                        "threads": [{"role": "P engine 0", "run_delay_per_wall": 0.01}]
                    }
                }
            )
        )
        if prefill_env is not None:
            (d / "env.txt").write_text(f"ATOM_X=1\nPREFILL_ENV={prefill_env}\n")
        if logs is not None:
            (d / "sim" / "prefill.log").write_text("".join(x + "\n" for x in logs))
        if nested is not None:
            (d / "sim" / "prefill" / "rank0").mkdir(parents=True)
            (d / "sim" / "prefill" / "rank0" / "x.log").write_text(
                "".join(x + "\n" for x in nested)
            )
        c = Path(t) / f"{tag}.contend.jsonl"
        c.write_text(
            "".join(
                json.dumps(
                    {
                        "t": 1798513200.0 + 30 * k,
                        "dt": 30.0,
                        "sock_out": 0.1,
                        "other": 0.0,
                        "foreign": 0.1,
                        "mhz": 4900,
                        "run_delay_s": 0.1,
                        "cpu_s": 40.0,
                    }
                )
                + "\n"
                for k in range(1, 40)
            )
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-I",
                str(HERE / "post6597.py"),
                str(d),
                str(c),
                "kind=timed",
                "lane=A",
                "tree=hpsnx9",
                "sha=" + "f" * 40,
                "try=1",
                "store_before=100",
                "store_after=100",
                "has_tokstore=1",
                "other_same_socket=1",
                "image=" + rules.IMAGE,
                "image_id=" + rules.IMAGE_ID,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads((d / "post.json").read_text())


    with tempfile.TemporaryDirectory() as t:
        p = post(t, "off", "ATOM_PD_EARLY_HANDOFF=0", logs=["[EARLY-LOAD] last 60s"])
        check(
            (p["offload_profile"], p["offload_profile_lines"], p["verdict"]["counted"])
            == ("off", 0, True),
            f"3a. words without it, P's log without the lines: off, 0 lines, counted ({p['verdict']['bad']})",
        )
        p = post(
            t,
            "on",
            "OFFLOAD_PROFILE=1 ATOM_PD_EARLY_HANDOFF=0",
            logs=["[OFFLOAD-PERF] x", "y"],
            nested=["[OFFLOAD-SAVE-PROF] a", "[OFFLOAD-LOAD-PROF] b"],
        )
        check(
            (p["offload_profile"], p["offload_profile_lines"], p["verdict"]["counted"])
            == ("on", 3, True),
            "3b. words with it: on, its 3 lines counted (prefill.log and a log under prefill/), counted",
        )
        p = post(
            t,
            "leak",
            "ATOM_PD_EARLY_HANDOFF=0",
            nested=["[OFFLOAD-PERF] from the container's env"],
        )
        check(
            p["offload_profile"] == "off"
            and not p["verdict"]["counted"]
            and "OFFLOAD_PROFILE off in P's words, yet 1 [OFFLOAD-*] lines in P's logs"
            in p["verdict"]["bad"],
            "3c. words off but P's logs hold the lines: not counted, saying why",
        )
        p = post(t, "bare")
        check(
            (p["offload_profile"], p["offload_profile_lines"]) == (None, None),
            "3d. no env.txt, no P log (a re-judge's copy): both None, nothing judged by them",
        )


# --- 4. lane.sh's done_before -----------------------------------------------------------------------------------------
def part_4():
    lane = (HERE / "node" / "lane.sh").read_text()


    def fn(name):
        a = lane.index(f"{name}() {{")
        return lane[a : lane.index("\n}\n", a) + 3]




    def done(post_fields, *, drops, kind="timed", run_env=""):
        """done_before on a counted post with `post_fields`, the tree's cell dropping the flag or not: done or not."""
        with tempfile.TemporaryDirectory() as t:
            cell = Path(t) / "tree" / "hpsnx9" / "ATOM" / "spike" / "cells"
            cell.mkdir(parents=True)
            (cell / "HPP.sh").write_text(
                'if [ -z "${HPP_KEEP_OFFLOAD_PROFILE:-}" ]; then :; fi\n'
                if drops
                else "# before v12b\n"
            )
            (Path(t) / "res" / "HP_c016_x9t1").mkdir(parents=True)
            (Path(t) / "res" / "HP_c016_x9t1" / "post.json").write_text(
                json.dumps(
                    {
                        "sha": SHA,
                        "hp_manifest_sha256": PKG,
                        "rc": [0, 0],
                        "verdict": {"counted": True},
                        **post_fields,
                    }
                )
            )
            s = (
                f"git() {{ echo {SHA}; }}\nhm_of() {{ echo {PKG}; }}\n{fn('want_profile')}{fn('done_before')}"
                f"done_before HP_c016_x9t1 hpsnx9 {kind} && echo DONE || echo NOT"
            )
            r = bash(s, B=t, RES=str(Path(t) / "res"), V=str(HERE), RUN_ENV=run_env)
            return r.stdout.strip() or r.stderr.strip()


    check(
        done({"offload_profile": "off"}, drops=True) == "DONE",
        "4a. an off post on a tree whose cell drops it: done",
    )
    check(
        done({}, drops=True) == "NOT",
        "4b. a post from before the field (on) on a tree whose cell drops it: not done",
    )
    check(
        done({"offload_profile": "off"}, drops=False) == "NOT",
        "4c. an off post on a tree whose cell keeps it: not done",
    )
    check(
        done({}, drops=False) == "DONE",
        "4d. a post from before the field on a tree staged before: done, as before",
    )
    check(
        done(
            {"offload_profile": "on"},
            drops=True,
            kind="repeat",
            run_env="X=1 HPP_KEEP_OFFLOAD_PROFILE=1",
        )
        == "DONE"
        and done(
            {"offload_profile": "on"},
            drops=True,
            kind="timed",
            run_env="HPP_KEEP_OFFLOAD_PROFILE=1",
        )
        == "NOT",
        "4e. RUN_ENV's HPP_KEEP_OFFLOAD_PROFILE=1 keeps it for an untimed run only (a timed run gets no RUN_ENV)",
    )
    check(
        done({"offload_profile": None}, drops=True) == "NOT",
        "4f. a post whose words were not recorded: not done",
    )


# --- 5. table.py ------------------------------------------------------------------------------------------------------
def part_5():


    def table(posts):
        with tempfile.TemporaryDirectory() as t:
            for tag, point, state in posts:
                d = Path(t) / tag
                d.mkdir()
                f = {
                    "tag": tag,
                    "kind": "timed",
                    "point": point,
                    "sha": "f" * 40,
                    "hp_manifest_sha256": PKG,
                    "label": "x9",
                    "client_wall_s": 600.0,
                    "window_s": 500.0,
                    "rc": [0, 0],
                    "causality_ok": True,
                    "verdict": {
                        "counted": True,
                        "void": False,
                        "void_why": [],
                        "provisional": [],
                        "bad": [],
                    },
                }
                if state is not None:
                    f["offload_profile"] = state
                (d / "post.json").write_text(json.dumps(f))
            r = subprocess.run(
                [sys.executable, "-B", "-I", str(HERE / "table.py"), t],
                capture_output=True,
                text=True,
                check=False,
            )
            return r.stdout + r.stderr


    out = table(
        [
            ("HP_c016_time", "c16", "off"),
            ("HP_c016_warm", "c16", "on"),
            ("HP_c064_time", "c64", "off"),
        ]
    )
    row = {ln.split("|")[1].strip(): ln for ln in out.splitlines() if ln.startswith("| c")}
    check(
        "refused: its counted runs mix OFFLOAD_PROFILE off and on" in row.get("c16", "")
        and "| - | - |" in row.get("c16", "")
        and "REFUSED: counted runs with OFFLOAD_PROFILE on and off in one cell: c16" in out,
        "5a. a cell whose counted runs mix on and off: refused, no figure, named below the table",
    )
    check(
        "OFFLOAD_PROFILE in P: off in every counted run; the real recordings ran with it on"
        in out
        and "offload_profile=off" in out,
        "5b. the table says its counted runs ran with it off, the reals on; each run line its state",
    )
    out = table([("HP_c016_time", "c16", "off"), ("HP_c064_time", "c64", None)])
    row = {ln.split("|")[1].strip(): ln for ln in out.splitlines() if ln.startswith("| c")}
    check(
        "OFFLOAD_PROFILE in P: by row (flags)" in out
        and "OFFLOAD_PROFILE off" in row.get("c16", "")
        and "OFFLOAD_PROFILE on" in row.get("c64", ""),
        "5c. rows of both states (no cell mixed): each row flagged with its state",
    )


for part in (part_1, part_2, part_3, part_4, part_5):  # a part that cannot run (a kit without its piece) fails, the rest run
    try:
        part()
    except Exception as e:  # noqa: BLE001
        check(False, f"{part.__name__} did not run: {e.__class__.__name__}: {str(e)[:200]}")
print(f"{ok}/{n} pass")
sys.exit(ok != n)
