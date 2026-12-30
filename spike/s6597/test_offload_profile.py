# SPDX-License-Identifier: MIT
"""test_offload_profile.py: P's OFFLOAD_PROFILE, dropped by cells/HPP.sh from v12b on, recorded a run and never mixed
(stdlib only; python3 -B -I test_offload_profile.py, in the git clone). Each part on this kit's own files:

1. cells/HPP.sh's drop (its block run in bash): OFFLOAD_PROFILE=1 out of P's words, listed as added; kept under
   HPP_KEEP_OFFLOAD_PROFILE=1; words without it untouched.
2. rules.offload_profile_of_words / offload_profile: ATOM's flag reading, the last word winning; a post from before the
   field is on.
3. post6597.py on stub runs: offload_profile from env.txt's PREFILL_ENV; offload_profile_lines from P's own logs, the
   files under RUN/sim/prefill*/ (server.log, or server.log.gz), None when none was read (deploy.sh's command log
   RUN/sim/prefill.log is not one), a re-judge's copy keeping the node's count; a run whose words say off is not
   counted when its P logs hold [OFFLOAD-*] lines, nor when none was read (unverified).
4. node/lane.sh's done_before with node/profile.sh (run in bash, git and the package stubbed): a post of the other
   state is not done; KEEP_PROFILE_TREES (default keep_profile_trees.txt) keeps a tree on, its timed runs handed
   HPP_KEEP_OFFLOAD_PROFILE=1.
5. table.py: a cell whose counted runs mix on and off is refused; the table says which state its runs ran in.
Prints one line a check and "N/N pass".
"""

import gzip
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
SHA, PKG = "a" * 40, "b" * 64


def check(cond, what):
    global ok, n
    n += 1
    ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {what}")


def bash(script, unset=(), **env):
    e = {k: v for k, v in os.environ.items() if k not in unset}
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**e, **env},
        check=False,
    )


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
            s,
            unset=("HPP_KEEP_OFFLOAD_PROFILE",),
            **({"HPP_KEEP_OFFLOAD_PROFILE": keep} if keep else {}),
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
    def post(
        t,
        tag,
        prefill_env=None,
        cmdlog=None,
        server=None,
        gz=None,
        rank=None,
        earlier=None,
    ):
        """post6597.py over a stub run (counted on every other rule): env.txt's PREFILL_ENV (None: no env.txt); P's
        logs, each a list of lines: cmdlog RUN/sim/prefill.log (deploy.sh's command log), server
        RUN/sim/prefill/server.log, gz RUN/sim/prefill/server.log.gz, rank RUN/sim/prefill/rank0/x.log; earlier, a
        post.json already there (a re-judge's copy) with that offload_profile_lines. Returns its post.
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

        def text(xs):
            return "".join(x + "\n" for x in xs)

        if cmdlog is not None:
            (d / "sim" / "prefill.log").write_text(text(cmdlog))
        if server is not None or gz is not None or rank is not None:
            (d / "sim" / "prefill").mkdir()
        if server is not None:
            (d / "sim" / "prefill" / "server.log").write_text(text(server))
        if gz is not None:
            with gzip.open(d / "sim" / "prefill" / "server.log.gz", "wt") as f:
                f.write(text(gz))
        if rank is not None:
            (d / "sim" / "prefill" / "rank0").mkdir()
            (d / "sim" / "prefill" / "rank0" / "x.log").write_text(text(rank))
        if earlier is not None:
            (d / "post.json").write_text(json.dumps({"offload_profile_lines": earlier}))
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
        out = d / "post.v8.json" if earlier is not None else d / "post.json"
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
                f"out={out}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.read_text())

    def fields(p):
        return p["offload_profile"], p["offload_profile_lines"], p["verdict"]["counted"]

    off, on = "ATOM_PD_EARLY_HANDOFF=0", "OFFLOAD_PROFILE=1 ATOM_PD_EARLY_HANDOFF=0"
    cmd = [
        "exec python3 -c 'from atom.compass.cli import main; main()' run ...",
        "pid 4242",
    ]
    with tempfile.TemporaryDirectory() as t:
        p = post(t, "off", off, cmdlog=cmd, server=["[EARLY-LOAD] last 60s"])
        check(
            fields(p) == ("off", 0, True),
            f"3a. off, its server.log read without the lines: 0 lines, counted ({p['verdict']['bad']})",
        )
        p = post(
            t,
            "on",
            on,
            cmdlog=cmd,
            server=["[OFFLOAD-PERF] x", "y"],
            rank=["[OFFLOAD-SAVE-PROF] a", "[OFFLOAD-LOAD-PROF] b"],
        )
        check(
            fields(p) == ("on", 3, True),
            "3b. on: its 3 lines counted (server.log and a log further under prefill/), counted",
        )
        p = post(
            t,
            "leak",
            off,
            cmdlog=cmd,
            server=["[OFFLOAD-PERF] from the container's env"],
        )
        check(
            not p["verdict"]["counted"]
            and "OFFLOAD_PROFILE off in P's words, yet 1 [OFFLOAD-*] lines in P's logs"
            in p["verdict"]["bad"],
            "3c. present with lines: off in the words, a line in server.log: not counted, saying why",
        )
        p = post(t, "missing", off, cmdlog=cmd + ["[OFFLOAD-PERF] not P's own log"])
        check(
            fields(p) == ("off", None, False)
            and "OFFLOAD_PROFILE off in P's words, unverified: no P log read (RUN/sim/prefill*/)"
            in p["verdict"]["bad"],
            "3d. missing: server.log gone, the command log alone (not read): None, unverified, not counted",
        )
        p = post(
            t,
            "gz_on",
            on,
            cmdlog=cmd,
            gz=["[OFFLOAD-PERF] a", "[OFFLOAD-SAVE-PROF] b", "c"],
        )
        check(
            fields(p) == ("on", 2, True),
            "3e. gz: server.log.gz read, its 2 lines counted (a K2-style gzipped log)",
        )
        p = post(t, "gz_off", off, cmdlog=cmd, gz=["[OFFLOAD-LOAD-PROF] a"])
        check(
            not p["verdict"]["counted"]
            and "yet 1 [OFFLOAD-*] lines" in " ".join(p["verdict"]["bad"]),
            "3f. gz with a line, off in the words: not counted",
        )
        p = post(t, "gz_clean", off, cmdlog=cmd, gz=["[EARLY-LOAD] x"])
        check(
            fields(p) == ("off", 0, True),
            "3g. gz read without the lines, off: 0 lines, counted",
        )
        p = post(t, "rejudge", off, earlier=0)
        check(
            fields(p) == ("off", 0, True),
            "3h. a re-judge's copy (no P log): the node's post's 0 lines kept, counted",
        )
        p = post(t, "bare")
        check(
            fields(p) == (None, None, True),
            "3i. no env.txt, no P log: both None, nothing judged by them",
        )


# --- 4. lane.sh's done_before, profile.sh --------------------------------------------------------------------------
def part_4():
    lane = (HERE / "node" / "lane.sh").read_text()

    def fn(name):
        a = lane.index(f"{name}() {{")
        return lane[a : lane.index("\n}\n", a) + 3]

    def done(post_fields, *, drops, kind="timed", run_env="", keep=None):
        """done_before on a counted post with `post_fields`, the tree's cell dropping the flag or not, KEEP_PROFILE_TREES
        `keep` (None: unset, the VER's default list): done or not."""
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
                f'git() {{ echo {SHA}; }}\nhm_of() {{ echo {PKG}; }}\n. "$V/node/profile.sh"\n{fn("done_before")}'
                f"done_before HP_c016_x9t1 hpsnx9 {kind} && echo DONE || echo NOT"
            )
            env = {
                "B": t,
                "RES": str(Path(t) / "res"),
                "V": str(HERE),
                "RUN_ENV": run_env,
            }
            if keep is not None:
                env["KEEP_PROFILE_TREES"] = keep
            r = bash(s, unset=("KEEP_PROFILE_TREES",), **env)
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
        "4e. RUN_ENV's HPP_KEEP_OFFLOAD_PROFILE=1 keeps it for an untimed run only (RUN_ENV reaches no timed run)",
    )
    check(
        done({"offload_profile": None}, drops=True) == "NOT",
        "4f. a post whose words were not recorded: not done",
    )
    check(
        done({}, drops=True, keep="hpsnz9 hpsnx9") == "DONE"
        and done({"offload_profile": "off"}, drops=True, keep="hpsnx9") == "NOT",
        "4g. KEEP_PROFILE_TREES names the tree: its timed runs keep it on (a legacy on post done, an off one not)",
    )
    keep_file = (HERE / "keep_profile_trees.txt").read_text().split()
    want = 'mkdir -p "$B/tree/$1/ATOM/spike/cells"; echo HPP_KEEP_OFFLOAD_PROFILE > "$B/tree/$1/ATOM/spike/cells/HPP.sh"; want_profile "$1" timed'
    with tempfile.TemporaryDirectory() as t:
        r = [
            bash(
                f'. "$V/node/profile.sh"; set -- {tr}; {want}',
                unset=("KEEP_PROFILE_TREES",),
                V=str(HERE),
                B=t,
                **({"KEEP_PROFILE_TREES": k} if k is not None else {}),
            ).stdout.strip()
            for tr, k in (
                ("hpsnm8", None),
                ("hpsnn8", None),
                ("hpsnp9", None),
                ("hpsnm8", ""),
            )
        ]
    check(
        all(x in keep_file for x in ("hpsnm8", "hpsnn8", "hpsnpT", "hpstk0", "hpstkT"))
        and r == ["on", "on", "off", "off"],
        f"4h. the default list (keep_profile_trees.txt) keeps hpsnm8 / hpsnn8 (and hpsnpT, hpstk0, hpstkT) on, a new tree"
        f" off; set empty, none ({r})",
    )
    line = next(
        x.strip()
        for x in lane.splitlines()
        if x.strip().startswith('keeps_profile "$tree" && env+=')
    )
    got = [
        bash(
            f'. "$V/node/profile.sh"; env=(); tree=hpsnx9; kind=timed\n{line}\necho "${{env[*]}}"',
            unset=("KEEP_PROFILE_TREES",),
            V=str(HERE),
            KEEP_PROFILE_TREES=k,
        ).stdout.strip()
        for k in ("hpsnx9", "hpsnm8")
    ]
    check(
        got == ["-e HPP_KEEP_OFFLOAD_PROFILE=1", ""],
        "4i. lane.sh hands a kept tree's timed run HPP_KEEP_OFFLOAD_PROFILE=1 (HPP.sh keeps the word, 1b); others none",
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
    row = {
        ln.split("|")[1].strip(): ln for ln in out.splitlines() if ln.startswith("| c")
    }
    check(
        "refused: its counted runs mix OFFLOAD_PROFILE off and on" in row.get("c16", "")
        and "| - | - |" in row.get("c16", "")
        and "REFUSED: counted runs with OFFLOAD_PROFILE on and off in one cell: c16"
        in out,
        "5a. a cell whose counted runs mix on and off: refused, no figure, named below the table",
    )
    check(
        "OFFLOAD_PROFILE in P: off in every counted run; the real recordings ran with it on"
        in out
        and "offload_profile=off" in out,
        "5b. the table says its counted runs ran with it off, the reals on; each run line its state",
    )
    out = table([("HP_c016_time", "c16", "off"), ("HP_c064_time", "c64", None)])
    row = {
        ln.split("|")[1].strip(): ln for ln in out.splitlines() if ln.startswith("| c")
    }
    check(
        "OFFLOAD_PROFILE in P: by row (flags)" in out
        and "OFFLOAD_PROFILE off" in row.get("c16", "")
        and "OFFLOAD_PROFILE on" in row.get("c64", ""),
        "5c. rows of both states (no cell mixed): each row flagged with its state",
    )


for part in (
    part_1,
    part_2,
    part_3,
    part_4,
    part_5,
):  # a part that cannot run (a kit without its piece) fails, the rest run
    try:
        part()
    except Exception as e:  # noqa: BLE001
        check(
            False,
            f"{part.__name__} did not run: {e.__class__.__name__}: {str(e)[:200]}",
        )
print(f"{ok}/{n} pass")
sys.exit(ok != n)
