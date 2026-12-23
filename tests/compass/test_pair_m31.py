# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/m31.json`, MiniMax-M3.1-Flash's side-pair config, as the pair tools take it: `calibrate.sh`
on it in `test_pair_calibrate.py`'s stub tree, for the case's pair P TP1.PP4 + D DEP2 as the budget space's recipe
resolves its two sides, and `fit.sh` on synthetic records of that pair and of one with a one-rank decode, as
`test_pair_fit.py` runs it. CPU only."""

import json
import sys
from pathlib import Path

import pytest
from test_pair_calibrate import _logged, _run, _setup, _status, _took
from test_pair_fit import FITS, MODEL, fake_tree, given, run

from compass.tools.advice.space import expand

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "scripts" / "compass" / "pair"
CONFIG = PAIR / "m31.json"
BUDGET = ROOT / "scripts/compass/spaces/minimax-m31-budget-mi355x-pit2.json"
#: Calibration A's client points, by concurrency, and the second record's, `hi`; the trace points, each a traced
#: record of its own, with its seed, `trace16b` repeating `trace16`'s shape; and the Store of the case's recipe, four
#: 400 GiB owners.
CAL, HI = (1, 2, 4, 8, 16, 32, 64, 128, 256), (64, 128)
TRACED = (
    ("trace16", 16, 20260707),
    ("trace4", 4, 20260707),
    ("trace16b", 16, 20260708),
)
STORE_BYTES = 4 * 400 * 2**30
#: deploy.sh in the stub tree: the stub, its WAIT_S logged first, and at its stop the decode side's acceptance
#: written at the forced length MiniMax-M3.1-Flash's sides state, 4.04 (1 + (3 x 24 + 4) / 25).
DEPLOY = """#!/bin/bash
echo "wait ${WAIT_S:-unset}" >>"$LOG"
"$(dirname "$0")/deploy_stub.sh" "$@" &
stub=$!
trap 'kill -TERM $stub; wait $stub
echo "{\\"distribution\\": {\\"3\\": 24, \\"4\\": 1}}" >"$1/decode/steps/dp0.acceptance.json"; exit 0' TERM
wait $stub
"""


def sides() -> dict:
    """Each side's ATOM arguments after --model, P TP1.PP4 and D DEP2 with MTP, as the budget space resolves them."""
    layouts = expand(BUDGET)["layouts"]
    return {
        side: " ".join(
            next(
                one["instance"]["args"][2:]
                for one in layouts[side]
                if (one["name"], one["mtp"]) == (name, True)
            )
        )
        for side, name in (("prefill", "TP1.PP4"), ("decode", "DEP2"))
    }


def test_calibrate_sh_records_and_fits_the_case_s_pair_with_no_design_or_params_step(
    tmp_path,
):
    args = sides()
    env = _setup(
        tmp_path,
        PREFILL_GPU="0,1,2,3",
        DECODE_GPU="4,5",
        PREFILL_ARGS=args["prefill"],
        DECODE_ARGS=args["decode"],
    )
    env.pop("WAIT_S", None)
    tree, o = tmp_path / "ATOM", tmp_path / "o"
    (tree / "compass/engines/atom/drive/serve.py").write_text("TRACE_STOP_S = 3600\n")
    deploy = tree / "scripts/compass/deploy.sh"
    deploy.rename(deploy.with_name("deploy_stub.sh"))
    deploy.write_text(DEPLOY)
    deploy.chmod(0o755)
    # The stub's run.json states the ATOM digest of the tree, which serve.py joins.
    digest = [
        sys.executable,
        PAIR / "digest.py",
        "atom",
        "compass/engines/atom/run/__init__.py",
    ]
    env["DIGEST"] = run(*digest, cwd=tree).stdout.strip()

    r = _run(tmp_path, env, "calibrate.sh", o, CONFIG)

    assert r.returncode == 0, r.stdout + r.stderr
    store = o / "store"

    def served(wait, trace, points, duration, start, seed):
        pair = f"--prefill --gpu 0,1,2,3{trace} -- --model /m {args['prefill']} "
        pair += (
            f"--decode --gpu 4,5 -- --model /m {args['decode']} --router -- --dp-aware"
        )
        warm = "client warm --agentx --concurrency 8 --duration 1800 [] traces.jsonl"
        lines = [f"store {STORE_BYTES}", f"wait {wait}"]
        lines.append(f"deploy record --kv-over-network --store {store} {pair}")
        lines += [f"{warm} inflight=0", "warm stopped at 8 rails"]
        for c in points:
            sent = f"--traces 256-392 --concurrency {c} --duration {duration}"
            sent += f" [--random-seed {seed}{start}] traces.jsonl inflight=0"
            lines += [f"store {STORE_BYTES}", f"client c{c}:{duration} {sent}"]
        return [*lines, "stop"]

    first = " --trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0"
    logged = _logged(
        tmp_path, "compass", "store", "wait", "deploy", "client", "warm", "stop"
    )
    # Each trace point on a deployment of its own, as calibration A's were: on one, the
    # second would resend the first's prompts, which the prefix cache serves.
    assert logged[:-4] == [
        f"compass measure memory --gpu 0,1,2,3 --store {store} --out {o}/memory_prefill",
        f"compass measure memory --gpu 4,5 --store {store} --out {o}/memory_decode",
        *[
            line
            for _, c, seed in TRACED
            for line in served(4200, " --trace", [c], 120, "", seed)
        ],
        *served("unset", "", CAL, 900, first, 20260707),
        *served("unset", "", HI, 900, first, 20260708),
    ]
    # hi in every fit, the traced records in the prefill step fit alone.
    traced = [[f"{o}/{r}/" in line for r, *_ in TRACED] for line in logged[-4:]]
    assert [line.split()[2] for line in logged[-4:]] == ["host", "steps"] * 2
    assert traced == [[False] * 3, [True] * 3, [False] * 3, [False] * 3]
    assert all(f"{o}/hi/" in line for line in logged[-4:])
    tools = ("design.py", "derive_start.py", "derive_admit.py", "fit_admit.py")
    assert _logged(tmp_path, *tools, "pwfit.py") == []
    assert _status(o) == [
        *_took("memory_prefill", "memory_decode", "record_trace16", "record_trace4"),
        *_took("record_trace16b", "record_cal", "record_hi", "fit", "pair"),
        "end calibration",
    ]
    pair = json.loads((store / "pairs" / "o.json").read_text())
    assert pair["run_switches"] == {}
    assert pair["covered"] == {"prefill": 256, "decode": 256}
    records = ("cal", "hi", "trace16", "trace16b", "trace4")
    assert pair["records"] == {r: f"{o}/{r}" for r in records}
    for record, *_ in TRACED:
        assert (o / record / "check.txt").read_text().endswith("check: passed\n")


def recorded(tmp_path: Path, decode_ranks: int) -> tuple[Path, Path]:
    """A fake tree, and OUT holding each point of m31.json's records, a client run, beside both sides of each
    record, run at the tree's ATOM digest, the prefill side at one data-parallel rank, the decode side at
    `decode_ranks`."""
    tree = fake_tree(tmp_path)
    digest = run(
        sys.executable,
        PAIR / "digest.py",
        "atom",
        "compass/engines/atom/run/__init__.py",
        cwd=tree,
    ).stdout.strip()
    out = tmp_path / "out"
    for record, points in json.loads(CONFIG.read_text())["records"]["points"].items():
        for side, ranks in (("prefill", 1), ("decode", decode_ranks)):
            steps = out / record / "real" / side / "steps"
            steps.mkdir(parents=True)
            key = {"host_key": {"atom": digest}}
            (steps.parent / "run.json").write_text(json.dumps(key))
            engine = {"data_parallel_size": ranks}
            (steps / "dp0.engine.json").write_text(json.dumps(engine))
        for p in points:
            (out / record / p["point"] / "artifacts").mkdir(parents=True)
            (out / record / p["point"] / "artifacts/client_run.json").write_text("{}")
    return tree, out


@pytest.mark.parametrize("decode_ranks", [2, 1], ids=["D_DEP2", "D_TP2"])
def test_fit_sh_takes_cold_peer_rows_on_a_side_of_several_ranks_alone(
    tmp_path, decode_ranks
):
    tree, out = recorded(tmp_path, decode_ranks)
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert p.returncode == 0, p.stderr
    assert [line.split(": ")[0] for line in p.stdout.splitlines()] == list(FITS)

    def runs(record, side, points, duration):
        server, words = str(out / record / "real" / side), []
        for c in points:
            export = out / record / f"c{c}:{duration}" / "artifacts/client_run.json"
            words += ["--client-run", server, str(export)]
        return words

    for name in FITS:
        side, kind = name.split("/")
        read = [("cal", CAL, 900), ("hi", HI, 900)]
        if name == "prefill/steps":
            read += [(record, [c], 120) for record, c, _ in TRACED]
        head = []
        if kind == "steps":
            head = ["--backend", "step-linear", "--form", "history", "--model", MODEL]
            head += (
                ["--cold-peer-rows"] if side == "decode" and decode_ranks > 1 else []
            )
        servers = [str(out / record / "real" / side) for record, _, _ in read]
        argv = [w for record, points, s in read for w in runs(record, side, points, s)]
        tail = ["--store", str(out / "store"), "--out", str(out / "fit" / name / "out")]
        got = given(out, name)
        assert got["argv"] == ["fit", kind, *head, *servers, *argv, *tail], name
        assert got["env"] == {"COMPASS_ACCEPT_JIT_BUILDS": "1"}, name


@pytest.mark.parametrize("name", ["prefill/host", "decode/steps"])
def test_fit_sh_refuses_a_traced_record_in_another_fit(tmp_path, name):
    tree, out = recorded(tmp_path, 2)
    config = json.loads(CONFIG.read_text())
    side, kind = name.split("/")
    config["fits"][side][kind]["client_runs"]["trace4"] = ["c4:120"]
    (tmp_path / "c.json").write_text(json.dumps(config))
    p = run(PAIR / "fit.sh", out, tmp_path / "c.json", tree)
    assert p.returncode == 1, p.stderr
    assert f"{name} fit reads traced records ['trace4']" in p.stderr
    assert not (out / "fit").exists()


@pytest.mark.parametrize(
    "point, refusal",
    [
        ({"traces": None, "warmup": 1}, "states a start without traces"),
        ({"traces": "392-256"}, "is not c<C>:<S> over traces A-B, A at most B"),
        ({"start": [0.5, 0.25]}, "starts at [0.5, 0.25], not two ratios"),
    ],
)
def test_record_sh_refuses_a_traces_point_it_cannot_send_before_it_starts(
    tmp_path, point, refusal
):
    env, config = _setup(tmp_path), json.loads(CONFIG.read_text())
    c1 = config["records"]["points"]["cal"][0]
    c1 |= point
    if c1["traces"] is None:
        del c1["traces"]
    (tmp_path / "c.json").write_text(json.dumps(config))
    r = _run(tmp_path, env, "record.sh", tmp_path / "o", tmp_path / "c.json", "cal")
    assert r.returncode == 2 and f"record: cal's c1:900 {refusal}" in r.stderr
    assert not (tmp_path / "log").exists() and not (tmp_path / "o" / "cal").exists()
