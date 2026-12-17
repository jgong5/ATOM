# SPDX-License-Identifier: MIT
"""The sizing backtest: a grid point's configuration rebuilt from its run
file and its grid's variables, or from its grid's composition; the 1P1D
command `check.serving` makes of it; and a run's counts over stated inputs."""

import importlib
import json
import subprocess
import sys

from test_advice_replay import _one_chain

from compass.engines.atom.advice import check, size_inputs
from compass.tools.advice import size

P_ARGS = ["-tp", "2", "--model", "/m"]
D_ARGS = ["-tp", "4", "--model", "/m", "--method", "mtp"]
#: A roof4 grid's variables: deploy.sh's process ones and the prefill side's.
ENV_SCRIPT = "export A=1 B=2 PREFILL_ENV='C=3' DECODE_ENV='E=6'\nLOCAL=4\n"
ENV_SCRIPT += "export TRACES={traces}\n"
EXPORTED = {"A": "1", "B": "2", "PREFILL_ENV": "C=3", "DECODE_ENV": "E=6"}
#: A DeepSeek-V4.1 grid's envR.sh: case 2 is 2P1D, a P DEP4 and a D TP8.
ENVR = """
DATA={root}/c512 LAWS={root}/store ATOMESH=/atomesh D_AITER=d0
P_DEV="--device mi355x --ptl disabled" COMMON="A=1 B=2"
ROUTER_ARGS="--cache-threshold 1.0 --request-timeout-secs 9"
export TRACES=/t X=9
case_of() {{ echo 2 4 1 T 8; }}
p_fit() {{ echo fit$1; }}
p_aiter() {{ echo p$1; }}
d_env() {{ echo D_ONLY=$1; }}
p_only() {{ echo P_ONLY=$1; }}
store_gib() {{ [ "$1" -le 512 ] && echo 256 || echo 2048; }}
argsR() {{ echo -tp $2 --model /m; }}
"""


def _row(tag, conc=8, gpus=6, ttft_s=1.0):
    return {"tag": tag, "conc": conc, "gpus": gpus, "ttft_ms": [0, 0, ttft_s * 1e3, 0]}


def _grid(tmp_path, *points):
    """A roof4 grid of `points`, each ``(row, run flags, prefill count)``: its
    summary, each point's run file and the grid's env script."""
    root = tmp_path / "grid"
    for d in ("summary", "bin"):
        (root / d).mkdir(parents=True, exist_ok=True)
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(_one_chain(5, 40)) + "\n")
    (root / "bin" / "env_m.sh").write_text(ENV_SCRIPT.format(traces=traces))
    for row, flags, prefills in points:
        command = ["deploy.sh", "/o", "run", "--device", "mi355x", "--ptl", "disabled"]
        command += ["--store", "/s", "--step-roofline", "--network", "/n.json"]
        command += ["--rare-full-gc", "--mooncake-store", "/gone.json", *flags]
        command += ["--prefill", "--env", "D=4", "--", *P_ARGS] * prefills
        command += ["--decode", "--on", "env -u A E=5", "--", *D_ARGS]
        command += ["--router", "--", "--prefill-policy", "round_robin"]
        ran = {
            "command": command,
            "run_file": {"mooncake_store": {"capacity_bytes": 7}},
        }
        (root / "results" / row["tag"]).mkdir(parents=True)
        (root / "results" / row["tag"] / "run.json").write_text(json.dumps(ran))
    rows = [{"model": "m", "case": "M1"} | row for row, _, _ in points]
    (root / "summary" / "g.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    return root / "summary", traces


def _sides(command):
    """Each side's variables and ATOM arguments in a 1P1D `deploy.sh run`
    command."""
    at = [command.index(m) for m in ("--prefill", "--decode", "--router")]
    sides = {}
    for side, start, end in zip(("prefill", "decode"), at, at[1:]):
        block = command[start + 1 : end]
        cut = block.index("--")
        sides[side] = dict(w.split("=", 1) for w in block[1:cut:2]), block[cut + 1 :]
    return sides


def test_a_roof4_point_rebuilds_from_its_run_file_and_starts_as_it_ran(tmp_path):
    summaries, traces = _grid(tmp_path, (_row("m_c8", gpus=8), [], 2))
    row = json.loads((summaries / "g.jsonl").read_text())
    point = size.configuration(row, summaries, tmp_path / "out")
    p_env = EXPORTED | {"TRACES": str(traces), "C": "3", "D": "4"}
    # The decode's --on prefix sets E=5; its side's DECODE_ENV, applied after, wins.
    d_env = EXPORTED | {"TRACES": str(traces), "E": "6"}
    del d_env["A"]
    entry = tmp_path / "out" / "entries" / "m_c8.json"
    assert point == size.Point(
        "m_c8",
        8,
        {"prefill": 2, "decode": 1},
        8,
        {"device": "mi355x", "ptl": "disabled", "network": "/n.json"},
        "/s",
        str(entry),
        {
            "prefill": {"args": P_ARGS, "env": p_env},
            "decode": {"args": D_ARGS, "env": d_env},
        },
        ["--prefill-policy", "round_robin"],
        str(traces),
    )
    assert json.loads(entry.read_text()) == {"capacity_bytes": 7}
    one = {"instances": point.instances, "counts": {"prefill": 1, "decode": 1}}
    command, _ = check.serving(
        point.machine,
        size._candidate(point),
        one,
        size_inputs.ROOFLINE,
        "/task",
        tmp_path / "at",
    )
    assert command[command.index("--mooncake-store") + 1] == str(entry)
    assert command[command.index("--network") - 1 : command.index("--network") + 2] == [
        "--kv-over-network",
        "--network",
        "/n.json",
    ]
    assert _sides(command) == {"prefill": (p_env, P_ARGS), "decode": (d_env, D_ARGS)}


def test_a_dsv41_point_rebuilds_from_its_grid_s_composition(tmp_path):
    root = tmp_path / "dsv"
    (root / "summary").mkdir(parents=True)
    (root / "envR.sh").write_text(ENVR.format(root=root))
    fit = root / "c512" / "fitsL" / "fit4"
    fit.mkdir(parents=True)
    (root / "entry.json").write_text(
        json.dumps({"capacity_bytes": 1, "world": 1, "clear_between_client_runs": 1})
    )
    (fit / "laws.env").write_text(
        f"ENTRY={root}/entry.json\nLINK=/link.json\nIDLE=0.5\n"
    )
    (fit / "keyed-prefill.env").write_text("K=7\n")
    (fit / "store_addr.json").write_text(
        json.dumps({"master": "h:1", "metadata": "m", "owner": "r0"})
    )
    row = {"tag": "k2_c1024", "case": 2} | _row("k2_c1024", conc=1024, gpus=16)
    point = size.configuration(row, root / "summary", tmp_path / "out")
    exported = {"TRACES": "/t", "X": "9", "K": "7", "COMPASS_IDLE_DP_GROUP_S": "0.5"}
    exported |= {"WAIT_S": "3600", "ATOMESH": "/atomesh"}
    exported["PREFILL_ENV"] = "A=1 B=2 K=7 COMPASS_EXPERIMENT_SIDE_AITER=p4"
    exported["DECODE_ENV"] = "A=1 B=2 D_ONLY=T K=7 COMPASS_EXPERIMENT_SIDE_AITER=d0"
    side = {"A": "1", "B": "2", "K": "7"}
    store = {"mooncake_store.local_hostname": "h", "mooncake_store.protocol": "rdma"}
    store |= {"mooncake_store.master": "h:1", "mooncake_store.metadata": "m"}
    store["mooncake_store.owner_rdma_devices"] = "r0"
    p_env = (
        exported
        | side
        | {"COMPASS_EXPERIMENT_SIDE_AITER": "p4", "ATOM_KV_OFFLOAD": "mooncake_store"}
    )
    p_env |= {
        "ATOM_KV_OFFLOAD_EXTRA_CONFIG": json.dumps(store, separators=(",", ":")),
        "P_ONLY": "4",
    }
    d_env = exported | side | {"D_ONLY": "T", "COMPASS_EXPERIMENT_SIDE_AITER": "d0"}
    entry = tmp_path / "out" / "entries" / "k2_c1024.json"
    assert point == size.Point(
        "k2_c1024",
        1024,
        {"prefill": 2, "decode": 1},
        16,
        {
            "device": "mi355x",
            "ptl": "disabled",
            "network": "/link.json",
            "stack": "rocm 7.2.4 / aiter d0 / rccl 2.27.7 / torch 2.10.0+rocm7.2.4.git3d3aa833",
        },
        str(root / "store"),
        str(entry),
        {
            "prefill": {"args": ["-tp", "4", "--model", "/m"], "env": p_env},
            "decode": {"args": ["-tp", "8", "--model", "/m"], "env": d_env},
        },
        ["--cache-threshold", "1.0", "--request-timeout-secs", "9"],
        "/t",
    )
    assert json.loads(entry.read_text()) == {"capacity_bytes": 2048 << 30, "world": 1}


def _inputs(mu):
    """`size_inputs.inputs`' stand-in: a 2-GPU prefill and a 4-GPU decode
    instance, `mu` tokens a second at c8."""
    got = {
        f"{s}.{k}": v
        for s in ("prefill", "decode")
        for k, v in (("kv", 1e6), ("slots", 64), ("dp", 1))
    }
    got |= {
        "prefill.gpus": 2,
        "decode.gpus": 4,
        "mu": {"8": mu, "16": mu},
        "itl": {"8": [0.01] * 64, "16": [0.01] * 64},
    }
    got |= {
        "prefill_policy": "cache_aware",
        "decode_policy": "cache_aware",
        "threshold": 0.3,
    }
    got |= {"tier": 0, "store": 0, "admission": None, "transfer": (0.0, 0.0)}
    got |= {"dp_aware": False, "dp_load_balance": "least_requests"}
    return {k: size_inputs.Input(v, "stated") for k, v in got.items()}


def test_a_run_prints_both_counts_each_wrong_point_and_each_refusal(
    tmp_path, monkeypatch, capsys
):
    starts = []
    monkeypatch.setattr(size_inputs, "start", lambda *a: starts.append(a[2]))
    monkeypatch.setattr(size_inputs, "inputs", lambda *a: _inputs(10.0))
    summaries, _ = _grid(
        tmp_path,
        (_row("m_1p_c8", gpus=6), [], 1),
        (_row("m_2p_c8", gpus=8, ttft_s=9.0), [], 2),
        (_row("m_1p_c16", conc=16, ttft_s=9.0), [], 1),
        (_row("m_offload_c16", conc=16, ttft_s=9.0), ["--lmcache-offload", "/l"], 1),
        (_row("m_7_gpus_c8", gpus=7), [], 1),
        (_row("m_apart_c8"), [], 1),
    )
    pairs = {"P TP2, D TP4": ["m_1p_c8", "m_2p_c8", "m_1p_c16"]}
    pairs |= {"offload": ["m_offload_c16"], "miscounted": ["m_7_gpus_c8"]}
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"M": pairs}))
    out = tmp_path / "out"
    size.main(
        [
            "--backtest",
            str(summaries),
            "--points",
            str(points),
            "--store",
            "/s",
            "/task",
            "--out",
            str(out),
        ]
    )
    said = capsys.readouterr().out.splitlines()
    assert len(starts) == 2 and starts[0]["counts"] == {"prefill": 1, "decode": 1}
    assert "points called right: 2 of 5" in said
    assert (
        "(model, concurrency) groups whose smallest stable GPU count matches: 0 of 2"
        in said
    )
    wrong = [
        line
        for line in said
        if line.startswith(
            "  M m_1p_c8, c8, 6 GPUs, TTFT p90 1.00 s: 1P1D called unstable;"
        )
    ]
    assert len(wrong) == 1 and "prefill load" in wrong[0] and wrong[0].endswith("binds")
    refused = [line.split(": refused: ")[1] for line in said if ": refused: " in line]
    assert refused[0].startswith("run flags --lmcache-offload")
    assert refused[1] == "m_7_gpus_c8 ran 7 GPUs; its sides count 6"
    assert "  M c8: smallest stable 6, called none" in said
    # c16's one called point matches, and its refused one leaves the group unmatched.
    assert "  M c16: smallest stable none, called none" in said
    assert said[-1] == "not counted: m_apart_c8"
    held = json.loads((out / "backtest.json").read_text())
    assert [h["tag"] for h in held] == [t for tags in pairs.values() for t in tags]
    assert held[0]["inputs"]["mu"] == {"value": 10.0, "source": "stated"}


def test_the_backtest_runs_under_its_old_package_name():
    import atom.compass  # noqa: F401, the old names' finder

    assert importlib.import_module("atom.compass.advice.size") is size
    done = subprocess.run(
        [sys.executable, "-m", "atom.compass.advice.size", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0 and "--backtest" in done.stdout, done.stderr
