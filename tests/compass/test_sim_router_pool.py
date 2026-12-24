# SPDX-License-Identifier: MIT
"""COMPASS_SIM_ROUTER_BOUNDS (scripts/compass/_lib.sh): a simulated router's wall-clock bounds at a year and its
prepare queue past any run's requests in flight (#4541); with COMPASS_SIM_ROUTER_LOG, the request-preparation pool its
recorded router's log states (#3720), less that pool's queue. The library is sourced by bash alone; no router runs.
"""

import os
import pathlib
import subprocess

import pytest

TREE = pathlib.Path(__file__).resolve().parents[2]
LIB = TREE / "scripts/compass/_lib.sh"
#: The recorded router's line as atomesh's tracing writes it, its ANSI colours in.
POOL = (
    "\x1b[2m2026-11-26 05:04:06\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mmesh::server\x1b[0m\x1b[2m:\x1b[0m "
    "Request preparation pool started \x1b[3mworkers\x1b[0m\x1b[2m=\x1b[0m64 "
    "\x1b[3mtokio_workers\x1b[0m\x1b[2m=\x1b[0m64 \x1b[3mqueue_capacity\x1b[0m\x1b[2m=\x1b[0m640 "
    "\x1b[3mmax_tokenize_bytes\x1b[0m\x1b[2m=\x1b[0m1048576\n"
)
YEAR = [
    "--request-timeout-secs",
    "31536000",
    "--prepare-queue-timeout-ms",
    "31536000000",
    "--prepare-timeout-ms",
    "31536000000",
]
#: The prepare queue a simulated router gets, in place of atomesh's 10 jobs a prepare thread.
QUEUE = ["--prepare-queue-capacity", "1048576"]
#: `atomesh launch` arguments a simulated router's caller gives, as pd_sim.sh's own.
RECIPE = "--policy random --backend atom --disable-health-check --disable-circuit-breaker --disable-retries"


def _bash(script: str, log=None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "COMPASS_SIM_ROUTER_LOG"}
    if log is not None:
        env["COMPASS_SIM_ROUTER_LOG"] = str(log)
    return subprocess.run(
        ["bash", "-c", f"source {LIB}; {script}"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _bounds(log=None) -> list[str]:
    return _bash('printf "%s\\n" "${COMPASS_SIM_ROUTER_BOUNDS[@]}"', log).stdout.split()


def test_unset_the_bounds_are_the_year_and_the_queue():
    assert _bounds() == YEAR + QUEUE


def test_a_recorded_log_sets_its_prepare_pool(tmp_path):
    log = tmp_path / "router.log"
    log.write_text(
        "starting\n" + POOL.replace("=\x1b[0m64 ", "=\x1b[0m8 ", 1) + "more\n" + POOL
    )
    assert _bounds(log) == YEAR + QUEUE + [
        "--prepare-workers",
        "64",
        "--prepare-max-tokenize-bytes",
        "1048576",
    ]


def test_a_log_with_no_pool_line_adds_nothing_and_says_so(tmp_path):
    log = tmp_path / "router.log"
    log.write_text("no pool here\n")
    got = _bash('printf "%s\\n" "${COMPASS_SIM_ROUTER_BOUNDS[@]}"', log)
    assert got.stdout.split() == YEAR + QUEUE
    assert "states no request-preparation pool" in got.stderr


def test_a_callers_own_pool_flag_is_refused_only_under_a_recorded_log(tmp_path):
    log = tmp_path / "router.log"
    log.write_text(POOL)
    refusal = "compass_sim_router_refusal 0 atom --policy random --backend atom --prepare-workers 8"
    assert "the recorded router's prepare pool" in _bash(refusal, log).stdout
    assert _bash(refusal).stdout == ""


def test_a_recorded_pool_s_queue_gives_way_to_the_bound(tmp_path):
    # 6 workers and 60 queued, atomesh's default on 12 CPUs, which a c=256
    # burst overflowed into a 503 and a P/D deadlock.
    log = tmp_path / "router.log"
    log.write_text(
        POOL.replace("=\x1b[0m64 ", "=\x1b[0m6 ").replace("=\x1b[0m640 ", "=\x1b[0m60 ")
    )
    bounds = _bounds(log)
    assert bounds.count("--prepare-queue-capacity") == 1
    assert bounds[bounds.index("--prepare-queue-capacity") + 1] == QUEUE[1]
    assert bounds[bounds.index("--prepare-workers") + 1] == "6"
    assert bounds[bounds.index("--prepare-max-tokenize-bytes") + 1] == "1048576"


@pytest.mark.parametrize("recorded", [False, True], ids=["own pool", "recorded pool"])
@pytest.mark.parametrize("lp", [0, 1], ids=["router", "router LP"])
def test_both_router_kinds_launch_on_the_bounds_each_flag_once(tmp_path, lp, recorded):
    log = tmp_path / "router.log"
    log.write_text(POOL)
    log = log if recorded else None
    assert _bash(f"compass_sim_router_refusal {lp} atom {RECIPE}", log).stdout == ""
    launched = RECIPE.split() + _bounds(log)
    flags = [w for w in launched if w.startswith("--")]
    assert len(flags) == len(set(flags)), launched
    assert launched[launched.index("--prepare-queue-capacity") + 1] == QUEUE[1]


@pytest.mark.parametrize("recorded", [False, True], ids=["own pool", "recorded pool"])
@pytest.mark.parametrize("lp", [0, 1], ids=["router", "router LP"])
@pytest.mark.parametrize(
    "words", ["--prepare-queue-capacity 60", "--prepare-queue-capacity=60"]
)
def test_a_callers_own_queue_capacity_is_refused(tmp_path, lp, recorded, words):
    log = tmp_path / "router.log"
    log.write_text(POOL)
    refusal = _bash(
        f"compass_sim_router_refusal {lp} atom {RECIPE} {words}",
        log if recorded else None,
    )
    assert refusal.stdout == (
        "the router's arguments carry --prepare-queue-capacity, the prepare queue the script sizes"
        " for a simulated router\n"
    )


CONNECTOR = "--vllm-kv-connector"


@pytest.mark.parametrize(
    "backend, words, asks",
    [
        ("atom", "--backend atom", None),
        ("atom", "--backend vllm", "--backend atom"),
        ("sglang", "--backend sglang", None),
        ("sglang", "--backend atom", "--backend sglang"),
        ("sglang", "", "--backend sglang"),
        ("vllm", f"--backend vllm {CONNECTOR} moriio-read", None),
        ("vllm", f"--backend vllm {CONNECTOR}=moriio-read", None),
        ("vllm", "--backend vllm", f"{CONNECTOR} moriio-read"),
        ("vllm", f"--backend vllm {CONNECTOR} mooncake", f"{CONNECTOR} moriio-read"),
        ("vllm", f"--backend atom {CONNECTOR} moriio-read", "--backend vllm"),
    ],
)
def test_a_simulated_router_takes_only_the_dispatch_of_the_engine_it_serves(
    backend, words, asks
):
    refusal = _bash(
        f"compass_sim_router_refusal 0 {backend} --policy random {words}"
    ).stdout
    assert refusal.endswith(f": give {asks}\n") if asks else refusal == ""
