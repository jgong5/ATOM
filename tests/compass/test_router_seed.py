# SPDX-License-Identifier: MIT
"""`compass.tools.drive.router_seed`: under COMPASS_ROUTER_SEED_FROM_ORDER=1 a
set send-order seed draws the router LP's seed too; off, or in the canonical
order, the router's seed is the base as before. `deploy.sh` hands the router
LP that seed (test_deploy_sh.py). No device."""

import subprocess
import sys

import pytest

from compass.tools.drive import router_seed as rs

BASE = 20260707


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"COMPASS_HARNESS_SEND_ORDER_SEED": "1"},
        {"COMPASS_ROUTER_SEED_FROM_ORDER": "0", "COMPASS_HARNESS_SEND_ORDER_SEED": "1"},
        {"COMPASS_ROUTER_SEED_FROM_ORDER": "", "COMPASS_HARNESS_SEND_ORDER_SEED": "2"},
        {"COMPASS_ROUTER_SEED_FROM_ORDER": "1"},
        {"COMPASS_ROUTER_SEED_FROM_ORDER": "1", "COMPASS_HARNESS_SEND_ORDER_SEED": ""},
    ],
)
def test_off_or_in_the_canonical_order_the_router_seed_is_the_base(env):
    assert rs.router_seed(BASE, env) == BASE
    assert rs.router_seed(7, env) == 7


def test_on_each_send_order_seed_draws_its_own_router_seed_the_same_every_run():
    on = {"COMPASS_ROUTER_SEED_FROM_ORDER": "1"}
    seeds = [
        rs.router_seed(BASE, on | {"COMPASS_HARNESS_SEND_ORDER_SEED": s})
        for s in "0123"
    ]
    assert len(set(seeds)) == 4 and BASE not in seeds
    assert all(0 <= s < 2**64 for s in seeds)
    again = [
        rs.router_seed(BASE, on | {"COMPASS_HARNESS_SEND_ORDER_SEED": s})
        for s in "0123"
    ]
    assert seeds == again
    # The base takes part: another SEED draws other router seeds.
    assert (
        rs.router_seed(BASE + 1, on | {"COMPASS_HARNESS_SEND_ORDER_SEED": "0"})
        != seeds[0]
    )


@pytest.mark.parametrize("value", ["2", "yes", "true", " 1"])
def test_a_switch_value_other_than_0_or_1_is_refused(value):
    with pytest.raises(ValueError, match="COMPASS_ROUTER_SEED_FROM_ORDER"):
        rs.router_seed(BASE, {"COMPASS_ROUTER_SEED_FROM_ORDER": value})


def test_the_command_prints_the_seed_and_exits_2_on_a_bad_switch_or_base(monkeypatch):
    run = lambda env, *args: subprocess.run(
        [sys.executable, "-m", "compass.tools.drive.router_seed", *args],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    import os

    base = {k: v for k, v in os.environ.items() if not k.startswith("COMPASS_")}
    got = run(
        base
        | {
            "COMPASS_ROUTER_SEED_FROM_ORDER": "1",
            "COMPASS_HARNESS_SEND_ORDER_SEED": "1",
        },
        str(BASE),
    )
    assert got.returncode == 0
    want = rs.router_seed(
        BASE,
        {"COMPASS_ROUTER_SEED_FROM_ORDER": "1", "COMPASS_HARNESS_SEND_ORDER_SEED": "1"},
    )
    assert got.stdout.strip() == str(want)
    assert run(base, str(BASE)).stdout.strip() == str(BASE)
    assert (
        run(base | {"COMPASS_ROUTER_SEED_FROM_ORDER": "2"}, str(BASE)).returncode == 2
    )
    assert run(base, "-1").returncode == 2
    assert run(base, "x").returncode == 2
    assert run(base).returncode == 2
