# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`deploy.sh run` picks each instance's host entry under the variables its
command starts in: the script's, or those its `--on` prefix starts it in, then
its side's `PREFILL_ENV` or `DECODE_ENV`, then its own `--env`. A side's
instances whose picks state other hops refuse before any process starts.

The crs005 DPA8 pair keys its prefill entry to `ATOM_NUMA_BIND=1
GPU_MAX_HW_QUEUES=5`, which the script's environment here lacks; its decode
entry's hops are doubled, so each side's pick shows. The authority, the
instances and the router are `test_deploy_sh`'s planted ones; each config
resolves on the pair's gfx950 in a process of its own.
"""

import copy
import json
import shutil
import signal
import subprocess

import platforms
from test_capture_v4_pro import CONFIG as V4_PRO
from test_deploy_sh import (  # noqa: F401
    ROUTER_LP_ARGS,
    SCRIPT,
    _tree_commit,
    _until,
    planted,
)
from test_memory_readings import DOCUMENT
from test_run_check_side import PAIR, SHARED_ENV, SIDES

from atom.benchmarks.results.metadata import PERFORMANCE_KEYS
from atom.compass import run as compass_run
from atom.compass.backends.json_file import read_json

#: The variables the prefill entry is keyed to, as NAME=VALUE words.
OWN = [f"{k}={v}" for k, v in SIDES["prefill"][1].items()]


def deployment(tmp_path, planted, prefills, env=(), flags=(), other=None):  # noqa: F811
    """`deploy.sh run`'s words for the crs005 DPA8 pair, its decode entry's
    hops doubled, and `other(prefill entry)` a third entry when given; one
    prefill instance per item of `prefills`, its own words before its `--`;
    the script's environment, which lacks the prefill side's variables, with
    `env` over it; and each entry's hops."""
    base, _ = planted
    base = {k: v for k, v in base.items() if k not in PERFORMANCE_KEYS}
    base |= SHARED_ENV | {"PLANTED_BUILD": f"{_tree_commit()} clean"} | dict(env)
    hosts = {side: read_json(path)["host"] for side, path in PAIR.items()}
    hosts["decode"]["hops"] = {k: 2 * v for k, v in hosts["decode"]["hops"].items()}
    if other:
        hosts["other"] = other(copy.deepcopy(hosts["prefill"]))
    laws = []
    for name, host in hosts.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({"host": host}))
        laws += ["--host-laws", str(tmp_path / f"{name}.json")]
    store = tmp_path / "store"
    run = ["--step-stub", str(tmp_path / "stub.json"), *laws, "--store", str(store)]
    run += platforms.flags(store, DOCUMENT, tmp_path, hosts["prefill"]["key"])
    model = tmp_path / "DeepSeek-V4-Pro"
    model.mkdir()
    shutil.copy(V4_PRO, model / "config.json")
    common = ["--model", str(model), "-tp", "8", "--kv_cache_dtype", "fp8"]
    common += ["--enable-dp-attention"]
    words = ["bash", str(SCRIPT), str(tmp_path / "d"), "run", *run, *flags]
    for own in prefills:
        words += ["--prefill", *own, "--", *common, *SIDES["prefill"][0]]
    words += ["--decode", "--", *common, *SIDES["decode"][0]]
    words += ["--router", "--", *ROUTER_LP_ARGS]
    return words, base, {name: host["hops"] for name, host in hosts.items()}


def served(tmp_path, words, env) -> dict:
    """The run file deploy.sh `words` hands its instances under `env`, once
    the deployment serves; it is then stopped, and exits 0."""
    script = subprocess.Popen(words, env=env, cwd=tmp_path, stdout=subprocess.PIPE)
    try:
        _until(tmp_path / "d" / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        out, _ = script.communicate(timeout=60)
    assert script.returncode == 0, out
    return json.loads((tmp_path / "d" / "run_file.json").read_text())


def test_prefill_env_keys_the_prefill_hops_of_instances_apart_in_no_keyed_variable(
    tmp_path, planted  # noqa: F811
):
    # Prefill instances apart only in their own pair of NICs, as an 8P16D's are.
    nics = [["--env", f"NCCL_IB_HCA=rdma{2 * k},rdma{2 * k + 1}"] for k in (0, 1)]
    words, env, hops = deployment(
        tmp_path, planted, nics, env={"PREFILL_ENV": " ".join(OWN)}
    )

    run = served(tmp_path, words, env)

    assert run["prefill_instances"] == 2
    assert {k: run[k] for k in hops["prefill"]} == hops["prefill"]
    assert run[compass_run.DECODE_HOPS] == hops["decode"] != hops["prefill"]


def test_two_prefill_instances_whose_env_pick_other_entries_refuse_before_any_process(
    tmp_path, planted  # noqa: F811
):
    def apart(host):
        """The prefill entry as fitted without its own variables, at other hops."""
        for name in SIDES["prefill"][1]:
            del host["key"]["engine"]["env"][name]
        host["hops"] = {k: 3 * v for k, v in host["hops"].items()}
        return host

    own = [word for pair in OWN for word in ("--env", pair)]
    words, env, _ = deployment(tmp_path, planted, [own, []], other=apart)

    done = subprocess.run(
        words,
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    assert done.stderr.splitlines()[-1] == (
        "deploy: prefill0 and prefill1 pick host entries whose hops differ, each "
        "under its own variables: the run file holds one hops a side"
    )
    assert not any((tmp_path / "d").iterdir())


def test_an_on_instance_picks_under_the_environment_its_prefix_starts_it_in(
    tmp_path, planted  # noqa: F811
):
    on = ["--on", " ".join(["env", *OWN])]
    network = platforms.network(DOCUMENT, tmp_path)
    words, env, hops = deployment(tmp_path, planted, [on], flags=network)

    run = served(tmp_path, words, env)

    assert {k: run[k] for k in hops["prefill"]} == hops["prefill"]
    assert run[compass_run.DECODE_HOPS] == hops["decode"]
    assert run["kv_link"] == "inter_node"
