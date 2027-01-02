# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`deploy.sh B export` writes a deployment's bundle, and `deploy.sh D run
--bundle B` replays it after the check.

The deployment is the crs005 DPA8 pair's (`test_run_check_side`): its law
files, network file and recorded router log outside the tree, its prefill
side's variables in `PREFILL_ENV`, its KV priced on the network on one node.
Each instance resolves its side's laws and the readings they carry under its
own variables, the decode's law lacking the decode rungs its ladder schedules,
which export carries. The authority, the instances and the router are
`test_deploy_sh`'s planted ones; each config resolves on the pair's gfx950 in
a process of its own.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
from pathlib import Path
from unittest import mock

import platforms
import pytest
import test_deploy_sh
from test_capture_v4_pro import CONFIG as V4_PRO
from test_deploy_sh import (  # noqa: F401
    ROUTER_LP_ARGS,
    SCRIPT,
    _tree_commit,
    _until,
    planted,
)
from test_run_check_side import MACHINE, PAIR, SHARED_ENV, SIDES
from tokenizers import Tokenizer, models

from atom.benchmarks.results.metadata import PERFORMANCE_KEYS
from compass.cost.json_file import read_json, write_json
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle
from compass.engines.atom.drive import run as drive_run

#: The prefill side's variables, as NAME=VALUE words.
OWN = [f"{k}={v}" for k, v in SIDES["prefill"][1].items()]
#: A recorded router's log line naming its prepare pool.
POOL = "Request preparation pool started workers=64 queue_capacity=640"
#: How long a deployment's export, check or replay may take: each resolves
#: every instance's config in a process of its own.
WAIT_S = 1800


def deployment(tmp_path, planted, prefills):  # noqa: F811
    """`deploy.sh`'s words after its command for the crs005 pair's deployment,
    one prefill instance per item of `prefills`, its own words, and the
    environment it runs in: the pair's shared variables, the prefill side's in
    `PREFILL_ENV`, the decode side's, a seed and a recorded router log."""
    base, _ = planted
    env = {k: v for k, v in base.items() if k not in PERFORMANCE_KEYS}
    env |= SHARED_ENV | {"PLANTED_BUILD": f"{_tree_commit()} clean", "SEED": "11"}
    env |= {"PREFILL_ENV": " ".join(OWN), "DECODE_ENV": "NCCL_DEBUG=WARN"}
    (tmp_path / "router.log").write_text(POOL + "\n")
    env["COMPASS_SIM_ROUTER_LOG"] = str(tmp_path / "router.log")
    (tmp_path / "laws").mkdir()
    for path in PAIR.values():
        shutil.copy(path, tmp_path / "laws" / path.name)
    laws = [str(tmp_path / "laws" / path.name) for path in PAIR.values()]
    run = [w for law in laws for w in ("--step-linear", law, "--host-laws", law)]
    store = tmp_path / "store"
    run += [*platforms.flags(store, MACHINE, tmp_path), "--store", str(store)]
    run += ["--kv-over-network", *platforms.network(MACHINE, tmp_path)]
    model = tmp_path / "DeepSeek-V4-Pro"
    model.mkdir()
    shutil.copy(V4_PRO, model / "config.json")
    vocab = models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
    Tokenizer(vocab).save(str(model / "tokenizer.json"))
    fast = {"tokenizer_class": "PreTrainedTokenizerFast"}
    (model / "tokenizer_config.json").write_text(json.dumps(fast))
    common = ["--model", str(model), "-tp", "8", "--kv_cache_dtype", "fp8"]
    common += ["--enable-dp-attention"]
    for own in prefills:
        run += ["--prefill", *own, "--", *common, *SIDES["prefill"][0]]
    run += ["--decode", "--", *common, *SIDES["decode"][0]]
    return run + ["--router", "--", *ROUTER_LP_ARGS, "--model-path", str(model)], env


def keyed(tmp_path, side, env) -> None:
    """The `side`'s law file under `tmp_path` keyed on `env` too, as one fitted
    under those variables is."""
    path = tmp_path / "laws" / PAIR[side].name
    law = read_json(path)
    readings = law["memory_readings"]["key"]
    engine = json.loads(readings["engine_config"])
    for key in (law["host"]["key"]["engine"], law["engine_config"], engine):
        key["env"] |= env
    readings["engine_config"] = json.dumps(engine, sort_keys=True)
    write_json(law, path)


def deploy(tmp_path, *words, env) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *map(str, words)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=WAIT_S,
        check=False,
    )


def served(out, words, env) -> tuple[dict, dict, dict]:
    """The run file `deploy.sh out run` hands its authority under `env`, each
    instance's variables by name and the router's start, once it serves; it
    is then stopped, and exits 0."""
    script = subprocess.Popen(
        ["bash", str(SCRIPT), str(out), "run", *words],
        env=env,
        cwd=out.parent,
        stdout=subprocess.PIPE,
    )
    try:
        _until(out / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        said, _ = script.communicate(timeout=60)
    assert script.returncode == 0, said
    seen = {p.name.removesuffix(".env.json"): p for p in out.glob("*.env.json")}
    return (
        json.loads((out / "run_file.json").read_text()),
        {name: json.loads(p.read_text()) for name, p in seen.items()},
        json.loads((out.parent / "router.json").read_text()),
    )


def test_a_copied_bundle_replays_its_deployment_s_configuration_and_variables(
    tmp_path, planted, monkeypatch, capsys  # noqa: F811
):
    """Each side names a table of one file name, the prefill's variables a
    topology file by a relative path too and its instances' ``--env`` a third
    table; the replay, its bundle at a path with a space, finds each side's own
    once all of them are gone, the decode's one link to a name with a space."""
    monkeypatch.setattr(test_deploy_sh, "UNTIL_S", WAIT_S)
    bf16, fp8, topo = (
        "AITER_CONFIG_GEMM_BF16",
        "AITER_CONFIG_GEMM_FP8",
        "NCCL_TOPO_FILE",
    )
    named = tmp_path / "named"
    for side in ("prefill", "decode", "own"):
        (named / side).mkdir(parents=True)
        (named / side / "table.csv").write_text(side)
    (linked := named / "decode" / "table.csv").rename(named / "decode" / "t u.csv")
    linked.symlink_to("t u.csv")
    (named / "topo.xml").write_text("topo")
    table = {d.name: f"{d}/table.csv" for d in named.iterdir() if d.is_dir()}
    own = ["--env", f"{fp8}={table['own']}"]
    nics = [["--env", f"NCCL_IB_HCA=rdma{k}", *own] for k in (0, 1)]
    words, env = deployment(tmp_path, planted, nics)
    env["PREFILL_ENV"] += f" {bf16}={table['prefill']} {topo}=named/topo.xml"
    env["DECODE_ENV"] += f" {bf16}={table['decode']}"
    sha = {k: hashlib.sha256(k.encode()).hexdigest() for k in (*table, "topo")}
    tables = {k: f"sha256:{digest[:16]}" for k, digest in sha.items()}
    prefill = {bf16: tables["prefill"], fp8: tables["own"], topo: sha["topo"]}
    keyed(tmp_path, "prefill", prefill)
    keyed(tmp_path, "decode", {bf16: tables["decode"]})
    source, ran, routed = served(tmp_path / "source", words, env)
    b = tmp_path / "b"

    exported = deploy(tmp_path, b, "export", *words, env=env)

    assert exported.returncode == 0, exported.stderr
    manifest = json.loads((b / bundle.MANIFEST).read_text())
    assert manifest["command"] == "deploy.sh" and "--kv-over-network" in manifest["run"]
    assert [own[4:6] for own in manifest["sides"]["prefill"]["instances"]] == [
        own[:2] for own in nics
    ]
    decode = ["--env", f"{bf16}=inputs/t u.csv"]
    assert manifest["sides"]["decode"]["instances"] == [decode]
    assert manifest["env"]["SEED"] == env["SEED"]
    assert str(named) not in json.dumps(manifest["sides"])
    assert manifest["env"]["COMPASS_SIM_ROUTER_LOG"] == "inputs/router.log"
    assert manifest["router"][-2:] == ["--model-path", bundle.MODEL]
    copy = tmp_path / "else where" / "b"
    shutil.copytree(b, copy)
    for gone in (b, tmp_path / "laws", tmp_path / "store", named):
        shutil.rmtree(gone)
    for gone in tmp_path.glob("*.json"):
        gone.unlink()
    (tmp_path / "router.log").unlink()
    # The user's own: none of the pair's variables, neither side's, another seed.
    user = {k: v for k, v in env.items() if k not in SHARED_ENV}
    user |= {"PREFILL_ENV": "", "DECODE_ENV": "", "SEED": "7", "ATOM_OWN": "1"}
    model = ["--model", str(tmp_path / "DeepSeek-V4-Pro")]

    with mock.patch.dict(os.environ, user, clear=True):
        drive_run.main(["--bundle", str(copy), "--check", "--", *model])
    checked = capsys.readouterr().out
    replayed, seen, router = served(
        tmp_path / "replay",
        ["--bundle", str(copy), "--no-ids-by-ref", "--", *model],
        user,
    )

    for name in ("prefill0", "prefill1", "decode"):
        assert f"{name}:\n" in checked
    assert "lacking step linear law: stale (coverage)" in checked
    configuration = compass_run.configuration(source)
    assert compass_run.configuration(replayed).keys() == configuration.keys()
    for key, value in configuration.items():
        assert compass_run.configuration(replayed)[key] == value, key
    assert replayed["prefill_instances"] == 2 and "router_in_s" in replayed
    assert source[compass_run.IDS_BY_REF] and not replayed[compass_run.IDS_BY_REF]
    keys = {*SHARED_ENV, *SIDES["prefill"][1], "NCCL_IB_HCA", "NCCL_DEBUG"}
    keys |= {"ATOM_OWN", "SEED"}
    assert seen.keys() == ran.keys() == {"prefill0", "prefill1", "decode"}
    for name, variables in ran.items():
        assert {k: seen[name].get(k) for k in keys} == {
            k: variables.get(k) for k in keys
        }, name
        files = {k: Path(seen[name][k]) for k in (bf16, fp8, topo) if k in variables}
        assert {k: path.read_text() for k, path in files.items()} == (
            {bf16: "decode"}
            if name == "decode"
            else {bf16: "prefill", fp8: "own", topo: "topo"}
        ), name
    for start in (routed, router):
        argv = start["argv"]
        assert argv[argv.index("--prepare-workers") + 1] == "64"
        assert start["env"]["ATOM_COMPASS_SEED"] == "11"


#: Each what-if flag a deployment's replay takes, and the keys its run.json
#: then states.
WHAT_IFS = ["--host-additive", "--host-skip", "E", "--kv-blocks-factor", "prefill=2"]
WHAT_IFS += ["--device-time-factor", "decode=0.5"]
WHAT_IF = {
    "host_additive": True,
    "host.skip": ["E"],
    "kv_blocks_factor": {"prefill": 2},
    "device_time_factor": {"decode": 0.5},
}
#: A free-tier change of the prefill side's ATOM arguments.
FREE = ["--long-prefill-token-threshold", "4096"]


def test_a_replay_takes_each_what_if_flag_and_a_side_s_and_the_router_s_change(
    tmp_path, planted, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(test_deploy_sh, "UNTIL_S", WAIT_S)
    words, env = deployment(tmp_path, planted, [[]])
    # A space in its path, which a bundle whose sides name no file never splits on.
    b, d = tmp_path / "a b", tmp_path / "d"
    exported = deploy(tmp_path, b, "export", *words, env=env)
    assert exported.returncode == 0, exported.stderr
    model = ["--model", str(tmp_path / "DeepSeek-V4-Pro")]
    changes = ["--prefill", "--", *FREE, "--router", "--", "--policy", "round_robin"]

    _, _, router = served(
        d, ["--bundle", str(b), *WHAT_IFS, "--", *model, *changes], env
    )

    assert json.loads((d / "run.json").read_text())["what_if"] == WHAT_IF
    prefill, decode = (
        json.loads((d / f"{side}.argv.json").read_text())
        for side in ("prefill", "decode")
    )
    assert prefill[prefill.index(FREE[0]) :][:2] == FREE and FREE[0] not in decode
    argv = router["argv"]
    assert argv.count("--policy") == 1
    assert argv[argv.index("--policy") + 1] == "round_robin"


def test_export_resolves_each_instance_under_its_own_env_refusing_one_that_lacks(
    tmp_path, planted  # noqa: F811
):
    own = [w for word in OWN for w in ("--env", word)]
    words, env = deployment(tmp_path, planted, [own, []])
    del env["PREFILL_ENV"]
    b = tmp_path / "b"

    done = deploy(tmp_path, b, "export", *words, env=env)

    assert done.returncode == 1, done.stderr
    assert "prefill0:\nnothing lacking" in done.stdout
    assert f"deploy: deploy.sh {b} export refuses what prefill1 lacks:" in done.stderr
    assert "no host entry was fitted under this engine config" in done.stderr
    assert not b.exists()


#: Each refusal of export's before any resolution: a prefill instance's own
#: words, the run flags beside the deployment's, its environment's, and the
#: words the refusal names.
REFUSED = {
    "on": (
        ["--on", "env"],
        [],
        {},
        ["export refuses --on: --kv-over-network prices the KV", "PREFILL_ENV"],
    ),
    "run switch": (
        [],
        [],
        {"COMPASS_HOST_QUEUE": "1"},
        ["refuses the run switch COMPASS_HOST_QUEUE"],
    ),
    "bundle": ([], ["--bundle", "x"], {}, ["export refuses --bundle: its replay"]),
    "a side's RCCL file": (
        [],
        [],
        {"DECODE_ENV": "NCCL_DEBUG=WARN NCCL_CONF_FILE=/etc/rccl.conf"},
        ["export refuses NCCL_CONF_FILE=/etc/rccl.conf: ", "DECODE_ENV"],
    ),
    "a side's RCCL file that is none": (
        [],
        [],
        {"PREFILL_ENV": "NCCL_CONF_FILE=/"},
        ["export refuses NCCL_CONF_FILE=/: ", "drop the word where it names no file"],
    ),
    "an instance's RCCL file": (
        ["--env", "NCCL_CONF_FILE=rccl.conf"],
        [],
        {},
        ["export refuses NCCL_CONF_FILE=rccl.conf: ", "--env"],
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_export_refuses_before_any_resolution(tmp_path, planted, case):  # noqa: F811
    prefill, flags, switch, said = REFUSED[case]
    words, env = deployment(tmp_path, planted, [prefill])
    b = tmp_path / "b"

    done = deploy(tmp_path, b, "export", *flags, *words, env=env | switch)

    assert done.returncode == 1, done.stderr
    assert all(named in done.stderr for named in said), done.stderr
    assert not b.exists() and "lacking" not in done.stdout


#: Each refusal of what stands beside `run --bundle B`: the manifest B holds,
#: the run flags beside it, and the words it names, ``{b}`` the bundle.
BESIDE = {
    "an instance": (
        {"command": "deploy.sh"},
        ["--prefill"],
        "--prefill stands beside it",
    ),
    "a replayed flag": (
        {"command": "deploy.sh", "run": ["--kv-over-network"]},
        ["--kv-over-network"],
        "--kv-over-network here, --kv-over-network in the bundle",
    ),
    "a compass run bundle": (
        {"command": "compass run"},
        [],
        "compass run --bundle {b} --out D -- --model DIR",
    ),
}


@pytest.mark.parametrize("case", BESIDE)
def test_run_bundle_refuses_what_stands_beside_it_before_any_process(
    tmp_path, planted, case  # noqa: F811
):
    env, _ = planted
    held, flags, said = BESIDE[case]
    b = tmp_path / "b"
    b.mkdir()
    (b / bundle.MANIFEST).write_text(json.dumps(held))
    d = tmp_path / "d"

    done = deploy(
        tmp_path, d, "run", "--bundle", b, *flags, "--", "--model", "m", env=env
    )

    assert done.returncode == 1, done.stderr
    assert said.format(b=b) in done.stderr
    assert not d.exists()


def test_a_side_s_check_beside_a_bundle_refuses_naming_the_plain_check(tmp_path):
    (tmp_path / bundle.MANIFEST).write_text(json.dumps({"command": "compass run"}))

    with pytest.raises(ValueError) as refused:
        drive_run.main(["--bundle", str(tmp_path), "--check", "prefill", "--"])

    assert "a bundle is checked by --check alone" in str(refused.value)
