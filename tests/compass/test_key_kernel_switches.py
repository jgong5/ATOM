# SPDX-License-Identifier: MIT
"""MiniMax-M3.1's amd-kernels decode stack (`KERNEL_SWITCHES`) and aiter's
tuned-table variables (`TABLES`) change the kernels a step runs, so a law, host
law or memory reading taken under them is keyed apart: each switch by its value
where ATOM reads it off its default, each table by its file's content. A server
that sets none, or sets a switch at its default, keys as before. Torch's
allocator variables are keyed too, and on more than one rank RCCL's settings
(`CHOOSING`, `SIZING`) and aiter's of its collectives (`COLLECTIVES`). HIP's and
HSA's are keyed as the other engines' are (`environment`), but to what ATOM sets.

No device: `keyed_env` reads only this process's environment and RCCL's files.
"""

import contextlib
import json
import os
import pwd
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from test_drive_runfile import build
from test_drive_runfile_measured import step_linear
from test_memory_readings import DOCUMENT, publish_readings
from test_run_step_grid import deployment
from test_validate_bound import ENGINE, LINES, _main, record

from atom.benchmarks.results.metadata import PERFORMANCE_KEYS
from compass.cost import measure
from compass.cost.artifacts import ArtifactRefusal
from compass.cost.measure import CHOOSING, SIZING
from compass.cost.spec import MachineSpec
from compass.engines import environment
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, lacking
from compass.engines.atom.run import memory, prewarm
from compass.engines.atom.run.step_grid import (
    COLLECTIVES,
    KERNEL_SWITCHES,
    READ_OFF_DEFAULT,
    TABLES,
    keyed,
    keyed_env,
)

#: The 1P2D AgentX recipe's 06d decode (e1561f3d5 env/d_env_akmoe_lmhead.sh):
#: every kernel switch it sets, as it sets them.
D06 = {
    "ATOM_M3_AK_MOE": "1",
    "ATOM_P1_MOE_TILES": "1",
    "ATOM_P1_MOE_IDROWS": "1",
    "ATOM_P1_MBF_ASM": "1",
    "ATOM_P1_MBF_BACK": "1",
    "ATOM_DG_LMHEAD_AK": "1",
    "ATOM_P1_LMHEAD_RING": "1",
    "ATOM_M3_AK_DECODE": "1",
    "ATOM_P1_INDEXER_SPLIT4": "1",
    "ATOM_P1_INDEXER_SPLIT4_WIDE": "1",
    "ATOM_P1_INDEXER_SPLIT4_MIN8": "6",
    "ATOM_P1_K2_SCORER": "rot2_wr2_h1024",
    "ATOM_M3_AK_INSERT": "1",
    "ATOM_M3_AK_DECODE_QOUT": "1",
    "ATOM_P1_AK_WIDE": "1",
    "ATOM_P1_L2_D2": "1",
    "ATOM_M3_FUSED_DECODE": "1",
    "ATOM_AK_MXFP8_GEMM": "1",
    "ATOM_P1_FRONT_QKV_CHAIN": "1",
    "ATOM_P1_AR_QKV_CODES": "1",
    "ATOM_P1_L4_PULLQ": "1",
    "ATOM_MINIMAX_AK_AR_NORM": "1",
    "ATOM_M3_DRAFT_AK_AR_NORM": "1",
    "ATOM_M3_DRAFT_FUSED_CTX_ROPE": "1",
    "ATOM_M3_DRAFT_MARKOV_WIDE": "1",
    "ATOM_M3_DRAFT_POS_MAJOR": "1",
    "ATOM_P1_DRAFT_MARKOV_PERSIST": "1",
    "ATOM_P1_DRAFT_FC_AK": "1",
    "ATOM_P1_FAST_CONCAT": "1",
    "ATOM_P1_DSPARK_AUX_NEXT": "64",
    "ATOM_M3_VERIFY_HEAD_CHUNK_TUNED": "1",
    "ATOM_P1_PREFIX_DEMOTE_DECODE": "1",
}
#: The AK MoE's row range and w13 sharing, which the recipe leaves at ATOM's defaults: keyed only off them.
AK_MOE_RANGE = {
    "ATOM_M3_AK_MOE_MIN": "1",
    "ATOM_M3_AK_MOE_MAX": "87381",
    "ATOM_M3_AK_MOE_SHARE_W13": "1",
}
#: The same recipe's settings that are no kernel switch: never keyed here.
NOT_KEYED = {
    "ATOM_M3_INDEXER_CP": "0",
    "ATOM_STEP_WATCHDOG_S": "5",
    "ATOM_STEP_KICK_S": "5",
    "HSA_ENABLE_IPC_MODE_LEGACY": "1",
    "ATOM_M3_SOMETHING_ELSE": "1",
}
REUSE = "AITER_REUSE_IDENTICAL_COMM_GROUPS"
#: torch's own variables of a collective, with the second names of some.
TORCH = (
    "NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
    "TORCH_NCCL_NAN_CHECK",
    "TORCH_NCCL_HIGH_PRIORITY",
    "TORCH_NCCL_BLOCKING_WAIT",
    "NCCL_BLOCKING_WAIT",
    "TORCH_NCCL_ENABLE_TIMING",
    "NCCL_ENABLE_TIMING",
    "TORCH_NCCL_DESYNC_DEBUG",
    "NCCL_DESYNC_DEBUG",
    "TORCH_DISTRIBUTED_DEBUG",
)
BF16 = "AITER_CONFIG_GEMM_BF16"
MX8 = "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE"


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    """No variable a key states from the test's own process."""
    for name in (*PERFORMANCE_KEYS, *READ_OFF_DEFAULT, *KERNEL_SWITCHES, *NOT_KEYED):
        monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):
        if name.startswith((TABLES, *COLLECTIVES)):
            monkeypatch.delenv(name)
    for name in (*CHOOSING, *SIZING, "NCCL_CONF_FILE", REUSE, *environment({})):
        monkeypatch.delenv(name, raising=False)
    # RCCL takes the user's file from the account's home, and not from HOME.
    account = SimpleNamespace(pw_dir=str(tmp_path))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    (home := tmp_path / "home").mkdir()
    (home / ".rccl.conf").write_text("NCCL_ALGO=HOME")
    monkeypatch.setenv("HOME", str(home))
    etc, isfile = "/etc/rccl.conf", os.path.isfile  # this host's, hidden
    monkeypatch.setattr(os.path, "isfile", lambda path: path != etc and isfile(path))


def test_the_recipes_decode_switches_are_each_keyed_by_value(monkeypatch):
    for name, value in (D06 | NOT_KEYED).items():
        monkeypatch.setenv(name, value)

    assert keyed_env() == D06


def test_every_switch_is_in_the_recipes_decode_or_its_ak_moe_range():
    assert set(KERNEL_SWITCHES) == set(D06) | set(AK_MOE_RANGE)


def test_the_ak_moe_range_at_atoms_defaults_keys_as_unset(monkeypatch):
    for name, value in (D06 | AK_MOE_RANGE).items():
        monkeypatch.setenv(name, value)

    assert keyed_env() == D06


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ATOM_M3_AK_MOE_MAX", "2048"),
        ("ATOM_M3_AK_MOE_MIN", "17"),
        ("ATOM_M3_AK_MOE_SHARE_W13", "0"),
    ],
)
def test_an_ak_moe_range_off_default_is_keyed(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    assert keyed_env() == {name: value}


@pytest.mark.parametrize("name", sorted(KERNEL_SWITCHES))
def test_a_switch_at_its_default_keys_as_unset(monkeypatch, name):
    default, _ = KERNEL_SWITCHES[name]
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    before = keyed_env()
    monkeypatch.setenv(name, default)

    assert keyed_env() == before == {"AITER_LOG_LEVEL": "WARNING"}


@pytest.mark.parametrize(
    ("name", "value", "keyed"),
    [
        ("ATOM_M3_AK_MOE", "0", False),
        ("ATOM_M3_AK_MOE", "true", False),  # ATOM reads only "1" as on
        ("ATOM_M3_AK_MOE", "1", True),
        ("ATOM_P1_INDEXER_SPLIT4_MIN8", "08", False),  # int("08") == 8
        ("ATOM_P1_INDEXER_SPLIT4_MIN8", "6", True),
        ("ATOM_P1_INDEXER_SPLIT4_MIN8", "six", True),  # refused by ATOM too
        ("ATOM_P1_DSPARK_AUX_NEXT", "", False),  # `int(value or 0)`
        ("ATOM_P1_DSPARK_AUX_NEXT", "64", True),
        ("ATOM_P1_K2_SCORER", "", False),
        ("ATOM_P1_K2_SCORER", "rot2_wr2_h1024", True),
        ("PYTORCH_NO_CUDA_MEMORY_CACHING", "0", False),
        ("PYTORCH_NO_CUDA_MEMORY_CACHING", "1", True),
        ("HIP_LAUNCH_BLOCKING", "1", True),
        ("GPU_PINNED_MIN_XFER_SIZE", "1", True),
        ("GPU_PINNED_MIN_XFER_SIZE", "4194304", False),  # as ATOM starts a worker
        ("HSA_USERPTR_FOR_PAGED_MEM", "1", True),
        ("HSA_USERPTR_FOR_PAGED_MEM", "0", False),  # as ATOM starts a worker
        ("AMD_LOG_LEVEL", "4", False),
        ("GPU_DEVICE_ORDINAL", "1", False),
        ("HIP_PATH", "/opt/rocm", False),
    ],
)
def test_a_switch_is_keyed_where_its_parser_reads_it_off_default(
    monkeypatch, name, value, keyed
):
    monkeypatch.setenv(name, value)

    assert keyed_env() == ({name: value} if keyed else {})


def test_a_table_is_keyed_by_its_files_content_not_its_path(monkeypatch, tmp_path):
    one, same, other = (tmp_path / n for n in ("a.csv", "b.csv", "c.csv"))
    one.write_text("M,N,K,kernel\n1,2,3,x\n")
    same.write_text("M,N,K,kernel\n1,2,3,x\n")
    other.write_text("M,N,K,kernel\n1,2,3,y\n")

    monkeypatch.setenv(BF16, str(one))
    at_one = keyed_env()
    monkeypatch.setenv(BF16, str(same))
    at_same = keyed_env()
    monkeypatch.setenv(BF16, str(other))
    at_other = keyed_env()

    assert at_one == at_same
    assert at_one[BF16].startswith("sha256:") and len(at_one[BF16]) == 7 + 16
    assert at_other[BF16] != at_one[BF16]


def test_a_table_no_file_answers_is_keyed_by_its_path(monkeypatch, tmp_path):
    monkeypatch.setenv(MX8, str(tmp_path / "absent.csv"))

    assert keyed_env() == {MX8: str(tmp_path / "absent.csv")}


def test_an_empty_table_variable_is_not_keyed(monkeypatch):
    monkeypatch.setenv(BF16, "")

    assert keyed_env() == {}


WIDTHS = ("tensor", "data", "pipeline", "prefill_context")


@pytest.mark.parametrize("width", [f"{name}_parallel_size" for name in WIDTHS])
def test_above_one_rank_alone_a_collectives_settings_are_keyed(monkeypatch, width):
    assert keyed_env({width: 2}) == {}
    off = {"NCCL_MAX_NCHANNELS": "4", "RCCL_CE_ALLREDUCE": "1"}
    off |= dict.fromkeys(CHOOSING, "") | {"AITER_AR_1STAGE": "0"}
    off["AITER_CUSTOM_AR_MAX_SIZE"] = "67108864"  # aiter's default
    torchs = {"PYTORCH_ALLOC_CONF": "backend:native"}
    unset = {"NCCL_BUFFSIZE": "4194304", "AITER_CUSTOM_AR_MIN_SIZE": ""}
    for name, value in (off | torchs | unset).items():
        monkeypatch.setenv(name, value)

    assert keyed_env({width: 1}) == torchs
    assert keyed_env({width: 2}) == off | torchs


@pytest.mark.parametrize("name", ["NCCL_NET_DISABLE_INTRA", "RCCL_P2P_NET_DISABLE"])
def test_above_one_rank_alone_traffic_over_the_network_cards_is_refused(
    monkeypatch, name
):
    monkeypatch.setenv("NCCL_CROSS_NIC", "1")
    monkeypatch.setenv(name, "1")  # its default
    assert keyed_env({"tensor_parallel_size": 2}) == {}
    monkeypatch.setenv(name, "0")
    assert keyed_env() == {}
    with pytest.raises(ValueError, match=f"^{name}: sends .* a key cannot state;"):
        keyed_env({"tensor_parallel_size": 2})


def test_an_account_without_a_home_has_no_file_of_rccls(monkeypatch):
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: {}[uid])

    assert keyed_env({"tensor_parallel_size": 2}) == {}


def test_the_hosts_file_of_rccls_sets_what_the_users_does_not(monkeypatch, tmp_path):
    (tmp_path / ".rccl.conf").write_text("NCCL_ALGO=Tree")
    (etc := tmp_path / "etc").write_text("NCCL_ALGO=Ring\nNCCL_PROTO=LL")
    monkeypatch.setattr(os.path, "isfile", lambda path: True)
    at = {"/etc/rccl.conf": etc}
    monkeypatch.setattr(measure, "Path", lambda path: at.get(path, Path(path)))

    chosen = {"NCCL_ALGO": "Tree", "NCCL_PROTO": "LL"}
    assert keyed_env({"tensor_parallel_size": 2}) == chosen


@pytest.mark.parametrize(
    ("name", "law", "start", "file"),
    [
        ("NCCL_ALGO", *pair, file)
        for pair in [("Tree", None), ("Tree", "Ring"), (None, "Tree"), ("Ring", "Tree")]
        for file in (False, True)
    ]
    + [
        ("RCCL_DIRECT_ALLGATHER_THRESHOLD", "-1", None, False),
        ("RCCL_DIRECT_ALLGATHER_THRESHOLD", None, "-1", True),
    ]
    + [(name, *pair, False) for name in TORCH for pair in [("1", None), (None, "1")]],
)
def test_a_law_on_two_ranks_refuses_a_start_under_another_algorithm(
    monkeypatch, tmp_path, name, law, start, file
):
    def choose(algo):
        monkeypatch.delenv(name, raising=False)
        (tmp_path / ".rccl.conf").write_text("")
        if algo and file:
            (tmp_path / ".rccl.conf").write_text(f"{name}={algo}")
        elif algo:
            monkeypatch.setenv(name, algo)

    choose(law)
    r = deployment(tmp_path, tensor_parallel_size=2)
    run = build(tmp_path, "--step-linear", step_linear(tmp_path, r).key.token())
    compass_run.refuse_unfitted_law(run, r.config)

    choose(start)
    with pytest.raises(ValueError) as refused:
        compass_run.refuse_unfitted_law(run, r.config)
    named = f"env {name} {law!r} in the law and {start!r} here"
    assert str(refused.value).endswith(f"another engine config: {named}")


@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize(
    ("tp", "name", "value"),
    [
        (1, "PYTORCH_NO_CUDA_MEMORY_CACHING", "1"),
        (1, "HIP_LAUNCH_BLOCKING", "1"),
        (1, "AMD_SERIALIZE_KERNEL", "3"),
        (1, "HSA_ENABLE_SDMA", "0"),
        (2, "AITER_CUSTOM_AR_MAX_SIZE", "0"),
        (2, "AITER_CUSTOM_AR_MIN_SIZE", "4096"),
        (2, "disable_custom_all_reduce", True),
    ],
)
def test_a_law_and_readings_refuse_a_start_apart_in_one_setting(
    monkeypatch, tmp_path, tp, name, value, taken
):
    env = name.isupper()

    def start(on):
        if env and on:
            monkeypatch.setenv(name, value)
        elif env:
            monkeypatch.delenv(name, raising=False)
        return {} if env else {name: on}

    r = deployment(tmp_path, tensor_parallel_size=tp, **start(taken))
    run = build(tmp_path, "--step-linear", step_linear(tmp_path, r).key.token())
    machine = MachineSpec.from_mapping(DOCUMENT)
    store = str(tmp_path / "store")
    compass_run.refuse_unfitted_law(run, r.config)
    memory.load(store, r.config, machine, 0)

    vars(r.config).update(start(not taken))
    law, here = (value, None) if taken else (None, value)
    named = f"{'env ' * env}{name} {law!r} in the law and {here!r} here"
    with pytest.raises(ValueError, match=f"another engine config: {named}$"):
        compass_run.refuse_unfitted_law(run, r.config)
    with pytest.raises(ArtifactRefusal, match=name):
        memory.load(store, r.config, machine, 0)


@pytest.mark.parametrize(
    ("tp", "value", "apart"),
    [
        (1, "1", False),
        (2, "", False),
        (2, "0", False),
        (2, "1", True),
        (2, " True", True),
    ],
)
def test_readings_alone_refuse_a_start_apart_in_sharing_communicators(
    monkeypatch, tmp_path, tp, value, apart
):
    config = deployment(tmp_path, tensor_parallel_size=tp).config
    law, readings = keyed(config), memory.key_fields(config)
    machine = MachineSpec.from_mapping(DOCUMENT)
    monkeypatch.setenv(REUSE, value)
    publish_readings(tmp_path / "set", config)

    assert keyed(config) == law
    assert (memory.key_fields(config) != readings) == apart
    for store, start in (("store", value), ("set", None)):
        if start is None:
            monkeypatch.delenv(REUSE)
        refused = pytest.raises(ArtifactRefusal, match=rf"\.{REUSE}\b")
        with refused if apart else contextlib.nullcontext():
            memory.load(str(tmp_path / store), config, machine, 0)


@pytest.mark.parametrize("width", WIDTHS)
def test_above_one_rank_alone_a_disabled_all_reduce_is_keyed(tmp_path, width):
    config = deployment(tmp_path, disable_custom_all_reduce=True).config
    assert "disable_custom_all_reduce" not in keyed(config)

    wide = config.parallel_config if width == "data" else config
    setattr(wide, f"{width}_parallel_size", 2)
    assert keyed(config)["disable_custom_all_reduce"] is True


def test_each_reader_of_an_engines_key_states_the_algorithm(monkeypatch, tmp_path):
    engine = ENGINE | {"tensor_parallel_size": 2, "env": {"NCCL_ALGO": "Tree"}}
    run = record(tmp_path / "run", LINES[:3])
    (run / "steps" / "dp0.engine.json").write_text(json.dumps(engine))
    assert prewarm._env_refusal([str(run)]).endswith("environment: ['NCCL_ALGO']")
    with pytest.raises(ValueError, match="env NCCL_ALGO 'Tree' in its engine file"):
        _main(monkeypatch, tmp_path, [run], tp=2)

    monkeypatch.setenv("NCCL_ALGO", "Tree")
    assert prewarm._env_refusal([str(run)]) is None
    _main(monkeypatch, tmp_path, [run], tp=2)
    assert bundle._recorded()["NCCL_ALGO"] == "Tree"
    sizes = {"max_num_seqs": 8, "capture_sizes": [1, 2, 4, 8]}
    config = deployment(tmp_path, tensor_parallel_size=2, **sizes).config
    args = ["--model", str(tmp_path), "-tp", "2"]
    assert lacking.calibrate_inputs(args, config)["env"] == engine["env"]
    for name in ("NCCL_MAX_NCHANNELS", "AITER_CUSTOM_AR_MIN_SIZE", "AITER_AR_1STAGE"):
        monkeypatch.setenv(name, "4")
        assert bundle._recorded()[name] == "4"


def test_the_calibrate_command_sets_each_variable_as_it_is_set_here(
    monkeypatch, tmp_path
):
    (path := tmp_path / "file").write_text("<system/>")
    (conf := tmp_path / "conf").write_text(
        f"NCCL_GRAPH_FILE={path}\nNCCL_ALGO=Tree\nNCCL_MAX_NCHANNELS=4"
    )
    env = {"NCCL_CONF_FILE": str(conf), "NCCL_TOPO_FILE": str(path), BF16: str(path)}
    env["NCCL_MAX_NCHANNELS"] = ""  # no key states it, and it hides the file's
    env |= {"AITER_CUSTOM_AR_MAX_SIZE": "0", "AITER_AR_1STAGE": "1"}
    env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sizes = {"max_num_seqs": 8, "capture_sizes": [1, 2, 4, 8]}
    config = deployment(tmp_path, tensor_parallel_size=2, **sizes).config
    args = ["--model", str(tmp_path), "-tp", "2"]

    assert lacking.calibrate_inputs(args, config)["env"] == env


@pytest.mark.parametrize(
    ("file", "env", "carried"),
    [
        ("NCCL_ALGO=Tree", {}, {"NCCL_ALGO": "Tree"}),
        ("NCCL_ALGO=Tree", {"NCCL_ALGO": "Ring"}, {"NCCL_ALGO": "Ring"}),
        (
            "PYTORCH_NO_CUDA_MEMORY_CACHING=1",
            {},
            {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
        ),
        ("NCCL_GRAPH_FILE={}", {}, {"NCCL_GRAPH_FILE": "inputs/a.xml"}),
        ("", {"NCCL_TOPO_FILE": "{}"}, {"NCCL_TOPO_FILE": "inputs/a.xml"}),
        ("", {REUSE: "1"}, {REUSE: "1"}),
        ("", {"HIP_LAUNCH_BLOCKING": "1"}, {"HIP_LAUNCH_BLOCKING": "1"}),
    ],
)
def test_a_replay_has_the_exporters_keys_and_drops_its_own_settings(
    monkeypatch, tmp_path, file, env, carried
):
    b, named = tmp_path / "bundle", tmp_path / "a.xml"
    named.write_text("<system/>")
    (conf := tmp_path / ".rccl.conf").write_text(file.format(named))
    for name, value in env.items():
        monkeypatch.setenv(name, value.format(named))
    sizes = {"max_num_seqs": 8, "capture_sizes": [1, 2, 4, 8]}
    config = deployment(tmp_path, tensor_parallel_size=2, **sizes).config
    exported = memory.key_fields(config)
    with monkeypatch.context() as one_rank:
        one_rank.setenv("NCCL_ENV_PLUGIN", "a")  # refused on two ranks alone
        process = bundle._process_env(bundle._Inputs(b / "inputs"))
    assert {
        k: v for k, v in process.items() if k in (*SIZING, *CHOOSING, REUSE, *env)
    } == carried

    named.unlink()
    conf.write_text("NCCL_ALGO=Mine\nNCCL_PROTO=LL")
    own = {REUSE: "0" if REUSE in env else "1", "HSA_ENABLE_SDMA": "0"}
    with mock.patch.dict(os.environ, own):
        manifest = {"command": "compass run", "env": {"process": process}}
        bundle._environment(b, manifest)
        assert memory.key_fields(config) == exported
        args = ["--model", str(tmp_path), "-tp", "2"]
        command = lacking.calibration("cal", args, config)
        assert str(b) not in command.replace(f"{b}/inputs/a.xml", "")
