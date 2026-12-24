# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file `drive.runfile` builds from a step grid, a step linear law and
host laws of the store.

Each entry is published through `ArtifactStore` as `fit` publishes one, params
and report, under `test_run_step_grid`'s readings; the run file is read back
through `run.spec` and installed by `run.runner` on that file's deployment,
whose bundle the step grid tests use.
"""

import dataclasses
import http.server
import json
import threading
from types import SimpleNamespace

import pytest
from huggingface_hub import constants
from test_artifact_invalidation import STANZA
from test_backend_step_linear import law
from test_drive_runfile import build, install
from test_memory_readings import CONFIG_JSON
from test_run_step_grid import (
    BUNDLE,
    KEY,
    NEW_KINDS,
    PLATFORM,
    deployment,
    host_laws_key,
    publish,
    readings,
)

from compass.core.step_table import CONFIGURATION_PREFIX
from compass.cost.artifacts import (
    ArtifactRefusal,
    ArtifactStore,
    GateState,
    Key,
    Kind,
    keyed_platform,
    member_name,
    publishing,
)
from compass.cost.artifacts.publishing import ranks
from compass.cost.cost import IDLE_GROUP
from compass.cost.records import RUN_FILE, RUN_JSON
from compass.engines.atom import run as compass_run
from compass.engines.atom.detect import scenario
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.run.step_grid import keyed
from compass.pricing import StepGridBackend, StepLinearBackend
from compass.pricing.step.step_linear import UNIFORM_ROUTING
from compass.pricing.step.step_stub import Coefficients
from compass.tools.validate import runs

LAWS = {"decode": {"W_pre": [1e-4, 1e-8, 1e-7]}, "prefill": {"E": [2e-4, 0, 0]}}


REPORT = {"provenance": [{"source": "record", "run": "r1", "traces": ["trace-a"]}]}


def published(tmp_path, r, kind, key, params, report=REPORT, conditions=None):
    """`params` and `report` handed off at `key` as `fit` hands them off, at
    each rank of the layout `key` states, under `r`'s own readings unless
    others are given."""
    key = Key.of(kind, **key)
    at = ranks(key)
    return ArtifactStore(tmp_path / "store").publish(
        key,
        provenance=STANZA,
        topology=at[0].topology,
        conditions=conditions or readings(r),
        gates=GateState.of(),
        members={
            member_name(stem, rank, "json"): json.dumps(body).encode()
            for stem, body in {"params": params, "report": report}.items()
            for rank in at
        },
    )


def host_laws(tmp_path, r):
    key = {**compass_run.host_key(r.config), **keyed_platform(Kind.HOST_LAWS, PLATFORM)}
    return published(
        tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), {"key": key, "laws": LAWS}
    )


def step_linear(tmp_path, r, **held):
    engine = json.dumps(keyed(r.config), sort_keys=True)
    key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], "engine_config": engine}
    return published(tmp_path, r, Kind.STEP_LINEAR_LAW, key, law() | held)


def test_a_step_grid_and_host_laws_by_token_install_both(monkeypatch, tmp_path):
    r = deployment(tmp_path)
    grid, host = publish(tmp_path, r), host_laws(tmp_path, r)
    run = build(
        tmp_path, "--step-grid", grid.key.token(), "--host-laws", host.key.token()
    )

    install(tmp_path, monkeypatch, run, r)

    assert isinstance(r.compass_backend.first, StepGridBackend)
    assert r.compass_host.laws == LAWS
    store = str((tmp_path / "store").resolve())
    assert run["step_grid"] == {"store": store, **KEY} and run["store"] == store
    provenance = {**STANZA.as_json(), "inputs": None}
    assert run["backend"] == {"digest": grid.digest, "provenance": provenance}
    assert run["on_refusal"] == "mark"


def test_a_step_linear_law_carries_its_engine_config_and_fit_provenance(
    monkeypatch, tmp_path
):
    r = deployment(tmp_path, enable_dp_attention=False, enable_expert_parallel=False)
    entry = step_linear(tmp_path, r)
    run = build(tmp_path, "--step-linear", entry.key.token())

    install(tmp_path, monkeypatch, run, r)

    assert isinstance(r.compass_backend, StepLinearBackend)
    assert run["step_linear"] == {**law(), "engine_config": keyed(r.config)}
    assert run["backend"]["digest"] == entry.digest
    assert run["backend"]["provenance"]["inputs"] == REPORT["provenance"]
    assert "host" not in run and r.compass_host.laws == {}


def test_a_law_fitted_under_another_engine_config_refuses_naming_each_field(
    monkeypatch, tmp_path
):
    fitted = {"enable_dp_attention": False, "enable_expert_parallel": False}
    run = build(
        tmp_path,
        "--step-linear",
        step_linear(tmp_path, deployment(tmp_path, **fitted)).key.token(),
    )
    here = deployment(tmp_path, **fitted, kv_cache_block_size=32, kv_cache_dtype="fp8")

    with pytest.raises(ValueError, match="fitted under another engine config") as e:
        install(tmp_path, monkeypatch, run, here)
    assert "kv_cache_block_size 16 in the law and 32 here" in str(e.value)
    assert "kv_cache_dtype 'bf16' in the law and 'fp8' here" in str(e.value)


def _dp(n):
    return SimpleNamespace(
        data_parallel_size=n, data_parallel_rank=0, pipeline_parallel_rank=0
    )


#: A DP-attention deployment at DP width 8, EP off.
DP8 = {"enable_dp_attention": True, "enable_expert_parallel": False}


def test_a_dp8_law_installs_at_its_own_layout_naming_uniform_routing(
    monkeypatch, tmp_path
):
    r = deployment(tmp_path, **DP8, parallel_config=_dp(8))
    # On a capture ladder, a DP-attention law prices its idle group's dummy.
    entry = step_linear(tmp_path, r, **{IDLE_GROUP: 0.0538})
    run = build(tmp_path, "--step-linear", entry.key.token())

    install(tmp_path, monkeypatch, run, r)

    assert r.compass_backend.treatments == (UNIFORM_ROUTING,)


@pytest.mark.parametrize(
    "here, named",
    [
        (
            {"enable_dp_attention": False, "parallel_config": _dp(1)},
            "data_parallel_size 8 in the law and 1 here",
        ),
        (
            {"enable_expert_parallel": True},
            "enable_expert_parallel False in the law and True here",
        ),
    ],
    ids=["dp1", "ep8"],
)
def test_a_dp8_ep_off_law_refuses_another_layout_naming_the_field(
    monkeypatch, tmp_path, here, named
):
    fitted = {**DP8, "parallel_config": _dp(8)}
    entry = step_linear(tmp_path, deployment(tmp_path, **fitted))
    run = build(tmp_path, "--step-linear", entry.key.token())

    with pytest.raises(ValueError, match="fitted under another engine config") as e:
        install(tmp_path, monkeypatch, run, deployment(tmp_path, **fitted | here))
    assert named in str(e.value)


@pytest.mark.parametrize("given", ["unknown", "another-kind"])
def test_a_token_no_entry_of_the_flags_kind_ends_in_refuses_naming_it(tmp_path, given):
    r = deployment(tmp_path)
    token = {
        "unknown": "0123456789ab",
        "another-kind": host_laws(tmp_path, r).key.token(),
    }[given]

    with pytest.raises(
        ArtifactRefusal, match=f"0 step_grid_bundle entries in .* end in '{token}'"
    ):
        build(tmp_path, "--step-grid", token)


def fit_out(tmp_path, r, kind, key, params, out):
    """`params` published at `key` under `r`'s readings as a fit publishes
    them (`publishing.publish`), its copy in ``tmp_path / out``, the fit's --out:
    that directory and the token the fit prints."""
    args = SimpleNamespace(
        store=str(tmp_path / "store"), out=str(tmp_path / out), ptl=None
    )
    key = Key.of(kind, **key)
    publishing.publish(args, "compass fit", key, readings(r), params, REPORT)
    return tmp_path / out, key.token()


def fitted_law(tmp_path, r, out, **params):
    engine = json.dumps(keyed(r.config), sort_keys=True)
    key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], "engine_config": engine}
    return fit_out(tmp_path, r, Kind.STEP_LINEAR_LAW, key, law() | params, out)


def fitted_host(tmp_path, r, out):
    key = {**compass_run.host_key(r.config), **keyed_platform(Kind.HOST_LAWS, PLATFORM)}
    params = {"key": key, "laws": LAWS}
    return fit_out(tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), params, out)


def fits(tmp_path, named: str) -> list:
    """Each flag `named` gives and the --out and token of the fit it names."""
    if named == "two-step-linears":
        laws = []
        for block in (16, 32):
            r = deployment(tmp_path, kv_cache_block_size=block)
            laws.append(
                fitted_law(tmp_path, r, f"fit{block}", provenance=f"law {block}")
            )
        return [("--step-linear", *each) for each in laws]
    r = deployment(tmp_path)
    if named == "step-grid":
        grid = fit_out(tmp_path, r, Kind.STEP_GRID_BUNDLE, KEY, BUNDLE, "fit-grid")
        return [("--step-grid", *grid)]
    given = [("--step-linear", *fitted_law(tmp_path, r, "fit"))]
    if named == "step-linear-and-host-laws":
        given.append(("--host-laws", *fitted_host(tmp_path, r, "fit-host")))
    return given


@pytest.mark.parametrize(
    "named",
    ["step-linear", "two-step-linears", "step-linear-and-host-laws", "step-grid"],
)
def test_a_fit_s_out_or_its_copy_builds_the_run_file_its_token_builds(tmp_path, named):
    given = fits(tmp_path, named)
    forms = {
        "token": lambda out, token: token,
        "directory": lambda out, token: str(out),
        # The one file a fit's --out holds: its copy, named for its kind.
        "copy": lambda out, token: str(*out.iterdir()),
    }

    def flags(value):
        return [w for flag, out, token in given for w in (flag, value(out, token))]

    built = {form: build(tmp_path, *flags(value)) for form, value in forms.items()}

    assert built["directory"] == built["token"]
    assert built["copy"] == built["token"]


@pytest.mark.parametrize(
    "flag, given, refusal",
    [
        (
            "--step-linear",
            "fit-host/host_laws.json",
            "is a copy of a host_laws entry; --step-linear names a step_linear_law entry",
        ),
        (
            "--host-laws",
            "fit",
            "holds no host_laws.json, the copy of a host_laws entry its command",
        ),
        ("--step-grid", "empty", "holds no step_grid_bundle.json"),
    ],
    ids=["copy-of-another-kind", "directory-of-another-kind", "empty-directory"],
)
def test_a_copy_of_another_kind_or_a_directory_with_none_refuses_naming_it(
    tmp_path, capsys, flag, given, refusal
):
    r = deployment(tmp_path)
    fitted_law(tmp_path, r, "fit")
    fitted_host(tmp_path, r, "fit-host")
    (tmp_path / "empty").mkdir()

    with pytest.raises(SystemExit):
        build(tmp_path, flag, str(tmp_path / given))
    assert f"argument {flag}: {tmp_path / given} {refusal}" in capsys.readouterr().err


#: A prefill and a decode side: the engine-config fields they differ in.
SIDES = {
    "P": {
        "enable_tbo": True,
        "capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64, 128, 256, 512],
        "env": {"GPU_MAX_HW_QUEUES": "5", "ATOM_NUMA_BIND": "1"},
    },
    "D": {"enable_tbo": False, "capture_sizes": [1, 2, *range(4, 257, 4)], "env": {}},
}


PD_BOUNDS = {"max_num_seqs": 512, "max_num_batched_tokens": 16384}


def as_side(monkeypatch, env):
    for name in SIDES["P"]["env"]:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def planted_pair(tmp_path, monkeypatch):
    """Per side: a runner under its engine config and environment, and the
    tokens of a step linear law and host laws fitted under it, each naming the
    side in its provenance or its prefill coefficient."""
    pair = {}
    for i, (name, side) in enumerate(SIDES.items()):
        as_side(monkeypatch, side["env"])
        config = {k: v for k, v in side.items() if k != "env"}
        r = deployment(tmp_path, **PD_BOUNDS, **config)
        engine = json.dumps(keyed(r.config), sort_keys=True)
        key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], "engine_config": engine}
        params = {**law(), "provenance": name}
        fitted = published(tmp_path, r, Kind.STEP_LINEAR_LAW, key, params)
        host = {
            **compass_run.host_key(r.config),
            **keyed_platform(Kind.HOST_LAWS, PLATFORM),
        }
        laws = {**LAWS, "prefill": {"E": [i, 0, 0]}}
        params = {"key": host, "laws": laws}
        hosts = published(tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), params)
        pair[name] = (r, fitted.key.token(), hosts.key.token())
    return pair


def test_each_side_installs_the_law_and_host_laws_fitted_under_its_engine_config(
    monkeypatch, tmp_path
):
    pair = planted_pair(tmp_path, monkeypatch)
    flags = [
        *("--step-linear", pair["P"][1], "--step-linear", pair["D"][1]),
        *("--host-laws", pair["P"][2], "--host-laws", pair["D"][2]),
    ]
    run = build(tmp_path, *flags)

    for i, (name, (r, _, _)) in enumerate(pair.items()):
        as_side(monkeypatch, SIDES[name]["env"])
        install(tmp_path, monkeypatch, run, r)
        assert r.compass_backend.law.fitted_on == name
        assert r.compass_host.laws["prefill"] == {"E": [i, 0, 0]}
    backend = run["backend"]["provenance"]
    assert [e["inputs"] for e in backend["entries"]] == [REPORT["provenance"]] * 2
    assert backend["inputs"] == REPORT["provenance"] * 2
    swapped = ["--step-linear", pair["D"][1], "--step-linear", pair["P"][1]]
    assert build(tmp_path, *swapped)["backend"]["digest"] == run["backend"]["digest"]


def test_each_reader_of_host_reads_every_entry_of_a_list(tmp_path):
    hosts = [{"laws": {}}, {"laws": {"prefill": {}}, "skip": ["E"]}]
    (tmp_path / "run.json").write_text(json.dumps({"host": hosts}))
    with pytest.raises(ValueError, match=r'host\.skip \["E"\]'):
        runs._refuse_by_run_file(tmp_path)

    constant = dataclasses.asdict(Coefficients.constant(0.1, 0.01))
    table = CONFIGURATION_PREFIX + json.dumps({"step_stub": constant, "host": hosts})
    assert scenario._timeline(table, "lp", None) == [
        "lp: a timeline is computed for a constant step stub with no host laws"
    ]

    run = {"host": hosts, "step_roofline": False, "backend": {}}
    (tmp_path / RUN_FILE).write_text(json.dumps(run))
    drive_run.write_grading(tmp_path, None)
    assert json.loads((tmp_path / RUN_JSON).read_text())["skip"] == ["E"]


@pytest.mark.parametrize("key", [compass_run.STEP_LINEAR, "host"])
def test_a_process_no_entry_was_fitted_under_refuses_naming_each_entrys_fields(
    monkeypatch, tmp_path, key
):
    pair = planted_pair(tmp_path, monkeypatch)
    (tmp_path / "stub.json").write_text(json.dumps(dataclasses.asdict(Coefficients())))
    index = 2 if key == "host" else 1
    flag = "--host-laws" if key == "host" else "--step-linear"
    flags = [flag, pair["P"][index], flag, pair["D"][index]]
    stub = ["--step-stub", str(tmp_path / "stub.json")] if key == "host" else []
    run = build(tmp_path, *stub, *flags)
    # P's ladder and TBO under D's environment.
    as_side(monkeypatch, SIDES["D"]["env"])

    with pytest.raises(ValueError) as e:
        install(tmp_path, monkeypatch, run, pair["P"][0])
    assert str(e.value) == (
        f"no {key} entry was fitted under this engine config: entry 0 in "
        "['env.ATOM_NUMA_BIND', 'env.GPU_MAX_HW_QUEUES']; entry 1 in "
        "['enable_tbo', 'ladder']"
    )


def test_two_laws_fitted_under_one_engine_config_refuse_naming_what_differs(
    monkeypatch, tmp_path
):
    r = deployment(tmp_path)
    engine = json.dumps(keyed(r.config), sort_keys=True)
    tokens = []
    for form in ("fixed+tokens+seqs", "history"):
        key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], "engine_config": engine, "form": form}
        params = {**law(), "provenance": form}
        tokens += [
            "--step-linear",
            published(tmp_path, r, Kind.STEP_LINEAR_LAW, key, params).key.token(),
        ]
    run = build(tmp_path, *tokens)

    with pytest.raises(
        ValueError,
        match=r"^2 step_linear entries were fitted under "
        r"this engine config, and they differ in \['provenance'\]$",
    ):
        install(tmp_path, monkeypatch, run, r)


#: A hub id with no local copy of its config.json.
HUB_ID = "Qwen/Qwen3-0.6B"


class Hub(http.server.BaseHTTPRequestHandler):
    """A hub serving the suite's config.json as every repo's file."""

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("X-Repo-Commit", "0" * 40)
        self.send_header("ETag", '"config"')
        self.send_header("Content-Length", str(len(CONFIG_JSON.read_bytes())))
        self.end_headers()

    def do_GET(self):
        self.do_HEAD()
        self.wfile.write(CONFIG_JSON.read_bytes())


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """An empty hub cache, with `Hub` as the hub."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    template = url + "/{repo_id}/resolve/{revision}/{filename}"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "ENDPOINT", url)
    monkeypatch.setattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", template)
    yield
    server.shutdown()
    server.server_close()


def test_a_hub_model_with_no_local_config_json_fetches_it_and_its_law_loads(
    hub, tmp_path
):
    r = deployment(tmp_path)
    entry = step_linear(tmp_path, r)

    run = build(tmp_path, "--step-linear", entry.key.token(), atom=["--model", HUB_ID])

    assert run["backend"]["digest"] == entry.digest


def test_a_hub_model_whose_config_json_cannot_be_fetched_refuses_naming_it(
    hub, monkeypatch, tmp_path
):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    token = step_linear(tmp_path, deployment(tmp_path)).key.token()

    named = f"--model {HUB_ID}: its config.json is neither local nor fetchable: "
    with pytest.raises(ValueError, match=named + "We couldn't connect"):
        build(tmp_path, "--step-linear", token, atom=["--model", HUB_ID])
