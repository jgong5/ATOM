# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's step law and host law: what of a server's start is in the step law's key,
the fit of both from a record, and the start of a server that prices by them."""

import importlib.util
import json
import pwd
import re
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_sglang_memory import SPEC, entry, server_args
from test_sglang_memory import image as rccl  # noqa: F401  # a fixture
from test_sglang_pd import (  # noqa: F401  # two fixtures among them
    MEMBER,
    PD,
    SINGLE,
    _publish,
    _serve,
    registered,
    sgl,
)

from compass.cost.artifacts import Kind, keyed_platform, machine_platform
from compass.cost.deployment import Deployment
from compass.cost.records import INTAKE_RECORD
from compass.cost.registry import build_backend
from compass.cost.shape import BatchView, RequestShape
from compass.engines.sglang import fit, laws
from compass.pricing.step import serve_laws, serve_record
from compass.pricing.step.serve_record import KINDS
from compass.pricing.step.step_linear import Operators
from tests.compass.test_step_linear_sglang import OPERATORS, PREFILL, _seconds

#: Written out, so that a name the key loses fails here.
STATED = [
    "dtype",
    "kv_cache_dtype",
    "quantization",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "context_length",
    "page_size",
    "tp_size",
    "disable_cuda_graph_padding",
    "disaggregation_mode",
    "disaggregation_transfer_backend",
]
RESOLVED = dict.fromkeys(STATED, "a")
ENVS = NS()


def _key(resolved=(), graphs=(1, 2), image="sha256:a", **given):
    resolved = {**RESOLVED, **dict(resolved)}
    config = NS(decode=NS(bs=[*graphs]))
    view = NS(**resolved, cuda_graph_config=config)
    return laws.key(server_args(**given), view, ENVS, image)


@pytest.mark.parametrize("name", STATED)
def test_the_key_states_an_argument_as_sglang_resolves_it(name):
    assert _key()[name] == "a" and _key({name: "b"})[name] == "b"


def test_the_key_moves_with_all_that_may_move_a_steps_time(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    plain = _key()
    other = server_args()
    other.model_path = str(tmp_path)
    view = NS(**RESOLVED, cuda_graph_config=NS(decode=NS(bs=[1, 2])))
    keys = [_key(graphs=(1, 2, 4)), _key(image="sha256:b")]
    keys += [laws.key(other, view, ENVS, "sha256:a")]
    keys += [_key(lora_target_modules=["q"]), _key(disable_decode_cuda_graph=True)]
    keys += [_key(dp_size=2)]
    for name, value in {
        "SGLANG_USE_AITER": "0",
        "QKV_VERSION": "EXPERIMENTAL",
        "HIP_LAUNCH_BLOCKING": "1",
        "AMD_SERIALIZE_KERNEL": "3",
        "HSA_ENABLE_SDMA": "0",
        "HSA_TOOLS_LIB": "tool.so",
    }.items():
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            keys += [_key()]
    assert all(key != plain for key in keys)


def test_the_key_leaves_out_what_a_record_states_and_what_moves_no_time(monkeypatch):
    plain = _key()
    monkeypatch.setenv("AITER_JIT_DIR", "/kernels")
    monkeypatch.setenv("GPU_PINNED_MIN_XFER_SIZE", "4194304")  # SGLang's own
    monkeypatch.setenv("HSA_TOOLS_ROCPROFILER_V1_TOOLS", "0")  # the recorder's tool's
    recorded = {"max_running_requests": 4, "schedule_policy": "lpm"}
    assert _key(**recorded, mem_fraction_static=0.7, log_level="warning") == plain


def test_sglang_has_the_arguments_the_key_names():
    pytest.importorskip("sglang")
    import msgspec
    from sglang.srt.server_args import ServerArgs

    held = {field.name for field in msgspec.structs.fields(ServerArgs)}
    assert {*laws.STATED, "cuda_graph_config"} | laws.RECORDED <= held


IMAGE = "sha256:a"
#: One recording says nothing of the tokens that fill the card.
FITTED = PREFILL | {"longest_excess": 0}
NODE = {"host": "n", "cards": [{"bus": "0"}]}
#: Host seconds per step, token and row, by kind and segment. A decode's rows are its
#: tokens, so its fit gives the rows nothing.
HOST = {
    "graph_decode": {
        "E": (7e-4, 2e-5, 0),
        "W_launch": (1.7e-3, 2e-6, 0),
        "W_post": (4e-4, 5e-5, 0),
        "W_graph": (5e-4, 1.5e-5, 0),
    },
    "eager_decode": {
        "E": (8e-4, 2e-5, 0),
        "W_launch": (4e-2, 1e-6, 0),
        "W_post": (4e-4, 6e-5, 0),
    },
    "prefill": {
        "E": (2e-3, 2e-7, 3e-3),
        "W_launch": (4.6e-2, 1e-7, 5e-6),
        "W_post": (1e-3, 1e-8, 5e-3),
        "W_graph": (1e-3, 2e-7, 0),
    },
    "idle": {"E": (2e-4, 0, 0)},
}


ALONE = {"disaggregation_mode": "null"}


def _resolved(overlap=True, graphs="full", **server):
    graphs = NS(decode=NS(bs=[4], backend=graphs), prefill=NS(backend="disabled"))
    view = NS(**RESOLVED | {"tp_size": 1} | ALONE | server, cuda_graph_config=graphs)
    view.disable_overlap_schedule = not overlap
    return view


def _wide(server):
    """The arguments of `server`'s widths."""
    return server_args(
        **{k: v for k, v in server.items() if k in ("tp_size", "dp_size")}
    )


def _keys(overlap=True, **server):
    """Both laws' keys, as the recorder of an overlap start or another of the settings
    `server` writes them."""
    envs = sys.modules["sglang.srt.environ"].envs
    return {
        kind.value: key(_wide(server), _resolved(overlap, **server), envs, IMAGE)
        | keyed_platform(kind, machine_platform(SPEC))
        for kind, key in (
            (Kind.STEP_LINEAR_LAW, laws.key),
            (Kind.HOST_LAWS, laws.host_key),
        )
    }


#: A step's host seconds over those of `HOST`, by whether the overlap schedule ran it.
PACE = {True: 1, False: 2}


def _record(out, overlap=True, exposed=False):
    """A record in the directory `out`: a prompt step, a decode in the graph of 4 rows,
    one past it and an idle pass, in turn, whose times are those of `HOST`, at its
    `PACE`, and `_seconds`. The free ones start on an idle card, and so does each graph
    of the normal schedule or of an `exposed` record."""
    rng, now = np.random.default_rng(1), 100.0
    head = {"keys": _keys(overlap), "settings": {}, "hold_s": 0.1, "allowed": {}}
    engine, worker = [{}], [head]
    for i in range(320):
        name = laws.KINDS[i % 4]
        rows = int(
            rng.integers(*{"graph_decode": (1, 5), "idle": (0, 1)}.get(name, (5, 17)))
        )
        chunks = [(1, c) for c in rng.integers(1, 3000, rows).tolist()]
        if name == "prefill":
            chunks = rng.integers(2, 1300, (rng.integers(1, 4), 2)).tolist()
        tokens = sum(q for q, _ in chunks)
        view = _view(name, chunks) if chunks else NS(requests=())
        device = _seconds(view, k=1, fill=0) if chunks else 0
        host = {
            s: float(PACE[overlap] * np.dot(c, (1, tokens, len(chunks))))
            for s, c in HOST[name].items()
        }
        kind = KINDS[i // 4 % 4] if chunks else "idle"
        graph = name == "graph_decode"
        idle = kind == "free" or graph and (exposed or not overlap)
        first = host.get("W_graph", 0) if idle else 0
        launched = now + host["E"]
        returned = launched + host.get("W_launch", 0)
        arrived = max(launched + first + device, returned)
        handed = arrived + host.get("W_post", 0)
        asked = [(r.query_tokens, r.context_tokens, r.decode) for r in view.requests]
        line = {"step": i, "now": now, "requests": asked, "logprobs": False}
        line |= {"arrived": arrived, "handed": handed}
        engine.append(line | ({"graph_rows": view.graph_rows} if chunks else {}))
        line = {"step": i, "kind": kind}
        line |= {"tokens": tokens, "launched": launched, "launch_end": returned}
        elapsed = arrived - launched - (0 if graph else first) if idle else device
        line |= {"elapsed_s": elapsed, "exposed": bool(first)}
        line |= {"graph_s": first or 9}  # 9: behind a running step
        worker.append(line | dict.fromkeys(("read_s", "blocked_s", "evicted_s"), 0))
        now = handed
    out.mkdir()
    for file, lines in ("engine-dp0", engine), ("worker-dp0-0", worker):
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (out / f"{file}.jsonl").write_text(text)
    (out / "node.json").write_text(json.dumps(NODE | {"serve": []}))


def _view(name, chunks):
    decode = name != "prefill"
    rows = tuple(RequestShape(q, q + c, decode=decode) for q, c in chunks)
    return BatchView(rows, graph_rows=4 if name == "graph_decode" else None)


#: What `_stamps` are made of: a burst's first request takes 0.5 ms more than its next.
INTAKE = {"fixed_s": 1e-3, "per_byte_s": 2e-9, "idle_s": 1.5e-3, "bytes": [2000, 5000]}


def _stamps(bursts):
    """The API server's stamps of `bursts`, each so many requests sent at once: the loop
    reads each request's body before it sends the first."""
    lines, now = [], 0

    def stamp(kind, since, size=0):
        lines.append(f"{now} 0 {kind} {since} {size} {now} {since}\n")

    for i, requests in enumerate(bursts):
        size, now = 2000 + i % 4 * 1000, now + 10**9 + 500_000
        for k in range(requests):
            called = now - 500_000 * (k == 0)
            lines.append(f"{called} 0 app {called} 0 {called} {called}\n")
            since, now = now + 1, now + 500_000 + 2 * size
            stamp("body", since, size)
        for _ in range(requests):
            stamp("prep", now)
            since, now = now, now + 500_000
            stamp("send", since)
    return "".join(lines)


@pytest.fixture
def fitted(sgl, tmp_path):  # noqa: F811
    """The laws fitted on a record of each of `overlaps` and the operators timed at
    their start but for `moved`, the last one's API server stamped on `bursts` and
    their graphs `exposed` or not, as a run file states them."""

    def fitted(bursts=(), overlaps=(True,), exposed=False, **moved):
        records = [tmp_path / f"record{i or ''}" for i in range(len(overlaps))]
        for record, overlap in zip(records, overlaps):
            _record(record, overlap, exposed)
        if bursts:
            (records[-1] / INTAKE_RECORD).write_text(_stamps(bursts))
        key = _keys()[Kind.STEP_LINEAR_LAW.value] | moved
        told = {"key": key, "node": NODE, "operators": OPERATORS}
        (tmp_path / "operators.json").write_text(json.dumps(told))
        argv = [*map(str, records), "--out", str(tmp_path / "laws")]
        fit.main([*argv, "--operators", str(tmp_path / "operators.json")])
        return {
            name: json.loads((tmp_path / f"laws/{name}.json").read_text())
            for name in ("step_linear", "host")
        }

    return fitted


@pytest.fixture
def start(sgl, registered, monkeypatch):  # noqa: F811
    """Starts a server on the run file `run`, with the settings `server` and the
    overlap schedule or not, its decode graphs by the backend `graphs`."""

    def start(run, server=(), overlap=True, graphs="full"):
        server = ALONE | dict(server)
        view = NS(resolved_view=lambda args: _resolved(overlap, graphs, **server))
        monkeypatch.setitem(sys.modules, "sglang.srt.arg_groups", NS())
        monkeypatch.setitem(sys.modules, "sglang.srt.arg_groups.overrides", view)
        roofline = None if run.get("step_linear") else True
        priced = {"step_roofline": roofline, "sglang_image": IMAGE} | run
        base = SINGLE if server["disaggregation_mode"] == "null" else PD
        _serve(sgl, base | priced, server)
        return _publish(registered)

    return start


def test_a_record_of_graph_decodes_and_idle_passes_gives_the_laws_a_run_prices_by(
    fitted, start, capsys
):
    run = fitted()
    printed = capsys.readouterr().out
    assert "unfitted: {}\n" in printed and "states no host state" in printed
    why = fit.FORM["slots"]["prefill"] | {"at_once": 0, "at_once_p90": {}}
    assert run["step_linear"]["slots"]["prefill"] == why
    assert f"slot's k, prefill vectors: {json.dumps(why)}\n" in printed
    run["host"]["key"]["host_cpu"] = "another"  # the laws predict the host they timed
    start(run, ALONE)

    assert run["step_linear"]["prefill"]["coefficients"] == pytest.approx(FITTED)
    backend = build_backend(run, Deployment(machine=SPEC, modules=(), hidden=1))
    for name, rows in ("graph_decode", 3), ("eager_decode", 9):
        view = _view(name, [(1, 1000)] * rows)
        assert backend.price(view).seconds == pytest.approx(_seconds(view, k=1))
    for name, segments in HOST.items():
        known = {s: np.dot(c, (1, 9, 9)) for s, c in segments.items()}
        given = serve_laws.seconds(run["host"]["laws"], name, 9, 9)
        assert given == pytest.approx(known)


def test_an_api_servers_stamps_give_the_http_intake_term_a_run_may_state(
    fitted, start, capsys
):
    run = fitted(bursts=[1] * 24 + [8, 32])
    assert run["host"]["http_intake"] == pytest.approx(INTAKE)
    assert 'http_intake: {"' in capsys.readouterr().out
    start(run, ALONE)


@pytest.mark.parametrize(
    "bursts, why",
    [
        ([], "no record holds the API server's stamps"),
        ([1] * 24, "no busy period of two requests or more"),
        ([1, 8], "1 forwards for 2 coefficients"),
    ],
)
def test_a_record_without_those_requests_states_no_http_intake_and_says_why(
    fitted, capsys, bursts, why
):
    assert fitted(bursts=bursts)["host"].keys() == {"key", "node", "laws"}
    assert f"http_intake not stated: {why}" in capsys.readouterr().out


def test_a_burst_takes_a_pass_that_launches_nothing_out_of_the_host_law(
    fitted, tmp_path, capsys
):
    fitted()
    capsys.readouterr()
    record, out = tmp_path / "record", tmp_path / "again"
    [idle, *_] = [s for s in serve_record.read(record)["steps"] if s["kind"] == "idle"]
    row = {"at": idle["now"] + 1e-4, "s": 5e-5, "busy": 31}
    (record / "host.jsonl").write_text(json.dumps(row) + "\n")
    operators = str(tmp_path / "operators.json")
    fit.main([str(record), "--out", str(out), "--operators", operators])
    printed = capsys.readouterr().out
    assert "free steps left out: 1 met a burst" in printed
    assert "states no host state" not in printed
    law, host = (
        json.loads((out / f"{name}.json").read_text())
        for name in ("step_linear", "host")
    )
    assert law["host_fit"]["idle"]["E"]["samples"] == 79
    assert host["laws"].keys() == HOST.keys()


def test_operators_timed_on_a_card_of_another_ptl_state_are_refused(fitted):
    with pytest.raises(ValueError, match="differ in ptl, so no one law"):
        fitted(ptl="enabled")


def test_operators_without_a_layers_products_name_the_command_that_times_them():
    with pytest.raises(ValueError, match="products_s: .* the engine's operators comm"):
        Operators({**OPERATORS, "products_s": None})


PREFILL_SERVER = {"disaggregation_mode": "prefill"}
DECODE_SERVER = {"disaggregation_mode": "decode"}
TP2 = [entry(server_args(tp_size=2), MEMBER)]


@pytest.mark.parametrize(
    "at, value, server, match",
    [
        ("sglang_image", "sha256:b", ALONE, "sglang_key is .*: image 'sha256:a', this"),
        ("sglang_image", None, ALONE, "states no sglang_image"),
        ("step_linear sglang_key dtype", "b", ALONE, "sglang_key is .*: dtype 'b'"),
        ("host key image", "sha256:b", ALONE, "host.key is another .*: image"),
        ("step_linear", None, ALONE, "one of step_linear and host.laws without"),
        ("host", None, ALONE, "one of step_linear and host.laws without"),
        ("step_roofline", True, ALONE, "states step_roofline beside step_linear"),
        ("step_linear decode", {"eager": {}}, ALONE, "no graph vector.*: fit both"),
        ("host node host", "m", ALONE, "both laws state the one node"),
        ("host laws idle", HOST["prefill"], ALONE, "host.laws.idle is"),
        ("host laws prefill", HOST["idle"], ALONE, "host.laws.prefill is"),
        ("host laws decode", HOST["idle"], ALONE, "host.laws.decode is"),
        ("host http_intake", None, ALONE, "http_intake is None: state exactly fixed"),
        ("host http_intake", INTAKE | {"idle_s": -1}, ALONE, "idle_s': -1.*: state"),
        (
            "host http_intake",
            INTAKE | {"bytes": [2, 1]},
            ALONE,
            "http_intake is .*: sta",
        ),
        (
            "host http_intake",
            INTAKE | {"knot_bytes": 9},
            ALONE,
            "http_intake is .*: st",
        ),
        ("memory_readings", TP2, ALONE | {"tp_size": 2}, "sglang_key is .*: tp_size 1"),
        ("", 0, PREFILL_SERVER, "sglang_key is .*: disaggregation_mode 'null'"),
    ],
)
def test_a_start_the_laws_are_not_of_is_refused_by_name(
    start, at, value, server, match
):
    keys = _keys()
    linear = {"sglang_key": keys[Kind.STEP_LINEAR_LAW.value], "node": NODE}
    linear["decode"] = {"graph": {}}
    told = {"key": keys[Kind.HOST_LAWS.value], "node": NODE, "laws": HOST}
    run = json.loads(json.dumps({"step_linear": linear, "host": told}))
    run["memory_readings"] = PD["memory_readings"]
    *path, last = at.split(" ")
    held = run
    for name in path:
        held = held[name]
    if last:
        held[last] = json.loads(json.dumps(value))  # as a run file holds it
    with pytest.raises(ValueError, match=match):
        start(run, server)


def _entries(*servers):
    """A run file's laws, an entry of each for each of `servers`, by its own keys."""
    keys = [_keys(**server) for server in servers]
    told = json.loads(json.dumps(HOST))  # as a run file holds it
    node = {"node": NODE}
    step = node | {"decode": {"graph": {}}}
    steps = [{"sglang_key": k[Kind.STEP_LINEAR_LAW.value]} | step for k in keys]
    hosts = [{"key": k[Kind.HOST_LAWS.value], "laws": told} | node for k in keys]
    return {"step_linear": steps, "host": hosts}


@pytest.mark.parametrize(
    "server",
    [
        ALONE | {"tp_size": 2},
        ALONE | {"dp_size": 2, "load_balance_method": "round_robin"},
    ],
)
def test_a_wider_server_starts_on_laws_of_its_own_start(start, server):
    run = {law: entry for law, [entry] in _entries(server).items()}
    run["memory_readings"] = [entry(_wide(server), MEMBER)]
    if server.get("dp_size"):
        run["data_parallel_size"] = 2
    start(run, server)
    moved = "dp_size None" if server.get("dp_size") else "tp_size 1"
    run |= {law: entry for law, [entry] in _entries(ALONE).items()}
    with pytest.raises(ValueError, match=f"is another .*: {moved}"):
        start(run, server)


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize("recorded", [False, True])  # with it set, and served without
@pytest.mark.parametrize(
    "name, value, sizes",
    [
        ("RCCL_DIRECT_ALLGATHER_THRESHOLD", "-1", False),
        ("NCCL_GRAPH_REGISTER", "1", False),
        ("NCCL_PROTO", "", False),
        ("RCCL_CE_ALLREDUCE", "1", True),
    ],
)
def test_a_tp_server_refuses_laws_of_another_all_reduce(
    start, monkeypatch, tmp_path, name, value, sizes, recorded, from_file
):
    def made(server, is_set):
        """A run file's entries for `server`, made with the variable set or not."""
        monkeypatch.delenv(name, raising=False)
        conf = tmp_path / ".rccl.conf"
        conf.write_text(f"{name}={value}\n" if is_set and from_file else "")
        if is_set and not from_file:
            monkeypatch.setenv(name, value)
        run = {law: one for law, [one] in _entries(server).items()}
        return run | {"memory_readings": [entry(_wide(server), MEMBER)]}

    monkeypatch.setattr(pwd, "getpwuid", lambda uid: NS(pw_dir=str(tmp_path)))
    tp2 = ALONE | {"tp_size": 2}
    theirs, alone = made(tp2, recorded), made(ALONE, recorded)
    ours = made(tp2, not recorded)
    start(alone, ALONE)
    start(ours, tp2)
    there, here = (value, None) if recorded else (None, value)
    said = re.escape(f" is another engine's: {name} {there!r}, this run's {here!r}")
    for law in "step_linear", "host":
        with pytest.raises(ValueError, match=f"^{law}.*{said}$"):
            start(ours | {law: theirs[law]}, tp2)
    [there], [here] = theirs["memory_readings"], ours["memory_readings"]
    assert (there["key"] != here["key"]) == sizes


@pytest.mark.parametrize("server", [PREFILL_SERVER, DECODE_SERVER])
def test_a_pairs_server_takes_the_laws_of_its_side_alone(start, server):
    [other] = [s for s in (PREFILL_SERVER, DECODE_SERVER) if s != server]
    start(_entries(PREFILL_SERVER, DECODE_SERVER), server)
    side = {"prefill": "P", "decode": "D"}[server["disaggregation_mode"]]
    for wrong in ([other], [other, ALONE], [server, server]):
        with pytest.raises(
            ValueError, match=f"^step_linear: side {side} takes the one"
        ):
            start(_entries(*wrong), server)
    # Each entry in the other's place, as a run file that swaps the two directories.
    both = _entries(server, other)
    for law, key in ("step_linear", "sglang_key"), ("host", "key"):
        mine, theirs = both[law]
        mine[key], theirs[key] = theirs[key], mine[key]
    start(both, server)
    alone = {law: entries[0] for law, entries in _entries(other).items()}
    with pytest.raises(ValueError, match="sglang_key is .*: disaggregation_mode"):
        start(alone, server)


def test_a_server_that_replays_no_graph_takes_a_law_without_their_vector(fitted, start):
    run = fitted()
    del run["step_linear"]["decode"]["graph"]
    run["host"]["key"]["decode_graph_backend"] = "disabled"
    start(run, ALONE, graphs="disabled")


def test_the_normal_schedule_refuses_an_overlap_serves_host_law(fitted, start):
    with pytest.raises(ValueError, match="host.key is .*: disable_overlap_schedule F"):
        start(fitted(), ALONE, overlap=False)


@pytest.mark.parametrize("first", [False, True])
def test_records_of_both_schedules_give_the_host_law_of_the_first_ones(
    fitted, start, capsys, first
):
    run = fitted(bursts=[1] * 24 + [8, 32], overlaps=[first, not first])
    decode = run["step_linear"]["decode"].values()
    assert sum(v["fit"]["samples"] for v in decode) == 100  # both records'
    assert run["step_linear"]["prefill"]["coefficients"] == pytest.approx(FITTED)
    for name, segments in HOST.items():
        known = {s: PACE[first] * np.dot(c, (1, 9, 9)) for s, c in segments.items()}
        given = serve_laws.seconds(run["host"]["laws"], name, 9, 9)
        assert given == pytest.approx(known)
    assert "http_intake" not in run["host"]  # the other schedule's record holds stamps
    lines = capsys.readouterr().out.splitlines()[-4:-1]
    checked = [line.split(" | ") for line in lines if " | 0 | 0 | " not in line]
    assert first or len(checked) == 3  # each kind of step the device runs
    assert {float(ms) for _, _, _, _, *less in checked for ms in less} == {0}
    start(run, ALONE, overlap=first)
    with pytest.raises(ValueError, match="host.key is .*: disable_overlap_schedule"):
        start(run, ALONE, overlap=not first)


@pytest.mark.parametrize(
    "overlaps, last", [([False], "record"), ([False, True], "record1")]
)
def test_a_normal_schedules_record_asks_for_an_overlap_one_that_times_a_graph(
    fitted, capsys, overlaps, last
):
    with pytest.raises(SystemExit):
        fitted(overlaps=overlaps, exposed=True)
    why = f"/{last}: no graph's step gives its device_s, .* add an overlap record"
    assert re.search(why, capsys.readouterr().err)


@pytest.mark.parametrize("overlaps", [(True,), (True, False)])
def test_an_overlap_record_that_times_no_graph_is_fitted_alone_or_first(
    fitted, overlaps
):
    decode = fitted(overlaps=overlaps, exposed=True)["step_linear"]["decode"]
    assert decode["eager"] and not decode.get("graph")


def test_a_normal_record_of_no_graph_and_no_held_step_names_the_held_step(
    sgl, tmp_path, capsys  # noqa: F811
):
    _record(tmp_path / "record", overlap=False)
    for name in ("engine-dp0", "worker-dp0-0"):
        path = tmp_path / f"record/{name}.jsonl"
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        for line in lines:
            line.pop("graph_rows", None)
            line |= {"kind": "free"} if line.get("kind") in KINDS else {}
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    key = _keys()[Kind.STEP_LINEAR_LAW.value]
    told = {"key": key, "node": NODE, "operators": OPERATORS}
    (tmp_path / "operators.json").write_text(json.dumps(told))
    argv = [str(tmp_path / "record"), "--out", str(tmp_path / "laws")]
    with pytest.raises(SystemExit):
        fit.main([*argv, "--operators", str(tmp_path / "operators.json")])
    assert "no held step's device_s, so there is no" in capsys.readouterr().err


def _steps(split, record):
    return split._steps(record, 0, serve_record.read(record)["steps"])


SPLIT = Path(__file__).parents[3] / "scripts/compass/acceptance/sglang_laws.py"


@pytest.fixture
def split():
    spec = importlib.util.spec_from_file_location("sglang_laws", SPLIT)
    spec.loader.exec_module(module := importlib.util.module_from_spec(spec))
    return module


def test_a_simulated_loop_sends_on_connections_of_their_own(
    split, monkeypatch, tmp_path
):
    """So a simulated server takes a burst in as sent, not smallest first."""

    class Clock(NS):
        now = 0.0
        stamp_send = staticmethod(lambda channel: (0.0, 7))

        def next_event(self, until):
            self.now = until

    def post(address, path, body, headers):
        raise InterruptedError(headers["tracestate"])

    table = NS(channels_from=lambda me: [NS(name="asked")], channels_into=lambda me: [])
    spec = {"clock_endpoint": ""}
    monkeypatch.setenv("ATOM_COMPASS_RUN", "{}")
    monkeypatch.setattr("compass.core.runfile.spec", lambda: spec)
    monkeypatch.setattr("compass.engines.topology", lambda run: (table, None))
    monkeypatch.setattr("compass.core.clock_transport.connect", lambda *a: None)
    monkeypatch.setattr("compass.core.runtime.LPRuntime", lambda *a: Clock())
    monkeypatch.setattr(split, "_post", post)
    with pytest.raises(InterruptedError, match=r"7;n:1$"):
        split.loops("", "m", "6180", str(tmp_path / "out"), "sglang")


def test_a_loads_bodies_are_built_before_its_first_send(split, monkeypatch, tmp_path):
    """A body built between two sends would space a burst a simulated run sends at once."""
    built, load = [], [[([1, 2], 1)], [([3], 1), ([4], 1)], [([5], 1)]]
    monkeypatch.delenv("ATOM_COMPASS_RUN", raising=False)
    monkeypatch.setattr(split, "_asked", lambda *a: [(3, True, load)])
    monkeypatch.setattr(split, "_body", lambda model, text, n: built.append(text))
    monkeypatch.setattr(split, "_post", lambda *sent: sys.exit(f"{len(built)} built"))
    with pytest.raises(SystemExit, match="4 built"):
        split.loops("", "m", "6180", str(tmp_path / "out"), "sglang")


def test_a_dp_ranks_load_names_its_rank_in_each_request(split, monkeypatch, tmp_path):
    named = '"routed_dp_rank": 1'
    monkeypatch.setattr(split, "complete", lambda _, b: b[0].index(named.encode()))
    monkeypatch.setattr(split, "_post", lambda *sent: sys.exit(sent[2]))
    with pytest.raises(SystemExit, match=named):
        split.drive("", "m", "6180", str(tmp_path / "log"), "dp2", "1")


def test_split_replays_a_serve_by_the_laws_as_a_worker_charges_them(
    sgl, split, monkeypatch, tmp_path  # noqa: F811
):
    _record(tmp_path / "record")
    (tmp_path / "host.json").write_text(json.dumps({"laws": HOST}))
    D = 5e-3  # past a launch, so that the second step waits for the first
    monkeypatch.setattr(split, "_law", lambda laws: lambda step: step["D"])
    first, *others = _steps(split, tmp_path / "record")
    alone = [s for s in others if "W_graph" in s and not s["graph_rows"]]
    steps = [first | {"D": D}, first | {"D": D, "now": first["launch_end"]}]
    # Two prompt steps on an idle card, past their launch: the law prices one of them.
    refused = {"D": None, "took": (0.1, alone[1]["W_graph"])}
    steps += [alone[0] | {"D": 0.1}, alone[1] | refused]
    assert split._priced(steps, tmp_path) == 1
    rows = len(first["requests"])
    s = serve_laws.seconds(HOST, "graph_decode", rows, rows)
    handed, returned, end = [], first["now"], float("-inf")
    for _ in range(2):
        read = returned + s["E"]
        idle = end < read
        returned, end = serve_laws.charge(read, s["W_launch"], D, end, s["W_graph"])
        handed.append(end + s["W_post"])
    assert not idle
    for before, step in pairwise(steps[1:]):
        tokens = sum(r.query_tokens for r in step["requests"])
        s = serve_laws.seconds(HOST, "prefill", tokens, len(step["requests"]))
        pause = step["now"] - before["handed"]
        handed.append(handed[-1] + pause + s["E"] + s["W_graph"] + 0.1 + s["W_post"])
    replayed = split._replay(steps, lambda s: s["D"], lambda s: s["law"])
    assert replayed == pytest.approx(handed, rel=1e-12)


def test_split_starts_an_eager_step_on_an_idle_card_after_its_wait(
    sgl, split, tmp_path  # noqa: F811
):
    _record(tmp_path / "record", exposed=True)
    steps = [s for s in _steps(split, tmp_path / "record") if "W_graph" in s]
    assert {s["graph_rows"] for s in steps} == {4, None}
    for s in steps:  # a graph's own seconds hold it
        wait = 0 if s["graph_rows"] else s["W_graph"]
        want = s["launched"] + wait, s["arrived"], s["elapsed_s"], wait
        assert (s["started"], s["end"], *s["took"]) == pytest.approx(want, rel=1e-9)


def test_split_finds_the_card_idle_only_where_the_worker_did(
    sgl, split, tmp_path  # noqa: F811
):
    _record(out := tmp_path / "record")
    ends, lines = 100.0, []
    for i in range(9):  # each launched 10 us before the one before ends, or after it
        exposed = i % 3 == 0
        launched = ends + (1e-4 if exposed else -1e-5)
        ends = max(launched, ends) + 1e-3
        line = {"step": i, "now": launched, "arrived": ends, "handed": ends + 1e-5}
        line |= {"launched": launched, "launch_end": launched + 5e-4}
        # The events miss 120 us of each step, but end step 2 50 us past its result.
        line |= {"elapsed_s": 1.05e-3 if i == 2 else 8.8e-4, "exposed": exposed}
        line |= {"kind": "free", "graph_s": 1e-4, "graph_rows": 4 if i else None}
        lines.append(line)
    for file in out.glob("*-dp0*.jsonl"):
        head, first = file.read_text().splitlines()[:2]
        ran = [json.dumps(json.loads(first) | line) for line in lines]
        file.write_text("\n".join([head, *ran, ""]))
    steps = _steps(split, out)
    assert [s["step"] for s in steps if s["before"] < s["launched"]] == [0, 3, 6]
    # In us: only step 5 ends by its events, 120 before its result.
    by_hand = [1100, 2100, 3100, 4200, 5200, 6080, 7300, 8300]
    for us, (last, step) in zip(by_hand, pairwise(steps), strict=True):
        end = pytest.approx(100 + 1e-6 * us, abs=1e-9)
        wait = 0 if last["graph_rows"] else last["W_graph"]
        assert step["before"] == last["end"] == end
        assert last["took"] == (last["end"] - last["started"], wait)


@pytest.mark.parametrize(
    "ranks, slow, late",  # how much TTFT and TPOT, in ms, of the turn each prompt began
    [
        (["dp0", "dp1"], "dp0", [(3, 1), (0, 0)]),
        (["dp0", "dp1"], "dp1", [(0, 0), (3, 1)]),
        (["prefill", "decode"], "prefill", [(1, 0)]),
        (["prefill", "decode"], "decode", [(2, 1)]),
    ],
)
def test_split_moves_a_turn_by_the_steps_of_the_servers_it_was_on(
    sgl, split, monkeypatch, tmp_path, capsys, ranks, slow, late  # noqa: F811
):
    """The step law gives each step of the rank or side `slow` 1 ms too much."""
    pair, run = "decode" in ranks, tmp_path / "run"
    laws_of = [tmp_path / "laws" / side for side in (ranks if pair else [""])]
    if pair:
        run.mkdir()
    for i, rank in enumerate(ranks):
        out = run / rank if pair else run
        if pair or not i:
            _record(out)
            rows = [{"at": n, "time": n + 1e3, "s": 1, "busy": 0} for n in (0, 999)]
            (out / "host.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (out / "server.log").write_text("max_total_num_tokens=9000, ")
            continue
        worker = (out / "worker-dp0-0.jsonl").read_text()
        worker = worker.replace('"data_parallel_size": 1', '"data_parallel_size": 2')
        for name in ("worker-dp0-0", "worker-dp1-0"):
            (out / f"{name}.jsonl").write_text(worker)
        head, *lines = (out / "engine-dp0.jsonl").read_text().splitlines()
        for n, line in enumerate(map(json.loads, lines)):
            line["requests"] = [(q, c + 9000, d) for q, c, d in line["requests"]]
            lines[n] = json.dumps(line)
        (out / "engine-dp1.jsonl").write_text("\n".join([head, *lines, ""]))
    for path in laws_of:
        path.mkdir(parents=True)
        (path / "host.json").write_text(json.dumps({"laws": HOST}))

    def law(path):
        def price(step):
            rank = Path(path).name if pair else f"dp{step['dp']}"
            return step["took"][0] + 1e-3 * (rank == slow)

        return price

    def replay(steps, device, host):
        more = np.cumsum([device(s)[0] - s["took"][0] for s in steps])
        return [s["handed"] + m for s, m in zip(steps, more)]

    monkeypatch.setattr(split, "_law", law)
    monkeypatch.setattr(split, "_replay", replay)
    loads = {}
    for i in range(len(late)):  # sent before a prompt step, first token two steps later
        steps = _steps(split, run / ranks[0] if pair else run)
        at = [1e3 + s["handed"] + 1e-6 for s in steps[7:16]]
        [context, *_] = (r.context_tokens + 9000 * i for r in steps[8]["requests"])
        turn = {"from": at[0], "ttft": at[3] - at[0], "decode": at[8] - at[3]}
        # Its stream's next starts as much later as it ends.
        loads[f"load {i}"] = {(0, n, context, 6): turn for n in (1, 2)}
    monkeypatch.setattr(split, "_loads", lambda run: loads)
    split.split("", str(run), str(tmp_path / "laws"))
    rows = re.findall(r"  the step law +(\S+) +(\S+) +(\S+)", capsys.readouterr().out)
    took = turn["ttft"] + turn["decode"]
    assert [tuple(map(float, row)) for row in rows] == [
        pytest.approx((*ms, 2 / (took + 2e-3 * np.dot(ms, (1, 5))) - 2 / took), 1e-3)
        for ms in late
    ]


@pytest.mark.parametrize("field", ["dtype", "host_cpu"])  # of both keys, of the host's
def test_records_of_both_schedules_that_differ_in_more_are_refused(
    sgl, tmp_path, field  # noqa: F811
):
    records = [tmp_path / "normal", tmp_path / "overlap"]
    for record in records:
        _record(record, overlap=record.name == "overlap")
    worker = records[1] / "worker-dp0-0.jsonl"
    text = worker.read_text().replace(f'"{field}": "', f'"{field}": "not ')
    worker.write_text(text)
    with pytest.raises(ValueError, match=f"keys differ in {field}, so no one law"):
        fit.main([*map(str, records), "--out", str(tmp_path / "laws"), "--operators=o"])
