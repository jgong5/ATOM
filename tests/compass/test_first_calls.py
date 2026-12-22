# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --first-calls FILE`: a kernel's first call in a prefill rank's
process costs its data-parallel group the seconds a table states
(`compass.cost.first_calls`).

A step is charged once per kernel and process, by the rank's own new tokens,
where its body runs eagerly, and its whole group waits after its longest rank,
whichever rank called (`runner.overrides.first_call_wait`). The run file holds
the table, with its name and its file's sha256, in each host entry that prices a
prefill. A file that is no table, a table measured on something else than the
host laws beside it, and what would count one call twice are refused before a
forward runs. With no table nothing is charged and nothing exchanged.

No device.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import platforms
import pytest
import torch
from test_check_token_graph_buckets import V41, host_laws
from test_dp_step_max import decode, dp2, prefill, runner  # noqa: F401  the dp2 fixture
from test_drive_bundle_export import STACK
from test_drive_bundle_replay import replaying
from test_drive_run import stub
from test_drive_runfile import build, install
from test_memory_readings import DOCUMENT
from test_refused_step_continues import cost_lines, recording
from test_run_lacking import checked, lacked, served
from test_run_step_grid import PLATFORM, deployment

from compass.cost import first_calls, node
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.flydsl_signature import SEED_ENV
from compass.cost.resolver import CostRefused, Refusal
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, runfile
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.features import GRAPHS, stated
from compass.engines.atom.runner import overrides
from compass.engines.atom.runner.overrides import REPLAY_STALLS, HostDeviceRecurrence
from compass.pricing.step.step_labels import FIRST_LAUNCH_KEY, STALLS
from compass.pricing.step.step_stub import StepStubBackend

PATH = first_calls.PATH
BANDS = [
    {"from": 6, "to": 10, "kernel": "wo_a:x", "seconds": 0.4},
    {"from": 9, "to": 10, "kernel": "gate:y", "seconds": 0.25},
    {"from": 30, "to": 50, "kernel": "wo_a:z", "seconds": 0.1},
    {"from": 60, "to": 70, "kernel": "wo_a:x", "seconds": 0.4},
]
#: What the table was measured on.
SITE = {
    "device": "MI355X gfx950",
    "aiter": "95d211284",
    "model": "sha256:5e1f",
    "tensor_parallel_size": 1,
}
TABLE = {"version": 1, "name": "planted", **SITE, "bands": BANDS}
#: The key of host laws fitted there: a body of up to 16 tokens replays a graph,
#: a longer one runs eagerly, and every tail does.
BUCKETS = [8, 16]
KEY = {
    "device": SITE["device"],
    "software_stack": f"rocm 7.2.4 / aiter {SITE['aiter']} / rccl 2.27.7",
    "model": SITE["model"],
    "engine": {
        "tensor_parallel_size": 1,
        "enable_tbo": False,
        GRAPHS: {"architecture": V41, "token": {"prefill": BUCKETS}, "decoder": []},
    },
}
LAWS = {"prefill": {"W_launch": [1e-3, 0, 0]}}
ENTRY = {"key": first_calls.KEY, "sha256": "sha256:0", **TABLE}


def _file(tmp_path, **changed) -> str:
    """`TABLE` with `changed` in a file."""
    path = tmp_path / "first_calls.json"
    path.write_text(json.dumps({**TABLE, **changed}))
    return str(path)


def _host(stalls=None) -> HostDeviceRecurrence:
    stalls = {PATH: ENTRY} if stalls is None else stalls
    return HostDeviceRecurrence({}, (), lambda: 0.0, launch=stated(KEY), stalls=stalls)


def _view(*tokens, peer=40, decodes=(), dummy=False, output=True) -> BatchView:
    """A step of one prompt's chunk per `tokens` and one decoding row per `decodes`."""
    rows = [RequestShape(n, 9000, False) for n in tokens]
    rows += [RequestShape(n, 9000, True) for n in decodes]
    group = max(peer, *tokens, *decodes)
    return BatchView(
        tuple(rows), group_max_tokens=group, dp_dummy=dummy, produces_output=output
    )


def _waits(r, views) -> list[float]:
    return [overrides.first_call_wait(r, v, _host(), None) for v in views]


def test_a_kernel_costs_its_first_eager_call_once_in_a_process():
    views = [
        _view(7, peer=16),  # the group's body replays a graph
        _view(7, dummy=True),
        _view(decodes=[7]),
        None,  # a refused step
        _view(20),  # in no band
        _view(4, decodes=[3]),  # nor are the 4 tokens of its prefill
        _view(4, 3),  # wo_a:x
        _view(65),  # the same kernel in another band
        _view(10, output=False),  # gate:y alone, wo_a:x being called
        _view(50),  # wo_a:z, at its band's last count
        _view(30),  # and again at its first
    ]
    want = [0, 0, 0, 0, 0, 0, 0.4, 0, 0.25, 0.1, 0]
    r = SimpleNamespace()
    assert _waits(r, views) == want
    # The server's next client run finds every kernel called.
    assert _waits(r, views) == [0] * len(views)
    # Another server start calls each again.
    assert _waits(SimpleNamespace(), views) == want
    # Two kernels a step calls first are traced one after the other.
    assert _waits(SimpleNamespace(), [_view(10)]) == [0.65]
    # A band's first count is in it.
    assert _waits(SimpleNamespace(), [_view(5), _view(6)]) == [0, 0.4]


def test_with_no_table_nothing_is_charged_or_exchanged(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", None)
    own = {PATH: {"first_s": 0.3, "key": FIRST_LAUNCH_KEY}}
    r = SimpleNamespace()
    for host in (_host({}), _host(own), None):
        assert overrides.first_call_wait(r, _view(7), host, object()) == 0.0
    assert not vars(r)
    # A table is no first launch's price, on the path it stands at.
    assert overrides.launch_stall(r, _view(7, output=False), _host()) == 0.0


class Refusing(StepStubBackend):
    def price(self, view):
        raise CostRefused(view, [Refusal("planted", "no")])


#: Each rank's batch of a step, or its tokens and that its price is refused; and
#: what the group waits at the first of the steps, on both ranks.
STEPS = {
    "the rank with few tokens calls": ((prefill, 55), (prefill, 8), 0.4),
    "both call, side by side": ((prefill, 40), (prefill, 8), 0.4),
    "none calls": ((prefill, 55), (prefill, 20), 0.0),
    "beside a decoding rank": ((decode, 40), (prefill, 40), 0.1),
    "beside a refused rank": ((None, 55), (prefill, 8), 0.4),
    "a refused rank calls none": ((None, 8), (prefill, 40), 0.1),
}


def _steps(run, directory, monkeypatch, batches, stalls, n=3) -> list:
    """`n` steps of a two-rank group, each rank's `batches`; per rank its device
    end after each, with its cost line."""

    def steps(rank, made, tokens):
        backend = StepStubBackend() if made else Refusing()
        r = recording(runner(backend, 2, rank), directory, monkeypatch)
        r.compass_host = _host(stalls)

        def go():
            ends = []
            for _ in range(n):
                r.forward((made or prefill)(tokens))
                ends.append(vars(r)["_device_end"])
            return ends

        return go

    ends = run(*(steps(rank, *batch) for rank, batch in enumerate(batches)))
    return [list(zip(e, cost_lines(directory, k))) for k, e in enumerate(ends)]


@pytest.mark.parametrize("case", STEPS)
def test_the_group_waits_after_its_longest_rank_whichever_calls(
    dp2, tmp_path, monkeypatch, case  # noqa: F811
):
    *batches, seconds = STEPS[case]
    plain = _steps(dp2, tmp_path / "plain", monkeypatch, batches, {})
    held = _steps(dp2, tmp_path / "held", monkeypatch, batches, None)
    for before, after in zip(plain, held):
        waited = [
            (a[0] - b[0], a[1].pop("first_call_s", 0)) for b, a in zip(before, after)
        ]
        # The first step's end, and every later one's, which it moves; charged once.
        assert [w for w, _ in waited] == pytest.approx([seconds] * 3, abs=1e-12)
        assert [s for _, s in waited] == [seconds, 0, 0]
        for (_, b), (_, a) in zip(before, after):
            assert b.keys() == a.keys()


def test_a_step_no_rank_prefills_exchanges_nothing(dp2, monkeypatch):  # noqa: F811
    wait, groups = overrides.first_call_wait, []

    def spied(runner, view, host, group):
        groups.append(group)
        return wait(runner, view, host, group)

    monkeypatch.setattr(overrides, "first_call_wait", spied)

    def steps(rank):
        r = runner(StepStubBackend(), 2, rank)
        r.compass_host = _host()
        return lambda: r.forward(decode(40))

    dp2(steps(0), steps(1))
    assert groups == [None, None]


def _parse(*flags):
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    common = ["--device", "d", "--ptl", "disabled", "--store", "s"]
    return parser.parse_args([*common, *flags])


def _band(**changed):
    """`BANDS` with its second changed."""
    return {"bands": [BANDS[0], {**BANDS[1], **changed}, *BANDS[2:]]}


@pytest.mark.parametrize(
    "changed, said",
    [
        ({"what": "seen"}, "states aiter, bands, device, model, name, "),
        ({"version": 2}, "its version is 2, and a run reads 1"),
        ({"name": ""}, "its name is '', no name"),
        ({"device": None}, "its device is None, no name"),
        ({"aiter": 95}, "its aiter is 95, no name"),
        ({"model": ""}, "its model is '', no name"),
        ({"tensor_parallel_size": True}, "its tensor_parallel_size is True, no width"),
        ({"tensor_parallel_size": 0}, "its tensor_parallel_size is 0, no width"),
        ({"bands": []}, "its bands is [], no list of bands"),
        ({"bands": {"0": {}}}, "its bands is {'0': {}}, no list of bands"),
        ({"bands": [BANDS[0], 7]}, "its band 1 is 7; a band is exactly from and to"),
        (_band(**{"from": 11}), "its band 1 is {'from': 11, "),
        (_band(**{"from": 0}), "its band 1 is"),
        (_band(to=10.0), "its band 1 is"),
        (_band(kernel=""), "its band 1 is"),
        (_band(kernel=None), "its band 1 is"),
        (_band(seconds=0), "its band 1 is"),
        (_band(seconds=-0.25), "its band 1 is"),
        (_band(seconds=True), "its band 1 is"),
        (_band(seconds=float("nan")), "its band 1 is"),
        (_band(seconds=float("inf")), "its band 1 is"),
        (_band(note=""), "its band 1 is"),
    ],
)
def test_a_file_that_states_no_table_is_refused_as_the_flag_is_read(
    tmp_path, capsys, changed, said
):
    path = _file(tmp_path, **changed)
    with pytest.raises(SystemExit):
        _parse("--first-calls", path)
    err = capsys.readouterr().err
    assert f"argument --first-calls: {path}: " in err and said in err


@pytest.mark.parametrize(
    "text, said",
    [
        (None, "No such file"),
        ("{", "Expecting property name"),
        ("7", "a table of first calls states "),
    ],
)
def test_a_file_that_is_absent_or_no_json_object_is_refused(
    tmp_path, capsys, text, said
):
    path = tmp_path / "first_calls.json"
    if text is not None:
        path.write_text(text)
    with pytest.raises(SystemExit):
        _parse("--first-calls", str(path))
    err = capsys.readouterr().err
    assert "argument --first-calls: " in err and str(path) in err and said in err


def test_a_table_may_say_how_it_was_made(tmp_path):
    path = _file(tmp_path, provenance={"records": ["a", "b"]})
    assert _parse("--first-calls", path).first_calls == path
    assert first_calls.read(path)["provenance"] == {"records": ["a", "b"]}


def test_the_run_file_holds_the_table_its_name_and_its_file_s_sha256(tmp_path):
    (law := tmp_path / "law.json").write_text(
        json.dumps({"host": {"key": KEY, "laws": LAWS}})
    )
    flags = ["--step-stub", stub(tmp_path), "--host-laws", str(law)]
    plain, path = build(tmp_path, *flags), _file(tmp_path)

    run = build(tmp_path, *flags, "--first-calls", path)

    digest = hashlib.sha256((tmp_path / "first_calls.json").read_bytes()).hexdigest()
    stalls = {PATH: {**ENTRY, "sha256": f"sha256:{digest}"}}
    compass_run._check_host("run.json", run["host"])
    assert run["host"].pop(STALLS) == stalls
    # Nothing else of the run file moves: with no flag it is as it was.
    assert run == plain


def test_only_the_entries_that_price_a_prefill_charge_it(tmp_path):
    decodes = {"key": {**KEY, "device": "another"}, "laws": {"decode": {}}}
    hosts = [{"key": KEY, "laws": LAWS}, dict(decodes)]
    runfile.charge_first_calls(hosts, _file(tmp_path))
    assert list(hosts[0][STALLS]) == [PATH] and hosts[1] == decodes


#: What else host laws state than the table's: by case, what their key states, what
#: its engine config does, and what the refusal says.
ELSEWHERE = {
    "no key": (
        None,
        {},
        "another device and aiter and model and tensor_parallel_size than",
    ),
    "device": (
        {"device": "MI300X gfx942"},
        {},
        "than the host laws beside it: device 'MI355X gfx950', not 'MI300X gfx942'",
    ),
    "aiter": (
        {"software_stack": "rocm 7.2.4 / aiter 183a6ce66 / rccl 2.27.7"},
        {},
        "than the host laws beside it: aiter '95d211284', not '183a6ce66'",
    ),
    "model": ({"model": "sha256:0"}, {}, "another model than"),
    "TP": ({}, {"tensor_parallel_size": 8}, "tensor_parallel_size 1, not 8"),
    "pipeline": ({}, {"pipeline_parallel_size": 2}, "{'pipeline_parallel_size': 2}"),
    "context parallel": (
        {},
        {"prefill_context_parallel_size": 4},
        "{'prefill_context_parallel_size': 4}",
    ),
    "overlap": ({}, {"enable_tbo": True}, "{'enable_tbo': True}"),
    "no graph sets": ({}, {GRAPHS: None}, "their key's graph sets are None"),
    "no eager body": (
        {},
        {GRAPHS: {"architecture": "DeepseekV4ForCausalLM"}},
        "their model's launch provider is DeepseekV4",
    ),
}


@pytest.mark.parametrize("case", ELSEWHERE)
def test_a_table_beside_host_laws_of_something_else_is_refused(tmp_path, case):
    key, engine, said = ELSEWHERE[case]
    if key is not None:
        key = {**KEY, **key, "engine": {**KEY["engine"], **engine}}
    host, path = {"key": key, "laws": LAWS}, _file(tmp_path)
    with pytest.raises(ValueError) as refused:
        runfile.charge_first_calls([host], path)
    named = f"--first-calls {path}: the table of first calls 'planted' "
    assert str(refused.value).startswith(named) and said in str(refused.value)
    assert STALLS not in host
    # A run file that states it all the same, in each process that reads it.
    with pytest.raises(ValueError) as refused:
        compass_run._check_host("run.json", {**host, STALLS: {PATH: ENTRY}})
    named = f"run.json: host's {STALLS}: the table of first calls 'planted' "
    assert str(refused.value).startswith(named) and said in str(refused.value)


def test_the_flag_refuses_host_laws_that_could_not_charge_it_or_would_twice(tmp_path):
    path = _file(tmp_path)
    with pytest.raises(ValueError, match="a run without --host-laws predicts no"):
        build(tmp_path, "--step-stub", stub(tmp_path), "--first-calls", path)
    decodes = {"key": KEY, "laws": {"decode": LAWS["prefill"]}}
    with pytest.raises(ValueError, match="no --host-laws prices a prefill"):
        runfile.charge_first_calls([decodes], path)
    own = {"replay": {"first_s": 0.1, "key": FIRST_LAUNCH_KEY}}
    with pytest.raises(ValueError, match="of their own .stalls on replay."):
        runfile.charge_first_calls([{"key": KEY, "laws": LAWS, STALLS: own}], path)
    # A pipeline's laws are its stages', and no table says which one calls.
    engine = {**KEY["engine"], "pipeline_parallel_size": 2}
    piped = {"key": {**KEY, "engine": engine}, "stages": [{"laws": LAWS}, {}]}
    with pytest.raises(ValueError, match="'pipeline_parallel_size': 2"):
        runfile.charge_first_calls([piped], path)


@pytest.mark.parametrize(
    "stalls, said",
    [
        ({"replay": ENTRY}, "host is "),
        (
            {PATH: ENTRY, "replay": {"first_s": 0.1, "key": FIRST_LAUNCH_KEY}},
            "host is ",
        ),
        ({PATH: {**ENTRY, "sha256": None}}, "states no sha256"),
        ({PATH: {**ENTRY, **_band(seconds=0)}}, "its band 1 is"),
        ({PATH: {**ENTRY, "first_s": 0.1}}, "this one states"),
    ],
)
def test_a_run_file_s_table_is_refused_naming_what_is_wrong(stalls, said):
    compass_run._check_host(
        "run.json", {"key": KEY, "laws": LAWS, STALLS: {PATH: ENTRY}}
    )
    with pytest.raises(ValueError, match=said):
        compass_run._check_host("run.json", {"key": KEY, "laws": LAWS, STALLS: stalls})


def _fitted(tmp_path, **changed) -> tuple:
    """A deployment's runner; the token of host laws fitted on it, which state
    `BUCKETS`; and the file of a table measured there but for `changed`."""
    r = deployment(tmp_path)
    key = {**compass_run.host_key(r.config), **keyed_platform(Kind.HOST_LAWS, PLATFORM)}
    aiter = compass_run.aiter_of(key["software_stack"])
    site = {"device": key["device"], "aiter": aiter, "model": key["model"]}
    host = host_laws(tmp_path, r, BUCKETS).key.token()
    return r, host, _file(tmp_path, **{**site, **changed})


def test_a_run_charges_its_table_and_refuses_it_beside_what_counts_it_twice(
    tmp_path, monkeypatch
):
    r, host, path = _fitted(tmp_path)
    flags = ["--step-stub", stub(tmp_path), "--host-laws", host]
    run = build(tmp_path, *flags, "--first-calls", path)
    own = {PATH: {"first_s": 0.1, "key": FIRST_LAUNCH_KEY}}
    for name in (REPLAY_STALLS, SEED_ENV):
        with monkeypatch.context() as beside:
            beside.setenv(name, str(tmp_path / "absent.json"))
            with pytest.raises(
                ValueError, match=f"a table of first calls beside {name}"
            ):
                install(tmp_path, monkeypatch, run, r)
            # Without the table it runs as it did, a fit's own stalls too.
            install(tmp_path, monkeypatch, build(tmp_path, *flags), r)
            compass_run._check_first_compiles(own)

    def device_s() -> float:
        r.forward(prefill(40))
        return r.compass_host.window[3] - r.compass_host.window[2]

    install(tmp_path, monkeypatch, build(tmp_path, *flags), r)
    plain = device_s()
    install(tmp_path, monkeypatch, run, r)
    charged = [device_s() - plain, device_s() - plain]
    assert charged == pytest.approx([0.1, 0], abs=1e-12)


def test_check_lists_a_table_its_run_would_refuse(tmp_path, monkeypatch, capsys):
    r, host, path = _fitted(tmp_path)
    served(monkeypatch, r.config)

    def lacks(host, path) -> list[str]:
        flags = ["--step-stub", stub(tmp_path), "--host-laws", host]
        checked(tmp_path, *flags, "--first-calls", path)
        out = capsys.readouterr().out
        assert ("measured on another device than" in out) == ("first calls" in out)
        return lacked(out)

    assert lacks(host, path) == []
    assert lacks("ba9876543210", path) == ["host laws ba9876543210: missing"]
    path = _file(tmp_path, **{**json.loads(Path(path).read_text()), "device": "d"})
    assert lacks(host, path) == ["first calls: stale"]


def test_a_bundle_carries_the_table_its_replay_charges(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(node, "_stack", lambda: STACK)
    for name in compass_run.RUN_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    r, host, path = _fitted(tmp_path)
    served(monkeypatch, r.config)
    b, store = tmp_path / "bundle", tmp_path / "store"
    flags = ["--step-stub", stub(tmp_path), "--host-laws", host, "--first-calls", path]
    flags += [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]

    drive_run.main([*flags, "--export", str(b), "--", "--model", str(tmp_path)])

    manifest = json.loads((b / bundle.MANIFEST).read_text())
    words = manifest["run"]
    assert words[words.index("--first-calls") + 1] == "inputs/first_calls.json"
    assert manifest["inputs"]["first_calls.json"] == first_calls.read(path)["sha256"]
    # Its check resolves the copy, the source gone, to the export's configuration.
    Path(path).unlink()
    drive_run.main(replaying(b, "--check"))
