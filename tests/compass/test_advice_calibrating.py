# SPDX-License-Identifier: MIT
"""`compass advice`'s check of a candidate missing a law: its `calibrate.sh`
command publishes into the shared store unless that store holds readings at
the configuration's key, at any ATOM digest, or a law of it at the head's,
each of which a second publish would meet, until a calibration has started:
its command then keeps the store the calibration's inputs name, so a resume
takes the same inputs; and a calibration into OUT's ``cal/<candidate>`` makes
its candidate ``calibrating``, its command the one that resumes it once none
runs, while its status file ends in a step's start or end, and ``missing a
law`` again, its command resuming it, once that file ends in a failure. Once
it ends in the calibration's end, the next calibration goes into
``cal/<candidate>+2``, unless it would take what the ended one took and refit
its law, at the candidate's key at the head's ATOM digest.

Two P/D candidates sharing a prefill side, A and B, each print their side
pair's one `scripts/compass/pair/calibrate.sh` command by the space's
calibration config, fitting both sides, each side's arguments and variables as
its key was resolved and the node's own variables named; a candidate at
another shape over A's side pair names A's calibration, and B's goes into a
store of its own, as A's publishes a law at B's prefill key into the shared
one. A's command runs as printed in `test_pair_calibrate`'s stub tree. A
started one reads its status and keeps the store its inputs name; where no
command serves, A says why and lends nothing, and a prefill side over
context-parallel ranks names the designed calibration, its decode side why
its records need that side. Once one store holds A's two
sides and B's decode, both are searchable on it, unless the prefill side's
host laws hold no relay. Where A's next calibration would take what its ended
one took and refit both its sides' laws, A, and A4 over the same side pair,
print why none serves.

The configuration, its stubbed resolution and starts are `test_advice_check`'s:
the store holds readings of the configuration as the deployment resolves it,
and no law of it.
"""

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_advice_check import (
    NETWORK,
    advise,
    resolved,
    starts,
    stubbed,  # noqa: F401  the fixture
)
from test_advice_results import _calibrated
from test_advice_reuse import stored
from test_artifact_invalidation import STANZA, moved
from test_memory_readings import CONFIG_JSON, READINGS, publish_readings
from test_pair_calibrate import _logged, _setup
from test_run_step_grid import DOCUMENT, PLATFORM

from compass.cost.artifacts import (
    ArtifactStore,
    Axis,
    GateState,
    Key,
    Kind,
    keyed_platform,
    member_name,
)
from compass.cost.records import source_root
from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.engines.atom.drive import lacking, reuse
from compass.engines.atom.run import memory
from compass.engines.atom.run.step_grid import keyed
from compass.pricing.step import step_linear_fit

#: A candidate with no readings at its key in the store, and one with them,
#: whose argument the stubbed resolution reads none of; the first's
#: --max-num-seqs caps its capture ladder below the other's, so their laws'
#: keys differ.
UNREAD, READ = {"args": {"--max-num-seqs": 4}}, {"args": {"--block-size": 16}}


def _env(found: dict, name: str) -> dict:
    """The variables of `name`'s one printed calibrate.sh command."""
    (command,) = found[name]["made_by"]
    words = shlex.split(command.split("\n")[0])
    return dict(w.split("=", 1) for w in words if "=" in w and w[0].isupper())


def _fitted(directory, config, atom=None, platform=PLATFORM, law=check.FITTED) -> None:
    """The law the stub's fit wrote in `directory`, at `law` under it, keyed as
    `compass fit steps` keys it: `config`'s model and engine config, under
    this process's environment, its records at the ATOM digest `atom`, else
    this tree's, on `platform`."""
    law = directory / law
    held = json.loads(law.read_text())
    held["key"] = {
        "model": compass_run._file_digest(config.model, "config.json"),
        "engine_config": json.dumps(keyed(config), sort_keys=True),
        "source_root": source_root(atom or compass_run.atom_digest()),
        "form": "history",
        "fit_src": step_linear_fit.fit_src(held["params"]),
        **keyed_platform(Kind.STEP_LINEAR_LAW, platform),
    }
    law.write_text(json.dumps(held))


def _readings_at_another_digest(store, config) -> None:
    """`config`'s readings at their key in `store`, measured at another ATOM
    source than this tree's."""
    fields = memory.key_fields(config)
    ArtifactStore(store).publish(
        Key.of(
            Kind.MEMORY_READINGS,
            **keyed_platform(Kind.MEMORY_READINGS, PLATFORM),
            **fields,
        ),
        provenance=STANZA,
        topology=memory.topology(config),
        conditions=moved(memory.conditions(fields, **PLATFORM), Axis.ATOM_SRC),
        gates=GateState.of(),
        members={
            member_name(memory.STEM, rank, memory.EXTENSION): json.dumps(
                READINGS[1]
            ).encode()
            for rank in memory.topology(config).ranks()
        },
    )


@pytest.mark.parametrize(
    "readings", ["none", "at another digest", "without the PAGE bound"]
)
def test_a_calibration_publishes_into_the_shared_store_unless_it_holds_its_readings(
    tmp_path, stubbed, readings, monkeypatch  # noqa: F811
):
    store = tmp_path / "store"
    config = resolved(stubbed.config, ["--max-num-seqs", "4"])
    if readings == "at another digest":
        _readings_at_another_digest(store, config)
    if readings == "without the PAGE bound":
        # Readings at the head's digest that a start of the config finds
        # stale, as an fp4 DeepSeek-V4.1 start finds readings with no PAGE bound.
        publish_readings(store, config)
        monkeypatch.setattr(reuse, "stale_page_bound", lambda read, _: "no PAGE")

    found = advise(tmp_path, {"a": READ, "b": UNREAD})

    assert found["a"]["state"] == found["b"]["state"] == "missing a law"
    assert "STORE" not in _env(found, "a")
    published = _env(found, "b").get("STORE")
    assert published == (str(store) if readings == "none" else None)
    reused = json.loads((tmp_path / "out" / "reuse.json").read_text())
    held = reused["candidates"]["b"]["points"]["b-c1"]["readings"]["server"]
    assert (held["verdict"], held["held"]) == ("measure", readings != "none")


def test_a_calibration_command_runs_under_the_candidate_s_own_variables(
    tmp_path, stubbed  # noqa: F811
):
    # A variable no law key states, as MiniMax-M3's ATOM_M3_INDEXER_CP, which
    # moves the engine config the law is keyed by.
    found = advise(tmp_path, {"a": READ, "b": UNREAD | {"env": {"STUB_OWN": "1"}}})

    assert _env(found, "b")["STUB_OWN"] == "1"
    assert "STUB_OWN" not in _env(found, "a")


@pytest.mark.parametrize("started", ["into the shared store", "into its own"])
def test_a_started_calibration_s_command_keeps_the_store_its_inputs_name(
    tmp_path, stubbed, started  # noqa: F811
):
    store = tmp_path / "store"
    before = _env(advise(tmp_path, {"a": READ, "b": UNREAD}), "b")
    # calibrate.sh's inputs, then its memory step's readings in the store it
    # publishes into, then a failed record.
    cal = tmp_path / "out" / "cal" / "b"
    cal.mkdir(parents=True, exist_ok=True)
    given = ["tree c0ffee", "record 1"]
    if started == "into the shared store":
        given.append(f"store {store.resolve()}")
        config = resolved(stubbed.config, ["--max-num-seqs", "4"])
        publish_readings(store, config)
    (cal / "inputs").write_text("".join(f"{line}\n" for line in given))
    taken = ["start memory", "end memory 60 s", "start cal1-c1", "fail cal1-c1 9 s: x"]
    (cal / "status").write_text("".join(f"2026-11-16T07:00:00Z {t}\n" for t in taken))

    found = advise(tmp_path, {"a": READ, "b": UNREAD})

    assert before["STORE"] == str(store)
    assert found["b"]["state"] == "missing a law"
    after = _env(found, "b")
    if started == "into the shared store":
        reused = json.loads((tmp_path / "out" / "reuse.json").read_text())
        held = reused["candidates"]["b"]["points"]["b-c1"]["readings"]["server"]
        assert held["verdict"] == "reuse"
        assert after == before | {"STORE": str(store.resolve())}
    else:
        assert after == {k: v for k, v in before.items() if k != "STORE"}


@pytest.mark.parametrize(
    "last, state, ended",
    [
        ("start cal2-c4", "calibrating", 1),
        ("end cal2-c4 12 s", "calibrating", 2),
        ("fail cal2-c4 12 s: client.sh exit 1; see x", "missing a law", 1),
    ],
)
def test_a_calibration_s_status_makes_it_calibrating_until_it_fails(
    tmp_path, stubbed, capsys, last, state, ended  # noqa: F811
):
    status = tmp_path / "out" / "cal" / "b" / "status"
    status.parent.mkdir(parents=True)
    taken = ["start warm", "end warm 600 s", last]
    status.write_text("".join(f"2026-11-15T07:00:00Z {line}\n" for line in taken))

    found = advise(tmp_path, {"a": READ, "b": UNREAD})

    said = f"{status}, {ended} steps ended, last: 2026-11-15T07:00:00Z {last}"
    assert found["a"]["state"] == "missing a law"
    assert "calibration" not in found["a"]
    assert found["b"]["state"] == state
    assert found["b"]["calibration"] == said
    assert found["b"]["why"][-1] == said
    if state == "calibrating":
        assert found["b"]["made_by"] == []
        (command,) = found["b"]["resumed_by"]
        shown = f"    resumed, once no calibrate.sh runs, by: {command}\n"
    else:
        assert "resumed_by" not in found["b"]
        (command,) = found["b"]["made_by"]
        shown = f"    made by: {command}\n"
    assert f"calibrate.sh {status.parent} " in command
    assert starts(tmp_path) == []
    printed = capsys.readouterr().out
    assert f"  state: {state}\n    calibration: {said}\n{shown}" in printed


#: Two P/D candidates sharing a prefill side, their decode sides keyed apart
#: by a performance variable.
PREFILL = {"args": {"--max-num-seqs": 8}, "env": {"STUB_PREFILL": "1"}}
PAIR = {
    name: {
        "deployment": "1p1d",
        "prefill": PREFILL,
        "decode": {"args": {"--max-num-seqs": 8}, "env": {"GPU_MAX_HW_QUEUES": q}},
    }
    for name, q in (("A", "2"), ("B", "4"))
}
#: The architecture the suite's model's config.json names.
ARCHITECTURE = json.loads(CONFIG_JSON.read_text())["architectures"][0]
#: The variables a side pair's calibrate.sh writes into its inputs, in order.
INPUTS = (
    *("MODEL", "TRACES", "PREFILL_GPU", "DECODE_GPU", "PREFILL_ARGS", "DECODE_ARGS"),
    *("PREFILL_ENV", "DECODE_ENV", "KV_EXTRA", "PREFILL_KV_EXTRA", "DECODE_KV_EXTRA"),
    *("ROUTER_ARGS", "CLIENT_ARGS", "STORE", "STORE_ENTRY"),
)
UNKNOWN = "expected time: unknown, as no earlier calibration's status is read for it"


@pytest.fixture
def sides(tmp_path, monkeypatch, stubbed):  # noqa: F811
    """The store holding no readings, every side under ``AITER_LOG_LEVEL``
    WARNING, as deploy.sh starts it, and none under this process's
    ``GPU_MAX_HW_QUEUES``; the config each side resolves to."""
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    shutil.rmtree(tmp_path / "store" / Kind.MEMORY_READINGS.value)
    return resolved(stubbed.config, ["--max-num-seqs", "8"])


def _calibrate(found: dict, name: str) -> tuple[dict, list]:
    """The variables and the arguments of `name`'s one printed calibrate.sh
    command, one server's or a side pair's."""
    scripts = (str(lacking.CALIBRATE), str(lacking.PAIR_CALIBRATE))
    (command,) = [c for c in found[name]["made_by"] if any(s in c for s in scripts)]
    words = shlex.split(command.split("\n")[0])
    at = next(i for i, word in enumerate(words) if word in scripts)
    return dict(w.split("=", 1) for w in words[:at]), words[at + 1 :]


def _config(tmp_path, architecture: str = ARCHITECTURE) -> str:
    """A side pair's calibration config, dsv41.json calibrating `architecture`,
    at an absolute path; its path."""
    held = json.loads((lacking.PAIR / "dsv41.json").read_text())
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(held | {"architecture": architecture}))
    return str(path)


def _tp(side: dict, size: int) -> dict:
    """`side` at tensor parallel size `size`."""
    return side | {"args": side["args"] | {"--tensor-parallel-size": size}}


@pytest.mark.parametrize("held", [False, True], ids=["into the shared store", "own"])
def test_p_d_candidates_over_one_side_pair_print_its_one_pair_calibration(
    tmp_path, sides, held
):
    """A at 1p1d and A4 at 4p4d, one side pair, and B, sharing A's prefill
    side: A prints its side pair's one calibrate.sh command, each side's
    arguments and variables as its key was resolved, A4 names A's calibration,
    and B prints its own into a store of its own, as A's publishes a law at
    B's prefill key into the shared one, or, where the shared store refuses
    A's prefill readings, A's into its own."""
    store, cal = tmp_path / "store", tmp_path / "out" / "cal"
    if held:
        _readings_at_another_digest(store, sides)
    entry, config = str(tmp_path / "entry.json"), _config(tmp_path)
    each = {"mooncake_store": entry}
    shapes = {"A": PAIR["A"] | each, "A4": PAIR["A"] | each | {"deployment": "4p4d"}}
    shapes["B"] = PAIR["B"] | each

    found = advise(tmp_path, shapes, network=NETWORK, calibration_config=config)

    assert {n: s["state"] for n, s in found.items()} == dict.fromkeys(
        shapes, "missing a law"
    )
    env, words = _calibrate(found, "A")
    assert words == [str(cal / "A"), config]
    stated = {
        "AITER_LOG_LEVEL": "WARNING",
        "TRACES": str(tmp_path / "traces.jsonl"),
        "MODEL": str(tmp_path),
        "PREFILL_GPU": "0",
        "DECODE_GPU": "1",
        "PREFILL_ARGS": "--max-num-seqs 8",
        "DECODE_ARGS": "--max-num-seqs 8",
        "PREFILL_ENV": "STUB_PREFILL=1",
        "DECODE_ENV": "GPU_MAX_HW_QUEUES=2",
        "ROUTER_ARGS": " ".join(check.ROUTER),
        "STORE_ENTRY": entry,
        "STORE": None if held else str(store),
    }
    assert {k: env.get(k) for k in stated} == stated
    (command,) = found["A"]["made_by"]
    assert command.split("\n  ")[1:] == [
        (
            "before it runs, set HARNESS_PYTHON and STORE_RESET and RAILS, which "
            "calibrate.sh requires and this environment does not set"
        ),
        UNKNOWN,
    ]
    # One instance a side alike at every shape: A4's readings are A's.
    into = cal / "A" / "store" if held else store
    assert found["A4"]["made_by"] == [check.BORROWED.format("A", cal / "A", into)]
    env, words = _calibrate(found, "B")
    assert (words, env.get("STORE")) == ([str(cal / "B"), config], None)
    assert (env["PREFILL_ENV"], env["DECODE_ENV"]) == (
        "STUB_PREFILL=1",
        "GPU_MAX_HW_QUEUES=4",
    )


def _stub_tree(tmp_path, monkeypatch) -> dict:
    """`test_pair_calibrate`'s stub tree, its record.sh logging its words and
    failing, the side pair's calibrate.sh printed as its; the environment it
    runs in, less each input the printed command states, with the node's
    variables it names, ``STORE_RESET``, ``RAILS`` and ``HARNESS_PYTHON``."""
    env = _setup(tmp_path)
    pair = tmp_path / "ATOM" / "scripts" / "compass" / "pair"
    (pair / "record.sh").write_text('#!/bin/bash\necho "record $*" >>"$LOG"\nexit 1\n')
    monkeypatch.setattr(lacking, "PAIR_CALIBRATE", pair / "calibrate.sh")
    return {k: v for k, v in env.items() if k in lacking.PAIR_ENV or k not in INPUTS}


def _ran(tmp_path, env: dict, command: str) -> subprocess.CompletedProcess:
    """The printed `command`, its first line run in a shell under `env`."""
    return subprocess.run(
        ["bash", "-c", command.split("\n")[0]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_printed_pair_command_runs_as_printed(tmp_path, sides, monkeypatch):
    """A's printed command, run as printed in the stub tree: calibrate.sh takes
    each input as stated, measures each side's readings on its cards into the
    shared store, designs from each side's arguments, and stops at its first
    record."""
    env, o = _stub_tree(tmp_path, monkeypatch), tmp_path / "out" / "cal" / "A"
    entry, config = str(tmp_path / "entry.json"), _config(tmp_path)
    given = {"A": PAIR["A"] | {"mooncake_store": entry}}
    found = advise(tmp_path, given, network=NETWORK, calibration_config=config)
    (command,) = found["A"]["made_by"]
    printed, _ = _calibrate(found, "A")

    r = _ran(tmp_path, env, command)

    assert r.returncode == 1 and "calibrate: step record_cal failed" in r.stderr
    store = os.path.realpath(tmp_path / "store")
    real = {k: os.path.realpath(printed[k]) for k in ("MODEL", "TRACES", "STORE")}
    inputs = (o / "inputs").read_text().splitlines()
    assert inputs[1].startswith(f"config {config} ")
    assert inputs[2:] == [f"{k}={real.get(k, printed.get(k, ''))}" for k in INPUTS]
    prefill, decode = (printed[f"{s}_ARGS"] for s in ("PREFILL", "DECODE"))
    assert _logged(tmp_path, "compass", "design.py", "record") == [
        f"compass measure memory --gpu 0 --store {store} --out {o}/memory_prefill",
        f"compass measure memory --gpu 1 --store {store} --out {o}/memory_decode",
        f"design.py {o}/design {config} --prefill {prefill} --decode {decode}",
        f"record {o} {config} cal",
    ]
    print(command)


@pytest.mark.parametrize(
    "last, state",
    [
        ("start record_cal", "calibrating"),
        ("fail record_cal 9 s: exit 1; see x", "missing a law"),
    ],
)
def test_a_started_pair_calibration_reads_its_status_and_keeps_its_store(
    tmp_path, sides, last, state
):
    """A's calibration, started into the store its inputs name, makes it
    ``calibrating`` while its status ends in a step's start or end, else
    ``missing a law``; its command, either way, keeps that store, as a resume
    takes the inputs it started with."""
    cal, config, elsewhere = tmp_path / "out" / "cal" / "A", _config(tmp_path), "/e"
    first = advise(
        tmp_path, {"A": PAIR["A"]}, network=NETWORK, calibration_config=config
    )
    cal.mkdir(parents=True)
    (cal / "inputs").write_text(f"tree cafe\nconfig {config} 0  -\nSTORE={elsewhere}\n")
    taken = ["start memory_prefill", "end memory_prefill 60 s", last]
    (cal / "status").write_text("".join(f"2026-12-11T07:00:00Z {t}\n" for t in taken))

    found = advise(
        tmp_path, {"A": PAIR["A"]}, network=NETWORK, calibration_config=config
    )

    assert found["A"]["state"] == state
    by = "resumed_by" if state == "calibrating" else "made_by"
    env, _ = _calibrate({"A": {"made_by": found["A"][by]}}, "A")
    assert env == _calibrate(first, "A")[0] | {"STORE": elsewhere}
    said = f"{cal / 'status'}, 1 steps ended, last: 2026-12-11T07:00:00Z {last}"
    assert found["A"]["calibration"] == said


@pytest.mark.parametrize(
    "given", ["no config", "another architecture", "more cards than a node"]
)
def test_a_p_d_candidate_no_pair_command_serves_gets_why_and_lends_no_side(
    tmp_path, sides, given
):
    """A gets why no command serves; B, sharing A's prefill side, borrows
    nothing of A's, and prints its own command into the shared store, or the
    same why."""
    pair = {name: dict(PAIR[name], prefill=_tp(PREFILL, 4)) for name in PAIR}
    pair["B"]["decode"] = _tp(PAIR["B"]["decode"], 4)
    config = None if given == "no config" else _config(tmp_path)
    model = tmp_path.resolve() / "config.json"
    if given == "no config":
        why = (
            "the space names no calibration_config, the config of a side pair's "
            f"calibration, a name in {lacking.PAIR} or an absolute path"
        )
    elif given == "another architecture":
        config = _config(tmp_path, "OtherForCausalLM")
        why = f"{config} calibrates architecture OtherForCausalLM, and {model} names "
        why += ARCHITECTURE
    else:
        pair["A"]["decode"] = _tp(PAIR["A"]["decode"], 8)
        node = DOCUMENT["device"]["count_per_node"]
        why = (
            "it records both sides on one node, and they take 12 cards, where a "
            f"node holds {node}; a deployment across two nodes is not one command"
        )

    found = advise(tmp_path, pair, network=NETWORK, calibration_config=config)

    assert found["A"]["made_by"] == [f"no calibrate.sh command: {why}"]
    if given != "more cards than a node":
        assert found["B"]["made_by"] == found["A"]["made_by"]
        return
    env, _ = _calibrate(found, "B")
    assert (env["PREFILL_GPU"], env["DECODE_GPU"]) == ("0,1,2,3", "4,5,6,7")
    assert env["STORE"] == str(tmp_path / "store")


def test_a_p_d_candidate_s_prefill_context_parallel_side_names_the_designed_calibration(
    tmp_path, sides
):
    """A's prefill side splits each prefill over two prefill context-parallel
    ranks: its law names the designed calibration, as one server's does, and
    no command fits it; its decode side gets why no command serves, as its
    side pair's command records it with that prefill side and fits both."""
    pcp = {"args": PREFILL["args"] | {"--prefill-context-parallel-size": 2}}
    pair = {"A": PAIR["A"] | {"prefill": PREFILL | pcp}}

    advise(tmp_path, pair, network=NETWORK, calibration_config=_config(tmp_path))

    judged = json.loads((tmp_path / "out" / check.REUSE).read_text())
    designed = (
        "it splits each prefill over 2 prefill context-parallel ranks, whose step "
        f"linear law is left to the designed calibration: {lacking.DESIGNED}"
    )
    together = "it records both sides together and fits both sides' laws from "
    together += f"those records, and the prefill side: {designed}"
    for point in judged["candidates"]["A"]["points"].values():
        assert {side: law["made_by"] for side, law in point["law"].items()} == {
            "prefill": [f"no calibrate.sh command: {designed}"],
            "decode": [f"no calibrate.sh command: {together}"],
        }


@pytest.mark.parametrize("relay", [True, False], ids=["relay", "no relay"])
def test_p_d_candidates_are_searchable_once_one_store_holds_their_pairs_laws(
    tmp_path, sides, relay
):
    """The shared store holds A's two sides and B's decode side, each keyed
    under its side's variables, B's prefill side being A's: both searchable on
    it; with the prefill side's host laws holding no relay, each is missing a
    law, its own side pair's command into its own store, as the shared one
    holds both sides' laws and readings."""
    for env in ({}, {"GPU_MAX_HW_QUEUES": "2"}, {"GPU_MAX_HW_QUEUES": "4"}):
        with check._env(env):
            stored(tmp_path, SimpleNamespace(config=sides), relay=relay)
            publish_readings(tmp_path / "store", sides)

    found = advise(
        tmp_path, PAIR, network=NETWORK, calibration_config=_config(tmp_path)
    )

    reused = json.loads((tmp_path / "out" / "reuse.json").read_text())
    held = {name: c["store"] for name, c in reused["candidates"].items()}
    assert held == {"A": str(tmp_path / "store"), "B": str(tmp_path / "store")}
    if relay:
        assert found["A"]["state"] == found["B"]["state"] == "searchable"
        assert len(starts(tmp_path)) == 2
        return
    prefill = reused["candidates"]["A"]["points"]["A-c1"]["law"]["prefill"]
    assert (prefill["verdict"], prefill["requirement"]) == ("calibrate", 5)
    for name in PAIR:
        assert found[name]["state"] == "missing a law"
        env, words = _calibrate(found, name)
        assert ("STORE" in env, words[0]) == (False, str(tmp_path / "out/cal" / name))


@pytest.mark.parametrize(
    "since", ["the tree moved", "a side's variables changed", "nothing"]
)
def test_an_ended_pair_calibration_s_candidate_calibrates_anew_unless_that_refits_its_laws(
    tmp_path, sides, monkeypatch, since
):
    """A's printed command, run in the stub tree, writes its inputs; it then
    ends, each side's law where fit.sh writes it, keyed as a fit keys it. The
    next search prints why no calibration serves where the next would take
    what A's took and both laws are at their sides' keys at the head's ATOM
    digest, which A4, over the same side pair, names too; else A's next
    command, into ``cal/A+2``."""
    env, o = _stub_tree(tmp_path, monkeypatch), tmp_path / "out" / "cal" / "A"
    config = _config(tmp_path)
    found = advise(
        tmp_path, {"A": PAIR["A"]}, network=NETWORK, calibration_config=config
    )
    assert _ran(tmp_path, env, found["A"]["made_by"][0]).returncode == 1
    with open(o / "status", "a") as status:
        status.write("2026-12-11T09:00:00Z end calibration\n")
    atom = "0" * 64 if since == "the tree moved" else None
    for side, keyed_under in (("prefill", {}), ("decode", {"GPU_MAX_HW_QUEUES": "2"})):
        law = Path(check.PAIR_FITTED.format(side))
        (o / law).parent.mkdir(parents=True)
        (o / law).write_text(json.dumps({"params": {"side": side}}))
        with check._env(keyed_under):
            _fitted(o, sides, atom, law=law)
    pair = {"A": PAIR["A"], "A4": PAIR["A"] | {"deployment": "4p4d"}}
    if since == "a side's variables changed":
        decode = PAIR["A"]["decode"] | {"env": {"GPU_MAX_HW_QUEUES": "3"}}
        pair = {"A": PAIR["A"] | {"decode": decode}}

    found = advise(tmp_path, pair, network=NETWORK, calibration_config=config)

    (command,) = found["A"]["made_by"]
    if since != "nothing":
        assert f" {lacking.PAIR_CALIBRATE} {o.parent / 'A+2'} " in command
        return
    refits = check.REFITS.format(o, os.path.realpath(tmp_path / "store"))
    assert command == refits
    assert found["A4"]["made_by"] == [refits]


@pytest.mark.parametrize(
    "since",
    [
        "the tree moved",
        "its arguments changed",
        "its environment changed",
        "it ran on another device",
        "nothing",
    ],
)
def test_an_ended_calibration_s_candidate_calibrates_anew_unless_that_refits_its_law(
    tmp_path, stubbed, monkeypatch, since  # noqa: F811
):
    """b's printed calibration, run by `calibrate.sh` in `test_calibrate`'s
    stub tree at its commit ``cafe``, ends, its law keyed as a fit keys it. The
    next search prints the next calibration into ``cal/b+2``, where it records,
    its status read for b's state, or why none serves where it would take what
    the ended one took and that law is at b's key at the head's ATOM digest."""
    monkeypatch.setenv("AIPERF_PYTHON", "/real/python")
    # The stub keys its store entries by the variable, as a law's key does.
    monkeypatch.setenv("KEYED", "ATOM_USE_TRITON_MOE")
    cal, b = tmp_path / "out" / "cal", UNREAD
    (first,) = advise(tmp_path, {"b": b})["b"]["made_by"]
    assert _calibrated(tmp_path, first)[0] == 0
    config = resolved(stubbed.config, ["--max-num-seqs", "4"])
    # The readings it published into the shared store, which the stub's entries
    # stand for and no store reader takes.
    publish_readings(tmp_path / "store", config)
    atom = "0" * 64 if since == "the tree moved" else None
    # The law a calibration of b on another card fits, OUT then taken here.
    elsewhere = {"device": "MI300X gfx942"} if since.endswith("device") else {}
    _fitted(cal / "b", config, atom, PLATFORM | elsewhere)
    if since == "the tree moved":
        (tmp_path / "ATOM" / ".compass-commit").write_text("beef\n")
    elif since == "its arguments changed":
        # One the stubbed resolution reads none of: its inputs move, its key not.
        b = {"args": UNREAD["args"] | READ["args"]}
    elif since == "its environment changed":
        b = UNREAD | {"env": {"ATOM_USE_TRITON_MOE": "1"}}

    found = advise(tmp_path, {"b": b})["b"]

    assert (found["state"], "calibration" in found) == ("missing a law", False)
    (command,) = found["made_by"]
    if since == "nothing":
        ended = cal / "b"
        assert command == check.REFITS.format(ended, check.started_store(ended))
        return
    assert f" {lacking.CALIBRATE} {cal / 'b+2'} " in command
    # Its first record fails, and the next search reads cal/b+2's status.
    assert _calibrated(tmp_path, command, CLIENT_FAIL="cal1-c")[0] == 1
    stopped = advise(tmp_path, {"b": b})["b"]
    assert stopped["calibration"].startswith(f"{cal / 'b+2' / 'status'}, ")
    (resumed,) = stopped["made_by"]
    status, log = _calibrated(tmp_path, resumed)
    assert status == 0
    served = [line.split(" --out ")[1] for line in log if line.startswith("record ")]
    assert served[0].startswith(f"{cal / 'b+2' / 'cal1-c'}")
    assert all(s.startswith(f"{cal / 'b+2'}/") for s in served)
