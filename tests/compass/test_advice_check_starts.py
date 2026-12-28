# SPDX-License-Identifier: MIT
"""A budget space's pair starts in `compass advice`'s check: as many at once
as this process's CPUs hold their ranks, each rank one CPU, a start wider
than them alone; the states those of a check on one CPU; and a signal
stopping every running start. A SIGTERM ends the start of a space with no
budget too, and either advice command; neither a second signal nor one at any
moment of its start or stop leaves its server.

The configuration and the start stub are `test_advice_check`'s, the walk of
the model's modules `test_advice_roofline`'s. ATOM's resolution is a
stand-in that reads attention DP and MoE EP, so each 1-GPU layout is its own;
the budget, 2 GPUs on one node, takes 1-GPU layouts alone, each pair 2 ranks.
TP1, DP1 and TEP1 have readings; a rule moves decode TEP1 off its readings
key, so six pairs are searchable, and a rule adds the stub's refusing word to
prefill TEP1, so its two pairs' starts refuse.
"""

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from test_advice_check import (  # noqa: F401  (stubbed is a fixture)
    REFUSED,
    advise,
    resolved,
    starts,
    stubbed,
)
from test_advice_check_layouts import budget_space
from test_advice_reuse import law, law_file
from test_advice_roofline import walked  # noqa: F401  (a fixture)
from test_memory_readings import publish_readings

from compass.cost import node
from compass.engines.atom.advice import check
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import runfile
from compass.tools.advice import size, space

#: The searchable pairs, in the order the check starts them.
PAIRS = ("TP1-TP1", "TP1-DP1", "DP1-TP1", "DP1-DP1", "TEP1-TP1", "TEP1-DP1")
#: The rules: decode TEP1 off its readings key, prefill TEP1's start refused.
RULES = [
    {"when": {"side": "decode", "ep": True}, "args": {"--max-num-seqs": 12}},
    {"when": {"side": "prefill", "ep": True}, "args": {"--fake-eplb": True}},
]


def splits(config, atom_args):
    """`config` at TP1, with the attention DP and MoE EP ATOM's arguments
    state, then changed as `resolved` changes it."""
    given = runfile._engine_args(atom_args)
    split = {
        "tensor_parallel_size": 1,
        "tp_world_size": 1,
        "enable_dp_attention": given.enable_dp_attention,
        "enable_expert_parallel": given.enable_expert_parallel,
    }
    return resolved(SimpleNamespace(**vars(config) | split), atom_args)


@pytest.fixture
def paired(tmp_path, stubbed, walked, monkeypatch):  # noqa: F811
    """`splits` the resolution, TP1's, DP1's and TEP1's readings published;
    the budget space; and the most starts `check._started` ran at once."""
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    monkeypatch.setattr(
        drive_run, "_declared", lambda a, arch: splits(stubbed.config, a)
    )
    for words in ([], ["--enable-dp-attention"], ["--enable-expert-parallel"]):
        config = splits(stubbed.config, ["--tensor-parallel-size", "1", *words])
        publish_readings(tmp_path / "store", config)
    budget_space(tmp_path, budget={"gpus": 2, "nodes": 1}, layouts=RULES)
    held, lock, start = (
        SimpleNamespace(running=0, most=0),
        threading.Lock(),
        check._started,
    )

    def started(command, env, at):
        with lock:
            held.running += 1
            held.most = max(held.most, held.running)
        try:
            return start(command, env, at)
        finally:
            with lock:
                held.running -= 1

    monkeypatch.setattr(check, "_started", started)
    return held


def checked(tmp_path) -> str:
    """Phase two of the budget space into ``out``, as `compass advice` makes
    it: its pairs checked and started; the `check.STATES` it writes."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    expansion = space.expand(tmp_path / "space.json")
    listed, seen = check.layouts(expansion, out)
    searchable = {
        side: {(o["name"], o["mtp"]) for o in laid if o["state"] == "searchable"}
        for side, laid in listed["sides"].items()
    }
    candidates, points = space.pairs(expansion, searchable)
    for candidate in candidates:
        candidate["size_probe"] = str(tmp_path / "probe.json")
    expansion |= {"candidates": candidates, "points": points}
    check.states(expansion, check.check(expansion, out, seen), out)
    return (out / check.STATES).read_text()


def test_pair_starts_run_as_many_at_once_as_the_cpus_hold_with_one_cpu_s_states(
    tmp_path, paired, monkeypatch
):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    one = checked(tmp_path)
    alone, paired.most = paired.most, 0
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)))

    four = checked(tmp_path)

    # 2 ranks a start: wider than 1 CPU, so alone; 4 CPUs hold two.
    assert (alone, paired.most) == (1, 2)
    assert four == one
    found = json.loads(four)
    assert list(found) == list(PAIRS)
    assert {n: s["state"] for n, s in found.items()} == {
        n: "refused" if n.startswith("TEP1") else "searchable" for n in PAIRS
    }
    assert all(REFUSED in found[n]["why"][0] for n in PAIRS[4:])
    assert len(starts(tmp_path)) == 2 * len(PAIRS)


def test_a_signal_during_the_check_stops_every_running_start_and_names_itself(
    tmp_path, paired, monkeypatch
):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)))
    monkeypatch.setenv("STUB_STALL", "1")

    def stop():
        for _ in range(1200):
            if len(starts(tmp_path)) == 2:
                # Past each stub's SIGTERM handler, which marks its stop.
                time.sleep(1)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.05)

    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(SystemExit, match="stopped by signal 15"):
        checked(tmp_path)

    ran = [Path(s["argv"][0]) for s in starts(tmp_path)]
    assert sorted(at.name for at in ran) == sorted(f"{n}-c8" for n in PAIRS[:2])
    assert all((at / "stopped").is_file() for at in ran)
    assert not (tmp_path / "out" / check.STATES).exists()


@pytest.fixture
def earlier():
    """The SIGTERM handler a command finds, which ends nothing."""

    def handler(signum, frame):
        pass

    was = signal.signal(signal.SIGTERM, handler)
    yield handler
    signal.signal(signal.SIGTERM, was)


def test_a_sigterm_during_a_start_with_no_budget_ends_it_and_names_itself(
    tmp_path,
    stubbed,  # noqa: F811
    earlier,
):
    law_file(tmp_path, law(stubbed))
    ended = []

    def stop():
        at = tmp_path / "out" / "starts" / "d-c1"
        for _ in range(1200):
            if at.is_dir():
                mine = psutil.Process().children()
                ended.extend(p for p in mine if str(at) in p.cmdline())
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.05)

    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(SystemExit, match="compass advice: stopped by signal 15"):
        advise(tmp_path, {"d": {"env": {"STUB_STALL": "1"}}})

    (stub,) = ended
    assert not stub.is_running()
    assert len(starts(tmp_path)) == 1
    assert signal.getsignal(signal.SIGTERM) is earlier


def test_a_sigterm_during_the_backtest_ends_it_and_names_itself(
    tmp_path, earlier, monkeypatch
):
    monkeypatch.setattr(
        size, "backtest", lambda *given: os.kill(os.getpid(), signal.SIGTERM) or []
    )
    points = tmp_path / "points.json"
    points.write_text("{}")

    with pytest.raises(SystemExit, match="advice.size: stopped by signal 15"):
        size.main(
            ["--backtest", "roof", "--points", str(points), "--out", str(tmp_path)]
        )

    assert signal.getsignal(signal.SIGTERM) is earlier


@pytest.fixture
def sigint():
    """Sets this process's SIGINT handler, put back after the test: a gate that
    runs pytest in a script's background starts it with SIGINT ignored."""
    was = signal.getsignal(signal.SIGINT)
    yield lambda handler: signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGINT, was)


@pytest.mark.parametrize(
    "first, second",
    [
        (signal.SIGTERM, signal.SIGTERM),
        (signal.SIGINT, signal.SIGINT),
        (signal.SIGINT, signal.SIGTERM),
    ],
)
def test_a_second_signal_does_not_leave_the_start_the_first_ends(
    tmp_path, monkeypatch, capfd, sigint, first, second
):
    sigint(signal.default_int_handler)
    log, end, ignored = tmp_path / "start.log", node.Command.end, []

    def signalled(server):
        os.kill(os.getpid(), second)
        said = ["sed", "-n", "s/^SigIgn:\t//p", "/proc/self/status"]
        ignored.append(int(subprocess.check_output(said), 16))
        end(server)

    monkeypatch.setattr(node.Command, "end", signalled)

    def until():
        if log.read_text():
            os.kill(os.getpid(), first)

    command = ["bash", "-c", "echo $$; exec sleep 600"]
    with (
        pytest.raises((KeyboardInterrupt, SystemExit)) as stopped,
        node.sigterm_raises("advice"),
    ):
        node.launched(command, {}, tmp_path / "start", until)

    group = int(log.read_text())
    if left := node._live(group):
        os.killpg(group, signal.SIGKILL)
    assert not left
    assert stopped.type is (KeyboardInterrupt if first == signal.SIGINT else SystemExit)
    # A process the stop starts does not inherit the ignoring.
    assert not ignored[0] & (1 << signal.SIGTERM - 1 | 1 << signal.SIGINT - 1)
    assert "a second signal is ignored" in capfd.readouterr().err


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("during", ["start", "stop"])
def test_a_signal_during_a_start_or_its_stop_leaves_no_server(
    tmp_path, monkeypatch, sigint, during, sent
):
    """In the start, once the process runs and before `launched` has it; in the
    stop, sent by the server, which does not leave on SIGTERM."""
    sigint(signal.default_int_handler)
    monkeypatch.setattr(node, "START_S", 1)
    log, popen = tmp_path / "start.log", subprocess.Popen

    def up():
        return len(log.read_text().split()) == 3

    def started(*args, **kwargs):
        process = popen(*args, **kwargs)
        while not up():
            time.sleep(0.01)
        if during == "start":
            os.kill(os.getpid(), sent)
        return process

    monkeypatch.setattr(subprocess, "Popen", started)
    masks = r"sed -n 's/^Sig\(Blk\|Ign\):\t//p' /proc/$$/status"
    server = f"trap 'kill -{int(sent)} $PPID' TERM; echo $$; {masks}; while :; do sleep 0.1; done"
    with (
        pytest.raises((KeyboardInterrupt, SystemExit)) as stopped,
        node.sigterm_raises("advice"),
    ):
        node.launched(["bash", "-c", server], {}, tmp_path / "start", up).end()

    group, *masks = log.read_text().split()
    if left := node._live(int(group)):
        os.killpg(int(group), signal.SIGKILL)
    assert not left
    assert stopped.type is (KeyboardInterrupt if sent == signal.SIGINT else SystemExit)
    # The server started with neither signal blocked or ignored.
    both = 1 << signal.SIGTERM - 1 | 1 << signal.SIGINT - 1
    assert not any(int(mask, 16) & both for mask in masks)


def test_a_start_that_cannot_run_holds_no_signal_back(tmp_path):
    with pytest.raises(SystemExit), node.sigterm_raises("advice"):
        with pytest.raises(FileNotFoundError):
            node.launched([tmp_path / "none"], {}, tmp_path / "start", lambda: False)
        os.kill(os.getpid(), signal.SIGTERM)
