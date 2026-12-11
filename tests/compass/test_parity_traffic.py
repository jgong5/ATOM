# SPDX-License-Identifier: MIT
"""The parity workload's request bodies, and how its traffic LP reads a stream."""

import threading
from types import SimpleNamespace

from atom.compass.parity.traffic import WORDS, bodies


def test_long_gives_request_0_alone_that_many_output_tokens():
    assert [b["max_tokens"] for b in bodies("m", 3)] == [16, 32, 48]
    assert [b["max_tokens"] for b in bodies("m", 3, long=10000)] == [10000, 32, 48]


def test_families_share_the_prefix_only_within_a_family():
    shared = " ".join(WORDS[:3])
    prompts = [b["prompt"] for b in bodies("m", 4, prefix_words=3, families=2)]
    assert prompts[0].startswith(f"0 {shared} 0 ")
    assert prompts[2].startswith(f"0 {shared} 2 ")
    assert prompts[1].startswith(f"1 {shared} 1 ")
    assert [b["prompt"] for b in bodies("m", 2, 3)][1].startswith(f"{shared} 1 ")


def test_no_default_prompt_repeats_a_run_of_eight_words():
    """A prompt that repeats itself is continued by copying, and a speculative
    decoder on it accepts every draft."""
    for k, body in enumerate(bodies("m", 64)):
        words = body["prompt"].split()
        runs = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        assert len(set(runs)) == len(runs), f"request {k} repeats itself"


def test_the_traffic_lp_takes_each_clock_message_and_reads_past_an_event_with_no_seq(
    monkeypatch,
):
    """Under ``ATOM_COMPASS_STREAM_CLOCK=done`` a stream's events but its
    ``[DONE]`` carry their arrival and no seq: no clock message to check or
    hold for the run's release."""
    from atom.compass.parity import traffic

    stream = "router->traffic:out"
    lines = [": compass a=1.5 s=-", 'data: {"text": "a"}', ""]
    lines += [": compass a=2.0 s=0", traffic.DONE, ""]
    monkeypatch.setattr(traffic, "post", lambda port, body, headers: iter(lines))
    checked = []
    lp = traffic.Traffic.__new__(traffic.Traffic)
    lp.port, lp.stream, lp.cv, lp.frames, lp.errors = 0, stream, threading.Condition(), {}, []
    lp.rt = SimpleNamespace(check_arrival=lambda *read: checked.append(read))
    lp._read({}, "")
    assert lp.errors == [] and checked == [(stream, 2.0, 0)]
    assert lp.frames == {(stream, 0): traffic.DONE}
