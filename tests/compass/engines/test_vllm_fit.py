# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's two laws, fitted from a record the recorder wrote over stand-ins that
take known times: the fit finds them again, and refuses records that no one law
holds for."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_vllm_record import (  # noqa: F401  # its fixtures among them
    GpuWorker,
    recorded,
    recording,
    start,
    step,
)
from test_vllm_walk import _new

from compass.cost.artifacts import Kind
from compass.cost.shape import BatchView, RequestShape
from compass.engines.vllm import fit, laws
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step import serve_fit, serve_record
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    BY_TOKENS,
    ENGINE_COLUMNS,
    Operators,
    engine_counts,
    engine_key,
)

#: Device seconds per unit of each feature, by vector. One serve picks no `slot(k)`: at
#: 1 a decode's is its context again, whose seconds a fit may split between the two.
KNOWN = {
    "prefill": (9e-3, 4e-6, 2e-4, 4e-10, 5e-10, 6e-8, 9e-8, 0, 1),
    "prefill_ones": (1e-2, 5e-6, 1e-4, 5e-10, 4e-10, 7e-8, 8e-8, 0, 3e-8, 1),
    "eager": (5e-3, 6e-4, 1e-8, 5e-9, 0, 1),
}
KNOWN = {key: dict(zip(ENGINE_COLUMNS[key], c)) for key, c in KNOWN.items()}
OPERATORS = {
    "layers": 1,
    "products_s": [2e-7 * rows for rows in range(1, 16385)],
    "step_products_s": [1e-3 + 1e-3 * (rows // 8) for rows in range(1, 17)],
}
#: Host seconds per step, token and row, by kind and segment. A decode's rows are its
#: tokens, so its fit gives the rows nothing, and its launch is on the step and, past
#: five tokens, torch's own product.
HOST = {
    "decode": {
        "E": (3e-3, 2e-5, 0),
        "W_launch": (2e-2, 0, 0, 5e-3),
        "W_post": (1e-3, 0, 0),
        "W_loop": (5e-4, 3e-6, 0),
    },
    "prefill": {
        "E": (4e-3, 1e-7, 3e-5),
        "W_launch": (5e-3, 1e-7, 2e-5),
        "W_post": (1e-3, 0, 0),
        "W_loop": (5e-4, 1e-8, 5e-5),
    },
}


def _device_s(rows):
    """The known price of a step of `rows`, (tokens, context)."""
    view = BatchView(tuple(RequestShape(q, c, decode=q == 1) for q, c in rows))
    counts = engine_counts(view, Operators(OPERATORS), 1, BY_TOKENS)
    known = KNOWN[engine_key(view, BY_TOKENS)]
    return float(np.dot(counts, list(known.values())))


class Serve(list):
    """Steps scheduled after their own `E`, of which `recorded` takes 2 ms."""

    def __iter__(self):
        for so in super().__iter__():
            self.device.now += so.schedule_s - 0.002
            yield so


@pytest.fixture
def serve(monkeypatch, start, request):  # noqa: F811
    """The directory of a record of `n` steps: a prefill, a mixed step, a decode of
    up to 5 rows and one of more, in turn, the turn one further on every four steps, or
    `lone`: decodes of one row but every fifth, of 2 to 5, or `mixed` steps alone. `off`
    is what a step takes over its price, by step."""
    config = start()  # vLLM's own modules load before `recording` stands in for some
    recorder = request.getfixturevalue("recording")

    def execute_model(self, so):
        self.device.run(getattr(so, "device_s", 0.01))
        self.device.now += so.launch_s
        self.device.blocked += 0.003

    monkeypatch.setattr(GpuWorker, "execute_model", execute_model)

    def write(n, lone=False, off=(), ahead=0, mixed=False):
        rng, steps = np.random.default_rng(1), Serve()
        steps.device = recorder.device
        for i in range(n):
            turn = 1 if mixed else (i + i // 4) % 4
            rows = rng.integers(*[(0, 1), (1, 13), (1, 6), (6, 13)][turn])
            contexts = rng.integers(100, 30000, rows).tolist()
            chunks = rng.integers(16, 4096, (rng.integers(1, 4) * (turn < 2), 2))
            chunks, slow = chunks.tolist(), dict(off).get(i, 1)
            if lone:
                rows = 1 if i % 5 else 2 + i // 20 % 4
                chunks, contexts = [], rng.integers(100, 30000, rows).tolist()
            took = [(q, q + h) for q, h in chunks] + [(1, c) for c in contexts]
            new = [_new(f"r{i}_{j}", c, c - q) for j, (q, c) in enumerate(took)]
            so = step({r.req_id: q for r, (q, _) in zip(new, took)}, new=new)
            host = HOST["prefill" if chunks else "decode"]
            x = (1, sum(q for q, _ in took), len(took))
            so.schedule_s = float(np.dot(host["E"], x))
            launch = host["W_launch"]
            on = (*x, x[1] > 5)[: len(launch)]
            so.launch_s = float(np.dot(launch, on)) + 0.003  # 3 ms blocked
            so.take_s = so.loop_s = float(np.dot(host["W_loop"], x)) / 2
            so.device_s = slow * _device_s(took)
            steps.append(so)
        recorded(recorder, config, steps, ahead)
        return recorder.out

    return write


def _operators(record, key=(), cards=({"bus": "0", "core_mhz": 1400.0},)):
    """The argument naming a file of `OPERATORS`, timed at `record`'s start but for
    `key`, on `cards`."""
    head = json.loads((record / "worker-dp0-0.jsonl").read_text().splitlines()[0])
    told = {"key": head["keys"][Kind.STEP_LINEAR_LAW.value] | dict(key)}
    told |= {"node": {"host": "n", "cards": cards}, "operators": OPERATORS}
    (record / "operators.json").write_text(json.dumps(told))
    return ["--operators", str(record / "operators.json")]


def _fit(record, capsys):
    """Both laws of `record`, what the fit prints, and the rows of its tables."""
    fit.main([str(record), "--out", str(record / "laws"), *_operators(record)])
    law = json.loads((record / "laws/step_linear.json").read_text())
    host = json.loads((record / "laws/host.json").read_text())
    printed = capsys.readouterr().out
    rows = [line.split(" | ") for line in printed.splitlines() if " | " in line]
    return law, host, printed, rows


def _prompts(law):
    """How many steps the law's two prompt vectors are fitted on."""
    return sum(law[key]["fit"]["samples"] for key in ("prefill", "prefill_ones"))


def _steps(rows, furthest=False):
    """(why, step, tokens, recorded ms, price in ms) of each step printed as left out,
    or as `furthest` from its vector."""
    named = [(r, r[1].rpartition(", step ")) for r in rows if ", step " in r[1]]
    told = [(r[0], int(at[2]), int(r[2]), *map(float, r[3:])) for r, at in named]
    return [t for t in told if t[0].startswith("  furthest") == furthest]


def test_a_record_gives_back_both_laws_with_their_held_out_errors(serve, capsys):
    record = serve(324)
    law, host, printed, rows = _fit(record, capsys)

    eager = law["decode"]["eager"]["coefficients"]
    eager["context"] += eager["slot"]
    eager["slot"] = 0
    for key, known in KNOWN.items():
        fitted = law["decode"].get(key) or law[key]
        assert fitted["coefficients"] == pytest.approx(known, rel=1e-5, abs=1e-12)
        assert f"\n{key}, " in printed.replace("decode rung eager,", "eager,")
    assert printed.count(" hull, k=1\n") == 3
    why = {"why": f"no two loads of 100 steps price each other: 40 of {record}", "k": 1}
    assert law["slots"]["decode"] == why
    assert (
        f"slot's k, decode vectors: {json.dumps(law['slots']['decode'])}\n" in printed
    )
    mixed = [(3000, 5000), (1000, 3000), *[(1, 14000)] * 6]
    view = BatchView(tuple(RequestShape(q, c, decode=q == 1) for q, c in mixed))
    price = StepLinearBackend(StepLinearLaw(law)).price(view)
    assert price.seconds == pytest.approx(_device_s(mixed), rel=1e-5)
    assert all(t.provenance.validated for t in price.terms)

    assert set(host) == {"key", "node", "laws"}
    for kind, segments in HOST.items():
        for k in laws.SEGMENTS:
            known = pytest.approx(segments[k], rel=1e-5, abs=1e-10)
            assert host["laws"][kind][k] == known
    head = json.loads((record / "worker-dp0-0.jsonl").read_text().splitlines()[0])
    assert law["vllm_key"] == head["keys"][Kind.STEP_LINEAR_LAW.value]
    assert host["key"] == head["keys"][Kind.HOST_LAWS.value]
    processes = {"engine-dp0": head["allowed"], "worker-dp0-0": head["allowed"]}
    node = {"host": "n", "cards": [{"bus": "0"}], "processes": processes}
    assert law["node"] == host["node"] == node
    assert head["settings"].items() <= law["settings"][str(record)].items()
    assert law["host_fit"]["prefill"]["E"]["samples"] == 40

    assert _steps(rows) == []
    errors = {
        r[0]: r[2:] for r in rows if r[0].startswith(("prefill t", "decode r", "host "))
    }
    assert {f"host {k} {s}" for k in HOST for s in laws.SEGMENTS} < set(errors)
    assert any(b.endswith(", beside one-token rows") for b in errors)
    assert {abs(float(e.rstrip("%"))) for r in errors.values() for e in r} == {0.0}
    # A decode ends with its launch, whose 3 blocked ms are in no law, or, for a few
    # under the p10, with kernels that outlast the launch less those.
    checked = {r[0]: (int(r[2]), r[4:]) for r in rows if r[0] in HOST}
    assert checked["decode"][0] == 0 and checked["decode"][1][1:] == ["+3.00"] * 2
    assert checked["prefill"][0] == 0
    assert {abs(float(ms)) for ms in checked["prefill"][1]} == {0.0}


def test_a_fit_gives_back_the_engine_cores_loop_where_the_record_has_it(serve, capsys):
    record = serve(324, ahead=1)
    law, host, _, rows = _fit(record, capsys)
    assert {f"host {kind} W_loop" for kind in HOST} < {r[0] for r in rows}
    # As a record from before the recorder timed the loop.
    file = record / "engine-dp0.jsonl"
    lines = list(map(json.loads, file.read_text().splitlines()))
    lines = [{k: v for k, v in line.items() if k[:2] != "W_"} for line in lines]
    file.write_text("".join(json.dumps(line) + "\n" for line in lines))
    shutil.rmtree(record / "laws")
    older, without, *_ = _fit(record, capsys)
    for kind, known in HOST.items():
        loop = pytest.approx(known["W_loop"], rel=1e-5, abs=1e-10)
        assert host["laws"][kind].pop("W_loop") == loop
        assert law["host_fit"][kind].pop("W_loop")["samples"] > 10
    assert (without["laws"], older["host_fit"]) == (host["laws"], law["host_fit"])


def test_an_engine_names_its_own_kinds_of_step_and_its_keys_field(serve):
    record = serve(324)
    argv = [str(record), "--out", str(record / "laws"), *_operators(record)]
    widths = lambda view: "wide" if len(view.requests) > 5 else "narrow"
    kinds = ("narrow", "wide")
    serve_fit.main(argv, "", fit.FORM, "their_key", kinds, widths, laws.charge)
    law = json.loads((record / "laws/step_linear.json").read_text())
    host = json.loads((record / "laws/host.json").read_text())
    head = json.loads((record / "worker-dp0-0.jsonl").read_text().splitlines()[0])
    assert law["their_key"] == head["keys"][Kind.STEP_LINEAR_LAW.value]
    assert "vllm_key" not in law and set(host["laws"]) == set(kinds)
    samples = [law["host_fit"][kind]["E"]["samples"] for kind in kinds]
    assert sum(samples) == 324 / 4 and 0 not in samples


def test_decodes_of_mostly_one_row_keep_those_of_more(serve, capsys):
    # A few percent off the line, as the rows of a real serve are.
    off = {0: 1.04, 20: 0.96, 40: 0.96, 60: 1.04, 80: 0.96, 100: 1.04, 120: 1.04}
    record = serve(240, lone=True, off=off)
    law, host, printed, _ = _fit(record, capsys)
    eager = law["decode"]["eager"]
    assert (eager["fit"]["samples"], eager["fit"]["dropped"]) == (60, 0)
    known = KNOWN["eager"]["rows"]
    assert eager["coefficients"]["rows"] == pytest.approx(known, rel=0.2)
    assert "eager, 60 steps for 6 coefficients:" in printed
    # A serve of decodes alone states no host law of prefills.
    assert set(host["laws"]) == {"decode"}


def test_a_row_count_with_steps_enough_is_priced_by_its_own_vector(serve, capsys):
    # Of 600 steps, all of two rows take 1.5 times their price.
    off = {i: 1.5 for i in range(0, 600, 5) if i // 20 % 4 == 0}
    law, _, printed, _ = _fit(serve(600, lone=True, off=off), capsys)
    assert law["decode"]["2"]["fit"]["samples"] == 8
    assert "decode rung 2" in printed

    def over(law, *contexts):
        """The price of decodes at `contexts` by `law`, over the known one."""
        rows = tuple(RequestShape(1, c, decode=True) for c in contexts)
        price = StepLinearBackend(StepLinearLaw(law)).price(BatchView(rows))
        return price.seconds / _device_s([(1, c) for c in contexts])

    assert over(law, 9000) == pytest.approx(1, rel=1e-3)
    assert over(law, 4000, 9000) == pytest.approx(1.5, rel=1e-3)
    # No step had 12 rows: the vector on every count prices it, which the slow ones move.
    eager = {**law, "decode": {"eager": law["decode"]["eager"]}}
    assert over(law, *[9000] * 12) == over(eager, *[9000] * 12)
    assert over(eager, 4000, 9000) != pytest.approx(1.5, rel=1e-2)


def test_a_slow_step_late_in_a_serve_is_fitted_and_named(serve, capsys):
    # Step 132 is the first held one with a prefill row in its span.
    law, _, _, rows = _fit(serve(324, off={132: 2}), capsys)
    assert not any(law["warm_steps"]) and "figures" not in law
    assert _prompts(law) == sum(i // 4 % 4 < 2 for i in range(0, 324, 4))
    prefill, (_, at, _, ms, price), eager = _steps(rows, furthest=True)
    others = prefill, eager
    assert at == 132 and ms > 1.5 * price
    assert 132 not in {step for _, step, *_ in others}  # it is of one vector alone


def test_a_step_near_a_queue_stop_is_out_of_the_laws_and_named(serve, capsys):
    record = serve(324)
    file = record / "worker-dp0-0.jsonl"
    head, *lines = map(json.loads, file.read_text().splitlines())
    lines[103]["evicted_s"], lines[112]["evicted_s"] = 0.032, 0.5  # free, held
    lines[103]["blocked_s"] -= 1  # so its launch is 1 s longer
    file.write_text("".join(json.dumps(line) + "\n" for line in [head, *lines]))
    law, host, _, rows = _fit(record, capsys)
    assert law["host_fit"]["prefill"]["W_launch"]["samples"] == 39
    known = pytest.approx(HOST["prefill"]["W_launch"], rel=1e-5, abs=1e-10)
    assert host["laws"]["prefill"]["W_launch"] == known
    (why, at, _, launch, price), (stopped, *step) = _steps(rows)
    assert (why, at) == ("host W_launch, queues stopped 32 ms", 103)
    assert launch == pytest.approx(price + 1000, abs=0.02)
    assert (stopped, step[0]) == ("queues stopped 500 ms", 112)
    assert _prompts(law) == 40


def test_a_kernels_first_use_is_out_of_the_host_law_and_named(serve, capsys):
    record = serve(324)
    file = record / "worker-dp0-0.jsonl"
    head, *lines = map(json.loads, file.read_text().splitlines())
    lines[103]["blocked_s"] -= 0.1  # so its launch is 0.1 s longer, of some 5 ms
    lines[107]["blocked_s"] -= 0.01  # under five times its kind's median
    file.write_text("".join(json.dumps(line) + "\n" for line in [head, *lines]))
    law, *_, rows = _fit(record, capsys)
    assert law["host_fit"]["prefill"]["W_launch"]["samples"] == 40 - 1
    [(why, at, *_)] = _steps(rows)
    assert (why, at) == ("host W_launch, a kernel's first use", 103)


def test_a_free_step_that_met_a_burst_is_out_of_the_host_law_alone(serve, capsys):
    record = serve(324)
    steps = serve_record.read(record)["steps"]
    file = record / "worker-dp0-0.jsonl"
    head, *lines = map(json.loads, file.read_text().splitlines())
    lines[103]["blocked_s"] -= 1  # so its launch is 1 s longer
    file.write_text("".join(json.dumps(line) + "\n" for line in [head, *lines]))
    told = {"load": 3.0, "mhz": 2900.0, "sibling": 0, "node": "node0"}
    # By step: the busy CPUs, the row's end after the step's arrival, and its length.
    rows = [
        (100, 31, 1.2e-3, 5e-4),  # from after the arrival to past the hand-over
        (103, 31, 1.4e-3, 1.87e-2),  # over the whole step, and no other
        (104, 31, -0.1, 1e-3),  # inside it
        (107, 30, 1e-3, 1.01e-2),  # as many as is no burst
        (323, 99, 5e-2, 1e-3),  # once the last step is over
    ]
    rows = [
        {"at": steps[i]["arrived"] + end, "s": s, "busy": n} for i, n, end, s in rows
    ]
    text = "".join(json.dumps(told | row) + "\n" for row in rows)
    (record / "host.jsonl").write_text(text)
    steps = serve_record.read(record)["steps"]
    assert [s["step"] for s in steps if s["burst"]] == [100, 103, 104]
    law, host, printed, rows = _fit(record, capsys)
    assert "free steps left out: 1 met a burst" in printed
    assert 103 not in {step for _, step, *_ in _steps(rows)}
    assert law["host_fit"]["prefill"]["W_launch"]["samples"] == 39
    known = pytest.approx(HOST["prefill"]["W_launch"], rel=1e-5, abs=1e-10)
    assert host["laws"]["prefill"]["W_launch"] == known
    assert _prompts(law) == 41  # every held one
    [state] = law["host_state"].values()
    assert state["burst_share"] == pytest.approx(2 / 3) and state["busy_host"]

    # A second serve, whose engine core's CPU no row reads.
    other = shutil.copytree(record, record.with_name("other"))
    rows = [json.loads(row) for row in text.splitlines()]
    rows = [{k: v for k, v in row.items() if k != "node"} for row in rows]
    (other / "host.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = other / "both"
    fit.main([str(record), str(other), "--out", str(out), *_operators(record)])
    printed = capsys.readouterr().out
    assert "free steps left out: 2 met a burst" in printed and '"unread"' in printed
    both = json.loads((out / "step_linear.json").read_text())
    assert both["host_state"][str(record)] == state
    assert "unread" in both["host_state"][str(other)]


def test_a_vector_with_too_few_steps_prints_each_one(serve, capsys):
    law, _, printed, rows = _fit(serve(60), capsys)
    assert f"unfitted: {json.dumps(law['unfitted'])}\n" in printed
    left = _steps(rows)
    assert [(why, at) for why, at, *_ in left] == [
        (f"{v}, {law['unfitted'][v]}", at)
        for at in range(0, 60, 4)
        if (v := {0: "prefill", 1: "prefill_ones"}.get(at // 4 % 4))
    ]
    assert all(np.isnan(price) for *_, price in left)


@pytest.mark.parametrize(
    "file, change, message",
    [
        ("worker-dp0-0.jsonl", ("sha256:a", "sha256:b"), "keys differ in image,"),
        ("node.json", ('"n"', '"m"'), "nodes differ in host,"),
        ("node.json", ('"bus": "0"', '"bus": "1"'), "nodes differ in cards,"),
        ("engine-dp0.jsonl", ('"mems": "', '"mems": "9'), "nodes differ in processes,"),
    ],
)
def test_records_no_one_law_holds_for_are_refused(serve, file, change, message):
    record = serve(4)
    other = record / "other"
    other.mkdir()
    for name in serve_fit.FILES:
        shutil.copy(record / name, other)
    (other / file).write_text((other / file).read_text().replace(*change))
    with pytest.raises(ValueError, match=message):
        argv = [str(record), str(other), "--out", str(record / "laws")]
        fit.main(argv + _operators(record))
    assert not (record / "laws").exists()


@pytest.mark.parametrize(
    "moved, message",
    [
        ({"key": {"tensor_parallel_size": 2}}, "differ in tensor_parallel_size"),
        ({"cards": [{"bus": "1"}]}, "differ in cards"),
    ],
)
def test_operators_timed_at_another_start_are_refused(serve, moved, message):
    record = serve(4)
    argv = [str(record), "--out", str(record / "laws"), *_operators(record, **moved)]
    with pytest.raises(ValueError, match=message):
        fit.main(argv)


def test_one_of_a_records_cards_times_the_products_of_each_rank(serve):
    record = serve(4)
    _, path = _operators(record)
    told = serve_record.read(record)
    told["node"]["cards"] = [*told["node"]["cards"], {"bus": "1", "core_mhz": 1400.0}]
    form, _ = serve_fit._form(Path(path), {"a": told}, {})
    assert form["operators"] == OPERATORS


def test_each_dp_rank_of_a_serve_is_a_load_the_slots_k_is_held_out_on(serve, capsys):
    record = serve(880, lone=True)
    for file in ("engine-dp0.jsonl", "worker-dp0-0.jsonl"):
        told = (record / file).read_text()
        told = told.replace('"data_parallel_size": 1', '"data_parallel_size": 2')
        for dp in ("dp0", "dp1"):
            (record / file.replace("dp0", dp)).write_text(told)
    law, *_ = _fit(record, capsys)
    assert "held_out_p90" in law["slots"]["decode"]
    assert law["host_fit"]["decode"]["E"]["samples"] == 2 * 880 / 4


def test_serves_of_one_card_state_each_ones_clock():
    def record(mhz):
        node = {"host": "n", "cards": [{"bus": "0", "core_mhz": mhz}]}
        return {"keys": {}, "node": node}

    node = serve_fit._one_node({"a": record(1400.0), "b": record(1800.0)})
    assert node["cards"] == [{"bus": "0", "core_mhz": [1400.0, 1800.0]}]


def test_an_input_that_gives_no_law_is_refused_by_name(serve, capsys):
    record = serve(2)
    empty = shutil.copytree(record, record / "empty")
    (empty / "engine-dp0.jsonl").write_text("")
    out = str(record / "laws")
    for argv, message in (
        ([str(record), "--out", str(record)], "exists; name a new directory"),
        ([str(record / "none"), "--out", out], "holds no node.json, engine-dp0.jsonl"),
        ([str(record), str(record), "--out", out], "a RECORD is named twice"),
        ([str(record), "--out", out], "no free step's E"),
        ([str(empty), "--out", out], "no held step's device_s"),
    ):
        with pytest.raises(SystemExit):
            fit.main(argv + _operators(record))
        assert message in capsys.readouterr().err


def test_a_serve_too_short_for_any_vector_is_refused(serve, capsys):
    record = serve(24)
    with pytest.raises(SystemExit):
        fit.main([str(record), "--out", str(record / "laws"), *_operators(record)])
    assert "no vector of the step law is fitted" in capsys.readouterr().err


def test_a_serve_of_mixed_steps_alone_gives_their_vector(serve, capsys):
    law, *_ = _fit(serve(80, mixed=True), capsys)
    assert law["prefill_ones"]["fit"]["samples"] and not law["decode"]
    assert "prefill" not in law


@pytest.mark.parametrize(
    "told, message",
    [
        ({"E": 1e-3, "W_launch": 0.0}, "step 7: its W_launch is not above 0 s"),
        ({"logprobs": True}, "step 7: a request asked for output logprobs"),
    ],
)
def test_a_step_no_law_can_take_is_refused(told, message):
    step = {"dp": 0, "step": 7, "requests": (), "logprobs": False} | told
    with pytest.raises(ValueError, match=message):
        list(serve_fit._ranks("r", {"steps": [step]}))


def test_the_check_runs_the_recurrence_from_a_held_steps_launch_end_and_arrival():
    coefficients = dict.fromkeys(ENGINE_COLUMNS["eager"], 0) | {
        "step": 5,
        "products": 1,
    }
    everywhere = {"equal": {}, "facets": [[0.0] * 4 + [-1.0]]}
    law = {"provenance": "by hand", "form": "mixed"}
    law["operators"] = OPERATORS | {"step_products_s": [1.0]}
    law["decode"] = {
        "eager": {"coefficients": coefficients, "hull": everywhere, "slot": 1}
    }
    host = {"decode": {"E": (3, 0, 0), "W_launch": (20, 0, 0), "W_post": (1, 0, 0)}}
    host["prefill"] = {}
    requests = (RequestShape(1, 9, decode=True),)

    def check(arrived, read_s=0, evicted_s=0, after=()):
        kinds = ("held", "behind", *after, "free")
        steps = [{"now": i, "read_s": 0, "evicted_s": 0} for i in range(len(kinds))]
        for i, s in enumerate(steps):
            s["kind"] = kinds[i]
            s |= {"dp": 0, "step": i, "requests": requests, "logprobs": False}
        steps[0] |= {"device_s": 6, "launch_end": 20, "arrived": arrived}
        steps[-1] |= {"read_s": read_s, "evicted_s": evicted_s, "elapsed_s": 7}
        ranks = serve_fit._ranks("r", {"steps": steps})
        return serve_fit.elapsed(ranks, law, host, fit._kind, laws.charge)["decode"]

    # Launches end at 20, 40 and 60. A device free at 21 waits for each.
    assert check(arrived=21) == [(7, 20)]
    # One free at 100 runs both behind their launches, back to back.
    assert check(arrived=100) == [(7, 6)]
    # The free step's KV reads, from 40 to 90, come before its launch.
    assert check(arrived=21, read_s=50) == [(7, 70)]
    assert check(arrived=21, read_s=50, after=["after"]) == [(7, 70)]
    assert check(arrived=21, evicted_s=0.01) == [None]
    host["decode"] = {}
    assert check(arrived=21) == [None]


def test_a_held_out_spans_host_errors_are_under_the_law_of_the_others():
    samples = []
    for run, slow in (("a", 1), ("b", 2)):
        for i in range(20):
            rows = i % 7 + 1
            view = BatchView((RequestShape(1, 9, decode=True),) * rows)
            host = {k: slow * (1e-3 + 1e-4 * rows) for k in laws.SEGMENTS}
            told = {"source": "r", "run": run, "requests": []}
            samples.append(Sample(i, 0, view, None, None, host, False, told))
    errors = serve_fit.fit_host(samples, laws.KINDS, fit._kind)[2]
    assert set(errors) == {f"host decode {k}" for k in laws.SEGMENTS}
    for e in errors.values():
        assert e == pytest.approx([1.0] * 20 + [-0.5] * 20)
