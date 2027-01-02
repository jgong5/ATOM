# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated vLLM serve priced by a step law and a host law: how the engine
core adds a step's device and host seconds up, on steps worked by hand, and what
the worker refuses and logs."""

import copy
import io
import json
import logging
import os
import re
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
from test_vllm_abort import answers, write_run
from test_vllm_memory import MODEL, runner  # noqa: F401  (a fixture)
from test_vllm_plugin_ranks import _Rt
from test_vllm_record import HOST, STEP, WIDTHS, start  # noqa: F401  (a fixture)
from test_vllm_runner import MACHINE, _params, init_device  # noqa: F401  (a fixture)
from test_vllm_walk import _new, _so

from compass.core import loop
from compass.cost.artifacts import machine_platform
from compass.cost.resolver import CostRefused
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm import kv, laws, plugin, project
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step import serve_laws
from compass.pricing.step.step_linear import BY_TOKENS, ENGINE_COLUMNS, hull_axes

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/compass/acceptance"
#: An API server's intake: 10 ms and more for a body of 10,000 bytes.
INTAKE = {"fixed_s": 1e-3, "per_byte_s": 1e-6, "idle_s": 3e-3, "bytes": [10, 90000]}


def _vector(key, order=(), **coefficients):
    """The law's vector `key`, of 0 s but for `coefficients` and the products."""
    coefficients = dict.fromkeys(ENGINE_COLUMNS[key], 0.0) | coefficients
    everywhere = [[0.0] * len(hull_axes(coefficients)) + [-1.0]]
    hull = {"equal": {}, "facets": everywhere}
    given = {"coefficients": coefficients | {"products": 1}, "hull": hull, "slot": 1}
    return given | dict(order)


PROMPT = {"order": BY_TOKENS, "at_once": 0}
#: A step of prompts takes 1 s, 10 ms a token, 5 ms of them the products', one with
#: decode rows also 100 ms and 1 ms on each cached token of those; a decode step 0.5 s
#: and 100 ms a row.
DEVICE = {
    "provenance": "by hand",
    "operators": {
        "layers": 1,
        "products_s": [0.005 * rows for rows in range(1, 101)],
        "step_products_s": [0.1, 0.1],
    },
    "prefill": _vector("prefill", PROMPT, step=1.0, tokens=0.005),
    "prefill_ones": _vector(
        "prefill_ones", PROMPT, step=1.0, tokens=0.005, ones_context=1e-3
    ),
    "decode": {"eager": _vector("eager", step=0.4, rows=0.1)},
}
#: Seconds on the step, its tokens and its rows.
SEGMENTS = {
    "prefill": {
        "E": [0.1, 0.001, 0.02],
        "W_launch": [0.2, 0.002, 0.03],
        "W_post": [0.05, 0.0, 0.01],
    },
    "decode": {
        "E": [0.01, 0.0, 0.01],
        "W_launch": [0.6, 0.0, 0.1],
        "W_post": [0.02, 0.0, 0.01],
    },
}
NODE = {"host": "node-a", "cards": [{"bus": "0000:01:00.0"}]}
PREFILL = _so(new=[_new("a", 100)], a=100)
MIXED = _so(new=[_new("b", 50)], cached=[("a", 100)], a=1, b=50)
DECODE = _so(cached=[("a", 101), ("b", 50)], a=1, b=1)
for _step in (PREFILL, MIXED):
    _step.scheduled_new_reqs[0].sampling_params = _params()


class _Core:
    """An engine core whose executor answers each step at its price by `DEVICE`,
    its clock's moves in `moves`, and what `laws.charge` gives each step."""

    def __init__(self, monkeypatch, inline, transfers=None, host=SEGMENTS):
        backend, lens, steps = StepLinearBackend(StepLinearLaw(DEVICE)), {}, []
        self.moves, self.charged = [], []

        def execute_model(so, non_block=False):
            price = backend.price(project.batch_view(so, lens, {}))
            steps.append(NS(seconds=price.seconds, batch=project.scheduled(so)))

        def sample_tokens(grammar_output, non_block=False):
            answer = Future()
            answer.set_result(steps.pop(0))
            return answer

        self.rt, charge = _Rt(), laws.charge
        advance = self.rt.advance_to
        self.rt.advance_to = lambda t: (self.moves.append(t), advance(t))
        monkeypatch.setattr(
            laws, "charge", lambda *a: self.charged.append(charge(*a)) or charge(*a)
        )
        self.executor = NS(execute_model=execute_model, sample_tokens=sample_tokens)
        plugin._charge(self.executor, self.rt, transfers, inline, host)

    def step(self, so, **reads):
        so = NS(**vars(so), total_num_scheduled_tokens=1, kv_connector_metadata=None)
        so.kv_connector_metadata = NS(**reads)
        self.executor.execute_model(so, non_block=True)
        return self.executor.sample_tokens(None, non_block=True)


@pytest.mark.parametrize("inline", [False, True])
def test_a_step_takes_the_device_and_host_seconds_of_its_laws(
    monkeypatch, caplog, inline
):
    caplog.set_level(logging.INFO, "compass")
    core = _Core(monkeypatch, inline)
    first = core.step(PREFILL)
    second = core.step(MIXED)
    first.result()
    second.result()
    core.step(DECODE).result()
    assert core.charged == [
        # At 0 s: E 0.22 s, W_launch 0.43 s, D 2 s, W_post 0.06 s.
        pytest.approx((0.65, 2.22)),
        # E 0.191 s, W_launch 0.362 s, D 1.61 s, W_post 0.07 s, on the device after
        # the first. Launched as the first's launch ends, or, where that held the
        # engine core, E later.
        pytest.approx((1.203 if inline else 1.012, 3.83)),
        # At 3.90 s: E 0.03 s, D 0.7 s, W_post 0.04 s, and a W_launch, 0.8 s, longer
        # than D.
        pytest.approx((4.73, 4.73)),
    ]
    held = [0.65, 1.203] if inline else []
    assert core.moves == pytest.approx([*held, 2.22, 2.28, 3.83, 3.90, 4.73, 4.77])
    # The engine core tells each step's requests and its seconds on the device.
    told = [json.loads(m.partition("batch: ")[2]) for m in caplog.messages]
    assert [t["requests"] for t in told] == [
        [["a", 100, 0]],
        [["a", 1, 100], ["b", 50, 0]],
        [["a", 1, 101], ["b", 1, 50]],
    ]
    assert [t["elapsed_s"] for t in told] == pytest.approx([2.0, 1.61, 0.8])


LOOP = {"W_loop": [0.3, 0.0, 0.05]}


def test_the_engine_cores_loop_is_charged_once_a_step(monkeypatch):
    host = {kind: law | LOOP for kind, law in SEGMENTS.items()}
    host["prefill"]["W_loop"] = [0.4, 0.0, 0.05]
    core = _Core(monkeypatch, True, host=host)
    first = core.step(PREFILL)
    for _ in range(2):
        second = core.step(_so(cached=[("a", 100)], a=1))
        first.result()
        first = second
    # W_loop, 0.45 s and 0.35 s, with W_post, 0.06 s and 0.03 s; the launch behind each
    # takes 0.72 s.
    assert core.moves == pytest.approx([0.65, 1.37, 2.22, 2.73, 3.45, 3.83])


def test_an_output_waits_for_the_launch_that_holds_the_engine_core(monkeypatch):
    core = _Core(monkeypatch, inline=True)
    core.step(PREFILL).result()
    # E 0.02 s, W_launch 0.7 s, D 0.5 s, W_post 0.03 s: the first ends at 3.00 s, and
    # its output is taken as the launch of the second ends, at 3.72 s.
    first, second = (core.step(_so(cached=[("a", 100)], a=1)) for _ in range(2))
    first.result()
    second.result()
    assert core.moves[3:] == pytest.approx([3.00, 3.72, 3.75, 3.78])


@pytest.mark.parametrize(
    "ordered, charged",
    [
        # Its launch, 0.65 s, and 0.3 s of reads, then a launch of 0.7 s.
        (False, (1.65, 2.82)),
        # The reads start as the step before ends, 2.22 s.
        (True, (3.22, 3.22)),
    ],
)
def test_a_step_reads_kv_at_its_launch(monkeypatch, caplog, ordered, charged):
    caplog.set_level(logging.INFO, "compass")
    monkeypatch.setattr(plugin.kv, "reported", lambda output, sent: output)
    reads = NS(read=lambda reads, at: at + reads.seconds, sent=list)
    core = _Core(monkeypatch, False, reads)
    first = core.step(PREFILL, seconds=0.0, order_reads_after_compute_stream=False)
    decode = _so(cached=[("a", 100)], a=1)
    second = core.step(decode, seconds=0.3, order_reads_after_compute_stream=ordered)
    first.result()
    second.result()
    assert core.charged[1] == pytest.approx(charged)
    # The first ends at 2.22 s; vLLM's log times the reads behind it with their step.
    told = json.loads(caplog.messages[1].partition("batch: ")[2])
    assert told["elapsed_s"] == pytest.approx(charged[1] - 2.22)


def test_the_split_reads_both_sides_steps_in_the_order_run(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(SCRIPTS)
    from vllm_laws import cut, real, simulated

    def read(side, lines):
        (tmp_path / "server.log").write_text("".join(f"{line}\n" for line in lines))
        return side(tmp_path)

    def step(pid, seconds, *requests):
        told = json.dumps({"requests": requests, "elapsed_s": seconds})
        return f"(EngineCore pid={pid}) INFO compass step batch: {told}"

    # A prefill server runs a prompt, and the decode server its last token again.
    steps = step(1, 2.0, ["a", 100, 0]), step(2, 0.3, ["a", 1, 99])
    whole = read(simulated, (*steps, step(2, 0.7, ["a", 1, 100])))
    assert whole == [(1, 100, 0, 2.0), (1, 1, 0, 0.3), (0, 0, 1, 0.7)]
    assert cut(whole, [1]) == [whole]
    with pytest.raises(SystemExit, match="do not fit"):
        cut(whole + whole[2:], [1])  # one decode more than the load asks for

    def line(rank, i, prompts, tokens, rows, ms, pid=1):
        return (
            f"(APIServer pid={pid}) INFO Engine {rank:03}: Iteration({i}): {prompts} context "
            f"requests, {tokens} context tokens, {rows} generation requests, {rows} "
            f"generation tokens, iteration elapsed time: {ms} ms, GPU"
        )

    # Rank 1 runs once rank 0 has ended, whose last two steps the log tells behind it, with
    # the request each rank runs after the loads.
    first = line(0, 0, 1, 7, 0, 1), line(0, 1, 1, 16384, 0, 2), line(1, 0, 1, 8, 0, 5)
    late = line(1, 1, 0, 0, 1, 6), line(0, 2, 1, 7, 0, 3), line(0, 3, 0, 0, 2, 4)
    ran = read(real, (*first, *late, line(0, 4, 1, 4, 0, 9), line(1, 2, 1, 4, 0, 9)))
    assert [ms for *_, ms in ran] == [1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3]
    assert ran[-2:] == [(1, 8, 0, 5e-3), (0, 0, 1, 6e-3)]
    with pytest.raises(SystemExit, match="lacks a step"):
        read(real, first[1:])

    # A pair's prefill server tells a request's last two steps once the next has come.
    asked = line(0, 0, 1, 1, 0, 3, 2), line(0, 1, 0, 0, 1, 4, 2)
    late = line(0, 0, 1, 16384, 0, 1), line(0, 1, 1, 7, 0, 2)
    ends = line(0, 2, 1, 1, 0, 6, 2), line(0, 3, 0, 0, 1, 7, 2), line(0, 2, 1, 9, 0, 5)
    ran = read(real, (*asked, *late, *ends, line(0, 4, 1, 1, 0, 9, 2)))
    assert [round(1e3 * s) for *_, s in ran] == [1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize(
    "seconds, code, verdict",
    [
        # The simulated figure, 1.0, is the first serve's.
        ((1.0, 1.11, 1.0), 4, "ungradeable"),
        # It is within 10% of two serves, and 12% from the third.
        ((1.05, 1.06, 1.136), 3, "outside"),
        # TTFT is `ungradeable` and requests/s `outside`, which decides the code.
        ((3.0, 3.5, 3.0), 3, "ungradeable"),
        ((1.0, 1.08, 1.0), 0, "inside the real spread"),
        ((1.05, 1.06, 1.05), 0, "within target"),
        ((1.0,), "grade: takes three", None),
    ],
)
def test_real_serves_of_one_load_are_graded_together(
    monkeypatch, tmp_path, capsys, seconds, code, verdict
):
    monkeypatch.syspath_prepend(SCRIPTS)
    from sglang_laws import grade

    for i, ttft in enumerate((1.0, *seconds)):
        (tmp_path / f"{i}").mkdir()
        told = {"stream": 0, "left": 0, "inputs": 9, "outputs": 2, "streams": 1}
        told |= {"from": 0, "ttft": ttft, "decode": 10}
        (tmp_path / f"{i}/streams.jsonl").write_text(json.dumps(told))
    with pytest.raises(SystemExit) as ended:
        grade(*(str(tmp_path / f"{i}") for i in range(len(seconds) + 1)))
    assert str(ended.value.code).startswith(str(code))
    shown = capsys.readouterr().out
    assert verdict is None or f", {verdict}" in shown.splitlines()[2]


def test_a_step_kind_the_host_laws_do_not_price_ends_the_run():
    with pytest.raises(ValueError, match="host laws price no decode step"):
        plugin._host_seconds({"prefill": SEGMENTS["prefill"]}, DECODE)


def test_the_server_refuses_a_host_entry_beside_the_laws():
    host = {"key": {}, "node": NODE, "laws": SEGMENTS, "other": 1}
    with pytest.raises(ValueError, match="other") as refused:
        plugin._frontend({"engine": "vllm", "host": host})
    assert not re.search("laws|node", str(refused.value))
    host = {"key": {}, "http_intake": INTAKE | {"idle_s": -1}}
    with pytest.raises(ValueError, match="http_intake is .*: state exactly fixed_s"):
        plugin._frontend({"engine": "vllm", "host": host})


def test_a_host_entry_that_states_no_intake_charges_none_and_says_so(caplog):
    assert serve_laws.intake_terms({"host": {"key": {}}}).intake is None
    assert "states no http_intake: the API server is charged 0 s" in caplog.text


def test_of_two_requests_sent_at_once_the_short_one_reaches_the_engine_first(tmp_path):
    pytest.importorskip("vllm")
    write_run("vllm", tmp_path)
    path = tmp_path / "run.json"
    run = json.loads(path.read_text()) | {"host": {"http_intake": INTAKE}}
    path.write_text(json.dumps(run))
    body = {"model": os.environ["COMPASS_TEST_QWEN3_8B"], "max_tokens": 1}
    body |= {"ignore_eos": True, "stream": True}
    sent = [(0, "/v1/completions", body | {"prompt": [9] * n}) for n in (1500, 100)]
    flags = ["--worker-cls", "compass.engines.vllm.runner.Worker"]
    flags += ["--max-model-len", "2048"]
    long, short = answers("vllm", tmp_path, sent, flags)
    assert short[1] < long[1]


# A body has five bytes or more a token ID, and two a token of this text.
@pytest.mark.parametrize(
    "text, least, most", [(list, 5, 9), (lambda ids: " a" * len(ids), 2, 3)]
)
def test_vllms_own_api_server_gives_the_term_a_run_may_state(
    monkeypatch, text, least, most
):
    pytest.importorskip("vllm")
    monkeypatch.syspath_prepend(SCRIPTS)
    from vllm_laws import intake_term

    lengths = [100, 20000, 60000] * 4
    term, told = intake_term(os.environ["COMPASS_TEST_QWEN3_8B"], lengths, [8, 8], text)
    assert term, told
    # Of another form than a run file takes, it is refused.
    serve_laws.tokenizer_alone({"host": json.loads(json.dumps({"http_intake": term}))})
    low, high = term["bytes"]
    assert low < 1000 and 60000 * least < high < 60000 * most
    assert term["fixed_s"] > 0 and term["per_byte_s"] > 0


@pytest.mark.parametrize(
    "run, message",
    [
        ({"host": None}, "states one of step_linear and host.laws"),
        ({"host": {"laws": None}}, "states one of step_linear and host.laws"),
        (
            {"step_linear": None, "step_roofline": True},
            "states one of step_linear and host.laws",
        ),
        ({"step_roofline": True}, "states step_roofline beside step_linear"),
        ({"vllm_image": None}, "states no vllm_image"),
    ],
)
def test_the_worker_refuses_laws_it_would_not_charge(
    init_device, run, message  # noqa: F811 - the fixture
):
    both = {"step_linear": DEVICE, "host": {"laws": SEGMENTS}, "vllm_image": "a"}
    both["step_roofline"] = None
    with pytest.raises(ValueError, match=message):
        init_device(run=both | run)
    # A pair's worker takes its side's laws, and this one is of no side.
    with pytest.raises(ValueError, match="^step_linear: side None"):
        init_device(run=both | {"step_linear": [both["step_linear"]]})
    # The laws' keys state the variables a roofline run is refused for.
    assert init_device(run=both, env={"VLLM_BATCH_INVARIANT": "1"}) == ["gloo"]


@pytest.fixture
def started(start):  # noqa: F811 - the fixture
    """The engine's config, made before `runner` stands in for modules it reads."""
    return start()


@pytest.fixture
def load(started, runner, monkeypatch):  # noqa: F811 - the fixture
    """A worker of `started`'s engine with its model built, on laws of its own key but
    for the host CPU, changed by `change`."""
    monkeypatch.setitem(sys.modules, runner.UNIFIED_ATTENTION, NS())
    monkeypatch.setattr(runner, "initialize_model", lambda vllm_config: MODEL)
    monkeypatch.setattr(runner, "has_compiled_submodule", lambda model: False)
    attention = NS(name="", kind="attention", dims=(1, 1, 128))  # `MODEL` itself
    monkeypatch.setattr(MODEL, "kv_cache_dtype", "auto", raising=False)
    monkeypatch.setattr(runner.walk, "walk", lambda *_: [attention])
    # The stand-in of the vLLM output it derives from has no fields.
    monkeypatch.setattr(runner, "Priced", MagicMock())

    def load(change=lambda run: None):
        worker = runner.Worker()
        worker.vllm_config, worker.rank = started, 0
        worker.model_config = worker.vllm_config.model_config
        worker.model_config.__dict__["hf_text_config"] = NS(hidden_size=8)
        cc = worker.vllm_config.compilation_config
        cc.__dict__["resolve_cudagraph_mode_and_sizes"] = lambda *_, **__: None
        worker.machine = MachineSpec.from_mapping(MACHINE)
        engine = worker.vllm_config, machine_platform(worker.machine), WIDTHS["one"]
        step, host = (laws.key(k, *engine, "sha256:a", MODEL) for k in (STEP, HOST))
        host["host_cpu"] = "another"
        both = {
            "step_linear": DEVICE | {"vllm_key": step, "node": NODE},
            "host": {"key": host, "node": NODE, "laws": SEGMENTS},
        }
        worker.run = copy.deepcopy(
            {"machine": MACHINE, "vllm_image": "sha256:a"} | both
        )
        change(worker.run)
        cache = worker.cache_config = worker.vllm_config.cache_config
        settled, cache.block_size = cache.block_size, 2 * cache.block_size
        cache.__dict__["user_specified_block_size"] = False
        worker.load_model()
        # As vLLM's executor does, by the built model's attention backend.
        cache.block_size, cache.kv_cache_memory_bytes = settled, 1
        worker.determine_available_memory()
        worker.lens, worker.asks = {}, {}
        return worker

    return load


def test_each_side_is_charged_by_its_own_laws_and_refuses_the_others(
    load, started, monkeypatch
):
    def listed(run):
        """Laws of this side, which `load` makes, behind the other side's."""
        for law, name in (("step_linear", "vllm_key"), ("host", "key")):
            theirs = copy.deepcopy(run[law])
            theirs[name]["kv_role"] = other
            run[law] = [theirs, run[law]]
        run["router_s"] = 0.0
        kv.pick_laws(run)
        run["host"]["http_intake"] = INTAKE

    def alone(run):
        run["step_linear"]["vllm_key"]["kv_role"] = other

    register = MagicMock(side_effect=InterruptedError)  # before it changes vLLM
    monkeypatch.setattr(loop, "register", register)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # put back after
    for role, side in kv.ROLES.items():
        other = next(r for r in kv.ROLES if r != role)
        monkeypatch.setenv(kv.SIDE, side)
        started.kv_transfer_config = NS(kv_connector=kv.CONNECTOR, kv_role=role)
        run = load(listed).run
        assert run["step_linear"]["vllm_key"]["kv_role"] == role
        assert run["host"]["key"]["kv_role"] == role
        vllm = patch.dict(sys.modules, vllm=MagicMock())  # absent off its image
        with vllm, pytest.raises(InterruptedError):
            plugin._frontend(run)
        charged = register.call_args.kwargs["intake_terms"]()
        assert charged.intake == (1e-3, 1e-6, 3e-3)
        with pytest.raises(ValueError, match=f"another engine's: kv_role '{other}'"):
            load(alone)


@pytest.mark.parametrize(
    "where, value, message",
    [
        (
            "vllm_image",
            "b",
            "step_linear.vllm_key is another engine's: image 'sha256:a'",
        ),
        ("host.key.async_scheduling", 7, "host.key is another engine's: async_sch"),
        ("host.node", {"host": "node-b"}, "both laws state the one node"),
        ("host.laws.mixed", SEGMENTS["decode"], "host.laws.mixed is"),
        ("host.laws.decode", {"E": [1, 0, 0], "W_launch": [1, 0, 0]}, "decode is"),
        ("host.laws.decode.E", [1.0, 2.0], "host.laws.decode is"),
        ("host.laws.decode.E", [1.0, 0.0, -1.0], "host.laws.decode is"),
        ("host.laws.decode.E", [1.0, 0, 0, 1.0], "decode W_launch may have a fourth"),
        ("host.laws.prefill.W_launch", [1.0, 0, 0, 1.0], "W_launch may have a fourth"),
    ],
)
def test_the_worker_refuses_laws_of_another_start(load, where, value, message):
    def change(run):
        *path, last = where.split(".")
        for name in path:
            run = run[name]
        run[last] = value

    with pytest.raises(ValueError, match=message):
        load(change)


@pytest.mark.parametrize(
    "name, value",
    [
        ("HIP_LAUNCH_BLOCKING", "1"),
        ("AMD_SERIALIZE_KERNEL", "3"),
        ("HSA_ENABLE_SDMA", "0"),
        ("HSA_TOOLS_LIB", "tool.so"),
        ("HIP_FORCE_DEV_KERNARG", None),
        ("DISABLE_DEFERRED_ALLOC", "1"),
        ("REMOTE_ALLOC", "1"),
        ("HIPRTC_COMPILE_OPTIONS_APPEND", "-O1"),
        ("OPENCL_USE_NC_MEMORY_POLICY", "1"),
        ("LOADER_ENABLE_TRAMPOLINE", "1"),
        ("LOADER_OPTIONS_APPEND", "-substitute=0=a.co"),
    ],
)
def test_laws_of_a_start_with_another_hip_variable_are_refused(
    load, monkeypatch, name, value
):
    monkeypatch.setenv("HIP_FORCE_DEV_KERNARG", "1")

    def change(run):  # the laws are of the start without it
        monkeypatch.setenv(name, value) if value else monkeypatch.delenv(name)

    with pytest.raises(ValueError, match=f"vllm_key is another engine's: {name} None"):
        load(change)


def test_the_variable_the_recorders_tool_sets_is_in_no_key(load, monkeypatch):
    load(lambda run: monkeypatch.setenv("HSA_TOOLS_ROCPROFILER_V1_TOOLS", "0"))


def test_a_host_law_prices_the_kinds_its_engine_names_alone():
    host = {"node": NODE, "laws": {"wide": SEGMENTS["decode"]}}
    serve_laws.refuse_unfitted(NODE, host, ("narrow", "wide"))
    with pytest.raises(ValueError, match="wide is .*: state decode and prefill, each"):
        serve_laws.refuse_unfitted(NODE, host, laws.KINDS)


def test_a_decodes_launch_is_priced_by_the_product_its_tokens_take(load):
    launch = [0.6, 0.0, 0.0, 0.25]
    host = {"decode": SEGMENTS["decode"] | {"W_launch": launch}}
    load(lambda run: run["host"]["laws"].update(host))
    told = [laws.seconds(host, "decode", n, n)["W_launch"] for n in (1, 5, 6, 32)]
    assert told == [0.6, 0.6, 0.85, 0.85]
    # A law of three coefficients is on the rows still.
    told = [laws.seconds(SEGMENTS, "decode", n, n)["W_launch"] for n in (5, 6)]
    assert told == pytest.approx([1.1, 1.2])


def test_vllm_gives_a_products_sixth_token_to_torchs_own(monkeypatch):
    pytest.importorskip("vllm")
    import torch
    from vllm.model_executor.layers import utils

    def takes(name):
        return lambda *a, **_: taken.append(name) or torch.empty(tokens, 4096)

    gfx942 = NS(on_gfx1x=bool, on_gfx9=lambda: True, on_gfx11=bool, on_gfx950=bool)
    gfx942.on_rdna4 = gfx942.on_gfx1250 = bool
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", gfx942)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 80)
    monkeypatch.setattr(utils.ops, "wvSplitK", takes("wvSplitK"))
    monkeypatch.setattr(torch.nn.functional, "linear", takes("linear"))
    weight, taken = torch.empty(4096, 1024, dtype=torch.bfloat16), []
    for tokens in range(1, 9):
        x = torch.empty(tokens, 1024, dtype=torch.bfloat16)
        utils.rocm_unquantized_gemm_impl(x, weight)
    assert taken == ["wvSplitK"] * 5 + ["linear"] * 3
    told = ["linear" if laws.path(n) else "wvSplitK" for n in range(1, 9)]
    assert taken == told


def test_a_bound_start_refuses_a_host_law_recorded_unbound(load, started):
    load(lambda run: run["host"]["key"].update(numa_bind_auto=True))
    started.parallel_config.numa_bind = True
    message = "^host.key is another engine's: numa_bind False, this run's True$"
    with pytest.raises(ValueError, match=message):
        load(lambda run: run["host"]["key"].update(numa_bind=False))


@pytest.fixture
def recording(monkeypatch):
    """vLLM's ``serve`` and ``numa_utils`` modules, stand-ins whose `numactl` binds
    no memory, as a recording's API server hooks them."""
    serve = NS(ServeSubcommand=NS(cmd=lambda args: None))
    numa = NS(_resolve_numactl_args=lambda args: args.split()[0])
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli", NS(serve=serve))
    monkeypatch.setitem(sys.modules, "vllm.utils", NS(numa_utils=numa))
    plugin._recording()
    return NS(serve=serve.ServeSubcommand.cmd, resolve=numa._resolve_numactl_args)


@pytest.mark.parametrize(
    "law, asked, message",
    [
        ({}, {"disable_log_stats": True}, "disable_log_stats False, this run's True"),
        ({"disable_log_stats": True}, {}, "disable_log_stats True, this run's False"),
        (
            {"numa_bind_auto": True},
            {"numa_bind": False},
            "numa_bind_auto True, this run's False",
        ),
    ],
)
def test_a_start_asked_for_other_flags_refuses_a_host_law(
    load, recording, law, asked, message
):
    def change(run):
        run["host"]["key"].update(law)
        recording.serve(NS(**{"disable_log_stats": False, "numa_bind": None} | asked))

    with pytest.raises(ValueError, match=f"^host.key is another engine's: {message}$"):
        load(change)


def test_a_start_with_laws_not_by_vllm_serve_is_refused(load, monkeypatch):
    with pytest.raises(ValueError, match=f"^{laws.ASKED} is unset: "):
        load(lambda run: monkeypatch.delenv(laws.ASKED))


def test_a_recording_whose_asked_binding_numactl_rejects_is_refused(recording):
    with pytest.raises(ValueError, match="'--cpunodebind=0 --membind=0'.*'--cpunode"):
        recording.resolve("--cpunodebind=0 --membind=0")
    assert recording.resolve("--membind=0") == "--membind=0"  # which it accepts
    # Its own, which nobody asked for, vLLM may cut.
    assert recording.resolve("--cpunodebind=0 --preferred=0") == "--cpunodebind=0"


def test_the_worker_logs_the_laws_node_once_and_tells_each_steps_batch(
    load, runner, caplog  # noqa: F811 - the fixture
):
    caplog.set_level(logging.INFO, "compass")
    worker = load(lambda run: run["host"]["key"].update(numa_bind_auto=True))
    for so in (PREFILL, MIXED):
        worker.execute_model(NS(**vars(so), total_num_scheduled_tokens=1))
    (node,) = [m for m in caplog.messages if m.startswith("compass ")]
    told = json.loads(node.removeprefix("compass laws predict node and cards: "))
    assert told == NODE | {"numa_bind_auto": True}
    rows = [made.kwargs["batch"] for made in runner.Priced.call_args_list]
    assert rows == [[("a", 100, 0)], [("a", 1, 100), ("b", 50, 0)]]


def test_the_worker_names_the_loop_its_laws_do_not_state_once(load, caplog):
    load(lambda run: [law.update(LOOP) for law in run["host"]["laws"].values()])
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    load()  # as laws fitted from an older record
    (warned,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    told = "host.laws states no W_loop for prefill, decode: charged 0 s"
    assert warned.getMessage() == told


def test_the_worker_logs_a_step_outside_its_laws_range_once(load, caplog):
    def change(run):
        eager = run["step_linear"]["decode"]["eager"]
        axes = [
            list(eager["coefficients"])[i] for i in hull_axes(eager["coefficients"])
        ]
        eager["hull"]["facets"][0][axes.index("rows")] = 1.0  # to one request

    caplog.set_level(logging.INFO, "compass")
    worker = load(change)
    worker.lens = {"a": 101, "b": 50}
    for so in (_so(cached=[("a", 101)], a=1), DECODE):
        worker.execute_model(NS(**vars(so), total_num_scheduled_tokens=1))
    worker.rank, worker.vllm_config.parallel_config.tensor_parallel_size = 1, 2
    worker.execute_model(NS(**vars(DECODE), total_num_scheduled_tokens=1))  # logs none
    (told,) = [m for m in caplog.messages if m.startswith("compass step")]
    assert told == "compass step extrapolated: step-linear-extrapolated"


def test_the_worker_warns_once_past_the_context_of_vllms_paged_kernel(load, caplog):
    def warned(worker, *steps):
        worker.lens = {"a": 1, "b": 131172}
        caplog.clear()
        for so in steps:
            worker.execute_model(NS(**vars(so), total_num_scheduled_tokens=1))
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    at, past = (_so(cached=[("a", n)], a=1) for n in (131071, 131072))
    prompt = _so(cached=[("b", 131072)], b=50)  # no row of it decodes
    mixed = _so(cached=[("a", 100), ("b", 131072)], a=1, b=50)
    worker = load()
    assert warned(worker, at, prompt) == []
    (told,) = warned(worker, past, past, mixed)
    assert "too low, at 600.0 ms" in told and "past 131072 vLLM" in told
    assert len(warned(load(), mixed)) == 1
    roofline = load()
    roofline.backend = NS(price=roofline.backend.price)  # which holds no law
    assert warned(roofline, past) == []
    second = load()  # another rank of the first's TP group
    second.rank, second.vllm_config.parallel_config.tensor_parallel_size = 1, 2
    assert warned(second, past) == []


@pytest.mark.parametrize(
    "law, so, error, message",
    [
        ("decode", DECODE, CostRefused, "no decode vector under eager"),
        ("prefill", PREFILL, CostRefused, "no prefill vector under prefill"),
        ("prefill_ones", MIXED, CostRefused, "no prefill vector under prefill_ones"),
    ],
)
def test_a_step_kind_the_step_law_has_no_vector_for_ends_the_run(
    load, law, so, error, message
):
    def change(run):
        if law == "decode":
            del run["step_linear"]["decode"]["eager"]
        else:
            del run["step_linear"][law]

    worker = load(change)
    worker.lens = {"a": 100, "b": 50}
    with pytest.raises(error, match=message):
        worker.execute_model(NS(**vars(so), total_num_scheduled_tokens=1))


def test_a_refused_step_leaves_no_earlier_steps_output(load):
    worker = load(lambda run: run["step_linear"]["decode"].pop("eager"))
    worker.lens["b"] = 50
    worker.execute_model(NS(**vars(PREFILL), total_num_scheduled_tokens=1))
    assert worker.sample_tokens(None) is not None
    with pytest.raises(CostRefused):
        worker.execute_model(NS(**vars(DECODE), total_num_scheduled_tokens=1))
    assert worker.sample_tokens(None) is None


@pytest.mark.parametrize("seed", ["6910", "7910"])
def test_a_recordings_long_prompts_have_cached_text_before_the_longest_alone(
    monkeypatch, tmp_path, seed
):
    scripts = Path(__file__).parents[3] / "scripts/compass/acceptance"
    monkeypatch.syspath_prepend(scripts)
    import vllm_laws as module

    calls, now = [], MagicMock()
    pool = now.return_value.__enter__.return_value
    pool.submit.side_effect = lambda send, *told: send(*told) and MagicMock(
        **{"done.return_value": False}
    )

    def urlopen(asked):
        body = json.loads(asked.data)
        calls.append((body["max_tokens"], body["prompt"]))
        choice = {"token_ids": [0] * body["max_tokens"]}
        return io.StringIO(json.dumps({"choices": [choice] * len(body["prompt"])}))

    monkeypatch.setattr(module, "ThreadPoolExecutor", now)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    for name in ("CONCURRENCY", "COUNTS", "BESIDE"):
        monkeypatch.setattr(module, name, ())
    module.drive("http://server", "model", seed, str(tmp_path / "log"), "tp1")

    def split(prompt):
        """Its new and its cached tokens."""
        stream = streams.get(tuple(prompt[:9]), [])
        cached = next(
            (i for i, (a, b) in enumerate(zip(prompt, stream)) if a != b),
            min(len(prompt), len(stream)),
        )
        return len(prompt) - cached, cached

    streams = {tuple(s[:9]): s for _, [s] in calls[: len(module.STREAMS)]}
    calls = calls[len(module.STREAMS) :]
    [_, [longest]], *last = calls[2 * module.LONG :]
    assert longest in streams.values() and len(last) == module.LAST
    calls = calls[: 2 * module.LONG]
    assert {len(rows) for _, rows in calls[::2]} == set(range(1, 13))
    behind = 0
    for tokens, prompts in calls[1::2]:
        new = [split(prompt) for prompt in prompts]
        assert tokens == 1 and 2 <= len(new) <= 6
        assert min(new)[0] >= 598 and sum(n for n, _ in new) <= 16000
        assert not any(cached for _, cached in sorted(new)[:-1])
        behind += max(new)[1] > 0
    assert module.LONG / 3 < behind < module.LONG * 2 / 3
    for tokens, [prompt] in last:
        new, cached = split(prompt)
        assert tokens == 1 and 256 <= new <= 3072 and cached >= 25000
    assert max(split(prompt)[0] for _, [prompt] in last) > 2000


@pytest.mark.parametrize("seed", ["6588", "7588"])
def test_a_pairs_recording_ends_on_uncached_prompts(monkeypatch, tmp_path, seed):
    monkeypatch.syspath_prepend(SCRIPTS)
    import vllm_laws as module

    sent, long, log = [], module.LONG, tmp_path / "log"

    def urlopen(asked):
        body = json.loads(asked.data)
        sent.extend((body["max_tokens"], row) for row in body["prompt"])
        choice = {"token_ids": [0] * body["max_tokens"]}
        return io.StringIO(json.dumps({"choices": [choice] * len(body["prompt"])}))

    def drive(layout, calls):
        sent.clear()
        monkeypatch.setattr(module, "LONG", calls)
        module.drive("http://server", "model", seed, str(log), layout)
        return sent.copy()

    # One thread, so that the prompts of a call come in its order.
    monkeypatch.setattr(
        module, "ThreadPoolExecutor", lambda _, pool=module.ThreadPoolExecutor: pool(1)
    )
    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("sglang_laws.worded", lambda model: lambda prompt: [prompt])
    for name, few in (("CONCURRENCY", ()), ("COUNTS", (2, 3)), ("BESIDE", ())):
        monkeypatch.setattr(module, name, few)

    others, before, rows = drive("tp2", 0), drive("pd", 0), drive("pd", long)
    assert before == rows[: len(before)] == others[: len(before)]
    new, cached = rows[len(before) :], {tuple(row[:9]) for _, row in before}
    calls = [json.loads(c) for c in re.findall(r"new prompts (.*)", log.read_text())]
    assert [(1, n) for call in calls for n in call] == [(t, len(r)) for t, r in new]
    assert len(calls) == long and {*map(len, calls)} == {*range(1, 13)}
    assert all(2000 <= sum(c) <= 16000 and min(c) >= 100 for c in calls)
    assert sum(max(c) > 2 * min(c) for c in calls) > long / 2
    assert len({tuple(row[:9]) for _, row in new} - cached) == len(new)


def test_an_encode_timed_on_two_texts_states_a_characters_rate(monkeypatch, tmp_path):
    """Timed on one text, its characters in step with its tokens, it has none of its own."""
    monkeypatch.syspath_prepend(SCRIPTS)
    from vllm_laws import state_term

    (tmp_path / "tokenizer_host.jsonl").touch()
    tok = NS(is_fast=True, name_or_path=None)
    took = {
        f"{n} at {each}": [(n, each * n, 1e-3 + n / 2e6 + each * n / 4e6)] * 2
        for n in (500, 8000, 72000)
        for each in (3, 8)
    }
    path = tmp_path / "host.json"
    state_term(
        path, {}, tok, {"encode": took, "decode": {5: [(5, 2e-3), (9, 1e-3)] * 2}}, {}
    )
    term = json.loads(path.read_text())["tokenizer"]
    rate = {"fixed_s": 1e-3, "tokens_per_s": 2e6, "chars_per_s": 4e6}
    assert term["encode"] == pytest.approx(rate)
    assert set(term["decode"]) == {"fixed_s"}  # no less for more tokens
