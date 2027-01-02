# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded SGLang serve: the host law's key, and the record a stand-in scheduler
writes under both schedules, on a clock and a device stepped by hand."""

import asyncio
import contextlib
import itertools
import json
import os
import sys
from types import SimpleNamespace as NS

import pytest
from test_sglang_laws import RESOLVED
from test_sglang_memory import SPEC, server_args
from test_sglang_runner import Registry
from test_vllm_record import Device

from compass.core import hooks as clock_hooks
from compass.core import runfile
from compass.cost import node
from compass.cost.artifacts.keys import differ, machine_platform
from compass.cost.records import INTAKE_RECORD
from compass.engines.sglang import laws, plugin, record
from compass.pricing.step import serve_fit, serve_record, step_linear_fit


def resolved(decode="full", prefill="disabled", bs=(1, 2, 4), overlap=True, **moved):
    graphs = NS(decode=NS(bs=[*bs], backend=decode), prefill=NS(backend=prefill))
    asked = {"disable_overlap_schedule": not overlap, "disable_cuda_graph_padding": 0}
    stated = dict.fromkeys(laws.RECORDED) | RESOLVED | record.TIMED | asked
    stated |= {"tp_size": 1} | moved
    return NS(**stated, cuda_graph_config=graphs)


@pytest.mark.parametrize(
    "given, view, moved",
    [
        ({}, {"overlap": False}, "disable_overlap_schedule"),
        ({}, {"decode": "disabled"}, "decode_graph_backend"),
        ({}, {"prefill": "breakable"}, "prefill_graph_backend"),
        ({}, {"tp_size": 2}, "tensor_parallel_size"),
        ({"dp_size": 2}, {}, "data_parallel_size"),
        ({"schedule_policy": "lpm"}, {}, "schedule_policy"),
        ({"lora_target_modules": ["q"]}, {}, "lora_target_modules"),
        ({}, {"dtype": "b"}, "dtype"),
        ({"image": "sha256:b"}, {}, "image"),
        ({"SGLANG_SET_CPU_AFFINITY": "1"}, {}, "cpu_affinity"),
        ({"SGLANG_USE_AITER": "0"}, {}, "environment"),
        ({"AITER_CONFIG_GEMM_BF16": "/tables/mine.csv"}, {}, "environment"),
        # SGLang's own, of the image's rows.
        ({"AITER_CONFIG_GEMM_BF16": "/tmp/sglang_aiter_intree_0/bf16.csv"}, {}, None),
        # What a graph's sizes, a page and a context move is the device's time.
        ({"disable_decode_cuda_graph": True}, {"bs": [8], "page_size": 9}, None),
        ({"max_running_requests": 4}, {"context_length": 9}, None),
    ],
)
def test_the_host_laws_key_moves_with_what_the_host_does(
    monkeypatch, given, view, moved
):
    monkeypatch.delenv("SGLANG_SET_CPU_AFFINITY", raising=False)
    plain = laws.host_key(server_args(), resolved(), NS(), "sha256:a")
    for name in [name for name in given if name.isupper()]:
        monkeypatch.setenv(name, given.pop(name))
    image = given.pop("image", "sha256:a")
    key = laws.host_key(server_args(**given), resolved(**view), NS(), image)
    assert list(differ(plain, key)) == ([moved] if moved else [])


def test_both_keys_state_what_sizes_rccl_where_ranks_connect(monkeypatch):
    for tp, moved in (1, ["PYTORCH_ALLOC_CONF"]), (
        2,
        ["NCCL_BUFFSIZE", "PYTORCH_ALLOC_CONF", "TORCH_NCCL_NAN_CHECK"],
    ):
        start = server_args(tp_size=tp), resolved(tp_size=tp), NS(), "sha256:a"
        for key in laws.key, laws.host_key:
            plain = key(*start)
            with monkeypatch.context() as patch:
                patch.setenv("NCCL_BUFFSIZE", "8")
                patch.setenv("PYTORCH_ALLOC_CONF", "a:1")
                patch.setenv("TORCH_NCCL_NAN_CHECK", "1")
                patch.setenv("NCCL_GRAPH_REGISTER", "0")  # as SGLang itself does
                assert sorted(differ(plain, key(*start))) == moved


class Event:
    def __init__(self, device, takes=0):
        self.device, self.takes = device, takes

    def record(self):
        if self.device.free > self.device.now:
            self.device.free += self.takes
        self.at = max(self.device.now, self.device.free)

    def query(self):
        return self.at <= self.device.now

    def synchronize(self):
        self.device.now = max(self.device.now, self.at)

    def elapsed_time(self, end):
        return (end.at - self.at) * 1e3


def step(*contexts, prompt=0, evicted_ms=0):
    """A decode of rows of `contexts`, or a prompt step of `prompt` tokens."""
    batch = NS(forward_mode=NS(is_decode=lambda: not prompt), return_logprob=False)
    batch.seq_lens_cpu, batch.decoding_reqs, batch.reqs = contexts, None, ["r"]
    batch.prefix_lens, batch.extend_lens = [3], [prompt]
    batch.graph = not prompt and len(contexts) <= 4
    batch.evicted_ms = evicted_ms
    return batch


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """The record of a scheduler that runs a batch a pass, or none: its intake takes
    2 ms and what follows it 1, a launch 5 ms, 2 of them blocked, or 1 of a graph,
    0.25 of it before the replay, 0.1 of it blocked, and 0.25 in it, after 1 of the
    metadata, the copy's 1, and what follows the read 3. An event of the recorder's
    takes 0.2, and on a busy device `event_ms`. SGLang's own work on it ahead of a
    step's start takes `between`, by the step's rows."""
    evicted = tmp_path / "kfd/proc/7/stats_1/evicted_ms"
    evicted.parent.mkdir(parents=True)
    evicted.write_text("0\n")
    monkeypatch.setattr(node, "KFD", tmp_path / "kfd")
    monkeypatch.setattr(node, "kfd_pid", lambda: "7")
    device = Device(evicted)

    def event(enable_timing):
        tick(0.2)
        return Event(device, device.event_s)

    device.event, device.event_s = event, 0
    streams = NS(current_stream=lambda: 0, stream=contextlib.nullcontext)
    faked, joined = device.torch(), []
    faked.distributed = NS(all_reduce=lambda one, group: joined.append(group))
    monkeypatch.setattr(serve_record, "torch", faked)
    monkeypatch.setattr(record, "torch", NS(cuda=streams))
    monkeypatch.setattr(record, "time", NS(monotonic=lambda: device.now))
    monkeypatch.setattr(node, "loaded", lambda: lambda: (int(device.blocked * 1e9), 0))
    capture = NS(get_batch_sizes_to_capture=lambda runner: ([1, 2, 4], []))
    srt, told = "sglang.srt.", {"out": str(tmp_path), "image": "a", "hold": True}
    path = srt + "model_executor.runner.base_cuda_graph_runner"
    monkeypatch.setitem(sys.modules, path, capture)
    monkeypatch.setitem(sys.modules, srt + "environ", NS(envs=NS()))
    told["platform"] = machine_platform(SPEC)

    def tick(ms):
        device.now += ms / 1e3

    def run(
        batches,
        overlap=True,
        hold=True,
        tp=0,
        dp=None,
        event_ms=0,
        between=(0,) * 6,
        **moved,
    ):
        device.event_s = event_ms / 1e3
        ranks = NS(tp_rank=tp, dp_rank=dp, tp_size=moved.get("tp_size", 1))
        ranks.tp_group = NS(device_group="tp" if ranks.tp_size > 1 else None)
        context = NS(get_parallel=lambda: ranks)
        monkeypatch.setitem(sys.modules, srt + "runtime_context", context)
        view = NS(resolved_view=lambda args: resolved(overlap=overlap, **moved))
        monkeypatch.setitem(sys.modules, srt + "arg_groups.overrides", view)
        monkeypatch.setenv(plugin.RECORD_ENV, json.dumps(told | {"hold": hold}))
        hooks = record.Recorder().hooks()
        ingest, run_batch, forward, prepared, replay = hooks.values()

        def launch(worker, batch):
            if batch.graph:
                tick(0.25)
                device.blocked += 0.0001
                replay(lambda backend: tick(0.25), None)
            else:
                prepared(lambda backend: tick(1), None)
            device.run(0.020, batch.evicted_ms)
            tick(0.5 if batch.graph else 5)
            device.blocked += 0 if batch.graph else 0.002

        def launch_and_copy(scheduler, batch):
            device.run(between[len(batch.seq_lens_cpu)] / 1e3)
            forward(launch, None, batch)
            tick(1)
            done = None
            if overlap:
                (done := Event(device)).record()
            return NS(
                copy_done=done, can_run_cuda_graph=batch.graph, delay_sample_func=None
            )

        widths = {"tp_size": ranks.tp_size, "dp_size": 1 if dp is None else 2}
        scheduler, last = NS(server_args=server_args(**widths)), None
        scheduler.model_worker = NS(model_runner=None)
        for batch in batches:
            ingest(lambda scheduler: tick(2), scheduler)
            tick(1)
            result = run_batch(launch_and_copy, scheduler, batch) if batch else None
            read, last = (last, result) if overlap else (result, None)
            if read:
                read.copy_done.synchronize()
                tick(3)
        ingest(lambda scheduler: None, scheduler)
        ended = {"host": "n", "cards": [], "serve": ["m"]}
        (tmp_path / "node.json").write_text(json.dumps(ended))
        return serve_record.read(tmp_path)

    run.joined = joined
    return run


def ms(steps, name):
    return {s["step"]: round(1e3 * s[name], 3) for s in steps if name in s}


#: Rows 5 and up of a decode are past the graphs.
LOAD = [step(prompt=6), step(9, 9, 9), step(8), step(*[7] * 5), step(5, 5), None, None]
LOAD += [None, step(6), step(6), step(6, evicted_ms=40), step(6), step(prompt=2), None]


@pytest.mark.parametrize("overlap", [True, False])
def test_a_recorded_serve_reads_back_pass_by_pass(serve, tmp_path, overlap):
    recorded = serve(LOAD, overlap)
    files = [tmp_path / f"{name}.jsonl" for name in recorded["node"]["processes"]]
    heads = [json.loads(file.read_text().splitlines()[0]) for file in files]
    assert [head["pid"] for head in heads] == [os.getpid()] * 2
    steps = recorded["steps"]
    # The second of the two idle passes comes too soon after the first to be kept.
    sizes = {s["step"]: s["graph_rows"] for s in steps if "graph_rows" in s}
    assert sizes == {
        0: None,
        1: 4,
        2: 1,
        3: None,
        4: 2,
        6: 1,
        7: 1,
        8: 1,
        9: 1,
        10: None,
    }
    kinds = "held behind after free free idle free free free free held idle".split()
    assert [s["kind"] for s in steps] == kinds
    # Of the replays, 6 was launched on an idle device, 7 and 8 ran as KFD stopped it.
    # The normal schedule launches each on an idle device.
    held = {0: 20, 1: 20, 2: 20, 4: 20, 9: 20, 10: 20} if overlap else {0: 20, 10: 20}
    assert ms(steps, "device_s") == held
    free = [n for n, kind in enumerate(kinds) if kind == "free"]
    assert ms(steps, "E") == dict.fromkeys([*free, 5, 11], 3)
    assert ms(steps, "W_launch") == dict.fromkeys(free, 1.9) | {3: 5}
    assert ms(steps, "W_post") == dict.fromkeys(free, 3)
    idle = {6: 0.15} if overlap else dict.fromkeys(free, 0.15) | {3: 1}
    assert ms(steps, "W_graph") == idle
    if not overlap:  # with the recorder's time and 0.1 ms blocked, the whole pass
        for s, after in itertools.pairwise(steps[6:10]):
            whole = s["E"] + s["W_launch"] + s["arrived"] - s["launch_end"]
            whole += s["read_s"] + 0.0001
            assert whole + s["W_post"] == pytest.approx(after["now"] - s["now"])
    stated = laws.host_key(server_args(), resolved(overlap=overlap), NS(), "a")
    assert stated.items() <= recorded["keys"]["host_laws"].items()
    assert recorded["keys"]["step_linear_law"]["ptl"]
    lines = record.report(steps)
    timed = 4 if overlap else 0
    assert lines[0].startswith(
        f"graph_decode: 7 steps, 5 with host seconds, {timed} with device seconds, "
        f"{7 - timed} dropped, exposed or stopped by KFD, 0 launches"
    )
    assert lines[3] == "idle: 2 steps, 2 with host seconds, 0 with device seconds"


def test_a_decodes_device_seconds_hold_the_gap_before_it_less_the_recorders_part(serve):
    eager, graph, prompt = step(*[7] * 5), step(9, 9, 9), step(prompt=6)
    late = step(9)  # by a gap that moves the mean of its kind and not the median
    load = [prompt, graph, graph, *[eager] * 5, prompt, graph, late, None, graph, None]
    between = (0.05, 0.3, 0, 0.02, 0, 0.05)
    steps = serve(load, event_ms=0.005, between=between)["steps"]
    # A prompt step has its own events' time alone, as before.
    timed = {0: 20.005, 1: 20.02, 2: 20.02, 4: 20.05, 8: 20.005, 9: 20.02, 10: 20.02}
    assert ms(steps, "device_s") == timed
    # The steps that waited: not 12, on an idle card, nor the two a long kernel held.
    gaps = dict.fromkeys((3, 5, 6, 7), 0.055) | dict.fromkeys((1, 2, 9), 0.025)
    assert ms(steps, "gap_s") == gaps | {10: 0.305}
    # So a queued step's result is `device_s` and the recorder's 0.01 ms after the last's.
    assert 1e3 * (steps[2]["arrived"] - steps[1]["arrived"]) == pytest.approx(20.03)


def test_a_serve_with_stamps_alone_holds_no_step(serve):
    recorded = serve(LOAD, hold=False)
    assert recorded["settings"]["hold_s"] is None
    kinds = [s["kind"] for s in recorded["steps"]]
    assert set(kinds) == {"free", "idle"}
    assert "device_s" not in recorded["steps"][0]


def test_each_rank_writes_its_own_file_and_the_first_the_passes(serve, tmp_path):
    with pytest.raises(ValueError, match="holds 1 of DP rank 0's 2 TP ranks' files"):
        serve(LOAD, hold=False, tp_size=2)
    assert set(serve.joined) == {"tp"}  # their long kernels end together
    steps = serve(LOAD, hold=False, tp=1, tp_size=2)["steps"]
    assert [s["kind"] for s in steps].count("idle") == 2
    worker, engine = tmp_path / "worker-dp0-1.jsonl", tmp_path / "engine-dp0.jsonl"
    rows = [json.loads(line) for line in worker.read_text().splitlines()[1:]]
    assert [r["tokens"] for r in rows] == [
        sum(r.query_tokens for r in s["requests"]) for s in steps if s["requests"]
    ]
    assert "idle" not in {r["kind"] for r in rows}
    assert len(engine.read_text().splitlines()) == 1 + len(steps)
    rows = worker.read_text().splitlines(keepends=True)
    worker.write_text("".join(rows[:-1]))  # as a stop may leave it
    assert serve_record.read(tmp_path)["steps"]
    worker.write_text("".join(rows[:-2]))
    with pytest.raises(ValueError, match="launched lines: one ends early"):
        serve_record.read(tmp_path)
    ran = [step(6, 6), *LOAD[1:]]  # another batch than the first rank's
    with pytest.raises(ValueError, match="files are of different steps"):
        serve(ran, hold=False, tp=1, tp_size=2)


def test_each_dp_rank_writes_its_own_files(serve, tmp_path):
    with pytest.raises(ValueError, match="holds 1 DP ranks' files, not every one's"):
        serve(LOAD, dp=0)
    steps = serve(LOAD[:3], dp=1)["steps"]
    assert {s["dp"] for s in steps} == {0, 1}
    assert {p.name for p in tmp_path.glob("*-dp1*")} == {
        "engine-dp1.jsonl",
        "worker-dp1-0.jsonl",
    }


def test_a_start_or_a_pass_the_recorder_does_not_time_is_refused(serve):
    with pytest.raises(ValueError, match="the recorder times a start of .* not"):
        serve(LOAD, pp_size=2)
    other = step(8)
    other.graph = False  # as SGLang does with a batch a graph does not fit
    with pytest.raises(ValueError, match="SGLang replayed a graph, or did not"):
        serve([other])
    recorder = record.Recorder()
    recorder.taken = other
    with pytest.raises(ValueError, match="read a result before the pass's launch"):
        recorder.forward(None, None, other)


def test_a_recording_start_hooks_the_loop_and_refuses_a_hook_dropped(monkeypatch):
    names = [*record.Recorder().hooks(), *record.Intake().hooks()]
    registry = Registry(names[:1])
    modules = NS(HookRegistry=registry, HookType=NS(AROUND="around"))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", modules)
    monkeypatch.setattr(clock_hooks, "install", lambda modules: None)
    monkeypatch.delenv(runfile.ENV, raising=False)
    monkeypatch.setenv(plugin.RECORD_ENV, "{}")
    plugin.general()
    assert [name for name, _, _ in registry.registered] == names
    with pytest.raises(SystemExit, match="ingest_requests"):
        registry.apply_hooks()


@pytest.fixture
def api_server(monkeypatch, tmp_path):
    """An API server under the recorder's hooks: a request takes its loop 100 us of CPU
    before its app call, 300 to its body, 1 a byte to parse and 400 to send, and a text
    prompt 5000 to encode. It sends once, unless told otherwise. A pool job takes 50 of
    its own thread's, and the loop gets to the next request while it runs. The body is
    read once, as a form's is, or in chunks of the sizes given. A request over gRPC is
    given in place of its route."""
    now = {"loop": 0, "pool": 0, "host": 10**9}
    on = ["loop"]
    clocks = NS(monotonic_ns=lambda: now["host"], thread_time_ns=lambda: now[on[0]])
    monkeypatch.setattr(serve_record, "time", clocks)
    thread = NS(get_ident=lambda: int(on[0] == "pool"))
    monkeypatch.setattr(serve_record, "threading", thread)
    monkeypatch.setenv(plugin.RECORD_ENV, json.dumps({"out": str(tmp_path)}))
    hooks = {path.rpartition(".")[2]: h for path, h in record.Intake().hooks().items()}
    app, handle, chat, send, encode, output = map(
        hooks.get,
        (
            "__call__",
            "handle_request",
            "_convert_to_internal_request",
            "_send_one_request",
            "_tokenize_texts",
            "_handle_batch_output",
        ),
    )

    def tick(us):
        now[on[0]] += us * 1000
        now["host"] += us * 1000

    async def work(us):
        tick(us)

    async def serve(size, text=False, route="/v1/completions", behind=False, sends=1):
        async def handler(serving, request, raw):
            on[0] = "pool"
            chat(lambda: tick(50))
            on[0] = "loop"
            await asyncio.sleep(0)
            if behind:
                await output(work, 70)
            if text:
                await encode(work, 5000)
            if sends == "late":
                return asyncio.create_task(send(work, 400))
            for _ in range(sends):
                await send(work, 400)

        if not isinstance(route, str):
            return await handle(handler, None, None, route)
        chunks = [size] if isinstance(size, int) else [*size]
        size = sum(chunks)

        async def receive():
            tick(200)
            return {"type": "http.request", "body": b"x" * chunks.pop(0)}

        async def endpoint(scope, receive, send_):
            tick(100)
            while chunks:
                await receive()
            tick(size)
            if route == "/v1/completions":
                return await handle(handler, None, None, NS(scope=scope))
            if route == "/v1/messages":
                chat(lambda: tick(50))
            await send(work, 400)

        tick(100)
        await app(lambda _, *given: endpoint(*given), None, {}, receive, None)

    async def load(bursts):
        for burst in bursts:
            tick(1000)
            await asyncio.gather(*(serve(*request) for request in burst))
            await output(work, 70)

    def run(*bursts):
        asyncio.run(load(bursts))
        return tmp_path / INTAKE_RECORD

    return run


LONE = [[(size,)] for size in (100, 200, 400, 800) for _ in range(5)]


def test_the_api_servers_stamps_give_the_seconds_of_each_requests_intake(api_server):
    # Text prompts are in them, less their encodes, which the tokenizer term prices. No
    # other route's request is, nor an output between two requests or amid one.
    other = [[(300, True)], [(300, False, "/generate")], [(300, True)] * 3]
    other.append([(300, False, "/v1/completions", True)])
    stamps = api_server(*LONE, *other, *LONE, [(300,)] * 8, [(300,)] * 32)
    term, report = step_linear_fit.fit_intake([stamps], busy=[None])
    want = {"fixed_s": 8e-4, "per_byte_s": 1e-6, "idle_s": 7e-4}
    assert {k: term[k] for k in want} == pytest.approx(want)
    assert term["bytes"] == [100, 800] and report["samples"] == 41
    assert (report["busy"]["periods"], report["busy"]["requests"]) == (3, 43)


SILENT, THRICE, LATE = [
    (300, False, "/v1/completions", False, sends) for sends in (0, 3, "late")
]


@pytest.mark.parametrize("request_", [(300,), SILENT, THRICE, LATE])
def test_a_requests_body_is_stamped_with_one_send(api_server, request_):
    kinds = [line.split()[2] for line in api_server([request_]).open()]
    assert [kinds.count(kind) for kind in ("app", "body", "send")] == [1, 1, 1]


@pytest.mark.parametrize("route", ["/generate", "/v1/messages"])
def test_another_routes_request_is_served_before_the_record_is_open(api_server, route):
    stamps = api_server([(300, False, route)], [(300,)])
    kinds = [line.split()[2] for line in stamps.open()]
    assert kinds == ["app", "body", "prep", "send", "head", "out"]


def test_a_body_that_comes_in_chunks_is_counted_whole(api_server):
    stamps = [line.split() for line in api_server([((100, 50, 150),)]).open()]
    assert [size for _, _, kind, _, size, *_ in stamps if kind == "body"] == ["300"]


def test_a_request_over_grpc_is_answered_unstamped_and_hides_no_later_one(api_server):
    bridge = pytest.importorskip("sglang.srt.entrypoints.grpc_bridge")
    over_grpc = (300, False, bridge._GrpcRequest())
    stamps = api_server([(300,)], [over_grpc], *LONE, [(300,)] * 8, [(300,)] * 32)
    kinds = [line.split()[2] for line in stamps.open()]
    # Its pool job ran, and its `prep` is all that tells of it.
    assert [kinds.count(kind) for kind in ("body", "send", "prep")] == [61, 61, 62]
    term, told = serve_fit.fit_intake([stamps.parent])
    want = {"fixed_s": 8e-4, "per_byte_s": 1e-6, "idle_s": 7e-4}
    assert term == pytest.approx(want | {"bytes": [100, 800]}), told
    assert '"samples": 20' in told  # each of LONE


def test_requests_that_send_nothing_or_often_hide_no_later_one_from_the_fit(api_server):
    # A lone request or a burst that such a request ran beside is left out.
    mixed = [[SILENT], [THRICE], [(300,), SILENT]]
    mixed += [[odd] + [(300,)] * 4 for odd in (SILENT, THRICE)]
    stamps = api_server(*mixed, *LONE, [(300,)] * 8, [(300,)] * 32)
    term, told = serve_fit.fit_intake([stamps.parent])
    want = {"fixed_s": 8e-4, "per_byte_s": 1e-6, "idle_s": 7e-4}
    assert term == pytest.approx(want | {"bytes": [100, 800]}), told
    assert '"samples": 21' in told and '"periods": 2, "requests": 40' in told
