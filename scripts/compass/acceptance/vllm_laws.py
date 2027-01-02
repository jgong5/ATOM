# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vllm_laws.sh's parts in Python, and mvp_compare.sh's check of its card:

gpu GPUS: the rocm-smi indexes of HIP's GPUs GPUS
check GPUS HOST: refuses a card at another PTL state than the step law's on stdin,
    and warns where it is not the card the law was recorded on
drive URL MODEL SEED LOG LAYOUT [RANK]: sends the server at URL, of LAYOUT, or its DP rank
    RANK alone, the recording's load, drawn from SEED
card GPUS OUT: writes OUT, until SIGTERM, the state of the rocm-smi GPUs, and beside it, in
    host.jsonl, the host's, for the engine core of the container it runs in
tokenizer MODEL LAWS HOST: states in the host law of LAWS, fitted on HOST, what MODEL's
    tokenizer and vLLM's hash of a prompt's blocks take here, timed alone on the text
    aiperf makes cc-traces' prompts of and, for an encode, on a pair's words, and what its
    API server takes to take a request in
split SIM REAL: where the seconds between a simulated run and a real one are,
    and both sides' steps of each load behind it by kind, and requests of no bar
"""

import bisect
import json
import math
import multiprocessing
import os
import random
import re
import signal
import socket
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps
from itertools import accumulate, pairwise, product
from operator import itemgetter
from pathlib import Path
from statistics import median
from threading import get_native_id
from types import SimpleNamespace

from compass.cost import node

#: The recording's sessions: SESSIONS at each concurrency, of two turns, whose first
#: prompts take PROMPTS' tokens in rotation and whose second adds ADDED new ones.
#: An answer takes ANSWER tokens at TP1, and SHORT elsewhere, for half the card time.
CONCURRENCY, SESSIONS, PROMPTS = (1, 2, 4, 8, 16), 22, (500, 8000, 24000, 72000)
ADDED, ANSWER, SHORT = 1000, 300, 100
#: Then STREAMS' texts, one at a time, and `mixes`, each of COUNTS requests whose contexts
#: are starts of those texts. Each decodes DECODES tokens. The sessions hold few steps of 3
#: or 5 requests, and where the count divides `slot`'s `k` the step law cannot tell its
#: `slot` column from `context` and `graph_padding`: those counts are taken often enough
#: that it can.
COUNTS, DECODES = (6, 8, 11, 16, 24, 32) + (2, 3, 4, 5) * 6, 22
STREAMS = [84000] * 2 + [36000] * 2 + [10000] * 32
#: Then two prompts of PROMPTS_BESIDE new tokens, one after another, beside each of these counts of
#: requests that decode BESIDE_DECODES tokens, their contexts drawn between BESIDE_CONTEXT.
BESIDE, BESIDE_DECODES, BESIDE_CONTEXT = [*range(8, 16)] * 5, 60, (2000, 20000)
PROMPTS_BESIDE = (50, 511)
#: Last, LONG calls of 2 to 6 prompts of 600 new tokens or more at once, 16,000 in all at most,
#: each beside 1 to 12 requests that decode; half the calls have cached text before their
#: longest prompt. None has it before a shorter one: vLLM's kernel then loops over it for
#: the longest prompt's tiles too, a defect no law is to hold. At a pair they are instead of
#: 1 to 12 prompts at once without cached text, 2,000 to 16,000 tokens in all, cut at random:
#: the sessions and `mixes` put at most two such prompts in a step, too few to outweigh
#: the law's error on short prompts behind cached text.
LONG = 120
#: Last come LAST prompts, each alone, of ALONE new tokens behind BEHIND cached ones of the
#: first stream. Each is one step, so the recorder times every fourth.
LAST, BEHIND, ALONE = 80, (25000, STREAMS[0]), (256, 3072)
#: The seed of the text `tokenizer` times.
SEED = 5988
#: The prompts `tokenizer` times, in tokens, eight of each length.
TOKENIZED = (500, 8000, 24000, 72000, 216000)
#: The prompts whose completions `tokenizer` sends vLLM's API server alone, in tokens.
TAKEN = (100, *PROMPTS, 140000) * 12


def _rocm_smi(gpus: str) -> tuple[int, ...]:
    """The rocm-smi indexes of HIP's GPUs `gpus`."""
    seen = node._seen(node._nodes(()))
    return tuple(seen[int(gpu)] for gpu in gpus.split(","))


def gpu(gpus: str) -> None:
    print(*_rocm_smi(gpus), sep=",")


def check(gpus: str, host: str) -> None:
    law, cards = json.load(sys.stdin), _rocm_smi(gpus)
    [key] = (law[k] for k in ("vllm_key", "sglang_key") if k in law)
    fitted, ptl = key["ptl"], node._ptl(cards)
    if ptl != fitted:
        sys.exit(
            f"mvp_compare: ptl: the real serve's card reads {ptl}, and the step law "
            f"was fitted at {fitted}"
        )
    at = law["node"]["host"], [card["bus"] for card in law["node"]["cards"]]
    here = host, [card["bus"] for card in node._device(cards)]
    if here != at:
        real, laws = (f"{name} {' '.join(buses)}" for name, buses in (here, at))
        print(
            f"mvp_compare: warning: the real serve runs on {real}, and the laws "
            f"were recorded on {laws}: the errors hold the two cards' difference",
            file=sys.stderr,
        )


def mixes(rng: random.Random) -> list[list[tuple[int, int]]]:
    """Each call's (stream, tokens) in its batch's order: per count, one long context
    first and one last among short ones, two inside (one, up to 3 requests), contexts of
    one length, short and long, and lengths spread evenly in the logarithm."""
    calls, short = [], range(4, len(STREAMS))
    for count in COUNTS:
        for longs, places in ((1, [0]), (1, [count - 1]), (2, [1, count // 2])):
            rows = [(s, rng.randint(200, 2000)) for s in rng.sample(short, count)]
            for stream, place in zip(rng.sample(range(4), longs), places):
                rows[place] = stream, rng.randint(STREAMS[stream] // 2, STREAMS[stream])
            calls.append(rows)
        for tokens in (rng.randint(500, 2000), rng.randint(6000, 10000)):
            slots = rng.sample(range(len(STREAMS)), count)
            calls.append([(s, tokens) for s in slots])
        slots = rng.sample(range(len(STREAMS)), count)
        calls.append(
            [(s, round(200 * (STREAMS[s] / 200) ** rng.random())) for s in slots]
        )
    rng.shuffle(calls)
    return calls


def drive(url: str, model: str, seed: str, log: str, layout: str, rank="") -> None:
    from sglang_laws import _spread, worded

    headers = {"Content-Type": "application/json"}
    if rank:
        headers["X-data-parallel-rank"] = rank
    answers = ANSWER if layout == "tp1" else SHORT
    said = worded(model) if layout == "pd" else None

    def send(prompts: list, tokens: int) -> list[list[int]]:
        if said and len(prompts) > 1:  # atomesh takes one prompt a request
            with ThreadPoolExecutor(len(prompts)) as each:
                sent = [each.submit(send, [prompt], tokens) for prompt in prompts]
                return [ids for one in sent for ids in one.result()]
        # Drawn as the model's generation_config.json says, as a chat request's are.
        prompt = said(prompts[0]) if said else prompts
        body = {"model": model, "prompt": prompt, "max_tokens": tokens}
        body |= {"ignore_eos": True, "return_token_ids": True}
        asked = urllib.request.Request(
            f"{url}/v1/completions", json.dumps(body).encode(), headers
        )
        with urllib.request.urlopen(asked) as answered:
            choices = json.load(answered)["choices"]
        given = [choice["token_ids"] for choice in choices]
        if [len(ids) for ids in given] != [tokens] * len(prompts):
            sys.exit(f"vllm_laws: an answer is not of {tokens} tokens")
        return given

    def text(rng: random.Random, tokens: int) -> list[int]:
        return [rng.randrange(1000, 60000) for _ in range(tokens)]

    def session(told: tuple) -> None:
        first, added = told
        [answer] = send([first], answers)
        send([first + answer + added], answers)

    rng, began = random.Random(int(seed)), time.time()
    with open(log, "w", buffering=1) as sink:

        def done(what: str) -> None:
            sink.write(f"{time.time() - began:.0f} s: {what}\n")

        for width in CONCURRENCY:
            texts = [
                (text(rng, PROMPTS[i % len(PROMPTS)]), text(rng, ADDED))
                for i in range(SESSIONS)
            ]
            with ThreadPoolExecutor(width) as pool:
                list(pool.map(session, texts))
            done(f"{SESSIONS} sessions at concurrency {width}")
        streams = [text(rng, tokens) for tokens in STREAMS]
        for stream in streams:
            send([stream], DECODES)
        done(f"{len(streams)} streams")
        for call in mixes(rng):
            send([streams[s][:tokens] for s, tokens in call], DECODES)
            done(f"contexts {[tokens for _, tokens in call]}")
        if layout == "pd":  # no server of a pair runs a prompt beside a decode
            for _ in range(LONG):
                count, total = rng.randint(1, 12), _spread(rng, 2000, 16000)
                ends = sorted(rng.sample(range(100, total - 99, 100), count - 1))
                new = [end - start for start, end in pairwise([0, *ends, total])]
                send([text(rng, tokens) for tokens in new], 1)
                done(f"new prompts {new}")
            return

        def short() -> list[list[int]]:
            return [text(rng, rng.randint(*PROMPTS_BESIDE))]

        def long() -> list[list[int]]:
            count, cached = rng.randint(2, 6), rng.random() < 0.5
            new = [_spread(rng, 600, 16000 // count) for _ in range(count - 1)]
            new.append(_spread(rng, 600, 16000 - sum(new)))
            rng.shuffle(new)
            prompts = []
            for tokens in new:
                stream = rng.choice(streams[:4] * 3 + streams[4:])
                told = cached and tokens == max(new)
                start = stream[: _spread(rng, 1000, len(stream))] if told else []
                prompts.append(start + text(rng, tokens))
            return prompts

        beside = [(count, [short] * 2) for count in rng.sample(BESIDE, len(BESIDE))]
        beside += [(1 + i % 12, [long]) for i in range(LONG)]
        with ThreadPoolExecutor(1) as pool:
            for count, draws in beside:
                sizes = [_spread(rng, *BESIDE_CONTEXT) for _ in range(count)]
                rows = [
                    rng.choice([s for s in streams if len(s) >= tokens])[:tokens]
                    for tokens in sizes
                ]
                running = pool.submit(send, rows, BESIDE_DECODES)
                time.sleep(rng.uniform(0.3, 0.5))
                for draw in draws:
                    send(draw(), 1)
                if running.done():
                    sys.exit("vllm_laws: a prompt found no request decoding")
                running.result()
                done(f"prompts beside contexts {sizes}")
        send(streams[:1], 1)  # the calls before may have evicted its end
        for _ in range(LAST):
            start = streams[0][: _spread(rng, *BEHIND)]
            send([start + text(rng, _spread(rng, *ALONE))], 1)
        done(f"{LAST} prompts alone behind long contexts")


def card(indexes: str, out: str) -> None:
    from compass.pricing.step import serve_record

    # A stop is raised out of the loop, whatever it is at.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    gpus = tuple(map(int, indexes.split(",")))
    nodes, cards = node._nodes(gpus), {}
    for gpu, told in zip(gpus, node._device(gpus)):
        kfd = node.KFD / f"topology/nodes/{nodes[gpu]}/gpu_id"
        cards[kfd.read_text().strip()] = serve_record._card(told)
    clocks, stops, held = defaultdict(list), [], {}
    serve_record.watch_host(Path(out).with_name("host.jsonl"))
    try:
        while True:
            for proc, kfd in product((node.KFD / "proc").glob("*"), cards):
                try:
                    using = int((proc / f"vram_{kfd}").read_text())
                    ms = int((proc / f"stats_{kfd}/evicted_ms").read_text())
                except (OSError, ValueError):  # it has exited
                    continue
                if using and ms > held.setdefault((proc.name, kfd), 0):
                    stops.append((time.time(), ms - held[proc.name, kfd]))
                    held[proc.name, kfd] = ms
            for kfd, told in cards.items():
                try:
                    clocks[kfd].append(serve_record._core_mhz(told))
                except OSError:  # the driver answers none now and then
                    pass
            time.sleep(node.POLL_S)
    finally:
        for kfd, told in cards.items():
            loaded = [mhz for mhz in clocks[kfd] if mhz is not None]
            told["core_mhz"] = median(loaded) if loaded else None
            told["processes"] = sum(on == kfd for _, on in held)
        state = {"ptl": node._ptl(gpus), "cards": [*cards.values()], "stops": stops}
        Path(out).write_text(json.dumps(state, indent=1) + "\n")


def turns(run: Path) -> dict[tuple, dict]:
    """Each finished turn's start, TTFT and decode seconds in the order sent, by its
    conversation, place, input tokens and output tokens."""
    lines = (run / "artifacts/profile_export.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    found = {}
    for r in sorted(records, key=lambda r: r["metadata"]["request_start_ns"]):
        meta, value = r["metadata"], {k: m["value"] for k, m in r["metrics"].items()}
        ttft = value["time_to_first_token"] / 1e3
        key = meta["conversation_id"], meta["turn_index"]
        key += value["input_sequence_length"], value["output_sequence_length"]
        told = {"from": meta["request_start_ns"] / 1e9, "ttft": ttft}
        found[key] = told | {"decode": value["request_latency"] / 1e3 - ttft}
    return found


def simulated(run: Path) -> list[tuple]:
    """The steps in the order run, as `real` tells them."""
    pattern = r"pid=(\d+)\).*compass step batch: (.*)"
    found, seen = [], set()
    for core, line in re.findall(pattern, (run / "server.log").read_text()):
        told = json.loads(line)
        rows = [((core, name), tokens) for name, tokens, *_ in told["requests"]]
        new = [n for name, n in rows if n > 1 or name not in seen]
        seen.update(name for name, _ in rows)
        found.append((len(new), sum(new), len(rows) - len(new), told["elapsed_s"]))
    return found


def real(run: Path) -> list[tuple]:
    """The steps of the real run's loads in order, each its requests that take prompt
    tokens, those tokens, its requests that decode and its elapsed seconds."""
    from sglang_laws import CHUNK

    pattern = (
        r"pid=(\d+)\).*Engine (\d+): Iteration\((\d+)\): (\d+) context requests, "
        r"(\d+) context tokens, \d+ generation requests, (\d+) generation tokens, "
        r"iteration elapsed time: ([\d.]+) ms"
    )
    placed, ends, last, full = [], {}, None, False
    logged = re.findall(pattern, (run / "server.log").read_text())
    decode = {server for server, *_, rows, _ in logged if int(rows)}
    for at, (server, rank, i, *step, ms) in enumerate(logged):
        steps, ran, *before = ends.get((server, rank), (0, -1, -1, -1))
        if int(i) != steps:
            sys.exit(f"vllm_laws: the iteration log of {run} lacks a step")
        # Logged up to two of its rank's steps late, maybe behind other ranks' later ones, a
        # step ran by the second line before; one without decodes may end a wait, and goes last,
        # but not behind a step that filled its budget. A pair's prefill server logs a request's
        # last steps with the next: the line behind the decode server's, and one more if full.
        late = server not in decode and (server != last or full)
        if int(step[2]) or server in decode and logged[before[1]][4] == str(CHUNK):
            ran = max(ran, before[0])
        else:
            ran = before[server != last] if late else at
        last, full = server, late and int(step[1]) == CHUNK
        placed.append((ran, (*map(int, step), float(ms) / 1e3)))
        ends[server, rank] = steps + 1, ran, before[1], at
    found = [step for _, step in sorted(placed, key=itemgetter(0))]
    prompts = [i for i, step in enumerate(found) if step[0]]
    # A pair's prefill server runs such a request in one step, which stays unlogged.
    return found[: prompts[-len({rank for _, rank in ends})]]


def cut(steps: list[tuple], tokens: list[int]) -> list[list[tuple]]:
    """The steps, of `real`'s, of each of a run's last loads, by the tokens each decodes."""
    decoded = [0, *accumulate(rows for _, _, rows, _ in steps)]
    ends = [decoded[-1] - sum(tokens[i:]) for i in range(len(tokens) + 1)]
    at = [bisect.bisect_left(decoded, end) for end in ends]
    if [decoded[i] for i in at] != ends or not all(steps[i][0] for i in at[:-1]):
        sys.exit("vllm_laws: the loads do not fit the steps logged")
    return [steps[a:b] for a, b in pairwise(at)]


def kinds(steps: list[tuple]) -> dict[str, list[float]]:
    """The seconds of each step by its kind, of `real`'s steps."""
    found = {"decodes": [], "prompts alone": [], "prompts beside decodes": []}
    for prompts, tokens, rows, seconds in steps:
        # A prompt's one new token costs a decode's time.
        kind = "prompts beside decodes" if rows else "prompts alone"
        found[kind if tokens > prompts else "decodes"].append(seconds)
    return found


def texts(model: str) -> Callable[[int], str]:
    """The text of so many tokens that aiperf makes cc-traces' prompts of."""
    from aiperf.common import random_generator
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.config.dataset.content import PromptConfig
    from aiperf.dataset.generator.coding_content import CodingContentGenerator

    random_generator.init(SEED)
    content = CodingContentGenerator(PromptConfig(), Tokenizer.from_pretrained(model))
    return content.generate_prompt


def host_law(laws: str, at: str) -> tuple[Path, dict]:
    """The host law of `laws` and its file, refused where another host than `at` holds it."""
    path = Path(laws) / "host.json"
    entry = json.loads(path.read_text())
    if (host := entry["node"]["host"]) != at:
        sys.exit(f"tokenizer: {path} is a law of {host}, and this is {at}")
    return path, entry


def state_term(path: Path, entry: dict, tok, calls: dict, others: dict) -> None:
    """States in the host law `entry` of the file `path` the tokenizer `tok`'s term: a law
    of each of `calls`, which hold (tokens, seconds) by the length asked for, or (tokens,
    characters, seconds), and `others`."""
    from compass.cost import json_file
    from compass.pricing.step import serve_record
    from compass.pricing.step import step_linear_fit as fitting
    from compass.pricing.step.tokenizer import fingerprint

    term = {"backend": "fast" if tok.is_fast else "slow"}
    term |= {"fingerprint": fingerprint(tok)}
    for call, lengths in calls.items():
        rows = [row for some in lengths.values() for row in some]
        x, y = [(1, *row[:-1]) for row in rows], [row[-1] for row in rows]
        names = fitting.TOKENIZER_FEATURES[: len(x[0])]
        (fixed, *each), _ = fitting._host_law(x, y, names)
        rates = zip(names[1:], each)
        term[call] = {"fixed_s": fixed} | {f"{n}_per_s": 1 / c for n, c in rates if c}
        for tokens, some in lengths.items():
            off = sorted(
                100 * ((fixed + math.sumprod(each, row)) / s - 1) for *row, s in some
            )
            print(
                f"{call} of {tokens:>6} tokens: {1e3 * median(r[-1] for r in some):7.2f} "
                f"ms, priced {median(off):+.1f}%, {off[0]:+.1f}% to {off[-1]:+.1f}%"
            )
    term |= others
    json_file.write_json(entry | {"tokenizer": term}, path)
    print(json.dumps(term))
    rows = serve_record._lines(path.with_name("tokenizer_host.jsonl"))
    print(f"the host beside them: {json.dumps(serve_record.host_state(rows))}")


def api_server(model: str, out: Path, sock: socket.socket) -> None:
    """vLLM's own API server on `sock`, on no device, stamping into `out` what it does with
    each completion request. A stand-in for its engine core answers them with a token each
    once as many are in as the last one asks tokens: no answer falls among a burst's."""
    # Read as vLLM is imported: its CPU platform, and a context past the model's.
    os.environ |= {"VLLM_TARGET_DEVICE": "cpu", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"}
    import uvloop
    import zmq
    from starlette.applications import Starlette
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.entrypoints.launchers.api_server import entry
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.platforms.cpu import CpuPlatform
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.serial_utils import MsgpackEncoder

    from compass.pricing.step.serve_record import Intake

    # It asks for the packages the CPU's kernels need, which this image lacks.
    CpuPlatform.check_and_update_config = classmethod(lambda *a: None)
    intake, held = Intake(), []
    intake.out = lambda: out
    ends = [f"ipc://{out}/{name}" for name in ("in", "out")]
    core, outputs = (zmq.Context.instance().socket(k) for k in (zmq.DEALER, zmq.PUSH))
    core.identity = bytes(2)  # rank 0
    core.connect(ends[0])
    core.send(b"")  # it is ready
    outputs.connect(ends[1])

    def around(cls, name: str, hook) -> None:
        orig = getattr(cls, name)
        setattr(cls, name, wraps(orig)(lambda *a, **k: hook(orig, *a, **k)))

    async def handle(orig, serving, request, raw_request):
        now = intake._clocks()
        intake.body(raw_request.scope, now)
        intake._stamp("prep", now, now)  # of a token-ID prompt no pool job is made
        return await orig(serving, request, raw_request)

    async def send(orig, client, request):
        since = intake._clocks()
        await orig(client, request)
        intake._stamp("send", since, intake._clocks())
        held.append(
            EngineCoreOutput(request.request_id, [1], finish_reason=FinishReason.LENGTH)
        )
        if len(held) == request.sampling_params.max_tokens:
            answers = EngineCoreOutputs(outputs=held)
            outputs.send_multipart(MsgpackEncoder().encode(answers))
            held.clear()

    async def answered(client, method, *args, engine):
        return ("generate",) if method == "get_supported_tasks" else None

    AsyncMPClient._call_utility_async = answered
    around(Starlette, "__call__", intake.app)
    around(OpenAIServingCompletion, "create_completion", handle)
    around(AsyncMPClient, "add_request_async", send)
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(["--model", model, "--max-model-len", "262144"])
    engine = dict(zip(("input_address", "output_address"), ends))
    uvloop.run(entry.run_server_worker("", sock, args, engine))


def intake_term(model: str, alone: list[int], bursts: list[int], text=list) -> tuple:
    """The ``http_intake`` term of vLLM's API server on this host, or None, and what to
    print of it: by completions of `alone` tokens each, as `text` makes their prompts, one
    after another and in a drawn order, and then `bursts` of that many at once."""
    from sglang_laws import PROMPT, _body, complete

    from compass.cost.records import INTAKE_RECORD
    from compass.pricing.step import serve_fit

    rng = random.Random(SEED)
    spawned = multiprocessing.get_context("spawn").Process

    def ask(tokens: int, count: int = 1) -> None:
        draws = [
            [rng.randrange(1000, 100000) for _ in range(tokens)] for _ in range(count)
        ]
        complete(address, [_body(model, text(draw), count) for draw in draws])

    with tempfile.TemporaryDirectory() as out:
        # A request waits on the socket for the server to start, and ends with it.
        with socket.create_server(("127.0.0.1", 0)) as sock:
            address = "{}:{}".format(*sock.getsockname())
            server = spawned(
                target=api_server, args=(model, Path(out), sock), daemon=True
            )
            server.start()
        ask(PROMPT)  # the first request finds a cold server
        os.truncate(Path(out, INTAKE_RECORD), 0)
        for tokens in rng.sample(alone, len(alone)):
            ask(tokens)
        for count in bursts:
            ask(PROMPT, count)
        server.terminate()
        server.join()
        return serve_fit.fit_intake([Path(out)])


def tokenizer(model: str, laws: str, at: str) -> None:
    import vllm
    from sglang_laws import BURSTS, worded
    from vllm.config.cache import CacheConfig
    from vllm.config.model import DEFAULT_RENDERER_NUM_WORKERS
    from vllm.tokenizers import get_tokenizer, hf
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer
    from vllm.v1.request import Request

    from compass.pricing.step import serve_record

    path, entry = host_law(laws, at)
    text, tok, streamed = texts(model), get_tokenizer(model), []
    words, rng = worded(model), random.Random(SEED)
    calls = defaultdict(lambda: defaultdict(list))
    # As vLLM's renderer calls it: copies of the tokenizer, on a pool of threads.
    hf.maybe_make_thread_pool(tok, DEFAULT_RENDERER_NUM_WORKERS + 1)
    pool = ThreadPoolExecutor(DEFAULT_RENDERER_NUM_WORKERS)
    beside = path.with_name("tokenizer_host.jsonl")
    serve_record.watch_host(beside, pool.submit(get_native_id).result())

    def timed(call, given):
        began = time.perf_counter()
        got = pool.submit(call, given).result()
        return got, time.perf_counter() - began

    # As vLLM's renderer asks, which always sets a limit.
    limit = {"truncation": True, "max_length": 1 << 20}
    encode = partial(tok, add_special_tokens=False, **limit)
    request = SimpleNamespace(
        request_id="", prompt_token_ids=[0], sampling_params=vllm.SamplingParams()
    )
    # As vLLM's engine core hashes a prompt, on its input thread.
    hash_fn = get_hash_fn_by_name(CacheConfig().prefix_caching_hash_algo)
    init_none_hash(hash_fn)
    hasher = get_request_block_hasher(entry["key"]["block_size"], hash_fn)
    for tokens in TOKENIZED * 8:
        # A pair's prompts are words, about twice the characters a token of code.
        said = words([rng.randrange(1000, 100000) for _ in range(tokens)])
        for kind, prompt in (("word", said), ("code", text(tokens))):
            got, took = timed(encode, prompt)
            ids = got["input_ids"]
            calls["encode"][f"{tokens} {kind}"].append((len(ids), len(prompt), took))
        calls["decode"][tokens].append((len(ids), timed(tok.decode, ids)[1]))
        added = Request("", ids, vllm.SamplingParams(), None)
        calls["block_hash"][tokens].append((len(ids), timed(hasher, added)[1]))
        output = IncrementalDetokenizer.from_new_request(tok, request)
        began = time.perf_counter()
        for token in ids[:ANSWER]:
            output.update([token], False)
        streamed.append((time.perf_counter() - began) / len(ids[:ANSWER]))
    sent = words if entry["key"].get("kv_role") else list  # as `loops` sends them
    intake, told = intake_term(model, TAKEN, BURSTS, sent)
    print(f"http_intake{'' if intake else ' not stated'}: {told}")
    entry.pop("http_intake", None)  # an earlier timing's
    entry |= {"http_intake": intake} if intake else {}
    state_term(
        path, entry, tok, calls, {"decode_stream": {"fixed_s": median(streamed)}}
    )


def beside(card: str, theirs: dict) -> list[tuple[float, int]]:
    """Prints the state of the card, by `card`'s file, and of the host while the turns
    `theirs` ran, and returns when KFD stopped the card's queues, and for how many ms.
    """
    from compass.pricing.step import serve_record

    state = json.loads(Path(card).read_text())
    began = min(t["from"] for t in theirs.values())
    ends = max(t["from"] + t["ttft"] + t["decode"] for t in theirs.values())
    stops = [(at, ms) for at, ms in state.pop("stops") if began <= at <= ends + 1]
    print(f"the real serve's card: {json.dumps(state)}")
    rows = serve_record._lines(Path(card).with_name("host.jsonl"))
    state = serve_record.host_state(rows, began, ends, "time")
    print(f"the real serve's host: {json.dumps(state)}")
    return stops


def split(sim: str, serve: str) -> None:
    from sglang_laws import GRADED, metrics, streams

    runs, sides = (Path(sim), Path(serve)), []
    for run, steps in zip(runs, (simulated(runs[0]), real(runs[1]))):
        asked, apart = turns(run), streams(run / "streams.jsonl.apart")
        loads = streams(run / "streams.jsonl") | apart
        order = sorted(loads, key=lambda n: min(t["from"] for t in loads[n].values()))
        tokens = [key[-1] - 1 for key in asked]
        tokens += [sum(key[-1] - 1 for key in loads[name]) for name in order]
        parts = cut(steps, tokens)
        ran = dict(zip(order, parts[len(asked) :]))
        sides.append((asked, dict(zip(asked, parts)), ran, apart))
    (ours, asked, *others), (theirs, ran, *loads) = sides
    rows = ("time inside matched steps", "different batches", "time outside steps")
    table, seconds = defaultdict(float), defaultdict(float)
    print(
        f"{'turn':>4} {'input':>7} {'output':>6}  TTFT and decode, s: simulated, real"
    )
    for key in (k for k in theirs if k in ours):
        _, turn, inputs, outputs = key
        spans = [
            f"{side[key][p]:9.3f}"
            for p in ("ttft", "decode")
            for side in (ours, theirs)
        ]
        print(f"{turn:>4} {inputs:>7} {outputs:>6} ", *spans)
        placed = []
        for steps in (asked[key], ran[key]):
            at = accumulate((n + r for _, n, r, _ in steps), initial=0)
            before = inputs - sum(n for _, n, _, _ in steps)
            placed.append(
                {(before + a, n + r): s for a, (_, n, r, s) in zip(at, steps)}
            )
        for phase in ("ttft", "decode"):
            a, b = (
                {k: s for k, s in side.items() if (k[0] < inputs) == (phase == "ttft")}
                for side in placed
            )
            gap = theirs[key][phase] - ours[key][phase]
            inside = sum(b[k] - a[k] for k in a.keys() & b.keys())
            steps_gap = sum(b.values()) - sum(a.values())
            parts = inside, steps_gap - inside, gap - steps_gap
            for row, part in zip((*rows, "gap"), (*parts, gap)):
                table[row, phase] += part
            seconds["matched steps", phase] += len(a.keys() & b.keys())
            seconds["steps of one side", phase] += len(a.keys() ^ b.keys())
            seconds["their simulated s", phase] += sum(a.values())
            seconds["their real s", phase] += sum(b.values())
            seconds["real s", phase] += theirs[key][phase]
    print(f"\n{'real minus simulated, s':<26} {'TTFT':>9} {'decode':>9} {'both':>9}")
    for told, names in (
        (table, (*rows, "gap")),
        (seconds, [n for n, p in seconds if p == "ttft"]),
    ):
        for name in names:
            a, b = told[name, "ttft"], told[name, "decode"]
            print(f"{name:<26} {a:>9.3f} {b:>9.3f} {a + b:>9.3f}")
        print()
    for load, steps in loads[0].items():
        print(f"{load}: the steps and the seconds in them: simulated, real")
        a, b = kinds(others[0][load]), kinds(steps)
        for kind in b:
            told = f"{sum(a[kind]):>9.3f} {sum(b[kind]):>9.3f}"
            print(f"{kind:<26} {len(a[kind]):>6} {len(b[kind]):>6} {told}")
    print("\nrequests no bar holds: simulated, real, error")
    for load, ran in loads[1].items():
        for name, a, b in zip(GRADED, metrics(others[1][load]), metrics(ran)):
            print(f"{load:<18} {name:<16} {a:>9.4g} {b:>9.4g} {a / b - 1:>+7.1%}")


if __name__ == "__main__":
    {f.__name__: f for f in (gpu, check, drive, card, tokenizer, split)}[sys.argv[1]](
        *sys.argv[2:]
    )
