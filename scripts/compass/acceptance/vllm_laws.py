# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vllm_laws.sh's parts in Python, and mvp_compare.sh's check of its card:

gpu GPUS: the rocm-smi index of HIP's GPU GPUS
check GPUS HOST: refuses a card at another PTL state than the step law's on stdin,
    and warns where it is not the card the law was recorded on
drive URL MODEL SEED LOG: sends the server at URL the recording's load, drawn from SEED
card GPU OUT: writes OUT, until SIGTERM, the state of the rocm-smi GPU, and beside it, in
    host.jsonl, the host's, for the engine core of the container it runs in
tokenizer MODEL LAWS HOST: states in the host law of LAWS, fitted on HOST, what MODEL's
    tokenizer and vLLM's hash of a prompt's blocks take here, timed alone on the text
    aiperf makes cc-traces' prompts of
split SIM REAL LAWS CARD: where the seconds between a simulated run and a real one are,
    and both sides' steps of the unequal streams by kind, and requests of no bar
"""

import bisect
import json
import random
import re
import signal
import sys
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median
from threading import get_native_id
from types import SimpleNamespace

from compass.cost import node

#: The recording's sessions: SESSIONS at each concurrency, of two turns, whose first
#: prompts take PROMPTS' tokens in rotation and whose second adds ADDED new ones.
CONCURRENCY, SESSIONS, PROMPTS = (1, 2, 4, 8, 16), 22, (500, 8000, 24000, 72000)
ADDED, ANSWER = 1000, 300
#: Then STREAMS' texts, one at a time, and `mixes`, each of COUNTS requests whose contexts
#: are starts of those texts. Each decodes DECODES tokens. The sessions hold few steps of 3
#: or 5 requests, and where the count divides `slot`'s `k` the step law cannot tell its
#: `slot` column from `context` and `graph_padding`: those counts are taken often enough
#: that it can.
COUNTS, DECODES = (6, 8, 11, 16, 24, 32) + (2, 3, 4, 5) * 6, 22
STREAMS = [84000] * 2 + [36000] * 2 + [10000] * 32
#: Last, two prompts of PROMPTS_BESIDE new tokens, one after another, beside each of these counts of
#: requests that decode BESIDE_DECODES tokens, their contexts drawn between BESIDE_CONTEXT.
BESIDE, BESIDE_DECODES, BESIDE_CONTEXT = [*range(8, 16)] * 5, 60, (2000, 20000)
PROMPTS_BESIDE = (50, 511)
#: The seed of the text `tokenizer` times.
SEED = 5988
#: The prompts `tokenizer` times, in tokens, eight of each length.
TOKENIZED = (500, 8000, 24000, 72000, 216000)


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


def drive(url: str, model: str, seed: str, log: str) -> None:
    def send(prompts: list, tokens: int) -> list[list[int]]:
        # Drawn as the model's generation_config.json says, as a chat request's are.
        body = {"model": model, "prompt": prompts, "max_tokens": tokens}
        body |= {"ignore_eos": True, "return_token_ids": True}
        asked = urllib.request.Request(
            f"{url}/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(asked) as answered:
            choices = json.load(answered)["choices"]
        answers = [choice["token_ids"] for choice in choices]
        if [len(ids) for ids in answers] != [tokens] * len(prompts):
            sys.exit(f"vllm_laws: an answer is not of {tokens} tokens")
        return answers

    def text(rng: random.Random, tokens: int) -> list[int]:
        return [rng.randrange(1000, 60000) for _ in range(tokens)]

    def session(told: tuple) -> None:
        first, added = told
        [answer] = send([first], ANSWER)
        send([first + answer + added], ANSWER)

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
        low, high = BESIDE_CONTEXT
        with ThreadPoolExecutor(1) as pool:
            for count in rng.sample(BESIDE, len(BESIDE)):
                sizes = [
                    round(low * (high / low) ** rng.random()) for _ in range(count)
                ]
                rows = [
                    rng.choice([s for s in streams if len(s) >= tokens])[:tokens]
                    for tokens in sizes
                ]
                running = pool.submit(send, rows, BESIDE_DECODES)
                time.sleep(rng.uniform(0.3, 0.5))
                for _ in range(2):
                    send([text(rng, rng.randint(*PROMPTS_BESIDE))], 1)
                if running.done():
                    sys.exit("vllm_laws: a short prompt found no request decoding")
                running.result()
                done(f"2 prompts beside contexts {sizes}")


def card(index: str, out: str) -> None:
    from compass.pricing.step import serve_record

    # A stop is raised out of the loop, whatever it is at.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    gpus = (int(index),)
    [told], at = node._device(gpus), node._nodes(gpus)[gpus[0]]
    kfd = (node.KFD / f"topology/nodes/{at}/gpu_id").read_text().strip()
    told, clocks, stops, held = serve_record._card(told), [], [], {}
    serve_record.watch_host(Path(out).with_name("host.jsonl"))
    try:
        while True:
            for proc in (node.KFD / "proc").glob("*"):
                try:
                    using = int((proc / f"vram_{kfd}").read_text())
                    ms = int((proc / f"stats_{kfd}/evicted_ms").read_text())
                except (OSError, ValueError):  # it has exited
                    continue
                if using and ms > held.setdefault(proc.name, 0):
                    stops.append((time.time(), ms - held[proc.name]))
                    held[proc.name] = ms
            try:
                clocks.append(serve_record._core_mhz(told))
            except OSError:  # the driver answers none now and then
                pass
            time.sleep(node.POLL_S)
    finally:
        loaded = [mhz for mhz in clocks if mhz is not None]
        told |= {"ptl": node._ptl(gpus), "core_mhz": median(loaded) if loaded else None}
        told |= {"processes": len(held), "stops": stops}
        Path(out).write_text(json.dumps(told, indent=1) + "\n")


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


def simulated(run: Path, laws: Path) -> list[tuple]:
    """The steps in the order run, each its rows of (request, tokens, tokens before) and its
    elapsed seconds: the device's, as vLLM's iteration log times a real step. No line of the run
    holds them, so the worker's sums are done again, from when the step table has it
    launch a step, and every advance of its clock must be one of theirs."""
    from compass.cost.shape import BatchView, RequestShape
    from compass.engines.vllm import laws as added
    from compass.pricing.step.step_linear import StepLinearBackend, StepLinearLaw

    law = StepLinearLaw(json.loads((laws / "step_linear.json").read_text()))
    host = json.loads((laws / "host.json").read_text())["laws"]
    price = StepLinearBackend(law).price
    rows = [line.split() for line in (run / "step_table.txt").open()]
    moves, since = [], None
    for lp, now, to, event, *_ in rows:
        if lp == "engine" and event in ("ARRIVAL", "TAR"):
            since = since or now  # an arrival cuts an advance into two rows
            if event == "TAR":
                moves.append((float(since), float(to)))
                since = None
    logged = re.findall(r"compass step batch: (.*)", (run / "server.log").read_text())
    found, at, post = [], 0, 0.0
    launched = ended = handed = float("-inf")
    known = {moves[0][1]}  # the engine core's first request arrives
    for line in logged:
        batch = [row[:3] for row in json.loads(line)]
        new = [tokens for _, tokens, _ in batch]
        told = added.seconds(host, added.step_kind(new), sum(new), len(new))
        E, W_launch, *after = (told.get(s, 0) for s in (*added.SEGMENTS, added.LOOP))
        shapes = tuple(RequestShape(n, was + n, decode=n == 1) for _, n, was in batch)
        device = price(BatchView(shapes, produces_output=True)).seconds
        while True:
            now, to = moves[at]
            at += 1
            start = added.launch(now, E, launched)
            if abs(start + W_launch - to) < 1e-9:
                break
        free, taken = max(start, ended), max(ended, handed)
        launched, end = added.charge(start, W_launch, device, ended)
        if now < taken + post - 1e-9:  # it launches before the last output is taken
            taken = max(taken, launched)
        handed, ended, post = taken + post, end, sum(after)
        found.append((batch, ended - free))
        known |= {launched, ended, handed}
    known.add(max(ended, handed) + post)
    known = sorted(known)
    for _, to in moves:
        near = bisect.bisect_left(known, to - 1e-9)
        if near == len(known) or known[near] > to + 1e-9:
            sys.exit(f"vllm_laws: {run} moves the engine core to {to}, no step's time")
    return found


def real(run: Path) -> list[tuple]:
    """The steps of the real run in order, each its requests that take prompt tokens, those
    tokens, its requests that decode and its elapsed seconds."""
    pattern = (
        r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
        r"\d+ generation requests, (\d+) generation tokens, iteration elapsed time: ([\d.]+) ms"
    )
    logged = re.findall(pattern, (run / "server.log").read_text())
    if [int(i) for i, *_ in logged] != list(range(len(logged))):
        sys.exit(f"vllm_laws: the iteration log of {run} lacks a step")
    return [(*map(int, step), float(ms) / 1e3) for _, *step, ms in logged]


def conversation(steps: list[tuple], outputs: list[int]) -> tuple[list[list], int]:
    """The steps, of `real`'s, of each turn of a conversation that answers with `outputs`
    tokens, and how many steps end with its last. The loads around it ask otherwise."""
    starts = [
        i for i, step in enumerate(steps) if step[0] and not (i and steps[i - 1][0])
    ]
    turns = [steps[a:b] for a, b in zip(starts, (*starts[1:], len(steps)))]
    answered = [1 + sum(step[2] for step in turn) for turn in turns]
    count = len(outputs)
    at = [i for i in range(len(turns)) if answered[i : i + count] == outputs]
    if len(at) != 1:
        sys.exit(f"vllm_laws: the iteration log holds the conversation {len(at)} times")
    return turns[at[0] : at[0] + count], (*starts, len(steps))[at[0] + count]


def kinds(steps: list[tuple]) -> dict[str, list[float]]:
    """The seconds of each step by its kind, of `real`'s steps from the first of more rows
    than one to the last."""
    wide = [i for i, (prompts, _, rows, _) in enumerate(steps) if prompts + rows > 1]
    found = {"decodes": [], "prompts alone": [], "prompts beside decodes": []}
    for prompts, tokens, rows, seconds in steps[wide[0] : wide[-1] + 1]:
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
    of each of `calls`, which hold (tokens, seconds) by the length asked for, and `others`.
    """
    from compass.cost import json_file
    from compass.pricing.step import serve_record
    from compass.pricing.step import step_linear_fit as fitting
    from compass.pricing.step.tokenizer import fingerprint

    term = {"backend": "fast" if tok.is_fast else "slow"}
    term |= {"fingerprint": fingerprint(tok)}
    for call, lengths in calls.items():
        rows = [row for some in lengths.values() for row in some]
        x, y = [(1, n) for n, _ in rows], [s for _, s in rows]
        (fixed, each), _ = fitting._host_law(x, y, fitting.TOKENIZER_FEATURES[:2])
        term[call] = {"fixed_s": fixed, "tokens_per_s": 1 / each}
        for tokens, some in lengths.items():
            off = sorted(100 * ((fixed + each * n) / s - 1) for n, s in some)
            print(
                f"{call} of {tokens:>6} tokens: {1e3 * median(s for _, s in some):7.2f} "
                f"ms, priced {median(off):+.1f}%, {off[0]:+.1f}% to {off[-1]:+.1f}%"
            )
    term |= others
    json_file.write_json(entry | {"tokenizer": term}, path)
    print(json.dumps(term))
    rows = serve_record._lines(path.parent.with_name("tokenizer_host.jsonl"))
    print(f"the host beside them: {json.dumps(serve_record.host_state(rows))}")


def tokenizer(model: str, laws: str, at: str) -> None:
    import vllm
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
    calls = defaultdict(lambda: defaultdict(list))
    # As vLLM's renderer calls it: copies of the tokenizer, on a pool of threads.
    hf.maybe_make_thread_pool(tok, DEFAULT_RENDERER_NUM_WORKERS + 1)
    pool = ThreadPoolExecutor(DEFAULT_RENDERER_NUM_WORKERS)
    beside = path.parent.with_name("tokenizer_host.jsonl")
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
        got, took = timed(encode, text(tokens))
        ids = got["input_ids"]
        calls["encode"][tokens].append((len(ids), took))
        calls["decode"][tokens].append((len(ids), timed(tok.decode, ids)[1]))
        added = Request("", ids, vllm.SamplingParams(), None)
        calls["block_hash"][tokens].append((len(ids), timed(hasher, added)[1]))
        output = IncrementalDetokenizer.from_new_request(tok, request)
        began = time.perf_counter()
        for token in ids[:ANSWER]:
            output.update([token], False)
        streamed.append((time.perf_counter() - began) / len(ids[:ANSWER]))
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


def split(sim: str, serve: str, laws: str, card: str) -> None:
    from sglang_laws import GRADED, metrics, streams

    runs = Path(sim), Path(serve)
    ours, theirs = map(turns, runs)
    priced, logged = simulated(runs[0], Path(laws)), real(runs[1])
    by_request = defaultdict(dict)
    for batch, took in priced:
        for request, tokens, before in batch:
            by_request[request][before, tokens] = took
    asked = dict(zip(ours, by_request.values()))
    held, ended = conversation(logged, [key[-1] for key in theirs])
    ran = dict(zip(theirs, held))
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
        prompt = sum(context for _, context, _, _ in ran[key])
        before, steps = inputs - prompt, {}
        for _, context, generation, took in ran[key]:
            steps[before, context + generation] = took
            before += context + generation
        if before != inputs + outputs - 1 or len(steps) != len(ran[key]):
            sys.exit(f"vllm_laws: turn {turn}'s steps end at {before} tokens")
        for phase in ("ttft", "decode"):
            a, b = (
                {k: s for k, s in side.items() if (k[0] < inputs) == (phase == "ttft")}
                for side in (asked[key], steps)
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
    for at, ms in beside(card, theirs):
        turn = max(k[1] for k, t in theirs.items() if t["from"] <= at)
        print(f"KFD stopped its queues {ms} ms in turn {turn}, whose steps hold it")
    after = sum(
        map(len, asked.values())
    )  # the conversation's steps are the run's first
    news = [
        ([n for _, n, _ in rows if n > 1], len(rows), s) for rows, s in priced[after:]
    ]
    ours = kinds([(len(new), sum(new), rows - len(new), s) for new, rows, s in news])
    print("\nthe unequal streams' steps, and seconds in them: simulated, real")
    for kind, b in kinds(logged[ended:]).items():
        a = ours[kind]
        print(f"{kind:<26} {len(a):>6} {len(b):>6} {sum(a):>9.3f} {sum(b):>9.3f}")
    ours, theirs = (streams(run / "streams.jsonl.apart") for run in runs)
    print("\nrequests no bar holds: simulated, real, error")
    for load, ran in theirs.items():
        for name, *sides in zip(GRADED, metrics(ours[load]), metrics(ran)):
            a, b = sides
            print(f"{load:<18} {name:<16} {a:>9.4g} {b:>9.4g} {a / b - 1:>+7.1%}")


if __name__ == "__main__":
    {f.__name__: f for f in (gpu, check, drive, card, tokenizer, split)}[sys.argv[1]](
        *sys.argv[2:]
    )
