# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""sglang_laws.sh's parts in Python, and mvp_serve.sh's closed loops:

loops ADDRESS MODEL SEED OUT ENGINE [pd]: sends the server of ENGINE, or with pd its pair
    behind atomesh, at ADDRESS the loads of `_asked`, on a simulated run's clock where
    ATOM_COMPASS_RUN names one
drive ADDRESS MODEL SEED LOG LAYOUT [RANK]: sends the server at ADDRESS, of LAYOUT, or its
    DP rank RANK alone, the recording's load
ones LAWS RECORD...: the step law's errors on the prompt steps of the RECORDs whose
    requests all have one new token, apart from the others'
tokenizer MODEL LAWS HOST: states in the host law of LAWS, fitted on HOST, what MODEL's
    tokenizer takes here, timed alone as SGLang calls it
state REAL CARD: the card's and the host's state while the real serve ran its loads
split SIM STAMPED LAWS: what part of each metric's gap between a simulated run and the
    stamped serve, a pair's by the laws of each side, is of the step law, of the host law
    and of neither
grade SIM REAL REAL REAL...: one simulated run's closed loops against three or more real
    serves, each a directory with their streams.jsonl. Exits 3 where a metric is `outside`, past
    the bar on any serve while the serves agree within it, else 4 where one is `ungradeable`,
    the serves differing by more, else 0
"""

import heapq
import http.client
import json
import math
import os
import queue
import random
import re
import sys
import threading
import time
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import accumulate
from operator import itemgetter
from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace

#: `loops`' requests a stream, at each number of streams, and a prompt's tokens.
LOOPS, PROMPT = {1: 12, 8: 8, 32: 4}, 1000
#: The loop of unequal contexts: its streams and requests a stream. A request has NEW
#: tokens of its own and ANSWERS' to answer. Each of TEXTS cached texts, evenly spread over
#: TEXT tokens in the logarithm, comes before those of LONGS requests, at drawn places.
#: PAST: the tokens of vLLM's one prompt behind the loop, past 131,072.
UNEQUAL, NEW, ANSWERS = (16, 16), (200, 3000), (128, 384)
TEXTS, TEXT, LONGS, PAST = 8, (12000, 72000), 4, 140000
#: Seconds a loop's first request leaves before the rest. A real server's first prompt
#: batch takes one request or two of an equal start, by a race on its host.
EARLY = 0.01
#: The recording's cached prompts, whose starts are its contexts: LONG ones first.
SLOTS, LONG = [74900] * 3 + [40000] * 5 + [10000] * 26, 8
#: A context ends at one of a slot's few cuts, so that the prefix tree stays as shallow
#: as a conversation's: a node on a request's path is host time at its end. These are
#: every slot's that holds them, for requests of one length.
SHARED, CUTS, LONG_CONTEXT = (1000, 9000, 36000), 4, 18000
#: The new tokens of one prompt step, by SGLang's default.
CHUNK = 16384
#: The recording's completions, one after another and then as bursts, each sent once the
#: one before has ended: the prompt tokens of each, whose bodies `http_intake` is fitted on.
LONE, BURSTS = (250, 500, 1000, 2000, 4000) * 15, [8] * 16 + [32] * 10
#: The recording's last prompts, each alone: LAST behind each of DEEP texts cut at DEEP_CUTS
#: places. BEHIND and ALONE: the cached and new tokens. The recorder times every other one.
DEEP, DEEP_CUTS, LAST, BEHIND, ALONE = 3, 6, 80, (25000, 120000), (256, 3072)
#: The tokens `tokenizer` times: of prompts, eight of each length, which SGLang encodes
#: whole under SPLIT and in pieces from there, cut where a message ends: the first is
#: long and the REST short, as in cc-traces; and of one answer's decode, of new ids.
ENCODED, SPLIT = (100, 500, 2000, 6000, 12000, 24000, 72000, 216000), 10000
REST, DECODED, DECODES = (500, 1000) * 4, (5, 10, 20, 40), 200
GRADED = "ttft p90 ms", "tpot p90 ms", "requests/s", "output tokens/s"


def worded(model: str) -> Callable[[list[int]], str]:
    """The text of as many of `model`'s tokens as a prompt has, a word for each: atomesh,
    before a pair, takes no token ids."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    words = [tok.decode([n]) for n in range(1000, 100000)]
    words = [w for w in words if re.fullmatch(" [a-z]+", w)]
    words = [w for w, ids in zip(words, tok(words)["input_ids"]) if len(ids) == 1]
    return lambda prompt: "".join(words[n % len(words)] for n in prompt)


def _body(model: str, prompt: list[int] | str, tokens: int, **on) -> bytes:
    asked = {"model": model, "prompt": prompt, "max_tokens": tokens, "stream": True}
    asked |= on
    # As the model's generation_config.json says, which a chat request takes.
    asked |= {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "ignore_eos": True}
    return json.dumps(asked).encode()


def _post(address: str, path: str, body: bytes, headers: dict | None = None):
    connection = http.client.HTTPConnection(address)
    headers = {"Content-Type": "application/json"} | (headers or {})
    connection.request("POST", path, body, headers)
    return connection


def complete(address: str, bodies: list[bytes]) -> None:
    """Sends the completions `bodies` at once, a moment after the ones before ended."""
    time.sleep(0.1)
    for sent in [_post(address, "/v1/completions", body) for body in bodies]:
        if b"[DONE]" not in sent.getresponse().read():
            raise ValueError("a completion did not end")


def _asked(engine: str, seed: str) -> Iterator[tuple]:
    """Each load of `loops`: its number of streams, whether a comparison grades it, and
    each stream's prompts with the tokens each is to answer."""

    def draw(rng: random.Random, tokens: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(tokens)]

    for width, count in LOOPS.items() if engine == "sglang" else ():
        # The draw of the loops SGLang was first timed on, so both ask the same.
        rng = random.Random(f"{seed}/{width}:{count}:64:192:{PROMPT}")
        asks = [(draw(rng, PROMPT), rng.randint(64, 192)) for _ in range(width * count)]
        yield width, True, [asks[i : i + count] for i in range(0, len(asks), count)]
    rng, (width, count), (low, high) = random.Random(f"{seed}/unequal"), UNEQUAL, TEXT
    sizes = (low * (high / low) ** (i / (TEXTS - 1)) for i in range(TEXTS))
    texts = [draw(rng, round(size)) for size in sizes]
    starts = texts * LONGS + [[]] * (width * count - TEXTS * LONGS)
    rng.shuffle(starts)
    asks = [(s + draw(rng, _spread(rng, *NEW)), rng.randint(*ANSWERS)) for s in starts]
    yield "1 text", False, [[(text, 2) for text in texts]]
    yield f"{width} unequal", True, [asks[i::width] for i in range(width)]
    if engine == "vllm":
        yield "1 past", False, [[(draw(rng, PAST), 64)]]


def loops(address: str, model: str, seed: str, out: str, engine: str, pd="") -> None:
    run, began = os.environ.get("ATOM_COMPASS_RUN"), time.time() - time.perf_counter()
    events: queue.SimpleQueue = queue.SimpleQueue()
    text = worded(model) if pd else list
    if run:
        from compass import engines
        from compass.core import clock_transport, runfile
        from compass.core.carriers import sse_stamp, tracestate_with
        from compass.core.clock import LpId
        from compass.core.runtime import LPRuntime

        me, run = LpId("traffic"), runfile.spec()
        table, _ = engines.topology(run)
        [asked] = table.channels_from(me)
        # A pair's prefill server refuses a request on a channel of its own, `answer`.
        into = {c.name.rpartition(":")[2]: c.name for c in table.channels_into(me)}
        endpoint = run["clock_endpoint"]
        clock = LPRuntime(me, table, clock_transport.connect(me, endpoint))

    def now() -> float:
        return clock.now if run else began + time.perf_counter()

    def read(stream: int, connection) -> None:
        """Puts each event of an answer in `events`, with its number in a run and time."""
        seq, at = None, 0.0
        try:
            answer = connection.getresponse()  # comes with the first token
            if answer.status != 200:
                raise ValueError(f"{answer.status}: {answer.read().decode()}")
            for line in answer:
                if run and line.startswith(b": compass"):
                    at, seq = sse_stamp(line.decode().strip())
                if line.startswith(b"data: "):
                    if b'"error":' in line or b'"finish_reason":"abort"' in line:
                        raise ValueError(line.decode())
                    ended = line.strip() == b"data: [DONE]"
                    events.put((seq, stream, at if run else now(), ended))
                    seq = None
                    if ended:
                        return
            raise ValueError("an answer ended before its last event")
        except Exception as error:  # noqa: BLE001 - raised in the main thread
            events.put(error)

    def send(stream: int, inputs: int, outputs: int, body: bytes) -> dict:
        headers, told = {}, {"inputs": inputs, "outputs": outputs, "from": now()}
        if run:
            # Each comes on a connection of its own: a simulated server takes a burst in as
            # sent, as a real one does, but for a body of three reads or more.
            stamp = clock.stamp_send(asked.name)
            headers["tracestate"] = tracestate_with(None, *stamp, new_conn=True)
        connection = _post(address, "/v1/completions", body, headers)
        threading.Thread(target=read, args=(stream, connection), daemon=True).start()
        return told | {"connection": connection}

    def pumped() -> list[tuple]:
        """The next event, or in a run every event the clock released, in its order."""
        if not run:
            return [taken()]
        clock.next_event(math.inf)
        while clock.released.get(into.get("answer")):
            heapq.heappush(early, taken())  # until the refusal, which it raises
        released, got = clock.released[into["stream"]], []
        while released:
            while early and early[0][0] == min(released, default=None):
                got.append(heapq.heappop(early))
                released.discard(got[-1][0])
            if released:
                event = taken()
                if event[0] is None:
                    got.append(event)
                else:
                    heapq.heappush(early, event)
        return got

    def taken() -> tuple:
        event = events.get()
        if isinstance(event, Exception):
            raise event
        return event

    def wait(seconds: float) -> None:
        if not run:
            return time.sleep(seconds)
        until = clock.now + seconds
        while clock.now < until:
            clock.next_event(until)

    early: list[tuple] = []
    with open(out, "w") as sink, open(f"{out}.apart", "w") as apart:
        for width, graded, drawn in _asked(engine, seed):
            # Built before any is sent: a long one takes ms, which would space a real
            # burst's sends and which a simulated run does not see.
            todo = [
                [(len(p), n, _body(model, text(p), n)) for p, n in s] for s in drawn
            ]
            wait(2)
            live, firsts, uneven = {}, [], []
            for stream, asks in enumerate(todo):
                if stream == 1:
                    wait(EARLY)
                live[stream] = send(stream, *asks.pop(0))
            while live:
                for _, stream, at, ended in pumped():
                    told = live[stream]
                    if not ended:
                        if "first" not in told:
                            told |= {"first": at, "context": told["inputs"]}
                            firsts.append(at)
                        else:  # a decode step, seen once: in its longest row's tokens
                            told["context"] += 1
                            rows = [r["context"] for r in live.values() if "first" in r]
                            if told["context"] == max(rows):
                                uneven.append(max(rows) * len(rows) / sum(rows))
                        told["last"] = at
                        continue
                    del live[stream]
                    told.pop("connection").close()
                    first, last, _ = map(told.pop, ("first", "last", "context"))
                    told |= {"ttft": first - told["from"], "decode": last - first}
                    told |= {"streams": width, "left": len(todo[stream])}
                    line = json.dumps({"stream": stream} | told)
                    print(line, file=sink if graded else apart)
                    if todo[stream]:
                        live[stream] = send(stream, *todo[stream].pop(0))
            # The next batch's first tokens come a prompt step later, over 0.1 s.
            batch = sum(at < min(firsts) + 0.02 for at in firsts)
            print(f"{width} streams: the first prompt batch held {batch}")
            # A pair answers its first two tokens at once: two asked are no decode here.
            past = [
                f"{sum(u > n for u in uneven) / max(len(uneven), 1):.0%} past {n}"
                for n in (2, 4)
            ]
            print(
                f"  longest context over the mean, {len(uneven)} decodes: {', '.join(past)}"
            )
    if run:
        while clock.next_event(math.inf) != math.inf:
            pass
        clock.close()


def _spread(rng: random.Random, low: int, high: int) -> int:
    return round(low * (high / low) ** rng.random())


def _short(rng: random.Random, cuts: list[int], top: int) -> int:
    """One of a slot's `cuts` up to `top`, or its least."""
    return rng.choice([c for c in cuts if c <= top] or cuts[:1])


def _cuts(rng: random.Random) -> list[list[int]]:
    """Each slot's cuts, in order: half a long slot's are long contexts."""
    out = []
    for slot, size in enumerate(SLOTS):
        lows = [LONG_CONTEXT if slot < LONG and i % 2 else 50 for i in range(CUTS)]
        shared = [tokens for tokens in SHARED if tokens < size]
        out.append(sorted({*shared, *(_spread(rng, low, size) for low in lows), size}))
    return out


def _contexts(rng: random.Random, cuts: list, count: int) -> list[tuple[int, int]]:
    """The (slot, tokens) of each of `count` requests in their batch's order. A fifth of
    the batches are of one length. The rest are short, up to a length drawn for the
    batch, but for up to 4 long ones, together at either end or in the middle, or apart:
    so the rows, the mean context, the longest and its place are drawn each by itself.
    """
    if rng.random() < 0.2:
        held = {c: [s for s, all in enumerate(cuts) if c in all] for c in SHARED}
        enough = [c for c, slots in held.items() if len(slots) >= count]
        tokens = rng.choice(enough[-2:])
        return [(slot, tokens) for slot in rng.sample(held[tokens], count)]
    top, slots = _spread(rng, 100, SLOTS[-1]), rng.sample(range(len(SLOTS)), count)
    out = [(slot, _short(rng, cuts[slot], top)) for slot in slots]
    longs = rng.sample(range(LONG), rng.randint(0, min(4, count)))
    first = rng.choice((0, (count - len(longs)) // 2, count - len(longs)))
    places = range(first, first + len(longs))
    if rng.random() < 0.25:
        places = rng.sample(range(count), len(longs))
    for place, slot in zip(places, longs):
        out[place] = slot, rng.choice([c for c in cuts[slot] if c >= LONG_CONTEXT])
    return out


def _calls(rng: random.Random) -> tuple[list[list[int]], list[tuple]]:
    """The slots' cuts, and the recording's calls: each the rows of a decode that runs
    beside it, if any, its own rows of (slot, cached tokens, new ones), and the tokens
    each is to answer."""
    cuts, calls = _cuts(rng), []
    for count in [*range(1, len(SLOTS) + 1)] * 6:
        rows = [(*row, 1) for row in _contexts(rng, cuts, count)]
        calls.append(([], rows, rng.randint(4, 9)))
    # Wider graphs, and past the widest: eager. Rows share a slot, and one row's length
    # is drawn apart: so the rows, the mean context and the longest vary each by itself.
    wide = (35, 512, (4, 9), 14), (513, 900, (9, 13), 32)
    for low, high, answers, batches in wide:
        for _ in range(batches):
            top, longest = _spread(rng, 200, 6000), _spread(rng, 1000, 12000)
            slots = rng.choices(range(len(SLOTS)), k=rng.randint(low, high))
            rows = [(slot, _short(rng, cuts[slot], top), 1) for slot in slots]
            slot = rng.randrange(len(SLOTS))
            cut = max(c for c in cuts[slot] if c <= longest)
            rows[rng.randrange(len(rows))] = slot, cut, 1
            calls.append(([], rows, rng.randint(*answers)))
    for i in range(216):
        count = rng.choice((1, 1, 2, 3, 4, 6, 8, 12, 16, 24))
        if i % 6 == 0:  # past a step's most: a prompt step right after a prompt step
            new = [CHUNK - 1 + _spread(rng, 1, CHUNK)]
        elif i % 6 == 1:
            new = [_spread(rng, 1, CHUNK) for _ in range(min(count, 6))]
        elif i % 6 == 2:  # of one length
            new = [_spread(rng, 1, CHUNK // count)] * count
        else:
            total = _spread(rng, count, CHUNK)
            parts = [rng.random() ** 2 for _ in range(count)]
            new = [max(1, int(total * part / sum(parts))) for part in parts]
        slots = rng.sample(range(len(SLOTS)), len(new))
        rows = [(s, rng.choice((0, *cuts[s])), n) for s, n in zip(slots, new)]
        beside = _contexts(rng, cuts, rng.randint(1, 16)) if rng.random() < 0.5 else []
        calls.append(([(*row, 1) for row in beside], rows, rng.randint(1, 4)))
    rng.shuffle(calls)
    return cuts, calls


def drive(address: str, model: str, seed: str, log: str, layout: str, rank="") -> None:
    rng, began = random.Random(int(seed)), time.time()
    text = worded(model) if layout == "pd" else list
    on = {"routed_dp_rank": int(rank)} if rank else {}

    def draw(tokens: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(tokens)]

    def send(prompts: list, tokens: int) -> None:
        asked = {"max_new_tokens": tokens, "temperature": 0, "ignore_eos": True}
        body = {"input_ids": prompts, "sampling_params": asked} | on
        answered = _post(address, "/generate", json.dumps(body).encode()).getresponse()
        answers = json.load(answered)
        got = [answer["meta_info"]["completion_tokens"] for answer in answers]
        if got != [tokens] * len(prompts):
            raise ValueError(f"an answer is not of {tokens} tokens")

    def ask(sizes: list[int]) -> None:
        complete(address, [_body(model, text(draw(size)), 2, **on) for size in sizes])

    cuts, calls = _calls(rng)
    # A request's own node, and its slot's that end within its cached tokens.
    ends = [{*own, *range(CHUNK, size, CHUNK)} for own, size in zip(cuts, SLOTS)]
    depths = [
        1 + sum(end <= cached for end in ends[slot])
        for beside, rows, _ in calls
        for slot, cached, _ in (*beside, *rows)
    ]
    with open(log, "w", buffering=1) as sink, ThreadPoolExecutor(1) as pool:

        def done(what: str) -> None:
            sink.write(f"{time.time() - began:.0f} s: {what}\n")

        done(f"prefix tree nodes: median {median(depths):.0f}, most {max(depths)}")
        for size in rng.sample(LONE, len(LONE)):
            ask([size])
        for count in BURSTS:
            ask([PROMPT] * count)
        done(f"{len(LONE)} completions alone, {len(BURSTS)} bursts")
        slots = [draw(size) for size in SLOTS]

        def drawn(rows: list) -> list[list[int]]:
            return [slots[slot][:cached] + draw(new) for slot, cached, new in rows]

        for slot in slots:
            send([slot], 1)
        done(f"{len(slots)} cached prompts")
        for beside, rows, tokens in calls:
            prompts = drawn(rows)
            if beside:
                running = pool.submit(send, drawn(beside), 60)
                time.sleep(rng.uniform(0.2, 0.7))
            send(prompts, tokens)
            if beside:
                running.result()
            if rng.random() < 0.15:  # the next finds a server that was idle for long
                time.sleep(0.5)
            new = sum(new for *_, new in rows)
            done(f"{len(beside)} beside {len(rows)} rows, {new} new tokens")
        for _ in range(DEEP):
            slot, (low, high) = draw(BEHIND[1]), BEHIND
            parts = [(i + rng.random()) / DEEP_CUTS for i in range(DEEP_CUTS)]
            places = [round(low * (high / low) ** part) for part in parts]
            send([slot], 1)
            for _ in range(LAST):
                send([slot[: rng.choice(places)] + draw(_spread(rng, *ALONE))], 3)
        done(f"{DEEP * LAST} prompts alone behind long contexts")


def _law(laws: str):
    """What prices a step by the step law in `laws`, or None where the law refuses it."""
    from compass.cost.resolver import CostRefused
    from compass.cost.shape import BatchView
    from compass.pricing.step.step_linear import StepLinearBackend, StepLinearLaw

    law = json.loads((Path(laws) / "step_linear.json").read_text())
    price = StepLinearBackend(StepLinearLaw(law)).price

    def priced(step: dict) -> float | None:
        batch = BatchView(step["requests"], graph_rows=step["graph_rows"])
        try:
            return price(batch).seconds
        except CostRefused:
            return None

    return priced


def _kind(step: dict) -> str:
    from compass.engines.sglang.laws import step_kind

    return step_kind(step["requests"], step.get("graph_rows"))


def ones(laws: str, *records: str) -> None:
    from compass.pricing.step import serve_record

    price, errors = _law(laws), {"one new token a request": [], "the others": []}
    for step in (s for r in records for s in serve_record.read(Path(r))["steps"]):
        if _kind(step) == "prefill" and "device_s" in step and (cost := price(step)):
            one = all(r.query_tokens == 1 for r in step["requests"])
            errors[list(errors)[not one]].append(cost / step["device_s"] - 1)
    for name, some in errors.items():
        told = "none"
        if len(some) > 1:
            low, *_, high = quantiles(some, n=10)
            told = f"p10 {low:+.1%}, median {median(some):+.1%}, p90 {high:+.1%}"
        print(f"prompt steps of {name}: {len(some)}, priced less timed {told}")


def tokenizer(model: str, laws: str, at: str) -> None:
    from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
        parallel_prompt_encode,
    )
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer
    from vllm_laws import host_law, state_term, texts

    from compass.pricing.step import serve_record
    from compass.pricing.step import step_linear_fit as fitting

    path, entry = host_law(laws, at)
    text, tok = texts(model), get_tokenizer(model)
    calls = defaultdict(lambda: defaultdict(list))
    beside = path.with_name("tokenizer_host.jsonl")
    serve_record.watch_host(beside, threading.get_native_id())

    def timed(call, given):
        began = time.perf_counter()
        got = call(given)
        return got, time.perf_counter() - began

    whole = partial(tok.encode, add_special_tokens=False)

    def pieces(prompt):
        return parallel_prompt_encode(tok, prompt, {"add_special_tokens": False})

    for tokens in ENCODED * 8:
        kind, encode = ("encode", whole) if tokens < SPLIT else ("encode_batch", pieces)
        lengths = [tokens] if tokens < SPLIT else [tokens - sum(REST), *REST]
        prompt = "<|im_end|>\n<|im_start|>user\n".join(map(text, lengths))
        ids, took = timed(encode, prompt)
        calls[kind][tokens].append((len(ids), took))

    def decoded(rows: int, tokens: int) -> float:
        """The median of a batch's decodes, each of new ids: they are microseconds,
        which one interrupt outlasts."""
        took = []
        for _ in range(DECODES):
            starts = random.sample(range(len(ids) - tokens), rows)
            batch = [ids[start : start + tokens] for start in starts]
            took.append(timed(tok.batch_decode, batch)[1])
        return median(took)

    for tokens in DECODED:
        calls["decode"][tokens] = [(tokens, decoded(1, tokens))]
    batches = [(rows, tokens) for rows in (2, 8, 64) for tokens in DECODED[:2]]
    took = [decoded(*batch) for batch in batches]
    x = [(1, rows, rows * tokens) for rows, tokens in batches]
    (fixed, row, each), _ = fitting._host_law(x, took, ("fixed", "rows", "tokens"))
    batch = {"fixed_s": fixed, "row_s": row, "tokens_per_s": 1 / each}
    for (_, rows, tokens), s in zip(x, took):
        off = (fixed + row * rows + each * tokens) / s - 1
        print(
            f"decode_batch of {rows} rows, {tokens} tokens: {1e6 * s:.1f} us, priced {off:+.1%}"
        )
    state_term(path, entry, tok, calls, {"decode_batch": batch})


def streams(file: str | Path) -> dict[str, dict]:
    """`vllm_laws.turns` of each number of streams of `file`, which `loops` wrote, if it did."""
    found: dict[str, dict] = {}
    for line in Path(file).read_text().splitlines() if Path(file).exists() else ():
        r = json.loads(line)
        key = r["stream"], -r["left"], r["inputs"], r["outputs"]
        told = {k: r[k] for k in ("from", "ttft", "decode")}
        found.setdefault(f"{r['streams']} streams", {})[key] = told
    return found


def _loads(run: Path) -> dict[str, dict]:
    """`vllm_laws.turns` of each load of the serve `run`, in the order they ran."""
    from vllm_laws import turns

    return {"conversation": turns(run)} | streams(run / "streams.jsonl")


def state(real: str, card: str) -> None:
    from vllm_laws import beside

    ran = _loads(Path(real)).items()
    theirs = {(name, *key): t for name, turns in ran for key, t in turns.items()}
    began = min(t["from"] for t in theirs.values())
    for at, ms in beside(card, theirs):
        print(f"KFD stopped its queues {ms} ms, {at - began:.1f} s into the loads")


def _steps(record: Path, dp: int, ran: list[dict]) -> list[dict]:
    """The launched steps of the DP rank `dp` in order, of `ran`, those of the serve
    `record`, each with what its lines alone
    hold: when it `launched`, how long that waited and when its result was `handed`; and
    when it `started` and its `end` on the device, by its own events, what it `took` there,
    as `_replay` takes it, and the end `before` it."""
    from compass.pricing.step import serve_record

    ran = [step for step in ran if step["dp"] == dp]
    engine, worker = (
        [line for line in serve_record._lines(record / name) if "step" in line]
        for name in (f"engine-dp{dp}.jsonl", f"worker-dp{dp}-0.jsonl")
    )
    out, end = [], float("-inf")
    for step, passed, launch in zip(ran, engine, worker):
        if step["requests"]:
            step |= {k: launch[k] for k in ("launched", "blocked_s")}
            if out and not launch["exposed"]:
                # The host waited for the step before, whose events miss a part of its time.
                last = out[-1]
                end = last["end"] = last["arrived"]
                last["took"] = end - last["started"], last["took"][1]
            step |= {"handed": passed["handed"], "before": end}
            # A graph's own seconds start with its launch, and hold the wait.
            wait = 0.0 if step.get("graph_rows") else step.get("W_graph", 0.0)
            step["started"] = max(step["launched"] + wait, end)
            end = step["end"] = min(
                step["started"] + step["elapsed_s"], step["arrived"]
            )
            step["took"] = end - step["started"], wait
            out.append(step)
    return out


def _replay(steps: list[dict], device, host) -> list[float]:
    """When each step's result would be handed over if the step took `device`'s seconds,
    after its wait for its first kernel on an idle card, and its pass `host`'s, by the
    simulated worker's sums: the steps are the same, and a pass starts as long after the
    one before it as in the serve."""
    from compass.pricing.step.serve_laws import charge

    launch_end = end = float("-inf")
    handed, posted = [], 0.0
    for i, step in enumerate(steps):
        # The pass before ended with the result it read, or else with its launch.
        last = i - 1 if i and steps[i - 1]["handed"] <= step["now"] else i - 2
        was, now = (steps[last]["handed"], handed[last]) if last >= 0 else (0.0, 0.0)
        if i and steps[i - 1]["launch_end"] > was:
            was, now = steps[i - 1]["launch_end"], launch_end
        E, W_launch, W_post = host(step)
        before, launched = end, now + step["now"] - was + E
        D, W_graph = device(step)
        launch_end, end = charge(launched, W_launch, D, before, W_graph)
        if len(handed) < i:  # this pass reads the step before
            handed.append(max(launch_end, before) + posted)
        posted = W_post
        after = steps[i + 1]["now"] if i + 1 < len(steps) else float("inf")
        if step["handed"] <= after:  # and one that launches nothing reads this one
            handed.append(end + posted)
    return handed


def metrics(turns: dict) -> list[float]:
    """The metrics a comparison grades, as `GRADED` names them, of `vllm_laws.turns`."""
    ran, (ttft, tpot) = turns.values(), ([], [])
    for (*_, outputs), t in turns.items():
        ttft.append(1e3 * t["ttft"])
        tpot.append(1e3 * t["decode"] / (outputs - 1))
    seconds = max(t["from"] + t["ttft"] + t["decode"] for t in ran)
    seconds -= min(t["from"] for t in ran)
    p90s = (
        quantiles(ms * 2 if len(ms) == 1 else ms, n=10, method="inclusive")[-1]
        for ms in (ttft, tpot)
    )
    return [*p90s, len(turns) / seconds, sum(key[-1] for key in turns) / seconds]


def grade(sim: str, *reals: str) -> None:
    from compass.tools.validate.runs import _grade

    if len(reals) < 3:
        sys.exit("grade: takes three real serves or more, spaced in time")
    ran = [streams(Path(run) / "streams.jsonl") for run in (sim, *reals)]
    asked = [{load: {*turns} for load, turns in run.items()} for run in ran]
    if not asked[0] or any(a != asked[0] for a in asked):
        sys.exit("grade: the runs' loops did not ask the same, or one has none")
    found = set()
    for load, turns in ran[0].items():
        print(f"{load}, {len(turns)} requests")
        for name, simulated, *real in zip(GRADED, *(metrics(run[load]) for run in ran)):
            told = _grade("end to end", real, simulated)
            found.add(told["verdict"])
            each = ", ".join(f"{r:.4g} ({simulated / r - 1:+.1%})" for r in real)
            print(f"{name:<16} simulated {simulated:.4g}; real, and its error: {each};")
            print(
                f"{'':<16} the serves differ by {told['spread']:.1%}, {told['verdict']}"
            )
    sys.exit(3 if "outside" in found else 4 if "ungradeable" in found else 0)


def _priced(steps: list[dict], laws: str) -> int:
    """Gives each of `steps` what `split` replays it by. Returns how many the step law
    refuses."""
    from compass.pricing.step import serve_laws

    price = _law(laws)
    host = json.loads((Path(laws) / "host.json").read_text())["laws"]
    refused = 0
    for step in steps:
        tokens = sum(r.query_tokens for r in step["requests"])
        s = serve_laws.seconds(host, _kind(step), tokens, len(step["requests"]))
        refused += (D := price(step)) is None
        step["D"] = step["took"] if D is None else (D, s.get("W_graph", 0.0))
        # The recorder's own seconds in a launch are the serve's, and no law's.
        launch = s["W_launch"] + step["read_s"]
        step["law"] = s["E"], launch, s["W_post"]
        step["law waiting"] = s["E"], launch + step["blocked_s"], s["W_post"]
        step["real"] = (
            step["launched"] - step["now"],
            step["launch_end"] - step["launched"],
            step["handed"] - step["arrived"],
        )
        # What of a launch's wait made each of these end late.
        D, wait = step["D"]
        ready = (  # the earlier step's result, and this step
            max(step["before"], step["launched"] + launch),
            max(step["before"], step["launched"] + wait) + D,
        )
        step["late"], step["lost"] = (
            max(0, min(step["blocked_s"], step["launch_end"] - at)) for at in ready
        )
    return refused


def _moved(server: SimpleNamespace, name: str, since: float, until: float) -> float:
    """How much longer `server` takes from `since` to `until` in its replay `name`, by the
    last result it handed over before each."""
    ends = (bisect_right(server.real, at) - 1 for at in (since, until))
    late = [server.moved[name][i] - server.real[i] if i >= 0 else 0.0 for i in ends]
    return late[1] - late[0]


def split(sim: str, stamped: str, laws: str) -> None:
    from compass.pricing.step import serve_record

    pair = [s for s in ("prefill", "decode") if (Path(stamped) / s).is_dir()]
    servers, replays = [], {
        "itself": ("took", "real"),
        "step law": ("D", "real"),
        "host law": ("D", "law waiting"),
        "no wait": ("D", "law"),
    }
    for side in pair or [""]:
        record = Path(stamped) / side
        ran = serve_record.read(record)["steps"]
        said = (record / "server.log").read_text()
        pool = int(re.search(r"max_total_num_tokens=(\d+)", said)[1])
        ranks = {step["dp"] for step in ran}
        for dp in sorted(ranks):
            steps = _steps(record, dp, ran)
            told = f"{side} " * bool(side) + f"DP rank {dp} " * (len(ranks) > 1)
            refused = _priced(steps, str(Path(laws) / side))
            print(
                f"{told}{len(steps)} steps; the {refused} the step law refuses keep their seconds"
            )
            moved = {
                name: _replay(steps, *map(itemgetter, taken))
                for name, taken in replays.items()
            }
            real = [step["handed"] for step in steps]
            servers.append(
                SimpleNamespace(
                    told=told, steps=steps, pool=pool, moved=moved, real=real
                )
            )
    prompts = servers[:1] if pair else servers  # those that run prompts
    rows = serve_record._lines(record / "host.jsonl")
    clock = median(row["time"] - row["at"] for row in rows)

    def took(key: tuple, turn: dict) -> tuple:
        """The server that ran the turn's prompt, and when it handed over its result."""
        first = turn["from"] + turn["ttft"] - clock
        ends = (
            (step["handed"], i)
            for i, server in enumerate(prompts)
            for step in server.steps
            if step["arrived"] <= first
            and any(
                r.context_tokens == key[-2] and not r.decode for r in step["requests"]
            )
        )
        end, i = max(ends)
        return servers[i], min(end, first)

    def warped(ran: dict, on: dict, name: str, alone: bool) -> dict:
        """The turns `ran`, each phase as much longer as the servers it is `on` take in
        their replays `name`. A stream, one where they ran `alone`, sends its next as long
        after an answer as it did."""
        out, last = {}, {}
        for key, t in ran.items():
            server, handed = on[key]
            times = accumulate((t["from"] - clock, t["ttft"], t["decode"]))
            began, first, ended = times
            ttft = t["ttft"] + _moved(server, name, began, handed)
            answers = servers[-1] if pair else server
            ttft += _moved(answers, name, handed, first)
            decode = t["decode"] + _moved(answers, name, first, ended)
            was, now = last.get(alone or key[0], (began, began))
            began += now - was
            last[alone or key[0]] = ended, began + ttft + decode
            out[key] = {"from": began, "ttft": ttft, "decode": decode}
        return out

    ours, theirs = (_loads(Path(run)) for run in (sim, stamped))
    for name, ran in theirs.items():
        asked, alone = ours[name], name == "conversation"
        on = {key: took(key, turn) for key, turn in ran.items()}
        m = {k: metrics(warped(ran, on, k, alone)) for k in replays}
        m |= {"real": metrics(ran), "sim": metrics(asked)}

        def less(a: str, b: str, m: dict = m) -> list[float]:
            return [x - y for x, y in zip(m[a], m[b])]

        table = {
            "simulated": m["sim"],
            "stamped serve": m["real"],
            "gap": less("sim", "real"),
            "  the step law": less("step law", "itself"),
            "  the host law": less("host law", "step law"),
            "  the launch's wait, unpriced": less("no wait", "host law"),
            "  the replay itself": less("itself", "real"),
            "  neither": less("sim", "no wait"),
        }
        print(f"\n{name}, {len(ran)} requests, {len(asked)} simulated")
        print(f"{'':<40}", *(f"{metric:>16}" for metric in GRADED))
        for row, values in table.items():
            print(f"{row:<40}", *(f"{value:>16.4g}" for value in values))
        first = min(t["from"] for t in ran.values()) - clock
        last = max(t["from"] + t["ttft"] + t["decode"] for t in ran.values()) - clock
        for server in servers:
            mine = [s for s in server.steps if first <= s["launched"] <= last]
            for what, told in (
                ("late", "results late behind a launch's wait"),
                ("lost", "steps ended late by their own launch's wait"),
            ):
                ms = [1e3 * s[what] for s in mine if s[what] > 1e-3]
                print(
                    f"{server.told}{told}: {len(ms)} of {len(mine)}, {sum(ms):.0f} ms, "
                    f"most {max(ms, default=0):.1f}"
                )
            slots, pool = (
                sum(r.query_tokens for s in mine for r in s["requests"]),
                server.pool,
            )
            print(
                f"{server.told}cache slots taken: {slots}, {slots / pool:.2f} of the pool's {pool}"
            )
            here = {key: turn for key, turn in ran.items() if on[key][0] is server}
            if alone and here:
                print(f"{server.told}prefix tree nodes: {_path(here, mine, clock)}")


def _path(ran: dict, steps: list[dict], clock: float) -> str:
    """The nodes of the prefix tree on the path of each request of the conversation
    `ran`, one after another on one branch: their median and most."""
    ends, depths = set(), []
    for (_, _, inputs, outputs), turn in ran.items():
        first = next(s for s in steps if s["launched"] >= turn["from"] - clock)
        [prompt] = first["requests"]
        cached = prompt.context_tokens - prompt.query_tokens
        ends = {end for end in ends if end < cached} | {cached, inputs + outputs} - {0}
        ends |= {*range(cached + CHUNK, inputs, CHUNK)}
        depths.append(len(ends))
    return f"median {median(depths):.0f}, most {max(depths)}"


if __name__ == "__main__":
    parts = {
        f.__name__: f for f in (loops, drive, ones, tokenizer, state, split, grade)
    }
    parts[sys.argv[1]](*sys.argv[2:])
