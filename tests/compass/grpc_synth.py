# SPDX-License-Identifier: MIT
"""A synthetic gRPC deployment record across two nodes, every cost in it
planted (`PLANT`), for `compass/pricing/step/fit/grpc_host.py`.

`write(out)` lays out what a gRPC `deploy.sh record` leaves:

- ``prefill0/`` and ``prefill1/`` on the P node, and ``decode/`` on the deploy
  node beside the router and the client. Each has a ``server.json`` and a
  ``steps/grpc.stamps`` with the lines `compass/engines/atom/run/grpc_stamps.py`
  writes.
- The router's ``router.stamps``, with the lines `atom/mesh/src/compass_stamps.rs`
  writes; its decode entries (``ent``) are stamped for one request in
  `ENT_EVERY`.
- ``clock_pairs.jsonl``: the P node's clock runs `OFFSET_NS` ahead of the
  deploy node's and drifts by `DRIFT`.
- The client's export and its aiperf raw records under ``artifacts/``.

A small event simulation on the deploy node's clock makes every time. Each
Session loop runs its slices one at a time. Its CPU clock advances by each
slice's own CPU, by its polling over wall time, and by the unstamped CPU it
owes a request and a flush. Then the P node's lines move onto the P node's
clock. `planted` gives the terms and hops the plants make, in the shapes
`grpc_host.fit` returns.

    python tests/compass/grpc_synth.py OUT [REQUESTS]
"""

import heapq
import itertools
import json
import sys
from pathlib import Path

import numpy as np

P_NODE, D_NODE = "10.9.0.1", "10.9.0.2"
#: The P node's clock less the deploy node's at `T0`, and its drift a ns.
OFFSET_NS, DRIFT = 3_000_000_000, 2e-6
T0 = 50_000_000_000
WALL = 1_796_000_000_000_000_000
ENT_EVERY = 8
TOKENS_PER_ENTRY = 3
#: The planted costs in ns, per prompt token where named so.
PLANT = {
    # A request's Session loop CPU.
    "recv": 20_000,
    "dser": 5_000,
    "adm": 50_000,
    "adm_per_token": 10,
    "send": 30_000,
    "structured": 60_000,
    "unstamped_per_request": 15_000,
    # The _preprocess job's wall.
    "prep": 100_000,
    "prep_per_token": 2,
    # A flush's loop CPU.
    "flush": 30_000,
    "flush_per_entry": 6_000,
    "ser_per_entry": 2_000,
    "unstamped_per_flush": 10_000,
    # The loop's polling, CPU ns a second of wall.
    "polling_per_s": 2_000_000,
    # The network.
    "client_to_router": 200_000,
    "router_to_p": 300_000,
    "router_to_d": 100_000,
    "p_to_router": 250_000,
    "d_to_router": 80_000,
    "router_to_client": 900_000,
    # The router: a body read to its prefill submit written; a relay's read to
    # its decode submit written; a decode message's read to its SSE written.
    "route": 1_500_000,
    "relay": 400_000,
    "relay_per_token": 5,
    "read": 60_000,
    # The engines.
    "prefill_step": 25_000_000,
    "prefill": 15_000_000,
    "prefill_per_token": 1_000,
    "decode_step": 4_000_000,
    "decode_steps": 6,
}
#: The client's gap between sends, ns, a quarter of the requests each.
GAPS = (30_000_000, 12_000_000, 60_000_000, 20_000_000)


def planted(tokens) -> dict:
    """The terms and hops `PLANT` makes, by side, in seconds; `tokens`, the
    prompts of the relays `router_s` is the p10 of."""
    p = {k: v * 1e-9 for k, v in PLANT.items()}
    relay = {
        "fixed_s": p["p_to_router"] + p["relay"] + p["router_to_d"],
        "per_token_s": p["relay_per_token"],
    }
    router_s = relay["fixed_s"] + relay["per_token_s"] * float(
        np.percentile(tokens, 10)
    )
    loop = {
        "grpc_intake": {
            "fixed_s": sum(
                p[k]
                for k in (
                    "recv",
                    "dser",
                    "adm",
                    "send",
                    "structured",
                    "unstamped_per_request",
                )
            ),
            "per_token_s": p["adm_per_token"],
        },
        "grpc_prep": {"fixed_s": p["prep"], "per_token_s": p["prep_per_token"]},
        "grpc_stream": {
            "per_flush_s": p["flush"] + p["unstamped_per_flush"],
            "per_entry_s": p["flush_per_entry"] + p["ser_per_entry"],
        },
    }
    stream_s = p["d_to_router"] + p["read"] + p["router_to_client"] - router_s
    return {
        "prefill": loop
        | {
            "hops": {
                "router_s": router_s,
                "router_in_s": p["d_to_router"],
                "admission_s": p["client_to_router"] + p["router_to_p"],
            },
            "grpc_relay": relay,
        },
        "decode": loop | {"hops": {"stream_s": stream_s}},
    }


def p_clock(t: int) -> int:
    """The P node's clock at `t` of the deploy node's."""
    return t + OFFSET_NS + round(DRIFT * (t - T0))


class Loop:
    """A Session loop: its slices one at a time, on its thread's CPU clock."""

    def __init__(self, thread: int):
        self.thread, self.free, self.tick = thread, 0, None
        self.cpu, self.owed = 1_000_000_000, 0

    def run(self, at: int, own: int, before: int = 0) -> tuple[int, int, int, int]:
        """A slice of `own` CPU ns asked at `at`, after `before` CPU ns run
        ahead of it (a deserializer): ``(start, end, cpu0, cpu1)``. Its polling
        since the last slice began and the unstamped CPU it owes are paid
        first."""
        begin = max(at, self.free)
        if self.tick is not None:
            self.cpu += PLANT["polling_per_s"] * (begin - self.tick) // 1_000_000_000
        self.tick = begin
        self.cpu += self.owed + before
        self.owed = 0
        start = begin + before
        cpu0 = self.cpu
        self.cpu += own
        self.free = start + own
        return start, self.free, cpu0, self.cpu


def _line(end, thread, kind, start, size, cpu1, cpu0, **keys) -> str:
    extras = "".join(f" {k}={'-' if v is None else v}" for k, v in keys.items())
    return f"{end} {thread} {kind} {start} {size} {cpu1} {cpu0}{extras}\n"


def write(
    out, requests: int = 4000, router_ses: int = 0, decode_node: str = D_NODE
) -> dict:
    """The synthetic record at `out`, `requests` requests sent `GAPS` apart;
    returns the graded requests' prompt tokens (``tokens``). The router numbers
    its Sessions from `router_ses`, as though that many of its attempts to
    open one had failed first. The decode instance's URLs name
    `decode_node`, its address on the deploy node."""
    out = Path(out)
    names = ("prefill0", "prefill1", "decode")
    urls = {
        n: (f"http://{node}:{8001 + k}", f"grpc://{node}:{9001 + k}")
        for k, (n, node) in enumerate(zip(names, (P_NODE, P_NODE, decode_node)))
    }
    lines = {n: [] for n in (*names, "router")}
    loops = {n: Loop(100 + k) for k, n in enumerate(names)}
    executor = {n: 200 + k for k, n in enumerate(names)}
    session_thread = {n: 300 + k for k, n in enumerate(names)}
    reads = dict.fromkeys(names, 0)  # messages each frontend read
    reader = dict.fromkeys(names, 0)  # when its reader began awaiting the next
    writes = dict.fromkeys(names, 1)  # messages each frontend wrote; Ready is 0
    written = dict.fromkeys(names, 0)  # messages the router wrote each
    eids = {n: itertools.count(1_000_000 * (k + 1)) for k, n in enumerate(names)}
    heap, order = [], itertools.count()
    finishing = {n: [] for n in names[:2]}  # prefill instance -> its step's done
    decoding = {}  # D eid -> request
    stepping = [False]

    def at(t, fn, *args):
        heapq.heappush(heap, (t, next(order), fn, args))

    def front(name, kind, s, e, size, c0, c1, thread=None, **keys):
        move = p_clock if name.startswith("prefill") else (lambda t: t)
        if keys.get("wait") is not None:
            keys["wait"] = move(keys["wait"])
        th = loops[name].thread if thread is None else thread
        lines[name].append(_line(move(e), th, kind, move(s), size, c1, c0, **keys))

    def router(kind, s, e, size, thread, **keys):
        c0 = 5_000_000 + s % 1_000_000 if thread != 11 else -1
        c1 = c0 + e - s if c0 >= 0 else -1
        lines["router"].append(_line(e, thread, kind, s, size, c1, c0, **keys))

    lines["router"].append(
        _line(
            T0 - 2 * 10**9,
            1,
            "start",
            T0 - 2 * 10**9,
            0,
            900,
            900,
            v=1,
            pid=7,
            wall_ns=WALL,
            ent_every=ENT_EVERY,
            workers=8,
            prepare=4,
            queue=64,
        )
    )
    for name in names:  # the router opens one Session to each instance
        s, e, c0, c1 = loops[name].run(T0 - 10**9, 0)
        front(name, "open", s, s, 0, c0, c0, ses=0, win=64)
        s, e, c0, c1 = loops[name].run(e, 3_000)
        front(name, "write", s, e, 40, c0, c1, ses=0, msg=0, type="ready", ser=3_000)
        hop = PLANT["p_to_router" if name != "decode" else "d_to_router"]
        router(
            "open",
            e + hop,
            e + hop,
            0,
            session_thread[name],
            inst=urls[name][1],
            ses=router_ses,
        )
        router(
            "rd",
            e + hop,
            e + hop + 5_000,
            40,
            session_thread[name],
            inst=urls[name][1],
            ses=router_ses,
            msg=0,
            type="ready",
            n=0,
        )
        s, e, c0, c1 = loops[name].run(e + 200_000, 40_000)
        front(name, "rpc", s, e, 0, c0, c1, m="GetServerInfo", slice=0)
        reader[name] = e

    def body(now, q):
        b = now
        router(
            "body",
            b,
            b + 20_000,
            q["bytes"],
            11,
            req=q["req"],
            path="/v1/chat/completions",
            xrid=q["xrid"],
        )
        router(
            "prep",
            b + 100_000,
            b + 400_000,
            q["tokens"],
            12,
            req=q["req"],
            rid=q["rid"],
        )
        for k, (leg, name) in enumerate((("prefill", q["p"]), ("decode", "decode"))):
            c = b + 500_000 + 400_000 * k
            router(
                "pso",
                c,
                c + 400_000,
                0,
                11,
                req=q["req"],
                rid=q["rid"],
                inst=urls[name][1],
                leg=leg,
                rpc=1,
            )
            hop = PLANT["router_to_p" if leg == "prefill" else "router_to_d"]
            at(c + hop, structured, name)
        router("resp", b, b + 1_400_000, 0, 11, req=q["req"], rid=q["rid"], st=200)
        at(b + PLANT["route"], submit, q, q["p"])

    def structured(now, name):
        s, e, c0, c1 = loops[name].run(now, PLANT["structured"])
        front(name, "rpc", s, e, 0, c0, c1, m="PrepareStructuredOutput", slice=0)

    def submit(now, q, name):
        """The router's submit of `q` to `name` written at `now`."""
        msg = written[name]
        written[name] += 1
        router(
            "sub",
            now - 60_000,
            now - 40_000,
            q["tokens"],
            12,
            req=q["req"],
            rid=q["rid"],
            inst=urls[name][1],
            ses=router_ses,
            seq=q["i"] % 64,
            leg="prefill" if name != "decode" else "decode",
        )
        router(
            "wr",
            now - 30_000,
            now,
            4 * q["tokens"],
            session_thread[name],
            inst=urls[name][1],
            ses=router_ses,
            msg=msg,
            type="submit",
            n=1,
            seqs=q["i"] % 64,
        )
        hop = PLANT["router_to_p" if name != "decode" else "router_to_d"]
        at(now + hop, recv, q, name)

    def recv(now, q, name):
        loop, msg = loops[name], reads[name]
        reads[name] += 1
        s, e, c0, c1 = loop.run(now, PLANT["recv"], before=PLANT["dser"])
        front(
            name,
            "recv",
            s,
            e,
            4 * q["tokens"],
            c0,
            c1,
            ses=0,
            msg=msg,
            type="submit",
            n=1,
            tok=q["tokens"],
            bad=0,
            wait=reader[name],
            dser=PLANT["dser"],
        )
        reader[name] = e
        eid = next(eids[name])
        role = "D" if name == "decode" else "P"
        s, e, c0, c1 = loop.run(e, PLANT["adm"] + PLANT["adm_per_token"] * q["tokens"])
        front(
            name,
            "adm",
            s,
            e,
            q["tokens"],
            c0,
            c1,
            ses=0,
            msg=msg,
            seq=q["i"] % 64,
            eid=eid,
            rid=q["rid"],
            role=role,
            xfer=f"x{q['i']}",
            dp=None,
            chain=1,
        )
        wall = PLANT["prep"] + PLANT["prep_per_token"] * q["tokens"]
        front(
            name,
            "prep",
            e,
            e + wall,
            q["tokens"],
            7_000_000,
            7_000_000 + wall // 2,
            thread=executor[name],
            eid=eid,
        )
        at(e + wall, send, q, name, eid)

    def send(now, q, name, eid):
        loop = loops[name]
        s, e, c0, c1 = loop.run(now, PLANT["send"])
        front(name, "send", s, e, q["tokens"], c0, c1, eid=eid, slice=1)
        loop.owed += PLANT["unstamped_per_request"]
        if name == "decode":
            q["steps"] = 0
            decoding[eid] = q
            if not stepping[0]:
                stepping[0] = True
                step_ns = PLANT["decode_step"]
                at(e - e % step_ns + step_ns, step)
            return
        ready = e + PLANT["prefill"] + PLANT["prefill_per_token"] * q["tokens"]
        step_ns = PLANT["prefill_step"]
        boundary = ready - ready % step_ns + step_ns
        if not finishing[name] or finishing[name][-1][0] != boundary:
            at(boundary, prefilled, name, boundary)
        finishing[name].append((boundary, q, eid))

    def flush(name, post, entries, items):
        """One Session.flush of `entries` StreamBatch entries and `items`
        Completions items (each (q, eid, kv)): each message's (msg, write end,
        type, its requests)."""
        loop = loops[name]
        count = len(entries)
        own = PLANT["flush"] + PLANT["flush_per_entry"] * (count + len(items))
        s, e, c0, c1 = loop.run(post + 20_000, own)
        kinds = [k for k, held in (("stream", entries), ("completions", items)) if held]
        first = writes[name]
        writes[name] += len(kinds)
        loop.owed += PLANT["unstamped_per_flush"]
        front(
            name,
            "flush",
            s,
            e,
            count,
            c0,
            c1,
            ses=0,
            tok=TOKENS_PER_ENTRY * count,
            done=len(items),
            rej=0,
            msg=first,
            msgs=len(kinds),
            post=post,
            thr=999,
        )
        for q, eid, kv in items:
            front(
                name,
                "done",
                e,
                e,
                0,
                c1,
                c1,
                ses=0,
                msg=first + len(kinds) - 1,
                seq=q["i"] % 64,
                eid=eid,
                rid=q["rid"],
                why="stop",
                kv=kv,
                xfer=f"x{q['i']}",
            )
        out_msgs, t = [], e
        for m, kind in enumerate(kinds, first):
            held = entries if kind == "stream" else [q for q, _, _ in items]
            ser = PLANT["ser_per_entry"] * len(held)
            s, t, c0, c1 = loop.run(t, ser)
            front(
                name,
                "write",
                s,
                t,
                100 * len(held),
                c0,
                c1,
                ses=0,
                msg=m,
                type=kind,
                ser=ser,
            )
            out_msgs.append((m, t, kind, held))
        return out_msgs

    def prefilled(now, name, boundary):
        items = [(q, eid, 1) for b, q, eid in finishing[name] if b == boundary]
        finishing[name] = [f for f in finishing[name] if f[0] != boundary]
        [(msg, w_end, _, held)] = flush(name, now, [], items)
        r0 = w_end + PLANT["p_to_router"]
        router(
            "rd",
            r0,
            r0 + 20_000,
            300,
            session_thread[name],
            inst=urls[name][1],
            ses=router_ses,
            msg=msg,
            type="completions",
            n=len(held),
            tok=0,
            seqs=",".join(str(q["i"] % 64) for q in held),
        )
        for q in held:
            router(
                "pcomp",
                r0 + 30_000,
                r0 + 90_000,
                600,
                12,
                req=q["req"],
                rid=q["rid"],
                inst=urls[name][1],
                ses=router_ses,
                seq=q["i"] % 64,
                msg=msg,
            )
            at(
                r0 + PLANT["relay"] + PLANT["relay_per_token"] * q["tokens"],
                submit,
                q,
                "decode",
            )

    def step(now):
        live = list(decoding.items())
        if not live:
            stepping[0] = False
            return
        last = [
            (q, eid, 0) for eid, q in live if q["steps"] == PLANT["decode_steps"] - 1
        ]
        entries = [q for _, q in live]
        for m, w_end, kind, held in flush("decode", now, entries, last):
            r0 = w_end + PLANT["d_to_router"]
            router(
                "rd",
                r0,
                r0 + 15_000,
                100 * len(held),
                session_thread["decode"],
                inst=urls["decode"][1],
                ses=router_ses,
                msg=m,
                type=kind,
                n=len(held),
                tok=TOKENS_PER_ENTRY * len(held) if kind == "stream" else 0,
                seqs="-",
            )
            sse = r0 + PLANT["read"]
            for q in held:
                if kind == "stream":
                    q["chunks"].append(sse + PLANT["router_to_client"])
                if q["req"] % ENT_EVERY == 0:
                    router(
                        "ent",
                        r0 + 20_000,
                        sse,
                        TOKENS_PER_ENTRY,
                        13,
                        req=q["req"],
                        rid=q["rid"],
                        inst=urls["decode"][1],
                        ses=router_ses,
                        msg=m,
                        type="stream" if kind == "stream" else "done",
                        ev=int(kind == "stream"),
                        B=200,
                    )
        for eid, q in live:
            q["steps"] += 1
            if q["steps"] == PLANT["decode_steps"]:
                q["end"] = q["chunks"][-1] + 50_000
                router(
                    "end",
                    q["send"] + PLANT["client_to_router"],
                    q["end"] - 50_000,
                    0,
                    11,
                    req=q["req"],
                    rid=q["rid"],
                    ev=PLANT["decode_steps"] + 1,
                    B=1400,
                    status=200,
                )
                del decoding[eid]
        at(now + PLANT["decode_step"], step)

    sent = []
    t = T0
    for i in range(requests):
        tokens = 1_000 + (i * 7_919) % 9_000
        q = {
            "i": i,
            "req": i + 1,
            "rid": f"chatcmpl-{i:06x}",
            "xrid": f"x-{i}",
            "tokens": tokens,
            "bytes": 4 * tokens + 500,
            "p": f"prefill{i % 2}",
            "send": t,
            "chunks": [],
        }
        sent.append(q)
        at(t + PLANT["client_to_router"], body, q)
        t += GAPS[min(4 * i // requests, len(GAPS) - 1)]
    while heap:
        t, _, fn, args = heapq.heappop(heap)
        fn(t, *args)

    for name in names:
        s, _, c0, _ = loops[name].run(loops[name].free + 10**9, 0)
        front(
            name,
            "close",
            s,
            s,
            0,
            c0,
            c0,
            ses=0,
            **{"in": reads[name], "out": writes[name]},
        )
        steps = out / name / "steps"
        steps.mkdir(parents=True, exist_ok=True)
        (steps / "grpc.stamps").write_text("".join(lines[name]))
        url, grpc = urls[name]
        (out / name / "server.json").write_text(
            json.dumps({"url": url, "grpc_url": grpc})
        )
    (out / "router.stamps").write_text("".join(lines["router"]))
    last = max(q["end"] for q in sent) + 5 * 10**9
    pairs = [
        {"node": P_NODE, "mono_ns": m, "offset_ns": p_clock(m) - m, "error_ns": 20_000}
        for m in range(T0 - 5 * 10**9, last, 10 * 10**9)
    ]
    (out / "clock_pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    art = out / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    warm = requests // 10
    raw, graded = [], {}
    for q in sent:
        phase = "warmup" if q["i"] < warm else "profiling"
        if phase == "profiling":
            graded[q["rid"]] = {"trace": "synth", "sampling": {}}
        data = json.dumps({"id": q["rid"], "object": "chat.completion.chunk"})
        chunks = [
            {"perf_ns": c, "packets": [{"name": "data", "value": data}]}
            for c in q["chunks"]
        ]
        chunks.append(
            {"perf_ns": q["end"], "packets": [{"name": "data", "value": "[DONE]"}]}
        )
        meta = {
            "x_request_id": q["xrid"],
            "benchmark_phase": phase,
            "request_start_ns": q["send"] + WALL,
            "request_end_ns": q["end"] + WALL,
        }
        raw.append(
            {
                "metadata": meta,
                "start_perf_ns": q["send"],
                "status": 200,
                "responses": chunks,
            }
        )
    (art / "profile_export_raw.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in raw)
    )
    (art / "client_run.json").write_text(json.dumps({"requests": graded}))
    return {"tokens": [q["tokens"] for q in sent if q["rid"] in graded]}


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
