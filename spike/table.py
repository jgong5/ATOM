# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6016: table.py DIR prints the tables of step.py's map, alone, mix, grid and step .jsonl in DIR."""
import ast, collections, json, statistics, sys

import numpy as np

LAYERS, HEADS, BLOCK = 36, 32, 128
rows = {m: [json.loads(l) for l in open(f"{sys.argv[1]}/{m}.jsonl")] for m in ("map", "alone", "mix", "grid", "step")}

print("engines that run one request's groups, by requests in the launch:", " ".join(f"{r[0]}:{r[1]}" for r in rows["map"]))
print("the busiest compute unit's key tiles over its engine's mean:", " ".join(f"{r[0]}:{r[2]:.2f}" for r in rows["map"]))

steps = collections.defaultdict(list)
for v, p, d, ms, after in rows["step"]: steps[v, tuple(p), d].append((collections.Counter(ms), after))
def med(k, f): return statistics.median(f(ms) for ms, _ in steps[k])
A, B = ("vllm", (9000,), 6), ("vllm", (9000,), 7)
alone = {tuple(r[:-1]): r[-1] for r in rows["alone"] if r[0] != "kernels of"}
products = {T: LAYERS * sum(alone["product", w, T] for w in ("qkv", "o", "gate_up", "down")) for T in (9006, 9007)}
print("\nms a step, traced: 9006 rows, 9007 rows, difference | the operator alone, 36 layers: the same")
names = sorted({n for k in (A, B) for ms, _ in steps[k] for n in ms}, key=lambda n: -med(B, lambda ms: ms[n]))
timed = {"_fwd_kernel": [LAYERS * alone["vllm", "decode rows", d] for d in (6, 7)], "products": [products[9006], products[9007]]}
for n in names:
    a, b = (med(k, lambda ms: ms[n]) for k in (A, B))
    if b > 0.5: print(f"{n:32} {a:8.1f} {b:8.1f} {b - a:8.1f}", "| {:8.1f} {:8.1f} {:8.1f}".format(*timed[n], timed[n][1] - timed[n][0]) if n in timed else "")
print("all kernels {:30.1f} {:8.1f}".format(*(med(k, lambda ms: sum(ms.values())) for k in (A, B))))

print("\nprompts + decode rows: rows, requests | ms a step, attention, products | with the launch axes swapped | the next, decode only, and its attention")
for v, p, d in sorted(steps):
    if v == "vllm":
        cells = [[med((w, p, d), f) for f in (lambda ms: sum(ms.values()), lambda ms: ms["_fwd_kernel"], lambda ms: ms["products"])] for w in ("vllm", "swapped")]
        after = [statistics.median(f(a) for _, a in steps[v, p, d]) for f in (lambda a: sum(a.values()), lambda a: sum(x for n, x in a.items() if "paged_attention" in n))]
        print(f"{str(list(p)):38} +{d:2}: {sum(p) + d:5} {len(p) + d:2} |", *("{:6.0f} {:6.0f} {:5.0f} |".format(*c) for c in cells), "{:5.1f} {:4.2f}".format(*after))

print("\nattention alone, ms a launch, 0 to 15 decode rows")
for v in ("vllm", "swapped"):
    for kind in ("decode rows", "9007 rows"): print(f"{v:8}{'9000 + them' if kind == 'decode rows' else '9007 in all':12}", *(f"{alone[v, kind, d]:.1f}" for d in range(16)))
    for lo, hi in ((640, 703), (8937, 9000)):
        x = [alone[v, "query rows, 8 requests", n] for n in range(lo, hi + 1)]
        print(f"{v:8}8 requests, queries of {lo} to {hi}: {min(x):.2f} to {max(x):.2f}")
print("products alone, ms a layer, least to most:", "; ".join(f"{w} " + ", ".join(f"{min(x):.2f} to {max(x):.2f} at {r[0]}-{r[-1]}" for r in (range(672, 736), range(8976, 9040)) for x in [[alone['product', w, n] for n in r]]) for w in ("qkv", "o", "gate_up", "down")))

print("\nproducts over the 128-row sweep, us a row by the solution that ran (its first two groups of sizes), over 2048 rows")
kinds = collections.defaultdict(list)
for _, _, w, n, ran in (r for r in rows["alone"] if r[0] == "kernels of"):
    if n > 2048: kinds[w, " + ".join("_".join(p for p in k.split("_") if p[:2] in ("MT", "WG")) for k in ran)].append((n, 1e3 * alone["product sweep", w, n] / n))
for (w, k), x in sorted(kinds.items()): print(f"{w:8}{k:44}{len(x):4} sizes, {min(n for n, _ in x)} to {max(n for n, _ in x)} rows: {min(u for _, u in x):.2f} to {max(u for _, u in x):.2f}")


def tiles(requests, every=True):
    """(own, cached) key tiles by shader engine. A tile past a prompt's end reads no own keys, but still reads the whole context
    (`_fwd_kernel` leaves early only for one-token rows), so a context is read by the longest query's tiles; every=False: by the prompt's own."""
    work, longest = np.zeros((16, 2)), max(-(-q // BLOCK) for q, _ in requests)
    for i, (q, ctx) in enumerate(requests):
        for m in range((longest if every else -(-q // BLOCK)) if q > 1 else 0):
            for h in range(HEADS): work[(i + len(requests) * (h + HEADS * m)) % 16] += (m + 1 if m * BLOCK < q else 0, ctx / BLOCK)
    return work


def busiest(works, price): return np.array([max(w, key=lambda e: e @ price) for w in works])


def three(e): return "{:5.1f}% {:5.1f}% {:5.1f}%".format(*np.percentile(100 * np.abs(e), (50, 90, 100)))


launch = {tuple(map(tuple, r)): ms for kind, r, ms in rows["grid"] if kind == "grid"}
print("\nattention alone, ms a launch, one prompt of so many 128-token tiles (down) on so many cached (across)")
for ones, on in ((0, 16), (15, 1)):
    print(f"{ones} one-token rows, {on} engines:", *(f"{c:7}" for c in (0, 8, 16, 28, 40, 55)))
    for q in (4, 8, 16, 28, 40, 55, 70): print(f"{q:32}", *(f"{launch[((1, 0),) * ones + ((128 * q, 128 * c),)]:7.2f}" for c in (0, 8, 16, 28, 40, 55) if q + c <= 70))
print("13 tiles on 0, 16, 28, 54 cached beside a prompt of 16, 40, 70 tiles, 2 requests:", "; ".join(" ".join(f"{launch[(1664, 128 * c), (128 * o, 0)]:.2f}" for c in (0, 16, 28, 54)) for o in (16, 40, 70)))

def prices(launches):
    """(own, cached) ms a key tile by the least squares fit of (tiles, ms) launches."""
    p, (works, ms) = np.ones(2), zip(*launches)
    for _ in range(9):  # the busiest engine depends a little on the price
        p = np.linalg.lstsq(busiest(works, p) / np.array(ms)[:, None], np.ones(len(ms)), rcond=None)[0]
    return p


def divides(requests): return 16 % len(requests) == 0  # then no returning row lies between an engine's groups, and its compute units share evenly


print("\nattention's price: ms = the busiest engine's own tiles x a + its cached tiles x b, fitted on the grid's launches of 1 ms or more")
for label, every, split in (("a context read by its prompt's own tiles, two prices", False, divides), ("a context read by every tile of the launch, one price", True, lambda r: None),
                            ("a context read by every tile of the launch, two prices", True, divides)):
    known = [(kind, split(r), tiles(r, every), ms) for kind, r, ms in rows["grid"] if ms >= 1]
    price = {c: prices([(w, ms) for kind, d, w, ms in known if kind == "grid" and d == c]) for c in {d for _, d, _, _ in known}}
    print(f"{label}:", "; ".join({True: "requests divide 16, ", False: "others, ", None: ""}[c] + "a {:.2f} us, b {:.2f} us".format(*1e3 * p) for c, p in price.items()))
    for kind in ("grid", "random"):
        e = [busiest([w], price[d])[0] @ price[d] / ms - 1 for k, d, w, ms in known if k == kind]
        print(f"    error over {len(e)} {kind} launches, p50, p90, most: {three(e)}")

# the step's other kernels, on the line through the traced steps of 736 and 9006 rows
small, large = (med(k, lambda ms: sum(ms.values()) - ms["_fwd_kernel"] - ms["products"]) for k in (("vllm", (700,), 36), A))
slope = (large - small) / (9006 - 736)
def sweep(T): return LAYERS * sum(alone["product sweep", w, -(-T // 128) * 128] for w in ("qkv", "o", "gate_up", "down"))
print(f"\n#5984's steps from operators timed alone; the other kernels {small - 736 * slope:.1f} ms + {1e3 * slope:.1f} us a row\nrecorded ms, requests, prompts | attention, products, sum | sum over recorded | with the prompts in the scheduler's order | attention by its price from the grid")
other, X, W, y, sums, fixed, priced, swept = {tuple(map(str, r[1:4])): r for r in rows["mix"] if r[0] == "scheduler order"}, [], [], [], [], [], [], []
for _, ms, n, p, att, prod in (r for r in rows["mix"] if r[0] == "steps"):
    ps = sorted((q if isinstance(q, tuple) else (q, 0) for q in ast.literal_eval(p)))
    T = sum(q for q, _ in ps) + n - len(ps)
    rest = small + slope * (T - 736)
    launched = [(1, 0)] * (n - len(ps)) + ps
    k = price[divides(launched)]
    W.append(busiest([tiles(launched)], k)[0])
    priced.append(LAYERS * W[-1] @ k + prod + rest)
    swept.append(priced[-1] - prod + sweep(T))
    print(f"{ms:5} {n:3} {p:40} | {att:5.0f} {prod:5.0f} {att + prod + rest:5.0f} | {(att + prod + rest) / ms - 1:+6.1%} | {(other[str(ms), str(n), p][4] + prod + rest) / ms - 1:+6.1%} | {priced[-1] / ms - 1:+6.1%}")
    X.append((1, T, sum(q * q for q, _ in ps), sum(q * c for q, c in ps), n - len(ps)))
    y.append(ms); sums.append(att + prod + rest); fixed.append(prod)
X, y, sums, fixed, priced, swept = (np.array(v, float) for v in (np.hstack((X, W)), y, sums, fixed, priced, swept))


def held(columns, known):
    """Each step's relative error under the least squares fit of the others."""
    F, out = X[:, columns] / X[:, columns].max(0), []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        c = np.linalg.lstsq(F[m] / y[m, None], (y - known)[m] / y[m], rcond=None)[0]
        out.append((F[i] @ c + known[i]) / y[i] - 1)
    return np.array(out)


print("\nabsolute error over those steps: p50, p90, most | most over the five with cached tokens")
cached = X[:, 3] > 0
for label, e in (("held out, a fit of the other steps on #5986's columns (rows, query squares, query x cached, decode rows)", held([0, 1, 2, 3, 4], 0 * y)),
                 ("held out, the same with the busiest engine's tiles for the squares and the product", held([0, 1, 5, 6, 4], 0 * y)),
                 ("held out, those tiles and the rows, the products timed alone at the step's rows", held([0, 1, 5, 6], fixed)),
                 ("no recorded step used: attention by its price from the grid, products timed alone at the step's rows", priced / y - 1),
                 ("no recorded step used: the same, products read from the 128-row sweep at the next size up", swept / y - 1),
                 ("not held out: attention and products timed alone at the step's own shape", sums / y - 1)):
    print(f"{label:106}", three(e), f"| {100 * np.abs(e[cached]).max():5.1f}%")
