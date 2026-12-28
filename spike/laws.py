"""Spike #6481: step laws whose attention columns name no kernel, beside the present ones.

laws.py decode|prompts|vllm RECORDS   the errors of both laws, by load, graph and column
laws.py write RECORDS OUT             the generic laws' operators, for the fit commands
laws.py serves RECORDS OUTS           simulated serves OUTS/{sg,vl}_LAW beside the real ones

RECORDS holds #6143's and the later spikes' records. Runs on a copy of the tree that
`hook.py` changed.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compass.cost.shape import RequestShape
from compass.pricing.step import serve_fit, serve_record
from compass.pricing.step import step_linear as law
from compass.pricing.step import step_linear_fit as fitting

R = Path(sys.argv[2])
SG_OPS = R / "d6272/rec/operators.json"
VL_OPS = R / "d6481/laws/vl_operators.json"
#: The loads that fit, then those that grade: the plan on the issue.
SERVES = {
    61431: "d6143/rec/fit.jsonl",
    61432: "d6143/rec/check.jsonl",
    61433: "d6143/rec/second.jsonl",
    61434: "d6162/rec/third.jsonl",
    62184: "d6218/rec/fourth.jsonl",
    62521: "d6252/rec/fifth.jsonl",
    62724: "d6272/rec/serve/sixth.jsonl",
}
SG_FIT, SG_GRADE = (61431, 61432, 61433), (61434, 62184, 62521, 62724)
VL = {
    "5988": "d5988b/run/run/record",
    "60921": "d6092/res/rec/first",
    "60922": "d6092r2/res/rec/second",
    "5988, first": "d5988/run/run/record",
}
SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 40)
PLAIN = fitting._fit_vector
#: DROPS=0 keeps every step in a fit, as the present form does: `_solve` drops outliers.
DROPS = os.environ.get("DROPS") != "0"


def with_products(steps, vector, routing):
    """`_fit_vector` where a vector's `products` are seconds at a coefficient of 1,
    so `_rowmod` chooses beside timed products by its own rule."""
    names = list(vector["coefficients"])
    if "products" not in names:
        if DROPS:
            return PLAIN(steps, vector, routing)
        names = [*names, "products"]
    x = np.array([fitting._counts(vector, routing, s[0][2], *s[0][5:]) for s in steps])
    if x.shape[1] < len(names):  # no products: none are added, and none returned
        x = np.pad(x, ((0, 0), (0, 1)))
    at, y = names.index("products"), np.array([s[0][3] for s in steps])
    free = [n for n in names if n != "products"]
    solved = fitting._solve(
        np.delete(x, at, 1).astype(float), y, free, x[:, at], drops=DROPS
    )
    if "products" in vector["coefficients"]:
        solved["coef"] = np.insert(solved["coef"], at, 1.0)
    return solved


fitting._fit_vector = with_products


def row(cell, counts, seconds, at=0, ctx=()):
    return [(cell, "", tuple(counts), seconds, at, tuple(ctx), None, 0, 0)]


def solve(steps, names, k=None):
    vector = {"coefficients": [*names, *["rowmod"] * bool(k)]} | (
        {"rowmod": k} if k else {}
    )
    return vector, fitting._fit_vector(steps, vector, None)


def errors(steps, vector, coef):
    x = [fitting._counts(vector, None, s[0][2], *s[0][5:]) for s in steps]
    return np.array(x) @ coef / np.array([s[0][3] for s in steps]) - 1


def told(e):
    e = 100 * np.asarray(e)
    p50, p90 = np.percentile(abs(e), (50, 90))
    return f"{p50:.2f} / {p90:.2f} / {e[abs(e).argmax()]:+.1f}"


def whys(steps, names, rung):
    """What `_rowmod` read of each k it refused: the MAD, the mean one of its shuffles,
    and each load's held-out p50 without the column and with it."""
    p50 = lambda v: [
        100 * p for _, p in fitting._max_affine_folds(steps, v, None).values()
    ]
    without, out, k = p50(solve(steps, names)[0]), [], 2
    while k <= rung:
        vector, solved = solve(steps, names, k)
        rng, mads = np.random.default_rng(0), []
        for _ in range(fitting.ROWMOD_SHUFFLES):
            moved = [
                [(*r[:5], rng.permutation(r[5]), *r[6:]) for r in s] for s in steps
            ]
            mads.append(solve(moved, names, k)[1]["mad"])
        held = " ".join(f"{a:+.2f}>{b:+.2f}" for a, b in zip(without, p50(vector)))
        out.append(
            f"k={k} {100 * solved['mad']:.2f} shuffled {100 * np.mean(mads):.2f} p50 {held}"
        )
        k *= 2
    return "; ".join(out)


def choose(steps, names, rung):
    """`_rowmod`'s k on the loads with its 100 steps, and what it saw."""
    count = defaultdict(int)
    for s in steps:
        count[s[0][0]] += 1
    enough = [s for s in steps if count[s[0][0]] >= fitting.ROWMOD_CELL_STEPS]
    if len({s[0][0] for s in enough}) < 2:
        return None, "undecided: loads and steps " + str(dict(count))
    vector, base = solve(enough, names)
    got = fitting._rowmod(enough, rung, vector, base, 0, None, None)
    if got is None:
        return None, f"no k: MAD {100 * base['mad']:.2f}%; " + whys(enough, names, rung)
    k, solved, seen = got
    return k, (
        f"k={k}: MAD {100 * base['mad']:.2f}% to {100 * solved['mad']:.2f}%, shuffled "
        f"{100 * seen['shuffled_mad']:.2f}%, held-out loads' p50 "
        + str(
            {c: [round(100 * p, 2) for p in v] for c, v in seen["held_out_p50"].items()}
        )
    )


def sglang_serve(seed):
    for r in map(json.loads, open(R / SERVES[seed])):
        if r["how"] == "graph" and not r["stopped"] and r["launch_ms"] < 2:
            ctx = r["contexts"]
            size = min(s for s in SIZES if s >= len(ctx))
            yield size, ctx, (r["ms"]["run-end"] + r["ms"]["end-done"]) / 1e3


def mixed(steps):
    """The present form's fit of [rows of `MIXED`]: its two timed columns are seconds."""
    return fitting._fit_steps(
        steps, list(law.MIXED), lambda r: r[2], drops=False, given=2
    )["coef"]


def decode():
    ops = law.Operators(json.load(open(SG_OPS))["operators"])
    generic, present = defaultdict(list), defaultdict(list)
    for seed in SERVES:
        for i, (n, ctx, s) in enumerate(sglang_serve(seed)):
            views = [RequestShape(1, c, True) for c in ctx]
            counts = (1, sum(ctx), n * max(ctx) - sum(ctx))
            generic[seed, n].append(row(seed, counts, s, i, ctx))
            present[seed, n].append(row(seed, ops.decode_counts(views, n), s, i, ctx))
    pool = lambda d, seeds, sizes: [s for a in seeds for n in sizes for s in d[a, n]]
    walk = mixed(pool(present, SG_FIT, SIZES))
    print("present", walk)
    all_errors, ks = defaultdict(list), {}
    for n in SIZES:
        fit = pool(generic, SG_FIT, [n])
        ks[n], why = choose(fit, law.DECODE, n) if n > 1 else (None, "one row")
        print(f"\ngraph {n}, {len(fit)} fitting steps, {why}")
        for seed in SG_GRADE:
            for name, k in (
                ("walk", 0),
                ("ATOM's columns", None),
                ("with rowmod", ks[n]),
            ):
                if name == "walk":
                    vector, coef, test = (
                        {"coefficients": law.MIXED},
                        walk,
                        present[seed, n],
                    )
                else:
                    (vector, solved), test = solve(fit, law.DECODE, k), generic[seed, n]
                    coef = solved["coef"]
                if test:
                    e = errors(test, vector, coef)
                    all_errors[name, seed].extend(e)
                    all_errors[name, "all"].extend(e)
                    all_errors[name, f"graph {n}"].extend(e)
    print("\n| | Steps | " + " | ".join(dict.fromkeys(n for n, _ in all_errors)) + " |")
    for where in dict.fromkeys(w for _, w in all_errors):
        got = [e for (_, w), e in all_errors.items() if w == where]
        print(f"| {where} | {len(got[0])} | " + " | ".join(map(told, got)) + " |")
    return ks


PROMPT = ("step", "tokens", "query_square", "query_cached")
FORMS = {
    "ATOM's": PROMPT,
    "+rows": (*PROMPT, "rows"),
    "+padding": (*PROMPT, "padding"),
    "+rows+padding": (*PROMPT, "rows", "padding"),
    # Added after the plan, so never picked: ATOM's own `history`, Sum (N_KV - N_Q).
    "+history": (*PROMPT, "history"),
    "+rows+history": (*PROMPT, "rows", "history"),
}
PLANNED = tuple(FORMS)[:4]


def prompt_row(cell, reqs, seconds, products=None, longest=0):
    """A step's (query, cached) rows as every column of `FORMS`, and `rowmod`'s."""
    q, c = np.array(reqs).T
    counts = {"step": 1, "tokens": q.sum(), "query_square": (q * q).sum()}
    counts |= {"query_cached": (q * c).sum(), "rows": len(q)}
    counts["padding"] = len(q) * max(longest, q.max()) - q.sum()
    counts |= {"products": products, "history": c.sum()}
    return cell, counts, seconds, tuple(int(x) for x in q * (q + c))


def prompt_steps(rows, names):
    return [
        row(c, [counts[n] for n in names], s, i, w)
        for i, (c, counts, s, w) in enumerate(rows)
    ]


def pick(rows, extra=()):
    """The columns whose fold errors on the fitting load are least at p90, and each's."""
    seen = {}
    for name, columns in FORMS.items():
        steps = prompt_steps(rows, (*columns, *extra))
        e = []
        for cell in dict.fromkeys(s[0][0] for s in steps):
            vector, solved = solve(
                [s for s in steps if s[0][0] != cell], (*columns, *extra)
            )
            e.extend(
                errors([s for s in steps if s[0][0] == cell], vector, solved["coef"])
            )
        seen[name] = np.array(e)
    best = min(PLANNED, key=lambda n: np.percentile(abs(seen[n]), 90))
    return best, seen


def alone():
    """#6148's launches of SGLang's prompt attention, alone."""
    ops, rows = law.Operators(json.load(open(SG_OPS))["operators"]), defaultdict(list)
    walk = defaultdict(list)
    for kind, reqs, longest, ms in map(
        json.loads, open(R / "d6148/rec/attention.jsonl")
    ):
        s = float(np.median(ms)) / 1e3
        load = kind if kind.startswith("random") else "fit"
        rows[load].append(prompt_row(kind, reqs, s, longest=longest))
        if not longest:
            walk[load].append(
                ops.attention.prompt_s(tuple(map(tuple, reqs)), ops.heads) / s - 1
            )
    best, seen = pick(rows["fit"])
    print("\nattention alone, held out by kind of launch on the fitting ones")
    for name, e in seen.items():
        print(f"{name}: {told(e)}" + " <- picked" * (name == best))
    for load in ("random 6142", "random 61420"):
        print(f"| {load} | {len(rows[load])} | walk {told(walk[load])} |", end="")
        for name, columns in FORMS.items():
            vector, solved = solve(prompt_steps(rows["fit"], columns), columns)
            print(
                f" {name} {told(errors(prompt_steps(rows[load], columns), vector, solved['coef']))} |",
                end="",
            )
        print()
    both = [(k, *r) for k in ("random 6142", "random 61420") for _, *r in rows[k]]
    print(
        "rowmod if the two random loads were the fitting ones:",
        choose(prompt_steps(both, FORMS[best]), FORMS[best], 32)[1],
    )
    print(
        "rowmod on the fitting ones:",
        choose(
            prompt_steps([("fit", *r) for _, *r in rows["fit"]], FORMS[best]),
            FORMS[best],
            32,
        )[1],
    )


def recorded(path, form, name):
    """The held steps of a recording its fit keeps, prompts and decodes apart."""
    record = serve_record.read(R / path)
    held = [
        s
        for r in serve_fit._ranks(name, record)
        for _, s in r
        if s.device_s is not None
    ]
    held = [s for s in serve_fit._one_side(held, form)[0] if s.cut is None]
    return [s for s in held if s.view.prefill], [s for s in held if not s.view.prefill]


def shapes(sample):
    return [
        (r.query_tokens, r.context_tokens - r.query_tokens)
        for r in sample.view.requests
    ]


def whole_prompts(ops, prompts, name):
    """Whole prompt steps, each span of the recording priced by the fits on the others."""
    rows, walk = [], []
    for s in prompts:
        attention, products = ops.seconds(s.view.requests)
        rows.append(prompt_row(s.provenance["run"], shapes(s), s.device_s, products))
        tokens = sum(q for q, _ in shapes(s))
        walk.append(
            row(s.provenance["run"], (1, tokens, attention, products), s.device_s)
        )
    best, seen = pick(rows, ("products",))
    e = []
    for cell in dict.fromkeys(s[0][0] for s in walk):
        coef = mixed([s for s in walk if s[0][0] != cell])
        e.extend(
            errors(
                [s for s in walk if s[0][0] == cell], {"coefficients": law.MIXED}, coef
            )
        )
    seen = {"present": np.array(e)} | seen
    tokens = np.array([r[1]["tokens"] for r in rows])
    print(f"\n{name}: whole prompt steps, spans held out; picked {best}")
    print("| Tokens | Steps | " + " | ".join(seen) + " |")
    for lo, hi in ((0, 512), (512, 2048), (2048, 8192), (8192, 1 << 30), (0, 1 << 30)):
        at = (tokens > lo) & (tokens <= hi)
        print(
            f"| {lo}-{hi} | {at.sum()} | "
            + " | ".join(told(v[at]) for v in seen.values())
            + " |"
        )
    return best, rows, walk


def prompts():
    alone()
    form = {"form": "mixed", "operators": json.load(open(SG_OPS))["operators"]}
    ops = law.Operators(form["operators"])
    held, _ = recorded("d6201/rec/short2", form, "sglang")
    return whole_prompts(ops, held, "sglang")


def vllm():
    form = {"form": "mixed", "operators": json.load(open(VL_OPS))["operators"]}
    ops, data = (
        law.Operators(form["operators"]),
        {n: recorded(p, form, n) for n, p in VL.items()},
    )
    generic, present, prompt = defaultdict(list), defaultdict(list), {}
    longest = defaultdict(
        list
    )  # added after the plan: the longest context, a column too
    for name, (before, after) in data.items():
        for i, s in enumerate(after):
            views = s.view.decode
            ctx = [r.context_tokens for r in views]
            c = ops.decode_counts(views)
            counts = (1, c[1], c[2], c[1] * max(ctx) - c[2], c[5])
            generic[name].append(row(name, counts, s.device_s, i, ctx))
            longest[name].append(
                row(name, (*counts[:4], max(ctx), c[5]), s.device_s, i, ctx)
            )
            present[name].append(row(name, c, s.device_s, i, ctx))
        prompt[name] = before
    names = ("step", "rows", "context", "graph_padding", "products")
    few = lambda s: s[0][2][1] <= law.SPLIT_ROWS
    train = lambda d, side: [s for n in ("5988", "60921") for s in d[n] if side(s)]
    sides = {
        "to 5 rows": few,
        "past 5 rows": lambda s: not few(s),
        "one vector": lambda s: True,
    }
    table, ks = defaultdict(dict), {}
    for side, on in sides.items():
        fit = train(generic, on)
        ks[side], why = choose(fit, names, 32)
        print(f"\nvllm decode {side}, {len(fit)} fitting steps, {why}")
        both = law.EAGER_DECODE
        for grade in ("60922", "5988, first"):
            for part in ("to 5 rows", "past 5 rows"):
                if side not in (part, "one vector"):
                    continue
                test = lambda d: [s for s in d[grade] if sides[part](s)]
                tag = " one vector" * (side == "one vector")
                for k in dict.fromkeys((None, ks[side])):
                    vector, solved = solve(fit, names, k)
                    e = errors(test(generic), vector, solved["coef"])
                    table[grade, part, len(e)][f"generic{tag} k={k}"] = e
                more = (*names[:4], "longest", "products")
                vector, solved = solve(train(longest, on), more)
                e = errors(test(longest), vector, solved["coef"])
                table[grade, part, len(e)][f"generic{tag} + longest"] = e
                if side != "one vector":
                    walk = fitting._fit_steps(
                        train(present, on),
                        list(both),
                        lambda r: r[2],
                        drops=False,
                        given=1,
                    )
                    e = errors(test(present), {"coefficients": both}, walk["coef"])
                    table[grade, part, len(e)]["present"] = e
    for where, got in table.items():
        print(
            f"| {where} | "
            + " | ".join(f"{n}: {told(e)}" for n, e in got.items())
            + " |"
        )
    best, rows, walk = whole_prompts(ops, prompt["5988"], "vllm 5988")
    coef = mixed(walk)
    for grade in ("5988, first", "60921", "60922"):
        out = [
            f"present {told([price / s.device_s - 1 for s in prompt[grade] for price in [np.dot(coef, (1, sum(q for q, _ in shapes(s)), *ops.seconds(s.view.requests)))]])}"
        ]
        test = [
            prompt_row(0, shapes(s), s.device_s, ops.seconds(s.view.requests)[1])
            for s in prompt[grade]
        ]
        for name, columns in FORMS.items():
            columns = (*columns, "products")
            vector, solved = solve(prompt_steps(rows, columns), columns)
            out.append(
                f"{name} {told(errors(prompt_steps(test, columns), vector, solved['coef']))}"
            )
        print(f"| prompts graded on {grade} | {len(test)} | " + " | ".join(out) + " |")
    return ks, best, rows


def write():
    """OUT/{sg,vl}_FORM.json: the operators' files with the generic law's vectors, fitted
    on the recording each whole serve's law is fitted on, with the columns and the `k`
    that `prompts`, `vllm` and `decode` picked: a `k` only at graph 32, every step kept."""
    out = Path(sys.argv[3])
    for name, path, record in (
        ("sg", SG_OPS, "d6201/rec/short2"),
        ("vl", VL_OPS, VL["5988"]),
    ):
        told = json.load(open(path))
        form = {"form": "mixed", "operators": told["operators"]}
        ops = law.Operators(form["operators"])
        prompts, decodes = recorded(record, form, name)
        rows = [
            prompt_row(0, shapes(s), s.device_s, ops.seconds(s.view.requests)[1])
            for s in prompts
        ]
        vectors = {"decode_k": None}
        if name == "sg":
            sizes, vectors = defaultdict(list), {"decode": {}}
            for s in decodes:
                ctx, n = [r.context_tokens for r in s.view.decode], s.view.graph_rows
                products = ops.decode_counts(s.view.decode, n)[3]
                pad = n * max(ctx) - sum(ctx) if n else len(ctx)
                sizes[n or "eager"].append(
                    row(0, (1, sum(ctx), pad, products), s.device_s, 0, ctx)
                )
            for n, steps in sizes.items():
                names = ("step", "context", "seqs" if n == "eager" else "graph_padding")
                k = 16 if n == 32 and not DROPS else None
                vector, solved = solve(steps, (*names, "products"), k)
                kept = dict(zip(vector["coefficients"], solved["coef"])) | (
                    {"k": k} if k else {}
                )
                vectors["decode"][str(n)] = {
                    c: s for c, s in kept.items() if c != "products"
                }
        planned = "+rows" if name == "sg" and DROPS else "+rows+padding"
        for form in (planned, "+rows+history"):
            columns = FORMS[form]
            coef = solve(
                prompt_steps(rows, (*columns, "products")), (*columns, "products")
            )[1]["coef"]
            told["operators"]["generic"] = vectors | {
                "prefill": dict(zip(columns, coef))
            }
            print(name, form, json.dumps(told["operators"]["generic"]))
            tag = ("history" if "history" in form else "generic") + "_all" * (not DROPS)
            json.dump(told, open(out / f"{name}_{tag}.json", "w"))


def client(path, load):
    """TTFT p90, TPOT p90 and output tokens a second of one phase of `client.py`."""
    rows = [r for r in map(json.loads, open(path)) if r["phase"] == load]
    end = max(r["sent"] + r["ttft"] + r["tpot"] * (r["out"] - 1) for r in rows)
    span = end - min(r["sent"] for r in rows)
    p90 = [1e3 * np.percentile([r[k] for r in rows], 90) for k in ("ttft", "tpot")]
    return np.array([*p90, sum(r["out"] for r in rows) / span])


def aiperf(path):
    told = json.load(open(path / "artifacts/profile_export_aiperf.json"))
    names = ("time_to_first_token", "inter_token_latency", "output_token_throughput")
    return np.array([told[n]["avg" if "put" in n else "p90"] for n in names])


def serves():
    """Each metric of each law against the mean of the real serves of the same requests."""
    outs, real6046 = Path(sys.argv[3]), R / "d6481/rec6046"
    cases = {}
    for load in (1, 8, 32):
        for seed in (1, 2):
            real = [
                client(real6046 / p / f"client{seed}.jsonl", load) for p in ("p1", "p2")
            ]
            sims = {
                d.name[3:]: client(d / f"seed{seed}/client.jsonl", load)
                for d in outs.glob("sg_*")
            }
            cases[f"SGLang, {load} streams, seed {seed}"] = real, sims
    real = [aiperf(R / f"d5988b/run/run/{s}/compare/real") for s in ("s1", "s2", "s3")]
    cases["vLLM, conversation"] = (
        real,
        {d.name[3:]: aiperf(d / "run1") for d in outs.glob("vl_*/")},
    )
    print(
        "| Load | Metric | Real | Real serves apart | "
        + " | ".join(sorted(sims))
        + " |"
    )
    for where, (real, sims) in cases.items():
        mean, apart = np.mean(real, 0), 100 * (np.max(real, 0) / np.min(real, 0) - 1)
        for i, metric in enumerate(("TTFT p90 ms", "TPOT p90 ms", "tokens/s")):
            e = [f"{100 * (sims[s][i] / mean[i] - 1):+.1f}%" for s in sorted(sims)]
            print(
                f"| {where} | {metric} | {mean[i]:.2f} | {apart[i]:.1f}% | "
                + " | ".join(e)
                + " |"
            )


if __name__ == "__main__":
    globals()[sys.argv[1]]()
