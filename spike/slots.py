"""Second round of spike #6481: `slot(k)` in place of `rowmod(k)`.

slots.py sg_decode|vl_decode|sg_prompts|vl_prompts RECORDS   k by `_rowmod`, and errors
slots.py write RECORDS OUT                                   the laws' operators

Columns are the hooked tree's own `prompt_counts` and `decode_row`, so a law is fitted on
what it is priced by. DROPS=0 keeps every step in a fit.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import laws as L
import numpy as np

law, fitting = L.law, L.fitting
FLOOR = 0  # K of `short`, set before each fit
ONES = False  # vLLM's rows of one token are decodes'
DECODE = ("step", "rows", "context", "graph_padding", "products")
PROMPT = ("step", "tokens", "rows", "query_square", "query_cached", "history")
FLOORS = (0, 8, 16, 32, 64, 128, 256, 512, 1024)
fitting.rowmod = law.slot
decode_counts = fitting._counts


def counts(vector, routing, seen, rows, *rest):
    """`_counts`, a prompt step's rows being pairs: `_rowmod`'s k is then every slot's."""
    if np.ndim(rows) < 2:
        return decode_counts(vector, routing, seen, rows, *rest)
    c = law.prompt_counts(rows, vector.get("rowmod", 1), FLOOR, ONES)
    names = [n for n in vector["coefficients"] if n not in ("rowmod", "products")]
    return (*(c[n] for n in names), *seen)


def fit_vector(steps, vector, routing):
    """`_fit_vector` with the timed products at a coefficient of 1."""
    x = np.array([counts(vector, routing, s[0][2], *s[0][5:]) for s in steps], float)
    names, y = list(vector["coefficients"]), np.array([s[0][3] for s in steps])
    if np.ndim(steps[0][0][5]) == 2 and "rowmod" in names:
        names.remove("rowmod")
    given = np.zeros(len(y))
    if "products" in names:
        at = names.index("products")
        given, x = x[:, at], np.delete(x, at, 1)
        names.pop(at)
    solved = fitting._solve(x, y, names, given, drops=L.DROPS)
    if "products" in vector["coefficients"]:
        solved["coef"] = np.insert(solved["coef"], at, 1.0)
    return solved


fitting._counts, fitting._fit_vector = counts, fit_vector


def least(steps, names, rung):
    """The k of the smallest MAD, the rule's other conditions aside, if it cuts a tenth."""
    mad = {
        k: L.solve(steps, names, k)[1]["mad"] for k in (1, 2, 4, 8, 16, 32) if k <= rung
    }
    best = min(mad, key=mad.get)
    return best if mad[best] < (1 - fitting.ROWMOD_GAIN) * mad[1] else 1, mad


def pick(steps, names, rung, what, held=None):
    """The plan's k and the held-out p90's. The plan's is `_rowmod`'s, else the smallest
    MAD's. The other came after the plan's prompt errors were read: the k of the least p90
    on each fitting load priced by the others, 1 where it is within a point."""
    k, why = L.choose(steps, names, rung)
    low, mad = least(steps, names, rung)
    print(
        f"\n{what}, {len(steps)} steps: the rule's k={k}; smallest MAD k={low} ", end=""
    )
    print({n: round(100 * m, 2) for n, m in mad.items()}, "\n ", why)
    held = held or (lambda k: folds(steps, names, k))
    if len({s[0][0] for s in steps}) < 2:
        return k or low, None
    p90 = {n: float(np.percentile(abs(100 * held(n)), 90)) for n in mad}
    far = min(p90, key=p90.get)
    far = 1 if p90[1] <= p90[far] + 1 else far
    print(f"  held-out p90 k={far}", {n: round(p, 2) for n, p in p90.items()})
    return k or low, far


def folds(steps, names, k):
    """The error on each load, priced by a fit on the others: what the plan picks by."""
    vector = L.solve(steps, names, k)[0]
    seen = fitting._max_affine_errors(steps, vector, None)
    return np.concatenate([e for _, e in seen.values()])


def graded(fit, test, names, k):
    vector, solved = L.solve(fit, names, k)
    return L.errors(test, vector, solved["coef"])


def table(title, forms, groups):
    """`forms`: name to errors; `groups`: name to a mask over them."""
    print(f"\n| {title} | Steps | " + " | ".join(forms) + " |")
    for name, on in groups.items():
        if any(on):
            told = [L.told(np.asarray(e)[on]) for e in forms.values()]
            print(f"| {name} | {sum(on)} | " + " | ".join(told) + " |")


def by(values):
    return {
        str(v): np.array([v == w for w in values]) for v in sorted(set(values), key=str)
    }


def grid_steps(ops):
    """SGLang's graph decodes with their products, and the walk's own rows."""
    out, walk = defaultdict(list), defaultdict(list)
    for seed in L.SERVES:
        for i, (n, ctx, s) in enumerate(L.sglang_serve(seed)):
            pad = (*ctx, *[1] * (n - len(ctx)))
            views = [L.RequestShape(1, c, True) for c in ctx]
            c = ops.decode_counts(views, n)
            out[seed].append(L.row(seed, (*law.decode_row(pad), c[3]), s, i, pad))
            walk[seed].append(L.row(seed, c, s, i, ctx))
    return out, walk


def per_size(fit, test, k):
    """A vector a row count on `test`; `k` a dict by row count, or one for all."""
    e, sizes = np.full(len(test), np.nan), np.array([len(s[0][5]) for s in test])
    for n in sorted(set(sizes)):
        own = [s for s in fit if len(s[0][5]) == n]
        at = np.flatnonzero(sizes == n)
        if len(own) > 2 * len(DECODE):
            g = k[n] if isinstance(k, dict) else k
            e[at] = graded(own, [test[i] for i in at], DECODE, g)
    return e


def sized_folds(fit, k):
    cells = np.array([s[0][0] for s in fit])
    return np.concatenate(
        [
            per_size(
                [s for s, o in zip(fit, cells != c) if o],
                [s for s, o in zip(fit, cells == c) if o],
                k,
            )
            for c in dict.fromkeys(cells.tolist())
        ]
    )


def sg_decode():
    ops = law.Operators(json.load(open(L.SG_OPS))["operators"])
    slots, walk = grid_steps(ops)
    pool = lambda d, seeds: [s for seed in seeds for s in d[seed]]
    fit, test = pool(slots, L.SG_FIT), pool(slots, L.SG_GRADE)
    (k, far), own = pick(fit, DECODE, 32, "sglang decode, one vector"), {}
    for n in L.SIZES:
        steps = [s for s in fit if len(s[0][5]) == n]
        own[n] = pick(steps, DECODE, n, f"sglang decode, graph {n}")[0] if n > 1 else 1
    forms = {f"one vector k={k}": ("one", k), "a vector a size, its k": ("size", own)}
    forms |= {f"a vector a size, k={k}": ("size", k), "one vector k=1": ("one", 1)}
    forms[f"one vector k={far}"] = ("one", far)
    fold = lambda kind, k: (
        folds(fit, DECODE, k) if kind == "one" else sized_folds(fit, k)
    )
    print("\nheld-out fitting loads:")
    for name, form in forms.items():
        e = fold(*form)
        print(f"  {name}: {L.told(e[~np.isnan(e)])}")
    present = L.mixed(pool(walk, L.SG_FIT))
    errors = {
        "present": L.errors(
            pool(walk, L.SG_GRADE), {"coefficients": law.MIXED}, present
        )
    }
    for name, (kind, form) in forms.items():
        errors[name] = (
            graded(fit, test, DECODE, form)
            if kind == "one"
            else per_size(fit, test, form)
        )
    seeds = [s[0][0] for s in test]
    ctx = [s[0][5] for s in pool(walk, L.SG_GRADE)]
    groups = {"all": np.ones(len(test), bool)} | by(seeds)
    groups |= {f"graph {n}": m for n, m in by([len(s[0][5]) for s in test]).items()}
    table("SGLang decode", errors, groups | by([L.uneven(c) for c in ctx]))


def vllm_steps(ops):
    """vLLM's held steps by load: decodes, the walk's decodes, prompts, the samples."""
    form = {"form": "mixed", "operators": json.load(open(L.VL_OPS))["operators"]}
    decode, walk, prompts, held = {}, {}, {}, {}
    for name, path in L.VL.items():
        held[name], after = L.recorded(path, form, name)
        decode[name], walk[name] = [], []
        for i, s in enumerate(after):
            c = ops.decode_counts(s.view.decode)
            ctx = [r.context_tokens for r in s.view.decode]
            decode[name].append(
                L.row(name, (*law.decode_row(ctx), c[5]), s.device_s, i, ctx)
            )
            walk[name].append(L.row(name, c, s.device_s, i, ctx))
        prompts[name] = [prompt_step(name, s, ops, i) for i, s in enumerate(held[name])]
    return decode, walk, prompts, held


def prompt_step(cell, sample, ops, at=0, scheduled=False):
    rows = L.shapes(sample)
    if ONES and not scheduled:
        rows = sorted(rows, key=lambda p: p[0])  # the engine's own order of a step
    products = ops.seconds(sample.view.requests)[1]
    return L.row(cell, (products,), sample.device_s, at, rows)


FITS, GRADES = ("5988", "60921"), ("60922", "5988, first")


def vl_decode():
    ops = law.Operators(json.load(open(L.VL_OPS))["operators"])
    decode, walk, _, _ = vllm_steps(ops)
    few = lambda s: len(s[0][5]) <= law.SPLIT_ROWS
    pool = lambda d, loads, on=lambda s: True: [s for n in loads for s in d[n] if on(s)]
    fit, test = pool(decode, FITS), pool(decode, GRADES)
    sides = (few, lambda s: not few(s))
    k, far = pick(fit, DECODE, 32, "vllm decode, one vector")
    ks = [
        pick([s for s in fit if on(s)], DECODE, 32, f"vllm decode, {what}")
        for on, what in zip(sides, ("to 5 rows", "past 5 rows"))
    ]
    ks, fars = zip(*ks)
    for n in range(2, 33):  # one k a row count, where both loads have the rule's steps
        steps = [s for s in fit if len(s[0][5]) == n]
        if (
            min(sum(s[0][0] == c for s in steps) for c in FITS)
            >= fitting.ROWMOD_CELL_STEPS
        ):
            pick(steps, DECODE, n, f"vllm decode, {n} rows")
    print("\nheld-out fitting loads:")
    for one in dict.fromkeys((k, far, 1)):
        print(f"  one vector k={one}: {L.told(folds(fit, DECODE, one))}")
    for both in dict.fromkeys((ks, fars)):
        split = [
            folds([s for s in fit if on(s)], DECODE, g) for on, g in zip(sides, both)
        ]
        print(f"  split at 5 rows k={both}: {L.told(np.concatenate(split))}")
    wide, errors = np.array([not few(s) for s in test]), {}
    for one in dict.fromkeys(((k,), (far,), (1,), ks, fars)):
        name = f"split k={one}" if len(one) > 1 else f"one vector k={one[0]}"
        errors[name] = np.zeros(len(test))
        if len(one) == 1:
            errors[name] = graded(fit, test, DECODE, one[0])
            continue
        for on, side, at in zip(sides, one, (~wide, wide)):
            errors[name][at] = graded(
                [s for s in fit if on(s)], [s for s in test if on(s)], DECODE, side
            )
    errors = {"present": np.zeros(len(test))} | errors
    for on, at in zip(sides, (~wide, wide)):
        both = list(law.EAGER_DECODE)
        solved = fitting._fit_steps(
            pool(walk, FITS, on), both, lambda r: r[2], drops=False, given=1
        )
        errors["present"][at] = [
            np.dot(solved["coef"], s[0][2]) / s[0][3] - 1
            for s in pool(walk, GRADES, on)
        ]
    groups = {"all": np.ones(len(test), bool)} | by([s[0][0] for s in test])
    groups |= {"to 5 rows": ~wide, "past 5 rows": wide}
    table("vLLM decode", errors, groups | by([L.uneven(s[0][5]) for s in test]))


def mixes(step):
    return "mixed" if ONES and min(q for q, _ in step[0][5]) == 1 else "only"


def forms_of(what):
    names = [*PROMPT, *["ones_context"] * (what == "mixed"), *["short"] * bool(FLOOR)]
    return (*names, "products")


def by_class(fit, test, k, one=False):
    """Prompt steps' errors, prompt-only and mixed ones on a fit each, or on `one`."""
    e = np.zeros(len(test))
    for what in ("all",) if one else ("only", "mixed"):
        on = lambda s: one or mixes(s) == what
        at = [i for i, s in enumerate(test) if on(s)]
        if at:
            names = forms_of("mixed" if one and ONES else what)
            e[at] = graded([s for s in fit if on(s)], [test[i] for i in at], names, k)
    return e


def held(fit, k, one=False):
    cells = [s[0][0] for s in fit]
    out = np.zeros(len(fit))
    for c in dict.fromkeys(cells):
        at = np.array([x == c for x in cells])
        out[at] = by_class(
            [s for s, a in zip(fit, at) if not a],
            [s for s, a in zip(fit, at) if a],
            k,
            one,
        )
    return out


def floors(fit, k, one=False):
    """K by the plan: the least held-out p90, no `short` where it is within a point."""
    global FLOOR
    seen = {}
    print(
        f"\nheld-out fitting loads by K, k={k}, {'one vector' if one else 'by class'}:"
    )
    for FLOOR in FLOORS:
        seen[FLOOR] = np.percentile(abs(100 * (e := held(fit, k, one))), 90)
        print(f"  K={FLOOR}: {L.told(e)}")
    FLOOR = min(seen, key=seen.get)
    FLOOR = 0 if seen[0] <= seen[FLOOR] + 1 else FLOOR
    print(f"  picked K={FLOOR}")
    return FLOOR


def reaches(rows):
    """A prompt step's class by its queries and caches."""
    big = [(q, c) for q, c in rows if q > 1 or not ONES]
    if not big:
        return "one-token rows only"
    few = all(q <= 256 and c >= 8192 for q, c in big)
    return "few tokens (to 256) on 8,192 or more" if few else "other prompts"


def grade_prompts(title, fit, test, walk, ks):
    """The errors of each form on the grading steps, K picked for each on the fitting."""
    global FLOOR
    errors = {"present": walk}
    for k, one in dict.fromkeys(
        (k, one) for one in (False, *[True] * ONES) for k in (*ks, 1)
    ):
        for FLOOR in dict.fromkeys((floors(fit, k, one), 0)):
            name = f"k={k}, {'one vector' if one else 'by class'}, K={FLOOR}"
            errors[name] = by_class(fit, test, k, one)
    FLOOR = 0
    y = np.array([s[0][3] for s in test])
    groups = {"all": np.ones(len(test), bool)} | by([s[0][0] for s in test])
    groups |= by([mixes(s) for s in test]) | by([reaches(s[0][5]) for s in test])
    slow = np.zeros(len(test), bool)
    slow[np.argsort(-y)[: max(1, len(y) // 10)]] = True
    table(title, errors, groups | {"slowest tenth": slow})
    total = {
        n: f"{100 * (np.dot(1 + e, y) / y.sum() - 1):+.1f}%" for n, e in errors.items()
    }
    print("summed seconds:", total)
    return errors


def vl_prompts():
    global ONES, FLOOR
    ONES = True
    ops = law.Operators(json.load(open(L.VL_OPS))["operators"])
    _, _, prompts, samples = vllm_steps(ops)
    fit = [s for n in FITS for s in prompts[n]]
    test = [s for n in GRADES for s in prompts[n]]
    given = lambda s: ops.seconds(s.view.requests)
    walk_row = lambda n, s: L.row(
        n, (1, sum(q for q, _ in L.shapes(s)), *given(s)), s.device_s
    )
    walk = {n: [walk_row(n, s) for s in ss] for n, ss in samples.items()}
    present = L.mixed([s for n in FITS for s in walk[n]])
    present = L.errors(
        [s for n in GRADES for s in walk[n]], {"coefficients": law.MIXED}, present
    )
    classes = lambda k: held(fit, k)
    ks = pick(fit, forms_of("mixed"), 32, "vllm prompts, launch order", classes)
    for what in ("only", "mixed"):
        pick(
            [s for s in fit if mixes(s) == what],
            forms_of(what),
            32,
            f"vllm prompts, {what}",
        )
    errors = grade_prompts("vLLM prompt steps", fit, test, present, ks)
    e = errors[f"k={ks[1]}, by class, K=0"]
    print(f"worst at k={ks[1]}:")
    worst = [*abs(e).argsort()[::-1][:12], *np.argsort([-s[0][3] for s in test])[:8]]
    for i in worst:
        rows = test[i][0][5]
        big = [p for p in rows if p[0] > 1]
        print(
            f"  {100 * e[i]:+.0f}% {test[i][0][3]:.3f} s, {len(rows)} rows, last {big[-4:]}"
        )
    again = {
        n: [prompt_step(n, s, ops, i, True) for i, s in enumerate(ss)]
        for n, ss in samples.items()
    }
    fit, test = ([s for n in names for s in again[n]] for names in (FITS, GRADES))
    pick(fit, forms_of("mixed"), 32, "vllm prompts, scheduled order", classes)
    grade_prompts("vLLM prompt steps, scheduled order", fit, test, present, ks)


def sg_prompts():
    global FLOOR
    ops, rows = law.Operators(json.load(open(L.SG_OPS))["operators"]), defaultdict(list)
    walk = []
    for kind, reqs, longest, ms in map(
        json.loads, open(L.R / "d6148/rec/attention.jsonl")
    ):
        if not longest:
            load = kind if kind.startswith("random") else "hand-made"
            s = float(np.median(ms)) / 1e3
            rows[load].append(L.row(load, (0.0,), s, 0, reqs))
            if load == "hand-made":
                walk.append(
                    ops.attention.prompt_s(tuple(map(tuple, reqs)), ops.heads) / s - 1
                )
    fit = rows["random 6142"] + rows["random 61420"]
    ks = pick(fit, forms_of("only"), 32, "sglang prompt attention alone")
    grade_prompts(
        "SGLang prompt attention alone", fit, rows["hand-made"], np.array(walk), ks
    )
    form = {"form": "mixed", "operators": json.load(open(L.SG_OPS))["operators"]}
    samples, _ = L.recorded("d6201/rec/short2", form, "sglang")
    steps = [prompt_step(s.provenance["run"], s, ops, i) for i, s in enumerate(samples)]
    present = [
        L.row(
            s.provenance["run"],
            (1, sum(q for q, _ in L.shapes(s)), *ops.seconds(s.view.requests)),
            s.device_s,
        )
        for s in samples
    ]
    e = np.zeros(len(steps))
    for cell in dict.fromkeys(s[0][0] for s in present):
        at = np.array([s[0][0] == cell for s in present])
        coef = L.mixed([s for s, a in zip(present, at) if not a])
        e[at] = L.errors(
            [s for s, a in zip(present, at) if a], {"coefficients": law.MIXED}, coef
        )
    y, errors = np.array([s[0][3] for s in steps]), {"present": e}
    whole = pick(steps, forms_of("only"), 32, "sglang whole prompt steps")
    for one in dict.fromkeys((*ks, *whole, 1)):
        floors(steps, one)
        for FLOOR in dict.fromkeys((FLOOR, 0)):
            errors[f"k={one}, K={FLOOR}"] = held(steps, one)
    slow = np.zeros(len(y), bool)
    slow[np.argsort(-y)[: len(y) // 10]] = True
    ones = np.array([max(q for q, _ in s[0][5]) == 1 for s in steps])
    groups = {"all": np.ones(len(y), bool), "one-token rows only": ones, "other": ~ones}
    table(
        "SGLang whole prompt steps, spans held out",
        errors,
        groups | {"slowest tenth": slow},
    )


#: The laws simulated. Each engine's `slot` holds what the plan's rules picked: k of the
#: prompt steps and of the decodes to 5 rows and past them, and whether outliers are
#: dropped. `slot16`, chosen after the plan's prompt errors were read, is the least
#: held-out p90's.
LAWS = {
    "sg_slot": (L.SG_OPS, "d6201/rec/short2", (1, True), (16, 16, True)),
    "vl_slot": (L.VL_OPS, L.VL["5988"], (1, True), (1, 16, False)),
    "vl_slot16": (L.VL_OPS, L.VL["5988"], (16, False), (16, 16, False)),
    # `vl_slot16` but for its prompts' k
    "vl_slot1": (L.VL_OPS, L.VL["5988"], (1, False), (16, 16, False)),
}


def write():
    """OUT/LAW.json: an operators' file with `slot`, its seconds fitted on the recording
    each whole serve's law is fitted on."""
    global ONES
    for name, (path, record, (k, drops), (*ks, dropped)) in LAWS.items():
        ONES, told = name.startswith("vl"), json.load(open(path))
        ops = law.Operators(told["operators"])
        form = {"form": "mixed", "operators": told["operators"]}
        prompts, decodes = L.recorded(record, form, name)
        steps, spec = [prompt_step(name, s, ops) for s in prompts], {"prefill": {}}
        spec |= {"prompt_k": k, "floor": 0, "decode": []}
        L.DROPS = drops
        for what in dict.fromkeys(map(mixes, steps)):
            on, names = [s for s in steps if mixes(s) == what], forms_of(what)
            coef = L.solve(on, names, k)[1]["coef"].tolist()
            spec["prefill"][what] = dict(zip(names[:-1], coef))
        steps, L.DROPS = [], dropped
        for s in decodes:
            ctx, n = [r.context_tokens for r in s.view.decode], s.view.graph_rows
            products = ops.decode_counts(s.view.decode, n)[-1 if ONES else 3]
            ctx += [1] * ((n or 0) - len(ctx))
            steps.append(
                L.row(name, (*law.decode_row(ctx), products), s.device_s, 0, ctx)
            )
        for i, one in enumerate(ks):
            split = len(set(ks)) > 1
            on = [s for s in steps if not split or (len(s[0][5]) > law.SPLIT_ROWS) == i]
            coef = L.solve(on, DECODE, one)[1]["coef"].tolist()
            spec["decode"].append([one, [*coef[:4], coef[5]]])
        told["operators"]["slot"] = spec
        print(name, json.dumps(spec))
        json.dump(told, open(Path(sys.argv[3]) / f"{name}.json", "w"))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
