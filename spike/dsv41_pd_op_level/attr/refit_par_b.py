"""#5384 (e): the owner's refit_par.py (~/xj_rc/putf/refit_par.py, copied 12-25) for P's list, with
fit_share_reach.py's two patches applied in every worker (the pool forks): #5742's share rule at DEP_SHARE (5% by
default) for `bench.ops._dependent`, and the uniform fused_moe_ prefill points at rows LO-HI (G, else T) left out
beside the reach units' points (#5384 (b), LO 128, HI 511); the merged params keep `g_held_only` (this tree's
PriceList refuses a list without it); with PREFILL_SEQ (comma-separated ops.jsonl paths), `prefill_in_sequence` from
those files' target prefill in-sequence passes (lever (l), #5608), read from the lines, not the store. Usage as refit_par.py's: SRC DST UNITS TMP N."""
import json as _json
import os as _os
import sys as _sys
from collections import Counter as _Counter
from collections import defaultdict as _dd

import compass.engines.atom.bench.ops as _bo
import compass.pricing.op.fit.ops as _fo

_SHARE = float(_os.environ.get("DEP_SHARE", "0.05"))
_LO, _HI = 128, 511


def _robust(records) -> dict:
    by = _dd(list)
    for r in records:
        if "refused" in r:
            continue
        if r["shape"].startswith("decode"):
            by[r["op"], r["shape"], r["leaf"]].append(r)
        else:
            by[("prefill", r["op"]), r["shape"], r["leaf"]].append(r)
            at = _bo._shape(r["shape"]).tokens, r["context"]
            leaf = _fo.prefill_leaf(_json.loads(r["leaf"]), at[0])[0]
            by[("rows", r["op"]), at, _json.dumps(leaf, sort_keys=True)].append(r)
    seen, moved = _Counter(), _Counter()
    for (kind, *_), points in by.items():
        if len(points) > 1:
            cold = [p["cold_ns"] for p in points]
            kernels = {tuple(_bo._launched(p)) for p in points}
            m = max(cold) - min(cold) > max(_bo.CONTEXT_MOVES * max(cold), _bo.CONTEXT_FLOOR_NS)
            seen[kind] += 1
            moved[kind] += bool(m or len(kernels) > 1)
    return {k: moved[k] >= _SHARE * seen[k] for k in seen}


_bo._dependent = _robust
_plain = _fo.fit


def _weights(p) -> str:
    return _json.dumps(_json.loads(p["leaf"])["args"].get("w1", {}).get("shape"))


def _rows(p) -> int:
    n = _fo.shape_counts(p["shape"])
    return n.get("G") or n["T"]


def _fit(points):
    reached = {_weights(p) for p in points if p.get("reach") and "fused_moe_" in p["op"]}
    kept = [p for p in points if not ("fused_moe_" in p["op"] and not p.get("reach") and p["shape"].startswith("prefill")
                                      and _weights(p) in reached and _LO <= _rows(p) <= _HI)]
    return _plain(kept)


_fo.fit = _fit

import datetime, hashlib, json, os, pickle, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from compass.cost.artifacts import ArtifactStore, GateState, Key, Kind, Provenance, member_name, roots_for
from compass.pricing.op.fit import ops
from compass.pricing.step.fit import publish
from compass.pricing.step.fit.samples import run_fields

SRC, DST, UNITS, TMP, N = sys.argv[1:6]
N, TMP, t0 = int(N), Path(TMP), time.time()
say = lambda *a: print(time.strftime("%H:%M:%S", time.gmtime()), f"{time.time() - t0:.0f}s", *a, flush=True)

def listed(d):
    d = Path(d); files = sorted(d.glob("round*/ops.jsonl")) or [d / "ops.jsonl"]
    files += [d / "plan.jsonl"] if (d / "plan.jsonl").is_file() else []
    out = {}
    for f in files:
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                if "refused" in r: continue
                if "layout" not in r: raise ValueError(f"{d} lists {r['op']} with no layout")
                out[r["token"], json.dumps(r["layout"], sort_keys=True)] = None
    return list(out)

def load(job):
    i, part = job; by = defaultdict(list); named = set()
    for token, layouts in part:
        key = KEY_OF(token); entry = STORE.read(key)
        p = json.loads(entry.read_member("point", entry.topology.ranks()[0], "json"))
        by["#exchange" if "exchange" in p else p["op"]].append(p)
        fields = {k: v for k, v in key.values.items() if k != "point"}
        named |= {json.dumps(fields | json.loads(x), sort_keys=True) for x in layouts}
    n = {}
    for op, ps in by.items():
        d = TMP / hashlib.sha1(op.encode()).hexdigest()[:12]; d.mkdir(exist_ok=True)
        with (d / f"{i:06d}.pkl").open("wb") as fh: pickle.dump(ps, fh, -1)
        n[op] = len(ps)
    return named, n

def fit_op(job):
    op, n = job; ps, t = [], time.time()
    for f in sorted((TMP / hashlib.sha1(op.encode()).hexdigest()[:12]).glob("*.pkl")):
        with f.open("rb") as fh: ps += pickle.load(fh)
    params = ops.fit(ps); t1 = time.time(); rows = ops.held_out(params)
    return op, len(ps), params, ops.summary(rows), len(rows), t1 - t, time.time() - t1

if __name__ == "__main__":
    dirs = Path(UNITS).read_text().split(); TMP.mkdir(parents=True)
    d = Path(dirs[-1]); run = json.loads((d / "run.json").read_text()); engine = json.loads((d / "engine.json").read_text())
    config = {**run_fields(run, d / "run.json"), "engine_config": engine} | {k: run[k] for k in ("stack", "host_key", "ptl")}
    with Pool(N) as pool: got = pool.map(listed, dirs, chunksize=1)
    tokens = {}
    for pairs in got:
        for token, layout in pairs: tokens.setdefault(token, set()).add(layout)
    tokens = list(tokens.items()); say(len(dirs), "units,", len(tokens), "points listed")
    STORE = ArtifactStore(SRC); KEY_OF = STORE.keys_by_token(Kind.OP_MEASUREMENT); KEY_OF(tokens[0][0]); say("store listed")
    jobs = [(i, tokens[i:i + 1500]) for i in range(0, len(tokens), 1500)]; named, count = set(), defaultdict(int)
    with Pool(N) as pool:
        for k, (a, n) in enumerate(pool.imap_unordered(load, jobs)):
            named |= a
            for op, c in n.items(): count[op] += c
            if k % 200 == 0: say("loaded", k, "of", len(jobs))
    assert len(named) == 1, named
    say(sum(count.values()), "points of", len(count), "operators; the largest", sorted(count.items(), key=lambda x: -x[1])[:6])
    merged = {"free": {}, "tokens": {}, "times": {}, "g_held_only": True, "families": {}, "left_out": []}; by_op, held = {}, 0
    with Pool(N) as pool:
        for op, n, params, summary, rows, tf, th in pool.imap_unordered(fit_op, sorted(count.items(), key=lambda x: -x[1])):
            for k in ("free", "tokens", "times", "families"):
                assert not set(params[k]) & set(merged[k]), (op, k); merged[k] |= params[k]
            merged["left_out"] += params["left_out"]; by_op |= summary; held += rows
            for k in ("par_sync", "in_sequence"):
                if k in params: merged[k] = params[k]
            if n > 50000 or tf + th > 60: say("fitted", op[-60:], n, "points", len(params["families"]), "families", f"fit {tf:.0f}s held_out {th:.0f}s")
    say("fitted all:", len(merged["families"]), "families,", held, "held out")
    seq = os.environ.get("PREFILL_SEQ")  # #5384 (e): lever (l)'s prefill in-sequence passes, ops.jsonl paths
    if seq:
        lines = [json.loads(x) for f in seq.split(",") for x in open(f)]
        passes = [x for x in lines if x.get("op") == "compass.in_sequence" and x.get("part") == "target"
                  and x["shape"].startswith("prefill")]
        merged["prefill_in_sequence"] = ops.prefill_in_sequence(passes)
        say("prefill_in_sequence:", len(passes), "passes,", len(merged["prefill_in_sequence"]), "kinds")
    key = Key.of(Kind.PRICE_LIST, **json.loads(named.pop()))
    report = {"points": len(tokens), "families": len(merged["families"]), "by_op": by_op, "held_out": "not kept: fitted by refit_par.py, one process an operator"}
    members, at = {"params": merged, "report": report}, publish.ranks(key)
    ArtifactStore(DST).publish(key, provenance=Provenance("compass fit ops (refit_par.py) " + UNITS, datetime.datetime.now(datetime.timezone.utc).isoformat(), roots_for({"atom": "atom", "aiter": "aiter"})),
        topology=at[0].topology, conditions=publish.conditions(config), gates=GateState.of(),
        members={member_name(s, r, "json"): json.dumps(b).encode() for s, b in members.items() for r in at})
    say("published", key.token(), "into", DST)
    old = json.loads(next(Path(SRC).glob("price_list/*/params.*.json")).read_text()); O, W = defaultdict(dict), defaultdict(dict)
    for held_, src in ((O, old["families"]), (W, merged["families"])):
        for name, f in src.items(): held_[f["op"]][name] = f
    canon = lambda f: (f["dims"], sorted(map(json.dumps, f["points"])), sorted(map(json.dumps, f.get("declined", []))), sorted(map(json.dumps, f.get("brackets", []))), f.get("row_bytes"))
    same = diff = 0
    for op in sorted(set(O) | set(W)):
        a, b = O[op], W[op]
        if set(a) == set(b) and all(canon(a[n]) == canon(b[n]) for n in a): same += 1; continue
        diff += 1; kept = sum(n in b and canon(a[n]) == canon(b[n]) for n in a)
        say(f"changed {op[-58:]:58s} families {len(a)} -> {len(b)}, points {sum(len(f['points']) for f in a.values())} -> {sum(len(f['points']) for f in b.values())}, families kept as they were {kept}")
    say("operators the same as SD9's:", same, "changed:", diff); say("in_sequence same:", old.get("in_sequence") == merged.get("in_sequence"), "par_sync:", merged.get("par_sync"), old.get("par_sync"))
