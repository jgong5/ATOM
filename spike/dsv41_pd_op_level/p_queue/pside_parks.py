"""pside.py's P side (with each request's Store load tokens, `load_tokens`, from its rank's kv load entries) of a sim without its cost lines: each step's entry from the engine LP's park stamps
(lp-engine-P.dp<r>.json parks.at[i][1], one per step line, in order); its exit the rank's next entry, or for a
dummy whose next entry is 50 ms or more later its entry plus the median contiguous whole-group dummy charge.
Writes OUT/pside_sim.pkl (pside.py's per-request rows, joined to D's response ids) and OUT/psteps_sim.pkl
({rank: [(step, enter, exit, dummy, whole)]}). usage: pside_parks.py SIMROOT OUT"""
import json, pickle, sys, statistics
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
lines, enters = {}, {}
for path in sorted((root/'prefill/steps').glob('dp[0-9].jsonl')):
    r = int(path.stem[2:])
    lines[r] = [json.loads(l) for l in open(path)]
    at = json.load(open(root/f'lp-engine-P.dp{r}.json'))['parks']['at']
    assert len(at) == len(lines[r]), (r, len(at), len(lines[r]))
    enters[r] = [a[1] for a in at]
n = len(lines); dum = {}
for r, L in lines.items():
    for s in L: dum[s['step']] = dum.get(s['step'], 0) + bool(s['is_dummy_run'])
gaps = []
for r, L in lines.items():
    E = enters[r]
    for i in range(len(L) - 1):
        if dum[L[i]['step']] == n and dum[L[i+1]['step']] == n: gaps.append(E[i+1] - E[i])
charge = statistics.median(gaps)
P, per = {}, {}
for r, L in lines.items():
    E = enters[r]; rows = []
    for i, s in enumerate(L):
        nxt = E[i+1] if i + 1 < len(L) else E[i] + charge
        ex = E[i] + charge if s['is_dummy_run'] and nxt - E[i] >= 0.05 else nxt
        whole = bool(s['is_dummy_run']) and dum[s['step']] == n
        rows.append((s['step'], E[i], ex, bool(s['is_dummy_run']), whole))
        for e in s.get('kv', []):
            if e[1] == 'load':
                x = per.setdefault((r, e[0]), dict(rank=r, slot=e[0], chunks=0, q=0, enter=None, prefix=None))
                x['load_tokens'] = x.get('load_tokens', 0) + e[3] - e[2]
        if s['is_dummy_run'] and not s['batch']: continue
        for slot, q, ctx in s['batch']:
            x = per.setdefault((r, slot), dict(rank=r, slot=slot, chunks=0, q=0, enter=None, prefix=None))
            if x['enter'] is None: x['enter'], x['prefix'] = E[i], ctx - q
            x['chunks'] += 1; x['q'] += q; x['exit'] = ex; x['ctx'] = ctx
        for slot, key, *name in s['named']:
            if name: per[(r, slot)]['p_id'] = name[0]
    P[r] = rows
p_tid = {t['response_id']: t['transfer_id'] for t in map(json.loads, open(root/'prefill/steps/transfers.jsonl'))}
by_tid = {p_tid.get(x['p_id'], x['p_id']): x for x in per.values() if 'p_id' in x and x['enter'] is not None}
res = {}
for t in map(json.loads, open(root/'decode/steps/transfers.jsonl')):
    x = by_tid.get(t['transfer_id'])
    if x: res[t['response_id']] = x
out.mkdir(parents=True, exist_ok=True)
pickle.dump(res, open(out/'pside_sim.pkl', 'wb')); pickle.dump(P, open(out/'psteps_sim.pkl', 'wb'))
print('requests', len(res), 'whole-group dummy charge (median contiguous gap) ms %.3f' % (charge*1e3), {r: len(v) for r, v in P.items()})
