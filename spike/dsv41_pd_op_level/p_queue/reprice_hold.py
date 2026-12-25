"""What-if on a sim run without ATOM's offload load wait (#4672's stopgap): a request with its own Store load whose
trailing run of whole-group dummies before its first prefill is n >= 2 long keeps one (the reals: the load rides
with the prefill or one dummy before it), its wait less (n - 1) periods. Static. Writes DIR/pwait_law_hold.pkl and
prints the stage substitution against each real. usage: reprice_hold.py DIR R1 R2"""
import json, pickle, sys, bisect
D, r1, r2 = sys.argv[1:4]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
P = pickle.load(open(f'{D}/psteps_sim.pkl', 'rb')); ps = pickle.load(open(f'{D}/pside_sim.pkl', 'rb'))
runs = pickle.load(open(f'{D}/stage_rows.pkl', 'rb')); M = runs['sim']
co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {(k.split('|')[0], int(k.split('|')[1]), k.split('|')[2]): v['rid'] for k, v in co.items()}
E = {r: [s[1] for s in L] for r, L in P.items()}
new, cut = {}, 0
for key, x in M.items():
    p = ps[rid[key]]; r = p['rank']; f = p['enter']; L = P[r]
    i = bisect.bisect_left(E[r], f - 1e-9) - 1; j = i
    cont = f - L[i][2] < 5e-3
    while cont and j >= 0 and L[j][4] and (j == i or L[j+1][1] - L[j][2] < 5e-3): j -= 1
    n = i - j; w = x['pwait']
    if p.get('load_tokens') and n >= 2:
        per = (L[i][2] - L[j+1][1]) / n * 1e3; w = max(0.0, w - (n - 1) * per); cut += 1
    new[key] = w
real = {n: pct([v['ttft'] for v in runs[n].values()], 90) for n in (r1, r2)}
common = sorted(set.intersection(*(set(v) for v in runs.values())))
print('requests cut', cut, '| pwait p50/p90 sim %.1f/%.1f -> %.1f/%.1f | reals %s' % (pct([x['pwait'] for x in M.values()],50), pct([x['pwait'] for x in M.values()],90), pct(list(new.values()),50), pct(list(new.values()),90), ', '.join('%.1f/%.1f' % (pct([v['pwait'] for v in runs[n].values()],50), pct([v['pwait'] for v in runs[n].values()],90)) for n in (r1, r2))))
for label, fn in (('sim as is', lambda c: M[c]['ttft']), ('load-wait hold what-if', lambda c: M[c]['ttft'] - M[c]['pwait'] + new[c])):
    e = pct([fn(c) for c in common], 90)
    print('%-24s TTFT p90 %.1f  vs %s %+.1f%%  vs %s %+.1f%%' % (label, e, r1, 100*(e/real[r1]-1), r2, 100*(e/real[r2]-1)))
pickle.dump(new, open(f'{D}/pwait_law_hold.pkl', 'wb'))
