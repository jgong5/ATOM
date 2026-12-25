"""Re-price a sim's P engine wait (receipt -> first prefill entry) with an idle
DP group's dummy at the law's period T instead of the sim's charge, per request
(static: no feedback on later requests).

For each request on rank r, with receipt a and first prefill entry f (sim):
C = the maximal run of contiguous whole-group dummies ending at the step right
before f (empty when that step is not one). Empty: wait unchanged. Else, with
c0 the run's first entry and e_last the last dummy's entry, the request was
schedulable from b = a if a >= e_last, else the middle of the last dummy;
re-priced, the run's boundaries fall at c0 + jT, so f' = c0 + T*max(1,
ceil((b - c0)/T)) and the wait is f' - a.

usage: reprice_pwait.py DIR T_S [BLOCK_SCALE TAG]  (DIR holds psteps_sim.pkl, pside_sim.pkl,
pqueue_sim.pkl, split/coarse.json); writes DIR/pwait_law.pkl {key: ms}."""
import json, math, pickle, sys, bisect
D = sys.argv[1]; T = float(sys.argv[2]); SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
TAG = sys.argv[4] if len(sys.argv) > 4 else ''
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
P = pickle.load(open(f'{D}/psteps_sim.pkl', 'rb'))
if len(next(iter(P.values()))[0]) == 4:  # pside.py's (enter, exit, dummy, step): add whole-group flags
    dum = {}
    for L in P.values():
        for t in L: dum[t[3]] = dum.get(t[3], 0) + bool(t[2])
    P = {r: sorted((t[3], t[0], t[1], bool(t[2]), bool(t[2]) and dum[t[3]] == len(P)) for t in L) for r, L in P.items()}
ps = pickle.load(open(f'{D}/pside_sim.pkl', 'rb'))
pq = pickle.load(open(f'{D}/pqueue_sim.pkl', 'rb'))
co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {}
for k, v in co.items():
    a, b, c = k.split('|'); rid[(a, int(b), c)] = v['rid']
E = {r: [s[1] for s in L] for r, L in P.items()}
wd = [(s[2]-s[1])*1e3 for L in P.values() for s in L if s[4]]
print('sim whole-group dummy charge ms p10/50/90 %.2f/%.2f/%.2f, n %d; law T %.1f ms' % (pct(wd,10), pct(wd,50), pct(wd,90), len(wd), T*1e3))
EPS = 1e-6
out, cls = {}, {'unchanged': 0, 'wake run': 0, 'mid-chain': 0}
dlt = []
miss = 0
for key, o in pq.items():
    k2 = key if key in rid else (key[0], int(key[1]), key[2])
    if k2 not in rid or rid[k2] not in ps: miss += 1; continue
    p = ps[rid[k2]]; r = p['rank']; f = p['enter']; a = f - o['wait']/1e3
    L = P[r]; i = bisect.bisect_left(E[r], f - 1e-9) - 1   # step right before f
    j = i
    contiguous = f - L[i][2] < 5e-3
    while contiguous and j >= 0 and L[j][4] and (j == i or L[j+1][1] - L[j][2] < 5e-3):
        j -= 1
    if j == i:
        out[key] = o['wait']; cls['unchanged'] += 1; continue
    c0, e_last, x_last = L[j+1][1], L[i][1], L[i][2]
    b = a if a >= e_last else 0.5*(e_last + x_last)
    if SCALE != 1.0: b = max(a, c0) + SCALE*(b - max(a, c0))  # the block, scaled (Store loads at another speed)
    if c0 >= a - EPS: cls['wake run'] += 1
    else: cls['mid-chain'] += 1
    fn = c0 + T*max(1, math.ceil((b - c0)/T - 1e-9))
    w = (fn - a)*1e3
    out[key] = w; dlt.append(w - o['wait'])
print('requests', len(out), 'missing', miss, cls)
print('delta ms (changed) p10/50/90 %.1f/%.1f/%.1f mean %.1f' % (pct(dlt,10), pct(dlt,50), pct(dlt,90), sum(dlt)/len(dlt)))
old = [o['wait'] for o in pq.values()]; new = list(out.values())
print('engine wait sim p50/p90 %.1f/%.1f -> law %.1f/%.1f' % (pct(old,50), pct(old,90), pct(new,50), pct(new,90)))
q_old = [o['queue'] for o in pq.values()]; q_new = [pq[k]['front'] + out[k] for k in out]
print('P queue (front + wait) sim p50/p90 %.1f/%.1f -> law %.1f/%.1f' % (pct(q_old,50), pct(q_old,90), pct(q_new,50), pct(q_new,90)))
pickle.dump(out, open(f'{D}/pwait_law{TAG}.pkl', 'wb'))
