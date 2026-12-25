"""coidle.py on a cell dir (psteps 5-tuples, pside_sim, pqueue_sim from stage_rows, split/coarse.json): how each sim
request's P wait splits: own-rank prefill, peer prefill beside a dummy of this rank, whole-group dummy; all and the
tail (wait >= p90). usage: coidle2.py DIR"""
import json, pickle, sys, bisect
D = sys.argv[1]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
P = pickle.load(open(f'{D}/psteps_sim.pkl', 'rb')); ps = pickle.load(open(f'{D}/pside_sim.pkl', 'rb')); pq = pickle.load(open(f'{D}/pqueue_sim.pkl', 'rb'))
co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {(k.split('|')[0], int(k.split('|')[1]), k.split('|')[2]): v['rid'] for k, v in co.items()}
by = {}
for r, L in P.items():
    for k, a, b, d, w in L: by.setdefault(k, {})[r] = (a, b, d)
E = {r: [s[1] for s in L] for r, L in P.items()}
rows = []
for key, o in pq.items():
    p = ps[rid[key]]; r = p['rank']; f = p['enter']; w = o['wait']; a = f - w/1e3
    own = beside = whole = 0.0; L = P[r]; i = max(0, bisect.bisect_left(E[r], a) - 1)
    while i < len(L) and L[i][1] < f - 1e-9:
        k, s, e, d, _ = L[i]; ov = max(0.0, min(e, f) - max(s, a))
        if not d: own += ov
        elif by[k].get(1-r) and not by[k][1-r][2]: beside += ov
        else: whole += ov
        i += 1
    rows.append((w, own*1e3, beside*1e3, whole*1e3))
W = [x[0] for x in rows]; p90 = pct(W, 90)
print(f'n {len(rows)} wait p50/p90 {pct(W,50):.1f}/{p90:.1f}; mean ms: own-rank prefill %.1f, peer prefill beside a dummy %.1f, whole-group dummy %.1f' % tuple(sum(x[i] for x in rows)/len(rows) for i in (1,2,3)))
T = [x for x in rows if x[0] >= p90]
print('   tail (wait >= p90, n %d): own %.1f, beside %.1f, whole %.1f ms mean' % (len(T), *(sum(x[i] for x in T)/len(T) for i in (1,2,3))))
