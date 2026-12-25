"""Per request: the trailing whole-group dummy run before its first prefill (sim or real), its length in
dummies and ms, and the block b - c0 (sim). usage: chain_stats.py DIR"""
import json, pickle, sys, bisect, math
D = sys.argv[1]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
P = pickle.load(open(f'{D}/psteps_sim.pkl', 'rb')); ps = pickle.load(open(f'{D}/pside_sim.pkl', 'rb'))
pq = pickle.load(open(f'{D}/pqueue_sim.pkl', 'rb')); co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {tuple([k.split('|')[0], int(k.split('|')[1]), k.split('|')[2]]): v['rid'] for k, v in co.items()}
E = {r: [s[1] for s in L] for r, L in P.items()}
rows = []
for key, o in pq.items():
    p = ps[rid[key]]; r = p['rank']; f = p['enter']; a = f - o['wait']/1e3
    L = P[r]; i = bisect.bisect_left(E[r], f - 1e-9) - 1; j = i
    contiguous = f - L[i][2] < 5e-3
    while contiguous and j >= 0 and L[j][4] and (j == i or L[j+1][1] - L[j][2] < 5e-3): j -= 1
    n = i - j
    if n == 0: rows.append(('none', 0, 0, 0, o['wait'])); continue
    c0 = L[j+1][1]
    kind = 'wake' if c0 >= a - 1e-6 else 'mid'
    rows.append((kind, n, (f - max(a, c0))*1e3, (c0 - a)*1e3, o['wait']))
for kind in ('wake', 'mid', 'none'):
    R = [x for x in rows if x[0] == kind]
    if not R: continue
    print(kind, len(R), 'dummies in run p50/p90/max %.0f/%.0f/%d' % (pct([x[1] for x in R],50), pct([x[1] for x in R],90), max(x[1] for x in R)),
          '| run after arrival ms p50/p90 %.1f/%.1f' % (pct([x[2] for x in R],50), pct([x[2] for x in R],90)),
          '| c0 - a ms p50/p90 %.1f/%.1f' % (pct([x[3] for x in R],50), pct([x[3] for x in R],90)),
          '| wait p50/p90 %.1f/%.1f' % (pct([x[4] for x in R],50), pct([x[4] for x in R],90)))
W = [x[2] for x in rows if x[0] == 'wake']
for lim in (10, 20, 30, 40, 50, 60, 80, 100):
    print('  wake runs longer than %d ms: %d' % (lim, sum(w > lim for w in W)))
