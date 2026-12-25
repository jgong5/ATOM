"""The same trailing-run classification on a real (validation only): per request, the run of contiguous
whole-group dummies right before its first prefill. usage: chain_real.py REALDIR PSIDE.pkl PQUEUE.pkl"""
import json, pickle, sys, bisect
from pathlib import Path
root, psf, pqf = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
S = {}
for r in (0, 1):
    S[r] = [(s['step'], s['t_enter_ns']*1e-9, s['t_exit_ns']*1e-9, s['is_dummy_run']) for s in map(json.loads, open(root/f'prefill/steps/dp{r}.jsonl'))]
dum = {}
for L in S.values():
    for k, _, _, d in L: dum[k] = dum.get(k, 0) + d
P = {r: [(k, a, b, d, d and dum[k] == 2) for k, a, b, d in L] for r, L in S.items()}
E = {r: [s[1] for s in L] for r, L in P.items()}
gaps = [P[0][i+1][1] - P[0][i][2] for i in range(len(P[0])-1) if P[0][i][4] and P[0][i+1][4]]
print('gap between contiguous whole-group dummies ms p50/p90 %.2f/%.2f' % (pct(gaps,50)*1e3, pct(gaps,90)*1e3))
G = 5e-3
ps = pickle.load(open(psf, 'rb')); pq = pickle.load(open(pqf, 'rb'))
sys.path.insert(0, "/tmp/c5384/ttft/work"); import coarse
data = coarse.load(str(root))
rows = []
for key, o in pq.items():
    x = data[key]; p = ps[x['rid']]; r = p['rank']; f = p['enter']; w = o['inq'] + o['sched']; a = f - w/1e3
    L = P[r]; i = bisect.bisect_left(E[r], f - 1e-7) - 1; j = i
    contiguous = f - L[i][2] < 5e-3
    while contiguous and j >= 0 and L[j][4] and (j == i or L[j+1][1] - L[j][2] < G): j -= 1
    n = i - j
    if n == 0: rows.append(('none', 0, 0, 0, w)); continue
    c0 = L[j+1][1]
    rows.append(('wake' if c0 >= a - 1e-6 else 'mid', n, (f - max(a, c0))*1e3, (c0 - a)*1e3, w))
for kind in ('wake', 'mid', 'none'):
    R = [x for x in rows if x[0] == kind]
    if not R: continue
    print(kind, len(R), 'dummies in run p50/p90/max %.0f/%.0f/%d' % (pct([x[1] for x in R],50), pct([x[1] for x in R],90), max(x[1] for x in R)),
          '| run after arrival ms p50/p90 %.1f/%.1f' % (pct([x[2] for x in R],50), pct([x[2] for x in R],90)),
          '| c0 - a ms p50/p90 %.1f/%.1f' % (pct([x[3] for x in R],50), pct([x[3] for x in R],90)),
          '| wait p50/p90 %.1f/%.1f' % (pct([x[4] for x in R],50), pct([x[4] for x in R],90)))
