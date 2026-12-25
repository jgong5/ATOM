"""Variants of a sim's P engine wait for c128 (static, per request), from DIR's psteps_sim.pkl (4- or
5-tuples), pside_sim.pkl, pqueue_sim.pkl, split/coarse.json and pwait_law_s1.pkl (reprice_pwait.py):
  W_other = whole-group dummy time inside [receipt, first prefill) that is not the trailing run
  A = the idle-group law alone (pwait_law_s1)
  B = A with the whole-group waits outside the trailing run scaled by S (Store loads at another speed)
Writes DIR/pwait_B<S>.pkl. usage: reprice_c128.py DIR S"""
import json, pickle, sys, bisect
D, S = sys.argv[1], float(sys.argv[2])
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
P = pickle.load(open(f'{D}/psteps_sim.pkl', 'rb'))
if len(next(iter(P.values()))[0]) == 4:
    dum = {}
    for L in P.values():
        for t in L: dum[t[3]] = dum.get(t[3], 0) + bool(t[2])
    P = {r: sorted((t[3], t[0], t[1], bool(t[2]), bool(t[2]) and dum[t[3]] == len(P)) for t in L) for r, L in P.items()}
ps = pickle.load(open(f'{D}/pside_sim.pkl', 'rb')); pq = pickle.load(open(f'{D}/pqueue_sim.pkl', 'rb'))
A = pickle.load(open(f'{D}/pwait_law_s1.pkl', 'rb'))
co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {(k.split('|')[0], int(k.split('|')[1]), k.split('|')[2]): v['rid'] for k, v in co.items()}
E = {r: [s[1] for s in L] for r, L in P.items()}
B, Wo = {}, []
for key, o in pq.items():
    p = ps[rid[key]]; r = p['rank']; f = p['enter']; a = f - o['wait']/1e3; L = P[r]
    i = bisect.bisect_left(E[r], f - 1e-9) - 1; j = i
    cont = f - L[i][2] < 5e-3
    while cont and j >= 0 and L[j][4] and (j == i or L[j+1][1] - L[j][2] < 5e-3): j -= 1
    trail_start = L[j+1][1] if i > j else f
    k = max(0, bisect.bisect_left(E[r], a) - 1); w = 0.0
    while k < len(L) and L[k][1] < trail_start - 1e-9:
        if L[k][4]: w += max(0.0, min(L[k][2], trail_start) - max(L[k][1], a))
        k += 1
    Wo.append(w*1e3); B[key] = A[key] - (1 - S)*w*1e3
print('W_other ms p50/p90/mean %.1f/%.1f/%.1f' % (pct(Wo,50), pct(Wo,90), sum(Wo)/len(Wo)))
for name, d in (('sim', {k: o['wait'] for k, o in pq.items()}), ('A law', A), (f'B law, other whole-group waits x{S:g}', B)):
    v = list(d.values()); print('%-36s pwait p50/p90 %.1f/%.1f' % (name, pct(v,50), pct(v,90)))
pickle.dump(B, open(f'{D}/pwait_law_B{S:g}.pkl', 'wb'))
