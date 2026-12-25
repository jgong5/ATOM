"""c8/c128 stage substitution: the sim's P engine wait by the idle-group law (pwait_law<TAG>.pkl) and its KV stage
less lever (d)'s relay cut (103.05 -> 4.7 ms, floor F ms), against each real's own TTFT p90.
usage: subst_relay.py CELLDIR R1 R2 TAG [FLOOR_MS]"""
import pickle, sys
D, r1, r2, tag = sys.argv[1:5]; F = float(sys.argv[5]) if len(sys.argv) > 5 else 5.0
CUT = (0.10304960164485978 - 0.0047) * 1e3
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
runs = pickle.load(open(f'{D}/stage_rows.pkl', 'rb')); law = pickle.load(open(f'{D}/pwait_law{tag}.pkl', 'rb'))
common = sorted(set.intersection(*(set(v) for v in runs.values())) & set(law)); M = runs['sim']
real90 = {n: pct([x['ttft'] for x in runs[n].values()], 90) for n in (r1, r2)}
kv = {c: max(F, M[c]['kv_wire'] - CUT) for c in common}
for label, fn in (('relay cut alone', lambda c: M[c]['ttft'] - M[c]['kv_wire'] + kv[c]),
                  (f'P queue law{tag} + relay cut', lambda c: M[c]['ttft'] - M[c]['pwait'] + law[c] - M[c]['kv_wire'] + kv[c])):
    e = pct([fn(c) for c in common], 90)
    print('%-34s TTFT p90 %7.1f  vs %s %+5.1f%%  vs %s %+5.1f%%' % (label, e, r1, 100*(e/real90[r1]-1), r2, 100*(e/real90[r2]-1)))
