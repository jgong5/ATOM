"""Combined stage substitution: the sim's P engine wait by the idle-group law (pwait_law<TAG>.pkl) with lever (d)'s
per-request KV law rows (kvlaw_rows_<cell>.pkl, {variant: {key: {kv_wire, d_admit}}}), against each real's own
TTFT p90. usage: subst_kvlaw.py CELLDIR R1 R2 KVROWS TAG..."""
import pickle, sys
D, r1, r2, kvf = sys.argv[1:5]; tags = sys.argv[5:]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
runs = pickle.load(open(f'{D}/stage_rows.pkl', 'rb')); KV = pickle.load(open(kvf, 'rb')); M = runs['sim']
real90 = {n: pct([x['ttft'] for x in runs[n].values()], 90) for n in (r1, r2)}
def line(label, keys, fn):
    e = pct([fn(c) for c in keys], 90)
    d = [100*(e/real90[n]-1) for n in (r1, r2)]
    print('%-46s n %5d TTFT p90 %7.1f  vs %s %+5.1f%%  vs %s %+5.1f%%  %s' % (label, len(keys), e, r1, d[0], r2, d[1], 'within 10% of both' if all(abs(x) <= 10 for x in d) else 'NOT within'))
print('reals TTFT p90', {n: round(v, 1) for n, v in real90.items()})
base = sorted(set.intersection(*(set(v) for v in runs.values())))
line('none (sim as is)', base, lambda c: M[c]['ttft'])
for var, rows in KV.items():
    keys = [c for c in base if c in rows]
    kvsub = lambda c, rows=rows: M[c]['ttft'] - M[c]['kv_wire'] - M[c]['d_admit'] + rows[c]['kv_wire'] + rows[c]['d_admit']
    line(f'KV law {var} alone', keys, kvsub)
    for tag in tags:
        law = pickle.load(open(f'{D}/pwait_law{tag}.pkl', 'rb'))
        line(f'P queue law{tag} + KV law {var}', [c for c in keys if c in law], lambda c, law=law: kvsub(c) - M[c]['pwait'] + law[c])
