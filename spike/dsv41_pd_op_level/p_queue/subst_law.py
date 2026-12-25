"""Stage substitution of TTFT p90 with the sim's P engine wait ('pwait') re-priced by the idle-group law
(pwait_law.pkl), alone and with other stages from a real or from a KV law's per-request values.
usage: subst_law.py CELLDIR R1 R2 [KV.pkl]  (CELLDIR holds stage_rows.pkl, pwait_law.pkl)"""
import pickle, sys
D, r1, r2 = sys.argv[1:4]; kvf = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
runs = pickle.load(open(f'{D}/stage_rows.pkl', 'rb')); law = pickle.load(open(f'{D}/pwait_law' + (sys.argv[5] if len(sys.argv) > 5 else '') + '.pkl', 'rb'))
kv = pickle.load(open(kvf, 'rb')) if kvf else None
common = sorted(set.intersection(*(set(v) for v in runs.values())) & set(law) & (set(kv) if kv else set(law)))
real90 = {n: pct([x['ttft'] for x in runs[n].values()], 90) for n in (r1, r2)}
pw = {n: (pct([x['pwait'] for x in runs[n].values()], 50), pct([x['pwait'] for x in runs[n].values()], 90)) for n in runs}
print(f'shared {len(common)}; TTFT p90 {r1} {real90[r1]:.1f} {r2} {real90[r2]:.1f}; pwait p50/p90 ' +
      ', '.join(f'{n} {a:.1f}/{b:.1f}' for n, (a, b) in pw.items()) +
      ', law %.1f/%.1f' % (pct([law[c] for c in common], 50), pct([law[c] for c in common], 90)))
M = {c: runs['sim'][c] for c in common}
def est(fn):
    return pct([fn(c) for c in common], 90)
rows = [('none (sim as is)', lambda c: M[c]['ttft']),
        ('pwait <- law', lambda c: M[c]['ttft'] - M[c]['pwait'] + law[c])]
for src in (r1, r2):
    R = runs[src]
    rows.append((f'pwait <- law, prefill+kv_wire <- {src}', lambda c, R=R: M[c]['ttft'] - M[c]['pwait'] + law[c] - M[c]['prefill'] - M[c]['kv_wire'] + R[c]['prefill'] + R[c]['kv_wire']))
    rows.append((f'pwait <- {src} (ref)', lambda c, R=R: M[c]['ttft'] - M[c]['pwait'] + R[c]['pwait']))
if kv:
    rows.append(('pwait <- law, kv_wire <- KV law', lambda c: M[c]['ttft'] - M[c]['pwait'] + law[c] - M[c]['kv_wire'] + kv[c]))
    rows.append(('kv_wire <- KV law alone', lambda c: M[c]['ttft'] - M[c]['kv_wire'] + kv[c]))
print('%-48s %9s %16s %16s %s' % ('substituted', 'est p90', f'vs {r1}', f'vs {r2}', 'both within 10%'))
for label, fn in rows:
    e = est(fn); d = {n: e/real90[n] - 1 for n in (r1, r2)}
    print('%-48s %9.1f %+15.1f%% %+15.1f%% %s' % (label, e, 100*d[r1], 100*d[r2], 'yes' if all(abs(v) <= 0.10 for v in d.values()) else 'NO'))
