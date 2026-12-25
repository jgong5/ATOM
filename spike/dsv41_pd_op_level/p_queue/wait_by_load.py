"""P wait (receipt -> first prefill) by the request's own Store load (the 'load' kv entries of its rank's step
lines for its slot), for a run. usage: wait_by_load.py NAME RUNROOT PSIDE PQUEUE"""
import json, pickle, sys
sys.path.insert(0, '/tmp/c5384/ttft128/work'); import coarse
name, root, psf, pqf = sys.argv[1:5]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
loads = {}
for r in (0, 1):
    for l in open(f'{root}/prefill/steps/dp{r}.jsonl'):
        if '"load"' not in l: continue
        for e in json.loads(l).get('kv', []):
            if e[1] == 'load': loads[(r, e[0])] = loads.get((r, e[0]), 0) + (e[3] - e[2])
data = coarse.load(root); ps = pickle.load(open(psf, 'rb')); pq = pickle.load(open(pqf, 'rb'))
rows = []
for key, o in pq.items():
    x = data.get(key); p = x and ps.get(x['rid'])
    if not p: continue
    w = o['wait'] if 'wait' in o else o['inq'] + o['sched']
    rows.append((loads.get((p['rank'], p['slot']), 0)//256, w))
print(name, 'requests', len(rows), 'with a load', sum(1 for c, _ in rows if c))
for lo, hi in ((0, 1), (1, 64), (64, 256), (256, 1024), (1024, 10**9)):
    W = [w for c, w in rows if lo <= c < hi]
    if W: print('  own load chunks [%d,%d): n %5d wait p50 %7.1f p90 %7.1f mean %7.1f' % (lo, hi, len(W), pct(W,50), pct(W,90), sum(W)/len(W)))
