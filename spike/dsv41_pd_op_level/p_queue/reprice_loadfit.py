"""Variant C of the P wait: the idle-group law's (pwait_law_s1.pkl) less each request's own Store load overprice,
(3.94 + 0.597 c) - (1.31 + 0.025 c) ms for c chunks of 256 tokens ((d)'s refit on cal/hi), floored for a request
that loads at one eager dummy after its wake (dp_wake 2.9 + 50.6 ms) or its law wait if shorter. Static.
usage: reprice_loadfit.py DIR PSIDE_WITH_LOADS  (writes DIR/pwait_law_C.pkl)"""
import json, pickle, sys
D, psf = sys.argv[1:3]
def pct(v, p):
    v = sorted(v); k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
A = pickle.load(open(f'{D}/pwait_law_s1.pkl', 'rb')); ps = pickle.load(open(psf, 'rb'))
co = json.load(open(f'{D}/split/coarse.json'))['sim']
rid = {(k.split('|')[0], int(k.split('|')[1]), k.split('|')[2]): v['rid'] for k, v in co.items()}
FLOOR = 2.9 + 50.6
C, n = {}, 0
for key, w in A.items():
    p = ps[rid[key]]; tok = p.get('load_tokens', 0)
    if tok:
        n += 1; c = tok / 256; delta = (3.94 - 1.31) + (0.597 - 0.025) * c
        C[key] = max(w - delta, min(w, FLOOR))
    else:
        C[key] = w
print('requests', len(C), 'with a load', n, '| pwait p50/p90: law %.1f/%.1f -> C %.1f/%.1f' % (pct(list(A.values()),50), pct(list(A.values()),90), pct(list(C.values()),50), pct(list(C.values()),90)))
pickle.dump(C, open(f'{D}/pwait_law_C.pkl', 'wb'))
