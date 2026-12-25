#!/usr/bin/env python3
"""check_v2_equal.py OUT_DIR LIVE_INDEX: hub v2 data equality against the live published page (wuhuikx/LLM-Booster
dashboard/compass/index.html).
- internal.html: the embedded DATA and CURVES blocks are byte-identical to the live page's (and deep-equal).
- index.html (user page): every configuration and point of the live CURVES is present, and for every point the values
  real / sim_mean / err / roof / roof_err are deep-equal to the live page's (the user page drops only per-seed values, real
  lists, basis and notes); the accuracy tables (without their note / src text), KPI list, strips, calibration rows, the
  calibration note and the as-of stamp equal the live DATA. The rendered table numbers are compared by tools/hubv2_harness.js."""
import json
import os
import sys

dec = json.JSONDecoder()


def obj(s, name):
    i = s.index('const ' + name + ' = ') + len('const ' + name + ' = ')
    return dec.raw_decode(s[i:])[0]


def block(s, name, nxt):
    i = s.index('const ' + name + ' = ')
    return s[i:s.index(nxt, i)]


out, live_p = sys.argv[1], sys.argv[2]
live = open(live_p, encoding='utf-8').read()
inte = open(os.path.join(out, 'internal.html'), encoding='utf-8').read()
user = open(os.path.join(out, 'index.html'), encoding='utf-8').read()
LD, LC = obj(live, 'DATA'), obj(live, 'CURVES')
bad = 0


def ok(label, cond, extra=''):
    global bad
    print(('ok   ' if cond else 'FAIL ') + label + (' ' + extra if extra else ''))
    bad += 0 if cond else 1


# internal page
ok('internal DATA block byte-identical to live', block(inte, 'DATA', '\nconst ST') == block(live, 'DATA', '\nconst ST'))
ok('internal CURVES block byte-identical to live', block(inte, 'CURVES', '\nconst TABS') == block(live, 'CURVES', '\nconst TABS'))
ok('internal DATA deep-equal', obj(inte, 'DATA') == LD)
ok('internal CURVES deep-equal', obj(inte, 'CURVES') == LC)

# user page
UC, UD = obj(user, 'CURVES'), obj(user, 'DATA')
KEYS = ('real', 'sim_mean', 'err', 'roof', 'roof_err')
lcfg = {c['id']: c for c in LC['configs']}
ucfg = {c['id']: c for c in UC['configs']}
ok('user configurations = live', set(lcfg) == set(ucfg), str(sorted(lcfg)))
npts = nval = ndiff = 0
for cid, lc in lcfg.items():
    uc = ucfg.get(cid)
    if not uc:
        continue
    for k in ('model', 'entry', 'short', 'label', 'gpus'):
        if uc.get(k) != lc.get(k):
            ndiff += 1
            print('  config field differs', cid, k)
    up = {p['c']: p for p in uc['points']}
    for lp in lc['points']:
        npts += 1
        u = up.get(lp['c'])
        if u is None:
            ndiff += 1
            print('  missing point', cid, lp['c'])
            continue
        for k in KEYS:
            lv, uv = lp.get(k), u.get(k)
            if isinstance(lv, dict):
                nval += sum(1 for v in lv.values() if v is not None)
            if lv != uv:
                ndiff += 1
                print('  differs', cid, lp['c'], k)
    if len(up) != len(lc['points']):
        ndiff += 1
        print('  extra points on the user page', cid)
ok('user CURVES points: real / sim / err / roof / roof_err equal to live', ndiff == 0,
   f'({npts} points, {nval} non-null metric values compared, {ndiff} differences)')
ok('user CURVES models / roof meta equal', UC['models'] == LC['models'] and UC['roof'] == LC['roof'])
strip_t = lambda t: {k: v for k, v in t.items() if k not in ('note', 'src')}
ok('user accuracy tables (cols, rows, cal, flags, titles) equal live', UD['tables'] == {k: strip_t(t) for k, t in LD['tables'].items()},
   f'({len(UD["tables"])} tables, {sum(len(t["rows"]) for t in UD["tables"].values())} rows)')
for k in ('kpi', 'strips', 'cal', 'calMissing', 'asof'):
    ok('user DATA.' + k + ' equal live', UD[k] == LD[k])
for w in ('定稿', '只做检验'):
    ok('no "' + w + '" in either page', w not in user and w not in inte)
print('RESULT:', 'all equal' if not bad else f'{bad} check(s) failed')
sys.exit(1 if bad else 0)
