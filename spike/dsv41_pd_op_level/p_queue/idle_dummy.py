"""Whole-group (idle DP group) dummy steps of P records: per record and rank,
count, entry->exit and entry->next pull (IDLE_GROUP_PERIOD's measure), the
host launch window (t_launch_ns span), device busy (d_busy_ns); and the same
for steps where only one rank is a dummy (beside a peer's prefill)."""
import json, sys, bisect
from pathlib import Path
def pct(v, p):
    v = sorted(v)
    if not v: return float('nan')
    k = (len(v)-1)*p/100; f = int(k); c = min(f+1, len(v)-1)
    return v[f] + (v[c]-v[f])*(k-f)
def st(v): return 'n %5d p10 %6.1f p50 %6.1f p90 %6.1f' % (len(v), pct(v,10), pct(v,50), pct(v,90)) if v else 'n 0'
for root in sys.argv[1:]:
    d = Path(root)/'prefill/steps'
    S = {}; P = {}
    for r in (0, 1):
        S[r] = {s['step']: s for s in map(json.loads, open(d/f'dp{r}.jsonl'))}
        P[r] = sorted(x['t_pull_ns'] for x in map(json.loads, open(d/f'dp{r}.pulls.jsonl')) if 't_pull_ns' in x)
    keys = sorted(set(S[0]) & set(S[1]))
    both = [k for k in keys if S[0][k]['is_dummy_run'] and S[1][k]['is_dummy_run']]
    print(root, 'steps', len(keys), 'whole-group dummies', len(both))
    for r in (0, 1):
        ee = [(S[r][k]['t_exit_ns']-S[r][k]['t_enter_ns'])/1e6 for k in both]
        per = []
        for k in both:
            s = S[r][k]; i = bisect.bisect_right(P[r], s['t_exit_ns'])
            if i < len(P[r]): per.append((P[r][i]-s['t_enter_ns'])/1e6)
        launch = [(S[r][k]['t_launch_ns'][1]-S[r][k]['t_launch_ns'][0])/1e6 for k in both if S[r][k].get('t_launch_ns')]
        busy = [S[r][k]['d_busy_ns']/1e6 for k in both if S[r][k].get('d_busy_ns')]
        rows = {tuple(map(tuple, S[r][k].get('rows', []))) for k in both}
        print(f'  dp{r} entry->exit {st(ee)}')
        print(f'      entry->next pull {st(per)}')
        print(f'      launch window {st(launch)} | d_busy {st(busy)} | rows {list(rows)[:3]}')
