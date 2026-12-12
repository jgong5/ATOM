#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4741: one recorded P/D round against another, per request, per conversation and per minute.

Stdlib only; reads a run's `real/` directory as deploy.sh + client.sh wrote it (request_split.json, prefill<i>/
server.log, prefill<i>/steps/dp<j>.jsonl) and, optionally, its Store owner logs and P-node load samples.

    python3 -I spike/x4741_runs.py --run r8=<r8>/real --run x=<x>/real \
        --owners r8=<r8 store logs>:g48,g53 --owners x=<x store logs>:g20,g38 --load x=<evidence>/load_g20.txt \
        --out <dir>
"""
import argparse, collections, glob, json, os, re, statistics as st, sys
from datetime import datetime, timezone
from multiprocessing import Pool

ENGINE = re.compile(r'^\[atom (\d\d:\d\d:\d\d)\] Engine \d+: Avg prompt throughput: ([\d.]+) tokens/s, .*Running: (\d+) reqs, '
                    r'Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%, Prefix cache hit rate: ([\d.]+)%')
SAVE = re.compile(r'^\[atom (\d\d:\d\d:\d\d)\] \[OFFLOAD-SAVE-PROF\] .* toks=(\d+) .* pack_ms=([\d.]+) put_ms=([\d.]+) '
                  r'store_ms=[\d.]+ total_ms=([\d.]+)(?: status=(\S+))?')
LOAD = re.compile(r'^\[atom (\d\d:\d\d:\d\d)\] \[OFFLOAD-LOAD-PROF\] .* lmc=(\d+) retrieved=(\d+) status=(\S+) .* get_ms=([\d.]+) '
                  r'.* total_ms=([\d.]+)')
GLOG = re.compile(r'^[EW]\d{8} (\d\d:\d\d:\d\d)')
ATOMT = re.compile(r'^\[atom (\d\d:\d\d:\d\d)\]')
EVENTS = {'retry_exceeded': 'transport retry counter exceeded', 'xfer_timeout': 'Failed to complete transfers',
          'cq_timeout': 'CQ completion timeout', 'load_fallback': 'falling back to prefill',
          'save_failed': 'a save failed', 'taint_set': 'marks it tainted', 'taint_seen': 'taint marker',
          'abort': 'abort_request req_id'}
PEER = re.compile(r'peer_nic: ([\d.]+):\d+@(rdma\d)')


def q(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None


def steps(path):
    """One prefill dp<j>.jsonl: per sequence its reused prefix (its final length less the tokens its chunks
    computed: GPU prefix hits and Store loads alike), final length and first/last step times; per step its enter
    time, host gap and device time."""
    inst = int(re.search(r'prefill(\d+)/', path).group(1))
    dp = int(re.search(r'/dp(\d+)\.jsonl$', path).group(1))
    seqs, rows = {}, []
    with open(path) as f:
        for line in f:
            if '"batch": []' in line or '"is_dummy_run": true' in line:
                continue
            s = json.loads(line)
            rows.append((s['t_enter_ns'], s.get('d_gap_ns') or 0, s.get('d_busy_ns') or 0))
            for seq, new, cum in s['batch']:
                d = seqs.setdefault(seq, {'t0': s['t_enter_ns'], 'new': 0, 'cum': 0})
                d['new'] += new
                d['cum'] = max(d['cum'], cum)
                d['t1'] = s['t_exit_ns']
    for d in seqs.values():
        d['reuse'] = max(0, d['cum'] - d['new'])
    return inst, dp, seqs, rows


def handoffs(d):
    """Client response id -> (prefill instance, its dp rank, its seq): the decode's transfers.jsonl names the
    prefill's handshake port, dp rank and transfer id, and a prefill's transfer id is its step records' seq id."""
    port = {}
    for i in range(4):
        m = re.search(r'handshake_port\\?":\\? (\d+)', open(os.path.join(d, f'prefill{i}.sh')).read())
        port[int(m[1])] = i
    out = {}
    for f in glob.glob(os.path.join(d, 'decode*/steps/transfers.jsonl')):
        for line in open(f):
            t = json.loads(line)
            out[t['response_id']] = (port[t['remote_handshake_port']], t['remote_dp_rank'], t['transfer_id'])
    return out


def serverlog(path, day0):
    inst = int(re.search(r'prefill(\d+)/', path).group(1))
    out = collections.defaultdict(list)
    ev = collections.defaultdict(list)
    peers = collections.Counter()
    sec = lambda hms: day0 + sum(int(x) * m for x, m in zip(hms.split(':'), (3600, 60, 1)))
    with open(path, errors='replace') as f:
        for line in f:
            m = ENGINE.match(line)
            if m:
                out['engine'].append((sec(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5]), float(m[6])))
                continue
            m = SAVE.match(line)
            if m:
                out['save'].append((sec(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5]), m[6] or 'ok'))
                continue
            m = LOAD.match(line)
            if m:
                out['load'].append((sec(m[1]), int(m[2]), int(m[3]), m[4], float(m[5]), float(m[6])))
                continue
            for k, pat in EVENTS.items():
                if pat in line:
                    t = GLOG.match(line) or ATOMT.match(line)
                    if t:
                        ev[k].append(sec(t[1]))
                    if k == 'retry_exceeded':
                        p = PEER.search(line)
                        peers[p[1]] += 1 if p else 0
    return inst, dict(out), dict(ev), dict(peers)


def run(label, d, pool):
    reqs = json.load(open(os.path.join(d, 'request_split.json')))['requests']
    t_start = min(int(r['start_ns']) for r in reqs) / 1e9
    day0 = datetime.fromtimestamp(t_start, timezone.utc).replace(hour=0, minute=0, second=0).timestamp()
    files = sorted(glob.glob(os.path.join(d, 'prefill*/steps/dp*.jsonl')))
    files = [f for f in files if re.search(r'/dp\d+\.jsonl$', f)]
    seqs_all, gaps = {}, collections.defaultdict(list)
    for inst, dp, seqs, rows in pool.map(steps, files):
        for seq, s in seqs.items():
            seqs_all[(inst, seq)] = s
        gaps[inst] += rows
    by_rid = {}
    for rid, (inst, dp, seq) in handoffs(d).items():
        s = seqs_all.get((inst, seq))
        if s:
            by_rid[rid] = (inst, s['reuse'], s['cum'], s['t0'], s['t1'], dp)
    # monotonic (P node) -> epoch: server.json's clock pair when recorded, else the lower envelope of first-token
    # time less the prefill's last chunk exit over all requests
    off = {}
    for i in range(4):
        sj = json.load(open(os.path.join(d, f'prefill{i}/server.json')))
        if 'clock_ns' in sj:
            off[i] = (sj['clock_ns'][0] - sj['clock_ns'][1]) / 1e9
    if len(off) < 4:
        ds = sorted((int(r['start_ns']) / 1e9 + r['ttft_s']) - by_rid[r['response_id']][4] / 1e9 for r in reqs
                    if r.get('response_id') in by_rid and r.get('ttft_s'))
        for i in range(4):
            off.setdefault(i, ds[len(ds) // 200])
    logs = {}
    for inst, out, ev, peers in pool.starmap(serverlog, [(os.path.join(d, f'prefill{i}/server.log'), day0) for i in range(4)]):
        logs[inst] = (out, ev, peers)
    return dict(label=label, reqs=reqs, t_start=t_start, by_rid=by_rid, gaps=gaps, off=off, logs=logs)


def minute(R, t):
    return int((t - R['t_start']) // 60)


def per_minute(R, upto):
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R['reqs']:
        s, e = int(r['start_ns']) / 1e9, int(r['end_ns']) / 1e9
        rows[minute(R, s)]['sent'].append(1)
        if r['status'] == 'success':
            rows[minute(R, e)]['done'].append(1)
            rows[minute(R, e)]['ttft'].append(r['ttft_s'])
        x = R['by_rid'].get(r.get('response_id'))
        if x:
            m = minute(R, x[4] / 1e9 + R['off'][x[0]])
            rows[m]['reuse'].append(x[1]); rows[m]['prompt'].append(x[2])
    for i, (out, ev, _) in R['logs'].items():
        for t, _tp, run_, wait, kv, hit in out.get('engine', []):
            rows[minute(R, t)]['wait'].append(wait); rows[minute(R, t)]['hit'].append(hit)
        for t, toks, pack, put, tot, status in out.get('save', []):
            rows[minute(R, t)]['pack'].append(pack); rows[minute(R, t)]['put'].append(put)
            if status != 'ok':
                rows[minute(R, t)]['save_bad'].append(1)
        for t, lmc, got, status, get, tot in out.get('load', []):
            rows[minute(R, t)]['get'].append(get)
            if status != 'ok':
                rows[minute(R, t)]['load_bad'].append(1)
        for k, ts in ev.items():
            for t in ts:
                rows[minute(R, t)]['ev_' + k].append(1)
        for t, gap, busy in R['gaps'][i]:
            m = minute(R, t / 1e9 + R['off'][i])
            rows[m]['gap'].append(gap / 1e6); rows[m]['busy'].append(busy / 1e6)
    table, cum = [], 0
    for m in range(0, upto):
        x = rows[m]
        cum += len(x['done'])
        table.append(dict(min=m, sent=len(x['sent']), done=len(x['done']), cum_done=cum, ttft_p50=q(x['ttft'], .5),
                          reuse_pct=round(100 * sum(x['reuse']) / sum(x['prompt']), 1) if x['prompt'] else None,
                          p_wait=round(st.mean(x['wait']), 1) if x['wait'] else None,
                          p_hit=round(st.mean(x['hit']), 1) if x['hit'] else None,
                          pack_p90=q(x['pack'], .9), put_p90=q(x['put'], .9), get_p90=q(x['get'], .9),
                          save_bad=len(x['save_bad']), load_bad=len(x['load_bad']),
                          gap_p90_ms=q(x['gap'], .9), busy_sum_s=round(sum(x['busy']) / 1e3, 1),
                          **{k: len(v) for k, v in x.items() if k.startswith('ev_')}))
    return table


def per_instance(R, t_cut=None):
    """Per prefill instance: requests, reused share of prompt tokens; before/after t_cut (epoch s) when given."""
    out = collections.defaultdict(lambda: collections.Counter())
    for r in R['reqs']:
        x = R['by_rid'].get(r.get('response_id'))
        if not x:
            continue
        part = 'all' if t_cut is None else ('before' if x[4] / 1e9 + R['off'][x[0]] < t_cut else 'after')
        c = out[(part, x[0])]
        c['n'] += 1; c['reuse'] += x[1]; c['prompt'] += x[2]
    return {f'{p}/P{i}': dict(n=c['n'], reuse_pct=round(100 * c['reuse'] / c['prompt'], 1), mean_prompt=c['prompt'] // c['n'])
            for (p, i), c in sorted(out.items())}


def per_conversation(R, t_cut=None):
    """Consecutive turns of one conversation (by start): share on the same prefill instance as the turn before; and
    for turns that overlap an earlier sibling still in flight, share on that sibling's instance."""
    conv = collections.defaultdict(list)
    for r in R['reqs']:
        x = R['by_rid'].get(r.get('response_id'))
        if x:
            conv[r['conversation_id']].append((int(r['start_ns']) / 1e9, int(r['end_ns']) / 1e9, x[0]))
    out = collections.defaultdict(collections.Counter)
    for turns in conv.values():
        turns.sort()
        for a, b in zip(turns, turns[1:]):
            part = 'all' if t_cut is None else ('before' if b[0] < t_cut else 'after')
            c = out[part]
            c['pairs'] += 1; c['same'] += a[2] == b[2]
            if b[0] < a[1]:
                c['overlap'] += 1; c['overlap_same'] += a[2] == b[2]
        n_inst = len({t[2] for t in turns})
        out['convs'][n_inst] += 1
    res = {}
    for part, c in out.items():
        if part == 'convs':
            res['instances_per_conversation'] = dict(sorted(c.items()))
        else:
            res[part] = dict(pairs=c['pairs'], same_instance_pct=round(100 * c['same'] / c['pairs'], 1),
                             overlapping=c['overlap'], overlapping_same_pct=round(100 * c['overlap_same'] / max(1, c['overlap']), 1))
    return res


def owners(spec, t0, t1):
    """Store owner logs DIR:node,node: per owner node, endpoint re-establishments inside [t0, t1]."""
    d, nodes = spec.split(':')
    res = {}
    for n in nodes.split(','):
        c = collections.Counter()
        for f in glob.glob(os.path.join(d, f'owner_*{n}_n*_*.log')):
            text = open(f, errors='replace').read()
            m = re.search(r'I(\d{8}) (\d\d:\d\d:\d\d)', text)
            if not m:
                continue
            day = datetime.strptime(m[1], '%Y%m%d').replace(tzinfo=timezone.utc).timestamp()
            start = day + sum(int(x) * k for x, k in zip(m[2].split(':'), (3600, 60, 1)))
            if not (t0 - 5400 < start < t1):  # owners mounted for this round, not an earlier one
                continue
            size = re.search(r'Mounting segment: (\d+) bytes', text)
            c['owners'] += 1; c['GiB'] += int(size[1]) >> 30 if size else 0
            for line in text.splitlines():
                g = re.match(r'[EWI](\d{8}) (\d\d:\d\d:\d\d)', line)
                if g and 'Re-establish connection' in line:
                    t = datetime.strptime(g[1], '%Y%m%d').replace(tzinfo=timezone.utc).timestamp() + \
                        sum(int(x) * k for x, k in zip(g[2].split(':'), (3600, 60, 1)))
                    if t0 <= t <= t1:
                        c['reestablish'] += 1
        res[n] = dict(c)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='LABEL=DIR (the run\'s real/ directory)')
    ap.add_argument('--owners', action='append', default=[], help='LABEL=STORE_LOG_DIR:node,node')
    ap.add_argument('--minutes', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    with Pool(a.jobs) as pool:
        for spec in a.run:
            label, d = spec.split('=', 1)
            R = run(label, d, pool)
            ev_all = collections.defaultdict(list)
            peers = collections.Counter()
            for i, (out, ev, pc) in R['logs'].items():
                peers.update(pc)
                for k, ts in ev.items():
                    ev_all[k] += ts
            taint = min(ev_all['taint_set'] + ev_all['taint_seen'], default=None)
            first = {k: round(min(v) - R['t_start']) for k, v in ev_all.items() if v}
            reqs = R['reqs']
            joined = sum(1 for r in reqs if r.get('response_id') in R['by_rid'])
            ph = collections.Counter(r['phase'] for r in reqs)
            warm_end = max((int(r['end_ns']) / 1e9 for r in reqs if r['phase'] == 'warmup'), default=None)
            prof_start = min((int(r['start_ns']) / 1e9 for r in reqs if r['phase'] == 'profiling'), default=None)
            res[label] = dict(
                dir=d, requests=dict(ph), joined_to_prefill=joined, t_start_utc=datetime.fromtimestamp(R['t_start'], timezone.utc).isoformat(),
                clock_offsets_s=R['off'],
                warmup_s=round(prof_start - R['t_start']) if prof_start else None,
                warmup_last_end_s=round(warm_end - R['t_start']) if warm_end else None,
                profiling_done=sum(1 for r in reqs if r['phase'] == 'profiling' and r['status'] == 'success'),
                first_event_s=first, event_counts={k: len(v) for k, v in ev_all.items() if v}, retry_exceeded_peers=dict(peers),
                taint_s=round(taint - R['t_start']) if taint else None,
                per_instance=per_instance(R), per_instance_split=per_instance(R, taint) if taint else None,
                per_conversation=per_conversation(R), per_conversation_split=per_conversation(R, taint) if taint else None,
                minutes=per_minute(R, a.minutes))
            for ospec in a.owners:
                ol, od = ospec.split('=', 1)
                if ol == label:
                    t1 = max(int(r['end_ns']) for r in reqs) / 1e9
                    res[label]['owner_nodes'] = owners(od, R['t_start'], t1)
            del R
    json.dump(res, open(os.path.join(a.out, 'runs.json'), 'w'), indent=1)
    labels = list(res)
    for L in labels:
        r = res[L]
        print(f'== {L}: {r["requests"]}, joined {r["joined_to_prefill"]}, warm-up {r["warmup_s"]} s, profiling done '
              f'{r["profiling_done"]}, taint at +{r["taint_s"]} s')
        print('   first events (s after client start):', r['first_event_s'])
        print('   event counts:', r['event_counts'], 'retry-exceeded peers:', r['retry_exceeded_peers'])
        print('   owner nodes:', r.get('owner_nodes'))
        print('   per instance:', r['per_instance'])
        if r['per_instance_split']:
            print('   per instance before/after taint:', r['per_instance_split'])
        print('   per conversation:', r['per_conversation'])
        if r['per_conversation_split']:
            print('   per conversation before/after taint:', r['per_conversation_split'])
    cols = ['done', 'cum_done', 'ttft_p50', 'reuse_pct', 'p_wait', 'p_hit', 'pack_p90', 'put_p90', 'get_p90', 'load_bad', 'gap_p90_ms']
    print('\nmin | ' + ' | '.join(f'{c} ' + '/'.join(labels) for c in cols))
    for m in range(a.minutes):
        row = [res[L]['minutes'][m] for L in labels]
        if not any(x['sent'] or x['done'] for x in row):
            continue
        print(f'{m:3d} | ' + ' | '.join('/'.join(str(x.get(c)) for x in row) for c in cols))


if __name__ == '__main__':
    sys.exit(main())
