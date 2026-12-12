#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4741: P-to-D KV writes per minute and per destination D node, from the prefills' tp0.writes.jsonl
joined to the decodes' transfers.jsonl; minutes and clock offsets from x4741_runs.py's runs.json.

    python3 -I spike/x4741_kv.py <out>/runs.json LABEL [LABEL ...]
"""
import collections, glob, json, os, re, sys
from datetime import datetime


def q(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None


def main():
    res = json.load(open(sys.argv[1]))
    for label in sys.argv[2:]:
        r = res[label]
        d = r['dir']
        t_start = datetime.fromisoformat(r['t_start_utc']).timestamp()
        off = {int(k): v for k, v in r['clock_offsets_s'].items()}
        port = {}
        for i in range(4):
            m = re.search(r'handshake_port\\?":\\? (\d+)', open(os.path.join(d, f'prefill{i}.sh')).read())
            port[int(m[1])] = i
        dest = {}  # (prefill, dp, transfer id) -> decode instance's host
        for f in glob.glob(os.path.join(d, 'decode*/steps/transfers.jsonl')):
            host = json.load(open(os.path.join(os.path.dirname(os.path.dirname(f)), 'server.json')))['url'].split('//')[1].split(':')[0]
            for line in open(f):
                t = json.loads(line)
                dest[(port[t['remote_handshake_port']], t['remote_dp_rank'], t['transfer_id'])] = host
        rows = collections.defaultdict(lambda: collections.defaultdict(list))
        for f in glob.glob(os.path.join(d, 'prefill*/steps/dp*.tp0.writes.jsonl')):
            i = int(re.search(r'prefill(\d+)/', f)[1]); dp = int(re.search(r'/dp(\d+)\.tp0', f)[1])
            for line in open(f):
                w = json.loads(line)
                host = dest.get((i, dp, w['transfer_id']), '?')
                if not w['rdma']:
                    continue
                t0 = w['rdma'][0][0] / 1e9 + off[i]
                m = int((t0 - t_start) // 60)
                x = rows[(m, host)]
                x['n'].append(1)
                x['bytes'].append(sum(b for _, _, b in w['rdma']))
                x['seg_ms'].append(max((e - s) / 1e6 for s, e, _ in w['rdma']))
                if not w['success']:
                    x['failed'].append(1)
        hosts = sorted({h for _, h in rows})
        print(f'== {label}: P-to-D KV writes per minute (count / GiB / slowest-segment p99 ms / failed) by D host {hosts}')
        for m in range(0, 100):
            cells = []
            for h in hosts:
                x = rows.get((m, h))
                cells.append(f'{len(x["n"])}/{sum(x["bytes"]) / 2**30:.1f}/{q(x["seg_ms"], .99)}/{len(x["failed"])}' if x else '-')
            if any(c != '-' for c in cells):
                print(f'{m:3d} | ' + ' | '.join(cells))


if __name__ == '__main__':
    main()
