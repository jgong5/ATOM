# SPDX-License-Identifier: MIT
"""lanes.py PRI SIB STEP [SOCK]: the lanes watch.sh gives drive.sh, from the lease's own CPU lists (lease_cpus.py's
primaries and siblings, OS numbering; an AAC node's sibling of core c is c + 128, cores 0-63 on socket 0 and 64-127 on
socket 1). Prints shell assignments (SHARED, A_CPUS, A_SIBS, B_CPUS, B_SIBS, OURS, MEMNODE, SOCKCPUS), or "REFUSE: ..."
and exits 2. Stdlib only.
  SOCK given (0 or 1): a lease shared with another task, the whole node or any grant holding our socket's cores (ctrix,
      12-29: one 7-card lease for #6597 and #6596): lane A cores 64*SOCK+0..15, lane B 64*SOCK+32..47 (timed only),
      housekeeping 64*SOCK+63 and its sibling, each of them refused unless the grant holds it; never released here;
      the whole node without SOCK refuses;
  any other grant: ours alone (watch.sh releases it by id): lane A its first 16 cores, lane B the next 16 (timed always;
      other steps when the grant holds 32), each with its siblings idle; housekeeping the sibling of the grant's last
      core, which no lane holds. Every core must sit on one socket, and every lane core's sibling must be the grant's;
      an untimed step on a grant across both sockets takes the socket holding more of its cores (ctrix 12-30, a Slurm
      grant of 0-31,112-127), a timed one refuses.
  SOCKCPUS is always the whole socket the first core sits on, so the start gate and the void line count every other
  load on it, a colleague's card included; MEMNODE is that socket's memory node.
"""

import sys


def cpus(spec):
    out = []
    for part in filter(None, spec.split(",")):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return sorted(set(out))


def spec(xs):
    xs, parts = sorted(xs), []
    for x in xs:
        if parts and x == parts[-1][1] + 1:
            parts[-1][1] = x
        else:
            parts.append([x, x])
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in parts)


def refuse(msg):
    print(f"REFUSE: {msg}")
    sys.exit(2)


def main():
    pri, sib, step = cpus(sys.argv[1]), cpus(sys.argv[2]), sys.argv[3]
    sock = sys.argv[4] if len(sys.argv) > 4 else ""
    whole = pri == list(range(128)) and sib == list(range(128, 256))
    if whole or sock:
        if sock not in ("0", "1"):
            refuse("a whole-node lease is shared: name our socket (0 or 1)")
        b = 64 * int(sock)
        a, bl, ours, shared = list(range(b, b + 16)), list(range(b + 32, b + 48)), [b + 63, b + 191], 1
        if step != "timed":
            bl = []
        mine = set(a + bl + [c + 128 for c in a + bl]) | set(ours)
        missing = sorted(mine - set(pri) - set(sib))
        if missing:
            refuse(f"a shared lease: our CPUs {spec(missing)} on socket {sock} are not the lease's")
    else:
        if step != "timed" and len({c // 64 for c in pri}) == 2:  # ctrix 12-30: Slurm gave cores of both sockets; use the larger part only
            pri = max(([c for c in pri if c // 64 == k] for k in (0, 1)), key=len)
        if len({c // 64 for c in pri}) != 1:
            refuse(f"the lease's cores {spec(pri)} span both sockets")
        need = 32 if step == "timed" else 16
        if len(pri) < need:
            refuse(f"the lease holds {len(pri)} cores ({spec(pri)}); step {step} needs {need}: two lanes of 16")
        a = pri[:16]
        bl = pri[16:32] if (step == "timed" or len(pri) >= 32) else []
        ours, shared = [pri[-1] + 128], 0
        missing = [c + 128 for c in a + bl + [pri[-1]] if c + 128 not in sib]
        if missing:
            refuse(f"the siblings {spec(missing)} of our cores are not the lease's ({spec(sib)})")
    s = a[0] // 64
    sib_of = lambda xs: [c + 128 for c in xs if c + 128 not in ours]
    out = {
        "SHARED": shared,
        "A_CPUS": spec(a),
        "A_SIBS": spec(sib_of(a)),
        "B_CPUS": spec(bl),
        "B_SIBS": spec(sib_of(bl)),
        "OURS": spec(ours),
        "MEMNODE": s,
        "SOCKCPUS": f"{64 * s}-{64 * s + 63},{64 * s + 128}-{64 * s + 191}",
    }
    print("\n".join(f"{k}={v}" for k, v in out.items()))


if __name__ == "__main__":
    main()
