# lease_cpus.py JOBID: on the AAC login node, the OS CPUs of Slurm job JOBID's CPU_IDs (OS = x // 2 + 128 * (x % 2)), as
# primaries and their siblings: "primaries siblings" (#5758 helper; a lane takes 16 primaries, siblings idle).
import re, subprocess, sys
out = subprocess.run(["scontrol", "show", "job", "-d", sys.argv[1]], capture_output=True, text=True, check=True).stdout
ids = []
for part in re.search(r"CPU_IDs=(\S+)", out).group(1).split(","):
    a, _, b = part.partition("-")
    ids += range(int(a), int(b or a) + 1)
os_cpus = sorted(x // 2 + 128 * (x % 2) for x in ids)
prim = [c for c in os_cpus if c < 128]
sib = [c for c in os_cpus if c >= 128]
def runs(xs):
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"{xs[i]}-{xs[j]}" if j > i else f"{xs[i]}")
        i = j + 1
    return ",".join(out)
print(runs(prim), runs(sib))
