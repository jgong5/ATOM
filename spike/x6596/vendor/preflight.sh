# preflight.sh: the pre-flight's one look (v5.5, ctrix 12-28), sourced by bst_drive.sh (before the timed cells) and by
# bst_pf.sh (run_bst.sh's check-only mode). Needs log(), RUNSD and A_CPUS A_SIBS B_CPUS B_SIBS OURS (the lanes and ours).
# preflight prints what refuses (nothing when the node is quiet) and logs what it allows:
#   - `podman ps -a` (this uid's containers): another container that runs refuses; one created, exited or stopped is
#     allowed and logged (v5.4); PF_OWN_RUNNING=log (check-only) logs this uid's running ones instead of refusing;
#   - container processes of other uids (conmon, containerd-shim, runc, crun, docker-proxy, podman), found by uid (`ps`
#     prints xingjche_qle as xingjch+, so v5.4's name compare refused our own podman on gpu-55 12:46Z): each is measured
#     over a 20 s sample and allowed and logged (pid, uid, user, CPU, command) under 0.05 core; at or over 0.05 core, or
#     gone before the sample's end, it refuses;
#   - busy cores outside the lanes and ours over the same sample: over 2 refuses (v5.3, unchanged); logged each look.
# Stubs for tests: PATH (ps, podman), PF_PROC (a /proc with stat and <pid>/{stat,cmdline}), PF_SAMPLE_S (20).
preflight() {
  local x
  x=$(podman ps -a --format '{{.Names}} {{.State}}' 9>&- | grep -v "^xingjche_${RUNSD}_" || true)
  local idle; idle=$(echo "$x" | awk '$2 ~ /^(created|exited|stopped)$/' | tr '\n' ';')
  [ -z "$idle" ] || log "pre-flight: allowed, not running: $idle"
  x=$(echo "$x" | awk 'NF && $2 !~ /^(created|exited|stopped)$/' | tr '\n' ';')
  if [ -n "$x" ] && [ "${PF_OWN_RUNNING:-}" = log ]; then  # check-only (bst_pf.sh): the shared lease's own work is ours
    log "pre-flight (check-only): this uid's running containers, not judged: $(echo "$x" | cut -c1-400)"
  elif [ -n "$x" ]; then
    echo "other containers running (or not created/exited): $(echo "$x" | cut -c1-400)"
  fi
  x=$(ps -eo uid=,pid=,comm= 9>&- | awk -v me="$(id -u)" '$3 ~ /^(conmon|containerd-shim.*|runc|crun|docker-proxy|podman)$/ && $1 != me {print $1, $2, $3}')
  python3 -I - "$A_CPUS,$A_SIBS,$B_CPUS,$B_SIBS,$OURS" "$x" <<'PY' 9>&- | while IFS= read -r x; do
import os, pwd, sys, time
LIMIT = 0.05  # core, each process, over the sample (ctrix 12-28)
spec, cand = sys.argv[1], [c.split() for c in sys.argv[2].splitlines() if len(c.split()) == 3]  # uid pid comm
P, S, HZ = os.environ.get("PF_PROC", "/proc"), float(os.environ.get("PF_SAMPLE_S", "20")), os.sysconf("SC_CLK_TCK")
def cpus(spec):
    s = set()
    for part in filter(None, spec.split(",")):
        a, _, b = part.partition("-"); s.update(range(int(a), int(b or a) + 1))
    return s
def stat():
    r = {}
    for line in open(f"{P}/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            p = line.split(); v = list(map(int, p[1:9])); r[int(p[0][3:])] = (sum(v), v[3] + v[4])
    return r
def ticks(pid):  # utime + stime (stat fields 14 and 15); None when the process is gone
    try:
        s = open(f"{P}/{pid}/stat").read(); v = s[s.rindex(")") + 2:].split(); return int(v[11]) + int(v[12])
    except (OSError, ValueError, IndexError):
        return None
def cmd(pid):
    try:
        return open(f"{P}/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()[:160] or "-"
    except OSError:
        return "?"
def user(uid):
    try:
        return pwd.getpwuid(int(uid)).pw_name
    except (KeyError, ValueError):
        return "?"
mine = cpus(spec); a, ta, t0 = stat(), {c[1]: ticks(c[1]) for c in cand}, time.monotonic()
time.sleep(S)
b, tb, dt = stat(), {c[1]: ticks(c[1]) for c in cand}, time.monotonic() - t0
refuse = []
for uid, pid, comm in cand:
    use = (tb[pid] - ta[pid]) / HZ / dt if ta[pid] is not None and tb[pid] is not None else None
    what = f"{pid}/{user(uid)} (uid {uid})/{'gone' if use is None else f'{use:.3f} core'}/{comm}: {cmd(pid)}"
    if use is not None and use < LIMIT:
        print(f"LOG pre-flight: allowed, under {LIMIT} core over {dt:.0f} s: {what}")
    else:
        refuse.append(what)
if refuse:
    print(f"other users' container processes at or over {LIMIT} core (or gone) over {dt:.0f} s, pid/user/use/command: {'; '.join(refuse)[:700]}")
busy = sum(((b[c][0] - a[c][0]) - (b[c][1] - a[c][1])) / max(1, b[c][0] - a[c][0]) for c in b if c in a and c not in mine)
print(f"LOG pre-flight: {busy:.2f} busy cores outside the lanes and ours over {dt:.0f} s (over 2 refuses)")
if busy > 2:
    top = os.popen("ps -eo pcpu=,user:32=,comm= --sort=-pcpu | head -5").read().split("\n")
    print(f"load outside our lanes: {busy:.1f} busy cores (over 2); top: {'; '.join(x.strip() for x in top if x.strip())}")
PY
    case $x in "LOG "*) log "${x#LOG }" ;; *) echo "$x" ;; esac
  done
}
