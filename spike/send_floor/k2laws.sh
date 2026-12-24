#!/bin/bash
# k2laws.sh: in the untimed container, K2's law store (IN/k2/store, read only: a copy is re-keyed) re-keyed without a
# refit to the measured tree's ATOM digest by its own scripts/compass/pair/rekey.py, its software stack kept, into
# IN/laws/K2; IN/laws/K2.env maps each old law token to its new one (OLD=NEW a line) for spike/send_floor/k2cmd.py.
# The tokens are every --step-linear and --host-laws word of IN/k2/points/*.json; the stack is the store's own, which
# every entry must share. ENGINE_TERMS, HOST_TERMS and STEP_TERMS pass to rekey.py when a refusal asks for them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=$(cd "$HERE/../.." && pwd); IN=${IN:?}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
read -r STACK STEPS HOSTS < <(python3 -I - "$IN/k2" <<'EOF'
import glob, json, sys
k2 = sys.argv[1]
stacks = {json.load(open(e))["key"].get("software_stack") for e in glob.glob(f"{k2}/store/*/*/entry.json")} - {None}
steps, hosts = [], []
for p in sorted(glob.glob(f"{k2}/points/*.json")):
    r = json.load(open(p)); s = r.get("ran", r)["server"]
    for flag, acc in (("--step-linear", steps), ("--host-laws", hosts)):
        acc += [s[i + 1] for i, w in enumerate(s) if w == flag and s[i + 1] not in acc]
if len(stacks) != 1 or not steps or not hosts:
    sys.exit(f"k2laws: stacks {stacks}, steps {steps}, hosts {hosts}")
print(stacks.pop().replace(" ", "_"), ",".join(steps), ",".join(hosts))
EOF
)
STACK=${STACK//_/ }
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D, stack '$STACK', step ${STEPS//,/ }, host ${HOSTS//,/ }"
rm -rf "$IN/laws/K2" /tmp/rekey_K2; mkdir -p "$IN/laws"; cp -a "$IN/k2/store" /tmp/rekey_K2
find /tmp/rekey_K2 -xtype l -print -delete | sed 's/^/dropped dangling link: /'
(cd / && python3 "$T/scripts/compass/pair/rekey.py" /tmp/rekey_K2 "$IN/laws/K2" "$D" "$STACK" ${STEPS//,/ } -- ${HOSTS//,/ }) |
  tee "$IN/laws/K2.rekey.log"
rm -rf /tmp/rekey_K2
set -- $(grep '^TOKENS' "$IN/laws/K2.rekey.log" | cut -d' ' -f2-)
for old in ${STEPS//,/ } ${HOSTS//,/ }; do echo "$old=$1"; shift; done | tee "$IN/laws/K2.env"
