#!/bin/bash
# k2laws.sh: in the untimed container, K2's law store re-keyed without a refit to the measured tree's ATOM digest by its
# own scripts/compass/pair/rekey.py, its software stack kept, into IN/laws/K2. The store and its tokens: K2's input
# package (IN/k2pkg/law_store; K2_TOKENS, default its four "P-step D-step P-host D-host") or else IN/k2/store with every
# --step-linear and --host-laws word of IN/k2/points/*.json. Writes IN/laws/K2.env (OLD=NEW a line, k2cmd.py) and
# IN/laws/K2.tokens (the new tokens in the old ones' order, the launcher's LAWS). The source is read only (a copy is
# re-keyed). From the package, each host entry's flydsl_signature stalls (K2's first compiles, fitted under its aiter)
# leave the copy before the re-key, by the Ruling (b) on #5671. ENGINE_TERMS, HOST_TERMS and STEP_TERMS pass to
# rekey.py when a refusal asks for them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=$(cd "$HERE/../.." && pwd); IN=${IN:?}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T
D=$(cd / && python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())')
if [ -d "$IN/k2pkg" ]; then
  SRC=$IN/k2pkg/law_store; set -- ${K2_TOKENS:-6bc89f8f56d9 1ececdc3a531 8d12ca4e7ea0 f7636682df19}
  STEPS="$1,$2" HOSTS="$3,$4"
else
  SRC=$IN/k2/store
  read -r STEPS HOSTS < <(python3 -I - "$IN/k2" <<'PY'
import glob, json, sys
steps, hosts = [], []
for p in sorted(glob.glob(f"{sys.argv[1]}/points/*.json")):
    r = json.load(open(p)); s = r.get("ran", r)["server"]
    for flag, acc in (("--step-linear", steps), ("--host-laws", hosts)):
        acc += [s[i + 1] for i, w in enumerate(s) if w == flag and s[i + 1] not in acc]
print(",".join(steps), ",".join(hosts))
PY
)
fi
STACK=$(python3 -I -c 'import glob, json, sys
s = {json.load(open(e))["key"].get("software_stack") for e in glob.glob(sys.argv[1] + "/*/*/entry.json")} - {None}
sys.exit(f"k2laws: stacks {s}") if len(s) != 1 else print(s.pop())' "$SRC")
echo "tree $T ($(git -C "$T" rev-parse HEAD)), ATOM digest $D, store $SRC, stack '$STACK', step ${STEPS//,/ }, host ${HOSTS//,/ }"
rm -rf "$IN/laws/K2" /tmp/rekey_K2; mkdir -p "$IN/laws"; cp -a "$SRC" /tmp/rekey_K2
find /tmp/rekey_K2 -xtype l -print -delete | sed 's/^/dropped dangling link: /'
if [ -d "$IN/k2pkg" ]; then  # the Ruling (b) on #5671: K2's first compiles go unpriced, their host term out of the copy
  python3 -I - /tmp/rekey_K2 <<'PY'
import glob, json, sys
for f in sorted(glob.glob(f"{sys.argv[1]}/host_laws/*/params*.json")):
    p = json.load(open(f))
    for k, v in list(p.get("stalls", {}).items()):
        if v.get("key") == "flydsl_signature":
            print(f"unpriced first compiles: {f.split('/')[-2][-12:]} stalls.{k} {json.dumps(v)[:300]}")
            del p["stalls"][k]
    if p.get("stalls") == {}:
        del p["stalls"]
    json.dump(p, open(f, "w"), indent=1)
PY
fi
(cd / && python3 "$T/scripts/compass/pair/rekey.py" /tmp/rekey_K2 "$IN/laws/K2" "$D" "$STACK" ${STEPS//,/ } -- ${HOSTS//,/ }) |
  tee "$IN/laws/K2.rekey.log"
rm -rf /tmp/rekey_K2
NEW=$(grep '^TOKENS' "$IN/laws/K2.rekey.log" | cut -d' ' -f2-)
echo "$NEW" > "$IN/laws/K2.tokens"
set -- $NEW; for old in ${STEPS//,/ } ${HOSTS//,/ }; do echo "$old=$1"; shift; done | tee "$IN/laws/K2.env"
