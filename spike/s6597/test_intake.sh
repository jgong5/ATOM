#!/bin/bash
# test_intake.sh: intake.py's checks seen to pass on a stub package laid out as K2's (Perry's run_k2_point.sh contract)
# and to refuse each fault: a changed file, an unlisted file, early handoff turned on, laws keyed to two digests, a
# missing point. Stdlib and bash only (runs on g27). Prints one line a case and "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
ok=0 n=0
mk() {  # DIR [EH]: a stub package; EH, the launcher's ATOM_PD_EARLY_HANDOFF value
  local P=$1
  mkdir -p "$P/cmds" "$P/side_laws"
  for k in step_linear_law/x-aaaa00000001 step_linear_law/x-aaaa00000002 host_laws/y-bbbb00000001 host_laws/y-bbbb00000002; do
    mkdir -p "$P/law_store/$k"
    echo '{"key": {"atom_src": "66015dd7", "software_stack": "rocm 7.2.4 / aiter c2f06e016 / rccl 2.27.7"}}' > "$P/law_store/$k/entry.json"
  done
  echo '{}' > "$P/side_laws/send_card.json"
  echo "aaaa00000001 aaaa00000002 bbbb00000001 bbbb00000002" > "$P/cmds/tokens.txt"
  printf 'point\tconcurrency\n' > "$P/cmds/points.tsv"
  for p in 1 16 64 120 128 140 160 256; do printf 'c%s\t%s\n' $p $p >> "$P/cmds/points.tsv"; done
  cat > "$P/cmds/run_hp_point.sh" <<SH
read -r SP SD HP HD <<< "\$LAWS"
printf 'ALL %s\n' COMPASS_PP_QUIET=1 ATOM_PD_EARLY_HANDOFF=${2:-0} "COMPASS_KV_SEND_CARD=\$PKG/side_laws/send_card.json"
printf 'DEPLOY %s\n' "\$T/scripts/compass/deploy.sh" "\$2/deploy" run --step-linear "\$SP" --step-linear "\$SD" --host-laws "\$HP" --host-laws "\$HD"
printf 'CLIENT %s\n' "\$T/scripts/compass/client.sh" "\$2/\$1" --concurrency 1
SH
  (cd "$P" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256)
}
case_() {  # WANT DESCRIPTION PKG: WANT ok or refused
  local got; python3 -I "$H/intake.py" "$3" > "$T/out.txt" 2>&1 && got=ok || got=refused
  n=$((n + 1)); if [ "$got" = "$1" ]; then ok=$((ok + 1)); echo "PASS $2"; else echo "FAIL $2 (got $got)"; tail -5 "$T/out.txt"; fi
}
mk "$T/good"; case_ ok "a whole stub package passes" "$T/good"
grep -q '^ok   c160: DEPLOY.s laws aaaa00000001 aaaa00000002 bbbb00000001 bbbb00000002' "$T/out.txt" && grep -q 'COMPASS_KV_SEND_CARD' "$T/out.txt" &&
  { ok=$((ok + 1)); echo "PASS its report names each point's laws and the switch words"; } || echo "FAIL its report"; n=$((n + 1))
mk "$T/changed"; echo x >> "$T/changed/side_laws/send_card.json"; case_ refused "a file changed after its manifest" "$T/changed"
mk "$T/unlisted"; echo x > "$T/unlisted/extra.txt"; case_ refused "a file the manifest does not list" "$T/unlisted"
mk "$T/eh" 1; case_ refused "the launcher turns early handoff on" "$T/eh"
mk "$T/keys"; sed -i 's/66015dd7/deadbeef/' "$T/keys/law_store/host_laws/y-bbbb00000001/entry.json"
(cd "$T/keys" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256); case_ refused "laws keyed to two ATOM digests" "$T/keys"
mk "$T/pts"; sed -i '/^c256/d' "$T/pts/cmds/points.tsv"
(cd "$T/pts" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256); case_ refused "points.tsv without c256" "$T/pts"
mk "$T/dig"; python3 -I "$H/intake.py" "$T/dig" DIGEST=0000 > "$T/out.txt" 2>&1 && r=ok || r=refused
n=$((n + 1)); [ $r = refused ] && { ok=$((ok + 1)); echo "PASS laws keyed to another digest than DIGEST="; } || echo "FAIL DIGEST="
echo "$ok/$n pass"
[ $ok = $n ]
