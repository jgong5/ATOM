#!/bin/bash
# test_intake.sh: intake.py's checks seen to pass on a stub package laid out as the second landing's (its launcher's
# PRINT=1 contract, two client segments) and to refuse each fault: a changed file, an unlisted file, early handoff
# turned on, laws keyed to two digests, a missing point, a missing required word, a P step law without many_rows, a
# client segment without aiperf's seed. Stdlib and bash only (runs on g27). Prints one line a case and "N/N pass".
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
  echo '{"coef": {"more_rows": 1.0, "many_rows": 2.0}}' > "$P/law_store/step_linear_law/x-aaaa00000001/params.json"
  mkdir -p "$P/first_compile_seeds"; echo '{}' > "$P/first_compile_seeds/c.json"
  echo '{}' > "$P/side_laws/send_card.json"
  echo "aaaa00000001 aaaa00000002 bbbb00000001 bbbb00000002" > "$P/cmds/tokens.txt"
  printf 'point\tconcurrency\n' > "$P/cmds/points.tsv"
  for p in 1 16 64 120 128 140 160 256; do printf 'c%s\t%s\n' $p $p >> "$P/cmds/points.tsv"; done
  cat > "$P/cmds/run_hp_point.sh" <<SH
read -r SP SD HP HD <<< "\$LAWS"
printf 'ALL %s\n' COMPASS_PP_QUIET=1 ATOM_PD_EARLY_HANDOFF=${2:-0} COMPASS_KV_STAGE_BYTES=1 "COMPASS_KV_WRITE_TASKS=\$PKG/side_laws/send_card.json" \
  COMPASS_HARNESS_AIPERF_START=m31_cal10_conn COMPASS_HARNESS_SEND_ORDER_SEED=1
printf 'P_ENV %s\n' "COMPASS_HOST_LAUNCH_RUN=\$PKG/side_laws/send_card.json" "COMPASS_KV_SEND_CARD=\$PKG/side_laws/send_card.json" \
  "COMPASS_HOST_REST=\$PKG/side_laws/send_card.json" COMPASS_HTTP_TURN_SIZE_WEIGHT=2 COMPASS_HOST_LAUNCH_SEED=1 \
  COMPASS_FIRST_LAUNCH_KEY=flydsl_signature "COMPASS_FIRST_COMPILE_SEED=\$PKG/first_compile_seeds/c.json"
printf 'DEPLOY %s\n' "\$T/scripts/compass/deploy.sh" "\$2/deploy" run --step-linear "\$SP" --step-linear "\$SD" --host-laws "\$HP" --host-laws "\$HD"
echo "CLIENT_1 OMP_NUM_THREADS=4 AIPERF_EXTRA_ARGS=--tokenizer-trust-remote-code --random-seed 108 \$T/scripts/compass/client.sh \$2/c160 --concurrency 160"
echo "CLIENT_2 OMP_NUM_THREADS=4 AIPERF_EXTRA_ARGS=--tokenizer-trust-remote-code --random-seed 108 \$T/scripts/compass/client.sh \$2/\$1 --concurrency 1"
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
mk "$T/word"; sed -i 's/ COMPASS_HOST_LAUNCH_SEED=1 / /' "$T/word/cmds/run_hp_point.sh"
(cd "$T/word" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256); case_ refused "a point's words lack COMPASS_HOST_LAUNCH_SEED" "$T/word"
mk "$T/cols"; echo '{"coef": {"more_rows": 1.0}}' > "$T/cols/law_store/step_linear_law/x-aaaa00000001/params.json"
(cd "$T/cols" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256); case_ refused "the P step law without many_rows" "$T/cols"
mk "$T/seed"; sed -i '/CLIENT_1/s/--random-seed 108 //' "$T/seed/cmds/run_hp_point.sh"
(cd "$T/seed" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256); case_ refused "a client segment without aiperf's seed" "$T/seed"
mk "$T/dig"; python3 -I "$H/intake.py" "$T/dig" DIGEST=0000 > "$T/out.txt" 2>&1 && r=ok || r=refused
n=$((n + 1)); [ $r = refused ] && { ok=$((ok + 1)); echo "PASS laws keyed to another digest than DIGEST="; } || echo "FAIL DIGEST="
echo "$ok/$n pass"
[ $ok = $n ]
