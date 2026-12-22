#!/bin/bash
# pair.sh: in a container holding the search checkout, the side pair's entry, STORE/pairs/pair.json, by
# write_pair.py's `pair` with the four laws' tokens fit.sh's DONE files hold, s1.json's run switches and the params
# params.sh fitted, aiperf start and P wake, with admit.sh's HTTP admit where it fitted one (s1.json states no
# `params`, since write_pair.py would demand all three), each covered load read from its point's files, named with
# _ for its :. An entry already there without the aiperf start and P wake, as fits.sh wrote before params.sh's, is
# replaced; one without the HTTP admit admit.sh then fitted, arm A seed 0's first run's (a0.sh), is kept aside as
# OUT/pair_noadmit.json.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM OUT=$H/agent_team/5333/pair STORE=$H/agent_team/5333/store
tok() { sed -n 's/^rc=0 .* token=//p' "$OUT/fit/$1/DONE"; }
grep -qs COMPASS_P_WAKE "$STORE/pairs/pair.json" || rm -f "$STORE/pairs/pair.json"
[ -f "$OUT/params/admit.json" ] && [ -f "$STORE/pairs/pair.json" ] &&
    ! grep -qs COMPASS_HTTP_ADMIT "$STORE/pairs/pair.json" && mv "$STORE/pairs/pair.json" "$OUT/pair_noadmit.json"
PYTHONPATH=$T python3 - "$OUT" "$K/s1.json" "$STORE" "$(tok prefill/steps)" "$(tok prefill/host)" \
    "$(tok decode/steps)" "$(tok decode/host)" << EOF
import sys
from pathlib import Path
sys.path.insert(0, "$T/scripts/compass/pair")
import write_pair
from write_pair import pair, write
# A point's files take _ for its : (rec.sh): each covered load is read there.
read = write_pair.concurrency
write_pair.concurrency = lambda out, record, point: read(out, record, point.replace(":", "_"))
out, config, store = (Path(a) for a in sys.argv[1:4])
params = {s: str(out / "params" / f) for s, f in (("COMPASS_HARNESS_AIPERF_START", "aiperf_start.json"), ("COMPASS_P_WAKE", "p_wake.json"))}
if (out / "params" / "admit.json").is_file():
    params["COMPASS_HTTP_ADMIT"] = str(out / "params" / "admit.json")
if missing := [p for p in params.values() if not Path(p).is_file()]:
    sys.exit(f"no {missing}: run params.sh first")
print(write(store, out.name, pair(out, config, store, sys.argv[4:], params)), "written")
EOF
