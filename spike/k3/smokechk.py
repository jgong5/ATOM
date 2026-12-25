"""smokechk.py RUN_DIR...: a smoke run passes when timed.json has client and deploy rc 0 and the client's summary.json
has coverage_report false and no refusals (#835 section 5's sim validity). Prints one line a run; exits 1 if any fails."""
import glob, json, os, sys
bad = 0
for r in sys.argv[1:]:
    try:
        t = json.load(open(os.path.join(r, "timed.json")))
        fs = sorted(glob.glob(os.path.join(r, "sim", "client*", "summary.json"))) or sorted(glob.glob(os.path.join(r, "sim", "summary.json")))
        s = json.load(open(fs[0])) if fs else {}
        ref = ((s.get("schedule") or {}).get("refusals") or {})
        ok = t["client_rc"] == 0 and t["deploy_rc"] == 0 and s.get("coverage_report") is False and not ref.get("count")
        print(f"{os.path.basename(r)} {'PASS' if ok else 'FAIL'} rc={t['client_rc']}/{t['deploy_rc']} startup={t['startup_s']} wall={t['wall_s']} "
              f"coverage_report={s.get('coverage_report')} refusals={ref.get('count')} reasons={str(ref.get('reasons'))[:300]}")
    except Exception as e:
        ok = False
        print(f"{os.path.basename(r)} FAIL {type(e).__name__}: {e}")
    bad += not ok
sys.exit(1 if bad else 0)
