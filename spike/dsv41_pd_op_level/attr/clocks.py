"""clocks.py UUID OUT [PERIOD_S]: one card's sclk (MHz) and power (W), sampled from its hwmon until killed, each
line "unix_s mhz watts". The card is the drm card whose unique_id is UUID's hex. Stdlib only, the host's sysfs."""
import glob, os, sys, time
uuid = sys.argv[1].removeprefix("GPU-").lower().lstrip("0")
card = next(os.path.dirname(p) for p in glob.glob("/sys/class/drm/card*/device/unique_id")
            if open(p).read().strip().lower().lstrip("0") == uuid)
hw = glob.glob(card + "/hwmon/hwmon*")[0]
period = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
with open(sys.argv[2], "w", buffering=1) as out:
    while True:
        try:
            f = int(open(hw + "/freq1_input").read()) / 1e6
            w = int(open(hw + "/power1_input").read()) / 1e6
        except OSError:
            f = w = -1
        out.write(f"{time.time():.3f} {f:.0f} {w:.1f}\n")
        time.sleep(period)
