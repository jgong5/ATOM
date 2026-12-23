"""grade1223.py REALS POINT=SIM [POINT=SIM ...]: the seven DeepSeek-V4.1 P/D points' grade on #4925's 12-23 configuration.

As wuhuikx/LLM-Booster#823's 12-23 tables grade them: each metric's signed error in % against the mean of the point's
real runs, the 1P points and 2P1D against Cell B's references (w1 c16 against w1, w1r2 and CAL c16), 2P2D against the
mean of c2_r3 and c2_r4. Every run's metrics, real or simulated, are one_real.py's `run_metrics` over its view (its
client run's exports beside its sides). REALS is the root the real views were copied under, at their g08 paths.
With no POINT=SIM, prints each real's metrics. Run in a container with T set: imports $T/scripts/compass/one_real.py.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

RL, CB, CX = (
    "var/tmp/perzhang_rl791/dsv41/views",
    "var/tmp/perzhang_cellb2/views",
    "var/tmp/perzhang_compass/p752/cellc_x/views",
)
REALS = {
    "c307": [f"{RL}/real_hi_c307_900"],
    "c256": [f"{RL}/real_hi_c256_900"],
    "r240": [f"{RL}/real_r240_c240_900"],
    "w1c16": [
        f"{RL}/real_w1_c16_600",
        f"{RL}/real_w1r2_c16_600",
        f"{CB}/real_cal_c16_600",
    ],
    "w1c64": [f"{RL}/real_w1_c64_600"],
    "p2c128": [f"{RL}/real_r2p1d2_c128_900"],
    "c600_2p2d": [f"{CX}/real_c2r3/all", f"{CX}/real_c2r4/all"],
}
METRICS = {
    "TTFT P90": "p90 TTFT",
    "TPOT P90": "TPOT p90 ms",
    "thr/GPU": "throughput per GPU",
}


def main(argv) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(argv[0])
    spec = importlib.util.spec_from_file_location(
        "one_real", Path(os.environ["T"]) / "scripts/compass/one_real.py"
    )
    one_real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(one_real)
    if len(argv) == 1:
        for point, reals in REALS.items():
            for r in reals:
                got = one_real.run_metrics(root / r, False)
                print(
                    json.dumps(
                        {
                            "point": point,
                            "real": r,
                            **{k: got[v] for k, v in METRICS.items()},
                            "requests": got["requests"],
                        }
                    )
                )
        return 0
    for point, sim in (a.split("=", 1) for a in argv[1:]):
        reals = [one_real.run_metrics(root / r, False) for r in REALS[point]]
        got = one_real.run_metrics(Path(sim), True)
        out = {"point": point, "sim": sim, "requests": got["requests"]}
        for key, name in METRICS.items():
            real = sum(r[name] for r in reals) / len(reals)
            out[key] = 100 * (got[name] - real) / real
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
