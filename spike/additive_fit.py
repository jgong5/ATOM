#!/usr/bin/env python3
"""additive_fit.py TREE ARG...: `compass fit host ARG...` with the code of the tree TREE (the tree that fitted the
graded host entry), its host labels cut for the additive host/device form.

Under `compass run --host-additive` a forward's device work starts once its launch has ended and its exit waits for
it, so from one input pull to the next a forward is charged E + W_pre + W_inputs + W_launch + its device time + W_post
+ E_out; no forward waits on another's MTP status, so L_mtp is never charged. Here each forward's period, the same
span (its E, its window from t_enter_ns to t_exit_ns, its E_out), less its recorded device time (d_busy_ns, which on
a speculative record holds the target and the draft, plus d_gap_ns on a decode without an MTP target, whose device
label holds that gap) is shared among those host segments in proportion to their lengths as TREE labels them. The
waits in the window that no segment holds (the staging gate, the MTP status wait, the token read, HIP's blocking
calls, the draft copy, a prefill's wait for the forward before it) go into that share, so such a law fits a
residual, everything of the step that is not its own device time, not host work alone. A forward whose period is no
longer than its device time gets 0 in every segment, which the fit leaves out (it takes positive labels only). A DP
dummy forward's segments take the same rule on its own line. L_mtp, and a forward with no host labels (a trace
run's, one beside a compile), stay as TREE labels them. Where forwards admit requests but too few keep a positive E for
the admission term (`admit`) to be fitted, it is stated 0: a run refuses a forward that admits under no admit term,
and those forwards' periods hold no admission cost past their device time.

With ADDITIVE=0 the labels are TREE's own: the control, which reproduces the graded fit.
Run from / with nothing on PYTHONPATH; prints, per kind of forward, how many it labelled, how many it zeroed and the
median share of their recorded host time it kept.
"""

import atexit
import dataclasses
import importlib
import os
import statistics
import sys

tree, args = sys.argv[1], sys.argv[2:]
sys.path.insert(0, tree)


def module(*names):
    for name in names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(names)


labels = module("compass.pricing.step.step_labels", "atom.compass.backends.step_labels")
fit = module("compass.pricing.step.fit.host", "atom.compass.fit.host")
linear = module(
    "compass.pricing.step.step_linear_fit", "atom.compass.backends.step_linear_fit"
)
SEGMENTS = ("E", "W_pre", "W_inputs", "W_launch", "W_post", "E_out", "W_recv")
shares = {"forwards": [], "dummies": []}


def device_s(s: dict) -> float:
    gap = 0
    if "d_target_ns" not in s and s["rows"] and all(r[2] for r in s["rows"]):
        gap = s.get("d_gap_ns", 0)
    return (s["d_busy_ns"] + gap) * 1e-9


def additive(host: dict, s: dict, kind: str) -> dict:
    if "W_launch" not in host:
        return host
    held = sum(host.get(k, 0.0) for k in SEGMENTS)
    inside = sum(host.get(k, 0.0) for k in SEGMENTS[1:5] + SEGMENTS[6:])
    period = held - inside + (s["t_exit_ns"] - s["t_enter_ns"]) * 1e-9
    share = max(period - device_s(s), 0.0) / held if held > 0 else 0.0
    shares[kind].append(share)
    return {**host, **{k: host[k] * share for k in SEGMENTS if k in host}}


def summary() -> None:
    for kind, got in shares.items():
        if got:
            print(
                f"additive labels, {kind}: {len(got)}, zeroed {sum(x == 0 for x in got)}, median share "
                f"{statistics.median(got):.3f}",
                file=sys.stderr,
            )


graded = labels._label


def _label(record, lines, *a, **k):
    samples, table = graded(record, lines, *a, **k)
    at = {s["step"]: s for s in lines}
    if len(at) != len(lines):
        raise ValueError(f"{record}: two lines of one rank share a step")
    dummy = tuple(
        (step, view, additive(host, at[step], "dummies"), launch)
        for step, view, host, launch in (samples[0].dummy_host if samples else ())
    )
    samples = [
        dataclasses.replace(
            x, host=additive(x.host, at[x.step], "forwards"), dummy_host=dummy
        )
        for x in samples
    ]
    return samples, table


fitted = fit.host_laws


def host_laws(samples, *a, **k):
    host, report = fitted(samples, *a, **k)
    if host.get("admit") is None and any(s.admitted[0] for s in samples):
        park = os.environ.get("COMPASS_FIT_ADMIT_PARK") == "1"
        host["admit"] = [0.0] * len(
            linear.ADMIT_PARK_FEATURES if park else linear.ADMIT_FEATURES
        )
        report["unfitted"]["admit"] += "; stated 0 by the additive refit"
    return host, report


if os.environ.get("ADDITIVE", "1") != "0":
    labels._label = _label
    fit.host_laws = host_laws
    atexit.register(summary)
cli = importlib.import_module("atom.compass.cli")
sys.argv = ["compass", "fit", "host", *args]
cli.main()
