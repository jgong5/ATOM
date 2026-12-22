#!/usr/bin/env python3
"""additive_fit.py TREE ARG...: `compass fit host ARG...` with the code of the tree TREE (the tree that fitted the
graded host entry), its host labels cut for the additive host/device form.

Under `compass run --host-additive` a forward's device work starts once its launch has ended and its exit waits for
it, so from its entry to its exit a forward is charged W_pre + W_inputs + W_launch + its device time + W_post; no
forward waits on another's MTP status, so L_mtp is never charged. Here each forward's W_launch label is its window
(t_enter_ns to t_exit_ns) less its other segments in the window, as TREE labels them (W_pre, W_inputs, W_post,
W_recv), and less its recorded device time: d_busy_ns, which on a speculative record holds the target and the draft,
plus d_gap_ns on a decode without an MTP target, whose device label holds that gap. A run under the additive form
then charges each recorded forward its own window. E and E_out lie outside the window and stay as TREE labels them.
Every wait in the window (the staging gate, the MTP status wait, the token read, HIP's blocking calls, the draft
copy, a prefill's wait for the forward before it) lands in W_launch: such a law fits a residual, everything of the
step that is not its own device time, not host work alone. A DP dummy forward's W_launch takes the same rule on its
own line. A forward with no host labels (a trace run's, one beside a compile) keeps none.

With ADDITIVE=0 the labels are TREE's own: the control, which reproduces the graded fit.
Run from / with nothing on PYTHONPATH; prints how many W_launch labels it cut and how many came out negative.
"""

import atexit
import dataclasses
import importlib
import os
import sys

tree, args = sys.argv[1], sys.argv[2:]
sys.path.insert(0, tree)
for name in ("compass.pricing.step.step_labels", "atom.compass.backends.step_labels"):
    try:
        labels = importlib.import_module(name)
        break
    except ModuleNotFoundError:
        continue
IN_WINDOW = ("W_pre", "W_inputs", "W_post", "W_recv")
cut = {"forwards": 0, "negative": 0, "dummies": 0}


def device_s(s: dict) -> float:
    gap = 0
    if "d_target_ns" not in s and s["rows"] and all(r[2] for r in s["rows"]):
        gap = s.get("d_gap_ns", 0)
    return (s["d_busy_ns"] + gap) * 1e-9


def additive(host: dict, s: dict, kind: str) -> dict:
    if "W_launch" not in host:
        return host
    w = (
        (s["t_exit_ns"] - s["t_enter_ns"]) * 1e-9
        - sum(host.get(k, 0.0) for k in IN_WINDOW)
        - device_s(s)
    )
    cut[kind] += 1
    cut["negative"] += w < 0
    return {**host, "W_launch": w}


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


if os.environ.get("ADDITIVE", "1") != "0":
    labels._label = _label
    atexit.register(lambda: print(f"additive W_launch labels: {cut}", file=sys.stderr))
cli = importlib.import_module("atom.compass.cli")
sys.argv = ["compass", "fit", "host", *args]
cli.main()
