# SPDX-License-Identifier: MIT
"""The bounds a budget cell skips by, and their margins.

On an AgentX workload a lane sends its next request only after its latest
response and its idle, so a deployment of G GPUs serves at most C / Z
requests a second, C x (ISL + OSL) / (Z x G) tokens a second a GPU: the
closed-loop bound (`closed_loop`), from the replay's lanes at the cell's
concurrency C. A deployment's bounds (`bound`) are its level's closed-loop
bound and its estimated throughput per GPU, each times one plus its margin;
the lesser is the most it can serve. A deployment is bounded only within the
stability margin s (`within`): its binding check's ratio at most 1 + s. Below
`BOUNDED_FROM`, the least concurrency their margins were measured at, neither
bound skips anything.
`lowered` gives a pair's step prices lowered by the roofline's margin, the
most a law runs under the step roofline.

`MARGINS` holds each margin with its worst case, where that was found and
its source. It reads nothing of ATOM.
"""

from typing import NamedTuple


class Margin(NamedTuple):
    """A margin: its value, its worst case, where that was found, and the
    report that measured it."""

    value: float
    worst: str
    where: str
    source: str


#: Where the closed-loop and the estimate's margins were found.
_M3 = "the roof4 grid's m31_M3_c1: MiniMax-M3.1-Flash, 1P2D on 12 GPUs, c = 1"
#: The report that measured the closed-loop, the estimate's and the stability
#: margins over every simulated point, and the one that measured the step
#: roofline's over every calibrated law.
_V2 = (
    "#5282: margins.py at 5c0bbac89 over #4881's backtest points and #5032's"
    " budget, spot-check and reference points"
)
_V1 = (
    "#5282: bound.py --law at 5c0bbac89 over every step linear law the"
    " compass_store index lists, each over its own records"
)
#: The least concurrency the closed-loop and the estimate's margins were
#: measured at: a budget cell below it skips nothing by either bound.
BOUNDED_FROM = 64
#: Each margin by name: the closed-loop bound's, the estimate's, the
#: stability margin s and the step roofline's.
MARGINS = {
    "closed-loop": Margin(
        10.068,
        "2,819.6 tokens a second a GPU, 11.067 times its closed-loop bound, 254.8",
        _M3,
        _V2,
    ),
    "estimate": Margin(
        10.281,
        "2,819.6 tokens a second a GPU, 11.281 times its estimate, 249.9",
        _M3,
        _V2,
    ),
    "stability": Margin(
        0.19,
        "a 2P1D the estimate calls unstable at prefill load 1.186 met TTFT p90"
        " 3.82 s",
        "the roof4 grid's kimi_K3_c64: Kimi-K3, 2P1D on 24 GPUs, c = 64",
        _V2 + "; held at #5159's 0.19 there, by the Ruling (c) on #5251",
    ),
    "roofline": Margin(
        0.0,
        "none: no step of any law's records is priced by both",
        "none",
        _V1,
    ),
}


class Bound(NamedTuple):
    """A deployment's bounds on its throughput per GPU, each times one plus
    its margin: its level's closed-loop bound and its estimate; and its
    binding check's ratio."""

    closed_loop: float
    estimate: float
    ratio: float

    @property
    def least(self) -> float:
        """The lesser bound, the most the deployment can serve."""
        return min(self.closed_loop, self.estimate)


def closed_loop(lanes, gpus: int, margin: float = 0.0) -> float:
    """C x (ISL + OSL) / (Z x G), times one plus `margin`: the tokens a
    second a GPU that `gpus` GPUs serve at most, from `lanes`, a
    `replay.Lanes`, its ``concurrency``, ``idle``, ``isl`` and ``osl``."""
    loop = lanes.concurrency * (lanes.isl + lanes.osl) / (lanes.idle * gpus)
    return loop * (1 + margin)


def bound(lanes, gpus: int, estimate: float, ratio: float, margins: dict) -> Bound:
    """The bounds of a deployment of `gpus` GPUs whose estimated throughput
    per GPU is `estimate` and binding check's ratio `ratio`, under
    `margins`."""
    return Bound(
        closed_loop(lanes, gpus, margins["closed-loop"].value),
        estimate * (1 + margins["estimate"].value),
        ratio,
    )


def within(ratio: float, margins: dict) -> bool:
    """Whether a binding check's `ratio` is at most 1 + s."""
    return ratio <= 1 + margins["stability"].value


def lowered(mu: float, itl: list, margins: dict) -> tuple[float, list]:
    """A pair's step prices lowered by the roofline's margin m: mu_P over
    (1 - m), each ITL(b) times (1 - m)."""
    m = margins["roofline"].value
    return mu / (1 - m), [t * (1 - m) for t in itl]
