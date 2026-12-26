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

`MARGINS` holds each margin with its worst case, where that was found, its
source and its client, the aiperf version its points' exports state. The
closed-loop and the estimate's margins hold only for points of their client:
a cell holding another client's point, or one stating none, skips nothing by
either (`size.Cell.unbound`). The stability margin holds under any client.
It reads nothing of ATOM.
"""

from typing import NamedTuple


class Margin(NamedTuple):
    """A margin: its value, its worst case, where that was found, the report
    that measured it, and its client: the aiperf version its points' client
    exports state, None for the roofline's, which compares step prices
    alone."""

    value: float
    worst: str
    where: str
    source: str
    client: str | None


#: Where the closed-loop and the estimate's margins were found.
_WORST = (
    "#5287's listed TP1.PP2_TP4.ICP_mtp_4p1d-c64: MiniMax-M3.1-Flash, 4P1D on 12"
    " GPUs, c = 64"
)
#: The report that measured the closed-loop, the estimate's and the stability
#: margins over every simulated point of their client, and the one that
#: measured the step roofline's over every calibrated law.
_V2 = (
    "#5917: V2 at feeb35861, margins.py over #5287's walk, spot-check and listed"
    " points at 3e25ef32f"
)
_V1 = (
    "#5282: V1 at 931e74492, bound.py --law over every step linear law the"
    " compass_store index lists, each over its own records"
)
#: The least concurrency the closed-loop and the estimate's margins were
#: measured at: a budget cell below it skips nothing by either bound.
BOUNDED_FROM = 64
#: Each margin by name: the closed-loop bound's, the estimate's, the
#: stability margin s and the step roofline's.
MARGINS = {
    "closed-loop": Margin(
        0.052,
        "42,986.1 tokens a second a GPU, 1.0513 times its closed-loop bound, 40,887.1",
        _WORST,
        _V2 + ", those at c = 64 and up, rounded up",
        "0.16.0",
    ),
    "estimate": Margin(
        0.218,
        "42,986.1 tokens a second a GPU, 1.2172 times its estimate, 35,315.3",
        _WORST,
        _V2 + ", those at c = 64 and up, rounded up",
        "0.16.0",
    ),
    "stability": Margin(
        0.19,
        "a 2P1D the estimate calls unstable at prefill load 1.186 met TTFT p90"
        " 3.82 s",
        "the roof4 grid's kimi_K3_c64: Kimi-K3, 2P1D on 24 GPUs, c = 64",
        _V2 + ", none meeting past a binding ratio of 0.460; held at #5159's 0.19,"
        " by the Ruling (c) on #5251",
        "0.16.0",
    ),
    "roofline": Margin(
        0.0,
        "no step below the step roofline: the lowest law over it 1.346, 32.715 ms"
        " over 24.300 ms",
        "DeepSeek-V4.1-Flash's 8P16D prefill law f6540b609698 on x8_c1228_r8's"
        " prefill0, DP rank 1, step 17704",
        _V1,
        None,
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
