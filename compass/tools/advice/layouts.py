# SPDX-License-Identifier: MIT
"""A budget space's layouts: each side's parallel layouts in ATOM's own
words, the rules that set the recipe's words by layout, their names, and a
deployment's placement on the budget's nodes. It reads nothing of ATOM.

A layout is one instance's widths (`Layout`): TP, attention TP or DP, MoE
TP or EP, PP, on the prefill side PCP, DCP over TP's divisors, and
MiniMax-M3's indexer-only CP (`INDEXER_CP`), each by ATOM's flag or variable
(`FLAGS`), stated only off ATOM's default, TP always; and whether it takes
the recipe's speculative words. TP and PCP each take a width of `WIDTHS`,
PP any of `PP_WIDTHS`. An instance takes TP x PP x PCP GPUs; `generate`
keeps it within one node and the budget less one, the other side's least,
since Compass does not simulate an instance across nodes (`ACROSS`), and
gives each layout the recipe's speculative words where it states some. A
prefill layout's Store world (`Layout.store_world`) picks its pairs' Mooncake
Store entry where the space names none by the layout's name.

A rule of the space's ``layouts`` is a ``when``, naming the side and any of a
layout's values (`WHEN`), and the ``args`` and ``env`` it sets for each
layout it matches (`matches`). The words a layout owns (`OWNED`,
`OWNED_ENV`) are its own, which no block or rule sets.

A layout is named by its widths (`Layout.name`): ``TP<t>``, ``DP<t>``
(attention DP, MoE TP), ``TEP<t>`` (attention TP, MoE EP) or ``DEP<t>``, then
``.PP<p>``, ``.PCP<k>`` and ``.DCP<d>`` above one and ``.ICP``; a pair
``<prefill>-<decode>``, then ``-mtp`` or ``-nomtp`` where the recipe states
speculative words (`pair`). `place` puts a deployment's instances on the
budget's nodes.
"""

from typing import NamedTuple

#: The widths TP and PCP each take, the widest ATOM's bound on
#: ``--tensor-parallel-size``.
WIDTHS = (1, 2, 4, 8)
#: The widths PP takes: ATOM splits any layer count over any number of stages.
PP_WIDTHS = tuple(range(1, 9))
#: Each width's ATOM flag, by its field.
FLAGS = {
    "tp": "--tensor-parallel-size",
    "dp_attention": "--enable-dp-attention",
    "ep": "--enable-expert-parallel",
    "pp": "--pipeline-parallel-size",
    "pcp": "--prefill-context-parallel-size",
    "dcp": "--decode-context-parallel-size",
}
#: The variable that turns MiniMax-M3's indexer-only context parallelism on.
INDEXER_CP = "ATOM_M3_INDEXER_CP"
#: The flags the layouts own, as ATOM's parser names them: the widths', the
#: data-parallel engines', which are the counts, the sequence parallelism ATOM
#: refuses beside KV transfer, and the ``-local`` and rank flags of an
#: instance across nodes.
OWNED = (
    *FLAGS.values(),
    "--data-parallel-size",
    "--data-parallel-size-local",
    "--data-parallel-rank",
    "--tensor-parallel-size-local",
    "--tensor-parallel-rank",
    "--sequence-parallel-size",
)
OWNED_ENV = (INDEXER_CP,)
#: What a rule's ``when`` may name, each with its kind: the side, then a
#: layout's values.
WHEN = {
    "side": str,
    "tp": int,
    "pp": int,
    "pcp": int,
    "dcp": int,
    "dp_attention": bool,
    "ep": bool,
    "indexer_cp": bool,
    "mtp": bool,
}
#: Each attention and MoE split's name, by ``(dp_attention, ep)``, in the
#: order layouts are generated.
KINDS = {
    (False, False): "TP",
    (True, False): "DP",
    (False, True): "TEP",
    (True, True): "DEP",
}
#: Why no layout is wider than a node, printed once.
ACROSS = (
    "no layout of more than {} GPUs: one instance stays within one node, as "
    "Compass simulates none across nodes, and leaves at least one of the "
    "budget's {} GPUs to the other side"
)


class Layout(NamedTuple):
    """One instance's widths on `side`, and whether it takes the recipe's
    speculative words."""

    side: str
    tp: int
    dp_attention: bool
    ep: bool
    pp: int
    pcp: int
    dcp: int
    indexer_cp: bool
    mtp: bool

    @property
    def gpus(self) -> int:
        return self.tp * self.pp * self.pcp

    @property
    def name(self) -> str:
        parts = [f"{KINDS[self.dp_attention, self.ep]}{self.tp}"]
        widths = (("PP", self.pp), ("PCP", self.pcp), ("DCP", self.dcp))
        parts += [f"{label}{width}" for label, width in widths if width > 1]
        return ".".join(parts + ["ICP"] * self.indexer_cp)

    @property
    def args(self) -> dict:
        """Its widths' ATOM arguments, as a space block states them: each
        flag to its value, true for a bare flag; TP always, each other only
        off ATOM's default."""
        held = {FLAGS["tp"]: self.tp}
        held |= {FLAGS[f]: True for f in ("dp_attention", "ep") if getattr(self, f)}
        widths = ("pp", "pcp", "dcp")
        return held | {
            FLAGS[f]: getattr(self, f) for f in widths if getattr(self, f) > 1
        }

    @property
    def env(self) -> dict:
        return {INDEXER_CP: "1"} if self.indexer_cp else {}

    @property
    def store_world(self) -> int:
        """Its writer ranks on a Mooncake Store, as Compass's Store check
        counts a DP replica's (``_launch_mooncake_store`` in
        `compass.engines.atom.run`): 1 under attention DP, else TP, times PP."""
        return (1 if self.dp_attention else self.tp) * self.pp


def width(per_node: int, gpus: int) -> int:
    """The most GPUs a layout takes on nodes of `per_node` GPUs within a
    budget of `gpus`."""
    return min(per_node, gpus - 1)


def generate(side: str, most: int, speculative: bool) -> list[Layout]:
    """Each layout of `side` taking at most `most` GPUs, TP and PCP each of
    `WIDTHS` and PP of `PP_WIDTHS`, in the order of their names' parts; each
    with the recipe's speculative words where it states some (`speculative`)."""

    def within(gpus: int, widths=WIDTHS) -> list[int]:
        return [w for w in widths if w <= gpus]

    held = []
    for tp in within(most):
        for dp_attention, ep in KINDS:
            for pp in within(most // tp, PP_WIDTHS):
                pcps = within(most // (tp * pp)) if side == "prefill" else (1,)
                for pcp in pcps:
                    for dcp in (d for d in range(1, tp + 1) if tp % d == 0):
                        for icp in (False, True):
                            given = dp_attention, ep, pp, pcp, dcp, icp, speculative
                            held.append(Layout(side, tp, *given))
    return held


def matches(when: dict, layout: Layout) -> bool:
    """Whether a rule's `when` names `layout`: its side and each value it
    names alike."""
    return all(getattr(layout, field) == value for field, value in when.items())


def pair(prefill: Layout, decode: Layout, speculative: bool) -> str:
    """The name of the pair of `prefill` and `decode`, both with or both
    without the speculative words, suffixed by which where the recipe states
    some (`speculative`)."""
    name = f"{prefill.name}-{decode.name}"
    return name + ("-mtp" if prefill.mtp else "-nomtp") if speculative else name


def place(
    prefill: int, x: int, decode: int, y: int, nodes: int, per_node: int, gpus: int
):
    """Where `x` instances of `prefill` GPUs and `y` of `decode` GPUs sit on
    `nodes` nodes of `per_node` GPUs, each within one node and `gpus` at most
    in all: each node's instances, ``P`` or ``D``, found widest first by an
    exact search; None where they do not fit."""
    widths = [("P", prefill)] * x + [("D", decode)] * y
    if sum(w for _, w in widths) > gpus:
        return None
    widths.sort(key=lambda one: -one[1])
    free, held = [per_node] * nodes, [[] for _ in range(nodes)]
    #: The instances placed and the GPUs then free a node, of each dead end:
    #: widths that do not divide a node meet the same ones over and over.
    failed = set()

    def fit(k: int) -> bool:
        if k == len(widths):
            return True
        if (state := (k, *sorted(free))) in failed:
            return False
        side, wide, tried = *widths[k], set()
        for n in range(nodes):
            # Nodes with as many GPUs free take an instance alike: one is tried.
            if free[n] < wide or free[n] in tried:
                continue
            tried.add(free[n])
            free[n] -= wide
            held[n].append(side)
            if fit(k + 1):
                return True
            free[n] += wide
            held[n].pop()
        failed.add(state)
        return False

    return held if fit(0) else None
