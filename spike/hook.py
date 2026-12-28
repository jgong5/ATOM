"""Puts the spike's generic law into a copy of the tree: hook.py TREE."""

import sys

path = sys.argv[1] + "/compass/pricing/step/step_linear.py"
text = open(path).read()


def swap(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old)
    text = text.replace(old, new)


# A generic law's `operators` state `generic`: seconds a prefill column, and either
# seconds a decode column and a k by graph size, or vLLM's k. Without it nothing changes.
swap(
    "        self.costs = tuple(costs[c] for c in stated)\n",
    "        self.costs = tuple(costs[c] for c in stated)\n"
    '        self.generic = spec.get("generic")\n',
)
swap(
    "        if self.kernels:\n            attention = self.attention.prompt_s",
    "        if self.generic:\n"
    "            total = generic_prompt(self.generic['prefill'], requests)\n"
    "            return total, self.layers * self.products[rows - 1]\n"
    "        if self.kernels:\n            attention = self.attention.prompt_s",
)
swap(
    "        contexts, rows = [r.context_tokens for r in decode], len(decode)\n"
    "        if self.kernels and graph_rows:\n",
    "        contexts, rows = [r.context_tokens for r in decode], len(decode)\n"
    "        real = tuple(contexts)\n"
    "        if self.kernels and graph_rows:\n",
)
swap(
    "        if self.kernels:\n            attention = self.attention.decode_s",
    "        if self.kernels and self.generic:\n"
    "            total = generic_decode(self.generic['decode'], real, graph_rows)\n"
    "            return 1, rows, total, self.layers * self.products[rows - 1]\n"
    "        if self.kernels:\n            attention = self.attention.decode_s",
)
swap(
    "        launched = rows * max(contexts)\n",
    "        launched = rows * max(contexts)\n"
    "        if self.generic:\n"
    "            k = self.generic['decode_k']\n"
    "            busiest = rowmod(contexts, k) if k else 0\n"
    "            launched -= sum(contexts)\n",
)
swap(
    "def engine_context(contexts",
    '''def generic_prompt(costs: Mapping, requests) -> float:
    """The seconds of ATOM's columns over every row of a step: `costs` by column."""
    q = [r.query_tokens for r in requests]
    n = [r.context_tokens for r in requests]
    counts = {
        "step": 1,
        "tokens": sum(q),
        "query_square": sum(x * x for x in q),
        "query_cached": sum(x * (c - x) for x, c in zip(q, n)),
        "rows": len(q),
        "history": sum(n) - sum(q),
        "padding": len(q) * max(q) - sum(q),
    }
    k = costs.get("k")
    counts["rowmod"] = rowmod([x * c for x, c in zip(q, n)], k) if k else 0
    return sum(s * counts[name] for name, s in costs.items() if name != "k")


def generic_decode(costs: Mapping, contexts, graph_rows) -> float:
    """The seconds of a graph's own vector, `eager`'s without one."""
    vector = costs[str(graph_rows or "eager")]
    padding = graph_rows * max(contexts) - sum(contexts) if graph_rows else 0
    counts = {"step": 1, "context": sum(contexts), "graph_padding": padding}
    counts["seqs"] = len(contexts)
    counts["rowmod"] = rowmod(contexts, vector["k"]) if vector.get("k") else 0
    return sum(s * counts[name] for name, s in vector.items() if name != "k")


def engine_context(contexts''',
)
open(path, "w").write(text)
