"""Puts the spike's generic law into a copy of the tree: hook.py TREE."""

import sys

path = sys.argv[1] + "/compass/pricing/step/step_linear.py"
text = open(path).read()


def swap(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old)
    text = text.replace(old, new)


swap("import itertools\n", "import itertools\nimport math\n")

# The second round's: `operators` state `slot`, the seconds of `prompt_counts` a class of
# step and of `decode_counts`, over rows in the order the engine launches them.
swap(
    "        if self.kernels:\n            attention = self.attention.prompt_s",
    "        if self.slot:\n"
    "            launch = prompts if self.kernels else sorted(prompts, key=lambda p: p[0])\n"
    "            total = slot_prompt(self.slot, tuple(launch), not self.kernels)\n"
    "            return total, self.layers * self.products[rows - 1]\n"
    "        if self.kernels:\n            attention = self.attention.prompt_s",
)
swap(
    "        if rows > len(self.step_products):\n",
    "        if self.slot:\n"
    "            total = slot_decode(self.slot, contexts)\n"
    "            if self.kernels:\n"
    "                return 1, rows, total, self.layers * self.products[rows - 1]\n"
    "            return 1, rows, 0, 0, 0, total + self.step_products[rows - 1]\n"
    "        if rows > len(self.step_products):\n",
)
swap(
    "        self.costs = tuple(costs[c] for c in stated)\n",
    "        self.costs = tuple(costs[c] for c in stated)\n"
    '        self.slot = spec.get("slot")\n',
)
swap(
    "def rowmod(context, k: int) -> int:",
    '''def slot(weights, k: int):
    """`g` times the largest sum of `weights` over rows `i = r (mod g)`, g = gcd(rows, k)."""
    g = math.gcd(len(weights), k)
    return g * max(sum(weights[r::g]) for r in range(g))


def prompt_counts(rows, k: int, floor: int = 0, ones: bool = False) -> dict:
    """The columns of a step of (query, cached) `rows`. With `ones` a row of one token is a
    decode's: in no `slot`, its context a column. `short` is the query short of `floor`."""
    on = [not ones or q > 1 for q, _ in rows]
    return {
        "step": 1,
        "tokens": sum(q for q, _ in rows),
        "rows": len(rows),
        "ones_context": sum(c for (_, c), big in zip(rows, on) if not big),
        "query_square": slot([q * q * big for (q, _), big in zip(rows, on)], k),
        "query_cached": slot([q * c * big for (q, c), big in zip(rows, on)], k),
        "history": slot([c * big for (_, c), big in zip(rows, on)], k),
        "short": slot([max(0, floor - q) * c * big for (q, c), big in zip(rows, on)], k),
    }


def decode_row(contexts) -> tuple:
    """A decode's columns but `slot`, over its graph's rows: a padding row's context is 1."""
    held, n = sum(contexts), len(contexts)
    return 1, n, held, n * max(contexts) - held


def slot_prompt(law: Mapping, rows, ones: bool) -> float:
    counts = prompt_counts(rows, law["prompt_k"], law["floor"], ones)
    mixed = ones and min(q for q, _ in rows) == 1
    costs = law["prefill"]["mixed" if mixed else "only"]
    return sum(s * counts[name] for name, s in costs.items())


def slot_decode(law: Mapping, contexts) -> float:
    k, costs = law["decode"][len(contexts) > SPLIT_ROWS]
    return sum(s * c for s, c in zip(costs, (*decode_row(contexts), slot(contexts, k))))


def rowmod(context, k: int) -> int:''',
)

# The first round's: a generic law's `operators` state `generic`: seconds a prefill column, and either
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
