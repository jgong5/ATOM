"""How many attention and decoder layer classes launch what no matched layer makes.

    python3 spike/count.py <vLLM package's directory> <SGLang package's directory> [<list.tsv>]

The reader's launches of each class, corrected by `hand.json`. The list has a line a class:
verdict, whether a config may build it of layers the walk matches, kind, name, file, line, launches.
"""

import ast
import functools
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from classes import LISTED
from reader import Reader, load

MATCHED = "vocab_parallel_embedding.VocabParallelEmbedding vocab_parallel_embedding.ParallelLMHead linear.LinearBase layernorm.RMSNorm layernorm.GemmaRMSNorm rotary_embedding.base.RotaryEmbedding activation.SiluAndMul attention.attention.Attention radix_attention.RadixAttention".split()
CONTAINERS = {"ModuleList", "ModuleDict", "Parameter", "Sequential", "Module", "Identity"}
REFUSED = re.compile(r"^(LayerNorm|FusedMoEFactory|get_moe_impl_class|MoEGate)$")  # made by a function, or torch's own


def refusals(src, engine):
    """class -> whether every way through its `__init__` builds a layer no walk matches, or
    raises. A layer built under an `if` alone refuses nothing: some config builds none."""
    layers = {"vllm": "vllm.model_executor.layers.", "sglang": "sglang.srt.layers."}[engine]
    ok = {layers + m for m in MATCHED}

    def layer(b, q):
        return b != q and any(p.endswith("nn.Module") for p in src.bases(b))

    @functools.lru_cache(None)
    def bad(q):
        chain = src.bases(q)
        if ok & set(chain):
            return False
        return init(q, chain) or not any(layer(b, q) for b in src.builds(q))

    def init(q, chain):
        """The first `__init__` of `chain`, which is `q`'s bases from some class on."""
        for i, c in enumerate(chain):
            node = src.resolve(*c.rpartition(".")[::2])[1]
            for f in getattr(node, "body", []):
                if getattr(f, "name", "") == "__init__":
                    return block(f.body, q, c, chain[i + 1 :], ("__init__",))
        return False

    def block(body, *at):
        if not body:
            return False
        s, *rest = body
        if isinstance(s, ast.If):
            after = block(rest, *at)
            arms = [(block(arm, *at), bool(arm) and isinstance(arm[-1], ast.Return)) for arm in (s.body, s.orelse)]
            return all(here or after and not ends for here, ends in arms)
        if isinstance(s, (ast.For, ast.With, ast.Try)):
            return block(s.body, *at) or block(rest, *at)
        return isinstance(s, ast.Raise) or built(s, *at) or not isinstance(s, ast.Return) and block(rest, *at)

    def built(n, q, c, bases, path):
        """Whether the expression or statement `n` builds an unmatched layer whatever the config."""
        at = q, c, bases, path
        if isinstance(n, ast.IfExp):
            return built(n.body, *at) and built(n.orelse, *at)
        if isinstance(n, ast.AnnAssign):
            return bool(n.value) and built(n.value, *at)
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            if name in ("isinstance", "issubclass", "cast"):
                return False
            if re.fullmatch(r"nn\.[A-Z]\w*", name) and name[3:] not in CONTAINERS or REFUSED.search(name):
                return True
            if name == "super().__init__" and init(q, bases):
                return True
            if name.startswith("self.") and name[5:] not in path:
                owner, f = src.method(q, name[5:])
                if f and block(f.body, q, owner, bases, (*path, name[5:])):
                    return True
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            b, node = src.resolve(c.rpartition(".")[0], n.id)
            return isinstance(node, ast.ClassDef) and layer(b, q) and bad(b)
        return any(built(x, *at) for x in ast.iter_child_nodes(n))

    return bad


def main():
    hand = json.loads((Path(__file__).parent / "hand.json").read_text())
    rows, whole = [], Counter()
    for engine, root in zip(("vllm", "sglang"), sys.argv[1:3]):
        src, kinds = load(engine, root)
        fix, bad = hand[engine], refusals(src, engine)
        inner = {b for q in kinds for b in src.builds(q) if b in kinds and b != q}
        # A layer, or an attention no layer of `models/` names, and what those build.
        accepted = {q for q in kinds if q not in inner and not bad(q)}
        for _ in range(3):
            accepted |= {b for q in accepted for b in src.builds(q) if b in kinds and not bad(b)}
        for q, kind in kinds.items():
            short = ".".join(q.split(".")[-2:])
            seen = [f for f in Reader(src, q).read(kind) if f[1] != "arithmetic"]
            left = {at: f"{when or 'always'}, {fate}" for at, _, when, fate in seen if at not in fix["not"].split()}
            unseen = fix["missed"].get(short, "").split()
            left |= dict.fromkeys(unseen, "missed by the reader")
            one = [at for at in left if at not in fix["ranks"].split()]
            verdict = "launches" if one else "more ranks only" if left else "none"
            if left and short in fix["unread"].split():
                verdict = "latent or unread"
            if q in LISTED:
                verdict = "listed"
            whole["missed" if unseen else "false"] += bool(unseen) or bool(seen) and not left
            stays = {at for at, _, _, fate in seen if fate == "stays"} & set(one)
            whole[f"{engine} compiled"] += verdict == "launches" and bool(stays)
            node = src.resolve(*q.rpartition(".")[::2])[1]
            shown = "; ".join(f"{at} ({when})" for at, when in left.items())
            rows.append((verdict, "open" if q in accepted else "refused", kind, q, src.file[q.rpartition(".")[0]], node.lineno, shown))
        for kind in ("attention", "decoder"):
            mine = Counter(r[0] for r in rows if r[3].startswith(engine) and r[2] == kind)
            open_ = sum(r[:3] == ("launches", "open", kind) and r[3].startswith(engine) for r in rows)
            print(f"RESULT {engine} {kind}: {mine.total()} classes, {dict(sorted(mine.items()))}; {open_} of the launches in a layer some config may build of matched layers alone")
    n = Counter(r[0] for r in rows)
    print(f"RESULT total: {n['launches']} of {len(rows)} classes launch what no matched layer makes, {sum(r[:2] == ('launches', 'open') for r in rows)} of them in a layer some config may build of matched layers alone")
    print(f"RESULT the reader over all classes: {whole['missed']} have a launch it does not see, {whole['false']} it reports launch nothing")
    print(f"RESULT vllm, compiled: {whole['vllm compiled']} classes keep a launch no neighbour takes in")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text("".join("\t".join(map(str, r)) + "\n" for r in rows))


if __name__ == "__main__":
    main()
