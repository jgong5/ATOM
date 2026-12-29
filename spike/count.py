"""How many attention and decoder layer classes launch what no matched layer makes.

    python3 spike/count.py <vLLM package's directory> <SGLang package's directory> [<list.tsv>]

The reader's launches of each class, corrected by `hand.json`. The list has a line a class:
verdict, whether the walk can accept a model that holds it, kind, name, file, line, launches.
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
CONTAINERS = {"ModuleList", "Parameter", "Sequential", "Module", "Identity"}
REFUSED = re.compile(r"^(LayerNorm|FusedMoEFactory|get_moe_impl_class|MoEGate)$")  # made by a function, or torch's own


def refusals(src, engine):
    """class -> the layers it can build that no walk matches, off the source."""
    layers = {"vllm": "vllm.model_executor.layers.", "sglang": "sglang.srt.layers."}[engine]
    ok = {layers + m for m in MATCHED}

    @functools.lru_cache(None)
    def bad(q):
        if ok & set(src.bases(q)):
            return frozenset()
        out = set()
        for c in src.bases(q):
            node = src.resolve(*c.rpartition(".")[::2])[1]
            inits = [f for f in getattr(node, "body", []) if getattr(f, "name", "") == "__init__"]
            for x in (x for f in inits for x in ast.walk(f)):
                name = ast.unparse(x.func) if isinstance(x, ast.Call) else ""
                if name.startswith("nn.") and name[3:] not in CONTAINERS or REFUSED.search(name):
                    out.add(name)
        kids = [b for b in src.builds(q) if b != q and any(p.endswith("nn.Module") for p in src.bases(b))]
        for b in kids:
            out |= bad(b)
        return frozenset(out if kids or out else {q.rpartition(".")[2]})

    return bad


def main():
    hand = json.loads((Path(__file__).parent / "hand.json").read_text())
    rows, whole = [], Counter()
    for engine, root in zip(("vllm", "sglang"), sys.argv[1:3]):
        src, kinds = load(engine, root)
        fix, bad = hand[engine], refusals(src, engine)
        accepted = {q for q, kind in kinds.items() if kind == "decoder" and not bad(q)}
        accepted |= {b for q in accepted for b in src.builds(q) if b in kinds}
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
            rows.append((verdict, "accepted" if q in accepted else "refused", kind, q, src.file[q.rpartition(".")[0]], node.lineno, shown))
        for kind in ("attention", "decoder"):
            mine = Counter(r[0] for r in rows if r[3].startswith(engine) and r[2] == kind)
            open_ = sum(r[:3] == ("launches", "accepted", kind) and r[3].startswith(engine) for r in rows)
            print(f"RESULT {engine} {kind}: {mine.total()} classes, {dict(sorted(mine.items()))}; {open_} of the launches in a model whose every layer the walk matches")
    n = Counter(r[0] for r in rows)
    print(f"RESULT total: {n['launches']} of {len(rows)} classes launch what no matched layer makes, {sum(r[:2] == ('launches', 'accepted') for r in rows)} of them in a model whose every layer the walk matches")
    print(f"RESULT the reader over all classes: {whole['missed']} it calls clean launch, {whole['false']} it reports launch nothing")
    print(f"RESULT vllm, compiled: {whole['vllm compiled']} classes keep a launch no neighbour takes in")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text("".join("\t".join(map(str, r)) + "\n" for r in rows))


if __name__ == "__main__":
    main()
