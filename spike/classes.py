"""The attention and decoder layer classes of an engine's `models/`, off its source alone.

    python3 spike/classes.py <vllm|sglang> <directory that holds the package> [--pick]

prints one line a class: kind, qualified name, file, line, the class whose `forward` it
runs, and that forward's lines. `--pick` prints the ten-class rule's choice instead.
"""

import ast
import hashlib
import re
import sys
from pathlib import Path

ENGINES = {
    "vllm": ("vllm.model_executor.models", "vllm.model_executor.layers.attention.attention.Attention"),
    "sglang": ("sglang.srt.models", "sglang.srt.layers.radix_attention.RadixAttention"),
}
LISTED = {
    "vllm.model_executor.models.llama4.Llama4Attention",
    "vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention",
    "vllm.model_executor.models.minicpm3.MiniCPM3Attention",
    "sglang.srt.models.llama4.Llama4Attention",
    "sglang.srt.models.muse_glimmer.MuseGlimmerAttention",
    "sglang.srt.models.minicpm.MiniCPMAttention",
    "sglang.srt.models.minicpm.MiniCPMLightningMixer",
    "sglang.srt.models.qwen3.Qwen3Attention",
    "sglang.srt.models.qwen3.Qwen3DecoderLayer",
    "sglang.srt.models.qwen2.Qwen2DecoderLayer",
    "sglang.srt.models.llama.LlamaDecoderLayer",
}


class Source:
    """The package's classes and functions by qualified name, each import followed."""

    def __init__(self, engine, root):
        self.models, self.attention = ENGINES[engine]
        self.root, self.names, self.imports = Path(root), {}, {}

    def module(self, name):
        """`name`'s top-level names -> their node, or the qualified name imported."""
        if name in self.names:
            return self.names[name]
        base = self.root / name.replace(".", "/")
        package = (base / "__init__.py").exists()
        path = base / "__init__.py" if package else base.with_suffix(".py")
        found, imports = {}, {}
        self.names[name], self.imports[name] = found, imports
        if not path.exists():
            return found
        here = name if package else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports |= {a.asname: a.name for a in node.names if a.asname}
            if isinstance(node, ast.ImportFrom):
                up = here.split(".")[: len(here.split(".")) - node.level + 1]
                origin = ".".join([*up, node.module or ""]).strip(".") if node.level else node.module
                for a in node.names:
                    imports.setdefault(a.asname or a.name, f"{origin}.{a.name}")
        found |= imports
        body = ast.parse(path.read_text()).body
        body += [n for node in body if isinstance(node, ast.If) for n in node.orelse]
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                found[node.name] = node
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        found[t.id] = f"{name}.{node.value.id}"
        return found

    def resolve(self, module, name):
        """(qualified name, node) of `name` as `module` sees it, the node None outside the package."""
        for _ in range(12):
            node = self.module(module).get(name)
            if node is None:
                return f"{module}.{name}", None
            if not isinstance(node, str):
                return f"{module}.{name}", node
            module, _, name = node.rpartition(".")
        return f"{module}.{name}", None

    def bases(self, qual):
        """`qual` and the classes it derives from, nearest first."""
        module, _, name = qual.rpartition(".")
        qual, node = self.resolve(module, name)
        chain = [qual]
        if isinstance(node, ast.ClassDef):
            for b in node.bases:
                b = b.value if isinstance(b, ast.Subscript) else b
                if isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name):
                    chain += self.bases(f"{self.imports[qual.rpartition('.')[0]].get(b.value.id)}.{b.attr}")
                if isinstance(b, ast.Name):
                    # A class may derive from an imported one of its own name.
                    here, _, own = qual.rpartition(".")
                    chain += self.bases(self.imports[here][b.id] if b.id == own else f"{here}.{b.id}")
        return list(dict.fromkeys(chain))

    def method(self, qual, name):
        """(class that writes it, its node) of `qual`'s method `name`, or (None, None)."""
        for c in self.bases(qual):
            node = self.resolve(*c.rpartition(".")[::2])[1]
            if isinstance(node, ast.ClassDef):
                for f in node.body:
                    if isinstance(f, ast.FunctionDef) and f.name == name:
                        return c, f
        return None, None

    def builds(self, qual):
        """The classes `qual`'s methods and its bases' name, those of `models/` and beyond."""
        out = set()
        for c in self.bases(qual):
            node = self.resolve(*c.rpartition(".")[::2])[1]
            if not isinstance(node, ast.ClassDef):
                continue
            # What the class body, `__init__` and the methods it calls name, annotations and
            # type checks aside.
            init, names = [s for s in node.body if not isinstance(s, ast.FunctionDef)], ["__init__"]
            for name in names:
                f = next((f for f in node.body if getattr(f, "name", "") == name), None)
                f = f or self.method(c, name)[1]
                if f:
                    init += [f]
                    names += {
                        n.attr
                        for n in ast.walk(f)
                        if isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "self" and n.attr not in names
                    }
            skip = set()
            for f in (f for s in init for f in ast.walk(s)):
                notes = [f.annotation] if isinstance(f, (ast.arg, ast.AnnAssign)) else []
                if isinstance(f, ast.Call) and getattr(f.func, "id", "") in ("isinstance", "issubclass", "cast"):
                    notes = [f]
                skip |= {id(n) for a in notes if a for n in ast.walk(a)}
            for f in (f for s in init for f in ast.walk(s)):
                if isinstance(f, ast.Name) and isinstance(f.ctx, ast.Load) and id(f) not in skip:
                    q, n = self.resolve(c.rpartition(".")[0], f.id)
                    if isinstance(n, ast.ClassDef):
                        out.add(q)
        return out

    def classes(self):
        """{qualified name: "attention" or "decoder"} and the other classes named as either."""
        quals = []
        for path in sorted((self.root / self.models.replace(".", "/")).rglob("*.py")):
            rel = path.relative_to(self.root).with_suffix("")
            module = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
            quals += [f"{module}.{n}" for n, v in self.module(module).items() if isinstance(v, ast.ClassDef)]
        built = {q: self.builds(q) for q in quals}
        # A whole model, or a mixin of one, is no layer, and one named an attention is one.
        whole = re.compile(r"Model|Backbone|Transformer|For[A-Z]|Mixin|Stage|models\.transformers\.")
        built = {q: b for q, b in built.items() if not whole.search(q)}
        kinds = {q: "attention" for q, bs in built.items() if any(self.attention in self.bases(b) for b in bs)}
        kinds |= {
            q: "attention" if q.endswith(("Attention", "Hybrid")) else "decoder"
            for q in built
            if q not in kinds and any(kinds.get(b) == "attention" for b in built[q])
        }
        other = [q for q in quals if q not in kinds and any(w in q.rpartition(".")[2] for w in ("Attention", "Attn", "DecoderLayer", "Block", "Mixer"))]
        return kinds, other


def main():
    engine, root = sys.argv[1:3]
    src = Source(engine, root)
    kinds, other = src.classes()
    rows = []
    for q, kind in kinds.items():
        owner, f = src.method(q, "forward")
        node = src.resolve(*q.rpartition(".")[::2])[1]
        lines = f.end_lineno - f.lineno + 1 if f else 0
        rows.append((kind, q, node.lineno, owner, f.lineno if f else 0, lines))
    if "--pick" in sys.argv:
        for kind, n in (("attention", 3), ("decoder", 2)):
            own = [r for r in rows if r[0] == kind and r[3] == r[1] and r[1] not in LISTED]
            own.sort(key=lambda r: (-r[5], r[1]))
            half = own[: (len(own) + 1) // 2]
            half.sort(key=lambda r: hashlib.sha256(r[1].encode()).hexdigest())
            for r in half[:n]:
                print(*r)
        return
    for r in rows:
        print(*r)
    for q in other:
        print("other", q, src.resolve(*q.rpartition(".")[::2])[1].lineno)


if __name__ == "__main__":
    main()
