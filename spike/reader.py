"""A throwaway reader: the launches a layer's own `forward` adds, off its source alone.

    python3 spike/reader.py <vllm|sglang> <directory that holds the package> [--truth listed|ten] [--all]

It runs `forward` over abstract tensors, both arms of a branch it cannot decide, into the
class's methods and the functions of `models/` it calls. A tensor knows how it lies in memory
(dense, a slice of rows, swapped), its format and what made it. `rule.md` says what a launch is.
"""

import ast
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from classes import ENGINES, Source

VIEWS = set("view split chunk unbind transpose permute squeeze unsqueeze expand expand_as view_as narrow unflatten movedim swapaxes select detach tensor_split t T mT data".split())
SWAPS = {"transpose", "permute", "movedim", "swapaxes", "t", "T", "mT"}
HOST = set("size dim numel nelement stride shape dtype device ndim is_contiguous item tolist is_cuda is_xpu element_size record_stream storage_offset requires_grad get_device cpu numpy untyped_storage empty empty_like new_empty is_floating_point finfo device_count current_stream stream wait_stream synchronize is_tensor".split())
COPIES = set("clone cat concat stack hstack vstack repeat repeat_interleave tile index_select gather roll flip copy_ index_copy_ take_along_dim masked_select scatter scatter_".split())
FILLS = set("zeros ones full arange zeros_like ones_like full_like new_zeros new_ones new_full fill_ zero_ masked_fill masked_fill_".split())
CASTS = {"float": "f", "double": "f", "bfloat16": "m", "half": "m"}
POINTWISE = re.compile(r"norm|rotary|rope|boundary", re.I)
NEVER = re.compile(r"_is_(npu|cpu|xpu|cuda|mps|hpu|sail)$|is_idle$|is_(npu|cpu|xpu|mps)$|is_compiling$|rl_on_policy_target$|is_tracing$")
TENSOR = re.compile(r"hidden|positions?$|residual|^x$|embeds|^q$|^k$|^v$|query|key|value|tensor")


@dataclass(frozen=True)
class T:
    """A tensor: how it lies in memory, its rank, its format, and what made it through views."""

    lies: str = "dense"
    rank: int = 2
    fmt: str = "m"
    made: frozenset = frozenset()


@dataclass(frozen=True)
class Dtype:
    fmt: str


class Reader:
    def __init__(self, src, qual):
        self.src, self.qual, self.found, self.when, self.group = src, qual, [], [], {}
        self.stack = []

    # Which launches one compiled kernel holds.
    def root(self, a):
        while self.group.setdefault(a, a) != a:
            a = self.group[a]
        return a

    def join(self, *made):
        made = [self.root(m) for m in made]
        for m in made[1:]:
            self.group[self.root(m)] = self.root(made[0])

    def launch(self, node, op, args, **kw):
        ident = f"L{len(self.found)}"
        self.root(ident)
        for a in args:
            for m in a.made if isinstance(a, T) else ():
                if m != "wall":
                    self.join(m, ident)
        file = self.src.file[self.stack[-1][0]]
        line = node.func.end_lineno if isinstance(node, ast.Call) else node.lineno
        self.found.append((f"{file}:{line}", op, " and ".join(dict.fromkeys(self.when)), ident))
        first = next((a for a in args if isinstance(a, T)), T())
        fmt = "f" if any(isinstance(a, T) and a.fmt == "f" for a in args) else "m"
        return replace(T(rank=first.rank, fmt=fmt, made=frozenset([ident])), **kw)

    def child(self, name, args):
        """A module's result, which a norm or a rope makes point by point."""
        anchor = "wall"
        if POINTWISE.search(name):
            anchor = f"A{name}{len(self.group)}"
            self.root(anchor)
            for a in args:
                self.join(anchor, *(m for m in getattr(a, "made", ()) if m != "wall"))
        fmt = "f" if any(getattr(a, "fmt", "m") == "f" for a in args if isinstance(a, T)) else "m"
        return T(fmt=fmt, made=frozenset([anchor]))

    def run(self, module, owner, f, args, kwargs, bound):
        if len(self.stack) > 8 or any(s[2] is f for s in self.stack):
            return T()
        names = [a.arg for a in f.args.posonlyargs + f.args.args + f.args.kwonlyargs]
        env = {}
        if bound:
            names = names[1:]
        env = dict(zip(names, args)) | {k: v for k, v in kwargs.items() if k}
        first = not self.stack
        for n in names:
            if n not in env:
                note = next((a.annotation for a in ast.walk(f.args) if isinstance(a, ast.arg) and a.arg == n), None)
                note = ast.unparse(note) if note else ""
                env[n] = T(fmt="f" if "position" in n else "m") if first and ("Tensor" in note and "roxy" not in note or TENSOR.search(n)) else None
        self.stack.append((module, owner, f))
        env["return"] = []
        before = len(self.found)
        self.block(f.body, env)
        self.stack.pop()
        if any("torch.compile" in ast.unparse(d) for d in f.decorator_list) and self.found[before:]:
            self.join(*(i for *_, i in self.found[before:]))
            del self.found[before:-1]  # its own compile makes them one kernel
        return self.either(env["return"])

    @staticmethod
    def either(values):
        for kind in (tuple, T):
            found = [v for v in values if isinstance(v, kind)]
            if found and kind is T:
                worst = next((v for v in found if v.lies != "dense"), found[0])
                return replace(worst, made=frozenset().union(*(v.made for v in found)))
            if found:
                return found[-1]
        return values[0] if values else None

    def decide(self, test):
        """Whether `test` holds on these cards, or None."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self.decide(test.operand)
            return None if inner is None else not inner
        if isinstance(test, ast.BoolOp):
            parts = [self.decide(v) for v in test.values]
            stop = isinstance(test.op, ast.Or)
            return stop if stop in parts else (not stop if None not in parts else None)
        if isinstance(test, ast.Compare) and isinstance(test.ops[0], (ast.Is, ast.IsNot)):
            if NEVER.search(ast.unparse(test.left)):
                return isinstance(test.ops[0], ast.Is)
            return None
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Name):
            # A test of the package that returns one expression is that expression.
            node = self.src.resolve(self.stack[-1][0], test.func.id)[1]
            last = node.body[-1] if isinstance(node, ast.FunctionDef) else None
            if isinstance(last, ast.Return) and last.value and len(node.body) <= 2:
                return self.decide(last.value)
        text = ast.unparse(test).removesuffix("()")
        if text.endswith(".is_cuda"):
            return True
        return False if NEVER.search(text) else None

    def block(self, body, env):
        """Runs statements; True where they always return."""
        for s in body:
            if isinstance(s, ast.If):
                holds = self.decide(s.test)
                if holds is None:
                    self.value(s.test, env)
                    text, ends, envs, cuts = ast.unparse(s.test), [], [], [len(self.found)]
                    for arm, label in ((s.body, text), (s.orelse, f"not ({text})")):
                        self.when.append(label)
                        one = dict(env)
                        ends.append(self.block(arm, one))
                        self.when.pop()
                        envs.append(one)
                        cuts.append(len(self.found))
                    a, b = ([x[:2] for x in self.found[i:j]] for i, j in zip(cuts, cuts[1:]))
                    if a == b:  # one kernel on either arm, not two
                        del self.found[cuts[1]:]
                    if all(ends):
                        return True
                    live = [e for e, end in zip(envs, ends) if not end]
                    for k in {k for e in live for k in e} - {"return"}:
                        env[k] = self.either([e[k] for e in live if e.get(k) is not None])
                elif self.block(s.body if holds else s.orelse, env):
                    return True
            elif isinstance(s, (ast.For, ast.While)):
                if isinstance(s, ast.For):
                    self.bind(s.target, self.value(s.iter, env), env)
                self.when.append("each turn of a loop")
                self.block(s.body, env)
                self.when.pop()
            elif isinstance(s, (ast.With, ast.Try)):
                for item in getattr(s, "items", ()):
                    self.value(item.context_expr, env)
                if self.block(s.body, env) | self.block(getattr(s, "finalbody", []), env):
                    return True
            elif isinstance(s, ast.Return):
                env["return"].append(self.value(s.value, env) if s.value else None)
                return True
            elif isinstance(s, ast.Raise):
                return True
            elif isinstance(s, ast.Assign):
                v = self.value(s.value, env)
                for t in s.targets:
                    self.bind(t, v, env, s)
            elif isinstance(s, ast.AnnAssign) and s.value:
                self.bind(s.target, self.value(s.value, env), env, s)
            elif isinstance(s, ast.AugAssign):
                a, b = self.value(s.target, env), self.value(s.value, env)
                if isinstance(a, T):
                    self.bind(s.target, self.launch(s, self.sum_of(s), [a, b]), env)
            elif isinstance(s, ast.Expr):
                self.value(s.value, env)
        return False

    def bind(self, target, v, env, node=None):
        if isinstance(target, ast.Name):
            env[target.id] = v
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, t in enumerate(target.elts):
                one = v[i] if isinstance(v, tuple) and i < len(v) else v if isinstance(v, T) else None
                self.bind(t.value if isinstance(t, ast.Starred) else t, one, env, node)
        elif isinstance(target, ast.Subscript) and node:
            into = self.value(target.value, env)
            if isinstance(into, T):
                made = self.launch(node, "copy", [into, v])
                if isinstance(target.value, ast.Name):
                    env[target.value.id] = replace(into, made=into.made | made.made)

    def sum_of(self, node):
        """`arithmetic` where the walk's `_arithmetic` reads this operator of a decoder layer."""
        top = self.stack[0][2]
        plain = any(node in ast.walk(s) for s in top.body if not isinstance(s, ast.If))
        read = plain and isinstance(node.op, (ast.Add, ast.Mult)) and self.kind == "decoder"
        return "arithmetic" if read else "elementwise"

    def value(self, n, env):
        if isinstance(n, ast.Name):
            return env.get(n.id)
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(self.value(e, env) for e in n.elts)
        if isinstance(n, ast.Starred):
            return self.value(n.value, env)
        if isinstance(n, ast.IfExp):
            holds = self.decide(n.test)
            arms = [n.body, n.orelse] if holds is None else [n.body if holds else n.orelse]
            return self.either([self.value(a, env) for a in arms])
        if isinstance(n, ast.NamedExpr):
            env[n.target.id] = self.value(n.value, env)
            return env[n.target.id]
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)):
            parts = [self.value(c, env) for c in ast.iter_child_nodes(n) if isinstance(c, ast.expr)]
            if not any(isinstance(p, T) for p in parts) or isinstance(n, ast.BoolOp):
                return None
            if isinstance(n, ast.Compare) and isinstance(n.ops[0], (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
                return None
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
                return None
            return self.launch(n, self.sum_of(n) if isinstance(n, ast.BinOp) else "elementwise", parts)
        if isinstance(n, ast.Subscript):
            return self.index(n, env)
        if isinstance(n, ast.Attribute):
            v = self.value(n.value, env)
            if isinstance(v, T):
                if n.attr == "dtype":
                    return Dtype(v.fmt)
                return replace(v, lies="swapped") if n.attr in SWAPS else v if n.attr in VIEWS else None
            text = ast.unparse(n)
            if text in ("torch.float32", "torch.float", "torch.float64"):
                return Dtype("f")
            return Dtype("m") if text in ("torch.bfloat16", "torch.float16") else None
        if isinstance(n, ast.Call):
            return self.call(n, env)
        return None

    def index(self, n, env):
        v = self.value(n.value, env)
        if isinstance(v, tuple):
            i = n.slice.value if isinstance(n.slice, ast.Constant) else None
            return v[i] if isinstance(i, int) and i < len(v) else self.either(list(v))
        if not isinstance(v, T):
            return None
        parts = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
        for p in parts:
            if not isinstance(p, ast.Slice) and isinstance(got := self.value(p, env), T):
                return self.launch(n, "copy", [v, got])
        last = parts[-1]
        narrowed = len(parts) > 1 and isinstance(last, ast.Slice) and (last.lower or last.upper)
        return replace(v, lies="sliced") if narrowed and v.lies == "dense" else v

    def call(self, n, env):
        f = n.func
        args = [self.value(a, env) for a in n.args]
        kwargs = {k.arg: self.value(k.value, env) for k in n.keywords}
        every = [x for a in [*args, *kwargs.values()] for x in (a if isinstance(a, tuple) else (a,))]
        some = any(isinstance(a, T) for a in every)
        module, owner, _ = self.stack[-1]
        if isinstance(f, ast.Name):
            if f.id in env:  # a module handed in
                return self.child(f.id, every) if some else None
            qual, node = self.src.resolve(module, f.id)
            return self.function(n, qual, node, args, kwargs, every, some)
        if not isinstance(f, ast.Attribute):
            return self.child(ast.unparse(f), every)
        text = ast.unparse(f)
        chain = re.fullmatch(r"[\w.]+(\[\w+\])?[\w.]*", text)
        if isinstance(f.value, ast.Call) and getattr(f.value.func, "id", "") == "super":
            for base in self.src.bases(self.qual)[self.src.bases(self.qual).index(owner) + 1 :]:
                writes, node = self.src.method(base, f.attr)
                if node:
                    return self.run(writes.rpartition(".")[0], writes, node, args, kwargs, True)
            return self.child(f.attr, every)
        if chain and text.startswith("self.") and text.count(".") == 1:
            writes, node = self.src.method(self.qual, f.attr)
            if node:
                static = any(getattr(d, "id", "") == "staticmethod" for d in node.decorator_list)
                return self.run(writes.rpartition(".")[0], writes, node, args, kwargs, not static)
        if chain and text.startswith("self."):
            return self.child(text, every) if some else None
        if chain and text.split(".")[0] in ("torch", "F", "nn", "math") and text.split(".")[0] not in env:
            return self.op(n, f.attr, args, kwargs, every) if some or f.attr in FILLS and "torch" in text else None
        got = self.value(f.value, env)
        if isinstance(got, T):
            return self.op(n, f.attr, [got, *args], kwargs, [got, *every])
        if some and isinstance(f.value, ast.Name):
            qual, node = self.src.resolve(self.src.imports[module].get(f.value.id, "?"), f.attr)
            return self.function(n, qual, node, args, kwargs, every, some)
        return T() if some else None

    def function(self, n, qual, node, args, kwargs, every, some):
        if isinstance(node, ast.ClassDef) or not some:
            return None
        if isinstance(node, ast.FunctionDef) and qual.startswith(self.src.models + "."):
            return self.run(qual.rpartition(".")[0], None, node, args, kwargs, False)
        if qual.rpartition(".")[2] in ("isinstance", "len", "getattr", "hasattr", "type", "id", "print", "int", "range", "zip", "list", "tuple"):
            return tuple(every) if qual.endswith(("list", "tuple")) else None
        return self.launch(n, "kernel", every)

    def op(self, n, name, args, kwargs, every):
        x = next((a for a in every if isinstance(a, T)), T())
        shape = [a for a in n.args]
        if name in HOST:
            return T(rank=x.rank, fmt=x.fmt) if "empty" in name else None
        if name in ("reshape", "flatten", "contiguous") or name == "view" and x.lies == "dense":
            rank = len(shape) if name in ("reshape", "view") else x.rank
            if name == "flatten":
                rank = x.rank - 1
            copies = x.lies == "swapped" or x.lies == "sliced" and (name == "contiguous" or not self.keeps(n, name, x, rank))
            if name == "view" or not copies:
                return replace(x, rank=rank)
            return replace(self.launch(n, "copy", [x]), rank=rank)
        if name in VIEWS:
            if name in SWAPS:
                return replace(x, lies="swapped")
            if name in ("split", "chunk", "unbind", "tensor_split", "narrow"):
                return replace(x, lies="sliced" if x.lies == "dense" else x.lies)
            return replace(x, rank=x.rank + (name in ("unsqueeze", "unflatten")) - (name == "squeeze"))
        if name in CASTS or name in ("to", "type", "type_as"):
            to = CASTS.get(name)
            asked = [a for a in [*args[1:], *kwargs.values()] if isinstance(a, (Dtype, T))]
            to = to or (asked[0].fmt if asked else x.fmt)
            return x if to == x.fmt else replace(self.launch(n, "copy", [x]), fmt=to, rank=x.rank)
        op = "copy" if name in COPIES else "fill" if name in FILLS else "pad" if name == "pad" else "elementwise"
        if op == "pad":
            self.launch(n, op, every)
        out = self.launch(n, op, every)
        return replace(out, fmt=x.fmt) if op in ("copy", "pad") else out

    def keeps(self, n, name, x, rank):
        """Whether a slice of rows reshapes into a view: each row stays a row."""
        if name == "flatten":
            return x.rank > 2
        return rank > x.rank or rank == 2 and x.rank == 3 and self.split_heads

    split_heads = False

    def read(self, kind):
        self.kind = kind
        owner, f = self.src.method(self.qual, "forward")
        if f is None:
            return []
        self.run(owner.rpartition(".")[0], owner, f, [], {}, True)
        anchors = {self.root(a) for a in list(self.group) if a.startswith("A")}
        sums = {self.root(i) for _, op, _, i in self.found if op == "arithmetic"}
        held, out = set(), []
        for at, op, when, ident in self.found:
            g = self.root(ident)
            fate = "fuses" if g in anchors | sums or g in held else "stays"
            held.add(g)
            out.append((at, op, when, fate))
        return out


def load(engine, root):
    src = Source(engine, root)
    kinds, _ = src.classes()

    class Files(dict):
        def __missing__(self, m):
            return m.rpartition(".")[2] + ".py"

    src.file = Files()
    return src, kinds


def main():
    engine, root = sys.argv[1:3]
    src, kinds = load(engine, root)
    truth = json.loads((Path(__file__).parent / "truth.json").read_text())
    if "--truth" in sys.argv:
        part = truth[sys.argv[sys.argv.index("--truth") + 1]]
        total = Counter()
        for q, t in part.items():
            if not q.startswith(engine):
                continue
            known, got = Counter(), Counter()
            for at, _, n, *_ in t["launches"]:
                known[at] += n
            for at, op, *_ in Reader(src, q).read(kinds.get(q, "attention")):
                got[at] += op != "arithmetic"
            hit, miss, false = known & got, known - got, got - known
            total += Counter(hits=hit.total(), misses=miss.total(), false=false.total())
            print(f"{q}: {hit.total()} of {known.total()} found, missed {dict(miss)}, false {dict(+false)}")
        print("total", dict(total))
    if "--all" in sys.argv:
        for q, kind in kinds.items():
            for at, op, when, fate in Reader(src, q).read(kind) or [("-", "none", "", "")]:
                print(kind, q, at, op, fate, when or "always", sep="\t")


if __name__ == "__main__":
    main()
