# SPDX-License-Identifier: MIT
"""stacks.py FILE... [--top N]: py-spy raw (collapsed) stacks, each file one process: the share of samples by leaf
frame (self) and by frame anywhere on the stack (inclusive), line numbers dropped, idle samples out, top N (default
25) each, per file. For jgong5/ATOM#5758 (spike-only, stdlib only)."""

import collections
import re
import sys

LINE = re.compile(r":\d+\)")


def main() -> None:
    args = sys.argv[1:]
    top = 25
    if "--top" in args:
        i = args.index("--top")
        top = int(args[i + 1])
        del args[i:i + 2]
    for path in args:
        self_, incl, n = collections.Counter(), collections.Counter(), 0
        threads = collections.Counter()
        for line in open(path, errors="replace"):
            stack, _, count = line.rstrip("\n").rpartition(" ")
            if not count.isdigit():
                continue
            c = int(count)
            frames = [LINE.sub(")", f) for f in stack.split(";")]
            n += c
            th = next((f for f in frames if f.startswith("thread ")), "?")
            threads[th] += c
            code = [f for f in frames if not f.startswith(("process ", "thread "))]
            if code:
                self_[code[-1]] += c
                for f in set(code):
                    incl[f] += c
        print(f"== {path}: {n} samples")
        for th, c in threads.most_common(6):
            print(f"  thread {c / n:6.1%} {th[:100]}")
        print("  self:")
        for f, c in self_.most_common(top):
            print(f"    {c / n:6.1%} {f[:160]}")
        print("  inclusive:")
        for f, c in incl.most_common(top):
            print(f"    {c / n:6.1%} {f[:160]}")


if __name__ == "__main__":
    main()
