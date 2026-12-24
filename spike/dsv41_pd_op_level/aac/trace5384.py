# SPDX-License-Identifier: MIT
"""#5384 (a): P's `compass record` under ATOM's torch profiler, as #5075's trace_record.py runs a DP real, loaded
by a .pth line in the P container's Python where TRACE5384 names this directory (rec.sh's trace step sets it on P's
side alone). `record --trace` refuses DP runs and reduces busy time per TP rank; this keeps its server (profiler dir,
kineto config, profiler environment) and its step record, and drops the refusal, the busy reduction and the driver's
own /start_profile and /stop_profile, which rec.sh posts around the window it wants. Not a graded real: it attributes
the measuring method only.
"""

import importlib.abc
import importlib.util
import sys


def _record(m):
    m.refuse_trace = lambda atom_args: None
    m.busy.reduce = lambda out: None
    main = m.main

    def main_(argv):
        argv = list(argv)
        return main(argv if "--trace" in argv else ["--trace", *argv])

    m.main = main_
    print("[trace5384] patched record", file=sys.stderr, flush=True)


def _serve(m):
    post = m._post

    def post_(host, port, path, timeout):
        if path in ("/start_profile", "/stop_profile"):
            return None
        return post(host, port, path, timeout)

    m._post = post_
    print("[trace5384] patched serve", file=sys.stderr, flush=True)


_TARGETS = {
    "compass.engines.atom.drive.record": _record,
    "compass.engines.atom.drive.serve": _serve,
}
_busy: set = set()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS or name in _busy:
            return None
        _busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            _busy.discard(name)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _TARGETS[name](module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
