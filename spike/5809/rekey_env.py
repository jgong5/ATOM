# SPDX-License-Identifier: MIT
"""rekey_env.py ARGS...: the tip's scripts/compass/pair/rekey.py, unchanged but for one thing: an ENGINE_TERMS "env"
extends an entry's engine-config env (every variable it holds kept at its value, the new ones added) where rekey.py
refuses it as another value. Run with PYTHONPATH naming the tree and its scripts/compass/pair. (#5809's probe,
k768probe/rekey_env.py.)"""
import sys

import rekey

_orig = rekey.add_terms


def add_terms(d, params, terms, moved, what):
    terms = dict(terms)
    env = terms.pop("env", None)
    if env is not None:
        held = params.get("env", {})
        if any(held[k] != env.get(k) for k in held):
            raise SystemExit(f"{d}: env {held} is not a part of {env}")
        params["env"] = dict(env)
        if what:
            moved.append(f"{what} env {sorted(set(env) - set(held))}")
    _orig(d, params, terms, moved, what)


rekey.add_terms = add_terms
rekey.main(sys.argv[1:])
