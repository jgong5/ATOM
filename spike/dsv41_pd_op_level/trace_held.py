# SPDX-License-Identifier: MIT
"""`compass trace ops` that skips publishing a graph its store already holds
at the same key, or that another trace publishes there first, so traces side by side, or after an earlier one, into one
store do not stop at a held entry ("a handed-off entry is immutable"): an
entry at one key is the same graph (structure, shape, the files its trace
read and torch), whatever command traced it.

    PYTHONPATH=<tree> python3 -P trace_held.py trace ops ARG...
"""

import sys

from compass.cost.artifacts import ArtifactRefusal
from compass.pricing.op import capture

publish = capture.publish


def held_or_published(store, graph, model, declared, *rest):
    a = graph.applicability
    key = capture.graph_key(a.structure, a.shape, declared.get("files"))
    if store.directory_for(key).exists():
        print(f"held {a.shape} as {key.token()}", flush=True)
        return key
    try:
        return publish(store, graph, model, declared, *rest)
    except ArtifactRefusal:
        if not store.directory_for(key).exists():
            raise
        # another trace published the key between the check and this publish
        print(
            f"held {a.shape} as {key.token()}, published beside this trace", flush=True
        )
        return key


capture.publish = held_or_published
from atom.compass import capture as moved

moved.publish = held_or_published

if __name__ == "__main__":
    from atom.compass.cli import main

    main(sys.argv[1:])
