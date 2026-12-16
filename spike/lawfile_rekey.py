#!/usr/bin/env python3
"""lawfile_rekey.py OUT_DIR LAW_FILE...: each law file copied into OUT_DIR with its host key's ATOM digest
(host.key.atom) set to this tree's, nothing else changed and no refit: the move scripts/compass/pair/rekey.py makes for
a store's host entry (the Ruling on #4921, 2026-12-16 06:39 UTC). A law file's memory readings load only at the tree
its host key names. Run in the untimed container, from /, with PYTHONPATH naming the measured tree. Prints each file's
old and new digest and the copy's sha256.
"""
import hashlib
import json
import os
import sys

from atom.compass.run import atom_digest


def main():
    out, here = sys.argv[1], atom_digest()
    os.makedirs(out, exist_ok=True)
    for src in sys.argv[2:]:
        raw = open(src).read()
        law = json.loads(raw)
        if json.dumps(law) != raw:
            sys.exit(f"{src}: not in json.dumps's layout, so a copy would change more than its key")
        was, law["host"]["key"]["atom"] = law["host"]["key"]["atom"], here
        data = json.dumps(law)
        dst = os.path.join(out, os.path.basename(src))
        open(dst, "w").write(data)
        print(f"{dst}: host.key.atom {was} -> {here}, sha256 {hashlib.sha256(data.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
