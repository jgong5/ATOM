# steptable.py judge A B: two runs' authority step tables (RUN/sim/step_table.txt, or a file path) compared (v5.15, ctrix
# 12-29): line 1 ("configuration {json}") field by field, where only the backend's digest (backend.digest) and at most
# two "produced_at" fields (the laws' re-key timestamps) may differ: any other differing field, or a third differing
# produced_at, fails; equal produced_at fields are compared like any other; from line 2 on, byte for byte (md5 and
# sha256 of the body). Prints one JSON line {"pass", "line1_fields_removed", "line1_diff", "body_md5": [a, b], "body_same", ...};
# exit 0 on PASS, 1 on FAIL, 2 when a file is missing. Stdlib only, no import of atom or compass.
import hashlib
import json
import sys
from pathlib import Path


def path_of(p):
    p = Path(p)
    return p / "sim" / "step_table.txt" if p.is_dir() else p


def strip(o, where=""):
    """o without configuration.backend.digest and any "produced_at"; the removed paths listed."""
    gone = []
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            here = f"{where}.{k}" if where else k
            if k == "produced_at" or here == "backend.digest":
                gone.append(here)
                continue
            out[k], g = strip(v, here)
            gone += g
        return out, gone
    if isinstance(o, list):
        out = []
        for i, v in enumerate(o):
            x, g = strip(v, f"{where}[{i}]")
            out.append(x)
            gone += g
        return out, gone
    return o, gone


def flat(o, where=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{where}.{k}" if where else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{where}[{i}]")
    else:
        yield where, o


def read(p):
    f = path_of(p)
    with open(f, "rb") as g:
        first = g.readline()
        md5, sha, n = hashlib.md5(), hashlib.sha256(), 0
        for chunk in iter(lambda: g.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    head = first.decode(errors="replace").rstrip("\n")
    try:
        assert head.startswith("configuration ")
        cfg = json.loads(head[len("configuration "):])
    except (AssertionError, ValueError):
        cfg = None
    return {"file": str(f), "head": head, "cfg": cfg, "body_md5": md5.hexdigest(), "body_sha256": sha.hexdigest()}


def judge(a, b):
    try:
        x, y = read(a), read(b)
    except OSError as e:
        return {"pass": False, "missing": str(e)}, 2
    out = {"files": [x["file"], y["file"]], "body_md5": [x["body_md5"], y["body_md5"]],
           "body_same": x["body_sha256"] == y["body_sha256"]}
    if x["cfg"] is None or y["cfg"] is None:
        out.update(line1_parsed=False, line1_same=x["head"] == y["head"])
    else:
        fx, fy = dict(flat(x["cfg"])), dict(flat(y["cfg"]))
        raw = sorted(k for k in set(fx) | set(fy) if fx.get(k, "<absent>") != fy.get(k, "<absent>"))
        ts = [k for k in raw if k.endswith(".produced_at") or k == "produced_at"]
        allowed = (["backend.digest"] if "backend.digest" in raw else []) + (ts if len(ts) <= 2 else [])
        diff = [k for k in raw if k not in allowed]
        out.update(line1_parsed=True, line1_fields_compared=len(set(fx) | set(fy)), line1_differing=raw[:20],
                   line1_allowed_to_differ=allowed, line1_produced_at_differing=len(ts), line1_diff=diff[:20],
                   line1_same=not diff)
    out["pass"] = bool(out["line1_same"] and out["body_same"])
    return out, (0 if out["pass"] else 1)


if __name__ == "__main__":
    assert sys.argv[1] == "judge", "usage: steptable.py judge A B"
    res, rc = judge(sys.argv[2], sys.argv[3])
    print(json.dumps(res))
    sys.exit(rc)
