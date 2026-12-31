#!/usr/bin/env python3
"""blk.py: read / write the JSON blocks (const NAME = {...};) of a hub page, byte-exact serialisation asserted."""
import json, re, sys
def block(txt, tag):
    i = txt.index(tag) + len(tag)
    obj, n = json.JSONDecoder().raw_decode(txt[i:])
    raw = txt[i:i + n]
    for sep in (None, (',', ':')):
        if json.dumps(obj, ensure_ascii=False, separators=sep).replace('</', '<\\/') == raw:
            return obj, i, n, sep
    return obj, i, n, 'NOT_REPRODUCIBLE'
def put(txt, tag, obj):
    _, i, n, sep = block(txt, tag)
    assert sep != 'NOT_REPRODUCIBLE', tag
    return txt[:i] + json.dumps(obj, ensure_ascii=False, separators=sep).replace('</', '<\\/') + txt[i + n:]
if __name__ == '__main__':
    s = open(sys.argv[1], encoding='utf-8').read()
    for m in re.finditer(r'const ([A-Z][A-Z0-9_]*) = (?=[\{\[])', s):
        tag = m.group(0)
        try:
            o, i, n, sep = block(s, tag)
        except Exception as e:
            print(m.group(1), 'not json', str(e)[:60]); continue
        print(m.group(1), 'at', i, 'len', n, 'sep', sep, 'keys', list(o)[:20] if isinstance(o, dict) else len(o))
