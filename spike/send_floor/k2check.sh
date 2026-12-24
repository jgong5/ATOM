#!/bin/bash
# k2check.sh MANIFEST DIR: every file the manifest names (sha256sum's "SHA  PATH" lines, PATH relative to DIR) checked
# under DIR; prints each failure and a count, and exits 1 on any missing or mismatched file.
set -u
M=$(realpath "${1:?manifest}"); cd "${2:?dir}" || exit 1
out=$(sha256sum -c "$M" 2>&1); rc=$?
bad=$(echo "$out" | grep -v ': OK$')
echo "k2check: $(echo "$out" | grep -c ': OK$') OK, $(echo "$bad" | grep -c .) failed, manifest $M ($(sha256sum "$M" | cut -c1-12))"
[ -z "$bad" ] || echo "$bad"
exit $((rc != 0))
