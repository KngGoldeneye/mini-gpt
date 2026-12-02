#!/usr/bin/env bash
# JS/PyTorch parity for every model exported to web/ (web/model*.json + .bin):
#   tests/parity_all.sh            # or: tests/parity_all.sh path/to/web
# Models that haven't been uploaded yet (e.g. v4, v5 Chat) are simply not found.
set -euo pipefail
cd "$(dirname "$0")/.."
web="${1:-web}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
fail=0
for json in "$web"/model*.json; do
  prefix="$(basename "$json" .json)"
  [ -f "$web/$prefix.bin" ] || { echo "skip $prefix: no $prefix.bin"; continue; }
  echo "===== $prefix"
  python tests/make_ref.py "$tmp/$prefix.json" --web "$web" --prefix "$prefix" | tail -1
  if node tests/parity.mjs "$tmp/$prefix.json" "$web" "$prefix" > "$tmp/$prefix.log"; then
    grep -E "^(loaded|parity|sliding)" "$tmp/$prefix.log"
  else
    cat "$tmp/$prefix.log"; fail=1
  fi
done
[ "$fail" = 0 ] && echo "all exports: PASS" || { echo "some exports FAILED"; exit 1; }
