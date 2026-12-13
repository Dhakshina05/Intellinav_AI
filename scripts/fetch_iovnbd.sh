#!/usr/bin/env bash
# Download and verify the IO-VNBD synchronised V+S dataset (~204 MB zip, ~1 GB unzipped).
set -euo pipefail
DEST="${1:-data/raw/iovnbd_sync}"
URL="https://media.githubusercontent.com/media/onyekpeu/IO-VNBD/master/Synchronised%20V%20abd%20S%20datasets.zip"
SHA="624003b0bfb3d221114eb262dd02f21f7dba74fb25d8045b4b8ac684956d2855"
mkdir -p "$DEST"
[ -f "$DEST/sync.zip" ] || curl -fL -o "$DEST/sync.zip" "$URL"
if head -c 40 "$DEST/sync.zip" | grep -q "git-lfs"; then echo "Got a Git LFS pointer, not the data" >&2; exit 1; fi
echo "$SHA  $DEST/sync.zip" | shasum -a 256 -c -
unzip -q -o "$DEST/sync.zip" -d "$DEST"
echo "Dataset ready in $DEST"
