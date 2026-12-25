#!/usr/bin/env bash
# Download ms-swift at the pinned upstream commit and apply this repository's changes (patches/ms-swift-5c7f3ae.patch:
# the letter readout over A..Z for generic_decision, the generic_decision_chat template, the readout heads and the
# record option texts; see docs/model.md). ms-swift is Apache-2.0 (https://github.com/modelscope/ms-swift).
#
#   scripts/fetch_ms_swift.sh [DEST]        # default: ./ms-swift (git-ignored)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$REPO/ms-swift}
COMMIT=5c7f3ae2ce4b9a221a773443ff2ee1d1ebb5d552      # modelscope/ms-swift main, 2026-10-20 (4.7.0.dev0, after v4.6.1)
PATCH=$REPO/patches/ms-swift-5c7f3ae.patch

if [[ -d "$DEST/.git" ]] && [[ "$(git -C "$DEST" rev-parse HEAD)" == "$COMMIT" ]] \
        && git -C "$DEST" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "ms-swift $COMMIT with the patch is already in $DEST"; exit 0
fi
[[ ! -e "$DEST" ]] || { echo "$DEST exists; remove it or pass another destination" >&2; exit 1; }
git init -q "$DEST"
git -C "$DEST" remote add origin https://github.com/modelscope/ms-swift.git
git -C "$DEST" fetch -q --depth 1 origin "$COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
git -C "$DEST" apply "$PATCH"
echo "ms-swift $COMMIT + $(basename "$PATCH") -> $DEST"
