#!/usr/bin/env bash
# Build decider's training mixture from the vendored repository (decider/): download and convert its ~95 public datasets
# (decider.data.core -> tasks.pkl), then add the format variants, teacher sets, rules and probes (decider.data.mixture,
# mode full -> mixture_full.pkl, probes.pkl). CPU only; needs internet and the `datasets` library.
#
#   scripts/build_decider_data.sh                 # writes data/decider/
#   PY=/path/to/python scripts/build_decider_data.sh /other/out_dir
#
# Datasets that fail to load are logged as "[data] FAILED <task>" and skipped (decider.data.core.load_all).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$(realpath -m "${1:-$REPO/data/decider}")
PY=${PY:-python}
mkdir -p "$OUT"
cd "$REPO/decider"                       # decider reads teacher_data/ and data/ relative to its own folder

[[ -f "$OUT/tasks.pkl" ]] || $PY -m decider.data.core --out "$OUT/tasks.pkl" 2>&1 | tee "$OUT/build_tasks.log"
[[ -f "$OUT/mixture_full.pkl" ]] || $PY -m decider.data.mixture --base "$OUT/tasks.pkl" --mode full \
    --out "$OUT/mixture_full.pkl" --probes "$OUT/probes.pkl" 2>&1 | tee "$OUT/build_mixture.log"
grep -h "FAILED" "$OUT"/build_*.log || true
ls -la "$OUT"
