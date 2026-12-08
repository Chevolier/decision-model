#!/usr/bin/env bash
# Download the training, validation and evaluation data of Jeff (Geuter et al., arXiv 2610.17205)
# into data/train, data/val and data/eval. Every source is pinned to a revision. Sets the paper used
# but did not release are listed in docs/jeff_data.md, not downloaded.
#
#   scripts/fetch_jeff_data.sh            # everything
#   scripts/fetch_jeff_data.sh eval       # one step: train | eval | decider | val | sample
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PY:-python3}"

# hfget REPO REVISION DEST [--include PATTERN ...]: one dataset snapshot at a fixed revision
hfget() { local repo=$1 rev=$2 dest=$3; shift 3; hf download "$repo" --repo-type dataset --revision "$rev" --local-dir "$dest" "$@" >/dev/null; echo "$repo@${rev:0:7} -> $dest"; }
# ghget URL DEST: one raw file from GitHub, kept only when complete
ghget() { mkdir -p "$(dirname "$2")"; curl -fsSL -o "$2.part" "$1" && mv "$2.part" "$2"; echo "$1 -> $2"; }

train() {
  # DecisionBank-625k holds Jeff 1.0's 417,825-row pool (parts decider, human_soft, jeff10_llm) plus Jeff 1.1's new
  # rows; DecisionBank-260k is the Jeff 1.1 training file.
  hfget jgeuter/DecisionBank fbeee67758966fe78bfb008b28fc771924c0bc71 data/train/DecisionBank
  (cd data/train/DecisionBank && sha256sum -c --quiet SHA256SUMS && echo "DecisionBank: SHA256SUMS ok")
}

evaluate() {
  local E=data/eval
  mkdir -p $E
  # OpenDecisions is already in data/OpenDecisions, where the evaluation scripts read it
  [ -e $E/OpenDecisions ] || ln -s ../OpenDecisions $E/OpenDecisions

  # JevBench-Open: the 231 public items, at the commit read on 2026-10-27
  local JB=https://raw.githubusercontent.com/fstandhartinger/jevbench/609a664e81f46e03731600bd7bd9f1b7a61257c5
  for f in easy original hard; do ghget $JB/datasets/public/$f.jsonl $E/JevBench-public/$f.jsonl; done

  # The seven held-out decision sets (paper Table 4). TypeSafe's 348 examples are not public.
  local H=$E/heldout_decision
  hfget SetFit/TREC-QC 0a34640b3cac3affef6f0abdfb81e3d0ecffcf92 $H/trec --include test.jsonl
  hfget aps/super_glue 3de24cf8022e94f4ee4b9d55a6f539891524d646 $H/cb --include "cb/validation-*"
  local SI=https://raw.githubusercontent.com/TheoLeeCJ/SemIf-OpenJev/23cf1f3
  ghget $SI/benchmarks/data/authored144.jsonl $H/semif_authored/authored144.jsonl
  ghget $SI/benchmarks/data/perturbations108.jsonl $H/semif_perturbations/perturbations108.jsonl
  ghget $SI/benchmarks/manifests/source-selection.jsonl $H/wanli/source-selection.jsonl
  hfget alisawuffles/WANLI 61c95318fd71c55b6ba355d76253254615f387ec $H/wanli/raw --include test.jsonl
  $PY -I scripts/build_wanli256.py --source $H/wanli/raw/test.jsonl --selection $H/wanli/source-selection.jsonl \
    --output $H/wanli/wanli256.jsonl

  # Knowledge-heavy multiple choice (paper Table 15): the full evaluation splits. The paper scores seeded samples
  # (BoolQ 500, MMLU 1,200, MMLU-Pro 800, ARC-Challenge 600, WinoGrande 500, SciQ 400) whose seeds are not published.
  local K=$E/knowledge
  hfget google/boolq 35b264d03638db9f4ce671b711558bf7ff0f80d5 $K/boolq --include "data/validation-*"
  hfget cais/mmlu c30699e8356da336a370243923dbaf21066bb9fe $K/mmlu --include "all/test-*"
  hfget TIGER-Lab/MMLU-Pro b189ec765aa7ed75c8acfea42df31fdae71f97be $K/mmlu_pro --include "data/test-*"
  hfget allenai/ai2_arc 210d026faf9955653af8916fad021475a3f00453 $K/arc_challenge --include "ARC-Challenge/test-*"
  hfget allenai/winogrande 01e74176c63542e6b0bcb004dcdea22d94fb67b5 $K/winogrande --include "winogrande_xl/validation-*"
  hfget allenai/sciq 2c94ad3e1aafab77146f384e23536f97a4849815 $K/sciq --include "data/test-*"
}

decider() {
  # decider's held-out tasks, every eval row, from our local decider build (scripts/build_decider_data.sh). The paper
  # used 7,800 items of 29 tasks (Jeff 1.1: 1,500); its per-task sample is not published.
  local D=data/eval/decider_heldout tmp
  tmp=$(mktemp -d)
  $PY scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out "$tmp" --train_examples 0 --val_per_task 1000000
  mkdir -p $D && mv "$tmp/heldout.jsonl" "$tmp/stats.json" $D/ && rm -rf "$tmp"
}

val() {
  # Jeff's 3,884-question validation set is not released. This builds a stand-in from DecisionBank (see the script).
  $PY -I scripts/make_jeff_val.py --bank data/train/DecisionBank/data/DecisionBank-625k --out data/val/DecisionBank-heldout
}

sample() {
  # Stratified samples at the paper's sizes (decider held-out 7,800; knowledge sets), next to the full files
  $PY -I scripts/sample_eval_sets.py
}

[ $# -gt 0 ] || set -- train eval decider val sample
for step in "$@"; do
  case $step in train) train ;; eval) evaluate ;; decider) decider ;; val) val ;; sample) sample ;;
    *) echo "unknown step $step" >&2; exit 2 ;; esac
done
