#!/usr/bin/env bash
# Find the per-GPU batch size (PER_DEVICE) that uses the GPUs best for training on data/jeff_swift.
#
#   scripts/smoke_batch_size.sh qwen9b /path/to/Qwen3.5-9B "24 12 8" [extra swift sft arguments]
#
# The global batch stays 192 questions per step (train_swift_decision.sh adds gradient accumulation), so candidates
# divide 24. For each candidate, largest first:
#   1. memory: 2 steps of one micro-batch on the longest training rows (the worst case), peak memory from nvidia-smi;
#      fails on OOM or a peak above LIMIT_MIB (default 92% of the GPU);
#   2. speed: SPEED_STEPS (default 10) full steps of 192 questions on 20,000 random training rows; seconds per step
#      from step 3 on. With --group_by_length true, use enough steps to cover whole length-sorted chunks (each chunk
#      is 50 micro-batches per GPU, sorted longest first), e.g. SPEED_STEPS=30.
# Writes checkpoints/smoke/<tag>/summary.txt; the best candidate is the fastest one that passed the memory probe.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
TAG=$1; MODEL=$2; CANDIDATES=$3; shift 3
OUT=checkpoints/smoke/$TAG; mkdir -p "$OUT"
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
LIMIT_MIB=${LIMIT_MIB:-$(( TOTAL * 92 / 100 ))}

python3 -I - <<'EOF'
import json, random
from pathlib import Path
src = Path("data/jeff_swift")
rows = [json.loads(l) for l in open(src / "train.jsonl")]
size = lambda r: len(r["state"]) + sum(len(q["question"]) + sum(map(len, q["options"])) for q in r["questions"])
for name, train in (("probe_long", sorted(rows, key=size, reverse=True)[:800]),
                    ("probe_rand", random.Random(0).sample(rows, 20000))):
    d = Path("data") / name / "jeff"; d.mkdir(parents=True, exist_ok=True)
    (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train))
    (d / "val.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train[:64]))
print("probe sets written")
EOF

run() {   # $1 log, $2 data dir, $3 PER_DEVICE, rest: swift arguments
    local log=$1 data=$2 pd=$3; shift 3
    ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$log.mem" ) & local mon=$!
    WANDB=0 PER_DEVICE=$pd DECIDER_SWIFT_DATA=$REPO/$data scripts/train_swift_decision.sh "$MODEL" "$OUT/run_pd$pd" \
        --eval_steps 100000 --save_steps 100000 --save_strategy no --logging_steps 1 --warmup_steps 1 \
        --lr_scheduler_kwargs '{"num_decay_steps": 1, "decay_type": "cosine"}' "$@" > "$log" 2>&1
    local code=$?; kill $mon 2>/dev/null; rm -rf "$OUT/run_pd$pd"
    echo "$code $(sort -n "$log.mem" | tail -1)"
}
step_time() {   # seconds per step over steps 3..N from the per-step logs
    python3 -I - "$1" <<'EOF'
import re, sys
t = {}
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"'global_step/max_steps': '(\d+)/\d+'.*?'elapsed_time': '([^']+)'", line)
    if m:
        s = sum(int(v) * {"h": 3600, "m": 60, "s": 1}[u] for v, u in re.findall(r"(\d+)([hms])", m.group(2)))
        t[int(m.group(1))] = s
steps = sorted(t)
print(f"{(t[steps[-1]] - t[3]) / (steps[-1] - 3):.1f}" if len(steps) >= 5 and 3 in t else "nan")
EOF
}

: > "$OUT/summary.txt"
for pd in $CANDIDATES; do
    read -r code peak <<< "$(run "$OUT/mem_pd$pd.log" data/probe_long/jeff "$pd" --max_steps 2 --gradient_accumulation_steps 1 "$@")"
    ok=$([[ $code == 0 && ${peak:-999999} -le $LIMIT_MIB ]] && echo pass || echo fail)
    line="PER_DEVICE=$pd memory: exit $code, peak ${peak:-?} MiB of $TOTAL (limit $LIMIT_MIB) -> $ok"
    if [[ $ok == pass ]]; then
        read -r code2 peak2 <<< "$(run "$OUT/speed_pd$pd.log" data/probe_rand/jeff "$pd" --max_steps "${SPEED_STEPS:-10}" "$@")"
        line+="; speed: exit $code2, peak ${peak2:-?} MiB, $(step_time "$OUT/speed_pd$pd.log") s/step"
    fi
    echo "$line" | tee -a "$OUT/summary.txt"
done
python3 -I - "$OUT/summary.txt" <<'EOF'
import re, sys
best = None
for line in open(sys.argv[1]):
    m = re.search(r"PER_DEVICE=(\d+) .*-> pass; speed: exit 0, .*? ([\d.]+) s/step", line)
    if m and (best is None or float(m.group(2)) < best[1]):
        best = (int(m.group(1)), float(m.group(2)))
print(f"BEST PER_DEVICE={best[0]} ({best[1]} s/step)" if best else "BEST none")
EOF
