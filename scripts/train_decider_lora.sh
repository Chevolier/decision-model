#!/usr/bin/env bash
# Launch scripts/train_decider_lora.py with torchrun in the training image, on every GPU of this host.
#
#   scripts/train_decider_lora.sh --model /path/to/Qwen3.5-9B --data data/decider/mixture_full.pkl \
#       --out runs/qwen35_9b_lora32 [more train_decider_lora.py arguments]
#
# Build the image once: docker build -t strands-decider-train:latest docker/train
# NGPU (default: all GPUs) and IMAGE override the defaults. Paths must lie under MOUNT (default: the EFS root).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${IMAGE:-strands-decider-train:latest}
MOUNT=${MOUNT:-/home/ec2-user/SageMaker/efs}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { echo "image $IMAGE not found; build it with: docker build -t $IMAGE $REPO/docker/train" >&2; exit 1; }

exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$MOUNT:$MOUNT" -w "$REPO" -e PYTHONUNBUFFERED=1 -e HF_HOME="${HF_HOME:-$MOUNT/hf_cache}" "$IMAGE" \
    torchrun --standalone --nproc_per_node "$NGPU" scripts/train_decider_lora.py "$@"
