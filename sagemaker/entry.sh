#!/usr/bin/env bash
# Entry point of the SageMaker training image. Training jobs pass the swift sft arguments
# (sagemaker/submit_training_job.py), or `train` when there are none. Endpoints use the serving image
# (sagemaker/Dockerfile.serve).
set -euo pipefail
HERE=/opt/decision-model/sagemaker
case "${1:-train}" in
    serve) echo "this is the training image; endpoints use the serving image (sagemaker/Dockerfile.serve)" >&2; exit 2 ;;
    train) shift; exec "$HERE/train_entry.sh" "$@" ;;
    *) exec "$HERE/train_entry.sh" "$@" ;;
esac
