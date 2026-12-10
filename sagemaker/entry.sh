#!/usr/bin/env bash
# Entry point of the SageMaker image. SageMaker runs endpoints as `<image> serve`; training jobs pass the swift sft
# arguments (sagemaker/submit_training_job.py), or `train` when there are none.
set -euo pipefail
HERE=/opt/decision-model/sagemaker
case "${1:-train}" in
    serve) shift; exec python -u "$HERE/serve.py" "$@" ;;
    train) shift; exec "$HERE/train_entry.sh" "$@" ;;
    *) exec "$HERE/train_entry.sh" "$@" ;;
esac
