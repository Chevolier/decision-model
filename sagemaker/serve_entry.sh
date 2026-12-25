#!/usr/bin/env bash
# Entry point of the SageMaker serving image (sagemaker/Dockerfile.serve). SageMaker runs endpoints as `<image> serve`.
set -euo pipefail
case "${1:-serve}" in
    serve) shift || true; exec python3 -u /opt/decision-model/sagemaker/serve.py "$@" ;;
    *) exec "$@" ;;
esac
