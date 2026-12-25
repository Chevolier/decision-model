#!/usr/bin/env bash
# Build and push the two SageMaker images to ECR in every region of REGIONS (repositories created if missing);
# SageMaker pulls images only from its own region:
#   training  decision-model-sagemaker        the training image (docker/Dockerfile) + sagemaker/Dockerfile
#   serving   decision-model-sagemaker-serve  vLLM + the decision front end (sagemaker/Dockerfile.serve)
#
#   sagemaker/build_and_push.sh [tag]        # default tag: the short git commit (+ "-dirty" with uncommitted changes)
# SageMaker endpoints accept only Docker v2 schema 2 manifests; a Docker daemon with the containerd image store pushes
# an OCI index (with an attestation manifest), which training jobs accept but CreateModel rejects. So the image is
# pushed as <tag>-oci and skopeo (apt install skopeo) writes <tag> as a v2s2 manifest of the same layers (seconds).
# Environment: REGIONS (default "us-east-1 us-east-2"), IMAGES (default "train serve"), REPO_NAME (default
# decision-model-sagemaker; the serving image goes to <REPO_NAME>-serve), DOCKER (default docker; e.g. "sudo docker"),
# SKIP_BASE=1 to reuse an existing decision-model:latest.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REGIONS=${REGIONS:-us-east-1 us-east-2}
NAME=${REPO_NAME:-decision-model-sagemaker}
TAG=${1:-$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- patches sagemaker scripts decision_records docker neuron || echo -dirty)}
IMAGES=${IMAGES:-train serve}
DOCKER=${DOCKER:-docker}
command -v skopeo >/dev/null || { echo "skopeo not found (apt install skopeo)" >&2; exit 1; }
AUTH_DIR=$(mktemp -d); AUTH=$AUTH_DIR/auth.json; trap 'rm -rf "$AUTH_DIR"' EXIT
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

BUILT=()
if [[ " $IMAGES " == *" train "* ]]; then
    [[ -n "${SKIP_BASE:-}" ]] || { scripts/fetch_ms_swift.sh && $DOCKER build -f docker/Dockerfile -t decision-model:latest ms-swift; }
    $DOCKER build -f sagemaker/Dockerfile -t "$NAME:$TAG" .
    BUILT+=("$NAME")
fi
if [[ " $IMAGES " == *" serve "* ]]; then
    $DOCKER build -f sagemaker/Dockerfile.serve -t "$NAME-serve:$TAG" .
    BUILT+=("$NAME-serve")
fi
for NAME in "${BUILT[@]}"; do for REGION in $REGIONS; do
    REGISTRY=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com
    aws ecr describe-repositories --region "$REGION" --repository-names "$NAME" >/dev/null 2>&1 \
        || aws ecr create-repository --region "$REGION" --repository-name "$NAME" >/dev/null
    aws ecr get-login-password --region "$REGION" | $DOCKER login --username AWS --password-stdin "$REGISTRY" >/dev/null
    $DOCKER tag "$NAME:$TAG" "$REGISTRY/$NAME:$TAG-oci"
    $DOCKER push -q --platform linux/amd64 "$REGISTRY/$NAME:$TAG-oci"
    aws ecr get-login-password --region "$REGION" | skopeo login --authfile "$AUTH" -u AWS --password-stdin "$REGISTRY" >/dev/null
    skopeo copy -q --authfile "$AUTH" --format v2s2 "docker://$REGISTRY/$NAME:$TAG-oci" "docker://$REGISTRY/$NAME:$TAG"
    echo "pushed $REGISTRY/$NAME:$TAG ($(aws ecr batch-get-image --region "$REGION" --repository-name "$NAME" \
        --image-ids imageTag="$TAG" --query 'images[0].imageManifestMediaType' --output text))"
done; done
