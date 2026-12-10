#!/usr/bin/env bash
# Build the training image (docker/Dockerfile) and the SageMaker image on top (sagemaker/Dockerfile, used by training
# jobs and endpoints alike), and push the latter to ECR in every region of REGIONS (repositories created if missing).
# SageMaker pulls images only from its own region.
#
#   sagemaker/build_and_push.sh [tag]        # default tag: the short git commit (+ "-dirty" with uncommitted changes)
# SageMaker endpoints accept only Docker v2 schema 2 manifests; a Docker daemon with the containerd image store pushes
# an OCI index (with an attestation manifest), which training jobs accept but CreateModel rejects. So the image is
# pushed as <tag>-oci and skopeo (apt install skopeo) writes <tag> as a v2s2 manifest of the same layers (seconds).
# Environment: REGIONS (default "us-east-1 us-east-2"), REPO_NAME (default strands-decider-sagemaker), DOCKER
# (default docker; e.g. "sudo docker"), SKIP_BASE=1 to reuse an existing strands-decider:latest.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REGIONS=${REGIONS:-us-east-1 us-east-2}
NAME=${REPO_NAME:-strands-decider-sagemaker}
TAG=${1:-$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- ms-swift sagemaker scripts decision_records docker || echo -dirty)}
DOCKER=${DOCKER:-docker}
command -v skopeo >/dev/null || { echo "skopeo not found (apt install skopeo)" >&2; exit 1; }
AUTH_DIR=$(mktemp -d); AUTH=$AUTH_DIR/auth.json; trap 'rm -rf "$AUTH_DIR"' EXIT
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

[[ -n "${SKIP_BASE:-}" ]] || $DOCKER build -f docker/Dockerfile -t strands-decider:latest ms-swift
$DOCKER build -f sagemaker/Dockerfile -t "$NAME:$TAG" .
for REGION in $REGIONS; do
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
done
