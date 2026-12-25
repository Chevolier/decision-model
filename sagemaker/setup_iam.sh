#!/usr/bin/env bash
# Create the least-privilege IAM role and policy for this project (instead of AmazonSageMakerFullAccess).
#
#   sagemaker/setup_iam.sh              # create or update both; prints the ARNs
#   DRY_RUN=1 sagemaker/setup_iam.sh    # only print the rendered policies
#
# 1. The SageMaker execution role $ROLE_NAME (default DecisionModelSageMakerExecutionRole), assumed by training jobs
#    and endpoints: read s3://$BUCKET/$PREFIX/*, write only s3://$BUCKET/$PREFIX/jobs/*, pull the $ECR_REPO* images,
#    write SageMaker logs and metrics (sagemaker/iam/execution-role-policy.json). submit_training_job.py and
#    deploy_endpoint.py use this role when neither --role nor $SAGEMAKER_ROLE_ARN is given.
# 2. The managed policy $OPERATOR_POLICY (default DecisionModelOperator) for whoever runs the scripts: SageMaker
#    actions only on $NAME_PREFIX* jobs, models, endpoint configs and endpoints, iam:PassRole only for that role and
#    only to SageMaker, S3 only under $PREFIX/, ECR push only to $ECR_REPO*, and reading SageMaker logs
#    (sagemaker/iam/operator-policy.json). Attach it to your user, group or role (an IAM administrator runs this).
# Environment: ROLE_NAME, OPERATOR_POLICY, BUCKET (default sagemaker-*-<account>: the SageMaker default bucket of
# every region), PREFIX (default decision-model), ECR_REPO (default decision-model-sagemaker), NAME_PREFIX (default
# decision-: training job and endpoint names must start with it).
# KMS: when you use customer managed keys, add kms:Decrypt, kms:GenerateDataKey and kms:CreateGrant on those keys.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/iam"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ROLE_NAME=${ROLE_NAME:-DecisionModelSageMakerExecutionRole}
OPERATOR_POLICY=${OPERATOR_POLICY:-DecisionModelOperator}
BUCKET=${BUCKET:-sagemaker-*-$ACCOUNT_ID}
PREFIX=${PREFIX:-decision-model}
ECR_REPO=${ECR_REPO:-decision-model-sagemaker}
NAME_PREFIX=${NAME_PREFIX:-decision-}
export ACCOUNT_ID ROLE_NAME BUCKET PREFIX ECR_REPO NAME_PREFIX
render() { python3 -I -c 'import os, string, sys; print(string.Template(open(sys.argv[1]).read()).substitute(os.environ))' "$1"; }

if [[ -n "${DRY_RUN:-}" ]]; then
    for f in execution-role-trust.json execution-role-policy.json operator-policy.json; do echo "== $f"; render "$f"; done
    exit 0
fi

if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
    aws iam update-assume-role-policy --role-name "$ROLE_NAME" --policy-document "$(render execution-role-trust.json)"
else
    aws iam create-role --role-name "$ROLE_NAME" --description "SageMaker execution role of the decision-model project" \
        --assume-role-policy-document "$(render execution-role-trust.json)" \
        --tags Key=project,Value=decision-model >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name decision-model-execution \
    --policy-document "$(render execution-role-policy.json)"
echo "execution role: arn:aws:iam::$ACCOUNT_ID:role/$ROLE_NAME"

ARN=arn:aws:iam::$ACCOUNT_ID:policy/$OPERATOR_POLICY
if aws iam get-policy --policy-arn "$ARN" >/dev/null 2>&1; then
    # a managed policy keeps at most 5 versions: drop the oldest non-default one first
    OLD=$(aws iam list-policy-versions --policy-arn "$ARN" \
        --query 'Versions[?!IsDefaultVersion] | sort_by(@, &CreateDate)[0].VersionId' --output text)
    [[ "$OLD" == None ]] || aws iam delete-policy-version --policy-arn "$ARN" --version-id "$OLD"
    aws iam create-policy-version --policy-arn "$ARN" --set-as-default \
        --policy-document "$(render operator-policy.json)" >/dev/null
else
    aws iam create-policy --policy-name "$OPERATOR_POLICY" --description "Run the decision-model scripts" \
        --policy-document "$(render operator-policy.json)" --tags Key=project,Value=decision-model >/dev/null
fi
echo "operator policy: $ARN (attach it, e.g. aws iam attach-user-policy --user-name <you> --policy-arn $ARN)"
