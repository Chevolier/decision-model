# SageMaker: training jobs and endpoints

Full handoff guide (in Chinese): [docs/sagemaker_handoff.md](../docs/sagemaker_handoff.md): data and model to S3,
image build, training jobs (instance race across regions, quotas, monitoring, outputs), endpoint deployment, request
format, testing, local debugging and known issues.

```bash
export SAGEMAKER_ROLE_ARN=<SageMaker execution role ARN>              # {account} / {region} are filled in by the scripts
DOCKER="sudo docker" sagemaker/build_and_push.sh v2                     # image -> ECR in us-east-1 and us-east-2
python sagemaker/submit_training_job.py --image "{account}.dkr.ecr.{region}.amazonaws.com/strands-decider-sagemaker:v2" \
    --model-s3 "s3://sagemaker-{region}-{account}/decision-model/models/Qwen3.5-2B/" \
    --data-s3 "s3://sagemaker-{region}-{account}/decision-model/data/jeff_swift/" \
    --instance-type us-east-1/ml.p5.48xlarge:16,us-east-1/ml.p4de.24xlarge:16 --race -- --group_by_length true
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 \
    --image "{account}.dkr.ecr.{region}.amazonaws.com/strands-decider-sagemaker:v2" \
    --checkpoint-s3 s3://.../jobs/<job>/checkpoints/run/checkpoint-800/ --base-model-s3 s3://.../models/Qwen3.5-2B/
python sagemaker/test_endpoint.py --endpoint decision-qwen35-2b --region us-east-1 --val-file data/jeff_swift/val.jsonl
python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 --delete
```
