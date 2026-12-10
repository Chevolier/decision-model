"""Deploy a trained decision-model checkpoint as a SageMaker real-time endpoint (server: sagemaker/serve.py).

    python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 \
        --image "{account}.dkr.ecr.{region}.amazonaws.com/strands-decider-sagemaker:v2" \
        --checkpoint-s3 s3://.../jobs/<training job>/checkpoints/run/checkpoint-800/ \
        --base-model-s3 s3://.../models/Qwen3.5-2B/ --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
    python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 --delete

Steps:
1. Model directory: copies (server-side) the base model to <prefix>/base/ and the checkpoint's inference files (no
   optimizer state) to <prefix>/adapter/, with prefix s3://sagemaker-<region>-<account>/decision-model/endpoints/
   <name>/<version>/. The endpoint mounts it uncompressed at /opt/ml/model.
2. Model <name>-<version> and endpoint config <name>-<version>-<type> (one instance; 1 h for download and start-up,
   the image is about 45 GB).
3. Endpoint <name>: created, or updated in place (no downtime) when it exists. On a capacity error the next
   --instance-type is tried. Waits until InService.
--image, --checkpoint-s3, --base-model-s3 and --model-s3 may contain {region} and {account} (the caller's account, from
STS). The execution role is --role or $SAGEMAKER_ROLE_ARN.
--delete removes the endpoint, its endpoint configs and models (the S3 model directories are kept).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import boto3

INFERENCE_FILES = ("adapter_model.safetensors", "adapter_config.json", "additional_config.json", "args.json",
                   "scoring_head.json", "scoring_head.safetensors")
CAPACITY = ("capacity", "InsufficientInstanceCapacity", "ResourceLimitExceeded")


def split_s3(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key.rstrip("/") + "/"


def copy_prefix(s3, src: str, dst: str, only: tuple[str, ...] | None = None, skip=(".cache/",)) -> int:
    sb, sk = split_s3(src)
    db, dk = split_s3(dst)
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=sb, Prefix=sk):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(sk):]
            if not rel or any(rel.startswith(p) for p in skip) or (only and rel not in only):
                continue
            s3.copy({"Bucket": sb, "Key": obj["Key"]}, db, dk + rel)     # managed copy: multipart above 8 MB
            n += 1
    return n


def wait_endpoint(sm, name: str) -> dict:
    last = None
    while True:
        d = sm.describe_endpoint(EndpointName=name)
        if d["EndpointStatus"] != last:
            print(f"{time.strftime('%H:%M:%S')} {name}: {d['EndpointStatus']} {d.get('FailureReason', '')}", flush=True)
            last = d["EndpointStatus"]
        if d["EndpointStatus"] not in ("Creating", "Updating", "SystemUpdating", "RollingBack"):
            return d
        time.sleep(30)


def delete(sm, name: str) -> None:
    try:
        sm.delete_endpoint(EndpointName=name)
        print(f"deleting endpoint {name}")
        while True:
            try:
                sm.describe_endpoint(EndpointName=name); time.sleep(15)
            except sm.exceptions.ClientError:
                break
    except sm.exceptions.ClientError as e:
        print(f"endpoint {name}: {e}")
    for cfg in sm.list_endpoint_configs(NameContains=name, MaxResults=100)["EndpointConfigs"]:
        sm.delete_endpoint_config(EndpointConfigName=cfg["EndpointConfigName"]); print(f"deleted config {cfg['EndpointConfigName']}")
    for m in sm.list_models(NameContains=name, MaxResults=100)["Models"]:
        sm.delete_model(ModelName=m["ModelName"]); print(f"deleted model {m['ModelName']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="endpoint name")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--image", help="ECR URI of the SageMaker image (sagemaker/build_and_push.sh), in --region")
    ap.add_argument("--checkpoint-s3", help="S3 prefix of a training checkpoint (…/checkpoints/run/checkpoint-<n>/)")
    ap.add_argument("--base-model-s3", help="S3 prefix of the base model")
    ap.add_argument("--model-s3", help="an already assembled model directory (base/ + adapter/); skips step 1")
    ap.add_argument("--instance-type", default="ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge",
                    help="comma-separated, tried in order on capacity errors")
    ap.add_argument("--role", default=os.environ.get("SAGEMAKER_ROLE_ARN"),
                    help="SageMaker execution role ARN (default: $SAGEMAKER_ROLE_ARN)")
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--delete", action="store_true", help="delete the endpoint, its configs and models")
    a = ap.parse_args()
    sm = boto3.client("sagemaker", region_name=a.region)
    if a.delete:
        delete(sm, a.name)
        return
    if not a.image or not (a.model_s3 or (a.checkpoint_s3 and a.base_model_s3)):
        ap.error("give --image and either --model-s3 or --checkpoint-s3 with --base-model-s3")
    if not a.role:
        ap.error("give --role or set SAGEMAKER_ROLE_ARN (the SageMaker execution role)")
    account = boto3.client("sts", region_name=a.region).get_caller_identity()["Account"]
    for k in ("image", "checkpoint_s3", "base_model_s3", "model_s3"):
        if getattr(a, k):
            setattr(a, k, getattr(a, k).format(region=a.region, account=account))

    version = time.strftime("%Y%m%d-%H%M%S")
    prefix = a.model_s3
    if not prefix:
        prefix = f"s3://sagemaker-{a.region}-{account}/decision-model/endpoints/{a.name}/{version}/"
        s3 = boto3.client("s3", region_name=a.region)
        n = copy_prefix(s3, a.checkpoint_s3, prefix + "adapter/", only=INFERENCE_FILES)
        if n < 4:                                        # adapter_model, adapter_config, scoring_head.{json,safetensors}
            sys.exit(f"{a.checkpoint_s3}: not a checkpoint ({n} inference files)")
        print(f"adapter: {n} files -> {prefix}adapter/", flush=True)
        print(f"base: {copy_prefix(s3, a.base_model_s3, prefix + 'base/')} files -> {prefix}base/", flush=True)

    model = f"{a.name}-{version}"
    sm.create_model(
        ModelName=model, ExecutionRoleArn=a.role,
        PrimaryContainer={"Image": a.image, "Environment": {"MAX_BATCH_SIZE": str(a.max_batch_size)},
                          "ModelDataSource": {"S3DataSource": {"S3Uri": prefix.rstrip("/") + "/", "S3DataType": "S3Prefix",
                                                               "CompressionType": "None"}}},
        Tags=[{"Key": "project", "Value": "decision-model"}])
    print(f"model {model} ({prefix})", flush=True)

    exists = any(e["EndpointName"] == a.name for e in sm.list_endpoints(NameContains=a.name)["Endpoints"])
    for instance_type in [t.strip() for t in a.instance_type.split(",") if t.strip()]:
        config = f"{model}-{instance_type.split('.')[1]}{instance_type.split('.')[2].replace('xlarge', 'xl')}"
        sm.create_endpoint_config(
            EndpointConfigName=config,
            ProductionVariants=[{"VariantName": "AllTraffic", "ModelName": model, "InstanceType": instance_type,
                                 "InitialInstanceCount": 1, "ContainerStartupHealthCheckTimeoutInSeconds": 3600,
                                 "ModelDataDownloadTimeoutInSeconds": 3600}],
            Tags=[{"Key": "project", "Value": "decision-model"}])
        try:
            if exists:
                sm.update_endpoint(EndpointName=a.name, EndpointConfigName=config)
            else:
                sm.create_endpoint(EndpointName=a.name, EndpointConfigName=config,
                                   Tags=[{"Key": "project", "Value": "decision-model"}])
        except sm.exceptions.ResourceLimitExceeded as e:
            print(f"{instance_type}: {e}", flush=True)
            continue
        print(f"{'updating' if exists else 'creating'} endpoint {a.name} on {instance_type} ({config})", flush=True)
        d = wait_endpoint(sm, a.name)
        reason = d.get("FailureReason", "")
        if d["EndpointStatus"] == "InService" and (not exists or d.get("EndpointConfigName") == config):
            print(f"InService: {a.name} on {instance_type}")
            return
        print(f"{instance_type}: {d['EndpointStatus']} {reason}", flush=True)
        if not any(c.lower() in reason.lower() for c in CAPACITY):
            sys.exit(1)
        if not exists:                                   # a failed create leaves a Failed endpoint behind
            sm.delete_endpoint(EndpointName=a.name)
            while any(e["EndpointName"] == a.name for e in sm.list_endpoints(NameContains=a.name)["Endpoints"]):
                time.sleep(10)
    sys.exit(1)


if __name__ == "__main__":
    main()
