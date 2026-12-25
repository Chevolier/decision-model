"""Deploy a trained decision-model checkpoint as a SageMaker real-time endpoint (the vLLM server sagemaker/serve.py,
in the serving image of sagemaker/Dockerfile.serve).

    # a small model: base model + checkpoint, merged by the server at start-up
    python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 \
        --image "{account}.dkr.ecr.{region}.amazonaws.com/decision-model-sagemaker-serve:v4" \
        --checkpoint-s3 s3://.../jobs/<training job>/checkpoints/run/checkpoint-800/ \
        --base-model-s3 s3://.../models/Qwen3.5-2B/ --instance-type ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge
    # a large model: merged beforehand (neuron/merge_lora.py) and uploaded
    python sagemaker/deploy_endpoint.py --name decision-gemma4-31b --region us-east-1 --image ... \
        --merged-model-s3 s3://.../models/gemma4-31b-decision/ --instance-type ml.p5.4xlarge
    python sagemaker/deploy_endpoint.py --name decision-qwen35-2b --region us-east-1 --delete

Steps:
1. Model directory. With --merged-model-s3 the endpoint mounts that prefix as it is. Otherwise the base model is
   copied (server-side) to <prefix>/base/ and the checkpoint's inference files (no optimizer state) to
   <prefix>/adapter/, with prefix s3://sagemaker-<region>-<account>/decision-model/endpoints/<name>/<version>/; the
   server merges them at start-up. The endpoint mounts the directory uncompressed at /opt/ml/model.
2. Model <name>-<version> and endpoint config <name>-<version>-<type>: one instance, the host image --ami-version (its
   NVIDIA driver must run the CUDA 13 image), --provision-timeout for capacity, 1 h for the model download, and
   --startup-timeout for the server to answer /ping (SageMaker restarts a failing container until then).
   The server runs one vLLM replica per --gpus-per-replica GPUs of the instance (default 1: a full model per GPU).
3. Endpoint <name>: created, or updated in place (no downtime) when it exists. On a capacity error the next
   --instance-type is tried. Waits until InService.
--image, --checkpoint-s3, --base-model-s3, --merged-model-s3 and --model-s3 may contain {region} and {account} (the caller's account, from
STS). The execution role is --role, $SAGEMAKER_ROLE_ARN, or the least-privilege role of sagemaker/setup_iam.sh.
--delete removes the endpoint, its endpoint configs and models (the S3 model directories are kept).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import boto3

DEFAULT_ROLE = "DecisionModelSageMakerExecutionRole"   # created by sagemaker/setup_iam.sh (least privilege)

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
        time.sleep(30)  # nosemgrep -- polling / retry interval


def delete(sm, name: str) -> None:
    try:
        sm.delete_endpoint(EndpointName=name)
        print(f"deleting endpoint {name}")
        while True:
            try:
                sm.describe_endpoint(EndpointName=name); time.sleep(15)  # nosemgrep -- polling / retry interval
            except sm.exceptions.ClientError:
                break
    except sm.exceptions.ClientError as e:
        print(f"endpoint {name}: {e}")
    # Only this endpoint's own names, <name>-<YYYYmmdd-HHMMSS>[-<type>]: NameContains alone would also match other
    # endpoints whose names start with <name> (decision-qwen35-2b matches decision-qwen35-2b-b-...).
    own = re.compile(re.escape(name) + r"-\d{8}-\d{6}(-[a-z0-9]+)?$")
    for cfg in sm.get_paginator("list_endpoint_configs").paginate(NameContains=name):
        for c in cfg["EndpointConfigs"]:
            if own.fullmatch(c["EndpointConfigName"]):
                sm.delete_endpoint_config(EndpointConfigName=c["EndpointConfigName"])
                print(f"deleted config {c['EndpointConfigName']}")
    for page in sm.get_paginator("list_models").paginate(NameContains=name):
        for m in page["Models"]:
            if own.fullmatch(m["ModelName"]):
                sm.delete_model(ModelName=m["ModelName"])
                print(f"deleted model {m['ModelName']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="endpoint name")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--image", help="ECR URI of the SageMaker image (sagemaker/build_and_push.sh), in --region")
    ap.add_argument("--checkpoint-s3", help="S3 prefix of a training checkpoint (…/checkpoints/run/checkpoint-<n>/)")
    ap.add_argument("--base-model-s3", help="S3 prefix of the base model")
    ap.add_argument("--merged-model-s3", help="S3 prefix of a merged model (neuron/merge_lora.py: weights, tokenizer, "
                    "scoring_head.json); mounted as it is")
    ap.add_argument("--model-s3", help="an already assembled model directory (base/ + adapter/); skips step 1")
    ap.add_argument("--instance-type", default="ml.g6e.xlarge,ml.g5.xlarge,ml.g6.xlarge",
                    help="comma-separated, tried in order on capacity errors")
    ap.add_argument("--role", default=os.environ.get("SAGEMAKER_ROLE_ARN"),
                    help="SageMaker execution role ARN (default: $SAGEMAKER_ROLE_ARN, else the role of sagemaker/setup_iam.sh, "
                         "arn:aws:iam::<account>:role/DecisionModelSageMakerExecutionRole)")
    ap.add_argument("--gpus-per-replica", type=int, default=1, help="GPUs per vLLM replica (tensor parallel)")
    ap.add_argument("--max-model-len", type=int, default=8192, help="longest prompt in tokens")
    ap.add_argument("--temperatures", help='JSON per-kind temperatures overriding scoring_head.json, e.g. '
                    '\'{"noul": 0.99, "choice": 1.28, "score": 1.0}\'')
    ap.add_argument("--ami-version", default="al2023-ami-sagemaker-inference-gpu-4-1",
                    help="host image of the instance; the default has NVIDIA driver 580 for the CUDA 13 vLLM image "
                         "(older hosts refuse to start it: CannotStartContainerError)")
    ap.add_argument("--startup-timeout", type=int, default=1200,
                    help="seconds from container start until /ping must answer 200 (60-3600). A failing server is "
                         "restarted until then, so this is how long a broken deployment takes to fail")
    ap.add_argument("--provision-timeout", type=int, default=600,
                    help="seconds to wait for instance capacity before the endpoint fails (300-3600)")
    ap.add_argument("--delete", action="store_true", help="delete the endpoint, its configs and models")
    a = ap.parse_args()
    sm = boto3.client("sagemaker", region_name=a.region)
    if a.delete:
        delete(sm, a.name)
        return
    if not a.image or not (a.merged_model_s3 or a.model_s3 or (a.checkpoint_s3 and a.base_model_s3)):
        ap.error("give --image and --merged-model-s3, --model-s3, or --checkpoint-s3 with --base-model-s3")
    account = boto3.client("sts", region_name=a.region).get_caller_identity()["Account"]
    a.role = a.role or f"arn:aws:iam::{account}:role/{DEFAULT_ROLE}"
    for k in ("image", "checkpoint_s3", "base_model_s3", "merged_model_s3", "model_s3"):
        if getattr(a, k):
            setattr(a, k, getattr(a, k).format(region=a.region, account=account))

    version = time.strftime("%Y%m%d-%H%M%S")
    prefix = a.merged_model_s3 or a.model_s3
    if not prefix:
        prefix = f"s3://sagemaker-{a.region}-{account}/decision-model/endpoints/{a.name}/{version}/"
        s3 = boto3.client("s3", region_name=a.region)
        n = copy_prefix(s3, a.checkpoint_s3, prefix + "adapter/", only=INFERENCE_FILES)
        if n < 4:                                        # adapter_model, adapter_config, scoring_head.{json,safetensors}
            sys.exit(f"{a.checkpoint_s3}: not a checkpoint ({n} inference files)")
        print(f"adapter: {n} files -> {prefix}adapter/", flush=True)
        print(f"base: {copy_prefix(s3, a.base_model_s3, prefix + 'base/')} files -> {prefix}base/", flush=True)

    env = {"GPUS_PER_REPLICA": str(a.gpus_per_replica), "MAX_MODEL_LEN": str(a.max_model_len)}
    if a.temperatures:
        env["TEMPERATURES"] = json.dumps(json.loads(a.temperatures))
    model = f"{a.name}-{version}"
    sm.create_model(
        ModelName=model, ExecutionRoleArn=a.role,
        PrimaryContainer={"Image": a.image, "Environment": env,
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
                                 "InitialInstanceCount": 1, "ContainerStartupHealthCheckTimeoutInSeconds": a.startup_timeout,
                                 "ModelDataDownloadTimeoutInSeconds": 3600, "InferenceAmiVersion": a.ami_version,
                                 "VariantInstanceProvisionTimeoutInSeconds": a.provision_timeout}],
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
                time.sleep(10)  # nosemgrep -- polling / retry interval
    sys.exit(1)


if __name__ == "__main__":
    main()
