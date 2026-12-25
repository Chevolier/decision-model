"""Submit a decision-model training job to SageMaker (image: sagemaker/build_and_push.sh, entry: sagemaker/train_entry.sh).

    python sagemaker/submit_training_job.py --image <ecr uri> --model-s3 s3://.../Qwen3.5-2B/ \
        --data-s3 s3://.../jeff_swift/ --instance-type ml.p5.48xlarge --per-device 8 --wait \
        -- --max_steps 800                                  # everything after -- goes to swift sft

--instance-type takes a comma-separated list of [region/]type[:questions per GPU], e.g.
us-east-1/ml.p5.48xlarge:8,ml.g5.12xlarge:4 (no region: --region). By default the types are tried in order: when a job
fails for lack of capacity (or the quota is 0), the next is submitted. With --race every type is submitted at once; the
first job that gets an instance keeps running and the others are stopped (--adopt [region/]job adds jobs submitted
earlier). --image, --model-s3, --data-s3 and --output-s3 may contain {region} and {account} (the caller's account, from
STS); SageMaker needs the image and the data in the job's region. The execution role is --role, $SAGEMAKER_ROLE_ARN, or the least-privilege role of sagemaker/setup_iam.sh.
Checkpoints are synced to <output>/<job>/checkpoints while training, the final model is <output>/<job>/output/model.tar.gz.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import boto3

DEFAULT_ROLE = "DecisionModelSageMakerExecutionRole"   # created by sagemaker/setup_iam.sh (least privilege)

CAPACITY_ERRORS = ("CapacityError", "InsufficientInstanceCapacity", "ResourceLimitExceeded", "insufficient capacity")
WAITING = ("Starting", "Pending")
_clients: dict[str, object] = {}


def client(region: str):
    if region not in _clients:
        _clients[region] = boto3.client("sagemaker", region_name=region)
    return _clients[region]


def submit(a, region: str, instance_type: str, name: str, per_device: int) -> None:
    env = {"PER_DEVICE": str(per_device), "TEMPLATE": a.template}
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    fill = {"region": region, "account": a.account}
    output = a.output_s3.format(**fill).rstrip("/")
    client(region).create_training_job(
        TrainingJobName=name,
        RoleArn=a.role,
        AlgorithmSpecification={
            "TrainingImage": a.image.format(**fill),
            "TrainingInputMode": "File",
            "ContainerArguments": a.swift_args or ["--seed", "0"],   # an empty list is rejected by the API
        },
        InputDataConfig=[
            {"ChannelName": "train", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": a.data_s3.format(**fill),
                "S3DataDistributionType": "FullyReplicated"}}},
            {"ChannelName": "model", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": a.model_s3.format(**fill),
                "S3DataDistributionType": "FullyReplicated"}}},
        ],
        OutputDataConfig={"S3OutputPath": output},
        CheckpointConfig={"S3Uri": f"{output}/{name}/checkpoints", "LocalPath": "/opt/ml/checkpoints"},
        ResourceConfig={"InstanceType": instance_type, "InstanceCount": 1, "VolumeSizeInGB": a.volume_gb},
        StoppingCondition={"MaxRuntimeInSeconds": a.max_run_hours * 3600,
                           **({"MaxWaitTimeInSeconds": a.max_wait_hours * 3600} if a.spot else {})},
        EnableManagedSpotTraining=a.spot,
        Environment=env,
        Tags=[{"Key": "project", "Value": "decision-model"}],
    )
    print(f"submitted {region}/{name} on {instance_type}, {per_device} questions per GPU", flush=True)


def job_name(a, instance_type: str) -> str:
    time.sleep(1)  # nosemgrep -- keeps two job names apart (names carry the second)
    return f"{a.job_name}-{instance_type.split('.')[1]}-{time.strftime('%Y%m%d-%H%M%S')}"


def describe(region: str, name: str):
    d = client(region).describe_training_job(TrainingJobName=name)
    msg = (d.get("SecondaryStatusTransitions") or [{}])[-1].get("StatusMessage", "")
    return d, d["TrainingJobStatus"], d.get("SecondaryStatus"), msg


def wait(region: str, name: str) -> dict:
    last = None
    while True:
        d, status, secondary, msg = describe(region, name)
        if (status, secondary, msg) != last:
            print(f"{time.strftime('%H:%M:%S')} {status} / {secondary}: {msg}", flush=True)
            last = (status, secondary, msg)
        if status in ("Completed", "Failed", "Stopped"):
            return d
        time.sleep(30)  # nosemgrep -- polling / retry interval


def race(a, types) -> None:
    """Submit every type at once; the first job past waiting for capacity wins, the others are stopped."""
    jobs = [tuple(j.split("/", 1)) if "/" in j else (a.region, j) for j in a.adopt]
    for region, instance_type, per_device in types:
        name = job_name(a, instance_type)
        try:
            submit(a, region, instance_type, name, per_device)
            jobs.append((region, name))
        except client(region).exceptions.ResourceLimitExceeded as e:
            print(f"{region}/{instance_type}: {e}", flush=True)
    if not jobs:
        sys.exit(1)
    last = {}
    while True:
        alive = []
        for region, name in jobs:
            d, status, secondary, msg = describe(region, name)
            if last.get(name) != (status, secondary, msg):
                print(f"{time.strftime('%H:%M:%S')} {region}/{name}: {status} / {secondary}: {msg} "
                      f"{d.get('FailureReason', '')}", flush=True)
                last[name] = (status, secondary, msg)
            if status != "InProgress":
                continue
            alive.append(name)
            if secondary not in WAITING or any(w in msg for w in ("Launching", "Preparing")):
                for o_region, other in jobs:
                    if other != name and describe(o_region, other)[1] == "InProgress":
                        client(o_region).stop_training_job(TrainingJobName=other)
                        print(f"stopped {o_region}/{other}", flush=True)
                print(f"winner: {region}/{name}", flush=True)
                d = wait(region, name)
                print(f"{name}: {d['TrainingJobStatus']} {d.get('FailureReason', '')}", flush=True)
                sys.exit(0 if d["TrainingJobStatus"] == "Completed" else 1)
        if not alive:
            print("every job ended without getting an instance", flush=True)
            sys.exit(1)
        time.sleep(30)  # nosemgrep -- polling / retry interval


def main():
    argv = sys.argv[1:]
    swift_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="ECR image URI from sagemaker/build_and_push.sh; may contain {region}, {account}")
    ap.add_argument("--model-s3", required=True, help="S3 prefix of the base model (a Hugging Face snapshot)")
    ap.add_argument("--data-s3", required=True, help="S3 prefix holding train.jsonl and val.jsonl")
    ap.add_argument("--output-s3", default="s3://sagemaker-{region}-{account}/decision-model/jobs")
    ap.add_argument("--role", default=os.environ.get("SAGEMAKER_ROLE_ARN"),
                    help="SageMaker execution role ARN (default: $SAGEMAKER_ROLE_ARN, else the role of sagemaker/setup_iam.sh, "
                         "arn:aws:iam::<account>:role/DecisionModelSageMakerExecutionRole)")
    ap.add_argument("--region", default="us-east-2", help="region of the types given without one")
    ap.add_argument("--instance-type", default="ml.p5.48xlarge,ml.g6e.12xlarge",
                    help="comma-separated [region/]type[:questions per GPU]")
    ap.add_argument("--job-name", default="decision-qwen35-2b")
    ap.add_argument("--per-device", type=int, default=8, help="questions per GPU (the accumulation keeps 192 per step)")
    ap.add_argument("--template", default="generic_decision_chat")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the container, repeatable")
    ap.add_argument("--volume-gb", type=int, default=200)
    ap.add_argument("--max-run-hours", type=int, default=24)
    ap.add_argument("--spot", action="store_true", help="managed spot training (resumes from the synced checkpoints)")
    ap.add_argument("--max-wait-hours", type=int, default=48)
    ap.add_argument("--wait", action="store_true", help="follow the job; needed for the instance-type fallback")
    ap.add_argument("--race", action="store_true", help="submit every instance type at once, keep the first to start")
    ap.add_argument("--adopt", action="append", default=[], help="with --race: an earlier [region/]job to include")
    a = ap.parse_args(argv)
    a.swift_args = swift_args
    a.account = boto3.client("sts", region_name=a.region).get_caller_identity()["Account"]
    a.role = a.role or f"arn:aws:iam::{a.account}:role/{DEFAULT_ROLE}"

    types = []
    for t in (t.strip() for t in a.instance_type.split(",")):
        if t:
            region, _, t = t.rpartition("/")
            instance_type, _, pd = t.partition(":")
            types.append((region or a.region, instance_type, int(pd) if pd else a.per_device))
    if a.race:
        race(a, types)
        return
    for i, (region, instance_type, per_device) in enumerate(types):
        name = job_name(a, instance_type)
        try:
            submit(a, region, instance_type, name, per_device)
        except client(region).exceptions.ResourceLimitExceeded as e:
            print(f"{region}/{instance_type}: {e}", flush=True)
            continue
        if not a.wait:
            return
        d = wait(region, name)
        reason = d.get("FailureReason", "")
        if d["TrainingJobStatus"] == "Completed":
            print(f"done: {d['ModelArtifacts']['S3ModelArtifacts']}")
            return
        print(f"{name}: {d['TrainingJobStatus']} {reason}", flush=True)
        if not any(s.lower() in reason.lower() for s in CAPACITY_ERRORS) or i == len(types) - 1:
            sys.exit(1)
    sys.exit(1)


if __name__ == "__main__":
    main()
