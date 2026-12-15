"""Log a checkpoint's evaluation report (scripts/score_decision_sets.py) to Weights & Biases.

    python scripts/log_eval_wandb.py --report outputs/jeff_eval/<name>/checkpoint-400/report.json --name <name> --step 400

All checkpoints of one experiment go to one run, "<name>-eval" (its id is derived from the name, so later
checkpoints append to it), with the training step as the x-axis. Every number in the report is logged as
"<case>/<set>/<metric>" (case: no_temperature or val_temperature), the fitted temperatures as
"val_temperature/T/<type>", and the summary rows also as a table. Project: WANDB_PROJECT (default decider).
"""
import argparse
import hashlib
import json
import os


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}/{k}", v, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None:
        out[prefix] = value


def main():
    import wandb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True)
    ap.add_argument("--name", required=True, help="the experiment name (the training run's W&B name)")
    ap.add_argument("--step", type=int, required=True)
    a = ap.parse_args()

    report = json.load(open(a.report))
    run_name = f"{a.name}-eval"
    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "decider"), entity=os.environ.get("WANDB_ENTITY"),
                     name=run_name, id=hashlib.sha1(run_name.encode(), usedforsecurity=False).hexdigest()[:16], resume="allow",
                     job_type="eval", config={"experiment": a.name})
    run.define_metric("checkpoint_step")
    run.define_metric("*", step_metric="checkpoint_step")
    metrics = {"checkpoint_step": a.step}
    for case, sets in report["sets"].items():
        flatten(case, sets, metrics)
    flatten("val_temperature/T", report["temperatures"]["val_temperature"], metrics)
    rows = [[a.step, case, k, v] for case, sets in report["sets"].items() for k, v in sets["summary"].items()]
    metrics[f"summary_table/checkpoint-{a.step}"] = wandb.Table(columns=["step", "case", "metric", "value"], data=rows)
    run.log(metrics)
    run.finish()
    print(f"logged {len(metrics)} values to {run_name} at step {a.step}")


if __name__ == "__main__":
    main()
